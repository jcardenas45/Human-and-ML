"""
Experiment runner.

Takes a parsed config dict and produces one JSON result file. The runner
is the only place that knows about the full pipeline (seeds -> tasks ->
phases). Adding a new phase (interference) is a small change here:
dispatch its name in `_run_phase` and implement it under `src/phases/`.
"""

import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from src.buffers import ShortTermMemory, LongTermMemory
from src.data.cifar10 import get_cifar10
from src.data.cifar100 import get_dream_loader
from src.data.task_split import build_task_loaders, remap_labels
from src.metrics.cl_metrics import accuracy, bwt, faa, summarize_across_seeds
from src.models.resnet import build_model
from src.phases.sleep import run_sleep
from src.phases.wake import run_wake
from src.utils.seeding import seed_all
from src.utils.timing import sync
from src.phases.interference import run_interference


def _device_setup(amp_requested: bool):
    """Pick device, enable cuDNN benchmark, decide whether AMP is actually used."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    use_amp = device.type == "cuda" and amp_requested
    pin = device.type == "cuda"
    print(f"Device: {device}"
          + (f" ({torch.cuda.get_device_name(0)})" if pin else "")
          + f" | AMP: {use_amp}")
    return device, use_amp, pin


def _load_dataset(cfg_data: dict):
    """Dispatcher for datasets. Add new datasets here."""
    name = cfg_data["dataset"]
    if name == "cifar10":
        return get_cifar10(cfg_data["data_dir"])
    raise ValueError(f"Unknown dataset: {name}")


def _run_phase(phase_cfg: dict, context: dict) -> List[float]:
    """
    Dispatch one phase for the current task.

    Add branches here when new phases (e.g. interference) are implemented.
    """
    name = phase_cfg["name"]
    if name == "wake":
        return run_wake(
            model=context["model"],
            optimizer=context["optimizer"],
            scaler=context["scaler"],
            loader=context["train_loader"],
            device=context["device"],
            n_seen=context["n_seen"],
            epochs=phase_cfg["epochs"],
            use_amp=context["use_amp"],
            short_term=context["short_term"],
            long_term=context["long_term"],
            replay_batch_size=context["replay_batch_size"],
            log_prefix=context["log_prefix"],
        )
    if name == "sleep":
        return run_sleep(
            model=context["model"],
            optimizer=context["optimizer"],
            scaler=context["scaler"],
            device=context["device"],
            n_seen=context["n_seen"],
            epochs=phase_cfg["epochs"],
            use_amp=context["use_amp"],
            short_term=context["short_term"],
            long_term=context["long_term"],
            dream_loader=context["dream_loader"],
            nrem_batch_size=context["replay_batch_size"],
            log_prefix=context["log_prefix"],
        )
    
    if name == "interference":
        return run_interference(
            model=context["model"],
            optimizer=context["optimizer"],
            scaler=context["scaler"],
            train_loader=context["train_loader"],
            device=context["device"],
            n_seen=context["n_seen"],
            classes_per_task=context["classes_per_task"],
            use_amp=context["use_amp"],
            percent=phase_cfg["percent"],
            seed=context["seed"],
            task_id=context["task_id"],
            epochs=phase_cfg.get("epochs", 1),
            log_prefix=context["log_prefix"],
    )
     
    raise ValueError(f"Unknown phase: {name}")


def _run_single_seed(
    seed: int, cfg: dict, device, use_amp, pin, workers,
    train_ds, ytr_new, test_ds, yte_new,
) -> dict:
    """Run the full task sequence for ONE seed."""
    seed_all(seed)

    n_tasks = cfg["data"]["n_tasks"]
    k = cfg["data"]["classes_per_task"]
    batch_size = cfg["data"]["batch_size"]
    n_cl_classes = n_tasks * k

    train_loaders, test_loaders = build_task_loaders(
        train_ds, ytr_new, test_ds, yte_new,
        n_tasks=n_tasks, classes_per_task=k,
        batch_size=batch_size, workers=workers, pin=pin,
    )

    model = build_model(cfg["model"]).to(device).to(memory_format=torch.channels_last)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=cfg["training"]["lr"],
        momentum=cfg["training"]["momentum"],
        weight_decay=cfg["training"]["weight_decay"],
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # Memory buffers. Created ONCE per seed and shared across tasks:
    # - short_term is reset at the start of every task.
    # - long_term persists across tasks and is updated via reservoir
    #   sampling at the end of every task. Its 10/90 split (wake vs
    #   NREM) is controlled by `wake_fraction`.
    short_term = ShortTermMemory(
        capacity=cfg["memory"]["short_term_capacity"],
    )
    long_term = LongTermMemory(
        capacity=cfg["memory"]["long_term_capacity"],
        wake_fraction=cfg["memory"].get("wake_fraction", 0.10),
    )

    # Replay batch size: how many PAST samples are concatenated to every
    # current-task batch during wake, and also the per-side size of each
    # NREM batch. Defaults to the current batch size.
    replay_batch_size = cfg["memory"].get("replay_batch_size", batch_size)

    # Dream loader for REM. Only built if any "sleep" phase is declared,
    # to avoid downloading CIFAR-100 for pure-wake experiments.
    has_sleep = any(p["name"] == "sleep" for p in cfg["phases"])
    if has_sleep:
        dream_loader = get_dream_loader(
            data_dir=cfg["data"]["data_dir"],
            n_cl_classes=n_cl_classes,
            batch_size=batch_size,
            workers=workers,
            pin=pin,
        )
    else:
        dream_loader = None

    R = np.full((n_tasks, n_tasks), np.nan)
    task_logs = []

    for t in range(n_tasks):
        n_seen = k * (t + 1)
        task_time = {"task": t + 1, "phase_times_s": {}, "eval_time_s": None}

        # Empty short-term memory before training on the new task.
        short_term.reset()

        # Shared context passed to every phase for this task.
        context = {
            "model": model,
            "optimizer": optimizer,
            "scaler": scaler,
            "train_loader": train_loaders[t],
            "device": device,
            "n_seen": n_seen,
            "use_amp": use_amp,
            "short_term": short_term,
            "long_term": long_term,
            "replay_batch_size": replay_batch_size,
            "dream_loader": dream_loader,
            "log_prefix": f"[seed {seed}] task {t+1}/{n_tasks} | ",
            "classes_per_task": k,
            "seed": seed,
            "task_id": t,
        }

        # Run phases in the order declared by the config.
        for phase_cfg in cfg["phases"]:
            epoch_times = _run_phase(phase_cfg, context)
            task_time["phase_times_s"][phase_cfg["name"]] = sum(epoch_times)
            if phase_cfg["name"] == "wake":
                long_term.update_from(short_term)
        # End-of-task consolidation: fold what short-term collected during
        # this task into long-term via reservoir sampling, so the long-term
        # buffer stays roughly balanced across all tasks.

        # Evaluate on every task seen so far.
        sync(device)
        t0 = time.perf_counter()
        for j in range(t + 1):
            R[t, j] = accuracy(model, test_loaders[j], device, n_seen, use_amp)
        sync(device)
        task_time["eval_time_s"] = time.perf_counter() - t0
        task_logs.append(task_time)

        print(f"[seed {seed}]   acc after task {t+1}: "
              + " ".join(f"T{j+1}={R[t,j]:5.1f}" for j in range(t + 1))
              + f" | mean {np.nanmean(R[t,:t+1]):.1f}"
              + f" | long={len(long_term)}")

    return {
        "seed": seed,
        "R": np.where(np.isnan(R), None, R).tolist(),
        "FAA": faa(R),
        "BWT": bwt(R),
        "tasks": task_logs,
    }


def run_experiment(cfg: dict) -> dict:
    """Entry point called by main.py. Runs every seed, saves a single JSON."""
    device, use_amp, pin = _device_setup(cfg["training"].get("amp", True))

    # Load the dataset ONCE, share it across seeds. Only the model init and
    # DataLoader shuffle order change per seed.
    train_ds, ytr, test_ds, yte = _load_dataset(cfg["data"])
    class_order = cfg["data"]["class_order"]
    assert sorted(class_order) == list(range(len(class_order))), \
        "class_order must be a permutation"
    ytr_new = remap_labels(ytr, class_order)
    yte_new = remap_labels(yte, class_order)

    workers = cfg["data"]["workers"]
    seeds = cfg["training"]["seeds"]
    print(f"Experiment: {cfg['experiment']['name']}")
    print(f"Seeds: {seeds}")
    print(f"Class order: {class_order}")
    print(f"Phases: {[p['name'] for p in cfg['phases']]}")
    print(f"Memory: short-term={cfg['memory']['short_term_capacity']}"
          f" | long-term={cfg['memory']['long_term_capacity']}"
          f" | wake_fraction={cfg['memory'].get('wake_fraction', 0.10)}")

    runs = []
    t_start = time.perf_counter()
    for seed in seeds:
        print(f"\n=== Seed {seed} ===")
        runs.append(_run_single_seed(
            seed, cfg, device, use_amp, pin, workers,
            train_ds, ytr_new, test_ds, yte_new,
        ))
        print(f"[seed {seed}] FAA = {runs[-1]['FAA']:.2f} | BWT = {runs[-1]['BWT']:.2f}")
    total = time.perf_counter() - t_start

    agg = summarize_across_seeds([r["FAA"] for r in runs], [r["BWT"] for r in runs])
    print("\n============================================================")
    print(f"FAA across {len(seeds)} seeds: {agg['FAA_mean']:.2f} ± {agg['FAA_std']:.2f}")
    print(f"BWT across {len(seeds)} seeds: {agg['BWT_mean']:.2f} ± {agg['BWT_std']:.2f}")
    print(f"Total wall-clock time: {total/60:.2f} min")
    print("============================================================")

    result = {
        "config": cfg,
        "device": str(device),
        "amp": use_amp,
        "runs": runs,
        **agg,
        "total_time_s": total,
    }

    out_path = Path(cfg["experiment"]["out_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"Results saved to {out_path}")
    return result