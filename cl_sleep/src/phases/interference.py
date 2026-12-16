"""
Interference phase: retroactive label corruption on the wake training set.

This phase stresses the stability of previously learned tasks by
training for ONE epoch on the current task's images with a controlled
proportion of labels REPLACED by labels drawn uniformly from classes
seen in PREVIOUS tasks (not the current task). It simulates retroactive
interference: new experience that is mislabelled pulls the model's
representations of past classes away.

Behavior:
- Applied at the END of the task cycle (after wake and sleep).
- Runs for exactly 1 epoch over the same samples as wake.
- Which samples get corrupted and which wrong label they get is decided
  ONCE per (seed, task) using a dedicated RNG, so the corruption is
  reproducible across different experimental configurations as long as
  they share the same (seed, task).
- On the FIRST task there are no previous classes to draw from, so the
  phase is a no-op regardless of `percent`.
- When `percent == 0` the phase is also a no-op.
"""

import time
import numpy as np
import torch
import torch.nn.functional as F

from typing import List
from torch.utils.data import DataLoader

from src.data.task_split import TaskData
from src.utils.timing import sync


def run_interference(

    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    train_loader: DataLoader,
    device: torch.device,
    n_seen: int,
    classes_per_task: int,
    use_amp: bool,
    percent: float,
    seed: int,
    task_id: int,
    epochs: int = 1,
    log_prefix: str = "",
) -> List[float]:

    """
    Train for `epochs` (default 1) epochs over the current task's data
    with a `percent`% fraction of labels replaced by random labels from
    previous tasks.

    Arguments:
        train_loader: the wake DataLoader for the current task. Its
            batch_size / workers / pin_memory settings are reused when
            building the corrupted loader.
        n_seen: total number of classes seen so far (including current).
        classes_per_task: used to compute how many classes belong to
            PAST tasks:  n_past = n_seen - classes_per_task.
        percent: fraction of samples to corrupt, in [0, 100].
        seed: experiment seed (used to seed a local RNG).
        task_id: index of the current task (used with `seed` to make
            the corruption reproducible).
    """

    # No past classes, or 0% corruption -> nothing to do.
    n_past = n_seen - classes_per_task
    if n_past <= 0 or percent <= 0:
        print(f"{log_prefix}interference skipped "
              f"(past_classes={n_past}, percent={percent})")
        return [0.0] * epochs

    task_data: TaskData = train_loader.dataset
    n_samples = len(task_data.idx)
    n_corrupt = int(round(n_samples * percent / 100.0))

    # Dedicated RNG so the corruption is deterministic per (seed, task),
    # independent of the pipeline's np.random state.
    rng = np.random.RandomState(seed * 1000 + task_id)
    corrupt_positions = rng.choice(n_samples, size=n_corrupt, replace=False)
    corrupt_labels    = rng.randint(0, n_past, size=n_corrupt)

    # Copy the task's label array and overwrite ONLY the corrupted
    # positions, so the original (shared with other TaskData instances)
    # is not mutated.
    corrupted_new = task_data.new.copy()
    corrupted_new[task_data.idx[corrupt_positions]] = corrupt_labels

    corrupted_task = TaskData(
        base=task_data.base,
        idx=task_data.idx,
        new_labels=corrupted_new,
    )

    loader = DataLoader(
        corrupted_task,
        batch_size=train_loader.batch_size,
        shuffle=True,
        num_workers=train_loader.num_workers,
        pin_memory=train_loader.pin_memory,
        drop_last=True,
    )

    epoch_times: List[float] = []

    for ep in range(epochs):

        model.train()
        sync(device)
        t0 = time.perf_counter()
        loss_sum, n = 0.0, 0

        for x, y in loader:

            x = x.to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(x)[:, :n_seen]
                loss = F.cross_entropy(logits.float(), y)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            loss_sum += loss.item() * y.numel()
            n += y.numel()

        sync(device)
        dt = time.perf_counter() - t0
        epoch_times.append(dt)
        print(f"{log_prefix}interference epoch {ep+1}/{epochs} | "
              f"percent={percent}% | n_corrupt={n_corrupt}/{n_samples} | "
              f"past_classes=[0,{n_past}) | "
              f"loss {loss_sum/max(1,n):.4f} | {dt:.1f}s")

    return epoch_times