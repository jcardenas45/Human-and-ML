# Continual Learning with Sleep Mechanisms

A modular PyTorch project to study continual learning on Split CIFAR-10
with sleep-inspired mechanisms (Wake, Sleep (NREM + REM) and
Mislabeling Interference), following the Sorrenti et al. (2025)
protocol.

The design is a **2 × 3 factorial**: Sleep (off / on) × Interference
(0% / 20% / 40%), 5 seeds per condition, 30 runs in total.

## Project layout

```
cl_sleep/
├── configs/                     # one YAML per experimental condition
│   ├── default.yaml             # shared defaults
│   ├── only_wake.yaml           # sleep off, interference 0%
│   ├── only_wake_i20.yaml       # sleep off, interference 20%
│   ├── only_wake_i40.yaml       # sleep off, interference 40%
│   ├── wake_sleep.yaml          # sleep on,  interference 0%
│   ├── wake_sleep_i20.yaml      # sleep on,  interference 20%
│   └── wake_sleep_i40.yaml      # sleep on,  interference 40%
├── src/
│   ├── buffers.py               # short-term + long-term memory
│   ├── data/
│   │   ├── cifar10.py           # CIFAR-10 (continual learning stream)
│   │   ├── cifar100.py          # CIFAR-100 subset (50 dream classes)
│   │   └── task_split.py        # task splitting + label remapping
│   ├── models/
│   │   └── resnet.py            # ResNet-18 CIFAR variant
│   ├── phases/
│   │   ├── wake.py              # wake phase with experience replay
│   │   ├── sleep.py             # sleep phase (NREM + REM interleaved)
│   │   └── interference.py      # retroactive mislabeling
│   ├── metrics/
│   │   └── cl_metrics.py        # FAA, BWT, Forgetting, Acquisition,
│   │                            # FWT, Interference loss
│   ├── utils/                   # seeding, timing helpers
│   └── runner.py                # orchestrates seeds, tasks and phases
├── experiments/
│   └── run_only_wake.py         # convenience launcher
├── results/                     # JSON outputs (one per condition)
└── main.py                      # entry point: `python main.py --config ...`
```

## Install

```bash
pip install torch torchvision pyyaml numpy
```

## Memory and dreaming

- **Short-term memory (M_s)**: capacity 5000, reset at the start of
  every task, filled during wake with samples from the current task.
- **Long-term memory (M_l)**: capacity 500, persists across tasks,
  updated via reservoir sampling at the end of each wake phase.
  Split into two disjoint portions: **10 %** reserved for wake replay
  and **90 %** used by NREM, following Sorrenti et al.
- **Dream dataset**: a subset of **50 CIFAR-100 classes** with no
  semantic overlap with CIFAR-10. Dream labels are remapped to
  `[10, 60)` so they do not collide with the CL classes. For this
  reason, conditions that include the sleep phase must set
  `model.num_classes: 60`.

## Phases

- **wake** (1 epoch per task): trains the model on the current-task
  data; each mini-batch is concatenated with a replay batch drawn from
  the wake portion of long-term memory.
- **sleep** (10 epochs per task): alternates, at the mini-batch level,
  NREM (short-term + 90 % long-term, cross-entropy on CL classes) and
  REM (dream batches, cross-entropy on dream classes).
- **interference** (1 epoch per task): re-trains on the current task
  with a configurable `percent` of the labels replaced by random labels
  drawn from PAST classes. Deterministic per (seed, task).

Phases run per task in the order declared under `phases:` in the YAML.

## Run a single condition

```bash
python main.py --config configs/only_wake.yaml
```

Swap in any other YAML to run the corresponding condition
(`only_wake_i20.yaml`, `wake_sleep.yaml`, `wake_sleep_i40.yaml`, …).
Each run writes one JSON under `results/`, including the per-seed R
matrix, FAA and BWT, timing logs per phase, and the aggregated mean/std
across seeds.

## Run the full 2 × 3 factorial

```bash
python main.py --config configs/only_wake.yaml       && \
python main.py --config configs/only_wake_i20.yaml   && \
python main.py --config configs/only_wake_i40.yaml   && \
python main.py --config configs/wake_sleep.yaml      && \
python main.py --config configs/wake_sleep_i20.yaml  && \
python main.py --config configs/wake_sleep_i40.yaml
```

## Metrics

Every run saves the full R matrix per seed, from which the following
metrics can be computed:

- **FAA** (Final Average Accuracy) — computed and saved by the runner.
- **BWT** (Backward Transfer) — computed and saved by the runner.
- **Forgetting** — post-hoc from R.
- **Acquisition** — post-hoc from R.
- **Interference loss** — post-hoc, comparing FAA between the
  no-interference and with-interference conditions of the same
  sleep setting.

(FWT is defined in `cl_metrics.py` but requires evaluating on future
tasks, which the current runner does not do; it is not computed in this
version.)

## How to add things later

- **A new phase**: create `src/phases/<name>.py` with a `run_<name>(...)`
  function, dispatch it in `_run_phase` inside `src/runner.py`, and
  list it in the config under `phases:`.
- **A new metric**: add a function to `src/metrics/cl_metrics.py`.
  Because the full R matrix is stored per seed, new metrics can be
  computed off existing results without re-running anything.
- **A new dataset**: add `src/data/<name>.py` mirroring `cifar10.py` and
  register it in `_load_dataset` inside `src/runner.py`.
