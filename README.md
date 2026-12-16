# Continual Learning with Sleep Mechanisms (This version h=need to update but the general idea is here)

A modular PyTorch project to study continual learning on Split CIFAR-10
with sleep-inspired mechanisms (Wake,Sleep (NREM, REM), Interference).

This first drop implements the **Only Wake** baseline. The folder layout is
designed so that NREM, REM, and Interference can be
added as new files without rewriting the existing code.

## Project layout

```
cl_sleep/
├── configs/              # YAML config per experimental condition
│   ├── default.yaml      # shared defaults
│   └── only_wake.yaml    # Only Wake condition
├── src/
│   ├── data/             # dataset loading + task splitting
│   ├── models/           # ResNet-18 CIFAR variant
│   ├── phases/           # wake (NREM, REM, interference will live here too)
│   ├── memory/           # short-term + long-term buffers (empty for Only Wake)
│   ├── metrics/          # FAA, BWT, R matrix, etc.
│   ├── utils/            # seeding, timing helpers
│   └── runner.py         # orchestrates tasks and seeds
├── experiments/
│   └── run_only_wake.py  # shortcut script
├── results/              # JSON outputs (one per experiment)
└── main.py               # entry point: `python main.py --config ...`
```

## Install

```bash
pip install torch torchvision pyyaml numpy
```

## Run Only Wake (5 seeds, 1 epoch per task)

```bash
python main.py --config configs/only_wake.yaml
```

Or the convenience script:

```bash
python experiments/run_only_wake.py
```

Results are saved to `results/only_wake.json` with:
- per-seed R matrix, FAA, BWT, timing
- aggregated FAA mean/std and BWT mean/std across seeds

## How to add things later

- **A new phase** (NREM, REM, interference): create `src/phases/<name>.py` with a
  function `run(model, ..., cfg) -> model, logs`, then add it to the phase
  sequence in the config and dispatch it from `runner.py`.
- **A new metric**: add a function to `src/metrics/cl_metrics.py`. The runner
  stores raw per-task accuracies, so new metrics are computed off the same
  R matrix without touching the training loop.
- **A new dataset**: add `src/data/<name>.py` mirroring `cifar10.py`.
