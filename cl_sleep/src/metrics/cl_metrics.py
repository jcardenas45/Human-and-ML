"""
Continual learning metrics.

Everything is derived from the R matrix:
    R[i, j] = accuracy on task j after training up to task i.

What each metric needs from R:

- FAA, BWT, Forgetting, Acquisition only need the LOWER-TRIANGULAR part
  of R (j <= i), which the current runner already fills.
- Forward Transfer (FWT) also needs the entries ABOVE the diagonal
  (j > i): accuracy on tasks the model has NOT yet been trained on.
  To compute it, the runner must evaluate on ALL tasks at every step,
  not only on tasks seen so far.
- Interference loss compares two SEPARATE experiments (same sleep
  setting, different interference level); it is not derived from a
  single R matrix.

All metrics assume accuracy is a percentage in [0, 100].
Higher is better except for Forgetting and Interference loss.
"""

import numpy as np
import torch

from typing import List, Optional


# ---------------------------------------------------------------------
# Per-task evaluation
# ---------------------------------------------------------------------

@torch.no_grad()
def accuracy(model, loader, device, n_seen: int, use_amp: bool) -> float:

    """Class-incremental accuracy over the first `n_seen` logits."""

    model.eval()
    correct = total = 0
    for x, y in loader:

        x = x.to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
        y = y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            out = model(x)
        pred = out[:, :n_seen].argmax(1)
        correct += (pred == y).sum().item()
        total += y.numel()

    return 100.0 * correct / total


# ---------------------------------------------------------------------
# Metrics derived from R
# ---------------------------------------------------------------------

def faa(R: np.ndarray) -> float:

    """
    Final Average Accuracy.

    Mean accuracy over all tasks measured AT THE END of training.
    Big = good.
    """

    return float(np.mean(R[-1]))


def bwt(R: np.ndarray) -> float:

    """
    Backward Transfer (Lopez-Paz & Ranzato).

    How much accuracy on PAST tasks changed after learning new ones,
    averaged over all past tasks except the last:

        BWT = mean_{j < T-1} ( R[T-1, j] - R[j, j] )

    0 or positive = good (new learning did not hurt, maybe helped);
    very negative values indicate catastrophic forgetting.
    """

    T = R.shape[0]
    return float(np.mean([R[-1, j] - R[j, j] for j in range(T - 1)]))


def forgetting(R: np.ndarray) -> float:

    """
    Forgetting (Chaudhry et al., 2018).

    For each past task j, compute how much accuracy dropped from the
    PEAK ever achieved after learning task j down to the accuracy at
    the end of training:

        f_j = max_{i in [j, T-2]} R[i, j]  -  R[T-1, j]

    Then average over j < T-1. Smaller = better; non-negative in
    practice (the peak cannot be lower than the final value).
    """

    T = R.shape[0]
    fs = []
    for j in range(T - 1):
        peak = np.max(R[j:T - 1, j])     # best accuracy on j before the final eval
        fs.append(peak - R[-1, j])
    return float(np.mean(fs))


def acquisition(R: np.ndarray) -> float:

    """
    Acquisition.

    How well the model learns each new task immediately after being
    trained on it (a measure of plasticity). This is just the diagonal
    of R:

        Acquisition = mean_i R[i, i]

    Big = good.
    """

    T = R.shape[0]
    return float(np.mean([R[i, i] for i in range(T)]))


def fwt(R: np.ndarray, baseline: np.ndarray) -> float:

    """
    Forward Transfer (Lopez-Paz & Ranzato).

    How much prior learning HELPED on future tasks BEFORE they were
    trained on:

        FWT = mean_{i >= 1} ( R[i-1, i] - b_i )

    where b_i is the accuracy of a random-initialized model on task i.
    `baseline` must be a length-T array (b_0 is unused).

    Positive = past learning transfers forward; negative = it hurts.

    REQUIREMENT: R[i-1, i] must be populated. The runner must evaluate
    on ALL tasks at each step (change `range(t + 1)` to `range(n_tasks)`
    in `_run_single_seed`) for this metric to be computable.
    """

    T = R.shape[0]
    assert baseline.shape == (T,), "baseline must have one entry per task"
    vals = []
    for i in range(1, T):
        r = R[i - 1, i]
        if np.isnan(r):
            raise ValueError(
                f"R[{i-1}, {i}] is NaN. FWT needs evaluation on future tasks; "
                "update the runner to evaluate on ALL tasks at each step."
            )
        vals.append(r - baseline[i])
    return float(np.mean(vals))


def interference_loss(faa_clean: float, faa_corrupted: float) -> float:

    """
    Interference loss.

    Drop in Final Average Accuracy caused by mislabeling interference,
    computed BETWEEN experiments (same sleep setting, different
    interference level):

        interference_loss = FAA(0%) - FAA(X%)

    Positive = interference hurt performance. Typically reported
    separately for Sleep-off and Sleep-on conditions.
    """

    return float(faa_clean - faa_corrupted)


# ---------------------------------------------------------------------
# Aggregation across seeds
# ---------------------------------------------------------------------

def summarize_across_seeds(
    faas: List[float],
    bwts: List[float],
    forgettings: Optional[List[float]] = None,
    acquisitions: Optional[List[float]] = None,
    fwts: Optional[List[float]] = None,
) -> dict:

    """
    Aggregate metrics across seeds: mean and (population) std.

    Only FAA and BWT are required, so the function stays compatible with
    simple runs. Any extra metric list passed in is also summarized.
    """

    out: dict = {}

    def _add(name: str, values: Optional[List[float]]) -> None:
        if values is None:
            return
        arr = np.asarray(values, dtype=float)
        out[f"{name}_mean"] = float(arr.mean())
        out[f"{name}_std"]  = float(arr.std(ddof=0))

    _add("FAA",         faas)
    _add("BWT",         bwts)
    _add("Forgetting",  forgettings)
    _add("Acquisition", acquisitions)
    _add("FWT",         fwts)

    return out