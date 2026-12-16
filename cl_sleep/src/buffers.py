"""
Short-term and long-term memory buffers for experience replay.

The wake phase mixes CURRENT-task samples with PAST-task samples at
every training step, so that learning new classes does not overwrite
what was learned before (the "catastrophic forgetting" problem). Two
buffers support this:

- Short-term memory (M_s): holds samples from the CURRENT task only.
  Emptied at the start of every new task. During sleep's NREM subphase
  it is also sampled from, together with long-term.

- Long-term memory (M_l): holds a small, bounded set of samples from
  ALL past tasks. It persists across tasks and is updated at the end
  of every task via RESERVOIR SAMPLING, so every sample ever seen has
  the same probability of being in the final buffer. The buffer is
  split into two DISJOINT portions used by different phases:

      - WAKE portion:  slots [0, wake_slots)        -> sample_wake
      - NREM portion:  slots [wake_slots, capacity) -> sample_nrem

  The split is by slot INDEX (fixed at construction time), not by
  sample content; reservoir sampling fills slots in the usual way, and
  which portion a sample ends up in is determined by where reservoir
  happens to place it. This keeps insertion simple and both portions
  grow in parallel.

Both buffers store tensors on CPU to avoid filling GPU memory. The
consumer phase moves them to the device just before training.
"""

import random
from typing import List, Tuple

import torch


class ShortTermMemory:

    """
    Fixed-capacity buffer for samples from the CURRENT task.

    - `reset()` is called at the start of every new task.
    - `add_batch(x, y)` is called once per training batch during wake.
      Samples beyond `capacity` are silently dropped.
    - `all_samples()` returns everything stored (used by the end-of-task
      reservoir update of long-term memory).
    - `sample(batch_size)` returns a random mini-batch (used by sleep).
    """

    def __init__(self, capacity: int):

        self.capacity = capacity
        self._xs: List[torch.Tensor] = []
        self._ys: List[int] = []

    def __len__(self) -> int:
        return len(self._xs)

    def is_empty(self) -> bool:
        return len(self._xs) == 0

    def reset(self) -> None:

        """Empty the buffer. Must be called at the start of every new task."""

        self._xs.clear()
        self._ys.clear()

    def add_batch(self, x: torch.Tensor, y: torch.Tensor) -> None:

        """
        Append up to (capacity - current_size) samples from (x, y).

        Tensors are detached, moved to CPU and cloned so later in-place
        changes to the original batch do not affect what is stored.
        """

        room = self.capacity - len(self._xs)
        if room <= 0:
            return
        n = min(room, x.size(0))
        for i in range(n):
            self._xs.append(x[i].detach().cpu().clone())
            self._ys.append(int(y[i].item()))

    def all_samples(self) -> Tuple[torch.Tensor, torch.Tensor]:

        """Return the whole buffer as two stacked CPU tensors."""

        if self.is_empty():
            raise RuntimeError("short-term memory is empty")
        xs = torch.stack(self._xs, dim=0)
        ys = torch.tensor(self._ys, dtype=torch.long)
        return xs, ys

    def sample(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:

        """
        Random mini-batch of (x, y).

        Sampling is WITHOUT replacement when the buffer has at least
        `batch_size` items, and WITH replacement otherwise.
        """

        if self.is_empty():
            raise RuntimeError("short-term memory is empty; cannot sample")

        n = len(self._xs)
        if n >= batch_size:
            idx = random.sample(range(n), batch_size)
        else:
            idx = [random.randrange(n) for _ in range(batch_size)]

        xs = torch.stack([self._xs[i] for i in idx], dim=0)
        ys = torch.tensor([self._ys[i] for i in idx], dtype=torch.long)
        return xs, ys


class LongTermMemory:

    """
    Fixed-capacity buffer that persists across tasks and is split into a
    wake portion and a NREM portion.

    - Updated at the end of each task via `update_from(short_term)`,
      using reservoir sampling.
    - `sample_wake(batch_size)` draws from the wake portion.
    - `sample_nrem(batch_size)` draws from the NREM portion.
    - `wake_fraction` controls the split (default 0.10 = 10% wake,
      90% NREM, matching Sorrenti et al.).
    """

    def __init__(self, capacity: int, wake_fraction: float = 0.10):

        self.capacity = capacity
        self._xs: List[torch.Tensor] = []
        self._ys: List[int] = []
        # Running count of ALL samples ever considered for insertion
        # across every task. Reservoir sampling needs it.
        self._seen = 0
        # Boundary slot: [0, wake_slots) -> wake; [wake_slots, capacity) -> NREM.
        # Forced to be at least 1 on each side so both samplers work.
        self.wake_slots = max(
            1, min(capacity - 1, int(round(capacity * wake_fraction)))
        )

    def __len__(self) -> int:
        return len(self._xs)

    def is_empty(self) -> bool:
        return len(self._xs) == 0

    def update_from(self, short_term: ShortTermMemory) -> None:

        """
        Fold the contents of a short-term memory into this buffer using
        reservoir sampling (Vitter's Algorithm R).

        For each incoming sample k (1-indexed over the full history of
        samples this buffer has ever considered):
            - if the buffer is not yet full, append the sample.
            - otherwise, draw j in [0, k). If j < capacity, overwrite
              slot j; otherwise drop the sample.
        """

        if short_term.is_empty():
            return
        xs, ys = short_term.all_samples()
        for i in range(xs.size(0)):
            self._seen += 1
            if len(self._xs) < self.capacity:
                self._xs.append(xs[i].clone())
                self._ys.append(int(ys[i].item()))
            else:
                j = random.randint(0, self._seen - 1)
                if j < self.capacity:
                    self._xs[j] = xs[i].clone()
                    self._ys[j] = int(ys[i].item())

    # ------------------------------------------------------------------
    # Portion-aware samplers
    # ------------------------------------------------------------------

    def sample_wake(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:

        """
        Random mini-batch for WAKE replay, drawn from slots
        [0, wake_slots) (the 10% portion reserved for wake).
        """

        return self._sample_portion(
            batch_size, lo=0, hi=self.wake_slots, which="wake"
        )

    def sample_nrem(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:

        """
        Random mini-batch for NREM replay, drawn from slots
        [wake_slots, capacity) (the 90% portion reserved for NREM).
        """

        return self._sample_portion(
            batch_size, lo=self.wake_slots, hi=self.capacity, which="nrem"
        )

    def _sample_portion(
        self, batch_size: int, lo: int, hi: int, which: str,
    ) -> Tuple[torch.Tensor, torch.Tensor]:

        """
        Internal: random mini-batch drawn only from the subset of slots
        [lo, hi) that are currently filled.
        """

        # Slots inside the requested portion that already hold a sample.
        filled = list(range(lo, min(hi, len(self._xs))))
        if not filled:
            raise RuntimeError(
                f"long-term memory has no filled slots in the '{which}' portion"
            )

        n = len(filled)
        if n >= batch_size:
            idx = random.sample(filled, batch_size)
        else:
            # With replacement when the portion is still smaller than the
            # requested batch size (can happen very early in training).
            idx = [random.choice(filled) for _ in range(batch_size)]

        xs = torch.stack([self._xs[i] for i in idx], dim=0)
        ys = torch.tensor([self._ys[i] for i in idx], dtype=torch.long)
        return xs, ys