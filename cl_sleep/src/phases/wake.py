"""
Wake phase: train the model on the CURRENT task with experience replay.

The wake phase is where the model learns new classes. Following the
Sorrenti et al. protocol, it does not see the current task in isolation:
every training mini-batch is paired with an additional mini-batch drawn
from long-term memory, so that samples from PAST tasks keep contributing
to the loss while new ones are being learned. This is the standard
experience replay (ER) mechanism and is what keeps catastrophic
forgetting in check during wake.

On the very first task, long-term memory is still empty, so replay is
skipped and wake behaves like plain supervised training. From the second
task onwards, replay is fully active.

Current-task samples are also copied into short-term memory as they are
processed, so that at the end of the task the runner can update long-term
memory from short-term via reservoir sampling.
"""

import time
import torch
import torch.nn.functional as F

from typing import List
from torch.utils.data import DataLoader

from src.buffers import ShortTermMemory, LongTermMemory
from src.utils.timing import sync


def run_wake(

    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    loader: DataLoader,
    device: torch.device,
    n_seen: int,
    epochs: int,
    use_amp: bool,
    short_term: ShortTermMemory,
    long_term: LongTermMemory,
    replay_batch_size: int,
    log_prefix: str = "",
) -> List[float]:

    """
    Train `model` for `epochs` passes over `loader`, with experience
    replay from `long_term` whenever it is not empty.

    Arguments:
        model, optimizer, scaler: standard PyTorch training objects.
        loader: DataLoader over the current task only.
        device: "cuda" or "cpu".
        n_seen: number of classes seen so far (growing-head setup).
            Only the first `n_seen` logits participate in the loss.
        epochs: how many passes over the current task.
        use_amp: whether to use mixed precision on GPU.
        short_term: buffer where current-task samples are collected.
            The runner will use its contents later to update long-term
            memory via reservoir sampling.
        long_term: buffer used for replay. When empty, replay is skipped
            (first task only).
        replay_batch_size: size of the replay batch drawn from long-term
            at each training step. Typically equal to the current-task
            batch size.
        log_prefix: string prefixed to the per-epoch log line.

    Returns:
        The per-epoch wall-clock times (used for timing logs).
    """

    epoch_times: List[float] = []

    for ep in range(epochs):

        model.train()
        sync(device)
        t0 = time.perf_counter()
        loss_sum, n = 0.0, 0

        for x, y in loader:

            # --- 1. Move the current-task batch to the device ----------
            x = x.to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
            y = y.to(device, non_blocking=True)

            # --- 2. Store current-task samples in short-term memory ----
            # We store BEFORE training. The buffer silently drops extras
            # once its capacity is reached, so later batches simply stop
            # contributing. This is the "store until full" policy from
            # the paper.
            short_term.add_batch(x, y)

            # --- 3. Build the training batch ---------------------------
            # If long-term memory already holds something, append a
            # replay batch to the current one. Otherwise (first task
            # only) wake runs without replay.
            if not long_term.is_empty():
                x_rep, y_rep = long_term.sample_wake(replay_batch_size)
                x_rep = x_rep.to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
                y_rep = y_rep.to(device, non_blocking=True)
                x_in = torch.cat([x, x_rep], dim=0)
                y_in = torch.cat([y, y_rep], dim=0)
            else:
                x_in, y_in = x, y

            # --- 4. Forward + backward ---------------------------------
            # Both current and replay labels live in [0, n_seen), so a
            # single cross-entropy over the first `n_seen` logits covers
            # both groups.
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(x_in)[:, :n_seen]
                loss = F.cross_entropy(logits.float(), y_in)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            loss_sum += loss.item() * y_in.numel()
            n += y_in.numel()

        sync(device)
        dt = time.perf_counter() - t0
        epoch_times.append(dt)
        print(f"{log_prefix}wake epoch {ep+1}/{epochs} | "
              f"loss {loss_sum/n:.4f} | "
              f"short={len(short_term)} long={len(long_term)} | {dt:.1f}s")

    return epoch_times