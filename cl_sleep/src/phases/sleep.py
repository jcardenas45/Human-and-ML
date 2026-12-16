#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Dec 15 18:42:41 2026

@author: jcardenas
"""

"""
Sleep phase: NREM and REM subphases interleaved at the mini-batch level.

Following the Sorrenti et al. protocol, sleep consolidates what was
learned during wake WITHOUT seeing any new task data. Two subphases run
in alternation:

- NREM (consolidation through replay): each batch combines samples from
  short-term memory (current task) and from the 90% portion of long-term
  memory (past tasks). A single cross-entropy loss is computed on the
  concatenated batch.

- REM (dreaming): each batch is drawn from an EXTERNAL dataset (a subset
  of CIFAR-100 with no semantic overlap with CIFAR-10). The model trains
  on these unfamiliar inputs with standard cross-entropy. The point is
  not to classify the dreamed samples well, but to expose the network to
  novel feature combinations that improve representational flexibility.

One batch NREM, next batch REM, and so on, for `epochs` passes over the
dream loader. The optimizer configuration is the same as during wake.
"""

import time
import torch
import torch.nn.functional as F

from typing import List
from torch.utils.data import DataLoader

from src.buffers import ShortTermMemory, LongTermMemory
from src.utils.timing import sync


def run_sleep(

    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    n_seen: int,
    epochs: int,
    use_amp: bool,
    short_term: ShortTermMemory,
    long_term: LongTermMemory,
    dream_loader: DataLoader,
    nrem_batch_size: int,
    log_prefix: str = "",
) -> List[float]:

    """
    Train `model` through sleep for `epochs` passes over `dream_loader`.

    At every step the loop alternates:
        - one NREM batch: `nrem_batch_size` samples from short-term and
          `nrem_batch_size` samples from the 90% portion of long-term,
          concatenated into a single cross-entropy loss over the first
          `n_seen` logits.
        - one REM batch: the next batch from `dream_loader`, with
          cross-entropy over the FULL head (dream labels live in the
          upper slots of the classifier; see Dependencies below).

    `dream_loader` controls how many steps form one sleep "epoch": each
    pass yields `len(dream_loader)` NREM+REM pairs.

    Arguments:
        model, optimizer, scaler: standard PyTorch training objects.
        device: "cuda" or "cpu".
        n_seen: number of CL classes seen so far. NREM labels come from
            past or current CL tasks and live in [0, n_seen), so the
            NREM loss is restricted to the first `n_seen` logits.
        epochs: how many passes over `dream_loader`.
        use_amp: mixed precision on GPU.
        short_term: buffer filled during wake with current-task samples.
        long_term: persistent buffer across tasks. NREM samples ONLY
            from its 90% portion via `sample_nrem`; the other 10% is
            reserved for wake.
        dream_loader: DataLoader over the dreaming dataset.
        nrem_batch_size: size of each of the two sub-batches that form
            a NREM step (so the NREM forward sees 2 * nrem_batch_size
            samples per step).
        log_prefix: string prefixed to the per-epoch log line.

    Returns:
        The per-epoch wall-clock times (used for timing logs).
    """

    epoch_times: List[float] = []

    for ep in range(epochs):

        model.train()
        sync(device)
        t0 = time.perf_counter()
        nrem_loss_sum, nrem_n = 0.0, 0
        rem_loss_sum,  rem_n  = 0.0, 0

        for dream_x, dream_y in dream_loader:

            # ---------- NREM step -----------------------------------
            # One batch from short-term (current task) + one from the
            # 90% portion of long-term (past tasks). Concatenate and
            # train with a single cross-entropy.
            x_st, y_st = short_term.sample(nrem_batch_size)
            x_lt, y_lt = long_term.sample_nrem(nrem_batch_size)

            x_nrem = torch.cat([x_st, x_lt], dim=0).to(
                device, non_blocking=True
            ).contiguous(memory_format=torch.channels_last)
            y_nrem = torch.cat([y_st, y_lt], dim=0).to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(x_nrem)[:, :n_seen]
                loss_nrem = F.cross_entropy(logits.float(), y_nrem)

            scaler.scale(loss_nrem).backward()
            scaler.step(optimizer)
            scaler.update()

            nrem_loss_sum += loss_nrem.item() * y_nrem.numel()
            nrem_n += y_nrem.numel()

            # ---------- REM step ------------------------------------
            # Next batch from the dream loader. Dream labels live in
            # the upper slots of the head (above n_cl_classes), so the
            # loss uses the FULL head, not the truncated [:, :n_seen].
            dream_x = dream_x.to(
                device, non_blocking=True
            ).contiguous(memory_format=torch.channels_last)
            dream_y = dream_y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(dream_x)
                loss_rem = F.cross_entropy(logits.float(), dream_y)

            scaler.scale(loss_rem).backward()
            scaler.step(optimizer)
            scaler.update()

            rem_loss_sum += loss_rem.item() * dream_y.numel()
            rem_n += dream_y.numel()

        sync(device)
        dt = time.perf_counter() - t0
        epoch_times.append(dt)
        print(f"{log_prefix}sleep epoch {ep+1}/{epochs} | "
              f"nrem_loss {nrem_loss_sum / max(1, nrem_n):.4f} | "
              f"rem_loss {rem_loss_sum / max(1, rem_n):.4f} | "
              f"{dt:.1f}s")

    return epoch_times