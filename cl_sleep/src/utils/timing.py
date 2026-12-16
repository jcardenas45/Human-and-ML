"""
Timing helpers.

CUDA runs operations asynchronously on the GPU, so wall-clock measurements
must be preceded by a `torch.cuda.synchronize()`. `sync` is a no-op on CPU.

"""

import torch


def sync(device: torch.device) -> None:

    """Block until all pending CUDA ops have finished (no-op on CPU)."""

    if device.type == "cuda":
        torch.cuda.synchronize()
