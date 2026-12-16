"""
Reproducibility helpers.

`seed_all` is called once at the start of every seed-run, so the same
seed always produces the same model init, the same data shuffling and
the same training trajectory.

"""

import torch
import random
import numpy as np

def seed_all(seed: int) -> None:

    """Seed Python, NumPy and PyTorch (CPU + CUDA)."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
