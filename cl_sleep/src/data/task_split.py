"""
Class-incremental task splitting.

Given a dataset and a class permutation, produces one DataLoader per task.
Classes are remapped so that task t occupies positions [t*k, t*k+k) in the
model's growing classification head (k = classes_per_task).

This file is dataset-agnostic: it works on any `(dataset, labels)` pair.

"""



import torch
import numpy as np

from typing import List, Tuple
from torch.utils.data import DataLoader, Dataset


class TaskData(Dataset):

    """
    View over the samples of one task.

    - `base`: the underlying dataset.
    - `idx`: indices of the samples belonging to this task.
    - `new_labels`: the relabeled targets (original class -> head position).
    """

    def __init__(self, base: Dataset, idx: np.ndarray, new_labels: np.ndarray):
        self.base = base
        self.idx = idx
        self.new = new_labels

    def __len__(self) -> int:
        return len(self.idx)

    def __getitem__(self, i: int):
        j = self.idx[i]
        x, _ = self.base[j]
        return x, int(self.new[j])


def remap_labels(labels: np.ndarray, class_order: List[int]) -> np.ndarray:

    """
    Convert original labels into head positions according to `class_order`.
    If class_order is [3, 7, 1, ...], then class 3 -> 0, class 7 -> 1, etc.
    """

    remap = np.empty(len(class_order), dtype=int)
    remap[class_order] = np.arange(len(class_order))
    return remap[labels]


def build_task_loaders(

    train_ds: Dataset, train_labels: np.ndarray,
    test_ds: Dataset,  test_labels: np.ndarray,
    n_tasks: int, classes_per_task: int,
    batch_size: int, workers: int, pin: bool,
) -> Tuple[List[DataLoader], List[DataLoader]]:

    """
    Build one train loader and one test loader per task.
    Labels must already be remapped with `remap_labels`.
    """

    train_loaders, test_loaders = [], []

    for t in range(n_tasks):

        tr_idx = np.where(train_labels // classes_per_task == t)[0]
        te_idx = np.where(test_labels  // classes_per_task == t)[0]
        train_loaders.append(DataLoader(
            TaskData(train_ds, tr_idx, train_labels),
            batch_size=batch_size, shuffle=True,
            num_workers=workers, pin_memory=pin, drop_last=True,
            persistent_workers=workers > 0,
        ))

        test_loaders.append(DataLoader(
            TaskData(test_ds, te_idx, test_labels),
            batch_size=512, num_workers=0, pin_memory=pin,
        ))

    return train_loaders, test_loaders
