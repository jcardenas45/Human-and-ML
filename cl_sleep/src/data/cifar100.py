#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Dec 15 18:59:40 2026

@author: jcardenas
"""

"""
CIFAR-100 subset for the REM (dreaming) phase.

This file builds a DataLoader over a curated subset of 50 CIFAR-100
classes that have no semantic overlap with CIFAR-10. The point is to
expose the network to visually novel inputs during REM without providing
information about the continual-learning classes it will be evaluated on.

Dream labels are REMAPPED so they do NOT collide with CIFAR-10 labels:
each of the 50 dream classes ends up at head position `n_cl_classes + i`
for i in [0, 50). The classifier head therefore needs at least
`n_cl_classes + 50` outputs (e.g. 10 + 50 = 60 for this setup).

The ten superclasses chosen for the subset are:
    flowers, food containers, fruit and vegetables,
    household electrical devices, household furniture,
    large man-made outdoor things, large natural outdoor scenes,
    people, trees, insects.

Image transforms match those used for CIFAR-10 (random crop + horizontal
flip + CIFAR-10 normalization) so that the normalization statistics are
consistent with the rest of the pipeline.
"""

import numpy as np
import torchvision
import torchvision.transforms as T

from typing import Dict, List
from torch.utils.data import DataLoader, Dataset


# Standard CIFAR-10 per-channel mean/std, reused so dream inputs follow
# the same normalization as the CL stream.
MEAN = (0.4914, 0.4822, 0.4465)
STD  = (0.2470, 0.2435, 0.2616)


# Fifty CIFAR-100 class indices with no semantic overlap with CIFAR-10.
# Grouped here by superclass only for readability; order inside
# DREAM_CLASSES is what defines the remapped label of each class.
DREAM_CLASSES: List[int] = (
    # flowers: orchid, poppy, rose, sunflower, tulip
    [54, 62, 70, 82, 92]
    # food containers: bottle, bowl, can, cup, plate
    + [9, 10, 16, 28, 61]
    # fruit and vegetables: apple, mushroom, orange, pear, sweet_pepper
    + [0, 51, 53, 57, 83]
    # household electrical devices: clock, keyboard, lamp, telephone, television
    + [22, 39, 40, 86, 87]
    # household furniture: bed, chair, couch, table, wardrobe
    + [5, 20, 25, 84, 94]
    # large man-made outdoor things: bridge, castle, house, road, skyscraper
    + [12, 17, 37, 68, 76]
    # large natural outdoor scenes: cloud, forest, mountain, plain, sea
    + [23, 33, 49, 60, 71]
    # people: baby, boy, girl, man, woman
    + [2, 11, 35, 46, 98]
    # trees: maple_tree, oak_tree, palm_tree, pine_tree, willow_tree
    + [47, 52, 56, 59, 96]
    # insects: bee, beetle, butterfly, caterpillar, cockroach
    + [6, 7, 14, 18, 24]
)


class DreamDataset(Dataset):

    """
    Wraps a CIFAR-100 dataset, keeps only the samples whose class is in
    `DREAM_CLASSES`, and remaps labels so they live ABOVE the CL
    classes.

    If class c appears at position i in DREAM_CLASSES, its remapped
    label is `n_cl_classes + i`. For CIFAR-10 with n_cl_classes=10,
    dream labels end up in [10, 60).
    """

    def __init__(self, base: Dataset, idx: np.ndarray, label_map: Dict[int, int]):
        self.base = base
        self.idx = idx
        self.label_map = label_map

    def __len__(self) -> int:
        return len(self.idx)

    def __getitem__(self, i: int):
        j = int(self.idx[i])
        x, y = self.base[j]
        return x, int(self.label_map[y])


def get_dream_loader(

    data_dir: str,
    n_cl_classes: int,
    batch_size: int,
    workers: int,
    pin: bool,
) -> DataLoader:

    """
    Build the DataLoader used for REM dreaming.

    - Downloads CIFAR-100 to `data_dir` on first call.
    - Keeps only samples whose class is in `DREAM_CLASSES` (50 classes,
      ~500 samples each, so ~25,000 images total).
    - Remaps labels into [n_cl_classes, n_cl_classes + 50).
    - Applies the same train-time transforms as CIFAR-10 (random crop +
      horizontal flip + normalization).
    - Shuffles each epoch, drops the last partial batch, uses persistent
      workers when `workers > 0`.
    """

    train_tf = T.Compose([
        T.RandomCrop(32, padding=4),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])
    ds = torchvision.datasets.CIFAR100(
        data_dir, train=True, download=True, transform=train_tf
    )

    targets = np.array(ds.targets)
    mask = np.isin(targets, DREAM_CLASSES)
    idx = np.where(mask)[0]

    # CIFAR-100 class label -> head position (offset by n_cl_classes).
    label_map = {c: n_cl_classes + i for i, c in enumerate(DREAM_CLASSES)}

    dream_ds = DreamDataset(ds, idx, label_map)

    return DataLoader(
        dream_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=pin,
        drop_last=True,
        persistent_workers=workers > 0,
    )