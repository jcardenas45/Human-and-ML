"""
CIFAR-10 loading with standard per-channel normalization.

Returns the raw torchvision datasets plus the numpy label arrays. Task
splitting and label remapping are handled in `task_split.py`, which keeps
this file dataset-specific but task-agnostic.

"""
import numpy as np
import torchvision
import torchvision.transforms as T

# Standard CIFAR-10 per-channel mean/std; used to zero-center the inputs.

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)


def get_cifar10(data_dir: str):

    """
    Download (if needed) CIFAR-10 and return
    (train_ds, train_targets, test_ds, test_targets).

    Train uses random crop + horizontal flip augmentation.
    Test uses deterministic transforms only.

    """

    train_tf = T.Compose([
        T.RandomCrop(32, padding=4),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])
    test_tf = T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])
    tr = torchvision.datasets.CIFAR10(data_dir, train=True,  download=True, transform=train_tf)
    te = torchvision.datasets.CIFAR10(data_dir, train=False, download=True, transform=test_tf)
    return tr, np.array(tr.targets), te, np.array(te.targets)
