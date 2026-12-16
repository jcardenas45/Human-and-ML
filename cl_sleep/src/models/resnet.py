"""
ResNet-18 adapted to 32x32 inputs (CIFAR variant).

Differences vs the ImageNet version:
- 3x3 stride-1 stem instead of 7x7 stride-2 (so the input is not shrunk too
  early).
- No maxpool after the stem.

The head keeps `num_classes` outputs so the model can be reused across tasks;
during training we only compute the loss on the logits of the classes seen
so far (growing-head trick).

"""

import torchvision
import torch.nn as nn

def make_resnet18(num_classes: int = 10) -> nn.Module:

    m = torchvision.models.resnet18(weights=None, num_classes=num_classes)
    m.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    m.maxpool = nn.Identity()
    return m


def build_model(cfg_model: dict) -> nn.Module:

    """
    Dispatcher used by the runner. Add more architectures here as new
    `elif cfg_model['arch'] == '...':` branches without touching the runner.
    """

    arch = cfg_model["arch"]

    if arch == "resnet18_cifar":

        return make_resnet18(num_classes=cfg_model["num_classes"])

    raise ValueError(f"Unknown architecture: {arch}")
