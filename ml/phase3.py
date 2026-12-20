"""Density prediction from stride-16 MobileNetV2 feature maps."""

from torch import nn


def density_head():
    return nn.Sequential(
        nn.BatchNorm2d(96),
        nn.Conv2d(96, 48, 1),
        nn.SiLU(),
        nn.Conv2d(48, 24, 3, padding=1, padding_mode="replicate"),
        nn.SiLU(),
        nn.Conv2d(24, 1, 1),
        nn.Softplus(),
    )
