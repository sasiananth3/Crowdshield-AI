"""Full-frame input and a compact head for CPU experiments."""

import torch
from torch import nn


def native(rgb):
    image = torch.from_numpy(rgb.copy()).float() / 255
    return (
        (image - torch.tensor([0.485, 0.456, 0.406]))
        / torch.tensor([0.229, 0.224, 0.225])
    ).permute(2, 0, 1)


def compact_head():
    return nn.Sequential(nn.Linear(96, 48), nn.ReLU(), nn.Linear(48, 1), nn.Softplus())


def spatial(head, x):
    return head(x.movedim(1, -1)).movedim(-1, 1)
