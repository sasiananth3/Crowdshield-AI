"""Multi-scale correction to a three-head spatial density map."""

import torch
from torch import nn
from torch.nn import functional as F

from ml.phase3 import density_head


class ContextEnsemble(nn.Module):
    def __init__(self):
        super().__init__()
        self.heads = nn.ModuleList([density_head() for _ in range(3)])
        self.heads.requires_grad_(False)
        self.project = nn.Sequential(nn.Conv2d(96, 16, 1), nn.SiLU())
        self.correction = nn.Sequential(
            nn.Conv2d(48, 16, 1), nn.SiLU(), nn.Conv2d(16, 1, 1)
        )
        # The initial correction is exactly zero, preserving the warm start.
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)

    def forward(self, features):
        x = features.half().float()
        prior = torch.stack([head(x) for head in self.heads]).mean(0)
        local = self.project(self.heads[0][0](x))
        scales = [local] + [
            F.avg_pool2d(local, k, 1, k // 2, count_include_pad=False) for k in (3, 7)
        ]
        delta = self.correction(torch.cat(scales, 1))
        return prior * (1 + 0.5 * torch.tanh(delta))
