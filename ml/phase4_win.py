"""Phase 4 winning multi-scale density head (single input BatchNorm2d, no dropout).

Diagnostic experiments proved that a single input BatchNorm2d (normalizing frozen
ImageNet pyramid channels without distorting internal spatial density scale)
combined with multi-scale (s8 + s16 + s32) fusion dramatically outperforms
GroupNorm / multi-BN / Dropout2d variants.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class Phase4PyramidHead(nn.Module):
    """Multi-scale pyramid density head with optional dilated context & perspective."""

    def __init__(
        self,
        in_ch: int,
        mid_ch: int = 64,
        use_dilated: bool = False,
        use_perspective: bool = False,
    ):
        super().__init__()
        self.use_dilated = use_dilated
        self.use_perspective = use_perspective
        self.norm = nn.BatchNorm2d(in_ch)
        self.proj = nn.Sequential(
            nn.Conv2d(in_ch + (2 if use_perspective else 0), mid_ch, 1),
            nn.SiLU(inplace=True),
        )
        if use_dilated:
            b = max(12, mid_ch // 3)
            self.d1 = nn.Conv2d(mid_ch, b, 3, padding=1, dilation=1, padding_mode="replicate")
            self.d2 = nn.Conv2d(mid_ch, b, 3, padding=2, dilation=2, padding_mode="replicate")
            self.d4 = nn.Conv2d(mid_ch, b, 3, padding=4, dilation=4, padding_mode="replicate")
            self.fuse = nn.Sequential(
                nn.Conv2d(b * 3, max(16, mid_ch // 2), 1),
                nn.SiLU(inplace=True),
            )
            out_ch = max(16, mid_ch // 2)
        else:
            self.refine = nn.Sequential(
                nn.Conv2d(mid_ch, max(16, mid_ch // 2), 3, padding=1, padding_mode="replicate"),
                nn.SiLU(inplace=True),
            )
            out_ch = max(16, mid_ch // 2)
        self.out = nn.Sequential(
            nn.Conv2d(out_ch, 1, 1),
            nn.Softplus(),
        )

    def forward(self, x: torch.Tensor, y_coords: torch.Tensor | None = None) -> torch.Tensor:
        x = self.norm(x)
        if self.use_perspective:
            h, w = x.shape[-2:]
            if y_coords is None:
                yy = (
                    torch.linspace(0.0, 1.0, h, device=x.device, dtype=x.dtype)
                    .view(1, 1, h, 1)
                    .expand(x.shape[0], 1, h, w)
                )
            else:
                yy = y_coords.to(device=x.device, dtype=x.dtype)
            x = torch.cat([x, yy, yy.square()], dim=1)
        x = self.proj(x)
        if self.use_dilated:
            x = self.fuse(
                torch.cat(
                    [F.silu(self.d1(x)), F.silu(self.d2(x)), F.silu(self.d4(x))],
                    dim=1,
                )
            )
        else:
            x = self.refine(x)
        return self.out(x)

