"""Phase 4 multi-scale FPN + ASPP + perspective density estimation heads.

Keeps Phase 3 (`ml/phase3.py`) untouched so the existing model remains the
exact baseline for controlled ablations.
"""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


BACKBONE_SPECS = {
    "mobilenet_v2": {
        "channels": (32, 96, 320),
        "strides": (8, 16, 32),
        "out_stride": 8,
    },
    "mobilenet_v3_large": {
        "channels": (40, 112, 960),
        "strides": (8, 16, 32),
        "out_stride": 8,
    },
    "convnext_tiny": {
        "channels": (192, 384, 768),
        "strides": (8, 16, 32),
        "out_stride": 8,
    },
    "vgg16_bn": {
        "channels": (256, 512, 512),
        "strides": (4, 8, 16),
        "out_stride": 8,
    },
}


class FeaturePyramidExtractor(nn.Module):
    """Frozen multi-scale backbone wrapper returning (low, mid, high) maps."""

    def __init__(self, name: str, pretrained: bool = True):
        super().__init__()
        if name not in BACKBONE_SPECS:
            raise ValueError(f"Unsupported backbone: {name}")
        self.name = name
        self.spec = BACKBONE_SPECS[name]
        from torchvision import models

        if name == "mobilenet_v2":
            w = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
            feats = models.mobilenet_v2(weights=w).features
            self.stages = nn.ModuleList([feats[:7], feats[7:14], feats[14:18]])
        elif name == "mobilenet_v3_large":
            w = models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
            feats = models.mobilenet_v3_large(weights=w).features
            self.stages = nn.ModuleList([feats[:7], feats[7:13], feats[13:]])
        elif name == "convnext_tiny":
            w = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
            feats = models.convnext_tiny(weights=w).features
            self.stages = nn.ModuleList([feats[:4], feats[4:6], feats[6:]])
        elif name == "vgg16_bn":
            w = models.VGG16_BN_Weights.DEFAULT if pretrained else None
            feats = models.vgg16_bn(weights=w).features
            # conv3_3 (stride 4), conv4_3 (stride 8), conv5_3 (stride 16)
            self.stages = nn.ModuleList([feats[:23], feats[23:33], feats[33:43]])
        self.eval()
        self.requires_grad_(False)

    @torch.inference_mode()
    def forward(self, x: torch.Tensor):
        f1 = self.stages[0](x)
        f2 = self.stages[1](f1)
        f3 = self.stages[2](f2)
        return f1, f2, f3


class ASPPBlock(nn.Module):
    """Compact Atrous Spatial Pyramid Pooling with BatchNorm for stable density regression."""

    def __init__(self, in_ch: int, out_ch: int, rates=(2, 4, 8), dropout: float = 0.0):
        super().__init__()
        branch_ch = max(16, out_ch // (len(rates) + 2))
        self.b1 = nn.Sequential(
            nn.Conv2d(in_ch, branch_ch, 1, bias=False),
            nn.BatchNorm2d(branch_ch),
            nn.SiLU(inplace=True),
        )
        self.dilated = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(
                        in_ch,
                        branch_ch,
                        3,
                        padding=r,
                        dilation=r,
                        padding_mode="replicate",
                        bias=False,
                    ),
                    nn.BatchNorm2d(branch_ch),
                    nn.SiLU(inplace=True),
                )
                for r in rates
            ]
        )
        self.pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_ch, branch_ch, 1, bias=False),
            nn.SiLU(inplace=True),
        )
        total = branch_ch * (len(rates) + 2)
        self.proj = nn.Sequential(
            nn.Conv2d(total, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        gp = F.interpolate(self.pool(x), size=(h, w), mode="bilinear", align_corners=False)
        feats = [self.b1(x), *[m(x) for m in self.dilated], gp]
        return self.proj(torch.cat(feats, dim=1))


class MultiScaleDensityHead(nn.Module):
    """Configurable FPN + ASPP + perspective density head with per-scale BatchNorm2d."""

    def __init__(
        self,
        in_channels: tuple[int, int, int],
        mid_ch: int = 64,
        use_fpn: bool = True,
        use_aspp: bool = True,
        use_perspective: bool = True,
        dropout: float = 0.0,
        target_scale: int = 0,
        out_scale: int = 0,
    ):
        super().__init__()
        self.use_fpn = use_fpn
        self.use_aspp = use_aspp
        self.use_perspective = use_perspective
        self.target_scale = target_scale
        self.out_scale = out_scale  # 0 = stride-8 (f1 size), 1 = stride-16 (f2 size)

        c1, c2, c3 = in_channels
        if use_fpn:
            self.lat1 = nn.Sequential(
                nn.BatchNorm2d(c1),
                nn.Conv2d(c1, mid_ch, 1, bias=False),
                nn.SiLU(inplace=True),
            )
            self.lat2 = nn.Sequential(
                nn.BatchNorm2d(c2),
                nn.Conv2d(c2, mid_ch, 1, bias=False),
                nn.SiLU(inplace=True),
            )
            self.lat3 = nn.Sequential(
                nn.BatchNorm2d(c3),
                nn.Conv2d(c3, mid_ch, 1, bias=False),
                nn.SiLU(inplace=True),
            )
            fuse_in = mid_ch * 3
        else:
            in_single = in_channels[target_scale]
            self.lat_single = nn.Sequential(
                nn.BatchNorm2d(in_single),
                nn.Conv2d(in_single, mid_ch, 1, bias=False),
                nn.SiLU(inplace=True),
            )
            fuse_in = mid_ch

        if use_perspective:
            fuse_in += 2  # normalized y and y^2 coordinates

        self.fuse = nn.Sequential(
            nn.Conv2d(fuse_in, mid_ch, 3, padding=1, padding_mode="replicate", bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.SiLU(inplace=True),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
        )
        self.context = (
            ASPPBlock(mid_ch, mid_ch, rates=(2, 4, 8), dropout=dropout)
            if use_aspp
            else nn.Identity()
        )
        self.pred = nn.Sequential(
            nn.Conv2d(mid_ch, max(16, mid_ch // 2), 3, padding=1, padding_mode="replicate"),
            nn.SiLU(inplace=True),
            nn.Conv2d(max(16, mid_ch // 2), 1, 1),
            nn.Softplus(),
        )

    def forward(
        self,
        features: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        y_coords: torch.Tensor | None = None,
    ) -> torch.Tensor:
        f1, f2, f3 = features
        if self.use_fpn:
            ref = f2 if self.out_scale == 1 else f1
            h, w = ref.shape[-2:]
            p1 = self.lat1(f1)
            if p1.shape[-2:] != (h, w):
                p1 = F.interpolate(p1, size=(h, w), mode="bilinear", align_corners=False)
            p2 = self.lat2(f2)
            if p2.shape[-2:] != (h, w):
                p2 = F.interpolate(p2, size=(h, w), mode="bilinear", align_corners=False)
            p3 = self.lat3(f3)
            if p3.shape[-2:] != (h, w):
                p3 = F.interpolate(p3, size=(h, w), mode="bilinear", align_corners=False)
            x = torch.cat([p1, p2, p3], dim=1)
        else:
            sel = (f1, f2, f3)[self.target_scale]
            h, w = sel.shape[-2:]
            x = self.lat_single(sel)

        if self.use_perspective:
            if y_coords is None:
                yy = torch.linspace(0.0, 1.0, h, device=x.device, dtype=x.dtype)
                yy = yy.view(1, 1, h, 1).expand(x.shape[0], 1, h, w)
            else:
                yy = y_coords.to(device=x.device, dtype=x.dtype)
                if yy.shape[-2:] != (h, w):
                    yy = F.interpolate(yy, size=(h, w), mode="bilinear", align_corners=False)
            x = torch.cat([x, yy, yy.square()], dim=1)

        x = self.fuse(x)
        x = x + self.context(x) if self.use_aspp else self.context(x)
        return self.pred(x)


def multiscale_density_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    count_weight: float = 0.05,
    region_weight: float = 0.05,
) -> torch.Tensor:
    """Spatial MSE + global & multi-scale region count L1 consistency loss.

    Args:
        pred: (B, 1, H, W) or (B, H, W) predicted density map
        target: matching ground-truth density map
    """
    if pred.ndim == 4:
        pred = pred.squeeze(1)
    if target.ndim == 4:
        target = target.squeeze(1)
    diff = pred - target
    mse = diff.square().mean()
    # Normalized global count MAE aligned directly with evaluation MAE
    global_l1 = diff.mean(dim=(1, 2)).abs().mean()
    if region_weight <= 0:
        return mse + count_weight * global_l1
    # Multi-scale pooled region count errors (2x2 and 4x4 grid regions)
    r2 = F.adaptive_avg_pool2d(diff.unsqueeze(1), (2, 2)).abs().mean()
    r4 = F.adaptive_avg_pool2d(diff.unsqueeze(1), (4, 4)).abs().mean()
    return mse + count_weight * global_l1 + region_weight * 0.5 * (r2 + r4)

