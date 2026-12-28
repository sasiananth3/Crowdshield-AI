"""Runtime estimator wrapper for Phase 4 multi-scale pyramid density models.

Supports both `phase4_pyramid_win` (single-BN aligned s8+s16+s32 pyramid) and
legacy `MultiScaleDensityHead` bundles. Uses CUDA FP16 automatically when an
NVIDIA GPU is active and CPU FP32 otherwise.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ml.native import native
from ml.phase4 import BACKBONE_SPECS, FeaturePyramidExtractor, MultiScaleDensityHead
from ml.phase4_win import Phase4PyramidHead


def _align_pyramid(
    f1: torch.Tensor, f2: torch.Tensor, f3: torch.Tensor, in_channels: int | None = None
) -> torch.Tensor:
    h, w = f2.shape[-2:]
    p1 = F.interpolate(f1.float(), size=(h, w), mode="area") if f1.shape[-2:] != (h, w) else f1.float()
    if in_channels is not None and in_channels == f2.shape[1]:
        return f2.float()
    if in_channels is not None and in_channels == f1.shape[1] + f2.shape[1]:
        return torch.cat([p1, f2.float()], dim=1)
    p3 = (
        F.interpolate(f3.float(), size=(h, w), mode="bilinear", align_corners=False)
        if f3.shape[-2:] != (h, w)
        else f3.float()
    )
    return torch.cat([p1, f2.float(), p3], dim=1)


class Phase4DensityEstimator:
    def __init__(
        self,
        bundle_path: str | Path,
        backbone_name: str | None = None,
        device: str | None = None,
        use_refit: bool = True,
        tta_flip: bool | None = None,
    ):
        bundle_path = Path(bundle_path)
        if not bundle_path.exists():
            raise FileNotFoundError(f"Phase 4 bundle not found: {bundle_path}")
        self.bundle = torch.load(bundle_path, map_location="cpu", weights_only=True)
        self.arch = self.bundle.get("architecture", "multiscale_v4")
        name = self.bundle.get("name", "")
        self.backbone_name = backbone_name or self.bundle.get("backbone") or (
            "mobilenet_v3_large" if "mbv3l" in name else "mobilenet_v2"
        )
        self.config = self.bundle["config"]
        self.tta_flip = bool(self.bundle.get("tta_flip", False) if tta_flip is None else tta_flip)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.use_amp = self.device == "cuda"

        self.backbone = FeaturePyramidExtractor(self.backbone_name, pretrained=True).to(self.device)
        states = (
            self.bundle["heads_400"]
            if (use_refit and self.bundle.get("heads_400"))
            else self.bundle["heads_320"]
        )
        if not states:
            raise ValueError("Phase 4 bundle contains no head checkpoints")

        self.heads = []
        if self.arch == "phase4_pyramid_win":
            in_ch = int(self.bundle["in_channels"])
            for st in states:
                h = Phase4PyramidHead(
                    in_ch=in_ch,
                    mid_ch=int(self.config.get("mid_ch", 64)),
                    use_dilated=bool(self.config.get("use_dilated", False)),
                    use_perspective=bool(self.config.get("use_perspective", False)),
                ).to(self.device)
                h.load_state_dict(st)
                h.eval()
                self.heads.append(h)
        else:
            in_ch = BACKBONE_SPECS[self.backbone_name]["channels"]
            for st in states:
                h = MultiScaleDensityHead(
                    in_channels=in_ch,
                    mid_ch=int(self.config.get("mid_ch", 64)),
                    use_fpn=bool(self.config.get("use_fpn", True)),
                    use_aspp=bool(self.config.get("use_aspp", True)),
                    use_perspective=bool(self.config.get("use_perspective", True)),
                    dropout=0.0,
                    target_scale=int(self.config.get("target_scale", 0)),
                    out_scale=int(self.config.get("out_scale", 0)),
                ).to(self.device)
                h.load_state_dict(st)
                h.eval()
                self.heads.append(h)

        self.metadata = {
            "inference_mode": f"phase4_{self.arch}",
            "backbone": self.backbone_name,
            "num_heads": len(self.heads),
            "tta_flip": self.tta_flip,
            "device": self.device,
            "config": self.config,
        }

    @torch.inference_mode()
    def predict(self, bgr: np.ndarray) -> dict:
        rgb = np.ascontiguousarray(bgr[:, :, ::-1])
        x = native(rgb)[None].to(self.device)
        with torch.amp.autocast("cuda", enabled=self.use_amp):
            f1, f2, f3 = self.backbone(x)
            if self.arch == "phase4_pyramid_win":
                pyr = _align_pyramid(
                    f1, f2, f3, in_channels=int(self.bundle["in_channels"])
                ).to(self.device)
                maps = [head(pyr) for head in self.heads]
                density = torch.stack(maps).mean(dim=0)
                if self.tta_flip:
                    pyr_f = pyr.flip(-1)
                    maps_f = [head(pyr_f).flip(-1) for head in self.heads]
                    density = 0.5 * (density + torch.stack(maps_f).mean(dim=0))
            else:
                maps = [head((f1, f2, f3)) for head in self.heads]
                density = torch.stack(maps).mean(dim=0)
                if self.tta_flip:
                    f_flip = (f1.flip(-1), f2.flip(-1), f3.flip(-1))
                    maps_f = [head(f_flip).flip(-1) for head in self.heads]
                    density = 0.5 * (density + torch.stack(maps_f).mean(dim=0))
        grid = density[0, 0].float().cpu().numpy()
        return {
            "count": float(grid.sum()),
            "map": grid,
            "status": "experimental_trained_density_v4",
            "metadata": self.metadata,
        }
