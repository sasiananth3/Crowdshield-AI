"""MobileNetV2 density estimation with crop-trained/tiled inference support."""

import hashlib
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

from ml.native import compact_head, native, spatial
from ml.phase3 import density_head
from ml.phase5 import ContextEnsemble


class DensityNet(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        weights = MobileNet_V2_Weights.DEFAULT if pretrained else None
        self.backbone = mobilenet_v2(weights=weights).features[:14]
        self.head = nn.Sequential(
            nn.Conv2d(96, 64, 3, padding=2, dilation=2),
            nn.ReLU(),
            nn.Conv2d(64, 32, 3, padding=2, dilation=2),
            nn.ReLU(),
            nn.Conv2d(32, 1, 1),
            nn.Softplus(),
        )

    def forward(self, x):
        return self.head(self.backbone(x))


def image_tensor(rgb, size=256):
    from PIL import Image

    array = (
        np.asarray(Image.fromarray(rgb).resize((size, size)), dtype=np.float32) / 255.0
    )
    array = (array - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
    return torch.tensor(array.transpose(2, 0, 1), dtype=torch.float32)


def _pad_tile(rgb, tile_size):
    h, w = rgb.shape[:2]
    if h == tile_size and w == tile_size:
        return rgb, h, w
    return (
        np.pad(rgb, ((0, tile_size - h), (0, tile_size - w), (0, 0)), mode="edge"),
        h,
        w,
    )


def predict_with_model(model, bgr, tiled=True, tile_size=256):
    rgb = np.ascontiguousarray(bgr[:, :, ::-1])
    h, w = rgb.shape[:2]
    model.eval()
    with torch.inference_mode():
        if not tiled:
            result = model(image_tensor(rgb).unsqueeze(0))[0, 0].cpu().numpy()
            return {"count": float(result.sum()), "map": result}
        scale = 16
        stitched = np.zeros(
            (max(1, math.ceil(h / scale)), max(1, math.ceil(w / scale))),
            dtype=np.float32,
        )
        for top in range(0, h, tile_size):
            for left in range(0, w, tile_size):
                crop = rgb[
                    top : min(top + tile_size, h), left : min(left + tile_size, w)
                ]
                padded, crop_h, crop_w = _pad_tile(crop, tile_size)
                pred = model(image_tensor(padded).unsqueeze(0))[0, 0].cpu().numpy()
                rows = max(1, min(scale, math.ceil(crop_h * scale / tile_size)))
                cols = max(1, min(scale, math.ceil(crop_w * scale / tile_size)))
                stitched[
                    top // scale : top // scale + rows,
                    left // scale : left // scale + cols,
                ] += pred[:rows, :cols]
        return {"count": float(stitched.sum()), "map": stitched}


def density_count_in_polygon(density_map, polygon):

    h, w = density_map.shape[:2]
    # Sample cell centres so adjacent halves do not share a column.
    boundary = np.asarray(polygon, np.float32)
    rows, cols = np.indices((h, w))
    inside = np.zeros((h, w), bool)
    x, y = (cols + 0.5) / w, (rows + 0.5) / h
    for (ax, ay), (bx, by) in zip(boundary, np.roll(boundary, 1, axis=0)):
        if ay != by:
            inside ^= ((ay > y) != (by > y)) & (
                x < ax + (y - ay) * (bx - ax) / (by - ay)
            )
    return float(density_map[inside].sum())


class DensityEstimator:
    def __init__(self, checkpoint, heads=None, blend=False):
        self.blend = blend
        if blend and not heads:
            raise ValueError("Blending requires native heads")
        self.model = None
        self.metadata = {}
        self.heads = []
        if heads or Path(checkpoint).exists():
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            self.model = DensityNet()
            mode = state.get("metadata", {}).get("inference_mode")
            if mode == "phase5":
                if heads:
                    raise ValueError("Phase 5 already contains its ensemble. Clear CROWDSHIELD_HEADS.")
                self.model.head = ContextEnsemble()
            elif mode == "phase3":
                self.model.head = density_head()
            self.model.load_state_dict(state["state_dict"])
            self.model.eval()
            self.metadata = state.get("metadata", {})
        if heads:
            bundle = torch.load(heads, map_location="cpu", weights_only=True)
            if (
                bundle["sha256"]
                != hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
                or not bundle["heads"]
            ):
                raise ValueError("Native heads require their original frozen backbone")
            architecture = bundle.get("architecture", "compact")
            if architecture not in ("compact", "spatial_v3"):
                raise ValueError("Unsupported head architecture")
            for weights in bundle["heads"]:
                head = (
                    density_head() if architecture == "spatial_v3" else compact_head()
                )
                head.load_state_dict(weights)
                self.heads.append(head.eval())
            self.metadata = {
                "inference_mode": "native_ensemble",
                "blend": blend,
                "architecture": architecture,
            }

    @torch.inference_mode()
    def predict(self, bgr):
        if self.model is None:
            return None
        mode = self.metadata.get("inference_mode")
        if mode in ("native", "native_ensemble", "phase3", "phase5"):
            image = native(bgr[:, :, ::-1])[None]
            features = self.model.backbone(image)
            if self.heads:
                features = features.half().float()
                if self.metadata.get("architecture") == "spatial_v3":
                    maps = [head(features) for head in self.heads]
                else:
                    maps = [spatial(head, features) for head in self.heads]
                density = torch.stack(maps).mean(0)
            else:
                density = self.model.head(features)
            grid = density[0, 0].numpy()
            if self.blend:
                legacy = predict_with_model(self.model, bgr, tiled=False)
                coarse = torch.from_numpy(legacy["map"])[None, None]
                resized = nn.functional.interpolate(
                    coarse, size=grid.shape, mode="bilinear", align_corners=False
                )[0, 0].numpy()
                resized *= legacy["count"] / max(float(resized.sum()), 1e-12)
                grid = (grid + resized) / 2
            result = {"count": float(grid.sum()), "map": grid}
        else:
            result = predict_with_model(self.model, bgr, tiled=mode == "tiled_256")
        result.update(
            {"status": "experimental_trained_density", "metadata": self.metadata}
        )
        return result
