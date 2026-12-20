"""Cache inputs to the last residual block. Read only the official training or evaluation partition requested."""

import argparse
import hashlib
import io
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.io import loadmat
from scipy.ndimage import gaussian_filter

from ml.density import DensityEstimator
from ml.native import native

ARCHIVE = Path("data/raw/ShanghaiTech.zip")
ROOT = Path("runtime/phase5")
BASE = Path("models/density.pt")
SPLITS = {
    "train": ("part_B_final/train_data", 400),
    "test": ("part_B_final/test_data", 316),
    "external": ("part_A_final/test_data", 182),
}


def samples(split):
    prefix, n = SPLITS[split]
    with zipfile.ZipFile(ARCHIVE) as z:
        paths = sorted(
            s
            for s in z.namelist()
            if s.startswith(prefix + "/images/") and s.endswith(".jpg")
        )
        if len(paths) != n:
            raise ValueError(f"Expected {n} images in {prefix}")
        for path in paths:
            name = Path(path).stem
            gt = f"{prefix}/ground_truth/GT_{name}.mat"
            pts = loadmat(io.BytesIO(z.read(gt)))["image_info"][0, 0][0, 0][0]
            with Image.open(io.BytesIO(z.read(path))) as image:
                yield name, np.asarray(image.convert("RGB")), pts


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@torch.inference_mode()
def cache(split):
    out = ROOT / split
    out.mkdir(exist_ok=True, parents=True)
    marker = out / "complete"
    marker.unlink(missing_ok=True)
    backbone = DensityEstimator(BASE).model.backbone[:-1].eval()
    for i, (name, rgb, pts) in enumerate(samples(split)):
        x = backbone(native(rgb)[None])[0]
        data = {"x": x.numpy(), "count": len(pts), "name": name}
        if split == "train":
            h, w = x.shape[-2:]
            grid = np.zeros((h, w), np.float32)
            col, row = (pts.T / 16).astype(int)
            np.add.at(grid, (row.clip(0, h - 1), col.clip(0, w - 1)), 1)
            data["y"] = gaussian_filter(grid, 0.7)
        np.savez(out / f"{i}.npz", **data)
        if i % 25 == 0:
            print(split, i, flush=True)
    marker.write_text(checksum(BASE))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=SPLITS)
    torch.set_num_threads(1)
    cache(parser.parse_args().split)
