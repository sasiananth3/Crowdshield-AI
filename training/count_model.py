"""Part B point supervision and trainable stride-8 MobileNetV2 pyramid."""
import random

import numpy as np
from PIL import Image
from scipy.io import loadmat
from scipy.ndimage import gaussian_filter
import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models, transforms

normalize = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([.485, .456, .406], [.229, .224, .225])])
colour = transforms.ColorJitter(.1, .1, .08, .02)


def records(root, split="train_data"):
    folder = root / split
    n = {"train_data": 400, "test_data": 316}[split]
    paths = sorted((folder / "images").glob("*.jpg"))
    if {p.stem for p in paths} != {f"IMG_{i}" for i in range(1, n + 1)}:
        raise ValueError(f"Expected all {n} Part B images in {folder}")
    result = []
    for path in paths:
        mat = loadmat(folder / "ground_truth" / f"GT_{path.stem}.mat")
        points, count = mat["image_info"][0, 0][0, 0]
        if points.shape != (int(count.item()), 2) or not np.isfinite(points).all():
            raise ValueError(str(path))
        result.append((path, points.astype(float)))
    return result


def density(points, width, height):
    grid = np.zeros((height // 8, width // 8), dtype=np.float64)
    x, y = (points // 8).astype(int).T
    np.add.at(grid, (y, x), 1)
    grid = gaussian_filter(grid, .9, mode="reflect").astype("float32")
    if not np.isclose(grid.sum(dtype=float), len(points), atol=1e-5, rtol=1e-6):
        raise ValueError("Density mass changed")
    return torch.from_numpy(grid[None])


def crop(image, points, left, top, side, flip, size=384):
    # Clip source outliers only. Exclude cropped-out points before rescaling.
    xy = np.clip(points, 0, np.asarray(image.size) - 1e-6) - [left, top]
    xy = xy[((xy >= 0) & (xy < side)).all(1)]
    n = len(xy)
    xy *= size / side
    tile = image.crop((left, top, left + side, top + side)).resize(
        (size, size), Image.Resampling.BILINEAR)
    if flip:
        tile = tile.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        xy[:, 0] = np.maximum(0, size - 1e-7 - xy[:, 0])
    target = density(xy, size, size)
    if abs(target.double().sum().item() - n) > 1e-4:
        raise ValueError("Invalid transformed count")
    return tile, target


class Patches(torch.utils.data.Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        path, points = self.rows[index]
        with Image.open(path) as image:
            side = round(384 / random.uniform(.8, 1.2))
            tile, target = crop(image.convert("RGB"), points,
                                random.randint(0, image.width - side),
                                random.randint(0, image.height - side),
                                side, random.random() < .5)
        return normalize(colour(tile)), target


class Counter(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        layers = models.mobilenet_v2(weights=weights).features
        self.backbone = nn.ModuleList([layers[:7], layers[7:14], layers[14:18]])
        self.head = nn.Sequential(
            nn.Conv2d(448, 64, 1), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.Conv2d(64, 48, 3, padding=1), nn.SiLU(), nn.Conv2d(48, 1, 1))
        nn.init.constant_(self.head[-1].bias, -4.5)

    def forward(self, x):
        a = self.backbone[0](x)
        b = self.backbone[1](a)
        c = self.backbone[2](b)
        parts = [a] + [F.interpolate(z, size=a.shape[-2:], mode="bilinear",
                                     align_corners=False) for z in (b, c)]
        return F.softplus(self.head(torch.cat(parts, 1)))


def objective(pred, target):
    delta = pred - target
    return delta.square().sum((1, 2, 3)).mean() + .05 * delta.sum((1, 2, 3)).abs().mean()


@torch.inference_mode()
def predict(model, image, device):
    model.eval()
    counts = []
    for scale in (.8, 1., 1.2):
        shape = tuple(round(d * scale / 8) * 8 for d in image.size)
        x = normalize(image.resize(shape, Image.Resampling.BILINEAR))[None].to(device)
        for view in (x, x.flip(-1)):
            counts.append(model(view).sum().item())
    return float(np.mean(counts))
