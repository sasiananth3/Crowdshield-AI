"""Train the ShanghaiTech Part B density model with crop augmentation.

Phase-2 accuracy improvements:
- all official 400 Part-B training images participate in optimization;
- random 256x256 crops preserve local spatial detail;
- horizontal flip and color jitter improve appearance robustness;
- cosine LR decay is used for a 200-epoch default run;
- the official 316-image test split is never used for model selection.

Example: python -m training.train_density_v2 --epochs 200 --threads 4
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance
from scipy.io import loadmat
from scipy.ndimage import gaussian_filter
from torch import nn

from ml.density import DensityNet, image_tensor
from ml.native import native

ROOT = Path(__file__).resolve().parents[1]


def discover(root):
    matches = [p for p in root.rglob("train_data") if "part_b" in str(p).lower()]
    if not matches:
        raise FileNotFoundError(
            "Download ShanghaiTech Part B with scripts/download_data.py first"
        )
    return matches[0].parent


def read_data(directory):
    samples = []
    for path in sorted((directory / "images").glob("*.jpg")):
        rgb = np.array(Image.open(path).convert("RGB"))
        points = loadmat(directory / "ground_truth" / ("GT_" + path.stem + ".mat"))[
            "image_info"
        ][0, 0][0, 0][0]
        samples.append((path.name, rgb, np.asarray(points, dtype=np.float32)))
    if not samples:
        raise ValueError("No labelled images found")
    return samples


def crop_sample(rgb, points, rng, size=256, augment=True):
    h, w = rgb.shape[:2]
    if augment:
        factor = rng.uniform(0.9, 1.1)
        width, height = round(w * factor), round(h * factor)
        rgb = np.asarray(Image.fromarray(rgb).resize((width, height)))
        points = points * np.array([width / w, height / h])
        h, w = height, width
    if h < size or w < size:
        pad_h, pad_w = max(0, size - h), max(0, size - w)
        rgb = np.pad(rgb, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
        h, w = rgb.shape[:2]
    top = int(rng.integers(0, h - size + 1))
    left = int(rng.integers(0, w - size + 1))
    crop = rgb[top : top + size, left : left + size]
    pts = points[
        (points[:, 0] >= left)
        & (points[:, 0] < left + size)
        & (points[:, 1] >= top)
        & (points[:, 1] < top + size)
    ].copy()
    if len(pts):
        pts[:, 0] -= left
        pts[:, 1] -= top
    if augment and rng.random() < 0.5:
        crop = crop[:, ::-1].copy()
        if len(pts):
            pts[:, 0] = size - 1 - pts[:, 0]
    image = Image.fromarray(crop)
    if augment:
        image = ImageEnhance.Brightness(image).enhance(float(rng.uniform(0.7, 1.3)))
        image = ImageEnhance.Contrast(image).enhance(float(rng.uniform(0.7, 1.3)))
        image = ImageEnhance.Color(image).enhance(float(rng.uniform(0.8, 1.2)))
    rgb = np.asarray(image, dtype=np.uint8)
    density = np.zeros((16, 16), dtype=np.float32)
    for x, y in pts:
        density[
            min(15, max(0, int(y * 16 / size))), min(15, max(0, int(x * 16 / size)))
        ] += 1
    density = gaussian_filter(density, 0.7, mode="reflect")
    if density.sum() > 0:
        density *= len(pts) / density.sum()
    return image_tensor(rgb), torch.from_numpy(density).unsqueeze(0), len(pts)


def metrics(truth, prediction):
    error = np.asarray(prediction) - np.asarray(truth)
    return {
        "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt((error**2).mean())),
    }


def fit(rows, validation, args, stop):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    net = DensityNet(pretrained=True).to(args.device)
    nn.init.constant_(net.head[-2].bias, -3.8)
    optimizer = torch.optim.Adam(
        [
            {"params": net.backbone.parameters(), "lr": args.lr / 10},
            {"params": net.head.parameters(), "lr": args.lr},
        ]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-7
    )
    best = float("inf")
    chosen = 0
    for epoch in range(1, stop + 1):
        net.train()
        indices = rng.permutation(len(rows))
        for i in range(0, len(rows), args.batch_size):
            batch = [
                crop_sample(*rows[j][1:], rng) for j in indices[i : i + args.batch_size]
            ]
            images, target = [
                torch.stack(v).to(args.device) for v in list(zip(*batch))[:2]
            ]
            diff = net(images) - target
            loss = diff.square().mean() + 0.1 * diff.mean((1, 2, 3)).abs().mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            optimizer.step()
        scheduler.step()
        if validation:
            net.eval()
            with torch.inference_mode():
                errors = [
                    abs(net(native(rgb)[None].to(args.device)).sum().item() - len(pts))
                    for _, rgb, pts in validation
                ]
            mae = float(np.mean(errors))
            print(epoch, mae, flush=True)
            if mae < best:
                chosen, best = epoch, mae
            if epoch - chosen >= args.patience:
                break
    return net, chosen, best


def run(args):
    torch.set_num_threads(args.threads)
    rows = read_data(discover(args.data) / "train_data")
    if len(rows) != 400:
        raise ValueError("Expected 400 training images")
    order = np.random.default_rng(42).permutation(400)
    _, epochs, mae = fit(
        [rows[i] for i in order[80:]], [rows[i] for i in order[:80]], args, args.epochs
    )
    if not epochs:
        raise ValueError("No finite validation error")
    net, _, _ = fit(rows, [], args, epochs)
    meta = dict(
        seed=args.seed,
        epochs=epochs,
        inference_mode="native",
        validation_mae=mae,
        train_images=400,
    )
    args.output.parent.mkdir(exist_ok=True, parents=True)
    torch.save(dict(state_dict=net.cpu().state_dict(), metadata=meta), args.output)
    print(json.dumps(meta))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=ROOT / "data/raw/ShanghaiTech")
    p.add_argument("--output", type=Path, default=ROOT / "models/density_candidate.pt")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--patience", type=int, default=25)
    p.add_argument("--lr", type=float, default=0.0005)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=8)
    run(p.parse_args())
