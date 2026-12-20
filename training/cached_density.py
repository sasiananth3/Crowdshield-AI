"""CPU alternative: cache full-resolution frozen ImageNet features on disk."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.io import loadmat
from scipy.ndimage import gaussian_filter

from ml.density import DensityNet
from ml.native import compact_head, native
from training.train_density_v2 import discover


def samples(split):
    directory = discover(Path("data/raw/ShanghaiTech")) / split
    files = sorted((directory / "images").glob("*.jpg"))
    assert len(files) == (400 if split == "train_data" else 316)
    for path in files:
        points = loadmat(directory / "ground_truth" / ("GT_" + path.stem + ".mat"))[
            "image_info"
        ][0, 0][0, 0][0]
        yield np.array(Image.open(path).convert("RGB")), points


@torch.no_grad()
def cache(split):
    model = DensityNet()
    model.load_state_dict(
        torch.load("models/density.pt", map_location="cpu", weights_only=True)[
            "state_dict"
        ]
    )
    model.eval()
    out = Path("runtime") / split
    out.mkdir(parents=True, exist_ok=True)
    for i, (rgb, pts) in enumerate(samples(split)):
        features = model.backbone(native(rgb)[None])[0]
        h, w = features.shape[1:]
        grid = np.zeros((h, w), np.float32)
        x, y = (pts.T / 16).astype(int)
        np.add.at(grid, (y.clip(0, h - 1), x.clip(0, w - 1)), 1)
        np.savez(
            out / f"{i}.npz",
            x=features.half().numpy(),
            y=gaussian_filter(grid, 0.7),
            count=len(pts),
        )
        if i % 50 == 0:
            print(split, i, flush=True)


def load(split, n):
    xx = torch.empty(n, 48, 64, 96, dtype=torch.float16)
    yy = torch.empty(n, 48, 64)
    counts = []
    for i in range(n):
        with np.load(Path("runtime") / split / f"{i}.npz") as z:
            xx[i] = torch.from_numpy(z["x"]).permute(1, 2, 0)
            yy[i] = torch.from_numpy(z["y"])
            counts.append(int(z["count"]))
    return xx, yy, np.array(counts)


@torch.no_grad()
def predict(model, x, ids):
    return np.concatenate(
        [
            model(x[idx].float()).sum((1, 2, 3)).numpy()
            for idx in np.array_split(ids, max(1, len(ids) // 16))
        ]
    )


def fit(data, ids, validation, seed, epochs=200):
    x, y, counts = data
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = compact_head()
    torch.nn.init.constant_(model[2].bias, -3.8)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    best = float("inf")
    best_epoch = 0
    for epoch in range(1, epochs + 1):
        for batch in np.array_split(rng.permutation(ids), len(ids) // 32):
            # Random 256px patches in stride-16 feature space.
            r = rng.integers(0, 33, (len(batch), 1, 1)) + np.arange(16)[None, :, None]
            c = rng.integers(0, 49, (len(batch), 1, 1)) + np.arange(16)
            idx = (batch[:, None, None], r, c)
            pred = model(x[idx].float()).squeeze(-1)
            diff = pred - y[idx]
            loss = diff.square().mean() + 0.1 * diff.mean((1, 2)).abs().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if validation is not None and epoch % 5 == 0:
            mae = float(
                np.abs(predict(model, x, validation) - counts[validation]).mean()
            )
            print(seed, epoch, mae, flush=True)
            if mae < best:
                best, best_epoch = mae, epoch
            elif epoch - best_epoch >= 25:
                break
    return model, best_epoch, best


def train():
    import json

    data = load("train_data", 400)
    order = np.random.default_rng(42).permutation(400)
    for seed in (42, 43, 44):
        _, epoch, mae = fit(data, order[80:], order[:80], seed)
        model, _, _ = fit(data, np.arange(400), None, seed, epoch)
        record = dict(
            seed=seed,
            epochs=epoch,
            validation_mae=mae,
            head={k: v.tolist() for k, v in model.state_dict().items()},
        )
        Path(f"runtime/head-{seed}.json").write_text(json.dumps(record))
        print("refit", seed, epoch, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    cache("train_data")
    train()
    cache("test_data")
