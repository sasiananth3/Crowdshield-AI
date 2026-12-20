"""Evaluate the deployed preprocessing and report fixed count strata."""

import argparse
import json
from pathlib import Path

import numpy as np

from ml.density import DensityEstimator
from training.train_density_v2 import discover, read_data


def scores(y, p):
    y, p = np.asarray(y), np.asarray(p)
    if y.shape != p.shape or not y.size or not np.isfinite(p).all():
        raise ValueError("Require aligned, finite predictions")

    def metrics(e):
        return (
            dict(
                n=len(e),
                mae=float(np.abs(e).mean()),
                rmse=float(np.sqrt(np.mean(e**2))),
            )
            if len(e)
            else None
        )

    bins = [0, 50, 100, 150, 200, np.inf]
    return dict(
        **metrics(p - y),
        by_count={
            f"{a}-{b}": metrics((p - y)[(a <= y) & (y < b)])
            for a, b in zip(bins, bins[1:])
        },
    )


def evaluate(model, rows):
    return scores(
        [len(pts) for _, _, pts in rows],
        [model.predict(rgb[:, :, ::-1])["count"] for _, rgb, _ in rows],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/raw/ShanghaiTech"))
    p.add_argument("--checkpoint", default="models/density.pt")
    p.add_argument("--heads", type=Path)
    p.add_argument("--blend", action="store_true")
    args = p.parse_args()
    rows = read_data(discover(args.data) / "test_data")
    if len(rows) != 316:
        raise ValueError("Require all 316 Part B test images")
    print(
        json.dumps(
            evaluate(DensityEstimator(args.checkpoint, args.heads, args.blend), rows),
            indent=2,
        )
    )
