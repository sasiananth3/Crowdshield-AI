"""Re-evaluate frozen models without using test scores for selection."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from training.evaluate_density_v2 import discover, read_data, scores
from ml.phase4_estimator import Phase4DensityEstimator
from ml.density import DensityEstimator


def audit(rows, model):
    truth, predicted = [], []
    for _, rgb, pts in rows:
        result = model.predict(rgb[:, :, ::-1].copy())
        if not np.isclose(result["map"].sum(), result["count"], atol=0.01):
            raise ValueError("Density map does not conserve count")
        truth.append(len(pts))
        predicted.append(result["count"])
    err = np.asarray(predicted) - truth
    rng = np.random.default_rng(42)
    boot = rng.choice(err, (2000, len(err)))
    return {
        **scores(truth, predicted),
        "image_bootstrap_95": {
            k: np.quantile(v, [0.025, 0.975]).tolist()
            for k, v in {
                "mae": abs(boot).mean(1),
                "rmse": np.sqrt((boot**2).mean(1)),
            }.items()
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/raw/ShanghaiTech"))
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("models/phase4/mbv2_fpn_448ch.pt")
    )
    parser.add_argument("--original", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    rows = read_data(discover(args.data) / "test_data")
    if len(rows) != 316:
        raise ValueError("Expected 316 official Part B test images")
    ckpt = Path("models/density.pt") if args.original else args.checkpoint
    model = (DensityEstimator if args.original else Phase4DensityEstimator)(ckpt)
    print(
        json.dumps(
            dict(
                dataset="ShanghaiTech B, reused official test",
                checkpoint=str(ckpt),
                sha256=hashlib.sha256(ckpt.read_bytes()).hexdigest(),
                torch=torch.__version__,
                **audit(rows, model),
            ),
            indent=2,
        )
    )
