"""Zero-shot cross-camera crowd counting check on CUHK Mall dataset.

Evaluates models trained ONLY on ShanghaiTech Part B against a deterministic
subset of 100 evenly spaced CUHK Mall frames (640x480, completely different
camera geometry and lighting, real manual head-point annotations).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.io import loadmat

from ml.density import DensityEstimator
from ml.phase4_estimator import Phase4DensityEstimator


def evaluate_estimator(name: str, est, frames: list[tuple[Path, float]]) -> dict:
    truth, preds, lats = [], [], []
    for path, gt_count in frames:
        bgr = cv2.imread(str(path))
        if bgr is None:
            raise ValueError(f"Unreadable Mall frame {path}")
        t0 = time.perf_counter()
        out = est.predict(bgr)
        lats.append((time.perf_counter() - t0) * 1000.0)
        truth.append(gt_count)
        preds.append(float(out["count"]))
    truth_a = np.asarray(truth, np.float64)
    pred_a = np.asarray(preds, np.float64)
    err = pred_a - truth_a
    return {
        "predictions": preds,
        "name": name,
        "n": len(frames),
        "mae": float(np.abs(err).mean()),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "bias": float(err.mean()),
        "mean_gt": float(truth_a.mean()),
        "mean_pred": float(pred_a.mean()),
        "latency_mean_ms": round(float(np.mean(lats)), 2),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n-frames", type=int, default=100)
    p.add_argument("--phase4", type=Path, help="Optional Phase 4 bundle checkpoint")
    p.add_argument("--output", type=Path, default=Path("reports/cross_camera_mall.json"))
    args = p.parse_args()

    mall = Path("data/raw/mall_dataset/mall_dataset")
    gt = loadmat(mall / "mall_gt.mat")["count"].ravel().astype(np.float64)
    if not 1 <= args.n_frames <= len(gt):
        p.error("Frame count outside dataset range")
    if args.phase4 and not args.phase4.is_file():
        p.error(f"Missing Phase 4 checkpoint {args.phase4}")
    indices = np.linspace(0, len(gt) - 1, args.n_frames, dtype=int)
    frames = [(mall / "frames" / f"seq_{i+1:06d}.jpg", float(gt[i])) for i in indices]

    results = []
    p3 = DensityEstimator("models/density.pt", "models/spatial.pt", blend=False)
    results.append(evaluate_estimator("phase3_spatial", p3, frames))
    if args.phase4:
        p4 = Phase4DensityEstimator(args.phase4, use_refit=True)
        results.append(evaluate_estimator(f"phase4_{args.phase4.stem}", p4, frames))

    report = {
        "dataset": "CUHK Mall Dataset (zero-shot cross-camera, NOT trained on Mall)",
        "resolution": "640x480",
        "indices_count": len(frames),
        "indices_zero_based": indices.tolist(),
        "truth": gt[indices].tolist(),
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

