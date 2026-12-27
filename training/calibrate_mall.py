"""Within-camera calibration pilot. Never treat this as new-camera evidence."""

import json
from pathlib import Path
import numpy as np
import torch
import cv2
from scipy.io import loadmat
from ml.detection import PersonDetector
from ml.phase4_estimator import Phase4DensityEstimator
from ml.signals import Signals


def score(errors):
    e = np.asarray(errors)
    return dict(mae=float(abs(e).mean()), rmse=float(np.sqrt((e**2).mean())))


def run():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    root = Path("data/raw/mall_dataset/mall_dataset")
    labels = loadmat(root / "mall_gt.mat")["count"].ravel()
    used = set(np.linspace(0, len(labels) - 1, 100, dtype=int))
    density = Phase4DensityEstimator("models/phase4/mbv2_fpn_448ch.pt", device="cpu")

    def collect(start):
        detector = PersonDetector("models/yolov8n.pt", device="cpu", imgsz=480)
        rows = []
        for i in range(start, start + 600, 10):
            i += int(i in used)
            image = cv2.imread(str(root / "frames" / f"seq_{i + 1:06d}.jpg"))
            rows.append(
                (
                    detector.detect(image),
                    density.predict(image)["count"],
                    int(labels[i]),
                    int(i + 1),
                )
            )
            if len(rows) % 20 == 0:
                print(start, len(rows), flush=True)
        return rows

    cal = collect(0)
    bias = float(np.median([target - count for _, count, target, _ in cal]))

    def compare(rows, w, offset):
        return score(
            [
                Signals().observe(d, d, max(0, c + offset), 0, w)["estimated_count"] - y
                for d, c, y, _ in rows
            ]
        )

    w = min(np.linspace(0, 1, 21).tolist(), key=lambda v: compare(cal, v, bias)["mae"])
    holdout = collect(1400)
    result = dict(
        dataset="CUHK Mall, same camera",
        calibration_frames=[r[-1] for r in cal],
        evaluation_frames=[r[-1] for r in holdout],
        density_offset=bias,
        density_prior=w,
        detector=compare(holdout, 0, 0),
        uncalibrated_density=score([c - y for _, c, y, _ in holdout]),
        corrected_density=score([max(0, c + bias) - y for _, c, y, _ in holdout]),
        adjusted_fusion=compare(holdout, w, bias),
    )
    Path("reports/mall_calibration.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    run()
