"""Extract detector inputs at 1 Hz. Join independent counts by recording and second."""

import argparse
import csv
import os
from pathlib import Path

import cv2
import numpy as np

from ml.density import DensityEstimator
from ml.detection import PersonDetector, detector_path
from ml.features import zone_inputs
from ml.forecast import FEATURE_NAMES
from ml.kinematics import MotionAnalyzer

ROOT = Path(__file__).resolve().parents[1]
FULL = [[0, 0], [1, 0], [1, 1], [0, 1]]


def extract(path, labels, density):
    video = cv2.VideoCapture(str(path))
    try:
        fps = video.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps < 1:
            raise ValueError(f"Cannot sample {path}")
        frame_id = second = segment = 0
        prev = None
        while video.grab():
            if frame_id == round(second * fps):
                ok, frame = video.retrieve()
                if not ok:
                    raise ValueError("Decode error")
                hist = cv2.calcHist([frame], [0, 1, 2], None, [4] * 3, [0, 256] * 3)
                cv2.normalize(hist, hist)
                if (
                    prev is None
                    or cv2.compareHist(prev, hist, cv2.HISTCMP_BHATTACHARYYA) > 0.55
                ):
                    segment += 1
                    detector = PersonDetector(detector_path(ROOT))
                    motion = MotionAnalyzer()
                    last = None
                prev = hist
                items = detector.detect(frame)
                _, _, features = zone_inputs(
                    items,
                    motion.update(items, second),
                    [],
                    density.predict(frame),
                    FULL,
                )
                features[1] = 0 if last is None else len(items) - last
                last = len(items)
                yield dict(
                    recording=path.stem,
                    sequence=segment,
                    timestamp=second,
                    target_count=labels.get((path.stem, second), ""),
                    **dict(zip(FEATURE_NAMES, features)),
                )
                second += 1
            frame_id += 1
    finally:
        video.release()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--video", type=Path, nargs="+", default=[ROOT / "data/raw/umn-demo.avi"]
    )
    p.add_argument("--labels", type=Path)
    args = p.parse_args()
    if len({v.stem for v in args.video}) != len(args.video):
        p.error("Use unique recording stems")
    labels = {}
    if args.labels:
        with args.labels.open() as f:
            for r in csv.DictReader(f):
                key = (r["recording"], int(r["timestamp"]))
                if key in labels or int(r["count"]) < 0:
                    raise ValueError("Invalid label")
                labels[key] = int(r["count"])
    density = DensityEstimator(
        os.getenv("CROWDSHIELD_DENSITY", ROOT / "models/density.pt"),
        os.getenv("CROWDSHIELD_HEADS"),
        blend=os.getenv("CROWDSHIELD_BLEND") == "1",
    )
    out = ROOT / "data/processed/counts.csv"
    out.parent.mkdir(exist_ok=True, parents=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "recording",
                "sequence",
                "timestamp",
                "target_count",
                *FEATURE_NAMES,
            ],
        )
        writer.writeheader()
        for path in args.video:
            writer.writerows(extract(path, labels, density))
