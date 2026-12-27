"""Separate detector throughput on a common clip from labelled detection validation."""

import argparse
import json
from pathlib import Path
import time
import cv2
import numpy as np
import torch
from ml.detection import PersonDetector


def benchmark(path, args):
    detector = PersonDetector(path, imgsz=args.size)
    video = cv2.VideoCapture(str(args.video))
    timings = []
    try:
        for i in range(args.frames + 3):
            ok, frame = video.read()
            if not ok:
                raise ValueError("Clip too short")
            start = time.perf_counter()
            detector.detect(frame)
            if i >= 3:
                timings.append(time.perf_counter() - start)
    finally:
        video.release()
    result = dict(
        weights=str(path),
        device=detector.device,
        frames=len(timings),
        detector_tracker_fps=1 / np.mean(timings),
        p95_ms=np.quantile(timings, 0.95) * 1000,
    )
    if args.data:
        metrics = detector.model.val(
            data=str(args.data),
            split="test",
            classes=[0],
            imgsz=args.size,
            device=detector.device,
            workers=0,
        )
        result["test"] = dict(
            zip(
                ["precision", "recall", "map50", "map50_95"],
                map(float, metrics.box.mean_results()),
            )
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--weights", nargs="+", default=["models/yolov8n.pt", "models/yolo11n.pt"]
    )
    p.add_argument("--data", type=Path)
    p.add_argument("--video", type=Path, default=Path("data/raw/umn-demo.avi"))
    p.add_argument("--frames", type=int, default=30)
    p.add_argument("--size", type=int, default=480)
    args = p.parse_args()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    results = [benchmark(path, args) for path in args.weights]
    Path("reports/detector_trials.json").write_text(
        json.dumps(
            dict(
                size=args.size,
                clip=args.video.name,
                warmup=3,
                results=results,
                annotation_set=args.data.name if args.data else None,
            ),
            indent=2,
        )
    )
