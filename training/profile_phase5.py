"""Time the complete count estimator on preloaded images, including all backbone layers."""

import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ml.density import DensityEstimator
from training.phase5 import MODEL
from training.phase5_cache import samples


def profile(estimator, frames):
    active = estimator.model
    macs = 0

    def count(layer, inputs, output):
        nonlocal macs
        macs += output.numel() * layer.weight[0].numel()

    hooks = [
        layer.register_forward_hook(count)
        for layer in active.modules()
        if isinstance(layer, nn.Conv2d)
    ]
    try:
        estimator.predict(frames[0])
    finally:
        for hook in hooks:
            hook.remove()
    for _ in range(3):
        estimator.predict(frames[0])
    times = []
    for frame in frames:
        if frame.shape != frames[0].shape:
            raise ValueError("Expected fixed resolution")
        start = time.perf_counter()
        estimator.predict(frame)
        times.append(time.perf_counter() - start)
    return {
        "parameters": sum(p.numel() for p in active.parameters()),
        "conv_flops": 2 * macs,
        "input_hwc": list(frames[0].shape),
        "n": len(times),
        "mean_s": float(np.mean(times)),
        "median_s": float(np.median(times)),
        "p95_s": float(np.percentile(times, 95)),
        "cpu_threads": torch.get_num_threads(),
        "torch": str(torch.__version__),
        "scope": "Preloaded BGR to map and count. Two FLOPs per convolution MAC. No decode, UI or YOLO.",
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    stream = samples("train")
    images = [next(stream)[1][:, :, ::-1] for _ in range(20)]
    output = profile(DensityEstimator(MODEL), images)
    Path("reports").mkdir(exist_ok=True)
    Path("reports/phase5_profile.json").write_text(json.dumps(output, indent=2) + "\n")
    print(output)
