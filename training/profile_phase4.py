"""Single-image CPU cost of the active spatial ensemble, without video I/O."""

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ml.density import DensityEstimator
from training.cached_density import samples


def profile(estimator, frames, warmup=3):
    if not estimator.heads or estimator.blend:
        raise ValueError("Expected spatial heads without a legacy blend")
    active = [estimator.model.backbone, *estimator.heads]
    parameters = sum(p.numel() for module in active for p in module.parameters())
    macs = 0

    def count(module, inputs, output):
        nonlocal macs
        macs += output.numel() * module.weight[0].numel()

    hooks = [
        layer.register_forward_hook(count)
        for module in active
        for layer in module.modules()
        if isinstance(layer, nn.Conv2d)
    ]
    try:
        estimator.predict(frames[0])
    finally:
        for hook in hooks:
            hook.remove()
    for _ in range(warmup):
        estimator.predict(frames[0])
    times = []
    for frame in frames:
        if frame.shape != frames[0].shape:
            raise ValueError("Benchmark requires a fixed input size")
        start = time.perf_counter()
        estimator.predict(frame)
        times.append(time.perf_counter() - start)
    return {
        "active_parameters": parameters,
        "conv_macs": macs,
        "conv_flops": 2 * macs,
        "input_hwc": list(frames[0].shape),
        "images": len(times),
        "batch_size": 1,
        "cpu_threads": torch.get_num_threads(),
        "torch_version": str(torch.__version__),
        "machine": platform.machine(),
        "cpu": platform.processor(),
        "median_seconds": float(np.median(times)),
        "mean_seconds": float(np.mean(times)),
        "p95_seconds": float(np.percentile(times, 95)),
        "scope": "Preloaded BGR through density map and count. Excludes I/O and YOLO. "
        "Two FLOPs per convolution MAC. Excludes biases and non-convolution operations.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heads", default="models/phase4.pt")
    args = parser.parse_args()
    torch.set_num_threads(1)
    model = DensityEstimator("models/density.pt", args.heads)
    rows = samples("train_data")
    frames = [next(rows)[0][:, :, ::-1] for _ in range(20)]
    result = profile(model, frames)
    result["heads"] = str(Path(args.heads))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
