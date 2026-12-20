"""Paired, fixed-checkpoint comparisons on Part B and previously unused Part A."""

import json
from pathlib import Path

import numpy as np
import torch

from ml.density import DensityEstimator
from training.evaluate_density_v2 import scores
from training.phase5 import MODEL, PLAN
from training.phase5_cache import BASE, ROOT, SPLITS, checksum

PRIOR = Path("models/spatial.pt")


def compare(truth, prior, new):
    y, a, b = (np.asarray(t, dtype=float) for t in (truth, prior, new))
    if y.ndim != 1 or not all(
        np.isfinite(t).all() and (t >= 0).all() and t.shape == y.shape
        for t in (a, b, y)
    ):
        raise ValueError("Require aligned finite nonnegative counts")
    delta = np.abs(a - y) - np.abs(b - y)
    boot = np.random.default_rng(42).choice(delta, (10000, len(y))).mean(1)
    return {
        "phase3": scores(y, a),
        "phase5": scores(y, b),
        "mae_reduction_people": float(delta.mean()),
        "paired_mae_reduction_95pct": np.quantile(boot, [0.025, 0.975]).tolist(),
    }


@torch.inference_mode()
def evaluate(split, prior, new):
    if split not in ("test", "external"):
        raise ValueError("Require a test split")
    folder = ROOT / split
    if (folder / "complete").read_text() != checksum(BASE):
        raise ValueError("Rebuild feature cache")
    truth, phase3, phase5 = [], [], []
    names = set()
    for i in range(SPLITS[split][1]):
        with np.load(folder / f"{i}.npz") as d:
            names.add(str(d["name"]))
            x = torch.from_numpy(d["x"])[None]
            truth.append(int(d["count"]))
        features = prior.model.backbone[-1](x).half().float()
        grid = torch.stack([h(features) for h in prior.heads]).mean(0)
        phase3.append(grid.sum().item())
        phase5.append(new.model.head(new.model.backbone[-1](x)).sum().item())
    if len(names) != len(truth):
        raise ValueError("Repeated image IDs")
    return compare(truth, phase3, phase5)


def run():
    torch.set_num_threads(1)
    prior = DensityEstimator(BASE, PRIOR)
    new = DensityEstimator(MODEL)
    if new.metadata["base_sha256"] != checksum(BASE):
        raise ValueError("Wrong base weights")
    for k, v in prior.model.backbone[:-1].state_dict().items():
        if not torch.equal(v, new.model.backbone[:-1].state_dict()[k]):
            raise ValueError("Feature cache cannot be shared across distinct backbones")
    record = json.loads(PLAN.read_text())
    if new.metadata["epochs"] != record["selected_epoch"]:
        raise ValueError("Checkpoint differs from the validation selection")
    record["hashes"] = {str(p): checksum(p) for p in (BASE, PRIOR, MODEL)}
    for split in ("test", "external"):
        result = evaluate(split, prior, new)
        record[SPLITS[split][0]] = result
        print(split, result["phase3"]["mae"], result["phase5"]["mae"], flush=True)
    Path("reports").mkdir(exist_ok=True)
    Path("reports/phase5.json").write_text(
        json.dumps(record, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    run()
