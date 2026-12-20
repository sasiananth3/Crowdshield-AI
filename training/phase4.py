"""Phase 4. Fit spatial heads using region errors and larger context patches."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from ml.density import DensityEstimator
from training.cached_density import load
from training.evaluate_density_v2 import scores
from training.phase3_cached import counts, train

SEEDS = (42, 43, 44)
BASE = Path("models/density.pt")
PRIOR = Path("models/spatial.pt")
CANDIDATE = Path("models/phase4.pt")
REPORT = Path("reports/phase4.json")


def region_loss(diff):
    """Penalize errors that cancel in the patch total but occur in separate regions."""
    cells = diff.square().mean()
    regions = F.avg_pool2d(diff[:, None], kernel_size=4, stride=4).abs().mean()
    whole = diff.mean((1, 2)).abs().mean()
    return cells + 0.025 * (regions + whole)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def partition():
    order = np.random.default_rng(42).permutation(400)
    return order[80:], order[:80]


def checked_data(split, n):
    x, y, truth = load(split, n)
    for batch in x.split(16):
        if not torch.isfinite(batch).all():
            raise ValueError("Non-finite features")
    if not np.allclose(y.sum((1, 2)).numpy(), truth, atol=1e-3):
        raise ValueError("Density labels and counts disagree")
    return x, y, truth


def fit(seed):
    data = checked_data("train_data", 400)
    train_ids, val_ids = partition()
    options = {
        "loss_fn": region_loss,
        "sizes": (12, 16, 20, 32),
        "save_validation": False,
    }
    _, epochs, mae = train(data, train_ids, val_ids, seed, **options)
    if not epochs or not np.isfinite(mae):
        raise RuntimeError("No finite validation result")
    head, _, _ = train(data, np.arange(400), None, seed, epochs, **options)
    torch.save(
        {
            "head": head.state_dict(),
            "seed": seed,
            "epochs": epochs,
            "validation_mae": mae,
            "sha256": digest(BASE),
        },
        f"runtime/phase4-{seed}.pt",
    )
    print("Refit finished", seed, epochs, mae, flush=True)


def package():
    records = [
        torch.load(f"runtime/phase4-{seed}.pt", map_location="cpu", weights_only=True)
        for seed in SEEDS
    ]
    sha = digest(BASE)
    if any(r["seed"] != seed or r["sha256"] != sha for r, seed in zip(records, SEEDS)):
        raise ValueError("Mismatched training records")
    heads = [r.pop("head") for r in records]
    torch.save(
        {"architecture": "spatial_v3", "sha256": sha, "heads": heads, "runs": records},
        CANDIDATE,
    )


def comparison(y, prior, candidate):
    y, prior, candidate = (np.asarray(a, dtype=float) for a in (y, prior, candidate))
    if y.ndim != 1 or not np.isfinite(y).all() or (y < 0).any():
        raise ValueError("Invalid counts")
    a, b = scores(y, prior), scores(y, candidate)
    change = np.abs(prior - y) - np.abs(candidate - y)
    samples = np.random.default_rng(42).choice(change, (10000, len(y))).mean(1)
    return {
        "phase3": a,
        "phase4": b,
        "mae_reduction_people": float(change.mean()),
        "paired_mae_reduction_95pct": np.quantile(samples, [0.025, 0.975]).tolist(),
    }


def evaluate():
    prior = DensityEstimator(BASE, PRIOR)
    candidate = DensityEstimator(BASE, CANDIDATE)
    meta = torch.load(CANDIDATE, map_location="cpu", weights_only=True)["runs"]
    if len(candidate.heads) != len(meta) or len(meta) != len(SEEDS):
        raise ValueError("Incomplete ensemble")
    x, _, y = checked_data("test_data", 316)
    ids = np.arange(len(y))
    baseline = np.mean([counts(h, x, ids) for h in prior.heads], axis=0)
    predictions = [counts(h, x, ids) for h in candidate.heads]
    result = comparison(y, baseline, np.mean(predictions, axis=0))
    result.update(
        dataset="ShanghaiTech Part B",
        train=320,
        validation=80,
        refit=400,
        protocol="Paired frozen features, official test split previously used in Phase 3",
        hashes={str(p): digest(p) for p in (BASE, PRIOR, CANDIDATE)},
        runs=[dict(**m, test=scores(y, p)) for m, p in zip(meta, predictions)],
    )
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(REPORT, result["phase4"]["mae"], result["phase4"]["rmse"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["fit", "package", "evaluate"])
    parser.add_argument("--seed", choices=SEEDS, type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.action == "fit":
        for seed in SEEDS if args.seed is None else [args.seed]:
            fit(seed)
    elif args.action == "package":
        package()
    else:
        evaluate()


if __name__ == "__main__":
    main()
