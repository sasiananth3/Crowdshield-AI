"""Fit a small context module and the final MobileNetV2 block. Never load test data here."""

import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ml.density import DensityEstimator
from ml.phase5 import ContextEnsemble
from training.evaluate_density_v2 import scores
from training.phase5_cache import BASE, ROOT, checksum

SEEDS = (42, 43, 44)
MODEL = Path("models/phase5.pt")
PLAN = ROOT / "selection.json"
PATCH = 24
BATCH = 16
MAX_EPOCHS = 10


def split():
    order = np.random.default_rng(42).permutation(400)
    return order[80:], order[:80]


def read_training():
    folder = ROOT / "train"
    if (folder / "complete").read_text() != checksum(BASE):
        raise ValueError("Rebuild Phase 5 training cache")
    x = torch.empty(400, 48, 64, 96)
    y = torch.empty(400, 48, 64)
    truth = []
    for i in range(400):
        with np.load(folder / f"{i}.npz") as data:
            x[i] = torch.from_numpy(data["x"]).permute(1, 2, 0)
            y[i] = torch.from_numpy(data["y"])
            truth.append(int(data["count"]))
    if not np.allclose(y.sum((1, 2)).numpy(), truth, atol=1e-3):
        raise ValueError("Labels lost count mass")
    return x, y, np.array(truth)


def initialize(refit):
    torch.manual_seed(45)
    net = DensityEstimator(BASE).model
    net.backbone.requires_grad_(False)
    net.backbone[-1].requires_grad_(True)
    net.head = ContextEnsemble()
    if refit:
        bundle = torch.load("models/spatial.pt", map_location="cpu", weights_only=True)
        if bundle["sha256"] != checksum(BASE) or bundle["architecture"] != "spatial_v3":
            raise ValueError("Expected the matching Phase 3 ensemble")
        states = bundle["heads"]
    else:
        states = [
            torch.load(f"runtime/val-{s}.pt", map_location="cpu", weights_only=True)
            for s in SEEDS
        ]
    for head, state in zip(net.head.heads, states, strict=True):
        head.load_state_dict(state)
    # eval freezes running statistics, not gradients in the final block.
    return net.eval().to(memory_format=torch.channels_last)


def patches(x, y, ids, rng):
    """Take one crop per image, biasing one third toward high-mass windows."""
    rows = rng.integers(0, x.shape[1] - PATCH + 1, (len(ids), 3))
    cols = rng.integers(0, x.shape[2] - PATCH + 1, (len(ids), 3))
    offsets = np.arange(PATCH)
    r = rows[:, :, None, None] + offsets[None, None, :, None]
    c = cols[:, :, None, None] + offsets
    labels = y[ids[:, None, None, None], r, c]
    mass = labels[:, :, 4:-4, 4:-4].sum((2, 3)).numpy()
    choices = np.where(rng.random(len(ids)) < 1 / 3, mass.argmax(1), 0)
    pairs = (np.arange(len(ids)), choices)
    inputs = x[ids[:, None, None], r[pairs], c[pairs]].movedim(-1, 1)
    return inputs, labels[pairs]


@torch.no_grad()
def evaluate(model, x, ids, truth):
    pred = np.concatenate(
        [
            model(x[batch].movedim(-1, 1)).sum((1, 2, 3)).numpy()
            for batch in np.array_split(ids, 20)
        ]
    )
    return scores(truth[ids], pred)


def fit(data, ids, val, epochs):
    x, y, truth = data
    rng = np.random.default_rng(45)
    net = initialize(val is None)
    tail = nn.Sequential(net.backbone[-1], net.head).eval()
    avg = copy.deepcopy(tail).requires_grad_(False)
    optimizer = torch.optim.AdamW(
        [
            {"params": tail[0].parameters(), "lr": 1e-5},
            {
                "params": [p for p in tail[1].parameters() if p.requires_grad],
                "lr": 0.001,
            },
        ],
        weight_decay=0.001,
    )
    history = []
    if val is not None:
        history.append(evaluate(avg, x, val, truth))
        print("validation 0", history[0]["mae"], flush=True)
    for epoch in range(1, epochs + 1):
        for batch in np.array_split(rng.permutation(ids), len(ids) // BATCH):
            inputs, target = patches(x, y, batch, rng)
            # Discard borders where padding would change the contextual features.
            diff = (tail(inputs)[:, 0] - target)[:, 4:-4, 4:-4]
            loss = diff.square().mean() + 0.05 * diff.mean((1, 2)).abs().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(tail.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                for dest, src in zip(avg.parameters(), tail.parameters(), strict=True):
                    if src.requires_grad:
                        dest.lerp_(src, 0.10)
        if val is not None:
            history.append(evaluate(avg, x, val, truth))
            print("validation", epoch, history[-1]["mae"], flush=True)
        else:
            print("refit", epoch, flush=True)
    tail.load_state_dict(avg.state_dict())
    return net, history


def run():
    torch.set_num_threads(1)
    data = read_training()
    ids, val = split()
    _, history = fit(data, ids, val, MAX_EPOCHS)
    # Evaluate the best nonzero epoch even if the original wins validation.
    chosen = min(range(1, len(history)), key=lambda i: history[i]["mae"])
    record = {
        "validation": history,
        "selected_epoch": chosen,
        "train_n": 320,
        "val_n": 80,
        "refit_n": 400,
        "seed": 45,
        "phase3_seeds": list(SEEDS),
        "selection": "Lowest validation MAE among epochs 1-10, before either test set",
    }
    PLAN.write_text(json.dumps(record, indent=2, allow_nan=False))
    net, _ = fit(data, np.arange(400), None, chosen)
    torch.save(
        {
            "state_dict": net.state_dict(),
            "metadata": {
                "inference_mode": "phase5",
                "epochs": chosen,
                "base_sha256": checksum(BASE),
            },
        },
        MODEL,
    )
    print("Saved", MODEL, flush=True)


if __name__ == "__main__":
    run()
