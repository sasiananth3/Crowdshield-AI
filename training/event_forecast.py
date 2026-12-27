"""Evaluate timestamped runtime features against separately annotated future counts."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from ml.signals import RUNTIME_NAMES
from training.train_forecast_v3 import train_lstm_model


def windows(events, horizon, window=8):
    groups = {k: [] for k in ("train", "val", "test")}
    owners = {}
    for row in events:
        split = row["split"]
        for key in ("event", "recording", "history"):
            identity = (
                key,
                str(Path(row[key]).resolve()) if key == "history" else row[key],
            )
            if owners.setdefault(identity, split) != split:
                raise ValueError("Event or recording crosses splits")
        history = json.loads(Path(row["history"]).read_text())
        times = np.array([s["timestamp"] for s in history])
        if not len(times) or np.any(np.diff(times) <= 0):
            raise ValueError("Require ordered history")
        vectors = np.array(
            [
                next(z["runtime_vector"] for z in s["zones"] if z["id"] == row["zone"])
                for s in history
            ],
            float,
        )
        if (
            vectors.shape != (len(times), len(RUNTIME_NAMES))
            or not np.isfinite(vectors).all()
        ):
            raise ValueError("Unexpected runtime feature schema")
        for label in row["labels"]:
            end = label["timestamp"] - horizon
            grid = end + np.arange(1 - window, 1)
            ids = times.searchsorted(grid, side="right") - 1
            if ids.min() < 0 or max(grid - times[ids]) > 0.75:
                continue
            if any(s.get("scene_cut") for s in history[ids[0] + 1 : ids[-1] + 1]):
                continue
            x = vectors[ids].copy()
            x[:, 1] = np.diff(x[:, 0], prepend=x[0, 0])
            y = float(label["count"])
            if not np.isfinite(y) or y < 0:
                raise ValueError("Invalid annotation")
            groups[split].append((x, y))
    if not all(groups.values()):
        raise ValueError(
            "Need independent train, val, test recordings with usable windows"
        )
    return [
        (np.array(x, dtype=np.float32), np.array(y, dtype=np.float32))
        for x, y in (zip(*v) for v in groups.values())
    ]


def evaluate(events, out, epochs=100):
    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    for horizon in (3, 10):
        (x, y), (a, b), (t, u) = windows(events, horizon)
        slope = np.polyfit(np.arange(t.shape[1]), t[:, :, 0].T, 1)[0]
        predictions = {
            "persistence": t[:, -1, 0],
            "linear": np.maximum(0, t[:, -1, 0] + slope * horizon),
        }
        for name, n in (("univariate", 1), ("multivariate", len(RUNTIME_NAMES))):
            state, meta, _, pred = train_lstm_model(
                x[:, :, :n], y, a[:, :, :n], b, t[:, :, :n], 42, epochs=epochs
            )
            predictions[name] = pred
            meta.update(
                window=x.shape[1],
                horizon=horizon,
                unit="seconds",
                source="runtime_events",
                feature_names=RUNTIME_NAMES[:n],
                recompute_delta=n > 1,
            )
            torch.save(
                dict(metadata=meta, state_dict=state), out / f"{name}_{horizon}s.pt"
            )
        results[str(horizon)] = {
            k: dict(
                n=len(u),
                mae=float(abs(v - u).mean()),
                rmse=float(np.sqrt(np.mean((v - u) ** 2))),
            )
            for k, v in predictions.items()
        }
    (out / "seconds.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("manifest", type=Path)
    p.add_argument("--out", type=Path, default=Path("runs/events"))
    args = p.parse_args()
    evaluate(json.loads(args.manifest.read_text()), args.out)
