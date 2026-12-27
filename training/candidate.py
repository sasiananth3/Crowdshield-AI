"""Train only on Part B train_data. Select on validation; never overwrite deployed heads."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from training.phase4_win import train_one
from training.fast_phase4 import load_aligned
from training.phase4_density import cache_features


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=160)
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    p.add_argument("--out", type=Path, default=Path("runs/candidate"))
    args = p.parse_args()
    if args.epochs < 5:
        p.error("Use at least five epochs")
    cache_features("mobilenet_v2", "train_data", threads=1)
    x, y, truth = load_aligned("mobilenet_v2", "train_data")
    if len(x) != 400 or not np.allclose(y.sum((1, 2)).numpy(), truth, atol=0.02):
        raise ValueError("Incomplete or inconsistent density target cache")
    order = np.random.default_rng(42).permutation(400)
    train, val = order[:320], order[320:]
    views = x.permute(0, 2, 3, 1)
    args.out.mkdir(parents=True, exist_ok=True)
    trials = []
    for name, cfg in [
        ("control", dict(mid_ch=64)),
        ("regional", dict(mid_ch=64, region_w=0.2, dense_repeat=2)),
        (
            "perspective",
            dict(
                mid_ch=64,
                region_w=0.2,
                dense_repeat=2,
                use_perspective=True,
                mask=0.15,
                scale=True,
            ),
        ),
    ]:
        heads = []
        logs = []
        for seed in args.seeds:
            curve = []
            head, epoch, loss = train_one(
                x,
                views,
                y,
                truth,
                train,
                val,
                seed,
                cfg,
                epochs=args.epochs,
                curve=curve,
            )
            heads.append(head)
            logs.append(dict(seed=seed, epoch=epoch, mae=loss, curve=curve))
        torch.save(
            dict(
                architecture="phase4_pyramid_win",
                name=name,
                backbone="mobilenet_v2",
                in_channels=x.shape[1],
                config=cfg,
                heads_320=heads,
                tta_flip=False,
            ),
            args.out / (name + ".pt"),
        )
        trials.append(
            dict(
                name=name,
                validation_mae=float(np.mean([r["mae"] for r in logs])),
                runs=logs,
            )
        )
        (args.out / "validation.json").write_text(json.dumps(trials, indent=2))
        print(name, trials[-1]["validation_mae"], flush=True)
    print("Validation choice", min(trials, key=lambda r: r["validation_mae"])["name"])


if __name__ == "__main__":
    main()
