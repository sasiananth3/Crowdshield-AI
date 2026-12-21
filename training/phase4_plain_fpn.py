"""Focused Phase 4 plain-3x3 FPN ablations (including s8+s16 anti-overfit check).

Tests whether removing stride-32 semantic features (`s8+s16` only) retains the
ShanghaiTech Part B gain of `mbv2_fpn_448ch` while restoring zero-shot
cross-camera generalization on CUHK Mall, plus MobileNetV3-Large multi-scale
pyramids and cross-backbone ensembles.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ml.phase4_win import Phase4PyramidHead
from training.fast_phase4 import load_aligned
from training.phase4_density import (
    paired_bootstrap_ci,
    phase3_per_image_predictions,
    score_predictions,
)
from training.phase4_win import predict_eval, run_ablation_item


def eval_saved_bundle(path: Path, x_te: torch.Tensor, t_te: np.ndarray, tta_flip: bool = True) -> np.ndarray:
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    cfg = bundle["config"]
    head = Phase4PyramidHead(
        in_ch=int(bundle["in_channels"]),
        mid_ch=int(cfg.get("mid_ch", 64)),
        use_dilated=bool(cfg.get("use_dilated", False)),
        use_perspective=bool(cfg.get("use_perspective", False)),
    )
    te_ids = np.arange(len(t_te))
    preds = []
    for st in bundle["heads_400"]:
        head.load_state_dict(st)
        preds.append(predict_eval(head, x_te, te_ids, tta_flip=tta_flip))
    return np.mean(preds, axis=0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--epochs", type=int, default=140)
    p.add_argument("--patience", type=int, default=25)
    p.add_argument("--output", type=Path, default=Path("reports/phase4_plain_fpn_ablation.json"))
    args = p.parse_args()

    torch.set_num_threads(args.threads)
    p3_truth, p3_pred = phase3_per_image_predictions()
    p3_score = score_predictions(p3_truth, p3_pred)
    print(
        f"[BASELINE Phase 3] MAE={p3_score['mae']:.3f} RMSE={p3_score['rmse']:.3f} "
        f"Dense200={p3_score['by_count']['200-inf']['mae']:.3f} (threads={args.threads})",
        flush=True,
    )

    mb2_tr, y_tr, t_tr = load_aligned("mobilenet_v2", "train_data", (48, 64))
    mb2_te, _, t_te = load_aligned("mobilenet_v2", "test_data", (48, 64))
    mb3_tr, _, _ = load_aligned("mobilenet_v3_large", "train_data", (48, 64))
    mb3_te, _, _ = load_aligned("mobilenet_v3_large", "test_data", (48, 64))
    assert np.allclose(p3_truth, t_te), "Test ground truth mismatch!"

    # Channel slices:
    # mbv2: f1=32 (s8), f2=96 (s16), f3=320 (s32) -> s8+s16 = [:128]
    # mbv3l: f1=40 (s8), f2=112 (s16), f3=960 (s32) -> s8+s16 = [:152]
    out_dir = Path("models/phase4")
    out_dir.mkdir(parents=True, exist_ok=True)

    all_preds: dict[str, np.ndarray] = {}
    results: list[dict] = []
    existing_fpn = out_dir / "mbv2_fpn_448ch.pt"
    if existing_fpn.exists():
        b = torch.load(existing_fpn, map_location="cpu", weights_only=True)
        results.append(b["metrics"])
        all_preds["mbv2_fpn_448ch"] = eval_saved_bundle(existing_fpn, mb2_te, t_te, tta_flip=True)
        s = score_predictions(t_te, all_preds["mbv2_fpn_448ch"])
        print(
            f"[reused mbv2_fpn_448ch        ] 400={s['mae']:.3f}/{s['rmse']:.3f} "
            f"d200={s['by_count']['200-inf']['mae']:.3f}",
            flush=True,
        )

    plan = [
        ("mbv2_fpn_s8_s16_128ch", mb2_tr[:, :128], mb2_te[:, :128], dict(mid_ch=48, use_dilated=False, use_perspective=False, count_w=0.05, region_w=0.0)),
        ("mbv2_fpn_s8_s16_msloss", mb2_tr[:, :128], mb2_te[:, :128], dict(mid_ch=48, use_dilated=False, use_perspective=False, count_w=0.05, region_w=0.05)),
        ("mbv3l_fpn_s8_s16_152ch", mb3_tr[:, :152], mb3_te[:, :152], dict(mid_ch=48, use_dilated=False, use_perspective=False, count_w=0.05, region_w=0.0)),
        ("mbv3l_fpn_1112ch", mb3_tr, mb3_te, dict(mid_ch=64, use_dilated=False, use_perspective=False, count_w=0.05, region_w=0.0)),
    ]

    args.output.parent.mkdir(parents=True, exist_ok=True)

    def save_progress(ensembles: dict | None = None):
        payload = {
            "dataset": "ShanghaiTech Part B",
            "split": "Fixed 320 train / 80 val (RNG seed 42) from official 400 train; official 316 test held out",
            "seeds": args.seeds,
            "tta_flip": True,
            "phase3_baseline": p3_score,
            "experiments": results,
            "ensembles": ensembles or {},
        }
        args.output.write_text(json.dumps(payload, indent=2))

    for nm, xtr, xte, cfg in plan:
        save_to = out_dir / f"{nm}.pt"
        if save_to.exists():
            b = torch.load(save_to, map_location="cpu", weights_only=True)
            results.append(b["metrics"])
            all_preds[nm] = eval_saved_bundle(save_to, xte, t_te, tta_flip=True)
            s = score_predictions(t_te, all_preds[nm])
            print(
                f"[reused {nm:23s}] 400={s['mae']:.3f}/{s['rmse']:.3f} "
                f"d200={s['by_count']['200-inf']['mae']:.3f}",
                flush=True,
            )
            save_progress()
            continue
        res, pred = run_ablation_item(
            nm, xtr, y_tr, t_tr, xte, t_te, p3_pred, cfg, args.seeds,
            epochs=args.epochs, patience=args.patience, tta_flip=True, refit=True,
            save_path=save_to,
        )
        results.append(res)
        all_preds[nm] = pred
        save_progress()

    ensembles = {}

    def add_ens(label: str, keys: list[str], include_p3: bool = False):
        arrs = [all_preds[k] for k in keys if k in all_preds]
        if include_p3:
            arrs.append(p3_pred)
        if len(arrs) < 2:
            return
        pred = np.mean(arrs, axis=0)
        sc = score_predictions(t_te, pred)
        ci_p3 = paired_bootstrap_ci(t_te, p3_pred, pred)
        ci_fpn = paired_bootstrap_ci(t_te, all_preds["mbv2_fpn_448ch"], pred) if "mbv2_fpn_448ch" in all_preds else None
        ensembles[label] = {
            "members": keys + (["phase3_spatial"] if include_p3 else []),
            "score": sc,
            "paired_ci_vs_phase3": ci_p3,
            "paired_ci_vs_mbv2_fpn_448ch": ci_fpn,
        }
        print(
            f"[ENS {label:28s}] MAE={sc['mae']:.3f} RMSE={sc['rmse']:.3f} "
            f"d200={sc['by_count']['200-inf']['mae']:.3f} CI_P3={[round(v, 2) for v in ci_p3]}",
            flush=True,
        )

    add_ens("mbv2_s8s16_plus_mbv3l_s8s16", ["mbv2_fpn_s8_s16_128ch", "mbv3l_fpn_s8_s16_152ch"])
    add_ens("mbv2_448_plus_mbv3l_1112", ["mbv2_fpn_448ch", "mbv3l_fpn_1112ch"])
    add_ens("mbv2_448_plus_mbv2_s8s16", ["mbv2_fpn_448ch", "mbv2_fpn_s8_s16_128ch"])
    add_ens("mbv2_448_plus_phase3", ["mbv2_fpn_448ch"], include_p3=True)
    add_ens("all_fpn_4way", ["mbv2_fpn_448ch", "mbv2_fpn_s8_s16_128ch", "mbv3l_fpn_s8_s16_152ch", "mbv3l_fpn_1112ch"])
    add_ens("all_fpn_plus_phase3", ["mbv2_fpn_448ch", "mbv2_fpn_s8_s16_128ch", "mbv3l_fpn_s8_s16_152ch", "mbv3l_fpn_1112ch"], include_p3=True)

    np.savez(Path("runtime") / "phase4_plain_fpn_preds.npz", truth=t_te, phase3=p3_pred, **all_preds)
    save_progress(ensembles)
    print(f"[wrote] {args.output}", flush=True)


if __name__ == "__main__":
    main()
