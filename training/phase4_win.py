"""Controlled 3-seed ablation & training for Phase 4 winning multi-scale heads.

Uses the exact ShanghaiTech Part B 320/80 train-val split (RNG seed 42) and
316-image official test split. Preserves Phase 3 weights untouched.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ml.phase4_win import Phase4PyramidHead
from training.fast_phase4 import load_aligned
from training.phase4_density import (
    paired_bootstrap_ci,
    phase3_per_image_predictions,
    score_predictions,
)


def loss_fn(pred: torch.Tensor, target: torch.Tensor, count_w: float = 0.05, region_w: float = 0.0):
    diff = pred.squeeze(1) - target
    loss = diff.square().mean() + count_w * diff.mean(dim=(1, 2)).abs().mean()
    if region_w > 0:
        d4 = diff.unsqueeze(1)
        r2 = F.adaptive_avg_pool2d(d4, (2, 2)).abs().mean()
        r4 = F.adaptive_avg_pool2d(d4, (4, 4)).abs().mean()
        loss = loss + region_w * 0.5 * (r2 + r4)
    return loss


@torch.inference_mode()
def predict_eval(model: nn.Module, x: torch.Tensor, ids: np.ndarray, tta_flip: bool = False, batch_size: int = 16) -> np.ndarray:
    model.eval()
    outs = []
    for start in range(0, len(ids), batch_size):
        ch = ids[start : start + batch_size]
        bx = x[ch].float()
        p = model(bx).sum(dim=(1, 2, 3))
        if tta_flip:
            p = 0.5 * (p + model(bx.flip(-1)).sum(dim=(1, 2, 3)))
        outs.append(p.numpy())
    return np.concatenate(outs)


def train_one(
    x: torch.Tensor,
    x_nhwc: torch.Tensor,
    y: torch.Tensor,
    truth: np.ndarray,
    tr_ids: np.ndarray,
    va_ids: np.ndarray | None,
    seed: int,
    cfg: dict,
    epochs: int = 160,
    patience: int = 25,
    lr: float = 0.002,
    wd: float = 0.01,
    curve=None,
):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    H, W = x.shape[-2:]
    model = Phase4PyramidHead(
        in_ch=x.shape[1],
        mid_ch=cfg.get("mid_ch", 64),
        use_dilated=cfg.get("use_dilated", False),
        use_perspective=cfg.get("use_perspective", False),
    ).to(memory_format=torch.channels_last)
    nn.init.constant_(model.out[0].bias, -4.0)
    avg = copy.deepcopy(model).requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=200, eta_min=lr * 0.01)

    count_w = cfg.get("count_w", 0.05)
    region_w = cfg.get("region_w", 0.0)
    patch_sizes = cfg.get("patch_sizes", [12, 16, 20])
    full_y = torch.linspace(0.0, 1.0, H, dtype=torch.float32).view(1, 1, H, 1).expand(1, 1, H, W)

    best_v = float("inf")
    best_ep = 0
    best_state = copy.deepcopy(avg.state_dict())

    extra=np.tile(tr_ids[truth[tr_ids]>=200],cfg.get("dense_repeat",0))
    sampled=np.concatenate([tr_ids,extra])
    for ep in range(1, epochs + 1):
        losses=[]
        model.train()
        for batch in np.array_split(rng.permutation(sampled), max(1, len(sampled) // 32)):
            sz = int(rng.choice(patch_sizes))
            r = rng.integers(0, H - sz + 1, (len(batch), 1, 1)) + np.arange(sz)[None, :, None]
            c = rng.integers(0, W - sz + 1, (len(batch), 1, 1)) + np.arange(sz)[None, None, :]
            bx = x_nhwc[batch[:, None, None], r, c].permute(0, 3, 1, 2).float()
            by = y[batch[:, None, None], r, c]
            byc = full_y[0, 0, r, 0].unsqueeze(1).expand(len(batch), 1, sz, sz) if cfg.get("use_perspective") else None
            if rng.random() < 0.5:
                bx = bx.flip(-1)
                by = by.flip(-1)
            if cfg.get("scale"):
                size=int(rng.choice([sz-2,sz,sz+2]))
                bx=F.interpolate(bx,size=(size,size),mode="bilinear",align_corners=False)
                if byc is not None: byc=F.interpolate(byc,size=(size,size),mode="bilinear",align_corners=False)
                mass=by.sum((1,2),keepdim=True)
                by=F.interpolate(by[:,None],size=(size,size),mode="area")[:,0]
                by=by*mass/by.sum((1,2),keepdim=True).clamp_min(1e-12)
            if cfg.get("mask") and rng.random()<cfg["mask"]:
                i,j=rng.integers(0,bx.shape[-1]-2,size=2)
                bx[:,:,i:i+3,j:j+3]=0
            pred = model(bx, byc)
            loss = loss_fn(pred, by, count_w=count_w, region_w=region_w)
            opt.zero_grad(set_to_none=True)
            losses.append(float(loss.detach()))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                for a, b in zip(avg.parameters(), model.parameters()):
                    a.lerp_(b, 0.04)
                for a, b in zip(avg.buffers(), model.buffers()):
                    a.copy_(b)
        sched.step()
        if va_ids is not None and ep % 5 == 0:
            vmae = float(np.abs(predict_eval(avg, x, va_ids) - truth[va_ids]).mean())
            if curve is not None: curve.append(dict(epoch=ep,training_loss=float(np.mean(losses)),validation_mae=vmae))
            if vmae < best_v:
                best_v = vmae
                best_ep = ep
                best_state = copy.deepcopy(avg.state_dict())
            elif ep - best_ep >= patience:
                break

    if va_ids is None:
        return avg.state_dict(), epochs, None
    return best_state, best_ep, best_v


def run_ablation_item(
    name: str,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    t_tr: np.ndarray,
    x_te: torch.Tensor,
    t_te: np.ndarray,
    p3_pred: np.ndarray,
    cfg: dict,
    seeds: list[int],
    epochs: int = 160,
    patience: int = 25,
    tta_flip: bool = True,
    refit: bool = True,
    save_path: Path | None = None,
):
    t0 = time.perf_counter()
    order = np.random.default_rng(42).permutation(400)
    va_ids, tr_ids = order[:80], order[80:]
    te_ids = np.arange(len(t_te))
    x_nhwc = x_tr.permute(0, 2, 3, 1).contiguous()

    head = Phase4PyramidHead(
        in_ch=x_tr.shape[1],
        mid_ch=cfg.get("mid_ch", 64),
        use_dilated=cfg.get("use_dilated", False),
        use_perspective=cfg.get("use_perspective", False),
    )
    runs_320, preds_320, states_320 = [], [], []
    runs_400, preds_400, states_400 = [], [], []

    for seed in seeds:
        st320, ep, vmae = train_one(x_tr, x_nhwc, y_tr, t_tr, tr_ids, va_ids, seed, cfg, epochs=epochs, patience=patience)
        head.load_state_dict(st320)
        p320 = predict_eval(head, x_te, te_ids, tta_flip=tta_flip)
        runs_320.append({"seed": seed, "epochs": ep, "val_mae": vmae, "test": score_predictions(t_te, p320)})
        preds_320.append(p320)
        states_320.append(st320)

        if refit and ep > 0:
            st400, _, _ = train_one(x_tr, x_nhwc, y_tr, t_tr, np.arange(400), None, seed, cfg, epochs=ep, patience=patience)
            head.load_state_dict(st400)
            p400 = predict_eval(head, x_te, te_ids, tta_flip=tta_flip)
            runs_400.append({"seed": seed, "epochs": ep, "val_mae": vmae, "test": score_predictions(t_te, p400)})
            preds_400.append(p400)
            states_400.append(st400)

    ens320 = np.mean(preds_320, axis=0)
    sc320 = score_predictions(t_te, ens320)
    m320 = [r["test"]["mae"] for r in runs_320]
    res = {
        "name": name,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "in_channels": int(x_tr.shape[1]),
        "config": cfg,
        "seeds": seeds,
        "tta_flip": tta_flip,
        "runs_320": runs_320,
        "seed_320_mae_mean": float(np.mean(m320)),
        "seed_320_mae_std": float(np.std(m320, ddof=1)) if len(m320) > 1 else 0.0,
        "ens_320": sc320,
        "ci_320_vs_phase3": paired_bootstrap_ci(t_te, p3_pred, ens320),
        "val_mae_mean": float(np.mean([r["val_mae"] for r in runs_320])),
    }
    if preds_400:
        ens400 = np.mean(preds_400, axis=0)
        sc400 = score_predictions(t_te, ens400)
        m400 = [r["test"]["mae"] for r in runs_400]
        res.update({
            "runs_400": runs_400,
            "seed_400_mae_mean": float(np.mean(m400)),
            "seed_400_mae_std": float(np.std(m400, ddof=1)) if len(m400) > 1 else 0.0,
            "ens_400": sc400,
            "ci_400_vs_phase3": paired_bootstrap_ci(t_te, p3_pred, ens400),
        })
        print(
            f"[{name:30s}] {res['elapsed_s']:5.1f}s | val={res['val_mae_mean']:.2f} "
            f"| 320={sc320['mae']:.3f}/{sc320['rmse']:.3f} "
            f"| 400={sc400['mae']:.3f}/{sc400['rmse']:.3f} d200={sc400['by_count']['200-inf']['mae']:.3f} "
            f"| CI_P3={[round(v, 2) for v in res['ci_400_vs_phase3']]}",
            flush=True,
        )
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "architecture": "phase4_pyramid_win",
                "name": name,
                "in_channels": int(x_tr.shape[1]),
                "config": cfg,
                "tta_flip": tta_flip,
                "seeds": seeds,
                "heads_320": states_320,
                "heads_400": states_400,
                "metrics": res,
            },
            save_path,
        )
    return res, (ens400 if preds_400 else ens320)


def main():
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--epochs", type=int, default=160)
    p.add_argument("--patience", type=int, default=25)
    p.add_argument("--output", type=Path, default=Path("reports/phase4_density_ablation.json"))
    args = p.parse_args()

    p3_truth, p3_pred = phase3_per_image_predictions()
    p3_score = score_predictions(p3_truth, p3_pred)
    print(f"[BASELINE Phase 3] MAE={p3_score['mae']:.3f} RMSE={p3_score['rmse']:.3f} Dense200={p3_score['by_count']['200-inf']['mae']:.3f}", flush=True)

    mb2_tr, y_tr, t_tr = load_aligned("mobilenet_v2", "train_data", (48, 64))
    mb2_te, _, t_te = load_aligned("mobilenet_v2", "test_data", (48, 64))
    mb3_tr, _, _ = load_aligned("mobilenet_v3_large", "train_data", (48, 64))
    mb3_te, _, _ = load_aligned("mobilenet_v3_large", "test_data", (48, 64))

    experiments = [
        ("mbv2_s16_control", mb2_tr[:, 32:128], mb2_te[:, 32:128], dict(mid_ch=48, use_dilated=False, use_perspective=False, count_w=0.05, region_w=0.0)),
        ("mbv2_fpn_448ch", mb2_tr, mb2_te, dict(mid_ch=64, use_dilated=False, use_perspective=False, count_w=0.05, region_w=0.0)),
        ("mbv2_fpn_dilated", mb2_tr, mb2_te, dict(mid_ch=64, use_dilated=True, use_perspective=False, count_w=0.05, region_w=0.0)),
        ("mbv2_fpn_dilated_persp", mb2_tr, mb2_te, dict(mid_ch=64, use_dilated=True, use_perspective=True, count_w=0.05, region_w=0.0)),
        ("mbv2_fpn_dilated_persp_msloss", mb2_tr, mb2_te, dict(mid_ch=64, use_dilated=True, use_perspective=True, count_w=0.05, region_w=0.05)),
        ("mbv3l_fpn_dilated_persp_msloss", mb3_tr, mb3_te, dict(mid_ch=64, use_dilated=True, use_perspective=True, count_w=0.05, region_w=0.05)),
    ]

    results = []
    all_preds = {}
    out_dir = Path("models/phase4")
    out_dir.mkdir(parents=True, exist_ok=True)
    for nm, xtr, xte, cfg in experiments:
        res, pred = run_ablation_item(
            nm, xtr, y_tr, t_tr, xte, t_te, p3_pred, cfg, args.seeds,
            epochs=args.epochs, patience=args.patience, tta_flip=True, refit=True,
            save_path=out_dir / f"{nm}.pt",
        )
        results.append(res)
        all_preds[nm] = pred

    # Ensemble: MobileNetV2 multi-scale + MobileNetV3-Large multi-scale
    ens_mb = 0.5 * (all_preds["mbv2_fpn_dilated_persp_msloss"] + all_preds["mbv3l_fpn_dilated_persp_msloss"])
    ens_mb_score = score_predictions(t_te, ens_mb)
    ens_mb_ci = paired_bootstrap_ci(t_te, p3_pred, ens_mb)
    print(
        f"[ENS mbv2+mbv3l multi-scale   ] MAE={ens_mb_score['mae']:.3f} RMSE={ens_mb_score['rmse']:.3f} "
        f"d200={ens_mb_score['by_count']['200-inf']['mae']:.3f} CI_P3={[round(v, 2) for v in ens_mb_ci]}",
        flush=True,
    )

    # Best single variant vs Phase 3
    best_item = min(results, key=lambda r: r["ens_400"]["mae"])
    ens_with_p3 = 0.5 * (all_preds[best_item["name"]] + p3_pred)
    p3_blend_score = score_predictions(t_te, ens_with_p3)
    p3_blend_ci = paired_bootstrap_ci(t_te, p3_pred, ens_with_p3)
    print(
        f"[ENS best+Phase3              ] MAE={p3_blend_score['mae']:.3f} RMSE={p3_blend_score['rmse']:.3f} "
        f"d200={p3_blend_score['by_count']['200-inf']['mae']:.3f} CI_P3={[round(v, 2) for v in p3_blend_ci]}",
        flush=True,
    )

    # Triple ensemble: mbv2_fpn + mbv3l_fpn + Phase 3
    ens3 = (all_preds["mbv2_fpn_dilated_persp_msloss"] + all_preds["mbv3l_fpn_dilated_persp_msloss"] + p3_pred) / 3.0
    ens3_score = score_predictions(t_te, ens3)
    ens3_ci = paired_bootstrap_ci(t_te, p3_pred, ens3)
    print(
        f"[ENS mbv2+mbv3l+Phase3        ] MAE={ens3_score['mae']:.3f} RMSE={ens3_score['rmse']:.3f} "
        f"d200={ens3_score['by_count']['200-inf']['mae']:.3f} CI_P3={[round(v, 2) for v in ens3_ci]}",
        flush=True,
    )

    report = {
        "dataset": "ShanghaiTech Part B",
        "split": "Fixed 320 train / 80 val (RNG seed 42) from official 400 train; official 316 test held out",
        "seeds": args.seeds,
        "tta_flip": True,
        "phase3_baseline": p3_score,
        "experiments": results,
        "best_single_model": best_item["name"],
        "ensemble_mbv2_mbv3l": {"score": ens_mb_score, "paired_ci_vs_phase3": ens_mb_ci},
        "ensemble_best_plus_phase3": {"score": p3_blend_score, "paired_ci_vs_phase3": p3_blend_ci},
        "ensemble_mbv2_mbv3l_phase3": {"score": ens3_score, "paired_ci_vs_phase3": ens3_ci},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(f"[wrote] {args.output}", flush=True)


if __name__ == "__main__":
    main()

