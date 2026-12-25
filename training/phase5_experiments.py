"""Phase 5 controlled crowd-counting experiment pipeline (ShanghaiTech Part B).

Follows the exact 4-step protocol in CrowdShield_Accuracy_Improvement_Report.pdf:
  Step 01: Reproduce Phase 4 `mbv2_fpn_448ch` baseline (heads_320) on the 80
           validation images with flip averaging; compare cached vs live runtime
           predictions; save per-image signed errors, group squared-error shares,
           and the 20 largest misses.
  Step 02: Test regional loss (`region_w` in {0, 0.01, 0.05}, `count_w=0.05`)
           separately on the unchanged `mbv2_fpn_448ch` recipe (seeds 42, 43, 44).
  Step 03: Test 1.5x dense sampling for training images with 200+ people
           (fixed training steps per epoch) separately. Combine with best
           `region_w` ONLY if both improve validation independently.
  Step 04: Rank candidates by mean validation RMSE across seeds (rejecting any
           that worsen overall or 200+ validation MAE vs baseline). Freeze the
           winning recipe, refit on all 400 training images, and evaluate ONCE
           on the 316 official test images with paired 95% bootstrap CI and
           same-hardware speed measurement.

Strict hygiene: test_data is NEVER touched in Steps 01, 02, or 03.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ml.phase4_estimator import Phase4DensityEstimator
from ml.phase4_win import Phase4PyramidHead
from training.fast_phase4 import load_aligned
from training.phase4_density import paired_bootstrap_ci
from training.phase4_win import loss_fn, predict_eval
from training.train_density_v2 import discover

GROUPS = [(0, 50, "0-50"), (50, 100, "50-100"), (100, 150, "100-150"), (150, 200, "150-200"), (200, float("inf"), "200+")]
SEEDS = [42, 43, 44]


def group_label(count: float) -> str:
    for lo, hi, lbl in GROUPS:
        if lo <= count < hi:
            return lbl
    return "200+"


def detailed_scores(truth: np.ndarray, pred: np.ndarray) -> dict:
    """Compute overall & per-group MAE, RMSE, bias, under/overcounts, and SE share."""
    truth = np.asarray(truth, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    err = pred - truth
    abs_err = np.abs(err)
    sq_err = err ** 2
    total_sq = float(np.sum(sq_err))
    out = {
        "n": int(len(truth)),
        "mae": float(abs_err.mean()),
        "rmse": float(np.sqrt(sq_err.mean())),
        "bias": float(err.mean()),
        "undercount_n": int(np.sum(err < 0)),
        "overcount_n": int(np.sum(err > 0)),
        "total_squared_error": total_sq,
        "by_count": {},
    }
    for lo, hi, lbl in GROUPS:
        mask = (truth >= lo) & (truth < hi)
        if not mask.any():
            continue
        g_err = err[mask]
        g_sq = float(np.sum(sq_err[mask]))
        out["by_count"][lbl] = {
            "n": int(mask.sum()),
            "mae": float(np.abs(g_err).mean()),
            "rmse": float(np.sqrt(np.mean(g_err ** 2))),
            "bias": float(g_err.mean()),
            "undercount_n": int(np.sum(g_err < 0)),
            "overcount_n": int(np.sum(g_err > 0)),
            "squared_error_share_pct": float(100.0 * g_sq / max(total_sq, 1e-12)),
        }
    return out


def train_val_image_paths() -> list[Path]:
    directory = discover(Path("data/raw/ShanghaiTech")) / "train_data" / "images"
    files = sorted(directory.glob("*.jpg"))
    if len(files) != 400:
        raise ValueError(f"Expected 400 train images, found {len(files)}")
    return files


def step01_baseline_audit(baseline_path: Path, out_dir: Path) -> dict:
    """Reproduce `mbv2_fpn_448ch` (heads_320) on the 80 validation images."""
    print("\n=== STEP 01: Baseline validation audit (cached vs live runtime) ===", flush=True)
    x_tr, _, t_tr = load_aligned("mobilenet_v2", "train_data", (48, 64))
    order = np.random.default_rng(42).permutation(400)
    va_ids = order[:80]
    tr_ids = order[80:]
    img_paths = train_val_image_paths()

    bundle = torch.load(baseline_path, map_location="cpu", weights_only=True)
    cfg = bundle["config"]
    states_320 = bundle["heads_320"]
    head = Phase4PyramidHead(
        in_ch=int(bundle["in_channels"]),
        mid_ch=int(cfg.get("mid_ch", 64)),
        use_dilated=bool(cfg.get("use_dilated", False)),
        use_perspective=bool(cfg.get("use_perspective", False)),
    )
    per_seed_preds = []
    per_seed_metrics = []
    for seed, st in zip(bundle["seeds"], states_320):
        head.load_state_dict(st)
        p = predict_eval(head, x_tr, va_ids, tta_flip=True)
        per_seed_preds.append(p)
        sm = detailed_scores(t_tr[va_ids], p)
        sm["seed"] = int(seed)
        per_seed_metrics.append(sm)
        print(
            f"  [baseline seed={seed}] val_MAE={sm['mae']:.3f} val_RMSE={sm['rmse']:.3f} "
            f"val_200+_MAE={sm['by_count']['200+']['mae']:.3f}",
            flush=True,
        )

    cached_ens = np.mean(per_seed_preds, axis=0)

    # Live runtime predictions on the EXACT same 80 validation images
    est = Phase4DensityEstimator(baseline_path, use_refit=False, tta_flip=True)
    live_preds = []
    latencies_ms = []
    for idx in va_ids:
        bgr = cv2.imread(str(img_paths[idx]))
        t0 = time.perf_counter()
        out = est.predict(bgr)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        live_preds.append(float(out["count"]))
    live_ens = np.asarray(live_preds, dtype=np.float64)
    diffs = np.abs(cached_ens - live_ens)

    truth_va = t_tr[va_ids].astype(np.float64)
    ens_scores = detailed_scores(truth_va, cached_ens)
    live_scores = detailed_scores(truth_va, live_ens)

    # Save per-image CSV for all 80 validation images
    rows = []
    for pos, idx in enumerate(va_ids):
        t = float(truth_va[pos])
        cp = float(cached_ens[pos])
        lp = float(live_ens[pos])
        se = cp - t
        rows.append(
            {
                "val_pos": int(pos),
                "train_idx": int(idx),
                "image_id": img_paths[idx].name,
                "group": group_label(t),
                "true_count": int(round(t)),
                "cached_pred": round(cp, 3),
                "runtime_pred": round(lp, 3),
                "cache_runtime_abs_diff": round(abs(cp - lp), 5),
                "signed_error": round(se, 3),
                "abs_error": round(abs(se), 3),
                "squared_error": round(se ** 2, 3),
            }
        )
    rows_sorted = sorted(rows, key=lambda r: r["abs_error"], reverse=True)
    csv_path = out_dir / "phase5_val_misses.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows_sorted[0].keys()))
        writer.writeheader()
        writer.writerows(rows_sorted)

    top20 = rows_sorted[:20]
    top20_sq_share = 100.0 * sum(r["squared_error"] for r in top20) / max(ens_scores["total_squared_error"], 1e-12)
    top20_under = sum(1 for r in top20 if r["signed_error"] < 0)
    top20_over = sum(1 for r in top20 if r["signed_error"] > 0)

    train_group_counts = {
        lbl: int(np.sum((t_tr[tr_ids] >= lo) & (t_tr[tr_ids] < hi)))
        for lo, hi, lbl in GROUPS
    }
    val_group_counts = {
        lbl: int(np.sum((truth_va >= lo) & (truth_va < hi)))
        for lo, hi, lbl in GROUPS
    }

    report = {
        "step": "01_baseline_validation_audit",
        "baseline_bundle": str(baseline_path),
        "split": {"train_n": int(len(tr_ids)), "val_n": int(len(va_ids)), "train_groups": train_group_counts, "val_groups": val_group_counts},
        "tta_flip": True,
        "cache_vs_runtime_max_abs_diff": float(diffs.max()),
        "cache_vs_runtime_mean_abs_diff": float(diffs.mean()),
        "runtime_latency_mean_ms": float(np.mean(latencies_ms)),
        "runtime_latency_median_ms": float(np.median(latencies_ms)),
        "runtime_latency_p95_ms": float(np.quantile(latencies_ms, 0.95)),
        "per_seed_val": per_seed_metrics,
        "mean_seed_val_mae": float(np.mean([m["mae"] for m in per_seed_metrics])),
        "mean_seed_val_rmse": float(np.mean([m["rmse"] for m in per_seed_metrics])),
        "mean_seed_val_200_mae": float(np.mean([m["by_count"]["200+"]["mae"] for m in per_seed_metrics])),
        "ens_val_cached": ens_scores,
        "ens_val_runtime": live_scores,
        "top20_summary": {
            "squared_error_share_pct": float(top20_sq_share),
            "undercount_n": top20_under,
            "overcount_n": top20_over,
            "group_counts": {lbl: sum(1 for r in top20 if r["group"] == lbl) for _, _, lbl in GROUPS},
        },
        "top20_misses": top20,
        "misses_csv": str(csv_path),
    }
    print(
        f"  [baseline ENS] val_MAE={ens_scores['mae']:.3f} val_RMSE={ens_scores['rmse']:.3f} "
        f"val_200+_MAE={ens_scores['by_count']['200+']['mae']:.3f} "
        f"| mean_seed_RMSE={report['mean_seed_val_rmse']:.3f} "
        f"| cache_vs_live_max_diff={diffs.max():.5f} "
        f"| runtime={report['runtime_latency_mean_ms']:.1f}ms",
        flush=True,
    )
    print(
        f"  [top20] sq_err_share={top20_sq_share:.1f}% under={top20_under} over={top20_over} "
        f"groups={report['top20_summary']['group_counts']}",
        flush=True,
    )
    (out_dir / "phase5_step01_baseline_audit.json").write_text(json.dumps(report, indent=2))
    return report


def train_one_p5(
    x: torch.Tensor,
    x_nhwc: torch.Tensor,
    y: torch.Tensor,
    truth: np.ndarray,
    tr_ids: np.ndarray,
    va_ids: np.ndarray | None,
    seed: int,
    count_w: float = 0.05,
    region_w: float = 0.0,
    dense_weight: float = 1.0,
    epochs: int = 140,
    patience: int = 25,
    lr: float = 0.002,
    wd: float = 0.01,
):
    """Train exact `mbv2_fpn_448ch` architecture with configurable regional loss & dense sampling."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    H, W = x.shape[-2:]
    model = Phase4PyramidHead(
        in_ch=x.shape[1],
        mid_ch=64,
        use_dilated=False,
        use_perspective=False,
    ).to(memory_format=torch.channels_last)
    nn.init.constant_(model.out[0].bias, -4.0)
    avg = copy.deepcopy(model).requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=200, eta_min=lr * 0.01)

    patch_sizes = [12, 16, 20]
    n_steps = max(1, len(tr_ids) // 32)
    if dense_weight != 1.0:
        weights = np.where(truth[tr_ids] >= 200.0, dense_weight, 1.0).astype(np.float64)
        probs = weights / weights.sum()
    else:
        probs = None

    best_v = float("inf")
    best_ep = 0
    best_state = copy.deepcopy(avg.state_dict())

    for ep in range(1, epochs + 1):
        model.train()
        if probs is None:
            epoch_ids = rng.permutation(tr_ids)
        else:
            # Exact same number of training examples & batches/steps per epoch
            epoch_ids = rng.choice(tr_ids, size=len(tr_ids), replace=True, p=probs)
        for batch in np.array_split(epoch_ids, n_steps):
            sz = int(rng.choice(patch_sizes))
            r = rng.integers(0, H - sz + 1, (len(batch), 1, 1)) + np.arange(sz)[None, :, None]
            c = rng.integers(0, W - sz + 1, (len(batch), 1, 1)) + np.arange(sz)[None, None, :]
            bx = x_nhwc[batch[:, None, None], r, c].permute(0, 3, 1, 2).float()
            by = y[batch[:, None, None], r, c]
            if rng.random() < 0.5:
                bx = bx.flip(-1)
                by = by.flip(-1)
            pred = model(bx)
            loss = loss_fn(pred, by, count_w=count_w, region_w=region_w)
            opt.zero_grad(set_to_none=True)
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
            vmae = float(np.abs(predict_eval(avg, x, va_ids, tta_flip=False) - truth[va_ids]).mean())
            if vmae < best_v:
                best_v = vmae
                best_ep = ep
                best_state = copy.deepcopy(avg.state_dict())
            elif ep - best_ep >= patience:
                break

    if va_ids is None:
        return avg.state_dict(), epochs, None
    return best_state, best_ep, best_v


def run_candidate_val(
    name: str,
    x_tr: torch.Tensor,
    x_nhwc: torch.Tensor,
    y_tr: torch.Tensor,
    t_tr: np.ndarray,
    tr_ids: np.ndarray,
    va_ids: np.ndarray,
    count_w: float,
    region_w: float,
    dense_weight: float,
    model_dir: Path,
    epochs: int = 140,
    patience: int = 25,
) -> dict:
    """Train or reuse 3-seed validation candidate (ZERO test-set access)."""
    save_path = model_dir / f"{name}_val320.pt"
    head = Phase4PyramidHead(in_ch=x_tr.shape[1], mid_ch=64, use_dilated=False, use_perspective=False)

    if save_path.exists():
        saved = torch.load(save_path, map_location="cpu", weights_only=True)
        print(f"  [reused {name}]", flush=True)
        return saved["summary"]

    t0 = time.perf_counter()
    states, seed_metrics, seed_preds, selected_epochs = [], [], [], []
    for seed in SEEDS:
        st, ep, _ = train_one_p5(
            x_tr, x_nhwc, y_tr, t_tr, tr_ids, va_ids, seed,
            count_w=count_w, region_w=region_w, dense_weight=dense_weight,
            epochs=epochs, patience=patience,
        )
        head.load_state_dict(st)
        p_va = predict_eval(head, x_tr, va_ids, tta_flip=True)
        sm = detailed_scores(t_tr[va_ids], p_va)
        sm["seed"] = seed
        sm["epochs"] = ep
        seed_metrics.append(sm)
        seed_preds.append(p_va)
        states.append(st)
        selected_epochs.append(ep)
        print(
            f"  [{name} seed={seed}] ep={ep:3d} val_MAE={sm['mae']:.3f} "
            f"val_RMSE={sm['rmse']:.3f} val_200+_MAE={sm['by_count']['200+']['mae']:.3f}",
            flush=True,
        )

    ens_va = np.mean(seed_preds, axis=0)
    ens_scores = detailed_scores(t_tr[va_ids], ens_va)
    summary = {
        "name": name,
        "count_w": count_w,
        "region_w": region_w,
        "dense_weight": dense_weight,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "seeds": SEEDS,
        "selected_epochs": selected_epochs,
        "per_seed_val": seed_metrics,
        "mean_seed_val_mae": float(np.mean([m["mae"] for m in seed_metrics])),
        "mean_seed_val_rmse": float(np.mean([m["rmse"] for m in seed_metrics])),
        "mean_seed_val_200_mae": float(np.mean([m["by_count"]["200+"]["mae"] for m in seed_metrics])),
        "ens_val": ens_scores,
    }
    torch.save(
        {
            "architecture": "phase4_pyramid_win",
            "name": name,
            "in_channels": int(x_tr.shape[1]),
            "config": {"mid_ch": 64, "use_dilated": False, "use_perspective": False, "count_w": count_w, "region_w": region_w, "dense_weight": dense_weight},
            "seeds": SEEDS,
            "selected_epochs": selected_epochs,
            "heads_320": states,
            "summary": summary,
        },
        save_path,
    )
    print(
        f"  => [{name}] mean_seed_RMSE={summary['mean_seed_val_rmse']:.3f} "
        f"mean_seed_MAE={summary['mean_seed_val_mae']:.3f} "
        f"mean_seed_200+_MAE={summary['mean_seed_val_200_mae']:.3f} "
        f"| ENS val={ens_scores['mae']:.3f}/{ens_scores['rmse']:.3f} d200={ens_scores['by_count']['200+']['mae']:.3f} "
        f"({summary['elapsed_s']:.1f}s)",
        flush=True,
    )
    return summary


def improves_over_baseline(cand: dict, base: dict) -> dict:
    """Check PDF selection gates strictly on validation metrics."""
    rmse_ok = cand["mean_seed_val_rmse"] < base["mean_seed_val_rmse"]
    mae_ok = cand["mean_seed_val_mae"] <= base["mean_seed_val_mae"]
    d200_ok = cand["mean_seed_val_200_mae"] <= base["mean_seed_val_200_mae"]
    return {
        "rmse_improved": bool(rmse_ok),
        "overall_mae_not_worse": bool(mae_ok),
        "dense_200_mae_not_worse": bool(d200_ok),
        "passes_all_gates": bool(rmse_ok and mae_ok and d200_ok),
        "delta_mean_seed_rmse": float(cand["mean_seed_val_rmse"] - base["mean_seed_val_rmse"]),
        "delta_mean_seed_mae": float(cand["mean_seed_val_mae"] - base["mean_seed_val_mae"]),
        "delta_mean_seed_200_mae": float(cand["mean_seed_val_200_mae"] - base["mean_seed_val_200_mae"]),
    }


def step04_refit_and_single_test_eval(
    winner: dict,
    x_tr: torch.Tensor,
    x_nhwc: torch.Tensor,
    y_tr: torch.Tensor,
    t_tr: np.ndarray,
    baseline_path: Path,
    model_dir: Path,
    out_dir: Path,
) -> dict:
    """Refit frozen winning recipe on all 400 train images, evaluate ONCE on 316 test."""
    print(f"\n=== STEP 04: Refit frozen recipe `{winner['name']}` on 400 train & single test eval ===", flush=True)
    x_te, _, t_te = load_aligned("mobilenet_v2", "test_data", (48, 64))
    te_ids = np.arange(len(t_te))

    # Load baseline Phase 4 predictions on the exact same 316 test images
    b_p4 = torch.load(baseline_path, map_location="cpu", weights_only=True)
    head = Phase4PyramidHead(in_ch=int(b_p4["in_channels"]), mid_ch=64, use_dilated=False, use_perspective=False)
    p4_seed_preds = []
    for st in b_p4["heads_400"]:
        head.load_state_dict(st)
        p4_seed_preds.append(predict_eval(head, x_te, te_ids, tta_flip=True))
    p4_pred = np.mean(p4_seed_preds, axis=0)
    p4_scores = detailed_scores(t_te, p4_pred)

    # Also record Phase 3 baseline on the exact same test set for progression table
    p3_cache = np.load("runtime/phase3_test_preds.npz")
    assert np.allclose(p3_cache["truth"], t_te)
    p3_pred = p3_cache["pred"]
    p3_scores = detailed_scores(t_te, p3_pred)

    # Refit winning recipe on all 400 training images with the val-selected epoch counts
    refit_path = model_dir / f"{winner['name']}_refit400.pt"
    if refit_path.exists():
        rb = torch.load(refit_path, map_location="cpu", weights_only=True)
        states_400 = rb["heads_400"]
        print(f"  [reused refit {refit_path.name}]", flush=True)
    else:
        states_400 = []
        for seed, ep in zip(SEEDS, winner["selected_epochs"]):
            st400, _, _ = train_one_p5(
                x_tr, x_nhwc, y_tr, t_tr, np.arange(400), None, seed,
                count_w=winner["count_w"], region_w=winner["region_w"], dense_weight=winner["dense_weight"],
                epochs=ep, patience=25,
            )
            states_400.append(st400)
            print(f"  [refit400 {winner['name']} seed={seed}] epochs={ep}", flush=True)
        torch.save(
            {
                "architecture": "phase4_pyramid_win",
                "name": winner["name"],
                "in_channels": int(x_tr.shape[1]),
                "config": {
                    "mid_ch": 64,
                    "use_dilated": False,
                    "use_perspective": False,
                    "count_w": winner["count_w"],
                    "region_w": winner["region_w"],
                    "dense_weight": winner["dense_weight"],
                },
                "tta_flip": True,
                "seeds": SEEDS,
                "selected_epochs": winner["selected_epochs"],
                "heads_400": states_400,
                "val_summary": winner,
            },
            refit_path,
        )

    p5_seed_preds = []
    p5_seed_metrics = []
    for seed, st in zip(SEEDS, states_400):
        head.load_state_dict(st)
        p = predict_eval(head, x_te, te_ids, tta_flip=True)
        p5_seed_preds.append(p)
        sm = detailed_scores(t_te, p)
        sm["seed"] = seed
        p5_seed_metrics.append(sm)
    p5_pred = np.mean(p5_seed_preds, axis=0)
    p5_scores = detailed_scores(t_te, p5_pred)

    ci_vs_p4 = paired_bootstrap_ci(t_te, p4_pred, p5_pred)
    ci_vs_p3 = paired_bootstrap_ci(t_te, p3_pred, p5_pred)

    # Same-hardware speed comparison (20 test images)
    img_dir = discover(Path("data/raw/ShanghaiTech")) / "test_data" / "images"
    sample_imgs = [cv2.imread(str(p)) for p in sorted(img_dir.glob("*.jpg"))[:20]]

    def time_est(bundle_file: Path) -> dict:
        est = Phase4DensityEstimator(bundle_file, use_refit=True, tta_flip=True)
        est.predict(sample_imgs[0])  # warmup
        lats = []
        for im in sample_imgs:
            t0 = time.perf_counter()
            est.predict(im)
            lats.append((time.perf_counter() - t0) * 1000.0)
        return {
            "n": len(lats),
            "mean_ms": float(np.mean(lats)),
            "median_ms": float(np.median(lats)),
            "p95_ms": float(np.quantile(lats, 0.95)),
            "fps": float(1000.0 / max(np.mean(lats), 1e-6)),
        }

    speed_p4 = time_est(baseline_path)
    speed_p5 = time_est(refit_path)

    targets = {
        "overall_mae_le_9_50": bool(p5_scores["mae"] <= 9.50),
        "overall_rmse_le_16_50_milestone": bool(p5_scores["rmse"] <= 16.50),
        "overall_rmse_le_15_00_strict": bool(p5_scores["rmse"] <= 15.00),
        "dense_200_mae_le_25_00": bool(p5_scores["by_count"]["200+"]["mae"] <= 25.00),
    }
    all_strict = all(targets.values())
    beats_p4_mae = p5_scores["mae"] < p4_scores["mae"]
    beats_p4_rmse = p5_scores["rmse"] < p4_scores["rmse"]
    beats_p4_200 = p5_scores["by_count"]["200+"]["mae"] < p4_scores["by_count"]["200+"]["mae"]
    recommend = "promote_phase5" if (beats_p4_mae and beats_p4_rmse and beats_p4_200) else "retain_phase4"

    result = {
        "step": "04_frozen_refit_and_single_test_eval",
        "selected_recipe": winner["name"],
        "config": {
            "count_w": winner["count_w"],
            "region_w": winner["region_w"],
            "dense_weight": winner["dense_weight"],
            "selected_epochs": winner["selected_epochs"],
        },
        "refit_bundle": str(refit_path),
        "phase3_test": p3_scores,
        "phase4_test": p4_scores,
        "phase5_per_seed_test": p5_seed_metrics,
        "phase5_test": p5_scores,
        "paired_bootstrap_95ci_mae_improvement_vs_phase4": ci_vs_p4,
        "paired_bootstrap_95ci_mae_improvement_vs_phase3": ci_vs_p3,
        "same_hardware_speed_20_imgs": {"phase4": speed_p4, "phase5": speed_p5},
        "targets": targets,
        "all_strict_targets_met": all_strict,
        "recommendation": recommend,
    }
    print(
        f"  [TEST Phase 4] MAE={p4_scores['mae']:.3f} RMSE={p4_scores['rmse']:.3f} d200={p4_scores['by_count']['200+']['mae']:.3f}\n"
        f"  [TEST Phase 5] MAE={p5_scores['mae']:.3f} RMSE={p5_scores['rmse']:.3f} d200={p5_scores['by_count']['200+']['mae']:.3f} "
        f"| CI_vs_P4={[round(v, 3) for v in ci_vs_p4]} | rec={recommend}",
        flush=True,
    )
    (out_dir / "phase5_step04_test_result.json").write_text(json.dumps(result, indent=2))
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--step", choices=["all", "1", "234"], default="all")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--epochs", type=int, default=140)
    p.add_argument("--patience", type=int, default=25)
    args = p.parse_args()

    torch.set_num_threads(args.threads)
    baseline_path = Path("models/phase4/mbv2_fpn_448ch.pt")
    model_dir = Path("models/phase5")
    out_dir = Path("reports")
    model_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Step 01
    step01_file = out_dir / "phase5_step01_baseline_audit.json"
    if args.step in ("all", "1") or not step01_file.exists():
        base_audit = step01_baseline_audit(baseline_path, out_dir)
    else:
        base_audit = json.loads(step01_file.read_text())
    if args.step == "1":
        return

    x_tr, y_tr, t_tr = load_aligned("mobilenet_v2", "train_data", (48, 64))
    x_nhwc = x_tr.permute(0, 2, 3, 1).contiguous()
    order = np.random.default_rng(42).permutation(400)
    va_ids = order[:80]
    tr_ids = order[80:]

    # Baseline summary loaded directly from Step 01 (exact mbv2_fpn_448ch heads_320)
    base_summary = {
        "name": "baseline_region0_dense1",
        "count_w": 0.05,
        "region_w": 0.0,
        "dense_weight": 1.0,
        "selected_epochs": [int(r["epochs"]) for r in torch.load(baseline_path, map_location="cpu", weights_only=True)["metrics"]["runs_320"]],
        "mean_seed_val_mae": base_audit["mean_seed_val_mae"],
        "mean_seed_val_rmse": base_audit["mean_seed_val_rmse"],
        "mean_seed_val_200_mae": base_audit["mean_seed_val_200_mae"],
        "ens_val": base_audit["ens_val_cached"],
    }

    # Step 02: Regional loss ablation (region_w in {0.01, 0.05}; 0 is baseline)
    print("\n=== STEP 02: Regional loss ablation on unchanged mbv2_fpn_448ch (val only) ===", flush=True)
    cands = [base_summary]
    r01 = run_candidate_val("p5_region_0p01", x_tr, x_nhwc, y_tr, t_tr, tr_ids, va_ids, 0.05, 0.01, 1.0, model_dir, args.epochs, args.patience)
    r05 = run_candidate_val("p5_region_0p05", x_tr, x_nhwc, y_tr, t_tr, tr_ids, va_ids, 0.05, 0.05, 1.0, model_dir, args.epochs, args.patience)
    r01["gates"] = improves_over_baseline(r01, base_summary)
    r05["gates"] = improves_over_baseline(r05, base_summary)
    cands.extend([r01, r05])

    # Step 03: Dense sampling ablation (1.5x weight for 200+ training images, fixed steps)
    print("\n=== STEP 03: Dense 200+ 1.5x sampling ablation (val only) ===", flush=True)
    d15 = run_candidate_val("p5_dense_1p5x", x_tr, x_nhwc, y_tr, t_tr, tr_ids, va_ids, 0.05, 0.0, 1.5, model_dir, args.epochs, args.patience)
    d15["gates"] = improves_over_baseline(d15, base_summary)
    cands.append(d15)

    # Conditional combination ONLY if BOTH regional loss AND dense sampling pass validation independently
    passing_regions = [c for c in (r01, r05) if c["gates"]["passes_all_gates"]]
    combo = None
    if passing_regions and d15["gates"]["passes_all_gates"]:
        best_reg = min(passing_regions, key=lambda c: c["mean_seed_val_rmse"])
        print(
            f"\n=== STEP 03b: Combining winning region_w={best_reg['region_w']} + dense_weight=1.5 ===",
            flush=True,
        )
        combo = run_candidate_val(
            f"p5_combo_r{str(best_reg['region_w']).replace('.', 'p')}_d1p5x",
            x_tr, x_nhwc, y_tr, t_tr, tr_ids, va_ids, 0.05, best_reg["region_w"], 1.5,
            model_dir, args.epochs, args.patience,
        )
        combo["gates"] = improves_over_baseline(combo, base_summary)
        cands.append(combo)
    else:
        print(
            f"\n=== STEP 03b: Skipped combination (passing_regions={len(passing_regions)}, "
            f"dense_passed={d15['gates']['passes_all_gates']}) ===",
            flush=True,
        )

    # Save Steps 02 & 03 validation report BEFORE touching test set
    val_report = {
        "step": "02_03_validation_ablations",
        "baseline": base_summary,
        "candidates": cands,
    }
    (out_dir / "phase5_validation_ablations.json").write_text(json.dumps(val_report, indent=2))

    # Select winner strictly by mean validation RMSE among candidates passing all gates
    eligible = [c for c in cands[1:] if c["gates"]["passes_all_gates"]]
    if not eligible:
        print("\n=== STEP 04: No candidate passed all validation gates over baseline; keeping Phase 4! ===", flush=True)
        final_res = {
            "step": "04_selection_decision",
            "selected_recipe": "retain_phase4_mbv2_fpn_448ch",
            "reason": "No Phase 5 candidate simultaneously improved mean validation RMSE without worsening overall or 200+ validation MAE.",
            "test_set_reused": False,
        }
        (out_dir / "phase5_step04_test_result.json").write_text(json.dumps(final_res, indent=2))
        return

    winner = min(eligible, key=lambda c: c["mean_seed_val_rmse"])
    print(f"\nSELECTED WINNER (val only): {winner['name']} (mean_seed_RMSE={winner['mean_seed_val_rmse']:.3f})", flush=True)
    step04_refit_and_single_test_eval(winner, x_tr, x_nhwc, y_tr, t_tr, baseline_path, model_dir, out_dir)


if __name__ == "__main__":
    main()
