"""Multi-horizon, multi-seed, leak-free crowd forecasting evaluation and training.

Compares on identical chronological 60/20/20 splits (partitioned BEFORE windowing):
  1. Persistence baseline
  2. Linear trend baseline (OLS over input window)
  3. Univariate raw-target LSTM (legacy baseline architecture)
  4. Multivariate raw-target LSTM
  5. Multivariate residual-target LSTM (predicts y_{t+H} - y_t with LayerNorm + Dropout)
  6. 3-seed residual ensemble

Supports:
  - CUHK Mall Dataset (2,000 sequential frames with manual head-point annotations)
  - UMN Demo CSV (258 1 Hz samples, explicitly labeled YOLO pseudo-counts)

Saves JSON + reports paired bootstrap 95% CIs vs persistence and linear trend.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.io import loadmat

from ml.forecast import FEATURE_NAMES, make_lstm

ROOT = Path(__file__).resolve().parents[1]


def build_mall_dataframe(mall_root: Path) -> tuple[list[dict], dict]:
    """Build causal per-frame multivariate features from CUHK Mall dataset."""
    gt = loadmat(mall_root / "mall_gt.mat")
    counts = gt["count"].ravel().astype(np.float32)
    frames_gt = gt["frame"][0]
    img_dir = mall_root / "frames"
    rows = []
    prev_gray = None
    for i in range(len(counts)):
        pts = frames_gt[i][0, 0][0]  # (N, 2) x, y in 640x480
        pts = np.asarray(pts, dtype=np.float32) if pts.size else np.zeros((0, 2), dtype=np.float32)
        c = float(len(pts))
        # Equal-area 2x2 quadrant counts in frame t (causal, zero leakage)
        if len(pts) > 0:
            q_col = (pts[:, 0] >= 320.0).astype(int)
            q_row = (pts[:, 1] >= 240.0).astype(int)
            q_ids = 2 * q_row + q_col
            quads = [int(np.sum(q_ids == q)) for q in range(4)]
        else:
            quads = [0, 0, 0, 0]
        mean_q = float(c / 4.0)
        max_q = float(max(quads))
        # Causal inter-frame grayscale difference as motion proxy
        img_path = img_dir / f"seq_{i+1:06d}.jpg"
        gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if gray is not None and prev_gray is not None:
            diff = cv2.absdiff(gray, prev_gray)
            motion = float(np.clip(diff.mean() / 25.0, 0.0, 1.0))
        else:
            motion = 0.0
        prev_gray = gray
        delta = 0.0 if i == 0 else (c - float(rows[-1]["count"]))
        rows.append(
            {
                "sequence": "mall_cam_0",
                "timestamp": float(i),
                "count": c,
                "count_delta": delta,
                "density_mean": mean_q,
                "density_max_zone": max_q,
                "kinematic_score": motion,
                "target_count": c,
            }
        )
    meta = {
        "dataset": "CUHK Mall Dataset",
        "label_type": "Independent manual head-point annotations (NOT pseudo-labels)",
        "samples": len(rows),
        "segments": 1,
        "unit": "frames",
        "unit_note": (
            "Mall dataset ground truth provides sequential frame indices without exact "
            "per-frame wall-clock FPS metadata; horizons are reported in frames."
        ),
        "feature_note": (
            "Causal per-frame features from frame t only: manual count, delta, "
            "2x2 quadrant mean/max, and frame-diff motion proxy."
        ),
    }
    return rows, meta


def load_umn_csv(csv_path: Path) -> tuple[list[dict], dict]:
    """Load existing UMN 1 Hz pseudo-count CSV with causal features."""
    rows = []
    with csv_path.open(newline="") as f:
        reader = csv.DictReader(f)
        raw = list(reader)
    for idx, r in enumerate(raw):
        seq = r.get("sequence") or r.get("recording") or "seq-0"
        c = float(r["count"])
        same_prev = idx > 0 and (raw[idx - 1].get("sequence") or raw[idx - 1].get("recording") or "seq-0") == seq
        delta = c - float(raw[idx - 1]["count"]) if same_prev else 0.0
        rows.append(
            {
                "sequence": seq,
                "timestamp": float(r["timestamp"]),
                "count": c,
                "count_delta": float(r.get("count_delta", delta)),
                "density_mean": float(r.get("density_mean", c / 4.0)),
                "density_max_zone": float(r.get("density_max_zone", c / 2.0)),
                "kinematic_score": float(r.get("kinematic_score", 0.0)),
                "target_count": float(r.get("target_count", c)),
            }
        )
    meta = {
        "dataset": str(csv_path),
        "label_type": "YOLO-derived pseudo counts; NOT manual ground truth",
        "samples": len(rows),
        "segments": len({r["sequence"] for r in rows}),
        "unit": "seconds",
        "sample_rate_hz": 1.0,
    }
    return rows, meta


def split_chronological(rows: list[dict]):
    """Strict chronological 60/20/20 split BEFORE windowing."""
    n = len(rows)
    n_tr = int(0.6 * n)
    n_va = int(0.8 * n)
    return rows[:n_tr], rows[n_tr:n_va], rows[n_va:]


def make_windows(rows: list[dict], window: int, horizon: int, feature_names: list[str], step: float = 1.0):
    xs, ys = [], []
    for i in range(window, len(rows) - horizon + 1):
        part = rows[i - window : i + horizon]
        if len({r["sequence"] for r in part}) != 1:
            continue
        ts = np.asarray([float(r["timestamp"]) for r in part], dtype=np.float64)
        if not np.allclose(np.diff(ts), step, atol=0.1):
            continue
        seq = [[float(r[f]) for f in feature_names] for r in rows[i - window : i]]
        if "count_delta" in feature_names:
            d_idx = feature_names.index("count_delta")
            c_idx = feature_names.index("count")
            for j in range(window):
                seq[j][d_idx] = (seq[j][c_idx] - seq[j - 1][c_idx]) if j > 0 else 0.0
        xs.append(seq)
        ys.append(float(rows[i + horizon - 1]["target_count"]))
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)


def metrics(truth: np.ndarray, pred: np.ndarray) -> dict:
    err = pred - truth
    return {
        "n": int(len(truth)),
        "mae": float(np.abs(err).mean()),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "bias": float(err.mean()),
    }


def paired_bootstrap_ci(truth: np.ndarray, base: np.ndarray, cand: np.ndarray, n_boot: int = 10000, seed: int = 42):
    rng = np.random.default_rng(seed)
    delta = np.abs(base - truth) - np.abs(cand - truth)
    means = rng.choice(delta, size=(n_boot, len(delta)), replace=True).mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return [float(lo), float(hi)]


def linear_baseline(x_counts: np.ndarray, horizon: int) -> np.ndarray:
    """OLS slope extrapolation over the input count window."""
    w = x_counts.shape[1]
    t = np.arange(w, dtype=np.float32) - (w - 1)
    t_mean = t.mean()
    denom = float(np.sum((t - t_mean) ** 2))
    out = np.empty(len(x_counts), dtype=np.float32)
    for i, seq in enumerate(x_counts):
        slope = float(np.sum((t - t_mean) * (seq - seq.mean())) / max(denom, 1e-8))
        out[i] = max(0.0, float(seq[-1] + slope * horizon))
    return out


def damped_linear_baseline(x_counts: np.ndarray, horizon: int, damping: float = 0.5) -> np.ndarray:
    """Damped linear extrapolation (prevents runaway overshoot at long horizons)."""
    w = x_counts.shape[1]
    t = np.arange(w, dtype=np.float32) - (w - 1)
    t_mean = t.mean()
    denom = float(np.sum((t - t_mean) ** 2))
    out = np.empty(len(x_counts), dtype=np.float32)
    eff_h = sum(damping ** k for k in range(1, horizon + 1))
    for i, seq in enumerate(x_counts):
        slope = float(np.sum((t - t_mean) * (seq - seq.mean())) / max(denom, 1e-8))
        out[i] = max(0.0, float(seq[-1] + slope * eff_h))
    return out


def train_lstm_model(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    x_te: np.ndarray,
    seed: int,
    residual: bool = False,
    hidden_size: int | None = None,
    num_layers: int = 1,
    dropout: float = 0.0,
    epochs: int = 160,
    patience: int = 30,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-3,
    loss_type: str = "l1",
):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    f_mean = x_tr.reshape(-1, x_tr.shape[-1]).mean(axis=0)
    f_std = np.maximum(x_tr.reshape(-1, x_tr.shape[-1]).std(axis=0), 1e-6)
    if residual:
        d_tr = y_tr - x_tr[:, -1, 0]
        t_mean = float(d_tr.mean())
        t_std = float(max(d_tr.std(), 1e-6))
        y_tr_norm = (d_tr - t_mean) / t_std
    else:
        t_mean = float(f_mean[0])
        t_std = float(f_std[0])
        y_tr_norm = (y_tr - t_mean) / t_std

    model = make_lstm(
        input_size=x_tr.shape[-1],
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=lr * 0.02)

    x_tr_t = torch.tensor((x_tr - f_mean) / f_std, dtype=torch.float32)
    y_tr_t = torch.tensor(y_tr_norm, dtype=torch.float32)
    x_va_t = torch.tensor((x_va - f_mean) / f_std, dtype=torch.float32)
    x_te_t = torch.tensor((x_te - f_mean) / f_std, dtype=torch.float32)

    best_mae = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())

    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(y_tr))
        for start in range(0, len(order), batch_size):
            ids = order[start : start + batch_size]
            if len(ids) < 2:
                continue
            pred = model(x_tr_t[ids])
            if loss_type == "l1":
                loss = torch.nn.functional.l1_loss(pred, y_tr_t[ids])
            elif loss_type == "smooth_l1":
                loss = torch.nn.functional.smooth_l1_loss(pred, y_tr_t[ids], beta=0.5)
            else:
                loss = torch.nn.functional.mse_loss(pred, y_tr_t[ids])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.inference_mode():
            va_raw = model(x_va_t).numpy()
        va_pred = (x_va[:, -1, 0] + va_raw * t_std + t_mean) if residual else (va_raw * t_std + t_mean)
        va_pred = np.maximum(0.0, va_pred)
        va_mae = float(np.abs(va_pred - y_va).mean())
        if va_mae < best_mae:
            best_mae = va_mae
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= patience:
            break

    model.load_state_dict(best_state)
    model.eval()
    with torch.inference_mode():
        va_raw = model(x_va_t).numpy()
        te_raw = model(x_te_t).numpy()
    va_pred = np.maximum(0.0, (x_va[:, -1, 0] + va_raw * t_std + t_mean) if residual else (va_raw * t_std + t_mean))
    te_pred = np.maximum(0.0, (x_te[:, -1, 0] + te_raw * t_std + t_mean) if residual else (te_raw * t_std + t_mean))

    meta = {
        "input_size": int(x_tr.shape[-1]),
        "hidden_size": hidden_size,
        "num_layers": num_layers,
        "dropout": dropout,
        "residual": residual,
        "feature_mean": f_mean.tolist(),
        "feature_std": f_std.tolist(),
        "target_mean": t_mean,
        "target_std": t_std,
        "best_epoch": best_epoch,
        "validation_best_mae": best_mae,
        "seed": seed,
    }
    return best_state, meta, va_pred, te_pred


def evaluate_dataset(
    name: str,
    rows: list[dict],
    meta: dict,
    window: int = 12,
    horizons: tuple[int, ...] = (3, 5, 10),
    seeds: tuple[int, ...] = (42, 43, 44),
    epochs: int = 160,
):
    train_r, val_r, test_r = split_chronological(rows)
    uni_feats = ["count"]
    multi_feats = FEATURE_NAMES

    results = {"dataset_meta": meta, "window": window, "seeds": list(seeds), "horizons": {}}
    best_h10_bundle = None

    for h in horizons:
        xm_tr, ym_tr = make_windows(train_r, window, h, multi_feats)
        xm_va, ym_va = make_windows(val_r, window, h, multi_feats)
        xm_te, ym_te = make_windows(test_r, window, h, multi_feats)
        if len(ym_te) < 5 or len(ym_tr) < 20:
            results["horizons"][str(h)] = {"status": "insufficient_windows", "train": len(ym_tr), "val": len(ym_va), "test": len(ym_te)}
            continue
        xu_tr, yu_tr = xm_tr[:, :, :1], ym_tr
        xu_va, yu_va = xm_va[:, :, :1], ym_va
        xu_te, yu_te = xm_te[:, :, :1], ym_te

        persist_te = xm_te[:, -1, 0]
        linear_te = linear_baseline(xm_te[:, :, 0], h)
        damped_te = damped_linear_baseline(xm_te[:, :, 0], h, damping=0.6)

        h_res = {
            "train_windows": int(len(ym_tr)),
            "val_windows": int(len(ym_va)),
            "test_windows": int(len(ym_te)),
            "persistence": metrics(ym_te, persist_te),
            "linear_trend": metrics(ym_te, linear_te),
            "damped_linear": metrics(ym_te, damped_te),
        }

        variants = [
            ("univariate_lstm_raw", xu_tr, yu_tr, xu_va, yu_va, xu_te, dict(residual=False, hidden_size=None, num_layers=1, dropout=0.0, loss_type="smooth_l1"), uni_feats),
            ("multivariate_lstm_raw", xm_tr, ym_tr, xm_va, ym_va, xm_te, dict(residual=False, hidden_size=None, num_layers=1, dropout=0.0, loss_type="smooth_l1"), multi_feats),
            ("multivariate_lstm_residual", xm_tr, ym_tr, xm_va, ym_va, xm_te, dict(residual=True, hidden_size=64, num_layers=2, dropout=0.2, loss_type="l1"), multi_feats),
        ]

        for vname, xtr, ytr, xva, yva, xte, kwargs, fnames in variants:
            seed_metrics = []
            te_preds = []
            va_preds = []
            saved_models = []
            for s in seeds:
                st, mmeta, vp, tp = train_lstm_model(xtr, ytr, xva, yva, xte, seed=s, epochs=epochs, batch_size=64, **kwargs)
                print(f"  [{name} h={h} {vname} seed={s}] ep={mmeta['best_epoch']} val={mmeta['validation_best_mae']:.3f}", flush=True)
                sm = metrics(ym_te, tp)
                sm["seed"] = s
                sm["val_mae"] = mmeta["validation_best_mae"]
                sm["best_epoch"] = mmeta["best_epoch"]
                seed_metrics.append(sm)
                va_preds.append(vp)
                te_preds.append(tp)
                mmeta.update({"window": window, "horizon": h, "feature_names": fnames, "source": meta["dataset"], "recompute_delta": len(fnames) == 5})
                saved_models.append((st, mmeta))

            ens_te = np.mean(te_preds, axis=0)
            ens_va = np.mean(va_preds, axis=0)
            seed_maes = [m["mae"] for m in seed_metrics]
            seed_rmses = [m["rmse"] for m in seed_metrics]
            h_res[vname] = {
                "runs": seed_metrics,
                "seed_mae_mean": float(np.mean(seed_maes)),
                "seed_mae_std": float(np.std(seed_maes, ddof=1)) if len(seed_maes) > 1 else 0.0,
                "seed_rmse_mean": float(np.mean(seed_rmses)),
                "seed_rmse_std": float(np.std(seed_rmses, ddof=1)) if len(seed_rmses) > 1 else 0.0,
                "val_ensemble": metrics(ym_va, ens_va),
                "ensemble": metrics(ym_te, ens_te),
                "paired_ci_vs_persistence": paired_bootstrap_ci(ym_te, persist_te, ens_te),
                "paired_ci_vs_linear": paired_bootstrap_ci(ym_te, linear_te, ens_te),
            }
            if h == max(horizons) and vname == "multivariate_lstm_residual":
                best_idx = int(np.argmin([m["val_mae"] for m in seed_metrics]))
                best_h10_bundle = (saved_models[best_idx][0], saved_models[best_idx][1], h_res[vname]["ensemble"])

        results["horizons"][str(h)] = h_res
        print(
            f"[{name} h={h}] persist={h_res['persistence']['mae']:.3f}/{h_res['persistence']['rmse']:.3f} "
            f"| linear={h_res['linear_trend']['mae']:.3f}/{h_res['linear_trend']['rmse']:.3f} "
            f"| uni_raw={h_res['univariate_lstm_raw']['ensemble']['mae']:.3f}/{h_res['univariate_lstm_raw']['ensemble']['rmse']:.3f} "
            f"| mv_raw={h_res['multivariate_lstm_raw']['ensemble']['mae']:.3f}/{h_res['multivariate_lstm_raw']['ensemble']['rmse']:.3f} "
            f"| mv_res={h_res['multivariate_lstm_residual']['ensemble']['mae']:.3f}/{h_res['multivariate_lstm_residual']['ensemble']['rmse']:.3f}",
            flush=True,
        )

    return results, best_h10_bundle


def main():
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("--window", type=int, default=12)
    p.add_argument("--horizons", type=int, nargs="+", default=[3, 5, 10])
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--epochs", type=int, default=160)
    p.add_argument("--output", type=Path, default=ROOT / "reports/forecast_v3_evaluation.json")
    args = p.parse_args()

    out = {}
    mall_root = ROOT / "data/raw/mall_dataset/mall_dataset"
    if (mall_root / "mall_gt.mat").exists():
        print("[mall] building causal multivariate dataframe...", flush=True)
        mall_rows, mall_meta = build_mall_dataframe(mall_root)
        print(f"[mall] loaded {len(mall_rows)} frames", flush=True)
        # Export reproducible Mall CSV (derived from local dataset)
        out_csv = ROOT / "data/processed/mall_counts_multivariate.csv"
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with out_csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(mall_rows[0].keys()))
            writer.writeheader()
            writer.writerows(mall_rows)
        res_mall, bundle = evaluate_dataset("mall", mall_rows, mall_meta, args.window, tuple(args.horizons), tuple(args.seeds), args.epochs)
        out["mall"] = res_mall
        if bundle is not None:
            st, meta, ens = bundle
            p10 = res_mall["horizons"][str(max(args.horizons))]["persistence"]["mae"]
            if ens["mae"] < p10:
                torch.save({"state_dict": st, "metadata": meta}, ROOT / "models/forecast_v3.pt")
                print(f"[saved] models/forecast_v3.pt (h={max(args.horizons)} ens MAE={ens['mae']:.3f} < persist={p10:.3f})", flush=True)
            else:
                print(f"[kept baseline] candidate MAE={ens['mae']:.3f} >= persist={p10:.3f}", flush=True)

    umn_csv = ROOT / "data/processed/counts.csv"
    if umn_csv.exists():
        umn_rows, umn_meta = load_umn_csv(umn_csv)
        res_umn, _ = evaluate_dataset("umn_pseudo", umn_rows, umn_meta, window=8, horizons=tuple(args.horizons), seeds=tuple(args.seeds), epochs=args.epochs)
        out["umn_pseudo"] = res_umn

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2))
    print(f"[wrote] {args.output}", flush=True)


if __name__ == "__main__":
    main()

