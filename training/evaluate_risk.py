"""Reproducible risk-assessment, adaptive-weight, and OpenClaw evaluation harness.

Evaluates labelled incident / non-incident video histories without data leakage
and computes: Precision, Recall, F1-score, PR-AUC, False alerts per hour,
Missed incident rate, and Early warning lead time (seconds), all with
bootstrap 95% confidence intervals.

Never fabricates labels or metrics: if no labelled manifest is supplied,
reports unlabelled audit statistics from existing runtime jobs only.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from ml.alert_verifier import OpenClawAlertVerifier
from ml.risk import AlertDebouncer, assess


def compute_pr_auc(y_true: np.ndarray, y_scores: np.ndarray) -> float | None:
    """Compute exact Average Precision (PR-AUC) using NumPy only."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_scores = np.asarray(y_scores, dtype=np.float64)
    n_pos = int(y_true.sum())
    if n_pos == 0 or len(y_true) == 0:
        return None
    order = np.argsort(-y_scores, kind="mergesort")
    y_sorted = y_true[order]
    tp = np.cumsum(y_sorted)
    fp = np.cumsum(1.0 - y_sorted)
    # Tied scores share a threshold, independent of manifest row order.
    ends=np.r_[np.diff(y_scores[order])!=0,True]
    tp,fp=tp[ends],fp[ends]
    precision = tp / np.maximum(tp + fp, 1e-12)
    recall = tp / n_pos
    # Step-wise average precision (standard sklearn average_precision_score)
    recall_prev = np.concatenate(([0.0], recall[:-1]))
    return float(np.sum((recall - recall_prev) * precision))


def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_scores: np.ndarray | None = None,
    total_hours: float = 0.0,
    false_alert_count: int | None = None,
    lead_times: list[float] | None = None,
) -> dict:
    y_true = np.asarray(y_true, dtype=bool)
    y_pred = np.asarray(y_pred, dtype=bool)
    tp = int(np.sum(y_true & y_pred))
    fp = int(np.sum(~y_true & y_pred))
    fn = int(np.sum(y_true & ~y_pred))
    tn = int(np.sum(~y_true & ~y_pred))
    precision = tp / (tp + fp) if (tp + fp) > 0 else None
    recall = tp / (tp + fn) if (tp + fn) > 0 else None
    f1 = (
        (2 * precision * recall / (precision + recall))
        if (precision is not None and recall is not None and (precision + recall) > 0)
        else (0.0 if (precision == 0.0 or recall == 0.0) else None)
    )
    missed_rate = (fn / (tp + fn)) if (tp + fn) > 0 else None
    fa_count = fp if false_alert_count is None else int(false_alert_count)
    fa_per_hour = (fa_count / total_hours) if total_hours > 0 else None
    pr_auc = compute_pr_auc(y_true, y_scores) if y_scores is not None else None
    lead_summary = None
    if lead_times:
        arr = np.asarray(lead_times, dtype=np.float64)
        lead_summary = {
            "n": int(len(arr)),
            "mean_s": float(arr.mean()),
            "median_s": float(np.median(arr)),
            "p10_s": float(np.quantile(arr, 0.10)),
            "p90_s": float(np.quantile(arr, 0.90)),
            "min_s": float(arr.min()),
        }
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "pr_auc": pr_auc,
        "missed_incident_rate": missed_rate,
        "false_alerts": fa_count,
        "non_incident_hours": total_hours if total_hours > 0 else None,
        "false_alerts_per_hour": fa_per_hour,
        "lead_time": lead_summary,
    }


def bootstrap_ci_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_scores: np.ndarray, n_boot: int = 2000, seed: int = 42) -> dict:
    """Clip-level bootstrap 95% confidence intervals."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    if n < 2:
        return {}
    precs, recs, f1s, aucs = [], [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt, yp, ys = y_true[idx], y_pred[idx], y_scores[idx]
        if yt.sum() == 0 or (~yt).sum() == 0:
            continue
        m = classification_metrics(yt, yp, ys)
        if m["precision"] is not None:
            precs.append(m["precision"])
        if m["recall"] is not None:
            recs.append(m["recall"])
        if m["f1"] is not None:
            f1s.append(m["f1"])
        if m["pr_auc"] is not None:
            aucs.append(m["pr_auc"])
    out = {}
    for name, vals in [("precision", precs), ("recall", recs), ("f1", f1s), ("pr_auc", aucs)]:
        if len(vals) >= 10:
            lo, hi = np.quantile(vals, [0.025, 0.975])
            out[name] = [float(lo), float(hi)]
    return out


def extract_features_from_sample(z: dict) -> np.ndarray:
    """Extract normalized 4-D fusion features [density, occupancy, movement, forecast]."""
    cap = float(z.get("capacity") or 0)
    count = float(z.get("count") or 0)
    density = float(z.get("density_count") if z.get("density_count") is not None else count)
    occ = min(1.0, max(0.0, count / cap)) if cap > 0 else 0.0
    dens = min(1.0, max(0.0, density / cap)) if cap > 0 else 0.0
    motion = z.get("motion") or {}
    reversal = float(motion.get("reversal_fraction") or 0.0)
    sudden = float(motion.get("sudden_motion_fraction") or 0.0)
    stalled = float(motion.get("stalled_fraction") or 0.0)
    box_mov = min(1.0, 0.6 * reversal + 0.3 * sudden + 0.1 * stalled * min(occ, 1.0))
    pose = z.get("pose_score")
    mov = min(1.0, max(0.0, float(pose))) if pose is not None else box_mov
    future = (z.get("forecast") or {}).get("count")
    fc = min(1.0, max(0.0, (float(future) - count) / cap)) if (future is not None and cap > 0) else 0.0
    return np.array([dens, occ, mov, fc], dtype=np.float64)


def fit_adaptive_weights(X: np.ndarray, y: np.ndarray, l2: float = 1.0) -> dict:
    """Fit non-negative L2-regularized logistic fusion weights strictly on training clips."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(np.unique(y)) < 2:
        raise ValueError("Need both incident and non-incident examples to fit adaptive weights")

    def loss_and_grad(params):
        w = params[:4]
        b = params[4]
        logits = np.clip(X @ w + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-logits))
        bce = -np.mean(y * np.log(np.maximum(p, 1e-12)) + (1.0 - y) * np.log(np.maximum(1.0 - p, 1e-12)))
        reg = 0.5 * l2 * np.sum(w ** 2) / len(y)
        err = (p - y) / len(y)
        gw = X.T @ err + (l2 / len(y)) * w
        gb = float(np.sum(err))
        return float(bce + reg), np.concatenate([gw, [gb]])

    res = minimize(
        loss_and_grad,
        x0=np.array([0.35, 0.25, 0.25, 0.15, -0.5]),
        jac=True,
        bounds=[(0.0, 10.0)] * 4 + [(-10.0, 10.0)],
        method="L-BFGS-B",
    )
    w = np.maximum(0.0, res.x[:4])
    total = float(w.sum())
    if total <= 1e-9:
        w = np.array([0.35, 0.25, 0.25, 0.15])
        total = 1.0
    wn = w / total
    return {
        "weights": {
            "density": float(wn[0]),
            "occupancy": float(wn[1]),
            "movement": float(wn[2]),
            "forecast": float(wn[3]),
        },
        "raw_weights": [float(v) for v in w],
        "bias": float(res.x[4]),
        "l2": l2,
        "validated": False,
    }


def replay_clip(history: list[dict], zone_id: str, variant: str, weights: dict | None = None):
    """Replay a single clip history and return (alerted, max_score, first_alert_t, alert_count)."""
    debouncer = AlertDebouncer()
    max_score = 0.0
    first_alert_t = None
    alert_count = 0
    for sample in history:
        if sample.get("scene_cut"):
            debouncer = AlertDebouncer()
        z = next((item for item in sample.get("zones", []) if item.get("id") == zone_id), None)
        if z is None:
            continue
        count = z["count"]
        cap = z.get("capacity")
        density = z.get("density_count")
        motion = z.get("motion") or {}
        pose = z.get("pose_score")
        forecast = z.get("forecast") or {}

        if variant == "occupancy_only":
            risk = assess(count, cap, {}, {}, None, None)
        elif variant == "density_only":
            risk = assess(density if density is not None else count, cap, {}, {}, None, None)
        elif variant == "occupancy_motion":
            risk = assess(count, cap, motion, {}, None, None)
        elif variant == "occupancy_motion_pose":
            risk = assess(count, cap, motion, {}, density, pose)
        elif variant == "static_fusion":
            risk = assess(count, cap, motion, forecast, density, pose, weights=None)
        elif variant == "adaptive_fusion":
            risk = assess(count, cap, motion, forecast, density, pose, weights=weights)
        else:
            raise ValueError(f"Unknown variant: {variant}")

        sc = float(risk["score"]) if risk.get("score") is not None else 0.0
        max_score = max(max_score, sc)
        if debouncer.update(zone_id, sample["timestamp"], risk):
            alert_count += 1
            if first_alert_t is None:
                first_alert_t = float(sample["timestamp"])
    return alert_count > 0, max_score, first_alert_t, alert_count


def evaluate_manifest(manifest_path: Path, run_openclaw: bool = False) -> dict:
    rows = json.loads(manifest_path.read_text())
    if not rows:
        raise ValueError("Manifest is empty")
    for r in rows:
        if type(r.get("incident")) is not bool:
            raise ValueError("Each manifest entry must have boolean 'incident'")

    # Group clips by recording ID for leak-free Leave-One-Recording-Out adaptive weight CV
    histories = [json.loads(Path(r["history"]).read_text()) for r in rows]
    recordings = [r.get("recording") or Path(r["history"]).stem for r in rows]
    y_true = np.array([r["incident"] for r in rows], dtype=bool)
    durations_s = []
    clip_feats = []
    for r, hist in zip(rows, histories):
        if "duration_s" in r:
            durations_s.append(float(r["duration_s"]))
        elif len(hist) >= 2:
            durations_s.append(float(hist[-1]["timestamp"] - hist[0]["timestamp"]))
        else:
            durations_s.append(0.0)
        z_samples = [
            extract_features_from_sample(z)
            for s in hist
            for z in s.get("zones", [])
            if z.get("id") == r["zone"]
        ]
        if not z_samples:raise ValueError("Missing zone samples in manifest history")
        clip_feats.append(np.max(z_samples,axis=0))
    clip_X = np.vstack(clip_feats)
    non_incident_hours = sum(d for d, inc in zip(durations_s, y_true) if not inc) / 3600.0

    variants = ["occupancy_only", "density_only", "occupancy_motion", "occupancy_motion_pose", "static_fusion"]
    results = {}

    for v in variants:
        preds, scores, leads = [], [], []
        fa_total = 0
        for r, hist in zip(rows, histories):
            alerted, sc, first_t, cnt = replay_clip(hist, r["zone"], v)
            preds.append(alerted)
            scores.append(sc / 100.0)
            if not r["incident"]:
                fa_total += cnt
            elif alerted and r.get("incident_start_s") is not None and first_t is not None:
                leads.append(float(r["incident_start_s"]) - first_t)
        yt, yp, ys = y_true, np.array(preds, bool), np.array(scores, float)
        m = classification_metrics(yt, yp, ys, non_incident_hours, fa_total, leads)
        m["confusion_matrix_tn_fp_fn_tp"]=[[m["tn"],m["fp"]],[m["fn"],m["tp"]]]
        m["pr_curve"]=[dict(threshold=float(t),precision=float(yt[ys>=t].mean()),recall=float((yt & (ys>=t)).sum()/yt.sum())) for t in np.unique(ys)[::-1]] if yt.any() else []
        m["ci_95"] = bootstrap_ci_metrics(yt, yp, ys)
        results[v] = m

    # Leak-free Leave-One-Recording-Out CV for adaptive weights
    unique_recs = sorted(set(recordings))
    if len(unique_recs) >= 4 and y_true.sum() >= 2 and (~y_true).sum() >= 2:
        cv_preds, cv_scores, cv_leads = [], [], []
        fa_total = 0
        fold_weights = []
        for idx, (r, hist, rec) in enumerate(zip(rows, histories, recordings)):
            tr_mask = np.array([g != rec for g in recordings], dtype=bool)
            if len(np.unique(y_true[tr_mask])) < 2:
                w_cfg = None
            else:
                w_cfg = fit_adaptive_weights(clip_X[tr_mask], y_true[tr_mask])
                fold_weights.append(w_cfg["weights"])
            w_arg = w_cfg["weights"] if w_cfg else None
            alerted, sc, first_t, cnt = replay_clip(hist, r["zone"], "adaptive_fusion", weights=w_arg)
            cv_preds.append(alerted)
            cv_scores.append(sc / 100.0)
            if not r["incident"]:
                fa_total += cnt
            elif alerted and r.get("incident_start_s") is not None and first_t is not None:
                cv_leads.append(float(r["incident_start_s"]) - first_t)
        yt, yp, ys = y_true, np.array(cv_preds, bool), np.array(cv_scores, float)
        m = classification_metrics(yt, yp, ys, non_incident_hours, fa_total, cv_leads)
        m["confusion_matrix_tn_fp_fn_tp"]=[[m["tn"],m["fp"]],[m["fn"],m["tp"]]]
        m["pr_curve"]=[dict(threshold=float(t),precision=float(yt[ys>=t].mean()),recall=float((yt & (ys>=t)).sum()/yt.sum())) for t in np.unique(ys)[::-1]] if yt.any() else []
        m["ci_95"] = bootstrap_ci_metrics(yt, yp, ys)
        if fold_weights:
            m["mean_cv_weights"] = {
                k: float(np.mean([fw[k] for fw in fold_weights]))
                for k in ("density", "occupancy", "movement", "forecast")
            }
        results["adaptive_fusion_loro_cv"] = m
    else:
        results["adaptive_fusion_loro_cv"] = {
            "status": "insufficient_recordings_for_cv",
            "note": "Need >=4 unique recordings with >=2 incident and >=2 non-incident clips",
        }

    # Optional OpenClaw second-opinion ablation
    if run_openclaw:
        verifier = OpenClawAlertVerifier()
        oc_preds, oc_scores, oc_leads, latencies = [], [], [], []
        fa_total = suppressed_tp = suppressed_fp = 0
        for r, hist in zip(rows, histories):
            alerted, sc, first_t, cnt = replay_clip(hist, r["zone"], "static_fusion")
            keep = alerted
            if alerted and r.get("frames"):
                zone=next(z for sample in hist if sample["timestamp"]==first_t for z in sample["zones"] if z["id"]==r["zone"])
                review = verifier.verify(zone, r["frames"])
                latencies.append(float(review.get("latency_ms", 0.0)))
                keep = bool(review.get("display_alert", True))
                if not keep:
                    if r["incident"]:
                        suppressed_tp += 1
                    else:
                        suppressed_fp += 1
            oc_preds.append(keep)
            oc_scores.append(sc / 100.0 if keep else 0.0)
            if not r["incident"] and keep:
                fa_total += cnt
            elif keep and r.get("incident_start_s") is not None and first_t is not None:
                oc_leads.append(float(r["incident_start_s"]) - first_t)
        yt, yp, ys = y_true, np.array(oc_preds, bool), np.array(oc_scores, float)
        m = classification_metrics(yt, yp, ys, non_incident_hours, fa_total, oc_leads)
        m["suppressed_true_incidents"] = suppressed_tp
        m["suppressed_false_alarms"] = suppressed_fp
        m["verifier_latency_p50_ms"] = float(np.median(latencies)) if latencies else None
        m["verifier_latency_p95_ms"] = float(np.quantile(latencies, 0.95)) if latencies else None
        m["model"] = verifier.model
        results["static_fusion_plus_openclaw"] = m

    return {
        "manifest": str(manifest_path),
        "n_clips": len(rows),
        "n_incident_clips": int(y_true.sum()),
        "n_non_incident_clips": int((~y_true).sum()),
        "unique_recordings": len(unique_recs),
        "non_incident_hours": non_incident_hours,
        "results": results,
    }


def audit_saved_runtime(db_path: Path) -> dict:
    """Audit unlabelled runtime SQLite jobs WITHOUT fabricating incident metrics."""
    if not db_path.exists():
        return {"status": "no_database", "path": str(db_path)}
    conn = sqlite3.connect(str(db_path))
    try:
        jobs = [json.loads(r[0]) for r in conn.execute("SELECT data FROM jobs").fetchall()]
        alerts = conn.execute("SELECT COUNT(*) FROM alerts").fetchone()[0]
        verifications = conn.execute("SELECT COUNT(*) FROM alert_verifications").fetchone()[0]
        samples = conn.execute("SELECT COUNT(*) FROM samples").fetchone()[0]
    finally:
        conn.close()
    completed = [j for j in jobs if j.get("status") == "completed"]
    total_video_s = sum(float(j.get("duration_seconds") or 0) for j in completed)
    return {
        "status": "unlabelled_audit_only",
        "database": str(db_path),
        "total_jobs": len(jobs),
        "completed_jobs": len(completed),
        "total_samples": samples,
        "total_alerts": alerts,
        "total_openclaw_verifications": verifications,
        "completed_video_hours": round(total_video_s / 3600.0, 4),
        "note": (
            "No ground-truth incident/non-incident labels exist in this database. "
            "Precision, Recall, F1, PR-AUC, False Alerts/hr, Missed Incident Rate, and "
            "Early Warning Lead Time remain UNVERIFIED until a labelled manifest is evaluated."
        ),
    }


def main():
    p = argparse.ArgumentParser(description="Evaluate CrowdShield risk & alert verification")
    p.add_argument("--manifest", type=Path, help="Path to labelled incident/non-incident JSON manifest")
    p.add_argument("--openclaw", action="store_true", help="Include OpenClaw verifier ablation")
    p.add_argument("--audit-db", type=Path, default=Path("runtime/crowdshield.sqlite3"))
    p.add_argument("--output", type=Path, default=Path("reports/risk_evaluation.json"))
    args = p.parse_args()

    if args.manifest:
        report = evaluate_manifest(args.manifest, run_openclaw=args.openclaw)
    else:
        report = audit_saved_runtime(args.audit_db)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

