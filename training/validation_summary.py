"""Summarize saved experiments without promoting a model or inventing alert labels."""
import json
from pathlib import Path

import numpy as np

REPORTS = Path("reports")


def read(name):
    return json.loads((REPORTS / name).read_text())


def block_interval(values, block, fps=False):
    """Circular moving blocks of consecutive observations, preserving short-term dependence."""
    x = np.asarray(values, dtype=float)
    if len(x) < block or not np.isfinite(x).all():
        raise ValueError("Insufficient valid observations for a block interval")
    starts = np.random.default_rng(42).integers(len(x), size=(10000, (len(x) + block - 1) // block))
    ids = (starts[:, :, None] + np.arange(block)).reshape(len(starts), -1)[:, :len(x)]
    means = x[ids % len(x)].mean(1)
    return np.quantile(1000 / means if fps else means, [0.025, 0.975]).tolist()


def interval(ci):
    return f"[{ci[0]:.2f}, {ci[1]:.2f}]"


def main():
    pilot = read("plain_fpn_pilot.json")
    mall = read("cross_camera_mall.json")
    phase3, reference = mall["results"]
    actual = np.asarray(mall["truth"])
    gain = abs(actual - phase3["predictions"]) - abs(actual - reference["predictions"])
    mall_ci = block_interval(gain, 5)
    audit = read("risk_audit_unlabelled.json")
    forecast = read("forecast_v3_evaluation.json")["mall"]["horizons"]
    report = {
        "pilot": pilot, "mall_mae_reduction_vs_phase3_ci95": mall_ci,
        "mall": [{k: v for k, v in row.items() if k != "predictions"} for row in mall["results"]],
        "risk": {"status": audit["status"], "openclaw_verifications": audit["total_openclaw_verifications"],
                 "precision": None, "recall": None, "f1": None, "pr_auc": None,
                 "false_alerts_per_hour": None, "miss_rate": None, "lead_seconds": None},
        "forecast_mall_prior_run": {}, "cpu": [], "delivery_p95_ms": None,
    }
    lines = [
        "# CrowdShield validation pilot", "",
        "Base commit c08e288. Keep production weights unchanged. Lower count errors are better.",
        "", "## ShanghaiTech Part B", "",
        "316 official test images including 50 with at least 200 people. Targets are 9.50 MAE, "
        "16.50 RMSE and 25 dense MAE. Positive reductions favour the candidate over the saved V2 ensemble.",
        "", "| Model | MAE | RMSE | Dense MAE | MAE reduction 95% CI |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, row in pilot["scores"].items():
        dense = row["by_count"]["200-inf"]["mae"]
        ci = interval(row["mae_reduction_vs_reference_ci95"])
        lines.append(f"| {name} | {row['mae']:.3f} | {row['rmse']:.3f} | {dense:.3f} | {ci} |")
    settings = pilot["settings"]
    lines += [
        "", f"V2 pilots fine-tuned the same seed 42 refit head for {settings['v2_epochs']} epochs on 400 images "
        "with learning rate 0.0002. Compare them to mbv2_control. Perspective adds y and y². Region loss "
        "uses area-normalized 2×2 and 4×4 count errors at weight 0.05.",
        "", f"V3 trained one new head for {settings['v3_epochs']} epochs at initial learning rate 0.002. "
        "Blend averages its predictions with the saved three-seed V2 ensemble. All FPN runs use flip averaging. "
        "These are exploratory results on a previously inspected test set. Intervals use 10,000 paired "
        "image resamples and do not measure variation between training seeds.",
        "", "The saved V2 ensemble improved MAE over Phase 3, but all three point estimates still miss "
        "the targets. The pilot offers no evidence for replacing it. Raw counts are in "
        "[plain_fpn_pilot_counts.csv](plain_fpn_pilot_counts.csv).",
        "", "## Zero-shot CUHK Mall", "",
        f"100 evenly spaced frames. Phase 3 MAE/RMSE {phase3['mae']:.3f}/{phase3['rmse']:.3f}. "
        f"Saved V2 MAE/RMSE {reference['mae']:.3f}/{reference['rmse']:.3f}, bias {reference['bias']:.3f}. "
        f"MAE reduction vs Phase 3 {gain.mean():.3f}, 95% CI {interval(mall_ci)}. "
        "A single camera cannot establish generalization to other sites.",
        "", "## CPU pipeline", "",
        "UMN demo, YOLOv8n with ByteTrack. 28 frames after two warmups. Target 15 FPS. "
        "Frame time ends at the risk decision. No delivery timestamps were recorded.",
        "", "| Density | Threads requested | Image size | FPS | FPS 95% CI | Frame P95 ms |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for file in ("realtime_benchmark.json", "cpu_spatial.json", "cpu_fpn.json"):
        data = read(file)
        for row in data["end_to_end"]:
            ci = block_interval(row["frame_ms"], 4, fps=True) if "frame_ms" in row else None
            model = row.get("density_model", "spatial.pt" if row["run_density"] else None)
            p95 = row["stages"]["total"]["p95_ms"]
            report["cpu"].append(dict(source=file, model=model, threads=row["threads"], size=row["imgsz"],
                                      fps=row["sustained_fps"], fps_ci95=ci, frame_p95_ms=p95))
            lines.append(f"| {model or 'off'} | {row['threads']} | {row['imgsz']} | {row['sustained_fps']} "
                         f"| {interval(ci) if ci else 'unavailable'} | {p95} |")
    lines += [
        "", "Linux CPU only. The original run retained aggregate timings only. Mall and FPS intervals use "
        "10,000 circular block resamples of five sampled observations and four consecutive frames respectively. "
        "Short runs describe this machine and clip only.",
        "", "## Forecasting", "",
        "Existing forecast_v3_evaluation.json, not rerun. Mall uses manual count inputs and horizons in frames. "
        "Positive MAE reductions favour the LSTM over persistence. Intervals from the original report resample "
        "overlapping windows individually and may be too narrow.",
        "", "| Frames | Model | MAE | RMSE | MAE reduction 95% CI |", "|---:|---|---:|---:|---:|",
    ]
    for horizon, group in forecast.items():
        out = report["forecast_mall_prior_run"][horizon] = {}
        for name in ("persistence", "univariate_lstm_raw", "multivariate_lstm_raw", "multivariate_lstm_residual"):
            result = group[name]
            scores = result.get("ensemble", result)
            ci = result.get("paired_ci_vs_persistence")
            out[name] = dict(scores=scores, reduction_ci95=ci)
            lines.append(f"| {horizon} | {name} | {scores['mae']:.3f} | {scores['rmse']:.3f} "
                         f"| {interval(ci) if ci else 'reference'} |")
    lines += [
        "", "## Risk and delivery", "",
        "The repository audit contains no incident labels and zero OpenClaw verifications. "
        "Precision, recall, F1 and PR-AUC ≥90%, false alerts ≤1/hour, misses ≤5%, lead time ≥10 s "
        "and delivery P95 ≤2 s remain unverified. GPU performance also remains unverified.",
        "", "## Reproduction", "",
        "Use the repository environment with CPU PyTorch 2.8, ShanghaiTech Part B, UMN demo, models/yolov8n.pt "
        "and CUHK Mall. Place mall_gt.mat and frames/ under data/raw/mall_dataset/mall_dataset/. "
        "The original baseline used c08e288. The updated benchmark also saves frame times. "
        "The original four-thread request could be overridden at YOLO startup. The one-thread runs "
        "restore the requested setting. Timings can vary with host load.",
        "", "Mall mirror [chaozhuang/mall-dataset](https://www.kaggle.com/datasets/chaozhuang/mall-dataset), "
        "SHA-256 `c117c18b03e775bbcacbb2255cc494c52a561718581db58cb96e066e3baff435`. "
        "YOLOv8n SHA-256 `f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36`. "
        "Pilot scoring can be repeated with `python -m training.plain_fpn --pilot --score-only` "
        "if the five pilot checkpoints are present under runtime/plain_fpn/pilot/.",
        "", "```sh",
        "python -m training.plain_fpn --pilot",
        "python -m training.evaluate_cross_camera --phase4 models/phase4/mbv2_fpn_448ch.pt",
        "python -m training.benchmark_realtime",
        "python -m training.benchmark_realtime --pipeline-only --threads 1 --output reports/cpu_spatial.json",
        "python -m training.benchmark_realtime --pipeline-only --threads 1 --phase4 models/phase4/mbv2_fpn_448ch.pt --output reports/cpu_fpn.json",
        "python -m training.validation_summary",
        "python -m pytest -q", "```", "",
        "For a full three-seed 320/80 validation and 400-image refit, run `python -m training.plain_fpn`. "
        "Resume optional ConvNeXt features with `python -m training.phase4_density cache --backbone convnext_tiny`.",
    ]
    (REPORTS / "validation_pilot.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (REPORTS / "validation_pilot.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
