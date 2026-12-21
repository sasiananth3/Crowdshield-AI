"""End-to-end real-time inference benchmark and optimization comparison.

Measures per-stage latency (decode, YOLOv8n+ByteTrack, density estimation,
kinematics, forecasting, risk), sustained FPS, median/P95/P99 latency,
trigger-frame processing time (not delivery latency), peak RAM, and VRAM (when CUDA is available).

Honesty guarantee: records exact device metadata (CPU vs CUDA GPU) and
never extrapolates GPU FPS without actually running on that GPU.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path

import cv2
import numpy as np
import psutil
import torch

from ml.density import DensityEstimator
from ml.detection import PersonDetector, detector_path
from ml.features import zone_inputs
from ml.forecast import create_forecaster
from ml.kinematics import MotionAnalyzer
from ml.risk import AlertDebouncer, assess

ROOT = Path(__file__).resolve().parents[1]
FULL_POLY = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]


def hardware_info() -> dict:
    cuda = torch.cuda.is_available()
    info = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_physical_cores": psutil.cpu_count(logical=False),
        "cpu_logical_cores": psutil.cpu_count(logical=True),
        "ram_total_gb": round(psutil.virtual_memory().total / (1024 ** 3), 2),
        "torch_version": torch.__version__,
        "cuda_available": cuda,
        "device_name": torch.cuda.get_device_name(0) if cuda else "CPU only",
    }
    if cuda:
        props = torch.cuda.get_device_properties(0)
        info["vram_total_gb"] = round(props.total_memory / (1024 ** 3), 2)
    return info


def stats(vals: list[float]) -> dict:
    if not vals:
        return {"n": 0}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(len(arr)),
        "mean_ms": round(float(arr.mean()), 2),
        "median_ms": round(float(np.median(arr)), 2),
        "p95_ms": round(float(np.quantile(arr, 0.95)), 2),
        "p99_ms": round(float(np.quantile(arr, 0.99)), 2),
        "min_ms": round(float(arr.min()), 2),
        "max_ms": round(float(arr.max()), 2),
    }


def benchmark_density_only(
    density_ckpt: str,
    heads_ckpt: str | None,
    threads: int,
    img_size: tuple[int, int] = (768, 1024),
    iters: int = 10,
    warmup: int = 3,
    use_jit: bool = False,
) -> dict:
    torch.set_num_threads(threads)
    est = DensityEstimator(density_ckpt, heads_ckpt, blend=False)
    h, w = img_size
    dummy = np.random.default_rng(0).integers(0, 256, (h, w, 3), dtype=np.uint8)
    label = f"density_threads{threads}"
    if use_jit and est.model is not None:
        from ml.native import native

        x = native(dummy[:, :, ::-1])[None]
        with torch.inference_mode():
            traced_bb = torch.jit.trace(est.model.backbone, x)
            traced_bb = torch.jit.optimize_for_inference(traced_bb)
        est.model.backbone = traced_bb
        label += "_jit"
    for _ in range(warmup):
        est.predict(dummy)
    lats = []
    for _ in range(iters):
        t0 = time.perf_counter()
        est.predict(dummy)
        lats.append((time.perf_counter() - t0) * 1000.0)
    s = stats(lats)
    s["fps"] = round(1000.0 / max(s["mean_ms"], 1e-6), 2)
    s["label"] = label
    s["image_size"] = list(img_size)
    return s


def benchmark_lstm_quantization(ckpt_path: Path, iters: int = 500) -> dict:
    if not ckpt_path.exists():
        return {"status": "missing", "path": str(ckpt_path)}
    from ml.forecast import make_lstm

    saved = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    meta = saved["metadata"]
    model = make_lstm(
        int(meta.get("input_size", 1)),
        hidden_size=meta.get("hidden_size"),
        num_layers=int(meta.get("num_layers", 1)),
        dropout=float(meta.get("dropout", 0.0)),
    )
    model.load_state_dict(saved["state_dict"])
    model.eval()
    x = torch.randn(1, int(meta.get("window", 8)), int(meta.get("input_size", 1)))

    def measure(m):
        for _ in range(20):
            with torch.inference_mode():
                m(x)
        ts = []
        for _ in range(iters):
            t0 = time.perf_counter()
            with torch.inference_mode():
                m(x)
            ts.append((time.perf_counter() - t0) * 1000.0)
        return stats(ts)

    fp32 = measure(model)
    try:
        qmodel = torch.quantization.quantize_dynamic(model, {torch.nn.LSTM, torch.nn.Linear}, dtype=torch.qint8)
        int8 = measure(qmodel)
        with torch.inference_mode():
            max_diff = float((model(x) - qmodel(x)).abs().max().item())
        return {"checkpoint": str(ckpt_path), "fp32": fp32, "int8_dynamic": int8, "max_abs_diff": max_diff}
    except Exception as exc:
        return {"checkpoint": str(ckpt_path), "fp32": fp32, "int8_error": str(exc)}


def benchmark_end_to_end(
    video_path: Path,
    density_ckpt: str,
    heads_ckpt: str | None,
    forecast_ckpt: Path,
    threads: int = 4,
    max_frames: int = 40,
    run_density: bool = True,
    imgsz: int = 640,
    device: str = "cpu",
    phase4: Path | None = None,
) -> dict:
    torch.set_num_threads(threads)
    cv2.setNumThreads(min(threads, 4))
    detector = PersonDetector(detector_path(ROOT))
    density = None
    if run_density and phase4:
        from ml.phase4_estimator import Phase4DensityEstimator

        density = Phase4DensityEstimator(phase4, use_refit=True, device=device)
    elif run_density:
        density = DensityEstimator(density_ckpt, heads_ckpt, blend=False)
    motion = MotionAnalyzer()
    forecaster = create_forecaster("lstm" if forecast_ckpt.exists() else "persistence", forecast_ckpt)
    debouncer = AlertDebouncer()

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    proc = psutil.Process(os.getpid())
    peak_rss_mb = proc.memory_info().rss / (1024 ** 2)

    stages = {k: [] for k in ("decode", "detect_track", "density", "kinematics_risk", "total")}
    alert_latencies = []

    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    try:
        idx = 0
        while idx < max_frames:
            t_start = time.perf_counter()
            ok, frame = cap.read()
            t_dec = time.perf_counter()
            if not ok:
                break
            timestamp = idx / fps
            # Detect/track (supports explicit imgsz + device)
            options = dict(classes=[0], conf=detector.confidence, imgsz=imgsz, verbose=False, device=device)
            res = detector.model.track(frame, persist=True, tracker="bytetrack.yaml", **options)[0]
            if idx == 0:
                # Ultralytics resets the process thread count on initial device selection.
                torch.set_num_threads(threads)
            items = []
            if res.boxes is not None:
                boxes = res.boxes.xyxyn.cpu().tolist()
                confs = res.boxes.conf.cpu().tolist()
                ids = res.boxes.id.cpu().tolist() if res.boxes.id is not None else [None] * len(boxes)
                for b, cf, tid in zip(boxes, confs, ids):
                    items.append({"box": [float(v) for v in b], "confidence": float(cf), "track_id": int(tid) if tid is not None else None})
            t_det = time.perf_counter()

            est = density.predict(frame) if density is not None else None
            t_den = time.perf_counter()

            m = motion.update(items, timestamp)
            d_cnt, pose_s, feats = zone_inputs(items, m, [], est, FULL_POLY)
            if forecaster.input_size == 1:
                forecaster.update(timestamp, len(items))
            else:
                forecaster.update(timestamp, len(items), feats)
            fc = forecaster.predict(horizon=10)
            risk = assess(len(items), 15, m, fc, d_cnt, pose_s)
            triggered = debouncer.update("main", timestamp, risk)
            t_end = time.perf_counter()

            # Skip warmup frame 0 from steady-state stats
            if idx >= 2:
                stages["decode"].append((t_dec - t_start) * 1000.0)
                stages["detect_track"].append((t_det - t_dec) * 1000.0)
                stages["density"].append((t_den - t_det) * 1000.0)
                stages["kinematics_risk"].append((t_end - t_den) * 1000.0)
                stages["total"].append((t_end - t_start) * 1000.0)
                if triggered:
                    alert_latencies.append((t_end - t_start) * 1000.0)
            peak_rss_mb = max(peak_rss_mb, proc.memory_info().rss / (1024 ** 2))
            idx += 1
    finally:
        cap.release()

    if not stages["total"]:
        raise ValueError("No measured frames after warmup")
    total_stats = stats(stages["total"])
    sustained_fps = round(1000.0 / max(total_stats.get("mean_ms", 1e6), 1e-6), 2)
    out = {
        "video": video_path.name,
        "density_model": (phase4.name if phase4 else Path(heads_ckpt or density_ckpt).name) if run_density else None,
        "frame_ms": stages["total"],
        "device": device,
        "threads": threads,
        "imgsz": imgsz,
        "run_density": run_density,
        "frames_measured": total_stats.get("n", 0),
        "sustained_fps": sustained_fps,
        "stages": {k: stats(v) for k, v in stages.items()},
        "trigger_frame_processing_ms": stats(alert_latencies),
        "alert_delivery_latency_ms": None,
        "peak_rss_mb": round(peak_rss_mb, 1),
    }
    if device == "cuda" and torch.cuda.is_available():
        out["peak_vram_mb"] = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video", type=Path, default=ROOT / "data/raw/umn-demo.avi")
    p.add_argument("--density", default=str(ROOT / "models/density.pt"))
    p.add_argument("--heads", default=str(ROOT / "models/spatial.pt"))
    p.add_argument("--forecast", type=Path, default=ROOT / "models/forecast.pt")
    p.add_argument("--frames", type=int, default=30)
    p.add_argument("--output", type=Path, default=ROOT / "reports/realtime_benchmark.json")
    p.add_argument("--threads", type=int, default=4, help="End-to-end CPU thread count")
    p.add_argument("--phase4", type=Path, help="Override only the end-to-end density estimator")
    p.add_argument("--pipeline-only", action="store_true", help="Skip standalone microbenchmarks")
    args = p.parse_args()
    if args.threads < 1:
        p.error("Threads must be positive")
    if args.frames <= 2:
        p.error("Need at least three frames including two warmup frames")

    hw = hardware_info()
    device = "cuda" if hw["cuda_available"] else "cpu"
    report = {
        "hardware": hw,
        "density_thread_sweep": [] if args.pipeline_only else [
            benchmark_density_only(args.density, args.heads, threads=t, img_size=(384, 512), iters=8)
            for t in (1, 4, 8)
        ],
        "density_jit_check": [] if args.pipeline_only else [
            benchmark_density_only(args.density, args.heads, threads=4, img_size=(384, 512), iters=8, use_jit=False),
            benchmark_density_only(args.density, args.heads, threads=4, img_size=(384, 512), iters=8, use_jit=True),
        ],
        "lstm_quantization": None if args.pipeline_only else benchmark_lstm_quantization(args.forecast),
        "end_to_end": [
            benchmark_end_to_end(
                args.video, args.density, args.heads, args.forecast, threads=args.threads,
                max_frames=args.frames, run_density=enabled, imgsz=size, device=device, phase4=args.phase4,
            )
            for enabled, size in ((True, 640), (True, 480), (False, 480))
        ],
    }
    if not hw["cuda_available"]:
        report["gpu_note"] = "CUDA unavailable in this runtime. Timings are CPU only."
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

