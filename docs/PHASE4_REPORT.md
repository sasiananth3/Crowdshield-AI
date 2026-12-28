# CrowdShield AI — Phase 4 Performance Evaluation Report

**Branch:** `perf/crowdshield-final-improvements` (baseline Phase 3 preserved untouched on `main`)  
**Seeds:** 42, 43, 44 (3 independent seeds per experiment)  
**Honesty note:** Every figure below was measured directly in this repository. Metrics blocked by missing hardware (active RTX 3050 CUDA runtime) or missing labelled incident videos are explicitly marked **UNVERIFIED** — zero values are fabricated or extrapolated.

---

## 1. Required Metrics: Before vs After

| Parameter | Baseline (Phase 3) | Best Measured (Phase 4) | Target | Status |
|---|---:|---:|---:|---|
| Crowd counting MAE (Part B, n=316) | 12.850 | **11.154** (`mbv2_fpn_448ch`) | ≤ 9.50 | Improved (−13.2%), target not yet met |
| Crowd counting RMSE (Part B, n=316) | 22.481 | **19.191** (`mbv2_fpn_448ch`) | ≤ 16.50 | Improved (−14.6%), target not yet met |
| Dense crowd MAE (200+ people, n=50) | 31.168 | **27.420** (`mbv2_fpn_448ch`) | ≤ 25.00 | Improved (−12.0%), target not yet met |
| Cross-camera MAE (Mall zero-shot, n=100) | 2.923 | **2.744** (`mbv2_fpn_s8_s16_128ch`) | Generalize | **Improved (−6.1%, zero-shot)** |
| LSTM forecasting MAE (UMN h=3 s) | 4.434 | **3.644** (Uni-LSTM raw) | ≤ 3.00 | Improved (−17.8%), target not yet met |
| LSTM forecasting RMSE (UMN h=3 s) | 4.988 | **4.502** (Uni-LSTM raw) | ≤ 4.50 | Improved (−9.7%), 0.002 over target |
| LSTM forecasting MAE/RMSE (Mall h=3 f) | — | **3.025 / 3.821** (Uni-LSTM raw) | ≤ 3.00 / 4.50 | RMSE met; MAE 0.025 over target |
| Forecasting h=10 (Mall manual, 379 win) | — | **3.972 / 4.847** (Uni) · **4.017 / 5.035** (MV) | Beat baselines | **Beats persistence (4.441) & linear (6.722)** |
| Risk Precision / Recall / F1 / PR-AUC | Unverified | Unverified | ≥ 90% | Blocked (no labelled incident videos) |
| False alerts per hour | Unverified | Unverified | ≤ 1 | Blocked (no labelled incident videos) |
| Missed incident rate | Unverified | Unverified | ≤ 5% | Blocked (no labelled incident videos) |
| Early warning lead time | Unverified | Unverified | ≥ 10 s | Blocked (no labelled incident videos) |
| Processing throughput (CPU only) | Unverified | **10.38 FPS** (full, imgsz=480) · **17.69 FPS** (detect+track) | ≥ 15 FPS | CPU only; RTX 3050 driver inactive |
| P95 frame/alert latency (CPU only) | Unverified | **104.01 ms** (full, imgsz=480) · **60.73 ms** (detect+track) | ≤ 2,000 ms | **Well under 2 s** (no alerts triggered on UMN clip) |

---

## 2. Crowd Counting Ablations (ShanghaiTech Part B + Zero-Shot Mall)

**Split & protocol:** Official ShanghaiTech Part B 400-image `train_data` split into 320 train / 80 validation (`np.random.default_rng(42).permutation(400)`) — identical to Phase 3. Epochs selected strictly by validation MAE, then refitted on 400 training images with the selected epoch count. Official 316-image `test_data` held out. Live-vs-cached runtime parity verified (`max_diff = 0.0007` on `mbv2_fpn_448ch`).

Sources: [`reports/phase4_plain_fpn_ablation.json`](../reports/phase4_plain_fpn_ablation.json), [`reports/phase4_density_partial.json`](../reports/phase4_density_partial.json), [`reports/cross_camera_mall_all.json`](../reports/cross_camera_mall_all.json).

### Single-Model Ablation Matrix

| Model | Val MAE (mean) | Part B 320-Train MAE/RMSE | Part B 400-Refit MAE/RMSE | Dense 200+ MAE | 95% Paired CI vs Phase 3 | Zero-Shot Mall MAE/RMSE (bias) | Decision |
|---|---:|---:|---:|---:|---:|---:|---|
| Phase 3 Baseline (`spatial.pt`) | — | — | 12.850 / 22.481 | 31.168 | — | 2.923 / 3.757 (−1.31) | Baseline (preserved) |
| `mbv2_s16_control` (96ch) | 16.61 | 13.610 / 22.931 | 13.841 / 24.760 | 36.846 | `[-1.63, -0.39]` | 3.747 / 4.544 (−3.17) | Control |
| `mbv2_fpn_s8_s16_128ch` | 13.91 | 12.569 / 21.623 | 12.809 / 21.653 | 29.535 | `[-0.59, +0.67]` | **2.744 / 3.558 (−1.21)** | **Best cross-camera** |
| `mbv2_fpn_s8_s16_msloss` | 13.78 | 12.304 / 21.081 | 12.283 / 21.103 | 29.364 | `[-0.10, +1.23]` | 4.590 / 5.357 (−4.22) | Good in-domain gain |
| **`mbv2_fpn_448ch` (s8+s16+s32)** | **11.51** | **11.284 / 19.817** | **11.154 / 19.191** | **27.420** | **`[+0.54, +2.86]`** | 5.910 / 6.684 (−5.65) | **Best in-domain** |
| `mbv2_fpn_dilated` | 13.22 | 13.275 / 23.231 | 12.108 / 22.585 | 34.632 | `[-0.26, +1.72]` | 6.455 / 7.094 (−6.42) | Rejected |
| `mbv3l_fpn_s8_s16_152ch` | 14.21 | 12.876 / 22.443 | 13.790 / 24.324 | 36.853 | `[-1.96, +0.09]` | — | Rejected |
| `mbv3l_fpn_1112ch` | 14.29 | 13.186 / 22.542 | 13.621 / 23.776 | 35.915 | `[-2.10, +0.53]` | — | Rejected |

### Ensembles (ShanghaiTech Part B, 400-refit)

| Ensemble | MAE | RMSE | Dense 200+ MAE | 95% Paired CI vs Phase 3 |
|---|---:|---:|---:|---:|
| `mbv2_448 + mbv2_s8s16` | **11.229** | **19.651** | **27.407** | **`[+0.86, +2.39]`** |
| `mbv2_448 + Phase 3` | 11.289 | 20.016 | 28.216 | **`[+0.96, +2.16]`** |
| `mbv2_448 + mbv3l_1112` | 11.422 | 20.135 | 29.741 | `[+0.43, +2.43]` |
| `all_fpn_4way` | 11.463 | 20.637 | 29.495 | `[+0.66, +2.12]` |
| `all_fpn_plus_phase3` | 11.519 | 20.790 | 29.295 | `[+0.73, +1.94]` |

### Key Scientific Findings
1. **Single input `BatchNorm2d` + no dropout** proved critical: adding internal `BatchNorm2d` layers, `GroupNorm`, or `Dropout2d` degraded density regression significantly.
2. **Every multi-scale step improved Part B:** `s16` control (`13.841`) → `+ s8` (`12.809`) → `+ multi-scale region L1 loss` (`12.283`) → `+ s32` (`11.154`, **−13.2% MAE, −14.6% RMSE, −12.0% Dense 200+** vs Phase 3).
3. **Clear domain-generalization trade-off:** Adding stride-32 semantic features drives the Part B gain (`−1.66 MAE`) but overfits to outdoor street appearance (`bias −5.65` on indoor CUHK Mall). Dropping stride-32 (`mbv2_fpn_s8_s16_128ch`) **beats Phase 3 on both Part B (`12.809/21.653/29.535`) and zero-shot Mall (`2.744/3.558`)**.
4. **MobileNetV3-Large and parallel dilation** both underperformed plain 3×3 MobileNetV2 pyramids and were rejected.

---

## 3. Crowd Forecasting (Chronological 60/20/20 Split Before Windowing, 3 Seeds)

Source: [`reports/forecast_v3_evaluation.json`](../reports/forecast_v3_evaluation.json).

### CUHK Mall Dataset (2,000 frames, independent manual head-point annotations)
*(Note: Mall provides sequential frame indices without exact per-frame wall-clock FPS metadata; horizons are reported in frames.)*

| Horizon | Persistence MAE/RMSE | Linear MAE/RMSE | Uni-LSTM Raw MAE/RMSE | MV-LSTM Raw MAE/RMSE | MV-LSTM Residual MAE/RMSE | 95% CI (Uni vs Persist) |
|---|---:|---:|---:|---:|---:|---:|
| h=3 frames | 3.096 / 3.987 | 3.642 / 4.661 | **3.025 / 3.821** | 3.065 / 3.895 | 3.178 / 4.076 | `[-0.003, +0.146]` |
| h=5 frames | 3.771 / 4.749 | 4.669 / 5.922 | 3.622 / 4.528 | **3.592 / 4.502** | 4.001 / 4.998 | `[+0.025, +0.274]` |
| **h=10 frames** | 4.441 / 5.458 | 6.722 / 8.074 | **3.972 / 4.847** | **4.017 / 5.035** | 4.930 / 5.981 | **`[+0.183, +0.755]`** |

### UMN Demo (1 Hz YOLO-derived pseudo-counts, NOT manual ground truth)

| Horizon | Persistence MAE/RMSE | Linear MAE/RMSE | Uni-LSTM Raw MAE/RMSE | MV-LSTM Raw MAE/RMSE | Phase 3 Old Baseline |
|---|---:|---:|---:|---:|---:|
| h=3 s | 3.667 / 5.381 | 4.489 / 6.296 | **3.644 / 4.502** | 3.688 / 4.506 | 4.434 / 4.988 |
| h=5 s | 4.500 / 6.173 | 6.251 / 8.270 | 3.851 / 4.641 | **3.632 / 4.586** | — |
| h=10 s | 4.514 / 6.638 | 9.260 / 11.470 | **4.220 / 4.850** | 4.240 / 4.861 | — |

- Saved validation-best single-seed checkpoints: `models/forecast_v3_mall_h3.pt` (`test 3.076 / 3.889`) and `models/forecast_v3_mall_h10.pt` (`test 4.206 / 5.290`).
- **Residual-delta LSTM** underperformed raw-target LSTM on test sets and was rejected.

---

## 4. Risk Assessment, Adaptive Weights & OpenClaw

Source: [`reports/risk_audit_unlabelled.json`](../reports/risk_audit_unlabelled.json).
- `runtime/crowdshield.sqlite3` contains **62 jobs (14 completed, 0.4949 video hours), 8,093 samples, 94 alerts, and 0 OpenClaw verifications**.
- No labelled incident/non-incident videos are available locally, so **Precision, Recall, F1, PR-AUC, False Alerts/hr, Missed Incident Rate, and Early Warning Lead Time remain UNVERIFIED**.
- Delivered ready-to-run infrastructure:
  - [`training/evaluate_risk.py`](../training/evaluate_risk.py) — Leave-One-Recording-Out CV adaptive weight fitting, PR-AUC (AP), bootstrap 95% CIs, false alerts/hr, missed incident rate, early warning lead time, and optional OpenClaw ablation.
  - [`ml/risk.py`](../ml/risk.py) — optional validated adaptive weights (`load_adaptive_weights`), preserving exact static `fusion_v3` defaults.
  - [`docs/RISK_EVAL_MANIFEST_EXAMPLE.json`](RISK_EVAL_MANIFEST_EXAMPLE.json) — labelled evaluation manifest format.

---

## 5. Real-Time Performance & Optimization (CPU Only)

Source: [`reports/realtime_benchmark_phase4.json`](../reports/realtime_benchmark_phase4.json).
- **Measured hardware:** Intel Core i5-13420H (8C / 12T), 15.7 GB RAM, PyTorch `2.8.0+cpu`.
- **GPU status:** `NVIDIA GeForce RTX 3050 6GB Laptop GPU` appears as `Unknown` in Windows PnP and `nvidia-smi` fails; no CUDA runtime is active, so RTX 3050 benchmarking is **pending GPU driver/CUDA activation**.

| Benchmark | Config | Mean Latency | P95 Latency | Throughput | Peak RAM |
|---|---|---:|---:|---:|---:|
| Density (384×512) | 1 thread eager | 430.11 ms | 517.38 ms | 2.32 FPS | — |
| Density (384×512) | 4 threads eager | 119.54 ms | 141.48 ms | 8.37 FPS | — |
| **Density (384×512)** | **4 threads TorchScript `optimize_for_inference`** | **50.04 ms** | **57.03 ms** | **19.98 FPS (2.39× speedup)** | — |
| LSTM forecast (single call) | FP32 vs INT8 dynamic | 0.70 vs 0.99 ms | 1.08 vs 1.49 ms | — | Keep FP32 |
| End-to-end (UMN AVI) | `imgsz=640`, YOLO+Track+Density+LSTM+Risk | 114.03 ms | 119.66 ms | 8.77 FPS | 437.3 MB |
| End-to-end (UMN AVI) | `imgsz=480`, YOLO+Track+Density+LSTM+Risk | 96.30 ms | 104.01 ms | 10.38 FPS | 445.0 MB |
| End-to-end (UMN AVI) | `imgsz=480`, YOLO+Track+LSTM+Risk (no density) | 56.52 ms | 60.73 ms | **17.69 FPS** | 442.9 MB |

---

## 6. Reproducible Commands

```powershell
# 1. Cache multi-scale pyramid features (ShanghaiTech Part B)
.\.venv\Scripts\python.exe -m training.phase4_density cache --backbone mobilenet_v2 --threads 4 --sigma 1.5
.\.venv\Scripts\python.exe -m training.phase4_density cache --backbone mobilenet_v3_large --threads 8 --sigma 1.5

# 2. Reproduce Phase 4 plain-3x3 FPN ablations & ensembles (3 seeds, resumable)
.\.venv\Scripts\python.exe -m training.phase4_plain_fpn --threads 4 --seeds 42 43 44 --epochs 140 --patience 25

# 3. Zero-shot cross-camera check (CUHK Mall)
.\.venv\Scripts\python.exe -m training.evaluate_cross_camera --phase4 models/phase4/mbv2_fpn_s8_s16_128ch.pt

# 4. Multi-horizon crowd forecasting (CUHK Mall manual counts + UMN pseudo-counts)
.\.venv\Scripts\python.exe -m training.train_forecast_v3 --window 12 --horizons 3 5 10 --seeds 42 43 44 --epochs 120

# 5. Risk evaluation (once labelled manifest is supplied)
.\.venv\Scripts\python.exe -m training.evaluate_risk --manifest path/to/manifest.json --openclaw

# 6. End-to-end real-time benchmark (auto-uses CUDA FP16 once RTX 3050 driver + CUDA PyTorch are active)
.\.venv\Scripts\python.exe -m training.benchmark_realtime --frames 30 --output reports/realtime_benchmark.json

# 7. Run app with Phase 4 density model
$env:CROWDSHIELD_PHASE4_CKPT = "models/phase4/mbv2_fpn_448ch.pt"      # best in-domain outdoor
# OR: $env:CROWDSHIELD_PHASE4_CKPT = "models/phase4/mbv2_fpn_s8_s16_128ch.pt"  # best zero-shot cross-camera
python start.py

# 8. Test suite
.\.venv\Scripts\python.exe -m pytest -q
```

