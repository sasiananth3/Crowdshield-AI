# CrowdShield validation pilot

Base commit c08e288. Keep production weights unchanged. Lower count errors are better.

## ShanghaiTech Part B

316 official test images including 50 with at least 200 people. Targets are 9.50 MAE, 16.50 RMSE and 25 dense MAE. Positive reductions favour the candidate over the saved V2 ensemble.

| Model | MAE | RMSE | Dense MAE | MAE reduction 95% CI |
|---|---:|---:|---:|---:|
| phase3 | 12.850 | 22.481 | 31.168 | [-2.86, -0.54] |
| mbv2_fpn_448ch | 11.154 | 19.191 | 27.420 | [0.00, 0.00] |
| mbv2_control | 11.751 | 20.132 | 30.434 | [-1.37, 0.19] |
| mbv2_perspective | 11.752 | 20.134 | 30.438 | [-1.37, 0.19] |
| mbv2_region | 11.795 | 20.165 | 30.517 | [-1.43, 0.16] |
| mbv2_both | 11.796 | 20.167 | 30.522 | [-1.43, 0.16] |
| mbv3l_fpn | 14.222 | 24.120 | 34.967 | [-4.57, -1.59] |
| blend | 11.544 | 20.179 | 28.600 | [-1.19, 0.40] |

V2 pilots fine-tuned the same seed 42 refit head for 5 epochs on 400 images with learning rate 0.0002. Compare them to mbv2_control. Perspective adds y and y². Region loss uses area-normalized 2×2 and 4×4 count errors at weight 0.05.

V3 trained one new head for 40 epochs at initial learning rate 0.002. Blend averages its predictions with the saved three-seed V2 ensemble. All FPN runs use flip averaging. These are exploratory results on a previously inspected test set. Intervals use 10,000 paired image resamples and do not measure variation between training seeds.

The saved V2 ensemble improved MAE over Phase 3, but all three point estimates still miss the targets. The pilot offers no evidence for replacing it. Raw counts are in [plain_fpn_pilot_counts.csv](plain_fpn_pilot_counts.csv).

## Zero-shot CUHK Mall

100 evenly spaced frames. Phase 3 MAE/RMSE 2.923/3.757. Saved V2 MAE/RMSE 5.910/6.684, bias -5.648. MAE reduction vs Phase 3 -2.987, 95% CI [-3.68, -2.25]. A single camera cannot establish generalization to other sites.

## CPU pipeline

UMN demo, YOLOv8n with ByteTrack. 28 frames after two warmups. Target 15 FPS. Frame time ends at the risk decision. No delivery timestamps were recorded.

| Density | Threads requested | Image size | FPS | FPS 95% CI | Frame P95 ms |
|---|---:|---:|---:|---:|---:|
| spatial.pt | 4 | 640 | 1.39 | unavailable | 916.04 |
| spatial.pt | 4 | 480 | 1.11 | unavailable | 1956.01 |
| off | 4 | 480 | 1.56 | unavailable | 1285.12 |
| spatial.pt | 1 | 640 | 5.98 | [5.82, 6.15] | 197.27 |
| spatial.pt | 1 | 480 | 6.6 | [5.74, 7.46] | 216.49 |
| off | 1 | 480 | 12.08 | [11.27, 12.88] | 116.16 |
| mbv2_fpn_448ch.pt | 1 | 640 | 5.46 | [4.95, 6.00] | 267.28 |
| mbv2_fpn_448ch.pt | 1 | 480 | 6.7 | [6.12, 7.17] | 194.98 |
| off | 1 | 480 | 12.46 | [11.68, 13.18] | 91.95 |

Linux CPU only. The original run retained aggregate timings only. Mall and FPS intervals use 10,000 circular block resamples of five sampled observations and four consecutive frames respectively. Short runs describe this machine and clip only.

## Forecasting

Existing forecast_v3_evaluation.json, not rerun. Mall uses manual count inputs and horizons in frames. Positive MAE reductions favour the LSTM over persistence. Intervals from the original report resample overlapping windows individually and may be too narrow.

| Frames | Model | MAE | RMSE | MAE reduction 95% CI |
|---:|---|---:|---:|---:|
| 3 | persistence | 3.096 | 3.987 | reference |
| 3 | univariate_lstm_raw | 3.025 | 3.821 | [-0.00, 0.15] |
| 3 | multivariate_lstm_raw | 3.065 | 3.895 | [-0.10, 0.16] |
| 3 | multivariate_lstm_residual | 3.178 | 4.076 | [-0.18, 0.02] |
| 5 | persistence | 3.771 | 4.749 | reference |
| 5 | univariate_lstm_raw | 3.622 | 4.528 | [0.02, 0.27] |
| 5 | multivariate_lstm_raw | 3.592 | 4.502 | [-0.01, 0.37] |
| 5 | multivariate_lstm_residual | 4.001 | 4.998 | [-0.41, -0.05] |
| 10 | persistence | 4.441 | 5.458 | reference |
| 10 | univariate_lstm_raw | 3.972 | 4.847 | [0.18, 0.76] |
| 10 | multivariate_lstm_raw | 4.017 | 5.035 | [0.09, 0.75] |
| 10 | multivariate_lstm_residual | 4.930 | 5.981 | [-0.78, -0.20] |

## Risk and delivery

The repository audit contains no incident labels and zero OpenClaw verifications. Precision, recall, F1 and PR-AUC ≥90%, false alerts ≤1/hour, misses ≤5%, lead time ≥10 s and delivery P95 ≤2 s remain unverified. GPU performance also remains unverified.

## Reproduction

Use the repository environment with CPU PyTorch 2.8, ShanghaiTech Part B, UMN demo, models/yolov8n.pt and CUHK Mall. Place mall_gt.mat and frames/ under data/raw/mall_dataset/mall_dataset/. The original baseline used c08e288. The updated benchmark also saves frame times. The original four-thread request could be overridden at YOLO startup. The one-thread runs restore the requested setting. Timings can vary with host load.

Mall mirror [chaozhuang/mall-dataset](https://www.kaggle.com/datasets/chaozhuang/mall-dataset), SHA-256 `c117c18b03e775bbcacbb2255cc494c52a561718581db58cb96e066e3baff435`. YOLOv8n SHA-256 `f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36`. Pilot scoring can be repeated with `python -m training.plain_fpn --pilot --score-only` if the five pilot checkpoints are present under runtime/plain_fpn/pilot/.

```sh
python -m training.plain_fpn --pilot
python -m training.evaluate_cross_camera --phase4 models/phase4/mbv2_fpn_448ch.pt
python -m training.benchmark_realtime
python -m training.benchmark_realtime --pipeline-only --threads 1 --output reports/cpu_spatial.json
python -m training.benchmark_realtime --pipeline-only --threads 1 --phase4 models/phase4/mbv2_fpn_448ch.pt --output reports/cpu_fpn.json
python -m training.validation_summary
python -m pytest -q
```

For a full three-seed 320/80 validation and 400-image refit, run `python -m training.plain_fpn`. Resume optional ConvNeXt features with `python -m training.phase4_density cache --backbone convnext_tiny`.
