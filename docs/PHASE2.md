# Phase 2 crowd counting

The optional model averages the bundled resized-image estimate and three full-resolution predictions. The resized estimate gets half the weight. Each full-resolution prediction gets one sixth. The runtime rescales the legacy map while preserving its total. The original dashboard evaluation describes the default checkpoint.

## ShanghaiTech Part B

All 316 official test images, errors in people per image, lower is better. The baseline was rerun from commit 217c132d. See [all seeds and count ranges](../reports/native_density.json).

| Model | MAE | RMSE |
|---|---:|---:|
| Existing | 19.594 | 33.518 |
| Three native heads averaged | 19.284 | 35.645 |
| Equal blend of existing and native average | 17.150 | 32.204 |

The blend reduces MAE by 12.47% and RMSE by 3.92%. MAE rose from 8.57 to 8.79 below 50 people and from 46.39 to 46.80 at 200 or more. The middle three ranges improved. The MAE target of 14 remains open. These are exploratory comparisons on one benchmark. Validate on a separate camera dataset before deployment. No claim about alert precision, forecasting or real-time throughput follows from counting accuracy.

## Enable on Windows PowerShell

Run from the project root after applying the patch. Keep the bundled density.pt unchanged. A hash check binds the native heads to this file. No retraining is necessary.

```powershell
$env:CROWDSHIELD_HEADS="models/native.pt"
$env:CROWDSHIELD_BLEND="1"
python start.py
```

Restart without both variables to revert. Full-resolution inference costs more memory and compute. Density estimates are separate from detected bounding boxes. Risk fusion is a separate experiment enabled with CROWDSHIELD_FUSION=1. It combines zone density, occupancy, movement and forecast growth at 35/25/25/15 when available. Existing motion overrides still apply. Optional pose uses tracked hips and falls back to box motion. Verify zone capacity and camera scale locally.

## Reproduce

Use the repository environment with PyTorch, torchvision, NumPy, Pillow and SciPy. Download the data once. The next two commands measure baseline and blend directly.

```sh
python scripts/download_data.py
python -m training.evaluate_density_v2
python -m training.evaluate_density_v2 --heads models/native.pt --blend
```

For CPU retraining, run the following in order. This writes feature caches under runtime, a new runtime/native.pt and reports/native_density.json. The packaged weights remain unchanged.

```sh
python -m training.cached_density
python -m training.benchmark
```

The frozen MobileNetV2 backbone extracts native features stored in half precision. Each compact head learns from random 16 by 16 feature patches with spatial MSE plus 0.1 times absolute patch count error normalized by patch area. A fixed 320/80 split selects the epoch every five epochs, with patience 25 and a limit of 200. Seeds 42, 43 and 44 selected 10, 65 and 40 epochs respectively. Each head starts over on all 400 training images. Model selection uses training data only. The report's mean averages individual metrics. The ensemble averages predictions. The blend combines that ensemble with the existing model.

## Additional experiments awaiting data or compute

- Full fine-tuning uses image crops, scale, flip and colour jitter and a smaller backbone learning rate. Run `python -m training.train_density_v2 --device cuda --epochs 200` and evaluate with `python -m training.evaluate_density_v2 --checkpoint models/density_candidate.pt`. Set CROWDSHIELD_DENSITY to this checkpoint with both native options disabled to try it.
- With CrowdHuman Images and annotation_train.odgt and annotation_val.odgt, run `python -m training.prepare_crowdhuman SOURCE`, then `python -m training.train_detector --data data/raw/CrowdHuman/data.yaml --weights models/yolov8s.pt --epochs 50 --device 0`. Supply YOLOv8s weights and back up any existing detector.pt first.
- Supply independent second-by-second counts in a CSV with recording,timestamp,count. Use each filename stem as its recording ID. Run `python -m training.extract_counts_v2 --labels labels.csv --video a.mp4 b.mp4 c.mp4 d.mp4 e.mp4 f.mp4 g.mp4` then `python -m training.train_forecast_v2`. Extraction replaces data/processed/counts.csv. Use at least seven recordings and 500 training windows. Match density settings during extraction and use. Set CROWDSHIELD_FORECAST to models/forecast_candidate.pt for evaluation.
- Save job history arrays from GET /api/jobs/{id}/history and independently label incident clips. Run `python -m training.ablation manifest.json` with a JSON array like `[{"history":"clip.json","zone":"main","incident":true,"frames":["a.jpg","b.jpg"]}]`. Include both positive and negative cases. Add --model with an installed local Ollama vision model for offline review and token counts. Review never suppresses live alerts. Inspect signal coverage before interpreting differences.
