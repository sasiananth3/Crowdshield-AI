# Phase 3 crowd counting

On ShanghaiTech Part B, averaging three new spatial heads reduced mean absolute error by **25.07%** relative to the Phase 2 blend. On the same 316 test images, the estimated counts were off by 12.85 people on average. The target was 14 or less.

| Method | MAE | RMSE |
|---|---:|---:|
| Original repository model | 19.59 | 33.52 |
| Phase 2 blend | 17.15 | 32.20 |
| Phase 3 spatial heads with 50% legacy contribution | 14.47 | 25.93 |
| Phase 3 spatial heads alone | **12.85** | **22.48** |

Lower is better. The Phase 3 spatial model reduced RMSE by 30.19% against Phase 2. The reported comparison uses one benchmark. Both variants were evaluated on the test set before recommending the spatial-only configuration. A new camera dataset is needed for an independent confirmation. These results concern whole-frame density estimates only. YOLO box counts, forecast accuracy, alarm quality and throughput require separate evaluation.

## Run the trained model

In a configured checkout with the original models/density.pt, run from the repository root in PowerShell.

```powershell
Remove-Item Env:CROWDSHIELD_DENSITY -ErrorAction SilentlyContinue
$env:CROWDSHIELD_HEADS="models/spatial.pt"
$env:CROWDSHIELD_BLEND="0"
python start.py
```

On Linux or macOS, unset CROWDSHIELD_DENSITY and set the same two environment variables with export. The original model remains the default. Clear CROWDSHIELD_HEADS and CROWDSHIELD_BLEND and restart to restore it. The runtime verifies the base checkpoint hash. Do not overwrite density.pt. Read the density estimate in history. The dashboard's saved Phase 1 metrics describe the original checkpoint.

## Evidence

- [Benchmark comparison](../reports/phase3.json) includes per-seed results, validation MAE, count ranges and paired bootstrap intervals for both variants.
- [Application estimator](../reports/phase3_runtime.json) and [legacy blend](../reports/phase3_blend.json) use original images directly. Small floating-point differences from cached evaluation are expected.
- The comparison uses a fixed 320/80 train-validation partition, three seeds, and refitting on all 400 training images. Validation selected 90, 105 and 55 epochs for seeds 42, 43 and 44. Each convolutional head uses neighbouring features from a frozen MobileNetV2, variable-size patches, horizontal flips, AdamW, cosine decay, exponential weight averaging and early stopping. Training minimizes spatial MSE plus 0.05 times absolute count error normalized by the number of output cells.
- A separate CPU pilot fine-tuned the last two backbone blocks and seed 42 head for three epochs. Validation MAE rose from 16.06 to 22.59. The distributed spatial model excludes this pilot. The GPU workflow supports up to 200 epochs, lower backbone learning rate, adaptive rate reduction, early stopping, variable image scales and colour augmentation. The long GPU run has not been performed.

| Annotated people | Images | Phase 2 MAE | Phase 3 MAE |
|---|---:|---:|---:|
| 0–49 | 60 | 8.79 | 4.78 |
| 50–99 | 109 | 9.03 | 6.71 |
| 100–149 | 50 | 14.98 | 14.75 |
| 150–199 | 47 | 17.43 | 15.89 |
| 200 and above | 50 | 46.80 | 31.17 |

## Reproduce on CPU

First download ShanghaiTech Part B if necessary and evaluate the packaged weights. Use Python 3.12 with the project dependencies. The measured run used PyTorch 2.8 CPU and torchvision 0.23.

```sh
python scripts/download_data.py --only shanghaitech
python -m training.evaluate_density_v2 --heads models/native.pt --blend
python -m training.evaluate_density_v2 --heads models/spatial.pt
```

Optional retraining below regenerates caches in runtime, replaces models/spatial.pt and updates reports/phase3.json. Use a separate checkout to retain the original trained weights.

```sh
python -c "from training.cached_density import cache; cache('train_data'); cache('test_data')"
python -m training.phase3_cached
python -m training.benchmark_phase3
python -m training.finetune_phase3 --epochs 3 --interval 3 --blocks 2 --device cpu --output models/pilot.pt
```

For the longer experiment use the included Colab notebook or run the following after the spatial training step. The trainer uses distinct seed 42 starting weights for validation selection and full-data refitting. It replays the selected learning rates on all training images. Check validation MAE against the warm start before evaluating a candidate on independent data.

```sh
python -m training.finetune_phase3 --device cuda --epochs 200 --blocks 3
```
