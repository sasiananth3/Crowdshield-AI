# Phase 4 regional counting experiment

**Keep Phase 3 for crowd counting.** Phase 4 improved each group below 200 people, but the 50 densest images outweighed those gains. The experiment missed all three adoption criteria in [PR 3](https://github.com/sasiananth3/Crowdshield-AI/pull/3). Neither the default model nor the recommended Phase 3 setup changes.

## Results on the same 316 images

| Measure | Phase 3 | Phase 4 |
|---|---:|---:|
| MAE, people per image | 12.85 | 13.02 |
| RMSE, people per image | 22.48 | 23.11 |
| MAE for 0–49 people (60 images) | 4.78 | 4.73 |
| MAE for 50–99 (109) | 6.71 | 6.68 |
| MAE for 100–149 (50) | 14.75 | 14.22 |
| MAE for 150–199 (47) | 15.89 | 15.26 |
| MAE for 200+ (50) | 31.17 | 33.46 |

The estimated reduction in MAE was −0.17 people per image. The paired 95% bootstrap interval of −0.51 to +0.18 includes zero. This run gives no clear evidence of an overall improvement. The group labels use ground truth and cannot be used to choose a model on unseen images.

| Seed | Selected epochs | Validation MAE | Refit test MAE | Refit test RMSE |
|---|---:|---:|---:|---:|
| 42 | 80 | 15.69 | 13.23 | 23.71 |
| 43 | 85 | 14.54 | 12.87 | 22.51 |
| 44 | 55 | 16.99 | 14.32 | 24.23 |

[Paired report and checkpoint hashes](../reports/phase4.json) · [Trainer and evaluator](../training/phase4.py) · [Tests](../tests/test_phase4.py)

The application estimator agreed with the cached count within 0.0001 people on the first three test images. This was a spot check. The full table uses cached features.

## Inference cost

The [CPU profile](../reports/phase4_profile.json) covers 20 preloaded 1024×768 training images on a virtualized Intel Xeon Platinum 8573C with one PyTorch thread. The active spatial ensemble has 588,323 parameters and uses 6.85 billion convolution FLOPs per image, counting two operations per multiply-accumulate. Mean time was 0.77 seconds per image after feature extraction jobs finished. This includes running the backbone, heads and counting step for each image. It excludes file loading and other app components. Hardware and FLOP conventions vary across studies.

The Git branch contains the training recipe and metrics. Generate the Phase 4 weights below or place a matching private checkpoint at `models/phase4.pt`. The base model must match its recorded hash.

## What changed

Two areas can have equal and opposite count errors. Their errors cancel when the loss checks only the total. Phase 4 also checks each 4×4 block of the feature map. Each feature cell represents a stride of 16 pixels. This experiment changes both the loss and the range of patch sizes, so its results cannot isolate the contribution of either change.

- Phase 3 sampled squares of 12, 16 or 20 feature cells. Phase 4 adds 32, giving the head more context on some batches.
- For prediction error `d = prediction - target`, the loss is mean squared cell error plus 0.025 times mean absolute block-average error plus 0.025 times mean absolute patch-average error. The two absolute penalties share Phase 3's original coefficient of 0.05.
- The frozen MobileNetV2 and three spatial heads are unchanged in architecture. Each head starts from scratch. At inference, the estimator averages their density maps and sums the cells. No legacy blending is used.

## How the comparison was run

Use the official ShanghaiTech Part B split. Seed 42 shuffles 400 training images into 320 for optimization and 80 for validation. For each of seeds 42, 43 and 44, check validation MAE every five epochs and stop after 25 epochs without improvement or at 200 epochs. Reinitialize and refit each head on all 400 images for its selected number of epochs. Keep all three heads.

The comparison uses the same cached backbone outputs for both models on 316 test images. The paired interval resamples 316 image-level differences in absolute error with replacement 10,000 times. Positive differences favour Phase 4. The interval measures image sampling uncertainty for these fitted models. It does not measure training variability or transfer to a new camera.

Phase 3 previously used these test images, including their count strata, and its dense-scene errors motivated this experiment. Use independently annotated footage for external confirmation. These measurements cover whole-frame counts only. They do not establish alert quality, incident prediction or safety readiness.

## Reproduce from the repository root

Use Python 3.12 with CPU PyTorch 2.8 and torchvision 0.23. Keep the original `models/density.pt` and `models/spatial.pt`. Start from a clean checkout or preserve any existing Phase 4 outputs first. The cache step regenerates both sets of features. Packaging and evaluation replace the Phase 4 bundle and report.

```sh
python scripts/download_data.py --only shanghaitech
python -c "import torch; torch.set_num_threads(1); from training.cached_density import cache; cache('train_data'); cache('test_data')"
python -m training.phase4 fit
python -m training.phase4 package
python -m training.phase4 evaluate
python -m training.profile_phase4
python -m pytest -q tests/test_phase3.py tests/test_phase4.py
```

To resume an individual seed, run `python -m training.phase4 fit --seed 42` with the relevant seed before packaging. Regenerate the cache if the original backbone changes.

## Run the packaged heads

Use the existing [setup](../README.md#start-the-project). From a new PowerShell session in the repository root, set the model for this process before launching.

```powershell
Remove-Item Env:CROWDSHIELD_DENSITY -ErrorAction SilentlyContinue
$env:CROWDSHIELD_HEADS = "models/phase4.pt"
$env:CROWDSHIELD_BLEND = "0"
python start.py
```

On Linux or macOS, unset `CROWDSHIELD_DENSITY` and run the following.

```sh
CROWDSHIELD_HEADS=models/phase4.pt CROWDSHIELD_BLEND=0 .venv/bin/python scripts/run.py
```

Check `density_estimate` on a new job. The dashboard's saved evaluation still describes the original checkpoint. To select Phase 3, substitute `models/spatial.pt` for `models/phase4.pt` and restart.
