# Phase 5 crowd counting

**Keep Phase 3 as the recommended counting model.** Phase 5 reduced MAE by 4.68% on the 50 most crowded Part B images. Across all 316 images it raised MAE by 7.10%. This misses the adoption criteria in [PR 4](https://github.com/sasiananth3/Crowdshield-AI/pull/4). No app default has changed.

[Paired evaluation and validation history](../reports/phase5.json) · [CPU profile](../reports/phase5_profile.json) · [Model](../ml/phase5.py) · [Training](../training/phase5.py) · [Evaluation](../training/evaluate_phase5.py)

## Fixed-checkpoint comparison

Errors are in people per image. Lower is better.

| ShanghaiTech test set | Images | Phase 3 MAE | Phase 5 MAE | Phase 3 RMSE | Phase 5 RMSE |
|---|---:|---:|---:|---:|---:|
| Part B | 316 | 12.85 | 13.76 | 22.48 | 22.59 |
| Part A, transfer check | 182 | 110.77 | 110.89 | 182.72 | 179.73 |

The estimated Phase 5 minus Phase 3 increase in MAE was 0.91 people on Part B (95% paired bootstrap interval +0.43 to +1.39). The Part A increase was 0.12 (−1.77 to +2.00), with no clear difference in average error. The JSON reports the opposite sign, where positive means improvement.

| Part B annotated count | Images | Phase 3 MAE | Phase 5 MAE |
|---|---:|---:|---:|
| 0–49 | 60 | 4.78 | 6.14 |
| 50–99 | 109 | 6.71 | 8.57 |
| 100–149 | 50 | 14.75 | 16.27 |
| 150–199 | 47 | 15.89 | 15.90 |
| 200+ | 50 | 31.17 | 29.71 |

The 169 images below 100 people account for most of the regression. The count groups use annotations. A live system cannot choose a model using these labels. A future experiment could use a Phase 3 estimate to select a correction, with thresholds learned only on out-of-fold training predictions and validated on new footage.

## Execution checks

The training-only ensemble started at 15.43 validation MAE. Epoch 10 scored 15.32. Refitting for ten epochs on 400 images did not carry this small improvement over to the Part B test set. Thirteen focused tests passed. On the first three images of each test set, both application estimators matched the cached counts to within 0.001 people.

The complete Phase 5 counting model has 590,676 parameters. For 1024×768 inputs its convolutions use 6.87 billion FLOPs at two operations per multiply-accumulate. On 20 preloaded Part B training images, mean time was 0.824 s, median 0.783 s and 95th percentile 1.025 s using one PyTorch thread on a virtualized Xeon Platinum 8573C. These times exclude file decoding, tracking and UI work. Hardware and counting conventions differ across benchmarks.

## Design

The existing Phase 3 ensemble predicts the initial density map. A second module projects its backbone features into 16 channels. At each location it concatenates a local feature with 3×3 and 7×7 averages. A small network transforms the concatenation into a multiplier between 0.5 and 1.5. Its last layer starts at zero, so the initial multiplier is one. The count is the sum of the corrected map.

Only the final MobileNetV2 block (learning rate 0.00001) and the new context module (0.001) update. Batch normalization statistics and all three spatial heads stay fixed. AdamW uses weight decay 0.001 and gradient clipping at 1.0. An exponential moving average incorporates 10% of each new parameter value per step.

Training uses a 24×24 feature patch. One third of the time, the sampler takes the most populated centre among three random patches from that training image. The other draws use a uniform random location. The loss uses only the central 16×16 cells to avoid artificial patch edges. It combines mean squared cell error with 0.05 times the mean absolute patch-average error.

## Protocol and limitations

1. Rebuild the Phase 3 warm starts on the original 320-image training subset with seeds 42, 43 and 44. The 80 validation images select the original heads at 90, 105 and 55 epochs respectively. Keep the all-400-image Phase 3 heads out of this step.
2. Use seed 45 for one joint adaptation run. Record epoch zero and choose the lowest validation MAE among epochs 1 through 10. This evaluates a changed model even when epoch zero wins.
3. Restart from the packaged Phase 3 heads fitted on all 400 Part B training images. Train on all 400 for the selected number of epochs. Freeze the resulting checkpoint before comparing either test partition.
4. Compare on all 316 Part B test images, then separately on 182 Part A test images. Part B informed earlier phases. Part A tests transfer within ShanghaiTech and cannot establish performance on an independent live camera. No Part A examples are used for training or selection.
5. Resample paired absolute-error differences with replacement 10,000 times, seed 42. Positive reductions favour Phase 5. Intervals reflect variation across images, excluding the effect of retraining. Both models use the same cached prefix of the backbone. The evaluator checks that these frozen weights match.

The comparison changes the sampling rule, context module and final block together. A separate ablation would be needed to estimate their individual effects. Density error does not measure tracking, risk estimation, alert quality or safety.

## Reproduce

Use Python 3.12 with the project dependencies. This run used PyTorch 2.8 CPU and torchvision 0.23. Keep the original base checkpoint and Phase 3 heads. Work in a clean checkout as the commands regenerate caches, training-only weights, the experimental checkpoint and reports. Keep the original ShanghaiTech ZIP in the download directory for the cache reader.

```sh
python scripts/download_data.py --only shanghaitech
python -c "import torch; torch.set_num_threads(1); from training.cached_density import cache; cache('train_data')"
python -m training.phase5_warmup
python -m training.phase5_cache train
python -m training.phase5
python -m training.phase5_cache test
python -m training.phase5_cache external
python -m training.evaluate_phase5
python -m training.profile_phase5
python -m pytest -q tests/test_phase3.py tests/test_phase5.py
```

## Try the experimental checkpoint

The branch contains the recipe and reports. Generate the checkpoint above or supply the private weight file at `models/phase5.pt`. Phase 5 packages its own backbone and ensemble. Keep the default weights in place.

After the [normal setup](../README.md#start-the-project), stop the old server and use a new PowerShell session at the project root.

```powershell
Remove-Item Env:CROWDSHIELD_HEADS, Env:CROWDSHIELD_BLEND -ErrorAction SilentlyContinue
$env:CROWDSHIELD_DENSITY = "models/phase5.pt"
python start.py
```

On Linux or macOS use the following.

```sh
unset CROWDSHIELD_HEADS CROWDSHIELD_BLEND
CROWDSHIELD_DENSITY=models/phase5.pt .venv/bin/python scripts/run.py
```

Check the density estimate on a new job. The dashboard's saved evaluation is for the original checkpoint. To restore Phase 3, clear the density override and follow [Phase 3 setup](PHASE3.md).
