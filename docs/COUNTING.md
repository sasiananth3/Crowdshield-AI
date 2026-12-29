# Part B counting study

Snapshot of main at 03417af82bbee86095d8871419a26bf780a4fbde. Lower counting
error is better. All errors are people per image. The new model has no completed
five-fold or final result yet. Phase 4 remains the app default.

| Evidence | MAE | RMSE |
|---|---:|---:|
| Original, density_evaluation.json | 19.59 | 33.52 |
| Phase 3, phase3_runtime.json | 12.85 | 22.48 |
| Phase 4, phase4_density_partial.json, ens_400 | 11.15 | 19.19 |
| ESWA single model, project-supplied reference | 10.10 | 17.10 |
| Target | ≤9.50 | ≤16.00 |

The ESWA configuration and exact publication were unavailable for reproduction.
Earlier experiments scored variants on the 316 test images before choosing a
model. These historical results therefore carry selection bias. A new protocol
cannot undo that exposure.

## Historical error analysis

The original input size was 256. Phase 3 and Phase 4 trained heads over frozen
features. In Phase 4, ml/phase4.py freezes the extractor and training/phase4_win.py
fits heads on aligned cached features. The default bundle contains three
heads refitted on 400 images with flip averaging. The partial report covers
316 images per completed variant. Three of six variants were completed.
Missing are mbv2_fpn_dilated_persp, mbv2_fpn_dilated_persp_msloss,
mbv3l_fpn_dilated_persp_msloss and the subsequent cross-backbone ensemble.

[Historical analysis](../reports/count_historical.json) uses the saved local
plain_fpn_pilot_counts.csv column mbv2_fpn_448ch, without fresh inference.
Its MAE and RMSE each match the main report within 0.0001. The CSV is from
a separate pilot, so these intervals describe those predictions. Percentile
95% intervals from 10,000 image resamples (seed 2027) are **9.52–12.94 MAE**
and **15.59–22.78 RMSE**. They exclude training and model-selection uncertainty.

| Ground-truth people | Images | MAE | RMSE |
|---|---:|---:|---:|
| Sparse, below 50 | 60 | 2.86 | 4.05 |
| Medium, 50–199 | 206 | 9.62 | 14.09 |
| Dense, 200+ | 50 | 27.42 | 38.60 |

Dense images contribute 64.0% of squared error. Largest signed misses
(prediction minus truth) were IMG_293 +117.69, IMG_75 −106.58, IMG_148 +81.16,
IMG_74 −81.12 and IMG_61 +67.96. Both directions occur. Keep these examples
out of tuning. Use only out-of-fold training misses for model development.

## Reproduce from the repository root

Install requirements.txt in the project environment. ImageNet MobileNetV2
weights must be cached or downloadable. Use the official Part B directory
with train_data and test_data, each containing images and ground_truth.
Run one process at a time and retain runs/part_b on persistent storage.

```sh
python -m pytest -q tests/test_count_cv.py
python -m training.count_cv cv data/raw/ShanghaiTech/part_B_final
```

Five folds of 80 are balanced by sorting true counts and shuffling within
blocks of five (seed 42). Each seed 42, 43, 44 trains on the other 320 for
40 epochs. One random crop per source per epoch, batch four. Crop native
pixels first, then resize the square crop to 384 with scale 0.8–1.2, flip and
apply light colour jitter. Under zero-based coordinates 129 points in 93
training images fall outside the frame. Project them to the nearest edge
before cropping, exclude points outside the crop and regenerate stride-8
density with a reflected Gaussian. Check mass against retained head count.
This preserves totals but edge localization is uncertain.

Train all MobileNetV2 stages with AdamW (3e-5 backbone, 3e-4 head), cosine
decay, EMA 0.99 and pixel MSE multiplied by map area plus 0.05 times absolute
count error. Start with this objective so transport loss remains an optional
training-only comparison. No Part A or heavier backbone is used. A heavier
replacement would require revisiting the lightweight claim. The three-seed
ensemble uses three full models, unlike the single paper model. Each uses
full-frame original and mirrored views at 0.8, 1 and 1.2 scales. Average
counts, never sum across views. This increases inference cost.

Repeat the CV command to resume from the last completed epoch on the same
commit, device and data. GPU kernels may vary. reports/count_cv.json records
the commit, fold indices, out-of-fold predictions, worst images, breakdown,
best single seed and ensemble. Rank by the larger of MAE/9.8 and RMSE/16.5,
breaking ties by MAE then name. If either threshold fails, inspect training
errors and archive the CV artifacts before a new experiment. Do not test.

Only after pooled CV MAE <9.8 and RMSE <16.5, on the same checkout, run once

```sh
python -m training.count_cv final data/raw/ShanghaiTech/part_B_final
```

This refits the selected seed or ensemble on 400, reserves the test run
before loading annotations, and evaluates the selected system and its
CV-best single in the same pass. reports/count_final.json stores the hash,
both scores, intervals and density breakdowns. The Evaluation tab reads
these reports. The local test.started marker cannot enforce exclusivity
across clones. Preserve it even after interruption. If the target is missed,
report the miss and return to training-only analysis. No test-driven tuning
or rerun on these images.

## Separate safety evaluation

The unlabelled risk audit cannot validate alerts, the LSTM or OpenClaw.
Use independent labelled footage with incident onset times and negative
hours. Match one alert per event within a predefined window. Report unmatched
alerts per negative hour, missed events and median onset minus first matched
alert time. Compare identical clips with rules alone, then LSTM, then verifier,
and each component removed. No safety result enters the counting comparison.
