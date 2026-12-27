# CrowdShield AI · research evidence

27 December 2026 · integration/live-research · source baseline 03417af. This is a development report. No independent field acceptance, incident classification or operational certification is claimed.

![Counting errors, archived forecasts, training objectives and validation results](comparison.svg)

## Frozen checkpoint reproduction

The two deployed loaders ran on the same 316 ShanghaiTech Part B test images. Dataset SHA-256 matched the saved receipt. This test set has been inspected repeatedly. Treat results as reproduction. Count conservation was checked on each estimated grid. Numbers are errors in people per image. Lower is better.

| Run | MAE | RMSE | MAE for 200+ |
|---|---:|---:|---:|
| [Original](runtime_original.json) | 19.594 | 33.518 | 46.385 |
| [Default mbv2_fpn_448ch](runtime_phase4.json) | 11.154 | 19.191 | 27.420 |
| Proposed target | 9.500 | 15.000 | 25.000 |
| Remaining reduction needed | 1.654 | 4.191 | 2.420 |

The 50 dense examples remain the largest source of error. Across 2,000 deterministic image-resampling draws the default model's 95% intervals are 9.545–13.054 MAE and 15.540–22.940 RMSE. These intervals do not account for test-set selection or unseen venues. Numeric reruns used CPU PyTorch 2.5.1, torchvision 0.20.1 and the existing checkpoints. The dependency update happened after these runs.

## Retraining experiment

[Validation curves](pilot.json). Nine short runs sharing the same 320/80 partition. The cache was built solely from 400 training images. The first run used seed 42, and the repeat used 43 and 44. The file combines their logs, with arithmetic means of individual best validation MAEs. Evaluation occurred every five epochs for ten epochs. Training loss uses patch objectives and has a different scale to validation count error.

| Configuration | Mean validation MAE |
|---|---:|
| Plain pyramid | 31.990 |
| Regional loss and dense oversampling | 33.788 |
| Regional plus perspective, feature rescaling and masking | 30.205 |

The best short trial does not justify deployment. No candidate was selected using official test data. These short runs are not comparable to a refitted full-length ensemble. Trial weights were kept out of the production checkpoint directory. No new validated production checkpoint was obtained.

## Transfer and motion

[CUHK Mall](cross_camera_mall.json) uses 100 evenly spaced matched frames. The spatial head scored 2.923 MAE and 3.757 RMSE. Default Phase 4 scored 5.910 and 6.684 with bias −5.648. This is a material regression under camera change. Do not transfer the ShanghaiTech scores to CCTV footage.

[Detector timings](detector_trials.json). On UMN at detector input 480, three warmups and 30 measured CPU frames, YOLOv8n plus ByteTrack processed 3.89 FPS and YOLO11n plus ByteTrack processed 3.71 FPS. This was a short shared-CPU test. Timing excludes density and UI. We retained YOLOv8n. No independent labelled boxes or track sequences were available. Precision, recall, mAP, IDF1, HOTA and ID-switch rate remain unmeasured on real ground truth.

[Prior forecasting evidence](forecast_v3_evaluation.json) includes manual Mall input counts with frame-index horizons. The previous UMN models used detector-derived pseudo-counts. Neither establishes event-disjoint runtime forecast accuracy. The new timestamped comparison needs independent count labels per recording. Fixture tests only validate the software path.

## End-to-end observations

Three short Linux CPU Chromium runs used 320 × 240 UMN video, 2 requested samples/s, LSTM enabled, pose disabled and a deliberately low capacity to exercise notifications. Measurements were collected during development on a shared host. Wall-clock processing rate for a recorded clip is not camera capture FPS.

| Trial | Samples | Processing FPS | Inference P95 | Dashboard receipt P95 |
|---|---:|---:|---:|---:|
| [A](runtime_demo.json) | 31 | 4.39 | 428 ms | 979 ms |
| [B](runtime_check.json) | 27 | 1.32 | 2,016 ms | 2,565 ms |
| [Final](runtime_final.json) | 29 | 3.75 | 364 ms | 560 ms |

There were only two alert receipts per run. Receipt measures local decode of the triggering sample through return of a browser animation-frame callback to the server. It excludes onset-to-trigger persistence, network capture and operator reaction. It does not prove an alert was seen. These measurements cannot establish the 2-second latency goal. The 15 FPS target, extended memory stability and RTX 3050 behavior remain unverified.

No labelled incident and normal cohort was supplied. Precision ≥90%, recall ≥95%, F1 and PR-AUC ≥90%, ≤1 false alarm/hour, ≤5% missed incidents and ≥10 seconds of lead time where applicable are research goals only. Incident confusion matrices and precision–recall curves require true labels. The offline replay computes them when supplied. The score called PR-AUC uses step-wise average precision with grouped ties. No claim of superiority to published methods is supported without matching their protocols.

## Reproducibility

See [integration guide](../docs/INTEGRATED.md) for exact commands, data contracts, setup and safeguards. Open PRs for earlier accuracy changes and plain-FPN validation were reviewed. Neither was merged into this build. No private footage, user credentials or external-verifier requests were used for the benchmarks.

## Within-camera calibration pilot

[Frame indices and errors](mall_calibration.json) · CPU Torch 2.13, YOLOv8n at 480, full-frame density. We took 60 early frames to estimate a median additive density correction and select a prior from 21 values. We then evaluated 60 late frames. The 100 frames used above were excluded. Counts come from manual Mall annotations. The recording and camera are shared across these sets, so the comparison cannot establish generalization to a new camera.

| Model | Later-frame MAE | RMSE |
|---|---:|---:|
| Detector with tracking | 27.733 | 28.312 |
| Uncorrected density | 5.463 | 6.382 |
| Density with +5.279 people fitted on early frames | 2.692 | 3.347 |
| Adjusted fusion | 8.592 | 9.208 |

The detector severely undercounted these scenes. Even a prior of 1 is attenuated by disagreement in the experimental blend, giving the weak detector too much influence. The corrected density row is a separate offline calculation. Avoid deploying either this offset or the fusion setting at other venues. Existing detector-based risk can miss crowding in such scenes. Obtain independent per-camera labels and fit signal reliability before relying on the score.

## Dependency and execution checks

The npm audit initially flagged three packages. After compatible lockfile updates npm ci, the production build and npm audit succeeded, with zero reported frontend findings. A direct-pin pip-audit check reported 52 advisories across Torch and Pillow before updates. With Torch 2.13.0, torchvision 0.28.0 and Pillow 13.0.0, one advisory remained (Pillow CVE-2026-137940, no listed fix). Keep the vulnerability check blocking and restrict input to trusted footage. This check did not assess all transitive dependencies. Bash syntax and model checksums were checked locally. Neither the Docker image nor the Windows setup was exercised.

The final serialized test run used Python 3.12, torch 2.13.0+cpu, torchvision 0.28.0+cpu, Pillow 13, NumPy 2.3.5, OpenCV headless 5.1.0, Ultralytics 8.4.153 and TrackEval 1.3.0. Some versions differ from requirements.txt. The suite passed 79 tests with two deprecation warnings in 18.70 seconds using CROWDSHIELD_INTEGRATION=1 and one thread each for OMP, OpenBLAS and MKL. A prior concurrent run timed out in the video test while CPU calibration jobs ran. The detector now restores thread count after lazy initialization. Sustained concurrent performance is still open.

[Browser report](browser_verification.json) covers Chromium at desktop and mobile sizes, local UMN inference, warning acknowledgement, heatmap, camera navigation, benchmark display and export. Two camera workers, dropped frames and reconnect were tested using controlled capture fixtures. No physical CCTV or webcam was attached. No external visual verification service was contacted. Checkpoints were hash-checked, with actual inference exercised for the default, original and spatial counters, YOLO and the default LSTM. Hash integrity alone says nothing about accuracy.
