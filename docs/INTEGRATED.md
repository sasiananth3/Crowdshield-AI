# Integrated research build

This build is for a supervised local demonstration. It has no authority to operate gates, dispatch responders or identify dangerous people. Follow the venue's procedures. An unavailable feed, missing estimate or low score cannot establish safety.

## Run and demonstrate

Use Python 3.12 and Node 22+. Run commands at repository root. Bootstrap builds the client, installs CPU wheels, downloads the detector and UMN demonstration, and runs tests. First density inference may fetch the ImageNet backbone. Review the university's use terms before downloading footage. Use bootstrap with `--skip-demo` to omit UMN.

Windows PowerShell

```powershell
py -3.12 scripts/bootstrap.py
$env:CS_CAMERA_GATE="0"
.\start.bat
```

Linux

```bash
CS_CAMERA_GATE=0 ./start.sh
```

For later commands activate the virtual environment with `.venv\Scripts\Activate.ps1` or `source .venv/bin/activate`. Use `python scripts/maintain.py --verify` to compare bundled files against the Git-tracked SHA-256 manifest before loading. Only use trusted weights. The manifest covers bundled weights, excluding separate YOLO, pose and backbone downloads.

1. Open http://127.0.0.1:8000. Load the sample, choose full frame, capacity 10 and LSTM. This capacity exercises the UI. It has no venue significance. Leave external verification disabled.
2. Start analysis. Compare detected boxes, trajectory traces and estimated density. The two model outputs overlap. Neither is manual truth. Observe forecast warmup, inspect risk reasons and acknowledge the warning. Stop and inspect History, CSV and Evaluation.
3. On Cameras, open an authorized source. Configure zones, sampling rate and width. Repeat with a second camera. The wall refreshes every five seconds. The selected job receives more frequent WebSocket updates. Stop each worker explicitly before deleting a job. Opening an existing source resumes the UI for that job. Recreate stopped jobs to change settings.
4. For RTSP set a server environment variable named `CS_CAMERA_LOBBY` to the actual URI in a private environment. The API accepts aliases only. Keep credentials out of command history and logs. OpenCV/FFmpeg diagnostics may contain addresses. Most local webcams are exclusive to one process. Test disconnect and recovery on the actual device before any field evaluation.

## Interfaces and data flow

The React client talks to a single FastAPI process. A job owns its detector, ByteTrack state, motion windows, zone features, optional pose state, forecasters and debouncer. The latest frame buffer holds one decoded frame per camera. Acquisition replaces unconsumed frames. Reconnect waits back off from 0.5 to 15 seconds. A new stream generation or histogram cut resets temporal state. File decoding uses a sampled stride. Camera timing uses monotonic time at decode. Normalized coordinates are relative to the processed image. Velocities are image fractions per second. Tracked foot-point crossings require consecutive matching identities. First sightings and ID losses do not count as boundary crossings.

Density uses a cached read-only three-head MobileNetV2 pyramid. A zone integrates the local grid. Optional offset is in people and applies to the zone estimate before blending. The prior is attenuated by detector/density disagreement and adjusted for mean detector confidence. Missing density falls back to tracked detections. The default prior is zero in the UI. Fit offsets and priors on separate recordings before using them. The original head remains available through the legacy environment overrides in README. Occupancy, motion and projected growth generate an experimental score with a movement floor. Persistence, cooldown, escalation and recovery precede warning storage. Optional external review is synchronous after local storage and can delay subsequent inference.

SQLite WAL stores jobs, samples, alerts and reviews. The latest annotated frame, heatmap and evidence snapshots live under runtime/jobs. See [the local OpenAPI explorer](http://127.0.0.1:8000/docs) for request schemas. HTTP Basic applies to the entire app when a password is configured.

| Interface | Contract |
|---|---|
| GET /api/cameras and POST /api/cameras | List aliases, then register with `{"camera":"GATE","width":640}`. Returns a ready job. |
| POST /api/videos or /api/demo | Upload multipart file or reference local UMN footage. |
| GET /api/jobs and GET /api/jobs/{id} | Status, stream, dropped frames, model, throughput and latest sample. |
| POST /api/jobs/{id}/start | Body below. Capacity, area and thresholds are per zone. |
| POST /api/jobs/{id}/stop and DELETE /api/jobs/{id} | Stop, then remove a finished job, associated evidence, uploads and DB rows. |
| GET /api/jobs/{id}/history, /frame, /export | Latest 10,000 samples in chronological order, JPEG with optional heatmap flag, CSV. Append each suffix to the job path. |
| WS /ws/jobs/{id} | Job snapshot about every 750 ms. HTTP polling remains available. |
| GET /api/alerts and /api/alert-verifications | Latest 200, optional job_id filter. Each warning carries capture timing, zone, job, risk and review metadata. |
| POST /api/alerts/{id}/received and /acknowledge | First dashboard receipt and separate human acknowledgement. GET /api/alerts/{id}/frame serves evidence. |
| GET /api/health and /api/evaluation | Runtime resources, weights, optional provider availability and saved offline benchmarks. |

```json
{"zones":[{"id":"gate","name":"Gate","polygon":[[0,0],[1,0],[1,1],[0,1]],"capacity":100,"area_m2":80,"thresholds":[35,60,80],"density_prior":0,"density_offset":0,"persistence_s":1.5}],"sample_fps":2,"forecast_mode":"persistence","enable_pose":false,"verify_alerts":false}
```

Samples contain timestamp in seconds, detected_people, detections, density_estimate, density_status, motion, pose, zones and inference_ms. Each zone includes count, density_count, signals, runtime_vector, forecast and risk. See ml/signals.py for ordered runtime features and missingness flags. Trend forecasts at 3 and 10 seconds use recent linear slope. A selected LSTM reports its own horizon. Do not substitute a Mall frame-index checkpoint for a seconds model.

## Deployment boundaries

Use the variable names in .env.example. Set them in the launching process. The app does not automatically load dotenv. With neither password set, loopback demo mode allows all operations. Set strong distinct CS_OPERATOR_PASSWORD and CS_VIEWER_PASSWORD values for operator and read-only viewer accounts. Viewer access includes sensitive imagery and exports. Install behind TLS with trusted origin/host configuration before any network exposure. No credential is embedded in the UI. Run one server process. CS_WORKERS defaults to two. A small GPU may require one. Set CS_HALF=1 for optional CUDA detector FP16 and CS_LOW_LIGHT=1 for experimental dark-frame CLAHE. Density AMP is automatic on CUDA. Bootstrap defaults to CPU. Use a compatible CUDA wheel pair and confirm the reported device before GPU benchmarking.

```bash
docker build -t crowdshield-local .
docker run --rm -p 127.0.0.1:8000:8000 --env-file .env -v crowdshield-runtime:/app/runtime crowdshield-local
python scripts/maintain.py
python scripts/maintain.py --days 30
python scripts/maintain.py --days 30 --apply
```

Docker is a CPU upload configuration. Supply a private .env and mount approved demo data separately if required. Docker and Windows startup were not tested here. Stop the server before maintenance. The first command after Docker backs up SQLite, the second backs up and previews expired jobs, the third backs up and removes expired inactive jobs. Expiry uses job creation time. Protect and expire backups separately. Database backups do not copy media. For restore, stop the app and restore a verified database into a clean runtime folder alongside matching authorized media. There is no production database adapter, automatic backup rotation or anonymization. Avoid long retention. Raw frames may contain recognizable people.

## Reproducible evaluation

[Measured outcomes and limitations](../reports/INTEGRATION.md)

```bash
python scripts/download_data.py --only shanghaitech
python -m training.audit_count --original
python -m training.audit_count
python -m training.candidate --epochs 10 --seeds 42 43 44 --out runs/pilot3
python -m training.candidate --epochs 160 --seeds 42 43 44 --out runs/long
python -m training.figures
```

Only the short trial was run. Validation uses a train-only seed-42 permutation, 320 train and 80 validation. Three seeds per configuration. The original three-head bundle remains the reference. The regional variant adds regional loss and oversamples images with at least 200 people. The perspective variant also adds normalized vertical coordinates, count-preserving feature resizing and feature masking. These are grouped experiments. They do not isolate effects or prove robustness under occlusion. The selection statistic is mean best validation MAE across seeds. Keep trial outputs under runs. The candidate script never evaluates the official test. Freeze settings and obtain a genuinely unseen external holdout before promotion. The 316-image reused test estimates reproduction only.

For Mall obtain the [CUHK research dataset](https://personal.ie.cuhk.edu.hk/~ccloy/downloads_mall_dataset.html), extract into data/raw/mall_dataset so the nested mall_dataset directory contains frames and mall_gt.mat. Cite Chen, Loy, Gong and Xiang, *Feature Mining for Localised Crowd Counting*, BMVC 2012, and Chen, Gong, Xiang and Loy, *Cumulative Attribute Space for Age and Crowd Density Estimation*, CVPR 2013. Research use only.

```bash
python -m training.evaluate_cross_camera --phase4 models/phase4/mbv2_fpn_448ch.pt
python -m training.calibrate_mall
python -c "from ultralytics import YOLO; YOLO('models/yolo11n.pt')"
python -m training.compare_detectors
python -m training.prepare_crowdhuman data/raw/crowdhuman_source
python -m training.train_detector --data data/raw/CrowdHuman/data.yaml --epochs 50 --output runs/person.pt
python -m training.compare_detectors --data data/raw/independent_person.yaml --weights models/yolov8n.pt models/yolo11n.pt runs/person.pt
python -m pip install --no-deps trackeval==1.3.0
python -m training.tracking data/raw/tracking.mp4 data/raw/person_tracks.csv
```

The detection converter requires Images and the official train/val ODGT files. Keep [CrowdHuman terms](https://www.crowdhuman.org/download.html) with your data and obtain approval independently. Filter ignored boxes according to the official protocol. The detector comparison with --data requires an independent YOLO test split with person class 0. Tracking expects every frame labelled for people, one row per visible person as frame,id,left,top,width,height in pixels, no header, starting at frame 1. Use one camera at a time and remove ignore regions according to a documented protocol. Identity metrics use TrackEval. No PETS sequence, local bounding boxes or manually linked trajectories were present. Verify PETS sequence-specific rights before use. ShanghaiTech A and [UCF-QNRF](https://www.crcv.ucf.edu/research/data-sets/ucf-qnrf/) are prospective head-point counting datasets. They cannot certify tracking or incident decisions. No additional redistribution rights are assumed.

## Labelled recordings

Export the JSON history endpoint, not the simplified CSV. Give each event and recording stable unique IDs. Keep an entire event and all its overlapping cameras on one split. Also hold out venues for transfer studies. Collect ordinary matched operating periods, exposure durations, incident onset, escalation and recovery times with two independent reviewers and adjudication. Obtain venue and participant authorization, minimize identifying material and keep footage out of Git. For genuinely independent performance, lock test annotations before selecting thresholds. Do not promote inferred counts or reviewer model opinions to truth.

* Event forecast manifest is an array with keys split (train, val or test), recording, event, history (path), zone and labels (array of timestamp in seconds and count pairs as JSON objects). Each label must have an eight-second history preceding its forecast origin. The loader rejects cross-partition identity reuse, gaps above 0.75 seconds and scene-cut windows. Use 2 Hz or higher. Count errors are measured at 3 and 10 seconds. Use CROWDSHIELD_FORECAST to load an independently approved seconds checkpoint. Mall frame experiments cannot supply seconds.
* Risk manifest is an array with recording, history, zone, incident (boolean), duration_s and optional incident_start_s. Each row represents one labelled clip. Use continuous unclipped negatives to quantify false alarms per hour. The report compares replay variants, with clip-level bootstrap intervals, not an independent end-to-end field certification. The optional external ablation can send data to a provider. Leave it disabled without explicit consent. Live review remains advisory.

```bash
python -m training.event_forecast data/private/events.json
python -m training.evaluate_risk --manifest data/private/incidents.json --output runs/risk.json
python -m training.measure_runtime --db runtime/crowdshield.sqlite3
python -m pytest -q
cd frontend
npm ci
npm run build
npx playwright install chromium
npm run verify
npm audit
```

Use CROWDSHIELD_INTEGRATION=1 to enable the real-weight UMN test. Set CROWDSHIELD_BROWSER_PATH if using an existing Chromium executable. The browser test starts its own server and needs port 8000 free. Run pip-audit against requirements.txt and the installed environment. A passing test suite does not override an unresolved advisory.

For compatible GPUs benchmark native CUDA first. Optional detector-only export experiments require separate runtimes and reproducible versions. With Ultralytics installed, run `yolo export model=models/yolov8n.pt format=onnx imgsz=480` or on the target NVIDIA machine `yolo export model=models/yolov8n.pt format=engine imgsz=480 half=True device=0 workspace=1`. Supply the exported paths to training.compare_detectors --weights with matching --size and test YAML. These exports and parity were not tested. For acceptance run sustained single-camera tests with 15 or more requested samples per second, at least one multi-camera disconnection trial, and log FPS, resource use, queue drops and latency under both idle and loaded conditions.
