# CrowdShield AI

[Integrated research deployment, camera settings, API and test evidence](docs/INTEGRATED.md) · [Reproduced counting and forecasting plots](reports/comparison.svg)

Run locally with authorized data. Recorded-video tests passed. Camera transport tests use fixtures. Field performance, incident accuracy and target hardware remain unverified.

## Phase 4 crowd counting (default)

Run `python start.py` after setup. New video jobs use the bundled
`models/phase4/mbv2_fpn_448ch.pt` with three refitted heads and flip averaging.
Torchvision may download pretrained MobileNetV2 weights on first use.
The [Phase 4 report](reports/phase4_density_partial.json) records 11.15 MAE
and 19.19 RMSE on 316 ShanghaiTech Part B images.

Set `CROWDSHIELD_PHASE4_CKPT` to select another Phase 4 bundle. This takes
priority over legacy settings. Setting it to an empty string or supplying
`CROWDSHIELD_DENSITY` or `CROWDSHIELD_HEADS` alone selects the older loader.
To restore the default, unset all three variables and restart the server.

## Phase 3 crowd counting

**Phase 3 is included on `main` and runs on request.** It estimates the number
of people in a full image by averaging three density maps from a frozen MobileNetV2
backbone and three trained convolutional heads. On 316 ShanghaiTech Part B test
images, mean absolute error fell from 17.15 people per image with Phase 2 to
**12.85 with Phase 3**, a **25.07% reduction**.

[Phase 3 setup and reproduction](docs/PHASE3.md) · [Benchmark JSON](reports/phase3.json) · [Full-image results](reports/phase3_runtime.json) · [Phase 2 setup](docs/PHASE2.md)

### Review Phase 3 with an AI assistant

Connect the repository on `main`. The text files below are enough for a code
and results review. Reproducing the numbers also requires the trained weights,
dependencies and ShanghaiTech Part B data.

| Review question | Files to open |
|---|---|
| How are density maps generated and combined? | [Spatial head](ml/phase3.py) and [DensityEstimator.predict](ml/density.py) |
| How were epochs selected and the three heads refitted? | [Training](training/phase3_cached.py) and [experiment notes](docs/PHASE3.md) |
| How were the scores calculated? | [Cached comparison](training/benchmark_phase3.py), [image evaluator](training/evaluate_density_v2.py) and [original baseline](reports/density_evaluation.json) |
| Which model runs in the app? | [Worker](backend/app/worker.py), [evaluation API](backend/app/main.py) and [dashboard](frontend/src/App.jsx) |
| How can I check the implementation? | [Phase 3 tests](tests/test_phase3.py) and [CPU reproduction steps](docs/PHASE3.md#reproduce-on-cpu) |

**Suggested review prompt**

> Review CrowdShield Phase 3 on main. State the commit you inspected. Trace the
> model from training through DensityEstimator to the worker. Compare the original,
> Phase 2 and Phase 3 MAE and RMSE using the reports linked above. Check the data
> split, checkpoint selection, test-set reuse and errors in scenes with 200 or
> more people. Cite file paths for each finding. Separate saved results from
> tests you ran and propose the smallest experiment to verify generalization.

### Run Phase 3 after setup

Follow [Start the project](#start-the-project) to install dependencies. Stop
any running server, keep the original `models/density.pt` and start the app
from the repository root with the spatial heads enabled.

**Windows PowerShell**

```powershell
Remove-Item Env:CROWDSHIELD_PHASE4_CKPT, Env:CROWDSHIELD_DENSITY -ErrorAction SilentlyContinue
$env:CROWDSHIELD_HEADS = "models/spatial.pt"
$env:CROWDSHIELD_BLEND = "0"
python start.py
```

**Linux or macOS**

```sh
unset CROWDSHIELD_PHASE4_CKPT CROWDSHIELD_DENSITY
CROWDSHIELD_HEADS=models/spatial.pt CROWDSHIELD_BLEND=0 .venv/bin/python scripts/run.py
```

Without these overrides the app uses Phase 4. Check
`density_estimate` in the history of a new video job. The dashboard's Evaluation
tab shows the Phase 4 and original density benchmarks separately. YOLO detections and incident
alerts have separate evaluation requirements.

## Project overview

A working, local research prototype connecting crowd video analysis, trained
models, a FastAPI backend, SQLite history, and a React operator dashboard.
Built from the software-only proposed system in the supplied project-planning PDF.

**Submission status:** the software pipeline works. Improved accuracy over the
reference papers, stampede prediction, and safety readiness are **not established**.
All displayed counts come from inference; missing models are reported explicitly.

## Start the project

If you received the project ZIP, extract it and open a terminal in the extracted
project folder. Skip the Git clone commands below and proceed to setup.

Install **Python 3.12**, **Node.js 22 or newer**, and Git. Allow several GB of free
disk space for dependencies. First-time setup needs internet; processing is local.

```bash
git clone -b integration/live-research https://github.com/sasiananth3/Crowdshield-AI.git
cd Crowdshield-AI
```

Windows:

```bat
py -3.12 scripts/bootstrap.py
start.bat
```

If you prefer to start it with Python, use the Python entrypoint instead of the
batch file:

```powershell
python start.py
```

`start.bat` is a Windows command script and must not be passed to Python.

Linux/macOS:

```bash
python3.12 scripts/bootstrap.py
.venv/bin/python scripts/run.py
```

Open **http://127.0.0.1:8000**. API documentation is at
**http://127.0.0.1:8000/docs**. Keep the terminal running.
The application binds to localhost with optional operator and viewer
authentication. Do not expose it to a network without a security review.

Setup creates a local virtual environment, installs CPU inference dependencies,
downloads official YOLOv8 weights and the UMN demonstration video, builds the
dashboard, and runs unit/API tests. The trained density and count-LSTM checkpoints
are included, so **retraining is not required to demonstrate the project**.

### Optional OpenClaw alert verifier

OpenClaw can provide a second opinion only after the local risk engine has produced
a persistent candidate warning. It receives up to three recent frames with the
reviewed zone outlined, plus counts, motion features, forecast and rule reasons.
Local alerts are stored before advisory review. A rejection cannot remove the warning. Every requested review, including a rejection, is retained
in the `alert_verifications` audit table. Every displayed warning also retains its
annotated event frame under `runtime/jobs/<job-id>/alerts/` and shows that frame in
the popup and alert history.

This feature is opt-in because frames leave the computer and are processed by
OpenRouter and the selected free-model provider. Install OpenClaw separately (its
current releases require Node.js 24.16+ or 26.1+; Node 26 is recommended), then
configure an OpenRouter key:

```powershell
iwr -useb https://openclaw.ai/install.ps1 | iex
python scripts/configure_openclaw.py
```

The helper prompts through OpenClaw and never reads or prints the API key itself.
It keeps the OpenClaw state, credential profile and inference workspace below the
Git-ignored `runtime/openclaw/` directory. CrowdShield uses OpenClaw's narrow
`infer model run` vision interface, which does not load agent tools, memory or
session context. The verifier rejects attachments outside CrowdShield's runtime
tree and invokes the CLI from the scoped workspace. The OpenClaw executable and
operating system still exist outside this directory; this is a model/tool boundary,
not an OS-level sandbox for the executable itself.

Restart CrowdShield after installation, then select **OpenClaw alert
verification** before starting an analysis. The default OpenClaw model reference
is `openrouter/free`, which selects OpenRouter's free-model router. The
following optional environment settings are read when CrowdShield starts:

| Variable | Default | Purpose |
|---|---|---|
| `CROWDSHIELD_OPENCLAW_MODEL` | `openrouter/free` | OpenClaw provider/model reference |
| `CROWDSHIELD_OPENCLAW_TIMEOUT_SECONDS` | `45` | Per-candidate review timeout (5-180 seconds) |
| `CROWDSHIELD_OPENCLAW_REJECT_CONFIDENCE` | `0.85` | Advisory rejection threshold (0.5-1.0) |
| `CROWDSHIELD_OPENCLAW_COMMAND` | discovered from `PATH` | Optional explicit OpenClaw executable path |

The free router may choose different underlying vision-capable models across
requests, so its decisions are not deterministic. This second opinion has not
been shown to improve accuracy; that requires labelled incident/non-incident
evaluation. It must not replace operator review.

Optional body landmarks:

```bat
py -3.12 scripts/bootstrap.py --pose
```

On Linux, OpenCV/MediaPipe may need the operating system's GL/EGL/GLES libraries
(`libgl1`, `libegl1`, `libgles2` on Ubuntu). If they are absent, optional pose output
reports `unavailable`; other modules keep running. Install system dependencies
through your normal package manager. Windows startup instructions are supplied,
but this build was tested on Linux/Python 3.12, not on a Windows computer.

## Five-minute demonstration

1. Click **Load sample video**, or upload authorized MP4/AVI/MOV/MKV/WebM footage.
2. Choose a full-frame zone or left/right zones. Capacity and ground area are
   optional. A demonstration capacity is not a certified venue limit.
3. Choose **Trained LSTM** to demonstrate the experimental forecasting model.
   Persistence is the default because it had lower held-out MAE in this run.
4. Click **Start analysis**. Show detections, independent density-model count,
   heatmap, count history, image-space motion and zone forecasts.
5. Open **Alerts** to acknowledge warnings; **Analyses** to export CSV; and
   **Evaluation** to show actual measured results and their limitations.

For an alert-workflow demonstration, the UMN sample's sustained multi-person
movement can trigger the exploratory motion rule without a capacity value. A
deliberately low reference capacity (for example 10) additionally demonstrates
the experimental occupancy rule. This is a test of software behavior, not evidence
that the footage is dangerous.

## What is implemented

| Proposed component | This implementation |
|---|---|
| Person detection | Official COCO-pretrained YOLOv8n, person class only; ByteTrack IDs |
| Lightweight density estimation | ImageNet MobileNetV2 frozen features plus a trained dilated-convolution head |
| Behavioral signals | Track-local speed, stalling, direction reversals and short-window rapid-dispersal heuristics; optional body-only MediaPipe landmarks |
| Temporal model | Trained 8-sample-input / 3-second-horizon count LSTM, with persistence and linear baselines |
| Fusion and warnings | Explicit occupancy/motion/forecast heuristic, four tiers, persistence and cooldown filters; optional OpenClaw/OpenRouter second opinion |
| Backend and storage | FastAPI REST/WebSocket API, bounded background workers, SQLite analyses and acknowledged alerts |
| Dashboard | Video upload, overlays, zones, trends, warnings, results, provenance and CSV export |

The worker supports recorded video and configured webcam/RTSP streams with independent per-camera tracking. Cross-camera identity aggregation, audio/device sensing, a trained pushing/falling classifier, venue
calibration, and automatic physical actions are not implemented. Pose landmarks
are shown when available; the risk score currently uses **bounding-box trajectory
kinematics**, not a validated pose-behavior classifier.

## Measured model results

| Experiment | Held-out MAE | Held-out RMSE | Meaning |
|---|---:|---:|---|
| [Phase 3 spatial heads](reports/phase3_runtime.json) | **12.85** | **22.48** | Whole-image count on ShanghaiTech Part B |
| [Phase 2 blend](reports/phase3.json) | 17.15 | 32.20 | Same 316 test images |
| [Phase 4 (app default)](reports/phase4_density_partial.json) | **11.15** | **19.19** | Same 316 test images |
| Original MobileNetV2 + density head | 19.59 | 33.52 | People per ShanghaiTech Part B image |
| Training-mean count baseline | 71.42 | 95.22 | Sanity check, **not a reference-paper reproduction** |
| Count LSTM | 4.43 | 4.99 | Forecast of YOLO-derived pseudo-counts on one UMN demonstration |
| Persistence forecast baseline | 3.67 | 5.38 | Same chronological holdout as the LSTM |

The original density model used 320 images and 80 validation images from the official
400-image training split; testing used the separate official 316-image test split.
Seed 42, 200 epochs; validation MAE selected the checkpoint before test evaluation.
Phase 3 selected training durations on the 320/80 split, then refitted on all
400 training images. Both Phase 3 variants were scored on the test set before
the spatial-only configuration was recommended. An independent camera dataset
is still needed to confirm generalization. These errors measure counting only.

The LSTM used chronological 60/20/20 partitions **before windowing**, excluding
scene-cut windows. The 134/42/42 windows are from one demonstration video and use
detector-generated pseudo-labels, not independent count or incident annotations.
**The LSTM did not beat persistence on MAE.** Neither model has been shown to beat
the papers described in the planning PDF. Counting error is not an "accuracy %".

Full metrics, exact density split filenames, and limitations are in
[reports/density_evaluation.json](reports/density_evaluation.json) and
[reports/forecast_evaluation.json](reports/forecast_evaluation.json).

## Data and reproducible training

| Dataset | Use | Downloaded in this development run |
|---|---|---|
| [ShanghaiTech Part B](https://github.com/desenzhou/ShanghaiTechDataset) | Density training/validation/test | Yes: official archive, only Part B extracted |
| [UMN academic demonstration](https://mha.cs.umn.edu/proj_events.shtml) | Functional video test and count pseudo-labels | Yes: university AVI, not claimed as a labelled incident benchmark |
| [CUHK Mall](https://personal.ie.cuhk.edu.hk/~ccloy/downloads_mall_dataset.html) | Research-only camera transfer and calibration | Yes, manual counts and images |
| [COCO](https://cocodataset.org/) | Provenance of official pretrained detector | Weights only; dataset not downloaded or fine-tuned |

Raw datasets and uploaded footage are excluded from Git. Download directly from
the authors and respect their terms; see [data/README.md](data/README.md).
UCF-QNRF, CrowdHuman, PETS2009 and Indian-context footage are **not** claimed as
training or evaluation sources for this version.

With the virtual environment activated:

```bash
python scripts/download_data.py
python -m training.train_detector
python -m training.extract_counts
python -m training.train_forecast --epochs 150
python -m training.evaluate_density
```

For detector fine-tuning, place images in `data/detector/images/` and matching
YOLO label files in `data/detector/labels/`; nested paths may be used when they
match. Run `python -m training.train_detector --prepare-only` to validate every
image/label pair and generate a deterministic 80/20 split plus
`data/detector.yaml`. Running `train_detector` also performs this preparation
automatically when the YAML is absent. Class `0` must mean person. See
[`data/detector/README.md`](data/detector/README.md) for the exact format.

The downloaded project datasets do not provide person bounding boxes:
ShanghaiTech has point annotations and UMN is an unlabelled demonstration. Pass
`--data`, `--weights`, or `--output` to override the defaults. `extract_counts`
prefers `models/detector.pt` after fine-tuning and otherwise uses the downloaded
`models/yolov8n.pt`.

The original density checkpoint was produced with the separate reproducibility
command `python -m training.train_density --epochs 200 --threads 4`.
`evaluate_density` performs evaluation only and preserves training history in
the existing report. Training commands overwrite the corresponding local
checkpoint and evaluation report, so preserve a copy first if needed. Do not
tune repeatedly against the held-out test set and then report it as untouched.
Dataset receipts and model checksums are recorded in `reports/`.

## Architecture and interfaces

```mermaid
flowchart TD
    V[Recorded video] --> W[OpenCV worker]
    W --> D[YOLOv8 and tracking]
    W --> C[Density CNN]
    D --> P[Optional body landmarks]
    D --> K[Zone counts and kinematics]
    K --> L[Count forecast]
    K --> R[Heuristic risk candidates]
    L --> R
    R --> O[Optional OpenClaw verification]
    O --> A
    R --> A
    C --> A[FastAPI and SQLite]
    P --> A
    A --> U[React dashboard]
```

Source directories: `ml/` model adapters and risk logic; `training/` reproducible
training; `backend/app/` API, worker and persistence; `frontend/` dashboard;
`scripts/` setup/download/run tools; `tests/` automated checks; `docs/` methodology.

Main endpoints: `POST /api/videos`, `POST /api/demo`, `GET /api/jobs`,
`POST /api/jobs/{id}/start`, `POST /api/jobs/{id}/stop`,
`GET /api/jobs/{id}/history`, `GET /api/jobs/{id}/frame`,
`GET /api/jobs/{id}/export`, `GET /api/alerts`,
`GET /api/alerts/{id}/frame`, `POST /api/alerts/{id}/acknowledge`,
`GET /api/alert-verifications`,
`GET /api/evaluation`,
and `WS /ws/jobs/{id}`. See `/docs` for request schemas and normalized polygons.

## Testing and development

```bash
python -m pytest -q
# Linux/macOS: opt in to the real-model/video integration test
CROWDSHIELD_INTEGRATION=1 python -m pytest -q
cd frontend
npm ci
npm run build
npx playwright install chromium
npm run verify
```

In PowerShell use `$env:CROWDSHIELD_INTEGRATION="1"` before the integration test.
Browser verification starts its own isolated-runtime server on port 8000; stop
the normal app first. It checks sample loading, model inference, heatmap, stop,
alert acknowledgement, evaluation, datasets, CSV and the mobile layout. Temporary
test runtimes may retain sample frames; the script prints their location.

For frontend development, run the backend on port 8000 and `npm run dev` in
`frontend/`; Vite proxies API and WebSocket requests to the backend. After editing,
run `npm run build` before using the single-server dashboard.

## Safety, privacy and next research work

This is academic decision-support software, **not a certified crowd-safety
system**. It must not control gates, evacuation, security or emergency responses.
An operator must review footage and follow the venue's approved procedures.

Detector and density counts describe the same scene and are **never added**.
Ground density is only shown as observed zone count / explicitly supplied area;
no camera calibration is inferred. Risk is not a probability. Missing capacity
leaves occupancy `Uncalibrated`, but sustained multi-person image-space movement
can produce a Moderate warning. The `Safe` tier is only a heuristic label.

No identity embeddings or face-emotion inference are implemented. Original video
and rendered frames can still contain identifiable faces; they are **not blurred
or anonymized**. Uploads, frames, trajectories, counts and alerts stay in the local
`runtime/` folder unless the operator explicitly enables OpenClaw verification.
When enabled, up to three candidate frames are sent through OpenClaw to OpenRouter
and its selected upstream provider; read their current privacy and retention terms
before use. Displayed alert snapshots and the project-local OpenClaw credential
profile remain under `runtime/`; protect that directory. Use the history delete control or offline retention command in the integration guide. Backups have separate retention. Only process
authorized footage. Never commit `runtime/` or publish raw data accidentally.

Before claiming improved accuracy: reproduce an appropriate paper baseline on the
same split/preprocessing; obtain independent, labelled crowd recordings; evaluate
false alarms, warning lead time, occlusion and cross-scene generalization; and run
density-only versus kinematics/forecast ablations. See
[docs/EVALUATION_AND_SCOPE.md](docs/EVALUATION_AND_SCOPE.md) and
[docs/THIRD_PARTY.md](docs/THIRD_PARTY.md).
