# CrowdShield AI — Phase 5 Experiment Report

**Branch:** `phase5-dense-error-reduction` (branched from Phase 4 HEAD `17d6e02`)  
**Protocol:** Exact 4-step sequence from `CrowdShield_Accuracy_Improvement_Report.pdf`  
**Seeds:** 42, 43, 44  
**Decision:** **Retain Phase 4 (`models/phase4/mbv2_fpn_448ch.pt`)** — no Phase 5 candidate passed all validation gates over the baseline. **The 316 official test images were never accessed during Steps 01–04.**

---

## 1. Phase 5 Targets vs Current Baseline (Phase 4)

| Metric | Phase 4 Test (n=316) | Target ≤ | Gap | Status |
|---|---:|---:|---:|---|
| Overall MAE | 11.154 | 9.50 | 1.654 | Retained Phase 4 (no candidate passed val gates) |
| Overall RMSE | 19.191 | 15.00 (16.50 milestone) | 4.191 | Retained Phase 4 |
| 200+ MAE | 27.420 | 25.00 | 2.420 | Retained Phase 4 |

---

## 2. Step 01 — Baseline Validation Audit (80 val images, flip-averaged)

Sources: [`reports/phase5_step01_baseline_audit.json`](../reports/phase5_step01_baseline_audit.json), [`reports/phase5_val_misses.csv`](../reports/phase5_val_misses.csv).

- **Split:** 320 train (`0–50`: 78, `50–100`: 90, `100–150`: 61, `150–200`: 37, `200+`: 54) / 80 validation (`0–50`: 17, `50–100`: 15, `100–150`: 18, `150–200`: 15, `200+`: 15).
- **Cached vs live runtime parity (`heads_320`, `tta_flip=True`):** `max_abs_diff = 0.00287`, `mean_abs_diff = 0.00071`.
- **Live runtime speed (CPU, 80 val images, flip-averaged):** `869.0 ms` mean, `905.2 ms` median, `1047.9 ms` P95 (`torch 2.8.0+cpu`, RTX 3050 inactive).
- **Per-seed validation:**
  - Seed 42 (`ep=70`): MAE `11.601`, RMSE `15.992`, 200+ MAE `19.722`
  - Seed 43 (`ep=110`): MAE `12.208`, RMSE `16.774`, 200+ MAE `19.562`
  - Seed 44 (`ep=125`): MAE `10.684`, RMSE `14.701`, 200+ MAE `17.851`
  - **Mean across seeds:** MAE **`11.497`**, RMSE **`15.822`**, 200+ MAE **`19.045`**
  - **3-seed ensemble:** MAE **`11.026`**, RMSE **`15.192`**, 200+ MAE **`18.665`**

### Error Direction & Squared-Error Share (Validation Ensemble)

| Group | Images | MAE | RMSE | Mean Signed Error (bias) | Undercount / Overcount | Squared Error Share |
|---|---:|---:|---:|---:|---:|---:|
| 0–50 | 17 | 4.470 | 5.429 | +0.57 | 10 / 7 | 2.7% |
| 50–100 | 15 | 9.258 | 12.230 | +4.15 | 5 / 10 | 12.2% |
| 100–150 | 18 | 9.728 | 13.603 | −2.37 | 9 / 9 | 18.0% |
| 150–200 | 15 | 14.143 | 17.941 | **−3.08** | **11 / 4** | 26.1% |
| **200+** | **15** | **18.665** | **22.451** | **−8.30** | **11 / 4** | **40.9%** |

- **Top 20 misses** account for **83.1%** of total validation squared error (11 undercounts, 9 overcounts; groups: `0–50`: 0, `50–100`: 4, `100–150`: 5, `150–200`: 5, `200+`: 6).
- **Largest 3 misses:** `IMG_186.jpg` (208 → 247.3, +39.3), `IMG_280.jpg` (359 → 320.7, −38.3), `IMG_154.jpg` (415 → 378.0, −37.0).
- Clear regression-to-the-mean pattern: overcounting in `50–100` (`+4.15`) and systematic undercounting in `150–200` (`−3.08`, 11/15) and `200+` (`−8.30`, 11/15).

---

## 3. Steps 02 & 03 — Controlled Validation Ablations (Zero Test Access)

Source: [`reports/phase5_validation_ablations.json`](../reports/phase5_validation_ablations.json).

| Candidate | `region_w` | `dense_weight` | Selected Epochs | Mean-Seed Val RMSE (rank) | Mean-Seed Val MAE | Mean-Seed Val 200+ MAE | ENS Val MAE / RMSE / 200+ | 200+ Bias | Gate Decision |
|---|---:|---:|---|---:|---:|---:|---|---:|---|
| **Baseline (`mbv2_fpn_448ch`)** | 0.00 | 1.0× | `[70, 110, 125]` | **15.822** | **11.497** | **19.045** | **11.026 / 15.192 / 18.665** | −8.30 | Baseline |
| `p5_region_0p01` | 0.01 | 1.0× | `[70, 20, 105]` | 17.868 (+2.05) | 12.838 | 20.662 | 12.125 / 16.696 / 19.842 | −4.61 | **Reject** |
| `p5_region_0p05` | 0.05 | 1.0× | `[70, 45, 25]` | 18.666 (+2.84) | 13.361 | 22.826 | 12.533 / 17.710 / 21.350 | −6.08 | **Reject** |
| `p5_dense_1p5x` | 0.00 | 1.5× | `[45, 60, 135]` | 17.043 (+1.22) | 12.316 | 22.049 | 11.491 / 15.705 / 20.050 | **−3.62** | **Reject** |

### Per-Group Validation Ensemble Breakdown

| Group | Baseline MAE/RMSE (bias) | `region_0.01` | `region_0.05` | `dense_1.5x` |
|---|---|---|---|---|
| 0–50 | 4.470 / 5.429 (+0.57) | 4.673 / 5.593 (−0.18) | 4.948 / 6.307 (+1.42) | 4.897 / 6.103 (+0.81) |
| 50–100 | 9.258 / 12.230 (+4.15) | 9.941 / 13.299 (+3.77) | 10.095 / 14.568 (+5.67) | 9.256 / 12.551 (+4.04) |
| 100–150 | 9.728 / 13.603 (−2.37) | 10.856 / 15.017 (−2.74) | 11.880 / 15.148 (−2.16) | 10.647 / 14.196 (−1.81) |
| 150–200 | 14.143 / 17.941 (−3.08) | 16.558 / 21.975 (−1.70) | 15.533 / 19.950 (−1.54) | **13.651 / 17.527 (−1.76)** |
| 200+ | 18.665 / 22.451 (−8.30) | 19.842 / 22.822 (−4.61) | 21.350 / 27.243 (−6.08) | 20.050 / 23.806 (−3.62) |

### Conditional Combination & Step 04 Decision
- Source: [`reports/phase5_step04_test_result.json`](../reports/phase5_step04_test_result.json).
- Neither regional loss nor `1.5×` dense sampling passed independently, so the combination run was **skipped** per protocol.
- **Decision:** Retain Phase 4 (`models/phase4/mbv2_fpn_448ch.pt`). No refit or test-set re-evaluation was executed.

---

## 4. Key Diagnostic Insights & Next Steps

1. **Both interventions sharply reduced `200+` undercount bias** (`−8.30` → **`−3.62`** with `1.5×` dense sampling, and `−4.61` with `region_w=0.01`), and `1.5×` dense sampling improved `150–200` (`14.143/17.941` → `13.651/17.527`).
2. **Why all three failed the gate — premature early stopping (`patience=25`):**
   - `p5_region_0p01` seed 43 stopped at **epoch 20** (`val_RMSE=20.716`), while seed 44 ran to epoch 105 (`val_RMSE=16.088`, `200+ MAE=17.201`).
   - `p5_region_0p05` seed 44 stopped at **epoch 25** (`val_RMSE=20.470`), while seed 42 ran to epoch 70 (`val_RMSE=15.777`, `200+ MAE=17.929`).
   - `p5_dense_1p5x` seed 42 stopped at **epoch 45** (`val_RMSE=18.713`), while seed 44 ran to epoch 135 (`val_RMSE=15.753`, `200+ MAE=18.932`).
   - By contrast, the baseline trained to `[70, 110, 125]` epochs.
3. **Recommended next experiments (when ready):**
   - Re-run `p5_dense_1p5x` and `p5_region_0p01` with a **minimum warmup / longer patience** (e.g., `patience=50` or fixed 120-epoch cosine schedule) so early-plateau seeds do not terminate at epochs 20–45.
   - To reach the **strict** goals (`MAE ≤ 9.50`, `RMSE ≤ 15.00`, `200+ ≤ 25.00`), the PDF notes testing a **larger pretrained backbone or end-to-end backbone fine-tuning** (e.g., finishing `convnext_tiny` cache or GPU fine-tuning `training/finetune_phase3.py` once the RTX 3050 CUDA runtime is active).
   - Counting metrics still do not establish incident detection accuracy; evaluate alert precision, recall, false alarms/hr, and warning lead time separately on labelled videos via [`training/evaluate_risk.py`](../training/evaluate_risk.py).

## 5. Reproducible Commands

```powershell
# Step 01: Baseline validation audit (cached vs live runtime, 80 val images)
.\.venv\Scripts\python.exe -m training.phase5_experiments --step 1 --threads 4

# Steps 02-04: Controlled ablations, validation gating, conditional combo & decision
.\.venv\Scripts\python.exe -m training.phase5_experiments --step 234 --threads 4 --epochs 140 --patience 25
```
