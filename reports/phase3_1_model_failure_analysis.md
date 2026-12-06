# Phase 3.1 — Model Failure Analysis & Improvement Plan

**Project:** AI Doctor Assistant (`D:\project\PRO`)  
**Model Artifact Location:** `MyDrive/AI_Doctor_Assistant/models/skin_v1/`  
**Winning Run:** `ResNet50__focal_g2`

> [!IMPORTANT]
> **Research Prototype Disclaimer:** This is an educational research and experimental decision-support prototype—**NOT** a clinically validated diagnostic system.  
> **Scope & Governance Confirmation:** Analysis and planning **ONLY**. No model training, no test-set tuning, no dataset downloading, no package installation, and no changes to `brain_of_the_doctor.py`, Gradio UI, Groq integration, voice modules, or frozen SCIN/OOD splits occurred.

---

## 1. Executive Summary & Missing Evidence

- **Core Finding:** `ResNet50__focal_g2` achieves strong `Eczema` performance (Test F1 `0.8638`) and solid Far-OOD rejection (`90.03%`), **but** suffers from severe minority-class weakness (`Seborrheic Dermatitis` F1 `0.1667`, `Tinea` F1 `0.3125`), poor **Near-OOD rejection** (`26.58%`, i.e. `73.42%` false acceptance of unsupported skin conditions), and low **low-quality rejection** (`31.67%`).
- **Why Test Accuracy (`79.33%`) Looks Higher Than Macro-F1 (`0.4670`):** `Eczema` makes up ~68% of SCIN (`828 / 1,218` images). High accuracy on `Eczema` inflates overall accepted accuracy while masking poor recall/precision on minority classes.
- **Missing Evidence (Not Accessible Locally):** Because Google Drive is not mounted on this Windows machine, `phase3_evaluation_report.json` (containing the 5×5 `confusion_matrix` and per-class precision/recall), `model_config.json` (exact `BEST_T` and selected thresholds `GATE_THRESH`, `TAU_CONF`, `TAU_MARGIN`, `TAU_ENTROPY`), `benchmark_val_results.csv`, `training_histories.json`, and `gradcam_val_samples.png` could not be read directly. All conclusions below are grounded strictly in [`notebooks/phase3_train_and_benchmark.ipynb`](file:///d:/project/PRO/notebooks/phase3_train_and_benchmark.ipynb), the Phase 2F/2H pipeline code, and the metrics you reported; uninspected breakdown values are not invented.

---

## 2. Benchmark Comparison & Why `ResNet50__focal_g2` Won

| Run | Val Macro-F1 | Val Balanced Accuracy |
|---|---:|---:|
| **ResNet50 + `focal_g2`** | **0.4189** | 0.4187 |
| EfficientNetB0 + `focal_g2` | 0.4085 | **0.4219** |
| EfficientNetB0 + `sqrt` class weights | 0.3727 | 0.3918 |
| MobileNetV3Large + `focal_g2` | 0.3566 | 0.3648 |
| EfficientNetB0 + unweighted CE | 0.2948 | 0.3189 |

- **Why `ResNet50` was selected over `EfficientNetB0`:** In Stage B (`select_best_run()`, [`notebooks/phase3_train_and_benchmark.ipynb`](file:///d:/project/PRO/notebooks/phase3_train_and_benchmark.ipynb)), winner selection sorts strictly by `(-val_macro_f1_raw, -val_bal_acc_raw, run)`. `ResNet50__focal_g2` beat `EfficientNetB0__focal_g2` by `+0.0104` on **Validation Macro-F1** (`0.4189` vs. `0.4085`), even though `EfficientNetB0` had `+0.0032` higher Balanced Accuracy (`0.4219` vs. `0.4187`). Because Macro-F1 averages per-class F1 (harmonic mean of precision and recall), `ResNet50` achieved slightly fewer false positives/better precision-recall balance across classes on `scin_val`, while `EfficientNetB0` had slightly higher average recall.
- **Imbalance weighting impact:** Both `focal_g2` (`0.4085`) and `ce_sqrt_cw` (`0.3727`) substantially outperformed unweighted CE (`0.2948`) on `EfficientNetB0`, confirming class-imbalance mitigation is essential.
- **Note on `MobileNetV3Large` & `ResNet50`:** Only `EfficientNetB0` was tested across all 3 loss schemes; `ResNet50` was only trained with `focal_g2`, so `ResNet50 + ce_sqrt_cw` has not yet been tested.

---

## 3. Class-Wise Failure Analysis (Frozen Test F1)

| Class | Approx. Train / Test Scale | Test F1 | Assessment |
|---|---:|---:|---|
| `Eczema` | ~580 train / 124 test | **0.8638** | Strong; dominates dataset (~68%) |
| `Acne` | ~62 train / 13 test | **0.5185** | Moderate; limited sample size |
| `Psoriasis` | ~93 train / 21 test | **0.4737** | Moderate; visual overlap with scaly `Eczema` / `Seborrheic Dermatitis` |
| `Tinea` *(data-limited)* | ~94 train / 20 test | **0.3125** | Weak; broad general `Tinea` label spans diverse body sites and overlaps with annular `Eczema` / `Psoriasis` |
| `Seborrheic Dermatitis` *(data-limited)* | ~21 train (~10 cases) / 5 test (2 cases) | **0.1667** | Severely underpowered; 1 misclassified test image shifts recall/F1 by ~0.20, and 21 train images is too small for a 25.6M-param `ResNet50` |

*Missing evidence:* Exact per-class Precision, Recall, and the 5×5 `confusion_matrix` in `phase3_evaluation_report.json` on Drive are needed to quantify exact error pairs (e.g., how often `Tinea` and `Seborrheic Dermatitis` are predicted as `Eczema`).

---

## 4. OOD & Low-Quality Rejection Failure Analysis

| Evaluation Set | Rejection Rate | False Acceptance Rate | Notes |
|---|---:|---:|---|
| **Far-OOD Test** (`469` total test OOD, Far+Near combined) | **90.03%** | **9.97%** | Strong rejection of non-skin objects/documents |
| **Near-OOD Test** (unsupported SCIN conditions) | **26.58%** | **73.42%** | **Critical safety gap** |
| **Low-Quality Stress Test** (`60` val-derived) | **31.67%** | **68.33%** | **Critical robustness gap** |

### Root Causes of Near-OOD Failure (`73.42%` False Acceptance)
1. **Layer 1 (`skin_gate`) is working as designed—it cannot reject Near-OOD:** `skin_gate` is trained on `SCIN skin` vs. `Far-OOD` (Imagenette + FUNSD). Near-OOD images (`Allergic Contact Dermatitis`, `Folliculitis`, `Urticaria`, `Insect Bite`, `Herpes Simplex`) *are* real smartphone skin photographs, so `skin_gate` passes them through.
2. **Closed-set 5-class softmax overconfidence:** `ResNet50` has only 5 output classes and no representation of "other skin condition." Visually similar unsupported conditions—especially `Allergic Contact Dermatitis` (looks like `Eczema`) and `Folliculitis` (looks like `Acne`)—receive high softmax confidence and low entropy.
3. **Why Stage C thresholds did not catch Near-OOD:** `select_ood_thresholds()` minimizes `0.6 * far_ood_far + 0.4 * near_ood_far` subject to `id_val_coverage >= 0.75`. Because `skin_gate` already blocks ~90% of Far-OOD and minority ID classes on `scin_val` have lower confidence, the `id_cov >= 0.75` constraint forces `TAU_CONF`, `TAU_MARGIN`, and `TAU_ENTROPY` to remain permissive enough that most Near-OOD skin rashes pass. *(Exact selected threshold values in `model_config.json` were not accessible locally.)*

### Root Cause of Low-Quality Failure (`31.67%` Rejection)
- Neither `skin_gate` nor `ResNet50` was trained to reject blur, darkness, or incomplete framing, and [`notebooks/phase3_train_and_benchmark.ipynb`](file:///d:/project/PRO/notebooks/phase3_train_and_benchmark.ipynb) currently has **no deterministic pre-model image quality gate** (blur variance, luminance, contrast).

---

## 5. Threshold & Calibration Review

- **Calibrated Test ECE:** `0.08895` (~8.9% expected calibration error)—moderate miscalibration, likely driven by small `scin_val` size (`187` images) and minority-class confidence variance.
- **Limitations of `select_ood_thresholds()`:**
  1. Uses a single global `TAU_CONF` across all classes, which disproportionately rejects minority classes (`Seborrheic Dermatitis`, `Tinea`) when raised to block Near-OOD.
  2. Uses only post-softmax probability heuristics (confidence, margin, entropy) without **feature-space distance / Energy / Mahalanobis OOD scoring** on penultimate `gap` embeddings, which better separates unfamiliar skin conditions from in-distribution clusters.

---

## 6. Dataset Limitations

1. **Severe class imbalance (`26.71×`):** `Eczema` (828) vs. `Seborrheic Dermatitis` (31).
2. **Small absolute sample sizes:** `Seborrheic Dermatitis` (`14` cases / `21` train / `5` test) and `Acne` (`45` cases / `62` train) limit deep-network generalization and make test metrics high-variance.
3. **Label & domain characteristics (SCIN):** Crowdsourced US smartphone photos (`CLOSE_UP`, `AT_AN_ANGLE`, `AT_DISTANCE`) with variable focus/lighting; `Tinea` is a broad parent label (not `Tinea Corporis` alone), and `Eczema` aggregates multiple eczematous presentations labeled by up to 3 dermatologists.
4. **External data consideration (planning only, no downloads):** Training-only tricks alone cannot give `Seborrheic Dermatitis` (21 train images) reliable visual coverage. Once the official **Fitzpatrick17k** archive (requested in Phase 2D/2E, `113` `seborrheic dermatitis`, `299` `acne vulgaris`, `534` `psoriasis`, `176` `eczema` in F17k-C) is received, careful multi-source supplementation with domain-separated validation will be the highest-leverage data improvement.

---

## 7. Recommended Next Experiment (Phase 3.2 — Training & Validation Only)

Test **without touching `scin_test` or `ood_test`**:

1. **Deterministic Pre-Model Quality Gate (Low-Quality Fix):**
   - Add Laplacian variance (blur), mean/percentile luminance (dark/overexposed), and dynamic-range checks tuned strictly on `scin_val` vs. `ood_low_quality_eval` (`60` images).
2. **Feature-Space OOD Scoring (Near-OOD Fix):**
   - Extract penultimate `gap` embeddings from `scin_train` (`848` images) and fit a **class-conditional Mahalanobis / Cosine distance + Energy score** ($-T \log \sum_c \exp(z_c / T)$), combining it with `skin_gate` and softmax margin on `scin_val` + `ood_val` (`near_ood`).
3. **Architecture & Imbalance Refinement (on `scin_train` / `scin_val` only):**
   - Compare `ResNet50` vs. `EfficientNetB0` with **Logit-Adjusted Cross-Entropy** (or `ce_sqrt_cw` + label smoothing `0.05`) and **256×256** resolution, selecting solely on `scin_val` Macro-F1.
   - *(Optional)* Test per-class or normalized confidence thresholding on `scin_val` so raising Near-OOD rejection does not selectively drop `Seborrheic Dermatitis` / `Tinea`.

### Validation-Only Acceptance Criteria (Before Touching Frozen Test Sets)
- **Val Macro-F1:** `>= 0.46` (improvement over `0.4189` baseline) with `val_bal_acc >= 0.45`.
- **Low-Quality Val-Derived Rejection:** `>= 85%` (up from `31.67%`) while retaining `>= 95%` of clean `scin_val` images.
- **Near-OOD Val Rejection:** `>= 50%` (meaningful improvement over `26.58%` test baseline) at `>= 75%` ID `scin_val` coverage.
- **Far-OOD Val Rejection:** `>= 90%`.
- **TFLite Parity:** `<= 1e-3` for both `skin_classifier` and `skin_gate`.

---

## 8. Data Governance & Licensing Precautions

- `scin_train.csv`, `scin_val.csv`, `scin_test.csv`, and `ood_*.csv` remain **frozen and unmodified**; `scin_test` and `ood_test` are **not accessed** during Phase 3.2 experiments.
- Preserve **SCIN Data Use License** (attribution to Ward et al., *JAMA Network Open*, 2024; **no contributor re-identification**), **Imagenette-320** (Apache 2.0 / non-commercial ImageNet terms), and **FUNSD** (non-commercial research).
- Retain the educational research prototype disclaimer on all reports and configs; never claim clinical diagnostic reliability.

---

## 9. Files Inspected & Created

- **Inspected (read-only):** [`notebooks/phase3_train_and_benchmark.ipynb`](file:///d:/project/PRO/notebooks/phase3_train_and_benchmark.ipynb), [`ml/scin_phase2f_prepare.py`](file:///d:/project/PRO/ml/scin_phase2f_prepare.py), [`ml/ood_phase2h_prepare.py`](file:///d:/project/PRO/ml/ood_phase2h_prepare.py). *(Checked `D:\project\PRO` for local copies of `phase3_evaluation_report.json`, `model_config.json`, `benchmark_val_results.csv`, `labels.json` — none present locally; Drive not mounted.)*
- **Created:** [`reports/phase3_1_model_failure_analysis.md`](file:///d:/project/PRO/reports/phase3_1_model_failure_analysis.md).

**Stopped and waiting for your approval before implementing Phase 3.2.**
