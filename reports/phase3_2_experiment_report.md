# Phase 3.2 — Quality Gate, Near-OOD Scoring & Loss Experiment Report

**Project:** AI Doctor Assistant (`D:\project\PRO`)  
**Notebook:** [`notebooks/phase3_2_quality_ood_experiments.ipynb`](file:///d:/project/PRO/notebooks/phase3_2_quality_ood_experiments.ipynb)  
**Output Directory (Google Drive):** `MyDrive/AI_Doctor_Assistant/models/skin_v1_phase3_2/`

> [!IMPORTANT]
> **Execution Status:** Notebook created, compile-checked, and smoke-tested locally; **Google Colab GPU execution has not yet been run**, so live validation metrics are marked **Pending Colab Execution** below (no results are fabricated).  
> **Frozen Test Confirmation:** Verified statically that `scin_test.csv` (`183`) and `ood_test.csv` (`469`) are **never** loaded or accessed in any cell of `phase3_2_quality_ood_experiments.ipynb`. Existing `models/skin_v1/` artifacts are read-only, and no production files (`brain_of_the_doctor.py`, Gradio UI, Groq, voice modules) were modified.

---

## 1. Reproducibility & Frozen Dataset Configuration

- **Random Seed:** `42` (`random`, `numpy`, `tensorflow`)
- **Input Size / Batch Size:** `224 × 224` EXIF-transposed RGB, `BATCH_SIZE = 32`
- **Splits Used (Validation-Only Experiment):**
  - `scin_train.csv`: `848` images (training & prototype/covariance fitting only)
  - `scin_val.csv`: `187` images (validation evaluation & threshold tuning)
  - `ood_train.csv`: `519` images (not re-trained in Exp A–C; `v1_gate` reused read-only)
  - `ood_val.csv`: `279` images (`far_ood` + `near_ood` validation only)
  - `ood_low_quality_eval.csv`: `60` images (**val-derived** blurry/dark/incomplete stress test; **not** independent test data)
- **Frozen & Untouched:** `scin_test.csv` (`183`), `ood_test.csv` (`469`).

---

## 2. Experiment Configurations & Methods

### Experiment A — Deterministic Image Quality Gate
- **Features:** Pure-NumPy 3×3 discrete Laplacian variance (`lap_var`), mean luminance (`mean_luma`), `p95_luma`, `dark_frac` (`< 20`), `bright_frac` (`> 245`).
- **Sweep Grid:** `min_lap_var` ∈ `{10, 20, 35, 50, 75, 100}`, `min_luma` ∈ `{25, 35, 45, 55}`, `max_luma` ∈ `{225, 240}`.
- **Selection Rule:** Maximize `low_quality_reject` subject to `clean_id_accept >= 0.95` on `scin_val`.
- **Outputs:** `expA_quality_tradeoff.csv`.
- **Limitations:** `low_quality_eval` is derived from `scin_val` (not independent); fixed blur/luminance thresholds can vary across camera sensors and skin tones (especially darker Fitzpatrick skin tones under dim lighting).

### Experiment B — Near-OOD Scoring (Independent Comparison on `skin_v1`)
- Fits strictly on `scin_train` (`848`), evaluates on `scin_val` (`187`), `ood_val` `far_ood`, and `ood_val` `near_ood` at coverage targets `{0.75, 0.80, 0.85, 0.90}`:
  1. **Energy Score:** $T \log \sum_c \exp(z_c / T)$ using `skin_v1` temperature `T_V1`.
  2. **Cosine Prototype Similarity:** Max cosine similarity between L2-normalized `gap` embedding and `scin_train` class centroids.
  3. **Mahalanobis Distance:** Negative min squared Mahalanobis distance to `scin_train` class centroids using regularized shared covariance ($\Sigma + 10^{-2} I$).
- **Outputs:** `expB_near_ood_comparison.csv` (AUROC Near-OOD, AUROC Far-OOD, ID coverage, ID accepted accuracy, Far/Near-OOD rejection).

### Experiment C — Classification Loss Comparison (`scin_train` / `scin_val`)
- Compares 5 configurations (identical two-stage training, train-only augmentation, `BatchNormalization` frozen in Stage 2):
  1. `ResNet50__focal_g2_v1_baseline` (evaluated read-only from `skin_v1`)
  2. `ResNet50__logit_adj_ce` ($\tau = 1.0$ using `scin_train` class priors)
  3. `ResNet50__weighted_ce_ls` (`sqrt` train class weights + label smoothing $\epsilon = 0.05$)
  4. `EfficientNetB0__logit_adj_ce`
  5. `EfficientNetB0__weighted_ce_ls`
- **Outputs:** `expC_loss_comparison.csv`, `expC_details.json` (per-class P/R/F1, confusion matrix, ECE, training time, model size MB), checkpoints in `skin_v1_phase3_2/checkpoints/`.

### Experiment D — Stage-by-Stage Combined Pipeline Ablation
- Evaluates `Quality Gate → Skin Gate → Best Classifier → Confidence Abstention` separately on `scin_val`, `far_ood_val`, `near_ood_val`, and `low_quality_eval`, saving `expD_pipeline_ablation.json`.

---

## 3. Local Pre-Execution Verification & Pending Colab Results

- **Notebook syntax & compile check:** All 11 cells (`compile()` on all code cells) **PASSED**.
- **Frozen-test isolation check:** Verified `read_csv` is never called on `scin_test.csv` or `ood_test.csv` (**PASSED**).
- **Synthetic NumPy smoke tests:** `quality_metrics`, `l2_norm`, Cosine Prototype, and Mahalanobis helpers **PASSED** locally.
- **Live Colab GPU Validation Results (Exp A–D):** **Pending Colab Execution** — run [`notebooks/phase3_2_quality_ood_experiments.ipynb`](file:///d:/project/PRO/notebooks/phase3_2_quality_ood_experiments.ipynb) on Colab GPU and share `expA_quality_tradeoff.csv`, `expB_near_ood_comparison.csv`, `expC_loss_comparison.csv`, and `expD_pipeline_ablation.json` to populate final numbers.
