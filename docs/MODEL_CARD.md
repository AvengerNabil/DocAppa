# Model Card — `scin_5class_v1`

> **Disclaimer:** Educational research prototype only — **NOT** a clinically validated diagnostic system. Consult a qualified dermatologist for medical evaluation.

---

## 1. Model Overview

- **Model Version:** `scin_5class_v1`
- **Winning Run:** `ResNet50__focal_g2` (paired with a separate MobileNetV3-based `skin_gate`)
- **Task:** 5-class dermatological image classification with out-of-distribution (OOD) / non-skin abstention
- **Supported Classes (`labels.json`):**
  1. `Acne`
  2. `Eczema`
  3. `Psoriasis`
  4. `Seborrheic Dermatitis` *(data-limited class)*
  5. `Tinea` *(data-limited class)*
- **Inference Runtime:** Local TFLite (`skin_gate.tflite` + `skin_classifier.tflite`) via `ai-edge-litert`
- **Input Resolution:** `224 × 224 × 3` RGB (`float32` in `[0.0, 255.0]`; backbone preprocessing is embedded inside the exported models)

---

## 2. Calibration & Rejection Mechanism (`model_config.json`)

Raw classifier probabilities are calibrated via post-softmax temperature scaling:

$$\text{softmax}\left(\frac{\log(\text{clip}(p, 10^{-12}, 1.0))}{T}\right), \quad T = 1.4873433687593491$$

A prediction is **REJECTED** (abstained) if **any** of the following thresholds fail:

| Check | Threshold | Rejection Meaning |
| :--- | :--- | :--- |
| Skin Gate Probability | `< 0.40` | Non-skin or unsupported image |
| Top-1 Calibrated Confidence | `< 0.4168` | Low model confidence |
| Top-1 vs Top-2 Margin | `< 0.10` | Ambiguous top classes |
| Predictive Entropy | `> 1.2229` | High overall uncertainty |

Threshold selection methodology (from `model_config.json`): validation-only grid search on `scin_val + ood_val` (`far_ood` & `near_ood`) minimizing `0.6 * far_ood_far + 0.4 * near_ood_far` subject to `id_val_coverage >= 0.75`.

---

## 3. Evaluation Results (`models/skin_v1/phase3_evaluation_report.json`)

### Independent In-Distribution Test Set (`scin_test`, `n = 183`)
- **Accuracy (unabstained):** `0.7268` (`72.68%`)
- **Macro F1:** `0.4670`
- **Balanced Accuracy:** `0.4590`
- **Weighted F1:** `0.7155`
- **Calibrated ECE:** `0.0889`
- **Coverage with Abstention:** `0.8197` (`81.97%`)
- **Accepted Accuracy (on non-rejected samples):** `0.7933` (`79.33%`)

Per-class test breakdown:

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| Acne | 0.5385 | 0.5000 | 0.5185 | 14 |
| Eczema | 0.8346 | 0.8952 | 0.8638 | 124 |
| Psoriasis | 0.5000 | 0.4500 | 0.4737 | 20 |
| Seborrheic Dermatitis | 0.1429 | 0.2000 | 0.1667 | 5 |
| Tinea | 0.4167 | 0.2500 | 0.3125 | 20 |

### Out-of-Distribution (OOD) & TFLite Parity
- **Far-OOD Test (`n = 311`):** `90.03%` rejection rate (`9.97%` false acceptance rate)
- **Near-OOD Test (`n = 158`):** `26.58%` rejection rate (`73.42%` false acceptance rate)
- **Low-Quality Stress Test (`n = 60`, synthetic blur/dark/crop from `scin_val`):** `31.67%` rejection rate (`68.33%` false acceptance rate; not an independent test set)
- **TFLite vs Keras Max Abs Diff (tolerance `0.001`):**
  - `skin_classifier`: `8.94e-07`
  - `skin_gate`: `5.36e-07`

---

## 4. Known Limitations

1. **Severe Class Imbalance:** `Eczema` accounts for 124 of 183 test images, while `Seborrheic Dermatitis` (5 test images) and `Tinea` (20 test images) have low recall/F1 and are explicitly flagged as data-limited classes.
2. **Near-OOD Rejection:** While far-OOD non-skin images are rejected at 90.03%, near-OOD dermatological images outside the 5 target classes have a 73.42% false acceptance rate.
3. **Research Scope:** Not clinically validated; cannot replace dermoscopy, biopsy, or physician examination.
