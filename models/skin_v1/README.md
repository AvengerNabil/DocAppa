# Skin Disease Model Artifacts (`models/skin_v1/`)

This directory holds the configuration, class labels, evaluation summary, and trained model binaries for the local **Skin Disease Detection** workflow (`scin_5class_v1`).

> **Important:** Large binary model files (`.tflite` and `.keras`) are intentionally excluded from Git tracking via `.gitignore`. They must be downloaded from Google Drive and placed in this directory before running skin classification.

---

## 1. Files in This Directory

| File | Required for Inference? | Size (approx.) | Tracked in Git? | Description |
| :--- | :---: | :---: | :---: | :--- |
| `skin_gate.tflite` | **Yes** | ~3.58 MB | No | MobileNetV3-based skin vs. non-skin gate (TFLite) |
| `skin_classifier.tflite` | **Yes** | ~89.67 MB | No | ResNet50 5-class skin condition classifier (TFLite) |
| `labels.json` | **Yes** | 180 B | Yes | Ordered class names and data-limited class list |
| `model_config.json` | **Yes** | 909 B | Yes | Input size (`224`), temperature (`1.4873`), and rejection thresholds |
| `phase3_evaluation_report.json` | Optional (Audit) | 3.1 KB | Yes | Held-out SCIN test metrics, OOD rates, and TFLite parity |
| `skin_gate.keras` | Optional (Parity) | ~4.13 MB | No | Original Keras skin gate (only needed if running `.keras` parity checks) |
| `skin_classifier.keras` | Optional (Parity) | ~213.35 MB | No | Original Keras ResNet50 classifier (only needed for `.keras` parity checks) |

---

## 2. How to Download & Place the Model Files

1. Locate the trained Phase 3 artifacts in Google Drive under:
   ```text
   AI_Doctor_Assistant/models/skin_v1/
   ```
2. Download at minimum the two required TFLite inference files:
   - `skin_gate.tflite`
   - `skin_classifier.tflite`
   *(Optional: also download `skin_gate.keras` and `skin_classifier.keras` if you plan to run TensorFlow parity tests.)*
3. Place the downloaded files directly inside:
   ```text
   models/skin_v1/
   ```
4. Verify the setup:
   ```powershell
   .\.venv-ai\Scripts\python.exe .\tests\test_skin_classifier.py
   ```

If `skin_gate.tflite` or `skin_classifier.tflite` is missing, `skin_classifier.load_artifacts()` raises `ModelNotConfiguredError` with clear instructions instead of falling back to any external vision API or mock output.
