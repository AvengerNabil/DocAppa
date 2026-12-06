# Phase 4.1 — Existing Project Audit & Trained Model Integration Plan

**Project:** AI Doctor Assistant (`D:\project\PRO`)  
**Phase:** 4.1 (Inspection & Planning Only — **no code, datasets, or models modified**)

> [!IMPORTANT]
> **Research Prototype Disclaimer:** The skin disease classifier is an educational research prototype (`scin_5class_v1`, with `Tinea` and `Seborrheic Dermatitis` data-limited) and is **not** a clinically validated diagnostic system. The application must never claim to provide confirmed medical diagnoses.

---

## 1. Existing Project Structure (Verified)

| Group | Files |
|---|---|
| **Production App (current)** | [`gradio_app.py`](file:///d:/project/PRO/gradio_app.py), [`brain_of_the_doctor.py`](file:///d:/project/PRO/brain_of_the_doctor.py), [`voice_of_the_patient.py`](file:///d:/project/PRO/voice_of_the_patient.py), [`voice_of_the_doctor.py`](file:///d:/project/PRO/voice_of_the_doctor.py) |
| **ML Pipeline & Notebooks** | [`ml/data_prep.py`](file:///d:/project/PRO/ml/data_prep.py), [`ml/scin_phase2f_prepare.py`](file:///d:/project/PRO/ml/scin_phase2f_prepare.py), [`ml/ood_phase2h_prepare.py`](file:///d:/project/PRO/ml/ood_phase2h_prepare.py), `notebooks/phase2*.ipynb`, `notebooks/phase3*.ipynb` |
| **Reports** | [`reports/phase3_1_model_failure_analysis.md`](file:///d:/project/PRO/reports/phase3_1_model_failure_analysis.md), [`reports/phase3_2_experiment_report.md`](file:///d:/project/PRO/reports/phase3_2_experiment_report.md) |
| **Environment & Config** | [`.gitignore`](file:///d:/project/PRO/.gitignore), `.env` (`GROQ_API_KEY`, `ELEVEN_API_KEY`), `.venv/` (**CPython 3.14.4**), `requirements.txt`, `Pipfile.PY`, `Pipfile.lock` |
| **Local Models Folder** | **`D:\project\PRO\models\` does NOT exist** (`False`) |
| **Other Root Files** | `scin_duplicate_report.csv`, `scin_excluded_images.csv`, `scin_split_summary.json`, sample media (`acne.jpg`, `skin_rash.jpg`, `dandruff-optimized.webp`, `*.mp3`, `*.mp4`), `tmp_*.py` |

---

## 2. Existing Features & Their Current Status

| Feature | Implementation | Status & Findings |
|---|---|---|
| **Gradio UI** | [`gradio_app.py:71-86`](file:///d:/project/PRO/gradio_app.py#L71-L86) | Single `gr.Interface` taking microphone audio + image filepath, returning 3 outputs (`Speech to Text`, `Doctor's Response`, `gr.Audio("Temp.mp3")`). **No text-chat input** exists yet for typing symptoms in Bangla or English. |
| **Skin Image Analysis (to replace)** | [`brain_of_the_doctor.py:36-94`](file:///d:/project/PRO/brain_of_the_doctor.py#L36-L94), [`gradio_app.py:35-43`](file:///d:/project/PRO/gradio_app.py#L35-L43) | Sends base64 image + prompt to **Groq Vision** (`meta-llama/llama-4-scout-17b-16e-instruct`), with an unsafe text-only fallback if Groq rejects the image. **Must be replaced** by local `skin_gate` + `skin_classifier` with zero external vision API calls. |
| **Speech-to-Text (STT)** | [`voice_of_the_patient.py:53-64`](file:///d:/project/PRO/voice_of_the_patient.py#L53-L64) | Uses Groq `whisper-large-v3`, **hard-coded to `language="en"`** (line 62). For **Bangla + English**, `language` must support auto-detection (`None`) or explicit `"bn"` / `"en"` selection. |
| **Mic Recording (unused)** | [`voice_of_the_patient.py:23-47`](file:///d:/project/PRO/voice_of_the_patient.py#L23-L47) | Uses `speech_recognition` + `pydub` (`pyaudio` not installed in `.venv`), unused because Gradio's browser mic handles recording. |
| **Text-to-Speech (TTS)** | [`voice_of_the_doctor.py:43-76`](file:///d:/project/PRO/voice_of_the_doctor.py#L43-L76) | Tries `ElevenLabs.generate()` (removed in installed `elevenlabs==2.56.0`), so it falls back to `gTTS(lang="en")`. Writes to a fixed `%TEMP%\final.mp3` path and calls blocking server-side `_play_audio`. |
| **Patient Text/Voice Chat** | Not implemented as a separate text workflow | Currently `brain_of_the_doctor.py` is coupled to image analysis. Needs a dedicated **text-only** chat function (no images!) supporting Bangla & English symptom guidance. |

---

## 3. Model Integration Readiness & Preprocessing Verification

- **Is preprocessing already embedded inside the saved Keras models? YES — verified in [`notebooks/phase3_train_and_benchmark.ipynb`](file:///d:/project/PRO/notebooks/phase3_train_and_benchmark.ipynb):**
  - **`skin_classifier.keras` / `.tflite`** (line 249): `x = tf.keras.layers.Lambda(prep_fn, name='preprocess')(inp)` where `prep_fn = tf.keras.applications.resnet50.preprocess_input`. **ResNet50 Caffe preprocessing is embedded inside the model.**
  - **`skin_gate.keras` / `.tflite`** (line 176): `x = tf.keras.applications.mobilenet_v3.preprocess_input(inp)`. **MobileNetV3 preprocessing is embedded inside the model.**
- **Critical inference rule:** Input tensors to **both** models must be **EXIF-transposed RGB `float32` in `[0.0, 255.0]`** of shape `(1, 224, 224, 3)`. **Never** divide by `255.0` or call `resnet50.preprocess_input` again in app code.
- **Note on `.keras` vs `.tflite`:** `skin_classifier.keras` uses a `Lambda(resnet50.preprocess_input)` layer, so loading it in Keras 3 requires `safe_mode=False` and a compatible TensorFlow/Keras version. `skin_classifier.tflite` (parity `8.94e-07`) and `skin_gate.tflite` (parity `5.36e-07`) are already graph-compiled and avoid Keras `Lambda` deserialization issues.
- **Calibration & Abstention Parameters (from your Phase 3 run):**
  - Input: `224 × 224`, Temperature scaling on pre-softmax logits (or `softmax(log(probs) / T)` if reading post-softmax output—never divide post-softmax `probs` by `T` directly!).
  - Thresholds: `gate >= 0.40`, `min_confidence >= 0.4168`, `min_margin >= 0.10`, `max_entropy <= 1.2229`.

---

## 4. Missing Files & Dependencies

1. **Missing local model artifacts (`D:\project\PRO\models\skin_v1\`):** None of the 7 Drive files (`skin_classifier.keras`, `skin_gate.keras`, `skin_classifier.tflite`, `skin_gate.tflite`, `labels.json`, `model_config.json`, `phase3_evaluation_report.json`) are copied locally yet.
2. **Missing ML runtime in `.venv`:** `.venv` currently has **Python 3.14.4** and **zero** ML packages (`tensorflow`, `tf-keras`, `ai-edge-litert`, `tflite-runtime`, `scipy` are all absent). TensorFlow typically does not ship wheels for Python 3.14 yet, so a **Python 3.11 or 3.12** environment (matching `Pipfile.PY` which targets `3.11`) is recommended for local TensorFlow/Keras inference.

---

## 5. Recommended Backend Architecture

Keep the two AI workflows cleanly decoupled in separate modules:

1. **New `skin_classifier/` package (100% local, zero external API imports):**
   - `skin_classifier/loader.py`: `load_artifacts(model_dir="models/skin_v1")` — loads `skin_gate`, `skin_classifier`, `labels.json`, `model_config.json` **once** (cached singleton). Raises `ModelNotConfiguredError` if missing; **never** falls back to Groq.
   - `skin_classifier/preprocess.py`: `validate_and_load_image(path)` — Pillow decode, format/size check, EXIF transpose, RGB resize to `224 × 224` `float32` `[0, 255]`, plus optional lightweight blur/exposure warning.
   - `skin_classifier/predictor.py`: `predict_skin_condition(image_path) -> SkinPrediction` — runs `skin_gate` (`p_skin >= 0.40`), runs `skin_classifier`, applies temperature scaling (`softmax(log(p) / T)` or `'logits'` layer), checks `min_confidence >= 0.4168`, `min_margin >= 0.10`, `max_entropy <= 1.2229`, and returns structured result (`status`, `predicted_class`, `confidence`, `top_k`, `data_limited_warning`, `disclaimer`) using a **safe local template** (no LLM).
2. **Existing `brain_of_the_doctor.py` (refactored for Workflow 1 only — Text Chat):**
   - Add `chat_with_doctor(user_text, language="auto", history=None)` using Groq **text-only** LLM with a safe Bangla/English general-health system prompt (no diagnosis claims, recommends seeing a doctor).
   - Remove or clearly deprecate `analyze_image_with_query()` (and delete the unsafe text-only fallback) so no code path ever sends images to Groq.
3. **Existing `voice_of_the_patient.py` & `voice_of_the_doctor.py`:**
   - Update `transcribe_with_groq()` to accept `language=None` (auto-detect Bangla/English) or `"bn"` / `"en"`.
   - Keep `text_to_speech_with_gtts()` (supporting `lang="bn"` or `"en"`) with unique per-request temp filenames (`tempfile.NamedTemporaryFile(suffix=".mp3")`) instead of fixed `final.mp3`, and disable blocking server-side `_play_audio()` in web mode.

---

## 6. Recommended Frontend Architecture (`gradio_app.py`)

Upgrade from single `gr.Interface` to `gr.Blocks(title="AI Doctor Assistant")` with **two clear tabs**:
1. **Tab 1 — Patient Chat & Voice Assistant (Bangla / English):**
   - Language selector (`Auto`, `English`, `বাংলা`), microphone audio input → STT transcript display, text symptom input / chat history, assistant text response + optional TTS audio output, and persistent general-health disclaimer.
2. **Tab 2 — Local Skin Condition Screening (Offline ML):**
   - Image upload (`gr.Image(type="filepath")`), **"Analyze Skin Image (Local Model)"** button, structured output card showing Gate status, Prediction/Abstention status, Predicted class + calibrated confidence + Top-3 probabilities, explicit `data-limited` notice for `Tinea` and `Seborrheic Dermatitis`, and mandatory non-diagnostic disclaimer.

---

## 7. Step-by-Step Implementation Plan (Phase 4.2, Awaiting Approval)

1. **Copy trained artifacts** from `MyDrive/AI_Doctor_Assistant/models/skin_v1/` into `D:\project\PRO\models\skin_v1\` (already ignored by `.gitignore`).
2. **Create a Python 3.11/3.12 venv** with `tensorflow` (or `ai-edge-litert`), `gradio`, `groq`, `gTTS`, `pillow`, `numpy`, `python-dotenv` (and verify loading `skin_classifier.keras` with `safe_mode=False` + TFLite parity locally).
3. **Implement `skin_classifier/`** (`loader.py`, `preprocess.py`, `predictor.py`) with unit tests (`MODEL_NOT_CONFIGURED`, non-skin rejection, abstention, and no double-preprocessing check).
4. **Update `voice_of_the_patient.py` & `voice_of_the_doctor.py`** for Bangla/English auto-detect STT, unique temp audio files, and non-blocking web TTS.
5. **Update `brain_of_the_doctor.py` & `gradio_app.py`** into the two-workflow `gr.Blocks` app, verify Groq is never called for images, and run end-to-end smoke tests.

---

## 8. Potential Technical Risks

| Risk | Impact & Mitigation |
|---|---|
| **Python 3.14.4 lacks TensorFlow wheels** | `.venv` cannot install `tensorflow` on 3.14.4. Mitigate by creating a Python 3.11/3.12 venv (`uv venv --python 3.12`) or using `.tflite` if a 3.14 runtime wheel exists. |
| **`Lambda(resnet50.preprocess_input)` deserialization in `.keras`** | Requires `safe_mode=False` and matching Keras 3 version; `.tflite` (`8.94e-07` parity) is a clean fallback if `.keras` fails across versions. |
| **Post-softmax temperature scaling bug** | `skin_classifier` outputs softmax `probs`, not raw `logits`. Dividing `probs / T` is mathematically wrong; must extract `'logits'` layer or compute `softmax(log(clip(probs)) / T)`. |
| **Double preprocessing** | Model already embeds `resnet50.preprocess_input` / `mobilenet_v3.preprocess_input`. Feeding `[0, 1]` or BGR-centered arrays would silently destroy accuracy. Enforce `[0, 255]` RGB `float32` + unit test. |
| **8 GB RAM footprint** | Loading both `.keras` models + Gradio + TensorFlow (~1.5–2.2 GB) fits 8 GB RAM if loaded **once** at startup; `.tflite` reduces RAM further. |
| **Fixed `final.mp3` & `ElevenLabs.generate()`** | Fixed path causes race conditions; `ElevenLabs.generate` fails on `elevenlabs==2.56.0`. Use `tempfile` + `gTTS` (`en`/`bn`). |

**Stopped and waiting for your approval before copying artifacts or modifying any application files.**
