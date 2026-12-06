# System Architecture

**AI Doctor Assistant** is a modular, single-page multimodal skin consultation research prototype built with Python and Gradio. It strictly separates **local offline skin image inference** from **cloud text/speech assistance**.

---

## 1. High-Level Two-Workflow Architecture

```text
+-----------------------------------------------------------------------+
|                       Gradio Web UI (gradio_app.py)                   |
|   - Skin Photograph Upload        - Voice Recording / Audio Upload    |
|   - Editable Symptom Textbox      - Language Selector (Auto / BN / EN)|
+-------------------+-----------------------------------+---------------+
                    |                                   |
                    v                                   v
+-----------------------------------+   +-------------------------------+
| WORKFLOW B: Local Skin Detection  |   | WORKFLOW A: Voice & Consult   |
| (100% Offline, No External API)   |   | (Groq Whisper + Groq LLM +    |
|                                   |   |  gTTS Text-to-Speech)         |
|  skin_classifier/                 |   |                               |
|   1. preprocess.py                |   |  1. voice_of_the_patient.py   |
|      RGB float32 [0,255], 224x224 |   |     ffmpeg 16kHz mono WAV     |
|   2. loader.py (_TFLiteRunner)    |   |     -> Groq whisper-large-v3  |
|      ai-edge-litert Interpreter   |   |  2. brain_of_the_doctor.py    |
|   3. skin_gate.tflite             |   |     SkinPrediction JSON +     |
|      -> skin_probability          |   |     patient symptoms (text)   |
|   4. skin_classifier.tflite       |   |     -> Groq openai/gpt-oss-120b|
|      -> 5-class raw probabilities |   |  3. voice_of_the_doctor.py    |
|   5. predictor.py                 |   |     -> gTTS MP3 playback      |
|      Temperature scaling (T=1.487)|   +-------------------------------+
|      Gate/Conf/Margin/Entropy     |
|      -> SkinPrediction (ACCEPT /  |
|         REJECT)                   |
+-----------------------------------+
```

---

## 2. Strict Workflow Independence

- **No External Vision API:** `brain_of_the_doctor.analyze_image_with_query()` is explicitly disabled and raises `RuntimeError`. Images are **never** sent to Groq or any external vision endpoint.
- **Independent Image Inference:** `skin_classifier.predict_skin_condition()` runs entirely locally via `ai-edge-litert` using `skin_gate.tflite` and `skin_classifier.tflite`. It succeeds even when `GROQ_API_KEY` is unset or network access is disabled.
- **No Symptom Override:** The local skin classifier outputs its prediction (`ACCEPT` or `REJECT`) using only the photograph. `brain_of_the_doctor.generate_consultation()` combines the *structured `SkinPrediction` JSON* with the patient's text symptoms to draft patient-friendly guidance, and is instructed never to override a `REJECT` decision.

---

## 3. Component Responsibilities

| Module | Responsibility |
| :--- | :--- |
| `gradio_app.py` | Responsive single-page Gradio 6 UI, input validation, and orchestration of voice transcription, local image inference, consultation generation, and TTS playback. |
| `skin_classifier/config.py` | Loads `model_config.json` and `labels.json`; defines `ClassifierConfig`, `ModelNotConfiguredError`, and `InvalidImageError`. |
| `skin_classifier/preprocess.py` | Validates image readability, applies EXIF orientation, composites alpha channels onto white, resizes to `224x224` (bilinear), and outputs `float32` in `[0.0, 255.0]` matching embedded Keras backbone preprocessing. |
| `skin_classifier/loader.py` | Loads and caches `skin_gate.tflite` and `skin_classifier.tflite` using `ai_edge_litert.interpreter.Interpreter` (with `tf.lite.Interpreter` fallback if TensorFlow is present). |
| `skin_classifier/predictor.py` | Runs gate + classifier, applies post-softmax temperature calibration (`softmax(log(clip(p)) / T)`), enforces 4 abstention rules, and returns `SkinPrediction`. |
| `voice_of_the_patient.py` | Normalizes uploaded/recorded audio to 16 kHz mono PCM WAV via `ffmpeg`, checks duration and clipping, and transcribes via Groq `whisper-large-v3` using language-matched prompts (`bn`, `en`, or `auto`). |
| `brain_of_the_doctor.py` | Sends structured `SkinPrediction` JSON + symptom text to Groq (`GROQ_CHAT_MODEL`, default `openai/gpt-oss-120b`) and returns structured sections + spoken summary in Standard Bengali or English. |
| `voice_of_the_doctor.py` | Cleans markdown artifacts from the spoken summary and synthesizes MP3 audio via `gTTS` (`bn` or `en`). |
