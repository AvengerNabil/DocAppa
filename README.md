# AI Doctor Assistant

> An AI-powered health assistance research prototype combining bilingual patient interaction with machine-learning-based skin condition classification.

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![Gradio 6](https://img.shields.io/badge/UI-Gradio%206-orange.svg)](https://www.gradio.app/)
[![TFLite](https://img.shields.io/badge/Inference-ai--edge--litert-green.svg)](https://ai.google.dev/edge/litert)
[![License: MIT](https://img.shields.io/badge/License-MIT-lightgrey.svg)](LICENSE)

---

## 1. Project Overview

**AI Doctor Assistant** is an educational and research multimodal skin consultation web application built with Python and Gradio. It pairs a **100% offline TFLite dermatological image classifier** (trained on the SCIN 1.0.0 dataset) with a **bilingual (Bangla / English) voice and text consultation assistant**.

---

## 2. Problem Statement

Patients seeking preliminary skin health information often face two barriers:
1. Language barriers when describing symptoms (particularly in Bengali/Bangla vs. English).
2. Unreliable or uncalibrated AI guesses that fail to abstain on non-skin photos or ambiguous cases.

This prototype explores combining a **calibrated, abstention-capable local skin classifier** with **accessible bilingual voice/text guidance** while keeping image inference strictly local and offline.

---

## 3. Project Objectives

- Build an offline TFLite skin disease classification pipeline with explicit non-skin gating and uncertainty abstention (`ACCEPT` / `REJECT`).
- Keep image-based skin prediction strictly independent of cloud vision APIs.
- Provide bilingual (Bangla & English) speech-to-text, structured consultation guidance, and text-to-speech playback.
- Maintain transparent, reproducible evaluation metrics, data-leakage-free splits, and clear medical disclaimers.

---

## 4. Key Features

- **Offline Skin Condition Recognition (`skin_classifier/`):** Runs `skin_gate.tflite` + `skin_classifier.tflite` locally via `ai-edge-litert` with no external vision API calls.
- **Safety Abstention Mechanism:** Rejects non-skin images, low-confidence predictions, small top-2 margins, and high-entropy outputs.
- **Bilingual Voice Input (`voice_of_the_patient.py`):** Normalizes audio via `ffmpeg` (16 kHz mono WAV, clipping/duration checks) and transcribes Bangla, English, or Auto-detected speech using Groq `whisper-large-v3`.
- **Structured Clinical-Style Guidance (`brain_of_the_doctor.py`):** Combines the local `SkinPrediction` JSON and patient text symptoms via Groq (`openai/gpt-oss-120b`) into structured sections in Standard Bengali (প্রমিত বাংলা) or English without overriding `REJECT` decisions.
- **Doctor Voice Playback (`voice_of_the_doctor.py`):** Generates MP3 spoken summaries in Bangla or English via `gTTS`.
- **Responsive Single-Page Gradio UI (`gradio_app.py`):** Clean two-column desktop layout and stacked tablet/mobile layout.

---

## 5. System Architecture

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full component diagram and data flow.

---

## 6. Two Independent Application Workflows

The application enforces strict separation between two workflows:

| Aspect | Workflow A: Patient Chat & Voice Assistant | Workflow B: Skin Disease Detection |
| :--- | :--- | :--- |
| **Purpose** | Transcribe voice symptoms, synthesize consultation text, and generate voice playback | Classify skin photographs across 5 conditions or reject unsupported images |
| **Engine** | Groq Whisper (`whisper-large-v3`), Groq LLM (`openai/gpt-oss-120b`), `gTTS` | Local `skin_gate.tflite` + `skin_classifier.tflite` via `ai-edge-litert` |
| **Network / API Key** | Requires `GROQ_API_KEY` (and internet for Groq / gTTS) | **100% Offline** — requires no `GROQ_API_KEY` and no network |
| **Image Handling** | Never receives raw images (`analyze_image_with_query` is disabled) | Processes only the uploaded image; **never** uses symptom text to predict skin class |

> **Important:** The image classifier does **not** use patient chat/voice symptoms to predict skin conditions. It produces an independent `SkinPrediction` (`ACCEPT` or `REJECT`), which the text assistant then explains alongside the patient's reported symptoms.

---

## 7. Machine Learning Architecture

- **Skin Gate (`skin_gate.tflite`):** MobileNetV3-based binary gate estimating `skin_probability`.
- **Disease Classifier (`skin_classifier.tflite`):** `ResNet50__focal_g2` trained on `224 × 224` RGB images with embedded Caffe-style preprocessing.
- **Calibration:** Post-softmax temperature scaling (`T = 1.4873433687593491`).
- **Held-Out Test Summary (`scin_test`, `n = 183`):** `72.68%` overall accuracy, `79.33%` accepted accuracy at `81.97%` coverage, `90.03%` far-OOD rejection (`n = 311`).

Full metrics and confusion matrix are documented in [docs/MODEL_CARD.md](docs/MODEL_CARD.md).

---

## 8. Dataset Information

- **Primary Dataset:** SCIN Official Release 1.0.0 (Ward et al., *JAMA Network Open* 2024) — `1,218` deduplicated valid images across `550` connected components (`848` train / `187` val / `183` test) with zero split leakage.
- **OOD Evaluation:** Imagenette-320 (far-OOD) and FUNSD (document/non-skin OOD).

See [docs/DATASET.md](docs/DATASET.md) for full split tables and attribution.

---

## 9. Supported Skin Classes

1. **Acne**
2. **Eczema**
3. **Psoriasis**
4. **Seborrheic Dermatitis** *(data-limited class: 31 total images)*
5. **Tinea** *(data-limited class: 135 total images)*

---

## 10. Model Inference and Rejection Mechanism

A photograph is **ACCEPTED** only if all four criteria pass:
1. `skin_probability >= 0.40` (Skin Gate)
2. `confidence >= 0.4168` (calibrated Top-1 probability)
3. `margin >= 0.10` (Top-1 minus Top-2 probability)
4. `entropy <= 1.2229` (predictive Shannon entropy)

If any check fails (or the image is invalid/corrupt), the pipeline returns `decision="REJECT"` with an explicit `rejection_reason` and `predicted_class=None`.

---

## 11. Installation Instructions

See [docs/INSTALLATION.md](docs/INSTALLATION.md) for full prerequisites (Python 3.12, `ffmpeg`). Quick setup:

```powershell
git clone https://github.com/AvengerNabil/DocAppa.git
cd DocAppa

python -m venv .venv-ai
.\.venv-ai\Scripts\Activate.ps1
pip install -r requirements-ai.txt
```

---

## 12. Environment Setup

Copy `.env.example` to `.env` and add your Groq API key:

```powershell
copy .env.example .env
```

```env
GROQ_API_KEY=your_groq_api_key_here
GROQ_CHAT_MODEL=openai/gpt-oss-120b
ELEVEN_API_KEY=
```

Never commit `.env` to Git.

---

## 13. Model Download and Setup Instructions

Trained `.tflite` and `.keras` binaries are excluded from Git due to file size. Download them from Google Drive (`AI_Doctor_Assistant/models/skin_v1/`) and place them in `models/skin_v1/`.

Required for inference:
- `models/skin_v1/skin_gate.tflite`
- `models/skin_v1/skin_classifier.tflite`
- `models/skin_v1/labels.json` *(included in repo)*
- `models/skin_v1/model_config.json` *(included in repo)*

See [models/skin_v1/README.md](models/skin_v1/README.md) for details.

---

## 14. How to Run the Application

```powershell
.\.venv-ai\Scripts\python.exe .\gradio_app.py
```

Open `http://127.0.0.1:7860/` in your browser.

---

## 15. How to Run Tests

```powershell
# 1. Local TFLite Skin Classifier verification (offline)
.\.venv-ai\Scripts\python.exe .\tests\test_skin_classifier.py

# 2. End-to-end app integration tests (uses GROQ_API_KEY from .env)
.\.venv-ai\Scripts\python.exe .\tests\test_app_integration.py
```

---

## 16. Project Directory Structure

```text
DocAppa/
├── README.md
├── LICENSE
├── CONTRIBUTING.md
├── .gitignore
├── .env.example
├── requirements.txt
├── requirements-ai.txt
├── gradio_app.py                 # Single-page Gradio 6 web application
├── brain_of_the_doctor.py        # Groq text consultation generator
├── voice_of_the_patient.py       # FFmpeg normalization + Groq Whisper STT
├── voice_of_the_doctor.py        # gTTS Bangla/English voice synthesis
├── skin_classifier/              # Local offline TFLite skin detection package
│   ├── __init__.py
│   ├── config.py
│   ├── preprocess.py
│   ├── loader.py
│   └── predictor.py
├── models/
│   └── skin_v1/
│       ├── README.md
│       ├── labels.json
│       ├── model_config.json
│       └── phase3_evaluation_report.json
├── ml/                           # Dataset preparation & OOD scripts
├── notebooks/                    # Phase 2 & Phase 3 training/eval notebooks
├── reports/                      # Failure analysis & integration audit reports
├── docs/
│   ├── ARCHITECTURE.md
│   ├── MODEL_CARD.md
│   ├── DATASET.md
│   └── INSTALLATION.md
└── tests/
    ├── test_skin_classifier.py
    └── test_app_integration.py
```

---

## 17. Technologies Used

- **ML / Inference:** `ai-edge-litert` (2.4.1), TensorFlow/Keras (training & export), `numpy`, `pillow`
- **Web UI:** `gradio` (6.33.0)
- **Speech & Text:** `groq` (`whisper-large-v3`, `openai/gpt-oss-120b`), `gTTS`, `ffmpeg`
- **Config & Testing:** `python-dotenv`, Python `unittest`/assertions

---

## 18. Current Limitations

- **Class Imbalance:** `Eczema` dominates the SCIN training/test split (`828 / 1,218` images); `Seborrheic Dermatitis` and `Tinea` have limited data and lower F1 scores.
- **Near-OOD Rejection:** Near-OOD dermatological conditions outside the 5 target classes have a `73.42%` false acceptance rate.
- **Bangla Voice Benchmark:** Live human Bangla microphone speech accuracy has not been benchmarked against a local human Bangla audio corpus (only `gTTS`-synthesized Bangla round-trip transcription has been tested automatically).
- **Mobile Narrow Viewport:** On very narrow viewports (`390px`), Gradio's internal container padding can cause slight right-edge clipping in headless captures.

---

## 19. Research and Educational Disclaimer

> **MEDICAL DISCLAIMER:** This project is an **educational research prototype** and is **NOT clinically validated**. It does **not** provide a medical diagnosis and must **not** replace evaluation, diagnosis, or treatment by a qualified dermatologist or licensed physician.

---

## 20. Future Development Roadmap

- Collect balanced clinical/validated data for `Seborrheic Dermatitis` and `Tinea` and improve near-OOD rejection.
- Benchmark Bangla & Banglish Whisper transcription on diverse human microphone recordings.
- Add automated browser viewport regression tests (e.g., Playwright) for mobile layouts.

---

## 21. License

Released under the [MIT License](LICENSE). Dataset and model weights remain subject to their respective research licenses (SCIN Data Use License, Imagenette-320, FUNSD).

---

## 22. Author Information

- **Author:** Nabil (`AvengerNabil`)
- **Repository:** [https://github.com/AvengerNabil/DocAppa](https://github.com/AvengerNabil/DocAppa)
