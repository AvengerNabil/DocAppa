# DocAppa — Deployment Readiness Audit (Phase A)

**Date:** 2026-12-07  
**Repository:** `https://github.com/AvengerNabil/DocAppa` (`main` @ `5200a50`)  
**Local Workspace:** `D:\project\PRO`  
**Status:** Phase A Audit Complete — Awaiting User Approval for Phase B+

---

## 1. Current Architecture

The existing repository is a **monolithic Python + Gradio 6 web application** (`gradio_app.py`) running on `127.0.0.1:7860`, backed by three local/cloud service modules:

- **UI Layer:** `gradio_app.py` (Gradio `6.33.0`, single-page UI combining image upload, voice recording/upload, symptom textbox, language selector, and consultation results). **No React, Vite, Tailwind CSS, or FastAPI REST server exists yet.**
- **Workflow B (Skin Disease Detection — 100% Offline):** `skin_classifier/` (`config.py`, `preprocess.py`, `loader.py`, `predictor.py`) running `skin_gate.tflite` and `skin_classifier.tflite` via `ai-edge-litert==2.4.1`.
- **Workflow A (Patient Chat & Voice — Cloud APIs):**
  - `voice_of_the_patient.py`: `ffmpeg` normalization (`16 kHz` mono PCM WAV) + Groq `whisper-large-v3` STT (`bn`, `en`, `auto`).
  - `brain_of_the_doctor.py`: Groq text LLM (`openai/gpt-oss-120b` via `GROQ_CHAT_MODEL`) with `chat_with_doctor()` and `generate_consultation()`. `analyze_image_with_query()` is explicitly disabled (`RuntimeError`).
  - `voice_of_the_doctor.py`: `gTTS==2.5.4` (`bn` and `en`) with markdown cleanup.

---

## 2. What Is Already Implemented vs. What Is Missing

### Already Implemented & Working
- **Local TFLite Skin Pipeline (`skin_classifier/`):** EXIF-transpose, RGB conversion, bilinear `224×224` resize, `[0, 255]` `float32` tensor output, embedded backbone preprocessing, temperature calibration (`T = 1.4873433687593491`), and 4-rule abstention (`gate >= 0.40`, `conf >= 0.4168`, `margin >= 0.10`, `entropy <= 1.2229`).
- **Text Chat & Consultation (`brain_of_the_doctor.py`):** `chat_with_doctor()` (multi-turn text chat in Bangla/English/Banglish) and `generate_consultation()` (post-prediction explanation) already exist.
- **Voice STT & TTS (`voice_of_the_patient.py`, `voice_of_the_doctor.py`):** Groq Whisper STT and `gTTS` Bangla/English MP3 synthesis work and are tested.
- **Verification Tests:** `tests/test_skin_classifier.py` and `tests/test_app_integration.py` pass in `.venv-ai`.

### Missing for Target Public Deployment
1. **Frontend (React + Vite + Tailwind CSS):** Not yet created. Required pages: Landing, Patient Chat & Voice, Skin Disease Detection, About, Model Information, Privacy & Disclaimer.
2. **Backend REST API (FastAPI):** Not yet created (`gradio_app.py` currently serves UI + backend together). FastAPI (`0.165.2`), Uvicorn (`0.55.0`), and `python-multipart` (`0.0.34`) are already installed in `.venv-ai`.
3. **Production Model Fetcher:** `.tflite` binaries are excluded from Git (`.gitignore`). A reliable startup/build download script (from object storage / Hugging Face Hub / GitHub Release — **not** raw unauthenticated Google Drive web links) is needed for headless cloud deployment.
4. **Deployment Configs:** `vercel.json`, `render.yaml` / `Dockerfile` (with `ffmpeg`), `requirements-deploy.txt`, `deployment/README.md`, `deployment/DEPLOYMENT_CHECKLIST.md`.

---

## 3. Voice & ElevenLabs Audit (`voice_of_the_doctor.py`)

- **ElevenLabs Status:** `text_to_speech_with_elevenlabs()` calls `client.generate(..., voice="Aria", model="eleven_turbo_v2")`, which is an older ElevenLabs SDK pattern that raises `AttributeError` on newer SDKs, and `elevenlabs` is **not installed** in `.venv-ai`.
- **Working Alternative:** `text_to_speech_with_elevenlabs()` already falls back automatically to `text_to_speech_with_gtts()`, which supports both **Bangla (`bn`)** and **English (`en`)** reliably without an ElevenLabs key.
- **Recommendation:** Use `gTTS` as the primary TTS engine in `POST /api/voice/synthesize` (with optional ElevenLabs only if explicitly configured and updated), and keep `ffmpeg` in the backend Docker image for `voice_of_the_patient.py`.

---

## 4. Environment & Dependency Compatibility

| Environment / Tool | Version | Status & Notes |
| :--- | :--- | :--- |
| **Node.js / npm** | `v24.11.0` / `11.6.1` | Installed locally; ready for React + Vite + Tailwind CSS. |
| **`.venv` (Legacy)** | Python `3.14.4` | Do not modify. |
| **`.venv-ai` (Target Backend)** | Python `3.12.10` | Contains `fastapi==0.165.2`, `uvicorn==0.55.0`, `python-multipart==0.0.34`, `ai-edge-litert==2.4.1`, `groq==1.7.0`, `gTTS==2.5.4`, `numpy==2.5.5`, `pillow==13.0.0`, `python-dotenv==1.2.4`. |
| **FFmpeg** | Installed locally on PATH | Required on Render/Docker for audio normalization (`16 kHz` mono WAV). |

---

## 5. Model Storage, Resource & Hosting Compatibility

### Verified Local Artifacts (`models/skin_v1/`)
| File | Size | Required in Production? |
| :--- | :---: | :---: |
| `skin_classifier.tflite` | **89.67 MB** | **Yes** |
| `skin_gate.tflite` | **3.58 MB** | **Yes** |
| `labels.json` | 180 B | **Yes** (in Git) |
| `model_config.json` | 909 B | **Yes** (in Git) |
| `phase3_evaluation_report.json` | 3.1 KB | Audit only (in Git) |
| `skin_classifier.keras` | 213.35 MB | No (parity only) |
| `skin_gate.keras` | 4.13 MB | No (parity only) |

- **Total Production Model Storage (TFLite-only):** **93.25 MB**.
- **Estimated Runtime RAM:** ~350–550 MB (Python 3.12 + FastAPI/Uvicorn + `ai-edge-litert` + `93.25 MB` TFLite models + `numpy`/`pillow` image buffers).
- **Cold-Start & Concurrency:**
  - Loading models once at FastAPI `lifespan` startup avoids per-request reloads; single-worker Uvicorn (`--workers 1`) prevents duplicating the 93 MB model footprint in RAM.
  - **Render Free Tier Warning:** Render Free provides **512 MB RAM**, spins down after 15 minutes of inactivity, and has an **ephemeral filesystem** (requiring ~93 MB model re-download on every cold start). Under concurrent image requests, 512 MB RAM risks out-of-memory (OOM) termination.
  - **Recommended Backend Hosting:** Render **Starter / Standard** (or a Docker host with **>= 1 GB RAM** and persistent disk or fast object-storage model fetch), using a `Dockerfile` (`python:3.12-slim` + `ffmpeg`).
- **Model Hosting Assessment (Google Drive vs. Production):**
  - Google Drive is suitable for manual developer downloads, **not** reliable for automated cloud container cold starts (HTML interstitials/rate-limits on ~90 MB files).
  - **Recommendation:** Host `skin_classifier.tflite` and `skin_gate.tflite` on **GitHub Releases** (attached as release assets on `AvengerNabil/DocAppa`) or **Hugging Face Hub / Cloudflare R2**, fetched at container build or startup via `MODEL_DOWNLOAD_BASE_URL` (no secrets needed for public assets, or bearer token via env var if private).

---

## 6. Recommended Deployment Architecture

1. **Frontend (`frontend/` on Vercel):** React + Vite + Tailwind CSS SPA communicating with the backend via `VITE_API_BASE_URL`.
2. **Backend (`backend/` on Render via Docker):** FastAPI wrapping existing `skin_classifier/`, `brain_of_the_doctor.py`, `voice_of_the_patient.py`, and `voice_of_the_doctor.py` without modifying model weights, preprocessing, or thresholds.
3. **Endpoints to Expose:**
   - `GET /health` (service + model-loaded status)
   - `GET /api/model-info` (returns `model_config.json`, `labels.json`, and `phase3_evaluation_report.json` summary)
   - `POST /api/skin/predict` (image validation, temporary file cleanup, local TFLite Gate + ResNet50 + optional `generate_consultation` or standalone `SkinPrediction`)
   - `POST /api/chat` (independent text-only `chat_with_doctor()`)
   - `POST /api/voice/transcribe` (`voice_of_the_patient.transcribe_with_groq()`)
   - `POST /api/voice/synthesize` (`voice_of_the_doctor.text_to_speech_with_gtts()`, returning MP3 audio)
4. **Gradio Preservation:** Keep `gradio_app.py` intact so local Gradio usage and existing tests continue working.

---

## 7. Expected Deployment Limitations

- **No Real-Time Audio Streaming:** Voice input uses record-and-upload (`POST /api/voice/transcribe`), matching the existing Whisper architecture.
- **Clinical Scope:** Educational research prototype only; `Seborrheic Dermatitis` and `Tinea` remain data-limited classes.
- **Free-Tier RAM & Cold Start:** If deployed on a 512 MB free tier, concurrent image requests may hit memory limits and cold starts will take longer if models are downloaded at runtime.
