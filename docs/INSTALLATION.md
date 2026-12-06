# Installation & Setup Guide

## 1. Prerequisites

- **Python:** 3.12 (recommended for `.venv-ai` with `ai-edge-litert` and `gradio`)
- **FFmpeg:** Required on `PATH` for normalizing patient voice recordings/uploads to 16 kHz mono WAV before Whisper transcription.
- **Git:** For cloning the repository.

---

## 2. Clone & Create Virtual Environment

```powershell
git clone https://github.com/AvengerNabil/DocAppa.git
cd DocAppa

python -m venv .venv-ai
.\.venv-ai\Scripts\Activate.ps1
pip install -r requirements-ai.txt
```

*(Note: `requirements.txt` reflects the original general environment; `requirements-ai.txt` captures the verified `.venv-ai` inference & Gradio 6 environment.)*

---

## 3. Configure Environment Variables

Copy `.env.example` to `.env` and fill in your Groq API key:

```powershell
copy .env.example .env
```

Variables in `.env`:
- `GROQ_API_KEY`: Required **only** for Workflow A (Whisper voice transcription and Groq text consultation).
- `GROQ_CHAT_MODEL`: Defaults to `openai/gpt-oss-120b`.
- `ELEVEN_API_KEY`: Optional legacy key (current TTS uses `gTTS`).

> Local TFLite skin classification (Workflow B) runs 100% offline without `GROQ_API_KEY`.

---

## 4. Download Trained Model Artifacts

See [models/skin_v1/README.md](../models/skin_v1/README.md) to download `skin_gate.tflite` and `skin_classifier.tflite` from Google Drive (`AI_Doctor_Assistant/models/skin_v1/`) and place them in `models/skin_v1/`.

---

## 5. Run the Application & Tests

```powershell
# Verify local TFLite skin classifier
.\.venv-ai\Scripts\python.exe .\tests\test_skin_classifier.py

# Run full app integration tests (requires GROQ_API_KEY in .env)
.\.venv-ai\Scripts\python.exe .\tests\test_app_integration.py

# Launch Gradio web UI on http://127.0.0.1:7860/
.\.venv-ai\Scripts\python.exe .\gradio_app.py
```
