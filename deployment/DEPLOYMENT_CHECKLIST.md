# DocAppa Deployment Checklist

- [ ] `.env` and `frontend/.env` are excluded from Git and contain no committed secrets.
- [ ] `skin_gate.tflite` and `skin_classifier.tflite` are uploaded to a reliable asset host (e.g., GitHub Release `models-v1`).
- [ ] Backend tests pass (`.\.venv-ai\Scripts\python.exe .\tests\test_api_backend.py`).
- [ ] Skin classifier tests pass (`.\.venv-ai\Scripts\python.exe .\tests\test_skin_classifier.py`).
- [ ] Frontend production build passes (`npm --prefix frontend run build`).
- [ ] Render backend deployed with `--workers 1`, `ffmpeg`, `GROQ_API_KEY`, `MODEL_DOWNLOAD_BASE_URL`, and `CORS_ORIGINS`.
- [ ] `GET /health` returns `status: "ok"` and `model_loaded: true`.
- [ ] Vercel frontend deployed with `Root Directory = frontend` and `VITE_API_BASE_URL` pointing to Render.
- [ ] Live end-to-end smoke test verified: Chat, Voice Transcribe/Synthesize, Skin `ACCEPT`, and Skin `REJECT`.
