# DocAppa Deployment Guide (Render + Vercel)

## 1. Architecture Overview

- **Frontend (`frontend/`):** React + Vite + Tailwind CSS hosted on **Vercel**.
- **Backend (`backend/`):** FastAPI + `ai-edge-litert` + `ffmpeg` packaged via [Dockerfile](../Dockerfile) and hosted on **Render**.
- **Model Artifacts (`models/skin_v1/`):** `skin_gate.tflite` (3.58 MB) and `skin_classifier.tflite` (89.67 MB) are excluded from Git and fetched at startup via `MODEL_DOWNLOAD_BASE_URL` (e.g., GitHub Releases on `AvengerNabil/DocAppa`).

---

## 2. Step 1 — Host TFLite Model Assets

Create a GitHub Release on `https://github.com/AvengerNabil/DocAppa/releases` (e.g., tag `models-v1`) and attach:
- `skin_gate.tflite`
- `skin_classifier.tflite`

Your `MODEL_DOWNLOAD_BASE_URL` will then be:
```text
https://github.com/AvengerNabil/DocAppa/releases/download/models-v1
```

---

## 3. Step 2 — Deploy Backend on Render

1. Create a new **Web Service** on Render connected to `AvengerNabil/DocAppa` (Docker runtime, uses `render.yaml` / `Dockerfile`).
2. Select at least **Starter** (or >= 1 GB RAM recommended for concurrent image inference).
3. Configure environment variables:
   - `GROQ_API_KEY`: Your Groq API key
   - `GROQ_CHAT_MODEL`: `openai/gpt-oss-120b`
   - `MODEL_DOWNLOAD_BASE_URL`: `https://github.com/AvengerNabil/DocAppa/releases/download/models-v1`
   - `CORS_ORIGINS`: Your Vercel production URL (e.g. `https://docappa.vercel.app`)
4. Verify `GET https://<your-render-url>/health` returns `"status": "ok"` and `"model_loaded": true`.

---

## 4. Step 3 — Deploy Frontend on Vercel

1. Import `AvengerNabil/DocAppa` in Vercel.
2. Set **Root Directory** to `frontend`.
3. Framework Preset: **Vite** (`npm run build`, output `dist`).
4. Add Environment Variable:
   - `VITE_API_BASE_URL`: `https://<your-render-url>`
5. Deploy and update `CORS_ORIGINS` on Render if your Vercel domain differs.
