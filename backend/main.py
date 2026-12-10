"""FastAPI REST backend for DocAppa — AI Doctor Assistant.

Preserves strict separation between:
- Workflow A: Patient Chat & Voice (Groq Whisper + Groq Text LLM + gTTS)
- Workflow B: Local Offline Skin Disease Detection (TFLite Gate + ResNet50)
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from dotenv import load_dotenv

    load_dotenv(dotenv_path=ROOT / ".env")
except ImportError:
    pass

import brain_of_the_doctor  # noqa: E402
from skin_classifier import (  # noqa: E402
    ModelNotConfiguredError,
    load_artifacts,
    predict_skin_condition,
)
from skin_classifier.config import DEFAULT_DISCLAIMER  # noqa: E402
from voice_of_the_doctor import synthesize_speech  # noqa: E402
from voice_of_the_patient import transcribe_with_groq  # noqa: E402

ALLOWED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_AUDIO_BYTES = 25 * 1024 * 1024  # 25 MB

_model_state: dict[str, Any] = {"loaded": False, "error": None}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        load_artifacts()
        _model_state["loaded"] = True
        _model_state["error"] = None
    except ModelNotConfiguredError as exc:
        _model_state["loaded"] = False
        _model_state["error"] = str(exc)
    except Exception as exc:
        _model_state["loaded"] = False
        _model_state["error"] = f"Model initialization error ({type(exc).__name__}): {exc}"
    yield


def _cors_origins() -> list[str]:
    raw = os.environ.get(
        "CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173,http://127.0.0.1:4173",
    )
    origins = [o.strip().rstrip("/") for o in raw.split(",") if o.strip()]
    return origins or ["http://localhost:5173"]


app = FastAPI(
    title="DocAppa — AI Doctor Assistant API",
    version="1.0.0",
    description="REST API separating local offline TFLite skin classification from bilingual patient chat & voice.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


class ChatTurn(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    history: list[ChatTurn] | None = None
    language: str = Field(default="auto")


class SynthesizeRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=3000)
    language: str = Field(default="auto")


@app.api_route("/health", methods=["GET", "HEAD"])
def health() -> dict[str, Any]:
    try:
        import edge_tts  # noqa: F401
        tts_engine = "edge-tts"
    except ImportError:
        tts_engine = "gtts"
    return {
        "status": "ok",
        "model_loaded": bool(_model_state["loaded"]),
        "model_error": _model_state["error"],
        "groq_configured": bool(os.environ.get("GROQ_API_KEY")),
        "tts_engine": tts_engine,
        "ffmpeg_available": bool(shutil.which("ffmpeg")),
    }


@app.get("/api/model-info")
def model_info() -> dict[str, Any]:
    mdir = ROOT / "models" / "skin_v1"
    cfg_path = mdir / "model_config.json"
    lbl_path = mdir / "labels.json"
    rep_path = mdir / "phase3_evaluation_report.json"

    if not cfg_path.is_file() or not lbl_path.is_file():
        raise HTTPException(
            status_code=503,
            detail="Model configuration files (model_config.json / labels.json) are missing.",
        )

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    lbl = json.loads(lbl_path.read_text(encoding="utf-8"))
    rep = json.loads(rep_path.read_text(encoding="utf-8")) if rep_path.is_file() else None

    return {
        "model_loaded": bool(_model_state["loaded"]),
        "model_error": _model_state["error"],
        "config": cfg,
        "labels": lbl,
        "evaluation_summary": rep,
    }


@app.post("/api/skin/predict")
async def skin_predict(
    file: UploadFile = File(...),
    symptoms: str = Form(""),
    language: str = Form("auto"),
    include_guidance: bool = Form(False),
) -> dict[str, Any]:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_IMAGE_EXTS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported image type '{suffix or 'unknown'}'. Allowed: JPG, JPEG, PNG, WEBP.",
        )

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty.")
    if len(raw_bytes) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds the 10 MB upload limit.")

    tmp_path: str | None = None
    try:
        fd, tmp_path = tempfile.mkstemp(prefix="docappa_skin_", suffix=suffix)
        with os.fdopen(fd, "wb") as handle:
            handle.write(raw_bytes)

        pred = predict_skin_condition(tmp_path)
        _model_state["loaded"] = True
        _model_state["error"] = None
    except ModelNotConfiguredError as exc:
        _model_state["loaded"] = False
        _model_state["error"] = str(exc)
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    finally:
        if tmp_path and os.path.isfile(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    result: dict[str, Any] = {
        "prediction": pred.to_dict(),
        "workflow": "local_tflite_only",
        "guidance": None,
    }

    if include_guidance and symptoms.strip():
        result["guidance"] = brain_of_the_doctor.generate_consultation(
            pred.to_dict(),
            symptoms.strip(),
            language=language,
        )

    return result


@app.post("/api/chat")
def chat(req: ChatRequest) -> dict[str, Any]:
    history_dicts = [{"role": t.role, "content": t.content} for t in (req.history or [])]
    reply = brain_of_the_doctor.chat_with_doctor(
        user_message=req.message,
        history=history_dicts,
        language=req.language,
    )
    return {
        "reply": reply,
        "language": req.language,
        "disclaimer": DEFAULT_DISCLAIMER,
    }


@app.post("/api/voice/transcribe")
async def voice_transcribe(
    file: UploadFile = File(...),
    language: str = Form("auto"),
) -> dict[str, Any]:
    raw_bytes = await file.read()
    if len(raw_bytes) < 256:
        raise HTTPException(status_code=400, detail="Audio file is empty or too short.")
    if len(raw_bytes) > MAX_AUDIO_BYTES:
        raise HTTPException(status_code=413, detail="Audio file exceeds the 25 MB limit.")

    suffix = Path(file.filename or "recording.webm").suffix.lower() or ".webm"
    tmp_path: str | None = None
    try:
        fd, tmp_path = tempfile.mkstemp(prefix="docappa_audio_", suffix=suffix)
        with os.fdopen(fd, "wb") as handle:
            handle.write(raw_bytes)

        lang_arg = None if (not language or language.lower() == "auto") else language
        text = transcribe_with_groq(
            stt_model="whisper-large-v3",
            audio_filepath=tmp_path,
            language=lang_arg,
        )
        return {"text": text, "language": language}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Voice transcription failed ({type(exc).__name__}). Please verify audio format and GROQ_API_KEY.",
        ) from exc
    finally:
        if tmp_path and os.path.isfile(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


@app.post("/api/voice/synthesize")
def voice_synthesize(req: SynthesizeRequest) -> Response:
    tmp_mp3: str | None = None
    try:
        tmp_mp3 = synthesize_speech(req.text, language=req.language, autoplay=False)
        if not tmp_mp3 or not os.path.isfile(tmp_mp3):
            raise HTTPException(status_code=400, detail="Unable to synthesize empty text.")
        audio_bytes = Path(tmp_mp3).read_bytes()
        return Response(
            content=audio_bytes,
            media_type="audio/mpeg",
            headers={"Cache-Control": "no-store"},
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Voice synthesis failed ({type(exc).__name__}).",
        ) from exc
    finally:
        if tmp_mp3 and os.path.isfile(tmp_mp3):
            try:
                os.unlink(tmp_mp3)
            except OSError:
                pass
