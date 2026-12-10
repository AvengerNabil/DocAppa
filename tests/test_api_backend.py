"""Phase F backend REST API tests for DocAppa FastAPI application."""

from __future__ import annotations

import io
import os
import sys
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.main import app  # noqa: E402
from skin_classifier import ModelNotConfiguredError  # noqa: E402


def run_all() -> None:
    with TestClient(app) as client:
        # 1) Health (GET + HEAD) & Model Info
        r_health = client.get("/health", headers={"Origin": "http://localhost:5173"})
        assert r_health.status_code == 200
        h = r_health.json()
        assert h["status"] == "ok" and h["model_loaded"] is True
        assert r_health.headers.get("access-control-allow-origin") == "http://localhost:5173"

        r_head = client.head("/health", headers={"Origin": "http://localhost:5173"})
        assert r_head.status_code == 200
        assert r_head.content == b""
        assert r_head.headers.get("access-control-allow-origin") == "http://localhost:5173"

        r_info = client.get("/api/model-info")
        assert r_info.status_code == 200
        info = r_info.json()
        assert info["config"]["winning_run"] == "ResNet50__focal_g2"
        assert len(info["labels"]["classes"]) == 5

        # 2) Real TFLite Skin Prediction (acne.jpg & skin_rash.jpg)
        with open(ROOT / "acne.jpg", "rb") as f:
            r_acne = client.post(
                "/api/skin/predict",
                files={"file": ("acne.jpg", f, "image/jpeg")},
            )
        assert r_acne.status_code == 200
        p_acne = r_acne.json()["prediction"]
        assert p_acne["decision"] == "ACCEPT" and p_acne["predicted_class"] == "Acne"

        with open(ROOT / "skin_rash.jpg", "rb") as f:
            r_rash = client.post(
                "/api/skin/predict",
                files={"file": ("skin_rash.jpg", f, "image/jpeg")},
            )
        assert r_rash.status_code == 200
        p_rash = r_rash.json()["prediction"]
        assert p_rash["decision"] == "ACCEPT" and p_rash["predicted_class"] == "Eczema"

        # 3) Rejection on non-skin image
        buf = io.BytesIO()
        Image.new("RGB", (224, 224), (20, 80, 220)).save(buf, format="PNG")
        buf.seek(0)
        r_blue = client.post(
            "/api/skin/predict",
            files={"file": ("blue.png", buf, "image/png")},
        )
        assert r_blue.status_code == 200
        p_blue = r_blue.json()["prediction"]
        assert p_blue["decision"] == "REJECT" and p_blue["predicted_class"] is None

        # 4) Validation errors (bad extension, empty file)
        r_bad_ext = client.post(
            "/api/skin/predict",
            files={"file": ("notes.txt", b"hello", "text/plain")},
        )
        assert r_bad_ext.status_code == 400

        r_empty = client.post(
            "/api/skin/predict",
            files={"file": ("empty.jpg", b"", "image/jpeg")},
        )
        assert r_empty.status_code == 400

        # 5) Missing model behavior -> HTTP 503 (never invent a prediction)
        with patch("backend.main.predict_skin_condition", side_effect=ModelNotConfiguredError("Models missing")):
            with open(ROOT / "acne.jpg", "rb") as f:
                r_missing = client.post(
                    "/api/skin/predict",
                    files={"file": ("acne.jpg", f, "image/jpeg")},
                )
            assert r_missing.status_code == 503
            assert "Models missing" in r_missing.json()["detail"]

        # 6) Independent Chat & Voice endpoints (when GROQ_API_KEY is set)
        if os.environ.get("GROQ_API_KEY"):
            r_chat = client.post(
                "/api/chat",
                json={"message": "What are general gentle skin care tips for mild dryness?", "language": "en"},
            )
            assert r_chat.status_code == 200 and len(r_chat.json()["reply"]) > 20

            with open(ROOT / "patient_voice_test.mp3", "rb") as af:
                r_stt = client.post(
                    "/api/voice/transcribe",
                    files={"file": ("patient_voice_test.mp3", af, "audio/mpeg")},
                    data={"language": "en"},
                )
            assert r_stt.status_code == 200 and len(r_stt.json()["text"]) > 5

        r_tts = client.post(
            "/api/voice/synthesize",
            json={"text": "ত্বক পরিষ্কার রাখুন এবং চর্মরোগ বিশেষজ্ঞের পরামর্শ নিন।", "language": "bn"},
        )
        assert r_tts.status_code == 200
        assert r_tts.headers["content-type"].startswith("audio/mpeg")
        assert len(r_tts.content) > 1000

    print("ALL FASTAPI BACKEND TESTS PASSED")


if __name__ == "__main__":
    run_all()
