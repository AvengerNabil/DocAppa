"""Download required TFLite model artifacts when missing in cloud deployments."""

from __future__ import annotations

import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models" / "skin_v1"
REQUIRED_FILES = ("skin_gate.tflite", "skin_classifier.tflite")


def ensure_models(base_url: str | None = None) -> bool:
    """Ensure required .tflite files exist in models/skin_v1/. Returns True if ready."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    missing = [name for name in REQUIRED_FILES if not (MODEL_DIR / name).is_file()]
    if not missing:
        print("All required TFLite model files are already present.")
        return True

    url_base = (base_url or os.environ.get("MODEL_DOWNLOAD_BASE_URL") or "").strip().rstrip("/")
    if not url_base:
        print(
            f"Missing model files {missing} in {MODEL_DIR} and MODEL_DOWNLOAD_BASE_URL is not set.",
            file=sys.stderr,
        )
        return False

    for name in missing:
        target = MODEL_DIR / name
        tmp = MODEL_DIR / f".{name}.part"
        url = f"{url_base}/{name}"
        print(f"Downloading {name} from {url} ...")
        try:
            urllib.request.urlretrieve(url, tmp)
            if tmp.stat().st_size < 1024:
                raise RuntimeError(f"Downloaded {name} is unexpectedly small ({tmp.stat().st_size} bytes).")
            tmp.replace(target)
            print(f"Saved {target} ({target.stat().st_size} bytes).")
        except Exception as exc:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            print(f"Failed to download {name}: {exc}", file=sys.stderr)
            return False
    return True


if __name__ == "__main__":
    ok = ensure_models()
    sys.exit(0 if ok else 1)
