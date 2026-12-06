"""Image validation and preprocessing matching Phase 3 training exactly.

CRITICAL: Both skin_gate and skin_classifier embed their own backbone
preprocessing (MobileNetV3 / ResNet50 Caffe). Never divide by 255 or apply
external preprocessing here; output must remain RGB float32 in [0.0, 255.0].
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .config import InvalidImageError


def validate_and_preprocess_image(image_path: str | Path, input_size: int = 224) -> np.ndarray:
    """
    Validate an image file, apply EXIF orientation, convert to RGB, resize to
    (input_size, input_size) with bilinear resampling, and return a float32
    batch tensor of shape (1, input_size, input_size, 3) in [0.0, 255.0].
    """
    if not image_path:
        raise InvalidImageError("No image path provided.")
    p = Path(image_path)
    if not p.is_file():
        raise InvalidImageError(f"Image file does not exist: {p}")
    if p.stat().st_size == 0:
        raise InvalidImageError(f"Image file is empty (0 bytes): {p}")

    try:
        with Image.open(p) as im:
            im.verify()
        with Image.open(p) as im:
            im.load()
            fixed = ImageOps.exif_transpose(im)
            if fixed.mode in ("RGBA", "LA", "P"):
                bg = Image.new("RGB", fixed.size, (255, 255, 255))
                rgba = fixed.convert("RGBA")
                bg.paste(rgba, mask=rgba.split()[-1])
                rgb = bg
            else:
                rgb = fixed.convert("RGB")
            resized = rgb.resize((input_size, input_size), Image.Resampling.BILINEAR)
            arr = np.asarray(resized, dtype=np.float32)
    except InvalidImageError:
        raise
    except Exception as exc:
        raise InvalidImageError(f"Unable to decode image '{p.name}': {exc}") from exc

    if arr.shape != (input_size, input_size, 3):
        raise InvalidImageError(f"Unexpected tensor shape {arr.shape}")
    return arr[None, ...]
