"""Configuration and exceptions for the local skin-condition classifier."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

DEFAULT_MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "skin_v1"

DEFAULT_CLASSES = [
    "Acne",
    "Eczema",
    "Psoriasis",
    "Seborrheic Dermatitis",
    "Tinea",
]
DEFAULT_DATA_LIMITED = ["Seborrheic Dermatitis", "Tinea"]
DEFAULT_DISCLAIMER = (
    "Educational research prototype only — NOT a clinically validated diagnosis. "
    "Consult a qualified dermatologist for medical evaluation."
)


class ModelNotConfiguredError(FileNotFoundError):
    """Raised when the trained local skin model artifacts are missing."""


class InvalidImageError(ValueError):
    """Raised when an input image cannot be decoded or fails basic validation."""


@dataclass(frozen=True)
class ClassifierConfig:
    model_dir: Path
    input_size: int
    temperature: float
    gate_min_skin_prob: float
    min_confidence: float
    min_margin: float
    max_entropy: float
    classes: tuple[str, ...]
    data_limited_classes: tuple[str, ...]
    disclaimer: str
    model_version: str = "scin_5class_v1"


def load_config(model_dir: str | Path | None = None) -> ClassifierConfig:
    """Load model_config.json and labels.json from model_dir."""
    mdir = Path(model_dir) if model_dir is not None else DEFAULT_MODEL_DIR
    cfg_path = mdir / "model_config.json"
    lbl_path = mdir / "labels.json"

    if not mdir.is_dir():
        raise ModelNotConfiguredError(
            f"Local skin model directory not found: {mdir}. "
            "Copy the trained artifacts from Google Drive (AI_Doctor_Assistant/models/skin_v1/)."
        )
    if not cfg_path.is_file() or not lbl_path.is_file():
        raise ModelNotConfiguredError(
            f"Missing model_config.json or labels.json in {mdir}."
        )

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    lbl = json.loads(lbl_path.read_text(encoding="utf-8"))
    th = cfg.get("thresholds", {})

    return ClassifierConfig(
        model_dir=mdir,
        input_size=int(cfg.get("input_size", 224)),
        temperature=float(cfg.get("temperature", 1.4873433687593491)),
        gate_min_skin_prob=float(th.get("gate_min_skin_prob", 0.4)),
        min_confidence=float(th.get("min_confidence", 0.4168)),
        min_margin=float(th.get("min_margin", 0.1)),
        max_entropy=float(th.get("max_entropy", 1.2229)),
        classes=tuple(lbl.get("classes", DEFAULT_CLASSES)),
        data_limited_classes=tuple(lbl.get("data_limited_classes", DEFAULT_DATA_LIMITED)),
        disclaimer=str(cfg.get("disclaimer", DEFAULT_DISCLAIMER)),
        model_version=str(cfg.get("model_version", "scin_5class_v1")),
    )
