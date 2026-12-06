"""Local skin-condition inference, temperature calibration, and abstention."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from .config import DEFAULT_DISCLAIMER, InvalidImageError, ModelNotConfiguredError
from .loader import LoadedArtifacts, load_artifacts
from .preprocess import validate_and_preprocess_image


@dataclass(frozen=True)
class SkinPrediction:
    skin_probability: float
    predicted_class: str | None
    confidence: float
    class_probabilities: dict[str, float]
    margin: float
    entropy: float
    decision: Literal["ACCEPT", "REJECT"]
    rejection_reason: str | None
    data_limited_warning: str | None = None
    disclaimer: str = DEFAULT_DISCLAIMER

    def to_dict(self) -> dict:
        return asdict(self)


def apply_temperature_to_probs(probs: np.ndarray, temperature: float) -> np.ndarray:
    """
    Apply temperature scaling to post-softmax probabilities:
        softmax(log(clip(probs)) / T)
    Never applies softmax directly to probabilities without log().
    """
    if temperature <= 0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    p = np.asarray(probs, dtype=np.float64).ravel()
    scaled_logits = np.log(np.clip(p, 1e-12, 1.0)) / float(temperature)
    scaled_logits -= np.max(scaled_logits)
    exp_z = np.exp(scaled_logits)
    return (exp_z / np.sum(exp_z)).astype(np.float64)


def evaluate_prediction(
    skin_prob: float,
    raw_probs: np.ndarray,
    artifacts: LoadedArtifacts,
) -> SkinPrediction:
    """Apply temperature scaling, margin/entropy checks, and ACCEPT/REJECT rules."""
    cfg = artifacts.config
    probs_cal = apply_temperature_to_probs(raw_probs, cfg.temperature)
    prob_map = {cls: float(probs_cal[i]) for i, cls in enumerate(cfg.classes)}

    order = np.argsort(probs_cal)[::-1]
    top_idx = int(order[0])
    top_cls = cfg.classes[top_idx]
    confidence = float(probs_cal[top_idx])
    second_prob = float(probs_cal[int(order[1])]) if len(order) > 1 else 0.0
    margin = confidence - second_prob
    entropy = float(-np.sum(probs_cal * np.log(np.clip(probs_cal, 1e-12, 1.0))))

    reason: str | None = None
    if skin_prob < cfg.gate_min_skin_prob:
        reason = f"Non-skin or unsupported image (skin_probability={skin_prob:.3f} < {cfg.gate_min_skin_prob})"
    elif confidence < cfg.min_confidence:
        reason = f"Low confidence ({confidence:.3f} < {cfg.min_confidence})"
    elif margin < cfg.min_margin:
        reason = f"Ambiguous top classes (margin={margin:.3f} < {cfg.min_margin})"
    elif entropy > cfg.max_entropy:
        reason = f"High uncertainty (entropy={entropy:.3f} > {cfg.max_entropy})"

    decision: Literal["ACCEPT", "REJECT"] = "ACCEPT" if reason is None else "REJECT"
    dl_warn = None
    if decision == "ACCEPT" and top_cls in cfg.data_limited_classes:
        dl_warn = f"'{top_cls}' is a data-limited class in training; treat with extra caution."

    return SkinPrediction(
        skin_probability=float(skin_prob),
        predicted_class=top_cls if decision == "ACCEPT" else None,
        confidence=confidence,
        class_probabilities=prob_map,
        margin=margin,
        entropy=entropy,
        decision=decision,
        rejection_reason=reason,
        data_limited_warning=dl_warn,
        disclaimer=cfg.disclaimer,
    )


def predict_skin_condition(
    image_path: str | Path,
    model_dir: str | Path | None = None,
) -> SkinPrediction:
    """
    Run local Skin Gate -> 5-Class Classifier -> Calibration & Abstention.
    Never calls Groq or any external vision API.
    """
    artifacts = load_artifacts(model_dir)
    try:
        x = validate_and_preprocess_image(image_path, input_size=artifacts.config.input_size)
    except InvalidImageError as exc:
        return SkinPrediction(
            skin_probability=0.0,
            predicted_class=None,
            confidence=0.0,
            class_probabilities={c: 0.0 for c in artifacts.config.classes},
            margin=0.0,
            entropy=0.0,
            decision="REJECT",
            rejection_reason=f"Invalid image: {exc}",
            disclaimer=artifacts.config.disclaimer,
        )

    skin_prob = float(np.asarray(artifacts.gate_runner.predict(x)).ravel()[0])
    raw_probs = np.asarray(artifacts.classifier_runner.predict(x)).ravel()
    return evaluate_prediction(skin_prob, raw_probs, artifacts)
