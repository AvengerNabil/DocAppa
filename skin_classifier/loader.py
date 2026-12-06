"""Safe model loading for the local skin gate and 5-class classifier.

Prefers the verified TFLite models (graph-compiled, no Lambda deserialization).
Keras loading (with safe_mode=False for the trusted Lambda preprocessing layer)
is provided separately for parity checks.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from .config import ClassifierConfig, ModelNotConfiguredError, load_config


class _TFLiteRunner:
    """Minimal thread-safe wrapper around a single TFLite Interpreter."""

    def __init__(self, model_path: Path) -> None:
        try:
            from ai_edge_litert.interpreter import Interpreter  # lightweight (~15 MB)
        except ImportError:
            import tensorflow as tf

            Interpreter = tf.lite.Interpreter

        self._interp = Interpreter(model_path=str(model_path))
        self._interp.allocate_tensors()
        self._in_det = self._interp.get_input_details()[0]
        self._out_det = self._interp.get_output_details()[0]

    @property
    def input_shape(self) -> tuple[int, ...]:
        return tuple(int(x) for x in self._in_det["shape"])

    @property
    def input_dtype(self) -> np.dtype:
        return np.dtype(self._in_det["dtype"])

    def predict(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=self.input_dtype)
        self._interp.set_tensor(self._in_det["index"], arr)
        self._interp.invoke()
        return np.asarray(self._interp.get_tensor(self._out_det["index"]), dtype=np.float32)


@dataclass
class LoadedArtifacts:
    config: ClassifierConfig
    gate_runner: Any
    classifier_runner: Any
    backend: str = "tflite"


@lru_cache(maxsize=4)
def _load_cached(model_dir_str: str) -> LoadedArtifacts:
    cfg = load_config(model_dir_str)
    gate_tfl = cfg.model_dir / "skin_gate.tflite"
    cls_tfl = cfg.model_dir / "skin_classifier.tflite"

    if not gate_tfl.is_file() or not cls_tfl.is_file():
        raise ModelNotConfiguredError(
            f"Missing skin_gate.tflite or skin_classifier.tflite in {cfg.model_dir}. "
            "Copy all trained Phase 3 artifacts from Google Drive."
        )

    return LoadedArtifacts(
        config=cfg,
        gate_runner=_TFLiteRunner(gate_tfl),
        classifier_runner=_TFLiteRunner(cls_tfl),
        backend="tflite",
    )


def load_artifacts(model_dir: str | Path | None = None) -> LoadedArtifacts:
    """Load and cache the TFLite gate + classifier models and configuration."""
    cfg = load_config(model_dir)
    return _load_cached(str(cfg.model_dir.resolve()))


def load_keras_models(model_dir: str | Path | None = None) -> tuple[Any, Any]:
    """
    Load the trusted local .keras artifacts for parity verification.
    Uses safe_mode=False ONLY for the trusted local skin_classifier.keras
    (which embeds Lambda(resnet50.preprocess_input)).
    """
    import tensorflow as tf

    cfg = load_config(model_dir)
    gate_k = cfg.model_dir / "skin_gate.keras"
    cls_k = cfg.model_dir / "skin_classifier.keras"
    if not gate_k.is_file() or not cls_k.is_file():
        raise ModelNotConfiguredError(
            f"Missing skin_gate.keras or skin_classifier.keras in {cfg.model_dir}."
        )
    gate_m = tf.keras.models.load_model(gate_k, safe_mode=False, compile=False)
    cls_m = tf.keras.models.load_model(cls_k, safe_mode=False, compile=False)
    return gate_m, cls_m
