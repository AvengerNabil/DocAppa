"""Verification tests for the local skin_classifier package."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from skin_classifier import (  # noqa: E402
    InvalidImageError,
    ModelNotConfiguredError,
    load_artifacts,
    predict_skin_condition,
    validate_and_preprocess_image,
)
from skin_classifier.config import ClassifierConfig, DEFAULT_CLASSES, DEFAULT_DATA_LIMITED, DEFAULT_DISCLAIMER  # noqa: E402
from skin_classifier.loader import LoadedArtifacts, load_keras_models  # noqa: E402
from skin_classifier.predictor import apply_temperature_to_probs, evaluate_prediction  # noqa: E402

MODEL_DIR = ROOT / "models" / "skin_v1"
REQUIRED_ARTIFACTS = [
    "skin_classifier.keras",
    "skin_gate.keras",
    "skin_classifier.tflite",
    "skin_gate.tflite",
    "labels.json",
    "model_config.json",
    "phase3_evaluation_report.json",
]


def test_no_external_vision_apis() -> None:
    for mod in ("groq", "openai", "google.generativeai", "requests"):
        assert mod not in sys.modules, f"External API module '{mod}' should not be imported!"


def test_missing_model_raises() -> None:
    with tempfile.TemporaryDirectory() as td:
        try:
            load_artifacts(Path(td) / "nonexistent")
            raise AssertionError("Expected ModelNotConfiguredError")
        except ModelNotConfiguredError:
            pass


def test_preprocessing_and_invalid_images() -> None:
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        # Valid RGB image: pixel range must stay in [0, 255]
        rgb_p = td_p / "ok.jpg"
        Image.new("RGB", (320, 240), (200, 120, 80)).save(rgb_p)
        x = validate_and_preprocess_image(rgb_p, 224)
        assert x.shape == (1, 224, 224, 3) and x.dtype == np.float32
        assert x.max() > 1.0, "Pixels appear normalized to [0, 1]; must stay [0, 255]!"

        # RGBA PNG
        rgba_p = td_p / "rgba.png"
        Image.new("RGBA", (100, 100), (150, 100, 50, 128)).save(rgba_p)
        assert validate_and_preprocess_image(rgba_p, 224).shape == (1, 224, 224, 3)

        # Empty & corrupt & missing
        empty_p = td_p / "empty.jpg"
        empty_p.write_bytes(b"")
        bad_p = td_p / "bad.jpg"
        bad_p.write_bytes(b"not an image")
        for p in (empty_p, bad_p, td_p / "missing.jpg"):
            try:
                validate_and_preprocess_image(p, 224)
                raise AssertionError(f"Expected InvalidImageError for {p}")
            except InvalidImageError:
                pass


def test_temperature_and_rejection_rules() -> None:
    T = 1.4873433687593491
    p_cal = apply_temperature_to_probs(np.array([0.80, 0.10, 0.05, 0.03, 0.02]), T)
    assert abs(float(p_cal.sum()) - 1.0) < 1e-6

    cfg = ClassifierConfig(
        model_dir=MODEL_DIR, input_size=224, temperature=T,
        gate_min_skin_prob=0.4, min_confidence=0.4168, min_margin=0.1, max_entropy=1.2229,
        classes=tuple(DEFAULT_CLASSES), data_limited_classes=tuple(DEFAULT_DATA_LIMITED),
        disclaimer=DEFAULT_DISCLAIMER,
    )
    art = LoadedArtifacts(config=cfg, gate_runner=None, classifier_runner=None)

    # 1) Gate reject
    r1 = evaluate_prediction(0.25, np.array([0.90, 0.05, 0.02, 0.02, 0.01]), art)
    assert r1.decision == "REJECT" and "Non-skin" in (r1.rejection_reason or "")
    # 2) Low confidence reject
    r2 = evaluate_prediction(0.90, np.array([0.35, 0.20, 0.15, 0.15, 0.15]), art)
    assert r2.decision == "REJECT" and "Low confidence" in (r2.rejection_reason or "")
    # 3) Low margin reject
    r3 = evaluate_prediction(0.90, np.array([0.48, 0.45, 0.03, 0.02, 0.02]), art)
    assert r3.decision == "REJECT" and "Ambiguous" in (r3.rejection_reason or "")
    # 4) Accept + data-limited warning (Tinea = index 4)
    r4 = evaluate_prediction(0.92, np.array([0.02, 0.03, 0.03, 0.02, 0.90]), art)
    assert r4.decision == "ACCEPT" and r4.predicted_class == "Tinea" and r4.data_limited_warning is not None


def test_real_models_if_present() -> None:
    tflite_req = ["skin_classifier.tflite", "skin_gate.tflite", "labels.json", "model_config.json"]
    missing = [f for f in tflite_req if not (MODEL_DIR / f).is_file()]
    if missing:
        print(f"REAL MODEL TESTS SKIPPED — missing in {MODEL_DIR}: {missing}")
        return

    art = load_artifacts(MODEL_DIR)
    assert art.gate_runner.input_shape == (1, 224, 224, 3) and art.gate_runner.input_dtype == np.float32
    assert art.classifier_runner.input_shape == (1, 224, 224, 3) and art.classifier_runner.input_dtype == np.float32
    print(f"TFLite loaded OK (gate={art.gate_runner.input_shape}, classifier={art.classifier_runner.input_shape})")

    has_tf = importlib.util.find_spec("tensorflow") is not None
    gate_k, cls_k = load_keras_models(MODEL_DIR) if has_tf else (None, None)
    if not has_tf:
        print("OPTIONAL .keras PARITY TEST SKIPPED: tensorflow is not installed in this environment.")

    sample_imgs = [p for p in (ROOT / "acne.jpg", ROOT / "skin_rash.jpg") if p.is_file()]
    assert sample_imgs, "No local sample test images (acne.jpg / skin_rash.jpg) found."
    for img_p in sample_imgs:
        x = validate_and_preprocess_image(img_p, 224)
        g_tfl = art.gate_runner.predict(x)
        c_tfl = art.classifier_runner.predict(x)
        assert c_tfl.shape == (1, len(art.config.classes))

        parity_str = "keras=SKIPPED"
        if has_tf and gate_k is not None and cls_k is not None:
            g_diff = float(np.max(np.abs(g_tfl - gate_k.predict(x, verbose=0))))
            c_diff = float(np.max(np.abs(c_tfl - cls_k.predict(x, verbose=0))))
            assert g_diff <= 1e-3, f"Gate TFLite/Keras diff {g_diff} > 1e-3"
            assert c_diff <= 1e-3, f"Classifier TFLite/Keras diff {c_diff} > 1e-3"
            parity_str = f"parity=(gate:{g_diff:.2e}, cls:{c_diff:.2e})"

        pred = predict_skin_condition(img_p, MODEL_DIR)
        assert abs(sum(pred.class_probabilities.values()) - 1.0) < 1e-5
        assert pred.decision in ("ACCEPT", "REJECT")
        print(
            f"REAL TFLITE INFERENCE {img_p.name}: decision={pred.decision}, skin_p={pred.skin_probability:.3f}, "
            f"cls={pred.predicted_class}, conf={pred.confidence:.3f}, margin={pred.margin:.3f}, "
            f"ent={pred.entropy:.3f}, reason={pred.rejection_reason}, {parity_str}"
        )


if __name__ == "__main__":
    test_no_external_vision_apis()
    test_missing_model_raises()
    test_preprocessing_and_invalid_images()
    test_temperature_and_rejection_rules()
    test_real_models_if_present()
    print("UNIT TESTS PASSED")
