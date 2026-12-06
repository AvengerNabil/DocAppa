"""Phase D end-to-end verification tests for the unified multimodal consultation app."""

from __future__ import annotations

import os
import socket
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import brain_of_the_doctor  # noqa: E402
import gradio_app  # noqa: E402
from voice_of_the_doctor import _clean_tts_text, _resolve_tts_language  # noqa: E402
from voice_of_the_patient import (  # noqa: E402
    WHISPER_BILINGUAL_PROMPT,
    WHISPER_BN_PROMPT,
    WHISPER_EN_PROMPT,
    _prepare_whisper_audio,
    _select_whisper_prompt,
    transcribe_with_groq,
)


def _cleanup(path: str | None) -> None:
    if path and os.path.isfile(path):
        try:
            os.unlink(path)
        except OSError:
            pass


def test_external_vision_disabled() -> None:
    try:
        brain_of_the_doctor.analyze_image_with_query("q", "m", "acne.jpg")
        raise AssertionError("Expected RuntimeError when calling disabled analyze_image_with_query")
    except RuntimeError:
        pass


def test_image_preview_and_invalid_inputs() -> None:
    assert "acne.jpg" in gradio_app.on_image_change(str(ROOT / "acne.jpg"))
    assert "Supported: JPG" in gradio_app.on_image_change(None)

    # Missing image / missing symptoms validation
    out0 = gradio_app.handle_analyze_condition(None, "", "English")
    assert "Please provide" in out0[2]

    # Missing audio transcription & tiny/corrupt audio
    txt, st = gradio_app.handle_transcribe_voice(None, "existing", "English")
    assert txt == "existing" and "Please record or upload audio" in st
    with tempfile.TemporaryDirectory() as td:
        tiny_wav = Path(td) / "tiny.wav"
        tiny_wav.write_bytes(b"0" * 50)
        txt2, st2 = gradio_app.handle_transcribe_voice(str(tiny_wav), "keep", "English")
        assert txt2 == "keep" and "unavailable" in st2.lower()

    # Audio 16 kHz mono preprocessing check on existing patient_voice_test.mp3
    wav_tmp, is_tmp, dur = _prepare_whisper_audio(str(ROOT / "patient_voice_test.mp3"))
    assert os.path.isfile(wav_tmp) and (dur is None or dur > 0.5)
    if is_tmp:
        _cleanup(wav_tmp)

    # TTS markdown cleanup preserves Bangla danda
    assert _clean_tts_text("**সম্ভাব্য সমস্যা:** একজিমা।") == "সম্ভাব্য সমস্যা: একজিমা।"

    # Corrupt image handled gracefully
    with tempfile.TemporaryDirectory() as td:
        bad = Path(td) / "corrupt.jpg"
        bad.write_bytes(b"not-an-image")
        res = gradio_app.handle_analyze_condition(str(bad), "itching", "English")
        assert "REJECT" in res[3] and "Invalid image" in res[3]
        _cleanup(res[9])


def test_skin_analysis_without_groq_or_network() -> None:
    def _no_net(*a, **kw):
        raise OSError("Network disabled")

    with patch.dict(os.environ, {"GROQ_API_KEY": ""}, clear=False), \
         patch.object(socket, "create_connection", side_effect=_no_net):
        res = gradio_app.handle_analyze_condition(
            str(ROOT / "acne.jpg"), "Small bumps on cheek for 4 days", "English"
        )
        assert "ACCEPT" in res[3] and "Acne" in res[3]
        assert len(res[4]) == 5 and abs(sum(res[4].values()) - 1.0) < 1e-2
        assert "GROQ_API_KEY is missing" in res[5]
        _cleanup(res[9])


def test_rejected_image_never_overridden() -> None:
    with tempfile.TemporaryDirectory() as td:
        blue = Path(td) / "blue_card.png"
        Image.new("RGB", (224, 224), (20, 80, 220)).save(blue)
        res = gradio_app.handle_analyze_condition(str(blue), "Red itchy skin on arm", "English")
        assert "REJECT" in res[3] and "no disease selected" in res[3]
        assert len(res[4]) == 5
        _cleanup(res[9])


def test_real_end_to_end_english_bangla_and_voice() -> None:
    assert os.environ.get("GROQ_API_KEY"), "GROQ_API_KEY required in .env for real API tests"

    # 1) Real Whisper STT on patient_voice_test.mp3 -> editable symptom box
    tr_txt, tr_st = gradio_app.handle_transcribe_voice(
        str(ROOT / "patient_voice_test.mp3"), "", "Auto (বাংলা / English)"
    )
    assert len(tr_txt) > 0 and "Voice transcribed" in tr_st

    # 2) Real English consultation (acne.jpg + English symptoms + Groq LLM + gTTS EN)
    res_en = gradio_app.handle_analyze_condition(
        str(ROOT / "acne.jpg"), "Red bumps on face for one week, mild soreness.", "English"
    )
    assert "ACCEPT" in res_en[3] and "Acne" in res_en[3]
    assert "Consultation complete" in res_en[2]
    assert len(res_en[6]) > 30 and len(res_en[7]) > 30
    assert res_en[9] and os.path.isfile(res_en[9]) and os.path.getsize(res_en[9]) > 1000
    _cleanup(res_en[9])

    # 3) Real Bangla consultation (skin_rash.jpg + Bangla symptoms + Groq LLM + gTTS BN)
    res_bn = gradio_app.handle_analyze_condition(
        str(ROOT / "skin_rash.jpg"), "আমার হাতে কয়েকদিন ধরে চুলকানি ও লালচে দাগ হয়েছে।", "বাংলা (Bangla)"
    )
    assert "ACCEPT" in res_bn[3] and "Eczema" in res_bn[3]
    assert "Consultation complete" in res_bn[2]
    assert any("\u0980" <= ch <= "\u09FF" for ch in res_bn[8]), "Expected Bangla spoken response"
    bn_all = f"{res_bn[5]}\n{res_bn[6]}\n{res_bn[7]}"
    for heading in ("সম্ভাব্য সমস্যা", "ছবির বিশ্লেষণ", "কী কী করণীয়"):
        assert heading in bn_all, f"Missing Bengali section heading: {heading}"
    assert _resolve_tts_language(res_bn[8], "বাংলা (Bangla)") == "bn"
    assert res_bn[9] and os.path.isfile(res_bn[9]) and os.path.getsize(res_bn[9]) > 1000
    print("OBSERVED_BANGLA_SPOKEN:", res_bn[8])

    # 4) Regenerate voice button
    regen_mp3, regen_st = gradio_app.handle_regenerate_voice(res_bn[8], "বাংলা (Bangla)")
    assert regen_mp3 and os.path.isfile(regen_mp3) and "regenerated" in regen_st
    _cleanup(res_bn[9])
    _cleanup(regen_mp3)


def test_gradio_blocks_build() -> None:
    demo = gradio_app.build_app()
    assert demo is not None


def test_bangla_stt_prompt_and_roundtrip() -> None:
    # 1) Language-matched Whisper prompts (no English bias in pure Bangla mode)
    lang_bn, prompt_bn = _select_whisper_prompt("বাংলা (Bangla)")
    assert lang_bn == "bn" and prompt_bn == WHISPER_BN_PROMPT
    assert not any("a" <= c.lower() <= "z" for c in prompt_bn), "Bangla prompt must not contain English words"

    lang_en, prompt_en = _select_whisper_prompt("English")
    assert lang_en == "en" and prompt_en == WHISPER_EN_PROMPT
    assert not any("\u0980" <= c <= "\u09FF" for c in prompt_en)

    lang_auto, prompt_auto = _select_whisper_prompt("Auto (বাংলা / English)")
    assert lang_auto is None and prompt_auto == WHISPER_BILINGUAL_PROMPT

    # 2) Corrupt / short audio rejection
    with tempfile.TemporaryDirectory() as td:
        corrupt = Path(td) / "corrupt.mp3"
        corrupt.write_bytes(b"not-valid-audio-data" * 30)
        try:
            _prepare_whisper_audio(str(corrupt))
            raise AssertionError("Expected ValueError for corrupt audio")
        except ValueError:
            pass

        # 3) gTTS-synthesized Bangla round-trip transcription (note: synthetic voice, not human speech)
        from gtts import gTTS

        bn_mp3 = Path(td) / "bn_sample.mp3"
        sample_bn = "আমার হাতে তিন দিন ধরে চুলকানি ও লাল দাগ হয়েছে।"
        gTTS(text=sample_bn, lang="bn", slow=False).save(str(bn_mp3))
        transcript_bn = transcribe_with_groq("whisper-large-v3", str(bn_mp3), language="bn")
        print("OBSERVED_GTTS_BANGLA_TRANSCRIPT:", transcript_bn)
        assert any("\u0980" <= ch <= "\u09FF" for ch in transcript_bn), "Expected Bengali script in transcript"


if __name__ == "__main__":
    test_external_vision_disabled()
    test_image_preview_and_invalid_inputs()
    test_skin_analysis_without_groq_or_network()
    test_rejected_image_never_overridden()
    test_real_end_to_end_english_bangla_and_voice()
    test_bangla_stt_prompt_and_roundtrip()
    test_gradio_blocks_build()
    print("ALL PHASE G INTEGRATION TESTS PASSED")
