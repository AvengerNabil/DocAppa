import os
import platform
import re
import subprocess
import tempfile

try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv(*args, **kwargs):
        return False

load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), ".env"))


def _ensure_parent_directory(output_filepath):
    parent_directory = os.path.dirname(output_filepath)
    if parent_directory:
        os.makedirs(parent_directory, exist_ok=True)


def _play_audio(output_filepath):
    if not os.path.exists(output_filepath):
        return

    os_name = platform.system()
    try:
        if os_name == "Darwin":
            subprocess.run(["afplay", output_filepath], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        elif os_name == "Windows":
            subprocess.run(
                ["powershell", "-c", f'(New-Object Media.SoundPlayer "{output_filepath}").PlaySync();'],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        elif os_name == "Linux":
            subprocess.run(["aplay", output_filepath], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            raise OSError("Unsupported operating system")
    except Exception as e:
        print(f"An error occurred while trying to play the audio: {e}")


def _resolve_tts_language(input_text: str, language: str = "auto") -> str:
    if language and language.lower() not in ("auto", "detect"):
        return "bn" if (language.lower().startswith("bn") or "বাংলা" in language) else "en"
    if re.search(r"[\u0980-\u09FF]", input_text or ""):
        return "bn"
    return "en"


def _clean_tts_text(input_text: str) -> str:
    """Strip markdown tables, headings, and formatting for natural speech synthesis."""
    txt = str(input_text or "").strip()
    # Drop markdown table separator rows like |---|---|
    txt = re.sub(r"(?m)^\s*\|?(?:\s*:?-{2,}:?\s*\|)+\s*:?-{2,}:?\s*\|?\s*$", " ", txt)
    # Replace table pipes with natural pauses
    txt = re.sub(r"\s*\|\s*", ", ", txt)
    # Strip horizontal rules, headings, bullets, and inline markdown symbols
    txt = re.sub(r"(?m)^\s*[-*_]{3,}\s*$", " ", txt)
    txt = re.sub(r"(?m)^\s*#{1,6}\s*", "", txt)
    txt = re.sub(r"(?m)^\s*[-*•]\s+", "", txt)
    txt = re.sub(r"[`*_>#]+", "", txt)
    txt = re.sub(r"https?://\S+", "", txt)
    txt = re.sub(r"\s*([।.!?])\s*", r"\1 ", txt)
    txt = re.sub(r"(?:,\s*){2,}", ", ", txt)
    txt = re.sub(r"\s+", " ", txt).strip(" ,")
    return txt


def text_to_speech_with_edge_tts(input_text, output_filepath=None, language="auto", autoplay=False):
    """Synthesize natural neural speech using edge-tts, falling back to gTTS on error."""
    cleaned = _clean_tts_text(input_text)
    if not cleaned:
        return None
    try:
        import asyncio
        import edge_tts
    except Exception:
        return text_to_speech_with_gtts(cleaned, output_filepath, language=language, autoplay=autoplay)

    lang = _resolve_tts_language(cleaned, language)
    voice = "bn-BD-NabilaNeural" if lang == "bn" else "en-US-JennyNeural"
    if not output_filepath:
        fd, output_filepath = tempfile.mkstemp(prefix="doctor_tts_", suffix=".mp3")
        os.close(fd)
    _ensure_parent_directory(output_filepath)

    async def _run() -> None:
        comm = edge_tts.Communicate(cleaned, voice=voice)
        await comm.save(output_filepath)

    try:
        try:
            asyncio.run(_run())
        except RuntimeError:
            loop = asyncio.new_event_loop()
            try:
                loop.run_until_complete(_run())
            finally:
                loop.close()
        if not os.path.isfile(output_filepath) or os.path.getsize(output_filepath) < 256:
            raise RuntimeError("edge-tts produced empty audio")
    except Exception:
        return text_to_speech_with_gtts(cleaned, output_filepath, language=language, autoplay=autoplay)

    if autoplay:
        _play_audio(output_filepath)
    return output_filepath


def synthesize_speech(input_text, output_filepath=None, language="auto", autoplay=False):
    """Primary TTS entry point: neural edge-tts with automatic gTTS fallback."""
    return text_to_speech_with_edge_tts(
        input_text,
        output_filepath=output_filepath,
        language=language,
        autoplay=autoplay,
    )


def text_to_speech_with_gtts(input_text, output_filepath=None, language="auto", autoplay=False):
    from gtts import gTTS

    cleaned = _clean_tts_text(input_text)
    if not cleaned:
        return None
    lang = _resolve_tts_language(cleaned, language)
    if not output_filepath:
        fd, output_filepath = tempfile.mkstemp(prefix="doctor_tts_", suffix=".mp3")
        os.close(fd)
    _ensure_parent_directory(output_filepath)
    audioobj = gTTS(text=cleaned, lang=lang, slow=False)
    audioobj.save(output_filepath)
    if autoplay:
        _play_audio(output_filepath)
    return output_filepath


def text_to_speech_with_elevenlabs(input_text, output_filepath=None, language="auto", autoplay=False):
    try:
        from elevenlabs.client import ElevenLabs
    except Exception:
        return text_to_speech_with_gtts(input_text, output_filepath, language=language, autoplay=autoplay)

    api_key = os.environ.get("ELEVEN_API_KEY")
    if not api_key:
        return text_to_speech_with_gtts(input_text, output_filepath, language=language, autoplay=autoplay)

    if not output_filepath:
        fd, output_filepath = tempfile.mkstemp(prefix="doctor_tts_", suffix=".mp3")
        os.close(fd)
    _ensure_parent_directory(output_filepath)
    client = ElevenLabs(api_key=api_key)
    try:
        audio = client.generate(text=input_text, voice="Aria", output_format="mp3_22050_32", model="eleven_turbo_v2")
        client.save(audio, output_filepath)
    except AttributeError:
        return text_to_speech_with_gtts(input_text, output_filepath, language=language, autoplay=autoplay)

    if autoplay:
        _play_audio(output_filepath)
    return output_filepath
