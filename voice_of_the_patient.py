import logging
import os
import shutil
import subprocess
import tempfile
import wave
from io import BytesIO
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv(*args, **kwargs):
        return False

load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), ".env"))

try:
    import speech_recognition as sr
except ModuleNotFoundError:
    sr = None

try:
    from pydub import AudioSegment
except ImportError:
    AudioSegment = None

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


def record_audio(file_path, timeout=20, phrase_time_limit=None):
    if sr is None or AudioSegment is None:
        logging.error("speech_recognition or pydub is not installed.")
        return None

    recognizer = sr.Recognizer()

    try:
        with sr.Microphone() as source:
            logging.info("Adjusting for ambient noise...")
            recognizer.adjust_for_ambient_noise(source, duration=1)
            logging.info("Start speaking now...")

            audio_data = recognizer.listen(source, timeout=timeout, phrase_time_limit=phrase_time_limit)
            logging.info("Recording complete.")

            wav_data = audio_data.get_wav_data()
            audio_segment = AudioSegment.from_wav(BytesIO(wav_data))
            audio_segment.export(file_path, format="mp3", bitrate="128k")
            logging.info(f"Audio saved to {file_path}")
            return file_path

    except Exception as e:
        logging.error(f"An error occurred: {e}")
        return None


GROQ_API_KEY = os.environ.get("GROQ_API_KEY")


WHISPER_BN_PROMPT = (
    "ত্বকের সমস্যা, চুলকানি, লাল দাগ, র‍্যাশ, ব্রণ, একজিমা, সোরিয়াসিস, দাদ, এলার্জি, ফুসকুড়ি, শুষ্ক ত্বক, জ্বালাপোড়া।"
)
WHISPER_EN_PROMPT = (
    "Skin rash, itching, redness, acne, eczema, psoriasis, tinea, ringworm, seborrheic dermatitis, dryness, burning."
)
WHISPER_BILINGUAL_PROMPT = f"{WHISPER_BN_PROMPT} {WHISPER_EN_PROMPT}"


def _select_whisper_prompt(language: str | None) -> tuple[str | None, str]:
    """Return normalized Whisper language code ('bn', 'en', or None) and matching prompt."""
    if not language:
        return None, WHISPER_BILINGUAL_PROMPT
    low = language.strip().lower()
    if low in ("", "auto", "detect") or low.startswith("auto"):
        return None, WHISPER_BILINGUAL_PROMPT
    if "bn" in low or "বাংলা" in language or "bangla" in low or "bengali" in low:
        return "bn", WHISPER_BN_PROMPT
    return "en", WHISPER_EN_PROMPT


def _inspect_wav_audio(wav_path: str) -> tuple[int, int, int, float, float]:
    """Inspect a PCM WAV file for channels, sample rate, sample width, duration, and peak level."""
    from array import array

    with wave.open(wav_path, "rb") as wf:
        channels = wf.getnchannels()
        rate = wf.getframerate() or 16000
        sampwidth = wf.getsampwidth()
        frames = wf.getnframes()
        dur = frames / float(rate)
        raw = wf.readframes(frames)

    peak = 0.0
    if sampwidth == 2 and raw:
        samples = array("h")
        samples.frombytes(raw[: len(raw) - (len(raw) % 2)])
        if samples:
            peak = max(abs(min(samples)), abs(max(samples))) / 32768.0
    return channels, rate, sampwidth, dur, peak


def _prepare_whisper_audio(audio_filepath: str) -> tuple[str, bool, float | None]:
    """
    Convert input audio to 16 kHz mono PCM WAV via ffmpeg (preserving original).
    Inspects channels, sample rate, duration, and clipping; rejects empty/short/corrupt clips.
    Returns (path_to_send, is_temp, duration_seconds).
    """
    src = Path(audio_filepath)
    if not src.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_filepath}")
    if src.stat().st_size < 256:
        raise ValueError("Audio file is empty or too small. Please record or upload a valid audio clip.")

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        if src.suffix.lower() == ".wav":
            try:
                ch, rate, _, dur, peak = _inspect_wav_audio(str(src))
                logging.info("Audio stats (direct WAV): ch=%d rate=%d dur=%.2fs peak=%.3f", ch, rate, dur, peak)
                if peak >= 0.999:
                    logging.warning("Audio clipping detected (peak=%.3f) in %s", peak, src.name)
                if dur < 0.35:
                    raise ValueError("Recording is too short (under 0.4 seconds). Please speak clearly and try again.")
                return str(src), False, dur
            except ValueError:
                raise
            except Exception as exc:
                raise ValueError("Unsupported or corrupted WAV audio file.") from exc
        return str(src), False, None

    fd, tmp_wav = tempfile.mkstemp(prefix="whisper_16k_", suffix=".wav")
    os.close(fd)
    cmd = [
        ffmpeg_bin, "-y", "-i", str(src),
        "-ac", "1", "-ar", "16000", "-sample_fmt", "s16",
        "-af", "highpass=f=80,lowpass=f=7600",
        tmp_wav,
    ]
    proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    if proc.returncode != 0 or not os.path.isfile(tmp_wav) or os.path.getsize(tmp_wav) < 1024:
        try:
            os.unlink(tmp_wav)
        except OSError:
            pass
        raise ValueError("Unsupported or corrupted audio file. Please record or upload a valid audio clip.")

    try:
        ch, rate, _, dur, peak = _inspect_wav_audio(tmp_wav)
        logging.info("Audio stats (normalized WAV): ch=%d rate=%d dur=%.2fs peak=%.3f", ch, rate, dur, peak)
        if peak >= 0.999:
            logging.warning("Audio clipping detected (peak=%.3f) in %s", peak, src.name)
    except Exception:
        dur = None

    if dur is not None and dur < 0.35:
        try:
            os.unlink(tmp_wav)
        except OSError:
            pass
        raise ValueError("Recording is too short (under 0.4 seconds). Please speak clearly and try again.")

    return tmp_wav, True, dur


def transcribe_with_groq(stt_model, audio_filepath, GROQ_API_KEY=None, language=None):
    """
    Transcribe audio with Groq Whisper (whisper-large-v3).
    Normalizes to 16 kHz mono WAV when ffmpeg is available while preserving the original file.
    Supports auto-detect (None/'auto'), 'en', or 'bn' with language-matched prompts.
    """
    if not audio_filepath:
        raise ValueError("No audio file provided for transcription.")
    api_key = GROQ_API_KEY or os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not configured. Add it to .env for voice transcription.")

    from groq import Groq

    send_path, is_temp, _ = _prepare_whisper_audio(str(audio_filepath))
    lang_code, prompt_text = _select_whisper_prompt(language)
    client = Groq(api_key=api_key)
    kwargs = {
        "model": stt_model,
        "temperature": 0.0,
        "prompt": prompt_text,
    }
    if lang_code:
        kwargs["language"] = lang_code

    try:
        with open(send_path, "rb") as audio_file:
            kwargs["file"] = audio_file
            transcription = client.audio.transcriptions.create(**kwargs)
        return getattr(transcription, "text", "").strip()
    finally:
        if is_temp:
            try:
                os.unlink(send_path)
            except OSError:
                pass
