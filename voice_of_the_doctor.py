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
    """Strip markdown formatting and normalize Bengali/English punctuation for smoother gTTS."""
    txt = str(input_text or "").strip()
    txt = re.sub(r"[`*_>#]+", "", txt)
    txt = re.sub(r"\s*([।.!?])\s*", r"\1 ", txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt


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
