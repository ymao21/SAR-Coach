"""Local speech-to-text (mlx-whisper) and OpenAI text-to-speech, plus audio utilities.

- Speech-to-text: mlx-whisper, on-device (Apple Silicon), no cloud key.
- Text-to-speech: OpenAI ``gpt-4o-mini-tts``. Each interviewer persona pairs an
  OpenAI base voice with a natural-language accent instruction, which is how we get
  specific regional accents (Southern American, New York, Boston, British, etc.).

All speech interaction, persona definitions, and audio-duration/limit logic live
here so that ``agent.py`` and ``app.py`` can stay focused on reasoning and UI wiring.
"""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import time
import wave
from pathlib import Path
from typing import Dict, List, Optional

from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APIStatusError,
    AuthenticationError,
    OpenAI,
    RateLimitError,
)

load_dotenv()

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "mlx-community/whisper-small.en-mlx")
OPENAI_TTS_MODEL = os.getenv("OPENAI_TTS_MODEL", "gpt-4o-mini-tts")

SUPPORTED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".ogg", ".webm", ".flac"}

# Recording duration limits (seconds)
INITIAL_MIN_SECONDS = 10
INITIAL_MAX_SECONDS = 180
FOLLOW_UP_MIN_SECONDS = 3
FOLLOW_UP_MAX_SECONDS = 90

_BASE_DIR = Path(__file__).resolve().parent
TEMP_AUDIO_DIR = _BASE_DIR / "temp_audio"


# ---------------------------------------------------------------------------
# Interviewer voice personas (OpenAI base voice + accent instruction)
# ---------------------------------------------------------------------------
# The ``voice`` field is one of OpenAI's TTS voices; ``instructions`` steers the
# accent/tone. This is what makes specific regional accents possible.

VOICE_PERSONAS: List[dict] = [
    {
        "id": "grace", "name": "Grace", "tag": "General American",
        "voice": "alloy",
        "desc": "Clear, neutral General American — professional and friendly.",
        "instructions": "Speak in a clear, neutral General American accent. "
                        "Warm, professional, and encouraging, like a friendly interviewer.",
    },
    {
        "id": "savannah", "name": "Savannah", "tag": "Southern American (female)",
        "voice": "coral",
        "desc": "Warm Southern American drawl, like Georgia or the Carolinas.",
        "instructions": "Speak with a warm, gentle Southern American accent, like Georgia "
                        "or the Carolinas. Relaxed and gracious.",
    },
    {
        "id": "beau", "name": "Beau", "tag": "Texan / Southern (male)",
        "voice": "ash",
        "desc": "Relaxed Texan Southern drawl.",
        "instructions": "Speak with a relaxed Texan Southern American drawl. "
                        "Easy-going and confident.",
    },
    {
        "id": "gia", "name": "Gia", "tag": "New York American (female)",
        "voice": "nova",
        "desc": "New York City accent, quick and direct.",
        "instructions": "Speak with a New York City accent. Quick, direct, and expressive.",
    },
    {
        "id": "tony", "name": "Tony", "tag": "New York American (male)",
        "voice": "onyx",
        "desc": "Strong New York City accent, confident and fast.",
        "instructions": "Speak with a strong New York City accent. Confident, fast-paced, "
                        "and assertive.",
    },
    {
        "id": "frankie", "name": "Frankie", "tag": "Boston American (male)",
        "voice": "echo",
        "desc": "Boston, Massachusetts accent.",
        "instructions": "Speak with a Boston, Massachusetts accent (dropping the r sounds). "
                        "Friendly and down-to-earth.",
    },
    {
        "id": "aria", "name": "Aria", "tag": "Californian American (female)",
        "voice": "shimmer",
        "desc": "Laid-back Californian American accent.",
        "instructions": "Speak with a laid-back Californian American accent. "
                        "Upbeat and casual.",
    },
    {
        "id": "oliver", "name": "Oliver", "tag": "British RP (male)",
        "voice": "fable",
        "desc": "Refined British Received Pronunciation.",
        "instructions": "Speak with a refined British Received Pronunciation accent. "
                        "Articulate and composed.",
    },
    {
        "id": "emma", "name": "Emma", "tag": "British (female)",
        "voice": "sage",
        "desc": "Standard British English accent.",
        "instructions": "Speak with a standard British English accent. Clear and professional.",
    },
    {
        "id": "marcus", "name": "Marcus", "tag": "Australian (male)",
        "voice": "ballad",
        "desc": "Australian accent.",
        "instructions": "Speak with an Australian accent. Warm and easy-going.",
    },
]

DEFAULT_PERSONA = "grace"
_PERSONA_BY_ID = {p["id"]: p for p in VOICE_PERSONAS}


def get_persona(persona_id: Optional[str]) -> dict:
    """Resolve a persona id to its definition, falling back to the default."""
    return _PERSONA_BY_ID.get(persona_id or DEFAULT_PERSONA, VOICE_PERSONAS[0])


class AudioProcessingError(Exception):
    """User-facing error for any audio/voice pipeline failure."""


# ---------------------------------------------------------------------------
# Temp audio directory management
# ---------------------------------------------------------------------------


def get_temp_audio_dir() -> Path:
    TEMP_AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    return TEMP_AUDIO_DIR


def cleanup_temp_audio_dir(max_age_seconds: int = 3600) -> None:
    """Remove stale generated audio files. Safe to call on startup/reset."""

    directory = get_temp_audio_dir()
    now = time.time()
    for path in directory.glob("*"):
        try:
            if path.is_file() and (now - path.stat().st_mtime) > max_age_seconds:
                path.unlink()
        except OSError:
            continue


def _make_tts_filename(text: str, persona_id: str) -> str:
    digest = hashlib.sha256(f"{persona_id}|{text.strip()}".encode("utf-8")).hexdigest()[:16]
    return f"agent_{persona_id}_{digest}.mp3"


# ---------------------------------------------------------------------------
# Duration detection and validation
# ---------------------------------------------------------------------------


def get_audio_duration_seconds(file_path: str) -> float:
    """Best-effort audio duration detection, wav-first with an ffprobe fallback."""

    if not file_path or not os.path.exists(file_path):
        raise AudioProcessingError("No audio file was found.")

    try:
        with wave.open(file_path, "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            if rate > 0:
                return frames / float(rate)
    except (wave.Error, EOFError, ValueError):
        pass

    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                file_path,
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        )
        return float(result.stdout.strip())
    except Exception as exc:  # noqa: BLE001 - broad catch is intentional here
        raise AudioProcessingError(
            "Could not determine the recording's duration. Please try recording again."
        ) from exc


def validate_initial_duration(seconds: float) -> None:
    if seconds < INITIAL_MIN_SECONDS:
        raise AudioProcessingError(
            f"That recording was only about {seconds:.0f} seconds, which is likely incomplete. "
            f"Please record at least {INITIAL_MIN_SECONDS} seconds."
        )
    if seconds > INITIAL_MAX_SECONDS:
        raise AudioProcessingError(
            "That recording is longer than the 3 minute maximum. Please re-record a shorter answer."
        )


def validate_follow_up_duration(seconds: float) -> None:
    if seconds < FOLLOW_UP_MIN_SECONDS:
        raise AudioProcessingError(
            "That response was too short to capture. Please try again."
        )
    if seconds > FOLLOW_UP_MAX_SECONDS:
        raise AudioProcessingError(
            "That response is longer than the 90 second maximum. Please re-record a shorter response."
        )


def get_duration_feedback(seconds: float) -> str:
    """Deterministic, duration-only coaching signal (never affects SAR scores)."""

    if seconds < 45:
        return "Under 45 seconds — this answer may be underdeveloped. Consider adding more detail."
    if seconds < 60:
        return "45 to 60 seconds — concise, but it may benefit from a bit more detail."
    if seconds <= 90:
        return "60 to 90 seconds — this is the recommended answer length."
    if seconds <= 120:
        return "90 to 120 seconds — acceptable, but consider tightening it up."
    return "Over 2 minutes — consider making this answer more focused and concise."


def format_duration(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    minutes, secs = divmod(total, 60)
    return f"{minutes}:{secs:02d}"


# ---------------------------------------------------------------------------
# Speech-to-text (mlx-whisper, local)
# ---------------------------------------------------------------------------


def transcribe_audio(file_path: str) -> str:
    """Transcribe a local audio file on-device with mlx-whisper.

    Returns the exact transcript with no summarization or rewriting.
    """

    if not file_path or not os.path.exists(file_path):
        raise AudioProcessingError("No audio was found to transcribe.")

    ext = os.path.splitext(file_path)[1].lower()
    if ext not in SUPPORTED_AUDIO_EXTENSIONS:
        raise AudioProcessingError("This audio format is not supported.")

    if os.path.getsize(file_path) == 0:
        raise AudioProcessingError("The recording appears to be empty.")

    # Imported lazily so the module (and the Gradio UI) still load on machines
    # where mlx is unavailable until transcription is actually requested.
    try:
        import mlx_whisper
    except ImportError as exc:
        raise AudioProcessingError(
            "Local speech-to-text is not available. Please install mlx-whisper."
        ) from exc

    try:
        result = mlx_whisper.transcribe(file_path, path_or_hf_repo=WHISPER_MODEL)
    except Exception as exc:  # noqa: BLE001
        message = str(exc).lower()
        if "connection" in message or "network" in message or "resolve" in message:
            raise AudioProcessingError(
                "Could not download the speech model. Check your network connection and try again."
            ) from exc
        raise AudioProcessingError("Local transcription failed. Please try recording again.") from exc

    transcript = (result.get("text") or "").strip() if isinstance(result, dict) else ""
    if not transcript:
        raise AudioProcessingError(
            "We couldn't hear any speech in that recording. Please try again."
        )

    return transcript


# ---------------------------------------------------------------------------
# Text-to-speech (OpenAI gpt-4o-mini-tts, accent-steered)
# ---------------------------------------------------------------------------

_tts_client: Optional[OpenAI] = None


def _get_tts_client() -> OpenAI:
    global _tts_client
    api_key = os.getenv("OPENAI_API_KEY", "")
    if not api_key:
        raise AudioProcessingError(
            "OpenAI API key is not configured. Set OPENAI_API_KEY in your .env file."
        )
    if _tts_client is None:
        _tts_client = OpenAI(api_key=api_key)
    return _tts_client


def _map_tts_error(exc: Exception) -> AudioProcessingError:
    if isinstance(exc, AuthenticationError):
        return AudioProcessingError("OpenAI authentication failed. Check that OPENAI_API_KEY is valid.")
    if isinstance(exc, RateLimitError):
        return AudioProcessingError(
            "The voice service is temporarily rate-limited. Please wait a moment and try again."
        )
    if isinstance(exc, APIConnectionError):
        return AudioProcessingError(
            "Could not reach the voice service. Check your network connection and try again."
        )
    if isinstance(exc, APIStatusError):
        return AudioProcessingError("The voice service failed to generate speech.")
    return AudioProcessingError("Speech generation failed. Please try again.")


def sanitize_for_speech(text: str) -> str:
    """Strip markdown and score notation so text reads naturally when spoken."""

    if not text:
        return ""

    cleaned = text

    # Remove code fences and inline code
    cleaned = re.sub(r"```.*?```", " ", cleaned, flags=re.DOTALL)
    cleaned = re.sub(r"`([^`]*)`", r"\1", cleaned)

    # Remove markdown emphasis/heading/bullet markers
    cleaned = re.sub(r"^#{1,6}\s*", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"[*_]{1,3}([^*_]+)[*_]{1,3}", r"\1", cleaned)
    cleaned = re.sub(r"^\s*[-*•]\s+", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"^\s*\d+[.)]\s+", "", cleaned, flags=re.MULTILINE)

    # Convert "3/5" or "3 / 5" style score notation into natural wording
    cleaned = re.sub(r"\b(\d)\s*/\s*5\b", r"\1 out of 5", cleaned)

    # Collapse whitespace/newlines
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    return cleaned


def text_to_speech(
    text: str,
    persona_id: Optional[str] = None,
    audio_cache: Optional[Dict[str, str]] = None,
) -> str:
    """Convert text to speech via OpenAI TTS, reusing cached audio when possible.

    ``persona_id`` selects an interviewer persona (accent + base voice); it defaults
    to ``DEFAULT_PERSONA`` when not provided.
    """

    if not text or not text.strip():
        raise AudioProcessingError("There is no text to speak.")

    persona = get_persona(persona_id)
    resolved_id = persona["id"]
    spoken_text = sanitize_for_speech(text)
    cache_key = hashlib.sha256(f"{resolved_id}|{spoken_text}".encode("utf-8")).hexdigest()

    if audio_cache is not None:
        cached_path = audio_cache.get(cache_key)
        if cached_path and os.path.exists(cached_path):
            return cached_path

    out_dir = get_temp_audio_dir()
    out_path = str(out_dir / _make_tts_filename(spoken_text, resolved_id))

    # Reuse identical audio already generated this session (deterministic filename).
    if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
        if audio_cache is not None:
            audio_cache[cache_key] = out_path
        return out_path

    client = _get_tts_client()
    try:
        with client.audio.speech.with_streaming_response.create(
            model=OPENAI_TTS_MODEL,
            voice=persona["voice"],
            input=spoken_text,
            instructions=persona["instructions"],
            response_format="mp3",
        ) as response:
            response.stream_to_file(out_path)
    except Exception as exc:  # noqa: BLE001
        # Avoid leaving a truncated/empty file behind on failure.
        if os.path.exists(out_path):
            try:
                os.remove(out_path)
            except OSError:
                pass
        raise _map_tts_error(exc) from exc

    if not os.path.exists(out_path) or os.path.getsize(out_path) == 0:
        raise AudioProcessingError("Speech generation failed. Please try again.")

    if audio_cache is not None:
        audio_cache[cache_key] = out_path
    return out_path
