"""
Shared client helpers (team contract, copied to client/common.py).

Purpose : small utilities that both the streaming client (Part B) and the LLM stage (Part C)
          need, so neither part has to import the other's code.
Inputs  : config.yaml and .env in the project root; audio files or numpy arrays.
Outputs : config dict, glossary list, session folders under outputs/, WAV bytes,
          decoded float32 16 kHz mono audio, formatted timestamps.
Author  : Team (Kwon Junhyuk, Shim Gyuho, Jo Yumin)
"""

import io
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_RATE = 16000

# Defaults used when a key is missing from config.yaml
DEFAULT_CONFIG = {
    "SERVER_URL": "http://127.0.0.1:8000",
    "CHUNK_SEC": 10,
    "MAX_CHUNK_EXTRA_SEC": 3,
    "SILENCE_RMS": 0.005,
    "FINAL_BEAM_SIZE": 5,
    "SUMMARY_INTERVAL_SEC": 300,
    "LANGUAGE": "ko",
    "OPENAI_MODEL": "gpt-4.1-mini",
    "GLOSSARY_PATH": "glossary/terms.txt",
    "OUTPUT_DIR": "outputs",
}


# ---------------------------------------------------------------------------
# Configuration and glossary
# ---------------------------------------------------------------------------
def load_config() -> dict:
    """Load config.yaml on top of defaults, and load .env into the environment."""
    load_dotenv(PROJECT_ROOT / ".env")
    config = dict(DEFAULT_CONFIG)
    config_path = PROJECT_ROOT / "config.yaml"
    if config_path.exists():
        with open(config_path, encoding="utf-8") as config_file:
            config.update(yaml.safe_load(config_file) or {})
    # Environment variables override config.yaml (e.g. SERVER_URL=http://127.0.0.1:8001)
    for key in config:
        if key in os.environ:
            config[key] = yaml.safe_load(os.environ[key])
    return config


def load_glossary(config: dict) -> list:
    """Return glossary terms (one per line, '#' comments ignored)."""
    glossary_path = PROJECT_ROOT / config["GLOSSARY_PATH"]
    if not glossary_path.exists():
        return []
    with open(glossary_path, encoding="utf-8") as glossary_file:
        return [line.strip() for line in glossary_file
                if line.strip() and not line.strip().startswith("#")]


def new_session_dir(config: dict) -> Path:
    """Create outputs/<timestamp>/ for one lecture session."""
    session_dir = PROJECT_ROOT / config["OUTPUT_DIR"] / datetime.now().strftime("%Y%m%d_%H%M%S")
    session_dir.mkdir(parents=True, exist_ok=True)
    return session_dir


# ---------------------------------------------------------------------------
# Audio helpers
# ---------------------------------------------------------------------------
def to_wav_bytes(audio: np.ndarray) -> bytes:
    """Encode float32 mono audio as 16-bit PCM WAV bytes, in memory."""
    buffer = io.BytesIO()
    sf.write(buffer, audio, SAMPLE_RATE, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def load_audio_file(path: str) -> np.ndarray:
    """Decode any audio/video file (wav, mp3, m4a, mp4, ...) to float32 mono 16 kHz."""
    import av  # PyAV ships its own FFmpeg, so no system install is needed

    resampler = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
    pcm_chunks = []
    with av.open(str(path)) as container:
        for frame in container.decode(audio=0):
            for resampled in resampler.resample(frame):
                pcm_chunks.append(resampled.to_ndarray().reshape(-1))
        for resampled in resampler.resample(None):   # flush the resampler
            pcm_chunks.append(resampled.to_ndarray().reshape(-1))
    if not pcm_chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(pcm_chunks).astype(np.float32) / 32768.0


# ---------------------------------------------------------------------------
# Small formatting / environment helpers
# ---------------------------------------------------------------------------
def format_timestamp(seconds: float) -> str:
    """Seconds -> 'HH:MM:SS' (or 'MM:SS' under an hour)."""
    total_seconds = int(seconds)
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}" if hours else f"{minutes:02d}:{secs:02d}"


def openai_available() -> bool:
    """True if an OpenAI API key is configured (otherwise: transcription-only mode)."""
    return bool(os.environ.get("OPENAI_API_KEY"))
