"""
Whisper transcription server (FastAPI).

Purpose : run Whisper once on the GPU machine (or locally on CPU) and transcribe short audio
          chunks sent by the client. Reached directly or through an SSH tunnel.
Inputs  : GET  /health
          POST /transcribe  multipart form: audio (WAV bytes, 16 kHz mono), prompt (str),
                            optional language (str)
          config.yaml: WHISPER_MODEL, LANGUAGE (each overridable by an environment variable)
Outputs : /health     -> {"status", "backend", "model", "device"}
          console: one timing line per request (audio length, inference time)
          /transcribe -> {"text": str, "segments": [{"start", "end", "text"}]}
Author  : Shim Gyuho (Part A - Whisper server & model)

Backend: faster-whisper (CTranslate2 re-implementation of Whisper, same weights).

Run:
  python server/transcribe_server.py            (reads ../config.yaml, port 8000)
"""

import glob
import io
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml
from fastapi import FastAPI, File, Form, HTTPException, UploadFile

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_RATE = 16000


# ---------------------------------------------------------------------------
# Windows: make pip-installed CUDA libraries (nvidia-cublas-cu12, nvidia-cudnn-cu12)
# visible to CTranslate2 / PyTorch. Harmless on Linux.
# ---------------------------------------------------------------------------
def _register_nvidia_dll_dirs() -> None:
    if os.name != "nt":
        return
    pattern = os.path.join(sys.prefix, "Lib", "site-packages", "nvidia", "*", "bin")
    for dll_dir in glob.glob(pattern):
        os.add_dll_directory(dll_dir)
        os.environ["PATH"] = dll_dir + os.pathsep + os.environ.get("PATH", "")


_register_nvidia_dll_dirs()


def load_config() -> dict:
    """Read config.yaml from the project root; environment variables of the same name win."""
    config = {}
    config_path = PROJECT_ROOT / "config.yaml"
    if config_path.exists():
        with open(config_path, encoding="utf-8") as config_file:
            config = yaml.safe_load(config_file) or {}
    # Same rule as the client (client/common.py), e.g. WHISPER_MODEL=small
    for key in config:
        if key in os.environ:
            config[key] = yaml.safe_load(os.environ[key])
    return config


# ---------------------------------------------------------------------------
# Hallucination guard: phrases Whisper is known to produce on silence / noise
# (mostly from YouTube training data). Segments consisting only of these are dropped.
# ---------------------------------------------------------------------------
HALLUCINATION_PHRASES = [
    "시청해주셔서 감사합니다",
    "구독과 좋아요",
    "MBC 뉴스",
    "자막 제공",
    "Thank you for watching",
]


def is_hallucination(text: str) -> bool:
    stripped_text = text.strip()
    if not stripped_text:
        return True
    return any(phrase in stripped_text and len(stripped_text) < len(phrase) + 15
               for phrase in HALLUCINATION_PHRASES)


# ---------------------------------------------------------------------------
# Whisper model wrapper: transcribe(audio, prompt, language) returns a list of
# {"start", "end", "text"} dicts.
# ---------------------------------------------------------------------------
class FasterWhisperBackend:
    def __init__(self, model_name: str):
        import ctranslate2
        from faster_whisper import WhisperModel

        # Device auto-detect: CUDA if available, otherwise CPU with int8 quantization.
        if ctranslate2.get_cuda_device_count() > 0:
            self.device, compute_type = "cuda", "float16"
        else:
            self.device, compute_type = "cpu", "int8"
        print(f"[server] loading faster-whisper '{model_name}' on {self.device} ({compute_type})")
        self.model = WhisperModel(model_name, device=self.device, compute_type=compute_type)

    def transcribe(self, audio: np.ndarray, prompt: str, language: str) -> list:
        segments, _info = self.model.transcribe(
            audio,
            language=language,
            initial_prompt=prompt or None,   # glossary + previous text, sent by the client
            beam_size=1,                     # greedy decoding: fastest for live chunks
            vad_filter=True,                    # Silero VAD: skip non-speech regions
            condition_on_previous_text=False,   # reduces repetition loops on long audio
        )
        return [{"start": seg.start, "end": seg.end, "text": seg.text.strip()}
                for seg in segments if seg.no_speech_prob < 0.8]


# ---------------------------------------------------------------------------
# FastAPI app: the model is loaded once and shared by all requests
# ---------------------------------------------------------------------------
CONFIG = load_config()
app = FastAPI(title="Lecture Assistant - Whisper server")
_backend = None
_backend_lock = threading.Lock()   # one GPU inference at a time


def get_backend():
    """Load the model lazily on first use (keeps `import` fast)."""
    global _backend
    if _backend is None:
        _backend = FasterWhisperBackend(CONFIG.get("WHISPER_MODEL", "small"))
    return _backend


@app.on_event("startup")
def preload_model() -> None:
    get_backend()


@app.get("/health")
def health() -> dict:
    backend = get_backend()
    return {
        "status": "ok",
        "backend": "faster-whisper",
        "model": CONFIG.get("WHISPER_MODEL", "small"),
        "device": backend.device,
    }


@app.post("/transcribe")
async def transcribe(
    audio: UploadFile = File(...),
    prompt: str = Form(""),
    language: str = Form(""),
) -> dict:
    # Decode the uploaded WAV bytes into float32 mono 16 kHz.
    try:
        waveform, sample_rate = sf.read(io.BytesIO(await audio.read()), dtype="float32")
    except Exception as error:
        raise HTTPException(status_code=400, detail=f"Cannot decode WAV: {error}")
    if waveform.ndim > 1:
        waveform = waveform.mean(axis=1)
    if sample_rate != SAMPLE_RATE:
        raise HTTPException(status_code=400, detail=f"Expected {SAMPLE_RATE} Hz, got {sample_rate}")

    # Run Whisper
    language_code = language or CONFIG.get("LANGUAGE", "ko")
    inference_start = time.perf_counter()
    with _backend_lock:
        segments = get_backend().transcribe(waveform, prompt, language_code)
    # Minimal timing output: audio length vs. inference time for every request
    print(f"[server] {len(waveform) / SAMPLE_RATE:.1f}s audio -> "
          f"{time.perf_counter() - inference_start:.2f}s inference")

    # Drop hallucinated segments and join the rest
    segments = [seg for seg in segments if not is_hallucination(seg["text"])]
    full_text = " ".join(seg["text"] for seg in segments).strip()
    return {"text": full_text, "segments": segments}


if __name__ == "__main__":
    import uvicorn

    server_port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=server_port)
