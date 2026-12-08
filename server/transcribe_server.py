"""
Whisper transcription server (FastAPI) - first server version.

Purpose : keep the Whisper model loaded on the GPU machine and transcribe audio sent over HTTP,
          so the laptop client does not need a GPU.
Inputs  : GET  /health
          POST /transcribe  multipart form: audio (WAV bytes, 16 kHz mono)
          config.yaml: WHISPER_MODEL, LANGUAGE (each overridable by an environment variable)
Outputs : /health     -> {"status", "backend", "model", "device"}
          /transcribe -> {"text": str, "segments": [{"start", "end", "text"}]}
Author  : Shim Gyuho (Part A - Whisper server & model)

Backend: faster-whisper (CTranslate2 re-implementation of Whisper, same pre-trained weights).
It runs large-v3-turbo in float16 within ~2 GB of GPU memory, which openai-whisper could not
do as quickly on our 6 GB laptop GPU (see CHANGES.md).

Run:
  python server/transcribe_server.py            (reads ../config.yaml, port 8000)
"""

import glob
import io
import os
import sys
import threading
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml
from fastapi import FastAPI, File, UploadFile

PROJECT_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Windows: make pip-installed CUDA libraries (nvidia-cublas-cu12, nvidia-cudnn-cu12)
# visible to CTranslate2. Harmless on Linux.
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
# Whisper model wrapper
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

    def transcribe(self, audio: np.ndarray, language: str) -> list:
        segments, _info = self.model.transcribe(audio, language=language, beam_size=1)
        return [{"start": seg.start, "end": seg.end, "text": seg.text.strip()} for seg in segments]


# ---------------------------------------------------------------------------
# FastAPI app: the model is loaded once at startup and shared by all requests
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
    return {"status": "ok", "backend": "faster-whisper",
            "model": CONFIG.get("WHISPER_MODEL", "small"), "device": get_backend().device}


@app.post("/transcribe")
async def transcribe(audio: UploadFile = File(...)) -> dict:
    # Decode the uploaded WAV bytes (the client always sends 16 kHz mono)
    waveform, _sample_rate = sf.read(io.BytesIO(await audio.read()), dtype="float32")

    # Run Whisper and join the segment texts
    with _backend_lock:
        segments = get_backend().transcribe(waveform, CONFIG.get("LANGUAGE", "ko"))
    full_text = " ".join(seg["text"] for seg in segments).strip()
    return {"text": full_text, "segments": segments}


if __name__ == "__main__":
    import uvicorn

    server_port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=server_port)
