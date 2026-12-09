"""
Whisper transcription server (FastAPI).

Purpose : run Whisper once on the GPU machine (or locally on CPU) and transcribe short audio
          chunks sent by the client. Reached directly or through an SSH tunnel.
Inputs  : GET  /health
          POST /transcribe  multipart form: audio (WAV bytes, 16 kHz mono), prompt (str),
                            optional beam_size (int, default 1), optional language (str)
          config.yaml: WHISPER_BACKEND, WHISPER_MODEL, LANGUAGE (each overridable by an environment variable)
Outputs : /health     -> {"status", "backend", "model", "device"}
          console: one timing line per request (audio length, inference time)
          /transcribe -> {"text": str, "segments": [{"start", "end", "text"}]}
Author  : Shim Gyuho (Part A - Whisper server & model)

Backends (config.yaml WHISPER_BACKEND):
  - "faster-whisper" : CTranslate2 re-implementation (fast, low memory) - default
  - "openai-whisper" : the original PyTorch implementation, installed from source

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
# Backend wrappers: both expose transcribe(audio, prompt, language, beam_size)
# and return a list of {"start", "end", "text"} dicts.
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

    def transcribe(self, audio: np.ndarray, prompt: str, language: str, beam_size: int) -> list:
        segments, _info = self.model.transcribe(
            audio,
            language=language,
            initial_prompt=prompt or None,
            beam_size=beam_size,
            vad_filter=True,                    # Silero VAD: skip non-speech regions
            condition_on_previous_text=False,   # reduces repetition loops on long audio
        )
        return [{"start": seg.start, "end": seg.end, "text": seg.text.strip()}
                for seg in segments if seg.no_speech_prob < 0.8]


class OpenAIWhisperBackend:
    def __init__(self, model_name: str):
        import torch
        import whisper

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[server] loading openai-whisper '{model_name}' on {self.device}")
        self.model = whisper.load_model(model_name, device=self.device)

    def transcribe(self, audio: np.ndarray, prompt: str, language: str, beam_size: int) -> list:
        result = self.model.transcribe(
            audio,
            language=language,
            initial_prompt=prompt or None,
            beam_size=beam_size,
            fp16=(self.device == "cuda"),
            condition_on_previous_text=False,
        )
        return [{"start": seg["start"], "end": seg["end"], "text": seg["text"].strip()}
                for seg in result["segments"] if seg.get("no_speech_prob", 0) < 0.8]


def create_backend(config: dict):
    """Pick the Whisper backend named in config.yaml."""
    backend_name = config.get("WHISPER_BACKEND", "faster-whisper")
    model_name = config.get("WHISPER_MODEL", "small")
    if backend_name == "faster-whisper":
        return FasterWhisperBackend(model_name)
    if backend_name == "openai-whisper":
        # openai-whisper has no "large-v3-turbo" alias; it calls it "turbo".
        return OpenAIWhisperBackend("turbo" if model_name == "large-v3-turbo" else model_name)
    raise ValueError(f"Unknown WHISPER_BACKEND: {backend_name}")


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
        _backend = create_backend(CONFIG)
    return _backend


@app.on_event("startup")
def preload_model() -> None:
    get_backend()


@app.get("/health")
def health() -> dict:
    backend = get_backend()
    return {
        "status": "ok",
        "backend": CONFIG.get("WHISPER_BACKEND", "faster-whisper"),
        "model": CONFIG.get("WHISPER_MODEL", "small"),
        "device": backend.device,
    }


@app.post("/transcribe")
async def transcribe(
    audio: UploadFile = File(...),
    prompt: str = Form(""),
    beam_size: int = Form(1),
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

    # Run Whisper (live chunks use beam_size=1, post-lecture re-transcription uses 5)
    language_code = language or CONFIG.get("LANGUAGE", "ko")
    inference_start = time.perf_counter()
    with _backend_lock:
        segments = get_backend().transcribe(waveform, prompt, language_code, beam_size)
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
