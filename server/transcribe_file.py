"""
Baseline Whisper reproduction: transcribe one whole audio file.

Purpose : reproduce the official OpenAI Whisper model (installed from its source repository)
          before building anything on top of it, and measure how long it takes.
Inputs  : path to an audio file (any format FFmpeg can read), given on the command line.
Outputs : the transcript text and timestamped segments printed to the console,
          plus model-load time, transcription time and real-time factor.
Author  : Shim Gyuho (Part A - Whisper server & model)

Usage:
  python server/transcribe_file.py samples/sample_lecture.wav
"""

import sys
import time

import torch
import whisper   # openai-whisper, installed with: pip install -e third_party/whisper

# Fixed settings for the baseline (made configurable in later versions)
MODEL_NAME = "base"
LANGUAGE = "ko"
SAMPLE_RATE = 16000


def main() -> None:
    # ---- read the command-line argument ----
    if len(sys.argv) != 2:
        print("usage: python server/transcribe_file.py <audio file>")
        sys.exit(1)
    audio_path = sys.argv[1]

    # ---- load the pre-trained model (weights download on first use) ----
    device = "cuda" if torch.cuda.is_available() else "cpu"
    load_start = time.perf_counter()
    model = whisper.load_model(MODEL_NAME, device=device)
    load_sec = time.perf_counter() - load_start
    print(f"loaded Whisper '{MODEL_NAME}' on {device} in {load_sec:.1f}s")

    # ---- decode audio (FFmpeg) and transcribe the whole file ----
    audio = whisper.load_audio(audio_path)          # float32, 16 kHz, mono
    audio_sec = len(audio) / SAMPLE_RATE
    transcribe_start = time.perf_counter()
    result = model.transcribe(audio, language=LANGUAGE, fp16=(device == "cuda"))
    transcribe_sec = time.perf_counter() - transcribe_start

    # ---- print the result ----
    for segment in result["segments"]:
        print(f"[{segment['start']:6.1f}s - {segment['end']:6.1f}s] {segment['text'].strip()}")
    print("\nFULL TEXT:\n" + result["text"].strip())
    print(f"\naudio {audio_sec:.1f}s | transcription {transcribe_sec:.1f}s | "
          f"real-time factor {transcribe_sec / audio_sec:.2f}")


if __name__ == "__main__":
    main()
