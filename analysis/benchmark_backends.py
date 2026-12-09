"""
Backend benchmark: faster-whisper vs. openai-whisper on the same 10 s chunks.

Purpose : evidence for model / backend selection. Cuts an audio file into fixed 10 s chunks
          (the live chunk length) and measures latency and output text per chunk for each
          backend, using the exact backend classes of server/transcribe_server.py.
Inputs  : --audio     audio file (default samples/sample_lecture.wav)
          --model     Whisper model name used for both backends (default base)
          --backends  which backends to run (default: both)
          --chunk-sec chunk length in seconds (default 10)
Outputs : analysis/outputs/benchmark_<model>.csv with one row per (backend, chunk):
          backend, model, device, chunk_index, chunk_start_sec, chunk_sec, latency_sec,
          real_time_factor, text;  plus a summary table on the console.
Author  : Shim Gyuho (Part A - Whisper server & model)

Usage:
  python analysis/benchmark_backends.py --model base
  python analysis/benchmark_backends.py --model large-v3-turbo      (the model we deploy)
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import whisper   # only for load_audio (FFmpeg decoding)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "server"))
from transcribe_server import FasterWhisperBackend, OpenAIWhisperBackend  # noqa: E402

SAMPLE_RATE = 16000
BACKEND_CLASSES = {"faster-whisper": FasterWhisperBackend, "openai-whisper": OpenAIWhisperBackend}


def benchmark_backend(backend_name: str, model_name: str, chunks: list, language: str) -> tuple:
    """Load one backend, warm it up, then time every chunk. Returns (rows, load_sec)."""
    # openai-whisper names large-v3-turbo "turbo" (same mapping as the server)
    loaded_name = "turbo" if backend_name == "openai-whisper" and model_name == "large-v3-turbo" else model_name
    load_start = time.perf_counter()
    backend = BACKEND_CLASSES[backend_name](loaded_name)
    load_sec = time.perf_counter() - load_start

    # Warm-up run (first CUDA call includes kernel setup) - not measured
    backend.transcribe(chunks[0][1], "", language, 1)

    rows = []
    for chunk_index, (start_sec, chunk_audio) in enumerate(chunks):
        chunk_start = time.perf_counter()
        segments = backend.transcribe(chunk_audio, "", language, 1)
        latency_sec = time.perf_counter() - chunk_start
        chunk_sec = len(chunk_audio) / SAMPLE_RATE
        rows.append({
            "backend": backend_name, "model": model_name, "device": backend.device,
            "chunk_index": chunk_index, "chunk_start_sec": round(start_sec, 1),
            "chunk_sec": round(chunk_sec, 1), "latency_sec": round(latency_sec, 3),
            "real_time_factor": round(latency_sec / chunk_sec, 3),
            "text": " ".join(segment["text"] for segment in segments),
        })
        print(f"  [{backend_name}] chunk {chunk_index:2d} @{start_sec:5.1f}s: {latency_sec:.2f}s")

    # Free GPU memory before loading the next backend
    del backend
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass
    return rows, load_sec


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Whisper backends chunk by chunk")
    parser.add_argument("--audio", default=str(PROJECT_ROOT / "samples" / "sample_lecture.wav"))
    parser.add_argument("--model", default="base")
    parser.add_argument("--backends", nargs="+", default=list(BACKEND_CLASSES))
    parser.add_argument("--chunk-sec", type=float, default=10.0)
    parser.add_argument("--language", default="ko")
    args = parser.parse_args()

    # ---- cut the audio into fixed-length chunks ----
    audio = whisper.load_audio(args.audio)
    chunk_samples = int(args.chunk_sec * SAMPLE_RATE)
    chunks = [(start / SAMPLE_RATE, audio[start:start + chunk_samples])
              for start in range(0, len(audio), chunk_samples)]
    print(f"{len(chunks)} chunks of {args.chunk_sec:.0f}s from {args.audio}")

    # ---- run every backend ----
    all_rows, summaries = [], []
    for backend_name in args.backends:
        print(f"\n== {backend_name} ({args.model}) ==")
        rows, load_sec = benchmark_backend(backend_name, args.model, chunks, args.language)
        all_rows += rows
        total_latency = sum(row["latency_sec"] for row in rows)
        total_audio = sum(row["chunk_sec"] for row in rows)
        summaries.append((backend_name, rows[0]["device"], load_sec,
                          total_latency / len(rows), total_latency / total_audio))

    # ---- save CSV and print the summary ----
    output_dir = PROJECT_ROOT / "analysis" / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f"benchmark_{args.model}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as csv_file:   # BOM: opens in Excel
        writer = csv.DictWriter(csv_file, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"\n{'backend':16s} {'device':6s} {'load s':>7s} {'mean s/chunk':>13s} {'RTF':>6s}")
    for backend_name, device, load_sec, mean_latency, rtf in summaries:
        print(f"{backend_name:16s} {device:6s} {load_sec:7.1f} {mean_latency:13.3f} {rtf:6.3f}")
    print(f"\nsaved {csv_path}")


if __name__ == "__main__":
    main()
