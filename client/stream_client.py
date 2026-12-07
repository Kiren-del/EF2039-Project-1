"""
Streaming transcription client - v1: file mode, single thread.

Purpose : first end-to-end test of the client side: read a WAV file, cut it into fixed 10 s
          chunks, send each chunk to the Whisper server (or the mock server) and print captions.
Inputs  : --file <16 kHz mono WAV>; config key SERVER_URL.
Outputs : console captions "[mm:ss] text" (time from the start of the file) and the
          round-trip time of each chunk.
Author  : Jo Yumin (Part B - recording & streaming client)

Usage:
  python tools/mock_server.py                       (in another terminal)
  SERVER_URL=http://127.0.0.1:8001 python client/stream_client.py --file samples/sample_lecture.wav
"""

import argparse
import time

import requests
import soundfile as sf

from common import SAMPLE_RATE, format_timestamp, load_config, to_wav_bytes

CHUNK_SEC = 10   # fixed chunk length (moved to config.yaml in v2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Send a WAV file to the Whisper server in 10 s chunks")
    parser.add_argument("--file", required=True, help="16 kHz mono WAV file")
    args = parser.parse_args()
    server_url = load_config()["SERVER_URL"].rstrip("/")

    # ---- read the whole WAV file ----
    audio, sample_rate = sf.read(args.file, dtype="float32")
    if sample_rate != SAMPLE_RATE or audio.ndim != 1:
        raise SystemExit(f"expected a 16 kHz mono WAV, got {sample_rate} Hz with shape {audio.shape}")

    # ---- send fixed-length chunks one after another ----
    chunk_samples = CHUNK_SEC * SAMPLE_RATE
    for chunk_start in range(0, len(audio), chunk_samples):
        chunk = audio[chunk_start: chunk_start + chunk_samples]
        chunk_offset_sec = chunk_start / SAMPLE_RATE
        request_start = time.perf_counter()
        response = requests.post(f"{server_url}/transcribe",
                                 files={"audio": ("chunk.wav", to_wav_bytes(chunk), "audio/wav")},
                                 data={"prompt": ""}, timeout=120)
        response.raise_for_status()
        print(f"    (chunk @{format_timestamp(chunk_offset_sec)}: {len(chunk) / SAMPLE_RATE:.1f}s audio "
              f"-> {time.perf_counter() - request_start:.2f}s)")

        # ---- print captions; segment times are relative to the chunk ----
        for segment in response.json()["segments"]:
            print(f"[{format_timestamp(chunk_offset_sec + segment['start'])}] {segment['text']}")


if __name__ == "__main__":
    main()
