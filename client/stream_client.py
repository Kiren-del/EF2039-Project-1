"""
Streaming transcription client - v3: microphone, full recording, retries.

Purpose : live captions from the microphone (or a file) while the full lecture is always saved.
          - StreamTranscriber : worker thread that drains the AudioSink queue, cuts fixed
            CHUNK_SEC chunks, sends them to the Whisper server and keeps timestamped records.
            If the server is unreachable, chunks wait in a pending list and are retried with
            backoff; recording continues.
          - FileFeeder : pushes an audio file into the same AudioSink, like a microphone would.
Inputs  : --mic [--device N] or --file <audio> [--speed S]; --list-devices;
          config keys SERVER_URL, LANGUAGE, CHUNK_SEC.
Outputs : console captions "[mm:ss] text" and one timing line per chunk;
          outputs/<session>/recording.wav and transcript_live.jsonl.
Author  : Jo Yumin (Part B - recording & streaming client)

Usage:
  python client/stream_client.py --mic                (Enter or Ctrl+C to stop)
  python client/stream_client.py --file samples/sample_lecture.wav --speed 4
"""

import argparse
import collections
import json
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np
import requests

from common import (SAMPLE_RATE, format_timestamp, load_audio_file, load_config, new_session_dir,
                    to_wav_bytes)
from recorder import END_OF_STREAM, AudioSink, MicRecorder, list_input_devices


# ---------------------------------------------------------------------------
# HTTP client for the Whisper server
# ---------------------------------------------------------------------------
class TranscriptionClient:
    def __init__(self, server_url: str, language: str, timeout_sec: float = 120):
        self.server_url = server_url.rstrip("/")
        self.language = language
        self.timeout_sec = timeout_sec

    def health(self) -> dict:
        return requests.get(f"{self.server_url}/health", timeout=5).json()

    def transcribe(self, audio: np.ndarray, prompt: str = "") -> dict:
        response = requests.post(
            f"{self.server_url}/transcribe",
            files={"audio": ("chunk.wav", to_wav_bytes(audio), "audio/wav")},
            data={"prompt": prompt, "language": self.language},
            timeout=self.timeout_sec,
        )
        response.raise_for_status()
        return response.json()


# ---------------------------------------------------------------------------
# Live streaming transcriber
# ---------------------------------------------------------------------------
class StreamTranscriber:
    def __init__(self, sink: AudioSink, config: dict, session_dir: Path, on_caption=None):
        self.sink = sink
        self.config = config
        self.client = TranscriptionClient(config["SERVER_URL"], config["LANGUAGE"])
        self.on_caption = on_caption or (lambda record: None)

        self.transcript: list = []                 # [{"start","end","text"}], ordered
        self.transcript_lock = threading.Lock()
        self.live_transcript_path = Path(session_dir) / "transcript_live.jsonl"

        self._buffer = np.zeros(0, dtype=np.float32)
        self._buffer_start_sample = 0              # absolute position of _buffer[0]
        self._pending = collections.deque()        # (start_sample, chunk) waiting to be sent
        self._stream_ended = False
        self.server_ok = True
        self._thread = threading.Thread(target=self._run, name="transcriber", daemon=True)

    # ---- public API ----
    def start(self) -> None:
        self._thread.start()

    def wait_until_done(self, timeout=None) -> None:
        """Block until the stream ended and every pending chunk was transcribed."""
        self._thread.join(timeout)

    def snapshot(self) -> list:
        with self.transcript_lock:
            return list(self.transcript)

    # ---- worker thread ----
    def _run(self) -> None:
        retry_delay_sec = 1.0
        while True:
            self._drain_queue(wait_sec=0.2)
            self._cut_chunks()

            if self._pending:
                start_sample, chunk = self._pending[0]
                try:
                    self._transcribe_chunk(start_sample, chunk)
                    self._pending.popleft()
                    retry_delay_sec = 1.0
                    if not self.server_ok:
                        print("[client] server reachable again - catching up")
                    self.server_ok = True
                except (requests.RequestException, ValueError) as error:
                    # Server down: keep the chunk, keep buffering audio, retry with backoff
                    if self.server_ok:
                        print(f"[client] server unreachable ({type(error).__name__}); "
                              f"recording continues, chunks queued for retry")
                    self.server_ok = False
                    self._drain_queue(wait_sec=retry_delay_sec)
                    retry_delay_sec = min(retry_delay_sec * 2, 10.0)
            elif self._stream_ended and len(self._buffer) == 0:
                return

    def _drain_queue(self, wait_sec: float) -> None:
        """Move all queued audio blocks into the local buffer."""
        blocks = []
        try:
            block = self.sink.audio_queue.get(timeout=wait_sec)
            while True:
                if block is END_OF_STREAM:
                    self._stream_ended = True
                    break
                blocks.append(block)
                block = self.sink.audio_queue.get_nowait()
        except queue.Empty:
            pass
        if blocks:
            self._buffer = np.concatenate([self._buffer, *blocks])

    def _cut_chunks(self) -> None:
        """Cut fixed CHUNK_SEC chunks; when the stream ended, flush the partial last chunk."""
        chunk_samples = int(self.config["CHUNK_SEC"] * SAMPLE_RATE)
        while len(self._buffer) >= chunk_samples or (self._stream_ended and len(self._buffer) > 0):
            cut = min(chunk_samples, len(self._buffer))
            self._pending.append((self._buffer_start_sample, self._buffer[:cut]))
            self._buffer = self._buffer[cut:]
            self._buffer_start_sample += cut

    def _transcribe_chunk(self, start_sample: int, chunk: np.ndarray) -> None:
        request_start = time.perf_counter()
        result = self.client.transcribe(chunk)
        request_sec = time.perf_counter() - request_start
        chunk_offset_sec = start_sample / SAMPLE_RATE
        print(f"    (chunk @{format_timestamp(chunk_offset_sec)}: {len(chunk) / SAMPLE_RATE:.1f}s audio "
              f"-> {request_sec:.2f}s)", flush=True)

        # Segment times are relative to the chunk -> shift by the chunk offset
        new_records = [{"start": round(chunk_offset_sec + seg["start"], 2),
                        "end": round(chunk_offset_sec + seg["end"], 2),
                        "text": seg["text"]}
                       for seg in result.get("segments", []) if seg["text"].strip()]
        with self.transcript_lock:
            self.transcript.extend(new_records)
        with open(self.live_transcript_path, "a", encoding="utf-8") as live_file:
            for record in new_records:
                live_file.write(json.dumps(record, ensure_ascii=False) + "\n")
        for record in new_records:
            self.on_caption(record)


def print_caption(record: dict) -> None:
    print(f"[{format_timestamp(record['start'])}] {record['text']}", flush=True)


# ---------------------------------------------------------------------------
# File mode
# ---------------------------------------------------------------------------
class FileFeeder:
    """Feeds an audio file into an AudioSink, like a microphone would."""

    def __init__(self, sink: AudioSink, audio_path: str, speed: float = 1.0,
                 block_sec: float = 0.1):
        self.sink = sink
        self.audio = load_audio_file(audio_path)
        self.speed = speed               # 1.0 = real time, 4.0 = 4x, 0 = as fast as possible
        self.block_size = int(SAMPLE_RATE * block_sec)
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, name="file-feeder", daemon=True)
        self.finished = threading.Event()

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._thread.join()

    def _run(self) -> None:
        start_time = time.monotonic()
        for block_start in range(0, len(self.audio), self.block_size):
            if self._stop_event.is_set():
                break
            self.sink.push(self.audio[block_start: block_start + self.block_size])
            if self.speed > 0:
                # sleep until this block's real-time deadline (scaled by speed)
                deadline = start_time + (block_start + self.block_size) / SAMPLE_RATE / self.speed
                time.sleep(max(0.0, deadline - time.monotonic()))
        self.sink.close()
        self.finished.set()


# ---------------------------------------------------------------------------
# Command-line entry point
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Live transcription client (v3)")
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument("--mic", action="store_true", help="record from microphone")
    source_group.add_argument("--file", help="audio file to stream")
    source_group.add_argument("--list-devices", action="store_true", help="list input devices")
    parser.add_argument("--speed", type=float, default=1.0, help="file mode speed (0 = max)")
    parser.add_argument("--device", type=int, default=None, help="input device index")
    args = parser.parse_args()
    if args.list_devices:
        print(list_input_devices())
        return

    # ---- set up: config, server check, session folder, source -> sink -> transcriber ----
    config = load_config()
    try:
        print(f"[client] server OK: {TranscriptionClient(config['SERVER_URL'], config['LANGUAGE']).health()}")
    except Exception:
        print(f"[client] WARNING: server {config['SERVER_URL']} unreachable - recording anyway")
    session_dir = new_session_dir(config)
    sink = AudioSink(session_dir / "recording.wav")
    source = FileFeeder(sink, args.file, args.speed) if args.file else MicRecorder(sink, args.device)
    transcriber = StreamTranscriber(sink, config, session_dir, on_caption=print_caption)
    print(f"[client] session folder: {session_dir}\n[client] press Enter (or Ctrl+C) to stop.")

    # ---- run until Enter / Ctrl+C / end of file ----
    # readline() returns "" at end of input (no terminal); only a real line means "stop"
    stop_requested = threading.Event()
    def wait_for_enter() -> None:
        if sys.stdin.readline():
            stop_requested.set()
    threading.Thread(target=wait_for_enter, daemon=True).start()
    transcriber.start()
    source.start()
    start_time = time.monotonic()
    mute_warning_shown = False
    try:
        while not stop_requested.is_set() and not (args.file and source.finished.is_set()):
            time.sleep(0.2)
            # Warn once if the microphone delivers only digital silence (muted / wrong device)
            if (args.mic and not mute_warning_shown and time.monotonic() - start_time > 5
                    and source.peak_level < 1e-3):
                print("[client] WARNING: microphone input is silent - is it muted?")
                mute_warning_shown = True
    except KeyboardInterrupt:
        pass

    # ---- clean stop: close the WAV, flush the last partial chunk ----
    stop_clicked = time.monotonic()
    if not (args.file and source.finished.is_set()):
        source.stop()
    transcriber.wait_until_done()
    print(f"\n[client] recorded {format_timestamp(sink.duration_sec)}, flushed in "
          f"{time.monotonic() - stop_clicked:.1f}s. Files in {session_dir}")


if __name__ == "__main__":
    main()
