"""
Streaming transcription client - v2: producer/consumer threads, real-time file streaming.

Purpose : simulate a live lecture from an audio file. A feeder thread pushes 0.1 s audio blocks
          into a queue at real-time speed (the "microphone"), and a transcription worker thread
          collects them into CHUNK_SEC chunks, sends each chunk to the Whisper server and builds
          timestamped transcript records.
Inputs  : --file <audio> (any format: wav, mp3, m4a, ...), --speed (1 = real time, 0 = max);
          config keys SERVER_URL, LANGUAGE, CHUNK_SEC.
Outputs : console captions "[mm:ss] text" and one timing line per chunk;
          outputs/<session>/transcript_live.jsonl (one {"start","end","text"} per line).
Author  : Jo Yumin (Part B - recording & streaming client)

Usage:
  python client/stream_client.py --file samples/sample_lecture.wav --speed 4
"""

import argparse
import json
import queue
import threading
import time
from pathlib import Path

import numpy as np
import requests

from common import (SAMPLE_RATE, format_timestamp, load_audio_file, load_config, new_session_dir,
                    to_wav_bytes)

END_OF_STREAM = None   # sentinel pushed to the queue when the audio is finished


# ---------------------------------------------------------------------------
# Producer: file -> queue at real-time speed
# ---------------------------------------------------------------------------
def feed_file(audio: np.ndarray, audio_queue: queue.Queue, speed: float, block_sec: float = 0.1) -> None:
    block_size = int(SAMPLE_RATE * block_sec)
    start_time = time.monotonic()
    for block_start in range(0, len(audio), block_size):
        audio_queue.put(audio[block_start: block_start + block_size])
        if speed > 0:
            # sleep until this block's real-time deadline (scaled by speed)
            deadline = start_time + (block_start + block_size) / SAMPLE_RATE / speed
            time.sleep(max(0.0, deadline - time.monotonic()))
    audio_queue.put(END_OF_STREAM)


# ---------------------------------------------------------------------------
# Consumer: queue -> chunks -> Whisper server -> transcript records
# ---------------------------------------------------------------------------
class StreamTranscriber:
    def __init__(self, audio_queue: queue.Queue, config: dict, session_dir: Path):
        self.audio_queue = audio_queue
        self.server_url = config["SERVER_URL"].rstrip("/")
        self.language = config["LANGUAGE"]
        self.chunk_samples = int(config["CHUNK_SEC"] * SAMPLE_RATE)
        self.transcript: list = []                 # [{"start","end","text"}], ordered
        self.live_transcript_path = Path(session_dir) / "transcript_live.jsonl"
        self._thread = threading.Thread(target=self._run, name="transcriber", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def wait_until_done(self) -> None:
        self._thread.join()

    def _run(self) -> None:
        buffer = np.zeros(0, dtype=np.float32)
        buffer_start_sample = 0                    # absolute position of buffer[0]
        stream_ended = False
        while not stream_ended:
            # Collect blocks until one chunk is full (or the stream ends)
            block = self.audio_queue.get()
            if block is END_OF_STREAM:
                stream_ended = True
            else:
                buffer = np.concatenate([buffer, block])
            # Send every full chunk; at the end also send the partial remainder
            while len(buffer) >= self.chunk_samples or (stream_ended and len(buffer) > 0):
                chunk = buffer[:self.chunk_samples]
                self._transcribe_chunk(buffer_start_sample, chunk)
                buffer = buffer[len(chunk):]
                buffer_start_sample += len(chunk)

    def _transcribe_chunk(self, start_sample: int, chunk: np.ndarray) -> None:
        chunk_offset_sec = start_sample / SAMPLE_RATE
        request_start = time.perf_counter()
        try:
            response = requests.post(
                f"{self.server_url}/transcribe",
                files={"audio": ("chunk.wav", to_wav_bytes(chunk), "audio/wav")},
                data={"prompt": "", "language": self.language}, timeout=120)
            response.raise_for_status()
            result = response.json()
        except requests.RequestException as error:
            print(f"[client] chunk @{format_timestamp(chunk_offset_sec)} failed: {error}")
            return
        print(f"    (chunk @{format_timestamp(chunk_offset_sec)}: {len(chunk) / SAMPLE_RATE:.1f}s audio "
              f"-> {time.perf_counter() - request_start:.2f}s)", flush=True)

        # Segment times are relative to the chunk -> shift by the chunk offset
        for segment in result["segments"]:
            record = {"start": round(chunk_offset_sec + segment["start"], 2),
                      "end": round(chunk_offset_sec + segment["end"], 2),
                      "text": segment["text"]}
            self.transcript.append(record)
            with open(self.live_transcript_path, "a", encoding="utf-8") as live_file:
                live_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(f"[{format_timestamp(record['start'])}] {record['text']}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stream an audio file to the Whisper server (v2)")
    parser.add_argument("--file", required=True, help="audio file to stream")
    parser.add_argument("--speed", type=float, default=1.0, help="1 = real time, 0 = as fast as possible")
    args = parser.parse_args()

    # ---- set up the queue, the worker and the session folder ----
    config = load_config()
    session_dir = new_session_dir(config)
    audio = load_audio_file(args.file)
    audio_queue: queue.Queue = queue.Queue()
    transcriber = StreamTranscriber(audio_queue, config, session_dir)
    print(f"[client] streaming {len(audio) / SAMPLE_RATE:.0f}s of audio to {config['SERVER_URL']}")

    # ---- producer runs in this thread, consumer in the worker thread ----
    transcriber.start()
    feed_file(audio, audio_queue, args.speed)
    transcriber.wait_until_done()
    print(f"\n[client] {len(transcriber.transcript)} records saved to {transcriber.live_transcript_path}")


if __name__ == "__main__":
    main()
