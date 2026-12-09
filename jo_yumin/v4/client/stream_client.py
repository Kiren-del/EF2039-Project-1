"""
Streaming transcription client.

Purpose : turn a continuous audio stream into live captions with timestamps.
          - StreamTranscriber : worker thread that drains the audio queue, cuts ~CHUNK_SEC chunks
            at pauses, skips silent chunks, sends each chunk (in-memory WAV) to the Whisper server,
            and appends timestamped records to the transcript. If the server is down, chunks wait
            in a pending list and are retried; recording is never blocked.
          - FileFeeder : file mode - pushes an audio file into the same AudioSink at real-time speed
            (or faster) so the whole pipeline can be tested without a microphone.
          - split_on_silence : offline helper, also used for post-lecture re-transcription.
Inputs  : audio blocks from AudioSink's queue; config keys SERVER_URL, LANGUAGE, CHUNK_SEC,
          MAX_CHUNK_EXTRA_SEC, SILENCE_RMS; glossary terms.
Outputs : transcript records {"start", "end", "text"} (in memory and outputs/<session>/
          transcript_live.jsonl), an on_caption(record) callback per record, and one console
          timing line per chunk.
Author  : Jo Yumin (Part B - recording & streaming client)
"""

import collections
import json
import queue
import threading
import time
from pathlib import Path

import numpy as np
import requests

from common import SAMPLE_RATE, format_timestamp, load_audio_file, to_wav_bytes
from recorder import END_OF_STREAM, AudioSink

FRAME_SEC = 0.03          # analysis frame for silence detection (30 ms)
PAUSE_RMS_RATIO = 1.5     # frames below SILENCE_RMS * ratio (or near the window's floor) = pause
MIN_PAUSE_FRAMES = 4      # a pause must last >= 120 ms (ignores short dips inside words)


# ---------------------------------------------------------------------------
# Silence-aware chunk boundaries
# ---------------------------------------------------------------------------
def frame_rms(audio: np.ndarray) -> np.ndarray:
    """RMS energy of consecutive 30 ms frames."""
    frame_len = int(SAMPLE_RATE * FRAME_SEC)
    frame_count = len(audio) // frame_len
    if frame_count == 0:
        return np.zeros(0)
    frames = audio[: frame_count * frame_len].reshape(frame_count, frame_len)
    return np.sqrt(np.mean(frames ** 2, axis=1))


def find_pause_centers(energies: np.ndarray, silence_rms: float) -> list:
    """Frame indices at the center of every low-energy run of >= MIN_PAUSE_FRAMES frames."""
    # Threshold adapts to background noise: absolute floor OR slightly above the quietest 10%.
    threshold = max(silence_rms * PAUSE_RMS_RATIO, float(np.percentile(energies, 10)) * 1.2)
    is_quiet = energies < threshold
    centers, run_start = [], None
    for frame_index, quiet in enumerate(np.append(is_quiet, False)):
        if quiet and run_start is None:
            run_start = frame_index
        elif not quiet and run_start is not None:
            if frame_index - run_start >= MIN_PAUSE_FRAMES:
                centers.append((run_start + frame_index) // 2)
            run_start = None
    return centers


def find_cut_point(audio: np.ndarray, target_sec: float, max_extra_sec: float,
                   silence_rms: float, force: bool = False):
    """
    Return the sample index where the buffer should be cut, or None to keep waiting.

    - Buffer shorter than target_sec: wait.
    - A pause near the target (>= target - 1 s): cut there.
    - Buffer reached target + max_extra: cut at the latest pause after target/2, or at the
      quietest frame if the speaker never paused.
    Cutting at pauses avoids splitting words, so no overlap / de-duplication is needed.
    """
    buffer_sec = len(audio) / SAMPLE_RATE
    if buffer_sec < target_sec:
        return len(audio) if force else None

    frame_len = int(SAMPLE_RATE * FRAME_SEC)
    search_start_frame = int(max(target_sec / 2, 1.0) / FRAME_SEC)
    energies = frame_rms(audio)
    window = energies[search_start_frame:]
    if len(window) < MIN_PAUSE_FRAMES:
        return len(audio)

    pause_frames = [search_start_frame + center for center in find_pause_centers(window, silence_rms)]
    recent_pauses = [frame for frame in pause_frames if frame * FRAME_SEC >= target_sec - 1.0]
    must_cut = force or buffer_sec >= target_sec + max_extra_sec

    if recent_pauses:
        cut_frame = recent_pauses[0]
    elif must_cut and pause_frames:
        cut_frame = pause_frames[-1]
    elif must_cut:
        cut_frame = search_start_frame + int(np.argmin(window))
    else:
        return None
    return cut_frame * frame_len + frame_len // 2


def split_on_silence(audio: np.ndarray, target_sec: float, max_extra_sec: float,
                     silence_rms: float) -> list:
    """Split a full recording into (start_sample, chunk) pieces cut at pauses."""
    pieces, start = [], 0
    max_piece_samples = int((target_sec + max_extra_sec) * SAMPLE_RATE)
    while start < len(audio):
        remaining = audio[start:]
        if len(remaining) <= max_piece_samples:
            cut = len(remaining)                     # last piece: take everything
        else:
            cut = find_cut_point(remaining[:max_piece_samples], target_sec, max_extra_sec,
                                 silence_rms, force=True)
        pieces.append((start, remaining[:cut]))
        start += cut
    return pieces


def is_silent(audio: np.ndarray, silence_rms: float) -> bool:
    """True if a chunk has (almost) no speech energy - Whisper hallucinates on these."""
    energies = frame_rms(audio)
    if len(energies) == 0:
        return True
    # require at least ~0.3 s of frames above the threshold
    return int(np.sum(energies > silence_rms * 2)) < int(0.3 / FRAME_SEC)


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

    def transcribe(self, audio: np.ndarray, prompt: str = "", beam_size: int = 1) -> dict:
        response = requests.post(
            f"{self.server_url}/transcribe",
            files={"audio": ("chunk.wav", to_wav_bytes(audio), "audio/wav")},
            data={"prompt": prompt, "beam_size": str(beam_size), "language": self.language},
            timeout=self.timeout_sec,
        )
        response.raise_for_status()
        return response.json()


def build_prompt(previous_text: str, glossary: list, max_chars: int = 200) -> str:
    """Whisper initial_prompt: glossary terms + tail of the previous chunk's text."""
    glossary_part = ", ".join(glossary)
    return f"{glossary_part}. {previous_text[-max_chars:]}".strip(". ")


# ---------------------------------------------------------------------------
# Live streaming transcriber
# ---------------------------------------------------------------------------
class StreamTranscriber:
    def __init__(self, sink: AudioSink, config: dict, glossary: list, session_dir: Path,
                 on_caption=None):
        self.sink = sink
        self.config = config
        self.glossary = glossary
        self.client = TranscriptionClient(config["SERVER_URL"], config["LANGUAGE"])
        self.on_caption = on_caption or (lambda record: None)

        self.transcript: list = []                 # [{"start","end","text"}], ordered
        self.transcript_lock = threading.Lock()
        self.live_transcript_path = Path(session_dir) / "transcript_live.jsonl"

        self._buffer = np.zeros(0, dtype=np.float32)
        self._buffer_start_sample = 0              # absolute position of _buffer[0]
        self._pending = collections.deque()        # (start_sample, chunk) waiting to be sent
        self._previous_text = ""
        self._stream_ended = False
        self.server_ok = True
        self.skipped_silent_chunks = 0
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
                    if self.server_ok:
                        print(f"[client] server unreachable ({type(error).__name__}); "
                              f"recording continues, chunks queued for retry")
                    self.server_ok = False
                    self._drain_queue(wait_sec=retry_delay_sec)   # keep buffering meanwhile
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
        """Cut as many chunks as possible from the buffer; flush everything at end."""
        while len(self._buffer) > 0:
            max_chunk_samples = int((self.config["CHUNK_SEC"] + self.config["MAX_CHUNK_EXTRA_SEC"])
                                    * SAMPLE_RATE)
            cut = find_cut_point(self._buffer[:max_chunk_samples], self.config["CHUNK_SEC"],
                                 self.config["MAX_CHUNK_EXTRA_SEC"], self.config["SILENCE_RMS"],
                                 force=self._stream_ended)
            if cut is None:
                return
            chunk = self._buffer[:cut]
            if is_silent(chunk, self.config["SILENCE_RMS"]):
                self.skipped_silent_chunks += 1
            else:
                self._pending.append((self._buffer_start_sample, chunk))
            self._buffer = self._buffer[cut:]
            self._buffer_start_sample += cut

    def _transcribe_chunk(self, start_sample: int, chunk: np.ndarray) -> None:
        prompt = build_prompt(self._previous_text, self.glossary)
        request_start = time.perf_counter()
        result = self.client.transcribe(chunk, prompt=prompt, beam_size=1)
        request_sec = time.perf_counter() - request_start
        chunk_offset_sec = start_sample / SAMPLE_RATE
        # Minimal timing output: chunk position, audio length and round-trip time
        print(f"    (chunk @{format_timestamp(chunk_offset_sec)}: {len(chunk) / SAMPLE_RATE:.1f}s audio "
              f"-> {request_sec:.2f}s)", flush=True)

        new_records = [{"start": round(chunk_offset_sec + seg["start"], 2),
                        "end": round(chunk_offset_sec + seg["end"], 2),
                        "text": seg["text"]}
                       for seg in result.get("segments", []) if seg["text"].strip()]
        if not new_records:
            return
        with self.transcript_lock:
            self.transcript.extend(new_records)
        with open(self.live_transcript_path, "a", encoding="utf-8") as live_file:
            for record in new_records:
                live_file.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._previous_text = result.get("text", "")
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

    @property
    def duration_sec(self) -> float:
        return len(self.audio) / SAMPLE_RATE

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
