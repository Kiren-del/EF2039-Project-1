"""
Stand-in for Part B's streaming client, so Part C can run on its own.

Purpose : the few Part B pieces that summarizer.py and ui.py use, in a simplified form
          (shared/interfaces.md section 5). Not part of the final repository.
          - TranscriptionClient, build_prompt, is_silent, split_on_silence : simple versions of the
            helpers used by the post-lecture re-transcription (fixed-length pieces, RMS check).
          - LectureSession : replays samples/sample_transcript.json as if it were a live lecture,
            with the real LiveSummarizer / PostLectureProcessor from summarizer.py.
Inputs  : config, the sample transcript and sample WAV (or the WAV chosen in the UI).
Outputs : the same attributes and methods as Part B's LectureSession, used by ui.py.
Author  : Kwon Junhyuk (Part C - LLM processing & outputs)
"""

import json
import shutil
import threading
import time

import numpy as np
import requests

from common import PROJECT_ROOT, SAMPLE_RATE, load_glossary, new_session_dir, to_wav_bytes


# ---------------------------------------------------------------------------
# Simplified helpers (Part B has the real, pause-aware versions)
# ---------------------------------------------------------------------------
class TranscriptionClient:
    def __init__(self, server_url: str, language: str, timeout_sec: float = 120):
        self.server_url, self.language, self.timeout_sec = server_url.rstrip("/"), language, timeout_sec

    def health(self) -> dict:
        return requests.get(f"{self.server_url}/health", timeout=5).json()

    def transcribe(self, audio: np.ndarray, prompt: str = "", beam_size: int = 1) -> dict:
        response = requests.post(f"{self.server_url}/transcribe",
                                 files={"audio": ("chunk.wav", to_wav_bytes(audio), "audio/wav")},
                                 data={"prompt": prompt, "beam_size": str(beam_size),
                                       "language": self.language},
                                 timeout=self.timeout_sec)
        response.raise_for_status()
        return response.json()


def build_prompt(previous_text: str, glossary: list, max_chars: int = 200) -> str:
    return f"{', '.join(glossary)}. {previous_text[-max_chars:]}".strip(". ")


def is_silent(audio: np.ndarray, silence_rms: float) -> bool:
    return len(audio) == 0 or float(np.sqrt(np.mean(audio ** 2))) < silence_rms


def split_on_silence(audio: np.ndarray, target_sec: float, max_extra_sec: float,
                     silence_rms: float) -> list:
    """Fixed-length pieces (the real version cuts at pauses)."""
    piece_samples = int(target_sec * SAMPLE_RATE)
    return [(start, audio[start:start + piece_samples]) for start in range(0, len(audio), piece_samples)]


# ---------------------------------------------------------------------------
# Fake session: replays the sample transcript instead of recording
# ---------------------------------------------------------------------------
class _ReplayTranscriber:
    def __init__(self):
        self.records: list = []
        self.server_ok = True

    def snapshot(self) -> list:
        return list(self.records)


class _ReplaySink:
    def __init__(self):
        self.duration_sec = 0.0


class LectureSession:
    """Same interface as Part B's LectureSession; audio input is replaced by a transcript replay."""

    def __init__(self, config: dict, file_path: str = None, speed: float = 1.0, device=None,
                 on_caption=None):
        from summarizer import LiveSummarizer   # imported here to avoid a circular import

        self.config = config
        self.glossary = load_glossary(config)
        self.session_dir = new_session_dir(config)
        self.wav_path = self.session_dir / "recording.wav"
        shutil.copy(file_path or PROJECT_ROOT / "samples" / "sample_lecture.wav", self.wav_path)
        with open(PROJECT_ROOT / "samples" / "sample_transcript.json", encoding="utf-8") as transcript_file:
            self._records = json.load(transcript_file)
        self.speed = speed if speed > 0 else 100.0
        self.is_file_mode = True
        self.sink = _ReplaySink()
        self.transcriber = _ReplayTranscriber()
        self.summarizer = LiveSummarizer(config, self.glossary, self.transcriber.snapshot, self.session_dir)
        self.post_processor = None
        self.final_state = None
        self.start_time = None
        self._finished = threading.Event()
        self._stop_event = threading.Event()

    def start(self) -> None:
        self.start_time = time.monotonic()
        self.summarizer.start()
        threading.Thread(target=self._replay, daemon=True).start()

    def _replay(self) -> None:
        for record in self._records:
            while time.monotonic() - self.start_time < record["start"] / self.speed:
                if self._stop_event.wait(0.05):
                    self._finished.set()
                    return
                self.sink.duration_sec = (time.monotonic() - self.start_time) * self.speed
            self.transcriber.records.append(record)
        self._finished.set()

    def source_finished(self) -> bool:
        return self._finished.is_set()

    def stop(self) -> dict:
        self._stop_event.set()
        self._finished.wait()
        self.final_state = self.summarizer.finalize()
        return self.final_state

    def start_post_processing(self) -> threading.Thread:
        from summarizer import PostLectureProcessor

        self.post_processor = PostLectureProcessor(
            self.config, self.glossary, self.session_dir, self.wav_path,
            self.final_state or self.summarizer.state(), self.transcriber.snapshot())
        worker = threading.Thread(target=self.post_processor.run, daemon=True)
        worker.start()
        return worker
