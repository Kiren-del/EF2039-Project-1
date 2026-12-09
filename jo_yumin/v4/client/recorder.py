"""
Continuous audio capture.

Purpose : record without ever blocking on the network or the model.
          - AudioSink   : the single destination for audio blocks. It (a) appends every block to one
            full-length WAV file and (b) pushes the block to a queue for the transcriber.
          - MicRecorder : sounddevice InputStream (16 kHz mono) whose callback only feeds the sink.
Inputs  : microphone (sounddevice device index or default) or blocks pushed by FileFeeder.
Outputs : outputs/<session>/recording.wav (always saved) and a queue of float32 blocks ending
          with END_OF_STREAM.
Author  : Jo Yumin (Part B - recording & streaming client)
"""

import queue
import threading
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf

from common import SAMPLE_RATE

END_OF_STREAM = None   # sentinel pushed to the queue when recording stops


class AudioSink:
    """Writes blocks to a WAV file and forwards them to the transcription queue."""

    def __init__(self, wav_path: Path):
        self.wav_path = Path(wav_path)
        self.audio_queue: "queue.Queue[np.ndarray | None]" = queue.Queue()
        self._wav_file = sf.SoundFile(self.wav_path, mode="w", samplerate=SAMPLE_RATE,
                                      channels=1, subtype="PCM_16")
        self._lock = threading.Lock()
        self.samples_written = 0

    def push(self, block: np.ndarray) -> None:
        mono_block = block.reshape(-1).astype(np.float32, copy=False)
        with self._lock:
            if self._wav_file.closed:
                return
            self._wav_file.write(mono_block)
            self.samples_written += len(mono_block)
        self.audio_queue.put(mono_block.copy())

    def close(self) -> None:
        """Finish the WAV file and tell the transcriber no more audio is coming."""
        with self._lock:
            if not self._wav_file.closed:
                self._wav_file.close()
        self.audio_queue.put(END_OF_STREAM)

    @property
    def duration_sec(self) -> float:
        return self.samples_written / SAMPLE_RATE


class MicRecorder:
    """Records from the default (or given) input device into an AudioSink."""

    def __init__(self, sink: AudioSink, device=None, block_sec: float = 0.1):
        self.sink = sink
        self.device = device
        self.block_size = int(SAMPLE_RATE * block_sec)
        self._stream = None
        self.current_level = 0.0   # RMS of the latest block, for a simple level meter
        self.peak_level = 0.0      # loudest block so far (detects a muted microphone)

    def _callback(self, indata, frames, time_info, status) -> None:
        # Keep this callback minimal: no network, no model, no printing on the hot path.
        self.current_level = float(np.sqrt(np.mean(indata ** 2)))
        self.peak_level = max(self.peak_level, self.current_level)
        self.sink.push(indata[:, 0])

    def start(self) -> None:
        self._stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                                      blocksize=self.block_size, device=self.device,
                                      callback=self._callback)
        self._stream.start()

    def stop(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        self.sink.close()


def list_input_devices() -> str:
    """Human-readable list of input devices (for --list-devices)."""
    lines = []
    for index, device_info in enumerate(sd.query_devices()):
        if device_info["max_input_channels"] > 0:
            marker = "*" if index == sd.default.device[0] else " "
            lines.append(f"{marker} [{index}] {device_info['name']}")
    return "\n".join(lines)
