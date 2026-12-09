"""
Lecture Assistant - command-line entry point.

Purpose : run one lecture session from the terminal.
Inputs  : --mic (record from the microphone, Enter to stop), --file <audio> (stream a file)
          or --ui (Gradio web page),
          --speed (file mode: 1 = real time, 0 = max), --device, --list-devices, --no-post;
          config.yaml and .env.
Outputs : live captions on the console; outputs/<session>/ with recording.wav,
          transcript_live.jsonl, summary.json, lecture_note.md (from the summarizer);
          the elapsed time from stop to final questions.
Author  : Jo Yumin (Part B - recording & streaming client); --ui hook added at integration

Pipeline:  audio source -> AudioSink (full WAV + queue) -> StreamTranscriber (Whisper server)
           -> live captions -> LiveSummarizer (LLM, periodic) -> final questions on stop
           -> PostLectureProcessor (re-transcribe + correct + Markdown note, background)

"""

import argparse
import sys
import threading
import time

from common import format_timestamp, load_config, load_glossary, new_session_dir, openai_available
from recorder import AudioSink, MicRecorder, list_input_devices
from stream_client import FileFeeder, StreamTranscriber, TranscriptionClient, print_caption
from summarizer import LiveSummarizer, PostLectureProcessor, format_questions


class LectureSession:
    """One recording session. Shared by the CLI and the Gradio UI."""

    def __init__(self, config: dict, file_path: str = None, speed: float = 1.0,
                 device=None, on_caption=print_caption):
        self.config = config
        self.glossary = load_glossary(config)
        self.session_dir = new_session_dir(config)
        self.wav_path = self.session_dir / "recording.wav"

        # Audio source -> sink -> transcriber -> summarizer
        self.sink = AudioSink(self.wav_path)
        if file_path:
            self.source = FileFeeder(self.sink, file_path, speed=speed)
        else:
            self.source = MicRecorder(self.sink, device=device)
        self.transcriber = StreamTranscriber(self.sink, config, self.glossary,
                                             self.session_dir, on_caption=on_caption)
        self.summarizer = LiveSummarizer(config, self.glossary, self.transcriber.snapshot,
                                         self.session_dir)
        self.post_processor = None
        self.final_state = None
        self.start_time = None

    @property
    def is_file_mode(self) -> bool:
        return isinstance(self.source, FileFeeder)

    def start(self) -> None:
        self.start_time = time.monotonic()
        self.transcriber.start()
        self.summarizer.start()
        self.source.start()

    def source_finished(self) -> bool:
        return self.is_file_mode and self.source.finished.is_set()

    def stop(self) -> dict:
        """Stop recording, flush remaining audio, and run the final LLM call."""
        if not self.source_finished():
            self.source.stop()                 # closes the sink -> END_OF_STREAM
        self.transcriber.wait_until_done()      # flush buffer + pending chunks
        self.final_state = self.summarizer.finalize()
        return self.final_state

    def start_post_processing(self) -> threading.Thread:
        """Re-transcribe + correct + export Markdown in a background thread."""
        self.post_processor = PostLectureProcessor(
            self.config, self.glossary, self.session_dir, self.wav_path,
            self.final_state or self.summarizer.state(), self.transcriber.snapshot())
        worker = threading.Thread(target=self.post_processor.run, name="post", daemon=True)
        worker.start()
        return worker


def check_server(config: dict) -> None:
    try:
        info = TranscriptionClient(config["SERVER_URL"], config["LANGUAGE"]).health()
        print(f"[client] server OK: {info}")
    except Exception:
        print(f"[client] WARNING: server {config['SERVER_URL']} unreachable. Recording anyway; "
              f"chunks will be retried when it comes back.")


def run_cli(args) -> None:
    config = load_config()
    check_server(config)
    if not openai_available():
        print("[client] WARNING: OPENAI_API_KEY not set - summary/questions disabled.")

    session = LectureSession(config, file_path=args.file, speed=args.speed, device=args.device)
    print(f"[client] session folder: {session.session_dir}")
    if session.is_file_mode:
        print(f"[client] file mode: {session.source.duration_sec:.0f}s audio at "
              f"{'max' if args.speed == 0 else str(args.speed) + 'x'} speed. Press Enter to stop early.")
    else:
        print("[client] recording... press Enter (or Ctrl+C) to stop.")

    # Wait for Enter in a separate thread. readline() returns "" at end of input
    # (no terminal, e.g. piped or background runs); only a real line means "stop".
    stop_requested = threading.Event()
    def wait_for_enter() -> None:
        if sys.stdin.readline():
            stop_requested.set()
    threading.Thread(target=wait_for_enter, daemon=True).start()
    session.start()
    mute_warning_shown = False
    try:
        while not stop_requested.is_set() and not session.source_finished():
            time.sleep(0.2)
            # Warn once if the microphone delivers only digital silence (muted / wrong device)
            elapsed_sec = time.monotonic() - session.start_time
            if (not session.is_file_mode and not mute_warning_shown and elapsed_sec > 5
                    and session.source.peak_level < 1e-3):
                print("[client] WARNING: microphone input is silent - is it muted? "
                      "Try --list-devices and --device <index>.")
                mute_warning_shown = True
    except KeyboardInterrupt:
        pass

    # ---- Lecture ended: flush + final questions ----
    stop_clicked = time.monotonic()
    print("\n[client] stopped. Flushing remaining audio and generating final questions...")
    final_state = session.stop()
    # Minimal timing output: how long the user waited for the final questions
    print(f"[client] recorded {format_timestamp(session.sink.duration_sec)}, "
          f"stop -> final questions in {time.monotonic() - stop_clicked:.1f}s\n")

    if final_state["summary"]:
        print("=== SUMMARY ===\n" + final_state["summary"] + "\n")
    if final_state["speaker_insights"]:
        print("=== SPEAKER'S OPINIONS / EXPERIENCE ===")
        print("\n".join(f"- {item}" for item in final_state["speaker_insights"]) + "\n")
    if final_state["questions"]:
        print("=== RECOMMENDED QUESTIONS ===\n" + format_questions(final_state["questions"]) + "\n")

    if args.no_post:
        print(f"[client] done. Files in {session.session_dir}")
        return
    print("[post] re-transcribing the full recording for the final note "
          "(Ctrl+C to skip; the WAV and live transcript are already saved)...")
    worker = session.start_post_processing()
    try:
        while worker.is_alive():
            worker.join(0.5)
        print(f"[post] final note: {session.post_processor.note_path}")
    except KeyboardInterrupt:
        print("[post] skipped.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Lecture Assistant")
    source_group = parser.add_mutually_exclusive_group()
    source_group.add_argument("--mic", action="store_true", help="record from microphone")
    source_group.add_argument("--file", help="audio file to stream through the pipeline")
    source_group.add_argument("--ui", action="store_true", help="launch the Gradio web UI")
    source_group.add_argument("--list-devices", action="store_true", help="list input devices")
    parser.add_argument("--speed", type=float, default=1.0,
                        help="file mode speed: 1 = real time, 4 = 4x, 0 = as fast as possible")
    parser.add_argument("--device", type=int, default=None, help="input device index (mic mode)")
    parser.add_argument("--no-post", action="store_true",
                        help="skip post-lecture re-transcription / Markdown note")
    args = parser.parse_args()

    if args.list_devices:
        print(list_input_devices())
    elif args.ui:
        from ui import launch_ui   # Part C's web page on top of the same LectureSession
        launch_ui()
    elif args.mic or args.file:
        run_cli(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
