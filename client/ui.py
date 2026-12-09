"""
Local Gradio page: live captions, running summary, final questions, final note.

Purpose : a simple web UI on top of LectureSession for people who prefer not to use the terminal.
Inputs  : browser controls - source (microphone / audio file upload / local path), file speed,
          microphone device index, Start / Stop buttons.
Outputs : http://127.0.0.1:7860 showing live captions, running summary and speaker insights,
          question candidates -> final questions, and the final lecture note (refreshed every 1 s).
Author  : Kwon Junhyuk (Part C - LLM processing & outputs)

Audio is captured on this computer with sounddevice (same LectureSession as the CLI); the browser
page only displays state. Part B's LectureSession is not in this folder: part_b_stub.py replays the
sample transcript instead. The final integration changes only the import lines.

Run:  python client/ui.py      (or, in the final app, python client/app.py --ui)
"""

import threading

import gradio as gr

from common import format_timestamp, load_config, openai_available
from summarizer import format_questions
# Part B stand-ins; replaced by `from stream_client import TranscriptionClient` and
# `from app import LectureSession` in the final integration
from part_b_stub import LectureSession, TranscriptionClient


class UIController:
    """Holds the single active session (this is a local, single-user app)."""

    def __init__(self):
        self.config = load_config()
        self.session = None
        self.phase = "idle"            # idle -> recording -> finalizing -> post -> done
        self.message = ""

    # ---- button handlers ----
    def start(self, mode: str, audio_file, file_path_text: str, speed: float, device_index: str):
        if self.phase in ("recording", "finalizing"):
            return
        file_path = (audio_file or file_path_text.strip().strip('"') or None) \
            if mode == "Audio file" else None
        if mode == "Audio file" and not file_path:
            self.message = "Choose an audio file first."
            return
        device = int(device_index) if str(device_index).strip().isdigit() else None
        self.session = LectureSession(self.config, file_path=file_path, speed=speed,
                                      device=device, on_caption=lambda record: None)
        self.session.start()
        self.phase, self.message = "recording", ""

    def stop(self):
        if self.phase != "recording":
            return
        self.phase = "finalizing"
        threading.Thread(target=self._finish, daemon=True).start()

    def _finish(self):
        """Flush + final LLM call, then post-lecture processing (runs in background)."""
        self.session.stop()
        self.phase = "post"
        self.session.start_post_processing().join()
        self.phase = "done"

    # ---- periodic refresh (gr.Timer, every second) ----
    def refresh(self):
        session = self.session
        if session is None:
            return self._status_text(), "", "", "", ""
        if self.phase == "recording" and session.source_finished():
            self.stop()                                # file mode reached the end

        records = session.transcriber.snapshot()
        captions = "\n".join(f"[{format_timestamp(r['start'])}] {r['text']}" for r in records)

        summarizer = session.summarizer
        summary_md = summarizer.summary or (
            "_Running summary appears every SUMMARY_INTERVAL_SEC._" if summarizer.enabled
            else "_OPENAI_API_KEY not set - summary disabled._")
        if summarizer.speaker_insights:
            summary_md += "\n\n**Speaker's opinions & experience**\n" + "\n".join(
                f"- {item}" for item in summarizer.speaker_insights)

        questions_md = ""
        if summarizer.questions:
            title = "**Final questions**" if self.phase in ("post", "done") else "**Candidates so far**"
            questions_md = title + "\n\n" + format_questions(summarizer.questions)

        note_md = ""
        if self.phase == "done" and session.post_processor and session.post_processor.note_path:
            note_md = session.post_processor.note_path.read_text(encoding="utf-8")
        elif self.phase == "post" and session.post_processor:
            note_md = f"_{session.post_processor.status}..._"
        return self._status_text(), captions, summary_md, questions_md, note_md

    def _status_text(self) -> str:
        if self.session is None:
            return f"**Idle.** {self.message}"
        elapsed = format_timestamp(self.session.sink.duration_sec)
        server_state = "" if self.session.transcriber.server_ok else " | server unreachable - retrying"
        labels = {"recording": f"🔴 Recording {elapsed}{server_state}",
                  "finalizing": "⏳ Generating final summary & questions...",
                  "post": "📝 Final questions ready. Re-transcribing for the final note...",
                  "done": f"✅ Done. Files in `{self.session.session_dir}`"}
        return f"**{labels.get(self.phase, self.phase)}** {self.message}"


def launch_ui():
    controller = UIController()
    try:
        server_info = TranscriptionClient(controller.config["SERVER_URL"],
                                          controller.config["LANGUAGE"]).health()
        server_line = f"Whisper server: {server_info['model']} on {server_info['device']}"
    except Exception:
        server_line = f"⚠️ Whisper server {controller.config['SERVER_URL']} unreachable"
    llm_line = "LLM: on" if openai_available() else "⚠️ LLM off (no OPENAI_API_KEY)"

    with gr.Blocks(title="Lecture Assistant") as demo:
        gr.Markdown(f"# Lecture Assistant\n{server_line} · {llm_line}")
        with gr.Row():
            mode = gr.Radio(["Microphone", "Audio file"], value="Microphone", label="Source")
            with gr.Column():
                audio_file = gr.File(label="Audio file (file mode)", type="filepath")
                file_path_text = gr.Textbox(label="...or local file path")
            speed = gr.Slider(0, 8, value=1, step=0.5, label="File speed (0 = max)")
            device_index = gr.Textbox(label="Mic device index (blank = default)")
        with gr.Row():
            start_button = gr.Button("Start", variant="primary")
            stop_button = gr.Button("Stop", variant="stop")
        status = gr.Markdown()
        with gr.Row():
            captions = gr.Textbox(label="Live captions", lines=20, max_lines=20, autoscroll=True)
            with gr.Column():
                summary = gr.Markdown(label="Running summary")
                questions = gr.Markdown(label="Questions")
        with gr.Accordion("Final lecture note", open=False):
            note = gr.Markdown()

        outputs = [status, captions, summary, questions, note]
        start_button.click(lambda *a: (controller.start(*a), controller.refresh())[1],
                           [mode, audio_file, file_path_text, speed, device_index], outputs)
        stop_button.click(lambda: (controller.stop(), controller.refresh())[1], None, outputs)
        gr.Timer(1.0).tick(controller.refresh, None, outputs)

    demo.launch(server_name="127.0.0.1", server_port=7860, inbrowser=True)


if __name__ == "__main__":
    launch_ui()
