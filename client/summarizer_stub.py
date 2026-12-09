"""
Stand-in for Part C's summarizer, so Part B can run on its own.

Purpose : same interface as client/summarizer.py (shared/interfaces.md section 5), but no LLM:
          it keeps the transcript and writes a plain Markdown note. Not part of the final repo.
Inputs  : get_transcript() callable returning transcript records; session folder; WAV path.
Outputs : state dict in the LLM-result format (empty summary/questions), and
          outputs/<session>/lecture_note.md containing the live transcript.
Author  : Jo Yumin (Part B - recording & streaming client)
"""

from pathlib import Path

from common import format_timestamp


class LiveSummarizer:
    """No-op summarizer: start/finalize/state like the real one."""

    def __init__(self, config: dict, glossary: list, get_transcript, session_dir: Path):
        self.get_transcript = get_transcript
        self.enabled = False
        self.summary, self.speaker_insights, self.corrections, self.questions = "", [], [], []

    def start(self) -> None:
        pass

    def finalize(self) -> dict:
        print(f"[stub] summarizer stub: {len(self.get_transcript())} transcript records received")
        return self.state()

    def state(self) -> dict:
        return {"summary": self.summary, "speaker_insights": self.speaker_insights,
                "corrections": self.corrections, "questions": self.questions}


class PostLectureProcessor:
    """Writes the live transcript as a Markdown note (no re-transcription, no LLM)."""

    def __init__(self, config: dict, glossary: list, session_dir: Path, wav_path: Path,
                 live_state: dict, live_transcript: list):
        self.session_dir = Path(session_dir)
        self.live_transcript = live_transcript
        self.status = "waiting"
        self.note_path = None

    def run(self) -> Path:
        lines = ["# Lecture note (stub)", ""]
        lines += [f"**[{format_timestamp(r['start'])}]** {r['text']}  " for r in self.live_transcript]
        self.note_path = self.session_dir / "lecture_note.md"
        self.note_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        self.status = "done"
        return self.note_path


def format_questions(questions: list) -> str:
    return "\n".join(f"{index}. {item['question']}" for index, item in enumerate(questions, 1))
