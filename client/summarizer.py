"""
LLM stage (OpenAI Python SDK) - v3: incremental (live) summarizer.

Purpose : keep a running summary while the lecture is still going, so the final questions are
          ready within a few seconds of stopping.
          - LiveSummarizer : every SUMMARY_INTERVAL_SEC, sends only the NEW transcript lines plus the
            running notes to the LLM, which lists likely mis-transcriptions, updates the summary and
            speaker insights, and keeps up to 8 question candidates. finalize() runs one small, fast
            call (additions only) and picks the final 3-5 questions.
          - write_markdown_note : exports the notes and the live transcript as Markdown.
Inputs  : transcript records {"start", "end", "text"} (replayed from samples/sample_transcript.json
          to simulate a stream); glossary; config keys OPENAI_MODEL, SUMMARY_INTERVAL_SEC;
          OPENAI_API_KEY (.env).
Outputs : outputs/<session>/summary.json (updated after every call) and lecture_note.md;
          console: summary, speaker insights, questions and the stop -> final questions time.
          Without OPENAI_API_KEY the LLM steps are skipped (transcription-only mode).
Author  : Kwon Junhyuk (Part C - LLM processing & outputs)

Usage:
  python client/summarizer.py --transcript samples/sample_transcript.json --speed 20
  (set SUMMARY_INTERVAL_SEC=2 to see periodic updates during the short replay)
"""

import argparse
import json
import threading
import time
from datetime import datetime
from pathlib import Path


from common import (PROJECT_ROOT, format_timestamp, load_config, load_glossary, new_session_dir,
                    openai_available)

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------
SUMMARY_SYSTEM_PROMPT = """You are a lecture assistant. You receive the speech-to-text transcript
of a lecture in pieces, together with your running notes so far. Write all output in the same
language as the lecture.

Rules:
1. Corrections: the transcript comes from automatic speech recognition. Only fix words that are
   very likely mis-recognized (use the glossary and context). Never add, remove or rephrase
   content. List EVERY change as {"original", "corrected"}. If unsure, do not change it.
2. Summary: update the running summary so it covers the whole lecture so far. Keep it a concise
   bullet-style text (use "- " bullets). Describe general background / textbook knowledge here.
3. speaker_insights: separately list the speaker's OWN opinions, judgments, and practical
   experience (e.g. "in my experience...", "I usually..."). Return the full updated list.
4. questions: good questions a student could ask the speaker. Target points the lecture left
   unclear, unsupported, or debatable - not things already answered. Each needs
   evidence_time = start time (seconds) of the transcript line that prompted it.
   Return the full updated candidate list (at most 8), best first.

Respond with JSON only:
{"summary": str, "speaker_insights": [str], "corrections": [{"original": str, "corrected": str}],
 "questions": [{"question": str, "evidence_time": float}]}"""

# The final call must return within a few seconds, so instead of rewriting the whole summary
# the LLM returns only what the NEW lines add (short output = fast response).
FINAL_INSTRUCTION = """The lecture has ENDED. This is the final update, and speed matters:
- "summary": ONLY new "- " bullets for content in the NEW TRANSCRIPT LINES that the running
  summary does not cover yet ("" if nothing new). Do not repeat the running summary.
- "speaker_insights": ONLY new insights from the new lines ([] if none).
- "questions": exactly 3 to 5 of the best recommended questions for the WHOLE lecture."""

def records_to_lines(records: list) -> str:
    return "\n".join(f"[{record['start']:.1f}s] {record['text']}" for record in records)


class LLMClient:
    """Thin wrapper around the OpenAI chat API that always returns parsed JSON."""

    def __init__(self, model_name: str):
        from openai import OpenAI
        self.client = OpenAI()   # reads OPENAI_API_KEY (and optional OPENAI_BASE_URL)
        self.model_name = model_name

    def ask_json(self, system_prompt: str, user_prompt: str, retries: int = 2) -> dict:
        last_error = None
        for attempt in range(retries + 1):
            try:
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[{"role": "system", "content": system_prompt},
                              {"role": "user", "content": user_prompt}],
                    response_format={"type": "json_object"},
                    temperature=0.2,
                )
                return json.loads(response.choices[0].message.content)
            except Exception as error:   # network / rate limit / bad JSON
                last_error = error
                time.sleep(2 * (attempt + 1))
        raise RuntimeError(f"LLM call failed: {last_error}")


# ---------------------------------------------------------------------------
# Live (periodic) summarizer
# ---------------------------------------------------------------------------
class LiveSummarizer:
    def __init__(self, config: dict, glossary: list, get_transcript, session_dir: Path):
        self.config = config
        self.glossary = glossary
        self.get_transcript = get_transcript          # callable -> list of records
        self.session_dir = Path(session_dir)
        self.enabled = openai_available()
        self.llm = LLMClient(config["OPENAI_MODEL"]) if self.enabled else None

        # Running state, updated after each LLM call
        self.summary = ""
        self.speaker_insights: list = []
        self.corrections: list = []
        self.questions: list = []
        self.processed_count = 0                       # transcript records already sent
        self.last_update_time = None
        self.last_error = ""

        self._update_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, name="summarizer", daemon=True)

    def start(self) -> None:
        if self.enabled:
            self._thread.start()

    def _run(self) -> None:
        while not self._stop_event.wait(self.config["SUMMARY_INTERVAL_SEC"]):
            try:
                self.update(final=False)
            except Exception as error:
                self.last_error = str(error)
                print(f"[summary] update failed, will retry next interval: {error}")

    def update(self, final: bool = False) -> None:
        """Send new transcript lines + running notes to the LLM and merge the result."""
        with self._update_lock:
            transcript = self.get_transcript()
            new_records = transcript[self.processed_count:]
            if not new_records and not final:
                return
            user_prompt = "\n\n".join([
                f"GLOSSARY: {', '.join(self.glossary)}",
                f"RUNNING SUMMARY:\n{self.summary or '(none yet)'}",
                f"SPEAKER INSIGHTS SO FAR: {json.dumps(self.speaker_insights, ensure_ascii=False)}",
                f"QUESTION CANDIDATES SO FAR: {json.dumps(self.questions, ensure_ascii=False)}",
                f"NEW TRANSCRIPT LINES:\n{records_to_lines(new_records) or '(none)'}",
                FINAL_INSTRUCTION if final else "Update your notes with the new lines.",
            ])
            result = self.llm.ask_json(SUMMARY_SYSTEM_PROMPT, user_prompt)

            if final:   # final call returns only additions -> append them
                new_bullets = result.get("summary", "").strip()
                self.summary = "\n".join(part for part in (self.summary, new_bullets) if part)
                new_insights = [item for item in result.get("speaker_insights", [])
                                if item not in self.speaker_insights]   # skip exact repeats
                self.speaker_insights = self.speaker_insights + new_insights
            else:       # periodic call returns the full rewritten notes
                self.summary = result.get("summary", self.summary)
                self.speaker_insights = result.get("speaker_insights", self.speaker_insights)
            self.corrections.extend(result.get("corrections", []))
            self.questions = result.get("questions", self.questions)
            if final:
                self.questions = self.questions[:5]
            self.processed_count = len(transcript)
            self.last_update_time = datetime.now()
            self.save()

    def finalize(self) -> dict:
        """Stop the periodic thread and run the final quick update."""
        self._stop_event.set()
        if self.enabled:
            try:
                self.update(final=True)
            except Exception as error:
                self.last_error = str(error)
                print(f"[summary] final update failed: {error}")
        return self.state()

    def state(self) -> dict:
        return {"summary": self.summary, "speaker_insights": self.speaker_insights,
                "corrections": self.corrections, "questions": self.questions}

    def save(self) -> None:
        with open(self.session_dir / "summary.json", "w", encoding="utf-8") as summary_file:
            json.dump(self.state(), summary_file, ensure_ascii=False, indent=2)


def format_questions(questions: list) -> str:
    return "\n".join(f"{index}. {item['question']}  (@{format_timestamp(item.get('evidence_time', 0))})"
                     for index, item in enumerate(questions, 1))


# ---------------------------------------------------------------------------
# Markdown note (live transcript + LLM notes)
# ---------------------------------------------------------------------------
def write_markdown_note(session_dir: Path, records: list, state: dict) -> Path:
    duration_sec = records[-1]["end"] if records else 0
    lines = [f"# Lecture note - {datetime.now():%Y-%m-%d %H:%M}", "",
             f"- Duration: {format_timestamp(duration_sec)}", ""]
    lines += ["## Summary", "", state.get("summary") or "_(LLM summary not available)_", ""]
    if state.get("speaker_insights"):
        lines += ["## Speaker's opinions & practical experience", ""]
        lines += [f"- {insight}" for insight in state["speaker_insights"]] + [""]
    if state.get("questions"):
        lines += ["## Recommended questions", "", format_questions(state["questions"]), ""]
    if state.get("corrections"):
        lines += ["## Transcription corrections", "", "| Original | Corrected |", "|---|---|"]
        lines += [f"| {item.get('original', '')} | {item.get('corrected', '')} |" for item in state["corrections"]]
        lines.append("")
    lines += ["## Full transcript", ""]
    lines += [f"**[{format_timestamp(record['start'])}]** {record['text']}  " for record in records]
    note_path = Path(session_dir) / "lecture_note.md"
    note_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return note_path


# ---------------------------------------------------------------------------
# Offline demo: replay a saved transcript as a live stream
# ---------------------------------------------------------------------------
def replay_transcript(records: list, live_records: list, speed: float) -> None:
    """Append each record to live_records when its start time is reached (scaled by speed)."""
    start_time = time.monotonic()
    for record in records:
        if speed > 0:
            time.sleep(max(0.0, start_time + record["start"] / speed - time.monotonic()))
        live_records.append(record)
        print(f"[{format_timestamp(record['start'])}] {record['text']}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay a transcript through the LLM stage")
    parser.add_argument("--transcript", default=str(PROJECT_ROOT / "samples" / "sample_transcript.json"))
    parser.add_argument("--speed", type=float, default=20.0, help="replay speed (0 = instant)")
    args = parser.parse_args()

    # ---- set up the summarizer on a growing transcript ----
    config = load_config()
    glossary = load_glossary(config)
    session_dir = new_session_dir(config)
    with open(args.transcript, encoding="utf-8") as transcript_file:
        records = json.load(transcript_file)
    live_records: list = []
    summarizer = LiveSummarizer(config, glossary, lambda: list(live_records), session_dir)
    if not summarizer.enabled:
        print("[summary] OPENAI_API_KEY not set - transcription-only mode (no summary/questions).")

    # ---- "lecture": replay, with periodic updates in the background ----
    summarizer.start()
    replay_transcript(records, live_records, args.speed)

    # ---- "stop": one fast final call ----
    stop_clicked = time.monotonic()
    final_state = summarizer.finalize()
    print(f"\n[summary] stop -> final questions in {time.monotonic() - stop_clicked:.1f}s")
    print("=== SUMMARY ===\n" + (final_state["summary"] or "(none)"))
    print("=== SPEAKER'S OPINIONS / EXPERIENCE ===\n"
          + "\n".join(f"- {item}" for item in final_state["speaker_insights"]))
    print("=== RECOMMENDED QUESTIONS ===\n" + format_questions(final_state["questions"]))

    # ---- export the note ----
    print(f"\n[summary] note: {write_markdown_note(session_dir, live_records, final_state)}")


if __name__ == "__main__":
    main()
