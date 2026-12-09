"""
LLM stage (OpenAI Python SDK): correction, summary, questions, final note.

Purpose : everything that happens after text exists.
          - LiveSummarizer : every SUMMARY_INTERVAL_SEC, sends only the NEW transcript lines plus the
            running notes to the LLM, which (1) lists likely mis-transcriptions using the glossary,
            (2) updates the running summary, (3) updates question candidates. finalize() runs one
            small, fast call right after the lecture -> 3-5 recommended questions.
          - PostLectureProcessor : background job after the lecture - re-transcribes the full WAV
            through the Whisper server with a larger beam, corrects it with the LLM (listing every
            change), and exports the final Markdown note.
Inputs  : transcript records {"start", "end", "text"}; glossary; config keys OPENAI_MODEL,
          SUMMARY_INTERVAL_SEC, SERVER_URL, FINAL_BEAM_SIZE, SILENCE_RMS; OPENAI_API_KEY (.env);
          recording.wav for the post-lecture step.
Outputs : LLM result {"summary", "speaker_insights", "corrections", "questions"} saved as
          outputs/<session>/summary.json; transcript_final.json; lecture_note.md.
          Without OPENAI_API_KEY the LLM steps are skipped (transcription-only mode).
Author  : Kwon Junhyuk (Part C - LLM processing & outputs)

Offline demo (replays a transcript as if it were streaming, then runs the post-lecture step):
  python client/summarizer.py --transcript samples/sample_transcript.json --speed 20
"""

import argparse
import json
import threading
import time
from datetime import datetime
from pathlib import Path

import soundfile as sf

from common import (PROJECT_ROOT, SAMPLE_RATE, format_timestamp, load_audio_file, load_config,
                    load_glossary, new_session_dir, openai_available)
# Part B stand-in; replaced by `from stream_client import ...` in the final integration
from part_b_stub import TranscriptionClient, build_prompt, is_silent, split_on_silence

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

CORRECTION_SYSTEM_PROMPT = """You correct automatic speech recognition errors in a lecture
transcript. Only fix words that are very likely mis-recognized (homophones, broken technical
terms - use the glossary). Do NOT add, remove, summarize or rephrase anything. Keep line ids.
Return JSON only:
{"lines": [{"id": int, "text": str}], "corrections": [{"original": str, "corrected": str}]}
Return only the lines you changed in "lines", and list every change in "corrections"."""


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
# Post-lecture processing: re-transcribe -> correct -> Markdown note
# ---------------------------------------------------------------------------
class PostLectureProcessor:
    def __init__(self, config: dict, glossary: list, session_dir: Path, wav_path: Path,
                 live_state: dict, live_transcript: list):
        self.config = config
        self.glossary = glossary
        self.session_dir = Path(session_dir)
        self.wav_path = Path(wav_path)
        self.live_state = live_state
        self.live_transcript = live_transcript
        self.status = "waiting"
        self.note_path = None

    def run(self) -> Path:
        self.status = "re-transcribing full recording"
        records = self.retranscribe()
        if not records:                      # server unavailable -> fall back to live captions
            records = self.live_transcript
        corrections = []
        if openai_available() and records:
            self.status = "correcting transcript with LLM"
            records, corrections = self.correct(records)
        self.status = "writing Markdown note"
        self.note_path = self.write_markdown(records, corrections)
        self.status = "done"
        return self.note_path

    def retranscribe(self) -> list:
        """Whole-file pass with beam search and ~30 s silence-cut pieces."""
        client = TranscriptionClient(self.config["SERVER_URL"], self.config["LANGUAGE"])
        audio = load_audio_file(str(self.wav_path))
        records, previous_text = [], ""
        try:
            for start_sample, piece in split_on_silence(audio, 30, 5, self.config["SILENCE_RMS"]):
                if is_silent(piece, self.config["SILENCE_RMS"]):
                    continue
                result = client.transcribe(piece, prompt=build_prompt(previous_text, self.glossary),
                                           beam_size=self.config["FINAL_BEAM_SIZE"])
                offset_sec = start_sample / SAMPLE_RATE
                records.extend({"start": round(offset_sec + seg["start"], 2),
                                "end": round(offset_sec + seg["end"], 2), "text": seg["text"]}
                               for seg in result["segments"] if seg["text"].strip())
                previous_text = result["text"]
        except Exception as error:
            print(f"[post] re-transcription failed ({error}); using live transcript instead")
            return []
        with open(self.session_dir / "transcript_final.json", "w", encoding="utf-8") as out_file:
            json.dump(records, out_file, ensure_ascii=False, indent=2)
        return records

    def correct(self, records: list, block_chars: int = 3000):
        """LLM correction in blocks of lines; only changed lines come back."""
        llm = LLMClient(self.config["OPENAI_MODEL"])
        corrected_records = [dict(record) for record in records]
        all_corrections = []
        block_start = 0
        while block_start < len(records):
            # gather lines until the block reaches ~block_chars characters
            block_end, block_length = block_start, 0
            while block_end < len(records) and block_length < block_chars:
                block_length += len(records[block_end]["text"])
                block_end += 1
            numbered_lines = "\n".join(f"{line_id}: {records[line_id]['text']}"
                                       for line_id in range(block_start, block_end))
            user_prompt = (f"CORRECTION_TASK\nGLOSSARY: {', '.join(self.glossary)}\n\n"
                           f"LINES:\n{numbered_lines}")
            try:
                result = llm.ask_json(CORRECTION_SYSTEM_PROMPT, user_prompt)
                for line in result.get("lines", []):
                    line_id = int(line.get("id", -1))
                    if block_start <= line_id < block_end and line.get("text"):
                        corrected_records[line_id]["text"] = line["text"]
                all_corrections.extend(result.get("corrections", []))
            except Exception as error:
                print(f"[post] correction block failed, keeping original text: {error}")
            block_start = block_end
        return corrected_records, all_corrections

    def write_markdown(self, records: list, corrections: list) -> Path:
        duration_sec = sf.info(str(self.wav_path)).duration
        lines = [f"# Lecture note - {datetime.now():%Y-%m-%d %H:%M}", "",
                 f"- Recording: `{self.wav_path.name}`",
                 f"- Duration: {format_timestamp(duration_sec)}", ""]

        lines += ["## Summary", "", self.live_state.get("summary") or "_(LLM summary not available)_", ""]
        if self.live_state.get("speaker_insights"):
            lines += ["## Speaker's opinions & practical experience", ""]
            lines += [f"- {insight}" for insight in self.live_state["speaker_insights"]] + [""]
        if self.live_state.get("questions"):
            lines += ["## Recommended questions", "", format_questions(self.live_state["questions"]), ""]

        all_corrections = self.live_state.get("corrections", []) + corrections
        if all_corrections:
            lines += ["## Transcription corrections", "", "| Original | Corrected |", "|---|---|"]
            seen_pairs = set()
            for item in all_corrections:
                pair = (item.get("original", ""), item.get("corrected", ""))
                if pair not in seen_pairs:
                    seen_pairs.add(pair)
                    lines.append(f"| {pair[0]} | {pair[1]} |")
            lines.append("")

        lines += ["## Full transcript", ""]
        lines += [f"**[{format_timestamp(record['start'])}]** {record['text']}  " for record in records]

        note_path = self.session_dir / "lecture_note.md"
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
    parser.add_argument("--wav", default=str(PROJECT_ROOT / "samples" / "sample_lecture.wav"),
                        help="recording used for the post-lecture re-transcription")
    parser.add_argument("--speed", type=float, default=20.0, help="replay speed (0 = instant)")
    parser.add_argument("--no-post", action="store_true", help="skip re-transcription and note")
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

    # ---- post-lecture: re-transcribe the WAV, correct, write the note ----
    if not args.no_post:
        processor = PostLectureProcessor(config, glossary, session_dir, Path(args.wav),
                                         final_state, list(live_records))
        print(f"\n[post] final note: {processor.run()}")


if __name__ == "__main__":
    main()
