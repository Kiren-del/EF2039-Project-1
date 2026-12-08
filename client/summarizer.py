"""
LLM stage (OpenAI Python SDK) - v2: structured result, corrections, Markdown note.

Purpose : turn a finished transcript into a reviewable lecture note. The LLM returns JSON with
          a summary of general background, the speaker's own opinions / experience kept separate,
          glossary-based corrections of likely mis-transcriptions (every change listed, nothing
          invented), and questions with the timestamp that prompted them.
Inputs  : --transcript <JSON list of {"start", "end", "text"}> (default samples/sample_transcript.json);
          glossary/terms.txt; config key OPENAI_MODEL; OPENAI_API_KEY (.env).
Outputs : outputs/<session>/summary.json  {"summary", "speaker_insights", "corrections", "questions"}
          outputs/<session>/lecture_note.md and the same content on the console.
Author  : Kwon Junhyuk (Part C - LLM processing & outputs)

Usage:
  python client/summarizer.py --transcript samples/sample_transcript.json
"""

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

from common import (PROJECT_ROOT, format_timestamp, load_config, load_glossary, new_session_dir,
                    openai_available)

# ---------------------------------------------------------------------------
# Prompt: strict rules so the model corrects but never invents content
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """You are a lecture assistant. You receive the speech-to-text transcript of a
lecture with timestamps. Write all output in the same language as the lecture.

Rules:
1. Corrections: the transcript comes from automatic speech recognition. Only fix words that are
   very likely mis-recognized (use the glossary and context). Never add, remove or rephrase
   content. List EVERY change as {"original", "corrected"}. If unsure, do not change it.
2. Summary: a concise bullet-style text (use "- " bullets) of the general background /
   textbook knowledge in the lecture.
3. speaker_insights: separately list the speaker's OWN opinions, judgments, and practical
   experience (e.g. "in my experience...", "I usually...").
4. questions: 3 to 5 good questions a student could ask the speaker. Target points the lecture
   left unclear, unsupported, or debatable - not things already answered. Each needs
   evidence_time = start time (seconds) of the transcript line that prompted it.

Respond with JSON only:
{"summary": str, "speaker_insights": [str], "corrections": [{"original": str, "corrected": str}],
 "questions": [{"question": str, "evidence_time": float}]}"""


def records_to_lines(records: list) -> str:
    return "\n".join(f"[{record['start']:.1f}s] {record['text']}" for record in records)


def format_questions(questions: list) -> str:
    return "\n".join(f"{index}. {item['question']}  (@{format_timestamp(item.get('evidence_time', 0))})"
                     for index, item in enumerate(questions, 1))


# ---------------------------------------------------------------------------
# LLM call (JSON mode)
# ---------------------------------------------------------------------------
def analyze_transcript(records: list, glossary: list, model_name: str) -> dict:
    from openai import OpenAI
    client = OpenAI()   # reads OPENAI_API_KEY (and optional OPENAI_BASE_URL)
    user_prompt = f"GLOSSARY: {', '.join(glossary)}\n\nTRANSCRIPT:\n{records_to_lines(records)}"
    response = client.chat.completions.create(
        model=model_name,
        messages=[{"role": "system", "content": SYSTEM_PROMPT},
                  {"role": "user", "content": user_prompt}],
        response_format={"type": "json_object"},
        temperature=0.2,
    )
    return json.loads(response.choices[0].message.content)


# ---------------------------------------------------------------------------
# Markdown note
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize a transcript into a lecture note")
    parser.add_argument("--transcript", default=str(PROJECT_ROOT / "samples" / "sample_transcript.json"))
    args = parser.parse_args()

    # ---- load inputs ----
    config = load_config()
    with open(args.transcript, encoding="utf-8") as transcript_file:
        records = json.load(transcript_file)
    session_dir = new_session_dir(config)

    # ---- LLM analysis (skipped without a key: transcription-only note) ----
    state = {"summary": "", "speaker_insights": [], "corrections": [], "questions": []}
    if openai_available():
        call_start = time.perf_counter()
        state = analyze_transcript(records, load_glossary(config), config["OPENAI_MODEL"])
        print(f"[summary] LLM call took {time.perf_counter() - call_start:.1f}s")
    else:
        print("[summary] OPENAI_API_KEY not set - transcription-only note (no summary/questions).")

    # ---- save JSON + Markdown and show the result ----
    with open(session_dir / "summary.json", "w", encoding="utf-8") as summary_file:
        json.dump(state, summary_file, ensure_ascii=False, indent=2)
    note_path = write_markdown_note(session_dir, records, state)
    print(note_path.read_text(encoding="utf-8"))
    print(f"[summary] saved {note_path}")


if __name__ == "__main__":
    main()
