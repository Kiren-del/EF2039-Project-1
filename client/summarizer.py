"""
LLM stage (OpenAI Python SDK) - v1: one-shot summary and questions.

Purpose : first test of the LLM step, offline: read a saved transcript and ask the model for a
          summary and questions a student could ask.
Inputs  : --transcript <JSON list of {"start", "end", "text"}> (default samples/sample_transcript.json);
          config key OPENAI_MODEL; OPENAI_API_KEY (.env).
Outputs : plain-text summary + questions printed to the console, and the time the call took.
Author  : Kwon Junhyuk (Part C - LLM processing & outputs)

Usage:
  python client/summarizer.py --transcript samples/sample_transcript.json
"""

import argparse
import json
import time

from common import PROJECT_ROOT, load_config, openai_available

PROMPT_TEMPLATE = """Below is the transcript of a lecture (speech-to-text, with start times in seconds).
Write, in the same language as the lecture:
1. SUMMARY: the main points as short bullets.
2. QUESTIONS: 3 to 5 questions a student could ask the speaker about points that were unclear
   or debatable, each with the time it refers to.

TRANSCRIPT:
{transcript}"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize a transcript with one LLM call")
    parser.add_argument("--transcript", default=str(PROJECT_ROOT / "samples" / "sample_transcript.json"))
    args = parser.parse_args()

    # ---- check the API key (the rest of the app works without it) ----
    config = load_config()
    if not openai_available():
        print("OPENAI_API_KEY not set - put it in .env to use the summary step.")
        return

    # ---- build the prompt from the transcript records ----
    with open(args.transcript, encoding="utf-8") as transcript_file:
        records = json.load(transcript_file)
    transcript_text = "\n".join(f"[{record['start']:.1f}s] {record['text']}" for record in records)

    # ---- one chat completion, plain-text answer ----
    from openai import OpenAI
    client = OpenAI()   # reads OPENAI_API_KEY (and optional OPENAI_BASE_URL)
    call_start = time.perf_counter()
    response = client.chat.completions.create(
        model=config["OPENAI_MODEL"],
        messages=[{"role": "user", "content": PROMPT_TEMPLATE.format(transcript=transcript_text)}],
    )
    print(response.choices[0].message.content)
    print(f"\n[summary] LLM call took {time.perf_counter() - call_start:.1f}s")


if __name__ == "__main__":
    main()
