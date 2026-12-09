# Part B v4 (final): Pause-aware chunks, prompts, app.py CLI (Jo Yumin)

## What changed
- Chunk boundaries:
  - Each chunk is cut at a pause (a run of at least 120 ms of low-energy frames with an
    adaptive threshold) near `CHUNK_SEC`, waiting at most `MAX_CHUNK_EXTRA_SEC`.
  - If the speaker never pauses, the cut goes at the quietest frame.
  - Words are no longer split, so no overlap or de-duplication is needed.
  - Silent chunks are not sent at all (a hallucination guard on the client).
- `split_on_silence()`: the same cutting for a whole file, used by the post-lecture
  re-transcription.
- `build_prompt()`: glossary terms plus the last 200 characters of the previous chunk, sent as
  `prompt`.
- New `client/app.py`, the CLI entry point (`--mic`, `--file`, `--speed`, `--device`,
  `--list-devices`, `--no-post`). `LectureSession` wires source → sink → transcriber →
  summarizer and prints `stop -> final questions in X s`.
- Hand-off to Part C: `on_caption(record)` callback, plus `StreamTranscriber.snapshot` given to
  `LiveSummarizer` (see `docs/interfaces.md` section 5).
- `client/summarizer_stub.py` stands in for Part C so this folder runs alone. It is not copied
  to the final repo.

## Why
With fixed cuts, a sentence like "...어느 쪽이 더 효과적합을 / 과적인지는..." was split
mid-word, and Whisper produced nonsense on both sides. Passing the previous text keeps
terminology consistent across chunks.

## How to run / test
```bash
SERVER_URL=http://127.0.0.1:8001 python client/app.py --file samples/sample_lecture.wav --speed 8
```
Result with the mock: chunks of 8.0–10.4 s, all cut at sentence pauses. The stub received 10
records, and `recording.wav`, `transcript_live.jsonl` and a stub `lecture_note.md` were written.

## Suggested commits
- `feat(client): cut chunks at pauses and skip silent chunks`
- `feat(client): pass glossary + previous text as Whisper prompt`
- `feat(client): app.py CLI with LectureSession and summarizer hook`
