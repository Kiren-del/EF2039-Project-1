# Team contract: interfaces and data formats

Purpose: the agreement that lets the three parts be developed on three computers at the
same time. It is written first and changes rarely. If it has to change, all three members
agree first.
Author: Team (Kwon Junhyuk, Shim Gyuho, Jo Yumin)

## 1. Who owns which file (paths in the final repository)

| Owner | Files |
|---|---|
| Shared (all) | `config.yaml`, `client/common.py`, `tools/mock_server.py`, `tools/make_sample.ps1`, `glossary/terms.txt`, `samples/`, `requirements.txt`, `.env.example`, `.gitignore`, `docs/interfaces.md` |
| Part A, Shim Gyuho | `server/transcribe_server.py`, `server/transcribe_file.py`, `environment.yml`, `analysis/*.py` |
| Part B, Jo Yumin | `client/recorder.py`, `client/stream_client.py`, `client/app.py` |
| Part C, Kwon Junhyuk | `client/summarizer.py`, `client/ui.py` |
| Integration (final) | `README.md`, `start.bat`, and the import lines that replace the stubs |

A member edits only their own files. Shared files change only by team agreement.

## 2. Whisper server API (Part A provides it, Parts B and C call it)

### `GET /health`
```json
{"status": "ok", "backend": "faster-whisper", "model": "large-v3-turbo", "device": "cuda"}
```

### `POST /transcribe` (multipart/form-data)

| Field | Type | Meaning |
|---|---|---|
| `audio` | file | WAV bytes, 16 kHz, mono, 16-bit PCM |
| `prompt` | str | Whisper `initial_prompt`: glossary terms plus the end of the previous chunk's text |
| `beam_size` | int, optional (default 1) | 1 for live chunks, `FINAL_BEAM_SIZE` (5) for post-lecture re-transcription |
| `language` | str, optional | Language code. If empty, the server uses `LANGUAGE` from config |

Response:
```json
{"text": "full chunk text",
 "segments": [{"start": 0.0, "end": 6.84, "text": "first sentence"}]}
```
Segment times are seconds from the start of the uploaded chunk. A response with no speech is
`{"text": "", "segments": []}`. Invalid audio returns HTTP 400.

## 3. Transcript record (Part B produces it, Part C consumes it)

```json
{"start": 12.3, "end": 18.9, "text": "..."}
```
Times are seconds from the start of the recording. A transcript is a list of records ordered
by `start`. Files that use it:
- live transcript: `outputs/<session>/transcript_live.jsonl`, one record per line
- final transcript: `outputs/<session>/transcript_final.json`, a JSON list
- sample data: `samples/sample_transcript.json`, a JSON list

## 4. LLM result (Part C)

```json
{"summary": "- bullet\n- bullet",
 "speaker_insights": ["speaker's own opinion or experience"],
 "corrections": [{"original": "파이터워치", "corrected": "PyTorch"}],
 "questions": [{"question": "...", "evidence_time": 66.0}]}
```
Saved as `outputs/<session>/summary.json`. `evidence_time` is the `start` of the transcript
line that prompted the question.

## 5. Hand-off between Part B and Part C at runtime

Part C's `LiveSummarizer(config, glossary, get_transcript, session_dir)` is given a function
`get_transcript()` that returns the current list of transcript records. Part B passes
`StreamTranscriber.snapshot`. The summarizer has these methods:
- `start()`
- `finalize()`, which returns the LLM result
- `state()`

Part B also shows each new record through an `on_caption(record)` callback.

`PostLectureProcessor(config, glossary, session_dir, wav_path, live_state, live_transcript)`
has a `run()` method that returns the path of `lecture_note.md`, and a `status` string.

While developing alone, Part B uses `client/summarizer_stub.py` and Part C uses
`client/part_b_stub.py`. Both follow the interfaces above, and neither goes into the final
repository.

## 6. Configuration

All settings are in `config.yaml`. Any key can be overridden by an environment variable of the
same name (client and server). `OPENAI_API_KEY` comes only from `.env`, which is never committed. Without a key
the app runs in transcription-only mode and says so.

## 7. Output folder

Each run writes to `outputs/<YYYYmmdd_HHMMSS>/`:
- `recording.wav`
- `transcript_live.jsonl`
- `summary.json`
- `transcript_final.json`
- `lecture_note.md`
