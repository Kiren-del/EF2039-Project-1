# Lecture Assistant

<img width="1906" height="640" alt="image" src="https://github.com/user-attachments/assets/ae898713-a4f6-4cee-8b46-8860953be6b7" />
<img width="1806" height="712" alt="image" src="https://github.com/user-attachments/assets/e2c6ba4f-151d-4ca7-a513-8b3c48c6c0e3" />

EF2039 Introduction to AI Programming, Term Project 01 ("AI Model to User Application").
Team: Kwon Junhyuk, Shim Gyuho, Jo Yumin.

Lecture Assistant transcribes a lecture **in near real time while you record**. As soon as you
press stop it shows a **summary** and **3–5 recommended questions**. After the lecture it
re-transcribes the whole recording for better accuracy and saves a Markdown note.

- **AI model:** [OpenAI Whisper](https://github.com/openai/whisper), with pre-trained weights.
  We install it **from source** from our team fork,
  **[toyct2/whisper](https://github.com/toyct2/whisper)**, which is a fork of `openai/whisper` pinned to
  release `v20250625`. The live server runs the same weights through
  [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (CTranslate2) for speed. Set
  `WHISPER_BACKEND: openai-whisper` to use the original PyTorch code instead.
- **Auxiliary component:** an LLM called through the OpenAI Python SDK. It corrects likely
  mis-transcriptions, writes the summary and suggests questions. The app also runs without it,
  in transcription-only mode.

## 1. How it works

```
 microphone / audio file
        │  sounddevice callback, 16 kHz mono                      [Part B: recorder.py]
        ▼
  AudioSink ──► recording.wav (full lecture, always saved)
        │ queue
        ▼
  StreamTranscriber ── ~10 s chunks cut at pauses, silent chunks skipped  [Part B: stream_client.py]
        │  POST /transcribe (WAV bytes + prompt = glossary + previous text)
        ▼
  Whisper server (FastAPI, GPU) ──► timestamped segments          [Part A: transcribe_server.py]
        │
        ▼  live captions + transcript_live.jsonl
  LiveSummarizer (LLM, every 5 min, only new lines)               [Part C: summarizer.py]
        │  corrections · summary · speaker insights · question candidates
        ▼  on STOP: flush last chunk + one small final LLM call
  Final summary + 3–5 questions (with timestamps)
        │
        ▼  background
  PostLectureProcessor ── re-transcribe full WAV (beam 5) ► LLM correction ► lecture_note.md
```

| Path | Owner | Role |
|---|---|---|
| `server/transcribe_file.py` | A | Baseline: transcribe one file with openai-whisper and time it |
| `server/transcribe_server.py` | A | FastAPI server: `POST /transcribe`, `GET /health`. Switches backend, picks CUDA or CPU, guards against hallucinations |
| `analysis/whisper_tensor_analysis.py` | A | Prints tensor shapes at every Whisper stage and saves a log-mel image |
| `analysis/benchmark_backends.py` | A | Latency and text for each 10 s chunk, per backend, written to CSV |
| `client/recorder.py` | B | `AudioSink` (full WAV plus queue) and `MicRecorder` |
| `client/stream_client.py` | B | Pause-aware chunking, server calls with retry, transcript merge, file mode |
| `client/app.py` | B | CLI entry point (`--mic`, `--file`, `--ui`), `LectureSession` |
| `client/summarizer.py` | C | Live LLM summary and questions, final call, post-lecture correction, Markdown note |
| `client/ui.py` | C | Gradio page: live captions, summary, questions, final note |
| `client/common.py`, `config.yaml`, `tools/`, `samples/`, `glossary/` | shared | Team contract: see `docs/interfaces.md` |

## 2. Hardware requirements

| Setup | Hardware | Model |
|---|---|---|
| GPU server (recommended) | NVIDIA GPU with at least 4 GB VRAM and a CUDA 12 driver. Tested on an RTX 4050 Laptop (6 GB) with driver 555.99 (CUDA 12.5) | `large-v3-turbo`, float16, about 2 GB VRAM |
| Local CPU only | Any recent laptop with at least 8 GB RAM | `small` (int8) or `base` |
| Client | Any laptop with a microphone. Windows 11 tested | none |

Disk: about 6 GB for the environments, plus about 1.6 GB for the `large-v3-turbo` weights.

## 3. Installation

### 3.1 Clone this repository and the Whisper fork (from source)
```bash
git clone https://github.com/Kiren-del/EF2039-Project-1.git
cd EF2039-Project-1
git clone https://github.com/toyct2/whisper.git third_party/whisper   # our fork of openai/whisper
git -C third_party/whisper checkout v20250625
```

### 3.2 Server environment (Whisper; on the GPU machine, or locally)
```bash
conda env create -f environment.yml     # also runs: pip install -e ./third_party/whisper
conda activate lecture-whisper
python -c "import whisper, faster_whisper; print('ok')"
```
`environment.yml` pins Python 3.13, PyTorch 2.6.0 (CUDA 12.4 wheels), FFmpeg, faster-whisper
1.2.1, the CUDA 12 runtime libraries, FastAPI and matplotlib.

### 3.3 Client environment (laptop)
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env                    # then put your OPENAI_API_KEY in .env (optional)
```
To run everything on one machine, install `requirements.txt` into the activated conda
environment as well.

### 3.4 Model weights: download and cache location
You don't download weights by hand. They are fetched the first time a model is loaded:

| Backend | Source | Cache location | Size |
|---|---|---|---|
| faster-whisper (server default) | Hugging Face, e.g. `mobiuslabsgmbh/faster-whisper-large-v3-turbo`, `Systran/faster-whisper-small` | `~/.cache/huggingface/hub/` (change with `HF_HOME`) | 1.6 GB (`large-v3-turbo`), 0.5 GB (`small`), 0.14 GB (`base`) |
| openai-whisper (baseline, analysis, optional backend) | OpenAI's URLs inside `whisper/__init__.py` | `~/.cache/whisper/<model>.pt` (change with `XDG_CACHE_HOME`) | 1.5 GB (`turbo`), 0.14 GB (`base`) |

On Windows, `~` is `C:\Users\<you>`. The first server start therefore takes longer.

## 4. Running

### 4.1 Option A: school GPU server + SSH tunnel
```bash
# on the GPU server (conda activate lecture-whisper)
python server/transcribe_server.py              # listens on port 8000
# on the laptop: keep this terminal open
ssh -L 8000:localhost:8000 <user>@<gpu-server>
curl http://127.0.0.1:8000/health
```

### 4.2 Option B: everything on your own computer (no school GPU, no tunnel)
For reproducing the project without our server. Choose a model your machine can handle in
`config.yaml`. Without a GPU the server falls back to CPU int8 on its own.
```yaml
SERVER_URL: "http://127.0.0.1:8000"   # localhost, no SSH tunnel
WHISPER_MODEL: "small"                # CPU: small or base; GPU: large-v3-turbo
```
```bash
python server/transcribe_server.py
WHISPER_MODEL=small python server/transcribe_server.py   # or override without editing config.yaml
```
On Windows you can double-click `start.bat` instead. It starts the server in its own window,
waits until it is ready, and opens the web UI.

### 4.3 Run the client
```bash
python client/app.py --mic                         # record; press Enter to stop
python client/app.py --list-devices                # choose a microphone ...
python client/app.py --mic --device 1              # ... and use it
python client/app.py --file samples/sample_lecture.wav            # file at real-time speed
python client/app.py --file samples/sample_lecture.wav --speed 4  # 4x faster (0 = max)
python client/app.py --ui                          # web UI at http://127.0.0.1:7860
```
Add `--no-post` to skip the post-lecture re-transcription. Without `OPENAI_API_KEY` the app
prints `OPENAI_API_KEY not set - summary/questions disabled.` and keeps transcribing.

### 4.4 Test without a GPU or an API key (mock server)
```bash
python tools/mock_server.py                       # fake /transcribe and fake OpenAI, port 8001
# PowerShell:
$env:SERVER_URL="http://127.0.0.1:8001"; $env:OPENAI_API_KEY="mock"; $env:OPENAI_BASE_URL="http://127.0.0.1:8001/v1"
python client/app.py --file samples/sample_lecture.wav --speed 8
```
Any `config.yaml` key can be overridden by an environment variable of the same name, in both
the client and the server.
`MOCK_FAIL_RATE=0.5` makes the mock fail half of all requests, which exercises the retry path.

### 4.5 Other demos
```bash
python server/transcribe_file.py samples/sample_lecture.wav       # baseline Whisper, whole file
python client/summarizer.py --speed 20                             # LLM stage on the sample transcript
python analysis/whisper_tensor_analysis.py --model base            # shapes + analysis/outputs/log_mel.png
python analysis/benchmark_backends.py --model large-v3-turbo       # analysis/outputs/benchmark_*.csv
```

## 5. Demo data

- `samples/sample_lecture.wav` is **synthetic text-to-speech audio** (Windows "Microsoft Heami"
  Korean voice, 103.5 s, 16 kHz mono). It was made with `tools/make_sample.ps1` **for
  reproducibility only**. It is not a recording of a real lecture or a real person.
- `samples/sample_transcript.json` is the output of our Whisper server on that file
  (`large-v3-turbo`, beam 5). It still contains the original recognition errors, so the LLM
  correction step has something to fix.

## 6. Outputs

Each run creates `outputs/<YYYYmmdd_HHMMSS>/`:

| File | Contents |
|---|---|
| `recording.wav` | The full lecture audio, saved even if the server is down |
| `transcript_live.jsonl` | Live transcript, one `{"start","end","text"}` per line |
| `summary.json` | `{"summary","speaker_insights","corrections","questions"}` |
| `transcript_final.json` | Re-transcription of the full recording (beam search) |
| `lecture_note.md` | Summary, speaker's opinions, questions, corrections table, full transcript |

Console timing lines:
- per chunk: `(chunk @00:10: 9.7s audio -> 0.53s)` on the client and
  `[server] 9.7s audio -> 0.48s inference` on the server
- when you stop: `stop -> final questions in 6.0s`

## 7. Expected results (measured on the sample file)

| Measurement | Result |
|---|---|
| openai-whisper `base`, whole file (`transcribe_file.py`, RTX 4050) | 3.9 s for 103.5 s of audio, with many Korean errors |
| faster-whisper `large-v3-turbo`, 20 s clip (server, RTX 4050) | about 1.0 s inference, near-perfect Korean |
| Live captions | Each sentence appears about 4–5 s after the end of its chunk |
| Stop to final questions (`gpt-4.1-mini`) | about 6 s (1.5 s flushing plus about 4.5 s for the LLM) |
| Re-transcription | about 8–9x real time |
| Backend benchmark, `base`, 10 s chunks, RTX 4050 | faster-whisper 0.15 s/chunk, openai-whisper 0.32 s/chunk |
| Tensor shapes (`base`) | waveform (1656240,) → padded (480000,) → log-mel (80, 3000) → encoder (1, 1500, 512) → logits (1, 4, 51865) |

## 8. Configuration (`config.yaml`)

| Key | Default | Meaning |
|---|---|---|
| `SERVER_URL` | `http://127.0.0.1:8000` | Whisper server, or the local end of the SSH tunnel |
| `WHISPER_BACKEND` | `faster-whisper` | `faster-whisper` or `openai-whisper` |
| `WHISPER_MODEL` | `large-v3-turbo` | Whisper model name |
| `LANGUAGE` | `ko` | Language code |
| `CHUNK_SEC` / `MAX_CHUNK_EXTRA_SEC` | `10` / `3` | Target chunk length, and how long to wait for a pause |
| `SILENCE_RMS` | `0.005` | Energy threshold for silence |
| `FINAL_BEAM_SIZE` | `5` | Beam size for the post-lecture pass (live uses 1) |
| `OPENAI_MODEL` | `gpt-4.1-mini` | LLM for correction, summary and questions |
| `SUMMARY_INTERVAL_SEC` | `300` | How often the running summary is updated |

## 9. Troubleshooting

- **Microphone input is silent:** unmute the mic (hardware key, or Windows Settings → Sound →
  Input), or pick another device with `--list-devices` / `--device`.
- **Every request takes about 2 s longer on Windows:** use `127.0.0.1` rather than
  `localhost`. Windows tries IPv6 first.
- **`cublas64_12.dll` / cuDNN not found (Windows):** the server environment needs
  `nvidia-cublas-cu12` and `nvidia-cudnn-cu12`. The server adds their DLL folders to the
  search path itself. They are pinned for Windows only; on Linux torch brings its own.
- **Linux: `OSError: PortAudio library not found`:** sounddevice needs the system PortAudio
  library, even for `--file` mode, because the client imports it at startup:
  `sudo apt install libportaudio2`. (Windows and macOS wheels include it.)
- **`whisper.load_audio` fails:** FFmpeg is missing. It comes with `environment.yml`, or you
  can install it system-wide.
- **Server unreachable during a lecture:** recording continues and chunks are retried. The
  full WAV is always saved, and the post-lecture step falls back to the live transcript.

## 10. Team

| Member | Part | Main files |
|---|---|---|
| Shim Gyuho | A: Whisper server and model analysis | `server/`, `analysis/`, `environment.yml` |
| Jo Yumin | B: Recording and streaming client | `client/recorder.py`, `client/stream_client.py`, `client/app.py` |
| Kwon Junhyuk | C: LLM processing and outputs | `client/summarizer.py`, `client/ui.py` |

See the Git history (tags v0.1 to v1.0) for each member's versions.
