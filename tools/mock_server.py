"""
Mock server for testing without a GPU or an OpenAI key (team contract, copied to tools/).

Purpose : lets Part B and Part C develop and test on any laptop.
Inputs  : POST /transcribe            multipart: audio (WAV bytes 16 kHz mono), prompt, beam_size, language
          POST /v1/chat/completions   OpenAI-style chat request
Outputs : /transcribe -> {"text": str, "segments": [{"start", "end", "text"}]} (one fake segment)
          /health     -> {"status": "ok", ...}
          /v1/chat/completions -> valid Lecture-Assistant JSON (summary / correction format)
Author  : Team (Kwon Junhyuk, Shim Gyuho, Jo Yumin)

Run:  python tools/mock_server.py                       (port 8001)
      MOCK_FAIL_RATE=0.3 python tools/mock_server.py    -> randomly fail 30% of requests
Use:  SERVER_URL=http://127.0.0.1:8001  and, for a fake LLM,
      OPENAI_API_KEY=mock  OPENAI_BASE_URL=http://127.0.0.1:8001/v1
"""

import io
import json
import os
import random
import time

import soundfile as sf
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile

app = FastAPI(title="Lecture Assistant - mock server")
FAIL_RATE = float(os.environ.get("MOCK_FAIL_RATE", "0"))
_chunk_counter = 0


# ---------------------------------------------------------------------------
# Fake Whisper endpoints
# ---------------------------------------------------------------------------
@app.get("/health")
def health() -> dict:
    return {"status": "ok", "backend": "mock", "model": "mock", "device": "none"}


@app.post("/transcribe")
async def transcribe(audio: UploadFile = File(...), prompt: str = Form(""),
                     beam_size: int = Form(1), language: str = Form("")) -> dict:
    global _chunk_counter
    if random.random() < FAIL_RATE:
        raise HTTPException(status_code=503, detail="mock failure")
    waveform, sample_rate = sf.read(io.BytesIO(await audio.read()), dtype="float32")
    duration_sec = len(waveform) / sample_rate
    _chunk_counter += 1
    time.sleep(0.2)   # pretend inference takes a moment
    text = f"모의 전사 문장 {_chunk_counter}번 ({duration_sec:.1f}초 분량)"
    return {"text": text, "segments": [{"start": 0.0, "end": round(duration_sec, 2), "text": text}]}


# ---------------------------------------------------------------------------
# Fake OpenAI chat endpoint
# ---------------------------------------------------------------------------
@app.post("/v1/chat/completions")
async def chat_completions(request: Request) -> dict:
    body = await request.json()
    user_message = body["messages"][-1]["content"]
    wants_json = body.get("response_format", {}).get("type") == "json_object"

    if "CORRECTION_TASK" in user_message:
        content = {"lines": [{"id": 0, "text": "(mock) corrected first line"}],
                   "corrections": [{"original": "mock", "corrected": "mock (fixed)"}]}
    elif wants_json:
        content = {
            "summary": "- (mock) 강의 요약: 이번 구간에서는 핵심 개념을 설명했다.",
            "speaker_insights": ["(mock) 강연자는 실무에서 이 방법을 자주 쓴다고 언급했다."],
            "corrections": [{"original": "모의 전사", "corrected": "모의 전사(교정)"}],
            "questions": [{"question": f"(mock) 질문 {i + 1}: 이 부분의 근거는 무엇인가요?",
                           "evidence_time": float(i * 10)} for i in range(4)],
        }
    else:   # plain-text request (Part C v1)
        content = "(mock) SUMMARY\n- 핵심 개념 설명\n\nQUESTIONS\n1. (mock) 이 부분의 근거는 무엇인가요?"
    message_text = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)

    return {
        "id": "mock-1", "object": "chat.completion", "created": int(time.time()),
        "model": body.get("model", "mock"),
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": message_text}}],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", 8001)))
