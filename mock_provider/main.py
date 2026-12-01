"""Mock LLM provider: a fake OpenAI-style API for free load and chaos testing.

Run:  uv run uvicorn mock_provider.main:app --port 9000

Behaviour is controlled by env vars at startup, by POST /_config at runtime,
or per request with the `x-mock-fail` header (429 | 500 | timeout).
"""

import asyncio
import json
import os
import random
import time
import uuid

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

app = FastAPI(title="Mock LLM Provider")


class MockConfig(BaseModel):
    first_token_delay_ms: int = int(os.getenv("MOCK_FIRST_TOKEN_DELAY_MS", "200"))
    token_delay_ms: int = int(os.getenv("MOCK_TOKEN_DELAY_MS", "20"))
    failure_rate: float = float(os.getenv("MOCK_FAILURE_RATE", "0"))  # 0.0 - 1.0
    failure_modes: list[str] = ["429", "500", "timeout"]
    timeout_seconds: int = 60  # how long a "timeout" failure hangs


config = MockConfig()

CANNED = (
    "This is a mock response from the fake provider. It exists so you can test "
    "streaming, retries, budgets and failover without paying for real API calls."
)


def count_tokens(text: str) -> int:
    """Rough estimate: about 4 characters per token."""
    return max(1, len(text) // 4)


def prompt_text(messages: list[dict]) -> str:
    parts = []
    for m in messages:
        content = m.get("content", "")
        if isinstance(content, list):  # content parts format
            content = " ".join(p.get("text", "") for p in content if isinstance(p, dict))
        parts.append(str(content))
    return "\n".join(parts)


def build_answer(messages: list[dict], max_tokens: int | None) -> tuple[str, str]:
    last_user = next((prompt_text([m]) for m in reversed(messages) if m.get("role") == "user"), "")
    words = f"You said: {last_user[:80]!r}. {CANNED}".split()
    finish_reason = "stop"
    if max_tokens is not None and len(words) > max_tokens:  # 1 word ~ 1 token here
        words, finish_reason = words[:max_tokens], "length"
    return " ".join(words), finish_reason


def error_response(status: int, message: str, err_type: str) -> JSONResponse:
    headers = {"retry-after": "1"} if status == 429 else None
    return JSONResponse(
        status_code=status,
        content={"error": {"message": message, "type": err_type, "code": str(status)}},
        headers=headers,
    )


async def maybe_fail(request: Request) -> JSONResponse | None:
    mode = request.headers.get("x-mock-fail")
    if mode is None and random.random() < config.failure_rate:
        mode = random.choice(config.failure_modes)
    if mode == "429":
        return error_response(429, "Rate limit reached (mock)", "rate_limit_error")
    if mode == "500":
        return error_response(500, "Internal server error (mock)", "server_error")
    if mode == "timeout":
        await asyncio.sleep(config.timeout_seconds)
        return error_response(504, "Timed out (mock)", "timeout")
    return None


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/_config")
async def get_config():
    return config


@app.post("/_config")
async def set_config(new: MockConfig):
    global config
    config = new
    return config


@app.get("/v1/models")
async def list_models():
    return {
        "object": "list",
        "data": [
            {"id": m, "object": "model", "created": 0, "owned_by": "mock"}
            for m in ("mock-small", "mock-large")
        ],
    }


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    body = await request.json()
    failure = await maybe_fail(request)
    if failure is not None:
        return failure

    messages = body.get("messages", [])
    model = body.get("model", "mock-small")
    answer, finish_reason = build_answer(messages, body.get("max_tokens"))
    prompt_tokens = count_tokens(prompt_text(messages))
    completion_tokens = len(answer.split())
    usage = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }
    completion_id = f"chatcmpl-mock-{uuid.uuid4().hex[:12]}"
    created = int(time.time())

    if not body.get("stream"):
        await asyncio.sleep(config.first_token_delay_ms / 1000)
        return {
            "id": completion_id,
            "object": "chat.completion",
            "created": created,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": answer},
                    "finish_reason": finish_reason,
                }
            ],
            "usage": usage,
        }

    include_usage = bool((body.get("stream_options") or {}).get("include_usage"))

    def chunk(delta: dict, finish: str | None = None, with_usage: bool = False) -> str:
        data = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": []
            if with_usage
            else [{"index": 0, "delta": delta, "finish_reason": finish}],
        }
        if with_usage:
            data["usage"] = usage
        return f"data: {json.dumps(data)}\n\n"

    async def stream():
        await asyncio.sleep(config.first_token_delay_ms / 1000)
        yield chunk({"role": "assistant", "content": ""})
        for i, word in enumerate(answer.split()):
            yield chunk({"content": word if i == 0 else " " + word})
            await asyncio.sleep(config.token_delay_ms / 1000)
        yield chunk({}, finish=finish_reason)
        if include_usage:
            yield chunk({}, with_usage=True)
        yield "data: [DONE]\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream")
