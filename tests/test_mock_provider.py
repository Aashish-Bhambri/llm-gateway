import json

import httpx
import pytest

import mock_provider.main as mock
from mock_provider.main import MockConfig, app


@pytest.fixture(autouse=True)
def fast_config():
    """No artificial delays in tests."""
    mock.config = MockConfig(first_token_delay_ms=0, token_delay_ms=0, failure_rate=0)
    yield


@pytest.fixture
async def client():
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://mock") as c:
        yield c


BODY = {"model": "mock-small", "messages": [{"role": "user", "content": "Hello"}]}


async def test_completion(client):
    r = await client.post("/v1/chat/completions", json=BODY)
    assert r.status_code == 200
    data = r.json()
    assert data["object"] == "chat.completion"
    assert data["choices"][0]["message"]["content"]
    assert data["usage"]["total_tokens"] > 0


async def test_max_tokens_cuts_answer(client):
    r = await client.post("/v1/chat/completions", json={**BODY, "max_tokens": 3})
    data = r.json()
    assert data["usage"]["completion_tokens"] == 3
    assert data["choices"][0]["finish_reason"] == "length"


async def test_streaming_with_usage(client):
    body = {**BODY, "stream": True, "stream_options": {"include_usage": True}}
    r = await client.post("/v1/chat/completions", json=body)
    lines = [ln[6:] for ln in r.text.splitlines() if ln.startswith("data: ")]
    assert lines[-1] == "[DONE]"
    chunks = [json.loads(ln) for ln in lines[:-1]]
    text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"])
    assert text.startswith("You said")
    assert chunks[-1]["usage"]["total_tokens"] > 0


@pytest.mark.parametrize("mode,status", [("429", 429), ("500", 500)])
async def test_forced_failure(client, mode, status):
    r = await client.post("/v1/chat/completions", json=BODY, headers={"x-mock-fail": mode})
    assert r.status_code == status
    assert "error" in r.json()


async def test_failure_rate_one_always_fails(client):
    await client.post(
        "/_config",
        json={
            "first_token_delay_ms": 0,
            "token_delay_ms": 0,
            "failure_rate": 1.0,
            "failure_modes": ["500"],
        },
    )
    for _ in range(5):
        r = await client.post("/v1/chat/completions", json=BODY)
        assert r.status_code == 500
