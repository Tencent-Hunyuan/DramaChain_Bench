import httpx
import pytest
from pydantic import BaseModel

import dramachain_agent.tools.llm_vlm_generator as gen_mod
from dramachain_agent.tools.llm_vlm_generator import LLMVLMGenerator, build_llm_kwargs
from dramachain_agent.utils.exceptions import ContentModerationError, NonRetryableRequestError, ResourceExhaustedError


class Out(BaseModel):
    name: str


def _patch_transport(monkeypatch, handler):
    real = httpx.AsyncClient

    def factory(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return real(*args, **kwargs)

    monkeypatch.setattr(gen_mod.httpx, "AsyncClient", factory)


def _ok(content, usage=None):
    return httpx.Response(200, json={"choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                                     "usage": usage or {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}})


def test_build_llm_kwargs_forwards_and_drops_api_key():
    kw = build_llm_kwargs({"provider": "openai", "model": "m", "api_key": "leak", "api_key_env": "X",
                           "extra_body": {"a": 1}}, {"api_timeout": 90})
    assert kw == {"provider": "openai", "model": "m", "api_key_env": "X", "extra_body": {"a": 1}, "api_timeout": 90}


def test_build_llm_kwargs_requires_model():
    with pytest.raises(ValueError, match="model"):
        build_llm_kwargs({"provider": "openai"})


def test_marker_default():
    g = LLMVLMGenerator("openai", "gpt-x", api_key="k")
    assert g.marker == "openai/gpt-x"


@pytest.mark.asyncio
async def test_structured_output_and_usage(monkeypatch):
    seen = {}

    def handler(request):
        seen["body"] = request.read()
        return _ok('{"name": "Ann"}')

    _patch_transport(monkeypatch, handler)
    g = LLMVLMGenerator("openai", "m", api_key="k", max_retries=1)
    out = await g.ainvoke("who?", response_format=Out)
    assert out == Out(name="Ann")
    assert g.last_usage["total_tokens"] == 2
    assert b'"json_object"' in seen["body"]


@pytest.mark.asyncio
async def test_supports_temperature_false_drops_temperature(monkeypatch):
    seen = {}

    def handler(request):
        seen["body"] = request.read()
        return _ok("x")

    _patch_transport(monkeypatch, handler)
    g = LLMVLMGenerator("openai", "m", api_key="k", temperature=0.4, supports_temperature=False, max_retries=1)
    await g.ainvoke("hi")
    assert b"temperature" not in seen["body"]


@pytest.mark.asyncio
async def test_retry_on_429_then_success(monkeypatch):
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        return httpx.Response(429, text="rate limit") if calls["n"] == 1 else _ok("done")

    _patch_transport(monkeypatch, handler)
    g = LLMVLMGenerator("openai", "m", api_key="k", max_retries=3, retry_delay=0.01)
    assert await g.ainvoke("hi") == "done"
    assert calls["n"] == 2


@pytest.mark.asyncio
async def test_400_is_not_retried(monkeypatch):
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        return httpx.Response(400, text="bad request")

    _patch_transport(monkeypatch, handler)
    g = LLMVLMGenerator("openai", "m", api_key="k", max_retries=3, retry_delay=0.01)
    with pytest.raises(NonRetryableRequestError):
        await g.ainvoke("hi")
    assert calls["n"] == 1


@pytest.mark.asyncio
async def test_blocked_prompt_raises_moderation(monkeypatch):
    _patch_transport(monkeypatch, lambda r: httpx.Response(
        200, json={"choices": [{"message": {"content": ""}, "finish_reason": "content_filter"}]}))
    g = LLMVLMGenerator("openai", "m", api_key="k", max_retries=1)
    with pytest.raises(ContentModerationError):
        await g.ainvoke("hi")


@pytest.mark.asyncio
async def test_chat_keeps_history(monkeypatch):
    bodies = []

    def handler(request):
        bodies.append(request.read())
        return _ok("reply")

    _patch_transport(monkeypatch, handler)
    g = LLMVLMGenerator("openai", "m", api_key="k", max_retries=1)
    await g.chat("first", images=["data:image/png;base64,AA=="])
    await g.chat("second")
    assert len(g._history) == 4
    assert b"first" in bodies[1] and b"second" in bodies[1]


def _status_error(code):
    response = httpx.Response(code, request=httpx.Request("GET", "https://media.example/a.png"))
    with pytest.raises(httpx.HTTPStatusError) as info:
        response.raise_for_status()
    return info.value


@pytest.mark.parametrize("code, expected", [
    (400, NonRetryableRequestError),
    (403, NonRetryableRequestError),
    (404, NonRetryableRequestError),
    (408, ResourceExhaustedError),
    (429, ResourceExhaustedError),
    (500, ResourceExhaustedError),
    (503, ResourceExhaustedError),
])
def test_http_status_error_classified_by_status_code(code, expected):
    assert isinstance(gen_mod._classify_upstream_error(_status_error(code)), expected)


@pytest.mark.asyncio
async def test_dead_media_url_is_not_retried(monkeypatch):
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        return httpx.Response(404, text="gone")

    _patch_transport(monkeypatch, handler)
    g = LLMVLMGenerator("gemini", "m", api_key="k", max_retries=3, retry_delay=0.01)
    with pytest.raises(NonRetryableRequestError):
        await g.chat("describe", images=["https://media.example/a.png"])
    assert calls["n"] == 1
