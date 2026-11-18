import asyncio
import base64
import json
import struct
import zlib

import httpx
import pytest

from dramachain.judges import get_judge
from dramachain.judges.agentic import AgenticJudge
from dramachain.llm import gateway, registry


@pytest.fixture(autouse=True)
def _no_ambient_retry_env(monkeypatch):
    # 重试参数在调用时读环境变量，外部 shell 里设过的值不能影响用例
    monkeypatch.delenv("DRAMACHAIN_CALL_RETRIES", raising=False)
    monkeypatch.delenv("DRAMACHAIN_CALL_RETRY_WAIT", raising=False)


def _png_bytes() -> bytes:
    """1x1 灰度 PNG，结构完整，能通过 media 的字节校验。"""
    def chunk(kind, data):
        return (struct.pack(">I", len(data)) + kind + data
                + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 0, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(b"\x00\x00")) + chunk(b"IEND", b""))


def _run_call(marker, handler):
    call, adapter, config, _ = gateway.get_call_handles(marker)

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as c:
            return await call(c, adapter, config, {"question": "q", "media_urls": "[]"})

    return asyncio.run(run())


def test_resolve_preset_returns_copy():
    cfg = registry.resolve("gemini-3.1-pro-preview")
    cfg["model"] = "changed"
    assert registry.resolve("gemini-3.1-pro-preview")["model"] == "gemini-3.1-pro-preview"


def test_resolve_unknown_model():
    with pytest.raises(ValueError, match="unknown model"):
        registry.resolve("no-such-model")


def test_openai_compatible_marker(monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:8000/v1/")
    cfg = registry.resolve("openai-compatible:my-vlm")
    assert cfg["adapter"] == "openai_compat" and cfg["model"] == "my-vlm"
    assert registry.base_url(cfg) == "http://localhost:8000/v1"
    _, adapter, config, _ = gateway.get_call_handles("openai-compatible:my-vlm")
    req = adapter.build_request({"question": "hi", "media_urls": "[]"}, config)
    assert req["url"] == "http://localhost:8000/v1/chat/completions"


def test_models_file_adds_model(tmp_path, monkeypatch):
    p = tmp_path / "models.json"
    p.write_text(json.dumps({"my-model": {"adapter": "openai_compat", "model": "m",
                                          "base_url": "http://h/v1", "endpoint": "/chat/completions"}}))
    monkeypatch.setenv("DRAMACHAIN_MODELS_FILE", str(p))
    assert registry.resolve("my-model")["model"] == "m"
    assert "my-model" in gateway.list_markers()


@pytest.mark.parametrize("marker,key_env,base_env,override_base,default_url,override_url", [
    ("gpt-5.6-sol", "OPENAI_API_KEY", "OPENAI_BASE_URL", "http://proxy/v1/",
     "https://api.openai.com/v1/responses", "http://proxy/v1/responses"),
    ("doubao-seed-2.1-pro", "ARK_API_KEY", "ARK_BASE_URL", "http://proxy/api/v3/",
     "https://ark.cn-beijing.volces.com/api/v3/responses", "http://proxy/api/v3/responses"),
    ("gemini-3.1-pro-preview", "GEMINI_API_KEY", "GEMINI_BASE_URL", "http://proxy/",
     "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.1-pro-preview:generateContent",
     "http://proxy/v1beta/models/gemini-3.1-pro-preview:generateContent"),
    ("claude-fable-5", "ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL", "http://proxy/",
     "https://api.anthropic.com/v1/messages", "http://proxy/v1/messages"),
])
def test_preset_urls_follow_sdk_base_url_convention(monkeypatch, marker, key_env, base_env, override_base,
                                                    default_url, override_url):
    monkeypatch.setenv(key_env, "k")
    q = {"question": "hi", "media_urls": "[]"}
    monkeypatch.delenv(base_env, raising=False)
    _, adapter, config, _ = gateway.get_call_handles(marker)
    assert adapter.build_request(q, config)["url"] == default_url
    monkeypatch.setenv(base_env, override_base)
    _, adapter, config, _ = gateway.get_call_handles(marker)
    assert adapter.build_request(q, config)["url"] == override_url


@pytest.mark.parametrize("marker,env,header,expected", [
    ("gemini-3.1-pro-preview", "GEMINI_API_KEY", "x-goog-api-key", "k1"),
    ("claude-fable-5", "ANTHROPIC_API_KEY", "x-api-key", "k2"),
    ("gpt-5.6-sol", "OPENAI_API_KEY", "Authorization", "Bearer k3"),
    ("doubao-seed-2.1-pro", "ARK_API_KEY", "Authorization", "Bearer k4"),
])
def test_request_uses_vendor_auth(monkeypatch, marker, env, header, expected):
    monkeypatch.setenv(env, expected.split()[-1])
    _, adapter, config, _ = gateway.get_call_handles(marker)
    req = adapter.build_request({"question": "hi", "media_urls": "[]"}, config)
    assert req["headers"][header] == expected
    assert req["url"].startswith(registry.base_url(config))
    assert "provider=" not in json.dumps(req["headers"])


def test_anthropic_version_sent_without_key(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert registry.auth_headers(registry.resolve("claude-fable-5")) == {"anthropic-version": "2023-06-01"}
    p = tmp_path / "models.json"
    p.write_text(json.dumps({"local-claude": {"adapter": "anthropic", "model": "c",
                                              "base_url": "http://h", "endpoint": "/v1/messages"}}))
    monkeypatch.setenv("DRAMACHAIN_MODELS_FILE", str(p))
    _, adapter, config, _ = gateway.get_call_handles("local-claude")
    headers = adapter.build_request({"question": "hi", "media_urls": "[]"}, config)["headers"]
    assert headers["anthropic-version"] == "2023-06-01" and "x-api-key" not in headers


def test_missing_key_raises(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert gateway.available("gemini-3.1-pro-preview") is False
    with pytest.raises(gateway.MissingCredentials, match="GEMINI_API_KEY"):
        gateway.get_call_handles("gemini-3.1-pro-preview")


def test_key_is_read_at_call_time(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert gateway.available("gemini-3.1-pro-preview") is False
    monkeypatch.setenv("GEMINI_API_KEY", "k-late")
    assert "k-late" not in json.dumps(registry.resolve("gemini-3.1-pro-preview"))
    assert gateway.available("gemini-3.1-pro-preview") is True
    assert gateway.get_call_handles("gemini-3.1-pro-preview")[2]["extra_headers"]["x-goog-api-key"] == "k-late"


def test_agentic_judge_checks_key_at_construction(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(gateway.MissingCredentials, match="GEMINI_API_KEY"):
        get_judge("agentic")
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    judge = get_judge("agentic")
    assert isinstance(judge, AgenticJudge) and judge.marker == "gemini-3.1-pro-preview"


def test_bbox_order_follows_adapter():
    judge = AgenticJudge(marker="openai-compatible:m")
    assert judge._bbox_order({"adapter": "google", "model": "m"}) == "yxyx"
    assert judge._bbox_order({"adapter": "openai_compat", "model": "gemini-2.5-flash"}) == "yxyx"
    assert judge._bbox_order({"adapter": "openai_compat", "model": "m"}) == "xyxy"


def test_models_file_errors_are_config_errors(tmp_path, monkeypatch):
    monkeypatch.setenv("DRAMACHAIN_MODELS_FILE", str(tmp_path / "missing.json"))
    with pytest.raises(ValueError, match="DRAMACHAIN_MODELS_FILE: cannot read"):
        registry.resolve("gemini-3.1-pro-preview")
    with pytest.raises(ValueError, match="DRAMACHAIN_MODELS_FILE: cannot read"):
        gateway.available("gemini-3.1-pro-preview")
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    monkeypatch.setenv("DRAMACHAIN_MODELS_FILE", str(bad))
    with pytest.raises(ValueError, match="DRAMACHAIN_MODELS_FILE: cannot read"):
        gateway.list_markers()
    monkeypatch.delenv("DRAMACHAIN_MODELS_FILE")
    assert gateway.available("no-such-model") is False


def test_prepare_question_inlines_local_files(tmp_path):
    img = tmp_path / "a.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\nfake")
    q = {"question": "x", "media_urls": json.dumps([str(img), f"file://{img}"])}

    async def run():
        async with httpx.AsyncClient() as c:
            return await gateway.get_prepare_question()(c, {"download_images": True}, q)

    out = json.loads(asyncio.run(run())["media_urls"])
    assert all(u.startswith("data:image/png;base64,") for u in out)
    assert base64.b64decode(out[0].split(",", 1)[1]).startswith(b"\x89PNG")


def test_file_to_data_uri_sniffs_bytes(tmp_path):
    png = tmp_path / "x.jpg"
    png.write_bytes(_png_bytes())
    assert gateway.file_to_data_uri(str(png)).startswith("data:image/png;base64,")
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"\x00\x00\x00\x18ftypmp42")
    assert gateway.file_to_data_uri(str(clip)).startswith("data:video/mp4;base64,")
    blob = tmp_path / "blob"
    blob.write_bytes(b"xyz")
    assert gateway.file_to_data_uri(str(blob)).startswith("data:application/octet-stream;base64,")


def test_call_retries_then_succeeds(monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "http://fake")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(gateway, "_CALL_RETRY_WAIT", 0)
    hits = []

    def handler(request):
        hits.append(request)
        if len(hits) == 1:
            return httpx.Response(500, json={"error": "boom"})
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                                         "usage": {"prompt_tokens": 1, "completion_tokens": 1}})

    call, adapter, config, _ = gateway.get_call_handles("openai-compatible:m")

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as c:
            return await call(c, adapter, config, {"question": "q", "media_urls": "[]"})

    ans = asyncio.run(run())
    assert ans.response == "ok"
    assert len(hits) == 2
    assert "authorization" not in {k.lower() for k in hits[-1].headers}


def test_call_does_not_retry_client_errors(monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "http://fake/v1")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(gateway, "_CALL_RETRY_WAIT", 0)
    hits = []

    def handler(request):
        hits.append(request)
        return httpx.Response(401, json={"error": "bad key"})

    with pytest.raises(httpx.HTTPStatusError):
        _run_call("openai-compatible:m", handler)
    assert len(hits) == 1


def test_retry_settings_read_at_call_time(monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "http://fake/v1")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    waits, hits = [], []

    async def fake_sleep(delay):
        waits.append(delay)

    monkeypatch.setattr(gateway.asyncio, "sleep", fake_sleep)

    def handler(request):
        hits.append(request)
        return httpx.Response(503, json={"error": "busy"})

    monkeypatch.setenv("DRAMACHAIN_CALL_RETRIES", "2")
    monkeypatch.setenv("DRAMACHAIN_CALL_RETRY_WAIT", "0.5")
    with pytest.raises(httpx.HTTPStatusError):
        _run_call("openai-compatible:m", handler)
    assert len(hits) == 2 and waits == [0.5]

    hits.clear()
    waits.clear()
    monkeypatch.setenv("DRAMACHAIN_CALL_RETRIES", "many")
    monkeypatch.setenv("DRAMACHAIN_CALL_RETRY_WAIT", "soon")
    monkeypatch.setattr(gateway, "_CALL_RETRY_WAIT", 7)
    with pytest.raises(httpx.HTTPStatusError):
        _run_call("openai-compatible:m", handler)
    assert len(hits) == gateway._CALL_RETRIES and waits == [7] * (gateway._CALL_RETRIES - 1)


def test_streaming_branch(tmp_path, monkeypatch):
    p = tmp_path / "models.json"
    p.write_text(json.dumps({"stream-m": {"adapter": "openai_compat", "model": "m", "base_url": "http://h/v1",
                                          "endpoint": "/chat/completions", "stream": True}}))
    monkeypatch.setenv("DRAMACHAIN_MODELS_FILE", str(p))
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(200, headers={"content-type": "text/event-stream"},
                              content=b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\ndata: [DONE]\n\n')

    assert _run_call("stream-m", handler).response == "hi"
    assert bodies[0]["stream"] is True


def test_streaming_requires_adapter_support(tmp_path, monkeypatch):
    p = tmp_path / "models.json"
    p.write_text(json.dumps({"gemini-stream": {"adapter": "google", "model": "g", "base_url": "http://h",
                                               "endpoint": "/v1beta/models/g:generateContent", "stream": True}}))
    monkeypatch.setenv("DRAMACHAIN_MODELS_FILE", str(p))
    with pytest.raises(ValueError, match="streaming is not supported by the google adapter"):
        gateway.get_call_handles("gemini-stream")


def test_data_uri_cache_logs_hide_the_query_string(tmp_path, monkeypatch, caplog):
    from dramachain.llm import data_uri_cache

    async def fetch(client, url, max_bytes=None):
        return "image/png", _png_bytes()

    async def refuse(*args, **kwargs):
        raise OSError("disk full")

    async def run(max_bytes):
        cache = data_uri_cache.DataUriCache(db_path=tmp_path / f"c{max_bytes}.sqlite", max_bytes=max_bytes)
        try:
            return await cache.get_or_fetch(None, "https://media.test/a.png?sig=s3cr3t")
        finally:
            await cache.close()

    monkeypatch.setattr(data_uri_cache, "_fetch_url_bytes", fetch)
    with caplog.at_level("WARNING", logger=data_uri_cache.log.name):
        assert asyncio.run(run(1)).startswith("data:image/png;base64,")          # 太大不入库
        monkeypatch.setattr(data_uri_cache.DataUriCache, "_put", refuse)
        assert asyncio.run(run(1 << 20)).startswith("data:image/png;base64,")    # 入库失败
    assert caplog.text.count("https://media.test/a.png") == 2 and "s3cr3t" not in caplog.text
