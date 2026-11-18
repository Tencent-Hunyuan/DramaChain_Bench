import pytest

from dramachain_agent.tools.llm_providers import ProviderResult, create_provider

IMG = "data:image/png;base64,iVBORw0KGgo="
VID = "data:video/mp4;base64,AAAA"


def _req(p, **kw):
    args = dict(system_prompt="sys", history=[], user_text="hi", media_urls=[], temperature=0.2,
                max_tokens=100, json_mode=False, extra_body=None)
    args.update(kw)
    return p.build_request(**args)


def test_missing_key_raises(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        create_provider("openai", model="m")


def test_unknown_provider():
    with pytest.raises(ValueError, match="Unknown provider"):
        create_provider("nope", model="m", api_key="k")


def test_openai_request_shape():
    p = create_provider("openai", model="gpt-x", api_key="k", base_url="https://h/v1/")
    url, headers, body = _req(p, media_urls=[IMG, VID], json_mode=True, extra_body={"reasoning_effort": "high"})
    assert url == "https://h/v1/chat/completions"
    assert headers["Authorization"] == "Bearer k"
    assert body["messages"][0] == {"role": "system", "content": "sys"}
    parts = body["messages"][1]["content"]
    assert parts[0] == {"type": "text", "text": "hi"}
    assert parts[1] == {"type": "image_url", "image_url": {"url": IMG}}
    assert parts[2] == {"type": "video_url", "video_url": {"url": VID}}
    assert body["response_format"] == {"type": "json_object"}
    assert body["max_tokens"] == 100 and body["reasoning_effort"] == "high"


def test_openai_max_tokens_param():
    p = create_provider("openai", model="m", api_key="k", max_tokens_param="max_completion_tokens")
    _, _, body = _req(p)
    assert "max_tokens" not in body and body["max_completion_tokens"] == 100


def test_openai_parse_reasoning_usage_and_filter():
    p = create_provider("openai", model="m", api_key="k")
    r = p.parse_response({"choices": [{"message": {"content": "ok", "reasoning_content": "think"},
                                       "finish_reason": "stop"}], "usage": {"total_tokens": 3}})
    assert r == ProviderResult(text="ok", thinking="think", usage_raw={"total_tokens": 3}, blocked_reason=None)
    blocked = p.parse_response({"choices": [{"message": {"content": ""}, "finish_reason": "content_filter"}]})
    assert blocked.blocked_reason


def test_openai_parse_sensitive_and_refusal_blocked():
    p = create_provider("openai", model="m", api_key="k")
    sensitive = p.parse_response({"choices": [{"message": {"content": ""}, "finish_reason": "sensitive"}]})
    assert sensitive.blocked_reason == "finish_reason=sensitive"
    refusal = p.parse_response({"choices": [{"message": {"content": None, "refusal": "I can't help with that."},
                                             "finish_reason": "stop"}]})
    assert refusal.blocked_reason and "I can't help with that." in refusal.blocked_reason
    for empty in (None, ""):
        ok = p.parse_response({"choices": [{"message": {"content": "fine", "refusal": empty},
                                            "finish_reason": "stop"}]})
        assert ok.text == "fine" and ok.blocked_reason is None


def test_anthropic_request_shape():
    p = create_provider("anthropic", model="claude-x", api_key="k")
    url, headers, body = _req(p, media_urls=[IMG, "https://x/a.png"], extra_body={"thinking": {"type": "adaptive"}})
    assert url == "https://api.anthropic.com/v1/messages"
    assert headers["x-api-key"] == "k" and headers["anthropic-version"] == "2023-06-01"
    assert body["system"] == "sys" and body["max_tokens"] == 100
    content = body["messages"][0]["content"]
    assert content[0]["source"] == {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="}
    assert content[1]["source"] == {"type": "url", "url": "https://x/a.png"}
    assert content[2] == {"type": "text", "text": "hi"}
    assert "temperature" not in body


def test_anthropic_rejects_video():
    p = create_provider("anthropic", model="c", api_key="k")
    with pytest.raises(Exception, match="video"):
        _req(p, media_urls=[VID])


def test_anthropic_parse_thinking_and_refusal():
    p = create_provider("anthropic", model="c", api_key="k")
    r = p.parse_response({"content": [{"type": "thinking", "thinking": "t"}, {"type": "text", "text": "a"}],
                          "stop_reason": "end_turn", "usage": {"input_tokens": 1, "output_tokens": 2}})
    assert (r.text, r.thinking, r.blocked_reason) == ("a", "t", None)
    assert p.parse_response({"content": [], "stop_reason": "refusal"}).blocked_reason


def test_gemini_request_shape():
    p = create_provider("gemini", model="gemini-x", api_key="k")
    history = [{"role": "user", "content": "q1", "media_urls": []},
               {"role": "assistant", "content": "a1", "media_urls": []}]
    url, headers, body = _req(p, history=history, media_urls=[VID], json_mode=True)
    assert url == "https://generativelanguage.googleapis.com/v1beta/models/gemini-x:generateContent"
    assert headers["x-goog-api-key"] == "k"
    assert [c["role"] for c in body["contents"]] == ["user", "model", "user"]
    assert body["contents"][2]["parts"][0] == {"inlineData": {"mimeType": "video/mp4", "data": "AAAA"}}
    assert body["systemInstruction"] == {"parts": [{"text": "sys"}]}
    assert body["generationConfig"] == {"temperature": 0.2, "maxOutputTokens": 100,
                                        "responseMimeType": "application/json"}


@pytest.mark.asyncio
async def test_gemini_prepare_downloads_urls():
    import httpx

    def handler(request):
        return httpx.Response(200, content=b"abc", headers={"content-type": "image/jpeg"})

    p = create_provider("gemini", model="g", api_key="k")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as c:
        _, media = await p.prepare(c, [], ["https://x/a.jpg", IMG])
    assert media == ["data:image/jpeg;base64,YWJj", IMG]


def test_gemini_parse_block_and_thoughts():
    p = create_provider("gemini", model="g", api_key="k")
    assert p.parse_response({"promptFeedback": {"blockReason": "PROHIBITED_CONTENT"}}).blocked_reason
    r = p.parse_response({"candidates": [{"content": {"parts": [{"text": "t", "thought": True}, {"text": "a"}]},
                                          "finishReason": "STOP"}], "usageMetadata": {"totalTokenCount": 5}})
    assert (r.text, r.thinking, r.usage_raw) == ("a", "t", {"totalTokenCount": 5})
