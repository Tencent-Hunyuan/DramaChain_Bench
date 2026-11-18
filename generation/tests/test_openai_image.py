"""OpenAI GPT Image 图像组件测试（官方 Images API；纯离线：替身 HTTP 会话，不发真实请求）。

重点锁定：
  - 无参考图 → ``{base_url}/images/generations``；有参考图 → ``{base_url}/images/edits``
  - 鉴权只有 ``Authorization: Bearer <OPENAI_API_KEY>``，URL / 请求头不带任何路由查询串
  - 参考图内联为 base64 data URL；输入图最多 16 张，超出在客户端截断
  - 自定义 size 的官方约束（16 的倍数 / 1:3~3:1 / 单边 ≤ 3840 / 总像素区间）由客户端归一化

跑法：
    python -m pytest tests/test_openai_image.py -v
"""

import asyncio
import base64
import json
import logging
import pathlib

import aiohttp
import pytest
import yaml

from dramachain_agent.tools.image_generator_openai_api import (
    ImageGeneratorOpenAIAPI,
    _SIZE_MAX_EDGE,
    _SIZE_MAX_PIXELS,
    _SIZE_MAX_RATIO,
    _SIZE_MIN_PIXELS,
    _SIZE_STEP,
)
from dramachain_agent.utils.exceptions import (
    ContentModerationError,
    NonRetryableRequestError,
    ResourceExhaustedError,
)

_ROOT = pathlib.Path(__file__).resolve().parent.parent
_IMAGE_DIR = _ROOT / "configs" / "components" / "image"

BASE_URL = "https://api.openai.com/v1"
_CREDENTIAL_KEYS = ("api_key", "apikey", "user", "password", "secret")

_QUALITY_BY_YAML = {
    "gpt_image_2.yaml": ("gpt-image-2", {"low", "medium", "high", "auto"}),
    "gpt_image_2_5_sunburst.yaml": ("gpt-image-2.5-sunburst", {"low", "medium", "high", "xhigh", "max", "auto"}),
}

# 1x1 PNG，用于参考图相关用例
_TINY_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)

_OK_PAYLOAD = {"data": [{"b64_json": "QUJD"}], "output_format": "png"}


def _load(fname: str) -> dict:
    with open(_IMAGE_DIR / fname, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def _gen(**kw) -> ImageGeneratorOpenAIAPI:
    return ImageGeneratorOpenAIAPI(**kw)


# ── 组件 YAML ────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("fname", sorted(_QUALITY_BY_YAML))
def test_yaml_targets_official_images_api(fname):
    """模型 / 端点 / 密钥环境变量名写在 YAML；密钥值一律不出现。"""
    cfg = _load(fname)
    model = _QUALITY_BY_YAML[fname][0]
    assert cfg["class_path"] == "dramachain_agent.tools.ImageGeneratorOpenAIAPI"
    init = cfg["init_args"]
    assert init["model"] == model
    assert init["base_url"] == BASE_URL
    assert init["api_key_env"] == "OPENAI_API_KEY"
    assert init["max_ref_images"] == ImageGeneratorOpenAIAPI.MAX_REF_IMAGES == 16
    for key in _CREDENTIAL_KEYS:
        assert key not in init, key

    gen = ImageGeneratorOpenAIAPI(**init)
    assert gen.model == model
    assert gen._url_generations == f"{BASE_URL}/images/generations"
    assert gen._url_edits == f"{BASE_URL}/images/edits"


@pytest.mark.parametrize("fname", sorted(_QUALITY_BY_YAML))
def test_yaml_inference_params_are_supported(fname):
    """YAML 不能配本模型不支持的参数，否则每次调用都是确定性 400。"""
    ip = _load(fname)["inference_params"]
    for banned in ("response_format", "style", "input_fidelity"):
        assert banned not in ip, banned
    assert ip["quality"] in _QUALITY_BY_YAML[fname][1]
    assert ip["output_format"] in ("png", "jpeg", "webp")
    assert ip["moderation"] in ("low", "auto")
    if ip.get("output_format") == "png":
        assert "output_compression" not in ip
    # YAML 的 size 本身就应合法——归一化是兜底
    assert ImageGeneratorOpenAIAPI._normalize_size(ip["size"]) == ip["size"]


# ── 构造 ─────────────────────────────────────────────────────────────────────

def test_defaults_to_official_endpoint_and_env_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    gen = ImageGeneratorOpenAIAPI()
    assert gen.model == ImageGeneratorOpenAIAPI.DEFAULT_MODEL == "gpt-image-2"
    assert gen.base_url == BASE_URL
    assert gen.api_key == "test-key"


def test_reads_key_from_configured_env_var_and_normalizes_base_url(monkeypatch):
    monkeypatch.setenv("MY_OPENAI_KEY", "other-key")
    gen = ImageGeneratorOpenAIAPI(api_key_env="MY_OPENAI_KEY", base_url="api.example.com/v1/")
    assert gen.api_key == "other-key"
    assert gen._url_generations == "https://api.example.com/v1/images/generations"
    assert gen._url_edits == "https://api.example.com/v1/images/edits"


def test_warns_but_constructs_without_key(monkeypatch, caplog):
    """缺密钥只告警、不抛错：web 需要能在未配置密钥时列出组件。"""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with caplog.at_level(logging.WARNING):
        gen = ImageGeneratorOpenAIAPI()
    assert gen.api_key == ""
    assert "OPENAI_API_KEY" in caplog.text


def test_ignores_unknown_init_kwargs():
    """pipeline 会把整份 init_args 展开传入，未知键必须被忽略而不是报错。"""
    gen = ImageGeneratorOpenAIAPI(rate_limiter=None, retry_delay=2.0, some_future_option=True)
    assert gen.retry_delay == 2.0
    assert not hasattr(gen, "some_future_option")


# ── 请求：端点与鉴权（替身 aiohttp 会话） ────────────────────────────────────

class _FakeResp:
    def __init__(self, payload, status=200, headers=None):
        self.status = status
        self.headers = headers or {}
        self._payload = payload

    async def json(self, content_type=None):
        return self._payload

    async def text(self):
        return json.dumps(self._payload)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


class _FakeSession:
    """记录请求的 aiohttp.ClientSession 替身：每次 POST 都返回同一个响应。"""

    def __init__(self, resp):
        self._resp = resp
        self.requests = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    def post(self, url, json=None, headers=None, timeout=None):  # noqa: A002
        self.requests.append((url, dict(headers or {}), json))
        return self._resp


def _install_session(monkeypatch, resp) -> _FakeSession:
    session = _FakeSession(resp)
    monkeypatch.setattr(aiohttp, "ClientSession", lambda *a, **k: session)
    return session


def test_text_to_image_posts_to_generations_with_bearer_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    session = _install_session(monkeypatch, _FakeResp(_OK_PAYLOAD))

    out = asyncio.run(ImageGeneratorOpenAIAPI().generate_single_image("a cat", size="1536x1024"))

    assert out.fmt == "b64" and out.ext == "png" and out.data == "QUJD"
    (url, headers, body), = session.requests
    assert url == f"{BASE_URL}/images/generations"
    assert headers["Authorization"] == "Bearer test-key"
    assert "?" not in url and "provider=" not in url
    assert "provider=" not in headers["Authorization"]
    assert body["model"] == "gpt-image-2" and body["size"] == "1536x1024"
    assert "images" not in body


def test_reference_images_post_to_edits_as_data_urls(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    ref = tmp_path / "ref.png"
    ref.write_bytes(_TINY_PNG)
    session = _install_session(monkeypatch, _FakeResp(_OK_PAYLOAD))

    gen = ImageGeneratorOpenAIAPI(model="gpt-image-2.5-sunburst")
    asyncio.run(gen.generate_single_image("repaint at night", reference_image_paths=[str(ref)]))

    (url, headers, body), = session.requests
    assert url == f"{BASE_URL}/images/edits"
    assert headers["Authorization"] == "Bearer test-key"
    assert "?" not in url and "provider=" not in url
    assert "provider=" not in headers["Authorization"]
    assert body["model"] == "gpt-image-2.5-sunburst"
    assert body["images"] == [{"image_url": "data:image/png;base64," + base64.b64encode(_TINY_PNG).decode()}]


def test_auth_error_over_http_is_non_retryable_and_names_env_var(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "bad-key")
    session = _install_session(monkeypatch, _FakeResp(
        {"error": {"message": "Incorrect API key provided", "type": "invalid_request_error",
                   "code": "invalid_api_key"}},
        status=401,
    ))
    with pytest.raises(NonRetryableRequestError, match="OPENAI_API_KEY"):
        asyncio.run(ImageGeneratorOpenAIAPI().generate_single_image("a cat"))
    assert len(session.requests) == 1


# ── size 归一化：官方 5 条约束 ────────────────────────────────────────────────

def _parse(size: str):
    w, h = size.split("x")
    return int(w), int(h)


@pytest.mark.parametrize("raw", [
    "1536x1024", "1024x1024", "1024x1536", "1600x900", "512x512", "768x768",
    "3840x2176", "3856x2160", "1000x1000", "2730x1536", "816x816", "4000x500",
])
def test_normalized_size_always_satisfies_all_constraints(raw):
    out = ImageGeneratorOpenAIAPI._normalize_size(raw)
    w, h = _parse(out)
    assert w % _SIZE_STEP == 0 and h % _SIZE_STEP == 0, f"{raw} → {out} 不是 16 的倍数"
    assert _SIZE_MIN_PIXELS <= w * h <= _SIZE_MAX_PIXELS, f"{raw} → {out} 总像素越界 ({w*h})"
    assert max(w, h) <= _SIZE_MAX_EDGE, f"{raw} → {out} 单边超限"
    assert 1 / _SIZE_MAX_RATIO <= w / h <= _SIZE_MAX_RATIO, f"{raw} → {out} 宽高比越界"


def test_valid_size_passes_through_untouched():
    """已经合法的尺寸不能被改写，否则横向对比的出图尺寸会悄悄漂移。"""
    for ok in ("1536x1024", "1024x1024", "1024x1536"):
        assert ImageGeneratorOpenAIAPI._normalize_size(ok) == ok


def test_below_minimum_pixel_budget_is_scaled_up():
    """512x512 / 768x768 满足 16 整除和宽高比，但总像素低于下限。"""
    for small in ("512x512", "768x768"):
        w, h = _parse(ImageGeneratorOpenAIAPI._normalize_size(small))
        assert w * h >= _SIZE_MIN_PIXELS
        assert w == h  # 正方形应保持正方形


def test_non_multiple_of_16_is_snapped():
    """1600x900 是 pipeline 里的常用尺寸，但 900 不是 16 的倍数。"""
    w, h = _parse(ImageGeneratorOpenAIAPI._normalize_size("1600x900"))
    assert (w, h) == (1600, 912)  # 900 → 912，宽不变


def test_oversized_is_scaled_down_within_budget():
    w, h = _parse(ImageGeneratorOpenAIAPI._normalize_size("3856x2160"))
    assert max(w, h) <= _SIZE_MAX_EDGE and w * h <= _SIZE_MAX_PIXELS


def test_extreme_ratio_is_clamped():
    w, h = _parse(ImageGeneratorOpenAIAPI._normalize_size("4000x500"))
    assert w / h <= _SIZE_MAX_RATIO


@pytest.mark.parametrize("raw", [None, "", "auto", "not-a-size"])
def test_auto_and_unparsable_size_fall_back_to_model_choice(raw):
    assert ImageGeneratorOpenAIAPI._normalize_size(raw) is None


# ── 请求体 ────────────────────────────────────────────────────────────────────

def test_t2i_body_has_no_images_field():
    body = _gen(model="gpt-image-2.5-sunburst")._build_body(
        prompt="a cat", ref_data_urls=[], size="1536x1024", quality="high")
    assert body["model"] == "gpt-image-2.5-sunburst"
    assert body["prompt"] == "a cat"
    assert body["size"] == "1536x1024"
    assert body["quality"] == "high"
    assert body["n"] == 1
    assert "images" not in body and "mask" not in body


def test_edit_body_wraps_refs_in_image_url_objects():
    urls = ["data:image/png;base64,AAA", "data:image/png;base64,BBB"]
    body = _gen()._build_body(prompt="merge", ref_data_urls=urls)
    assert body["images"] == [{"image_url": urls[0]}, {"image_url": urls[1]}]


def test_mask_only_attached_alongside_refs():
    body = _gen()._build_body(prompt="inpaint", ref_data_urls=["data:image/png;base64,AAA"],
                              mask_data_url="data:image/png;base64,MMM")
    assert body["mask"] == {"image_url": "data:image/png;base64,MMM"}


def test_unsupported_params_are_filtered_out():
    """response_format / style / input_fidelity 等 GPT Image 不接受的参数在客户端滤掉。"""
    body = _gen()._build_body(
        prompt="a cat", ref_data_urls=["data:image/png;base64,AAA"],
        extra={"response_format": "url", "style": "vivid", "input_fidelity": "high",
               "aspect_ratio": "16:9", "watermark": False, "user": "tester"},
    )
    for banned in ("response_format", "style", "input_fidelity", "aspect_ratio", "watermark"):
        assert banned not in body, banned
    assert body["user"] == "tester"   # 支持的参数原样下发


def test_png_rejects_output_compression_below_100():
    """output_compression 只对 jpeg / webp 生效，png 时客户端直接丢弃。"""
    body = _gen()._build_body(prompt="a cat", ref_data_urls=[],
                              output_format="png", output_compression=50)
    assert "output_compression" not in body


def test_webp_keeps_output_compression():
    body = _gen()._build_body(prompt="a cat", ref_data_urls=[],
                              output_format="webp", output_compression=50)
    assert body["output_compression"] == 50


def test_params_override_wins():
    body = _gen()._build_body(prompt="a cat", ref_data_urls=[], quality="high",
                              params={"quality": "max"})
    assert body["quality"] == "max"


# ── 参考图：内联 base64 ───────────────────────────────────────────────────────

def test_local_path_becomes_data_url(tmp_path):
    p = tmp_path / "ref.png"
    p.write_bytes(_TINY_PNG)
    url = asyncio.run(ImageGeneratorOpenAIAPI._to_data_url(str(p)))
    assert url.startswith("data:image/png;base64,")


def test_existing_data_url_passes_through():
    src = "data:image/png;base64,AAA"
    assert asyncio.run(ImageGeneratorOpenAIAPI._to_data_url(src)) == src


def test_ref_images_truncated_to_cap(tmp_path, caplog):
    """输入图上限 16 张：截断发生在客户端且留痕。"""
    p = tmp_path / "ref.png"
    p.write_bytes(_TINY_PNG)
    gen = _gen(max_ref_images=16)
    with caplog.at_level(logging.WARNING):
        body = asyncio.run(_build_via_public_api(gen, [str(p)] * 25))
    assert len(body["images"]) == 16
    assert "参考图上限" in caplog.text


async def _build_via_public_api(gen, refs):
    """走 generate_single_image 的真实路径直到发请求前，捕获请求体。

    截断逻辑在 generate_single_image 里（而不是 _build_body），所以必须从公开入口进。
    """
    captured = {}

    class _Boom(Exception):
        pass

    async def _fake_to_data_url(ref):
        return "data:image/png;base64,AAA"

    orig_build = gen._build_body

    def _spy(**kw):
        captured.update(orig_build(**kw))
        raise _Boom()

    gen._build_body = _spy
    gen._to_data_url = staticmethod(_fake_to_data_url)
    try:
        await gen.generate_single_image.__wrapped__(gen, prompt="x", reference_image_paths=refs)
    except _Boom:
        pass
    return captured


# ── 响应解析 ──────────────────────────────────────────────────────────────────

def test_parse_answer_reads_b64_json():
    out = ImageGeneratorOpenAIAPI._parse_answer({"data": [{"b64_json": "QUJD"}], "output_format": "png"})
    assert out.fmt == "b64" and out.ext == "png" and out.data == "QUJD"


def test_parse_answer_uses_output_format_for_ext():
    out = ImageGeneratorOpenAIAPI._parse_answer({"data": [{"b64_json": "QUJD"}], "output_format": "jpeg"})
    assert out.ext == "jpg"


def test_parse_answer_without_data_raises():
    with pytest.raises(ValueError):
        ImageGeneratorOpenAIAPI._parse_answer({"data": []})


# ── 错误分档 ──────────────────────────────────────────────────────────────────

def _err(status, code="", etype="", message="boom"):
    return status, {"error": {"code": code, "type": etype, "message": message}}


@pytest.mark.parametrize("code", [
    "invalid_value", "unknown_parameter", "mutually_exclusive_parameters",
    "integer_above_max_value", "string_above_max_length",
])
def test_deterministic_400_is_non_retryable(code):
    """参数问题重试无意义，必须快速失败。"""
    status, payload = _err(400, code=code, etype="invalid_request_error")
    with pytest.raises(NonRetryableRequestError):
        _gen()._raise_for_error(status, payload)


@pytest.mark.parametrize("status", [401, 403])
def test_auth_failure_is_non_retryable_and_names_env_var(status):
    status, payload = _err(status, message="Incorrect API key provided")
    with pytest.raises(NonRetryableRequestError, match="OPENAI_API_KEY"):
        _gen()._raise_for_error(status, payload)


def test_unknown_model_is_non_retryable():
    status, payload = _err(404, code="model_not_found", message="The model does not exist")
    with pytest.raises(NonRetryableRequestError):
        _gen()._raise_for_error(status, payload)


def test_rate_limit_honours_retry_after_header():
    status, payload = _err(429, code="rate_limit_exceeded", message="Rate limit reached for requests")
    with pytest.raises(ResourceExhaustedError) as ei:
        _gen()._raise_for_error(status, payload, {"Retry-After": "42"})
    assert ei.value.retry_after_seconds == 42.0


def test_insufficient_quota_is_not_retried():
    """额度用尽不是瞬态限流，重试不会恢复。"""
    status, payload = _err(429, code="insufficient_quota", etype="insufficient_quota",
                           message="You exceeded your current quota")
    with pytest.raises(NonRetryableRequestError):
        _gen()._raise_for_error(status, payload)


def test_overloaded_is_retryable():
    status, payload = _err(503, code="server_is_overloaded")
    with pytest.raises(ResourceExhaustedError):
        _gen()._raise_for_error(status, payload)


def test_bad_gateway_maps_to_retryable_timeout():
    status, payload = _err(502, message="Bad gateway")
    with pytest.raises(TimeoutError):
        _gen()._raise_for_error(status, payload)


def test_server_error_stays_retryable():
    status, payload = _err(500, code="server_error", message="The server had an error")
    with pytest.raises(Exception) as ei:
        _gen()._raise_for_error(status, payload)
    assert not isinstance(ei.value, NonRetryableRequestError)


def test_moderation_maps_to_content_moderation_error():
    status, payload = _err(400, code="moderation_blocked", etype="image_generation_user_error",
                           message="Your request was rejected by the safety system")
    with pytest.raises(ContentModerationError):
        _gen()._raise_for_error(status, payload)


def test_overlong_prompt_fails_fast():
    gen = _gen()
    with pytest.raises(NonRetryableRequestError):
        asyncio.run(gen.generate_single_image.__wrapped__(gen, prompt="x" * 32_001))
