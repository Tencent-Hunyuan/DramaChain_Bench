"""Seedream 图像组件测试（火山方舟 Ark 官方 API；纯离线：替身 HTTP 会话，不发真实请求）。

重点锁定：
  - ``POST {base_url}/api/v3/images/generations``，鉴权只有 ``Authorization: Bearer <ARK_API_KEY>``
  - 请求体 model 取 YAML；未配置对象存储时参考图以 base64 data URI 发送（单张字符串、多张数组）
  - 参考图最多 10 张，超出在客户端截断
  - 鉴权失败 / 模型未开通 / 参数错误不重试；限流与服务端错误重试；内容安全交上层改写

跑法：
    python -m pytest tests/test_seedream_ark.py -v
"""

import asyncio
import base64
import json
import logging
import pathlib

import aiohttp
import pytest
import yaml

from dramachain_agent.tools.image_generator_seedream_ark_api import ImageGeneratorSeedreamArkAPI
from dramachain_agent.utils.exceptions import ContentModerationError, NonRetryableRequestError, ResourceExhaustedError

_ROOT = pathlib.Path(__file__).resolve().parent.parent
_IMAGE_DIR = _ROOT / "configs" / "components" / "image"

YAML_NAME = "seedream_5_pro.yaml"
MODEL = "doubao-seedream-5-0-pro-260628"
BASE_URL = "https://ark.cn-beijing.volces.com"
GENERATIONS_URL = f"{BASE_URL}/api/v3/images/generations"

_CREDENTIAL_KEYS = ("api_key", "apikey", "user", "password", "secret")
_BODY_KEYS = {"model", "prompt", "image", "size", "output_format", "response_format", "watermark"}

# 1x1 PNG
_TINY_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)
_TINY_PNG_URI = "data:image/png;base64," + base64.b64encode(_TINY_PNG).decode()

_OK_PAYLOAD = {
    "model": MODEL,
    "created": 1,
    "data": [{"url": "https://example.com/out.png", "size": "2048x2048", "output_format": "png"}],
}


def _load() -> dict:
    with open(_IMAGE_DIR / YAML_NAME, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def _gen(**kw) -> ImageGeneratorSeedreamArkAPI:
    return ImageGeneratorSeedreamArkAPI(**kw)


# ── 组件 YAML ────────────────────────────────────────────────────────────────

def test_yaml_targets_official_endpoint_with_env_key():
    cfg = _load()
    assert cfg["class_path"] == "dramachain_agent.tools.ImageGeneratorSeedreamArkAPI"
    init = cfg["init_args"]
    assert init["model"] == MODEL
    assert init["base_url"] == BASE_URL
    assert not init["base_url"].rstrip("/").endswith("/api/v3")  # 只填域名，路径由客户端拼接
    assert init["api_key_env"] == "ARK_API_KEY"
    for key in _CREDENTIAL_KEYS:
        assert key not in init, key


def test_yaml_inference_params_match_public_api():
    ip = _load()["inference_params"]
    assert ip["size"] in ("1K", "2K")
    assert ip["response_format"] in ("url", "b64_json")
    assert ip["output_format"] in ("png", "jpeg")
    assert ip["watermark"] is False
    # Seedream 5.0 Pro 不支持组图输出
    assert "sequential_image_generation" not in ip


# ── 构造 ─────────────────────────────────────────────────────────────────────

def test_defaults_to_official_endpoint_and_env_key(monkeypatch):
    monkeypatch.setenv("ARK_API_KEY", "test-key")
    gen = ImageGeneratorSeedreamArkAPI()
    assert gen.model == ImageGeneratorSeedreamArkAPI.DEFAULT_MODEL == MODEL
    assert gen.base_url == BASE_URL
    assert gen.api_key == "test-key"
    assert gen._url == GENERATIONS_URL


def test_reads_key_from_configured_env_var_and_normalizes_base_url(monkeypatch):
    monkeypatch.setenv("MY_ARK_KEY", "other-key")
    gen = ImageGeneratorSeedreamArkAPI(api_key_env="MY_ARK_KEY", base_url="ark.example.com/")
    assert gen.api_key == "other-key"
    assert gen._url == "https://ark.example.com/api/v3/images/generations"


def test_warns_but_constructs_without_key(monkeypatch, caplog):
    monkeypatch.delenv("ARK_API_KEY", raising=False)
    with caplog.at_level(logging.WARNING):
        gen = ImageGeneratorSeedreamArkAPI()
    assert gen.api_key == ""
    assert "ARK_API_KEY" in caplog.text


def test_ignores_unknown_init_kwargs():
    """pipeline 会把整份 init_args 展开传入，未知键必须被忽略而不是报错。"""
    gen = ImageGeneratorSeedreamArkAPI(rate_limiter=None, retry_delay=2.0, some_future_option=True)
    assert gen.retry_delay == 2.0
    assert not hasattr(gen, "some_future_option")


# ── 请求（替身 aiohttp 会话） ─────────────────────────────────────────────────

class _FakeResp:
    def __init__(self, payload, status=200):
        self.status = status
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


@pytest.fixture
def storage_off(monkeypatch):
    monkeypatch.setenv("DRAMACHAIN_AGENT_STORAGE_BACKEND", "none")


def test_text_to_image_posts_yaml_model_with_bearer_key(monkeypatch):
    monkeypatch.setenv("ARK_API_KEY", "test-key")
    session = _install_session(monkeypatch, _FakeResp(_OK_PAYLOAD))
    cfg = _load()

    out = asyncio.run(_gen(**cfg["init_args"]).generate_single_image("a cat", **cfg["inference_params"]))

    assert out.fmt == "url" and out.data == "https://example.com/out.png" and out.ext == "png"
    (url, headers, body), = session.requests
    assert url == GENERATIONS_URL
    assert headers["Authorization"] == "Bearer test-key"
    assert "?" not in url and "provider=" not in headers["Authorization"]
    assert body["model"] == cfg["init_args"]["model"] == MODEL
    assert body["prompt"] == "a cat" and body["size"] == cfg["inference_params"]["size"]
    assert "image" not in body
    assert set(body) <= _BODY_KEYS, set(body) - _BODY_KEYS  # 请求体只含 Ark 原生字段


def test_single_reference_is_sent_as_data_uri_string(monkeypatch, tmp_path, storage_off):
    monkeypatch.setenv("ARK_API_KEY", "test-key")
    ref = tmp_path / "ref.png"
    ref.write_bytes(_TINY_PNG)
    session = _install_session(monkeypatch, _FakeResp(_OK_PAYLOAD))

    asyncio.run(_gen().generate_single_image("keep the face", reference_image_paths=[str(ref)]))

    body = session.requests[0][2]
    assert body["image"] == _TINY_PNG_URI


def test_multiple_references_are_sent_as_data_uri_list(monkeypatch, tmp_path, storage_off):
    monkeypatch.setenv("ARK_API_KEY", "test-key")
    refs = []
    for i in range(2):
        p = tmp_path / f"ref{i}.png"
        p.write_bytes(_TINY_PNG)
        refs.append(str(p))
    session = _install_session(monkeypatch, _FakeResp(_OK_PAYLOAD))

    asyncio.run(_gen().generate_single_image("merge", reference_image_paths=refs))

    body = session.requests[0][2]
    assert body["image"] == [_TINY_PNG_URI, _TINY_PNG_URI]


def test_reference_images_are_capped_at_ten(monkeypatch, tmp_path, storage_off, caplog):
    monkeypatch.setenv("ARK_API_KEY", "test-key")
    p = tmp_path / "ref.png"
    p.write_bytes(_TINY_PNG)
    session = _install_session(monkeypatch, _FakeResp(_OK_PAYLOAD))

    with caplog.at_level(logging.WARNING):
        asyncio.run(_gen().generate_single_image("merge", reference_image_paths=[str(p)] * 12))

    assert ImageGeneratorSeedreamArkAPI.MAX_REF_IMAGES == 10
    assert len(session.requests[0][2]["image"]) == 10
    assert "10" in caplog.text


def test_b64_response_is_returned_as_b64(monkeypatch):
    monkeypatch.setenv("ARK_API_KEY", "test-key")
    _install_session(monkeypatch, _FakeResp({"data": [{"b64_json": "QUJD", "output_format": "jpeg"}]}))
    out = asyncio.run(_gen().generate_single_image("a cat", response_format="b64_json"))
    assert out.fmt == "b64" and out.data == "QUJD" and out.ext == "jpg"


def test_auth_error_over_http_is_non_retryable_and_names_env_var(monkeypatch):
    monkeypatch.setenv("ARK_API_KEY", "bad-key")
    session = _install_session(monkeypatch, _FakeResp(
        {"error": {"code": "AuthenticationError", "type": "Unauthorized",
                   "message": "The API key or AK/SK in the request is missing or invalid."}},
        status=401,
    ))
    with pytest.raises(NonRetryableRequestError, match="ARK_API_KEY"):
        asyncio.run(_gen().generate_single_image("a cat"))
    assert len(session.requests) == 1


# ── 错误分档 ──────────────────────────────────────────────────────────────────

def _ark_error(code, message="boom", etype=""):
    return {"error": {"code": code, "message": message, "param": "", "type": etype}}


@pytest.mark.parametrize("status, code", [
    (401, "AuthenticationError"),
    (403, "AccessDenied"),
    (403, "AccountOverdueError"),
])
def test_auth_and_permission_errors_are_non_retryable(status, code):
    with pytest.raises(NonRetryableRequestError, match="ARK_API_KEY"):
        _gen()._raise_for_error(status, _ark_error(code))


@pytest.mark.parametrize("code, message", [
    ("ModelNotOpen", "Your account has not activated the model. Please activate the model service in the Ark Console."),
    ("InvalidEndpointOrModel.NotFound", "The model or endpoint does not exist or you do not have access to it."),
])
def test_model_not_activated_is_non_retryable(code, message):
    with pytest.raises(NonRetryableRequestError) as ei:
        _gen()._raise_for_error(404, _ark_error(code, message, "NotFound"))
    assert "/api/v3" in str(ei.value)


def test_free_quota_exhausted_is_non_retryable():
    with pytest.raises(NonRetryableRequestError):
        _gen()._raise_for_error(429, _ark_error("QuotaExceeded", "exhausted its free trial quota"))


@pytest.mark.parametrize("code", ["InvalidParameter", "MissingParameter"])
def test_parameter_errors_are_non_retryable(code):
    with pytest.raises(NonRetryableRequestError):
        _gen()._raise_for_error(400, _ark_error(code, "One or more parameters specified in the request are not valid."))


@pytest.mark.parametrize("code", ["RateLimitExceeded.EndpointRPMExceeded", "ServerOverloaded"])
def test_rate_limits_are_retryable(code):
    with pytest.raises(ResourceExhaustedError):
        _gen()._raise_for_error(429, _ark_error(code))


def test_server_errors_are_retryable():
    with pytest.raises(ResourceExhaustedError):
        _gen()._raise_for_error(500, _ark_error("InternalServiceError", "The service encountered an unexpected internal error."))


@pytest.mark.parametrize("code", [
    "InputTextSensitiveContentDetected",
    "OutputImageSensitiveContentDetected",
])
def test_sensitive_content_maps_to_content_moderation(code):
    with pytest.raises(ContentModerationError):
        _gen()._raise_for_error(400, _ark_error(code, "The request failed because the input text may contain sensitive information."))


def test_success_without_data_raises_value_error(monkeypatch):
    monkeypatch.setenv("ARK_API_KEY", "test-key")
    gen = _gen()
    _install_session(monkeypatch, _FakeResp({"data": []}))
    with pytest.raises(ValueError):
        asyncio.run(gen.generate_single_image.__wrapped__(gen, "a cat"))
