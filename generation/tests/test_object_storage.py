import asyncio
import base64
import copy
import logging
import os
import re
import sys
import types

import pytest
from PIL import Image

import dramachain_agent.auto_judger.vlm_client as vlm_client
import dramachain_agent.utils.object_storage as storage
from dramachain_agent.auto_judger.models import JudgerAPIError
from dramachain_agent.utils import image as image_utils

# Must equal the ``storage`` section of configs/global.yaml as shipped.
_SHIPPED_STORAGE = {
    "backend": "none",
    "s3": {
        "bucket": "",
        "region": "",
        "endpoint_url": "",
        "public_url_base": "",
        "key_prefix": "dramachain-agent/",
    },
    "upload_dirs": {
        "video_ref_image": "ref_images/",
        "llm_agent_image": "llm_images/",
        "judger_image": "judger/images/",
        "judger_video": "judger/videos/",
        "judger_frame": "judger/frames/",
        "export_report_base": "reports/",
        "script_ref_image": "script_ref_images/",
    },
}


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    monkeypatch.setattr(storage, "get_storage_config", lambda: copy.deepcopy(_SHIPPED_STORAGE))
    for name in list(os.environ):
        if name.startswith("S3_"):
            monkeypatch.delenv(name)
    monkeypatch.delenv("DRAMACHAIN_AGENT_STORAGE_BACKEND", raising=False)
    storage._client_cache.clear()
    yield
    storage._client_cache.clear()


def _enable_s3(monkeypatch):
    monkeypatch.setenv("DRAMACHAIN_AGENT_STORAGE_BACKEND", "s3")
    monkeypatch.setenv("S3_BUCKET", "bkt")
    monkeypatch.setenv("S3_PUBLIC_URL_BASE", "https://cdn.example.com")


@pytest.fixture
def fake_s3(monkeypatch):
    calls = []

    class FakeClient:
        def put_object(self, **kw):
            calls.append(kw)

    monkeypatch.setitem(sys.modules, "boto3", types.SimpleNamespace(client=lambda *a, **k: FakeClient()))
    _enable_s3(monkeypatch)
    return calls


def test_disabled_by_default():
    assert storage.storage_enabled() is False
    with pytest.raises(storage.StorageDisabledError):
        storage.upload_bytes(b"x", "ref_images/", "a.png", "image/png")


def test_get_upload_dir():
    assert storage.get_upload_dir("video_ref_image") == "ref_images/"
    with pytest.raises(KeyError):
        storage.get_upload_dir("nope")


def test_resolve_image_ref_falls_back_to_base64(tmp_path):
    p = tmp_path / "a.png"
    p.write_bytes(b"\x89PNG\r\n\x1a\nxxxx")
    out = image_utils.resolve_image_ref_to_url(str(p))
    assert out.startswith("data:image/png;base64,")


def test_resolve_image_ref_strict_raises(tmp_path):
    p = tmp_path / "a.png"
    p.write_bytes(b"\x89PNG\r\n\x1a\nxxxx")
    with pytest.raises(RuntimeError, match="storage"):
        image_utils.resolve_image_ref_to_url(str(p), strict=True)


def test_s3_upload(fake_s3):
    url = storage.upload_bytes(b"data", "ref_images/", "a.png", "image/png")
    assert url == "https://cdn.example.com/dramachain-agent/ref_images/a.png"
    assert fake_s3[-1] == {"Bucket": "bkt", "Key": "dramachain-agent/ref_images/a.png", "Body": b"data", "ContentType": "image/png"}

    url = storage.upload_bytes(b"data", "ref_images/", "角色 1.png", "image/png")
    assert fake_s3[-1]["Key"] == "dramachain-agent/ref_images/角色 1.png"
    assert url == "https://cdn.example.com/dramachain-agent/ref_images/%E8%A7%92%E8%89%B2%201.png"


def test_s3_key_prefix_gets_trailing_slash(fake_s3, monkeypatch):
    monkeypatch.setenv("S3_KEY_PREFIX", "team")
    url = storage.upload_bytes(b"x", "ref_images/", "a.png", "image/png")
    assert fake_s3[-1]["Key"] == "team/ref_images/a.png"
    assert url == "https://cdn.example.com/team/ref_images/a.png"


def test_missing_boto3_hint(monkeypatch):
    monkeypatch.setitem(sys.modules, "boto3", None)
    _enable_s3(monkeypatch)
    hint = "S3 storage requires boto3: pip install boto3 (or: uv sync --extra s3)"
    with pytest.raises(RuntimeError, match=re.escape(hint)):
        storage.upload_bytes(b"x", "ref_images/", "a.png", "image/png")


def test_incomplete_s3_config_warns_once(monkeypatch, caplog):
    monkeypatch.setattr(storage, "_incomplete_s3_warned", False)
    monkeypatch.setenv("DRAMACHAIN_AGENT_STORAGE_BACKEND", "s3")
    monkeypatch.setenv("S3_BUCKET", "bkt")
    with caplog.at_level(logging.WARNING):
        assert storage.storage_enabled() is False
        assert storage.storage_enabled() is False
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "S3_PUBLIC_URL_BASE" in warnings[0]
    assert "S3_BUCKET" not in warnings[0]


def test_b64_upload_disabled_raises_without_sleep(monkeypatch):
    sleeps = []
    monkeypatch.setattr(image_utils.time, "sleep", sleeps.append)
    with pytest.raises(storage.StorageDisabledError):
        image_utils.storage_upload_b64_with_retry("aGVsbG8=", "judger/images/", "a.png")
    assert sleeps == []


def test_judger_image_inline_when_storage_disabled(tmp_path):
    p = tmp_path / "frame.png"
    Image.new("RGB", (64, 32), (200, 30, 30)).save(p)
    out = vlm_client._resolve_image_ref_for_judger(str(p))
    assert out.startswith("data:image/jpeg;base64,")
    assert base64.b64decode(out.split(",", 1)[1])[:3] == b"\xff\xd8\xff"


def test_judger_video_inline_when_storage_disabled(tmp_path):
    v = tmp_path / "clip.mp4"
    v.write_bytes(b"\x00\x00\x00\x18ftypmp42")
    out = vlm_client._resolve_video_ref(str(v))
    assert out == "data:video/mp4;base64," + base64.b64encode(v.read_bytes()).decode()


def test_judger_video_guard_counts_base64_size(tmp_path, monkeypatch):
    monkeypatch.setattr(vlm_client, "_INLINE_VIDEO_MAX_BYTES", 20)
    fits = tmp_path / "fits.mp4"
    fits.write_bytes(b"x" * 15)  # 20 bytes once base64-encoded
    assert vlm_client._resolve_video_ref(str(fits)).startswith("data:video/mp4;base64,")
    too_big = tmp_path / "too_big.mp4"
    too_big.write_bytes(b"x" * 16)  # 24 bytes once base64-encoded
    with pytest.raises(ValueError, match="base64"):
        vlm_client._resolve_video_ref(str(too_big))


class _FailingGenerator:
    def __init__(self, **kwargs):
        self.marker = "fake/model"
        self.temperature = kwargs.get("temperature")
        self._history = []
        self.calls = 0

    async def chat(self, **kwargs):
        self.calls += 1
        raise RuntimeError("upstream rejected the request")


@pytest.mark.parametrize("enabled", [False, True])
def test_judger_base64_switch_requires_storage(monkeypatch, enabled):
    monkeypatch.setattr(vlm_client, "LLMVLMGenerator", _FailingGenerator)
    if enabled:
        _enable_s3(monkeypatch)
    client = vlm_client.JudgerVLMClient(video_frame_fallback=True)
    for _ in range(3):
        with pytest.raises(JudgerAPIError):
            asyncio.run(client._chat_once("score", ["data:image/png;base64,AAAA"], None, None, False, 1))
    assert client._force_base64 is enabled
    assert client._remote_url_fail_count == (3 if enabled else 0)
    assert client._generator.calls == (4 if enabled else 3)
