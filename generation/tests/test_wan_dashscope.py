"""万相 3.0 视频组件测试（阿里云百炼 DashScope 官方 API；纯逻辑/配置校验，不发任何真实请求）。

协议层逻辑（auth / media / payload / 轮询）在 ``dramachain_agent.tools.wan_dashscope_client``，generator 为
``VideoGeneratorWanDashScopeAPI``。重点锁定几条官方协议约束：
- 素材组合非法**不是**创建期 400：创建照样 200 + PENDING，要轮询到终态才 FAILED，
  所以本地前置校验必须有（否则白等一轮轮询）
- 首尾帧组（first_frame/last_frame）与全能参考组（reference_*/file/link）互斥；
  file 与 link 也互斥
- media 含 file/link 时 prompt_extend 必须为 true
- 视频延长（extend）场景 ratio 必须 adaptive
- duration 2~30 或 -1（智能时长）；resolution 480P/720P/1080P；ratio **无** 21:9
- 创建请求必须带 ``X-DashScope-Async: enable``

跑法：
    python -m pytest tests/test_wan_dashscope.py -v
"""

import asyncio
import importlib
import json
import logging
import os
import pathlib

import aiohttp
import pytest
import yaml

from dramachain_agent.tools import wan_dashscope_client as wan
from dramachain_agent.tools.video_generator_wan_dashscope_api import VideoGeneratorWanDashScopeAPI
from dramachain_agent.utils.exceptions import ContentModerationError, NonRetryableRequestError, ResourceExhaustedError

_ROOT = pathlib.Path(__file__).resolve().parent.parent
_VIDEO_DIR = _ROOT / "configs" / "components" / "video"

V_WAN3 = "wan_3_0.yaml"

MODEL = "wan3.0-video"
BASE_URL = "https://dashscope.aliyuncs.com"
SUBMIT_URL = f"{BASE_URL}/api/v1/services/aigc/video-generation/video-synthesis"

_CREDENTIAL_KEYS = ("api_key", "apikey", "user", "password", "secret")


def _load(fname: str) -> dict:
    with open(_VIDEO_DIR / fname, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


# ─────────────────────────── YAML 落地与端点 ───────────────────────────

def test_yaml_exists_and_discoverable():
    assert (_VIDEO_DIR / V_WAN3).is_file()
    assert V_WAN3 in sorted(f for f in os.listdir(_VIDEO_DIR) if f.endswith(".yaml"))


def test_uses_dedicated_dashscope_adapter():
    assert _load(V_WAN3)["class_path"] == "dramachain_agent.tools.VideoGeneratorWanDashScopeAPI"


def test_yaml_targets_official_endpoint_with_env_key():
    """模型 / 端点 / 密钥环境变量名写在 YAML；密钥值一律不出现。"""
    init = _load(V_WAN3)["init_args"]
    assert init["model"] == MODEL
    assert init["base_url"] == BASE_URL
    assert init["api_key_env"] == "DASHSCOPE_API_KEY"
    for key in _CREDENTIAL_KEYS:
        assert key not in init, key


def test_paths_are_dashscope_native():
    """创建 POST video-synthesis；查询 GET /api/v1/tasks/{id}（无 body）；取消 POST .../cancel。"""
    assert wan.SUBMIT_PATH == "/api/v1/services/aigc/video-generation/video-synthesis"
    assert wan.TASK_PATH == "/api/v1/tasks/{task_id}"
    assert wan.CANCEL_PATH == "/api/v1/tasks/{task_id}/cancel"


def test_auth_header_is_plain_bearer_key():
    assert wan.build_auth_header("test-key") == "Bearer test-key"


@pytest.mark.parametrize("given,expected", [
    ("dashscope.aliyuncs.com", BASE_URL),
    ("https://dashscope-intl.aliyuncs.com/", "https://dashscope-intl.aliyuncs.com"),
    ("http://localhost:8080//", "http://localhost:8080"),
])
def test_normalize_base_url_adds_https_and_strips_slash(given, expected):
    assert wan._normalize_base_url(given) == expected


# ─────────────────────────── 参数域 ───────────────────────────

def test_duration_range_is_2_to_30():
    cfg = _load(V_WAN3)
    assert min(cfg["supported_durations"]) == wan.MIN_DURATION == 2
    assert max(cfg["supported_durations"]) == wan.MAX_DURATION == 30


def test_resolution_has_1080p_unlike_seedance():
    assert "1080P" in wan.VALID_RESOLUTIONS
    assert _load(V_WAN3)["inference_params"]["resolution"] in wan.VALID_RESOLUTIONS


def test_ratio_enum_has_no_21_9():
    """21:9 是 MiniMax-H3 才有的档，万相 3.0 没有，别照抄。"""
    assert "21:9" not in wan.VALID_RATIOS
    assert _load(V_WAN3)["inference_params"]["ratio"] in wan.VALID_RATIOS


def test_reference_cap_is_10():
    assert _load(V_WAN3)["max_reference_images"] == wan.MAX_REFERENCE_IMAGES == 10


def test_flf2v_supported():
    assert _load(V_WAN3)["flf2v_supported"] is True


@pytest.mark.parametrize("raw,expected", [
    (1, 2), (2, 2), (5, 5), (30, 30), (31, 30), (-1, -1), (None, 5), ("x", 5),
])
def test_normalize_duration_keeps_auto_and_clamps_rest(raw, expected):
    """-1 是官方的智能时长档，必须原样保留（与 MiniMax-H3 不同，那边会被夹掉）。"""
    assert wan.normalize_duration(raw) == expected


@pytest.mark.parametrize("raw,expected", [
    ("480p", "480P"), ("720P", "720P"), ("1080p", "1080P"), ("480", "480P"),
    # 非法值（2K 是 MiniMax-H3 的档，万相 3.0 没有）回落到官方默认 1080P，
    # 使"传了非法值"与"没传"两条路径结果一致
    ("2K", "1080P"), (None, "1080P"),
])
def test_normalize_resolution(raw, expected):
    assert wan.normalize_resolution(raw) == expected


def test_code_level_resolution_defaults_agree():
    """generator 签名与 client 回落两处的**代码默认**必须一致，否则出现两种"默认"。

    YAML 不参与这个断言：它可以覆盖代码默认，这里只要求它是合法档位。
    """
    import inspect

    sig = inspect.signature(VideoGeneratorWanDashScopeAPI.generate_single_video)
    assert sig.parameters["resolution"].default == wan.normalize_resolution(None), \
        "generator 签名默认与 client 回落默认不一致，调用方会拿到两种'默认'"
    assert _load(V_WAN3)["inference_params"]["resolution"] in wan.VALID_RESOLUTIONS


def test_normalize_ratio_forces_adaptive_for_extend():
    """视频延长场景官方要求 ratio 必须 adaptive。"""
    assert wan.normalize_ratio("16:9", "extend") == "adaptive"
    assert wan.normalize_ratio("16:9", "t2v") == "16:9"
    assert wan.normalize_ratio("21:9", "t2v") == "adaptive"  # 非法值回落


# ─────────────────────────── media[] 按 type 判型 ───────────────────────────

def test_media_t2v_is_empty():
    assert wan.build_media("t2v") == []


def test_media_ff2v_and_flf2v_types():
    assert [m["type"] for m in wan.build_media("ff2v", ["u1"])] == ["first_frame"]
    assert [m["type"] for m in wan.build_media("flf2v", ["u1", "u2"])] == \
        ["first_frame", "last_frame"]


def test_media_refimg2v_marks_reference_types():
    m = wan.build_media("refimg2v", ["i1", "i2"], ["v1"], ["a1"])
    assert [x["type"] for x in m] == ["reference_image", "reference_image",
                                      "reference_video", "reference_audio"]


def test_media_refimg2v_truncates_at_official_caps():
    m = wan.build_media("refimg2v", [f"i{i}" for i in range(30)],
                        [f"v{i}" for i in range(30)], [f"a{i}" for i in range(30)])
    assert sum(1 for x in m if x["type"] == "reference_image") == 10
    assert sum(1 for x in m if x["type"] == "reference_video") == 5
    assert sum(1 for x in m if x["type"] == "reference_audio") == 5


def test_media_supports_file_and_link():
    assert [m["type"] for m in wan.build_media("refimg2v", ["i"], file_url="f")] == \
        ["reference_image", "file"]
    assert [m["type"] for m in wan.build_media("refimg2v", ["i"], link_url="l")] == \
        ["reference_image", "link"]


def test_media_extend_uses_reference_video():
    assert [m["type"] for m in wan.build_media("extend", video_urls=["v1"])] == \
        ["reference_video"]


@pytest.mark.parametrize("mode,kw", [
    ("ff2v", {}), ("flf2v", {"image_urls": ["u1"]}),
    ("extend", {}), ("refimg2v", {}),
])
def test_media_rejects_insufficient_material(mode, kw):
    with pytest.raises(ValueError):
        wan.build_media(mode, **kw)


def test_media_rejects_unknown_mode():
    with pytest.raises(ValueError):
        wan.build_media("i2v", ["u1"])


# ─────────────────────────── 组间互斥 ───────────────────────────

def test_assert_groups_rejects_frame_plus_reference():
    """这类错误要轮询到终态才暴露，本地拦截省一轮空等。"""
    with pytest.raises(ValueError):
        wan.assert_media_groups_not_mixed([
            {"type": "first_frame", "url": "a"},
            {"type": "reference_image", "url": "b"},
        ])


def test_assert_groups_rejects_file_plus_link():
    with pytest.raises(ValueError):
        wan.assert_media_groups_not_mixed([
            {"type": "file", "url": "a"}, {"type": "link", "url": "b"},
        ])


def test_build_media_rejects_file_plus_link_early():
    with pytest.raises(ValueError):
        wan.build_media("refimg2v", ["i"], file_url="f", link_url="l")


@pytest.mark.parametrize("mode,kw", [
    ("t2v", {}), ("ff2v", {"image_urls": ["u1"]}),
    ("flf2v", {"image_urls": ["u1", "u2"]}), ("refimg2v", {"image_urls": ["u1"]}),
    ("extend", {"video_urls": ["v1"]}),
])
def test_assert_groups_accepts_each_single_paradigm(mode, kw):
    wan.assert_media_groups_not_mixed(wan.build_media(mode, **kw))


# ─────────────────────────── payload 结构 ───────────────────────────

def test_payload_shape_is_model_input_parameters():
    """百炼协议的三段式 body；与 Ark/MiniMax 的扁平 body 不同。"""
    p = wan.build_payload("t2v", "prompt")
    assert set(p) == {"model", "input", "parameters"}
    assert p["model"] == wan.MODEL_NAME == MODEL
    assert p["input"]["prompt"] == "prompt"
    assert "media" not in p["input"]  # 空 media 不下发


def test_payload_includes_media_when_present():
    media = wan.build_media("ff2v", ["u1"])
    assert wan.build_payload("ff2v", "p", media)["input"]["media"] == media


def test_payload_requires_prompt_or_media():
    with pytest.raises(ValueError):
        wan.build_payload("t2v", "")


def test_payload_forces_prompt_extend_true_for_file_or_link():
    """含 file/link 时 prompt_extend 必须 true，传 false 会让任务终态 FAILED。"""
    for kw in ({"file_url": "f"}, {"link_url": "l"}):
        media = wan.build_media("refimg2v", ["i"], **kw)
        p = wan.build_payload("refimg2v", "p", media, prompt_extend=False)
        assert p["parameters"]["prompt_extend"] is True


def test_payload_respects_prompt_extend_when_no_file_or_link():
    media = wan.build_media("refimg2v", ["i"])
    assert wan.build_payload("refimg2v", "p", media,
                             prompt_extend=False)["parameters"]["prompt_extend"] is False
    # 未显式给出时不下发，走上游默认 true
    assert "prompt_extend" not in wan.build_payload("refimg2v", "p", media)["parameters"]


def test_payload_audio_field_name_is_audio():
    """下发字段名是 audio（不是别的模型的 generate_audio）。"""
    p = wan.build_payload("t2v", "p", audio=False)
    assert p["parameters"]["audio"] is False
    assert "generate_audio" not in p["parameters"]


def test_payload_truncates_prompt_at_20000():
    p = wan.build_payload("t2v", "x" * 20005)
    assert len(p["input"]["prompt"]) == wan.MAX_PROMPT_CHARS == 20000


def test_payload_extend_mode_forces_adaptive_ratio():
    media = wan.build_media("extend", video_urls=["v1"])
    assert wan.build_payload("extend", "延长这段视频", media,
                             ratio="16:9")["parameters"]["ratio"] == "adaptive"


# ─────────────────────────── 集成注册 ───────────────────────────

def test_registered_in_backend_das_whitelist():
    from dramachain_agent.pipelines.script2video_pipeline import _video_generator_requires_das
    module, name = _load(V_WAN3)["class_path"].rsplit(".", 1)
    assert _video_generator_requires_das(getattr(importlib.import_module(module), name))


def test_falls_into_dur30_tier():
    """max(supported_durations)=30 → 由 max_supported_eq 自动命中 dur30 桶（与 seedance_2_5 同桶）。"""
    pytest.importorskip("fastapi")
    from dramachain_agent.web import series_runner as s
    tiers = s._load_duration_tiers()
    assert s._resolve_duration_tier(V_WAN3, tiers) == ("dur30", 30)
    assert s._video_bucket_key(V_WAN3, tiers) == "tier:dur30"
    assert s._video_bucket_key("seedance_2_5.yaml", tiers) == "tier:dur30"


def test_registered_in_frontend_advanced_whitelists():
    """前端按 yaml 文件名 substring 识别；两份名单需与后端同步维护。"""
    src = (_ROOT / "dramachain_agent" / "web" / "js" / "form.js").read_text(encoding="utf-8")
    for const in ("_GRID_SUPPORTED_VIDEO_PATTERNS", "_GRID2V_SUPPORTED_VIDEO_PATTERNS"):
        line = next(ln for ln in src.splitlines() if ln.startswith(f"const {const}"))
        assert "'wan_3_0'" in line, const


def test_not_in_grid2v_2x2_only_list():
    """cap=10 足够容纳 3×3 的 9 张切片，不该被限制成只能 2×2。"""
    src = (_ROOT / "dramachain_agent" / "web" / "js" / "form.js").read_text(encoding="utf-8")
    line = next(ln for ln in src.splitlines()
                if ln.startswith("const _GRID2V_2X2_ONLY_VIDEO_PATTERNS"))
    assert "'wan_3_0'" not in line
    assert _load(V_WAN3)["max_reference_images"] >= 9


# ─────────────────────────── 错误提取 ───────────────────────────

def test_extract_error_handles_request_error_shape():
    """创建/查询请求失败：顶层 code / message（无 output）。"""
    code, msg = wan._extract_error({"code": "InvalidApiKey",
                                    "message": "Invalid API-key provided.",
                                    "request_id": "r-1"})
    assert code == "InvalidApiKey" and "API-key" in msg


def test_extract_error_handles_task_failed_shape():
    """任务失败：HTTP 200 + output.task_status=FAILED，错误在 output.code/message。"""
    code, msg = wan._extract_error({"output": {"task_status": "FAILED",
                                               "code": "InvalidParameter",
                                               "message": "The two modes are mutually exclusive."}})
    assert code == "InvalidParameter" and "mutually exclusive" in msg


def test_ok_result_reads_video_url_and_usage():
    body = {"output": {"video_url": "https://x/a.mp4", "orig_prompt": "p"},
            "usage": {"output_video_duration": 5, "fps": 30, "SR": 480, "ratio": "16:9"}}
    r = wan._ok_result(body, "t1", 1.0)
    assert r["video_url"] == "https://x/a.mp4"
    assert r["duration"] == 5 and r["fps"] == 30 and r["resolution"] == 480
    assert r["ratio"] == "16:9"


# ─────────────────────────── 协议层：提交与轮询（同步） ───────────────────────────

class _FakeResp:
    def __init__(self, payload, status_code=200):
        self.status_code = status_code
        self._payload = payload
        self.text = json.dumps(payload)

    def json(self):
        return self._payload


def _patch_http(monkeypatch, *, submit_payload, query_payloads, submit_status=200, capture=None):
    q_iter = iter(query_payloads)

    def fake_post(url, headers=None, json=None, timeout=None):  # noqa: A002
        if capture is not None:
            capture.setdefault("posts", []).append((url, dict(headers or {}), json))
        return _FakeResp(submit_payload, status_code=submit_status)

    def fake_get(url, headers=None, timeout=None):
        if capture is not None:
            capture.setdefault("gets", []).append((url, dict(headers or {})))
        item = next(q_iter, {"output": {"task_status": "RUNNING"}})
        if isinstance(item, int):
            return _FakeResp({"code": "Throttling", "message": f"http {item}"}, status_code=item)
        return _FakeResp(item)

    monkeypatch.setattr(wan.requests, "post", fake_post)
    monkeypatch.setattr(wan.requests, "get", fake_get)
    monkeypatch.setattr(wan, "_poll_sleep", lambda _interval: 0)


def _poll(base_url="dashscope.aliyuncs.com", **kw):
    defaults = dict(poll_interval=0.001, total_timeout=10)
    defaults.update(kw)
    return wan.submit_and_poll_sync(base_url, "test-key", wan.build_payload("t2v", "p"), **defaults)


def test_submit_sends_async_header_and_bearer_key(monkeypatch):
    cap: dict = {}
    _patch_http(monkeypatch,
                submit_payload={"output": {"task_id": "t-1", "task_status": "PENDING"}},
                query_payloads=[{"output": {"task_status": "RUNNING"}},
                                {"output": {"task_status": "SUCCEEDED",
                                            "video_url": "https://x/v.mp4"},
                                 "usage": {"output_video_duration": 5}}],
                capture=cap)
    res = _poll()
    assert res["ok"] is True and res["video_url"] == "https://x/v.mp4" and res["task_id"] == "t-1"
    url, headers, body = cap["posts"][0]
    assert url == SUBMIT_URL
    assert headers["Authorization"] == "Bearer test-key"
    assert headers["X-DashScope-Async"] == "enable"
    assert headers["Content-Type"] == "application/json"
    assert body["model"] == MODEL
    get_url, get_headers = cap["gets"][0]
    assert get_url == f"{BASE_URL}/api/v1/tasks/t-1"
    assert get_headers == {"Authorization": "Bearer test-key"}


def test_poll_detects_task_failed_despite_http_200(monkeypatch):
    _patch_http(monkeypatch,
                submit_payload={"output": {"task_id": "t-2", "task_status": "PENDING"}},
                query_payloads=[{"output": {"task_status": "FAILED", "code": "InvalidParameter",
                                            "message": "The two modes are mutually exclusive."}}])
    res = _poll()
    assert res["ok"] is False and res["task_status"] == "FAILED"
    assert res["code"] == "InvalidParameter"


def test_poll_treats_unknown_as_terminal(monkeypatch):
    """task_id 过期或不存在时查询返回 UNKNOWN，不能无限轮询。"""
    _patch_http(monkeypatch,
                submit_payload={"output": {"task_id": "t-3", "task_status": "PENDING"}},
                query_payloads=[{"output": {"task_status": "UNKNOWN"}}])
    res = _poll()
    assert res["ok"] is False and res["task_status"] == "UNKNOWN"


def test_create_time_error_returns_http_status_and_code(monkeypatch):
    _patch_http(monkeypatch, submit_status=401,
                submit_payload={"code": "InvalidApiKey", "message": "Invalid API-key provided."},
                query_payloads=[])
    res = _poll()
    assert res["ok"] is False and res["http_status"] == 401
    assert res["code"] == "InvalidApiKey" and res["task_id"] is None


def test_poll_query_429_and_5xx_keep_polling(monkeypatch):
    _patch_http(monkeypatch,
                submit_payload={"output": {"task_id": "t-4", "task_status": "PENDING"}},
                query_payloads=[429, 500,
                                {"output": {"task_status": "SUCCEEDED", "video_url": "u"}}])
    res = _poll()
    assert res["ok"] is True and res["video_url"] == "u"


def test_cancel_task_posts_to_cancel_path_with_bearer_key(monkeypatch):
    cap: dict = {}

    def fake_post(url, headers=None, timeout=None):
        cap["url"], cap["headers"] = url, dict(headers or {})
        return _FakeResp({"request_id": "r-2"})

    monkeypatch.setattr(wan.requests, "post", fake_post)
    res = wan.cancel_task_sync("https://dashscope.aliyuncs.com/", "test-key", "t-5")
    assert res["http_status"] == 200
    assert cap["url"] == f"{BASE_URL}/api/v1/tasks/t-5/cancel"
    assert cap["headers"] == {"Authorization": "Bearer test-key"}


# ─────────────────────────── generator：构造 ───────────────────────────

def test_adapter_defaults_to_official_endpoint_and_env_key(monkeypatch):
    monkeypatch.setenv("DASHSCOPE_API_KEY", "test-key")
    gen = VideoGeneratorWanDashScopeAPI()
    assert gen.base_url == BASE_URL
    assert gen.api_key == "test-key"
    assert gen._get_model_by_mode("t2v")[0] == MODEL


def test_adapter_builds_from_yaml_init_args(monkeypatch):
    monkeypatch.setenv("DASHSCOPE_API_KEY", "test-key")
    gen = VideoGeneratorWanDashScopeAPI(**_load(V_WAN3)["init_args"])
    for mode in ("t2v", "ff2v", "flf2v", "refimg2v", "extend"):
        assert gen._get_model_by_mode(mode)[0] == MODEL, mode


def test_adapter_reads_key_from_configured_env_var(monkeypatch):
    monkeypatch.setenv("MY_DASHSCOPE_KEY", "intl-key")
    gen = VideoGeneratorWanDashScopeAPI(api_key_env="MY_DASHSCOPE_KEY",
                                        base_url="https://dashscope-intl.aliyuncs.com/")
    assert gen.api_key == "intl-key"
    assert gen.base_url == "https://dashscope-intl.aliyuncs.com"


def test_adapter_warns_but_constructs_without_key(monkeypatch, caplog):
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    with caplog.at_level(logging.WARNING):
        gen = VideoGeneratorWanDashScopeAPI()
    assert gen.api_key == ""
    assert "DASHSCOPE_API_KEY" in caplog.text


def test_adapter_ignores_unknown_init_kwargs():
    gen = VideoGeneratorWanDashScopeAPI(rate_limiter=None, some_future_option=True)
    assert gen.rate_limiter is None


# ─────────────────────────── generator：端到端（替身 aiohttp 会话） ───────────────────────────

class _FakeAioResp:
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
    """记录请求的 aiohttp.ClientSession 替身：POST 返回 submit_payload，GET 依次返回 query_payloads。"""

    def __init__(self, submit_payload, query_payloads):
        self._submit = submit_payload
        self._queries = iter(query_payloads)
        self.requests = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    def post(self, url, headers=None, json=None, timeout=None):  # noqa: A002
        self.requests.append(("POST", url, dict(headers or {}), json))
        return _FakeAioResp(self._submit)

    def get(self, url, headers=None, timeout=None):
        self.requests.append(("GET", url, dict(headers or {}), None))
        return _FakeAioResp(next(self._queries))


def _install_session(monkeypatch, session):
    monkeypatch.setattr(aiohttp, "ClientSession", lambda *a, **k: session)
    monkeypatch.setattr(wan, "_poll_sleep", lambda _interval: 0)


def test_generator_sends_bearer_key_and_async_header(monkeypatch):
    monkeypatch.setenv("DASHSCOPE_API_KEY", "test-key")
    session = _FakeSession({"output": {"task_id": "t-6", "task_status": "PENDING"}},
                           [{"output": {"task_status": "RUNNING"}},
                            {"output": {"task_status": "SUCCEEDED", "video_url": "https://x/v.mp4"}}])
    _install_session(monkeypatch, session)

    out = asyncio.run(VideoGeneratorWanDashScopeAPI().generate_single_video(
        "湖面小船", mode="t2v", duration=5, resolution="720P", camerafixed=True))

    assert out.fmt == "url" and out.data == "https://x/v.mp4"
    method, url, headers, body = session.requests[0]
    assert (method, url) == ("POST", SUBMIT_URL)
    assert headers["Authorization"] == "Bearer test-key"
    assert headers["X-DashScope-Async"] == "enable"
    assert body["model"] == MODEL
    assert body["parameters"]["duration"] == 5 and body["parameters"]["resolution"] == "720P"
    method, url, headers, _ = session.requests[1]
    assert (method, url) == ("GET", f"{BASE_URL}/api/v1/tasks/t-6")
    assert headers["Authorization"] == "Bearer test-key"


def test_generator_resolves_reference_images_for_video_upload_dir(monkeypatch):
    monkeypatch.setenv("DASHSCOPE_API_KEY", "test-key")
    calls = []

    def fake_resolve(image_ref, upload_dir="video_ref_image", *, strict=False):
        calls.append((image_ref, upload_dir, strict))
        return f"data:image/png;base64,{len(calls)}"

    monkeypatch.setattr("dramachain_agent.utils.image.resolve_image_ref_to_url", fake_resolve)
    session = _FakeSession({"output": {"task_id": "t-7", "task_status": "PENDING"}},
                           [{"output": {"task_status": "SUCCEEDED", "video_url": "https://x/v.mp4"}}])
    _install_session(monkeypatch, session)

    asyncio.run(VideoGeneratorWanDashScopeAPI().generate_single_video(
        "过渡", ["/tmp/first.png", "/tmp/last.png"], mode="flf2v"))

    assert calls == [("/tmp/first.png", "video_ref_image", False),
                     ("/tmp/last.png", "video_ref_image", False)]
    assert session.requests[0][3]["input"]["media"] == [
        {"type": "first_frame", "url": "data:image/png;base64,1"},
        {"type": "last_frame", "url": "data:image/png;base64,2"},
    ]


# ─────────────────────────── 失败分类 ───────────────────────────

def _gen() -> VideoGeneratorWanDashScopeAPI:
    return VideoGeneratorWanDashScopeAPI()


def test_media_download_failure_is_non_retryable():
    """InvalidParameter.DataInspection 是素材不可达/下载超时，改提示词无效。

    这条必须排在内容安全分支之前，否则会被 "datainspection" 前缀误判成可重试审核错误。
    """
    with pytest.raises(NonRetryableRequestError):
        _gen()._raise_for_failure({"ok": False, "code": "InvalidParameter.DataInspection",
                                   "error": "Download the media resource timed out"})


def test_content_moderation_is_retryable():
    with pytest.raises(ContentModerationError):
        _gen()._raise_for_failure({"ok": False, "code": "DataInspectionFailed",
                                   "error": "Input or output data may contain inappropriate content."})


@pytest.mark.parametrize("code", ["InvalidParameter", "MissingParameter"])
def test_param_errors_are_non_retryable(code):
    with pytest.raises(NonRetryableRequestError):
        _gen()._raise_for_failure({"ok": False, "code": code, "error": "bad request"})


@pytest.mark.parametrize("status,code", [(401, "InvalidApiKey"), (403, "AccessDenied")])
def test_auth_failures_are_not_retryable(status, code):
    """密钥缺失/错误或未开通模型权限：重试不会恢复，直接失败并提示密钥环境变量。"""
    with pytest.raises(NonRetryableRequestError, match="DASHSCOPE_API_KEY"):
        _gen()._raise_for_failure({"ok": False, "code": code, "http_status": status,
                                   "error": f"创建任务 HTTP {status}: Access denied."})


@pytest.mark.parametrize("code,err", [
    ("Throttling", "Requests rate limit exceeded"), ("InternalError", "internal error"),
    ("InternalError.Timeout", "task timeout"), ("", "轮询超时"),
])
def test_throttling_and_internal_errors_are_retryable(code, err):
    with pytest.raises(ResourceExhaustedError):
        _gen()._raise_for_failure({"ok": False, "code": code, "error": err})


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
