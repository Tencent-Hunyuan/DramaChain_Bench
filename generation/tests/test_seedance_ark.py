"""Seedance 视频组件测试（火山方舟 Ark 官方 API；纯逻辑/配置校验，不发任何真实请求）。

协议层逻辑（auth / content / payload / 轮询）在 ``dramachain_agent.tools.seedance_ark_client``，generator 为
``VideoGeneratorSeedanceArkAPI``。重点锁定几条容易回归的 Seedance 2.5 协议约束：
- **绝不下发 camera_fixed**（本模型不支持，传了创建期就 400）
- 首帧 / 首尾帧任务 ratio 强制 ``adaptive``（传具体比例创建期 400）
- duration 只能 4~30 或 -1；resolution 只下发 480p / 720p
- 创建 HTTP 200 ≠ 生成成功，必须轮询到终态 status

跑法：
    python -m pytest tests/test_seedance_ark.py -v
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

from dramachain_agent.tools import seedance_ark_client as ark
from dramachain_agent.tools.video_generator_seedance_ark_api import VideoGeneratorSeedanceArkAPI
from dramachain_agent.utils.exceptions import ContentModerationError, NonRetryableRequestError, ResourceExhaustedError

_ROOT = pathlib.Path(__file__).resolve().parent.parent
_VIDEO_DIR = _ROOT / "configs" / "components" / "video"

V_2_5 = "seedance_2_5.yaml"

MODEL = "doubao-seedance-2-5-260628"
BASE_URL = "https://ark.cn-beijing.volces.com"
SUBMIT_URL = f"{BASE_URL}/api/v3/contents/generations/tasks"

_CREDENTIAL_KEYS = ("api_key", "apikey", "user", "password", "secret")


def _load(fname: str) -> dict:
    with open(_VIDEO_DIR / fname, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


# ─────────────────────────── YAML 落地与结构 ───────────────────────────

def test_yaml_exists_and_discoverable():
    """YAML 必须存在于 video 组件目录（web 通过 os.listdir 自动发现）。"""
    assert (_VIDEO_DIR / V_2_5).is_file()
    assert V_2_5 in sorted(f for f in os.listdir(_VIDEO_DIR) if f.endswith(".yaml"))


def test_uses_seedance_ark_adapter():
    assert _load(V_2_5)["class_path"] == "dramachain_agent.tools.VideoGeneratorSeedanceArkAPI"


def test_yaml_targets_official_endpoint_with_env_key():
    """模型 / 端点 / 密钥环境变量名写在 YAML；密钥值一律不出现。"""
    init = _load(V_2_5)["init_args"]
    assert init["model"] == MODEL
    assert init["base_url"] == BASE_URL
    assert init["api_key_env"] == "ARK_API_KEY"
    for key in _CREDENTIAL_KEYS:
        assert key not in init, key


def test_reference_cap_is_30():
    """参考图上限 30（content[] 图片上限）。"""
    assert _load(V_2_5)["max_reference_images"] == ark.MAX_REFERENCE_IMAGES == 30


def test_default_duration_and_supported_range():
    """默认时长 10s；supported_durations 仍覆盖 4–30。"""
    cfg = _load(V_2_5)
    assert cfg["inference_params"]["duration"] == 10
    assert min(cfg["supported_durations"]) == ark.MIN_DURATION == 4
    assert max(cfg["supported_durations"]) == ark.MAX_DURATION == 30


def test_yaml_never_configures_camera_fixed():
    """本模型不支持 camera_fixed / camerafixed，YAML 不得配置。"""
    inf = _load(V_2_5)["inference_params"]
    assert "camerafixed" not in inf and "camera_fixed" not in inf


def test_resolution_is_supported_value():
    assert _load(V_2_5)["inference_params"]["resolution"] in ark.VALID_RESOLUTIONS


# ─────────────────────────── 「高级视频模型」白名单同步 ───────────────────────────

def test_registered_in_backend_das_whitelist():
    """后端按 class_path 识别高级模型 → 自动开启 duration-aware storyboard。"""
    from dramachain_agent.pipelines.script2video_pipeline import _video_generator_requires_das
    module, name = _load(V_2_5)["class_path"].rsplit(".", 1)
    assert _video_generator_requires_das(getattr(importlib.import_module(module), name))


def test_registered_in_frontend_advanced_whitelists():
    """前端按 yaml 文件名 substring 识别；两份名单需与后端同步维护。"""
    src = (_ROOT / "dramachain_agent" / "web" / "js" / "form.js").read_text(encoding="utf-8")
    for const in ("_GRID_SUPPORTED_VIDEO_PATTERNS", "_GRID2V_SUPPORTED_VIDEO_PATTERNS"):
        line = next(ln for ln in src.splitlines() if ln.startswith(f"const {const}"))
        assert "'seedance_2_5'" in line, const


def test_dur30_tier_declared_and_resolves():
    """默认时长桶为 30s：dur30 桶存在，且 seedance_2_5 命中该桶。"""
    pytest.importorskip("fastapi")
    from dramachain_agent.web import series_runner as s
    tiers = s._load_duration_tiers()
    assert "dur30" in [t.get("name") for t in tiers]
    assert s._resolve_duration_tier(V_2_5, tiers) == ("dur30", 30)
    assert s._video_bucket_key(V_2_5, tiers) == "tier:dur30"


# ─────────────────────────── 协议层：auth / base_url ───────────────────────────

def test_build_auth_header_is_plain_bearer_key():
    assert ark.build_auth_header("test-key") == "Bearer test-key"


@pytest.mark.parametrize("given,expected", [
    ("ark.cn-beijing.volces.com", BASE_URL),
    ("https://ark.cn-beijing.volces.com/", BASE_URL),
    ("http://localhost:8080//", "http://localhost:8080"),
])
def test_normalize_base_url_adds_https_and_strips_slash(given, expected):
    assert ark._normalize_base_url(given) == expected


# ─────────────────────────── 协议层：content[] 按 role 判型 ───────────────────────────

def test_content_t2v_is_text_only():
    c = ark.build_content("t2v", "湖面小船", [])
    assert c == [{"type": "text", "text": "湖面小船"}]


def test_content_ff2v_uses_first_frame_role():
    c = ark.build_content("ff2v", "推进", ["http://x/a.png"])
    assert c[0]["type"] == "text"
    assert c[1] == {"type": "image_url", "image_url": {"url": "http://x/a.png"},
                    "role": "first_frame"}


def test_content_flf2v_uses_first_and_last_frame_roles():
    c = ark.build_content("flf2v", "过渡", ["http://x/a.png", "http://x/b.png"])
    assert [i.get("role") for i in c[1:]] == ["first_frame", "last_frame"]


def test_content_refimg2v_marks_every_image_as_reference():
    urls = [f"http://x/{i}.png" for i in range(5)]
    c = ark.build_content("refimg2v", "参考", urls)
    assert [i.get("role") for i in c[1:]] == ["reference_image"] * 5


def test_content_refimg2v_truncates_at_30():
    """超过 30 张上限时截断，避免创建期 400。"""
    c = ark.build_content("refimg2v", "参考", [f"http://x/{i}.png" for i in range(40)])
    assert len(c) == 1 + 30


@pytest.mark.parametrize("mode,imgs", [("ff2v", []), ("flf2v", ["a"]), ("refimg2v", [])])
def test_content_rejects_insufficient_images(mode, imgs):
    with pytest.raises(ValueError):
        ark.build_content(mode, "p", imgs)


# ─────────────────────────── 协议层：payload 参数约束 ───────────────────────────

def test_payload_never_emits_camera_fixed():
    """最关键的回归护栏：camera_fixed 传了会创建期 400，payload 绝不能出现该字段。"""
    p = ark.build_payload(MODEL, "t2v", ark.build_content("t2v", "p", []),
                          resolution="480p", ratio="16:9", duration=4)
    assert "camera_fixed" not in p and "camerafixed" not in p


def test_payload_forces_adaptive_ratio_for_frame_modes():
    """首帧 / 首尾帧任务 ratio 只接受 adaptive，传具体比例会创建期 400。"""
    for mode, imgs in (("ff2v", ["u"]), ("flf2v", ["u", "v"])):
        p = ark.build_payload(MODEL, mode, ark.build_content(mode, "p", imgs), ratio="16:9")
        assert p["ratio"] == "adaptive", mode


def test_payload_keeps_explicit_ratio_for_t2v_and_refimg2v():
    for mode, imgs in (("t2v", []), ("refimg2v", ["u"])):
        p = ark.build_payload(MODEL, mode, ark.build_content(mode, "p", imgs), ratio="9:16")
        assert p["ratio"] == "9:16", mode


def test_payload_falls_back_to_adaptive_for_unknown_ratio():
    p = ark.build_payload(MODEL, "t2v", ark.build_content("t2v", "p", []), ratio="7:3")
    assert p["ratio"] == "adaptive"


@pytest.mark.parametrize("given,expected", [
    (30, 30), (4, 4), (17, 17),
    (1, 4), (3, 4),            # 低于下限 → 收敛到 4
    (60, 30), (31, 30),        # 高于上限 → 收敛到 30
    (-1, -1),                  # 自动时长直通
    ("12", 12), (None, 30), ("bad", 30),
])
def test_payload_duration_clamped_to_official_range(given, expected):
    p = ark.build_payload(MODEL, "t2v", ark.build_content("t2v", "p", []), duration=given)
    assert p["duration"] == expected


@pytest.mark.parametrize("given,expected", [
    ("480p", "480p"), ("720p", "720p"), ("720P", "720p"),
    ("1080p", "720p"), (None, "720p"),  # 未下发的档位 → 回落 720p
])
def test_payload_resolution_restricted_to_480p_720p(given, expected):
    p = ark.build_payload(MODEL, "t2v", ark.build_content("t2v", "p", []), resolution=given)
    assert p["resolution"] == expected


@pytest.mark.parametrize("given,expected", [("mp4", "mp4"), ("mov", "mov"), ("webm", "mp4")])
def test_payload_output_format_restricted(given, expected):
    p = ark.build_payload(MODEL, "t2v", ark.build_content("t2v", "p", []), output_format=given)
    assert p["output_format"] == expected


def test_payload_optional_fields_only_when_given():
    bare = ark.build_payload(MODEL, "t2v", ark.build_content("t2v", "p", []))
    assert "generate_audio" not in bare and "watermark" not in bare
    assert "return_last_frame" not in bare and "seed" not in bare
    full = ark.build_payload(MODEL, "t2v", ark.build_content("t2v", "p", []),
                             generate_audio=True, watermark=False,
                             return_last_frame=True, seed=42)
    assert full["generate_audio"] is True and full["watermark"] is False
    assert full["return_last_frame"] is True and full["seed"] == 42


# ─────────────────────────── 协议层：轮询语义（同步） ───────────────────────────

class _FakeResp:
    def __init__(self, payload, status_code=200):
        self.status_code = status_code
        self._payload = payload
        self.text = json.dumps(payload)

    def json(self):
        return self._payload


def _as_resp(item):
    """query_payloads 元素：dict → HTTP 200；int → 该状态码（限流/错误）。"""
    if isinstance(item, int):
        return _FakeResp({"error": {"message": f"http {item}"}}, status_code=item)
    return _FakeResp(item)


def _patch_http(monkeypatch, *, submit_payload, query_payloads,
                submit_status=200, capture=None):
    q_iter = iter(query_payloads)

    def fake_post(url, headers=None, json=None, timeout=None):  # noqa: A002
        if capture is not None:
            capture["post_url"] = url
            capture["post_headers"] = dict(headers or {})
            capture["post_body"] = json
        return _FakeResp(submit_payload, status_code=submit_status)

    def fake_get(url, headers=None, timeout=None):
        if capture is not None:
            capture["get_url"] = url
            capture["get_headers"] = dict(headers or {})
        try:
            return _as_resp(next(q_iter))
        except StopIteration:
            return _FakeResp({"status": "running"})

    monkeypatch.setattr(ark.requests, "post", fake_post)
    monkeypatch.setattr(ark.requests, "get", fake_get)
    monkeypatch.setattr(ark, "_poll_sleep", lambda _interval: 0)


def _poll(base_url="https://h", **kw):
    defaults = dict(poll_interval=0.001, total_timeout=10)
    defaults.update(kw)
    return ark.submit_and_poll_sync(base_url, "test-key", {"model": MODEL}, **defaults)


def test_poll_succeeds_after_queued_and_running(monkeypatch):
    """创建 200 只是受理；queued / running 不是失败，须继续轮询到 succeeded。"""
    _patch_http(
        monkeypatch,
        submit_payload={"id": "cgt-1"},
        query_payloads=[
            {"status": "queued"}, {"status": "running"}, {"status": "running"},
            {"status": "succeeded", "content": {"video_url": "http://x/v.mp4",
                                                "last_frame_url": "http://x/l.jpg"},
             "usage": {"completion_tokens": 1000}, "ratio": "16:9", "duration": 4},
        ],
    )
    res = _poll()
    assert res["ok"] is True
    assert res["video_url"] == "http://x/v.mp4"
    assert res["last_frame_url"] == "http://x/l.jpg"
    assert res["task_id"] == "cgt-1"
    assert res["usage"]["completion_tokens"] == 1000


def test_poll_detects_async_failed_despite_http_200(monkeypatch):
    """创建后异步失败：HTTP 仍 200，只有 status=failed 能识别；错误体只有 code/message。"""
    _patch_http(
        monkeypatch,
        submit_payload={"id": "cgt-2"},
        query_payloads=[{"status": "running"},
                        {"status": "failed",
                         "error": {"code": "InvalidParameter.TaskTypeConstraint",
                                   "message": "`ratio` must be `adaptive`."}}],
    )
    res = _poll()
    assert res["ok"] is False
    assert res["task_status"] == "failed"
    assert res["code"] == "InvalidParameter.TaskTypeConstraint"
    assert "adaptive" in res["error"]


@pytest.mark.parametrize("status", ["cancelled", "expired"])
def test_poll_treats_cancelled_and_expired_as_terminal(monkeypatch, status):
    _patch_http(monkeypatch, submit_payload={"id": "cgt-3"},
                query_payloads=[{"status": status}])
    res = _poll()
    assert res["ok"] is False and res["task_status"] == status


def test_create_time_400_returns_error_without_task_id(monkeypatch):
    """创建期同步 400：不产生任务 ID，不进入轮询。"""
    _patch_http(
        monkeypatch, submit_status=400,
        submit_payload={"error": {"code": "InvalidParameter", "message": "must be empty",
                                  "param": "", "type": "BadRequest"}},
        query_payloads=[],
    )
    res = _poll()
    assert res["ok"] is False
    assert res["http_status"] == 400
    assert res["code"] == "InvalidParameter"
    assert res["task_id"] is None


def test_poll_query_429_and_5xx_keep_polling(monkeypatch):
    """查询命中限流/服务端错误不判失败，也不重建任务，退避后继续轮询同一 task_id。"""
    _patch_http(monkeypatch, submit_payload={"id": "cgt-4"},
                query_payloads=[429, 500, 503,
                                {"status": "succeeded", "content": {"video_url": "u"}}])
    res = _poll()
    assert res["ok"] is True and res["video_url"] == "u"


def test_poll_query_fatal_4xx_aborts(monkeypatch):
    """非限流类客户端错误（如 404 未知任务）立即判失败，不无限轮询。"""
    _patch_http(monkeypatch, submit_payload={"id": "cgt-5"}, query_payloads=[404])
    res = _poll()
    assert res["ok"] is False and res["http_status"] == 404


def test_poll_times_out_without_terminal_status(monkeypatch):
    _patch_http(monkeypatch, submit_payload={"id": "cgt-6"},
                query_payloads=[{"status": "running"}] * 100000)
    res = _poll(total_timeout=0.3)
    assert res["ok"] is False and res["task_status"] == "TIMEOUT"


def test_endpoints_and_bearer_auth_on_create_and_query(monkeypatch):
    """创建与查询都打 Ark v3 tasks 路径，且都带 ``Authorization: Bearer <key>``。"""
    cap: dict = {}
    _patch_http(monkeypatch, submit_payload={"id": "cgt-7"},
                query_payloads=[{"status": "succeeded", "content": {"video_url": "u"}}],
                capture=cap)
    _poll(base_url="ark.cn-beijing.volces.com/")
    assert cap["post_url"] == SUBMIT_URL
    assert cap["get_url"] == f"{SUBMIT_URL}/cgt-7"
    assert cap["post_headers"]["Authorization"] == "Bearer test-key"
    assert cap["post_headers"]["Content-Type"] == "application/json"
    assert cap["get_headers"]["Authorization"] == "Bearer test-key"
    assert cap["post_body"] == {"model": MODEL}


# ─────────────────────────── generator：构造与模式路由 ───────────────────────────

def _make_adapter() -> VideoGeneratorSeedanceArkAPI:
    """用 YAML 的 init_args 构造 adapter（仅本地对象，无网络）。"""
    return VideoGeneratorSeedanceArkAPI(**_load(V_2_5)["init_args"])


def test_adapter_defaults_to_official_endpoint_and_env_key(monkeypatch):
    monkeypatch.setenv("ARK_API_KEY", "test-key")
    gen = VideoGeneratorSeedanceArkAPI()
    assert gen.base_url == BASE_URL
    assert gen.api_key == "test-key"
    assert VideoGeneratorSeedanceArkAPI.DEFAULT_MODEL == MODEL


def test_adapter_reads_key_from_configured_env_var(monkeypatch):
    monkeypatch.setenv("MY_ARK_KEY", "other-key")
    gen = VideoGeneratorSeedanceArkAPI(api_key_env="MY_ARK_KEY", base_url="ark.example.com/")
    assert gen.api_key == "other-key"
    assert gen.base_url == "https://ark.example.com"


def test_adapter_warns_but_constructs_without_key(monkeypatch, caplog):
    """缺密钥只告警、不抛错：web 需要能在未配置密钥时列出组件。"""
    monkeypatch.delenv("ARK_API_KEY", raising=False)
    with caplog.at_level(logging.WARNING):
        gen = VideoGeneratorSeedanceArkAPI()
    assert gen.api_key == ""
    assert "ARK_API_KEY" in caplog.text


def test_adapter_routes_all_modes_to_configured_model():
    gen = _make_adapter()
    for mode in ("t2v", "ff2v", "flf2v", "refimg2v"):
        assert gen._get_model_by_mode(mode)[0] == MODEL, mode


def test_adapter_per_mode_model_overrides_default():
    gen = VideoGeneratorSeedanceArkAPI(model="m-default", refimg2v_model="m-ref")
    assert gen._get_model_by_mode("t2v")[0] == "m-default"
    assert gen._get_model_by_mode("refimg2v")[0] == "m-ref"


def test_adapter_rejects_unknown_mode():
    with pytest.raises(NonRetryableRequestError):
        _make_adapter()._get_model_by_mode("video_edit")


def test_adapter_ignores_unknown_init_kwargs():
    """pipeline 会把整份 init_args 展开传入，未知键必须被忽略而不是报错。"""
    gen = VideoGeneratorSeedanceArkAPI(rate_limiter=None, retry_delay=1.0, some_future_option=True)
    assert gen.retry_delay == 1.0


def test_adapter_reference_cap_matches_protocol_and_yaml():
    assert VideoGeneratorSeedanceArkAPI.MAX_REFERENCE_IMAGES == 30
    assert _load(V_2_5)["max_reference_images"] == 30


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
    monkeypatch.setattr(ark, "_poll_sleep", lambda _interval: 0)


def test_generator_sends_bearer_key_to_official_endpoint(monkeypatch):
    monkeypatch.setenv("ARK_API_KEY", "test-key")
    session = _FakeSession({"id": "cgt-8"},
                           [{"status": "running"},
                            {"status": "succeeded", "content": {"video_url": "https://x/v.mp4"}}])
    _install_session(monkeypatch, session)

    out = asyncio.run(VideoGeneratorSeedanceArkAPI().generate_single_video(
        "湖面小船", mode="t2v", duration=5, camerafixed=True))

    assert out.fmt == "url" and out.data == "https://x/v.mp4" and out.ext == "mp4"
    method, url, headers, body = session.requests[0]
    assert (method, url) == ("POST", SUBMIT_URL)
    assert headers["Authorization"] == "Bearer test-key"
    assert body["model"] == MODEL and body["duration"] == 5
    assert "camera_fixed" not in body and "camerafixed" not in body
    method, url, headers, _ = session.requests[1]
    assert (method, url) == ("GET", f"{SUBMIT_URL}/cgt-8")
    assert headers["Authorization"] == "Bearer test-key"


def test_generator_resolves_reference_images_for_video_upload_dir(monkeypatch):
    monkeypatch.setenv("ARK_API_KEY", "test-key")
    calls = []

    def fake_resolve(image_ref, upload_dir="video_ref_image", *, strict=False):
        calls.append((image_ref, upload_dir, strict))
        return "data:image/png;base64,AAAA"

    monkeypatch.setattr("dramachain_agent.utils.image.resolve_image_ref_to_url", fake_resolve)
    session = _FakeSession({"id": "cgt-9"},
                           [{"status": "succeeded", "content": {"video_url": "https://x/v.mp4"}}])
    _install_session(monkeypatch, session)

    asyncio.run(VideoGeneratorSeedanceArkAPI().generate_single_video(
        "推进", ["/tmp/first.png"], mode="ff2v", ratio="16:9"))

    assert calls == [("/tmp/first.png", "video_ref_image", False)]
    body = session.requests[0][3]
    assert body["content"][1] == {"type": "image_url",
                                  "image_url": {"url": "data:image/png;base64,AAAA"},
                                  "role": "first_frame"}
    assert body["ratio"] == "adaptive"


# ── 失败分类：内容安全两个时机必须映射到不同异常 ──────────────────

def _raise(result: dict):
    """跑 adapter 的失败分类；返回抛出的异常实例。"""
    gen = VideoGeneratorSeedanceArkAPI()
    try:
        gen._raise_for_failure(result)
    except Exception as exc:  # noqa: BLE001 - 正是要捕获并断言异常类型
        return exc
    raise AssertionError("_raise_for_failure 未抛异常")


@pytest.mark.parametrize("message", [
    "创建任务 HTTP 400: The request failed because the input image 'content[1]' may contain real person.",
    "创建任务 HTTP 400: The request failed because the input image 'content[2]' may contain sensitive information.",
])
def test_input_side_moderation_is_not_retryable(message):
    """输入素材侧命中：参考图不会因改 prompt 而改变，必须不可重试，且提示更换素材。"""
    exc = _raise({"ok": False, "code": "InputImageSensitiveContentDetected.PrivacyInformation",
                  "error": message, "task_id": None})
    assert isinstance(exc, NonRetryableRequestError), type(exc)
    assert "人脸" not in str(exc)
    assert "更换参考图" in str(exc)


def test_output_side_moderation_stays_retryable():
    """生成结果侧命中：改写提示词后重投是有意义的，须保持可重试。"""
    exc = _raise({"ok": False, "code": "OutputVideoSensitiveContentDetected.PolicyViolation",
                  "error": "The request failed because the output video may be related to copyright restrictions.",
                  "task_id": "cgt-x", "task_status": "failed"})
    assert isinstance(exc, ContentModerationError), type(exc)
    assert not isinstance(exc, NonRetryableRequestError), "输出侧不能被判为不可重试"


def test_task_type_constraint_is_not_retryable():
    exc = _raise({"ok": False, "code": "InvalidParameter.TaskTypeConstraint",
                  "error": "`ratio` must be `adaptive`.", "task_id": "cgt-y"})
    assert isinstance(exc, NonRetryableRequestError)


@pytest.mark.parametrize("status,code", [(401, "AuthenticationError"), (403, "AccessDenied")])
def test_auth_failures_are_not_retryable(status, code):
    """密钥缺失/错误或无模型权限：重试不会恢复，直接失败并提示密钥环境变量。"""
    exc = _raise({"ok": False, "code": code, "http_status": status, "task_id": None,
                  "error": f"创建任务 HTTP {status}: the API key in the request is missing or invalid"})
    assert isinstance(exc, NonRetryableRequestError), type(exc)
    assert "ARK_API_KEY" in str(exc)


def test_model_not_activated_is_not_retryable():
    """模型未开通 / 接入点不存在：重试不会恢复。"""
    for status, code in (
        (404, "ModelNotOpen"),
        (404, "InvalidEndpointOrModel.NotFound"),
        (400, "InvalidEndpoint.NotFound"),
    ):
        exc = _raise({"ok": False, "code": code, "http_status": status, "task_id": None,
                      "error": "Your account has not activated the model."})
        assert isinstance(exc, NonRetryableRequestError), (status, code, type(exc))
        assert "/api/v3" in str(exc)


@pytest.mark.parametrize("err,code", [
    ("上游限流 429 too many requests", ""),
    ("InternalError: upstream failed", "InternalError"),
    ("轮询超时（task_id=cgt-z, >1800s）", ""),
])
def test_transient_failures_stay_retryable(err, code):
    """限流 / 上游内部错误 / 轮询超时属瞬时失败，应走退避重试。"""
    exc = _raise({"ok": False, "code": code, "error": err, "task_id": "cgt-z"})
    assert isinstance(exc, ResourceExhaustedError), type(exc)


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
