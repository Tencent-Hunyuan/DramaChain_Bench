"""MiniMax-H3 视频组件测试（MiniMax 官方视频生成 V2 API；纯逻辑/配置校验，不发任何真实请求）。

MiniMax-H3 只在 V2 接口（``/v2/video_generation``）上提供。协议层逻辑（auth / content /
payload / 轮询）在 ``dramachain_agent.tools.minimax_client``，generator 为 ``VideoGeneratorMinimaxAPI``。
重点锁定几条官方协议约束：
- **文生视频不得传 ratio=adaptive**（无素材可参照，创建期即 400）
- 首尾帧角色与 reference_* 角色**互斥**（混用创建期 400）
- duration 只能 4~15 整数（无 -1 智能时长档）；resolution 只能 768P / 2K 且大写
- 水印字段名是 ``aigc_watermark`` 且只接受布尔值
- 创建 HTTP 200 ≠ 生成成功，业务失败在查询结果的 task.status=failed 里

跑法：
    python -m pytest tests/test_minimax.py -v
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

from dramachain_agent.tools import minimax_client as mm
from dramachain_agent.tools.video_generator_minimax_api import VideoGeneratorMinimaxAPI
from dramachain_agent.utils.exceptions import ContentModerationError, NonRetryableRequestError, ResourceExhaustedError

_ROOT = pathlib.Path(__file__).resolve().parent.parent
_VIDEO_DIR = _ROOT / "configs" / "components" / "video"

V_H3 = "minimax_h3.yaml"

MODEL = "MiniMax-H3"
BASE_URL = "https://api.minimaxi.com"
SUBMIT_URL = f"{BASE_URL}/v2/video_generation"

_CREDENTIAL_KEYS = ("api_key", "apikey", "user", "password", "secret")


def _load(fname: str) -> dict:
    with open(_VIDEO_DIR / fname, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


# ─────────────────────────── YAML 落地与结构 ───────────────────────────

def test_yaml_exists_and_discoverable():
    """YAML 必须存在于 video 组件目录（web 通过 os.listdir 自动发现）。"""
    assert (_VIDEO_DIR / V_H3).is_file()
    assert V_H3 in sorted(f for f in os.listdir(_VIDEO_DIR) if f.endswith(".yaml"))


def test_uses_dedicated_v2_adapter():
    assert _load(V_H3)["class_path"] == "dramachain_agent.tools.VideoGeneratorMinimaxAPI"


def test_yaml_targets_official_endpoint_with_env_key():
    """模型 / 端点 / 密钥环境变量名写在 YAML；密钥值一律不出现。"""
    init = _load(V_H3)["init_args"]
    assert init["model"] == MODEL
    assert init["base_url"] == BASE_URL
    assert init["api_key_env"] == "MINIMAX_API_KEY"
    for key in _CREDENTIAL_KEYS:
        assert key not in init, key


def test_duration_range_is_4_to_15():
    """时长 4~15 整数，且没有 -1 智能时长档。"""
    cfg = _load(V_H3)
    assert min(cfg["supported_durations"]) == mm.MIN_DURATION == 4
    assert max(cfg["supported_durations"]) == mm.MAX_DURATION == 15
    assert cfg["supported_durations"] == list(range(4, 16))
    assert -1 not in cfg["supported_durations"]
    assert 4 <= cfg["inference_params"]["duration"] <= 15


def test_resolution_and_ratio_are_supported_values():
    inf = _load(V_H3)["inference_params"]
    assert inf["resolution"] in mm.VALID_RESOLUTIONS
    assert inf["ratio"] in mm.VALID_RATIOS


def test_reference_cap_is_9():
    assert _load(V_H3)["max_reference_images"] == mm.MAX_REFERENCE_IMAGES == 9


def test_flf2v_supported():
    """H3 原生支持首尾帧，不能被强制 force_ff2v_only。"""
    assert _load(V_H3)["flf2v_supported"] is True


# ─────────────────────────── 集成注册 ───────────────────────────

def test_registered_in_backend_das_whitelist():
    """后端按 class_path 识别高级模型 → 自动开启 duration-aware storyboard。"""
    from dramachain_agent.pipelines.script2video_pipeline import _video_generator_requires_das
    module, name = _load(V_H3)["class_path"].rsplit(".", 1)
    assert _video_generator_requires_das(getattr(importlib.import_module(module), name))


def test_falls_into_dur15_tier():
    """max(supported_durations)=15 → 由 max_supported_eq 自动命中 dur15 桶。"""
    pytest.importorskip("fastapi")
    from dramachain_agent.web import series_runner as s
    tiers = s._load_duration_tiers()
    assert s._resolve_duration_tier(V_H3, tiers) == ("dur15", 15)
    assert s._video_bucket_key(V_H3, tiers) == "tier:dur15"


def test_registered_in_frontend_advanced_whitelists():
    """前端按 yaml 文件名 substring 识别；两份名单需与后端同步维护。"""
    src = (_ROOT / "dramachain_agent" / "web" / "js" / "form.js").read_text(encoding="utf-8")
    for const in ("_GRID_SUPPORTED_VIDEO_PATTERNS", "_GRID2V_SUPPORTED_VIDEO_PATTERNS"):
        line = next(ln for ln in src.splitlines() if ln.startswith(f"const {const}"))
        assert "'minimax_h3'" in line, const


def test_not_in_grid2v_2x2_only_list():
    """cap=9 足够容纳 3×3 的 9 张切片，不该被限制成只能 2×2。"""
    src = (_ROOT / "dramachain_agent" / "web" / "js" / "form.js").read_text(encoding="utf-8")
    line = next(ln for ln in src.splitlines()
                if ln.startswith("const _GRID2V_2X2_ONLY_VIDEO_PATTERNS"))
    assert "'minimax_h3'" not in line
    assert _load(V_H3)["max_reference_images"] >= 9


# ─────────────────────────── 协议层：auth / base_url / 路径 ───────────────────────────

def test_build_auth_header_is_plain_bearer_key():
    assert mm.build_auth_header("test-key") == "Bearer test-key"


@pytest.mark.parametrize("given,expected", [
    ("api.minimaxi.com", BASE_URL),
    ("https://api.minimax.io/", "https://api.minimax.io"),
    ("http://localhost:8080//", "http://localhost:8080"),
])
def test_normalize_base_url_adds_https_and_strips_slash(given, expected):
    assert mm._normalize_base_url(given) == expected


def test_paths_are_v2():
    assert mm.SUBMIT_PATH == "/v2/video_generation"
    assert mm.QUERY_PATH == "/v2/query/video_generation/{task_id}"
    assert mm.CANCEL_PATH == "/v2/video_generation/{task_id}"
    assert mm.CONTEXT_IR_PATH == "/v2/h3_context_ir"
    assert mm.REGENERATION_PATH == "/v2/video_regeneration"


# ─────────────────────────── 协议层：content[] 按 role 判型 ───────────────────────────

def test_content_t2v_is_text_only():
    c = mm.build_content("t2v", "prompt", [])
    assert c == [{"type": "text", "text": "prompt"}]


def test_content_ff2v_uses_first_frame_role():
    c = mm.build_content("ff2v", "p", ["u1"])
    assert [x.get("role") for x in c if x.get("role")] == ["first_frame"]
    assert c[1]["image_url"]["url"] == "u1"


def test_content_flf2v_uses_first_and_last_frame_roles():
    c = mm.build_content("flf2v", "p", ["u1", "u2"])
    assert [x.get("role") for x in c if x.get("role")] == ["first_frame", "last_frame"]


def test_content_refimg2v_marks_every_image_as_reference():
    c = mm.build_content("refimg2v", "p", ["u1", "u2", "u3"])
    assert [x.get("role") for x in c if x.get("role")] == ["reference_image"] * 3


def test_content_refimg2v_truncates_images_at_9():
    c = mm.build_content("refimg2v", "p", [f"u{i}" for i in range(20)])
    assert sum(1 for x in c if x.get("role") == "reference_image") == 9


def test_content_refimg2v_supports_multimodal_reference():
    """参考图 + 参考视频 + 参考音频可组合（多模态参考范式）。"""
    c = mm.build_content("refimg2v", "p", ["img"], ["vid1", "vid2"], ["aud"])
    roles = [x.get("role") for x in c if x.get("role")]
    assert roles == ["reference_image", "reference_video", "reference_video", "reference_audio"]
    assert c[2]["type"] == "video_url" and c[4]["type"] == "audio_url"


def test_content_truncates_reference_videos_and_audios_at_3():
    c = mm.build_content("refimg2v", "p", ["img"], [f"v{i}" for i in range(9)],
                         [f"a{i}" for i in range(9)])
    assert sum(1 for x in c if x.get("role") == "reference_video") == 3
    assert sum(1 for x in c if x.get("role") == "reference_audio") == 3


def test_content_truncates_prompt_at_7000_chars():
    """提示词上限 7000 字符，client 截断而不是让请求白跑。"""
    c = mm.build_content("t2v", "x" * 7005, [])
    assert len(c[0]["text"]) == mm.MAX_PROMPT_CHARS == 7000


@pytest.mark.parametrize("mode,imgs", [("ff2v", []), ("flf2v", ["u1"]), ("refimg2v", [])])
def test_content_rejects_insufficient_images(mode, imgs):
    with pytest.raises(ValueError):
        mm.build_content(mode, "p", imgs)


def test_content_rejects_unknown_mode():
    with pytest.raises(ValueError):
        mm.build_content("i2v", "p", ["u1"])


# ─────────────────────────── 协议层：角色互斥 ───────────────────────────

def test_assert_roles_not_mixed_rejects_frame_plus_reference():
    """首尾帧角色与参考角色混用，创建期会 400，必须本地先拦。"""
    with pytest.raises(ValueError):
        mm.assert_roles_not_mixed([
            {"type": "image_url", "role": "first_frame"},
            {"type": "video_url", "role": "reference_video"},
        ])


@pytest.mark.parametrize("mode,imgs", [
    ("t2v", []), ("ff2v", ["u1"]), ("flf2v", ["u1", "u2"]), ("refimg2v", ["u1"]),
])
def test_assert_roles_not_mixed_accepts_each_single_paradigm(mode, imgs):
    mm.assert_roles_not_mixed(mm.build_content(mode, "p", imgs))


# ─────────────────────────── 协议层：payload 参数约束 ───────────────────────────

def test_payload_rewrites_adaptive_ratio_for_t2v():
    """文生视频不接受 adaptive（创建期 400），必须改写为具体比例。"""
    p = mm.build_payload("t2v", mm.build_content("t2v", "p", []), ratio="adaptive")
    assert p["ratio"] == "16:9"


def test_payload_keeps_explicit_ratio_for_image_modes():
    """图生视频的比例由输入图片决定，client 不改写调用方给出的合法比例。"""
    p = mm.build_payload("ff2v", mm.build_content("ff2v", "p", ["u1"]), ratio="1:1")
    assert p["ratio"] == "1:1"


def test_payload_falls_back_per_mode_for_unknown_ratio():
    assert mm.build_payload("t2v", mm.build_content("t2v", "p", []),
                            ratio="7:3")["ratio"] == "16:9"
    assert mm.build_payload("ff2v", mm.build_content("ff2v", "p", ["u"]),
                            ratio="7:3")["ratio"] == "adaptive"


@pytest.mark.parametrize("raw,expected", [
    (3, 4), (4, 4), (15, 15), (16, 15), (99, 15), (-1, 4), (None, 4), ("abc", 4),
])
def test_normalize_duration_clamps_to_4_15(raw, expected):
    """-1 在本模型不是智能时长档，必须被夹回下界而不是原样下发。"""
    assert mm.normalize_duration(raw) == expected


@pytest.mark.parametrize("raw,expected", [
    ("768p", "768P"), ("768P", "768P"), ("2k", "2K"), ("2K", "2K"),
    # 480p / 1080p 是万相 3.0 的档，H3 没有 → 回落默认 768P
    ("480p", "768P"), ("1080p", "768P"), (None, "768P"),
])
def test_normalize_resolution_uppercases_and_falls_back(raw, expected):
    assert mm.normalize_resolution(raw) == expected


def test_default_resolution_is_consistent_across_three_sites():
    """YAML / generator 签名 / client 回落三处默认必须一致，否则会出现三种"默认"。"""
    import inspect

    assert _load(V_H3)["inference_params"]["resolution"] == "768P"
    sig = inspect.signature(VideoGeneratorMinimaxAPI.generate_single_video)
    assert sig.parameters["resolution"].default == "768P"
    assert mm.normalize_resolution(None) == "768P"


def test_payload_watermark_field_name_and_bool_type():
    """字段名是 aigc_watermark，且必须是布尔（字符串 "true" 会被上游 400）。"""
    p = mm.build_payload("t2v", mm.build_content("t2v", "p", []), watermark=True)
    assert p["aigc_watermark"] is True
    assert "watermark" not in p
    # 未显式给出时不下发该字段，走上游默认 false
    assert "aigc_watermark" not in mm.build_payload("t2v", mm.build_content("t2v", "p", []))


def test_payload_always_carries_model_and_required_fields():
    p = mm.build_payload("t2v", mm.build_content("t2v", "p", []))
    assert p["model"] == mm.MODEL_NAME == MODEL
    for key in ("content", "resolution", "duration", "ratio"):
        assert key in p


def test_regeneration_payload_appends_base_video_and_forces_2k():
    """再生成必须保留原素材、追加唯一 base_video 项，且目标分辨率固定 2K。"""
    base = mm.build_content("t2v", "原始提示词", [])
    p = mm.build_regeneration_payload(base, "https://x/src.mp4")
    assert p["resolution"] == "2K"
    base_items = [c for c in p["content"] if c.get("role") == "base_video"]
    assert len(base_items) == 1
    assert base_items[0]["video_url"]["url"] == "https://x/src.mp4"
    assert p["content"][0] == base[0]  # 原始 prompt 项保留


# ─────────────────────────── 协议层：错误提取 ───────────────────────────

def test_extract_error_handles_create_400_shape():
    """创建期同步 400：{"type":"error","error":{"type","message","http_code"}}"""
    payload = {"type": "error", "error": {"type": "bad_request_error",
                                          "message": "invalid params (2013)",
                                          "http_code": "400"}}
    code, msg = mm._extract_error(payload)
    assert "invalid params" in msg
    assert code in ("400", "bad_request_error")


def test_extract_error_handles_async_failed_shape():
    """异步失败：task.error = {"code","message"}（结构与创建期不同）。"""
    code, msg = mm._extract_error({"status": "failed",
                                   "error": {"code": "1026", "message": "输入涉敏"}})
    assert code == "1026" and msg == "输入涉敏"


def test_extract_error_handles_base_resp_shape():
    """文件上传等接口用 base_resp.status_code / status_msg 报错。"""
    code, msg = mm._extract_error({"base_resp": {"status_code": 2013,
                                                 "status_msg": "invalid params"}})
    assert code == "2013" and msg == "invalid params"


def test_ok_result_reads_url_for_video_and_prompt_for_context_ir():
    """generation 任务读 content.url；h3_context_ir 任务读 content.prompt。"""
    vid = mm._ok_result({"content": {"url": "https://x/a.mp4"}, "task_type": "generation"}, "t1", 1.0)
    assert vid["video_url"] == "https://x/a.mp4" and vid["prompt"] is None
    ir = mm._ok_result({"content": {"prompt": "增强后的提示词"}, "task_type": "h3_context_ir"},
                       "t2", 1.0)
    assert ir["prompt"] == "增强后的提示词" and ir["video_url"] is None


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
        item = next(q_iter, {"task": {"status": "running"}})
        if isinstance(item, int):
            return _FakeResp({"type": "error", "error": {"message": f"http {item}"}}, status_code=item)
        return _FakeResp(item)

    monkeypatch.setattr(mm.requests, "post", fake_post)
    monkeypatch.setattr(mm.requests, "get", fake_get)
    monkeypatch.setattr(mm, "_poll_sleep", lambda _interval: 0)


def _poll(base_url="api.minimaxi.com", **kw):
    defaults = dict(poll_interval=0.001, total_timeout=10)
    defaults.update(kw)
    payload = mm.build_payload("t2v", mm.build_content("t2v", "p", []))
    return mm.submit_and_poll_sync(base_url, "test-key", payload, **defaults)


def test_submit_and_query_use_v2_paths_and_bearer_key(monkeypatch):
    cap: dict = {}
    _patch_http(monkeypatch, submit_payload={"task_id": "106916112212032"},
                query_payloads=[{"task": {"status": "queued"}},
                                {"task": {"status": "succeeded",
                                          "content": {"url": "https://x/v.mp4"},
                                          "duration": 4, "resolution": "768P"}}],
                capture=cap)
    res = _poll()
    assert res["ok"] is True and res["video_url"] == "https://x/v.mp4"
    url, headers, body = cap["posts"][0]
    assert url == SUBMIT_URL
    assert headers["Authorization"] == "Bearer test-key"
    assert headers["Content-Type"] == "application/json"
    assert body["model"] == MODEL
    get_url, get_headers = cap["gets"][0]
    assert get_url == f"{BASE_URL}/v2/query/video_generation/106916112212032"
    assert get_headers == {"Authorization": "Bearer test-key"}


def test_submit_path_can_target_context_ir(monkeypatch):
    cap: dict = {}
    _patch_http(monkeypatch, submit_payload={"task_id": "t-ir"},
                query_payloads=[{"task": {"status": "succeeded", "content": {"prompt": "增强"}}}],
                capture=cap)
    res = _poll(submit_path=mm.CONTEXT_IR_PATH)
    assert cap["posts"][0][0] == f"{BASE_URL}/v2/h3_context_ir"
    assert res["ok"] is True and res["prompt"] == "增强"


def test_poll_detects_task_failed_despite_http_200(monkeypatch):
    _patch_http(monkeypatch, submit_payload={"task_id": "t-f"},
                query_payloads=[{"task": {"status": "failed",
                                          "error": {"code": "1026",
                                                    "message": "video description contains sensitive content"}}}])
    res = _poll()
    assert res["ok"] is False and res["task_status"] == "failed"
    assert res["code"] == "1026"


def test_create_time_error_returns_http_status_and_code(monkeypatch):
    _patch_http(monkeypatch, submit_status=401,
                submit_payload={"type": "error",
                                "error": {"type": "authorized_error",
                                          "message": "login fail (1004)", "http_code": "401"}},
                query_payloads=[])
    res = _poll()
    assert res["ok"] is False and res["http_status"] == 401 and res["task_id"] is None


def test_poll_query_429_and_5xx_keep_polling(monkeypatch):
    _patch_http(monkeypatch, submit_payload={"task_id": "t-r"},
                query_payloads=[429, 500,
                                {"task": {"status": "succeeded", "content": {"url": "u"}}}])
    res = _poll()
    assert res["ok"] is True and res["video_url"] == "u"


def test_cancel_task_uses_delete_with_bearer_key(monkeypatch):
    cap: dict = {}

    def fake_delete(url, headers=None, timeout=None):
        cap["url"], cap["headers"] = url, dict(headers or {})
        return _FakeResp({"task_id": "t-c", "action": "cancelled", "status": "cancelled"})

    monkeypatch.setattr(mm.requests, "delete", fake_delete)
    res = mm.cancel_task_sync("https://api.minimax.io/", "test-key", "t-c")
    assert res["http_status"] == 200 and res["response"]["action"] == "cancelled"
    assert cap["url"] == "https://api.minimax.io/v2/video_generation/t-c"
    assert cap["headers"] == {"Authorization": "Bearer test-key"}


# ─────────────────────────── generator：构造 ───────────────────────────

def test_adapter_defaults_to_official_endpoint_and_env_key(monkeypatch):
    monkeypatch.setenv("MINIMAX_API_KEY", "test-key")
    gen = VideoGeneratorMinimaxAPI()
    assert gen.base_url == BASE_URL
    assert gen.api_key == "test-key"
    assert gen._get_model_by_mode("t2v")[0] == MODEL


def test_adapter_builds_from_yaml_init_args(monkeypatch):
    monkeypatch.setenv("MINIMAX_API_KEY", "test-key")
    gen = VideoGeneratorMinimaxAPI(**_load(V_H3)["init_args"])
    for mode in ("t2v", "ff2v", "flf2v", "refimg2v"):
        assert gen._get_model_by_mode(mode)[0] == MODEL, mode


def test_adapter_international_endpoint_via_base_url(monkeypatch):
    monkeypatch.setenv("MY_MINIMAX_KEY", "intl-key")
    gen = VideoGeneratorMinimaxAPI(base_url="https://api.minimax.io", api_key_env="MY_MINIMAX_KEY")
    assert gen.base_url == "https://api.minimax.io"
    assert gen.api_key == "intl-key"


def test_adapter_warns_but_constructs_without_key(monkeypatch, caplog):
    monkeypatch.delenv("MINIMAX_API_KEY", raising=False)
    with caplog.at_level(logging.WARNING):
        gen = VideoGeneratorMinimaxAPI()
    assert gen.api_key == ""
    assert "MINIMAX_API_KEY" in caplog.text


def test_adapter_ignores_unknown_init_kwargs():
    gen = VideoGeneratorMinimaxAPI(rate_limiter=None, some_future_option=True)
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
    monkeypatch.setattr(mm, "_poll_sleep", lambda _interval: 0)


def test_generator_sends_bearer_key_to_official_endpoint(monkeypatch):
    monkeypatch.setenv("MINIMAX_API_KEY", "test-key")
    session = _FakeSession({"task_id": "t-g"},
                           [{"task": {"status": "running"}},
                            {"task": {"status": "succeeded", "content": {"url": "https://x/v.mp4"}}}])
    _install_session(monkeypatch, session)

    out = asyncio.run(VideoGeneratorMinimaxAPI().generate_single_video(
        "湖面小船", mode="t2v", duration=6, ratio="adaptive", generate_audio=True))

    assert out.fmt == "url" and out.data == "https://x/v.mp4"
    method, url, headers, body = session.requests[0]
    assert (method, url) == ("POST", SUBMIT_URL)
    assert headers["Authorization"] == "Bearer test-key"
    assert body["model"] == MODEL and body["duration"] == 6
    assert body["ratio"] == "16:9"
    assert "generate_audio" not in body
    method, url, headers, _ = session.requests[1]
    assert (method, url) == ("GET", f"{BASE_URL}/v2/query/video_generation/t-g")
    assert headers["Authorization"] == "Bearer test-key"


def test_generator_resolves_reference_images_for_video_upload_dir(monkeypatch):
    monkeypatch.setenv("MINIMAX_API_KEY", "test-key")
    calls = []

    def fake_resolve(image_ref, upload_dir="video_ref_image", *, strict=False):
        calls.append((image_ref, upload_dir, strict))
        return "data:image/png;base64,AAAA"

    monkeypatch.setattr("dramachain_agent.utils.image.resolve_image_ref_to_url", fake_resolve)
    session = _FakeSession({"task_id": "t-i"},
                           [{"task": {"status": "succeeded", "content": {"url": "https://x/v.mp4"}}}])
    _install_session(monkeypatch, session)

    asyncio.run(VideoGeneratorMinimaxAPI().generate_single_video(
        "参考", ["/tmp/ref.png"], mode="refimg2v"))

    assert calls == [("/tmp/ref.png", "video_ref_image", False)]
    assert session.requests[0][3]["content"][1] == {
        "type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"},
        "role": "reference_image"}


# ─────────────────────────── 失败分类 ───────────────────────────

def _gen() -> VideoGeneratorMinimaxAPI:
    return VideoGeneratorMinimaxAPI()


def test_moderation_maps_to_retryable_moderation_error():
    """涉敏 → 可重试的审核异常（上层改写提示词后重投是有意义的）。"""
    with pytest.raises(ContentModerationError):
        _gen()._raise_for_failure({"ok": False, "code": "1026", "error": "输入涉敏"})


@pytest.mark.parametrize("code,err", [
    ("2013", "invalid params"), ("1004", "unauthorized"), ("1008", "余额不足"),
])
def test_param_auth_balance_map_to_non_retryable(code, err):
    """参数/鉴权/余额 → 同一条请求稳定失败，必须不可重试，避免空转。"""
    with pytest.raises(NonRetryableRequestError):
        _gen()._raise_for_failure({"ok": False, "code": code, "error": err})


def test_auth_failure_mentions_key_env_var():
    with pytest.raises(NonRetryableRequestError, match="MINIMAX_API_KEY"):
        _gen()._raise_for_failure({"ok": False, "code": "401", "http_status": 401,
                                   "error": "创建任务 HTTP 401: login fail (1004)"})


@pytest.mark.parametrize("code,err", [
    ("1002", "rate limited"), ("1000", "internal error"), ("", "轮询超时"),
])
def test_rate_limit_and_5xx_map_to_retryable(code, err):
    with pytest.raises(ResourceExhaustedError):
        _gen()._raise_for_failure({"ok": False, "code": code, "error": err})


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
