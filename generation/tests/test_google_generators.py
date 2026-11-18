"""Nano Banana（图像）与 Veo（视频）组件测试（google-genai SDK；纯离线：替身 genai.Client）。

重点锁定：
  - 密钥读自 ``GEMINI_API_KEY``（可由 ``api_key_env`` 改名）；缺密钥构造只告警、调用时快速失败
  - Veo 四种模式分别下发 ``image`` / ``config.last_frame`` / ``config.reference_images``；
    ``mode=None`` 按参考图数量推断；refimg2v 最多 3 张 asset 参考图
  - Veo 全程走 ``client.aio.*``：提交 → 按 ``poll_interval`` 轮询 → ``files.download`` 取字节；超时抛 TimeoutError
  - SDK 在 Gemini API 下拒绝的字段（generate_audio / seed）不下发
  - Nano Banana 下发 ``response_modalities=["IMAGE"]`` 与 ``image_config.aspect_ratio``

跑法：
    python -m pytest tests/test_google_generators.py -v
"""

import asyncio
import base64
import logging
import pathlib
from types import SimpleNamespace

import pytest
import yaml
from google import genai
from google.genai import errors, types
from PIL import Image

import dramachain_agent.tools.image_generator_nanobanana_google_api as nb_mod
import dramachain_agent.tools.video_generator_veo_google_api as veo_mod
from dramachain_agent.tools.image_generator_nanobanana_google_api import ImageGeneratorNanobananaGoogleAPI
from dramachain_agent.tools.video_generator_veo_google_api import VideoGeneratorVeoGoogleAPI
from dramachain_agent.utils.exceptions import ContentModerationError, NonRetryableRequestError, ResourceExhaustedError

_ROOT = pathlib.Path(__file__).resolve().parent.parent
_COMP_DIR = _ROOT / "configs" / "components"

VEO_MODEL = "veo-3.1-generate-preview"
_VIDEO_URI = "https://generativelanguage.googleapis.com/v1beta/files/abc123:download?alt=media"
# 密钥值不得出现；SDK 使用官方默认端点，YAML 也不应写 host / base_url（生成器不接受，会被静默忽略）
_FORBIDDEN_INIT_KEYS = ("api_key", "apikey", "user", "password", "secret", "host", "base_url")


def _load_yaml(comp_type: str, fname: str) -> dict:
    with open(_COMP_DIR / comp_type / fname, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


# ── 替身 SDK ──────────────────────────────────────────────────────────────────

class _FakeGenAI:
    """genai.Client 替身：记录构造参数与 client.aio.* 调用。

    每个调用名对应一个结果队列：依次弹出，最后一项重复使用；异常实例会被抛出。
    """

    def __init__(self):
        self.client_kwargs = []
        self.calls = []
        self.results = {"generate_videos": [], "get": [], "download": [], "generate_content": []}
        self.closed = 0

    def queue(self, name, *items):
        self.results[name].extend(items)

    def kwargs(self, name, index=-1):
        return [kw for n, kw in self.calls if n == name][index]

    def count(self, name):
        return sum(1 for n, _ in self.calls if n == name)

    async def _call(self, name, kwargs):
        self.calls.append((name, kwargs))
        pending = self.results[name]
        item = pending.pop(0) if len(pending) > 1 else pending[0]
        if isinstance(item, BaseException):
            raise item
        return item

    def Client(self, **kwargs):  # noqa: N802 - 替换 genai.Client
        self.client_kwargs.append(kwargs)
        fake = self

        class _Aio:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                fake.closed += 1
                return False

            async def aclose(self):
                fake.closed += 1

        aio = _Aio()
        aio.models = SimpleNamespace(
            generate_videos=lambda **kw: fake._call("generate_videos", kw),
            generate_content=lambda **kw: fake._call("generate_content", kw),
        )
        aio.operations = SimpleNamespace(get=lambda operation, **kw: fake._call("get", {"operation": operation, **kw}))
        aio.files = SimpleNamespace(download=lambda **kw: fake._call("download", kw))
        return SimpleNamespace(aio=aio)


@pytest.fixture
def fake(monkeypatch):
    f = _FakeGenAI()
    monkeypatch.setattr(genai, "Client", f.Client)
    return f


@pytest.fixture
def sleeps(monkeypatch):
    """asyncio.sleep 替身（轮询间隔与重试退避都走它）：只记录时长，不真的等待。"""
    recorded = []

    async def _fake_sleep(seconds, *args, **kwargs):
        recorded.append(seconds)

    monkeypatch.setattr(asyncio, "sleep", _fake_sleep)
    return recorded


@pytest.fixture
def frames(tmp_path):
    paths = []
    for i in range(4):
        p = tmp_path / f"frame{i}.png"
        Image.new("RGB", (4, 4), (i * 60, 10, 10)).save(p, format="PNG")
        paths.append(str(p))
    return paths


def _read(path) -> bytes:
    return pathlib.Path(path).read_bytes()


# ── Veo：构造与 YAML ──────────────────────────────────────────────────────────

def _veo(monkeypatch, **kw) -> VideoGeneratorVeoGoogleAPI:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    return VideoGeneratorVeoGoogleAPI(**kw)


def test_veo_defaults_and_reads_gemini_key(monkeypatch):
    gen = _veo(monkeypatch)
    assert gen.model == VEO_MODEL
    assert gen.api_key == "test-key"
    assert gen.poll_interval == 10.0 and gen.api_timeout == 1800
    assert VideoGeneratorVeoGoogleAPI.MAX_REFERENCE_IMAGES == 3


def test_veo_reads_key_from_configured_env_var(monkeypatch):
    monkeypatch.setenv("MY_GEMINI_KEY", "other-key")
    assert VideoGeneratorVeoGoogleAPI(api_key_env="MY_GEMINI_KEY").api_key == "other-key"


def test_veo_warns_but_constructs_without_key(monkeypatch, caplog):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with caplog.at_level(logging.WARNING):
        gen = VideoGeneratorVeoGoogleAPI()
    assert gen.api_key == ""
    assert "GEMINI_API_KEY" in caplog.text


def test_veo_ignores_unknown_init_kwargs(monkeypatch):
    gen = _veo(monkeypatch, rate_limiter=None, max_concurrent_requests=3, t2v_model="x")
    assert gen.model == VEO_MODEL


def test_veo_yaml_component():
    cfg = _load_yaml("video", "veo_3_1.yaml")
    assert cfg["class_path"] == "dramachain_agent.tools.VideoGeneratorVeoGoogleAPI"
    init = cfg["init_args"]
    assert init["model"] == VEO_MODEL
    assert init["api_key_env"] == "GEMINI_API_KEY"
    for key in _FORBIDDEN_INIT_KEYS:
        assert key not in init, key
    assert cfg["max_reference_images"] == VideoGeneratorVeoGoogleAPI.MAX_REFERENCE_IMAGES
    assert cfg["supported_durations"] == [4, 6, 8]
    ip = cfg["inference_params"]
    assert ip["duration_seconds"] in cfg["supported_durations"]
    assert ip["aspect_ratio"] in ("16:9", "9:16")
    assert ip["resolution"] in ("720p", "1080p", "4k")
    # google-genai 在 Gemini API 下对这些字段直接抛 ValueError
    for banned in ("generate_audio", "seed", "fps"):
        assert banned not in ip, banned


# ── Veo：请求构造（四种模式） ──────────────────────────────────────────────────

def _pending_op():
    return types.GenerateVideosOperation(name=f"models/{VEO_MODEL}/operations/op1", done=False)


def _done_op():
    return types.GenerateVideosOperation(
        name=f"models/{VEO_MODEL}/operations/op1",
        done=True,
        response=types.GenerateVideosResponse(generated_videos=[
            types.GeneratedVideo(video=types.Video(uri=_VIDEO_URI, mime_type="video/mp4")),
        ]),
    )


def _run_veo(fake, gen, *args, **kwargs):
    fake.queue("generate_videos", _pending_op())
    fake.queue("get", _done_op())
    fake.queue("download", b"mp4-bytes")
    return asyncio.run(gen.generate_single_video(*args, **kwargs))


def test_veo_text_to_video(fake, sleeps, monkeypatch):
    out = _run_veo(fake, _veo(monkeypatch), "a paper boat on a lake", mode="t2v", negative_prompt="blurry")

    assert out.fmt == "bytes" and out.ext == "mp4" and out.data == b"mp4-bytes"
    assert fake.client_kwargs == [{"api_key": "test-key"}]
    kw = fake.kwargs("generate_videos")
    assert kw["model"] == VEO_MODEL and kw["prompt"] == "a paper boat on a lake"
    assert kw.get("image") is None
    cfg = kw["config"]
    assert isinstance(cfg, types.GenerateVideosConfig)
    assert (cfg.aspect_ratio, cfg.resolution, cfg.duration_seconds, cfg.negative_prompt) == ("16:9", "720p", 8, "blurry")
    assert cfg.last_frame is None and cfg.reference_images is None
    assert fake.kwargs("download")["file"].uri == _VIDEO_URI
    assert fake.closed == 1


def test_veo_first_frame(fake, sleeps, frames, monkeypatch):
    _run_veo(fake, _veo(monkeypatch), "slow push in", [frames[0]], mode="ff2v",
             aspect_ratio="9:16", duration_seconds=4)

    kw = fake.kwargs("generate_videos")
    assert kw["image"].image_bytes == _read(frames[0])
    assert kw["image"].mime_type == "image/png"
    cfg = kw["config"]
    assert cfg.last_frame is None and cfg.reference_images is None
    assert cfg.aspect_ratio == "9:16" and cfg.duration_seconds == 4


def test_veo_first_and_last_frame(fake, sleeps, frames, monkeypatch):
    _run_veo(fake, _veo(monkeypatch), "the door swings shut", frames[:2], mode="flf2v", duration_seconds=6)

    kw = fake.kwargs("generate_videos")
    cfg = kw["config"]
    assert kw["image"].image_bytes == _read(frames[0])
    assert cfg.last_frame.image_bytes == _read(frames[1])
    assert cfg.reference_images is None and cfg.duration_seconds == 6


def test_veo_reference_images_use_asset_type_and_eight_seconds(fake, sleeps, frames, monkeypatch):
    _run_veo(fake, _veo(monkeypatch), "the heroine walks through the market", frames[:3],
             mode="refimg2v", duration_seconds=4)

    kw = fake.kwargs("generate_videos")
    assert kw.get("image") is None
    cfg = kw["config"]
    assert cfg.last_frame is None
    assert [r.image.image_bytes for r in cfg.reference_images] == [_read(p) for p in frames[:3]]
    assert all(r.reference_type == types.VideoGenerationReferenceType.ASSET for r in cfg.reference_images)
    # 参考图模式只支持 8 秒
    assert cfg.duration_seconds == 8


@pytest.mark.parametrize("count, has_image, has_last_frame", [
    (0, False, False),   # t2v
    (1, True, False),    # ff2v
    (2, True, True),     # flf2v
])
def test_veo_infers_mode_from_reference_count(fake, sleeps, frames, monkeypatch, count, has_image, has_last_frame):
    _run_veo(fake, _veo(monkeypatch), "prompt", frames[:count])

    kw = fake.kwargs("generate_videos")
    assert (kw.get("image") is not None) is has_image
    assert (kw["config"].last_frame is not None) is has_last_frame
    assert kw["config"].reference_images is None


def test_veo_rejects_more_than_three_reference_images(fake, frames, monkeypatch):
    with pytest.raises(ValueError):
        asyncio.run(_veo(monkeypatch).generate_single_video("p", frames[:4], mode="refimg2v"))
    assert fake.calls == []


def test_veo_mode_inference_rejects_more_than_two_images(fake, frames, monkeypatch):
    with pytest.raises(ValueError):
        asyncio.run(_veo(monkeypatch).generate_single_video("p", frames[:3]))
    assert fake.calls == []


@pytest.mark.parametrize("mode, count", [("ff2v", 0), ("flf2v", 1), ("refimg2v", 0)])
def test_veo_missing_frames_raise(fake, frames, monkeypatch, mode, count):
    with pytest.raises(ValueError):
        asyncio.run(_veo(monkeypatch).generate_single_video("p", frames[:count], mode=mode))
    assert fake.calls == []


def test_veo_unknown_mode_raises(fake, monkeypatch):
    with pytest.raises(ValueError):
        asyncio.run(_veo(monkeypatch).generate_single_video("p", mode="video_edit"))


def test_veo_does_not_forward_fields_rejected_by_gemini_api(fake, sleeps, monkeypatch):
    """Veo 在 Gemini API 下始终生成音频；generate_audio / seed 传给 SDK 会直接 ValueError。"""
    _run_veo(fake, _veo(monkeypatch), "p", generate_audio=True, seed=7)
    cfg = fake.kwargs("generate_videos")["config"]
    assert cfg.generate_audio is None and cfg.seed is None


def test_veo_high_resolution_forces_eight_seconds(fake, sleeps, monkeypatch):
    _run_veo(fake, _veo(monkeypatch), "p", mode="t2v", resolution="1080p", duration_seconds=4)
    cfg = fake.kwargs("generate_videos")["config"]
    assert cfg.resolution == "1080p" and cfg.duration_seconds == 8


def test_veo_yaml_params_flow_into_config(fake, sleeps, frames, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    cfg = _load_yaml("video", "veo_3_1.yaml")
    gen = VideoGeneratorVeoGoogleAPI(**cfg["init_args"], rate_limiter=None)
    ip = cfg["inference_params"]

    _run_veo(fake, gen, "p", [frames[0]], mode="ff2v", **ip)

    sent = fake.kwargs("generate_videos")
    assert sent["model"] == cfg["init_args"]["model"]
    assert sent["config"].aspect_ratio == ip["aspect_ratio"]
    assert sent["config"].resolution == ip["resolution"]
    assert sent["config"].duration_seconds == int(ip["duration_seconds"])


def test_veo_detects_jpeg_bytes_behind_png_name(fake, sleeps, tmp_path, monkeypatch):
    p = tmp_path / "first_frame.png"
    Image.new("RGB", (4, 4), (1, 2, 3)).save(p, format="JPEG")
    _run_veo(fake, _veo(monkeypatch), "p", [str(p)], mode="ff2v")
    assert fake.kwargs("generate_videos")["image"].mime_type == "image/jpeg"


# ── Veo：轮询 / 超时 / 结果 ────────────────────────────────────────────────────

def test_veo_polls_with_configured_interval(fake, sleeps, monkeypatch):
    gen = _veo(monkeypatch, poll_interval=3.5)
    fake.queue("generate_videos", _pending_op())
    fake.queue("get", _pending_op(), _pending_op(), _done_op())
    fake.queue("download", b"mp4-bytes")

    out = asyncio.run(gen.generate_single_video("p"))

    assert out.data == b"mp4-bytes"
    assert fake.count("get") == 3
    assert fake.kwargs("get", 0)["operation"].name == _pending_op().name
    assert sleeps == [3.5, 3.5, 3.5]


def test_veo_times_out(fake, sleeps, monkeypatch):
    gen = _veo(monkeypatch, api_timeout=0)
    fake.queue("generate_videos", _pending_op())
    fake.queue("get", _pending_op())

    with pytest.raises(TimeoutError):
        asyncio.run(gen.generate_single_video("p"))
    assert fake.count("generate_videos") == 1  # 超时不重新提交


def test_veo_transient_poll_error_keeps_polling(fake, sleeps, monkeypatch):
    gen = _veo(monkeypatch)
    fake.queue("generate_videos", _pending_op())
    fake.queue("get", errors.ServerError(503, {"error": {"code": 503, "message": "unavailable", "status": "UNAVAILABLE"}}),
               _done_op())
    fake.queue("download", b"mp4-bytes")

    out = asyncio.run(gen.generate_single_video("p"))

    assert out.data == b"mp4-bytes"
    assert fake.count("generate_videos") == 1


def test_veo_filtered_result_raises_content_moderation(fake, sleeps, monkeypatch):
    filtered = types.GenerateVideosOperation(
        name="op", done=True,
        response=types.GenerateVideosResponse(rai_media_filtered_count=1,
                                              rai_media_filtered_reasons=["blocked by safety filters"]),
    )
    fake.queue("generate_videos", filtered)
    with pytest.raises(ContentModerationError):
        asyncio.run(_veo(monkeypatch).generate_single_video("p"))


def test_veo_operation_error_raises_runtime_error(fake, sleeps, monkeypatch):
    failed = types.GenerateVideosOperation(name="op", done=True, error={"code": 13, "message": "Internal error"})
    fake.queue("generate_videos", failed)
    with pytest.raises(RuntimeError, match="Internal error"):
        asyncio.run(_veo(monkeypatch).generate_single_video("p"))


def test_veo_missing_key_fails_fast(fake, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(NonRetryableRequestError, match="GEMINI_API_KEY"):
        asyncio.run(VideoGeneratorVeoGoogleAPI().generate_single_video("p"))
    assert fake.client_kwargs == []


def test_veo_auth_error_is_not_retried(fake, sleeps, monkeypatch):
    fake.queue("generate_videos", errors.ClientError(
        403, {"error": {"code": 403, "message": "Permission denied", "status": "PERMISSION_DENIED"}}))
    with pytest.raises(NonRetryableRequestError, match="GEMINI_API_KEY"):
        asyncio.run(_veo(monkeypatch).generate_single_video("p"))
    assert fake.count("generate_videos") == 1


def test_veo_rate_limit_is_retried(fake, sleeps, monkeypatch):
    fake.queue("generate_videos",
               errors.ClientError(429, {"error": {"code": 429, "message": "quota", "status": "RESOURCE_EXHAUSTED"}}),
               _done_op())
    fake.queue("download", b"mp4-bytes")

    out = asyncio.run(_veo(monkeypatch).generate_single_video("p"))

    assert out.data == b"mp4-bytes"
    assert fake.count("generate_videos") == 2


# ── Nano Banana ───────────────────────────────────────────────────────────────

def _img_part(data: bytes, mime: str = "image/png", thought=None) -> types.Part:
    return types.Part(inline_data=types.Blob(data=data, mime_type=mime), thought=thought)


def _content_response(*parts, finish_reason=types.FinishReason.STOP):
    return types.GenerateContentResponse(candidates=[
        types.Candidate(content=types.Content(parts=list(parts)), finish_reason=finish_reason),
    ])


def _nano(monkeypatch, **kw) -> ImageGeneratorNanobananaGoogleAPI:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    return ImageGeneratorNanobananaGoogleAPI(**kw)


def test_nanobanana_reads_gemini_key_and_passes_aspect_ratio(fake, monkeypatch):
    fake.queue("generate_content", _content_response(_img_part(b"IMG")))

    out = asyncio.run(_nano(monkeypatch).generate_single_image("a red fox", aspect_ratio="9:16"))

    assert fake.client_kwargs == [{"api_key": "test-key"}]
    kw = fake.kwargs("generate_content")
    assert kw["model"] == "gemini-3.1-flash-image"
    assert kw["contents"] == ["a red fox"]
    assert kw["config"].response_modalities == ["IMAGE"]
    assert kw["config"].image_config.aspect_ratio == "9:16"
    assert out.fmt == "b64" and out.ext == "png" and base64.b64decode(out.data) == b"IMG"
    assert fake.closed == 1


def test_nanobanana_default_aspect_ratio_is_16_9(fake, monkeypatch):
    fake.queue("generate_content", _content_response(_img_part(b"IMG")))
    asyncio.run(_nano(monkeypatch).generate_single_image("a red fox"))
    assert fake.kwargs("generate_content")["config"].image_config.aspect_ratio == "16:9"


def test_nanobanana_sends_reference_images_before_prompt(fake, frames, monkeypatch):
    fake.queue("generate_content", _content_response(_img_part(b"IMG")))

    asyncio.run(_nano(monkeypatch).generate_single_image("same outfit, side view", reference_image_paths=frames[:2]))

    contents = fake.kwargs("generate_content")["contents"]
    assert contents[-1] == "same outfit, side view"
    assert [c.inline_data.data for c in contents[:-1]] == [_read(p) for p in frames[:2]]
    assert all(c.inline_data.mime_type == "image/png" for c in contents[:-1])


@pytest.mark.parametrize("fname, model", [
    ("nano_banana_2.yaml", "gemini-3.1-flash-image"),
    ("nano_banana_pro.yaml", "gemini-3-pro-image"),
])
def test_nanobanana_yaml_components(fake, monkeypatch, fname, model):
    cfg = _load_yaml("image", fname)
    assert cfg["class_path"] == "dramachain_agent.tools.ImageGeneratorNanobananaGoogleAPI"
    init = cfg["init_args"]
    assert init["model"] == model and init["api_key_env"] == "GEMINI_API_KEY"
    for key in _FORBIDDEN_INIT_KEYS:
        assert key not in init, key

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    fake.queue("generate_content", _content_response(_img_part(b"IMG")))
    gen = ImageGeneratorNanobananaGoogleAPI(**init, rate_limiter=None, max_concurrent_requests=4)
    # pipeline 会带上其它模型通用的参数（如 size），必须被忽略
    asyncio.run(gen.generate_single_image("p", size="1600x900", **cfg["inference_params"]))

    kw = fake.kwargs("generate_content")
    assert kw["model"] == model
    assert kw["config"].image_config.aspect_ratio == cfg["inference_params"]["aspect_ratio"]


def test_nanobanana_skips_thought_parts(fake, monkeypatch):
    fake.queue("generate_content", _content_response(
        _img_part(b"DRAFT", thought=True),
        types.Part(text="Here is the image."),
        _img_part(b"FINAL", mime="image/jpeg"),
    ))
    out = asyncio.run(_nano(monkeypatch).generate_single_image("p"))
    assert base64.b64decode(out.data) == b"FINAL" and out.ext == "jpg"


def test_nanobanana_blocked_prompt_raises_content_moderation(fake, sleeps, monkeypatch):
    fake.queue("generate_content", types.GenerateContentResponse(
        prompt_feedback=types.GenerateContentResponsePromptFeedback(block_reason=types.BlockedReason.SAFETY)))
    with pytest.raises(ContentModerationError):
        asyncio.run(_nano(monkeypatch).generate_single_image("p"))


def test_nanobanana_safety_finish_without_image_raises_content_moderation(fake, sleeps, monkeypatch):
    fake.queue("generate_content", types.GenerateContentResponse(candidates=[
        types.Candidate(finish_reason=types.FinishReason.IMAGE_SAFETY)]))
    with pytest.raises(ContentModerationError):
        asyncio.run(_nano(monkeypatch).generate_single_image("p"))


def test_nanobanana_text_only_response_raises_value_error(fake, sleeps, monkeypatch):
    fake.queue("generate_content", _content_response(types.Part(text="I cannot draw that.")))
    with pytest.raises(ValueError):
        asyncio.run(_nano(monkeypatch).generate_single_image("p"))


def test_nanobanana_missing_key_fails_fast(fake, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(NonRetryableRequestError, match="GEMINI_API_KEY"):
        asyncio.run(ImageGeneratorNanobananaGoogleAPI().generate_single_image("p"))
    assert fake.client_kwargs == []


def test_nanobanana_warns_but_constructs_without_key(monkeypatch, caplog):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with caplog.at_level(logging.WARNING):
        gen = ImageGeneratorNanobananaGoogleAPI()
    assert gen.api_key == "" and gen.model == "gemini-3.1-flash-image"
    assert "GEMINI_API_KEY" in caplog.text


def test_nanobanana_reads_key_from_configured_env_var(fake, monkeypatch):
    monkeypatch.setenv("MY_GEMINI_KEY", "other-key")
    fake.queue("generate_content", _content_response(_img_part(b"IMG")))
    asyncio.run(ImageGeneratorNanobananaGoogleAPI(api_key_env="MY_GEMINI_KEY").generate_single_image("p"))
    assert fake.client_kwargs == [{"api_key": "other-key"}]


def test_nanobanana_rate_limit_is_retried(fake, sleeps, monkeypatch):
    fake.queue("generate_content",
               errors.ClientError(429, {"error": {"code": 429, "message": "quota", "status": "RESOURCE_EXHAUSTED"}}),
               _content_response(_img_part(b"IMG")))
    out = asyncio.run(_nano(monkeypatch).generate_single_image("p"))
    assert base64.b64decode(out.data) == b"IMG"
    assert fake.count("generate_content") == 2


# ── Google API 错误分档（两个生成器各自的映射） ─────────────────────────────────

def _client_error(code, message, status):
    return errors.ClientError(code, {"error": {"code": code, "message": message, "status": status}})


@pytest.mark.parametrize("module", [nb_mod, veo_mod], ids=["nanobanana", "veo"])
@pytest.mark.parametrize("exc, expected, names_env", [
    (_client_error(401, "Request had invalid authentication credentials.", "UNAUTHENTICATED"),
     NonRetryableRequestError, True),
    (_client_error(403, "The caller does not have permission", "PERMISSION_DENIED"), NonRetryableRequestError, True),
    (_client_error(400, "API key not valid. Please pass a valid API key.", "INVALID_ARGUMENT"),
     NonRetryableRequestError, True),
    (_client_error(400, "Request contains an invalid argument.", "INVALID_ARGUMENT"), NonRetryableRequestError, False),
    (_client_error(404, "models/x is not found for API version v1beta", "NOT_FOUND"), NonRetryableRequestError, False),
    (_client_error(429, "Resource has been exhausted", "RESOURCE_EXHAUSTED"), ResourceExhaustedError, False),
    (errors.ServerError(503, {"error": {"code": 503, "message": "The model is overloaded.", "status": "UNAVAILABLE"}}),
     ResourceExhaustedError, False),
])
def test_google_api_errors_are_classified(module, exc, expected, names_env):
    with pytest.raises(expected) as ei:
        module._raise_for_api_error(exc, "GEMINI_API_KEY")
    if names_env:
        assert "GEMINI_API_KEY" in str(ei.value)
