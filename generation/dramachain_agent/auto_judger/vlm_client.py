"""JudgerVLMClient — 多轮 VLM 对话，包含 image/video 输入的路径解析。

底层统一走 ``dramachain_agent.tools.LLMVLMGenerator``（provider / model 等其余构造参数原样传给它）。
JudgerVLMClient 本身只承担两件事：
1. 把图片路径 → 远端 URL（降级 base64），以免请求体过大触发 413。
2. 把本地视频 → 远端 URL（未配置对象存储时为内联 base64）或抽帧图像列表（`video_frame_fallback`）。
然后把整理好的 URL 列表交给 LLMVLMGenerator.chat 处理。
"""

from __future__ import annotations

import asyncio
import base64
import logging
import math
import os
from datetime import datetime
from typing import Any, Optional, Type

from pydantic import BaseModel

from dramachain_agent.tools.llm_vlm_generator import LLMVLMGenerator
from dramachain_agent.utils.image import storage_upload_b64_with_retry
from dramachain_agent.utils.object_storage import get_upload_dir, storage_enabled, upload_file
from dramachain_agent.utils.rate_limiter import RateLimiter
from dramachain_agent.utils.video_frame_extractor import extract_video_frames_as_urls


class JudgerVLMClient:
    """AutoJudger 用的多轮 VLM 客户端。"""

    def __init__(
        self,
        *,
        temperature: Optional[float] = 0.4,
        rate_limiter: Optional[RateLimiter] = None,
        video_frame_fallback: bool = False,
        video_max_frames: int = 8,
        **llm_kwargs: Any,
    ) -> None:
        gen_kwargs: dict[str, Any] = dict(llm_kwargs)
        if temperature is not None:
            gen_kwargs.setdefault("temperature", temperature)
        if rate_limiter is not None:
            gen_kwargs["rate_limiter"] = rate_limiter
        self._generator = LLMVLMGenerator(**gen_kwargs)
        self.marker = self._generator.marker
        self.temperature = self._generator.temperature
        self.video_frame_fallback = video_frame_fallback
        self.video_max_frames = video_max_frames
        self._remote_url_fail_count: int = 0
        self._force_base64: bool = False

    # ------------------------------------------------------------------
    # 公开属性
    # ------------------------------------------------------------------

    @property
    def last_usage(self) -> Optional[dict]:
        return self._generator.last_usage

    @property
    def conversation_history(self) -> list[dict]:
        return self._generator._history

    # ------------------------------------------------------------------
    # 公开接口
    # ------------------------------------------------------------------

    # Judger VLM chat 外层重试配置
    # 作用域仅限 Judger：底层 LLMVLMGenerator 的 tenacity 只重试 ResourceExhaustedError
    # 等"已知瞬态"异常；HTTP 400（比如 Gemini "Cannot fetch content from URL" 这类
    # server-side 拉取远端图片偶发失败）会被归为 NonRetryableRequestError 立即失败。
    # 这层外层重试把 ALL 非 CancelledError 的异常再兜一遍，指数退避，让 judger 评分
    # 调用对各类 4xx 都有机会自愈（间歇性的远端 URL 拉图抖动最典型）。
    _JUDGER_OUTER_MAX_ATTEMPTS = 3
    _JUDGER_OUTER_BACKOFF_BASE = 2.0  # 指数：2s → 4s → 8s

    async def chat(
        self,
        text: str,
        images: Optional[list[str]] = None,
        videos: Optional[list[str]] = None,
        response_format: Optional[Type[BaseModel]] = None,
        reset: bool = False,
        max_parse_retries: int = 1,
    ):
        """发起一轮对话。本地图/视频会先上传对象存储（未配置时转 base64）再传给 LLMVLMGenerator。

        外层重试对**所有非 CancelledError 异常**都兜底，总尝试次数 3 次（含首次）。
        内层 LLMVLMGenerator.tenacity 已经对 ResourceExhaustedError 重试过，这里主要
        捕 HTTP 400 这类被内层归为 "NonRetryableRequestError" 但实际是 server-side
        瞬态（拉取远端图片失败等）的情况。
        """
        from dramachain_agent.auto_judger.models import JudgerAPIError

        last_err: Exception | None = None
        for attempt in range(1, self._JUDGER_OUTER_MAX_ATTEMPTS + 1):
            try:
                return await self._chat_once(
                    text, images, videos, response_format, reset, max_parse_retries,
                )
            except asyncio.CancelledError:
                raise  # 用户取消不重试
            except JudgerAPIError as e:
                last_err = e
                if attempt < self._JUDGER_OUTER_MAX_ATTEMPTS:
                    wait_s = self._JUDGER_OUTER_BACKOFF_BASE * (2 ** (attempt - 1))
                    logging.warning(
                        "Judger VLM 外层重试 %d/%d (等待 %.1fs): %s",
                        attempt, self._JUDGER_OUTER_MAX_ATTEMPTS, wait_s, e,
                    )
                    await asyncio.sleep(wait_s)
                else:
                    logging.error(
                        "Judger VLM 外层重试耗尽 (%d/%d): %s",
                        attempt, self._JUDGER_OUTER_MAX_ATTEMPTS, e,
                    )
        assert last_err is not None
        raise last_err

    async def _chat_once(
        self,
        text: str,
        images: Optional[list[str]],
        videos: Optional[list[str]],
        response_format: Optional[Type[BaseModel]],
        reset: bool,
        max_parse_retries: int,
    ):
        """原 chat() 的主体：一次完整的 resolve → _generator.chat → (可选) video_fallback 切 base64。"""
        resolved_images, resolved_videos = self._resolve_media(images or [], videos or [])

        # 视频抽帧降级：把视频转为一组图片 URL
        if videos and self.video_frame_fallback:
            frame_pools: list[str] = []
            for vid in videos:
                frames = extract_video_frames_as_urls(
                    vid, max_frames=self.video_max_frames, force_base64=self._force_base64,
                )
                if not frames:
                    raise RuntimeError(
                        f"Video frame extraction failed for '{vid}': OpenCV could not read frames from it. "
                        "Check that the path / URL is reachable and the file is a valid video."
                    )
                frame_pools.extend(frames)
            resolved_images = resolved_images + frame_pools
            resolved_videos = []  # 已转图，丢弃原始视频引用

        try:
            return await self._generator.chat(
                text=text,
                images=resolved_images,
                videos=resolved_videos,
                response_format=response_format,
                reset=reset,
                max_parse_retries=max_parse_retries,
            )
        except Exception as api_err:
            # video_frame_fallback + 对象存储 URL 失败 3 次后改用内联 base64
            # （未配置对象存储时媒体本来就是内联的，不走这里）
            if (
                not self._force_base64
                and self.video_frame_fallback
                and (images or videos)
                and storage_enabled()
            ):
                self._remote_url_fail_count += 1
                logging.warning(
                    "VLM API 调用失败 (对象存储 URL 抽帧模式, 第 %d/3 次): %s",
                    self._remote_url_fail_count, api_err,
                )
                if self._remote_url_fail_count >= 3:
                    logging.info(
                        "对象存储 URL 抽帧模式已失败 %d 次，改用内联 base64 重试",
                        self._remote_url_fail_count,
                    )
                    self._force_base64 = True
                    # 移除上一轮 user + assistant 追加
                    self._generator._history = self._generator._history[:-2]
                    return await self._chat_once(
                        text, images, videos, response_format,
                        reset=False,
                        max_parse_retries=max_parse_retries,
                    )
            from dramachain_agent.auto_judger.models import JudgerAPIError
            raise JudgerAPIError(f"VLM API 调用失败: {api_err}") from api_err

    def reset_conversation(self) -> None:
        self._generator.reset_conversation()

    # ------------------------------------------------------------------
    # 媒体解析
    # ------------------------------------------------------------------

    def _resolve_media(
        self,
        images: list[str],
        videos: list[str],
    ) -> tuple[list[str], list[str]]:
        """把用户给进来的本地路径/URL/base64 统一转成 adapter 可吃的 URL 或 data URI。"""
        resolved_images = [
            _resolve_image_ref_as_base64(i) if self._force_base64
            else _resolve_image_ref_for_judger(i)
            for i in images
        ]
        if self.video_frame_fallback:
            # 视频抽帧模式：videos 留给 chat() 处理
            resolved_videos = list(videos)
        else:
            resolved_videos = [_resolve_video_ref(v) for v in videos]
        return resolved_images, resolved_videos


# ==================================================================
# 图片 / 视频 URL 解析 + 对象存储上传 helper
# ==================================================================

_video_url_cache: dict[str, str] = {}
_image_url_cache: dict[str, str] = {}

_IMAGE_MAX_DIMENSION = 1024
_IMAGE_JPEG_QUALITY = 85
# 按 base64 编码后的大小计（内联进请求体的实际字节数）
_INLINE_VIDEO_MAX_BYTES = 18 * 1024 * 1024


def invalidate_video_cache(video_path: str) -> None:
    abs_path = os.path.abspath(video_path)
    removed = _video_url_cache.pop(abs_path, None)
    if removed:
        logging.info("Invalidated video cache for %s (old URL: %s)", abs_path, removed)


def invalidate_image_cache(image_path: str) -> None:
    abs_path = os.path.abspath(image_path)
    removed = _image_url_cache.pop(abs_path, None)
    if removed:
        logging.info("Invalidated image cache for %s (old URL: %s)", abs_path, removed)


def _compress_image_to_bytes(image_path: str) -> bytes:
    from io import BytesIO
    from PIL import Image

    with Image.open(image_path) as img:
        if img.mode in ("RGBA", "P", "LA"):
            img = img.convert("RGB")
        w, h = img.size
        if max(w, h) > _IMAGE_MAX_DIMENSION:
            ratio = _IMAGE_MAX_DIMENSION / max(w, h)
            img = img.resize((int(w * ratio), int(h * ratio)), Image.LANCZOS)
        buf = BytesIO()
        img.save(buf, format="JPEG", quality=_IMAGE_JPEG_QUALITY)
        return buf.getvalue()


def _resolve_image_ref_as_base64(image_ref: str) -> str:
    if image_ref.startswith("data:"):
        return image_ref
    if image_ref.startswith(("http://", "https://")):
        import urllib.request
        try:
            req = urllib.request.Request(image_ref, headers={"User-Agent": "DramaChain-Agent-Judger/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                img_bytes = resp.read()
            img_b64 = base64.b64encode(img_bytes).decode("utf-8")
            ct = resp.headers.get("Content-Type", "image/jpeg")
            return f"data:{ct};base64,{img_b64}"
        except Exception as e:
            logging.warning("下载图片转 base64 失败: %s — %s", image_ref[:120], e)
            return image_ref

    abs_path = os.path.abspath(image_ref)
    if not os.path.isfile(abs_path):
        raise FileNotFoundError(f"Image file not found: {abs_path}")

    compressed = _compress_image_to_bytes(abs_path)
    img_b64 = base64.b64encode(compressed).decode("utf-8")
    return f"data:image/jpeg;base64,{img_b64}"


def _resolve_image_ref_for_judger(image_ref: str) -> str:
    if image_ref.startswith(("http://", "https://")):
        return image_ref
    if image_ref.startswith("data:"):
        return image_ref

    abs_path = os.path.abspath(image_ref)
    if abs_path in _image_url_cache:
        return _image_url_cache[abs_path]
    if not os.path.isfile(abs_path):
        raise FileNotFoundError(f"Image file not found: {abs_path}")

    # 压缩逻辑（resize to 1024 / JPEG q=85）是 judger 特有的降低 VLM 调用成本的策略，
    # 不能复用 dramachain_agent.utils.image.resolve_image_ref_to_url（它上传原图）。
    # 但上传本身走 storage_upload_b64_with_retry 获得 3 次指数退避重试。
    compressed = _compress_image_to_bytes(abs_path)
    img_b64 = base64.b64encode(compressed).decode("utf-8")
    if not storage_enabled():
        return f"data:image/jpeg;base64,{img_b64}"

    logging.info("Uploading compressed image to object storage for VLM: %s", abs_path)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    basename = os.path.splitext(os.path.basename(abs_path))[0]
    filename = f"judger_{ts}_{basename}.png"

    try:
        url = storage_upload_b64_with_retry(img_b64, get_upload_dir("judger_image"), filename)
    except Exception as e:
        logging.warning("Object storage upload failed after retries for %s (%s), falling back to base64",
                        abs_path, e)
        return f"data:image/jpeg;base64,{img_b64}"

    _image_url_cache[abs_path] = url
    logging.info("Image uploaded to object storage: %s -> %s (%.1f KB)",
                 abs_path, url, len(compressed) / 1024)
    return url


def _resolve_video_ref(video_ref: str) -> str:
    if video_ref.startswith(("http://", "https://", "data:")):
        return video_ref
    abs_path = os.path.abspath(video_ref)
    if abs_path in _video_url_cache:
        return _video_url_cache[abs_path]
    if not os.path.isfile(abs_path):
        raise FileNotFoundError(f"Video file not found: {abs_path}")

    if not storage_enabled():
        encoded_size = math.ceil(os.path.getsize(abs_path) / 3) * 4
        if encoded_size > _INLINE_VIDEO_MAX_BYTES:
            raise ValueError(
                f"video too large for inline upload: {encoded_size} bytes once base64-encoded "
                f"(limit {_INLINE_VIDEO_MAX_BYTES}); set video_frame_fallback: true or configure object storage"
            )
        with open(abs_path, "rb") as f:
            return "data:video/mp4;base64," + base64.b64encode(f.read()).decode("utf-8")

    logging.info("Uploading local video to object storage for VLM analysis: %s", abs_path)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    filename = f"judger_{ts}_{os.path.basename(abs_path)}"
    url = upload_file(abs_path, get_upload_dir("judger_video"), filename)

    _video_url_cache[abs_path] = url
    logging.info("Video uploaded to object storage: %s -> %s", abs_path, url)
    return url
