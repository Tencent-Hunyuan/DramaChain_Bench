# -*- coding: utf-8 -*-
"""
Video generator for Veo via the Gemini API (google-genai SDK, async client).

https://ai.google.dev/gemini-api/docs/veo

支持的模式（``mode``；为 None 时按参考图数量推断：0 → t2v、1 → ff2v、2 → flf2v）：
- t2v      : 文生视频
- ff2v     : 首帧生视频，首帧作为 ``image``
- flf2v    : 首尾帧生视频，``image`` + ``config.last_frame``
- refimg2v : 参考图生视频，最多 3 张 ``asset`` 参考图（``config.reference_images``）

协议约束（客户端侧处理）：
- 时长 4 / 6 / 8 秒；参考图模式与 1080p / 4k 只支持 8 秒，这些情况下入口改为 8
- Gemini API 下始终生成音频；SDK 对 generate_audio / seed 等字段直接抛 ValueError，故不下发
- 生成是长时操作：提交后按 ``poll_interval`` 轮询 ``operations.get``，超过 ``api_timeout`` 抛
  TimeoutError；结果视频经 ``files.download`` 取回字节（服务端只保留 2 天）
"""

import asyncio
import io
import logging
import os
import time
from typing import List, Literal, NoReturn, Optional

from google import genai
from google.genai import errors, types
from PIL import Image
from tenacity import retry, stop_after_attempt

from dramachain_agent.interfaces.video_output import VideoOutput
from dramachain_agent.utils.exceptions import (
    ContentModerationError,
    NonRetryableRequestError,
    ResourceExhaustedError,
    SuspectedModerationError,
    brief_moderation_text,
    is_moderation_message,
)
from dramachain_agent.utils.rate_limiter import RateLimiter
from dramachain_agent.utils.retry import after_func, make_wait_with_retry_after, retry_with_default_fallback

VideoMode = Literal["t2v", "ff2v", "flf2v", "refimg2v"]

# 轮询超时时服务端任务可能仍在生成，重新提交会重复生成同一段视频，故不重试。
_NON_RETRYABLE_TYPES = (NonRetryableRequestError, asyncio.CancelledError, SuspectedModerationError, TimeoutError)


def _raise_for_api_error(exc: errors.APIError, api_key_env: str) -> NoReturn:
    """把 google-genai 抛出的 HTTP 错误映射为项目统一异常（驱动重试 / 改写过审）。"""
    code = exc.code or 0
    message = str(exc.message or exc)
    detail = f"HTTP {code} {exc.status or ''}: {brief_moderation_text(message)}"
    if code == 429:
        raise ResourceExhaustedError(message=f"Gemini API 限流: {detail}", retry_after_seconds=30.0) from exc
    if code >= 500:
        raise ResourceExhaustedError(message=f"Gemini API 服务异常: {detail}", retry_after_seconds=15.0) from exc
    # 无效 API Key 在 Gemini API 返回 400 INVALID_ARGUMENT（API_KEY_INVALID）。
    if code in (401, 403) or "api key" in message.lower():
        raise NonRetryableRequestError(f"Gemini API 鉴权失败（检查环境变量 {api_key_env}）: {detail}") from exc
    if is_moderation_message(message):
        raise ContentModerationError(message=f"Veo 内容审核拦截: {detail}", retry_after_seconds=10.0) from exc
    raise NonRetryableRequestError(f"Gemini API 请求非法: {detail}") from exc


def _load_image(path: str) -> types.Image:
    """本地图片 → types.Image；MIME 按文件内容判定（扩展名与内容可能不一致）。"""
    with open(path, "rb") as f:
        data = f.read()
    with Image.open(io.BytesIO(data)) as im:
        mime = im.get_format_mimetype() or "image/png"
    return types.Image(image_bytes=data, mime_type=mime)


class VideoGeneratorVeoGoogleAPI:
    """Veo 视频生成器（Gemini API，默认模型 Veo 3.1）。

    对外暴露与其它视频 generator 一致的
    ``generate_single_video(prompt, reference_image_paths=[], mode=..., **params) -> VideoOutput``
    接口，可被 pipeline 无缝替换。SDK 客户端在每次调用时创建：缺密钥时构造阶段只告警，
    web 仍可列出组件。
    """

    DEFAULT_MODEL = "veo-3.1-generate-preview"
    MAX_REFERENCE_IMAGES = 3

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        api_key_env: str = "GEMINI_API_KEY",
        poll_interval: float = 10.0,
        api_timeout: int = 1800,
        rate_limiter: Optional[RateLimiter] = None,
        **_ignored,
    ):
        self.model = model or self.DEFAULT_MODEL
        self.api_key_env = api_key_env
        self.api_key = os.environ.get(api_key_env, "")
        self.poll_interval = float(poll_interval)
        self.api_timeout = int(api_timeout)
        self.rate_limiter = rate_limiter

        if not self.api_key:
            logging.warning(
                "VideoGeneratorVeoGoogleAPI: 环境变量 %s 未设置，调用会鉴权失败。", api_key_env
            )

    async def generate_single_video(
        self,
        prompt: str,
        reference_image_paths: List[str] = [],
        mode: Optional[VideoMode] = None,
        aspect_ratio: str = "16:9",
        resolution: str = "720p",
        duration_seconds: int = 8,
        generate_audio: Optional[bool] = None,
        negative_prompt: Optional[str] = None,
        **kwargs,
    ) -> VideoOutput:
        """生成单个视频（Veo / Gemini API）。

        Args:
            prompt: 文本提示词（可含音频提示）
            reference_image_paths: 本地参考图路径列表
            mode: "t2v" / "ff2v" / "flf2v" / "refimg2v"；None 时按图片数量推断（最多 2 张）
            aspect_ratio: "16:9" / "9:16"
            resolution: "720p" / "1080p" / "4k"
            duration_seconds: 4 / 6 / 8
            generate_audio: Gemini API 下 Veo 始终生成音频，该参数不下发
            negative_prompt: 不希望出现的内容
        """
        refs = list(reference_image_paths or [])
        if mode is None:
            if len(refs) > 2:
                raise ValueError(
                    f"收到 {len(refs)} 张参考图，无法推断模式；参考图生视频请显式传 mode='refimg2v'"
                    f"（最多 {self.MAX_REFERENCE_IMAGES} 张）"
                )
            mode = ("t2v", "ff2v", "flf2v")[len(refs)]
            logging.info("未指定 mode，按参考图数量(%d)推断为 %s", len(refs), mode)

        if mode == "t2v":
            if refs:
                logging.warning("t2v 模式不需要参考图片，忽略 %d 张图片", len(refs))
                refs = []
        elif mode == "ff2v":
            if not refs:
                raise ValueError("ff2v 模式需要 1 张参考图片（首帧）")
            if len(refs) > 1:
                logging.warning("ff2v 仅取第 1 张作首帧，收到 %d 张", len(refs))
                refs = refs[:1]
        elif mode == "flf2v":
            if len(refs) < 2:
                raise ValueError("flf2v 模式需要 2 张参考图片（首帧 + 尾帧）")
            if len(refs) > 2:
                logging.warning("flf2v 仅取前 2 张作首尾帧，收到 %d 张", len(refs))
                refs = refs[:2]
        elif mode == "refimg2v":
            if not refs:
                raise ValueError("refimg2v 模式需要至少 1 张参考图片")
            if len(refs) > self.MAX_REFERENCE_IMAGES:
                raise ValueError(f"Veo 参考图最多 {self.MAX_REFERENCE_IMAGES} 张，收到 {len(refs)} 张")
        else:
            raise ValueError(f"不支持的视频生成模式: {mode}，可选值: t2v / ff2v / flf2v / refimg2v")

        if not self.api_key:
            raise NonRetryableRequestError(f"环境变量 {self.api_key_env} 未设置，无法调用 Gemini API")

        duration = int(duration_seconds or 8)
        if duration != 8 and (mode == "refimg2v" or str(resolution).lower() in ("1080p", "4k")):
            logging.warning("Veo %s / %s 只支持 8 秒，duration_seconds %s → 8", mode, resolution, duration)
            duration = 8
        if generate_audio is not None:
            logging.debug("Veo 在 Gemini API 下始终生成音频，忽略 generate_audio=%s", generate_audio)

        images = [_load_image(p) for p in refs]
        config_params = {"aspect_ratio": aspect_ratio, "resolution": resolution, "duration_seconds": duration}
        if negative_prompt:
            config_params["negative_prompt"] = negative_prompt
        first_image = images[0] if mode in ("ff2v", "flf2v") else None
        if mode == "flf2v":
            config_params["last_frame"] = images[1]
        elif mode == "refimg2v":
            config_params["reference_images"] = [
                types.VideoGenerationReferenceImage(image=img, reference_type="asset") for img in images
            ]

        logging.info(
            "Calling %s (%s) to generate video: duration=%ss ratio=%s resolution=%s refs=%d",
            self.model, mode, duration, aspect_ratio, resolution, len(images),
        )
        return await self._generate(prompt, first_image, types.GenerateVideosConfig(**config_params))

    @retry(stop=stop_after_attempt(10), wait=make_wait_with_retry_after(),
           retry=retry_with_default_fallback(non_retryable_types=_NON_RETRYABLE_TYPES),
           after=after_func, reraise=True)
    async def _generate(
        self, prompt: str, image: Optional[types.Image], config: types.GenerateVideosConfig,
    ) -> VideoOutput:
        if self.rate_limiter:
            await self.rate_limiter.acquire()
        client = genai.Client(api_key=self.api_key)
        async with client.aio as aio:
            try:
                operation = await aio.models.generate_videos(
                    model=self.model, prompt=prompt, image=image, config=config,
                )
            except errors.APIError as e:
                _raise_for_api_error(e, self.api_key_env)

            deadline = time.monotonic() + self.api_timeout
            while not operation.done:
                if time.monotonic() > deadline:
                    raise TimeoutError(f"Veo generation timed out after {self.api_timeout}s")
                await asyncio.sleep(self.poll_interval)
                try:
                    operation = await aio.operations.get(operation)
                except errors.APIError as e:
                    if e.code == 429 or (e.code or 0) >= 500:
                        logging.warning("Veo 轮询暂时失败，继续轮询: %s", e)
                        continue
                    _raise_for_api_error(e, self.api_key_env)

            if operation.error:
                message = str(operation.error.get("message") or operation.error)
                if is_moderation_message(message):
                    raise ContentModerationError(
                        message=f"Veo 内容审核拦截: {brief_moderation_text(message)}", retry_after_seconds=10.0,
                    )
                raise RuntimeError(f"Veo generation failed: {operation.error}")

            response = operation.response
            videos = getattr(response, "generated_videos", None) or []
            if not videos:
                reasons = getattr(response, "rai_media_filtered_reasons", None) or []
                if getattr(response, "rai_media_filtered_count", None) or reasons:
                    raise ContentModerationError(
                        message=f"Veo 结果被安全过滤: {brief_moderation_text('; '.join(reasons))}",
                        retry_after_seconds=10.0,
                    )
                raise RuntimeError("Veo generation finished without a video")

            data = await aio.files.download(file=videos[0].video)
        return VideoOutput(fmt="bytes", ext="mp4", data=data)
