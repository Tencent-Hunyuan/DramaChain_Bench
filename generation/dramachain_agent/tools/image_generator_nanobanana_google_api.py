# -*- coding: utf-8 -*-
"""
Image generator for Gemini native image models ("Nano Banana") via the Gemini API (google-genai SDK).

https://ai.google.dev/gemini-api/docs/image-generation

- 调用 ``client.aio.models.generate_content``，``response_modalities=["IMAGE"]``，
  画面比例经 ``image_config.aspect_ratio`` 下发
- 参考图（本地路径）以原始字节 + 实际 MIME 作为 inline part 放在 prompt 之前
- API Key 从环境变量 ``api_key_env``（默认 ``GEMINI_API_KEY``）读取
- Gemini 3 图像模型带思考过程，响应里 ``thought`` 部分是草稿，只取最后一张非 thought 图片
"""

import base64
import io
import logging
import os
from typing import List, NoReturn, Optional

from google import genai
from google.genai import errors, types
from PIL import Image
from tenacity import retry, stop_after_attempt

from dramachain_agent.interfaces.image_output import ImageOutput
from dramachain_agent.utils.exceptions import (
    ContentModerationError,
    NonRetryableRequestError,
    ResourceExhaustedError,
    brief_moderation_text,
    is_moderation_message,
)
from dramachain_agent.utils.rate_limiter import RateLimiter
from dramachain_agent.utils.retry import after_func, make_wait_with_retry_after, retry_with_default_fallback

_MIME_EXT = {"image/png": "png", "image/jpeg": "jpg", "image/webp": "webp"}

# 这些结束原因表示输出被安全策略拦截（交上层改写 prompt 重投）。
_BLOCKED_FINISH_REASONS = frozenset({
    "SAFETY", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "IMAGE_SAFETY", "IMAGE_PROHIBITED_CONTENT",
})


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
        raise ContentModerationError(message=f"Gemini 内容审核拦截: {detail}", retry_after_seconds=10.0) from exc
    raise NonRetryableRequestError(f"Gemini API 请求非法: {detail}") from exc


def _enum_name(value) -> Optional[str]:
    if value is None:
        return None
    return getattr(value, "name", None) or str(value)


def _image_part(path: str) -> types.Part:
    """本地图片 → inline part；MIME 按文件内容判定（扩展名与内容可能不一致）。"""
    with open(path, "rb") as f:
        data = f.read()
    with Image.open(io.BytesIO(data)) as im:
        mime = im.get_format_mimetype() or "image/png"
    return types.Part.from_bytes(data=data, mime_type=mime)


def _parse_image_response(response: types.GenerateContentResponse) -> ImageOutput:
    block_reason = _enum_name(getattr(response.prompt_feedback, "block_reason", None))
    if block_reason:
        raise ContentModerationError(
            message=f"Gemini 拦截了 prompt（block_reason={block_reason}）", retry_after_seconds=10.0,
        )

    candidate = (response.candidates or [None])[0]
    finish_reason = _enum_name(getattr(candidate, "finish_reason", None))
    parts = (candidate.content.parts if candidate and candidate.content else None) or []
    image, text = None, ""
    for part in parts:
        if part.thought:
            continue
        blob = part.inline_data
        if blob is not None and blob.data and (blob.mime_type or "").startswith("image/"):
            image = blob
        elif part.text:
            text += part.text

    if image is not None:
        return ImageOutput(
            fmt="b64", ext=_MIME_EXT.get(image.mime_type, "png"),
            data=base64.b64encode(image.data).decode("ascii"),
        )
    if finish_reason in _BLOCKED_FINISH_REASONS:
        raise ContentModerationError(
            message=f"Gemini 输出被安全策略拦截（finish_reason={finish_reason}）: {brief_moderation_text(text)}",
            retry_after_seconds=10.0,
        )
    logging.error("No image generated (finish_reason=%s). The response text is: %s", finish_reason, text)
    raise ValueError(f"No image generated (finish_reason={finish_reason}): {text[:300]}")


class ImageGeneratorNanobananaGoogleAPI:
    """Gemini 原生图像生成（Nano Banana 系列）。

    暴露与其余 image generator 一致的
    ``generate_single_image(prompt, reference_image_paths=[], aspect_ratio="16:9", **kwargs) -> ImageOutput``
    接口，可被 pipeline 无缝替换。SDK 客户端在每次调用时创建：缺密钥时构造阶段只告警，
    web 仍可列出组件。
    """

    DEFAULT_MODEL = "gemini-3.1-flash-image"

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        api_key_env: str = "GEMINI_API_KEY",
        rate_limiter: Optional[RateLimiter] = None,
        **_ignored,
    ):
        self.model = model or self.DEFAULT_MODEL
        self.api_key_env = api_key_env
        self.api_key = os.environ.get(api_key_env, "")
        self.rate_limiter = rate_limiter

        if not self.api_key:
            logging.warning(
                "ImageGeneratorNanobananaGoogleAPI: 环境变量 %s 未设置，调用会鉴权失败。", api_key_env
            )

    async def generate_single_image(
        self,
        prompt: str,
        reference_image_paths: List[str] = [],
        aspect_ratio: Optional[str] = "16:9",
        **kwargs,
    ) -> ImageOutput:
        """
            aspect_ratio: 输出画面比例（如 "16:9" / "9:16" / "1:1"）；其它模型的参数（size 等）忽略。
        """
        if not self.api_key:
            raise NonRetryableRequestError(f"环境变量 {self.api_key_env} 未设置，无法调用 Gemini API")

        contents = [_image_part(p) for p in reference_image_paths or []] + [prompt]
        config = types.GenerateContentConfig(
            response_modalities=["IMAGE"],
            image_config=types.ImageConfig(aspect_ratio=aspect_ratio) if aspect_ratio else None,
        )
        logging.info("Calling %s to generate image (%d reference images)...", self.model, len(contents) - 1)
        return await self._generate(contents, config)

    @retry(stop=stop_after_attempt(10), wait=make_wait_with_retry_after(),
           retry=retry_with_default_fallback(), after=after_func, reraise=True)
    async def _generate(self, contents: list, config: types.GenerateContentConfig) -> ImageOutput:
        if self.rate_limiter:
            await self.rate_limiter.acquire()
        client = genai.Client(api_key=self.api_key)
        async with client.aio as aio:
            try:
                response = await aio.models.generate_content(model=self.model, contents=contents, config=config)
            except errors.APIError as e:
                _raise_for_api_error(e, self.api_key_env)
        return _parse_image_response(response)
