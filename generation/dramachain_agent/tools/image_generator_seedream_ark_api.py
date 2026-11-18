# -*- coding: utf-8 -*-
"""
Image generator for Doubao Seedream via 火山方舟（Volcengine Ark）官方图片生成 API（同步返回）。

- 端点：``POST {base_url}/api/v3/images/generations``；base_url 只填域名，默认华北 2（北京）
  ``https://ark.cn-beijing.volces.com``
- 鉴权：``Authorization: Bearer <API Key>``，API Key 从环境变量 ``api_key_env``（默认 ``ARK_API_KEY``）读取
- 请求体：``{model, prompt, image(可选 str/list[str]), size, output_format, watermark, response_format}``
- 响应体：``{model, created, data: [{url | b64_json, size, output_format}], usage}``

文生图 / 单图生图 / 多图融合共用同一端点，只由 ``image`` 字段区分。
"""

import asyncio
import logging
import os
from typing import Any, Dict, List, Optional

import aiohttp
from tenacity import retry, stop_after_attempt

from dramachain_agent.interfaces.image_output import ImageOutput
from dramachain_agent.utils.exceptions import (
    ContentModerationError,
    NonRetryableRequestError,
    ResourceExhaustedError,
    brief_moderation_text,
    is_moderation_message,
)
from dramachain_agent.utils.image import resolve_image_ref_to_url
from dramachain_agent.utils.retry import after_func, make_wait_with_retry_after, retry_with_default_fallback

_MIME_EXT = {"jpeg": "jpg", "jpg": "jpg", "png": "png"}

# 模型未开通 / 推理接入点或模型不存在 / 免费额度用尽：需要在方舟控制台处理，重试不会恢复。
_MODEL_UNAVAILABLE_CODES = frozenset({
    "ModelNotOpen",
    "InvalidEndpointOrModel.NotFound",
    "InvalidEndpoint.NotFound",
    "QuotaExceeded",
})


def _normalize_base_url(base_url: str) -> str:
    if not base_url.startswith(("http://", "https://")):
        base_url = f"https://{base_url}"
    return base_url.rstrip("/")


class ImageGeneratorSeedreamArkAPI:
    """豆包 Seedream 图像生成器（火山方舟官方 API，默认模型 Seedream 5.0 Pro）。

    暴露与其余 image generator 一致的
    ``generate_single_image(prompt, reference_image_paths=[], **params) -> ImageOutput``
    接口，可被 pipeline 无缝替换。

    - reference_image_paths 为空 → 文生图 (t2i)
    - 单张 → image 传字符串（单图生图）
    - 多张 → image 传字符串数组（多图融合）

    参考图经 resolve_image_ref_to_url 解析：配置了对象存储时上传换公网 URL，否则内联 base64 data URI
    （两种形式 Ark 都接受）。
    """

    DEFAULT_MODEL = "doubao-seedream-5-0-pro-260628"
    # Seedream 5.0 Pro 每次请求最多 10 张参考图，超出返回 400 InvalidParameter。超过上限时在入口
    # 预截断（保留前 N 张：装配顺序为 scene 锚点 + 主要角色在前），避免整次请求失败。
    MAX_REF_IMAGES = 10

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        base_url: str = "https://ark.cn-beijing.volces.com",
        api_key_env: str = "ARK_API_KEY",
        api_timeout: int = 3600,
        max_retries: int = 10,
        retry_delay: float = 1.0,
        rate_limiter=None,
        max_concurrent_requests: int = 1,
        **_ignored,
    ):
        self.model = model or self.DEFAULT_MODEL
        self.base_url = _normalize_base_url(base_url)
        self.api_key_env = api_key_env
        self.api_key = os.environ.get(api_key_env, "")
        self.api_timeout = int(api_timeout)
        self.max_retries = int(max_retries)
        self.retry_delay = float(retry_delay)
        self.rate_limiter = rate_limiter

        self._url = self.base_url + "/api/v3/images/generations"
        self._concurrency_semaphore = None
        try:
            if max_concurrent_requests and int(max_concurrent_requests) > 0:
                self._concurrency_semaphore = asyncio.Semaphore(int(max_concurrent_requests))
        except Exception:
            self._concurrency_semaphore = None

        if not self.api_key:
            logging.warning(
                "ImageGeneratorSeedreamArkAPI: 环境变量 %s 未设置，调用会鉴权失败。", api_key_env
            )
        logging.info(
            "ImageGeneratorSeedreamArkAPI 初始化：model=%s base_url=%s", self.model, self.base_url,
        )

    @staticmethod
    def _parse_answer(item: Dict[str, Any]) -> ImageOutput:
        out_fmt = str(item.get("output_format") or "png").lower()
        ext = _MIME_EXT.get(out_fmt, "png")
        url = item.get("url")
        if isinstance(url, str) and url.strip():
            return ImageOutput(fmt="url", ext=ext, data=url.strip())
        b64 = item.get("b64_json")
        if isinstance(b64, str) and b64.strip():
            return ImageOutput(fmt="b64", ext=ext, data=b64.strip())
        raise ValueError(f"响应 data 项缺少 url / b64_json: {str(item)[:200]}")

    @retry(stop=stop_after_attempt(50), wait=make_wait_with_retry_after(),
           retry=retry_with_default_fallback(
               high_limit_types=(ResourceExhaustedError, aiohttp.ClientError, asyncio.TimeoutError, TimeoutError),
           ),
           after=after_func, reraise=True)
    async def generate_single_image(
        self,
        prompt: str,
        reference_image_paths: Optional[List[str]] = None,
        size: Optional[str] = None,
        response_format: str = "url",
        watermark: Optional[bool] = None,
        output_format: Optional[str] = None,
        sequential_image_generation: str = "disabled",
        max_images: int = 1,
        params: Optional[Dict[str, Any]] = None,
        timeout: Optional[int] = None,
        **kwargs,
    ) -> ImageOutput:
        reference_image_paths = reference_image_paths or []
        if len(reference_image_paths) > self.MAX_REF_IMAGES:
            logging.warning(
                "Seedream 最多取前 %d 张参考图（收到 %d 张）",
                self.MAX_REF_IMAGES, len(reference_image_paths),
            )
            reference_image_paths = reference_image_paths[: self.MAX_REF_IMAGES]

        body: Dict[str, Any] = {"model": self.model, "prompt": prompt, "response_format": response_format}
        if size is not None:
            body["size"] = size
        if watermark is not None:
            body["watermark"] = watermark
        if output_format is not None:
            body["output_format"] = output_format

        use_ref = bool(reference_image_paths)
        if use_ref:
            try:
                ref_urls = [resolve_image_ref_to_url(p) for p in reference_image_paths]
            except Exception as e:
                raise NonRetryableRequestError(f"参考图解析失败: {e}") from e
            # 单张传字符串，多张传数组。
            body["image"] = ref_urls[0] if len(ref_urls) == 1 else ref_urls

        # params 覆盖（优先级最高），其余 kwargs 原样并入请求体（过滤 pipeline 通用但对本模型无效的 key）。
        if params:
            body.update(params)
        _skip = ("aspect_ratio", "image_size", "candidate_count", "n",
                 "sequential_image_generation", "sequential_image_generation_options")
        body.update({k: v for k, v in kwargs.items() if k not in _skip and v is not None})

        client_timeout = int(timeout or self.api_timeout)
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"}

        logging.info(
            "Seedream [%s] model=%s ref_images=%d size=%s",
            "ref2i" if use_ref else "t2i", self.model, len(reference_image_paths), body.get("size"),
        )

        if self.rate_limiter:
            await self.rate_limiter.acquire()
        sem = self._concurrency_semaphore
        if sem:
            await sem.acquire()
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    self._url, json=body, headers=headers,
                    timeout=aiohttp.ClientTimeout(total=client_timeout),
                ) as resp:
                    try:
                        payload = await resp.json()
                    except Exception:
                        text = await resp.text()
                        payload = {"_raw": text}

                    if resp.status >= 400:
                        self._raise_for_error(resp.status, payload)

                    data = payload.get("data") if isinstance(payload, dict) else None
                    if isinstance(data, list) and data:
                        return self._parse_answer(data[0])

                    # 200 但无 data：按疑似审核静默拦截处理，交上层改写 prompt 重投。
                    msg = str(payload)
                    if is_moderation_message(msg):
                        raise ContentModerationError(
                            message=f"内容审核拦截（可重试）: {brief_moderation_text(msg)}",
                            retry_after_seconds=10.0,
                        )
                    raise ValueError(f"响应中没有图片数据: {msg[:300]}")
        finally:
            if sem:
                try:
                    sem.release()
                except Exception:
                    pass

    def _raise_for_error(self, status: int, payload: Any) -> None:
        err = payload.get("error") if isinstance(payload, dict) else None
        code = str((err or {}).get("code") or (payload.get("code") if isinstance(payload, dict) else "") or "")
        message = str((err or {}).get("message") or (payload.get("msg") if isinstance(payload, dict) else "") or payload)
        detail = f"HTTP {status} code={code}: {brief_moderation_text(message)}"

        # 鉴权 / 权限（密钥缺失或错误、欠费、无权访问），重试不会恢复。
        if status in (401, 403):
            raise NonRetryableRequestError(
                f"Seedream 鉴权失败（检查环境变量 {self.api_key_env}，并确认已开通模型且无欠费）: {detail}"
            )
        if status == 404 or code in _MODEL_UNAVAILABLE_CODES:
            raise NonRetryableRequestError(
                f"Seedream 模型不可用：请在方舟控制台开通 {self.model}，并确认 base_url 只填域名"
                f"（不含 /api/v3）: {detail}"
            )
        # 输入/输出侧内容安全审核 → 交上层最小改写 prompt 后重投。
        if "SensitiveContentDetected" in code or is_moderation_message(message) or is_moderation_message(code):
            raise ContentModerationError(message=f"内容审核拦截（{detail}）", retry_after_seconds=10.0)
        if code.startswith(("InvalidParameter", "MissingParameter")):
            raise NonRetryableRequestError(f"Seedream 请求参数错误: {detail}")
        # 限流 / 服务过载 / 服务端内部错误 → 退避重试。
        if status == 429:
            raise ResourceExhaustedError(message=f"上游限流: {detail}", retry_after_seconds=10.0)
        if status >= 500:
            raise ResourceExhaustedError(message=f"上游服务异常: {detail}", retry_after_seconds=15.0)
        raise Exception(f"Seedream 请求失败: {detail}")
