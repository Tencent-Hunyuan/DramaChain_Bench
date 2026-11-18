# -*- coding: utf-8 -*-
"""
Image generator for OpenAI GPT Image models via the official Images API.

按有无参考图分流到两个官方端点，请求体 / 响应体均为 Images API 原生 JSON 结构：
- 无参考图 → ``POST {base_url}/images/generations``（文生图）
- 有参考图 → ``POST {base_url}/images/edits``（JSON 请求体：``images[].image_url``，可选 ``mask``）

鉴权：``Authorization: Bearer <API Key>``，API Key 从环境变量 ``api_key_env``（默认 ``OPENAI_API_KEY``）读取。
GPT Image 模型固定返回 base64（``data[].b64_json``），不支持 ``response_format`` / URL 返回。

客户端侧兜住的协议约束：
  1. 每次请求最多 16 张输入图，超出部分在入口截断，见 MAX_REF_IMAGES。
  2. 自定义 size 须同时满足：宽高均为 16 的倍数、宽高比在 1:3 ~ 3:1 之间、单边不超过 3840、
     总像素在 655,360 ~ 8,294,400 之间；任一不满足即 400，故入口做归一化，见 _normalize_size。
  3. prompt 上限 32,000 字符。
"""

import asyncio
import base64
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
from dramachain_agent.utils.image import image_path_to_b64
from dramachain_agent.utils.retry import after_func, make_wait_with_retry_after, retry_with_default_fallback

_MIME_EXT = {"png": "png", "jpeg": "jpg", "jpg": "jpg", "webp": "webp"}

# 自定义 size 的约束（任一不满足即 400）。
_SIZE_STEP = 16                 # 宽高都必须被 16 整除
_SIZE_MIN_PIXELS = 655_360      # 总像素下限
_SIZE_MAX_PIXELS = 8_294_400    # 总像素上限
_SIZE_MAX_EDGE = 3840           # 单边上限
_SIZE_MAX_RATIO = 3.0           # 宽高比须在 1:3 ~ 3:1 之间

# prompt 长度上限（超出返回 400）
_PROMPT_MAX_CHARS = 32_000


def _normalize_base_url(base_url: str) -> str:
    if not base_url.startswith(("http://", "https://")):
        base_url = f"https://{base_url}"
    return base_url.rstrip("/")


class ImageGeneratorOpenAIAPI:
    """OpenAI GPT Image 图像生成器（官方 Images API）。

    暴露与其余 image generator 一致的
    ``generate_single_image(prompt, reference_image_paths=[], ...) -> ImageOutput``
    接口，可被 pipeline 无缝替换。

    - 无参考图 → /images/generations（文生图）
    - 有参考图 → /images/edits（图生图 / 多图参考 / 蒙版局部重绘）
    """

    DEFAULT_MODEL = "gpt-image-2"

    # Images API 每次请求最多接受 16 张输入图。
    MAX_REF_IMAGES = 16

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        base_url: str = "https://api.openai.com/v1",
        api_key_env: str = "OPENAI_API_KEY",
        api_timeout: int = 900,
        max_ref_images: Optional[int] = None,
        max_retries: int = 10,
        retry_delay: float = 1.0,
        rate_limiter=None,
        max_concurrent_requests: int = 4,
        **_ignored,
    ):
        self.model = model or self.DEFAULT_MODEL
        self.base_url = _normalize_base_url(base_url)
        self.api_key_env = api_key_env
        self.api_key = os.environ.get(api_key_env, "")
        self.api_timeout = int(api_timeout)
        self.max_ref_images = int(max_ref_images) if max_ref_images else self.MAX_REF_IMAGES
        self.max_retries = int(max_retries)
        self.retry_delay = float(retry_delay)
        self.rate_limiter = rate_limiter

        self._url_generations = self.base_url + "/images/generations"
        self._url_edits = self.base_url + "/images/edits"

        self._concurrency_semaphore: Optional[asyncio.Semaphore] = None
        try:
            if max_concurrent_requests and int(max_concurrent_requests) > 0:
                self._concurrency_semaphore = asyncio.Semaphore(int(max_concurrent_requests))
        except Exception:
            self._concurrency_semaphore = None

        if not self.api_key:
            logging.warning(
                "ImageGeneratorOpenAIAPI: 环境变量 %s 未设置，调用会鉴权失败。", api_key_env
            )
        logging.info(
            "ImageGeneratorOpenAIAPI 初始化：model=%s base_url=%s max_ref_images=%d",
            self.model, self.base_url, self.max_ref_images,
        )

    # ── size 归一化 ───────────────────────────────────────────────────────────

    @staticmethod
    def _normalize_size(size: Optional[str]) -> Optional[str]:
        """把任意 ``宽x高`` 归一到同时满足 5 条约束的合法值；``auto``/None 返回 None。

        不合法就直接下发的话是确定性 400，而 pipeline 里的尺寸来自各组件 YAML 与
        camera_image_generator，未必按本模型的约束挑过（例如常用的 1600x900，900 不是
        16 的倍数；512x512 / 768x768 则是总像素不足）。这里按「保比例、贴近原值」的原则
        修正并在改动时打日志，避免整条链路被参数细节打断。
        """
        if not size:
            return None
        s = str(size).strip().lower()
        if s in ("auto", ""):
            return None
        for sep in ("x", "*", "×"):
            if sep in s:
                a, _, b = s.partition(sep)
                try:
                    w, h = int(float(a)), int(float(b))
                except ValueError:
                    logging.warning("GPT Image 无法解析 size=%r，改为由模型自选", size)
                    return None
                break
        else:
            logging.warning("GPT Image 无法解析 size=%r，改为由模型自选", size)
            return None
        if w <= 0 or h <= 0:
            return None

        ow, oh = w, h
        # 1) 宽高比夹到 1:3 ~ 3:1
        if w > h * _SIZE_MAX_RATIO:
            w = h * _SIZE_MAX_RATIO
        elif h > w * _SIZE_MAX_RATIO:
            h = w * _SIZE_MAX_RATIO
        # 2) 单边上限
        scale = min(1.0, _SIZE_MAX_EDGE / max(w, h))
        # 3) 总像素上下限（面积按 scale^2 变化）
        area = w * h * scale * scale
        if area > _SIZE_MAX_PIXELS:
            scale *= (_SIZE_MAX_PIXELS / area) ** 0.5
        elif area < _SIZE_MIN_PIXELS:
            scale *= (_SIZE_MIN_PIXELS / area) ** 0.5
            scale = min(scale, _SIZE_MAX_EDGE / max(w, h))
        w, h = w * scale, h * scale

        # 4) 对齐到 16 的倍数（向上取整更容易同时满足像素下限）
        def _snap(v: float) -> int:
            return max(_SIZE_STEP, int(-(-v // _SIZE_STEP)) * _SIZE_STEP)

        w, h = _snap(w), _snap(h)
        # 5) 收尾：对齐引入的偏移可能把面积推出边界，按 16 步长逐格修正
        for _ in range(64):
            if w * h > _SIZE_MAX_PIXELS or max(w, h) > _SIZE_MAX_EDGE:
                if w >= h:
                    w -= _SIZE_STEP
                else:
                    h -= _SIZE_STEP
            elif w * h < _SIZE_MIN_PIXELS:
                if w <= h:
                    w += _SIZE_STEP
                else:
                    h += _SIZE_STEP
            else:
                break

        out = f"{w}x{h}"
        if (w, h) != (ow, oh):
            logging.info("GPT Image size %sx%s → %s（对齐 16 倍数 / 像素与比例约束）", ow, oh, out)
        return out

    # ── 参考图 ────────────────────────────────────────────────────────────────

    @staticmethod
    async def _to_data_url(ref: str) -> str:
        """参考图统一转 base64 data URL。

        images[].image_url 同时接受公网 URL 与 data URL；这里一律内联（远端 URL 先下载），
        请求不依赖 API 侧回源拉取第三方地址。
        """
        if ref.startswith("data:"):
            return ref
        if ref.startswith(("http://", "https://")):
            async with aiohttp.ClientSession() as session:
                async with session.get(ref, timeout=aiohttp.ClientTimeout(total=120)) as resp:
                    resp.raise_for_status()
                    raw = await resp.read()
            mime = resp.headers.get("Content-Type", "image/png").split(";")[0].strip() or "image/png"
            return f"data:{mime};base64," + base64.b64encode(raw).decode("ascii")
        return image_path_to_b64(ref, mime=True)

    # ── 请求体 ────────────────────────────────────────────────────────────────

    def _build_body(
        self,
        prompt: str,
        ref_data_urls: List[str],
        mask_data_url: Optional[str] = None,
        size: Optional[str] = None,
        quality: Optional[str] = None,
        output_format: Optional[str] = None,
        background: Optional[str] = None,
        moderation: Optional[str] = None,
        output_compression: Optional[int] = None,
        n: int = 1,
        params: Optional[Dict[str, Any]] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """组装 Images API 请求体（generations 与 edits 共用，差异只在 images/mask）。"""
        body: Dict[str, Any] = {"model": self.model, "prompt": prompt, "n": int(n)}

        norm_size = self._normalize_size(size)
        if norm_size:
            body["size"] = norm_size
        if quality:
            body["quality"] = quality
        if output_format:
            body["output_format"] = output_format
        if background:
            body["background"] = background
        if moderation:
            body["moderation"] = moderation
        if output_compression is not None:
            # output_compression 只对 jpeg / webp 生效；png 配 <100 是确定性 400，直接丢弃。
            if str(output_format or "png").lower() == "png" and int(output_compression) < 100:
                logging.warning("GPT Image output_format=png 不支持 output_compression<100，已忽略该参数")
            else:
                body["output_compression"] = int(output_compression)

        if ref_data_urls:
            body["images"] = [{"image_url": u} for u in ref_data_urls]
            if mask_data_url:
                body["mask"] = {"image_url": mask_data_url}

        if params:
            body.update(params)
        # pipeline 通用参数（aspect_ratio 等）与 GPT Image 不接受的参数（response_format /
        # style / input_fidelity 传了是确定性 400）一律过滤；确需下发时经 params 显式传入。
        _skip = ("aspect_ratio", "image_size", "candidate_count", "response_format",
                 "style", "input_fidelity", "watermark", "seed")
        body.update({k: v for k, v in (extra or {}).items() if k not in _skip and v is not None})
        return body

    # ── 请求 ──────────────────────────────────────────────────────────────────

    @retry(stop=stop_after_attempt(50), wait=make_wait_with_retry_after(),
           retry=retry_with_default_fallback(
               high_limit_types=(ResourceExhaustedError, aiohttp.ClientError,
                                 asyncio.TimeoutError, TimeoutError),
           ),
           after=after_func, reraise=True)
    async def generate_single_image(
        self,
        prompt: str,
        reference_image_paths: Optional[List[str]] = None,
        size: Optional[str] = None,
        quality: Optional[str] = None,
        output_format: Optional[str] = None,
        background: Optional[str] = None,
        moderation: Optional[str] = None,
        output_compression: Optional[int] = None,
        mask_image_path: Optional[str] = None,
        n: int = 1,
        params: Optional[Dict[str, Any]] = None,
        timeout: Optional[int] = None,
        **kwargs,
    ) -> ImageOutput:
        """生成单张图片（按有无参考图自动路由 generations / edits）。

        Args:
            prompt:                图像描述 / 编辑指令，上限 32,000 字符
            reference_image_paths: 参考图（URL / data URI / 本地路径）；非空即走 /images/edits，入口截断到 16 张
            size:                  ``宽x高`` 或 ``auto``；会被 _normalize_size 归一
            quality:               low / medium / high / auto（gpt-image-2.5 另有 xhigh / max）
            output_format:         png / jpeg / webp
            background:            transparent / opaque / auto；transparent 需配 png 或 webp
            moderation:            审核强度 low / auto
            output_compression:    压缩率 [0,100]，仅 jpeg / webp 生效
            mask_image_path:       蒙版（局部重绘）；作用于第一张参考图，须与其同尺寸且带 alpha 通道
            params:                额外请求体字段（优先级最高）
            timeout:               客户端读超时秒数
        """
        if prompt and len(prompt) > _PROMPT_MAX_CHARS:
            raise NonRetryableRequestError(
                f"GPT Image prompt 超长：{len(prompt)} > {_PROMPT_MAX_CHARS} 字符"
            )

        reference_image_paths = list(reference_image_paths or [])
        if len(reference_image_paths) > self.max_ref_images:
            logging.warning(
                "GPT Image 参考图上限 %d 张，收到 %d 张，只取前 %d 张（其余忽略）",
                self.max_ref_images, len(reference_image_paths), self.max_ref_images,
            )
            reference_image_paths = reference_image_paths[: self.max_ref_images]

        use_edit = bool(reference_image_paths)
        ref_data_urls = [await self._to_data_url(p) for p in reference_image_paths]
        mask_data_url = await self._to_data_url(mask_image_path) if (use_edit and mask_image_path) else None

        body = self._build_body(
            prompt=prompt, ref_data_urls=ref_data_urls, mask_data_url=mask_data_url,
            size=size, quality=quality, output_format=output_format, background=background,
            moderation=moderation, output_compression=output_compression, n=n,
            params=params, extra=kwargs,
        )

        client_timeout = int(timeout or self.api_timeout)
        url = self._url_edits if use_edit else self._url_generations
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"}

        logging.info(
            "GPT Image [%s] model=%s ref_images=%d size=%s quality=%s",
            "edit" if use_edit else "t2i", self.model, len(reference_image_paths),
            body.get("size"), body.get("quality"),
        )

        if self.rate_limiter:
            await self.rate_limiter.acquire()
        sem = self._concurrency_semaphore
        if sem:
            await sem.acquire()
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    url, json=body, headers=headers,
                    timeout=aiohttp.ClientTimeout(total=client_timeout),
                ) as resp:
                    try:
                        payload = await resp.json()
                    except Exception:
                        payload = {"_raw": await resp.text()}
                    if resp.status >= 400:
                        self._raise_for_error(resp.status, payload, resp.headers)
                    return self._parse_answer(payload)
        finally:
            if sem:
                try:
                    sem.release()
                except Exception:
                    pass

    # ── 响应 ──────────────────────────────────────────────────────────────────

    @staticmethod
    def _parse_answer(payload: Dict[str, Any]) -> ImageOutput:
        """取 data[0].b64_json（GPT Image 模型固定返回 base64）。"""
        data = payload.get("data") if isinstance(payload, dict) else None
        if isinstance(data, list) and data:
            b64 = (data[0] or {}).get("b64_json")
            if isinstance(b64, str) and b64.strip():
                out_fmt = str(payload.get("output_format") or "png").lower()
                return ImageOutput(fmt="b64", ext=_MIME_EXT.get(out_fmt, "png"), data=b64.strip())

        # 200 但没有图：按疑似审核静默拦截处理，交上层改写 prompt 重投。
        msg = str(payload)
        if is_moderation_message(msg):
            raise ContentModerationError(
                message=f"内容审核拦截（可重试）: {brief_moderation_text(msg)}",
                retry_after_seconds=10.0,
            )
        raise ValueError(f"响应中没有图片数据: {msg[:300]}")

    # ── 错误分档 ──────────────────────────────────────────────────────────────

    @staticmethod
    def _retry_after(headers) -> Optional[float]:
        try:
            v = headers.get("Retry-After") if headers else None
            return float(v) if v else None
        except (TypeError, ValueError):
            return None

    def _raise_for_error(self, status: int, payload: Any, headers=None) -> None:
        err = payload.get("error") if isinstance(payload, dict) else None
        err = err if isinstance(err, dict) else {}
        code = str(err.get("code") or (payload.get("code") if isinstance(payload, dict) else "") or "")
        etype = str(err.get("type") or (payload.get("type") if isinstance(payload, dict) else "") or "")
        message = str(err.get("message") or (payload.get("message") if isinstance(payload, dict) else "") or payload)
        detail = f"HTTP {status} code={code} type={etype}: {brief_moderation_text(message)}"

        # 鉴权 / 权限（密钥缺失或错误、组织无权使用该模型等），重试不会恢复。
        if status in (401, 403):
            raise NonRetryableRequestError(
                f"OpenAI Images API 鉴权失败（检查环境变量 {self.api_key_env} 与组织权限）: {detail}"
            )
        # 内容安全 → 交上层最小改写 prompt 后重投（与其余 generator 同口径）。
        if "moderation" in code.lower() or "safety" in code.lower() \
                or is_moderation_message(message) or is_moderation_message(code):
            raise ContentModerationError(message=f"内容审核拦截（{detail}）", retry_after_seconds=10.0)
        # 额度用尽不是瞬态限流，重试不会恢复。
        if code == "insufficient_quota" or etype == "insufficient_quota":
            raise NonRetryableRequestError(f"OpenAI API 额度不足（{detail}）")
        if status == 429:
            raise ResourceExhaustedError(
                message=f"上游限流（{detail}）",
                retry_after_seconds=self._retry_after(headers) or 10.0,
            )
        if status == 503 or "overloaded" in code.lower():
            raise ResourceExhaustedError(
                message=f"模型临时过载（{detail}）",
                retry_after_seconds=self._retry_after(headers) or 15.0,
            )
        if status in (502, 504):
            raise TimeoutError(f"上游暂时不可用（{detail}）")
        # 其余 4xx 都是请求本身的问题（参数非法、模型不存在等），重试无意义。
        if 400 <= status < 500:
            raise NonRetryableRequestError(f"GPT Image 请求非法（{detail}）")
        raise Exception(f"GPT Image 请求失败（{detail}）")
