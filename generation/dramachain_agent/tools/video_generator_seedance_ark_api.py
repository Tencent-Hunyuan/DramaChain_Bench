# -*- coding: utf-8 -*-
"""
Video Generator for Doubao Seedance via 火山方舟（Volcengine Ark）官方 API（异步任务：创建 → 轮询）。

支持的视频生成模式（通过 mode 参数指定，均走同一 endpoint，由 content[].role 判型）：
- t2v      : 文生视频，无参考图
- ff2v     : 首帧生视频，role=first_frame
- flf2v    : 首尾帧生视频，role=first_frame + role=last_frame
- refimg2v : 参考图生视频，role=reference_image（最多 30 张）

Seedance 2.5 的协议约束（client 侧统一处理）：
- 时长 4~30 秒，或 -1 由模型自动选择
- **不支持 camera_fixed**：传了创建期即 400，故其它模型遗留的 ``camerafixed``
  inference_param 在本 adapter 入口被吞掉、绝不下发
- 首帧 / 首尾帧任务的 ratio 只接受 ``adaptive``（输出比例跟随首帧图），传具体比例会在
  **创建阶段**直接 400；adapter 按 mode 自动改写，见 client.normalize_ratio
- 支持 return_last_frame（终态可同时返回尾帧图）、output_format（mp4 / mov）
- 默认生成有声视频（generate_audio）

⚠ 创建返回 HTTP 200 **不等于**生成成功：必须轮询到终态 status；且失败分两条路径
（创建期同步 4xx / 创建后异步 failed），错误体结构不同，见 client._extract_error。
"""

import asyncio
import logging
import os
from typing import Any, Dict, List, Literal, Optional

import aiohttp
from tenacity import retry, stop_after_attempt, wait_random_exponential

from dramachain_agent.interfaces.video_output import VideoOutput
from dramachain_agent.utils.exceptions import (
    ContentModerationError,
    NonRetryableRequestError,
    ResourceExhaustedError,
    brief_moderation_text,
    is_moderation_message,
)
from dramachain_agent.utils.rate_limiter import RateLimiter
from dramachain_agent.utils.retry import after_func, retry_with_default_fallback

from . import seedance_ark_client as ark

VideoMode = Literal["t2v", "ff2v", "flf2v", "refimg2v"]

_MODERATION_KEYWORDS = (
    "moderation_blocked", "safety_violations", "safety system",
    "content_policy", "content policy",
    "violate", "usage guidelines", "sensitive words",
    "responsible ai", "inappropriate",
    "nsfw", "harmful content", "rejected by",
    "copyright", "real person",
)

# 内容安全分两个时机，处理方式**相反**：
#
#   输入素材侧（创建期 400）：命中的是参考图/首帧本身 → 必须换素材，改提示词无效。
#   生成结果侧（异步 failed）：命中的是产出视频 → 改写提示词后重投才有意义。
#
# ⚠ 这两类必须映射到不同异常：若把输入素材侧也当作可重试的 ContentModerationError，
# 上层改写守卫会反复改 prompt 再投，而参考图一个字节都没变，只会连续被拒、空耗改写调用。
_SENSITIVE_INPUT_CODE_MARKERS = (
    "inputimagesensitivecontentdetected",
    "inputvideosensitivecontentdetected",
)
_SENSITIVE_OUTPUT_CODE_MARKERS = (
    "outputvideosensitivecontentdetected",
    "outputimagesensitivecontentdetected",
)

# 参数 / 素材 / 任务类型约束类错误：同一条请求稳定失败，重试无意义。
_NON_RETRYABLE_CODE_MARKERS = (
    "invalidparameter",
    "missingparameter",
    "resourcenotfound",
)

# 模型未开通 / 推理接入点或模型不存在：需要在方舟控制台处理，重试不会恢复。
_MODEL_UNAVAILABLE_CODE_MARKERS = (
    "modelnotopen",
    "invalidendpointormodel.notfound",
    "invalidendpoint.notfound",
)


class VideoGeneratorSeedanceArkAPI:
    """豆包 Seedance 视频生成器（火山方舟官方 API，默认模型 Seedance 2.5）。

    对外暴露与其它视频 generator 一致的
    ``generate_single_video(prompt, reference_image_paths=[], mode=..., **params) -> VideoOutput``
    接口，可被 pipeline 无缝替换。

    API Key 从环境变量 ``api_key_env``（默认 ``ARK_API_KEY``）读取；``base_url`` 默认
    华北 2（北京）地域 ``https://ark.cn-beijing.volces.com``。
    """

    DEFAULT_MODEL = "doubao-seedance-2-5-260628"
    # 单请求素材上限：最多 30 张图片（pipeline 侧另有 YAML max_reference_images cap）。
    MAX_REFERENCE_IMAGES = ark.MAX_REFERENCE_IMAGES

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        base_url: str = "https://ark.cn-beijing.volces.com",
        api_key_env: str = "ARK_API_KEY",
        t2v_model: Optional[str] = None,
        ff2v_model: Optional[str] = None,
        flf2v_model: Optional[str] = None,
        refimg2v_model: Optional[str] = None,
        max_retries: int = 10,
        retry_delay: float = 1.0,
        rate_limiter: Optional[RateLimiter] = None,
        max_concurrent_requests: Optional[int] = None,
        api_timeout: int = 3600,
        poll_interval: float = 15.0,
        submit_timeout: int = 120,
        query_timeout: int = 120,
        **_ignored,
    ):
        self.base_url = ark._normalize_base_url(base_url)
        self.api_key_env = api_key_env
        self.api_key = os.environ.get(api_key_env, "")
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.api_timeout = int(api_timeout)
        self.poll_interval = max(2.0, float(poll_interval))
        self.submit_timeout = int(submit_timeout)
        self.query_timeout = int(query_timeout)

        # 四种模式共用同一个 model ID；*_model 形参保留给需要按模式换模型的配置。
        fallback = model or self.DEFAULT_MODEL
        self.t2v_model = t2v_model or fallback
        self.ff2v_model = ff2v_model or fallback
        self.flf2v_model = flf2v_model or fallback
        self.refimg2v_model = refimg2v_model or fallback

        self.rate_limiter = rate_limiter
        self._concurrency_semaphore: Optional[asyncio.Semaphore] = None
        try:
            if max_concurrent_requests is not None and int(max_concurrent_requests) > 0:
                self._concurrency_semaphore = asyncio.Semaphore(int(max_concurrent_requests))
        except Exception:
            self._concurrency_semaphore = None

        if not self.api_key:
            logging.warning(
                "VideoGeneratorSeedanceArkAPI: 环境变量 %s 未设置，调用会鉴权失败。", api_key_env
            )
        logging.info("VideoGeneratorSeedanceArkAPI 初始化完成，base_url: %s", self.base_url)
        logging.info("  - t2v      模型: %s", self.t2v_model)
        logging.info("  - ff2v     模型: %s", self.ff2v_model)
        logging.info("  - flf2v    模型: %s", self.flf2v_model)
        logging.info("  - refimg2v 模型: %s", self.refimg2v_model)

    def _get_model_by_mode(self, mode: VideoMode) -> tuple:
        config = {
            "t2v": (self.t2v_model, "文生视频 (t2v)"),
            "ff2v": (self.ff2v_model, "首帧生视频 (ff2v)"),
            "flf2v": (self.flf2v_model, "首尾帧生视频 (flf2v)"),
            "refimg2v": (self.refimg2v_model, "参考图生视频 (refimg2v)"),
        }
        if mode not in config:
            raise NonRetryableRequestError(
                message=f"不支持的视频生成模式: {mode}，可选值: {list(config.keys())}"
            )
        return config[mode]

    @staticmethod
    def _resolve_image_urls(paths: List[str]) -> List[str]:
        """参考图解析为 Ark 可取用的地址。

        Seedance 的图片素材接受公网 URL 与 Base64 Data URI 两种传入方式，故用非 strict
        模式：配置了对象存储时上传换公网 URL，否则直接内联 base64，而不是整段失败。
        （视频素材**只能**公网 URL，本 adapter 不走视频参考路径。）
        """
        from dramachain_agent.utils.image import resolve_image_ref_to_url
        try:
            return [resolve_image_ref_to_url(p, upload_dir="video_ref_image") for p in paths]
        except Exception as e:
            raise NonRetryableRequestError(message=f"参考图解析失败: {e}") from e

    @retry(
        stop=stop_after_attempt(50),
        wait=wait_random_exponential(multiplier=4.0, max=120.0),
        retry=retry_with_default_fallback(
            high_limit_types=(ResourceExhaustedError, aiohttp.ClientError,
                              asyncio.TimeoutError, TimeoutError, ConnectionError),
        ),
        after=after_func,
        reraise=True,
    )
    async def generate_single_video(
        self,
        prompt: str,
        reference_image_paths: List[str] = [],
        mode: Optional[VideoMode] = None,
        duration: int = 30,
        ratio: str = "16:9",
        resolution: Optional[str] = "720p",
        generate_audio: Optional[bool] = True,
        watermark: bool = False,
        output_format: Optional[str] = "mp4",
        return_last_frame: Optional[bool] = None,
        seed: Optional[int] = None,
        aspect_ratio: Optional[str] = None,
        # 其它模型的 inference_param：Seedance 2.5 不支持 camera_fixed，传了会 400。
        # 在此显式吞掉，避免复用其它模型的任务配置时整段失败。
        camerafixed: Optional[bool] = None,
        **kwargs,
    ) -> VideoOutput:
        """生成单个视频（豆包 Seedance / 火山方舟官方 API）。

        Args:
            prompt: 文本提示词
            reference_image_paths: 参考图路径列表（URL / data URI / 本地路径均可）
            mode: "t2v" / "ff2v" / "flf2v" / "refimg2v"；None 时按图片数量推断
            duration: 时长（秒），4~30；-1 表示由模型按提示词自动选择
            ratio: 画面比例，见 client.VALID_RATIOS；ff2v / flf2v 强制 adaptive
            resolution: "480p" / "720p"
            generate_audio: 是否生成同步音频
            watermark: 是否添加水印
            output_format: "mp4" / "mov"
            return_last_frame: 是否额外返回尾帧图 URL
            seed: 随机种子
            aspect_ratio: 兼容旧参数名，ratio 缺省时映射到 ratio
            camerafixed: 其它模型的参数，本模型不支持，显式吞掉不下发
        """
        num_images = len(reference_image_paths) if reference_image_paths else 0

        if mode is None:
            if num_images == 0:
                mode = "t2v"
            elif num_images == 1:
                mode = "ff2v"
            else:
                mode = "flf2v"
            logging.info("未指定 mode，按参考图数量(%d)推断为 %s", num_images, mode)

        model, mode_desc = self._get_model_by_mode(mode)

        if mode == "t2v" and num_images > 0:
            logging.warning("t2v 模式不需要参考图片，忽略 %d 张图片", num_images)
            reference_image_paths, num_images = [], 0
        elif mode == "ff2v" and num_images < 1:
            raise NonRetryableRequestError(message="ff2v 模式需要至少 1 张参考图片（首帧）")
        elif mode == "flf2v" and num_images < 2:
            raise NonRetryableRequestError(message="flf2v 模式需要 2 张参考图片（首帧 + 尾帧）")
        elif mode == "refimg2v" and num_images < 1:
            raise NonRetryableRequestError(message="refimg2v 模式需要至少 1 张参考图片")

        if mode == "ff2v" and num_images > 1:
            logging.warning("ff2v 仅取第 1 张作首帧，收到 %d 张", num_images)
        if mode == "refimg2v" and num_images > self.MAX_REFERENCE_IMAGES:
            logging.warning("Seedance 最多取前 %d 张参考图（收到 %d 张）",
                            self.MAX_REFERENCE_IMAGES, num_images)
            reference_image_paths = reference_image_paths[: self.MAX_REFERENCE_IMAGES]

        if camerafixed is not None:
            logging.debug("Seedance 不支持 camera_fixed，已忽略该参数（传了会创建期 400）")

        image_urls = self._resolve_image_urls(reference_image_paths) if reference_image_paths else []
        content = ark.build_content(mode, prompt, image_urls)

        payload = ark.build_payload(
            model=model,
            mode=mode,
            content=content,
            resolution=resolution,
            ratio=ratio or aspect_ratio,
            duration=duration,
            generate_audio=generate_audio,
            watermark=watermark,
            output_format=output_format,
            return_last_frame=return_last_frame,
            seed=seed if seed is not None else kwargs.get("seed"),
        )
        logging.info(
            "使用 Seedance %s，model=%s duration=%s ratio=%s resolution=%s refs=%d",
            mode_desc, model, payload.get("duration"), payload.get("ratio"),
            payload.get("resolution"), len(image_urls),
        )

        semaphore = self._concurrency_semaphore
        if semaphore:
            await semaphore.acquire()
        try:
            async with aiohttp.ClientSession() as session:
                result = await ark.submit_and_poll_async(
                    session, self.base_url, self.api_key, payload,
                    submit_timeout=self.submit_timeout,
                    poll_interval=self.poll_interval,
                    total_timeout=self.api_timeout,
                    query_timeout=self.query_timeout,
                    rate_limiter=self.rate_limiter,
                )
        finally:
            if semaphore:
                try:
                    semaphore.release()
                except Exception:
                    pass

        if result.get("ok") and result.get("video_url"):
            ext = str(payload.get("output_format") or "mp4")
            logging.info(
                "Seedance 生成成功 task_id=%s 用时=%.1fs 终态 duration=%s ratio=%s",
                result.get("task_id"), result.get("elapsed") or 0.0,
                result.get("duration"), result.get("ratio"),
            )
            return VideoOutput(fmt="url", ext=ext, data=result["video_url"])

        self._raise_for_failure(result)

    def _raise_for_failure(self, result: Dict[str, Any]):
        """把 API 失败结果映射为项目统一异常（驱动上层重试 / 改写过审）。"""
        code = str(result.get("code") or "")
        err = str(result.get("error") or "")
        task_id = result.get("task_id") or "-"
        detail = f"{code} {err}".strip()
        msg_str = detail.lower()
        logging.error("Seedance 视频生成失败 task_id=%s: %s", task_id, detail)

        # ⓪ 鉴权 / 权限（HTTP 401 / 403）：密钥缺失、错误，重试不会恢复。
        if result.get("http_status") in (401, 403):
            raise NonRetryableRequestError(
                message=f"Seedance 鉴权失败（检查环境变量 {self.api_key_env} 与模型开通状态）: {detail}"
            )

        # ⓪b 模型未开通 / 接入点不存在（HTTP 404 或 Ark ModelNotOpen 等）：需在控制台开通。
        if (result.get("http_status") == 404
                or any(m in msg_str for m in _MODEL_UNAVAILABLE_CODE_MARKERS)):
            raise NonRetryableRequestError(
                message=(
                    f"Seedance 模型未开通或接入点不存在（在方舟控制台开通该模型；"
                    f"base_url 只填主机、不要带 /api/v3）: {detail}"
                )
            )

        # ① 输入素材侧内容安全（创建期 400）：命中的是参考图/首帧本身，改提示词无效
        #    （参考图不变，重投必然再次被拒）→ 抛不可重试，让上层直接跳过该 shot。
        #    命中原因不限于写实人脸，提示文案不要断言具体原因。
        if any(m in msg_str for m in _SENSITIVE_INPUT_CODE_MARKERS):
            raise NonRetryableRequestError(
                message=(
                    f"输入素材被内容安全拦截（不可重试，改提示词无效，需更换参考图/首帧）: "
                    f"{brief_moderation_text(detail)}"
                )
            )

        # ② 生成结果侧内容安全（异步 failed）或其它审核措辞 → 交上层最小改写 prompt
        #    后重投；这条路径改写是有意义的。
        if (any(m in msg_str for m in _SENSITIVE_OUTPUT_CODE_MARKERS)
                or any(kw in msg_str for kw in _MODERATION_KEYWORDS)
                or is_moderation_message(msg_str)):
            raise ContentModerationError(
                message=f"内容审核拦截（可重试，改写提示词后重投）: {brief_moderation_text(detail)}",
                retry_after_seconds=10.0,
            )

        # ③ 参数 / 素材 / 任务类型约束：同一条请求稳定失败，重试无意义。
        if any(m in msg_str for m in _NON_RETRYABLE_CODE_MARKERS):
            raise NonRetryableRequestError(
                message=f"Seedance 参数/素材错误（不可重试）: {detail}"
            )

        # ④ 其余（限流 / 上游 InternalError / 轮询超时）→ 退避重试。
        retry_after = 60.0 if any(
            k in msg_str for k in ("429", "resource exhausted", "resource_exhausted", "throttl")
        ) else 30.0
        raise ResourceExhaustedError(
            message=f"Seedance 视频生成失败 (task_id={task_id}): {detail}",
            retry_after_seconds=retry_after,
        )
