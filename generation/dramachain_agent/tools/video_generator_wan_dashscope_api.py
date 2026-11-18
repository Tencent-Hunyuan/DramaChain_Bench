# -*- coding: utf-8 -*-
"""Video Generator for 万相 3.0（Wan3.0 全能参考视频生成）via 阿里云百炼（DashScope）官方 API。

支持的视频生成范式（通过 mode 参数指定，均走同一 endpoint，由 input.media[].type 判型）：
- t2v      : 文生视频，无 media
- ff2v     : 首帧生视频，type=first_frame
- flf2v    : 首尾帧生视频，type=first_frame + last_frame
- refimg2v : 全能参考生视频，type=reference_image（≤10）+ 可选 reference_video（≤5）
             / reference_audio（≤5）/ file（≤1）/ link（≤1）
- extend   : 视频延长，type=reference_video + 含延长意图的 prompt（ratio 强制 adaptive）

协议要点：
- 时长 2~30 秒，或 ``-1`` 智能时长由模型决定
- 分辨率 480P / 720P / 1080P（大写 P）
- 宽高比**没有** 21:9 档
- 参考图上限 10 张；另可挂参考视频/音频，以及 file（文档）/ link（网页）两种
  非视觉素材，后两者会强制 ``prompt_extend=true``
- 视频延长场景 ratio 必须 adaptive

⚠ 素材组合非法时**不是**创建期 400：创建仍返回 HTTP 200 且 task_status=PENDING，
要轮询到终态才看到 FAILED + InvalidParameter。因此 client 里的本地前置校验
（``assert_media_groups_not_mixed``）能省掉一整轮空等。

万相 3.0 为公开预览模型，需先在百炼控制台申请开通。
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

from . import wan_dashscope_client as wan3

VideoMode = Literal["t2v", "ff2v", "flf2v", "refimg2v", "extend"]

_MODERATION_KEYWORDS = (
    "datainspectionfailed", "涉敏", "敏感", "moderation", "safety",
    "content_policy", "content policy", "violate", "sensitive", "nsfw",
    "harmful content", "inappropriate", "copyright",
)

# 参数/素材类错误码：同一条请求稳定失败，重试无意义。
_NON_RETRYABLE_CODES = ("invalidparameter", "missingparameter")
# 内容安全统一走 DataInspectionFailed；InvalidParameter.DataInspection 是审核阶段素材
# 下载失败/超时，属于素材可达性问题，归入不可重试。
_MODERATION_CODES = ("datainspectionfailed",)
_RATE_LIMIT_CODES = ("throttling", "429")


class VideoGeneratorWanDashScopeAPI:
    """万相 3.0 视频生成器（阿里云百炼 DashScope 官方 API）。

    对外暴露与其它视频 generator 一致的
    ``generate_single_video(prompt, reference_image_paths=[], mode=..., **params) -> VideoOutput``
    接口，可被 pipeline 无缝替换。

    API Key 从环境变量 ``api_key_env``（默认 ``DASHSCOPE_API_KEY``）读取；``base_url``
    默认华北 2（北京）地域，其它地域改为对应地域的 DashScope 或业务空间域名。
    """

    DEFAULT_MODEL = wan3.MODEL_NAME
    MAX_REFERENCE_IMAGES = wan3.MAX_REFERENCE_IMAGES

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        base_url: str = "https://dashscope.aliyuncs.com",
        api_key_env: str = "DASHSCOPE_API_KEY",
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
        self.base_url = wan3._normalize_base_url(base_url)
        self.api_key_env = api_key_env
        self.api_key = os.environ.get(api_key_env, "")
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.api_timeout = int(api_timeout)
        self.poll_interval = max(2.0, float(poll_interval))
        self.submit_timeout = int(submit_timeout)
        self.query_timeout = int(query_timeout)

        # 万相 3.0 是 All-in-One 模型，五种范式共用同一个 model ID；这些 *_model 形参
        # 只为与其它 generator 的 YAML 结构保持一致，缺省都回落到 model。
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
                "VideoGeneratorWanDashScopeAPI: 环境变量 %s 未设置，调用会鉴权失败。", api_key_env
            )
        logging.info("VideoGeneratorWanDashScopeAPI 初始化完成，base_url: %s", self.base_url)
        logging.info("  - model: %s（t2v / ff2v / flf2v / refimg2v / extend 共用）", fallback)

    def _get_model_by_mode(self, mode: VideoMode) -> tuple:
        config = {
            "t2v": (self.t2v_model, "文生视频 (t2v)"),
            "ff2v": (self.ff2v_model, "首帧生视频 (ff2v)"),
            "flf2v": (self.flf2v_model, "首尾帧生视频 (flf2v)"),
            "refimg2v": (self.refimg2v_model, "全能参考生视频 (refimg2v)"),
            "extend": (self.refimg2v_model, "视频延长 (extend)"),
        }
        if mode not in config:
            raise NonRetryableRequestError(
                message=f"不支持的视频生成模式: {mode}，可选值: {list(config.keys())}"
            )
        return config[mode]

    @staticmethod
    def _resolve_image_urls(paths: List[str]) -> List[str]:
        """参考图解析为可取用的地址。

        万相 3.0 的图像素材接受公网 HTTP(S) URL 与 Base64 Data URI，故用非 strict 模式：
        配置了对象存储时上传换公网 URL，否则直接内联 base64，而不是整段失败。
        视频 / 音频 / file 素材**只接受**公网 URL，不走本函数。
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
        duration: int = 5,
        ratio: str = "16:9",
        resolution: Optional[str] = "1080P",
        generate_audio: Optional[bool] = None,
        watermark: Optional[bool] = False,
        prompt_extend: Optional[bool] = None,
        seed: Optional[int] = None,
        reference_video_urls: Optional[List[str]] = None,
        reference_audio_urls: Optional[List[str]] = None,
        file_url: Optional[str] = None,
        link_url: Optional[str] = None,
        aspect_ratio: Optional[str] = None,
        # 其它 generator 的 inference_param：万相 3.0 无对应字段，显式吞掉不下发
        camerafixed: Optional[bool] = None,
        output_format: Optional[str] = None,
        **kwargs,
    ) -> VideoOutput:
        """生成单个视频（万相 3.0 / 百炼官方 API）。

        Args:
            prompt: 文本提示词（≤20000 字符，超长会被 client 截断）
            reference_image_paths: 图像素材路径列表（URL / data URI / 本地路径均可）
            mode: "t2v" / "ff2v" / "flf2v" / "refimg2v" / "extend"；None 时按素材推断
            duration: 时长（秒），2~30；-1 表示智能时长由模型决定
            ratio: 画面比例（无 21:9 档）；extend 范式强制 adaptive
            resolution: "480P" / "720P" / "1080P"
            generate_audio: 是否生成音轨（下发字段名 audio）
            watermark: 是否添加水印
            prompt_extend: Prompt 智能改写；media 含 file/link 时被强制为 true
            seed: 随机种子
            reference_video_urls: 参考视频公网 URL（≤5 段，refimg2v / extend 生效）
            reference_audio_urls: 参考音频公网 URL（≤5 段，refimg2v 生效）
            file_url: 文档素材公网 URL（≤1 个，refimg2v 生效，强制 prompt_extend）
            link_url: 网页素材公网 URL（≤1 个，与 file 互斥）
            aspect_ratio: 兼容旧参数名，ratio 缺省时映射到 ratio
            camerafixed / output_format: 其它模型的参数，万相 3.0 无对应字段，显式吞掉
        """
        num_images = len(reference_image_paths) if reference_image_paths else 0
        ref_videos = list(reference_video_urls or [])
        ref_audios = list(reference_audio_urls or [])

        if mode is None:
            if num_images == 0:
                mode = "extend" if ref_videos else "t2v"
            elif num_images == 1:
                mode = "ff2v"
            else:
                mode = "flf2v"
            logging.info("未指定 mode，按素材（%d 图 / %d 视频）推断为 %s",
                         num_images, len(ref_videos), mode)

        model, mode_desc = self._get_model_by_mode(mode)

        if mode == "t2v" and num_images > 0:
            logging.warning("t2v 模式不需要参考图片，忽略 %d 张图片", num_images)
            reference_image_paths, num_images = [], 0
        elif mode == "ff2v" and num_images < 1:
            raise NonRetryableRequestError(message="ff2v 模式需要至少 1 张参考图片（首帧）")
        elif mode == "flf2v" and num_images < 2:
            raise NonRetryableRequestError(message="flf2v 模式需要 2 张参考图片（首帧 + 尾帧）")
        elif mode == "extend" and not ref_videos:
            raise NonRetryableRequestError(message="extend（视频延长）模式需要至少 1 段参考视频")
        elif mode == "refimg2v" and not (num_images or ref_videos or ref_audios
                                         or file_url or link_url):
            raise NonRetryableRequestError(message="refimg2v 模式需要至少 1 个参考素材")

        if mode == "ff2v" and num_images > 1:
            logging.warning("ff2v 仅取第 1 张作首帧，收到 %d 张", num_images)
        if mode == "refimg2v" and num_images > self.MAX_REFERENCE_IMAGES:
            logging.warning("Wan3.0 最多取前 %d 张参考图（收到 %d 张）",
                            self.MAX_REFERENCE_IMAGES, num_images)
            reference_image_paths = reference_image_paths[: self.MAX_REFERENCE_IMAGES]

        # 首尾帧范式挂全能参考素材会触发组间互斥（且这类错误要轮询到终态才暴露），
        # 这里直接丢弃并告警，避免白等一轮。
        if mode in ("t2v", "ff2v", "flf2v") and (ref_videos or ref_audios or file_url or link_url):
            logging.warning(
                "%s 范式与全能参考素材（reference_video/audio、file、link）互斥，"
                "已忽略 %d 段视频 / %d 段音频 / file=%s / link=%s",
                mode, len(ref_videos), len(ref_audios), bool(file_url), bool(link_url),
            )
            ref_videos, ref_audios, file_url, link_url = [], [], None, None

        for name, value in (("camerafixed", camerafixed), ("output_format", output_format)):
            if value is not None:
                logging.debug("Wan3.0 无 %s 字段，已忽略该参数", name)

        image_urls = self._resolve_image_urls(reference_image_paths) if reference_image_paths else []
        try:
            media = wan3.build_media(mode, image_urls, ref_videos, ref_audios, file_url, link_url)
            wan3.assert_media_groups_not_mixed(media)
            payload = wan3.build_payload(
                mode, prompt, media,
                resolution=resolution,
                ratio=ratio or aspect_ratio,
                duration=duration,
                audio=generate_audio,
                prompt_extend=prompt_extend,
                watermark=watermark,
                seed=seed,
                model=model,
            )
        except ValueError as e:
            raise NonRetryableRequestError(message=f"Wan3.0 素材/参数组合非法: {e}") from e

        params = payload.get("parameters") or {}
        logging.info(
            "使用 Wan3.0 %s，duration=%s ratio=%s resolution=%s media=%d",
            mode_desc, params.get("duration"), params.get("ratio"),
            params.get("resolution"), len(media),
        )

        semaphore = self._concurrency_semaphore
        if semaphore:
            await semaphore.acquire()
        try:
            async with aiohttp.ClientSession() as session:
                result = await wan3.submit_and_poll_async(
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
            logging.info(
                "Wan3.0 生成成功 task_id=%s 用时=%.1fs 终态 duration=%s ratio=%s SR=%s fps=%s",
                result.get("task_id"), result.get("elapsed") or 0.0,
                result.get("duration"), result.get("ratio"),
                result.get("resolution"), result.get("fps"),
            )
            return VideoOutput(fmt="url", ext="mp4", data=result["video_url"])

        self._raise_for_failure(result)

    def _raise_for_failure(self, result: Dict[str, Any]):
        """把 API 失败结果映射为项目统一异常（驱动上层重试 / 改写过审）。"""
        code = str(result.get("code") or "")
        err = str(result.get("error") or "")
        task_id = result.get("task_id") or "-"
        detail = f"{code} {err}".strip()
        msg_str = detail.lower()
        logging.error("Wan3.0 视频生成失败 task_id=%s: %s", task_id, detail)

        # ⓪ 鉴权 / 权限（HTTP 401 / 403）：密钥缺失或错误、地域不匹配、预览模型未开通，
        #    重试不会恢复。
        if result.get("http_status") in (401, 403):
            raise NonRetryableRequestError(
                message=(f"Wan3.0 鉴权失败（检查环境变量 {self.api_key_env}、base_url 地域"
                         f"与模型开通状态）: {detail}")
            )

        # ① 审核阶段素材下载失败/超时（InvalidParameter.DataInspection）：素材可达性问题，
        #    需换成可公网访问的 HTTPS 地址，改提示词无效 → 不可重试。
        #    必须放在内容安全分支**之前**判断，否则会被 "datainspection" 前缀误吞。
        if "invalidparameter.datainspection" in msg_str:
            raise NonRetryableRequestError(
                message=f"素材下载失败（不可重试，改提示词无效，需换成可公网访问的 HTTPS 地址）: {detail}"
            )

        # ② 内容安全（DataInspectionFailed）→ 交上层最小改写 prompt 后重投。
        if (any(c in msg_str for c in _MODERATION_CODES)
                or any(kw in msg_str for kw in _MODERATION_KEYWORDS)
                or is_moderation_message(msg_str)):
            raise ContentModerationError(
                message=f"内容审核拦截（可重试，改写提示词后重投）: {brief_moderation_text(detail)}",
                retry_after_seconds=10.0,
            )

        # ③ 参数 / 素材错误 → 同一条请求稳定失败，重试无意义。
        if any(c in msg_str for c in _NON_RETRYABLE_CODES):
            raise NonRetryableRequestError(
                message=f"Wan3.0 参数/素材错误（不可重试）: {detail}"
            )

        # ④ 其余（Throttling、InternalError、任务超时、轮询超时）→ 退避重试。
        retry_after = 60.0 if any(c in msg_str for c in _RATE_LIMIT_CODES) else 30.0
        raise ResourceExhaustedError(
            message=f"Wan3.0 视频生成失败 (task_id={task_id}): {detail}",
            retry_after_seconds=retry_after,
        )
