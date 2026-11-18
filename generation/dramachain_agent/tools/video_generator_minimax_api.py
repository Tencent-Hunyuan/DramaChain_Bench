# -*- coding: utf-8 -*-
"""Video Generator for MiniMax-H3 via MiniMax 官方视频生成 V2 API（异步任务）。

MiniMax-H3 **只在 V2 接口上提供**：V1 ``/v1/video_generation`` 的模型枚举里不含
``MiniMax-H3``，所以只走 V2 链路。国内站 ``https://api.minimaxi.com``，国际站
``https://api.minimax.io``（通过 ``base_url`` 切换）。

支持的视频生成范式（通过 mode 参数指定，均走同一 endpoint，由 content[].role 判型）：
- t2v      : 文生视频，无参考图
- ff2v     : 首帧生视频，role=first_frame
- flf2v    : 首尾帧生视频，role=first_frame + role=last_frame
- refimg2v : 主体参考生视频，role=reference_image（≤9 张），可另挂参考视频/音频
             （role=reference_video ≤3 段 / reference_audio ≤3 段）构成多模态参考

协议要点：
- 分辨率只有 ``768P`` / ``2K`` 两档，且**大写**；无 480p/1080p
- 时长 4~15 秒整数，**没有** -1 智能时长档
- **文生视频不得传 ratio=adaptive**（无素材可参照），传了创建期 400；client 自动
  改写为 16:9。图生视频的比例由输入图片决定
- 首尾帧角色与 reference_* 角色**互斥**，混用创建期 400；client 有本地前置校验
- 水印字段名是 ``aigc_watermark`` 且只接受布尔值，字符串 "true" 会 400
- 另有两个进阶接口：``/v2/h3_context_ir``（返回增强提示词，不出片）与
  ``/v2/video_regeneration``（768P 源视频再生成 2K，非通用超分）

⚠ 创建返回 HTTP 200 **不等于**生成成功：业务失败放在查询结果 HTTP 200 的
``task.status=failed`` 里，必须轮询到终态才知成败。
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

from . import minimax_client as mm

VideoMode = Literal["t2v", "ff2v", "flf2v", "refimg2v"]

_MODERATION_KEYWORDS = (
    "涉敏", "敏感", "moderation", "safety", "content_policy", "content policy",
    "violate", "usage guidelines", "sensitive", "nsfw", "harmful content",
    "inappropriate", "copyright",
)

# 官方错误码分层。同一条请求稳定失败的，重试无意义：
#   400/2013 参数错误、401/1004 未授权、402/1008 余额不足。
# 涉敏 422/1026 单独走审核分支；429/1002 与 5xx（1000/1024/1033）退避重试。
_NON_RETRYABLE_CODES = ("2013", "1004", "1008", "400", "401", "402",
                        "bad_request_error", "invalid params")
_MODERATION_CODES = ("1026", "422")
_RATE_LIMIT_CODES = ("1002", "429")


class VideoGeneratorMinimaxAPI:
    """MiniMax-H3 视频生成器（MiniMax 官方视频生成 V2 API）。

    对外暴露与其它视频 generator 一致的
    ``generate_single_video(prompt, reference_image_paths=[], mode=..., **params) -> VideoOutput``
    接口，可被 pipeline 无缝替换。

    API Key 从环境变量 ``api_key_env``（默认 ``MINIMAX_API_KEY``）读取。
    """

    DEFAULT_MODEL = mm.MODEL_NAME
    MAX_REFERENCE_IMAGES = mm.MAX_REFERENCE_IMAGES

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        base_url: str = "https://api.minimaxi.com",
        api_key_env: str = "MINIMAX_API_KEY",
        t2v_model: Optional[str] = None,
        ff2v_model: Optional[str] = None,
        flf2v_model: Optional[str] = None,
        refimg2v_model: Optional[str] = None,
        max_retries: int = 10,
        retry_delay: float = 1.0,
        rate_limiter: Optional[RateLimiter] = None,
        max_concurrent_requests: Optional[int] = None,
        api_timeout: int = 1800,
        poll_interval: float = 10.0,
        submit_timeout: int = 190,
        query_timeout: int = 190,
        **_ignored,
    ):
        self.base_url = mm._normalize_base_url(base_url)
        self.api_key_env = api_key_env
        self.api_key = os.environ.get(api_key_env, "")
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.api_timeout = int(api_timeout)
        self.poll_interval = max(2.0, float(poll_interval))
        self.submit_timeout = int(submit_timeout)
        self.query_timeout = int(query_timeout)

        # H3 四种范式共用同一个 model ID，这些 *_model 形参只为与其它 generator 的
        # YAML 结构保持一致（便于 pipeline 统一读取），缺省都回落到 model。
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
                "VideoGeneratorMinimaxAPI: 环境变量 %s 未设置，调用会鉴权失败。", api_key_env
            )
        logging.info("VideoGeneratorMinimaxAPI 初始化完成，base_url: %s", self.base_url)
        logging.info("  - model: %s（t2v / ff2v / flf2v / refimg2v 共用）", fallback)

    def _get_model_by_mode(self, mode: VideoMode) -> tuple:
        config = {
            "t2v": (self.t2v_model, "文生视频 (t2v)"),
            "ff2v": (self.ff2v_model, "首帧生视频 (ff2v)"),
            "flf2v": (self.flf2v_model, "首尾帧生视频 (flf2v)"),
            "refimg2v": (self.refimg2v_model, "主体/多模态参考生视频 (refimg2v)"),
        }
        if mode not in config:
            raise NonRetryableRequestError(
                message=f"不支持的视频生成模式: {mode}，可选值: {list(config.keys())}"
            )
        return config[mode]

    @staticmethod
    def _resolve_image_urls(paths: List[str]) -> List[str]:
        """参考图解析为可取用的地址。

        H3 的图片素材接受公网 URL 与 Base64 Data URI 两种传入方式，故用非 strict
        模式：配置了对象存储时上传换公网 URL，否则直接内联 base64，而不是整段失败。
        （参考视频 / 音频只接受公网 URL 或 mm_file://，不走本函数。）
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
        duration: int = 4,
        ratio: str = "16:9",
        resolution: Optional[str] = "768P",
        watermark: Optional[bool] = False,
        reference_video_urls: Optional[List[str]] = None,
        reference_audio_urls: Optional[List[str]] = None,
        aspect_ratio: Optional[str] = None,
        # 其它 generator 的 inference_param：H3 无对应字段，显式吞掉不下发
        generate_audio: Optional[bool] = None,
        camerafixed: Optional[bool] = None,
        seed: Optional[int] = None,
        output_format: Optional[str] = None,
        **kwargs,
    ) -> VideoOutput:
        """生成单个视频（MiniMax-H3 / V2 官方 API）。

        Args:
            prompt: 文本提示词（≤7000 字符，超长会被 client 截断）
            reference_image_paths: 参考图路径列表（URL / data URI / 本地路径均可）
            mode: "t2v" / "ff2v" / "flf2v" / "refimg2v"；None 时按图片数量推断
            duration: 时长（秒），4~15 整数
            ratio: 画面比例；t2v 不接受 adaptive，client 会改写为 16:9
            resolution: "768P" / "2K"
            watermark: 是否添加 AIGC 水印（下发字段名 aigc_watermark）
            reference_video_urls: 参考视频公网 URL（≤3 段，仅 refimg2v 生效）
            reference_audio_urls: 参考音频公网 URL（≤3 段，仅 refimg2v 生效）
            aspect_ratio: 兼容旧参数名，ratio 缺省时映射到 ratio
            generate_audio / camerafixed / seed / output_format:
                其它模型的参数，H3 无对应字段，显式吞掉避免复用任务配置时整段失败
        """
        num_images = len(reference_image_paths) if reference_image_paths else 0
        ref_videos = list(reference_video_urls or [])
        ref_audios = list(reference_audio_urls or [])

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
            raise NonRetryableRequestError(message="refimg2v 模式需要至少 1 张参考图")

        if mode == "ff2v" and num_images > 1:
            logging.warning("ff2v 仅取第 1 张作首帧，收到 %d 张", num_images)
        if mode == "refimg2v" and num_images > self.MAX_REFERENCE_IMAGES:
            logging.warning("MiniMax-H3 最多取前 %d 张参考图（收到 %d 张）",
                            self.MAX_REFERENCE_IMAGES, num_images)
            reference_image_paths = reference_image_paths[: self.MAX_REFERENCE_IMAGES]

        # 首尾帧范式挂参考视频/音频会触发角色互斥 400，这里直接丢弃并告警，
        # 而不是让请求白跑一趟。
        if mode != "refimg2v" and (ref_videos or ref_audios):
            logging.warning(
                "%s 范式与 reference_video/reference_audio 角色互斥，已忽略 %d 段视频 / %d 段音频",
                mode, len(ref_videos), len(ref_audios),
            )
            ref_videos, ref_audios = [], []

        for name, value in (("generate_audio", generate_audio), ("camerafixed", camerafixed),
                            ("seed", seed), ("output_format", output_format)):
            if value is not None:
                logging.debug("MiniMax-H3 无 %s 字段，已忽略该参数", name)

        image_urls = self._resolve_image_urls(reference_image_paths) if reference_image_paths else []
        try:
            content = mm.build_content(mode, prompt, image_urls, ref_videos, ref_audios)
            mm.assert_roles_not_mixed(content)
        except ValueError as e:
            raise NonRetryableRequestError(message=f"MiniMax-H3 素材组合非法: {e}") from e

        payload = mm.build_payload(
            mode=mode,
            content=content,
            resolution=resolution,
            ratio=ratio or aspect_ratio,
            duration=duration,
            watermark=watermark,
            model=model,
        )
        logging.info(
            "使用 MiniMax-H3 %s，duration=%s ratio=%s resolution=%s refs=%d/%dv/%da",
            mode_desc, payload.get("duration"), payload.get("ratio"),
            payload.get("resolution"), len(image_urls), len(ref_videos), len(ref_audios),
        )

        semaphore = self._concurrency_semaphore
        if semaphore:
            await semaphore.acquire()
        try:
            async with aiohttp.ClientSession() as session:
                result = await mm.submit_and_poll_async(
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
                "MiniMax-H3 生成成功 task_id=%s 用时=%.1fs 终态 duration=%s ratio=%s resolution=%s",
                result.get("task_id"), result.get("elapsed") or 0.0,
                result.get("duration"), result.get("ratio"), result.get("resolution"),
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
        logging.error("MiniMax-H3 视频生成失败 task_id=%s: %s", task_id, detail)

        # ⓪ 鉴权 / 权限（HTTP 401 / 403）：密钥缺失或错误，重试不会恢复。
        if result.get("http_status") in (401, 403):
            raise NonRetryableRequestError(
                message=f"MiniMax-H3 鉴权失败（检查环境变量 {self.api_key_env} 与 base_url 站点）: {detail}"
            )

        # ① 涉敏（422 / 1026）→ 交上层最小改写 prompt 后重投，改写是有意义的。
        if (any(c in msg_str for c in _MODERATION_CODES)
                or any(kw in msg_str for kw in _MODERATION_KEYWORDS)
                or is_moderation_message(msg_str)):
            raise ContentModerationError(
                message=f"内容审核拦截（可重试，改写提示词后重投）: {brief_moderation_text(detail)}",
                retry_after_seconds=10.0,
            )

        # ② 参数 / 鉴权 / 余额（2013 / 1004 / 1008）→ 同一条请求稳定失败，重试无意义。
        if any(c in msg_str for c in _NON_RETRYABLE_CODES):
            raise NonRetryableRequestError(
                message=f"MiniMax-H3 参数/鉴权/余额错误（不可重试）: {detail}"
            )

        # ③ 其余（限流 1002/429、上游 5xx 1000/1024/1033、轮询超时）→ 退避重试。
        retry_after = 60.0 if any(c in msg_str for c in _RATE_LIMIT_CODES) else 30.0
        raise ResourceExhaustedError(
            message=f"MiniMax-H3 视频生成失败 (task_id={task_id}): {detail}",
            retry_after_seconds=retry_after,
        )
