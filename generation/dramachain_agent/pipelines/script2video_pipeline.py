import asyncio
import importlib
import json
import logging
import os
import random as _random
import re
import shutil
import time
import traceback
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Tuple

import yaml
from dramachain_agent.agents import *

from dramachain_agent.utils.metrics_tracker import MetricsContext, StageTimer, mark_stage_start, auto_record_api_call
from dramachain_agent.utils.log_utils import stage_banner, sub_stage, log_ok, log_info, log_skip, log_warn, log_error, log_fail, short_path, config_summary
from dramachain_agent.interfaces import *
from moviepy import VideoFileClip, concatenate_videoclips
from PIL import Image
from dramachain_agent.utils.rate_limiter import RateLimiter
from dramachain_agent.utils.timer import Timer
from dramachain_agent.utils.video_prompt import build_video_generation_prompt, get_video_generator_ref
from dramachain_agent.utils.grid_video_prompt import (
    build_grid_video_prompt_for_display,
    coerce_duration_seconds,
)

# Composite-grid (内部节拍宫格合成图) support — 多宫格生视频
from dramachain_agent.pipelines.composite_grid_generator import CompositeGridGenerator


@dataclass
class PipelineStageResult:
    completed_stage: Literal["llm_text", "characters", "frames", "videos", "final"]
    stopped_early: bool
    result_path: str


class _TrackedGeneratorWrapper:
    """Transparent proxy that records image/video API calls to _metrics.json
    AND appends an entry to ``api_call.log`` per subtask.

    Uses MetricsContext when available (normal pipeline run); falls back to
    ``_fallback_working_dir`` for editing/regeneration paths.
    """

    def __init__(self, inner, api_type: str):
        self._inner = inner
        self._api_type = api_type
        self._model_name = type(inner).__name__
        self._fallback_working_dir: str | None = None
        # 图像审核自动改写：当某 prompt 连续触发内容审核（ContentModerationError）时，
        # 由 pipeline 注入的 rewriter（_rewrite_prompt_for_moderation）对 prompt 做最小
        # 范围改写后重投，最多 _moderation_rewrite_max_rounds 轮（默认 0=关闭）。与视频
        # 阶段的 _generate_single_video_with_moderation_guard 同源同策略。
        self._moderation_rewriter = None
        self._moderation_rewrite_max_rounds: int = 0

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def _record(self, status: str):
        from dramachain_agent.utils.metrics_tracker import record_api_call as _record_api_call
        ctx = MetricsContext.get()
        if ctx and ctx.get("working_dir"):
            auto_record_api_call(self._api_type, self._model_name, status=status)
        elif self._fallback_working_dir:
            _record_api_call(
                working_dir=self._fallback_working_dir,
                api_type=self._api_type,
                model=self._model_name,
                status=status,
            )

    def _resolve_working_dir(self) -> str | None:
        ctx = MetricsContext.get()
        if ctx and ctx.get("working_dir"):
            return ctx["working_dir"]
        return self._fallback_working_dir

    @staticmethod
    def _summarize_image_output(result) -> dict:
        try:
            fmt = getattr(result, "fmt", None)
            ext = getattr(result, "ext", None)
            data = getattr(result, "data", None)
            out: dict = {"fmt": fmt, "ext": ext}
            if fmt == "url":
                out["url"] = data
            elif fmt == "b64":
                out["b64_len"] = len(data) if isinstance(data, str) else None
                if isinstance(data, str):
                    out["b64_head"] = data[:80] + "..." if len(data) > 80 else data
            elif fmt == "pil":
                out["pil_size"] = str(getattr(data, "size", None))
            elif fmt == "np":
                out["np_shape"] = str(getattr(data, "shape", None))
            return out
        except Exception as e:
            return {"summarize_error": repr(e)}

    @staticmethod
    def _summarize_video_output(result) -> dict:
        try:
            fmt = getattr(result, "fmt", None)
            ext = getattr(result, "ext", None)
            data = getattr(result, "data", None)
            out: dict = {"fmt": fmt, "ext": ext}
            if fmt == "url":
                out["url"] = data
            elif fmt == "bytes":
                out["bytes_len"] = len(data) if hasattr(data, "__len__") else None
            return out
        except Exception as e:
            return {"summarize_error": repr(e)}

    @staticmethod
    def _build_call_input(args: tuple, kwargs: dict) -> dict:
        """Extract a log-friendly view of generate_single_image/video kwargs.

        Positional args layout varies by generator but the first positional is
        conventionally ``prompt``; keyword args cover reference frames, mode,
        inference params. Capture what's there without guessing unknown keys."""
        summary: dict = dict(kwargs)
        if args:
            summary.setdefault("prompt_arg0", args[0])
        return summary

    async def _invoke_image_logged(self, args: tuple, kwargs: dict):
        """单次（含 API 调用日志）调用底层 generate_single_image。"""
        from dramachain_agent.utils.api_call_log import record_api_call as _api_log
        wd = self._resolve_working_dir()
        _input = self._build_call_input(args, kwargs)
        _t0 = time.time()
        try:
            result = await self._inner.generate_single_image(*args, **kwargs)
            self._record("success")
            _api_log(
                api_type="image",
                model=self._model_name,
                input=_input,
                output=self._summarize_image_output(result),
                status="success",
                duration_ms=(time.time() - _t0) * 1000,
                working_dir=wd,
            )
            return result
        except Exception as e:
            self._record("failed")
            _api_log(
                api_type="image",
                model=self._model_name,
                input=_input,
                output=None,
                status="failed",
                error=repr(e),
                duration_ms=(time.time() - _t0) * 1000,
                working_dir=wd,
            )
            raise

    async def generate_single_image(self, *args, **kwargs):
        """调用底层图像生成器；附带内容审核自动改写守卫。

        当 prompt 连续触发内容审核拦截（generator 内部已重试
        ``MODERATION_MAX_ATTEMPTS`` 次后 reraise ``ContentModerationError``）时，
        调用注入的 rewriter 对 prompt 做最小范围改写并重投，最多
        ``_moderation_rewrite_max_rounds`` 轮（前几轮最小改动、最后几轮兜底，即 3+2）。
        覆盖角色肖像、首尾帧、宫格 panel、关键元素等所有走本代理的图像生成。
        """
        rewriter = self._moderation_rewriter
        max_rounds = int(self._moderation_rewrite_max_rounds or 0)
        has_prompt = ("prompt" in kwargs) or (len(args) >= 1 and isinstance(args[0], str))
        if not (rewriter and max_rounds > 0 and has_prompt):
            return await self._invoke_image_logged(args, kwargs)

        from dramachain_agent.utils.exceptions import ContentModerationError

        cur_args = list(args)
        cur_kwargs = dict(kwargs)
        use_kw = "prompt" in cur_kwargs

        def _get_prompt():
            return cur_kwargs["prompt"] if use_kw else cur_args[0]

        def _set_prompt(p):
            if use_kw:
                cur_kwargs["prompt"] = p
            else:
                cur_args[0] = p

        attempt = 0
        while True:
            try:
                return await self._invoke_image_logged(tuple(cur_args), cur_kwargs)
            except ContentModerationError as e:
                if attempt >= max_rounds:
                    raise
                attempt += 1
                # 3+2 策略：前几轮最小改动，最后 2 轮走兜底彻底改写。
                is_final = attempt > max_rounds - 2
                logging.warning(
                    "[图像审核改写] prompt 连续触发内容审核，调用大模型做第 %d 轮%s改写后重试。",
                    attempt, "（兜底）" if is_final else "最小",
                )
                try:
                    new_prompt = await rewriter(_get_prompt(), block_reason=str(e), is_final=is_final)
                except Exception as _re:
                    logging.warning("[图像审核改写] rewriter 调用失败，停止重试: %r", _re)
                    raise e
                if not new_prompt or new_prompt == _get_prompt():
                    logging.warning("[图像审核改写] 大模型未能改写 prompt（沿用原文），停止重试。")
                    raise e
                _set_prompt(new_prompt)

    async def generate_single_video(self, *args, **kwargs):
        from dramachain_agent.utils.api_call_log import record_api_call as _api_log
        wd = self._resolve_working_dir()
        _input = self._build_call_input(args, kwargs)
        _t0 = time.time()
        try:
            result = await self._inner.generate_single_video(*args, **kwargs)
            self._record("success")
            _api_log(
                api_type="video",
                model=self._model_name,
                input=_input,
                output=self._summarize_video_output(result),
                status="success",
                duration_ms=(time.time() - _t0) * 1000,
                working_dir=wd,
            )
            return result
        except Exception as e:
            self._record("failed")
            _api_log(
                api_type="video",
                model=self._model_name,
                input=_input,
                output=None,
                status="failed",
                error=repr(e),
                duration_ms=(time.time() - _t0) * 1000,
                working_dir=wd,
            )
            raise



def _video_generator_requires_das(video_generator_cls) -> bool:
    """video_generator 类是否属于默认开启 duration-aware storyboard 的「高级视频模型」。

    按类对象比较，与 YAML 里 class_path 的包路径写法无关。
    """
    from dramachain_agent.tools import (
        VideoGeneratorMinimaxAPI,
        VideoGeneratorSeedanceArkAPI,
        VideoGeneratorWanDashScopeAPI,
    )
    _VIDEO_GEN_CLASSES_REQUIRING_DAS = {
        VideoGeneratorSeedanceArkAPI,
        VideoGeneratorWanDashScopeAPI,
        VideoGeneratorMinimaxAPI,
    }
    return video_generator_cls in _VIDEO_GEN_CLASSES_REQUIRING_DAS


def _calculate_grid_adaptive_timeout(grid_rows: int, grid_cols: int, base_timeout: int = 300) -> int:
    """
    Calculate adaptive timeout for grid video generation.
    
    Larger grids naturally take longer to generate.
    Formula: base_timeout + (grid_rows * grid_cols * 15 seconds)
    
    Args:
        grid_rows: Number of rows in grid
        grid_cols: Number of columns in grid
        base_timeout: Base timeout in seconds (default 300s = 5 min)
    
    Returns:
        Adaptive timeout in seconds
    """
    panel_count = grid_rows * grid_cols
    # Base 300s + 15s per panel
    adaptive = base_timeout + (panel_count * 15)
    # Cap at 600s (10 minutes)
    return min(adaptive, 600)


class Script2VideoPipeline:

    def __init__(
        self,
        chat_model: str,
        image_generator,
        video_generator,
        working_dir: str,
        image_inference_params: Optional[Dict] = None,
        video_inference_params: Optional[Dict] = None,
        image_candidate_count: int = 1,
        video_candidate_count: int = 1,
        selection_mode: str = "manual",
        judger_vlm_client=None,
        judger_score_threshold: int = 7,
        max_judger_iterations: int = 3,
        max_portrait_iterations: Optional[int] = None,
        max_frame_iterations: Optional[int] = None,
        max_video_iterations: Optional[int] = None,
        judger_retry_candidates: int = 3,
        adaptive_duration: bool = False,
        supported_durations=None,
        max_shot_duration_override: Optional[int] = None,
        staged_adaptive: bool = True,
        duration_aware_storyboard: bool = False,
        force_ff2v_only: bool = False,
        composite_grid_enabled: bool = True,
        composite_grid_fallback_to_standard: bool = False,
        composite_grid_max_cuts_per_shot: int = 6,
        composite_grid_visual_refine_with_vlm: bool = True,
        multi_panel_strategy: str = "grid2v",
        multiref_enabled: bool = False,
        smartref_enabled: bool = False,
        smartref_vlm_client=None,
        ff_lf_mode_enabled: bool = False,
        max_reference_images: Optional[int] = None,
        flf2v_refimg2v_fallback: bool = False,
    ):

        self.chat_model = chat_model
        self.image_generator = image_generator
        self.video_generator = video_generator
        self.image_inference_params = image_inference_params or {}
        self.video_inference_params = video_inference_params or {}
        self.adaptive_duration = adaptive_duration
        self.supported_durations = supported_durations
        # 跨桶（所选视频模型最长时长能力不一致）时，用户显式指定的「分镜最长单镜时长」。
        # DAS 开启时优先于按 supported_durations 推断的值。
        self._max_shot_duration_override = max_shot_duration_override
        self.shot_durations: Dict[int, int] = {}
        self.duration_aware_storyboard = duration_aware_storyboard
        # 任务级强制 ff2v：True 时所有 shot 跳过 last_frame 生成 + 视频调用锁定 ff2v；
        # 不影响 LLM 阶段的 variation_type 输出（仍按原逻辑出 motion_desc，仅在帧/视频
        # 执行阶段屏蔽 last_frame）。优先级高于调用方传入的 force_last_frame。
        self.force_ff2v_only = force_ff2v_only
        # flf2v→refimg2v 降级：视频模型不支持 flf2v 但具备 refimg2v 能力时为 True。
        # 此时不强制 ff2v —— 需要尾帧的 shot 照常生成 last_frame，视频调用改用
        # refimg2v 把 [首帧, 尾帧] 作为多张参考图（近似首尾帧效果，保留尾帧信息）。
        # 与 force_ff2v_only 互斥：闸门只在用户未显式 force_ff2v_only 时启用本降级。
        self._flf2v_refimg2v_fallback = bool(flf2v_refimg2v_fallback)
        self._max_shot_duration: Optional[int] = None
        try:
            self.image_candidate_count = max(1, int(image_candidate_count))
        except (TypeError, ValueError):
            self.image_candidate_count = 1
        try:
            # 默认角色抽卡次数与首尾帧抽卡次数一致，除非显式传入
            self.character_candidate_count = self.image_candidate_count
        except (TypeError, ValueError):
            self.character_candidate_count = 1
        try:
            self.video_candidate_count = max(1, int(video_candidate_count))
        except (TypeError, ValueError):
            self.video_candidate_count = 1

        self.selection_mode = selection_mode
        self.judger_vlm_client = judger_vlm_client
        self.judger_score_threshold = judger_score_threshold
        self.max_judger_iterations = max_judger_iterations
        self.max_portrait_iterations = max_portrait_iterations
        self.max_frame_iterations = max_frame_iterations
        self.max_video_iterations = max_video_iterations
        self.judger_retry_candidates = judger_retry_candidates
        self.staged_adaptive = staged_adaptive

        self._portrait_judger = None
        self._frame_judger = None
        self._video_judger = None
        if self.selection_mode in ("auto_fixed", "auto_adaptive") and self.judger_vlm_client is not None:
            from dramachain_agent.auto_judger.portrait_judger import PortraitJudger
            from dramachain_agent.auto_judger.frame_judger import FrameJudger
            from dramachain_agent.auto_judger.video_judger import VideoJudger
            self._portrait_judger = PortraitJudger(self.judger_vlm_client)
            self._frame_judger = FrameJudger(self.judger_vlm_client)
            self._video_judger = VideoJudger(self.judger_vlm_client)

        self.character_extractor = CharacterExtractor(chat_model=self.chat_model)
        self.character_portraits_generator = CharacterPortraitsGenerator(
            image_generator=self.image_generator,
            image_inference_params=self.image_inference_params,
        )
        self.storyboard_artist = StoryboardArtist(chat_model=self.chat_model)
        self.camera_image_generator = CameraImageGenerator(chat_model=self.chat_model, image_generator=self.image_generator, video_generator=self.video_generator)
        self.reference_image_selector = ReferenceImageSelector(chat_model=self.chat_model)

        # Composite-grid generator (多宫格生视频 / refimg2v)
        self._composite_grid_enabled = bool(composite_grid_enabled)
        self._composite_grid_fallback_to_standard = bool(
            composite_grid_fallback_to_standard
        )
        # VLM 视觉精修开关：开启后 grid2v / keyframe2v 视频生成前会让 VLM 看分镜图
        # 重写每个 cut 的 motion_desc（重点关注跨 cut 镜头衔接）。默认开启 —— 显著
        # 提升镜头衔接质量；如需关闭可在 composite_grid 配置块里显式写
        # visual_refine_with_vlm: false。
        self._visual_refine_with_vlm = bool(composite_grid_visual_refine_with_vlm)
        # 视频文本审核自动改写：单个视频生成时若提示词连续触发文本审核失败（达到
        # dramachain_agent.utils.retry.MODERATION_MAX_ATTEMPTS 次），调用任务配置的大模型（self.chat_model）
        # 对提示词做**最小范围**改写后重投，直到过审或达到最大改写轮数。改写记录会
        # 写入 video_candidates/index.json，供前端打标签 + 折叠对比原始/过审提示词。
        self._video_moderation_auto_rewrite = True
        self._video_moderation_rewrite_max_rounds = 5
        # 图像内容审核自动改写：角色肖像 / 首尾帧 / 宫格 panel / 关键元素等图像生成时
        # 若 prompt 因敏感词等连续触发内容审核（达到 dramachain_agent.utils.retry.MODERATION_MAX_ATTEMPTS
        # 次后 reraise ContentModerationError），由 _TrackedGeneratorWrapper 调用
        # self._rewrite_prompt_for_moderation 做最小范围改写后重投，最多 N 轮（前几轮
        # 最小改动、最后几轮兜底，即 3+2）。与视频审核改写同源同策略。
        self._image_moderation_auto_rewrite = True
        self._image_moderation_rewrite_max_rounds = 5
        # LLM 文本内容审核自动改写：LLM 阶段（角色提取 / 分镜设计等）调用 chat_model 时
        # 若输入（含剧本）因敏感词等连续触发内容审核（_execute reraise
        # ContentModerationError），由 LLMVLMGenerator 调用 self._rewrite_text_for_moderation
        # 对**用户消息文本**做最小范围改写后重投，最多 N 轮（前几轮最小改动、最后几轮兜底，
        # 即 3+2）。与图像/视频审核改写同源同策略。
        self._llm_moderation_auto_rewrite = True
        self._llm_moderation_rewrite_max_rounds = 5
        # 审核改写【分轮模型】：第 1..N 轮分别用更宽松的模型重写以提高过审率
        #（chat_model 本身可能正是触发拦截的模型，自改写易再次被拦）。配置名对应
        # configs/components/llm/<name>.yaml；轮数超出列表长度时取最后一个；任一模型
        # 构建/调用失败时该轮回退到 self.chat_model。模型实例按需懒加载并缓存。
        # 3+2 策略下共 5 轮：前 3 轮最小改动、后 2 轮兜底，故列出 5 个模型逐轮换用以增加过审多样性。
        self._llm_moderation_rewrite_model_names = [
            "gpt_5_5",
            "claude_opus_4_8",
            "doubao_seed_2_0_pro",
            "gpt_5_5",
            "claude_opus_4_8",
        ]
        self._llm_moderation_rewrite_models: dict = {}  # config_name -> generator | None
        # 多宫格视频生成策略（业务策略层）：底层 video_mode 两条路线都用 refimg2v
        #   "grid2v"     (默认) → 路线 A：N 个 internal_cuts 拼成 1 张合成图（一次图生成）
        #                                  → 视频用 video_mode=refimg2v (1 张大合成图)
        #   "keyframe2v"        → 路线 B：N 个 internal_cuts 各生成 1 张独立关键帧（多次图生成）
        #                                  → 视频用 video_mode=refimg2v (N 张独立参考图 +
        #                                     pipeline 在 prompt 里注入 Cut N→grid 位置)
        _strategy_norm = (multi_panel_strategy or "grid2v").strip().lower()
        if _strategy_norm not in ("grid2v", "keyframe2v"):
            logging.warning(
                f"未知的 multi_panel_strategy={multi_panel_strategy!r}，回退到 'grid2v'"
            )
            _strategy_norm = "grid2v"
        self._multi_panel_strategy = _strategy_norm
        self.composite_grid_generator = CompositeGridGenerator(
            image_generator=self.image_generator,
            image_inference_params=self.image_inference_params,
            working_dir=working_dir,
            composite_max_cuts_per_shot=int(composite_grid_max_cuts_per_shot),
            fallback_on_error=self._composite_grid_fallback_to_standard,
            # 参考图上限传入：低上限模型（cap < 9）的 grid2v 强制 2×2，
            # 避免 3×3 的 9 张 panel 超过 refimg2v 上限。
            max_reference_images=(
                int(max_reference_images) if max_reference_images is not None else None
            ),
        )

        # 多参考生视频模式（multiref2v）— 与宫格生视频互斥。启用时：
        #   1) frames 阶段整体 SKIP（不生成 first_frame.png / last_frame.png / 合成图）；
        #   2) 在 LLM 阶段额外抽取 scenes/props key_elements 并生成参考图；
        #   3) 视频阶段每个 shot 直接 refimg2v，参考图 = 角色 portrait + 场景图 + 道具图。
        self._multiref_enabled = bool(multiref_enabled)
        if self._multiref_enabled and self._composite_grid_enabled:
            logging.warning(
                "⚠️ multiref_enabled=True 与 composite_grid_enabled=True 互斥；"
                "multiref 优先，自动关闭 composite_grid。"
            )
            self._composite_grid_enabled = False

        # ── smartref2v：multiref2v 的"智能继承帧"变体 ──
        # 复用 multiref 的全部基建（跳过 frames、key_elements 抽取、bundle 装配、
        # refimg2v 视频生成），在其之上额外做：
        #   1) 继承父镜直接取自**摄像机树父节点**（cam.parent_shot_idx）——不再单独
        #      用 LLM 判定 continuation_from / is_scene_continuous；
        #   2) 视频阶段按摄像机树拓扑分波调度（父 clip 先生成，树分叉时子镜并行）；
        #   3) 切分父 clip 的"每段末帧" → VLM 选下一镜应承接的那一帧 →
        #      作为高优先级参考图注入 bundle + 指引注入 prompt。
        # smartref 与 multiref 互斥（smartref 优先，自动关闭 multiref 的纯并发链路），
        # 与 composite_grid 互斥（smartref 优先）。multiref2v 自身链路保持不变 ——
        # 仅当 self._smartref_enabled=True 且某 shot 备好继承帧时才有额外行为。
        self._smartref_enabled = bool(smartref_enabled)
        self._smartref_vlm_client = smartref_vlm_client
        # 运行时态：视频阶段拓扑调度用的完成事件 + 每 shot 选定的继承帧。
        self._smartref_video_events: Dict[int, asyncio.Event] = {}
        self._smartref_continuation_ref: Dict[int, dict] = {}
        if self._smartref_enabled:
            if self._multiref_enabled:
                logging.warning(
                    "⚠️ smartref_enabled=True 与 multiref_enabled=True 互斥；"
                    "smartref 优先，自动关闭 multiref 纯并发链路。"
                )
                self._multiref_enabled = False
            if self._composite_grid_enabled:
                logging.warning(
                    "⚠️ smartref_enabled=True 与 composite_grid_enabled=True 互斥；"
                    "smartref 优先，自动关闭 composite_grid。"
                )
                self._composite_grid_enabled = False

        # ── 首尾帧模式（standard 的"去视频转场"变体）──
        # 保留摄像机树（infer_tree=True，与 standard 完全一致：父子边照常 LLM 推断），
        # 但帧阶段换机位时不再调**视频生成模型**做转场抽帧
        # （generate_transition_video → get_new_camera_image），改为直接把父镜帧
        # （优先尾帧、否则首帧）作为图像参考喂给图像模型重绘新机位首帧。
        # 目的：去掉"视频模型对首尾帧生成的影响" —— 批量对比（控制变量）时帧图与视频模型
        # 解耦，视频模型成为干净的受控变量（变视频模型时帧图保持一致）。
        # 属 standard 家族：与 multiref / smartref / composite_grid 互斥（高级模式优先）。
        self._ff_lf_mode_enabled = bool(ff_lf_mode_enabled)
        if self._ff_lf_mode_enabled and (
            self._multiref_enabled or self._smartref_enabled or self._composite_grid_enabled
        ):
            logging.warning(
                "⚠️ ff_lf_mode_enabled=True 与 multiref/smartref/composite_grid 互斥；"
                "高级模式优先，自动关闭 ff_lf_mode。"
            )
            self._ff_lf_mode_enabled = False

        # Per-model 参考图数量上限（来自 video YAML 的 max_reference_images 顶层字段）。
        # None = 不限制（与改造前行为等价，老 YAML 默认）。
        # 影响两条路径：
        #   1) keyframe2v cuts 上限自动收紧到 min(9, cap)；
        #   2) multiref bundle 装配后若超 cap，调一次 LLM 选 N 张最关键参考图。
        # storyboard agent 在 prompt 中也会把这个 cap 告诉 LLM，让规划阶段就受约束。
        try:
            self._max_reference_images: Optional[int] = (
                int(max_reference_images) if max_reference_images is not None else None
            )
            if self._max_reference_images is not None and self._max_reference_images <= 0:
                self._max_reference_images = None
        except (TypeError, ValueError):
            self._max_reference_images = None

        # 路线 B (keyframe2v) 走 image_generator 多次独立调用产出 panel 图，
        # 与 multiref 的 scene/prop 图共享同一个 image_generator 路径，无需新生成器。
        from dramachain_agent.agents.key_elements_extractor import KeyElementsExtractor
        from dramachain_agent.agents.key_element_image_generator import KeyElementImageGenerator
        self.key_elements_extractor = KeyElementsExtractor(chat_model=self.chat_model)
        self.key_element_image_generator = KeyElementImageGenerator(
            image_generator=self.image_generator,
            image_inference_params=self.image_inference_params,
        )

        self.working_dir = working_dir
        os.makedirs(self.working_dir, exist_ok=True)

        if isinstance(self.image_generator, _TrackedGeneratorWrapper):
            self.image_generator._fallback_working_dir = self.working_dir
            # 注入图像内容审核自动改写守卫（覆盖肖像/首尾帧/宫格/关键元素）。
            if getattr(self, "_image_moderation_auto_rewrite", False):
                self.image_generator._moderation_rewriter = self._rewrite_prompt_for_moderation
                self.image_generator._moderation_rewrite_max_rounds = int(
                    self._image_moderation_rewrite_max_rounds or 0
                )
        if isinstance(self.video_generator, _TrackedGeneratorWrapper):
            self.video_generator._fallback_working_dir = self.working_dir

        # 注入 LLM 文本内容审核自动改写守卫（覆盖角色提取/分镜设计等所有走 chat_model.ainvoke
        # 的 LLM 阶段）。改写器与图像/视频同源（_rewrite_text_for_moderation）。
        if getattr(self, "_llm_moderation_auto_rewrite", False) and self.chat_model is not None:
            try:
                self.chat_model._moderation_rewriter = self._rewrite_text_for_moderation
                self.chat_model._moderation_rewrite_max_rounds = int(
                    self._llm_moderation_rewrite_max_rounds or 0
                )
            except Exception as _e:
                logging.warning("注入 LLM 审核改写守卫失败（忽略）: %r", _e)

        self.character_portrait_events = {}
        self.shot_desc_events = {}
        self.frame_events = {}

    @staticmethod
    def _unwrap_retry_error(exc: BaseException) -> BaseException:
        try:
            from tenacity import RetryError
            if isinstance(exc, RetryError) and exc.last_attempt is not None:
                inner = exc.last_attempt.exception()
                if inner is not None:
                    return inner
        except Exception:
            pass
        return exc

    def _write_shot_failed_marker(self, shot_idx: int, kind: str, exc: BaseException):
        shot_dir = os.path.join(self.working_dir, "shots", f"{shot_idx}")
        os.makedirs(shot_dir, exist_ok=True)
        failed_path = os.path.join(shot_dir, f"{kind}_FAILED.txt")
        root = self._unwrap_retry_error(exc)
        try:
            with open(failed_path, "w", encoding="utf-8") as f:
                f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}]\n")
                f.write(f"{type(root).__name__}: {root}\n\n")
                f.write(traceback.format_exc())
        except Exception:
            pass

    def _clear_shot_failed_marker(self, shot_idx: int, kind: str):
        failed_path = os.path.join(self.working_dir, "shots", f"{shot_idx}", f"{kind}_FAILED.txt")
        try:
            if os.path.exists(failed_path):
                os.remove(failed_path)
        except Exception:
            pass

    def _pre_clean_failed_shots(
        self,
        shot_descriptions: List[ShotDescription],
        kind: str,
    ):
        """Resume 前清理：移除旧 FAILED 标记和 0 字节候选文件，让续跑能重新生成。

        kind: "frame" 或 "video"
        """
        cleaned = []
        for sd in shot_descriptions:
            shot_dir = os.path.join(self.working_dir, "shots", str(sd.idx))
            marker = os.path.join(shot_dir, f"{kind}_FAILED.txt")
            if not os.path.exists(marker):
                continue

            # Remove stale FAILED marker — will be re-evaluated after generation
            try:
                os.remove(marker)
            except Exception:
                pass

            if kind == "frame":
                # Purge zero-byte candidate PNGs so they get regenerated
                for frame_type in self._required_frame_types(sd):
                    cand_dir = os.path.join(shot_dir, f"{frame_type}_candidates")
                    if not os.path.isdir(cand_dir):
                        continue
                    for fname in os.listdir(cand_dir):
                        if not fname.endswith(".png"):
                            continue
                        fpath = os.path.join(cand_dir, fname)
                        try:
                            if os.path.getsize(fpath) == 0:
                                os.remove(fpath)
                                print(f"🧹 Removed zero-byte candidate {fpath}")
                        except Exception:
                            pass
            elif kind == "video":
                cand_dir = os.path.join(shot_dir, "video_candidates")
                if os.path.isdir(cand_dir):
                    for fname in os.listdir(cand_dir):
                        if not fname.endswith(".mp4"):
                            continue
                        fpath = os.path.join(cand_dir, fname)
                        try:
                            if os.path.getsize(fpath) == 0:
                                os.remove(fpath)
                                print(f"🧹 Removed zero-byte video candidate {fpath}")
                        except Exception:
                            pass

            cleaned.append(sd.idx)

        if cleaned:
            print(f"🔄 Pre-clean: cleared {kind}_FAILED markers for shots {cleaned}, will retry generation.")

    def _has_internal_cuts(self, shot_description: ShotDescription) -> bool:
        """判断 shot 是否启用宫格合成图模式（internal_cuts ≥ 2）。"""
        # multiref 模式下 internal_cuts 永不生效（与宫格互斥，且 multiref 流程
        # 不存在 internal_cuts 概念）。
        if getattr(self, "_multiref_enabled", False):
            return False
        # 任务级开关：composite_grid.enabled=False 时全局禁用
        if not getattr(self, "_composite_grid_enabled", True):
            return False
        cuts = getattr(shot_description, "internal_cuts", None)
        return bool(cuts) and len(cuts) >= 2

    def _composite_product_ready(self, shot_idx: int) -> bool:
        """该 shot 的多宫格/关键帧产物是否**真正**已就绪。
        grid2v → composite_grid.png；keyframe2v → grid_panels/ 下有 png。
        （adaptive 重生成会先删旧产物，不会被误判为已就绪。）"""
        shot_dir = os.path.join(self.working_dir, "shots", str(shot_idx))
        # 关键前置：最终可用帧产物是 first_frame.png（合成图 / 首块 panel 的镜像）。缺它即说明
        # 该 shot 帧未真正就绪——例如上次仅生成了部分 panel 就失败、只留下**残缺**的 grid_panels/
        # （panel 数不足、无 first_frame）。此时不能因残留目录里有 png 就误判"已就绪"而在续跑时
        # 跳过重生成，否则会直接落到"Frame stage incomplete"秒退（未真正进入重跑）。
        if not os.path.exists(os.path.join(shot_dir, "first_frame.png")):
            return False
        strategy = getattr(self, "_multi_panel_strategy", "grid2v")
        if strategy == "keyframe2v":
            panels = os.path.join(shot_dir, "grid_panels")
            try:
                return os.path.isdir(panels) and any(
                    f.lower().endswith(".png") for f in os.listdir(panels)
                )
            except OSError:
                return False
        return os.path.exists(os.path.join(shot_dir, "composite_grid.png"))

    def _skip_composite_if_resumed(self, shot_idx: int) -> bool:
        """续跑保留：``_resume_keep_existing=True`` 且多宫格/关键帧产物已就绪时，
        设置 first_frame 事件并返回 True，跳过帧重新生成——避免对已成功的 shot
        重复调用图像大模型。仅在续跑场景生效；首跑/原地重跑（产物不存在或已被
        清空）与 adaptive 重生成（先删旧产物）均不受影响。"""
        if not getattr(self, "_resume_keep_existing", False):
            return False
        if not self._composite_product_ready(shot_idx):
            return False
        try:
            if shot_idx in self.frame_events and "first_frame" in self.frame_events[shot_idx]:
                if not self.frame_events[shot_idx]["first_frame"].is_set():
                    self.frame_events[shot_idx]["first_frame"].set()
        except Exception:
            pass
        log_info(f"续跑：Shot {shot_idx} 多宫格/关键帧产物已存在，跳过帧重新生成")
        return True

    def _shot_has_usable_video_local(self, shot_idx: int) -> bool:
        """该 shot 是否已有可用视频产物（video.mp4 或 video_candidates/ 下任一 .mp4）。
        用于续跑跳过已成功 shot 的整段视频阶段（prompt 改写 / 参考装配 / 视频生成）。"""
        shot_dir = os.path.join(self.working_dir, "shots", str(shot_idx))
        if os.path.exists(os.path.join(shot_dir, "video.mp4")):
            return True
        vc = os.path.join(shot_dir, "video_candidates")
        if os.path.isdir(vc):
            try:
                return any(f.lower().endswith(".mp4") for f in os.listdir(vc))
            except OSError:
                return False
        return False

    def _skip_video_if_resumed(self, shot_idx: int) -> bool:
        """续跑保留：``_resume_keep_existing=True`` 且该 shot 已有可用视频时返回 True，
        用于在视频阶段入口直接跳过——避免任何范式（标准 / 宫格 / multiref / smartref）
        为已成功的 shot 重做 prompt 改写、参考图装配、视频生成等大模型调用。
        失败/缺视频的 shot（如 video_FAILED）不会被跳过，照常续跑补齐。"""
        if not getattr(self, "_resume_keep_existing", False):
            return False
        if not self._shot_has_usable_video_local(shot_idx):
            return False
        log_info(f"续跑：Shot {shot_idx} 已有可用视频，跳过视频阶段重新生成")
        return True

    def _shot_requires_last_frame(self, shot_description: ShotDescription) -> bool:
        # multiref 模式：跳过整个 frames 阶段，没有 first/last 概念
        if getattr(self, "_multiref_enabled", False):
            return False
        # 任务级开关 force_ff2v_only=True 时，所有 shot 一律按"无需尾帧"处理；
        # variation_type 的 large/medium 也强制降级到 ff2v
        if getattr(self, "force_ff2v_only", False):
            return False
        # 宫格合成图模式（internal_cuts）走 refimg2v，由合成图驱动节拍，无需 last_frame
        if self._has_internal_cuts(shot_description):
            return False
        return getattr(shot_description, "variation_type", None) in ("medium", "large")

    def _required_frame_types(self, shot_description: ShotDescription) -> List[str]:
        frame_types = ["first_frame"]
        if self._shot_requires_last_frame(shot_description):
            frame_types.append("last_frame")
        return frame_types

    def _is_video_cache_stale(
        self,
        frame_paths: List[str],
        video_path: str,
        shot_idx: int,
    ) -> bool:
        """若参考帧或分镜描述比已缓存的 mp4 更新，则旧视频不可复用。

        否则会出现「index.json / 界面上的参考图已是新图，但 video_*.mp4 仍是旧内容」的不一致。
        常见于：断点续跑、重选帧、共享目录复制后覆盖帧图等场景下仍命中了缓存跳过逻辑。

        注：``_visual_refined_motion_descs.json``（VLM 视觉精修缓存）**不参与** stale
        判定 —— 它落盘在 shot 目录但与视频内容松耦合，纯粹的 prompt 文本辅助，更新它
        不应触发已生成视频回收重生（避免缓存自激：写盘 → mtime 变 → 视频 stale → 重生 →
        再触发 VLM …）。本函数不读它，故天然规避。

        续跑保留：``_resume_keep_existing=True``（断点续跑场景）时，一律保留已存在的
        视频，不做 stale 回收。续跑的语义是"只补失败/缺失的 shot"，已成功的 shot 必须
        原样保留。否则视频阶段会把 ``anchored_motion_desc`` 等元数据回写进
        shot_description.json（mtime 变新）→ 续跑时已成功视频被误判 stale → 全部重生。
        重选帧 / 重抽是另一条流程（会删除旧视频产物使其 cpath 不存在再重生），不依赖此判定。
        """
        if getattr(self, "_resume_keep_existing", False):
            return False
        if not os.path.exists(video_path):
            return False
        try:
            vm = os.path.getmtime(video_path)
        except OSError:
            return True
        for fp in frame_paths:
            try:
                if os.path.exists(fp) and os.path.getmtime(fp) > vm:
                    return True
            except OSError:
                return True
        sd_path = os.path.join(self.working_dir, "shots", f"{shot_idx}", "shot_description.json")
        try:
            if os.path.exists(sd_path) and os.path.getmtime(sd_path) > vm:
                return True
        except OSError:
            return True
        return False

    # ── 自适应时长辅助方法 ──

    def _compute_max_shot_duration(self) -> Optional[int]:
        """Compute the maximum shot duration from model capabilities.

        Returns the max duration (in seconds) the video model can generate
        per shot, or ``None`` when *duration_aware_storyboard* is disabled.
        """
        if not self.duration_aware_storyboard:
            return None

        # 用户在「跨桶」（所选视频模型最长时长能力不一致）时显式指定的分镜最长时长，优先生效。
        _ovr = getattr(self, "_max_shot_duration_override", None)
        if _ovr:
            try:
                return int(_ovr)
            except (TypeError, ValueError):
                pass

        sd = self.supported_durations
        if sd is not None:
            if isinstance(sd, dict):
                # Prefer flf2v mode (first-last-frame-to-video) as it is the
                # actual bottleneck in the pipeline.
                if "flf2v" in sd and sd["flf2v"]:
                    return max(sd["flf2v"])
                # Fallback: take the minimum of the max durations across all modes
                if sd:
                    return min(max(v) for v in sd.values() if v)
            elif isinstance(sd, list) and sd:
                return max(sd)

        # Fallback: use the configured default duration from video_inference_params
        for key in ("duration_seconds", "duration"):
            if key in self.video_inference_params:
                try:
                    return int(self.video_inference_params[key])
                except (TypeError, ValueError):
                    pass
        return None

    def _get_supported_durations_for_mode(self, mode: str) -> Optional[List[int]]:
        """Return the list of allowed duration values for a given video mode."""
        sd = self.supported_durations
        if sd is None:
            return None
        if isinstance(sd, list):
            return sorted(sd)
        if isinstance(sd, dict):
            if mode in sd:
                return sorted(sd[mode])
            return sorted(sd.get("default", []))
        return None

    def _clamp_duration(self, seconds: int, mode: str) -> int:
        """Snap *seconds* to the nearest value in the model's supported list."""
        allowed = self._get_supported_durations_for_mode(mode)
        if not allowed:
            return seconds
        return min(allowed, key=lambda v: abs(v - seconds))

    def _apply_adaptive_duration(self, vparams: dict, shot_idx: int, mode: str) -> dict:
        """Override duration in *vparams* when adaptive mode is active."""
        if not self.adaptive_duration or shot_idx not in self.shot_durations:
            return vparams
        estimated = self.shot_durations[shot_idx]
        clamped = self._clamp_duration(estimated, mode)
        duration_key = "duration_seconds" if "duration_seconds" in vparams else "duration"
        if duration_key in vparams:
            original_type = type(vparams[duration_key])
            vparams[duration_key] = original_type(clamped)
        else:
            vparams[duration_key] = clamped
        return vparams

    async def _estimate_shot_durations(self, shot_descriptions: List[ShotDescription]):
        """Run the LLM-based duration estimator and persist results."""
        durations_path = os.path.join(self.working_dir, "shot_durations.json")
        if os.path.exists(durations_path):
            try:
                with open(durations_path, "r", encoding="utf-8") as f:
                    saved = json.load(f)
                self.shot_durations = {int(k): int(v) for k, v in saved.items()}
                print(f"🚀 Loaded adaptive shot durations from existing file: {self.shot_durations}")
                return
            except Exception:
                pass

        from dramachain_agent.agents.duration_estimator import DurationEstimator, resolve_supported_durations

        default_duration_key = "duration_seconds" if "duration_seconds" in self.video_inference_params else "duration"
        try:
            raw_default = self.video_inference_params.get(default_duration_key, 5)
            default_duration = int(raw_default)
        except (TypeError, ValueError):
            default_duration = 5

        flat_durations = resolve_supported_durations(self.supported_durations, default_duration)

        estimator = DurationEstimator(chat_model=self.chat_model)
        # Pass max_shot_duration only when duration-aware storyboard is active,
        # so the pacing principles are relaxed to match richer shot content.
        synergy_max_duration = self._max_shot_duration if self.duration_aware_storyboard else None
        try:
            self.shot_durations = await estimator.estimate_durations(
                shot_descriptions=shot_descriptions,
                supported_durations=flat_durations,
                max_shot_duration=synergy_max_duration,
            )
            print(f"⏱️ Adaptive duration estimation complete: {self.shot_durations}")
        except Exception as e:
            logging.warning("Duration estimation failed (%s), using default duration for all shots.", e)
            self.shot_durations = {}
            return

        try:
            with open(durations_path, "w", encoding="utf-8") as f:
                json.dump(self.shot_durations, f, ensure_ascii=False, indent=4)
        except Exception:
            pass

    def _requires_last_frame_for_stage(
        self,
        shot_description: ShotDescription,
        *,
        force_last_frame: bool = False,
    ) -> bool:
        # 任务级 force_ff2v_only 优先级高于调用方传入的 force_last_frame：
        # 开关一打死全无 last_frame，连 transition assist 等内部强制路径也不出尾帧
        if getattr(self, "force_ff2v_only", False):
            return False
        return force_last_frame or self._shot_requires_last_frame(shot_description)

    def _resolve_working_path(self, path_value: Optional[str]) -> Optional[str]:
        if not isinstance(path_value, str) or not path_value:
            return None
        expanded = os.path.expanduser(path_value)
        if os.path.isabs(expanded):
            return expanded
        candidates = [
            expanded,
            os.path.join(self.working_dir, expanded),
        ]
        for candidate in candidates:
            normalized = os.path.normpath(candidate)
            if os.path.exists(normalized):
                return normalized
        return os.path.normpath(candidates[-1])

    def _collect_missing_required_portraits(
        self,
        characters: List[CharacterInScene],
        character_portraits_registry: Optional[Dict[str, Dict[str, Dict[str, str]]]],
    ) -> List[Dict[str, List[str]]]:
        missing: List[Dict[str, List[str]]] = []
        registry = character_portraits_registry if isinstance(character_portraits_registry, dict) else {}
        for character in characters:
            # 不可见角色本就不生成肖像（见 generate_character_portraits 的 is_visible 过滤），
            # 故完整性校验同样跳过，避免把"无需生成"误判为"缺失"而中断流水线。
            if not getattr(character, "is_visible", True):
                continue
            entry = registry.get(character.identifier_in_scene)
            missing_views: List[str] = []
            for view in ("front", "side", "back"):
                path_value = entry.get(view, {}).get("path") if isinstance(entry, dict) else None
                resolved_path = self._resolve_working_path(path_value)
                if not resolved_path or not os.path.exists(resolved_path):
                    missing_views.append(view)
            if missing_views:
                missing.append(
                    {
                        "character": character.identifier_in_scene,
                        "missing_views": missing_views,
                    }
                )
        return missing

    def _is_keyframe2v_shot(self, shot_description: ShotDescription) -> bool:
        """该 shot 是否走 keyframe2v（N 张独立关键帧）路线。"""
        return (
            getattr(self, "_multi_panel_strategy", "grid2v") == "keyframe2v"
            and self._has_internal_cuts(shot_description)
        )

    def _keyframe2v_missing_panels(self, shot_description: ShotDescription) -> List[str]:
        """keyframe2v shot 中尚未生成的 panel 列表（如 ``["panel_1"]``）。

        非 keyframe2v shot 返回空。first_frame.png 只是 panel_0 的兼容拷贝，
        无法反映其余 panel 缺失，故完整性判定必须逐 cut 校验 grid_panels/panel_{i}.png。
        """
        if not self._is_keyframe2v_shot(shot_description):
            return []
        shot_dir = os.path.join(self.working_dir, "shots", str(shot_description.idx))
        panels_dir = os.path.join(shot_dir, "grid_panels")
        cuts = getattr(shot_description, "internal_cuts", None) or []
        missing: List[str] = []
        for cut in cuts:
            ci = cut.get("cut_idx") if isinstance(cut, dict) else getattr(cut, "cut_idx", None)
            if ci is None:
                continue
            if not os.path.exists(os.path.join(panels_dir, f"panel_{ci}.png")):
                missing.append(f"panel_{ci}")
        return missing

    def _collect_missing_required_frames(
        self,
        shot_descriptions: List[ShotDescription],
        force_last_frame: bool = False,
    ) -> List[Dict[str, List[str]]]:
        missing: List[Dict[str, List[str]]] = []
        for shot_description in shot_descriptions:
            shot_idx = shot_description.idx
            shot_dir = os.path.join(self.working_dir, "shots", f"{shot_idx}")
            # keyframe2v：逐 panel 校验（first_frame 仅为 panel_0 兼容拷贝，无法反映
            # 其余 panel 缺失——否则某 panel 被审核拦截时会被误判为「已完成」）。
            if self._is_keyframe2v_shot(shot_description):
                kf_missing = self._keyframe2v_missing_panels(shot_description)
                if kf_missing:
                    missing.append(
                        {"shot_idx": shot_idx, "missing_frame_types": kf_missing}
                    )
                continue
            missing_frame_types = [
                frame_type
                for frame_type in (
                    ["first_frame", "last_frame"]
                    if self._requires_last_frame_for_stage(
                        shot_description,
                        force_last_frame=force_last_frame,
                    )
                    else ["first_frame"]
                )
                if not os.path.exists(os.path.join(shot_dir, f"{frame_type}.png"))
            ]
            if missing_frame_types:
                missing.append(
                    {
                        "shot_idx": shot_idx,
                        "missing_frame_types": missing_frame_types,
                    }
                )
        return missing

    def _build_video_prompt(
        self,
        motion_desc: str,
        audio_desc: str,
        video_mode: str,
        inference_params: Optional[Dict] = None,
    ) -> str:
        return build_video_generation_prompt(
            motion_desc=motion_desc,
            audio_desc=audio_desc,
            video_generator_ref=get_video_generator_ref(self.video_generator),
            inference_params=inference_params or self.video_inference_params,
            mode=video_mode,
            style=getattr(self, '_style', ''),
            characters=self._load_characters_for_speaker_normalize(),
        )

    def _load_characters_for_speaker_normalize(self) -> Optional[List[dict]]:
        """读取 working_dir/characters.json 给 speaker 代称统一化用。

        Lazy 缓存到 self._cached_characters_for_speaker，每个 pipeline 实例只读一次盘。
        没有 working_dir / 文件不存在 / 解析失败时返回 None（normalize 会跳过）。
        """
        cached = getattr(self, "_cached_characters_for_speaker", "_unset")
        if cached != "_unset":
            return cached
        result: Optional[List[dict]] = None
        try:
            wd = getattr(self, "working_dir", None)
            if wd:
                cp = os.path.join(wd, "characters.json")
                if os.path.isfile(cp):
                    with open(cp, "r", encoding="utf-8") as f:
                        data = json.load(f) or []
                    if isinstance(data, list):
                        result = [c for c in data if isinstance(c, dict)]
        except Exception:
            result = None
        self._cached_characters_for_speaker = result
        return result

    def _build_composite_grid_video_prompt(
        self,
        shot_description: "ShotDescription",
        inference_params: Optional[Dict] = None,
        video_mode: str = "refimg2v",
        grid_rows: Optional[int] = None,
        grid_cols: Optional[int] = None,
        is_multi_keyframe: Optional[bool] = None,
        refined_motion_descs: Optional[Dict[int, str]] = None,
    ) -> str:
        """
        构建多宫格模式的视频生成 prompt（grid2v 合成图 + keyframe2v 多关键帧共用，
        video_mode 始终为 refimg2v）。

        Storyboard 模板结构详见
        ``utils/grid_video_prompt.build_grid_video_prompt_for_display`` docstring：
          1. Storyboard Content
          2. Storyboard Audio Description（[Sound Effect] only）
          3. Storyboard Dialogue（[Speaker] only，相邻 cut 同句台词合并）
          4. 视频风格要求
          5. 固定收尾约束

        时间戳优先级：
          有 _total（vparams 已被 _apply_adaptive_duration 改写为真实秒数）:
            hints 全有 → hints 视为相对节拍，按 _total / hint_sum 等比缩放
            hints 不全 → _total / N 等分
          无 _total（adaptive off + YAML 也没填）:
            hints 全有 → 用 hints 绝对值（fallback）
            hints 不全 → 不写时间戳，仅写 "Cut k：…" 序号

        keyframe2v 与 grid2v 切片后都按 is_multi_keyframe=True 走"N 张独立关键帧"
        文案；单张 contact-sheet 历史布局按 grid_rows/cols 阅读时序文案。
        is_multi_keyframe 未显式传入时按 grid_rows/cols 兜底推断。

        实际渲染逻辑全部委托给共享 helper（utils/grid_video_prompt.py），与 web 端
        artifacts.py / evaluation.py / edit.py 三处展示路径共用同一份实现，避免漂移。
        """
        # is_multi_keyframe：显式 > 兜底
        if is_multi_keyframe is None:
            is_multi_keyframe = bool(grid_rows and grid_cols)

        # _total 解析：兼容 int / float / str（YAML 里的 duration 可能写成字符串）。
        _total: Optional[float] = None
        if isinstance(inference_params, dict):
            _total = (
                coerce_duration_seconds(inference_params.get("duration_seconds"))
                or coerce_duration_seconds(inference_params.get("duration"))
            )

        return build_grid_video_prompt_for_display(
            shot_desc_data=shot_description.model_dump(),
            is_multi_keyframe=is_multi_keyframe,
            grid_rows=grid_rows,
            grid_cols=grid_cols,
            total_duration=_total,
            style_text=(getattr(self, "_style", "") or "").strip(),
            refined_motion_descs=refined_motion_descs,
            characters=self._load_characters_for_speaker_normalize(),
        )

    def _build_multiref_video_prompt(
        self,
        shot_description: "ShotDescription",
        reference_image_descriptors: List[Tuple[str, str]],
        anchored_motion_desc: Optional[str] = None,
    ) -> str:
        """
        构建多参考生视频（multiref2v）模式的视频生成 prompt。

        ``reference_image_descriptors`` 是按提交给 generator 的顺序排列的
        (image_path, label) 对，label 描述该参考图所代表的元素（角色 / 场景 /
        道具），用于建立"图N → 元素"的对应关系（不再单列在 prompt 顶部，而是
        以 ``<<<image_n>>>`` 锚点形式内联到 motion_desc 的相应描写位置）。

        ``anchored_motion_desc`` 是 ``_build_anchored_motion_desc`` 由 LLM 生成
        的 motion_desc 增强版本：在原句基础上，把"穿浅灰T恤的男子"改成
        "穿浅灰T恤的男子<<<image_1>>>"等，让视频模型直接看到锚点。若该字段为
        空（LLM 失败 fallback 时），退化为：原 motion_desc + 顶部 reference 列表。

        Prompt 结构（与「最终镜头视频生成」约定对齐，但 motion_desc 已改为
        "按事件时序"的连续叙事段落 — 不再显式拆
        camera/subject/space layer，audio 仅由独立的 audio_desc 字段承载）：
            <anchored_motion_desc>            ← 时序叙事，含内联 <<<image_n>>> 锚点
            \\n\\n Audio: <audio_desc>          ← [Sound Effect] / [Speaker] 结构化
            \\n\\n 视频风格要求：<style>
            \\n\\n no music. no subtitles.    ← 末尾固定负面约束
        """
        lines: List[str] = []

        anchored = (anchored_motion_desc or "").strip()
        original_motion = (shot_description.motion_desc or "").strip()
        audio_desc = (shot_description.audio_desc or "").strip()

        # [Speaker] 代称跨 shot 统一化（与 grid 路径同一 helper）
        _chars = self._load_characters_for_speaker_normalize()
        if _chars:
            try:
                from dramachain_agent.utils.speaker_normalize import normalize_speaker_phrases_in_text
                anchored = normalize_speaker_phrases_in_text(anchored, _chars)
                original_motion = normalize_speaker_phrases_in_text(original_motion, _chars)
                audio_desc = normalize_speaker_phrases_in_text(audio_desc, _chars)
            except Exception:
                pass

        # 1) 主体 prompt：优先用带 <<<image_n>>> 锚点的 anchored_motion_desc；
        #    锚点已经把"图N=哪个元素"嵌进各句，无需顶部再单列 reference 列表。
        if anchored:
            lines.append(anchored)
        else:
            # Fallback：anchored 缺失时回退为旧布局 — 顶部列出 reference 标记块，
            # 后接原始 motion_desc。保证视频模型至少能拿到 image_n → 元素 的映射。
            if reference_image_descriptors:
                lines.append(
                    f"This shot uses {len(reference_image_descriptors)} reference image(s):"
                )
                for n, (_path, label) in enumerate(reference_image_descriptors, start=1):
                    lines.append(f"  <<<image_{n}>>>: {label}")
            if original_motion:
                lines.append(original_motion)

        # 2) Voice Style（音色）— 与 standard / grid 路径一致：为本 shot 出现的说话
        #    角色列出绑定的 voice_style，放在台词（Audio）之前，使音频可用的视频模型
        #    能把"声音→说话人"对应上。无 voice_style / 无匹配说话人时不输出该段。
        #    之前 multiref/smartref 漏了这一段，导致音色信息没进 prompt。
        if _chars and audio_desc:
            try:
                from dramachain_agent.utils.speaker_normalize import build_voicestyle_lines
                _vs = build_voicestyle_lines(audio_desc.splitlines(), _chars)
                if _vs:
                    lines.append("Voice Style\n" + "\n".join(_vs))
            except Exception:
                pass

        # 3) Audio —— 新范式下 anchored 正文已把 {台词}/<音效> 内联，不再单列 Audio 段；
        #    仅当 anchored 缺失(LLM 失败回退到原始 motion_desc)时，才补一个 Audio 段兜底，
        #    避免丢失台词/音效信息。
        if not anchored and audio_desc:
            lines.append(f"Audio: {audio_desc}")

        # 4) 风格
        style_text = (getattr(self, "_style", "") or "").strip()
        if style_text:
            lines.append(f"视频风格要求：{style_text}")

        # 5) 负面约束（始终适用）：不要配乐、不要字幕
        lines.append("no music. no subtitles.")

        return "\n\n".join(lines)

    async def _build_anchored_motion_desc(
        self,
        shot_description: "ShotDescription",
        reference_image_descriptors: List[Tuple[str, str]],
    ) -> str:
        """让 VLM 看实际参考图后，产出 multiref/smartref 的视频 prompt 正文。

        新范式（与旧版"仅插 <<<image_n>>> 锚点"不同）：把一个 shot 整合成
          - 按「镜头N：」切分的快节奏短镜头；
          - 内联 <<<image_k>>> 参考图锚点；
          - 台词以 {台词} 内联、音效以 <音效> 内联（不再单列 Audio 段）；
          - 依据所附参考图校正与图不符的方位/外观措辞。

        为什么需要 VLM：参考图 label 用 ``identifier_in_scene``（如"爸爸"）与视图，
        而 motion_desc 用服化外貌/动作语义；对齐 + 切镜 + 台词音效内联规则化解不出来，
        且要看实际图片才能校正左右/朝向等。

        Args:
            shot_description: 当前 shot；提供 motion_desc / audio_desc / visual_desc。
            reference_image_descriptors: 已按 generator 提交顺序排好的 (path, label) 对；
                锚点编号 1..N 与该列表索引一致。图片本体由 path 解析后以多模态喂给模型。

        Returns:
            整合后的视频 prompt 正文字符串。LLM 失败 / 输出无合法锚点时返回 ``""``，
            调用方据此走 fallback（顶部 reference 列表 + 原 motion_desc + 单列 Audio 段）。
        """
        from pydantic import BaseModel as _BM, Field as _F
        from dramachain_agent.utils.structured_output import build_schema_instruction as _bsi
        from dramachain_agent.utils.image import resolve_image_ref_for_llm

        original = (shot_description.motion_desc or "").strip()
        if not original or not reference_image_descriptors:
            return ""
        audio_desc = (shot_description.audio_desc or "").strip()

        n_refs = len(reference_image_descriptors)

        class _AnchoredResp(_BM):
            anchored_motion_desc: str = _F(
                description=(
                    "整合后的中文视频 prompt 正文：把本 shot 拆成若干「镜头N：」短镜头，"
                    f"内联 <<<image_k>>>(k∈1..{n_refs}) 参考图锚点、用 {{台词}} 内联台词、"
                    "用 <音效> 内联音效；忠实于原始 motion_desc / audio_desc 的内容与语序，"
                    "不新增剧情、不翻译，只做重组(镜头切分 + 锚点 + 台词/音效内联 + 必要的"
                    "方位/外观校正)。"
                ),
            )

        format_instructions = _bsi(_AnchoredResp)
        system_content = (
            "[角色]\n"
            "你是短剧视频分镜导演 + 视频生成 prompt 编排器。你会收到：一个 shot 的运动"
            "描述(motion_desc，含内嵌台词)、结构化音频(audio_desc：[Sound Effect] 音效 + "
            "[Speaker] 台词)、以及 N 张参考图(实际图片已附上，编号 1..N 对应 <<<image_k>>>)。"
            "你要把它们整合成**一段可直接下发给视频模型的中文 prompt 正文**。\n\n"
            "[输出范式 —— 严格遵守]\n"
            "1. 镜头切分：把这一 shot 拆成若干快节奏短镜头，用「镜头1：」「镜头2：」…标注"
            "(网剧式多视角/快切，按 motion_desc 的动作节拍切，通常 2-4 个)。可在「镜头1：」"
            "之前写一句简短的总体运镜风格(可选)。\n"
            "2. 参考图锚点：在描述某元素的短语正后方内联 <<<image_k>>>(紧贴名词，中文不加"
            "空格)。覆盖角色 portrait / 场景 / 道具三类；同一元素多视图按视角语义分别锚点；"
            "每个 image_k 至少出现一次；编号不得超出 [1.." + f"{n_refs}]。\n"
            "3. 台词内联：把台词原文用花括号 {台词} 内联到对应镜头的说话处——**只保留台词"
            "正文**，去掉说话人名与情绪标签(情绪/音色交给后续 Voice Style 段)。motion_desc 里"
            "已有的中文引号台词也一律改写成 {…} 形式。\n"
            "4. 音效内联：把 [Sound Effect] 的音效用尖括号 <音效> 内联到相应时刻"
            "(通常放在该镜头动作的末尾，可多个并列，如 <沉重喘息声> <马蹄踉跄声>)。\n"
            "5. 图像一致性：依据所附参考图校正与图不符的方位/外观措辞(左右/前后景/朝向/"
            "服饰颜色/道具状态)。例如参考图里人物在画面左侧，就不要写成「画面右侧的XXX」。\n"
            "6. 忠实：不新增剧情、不翻译、保持中文叙事风格；只做重组(镜头切分 + 锚点 + "
            "{台词}/<音效> 内联 + 必要的方位校正)，不要凭空扩写。\n"
            "7. 锚点格式严格为 `<<<image_k>>>`(三层尖括号、小写 image、k 为 1-based 整数)，"
            "紧贴名词短语；同一处多个锚点可连写，如 `荔枝筐<<<image_7>>><<<image_8>>>`。\n\n"
            "[输出]\n"
            f"{format_instructions}"
        )

        visual_desc = (shot_description.visual_desc or "").strip()
        # 多模态 user content：先给概述，再「label 文本 + 实际参考图」逐张交替，
        # 最后给 motion_desc + audio_desc。让模型看到每个 <<<image_k>>> 对应的真实画面，
        # 据此切镜头、放锚点、内联 {台词}/<音效>，并校正与图不符的方位/外观措辞。
        human_content: List[Dict] = []
        human_content.append({
            "type": "text",
            "text": (
                f"<SHOT_VISUAL_DESC>\n{visual_desc}\n</SHOT_VISUAL_DESC>\n\n"
                f"以下是本 shot 的 {n_refs} 张参考图（编号 1..{n_refs}，与 <<<image_k>>> 一一对应）。"
                "每张图前给出它代表的元素 label，请结合图片实际画面放置锚点并校正与图不符的措辞："
            ),
        })
        for i, (_p, label) in enumerate(reference_image_descriptors, start=1):
            human_content.append({"type": "text", "text": f"<<<image_{i}>>> = {label}"})
            try:
                _url = resolve_image_ref_for_llm(_p)
                human_content.append({"type": "image_url", "image_url": {"url": _url}})
            except Exception as _img_e:
                logging.warning(
                    f"_build_anchored_motion_desc: 解析参考图 #{i} ({_p}) 失败 "
                    f"({type(_img_e).__name__}: {_img_e})，该图退化为纯文本 label"
                )
        human_content.append({
            "type": "text",
            "text": (
                f"<MOTION_DESC>\n{original}\n</MOTION_DESC>\n\n"
                f"<AUDIO_DESC>\n{audio_desc or '(无)'}\n</AUDIO_DESC>\n\n"
                "请按输出范式：①拆成「镜头N：」短镜头；②内联 <<<image_k>>> 锚点；"
                "③把台词改成 {台词} 内联到对应镜头；④把音效改成 <音效> 内联；"
                "⑤据参考图校正方位/外观。按 schema 输出整合后的中文 prompt 正文。"
            ),
        })

        messages = [
            {"role": "system", "content": system_content},
            {"role": "user", "content": human_content},
        ]

        try:
            resp: _AnchoredResp = await self.chat_model.ainvoke(
                messages=messages, response_format=_AnchoredResp
            )
        except Exception as e:
            logging.warning(
                f"_build_anchored_motion_desc LLM call failed "
                f"({type(e).__name__}: {e})"
            )
            return ""

        out = (getattr(resp, "anchored_motion_desc", "") or "").strip()
        if not out:
            return ""

        # 校验：至少出现一次任何 <<<image_k>>>，且没有越界 k。
        import re as _re
        anchors = _re.findall(r"<<<image_(\d+)>>>", out)
        if not anchors:
            logging.warning(
                "_build_anchored_motion_desc: no <<<image_k>>> anchors found "
                "in LLM output; falling back to top-list layout"
            )
            return ""
        bad = [k for k in anchors if not (1 <= int(k) <= n_refs)]
        if bad:
            logging.warning(
                f"_build_anchored_motion_desc: anchor indices out of range "
                f"{bad} (valid 1..{n_refs}); falling back to top-list layout"
            )
            return ""

        return out

    async def _build_anchored_visual_descs(
        self,
        cuts: List[Dict[str, Any]],
        reference_image_descriptors: List[Tuple[str, str]],
    ) -> Dict[int, str]:
        """让 VLM 看实际参考图后，在 ``cut.visual_desc`` 中注入 ``<<<image_n>>>`` 锚点。

        与 ``_build_anchored_motion_desc`` 同源，但作用对象是分镜关键帧的
        ``visual_desc``（描述每张分镜画面的静态外观）而非视频 ``motion_desc``。
        grid2v / keyframe2v 路线下，多张参考图（场景 + 角色 portraits）一起
        喂给 image_generator；图像生成依赖 ``<<<image_n>>>`` 锚点把画面里
        的元素对应到具体参考图。

        **每张参考图的实际画面会随 prompt 一起喂给模型**，故模型除放锚点外，还会
        校正与参考图不符的方位/外观措辞（如左右颠倒）。

        - 一次 LLM 调用处理一个 shot 内的全部 cuts（参考图集合相同）。
        - 失败 / 校验不过 / 输出格式错误 → 返回 ``{}``，调用方 fallback 到原始
          ``cut.visual_desc``。

        Args:
            cuts: dict 形式的 internal_cuts 列表（含 ``cut_idx`` + ``visual_desc``）。
            reference_image_descriptors: ``(path, label)`` 顺序对，锚点编号 1..N
                与该列表索引一致。

        Returns:
            ``{cut_idx -> anchored_visual_desc}``。命中的 cut_idx 走 anchored 文本，
            未命中的走 fallback。空 dict 表示整批失败。
        """
        from pydantic import BaseModel as _BM, Field as _F
        from dramachain_agent.utils.structured_output import build_schema_instruction as _bsi
        from dramachain_agent.utils.image import resolve_image_ref_for_llm

        if not cuts or not reference_image_descriptors:
            return {}

        n_refs = len(reference_image_descriptors)
        n_cuts = len(cuts)
        valid_cut_idxs = sorted({int(c.get("cut_idx", i)) for i, c in enumerate(cuts) if isinstance(c, dict)})

        class _AnchoredCut(_BM):
            cut_idx: int = _F(description="对应 internal_cuts 的 cut_idx（0-based）")
            anchored_visual_desc: str = _F(
                description=(
                    f"该 cut 的 visual_desc 文本，按规则注入 <<<image_k>>> "
                    f"(k ∈ 1..{n_refs}) 锚点。叙事内容、句序、风格基本保持不变，"
                    "只插入锚点标记；但允许对与所附参考图实际画面不符的方位/外观"
                    "措辞做最小校正（如参考图里人物在画面左侧，就不要写成「画面右侧的XXX」）。"
                ),
            )

        class _AnchoredCutsResp(_BM):
            cuts: List[_AnchoredCut] = _F(
                description=f"按 cut_idx 升序排列的 {n_cuts} 个 anchored cut。",
            )

        cut_blocks: List[str] = []
        for c in cuts:
            if not isinstance(c, dict):
                continue
            ci = int(c.get("cut_idx", 0))
            vd = (c.get("visual_desc") or "").strip()
            cut_blocks.append(f"<CUT cut_idx={ci}>\n{vd}\n</CUT>")
        cuts_user_block = "\n".join(cut_blocks)

        format_instructions = _bsi(_AnchoredCutsResp)
        system_content = (
            "[Role]\n"
            "You are an image-prompt editor. You receive N visual descriptions "
            "for N keyframe stills of one shot, and a numbered list of reference "
            "images (scene + character portraits) — the ACTUAL image for each "
            "reference is attached. Your job is to insert `<<<image_k>>>` anchors "
            "into each visual_desc so that the image generator can directly map "
            "elements in the prose to specific reference images, AND to keep the "
            "wording consistent with what each reference image actually shows.\n\n"
            "[Rules]\n"
            "1. Primarily insert anchors INLINE — do NOT add a top-level list of "
            "references; do NOT summarise, re-order, or translate the prose. "
            "Beyond anchors, you MAY make MINIMAL edits ONLY to fix spatial / "
            "positional / appearance wording that contradicts the attached "
            "reference image (see Rule 7). Leave everything else verbatim.\n"
            "2. Match by semantics, not by literal name. Reference labels use "
            "identifiers like `<爸爸>` or `[Element_Tavern_Scene]`, but the "
            "visual_desc uses appearance words (e.g. \"穿浅灰T恤的女子\", "
            "\"昏暗的酒馆内堂\"). Map them by meaning AND by what the attached "
            "image shows.\n"
            "3. Cover ALL categories of references when applicable:\n"
            "   - scene reference → anchor right after the location/space phrase "
            "(e.g. \"昏暗的酒馆内堂<<<image_1>>>\");\n"
            "   - character portraits → anchor right after the appearance phrase "
            "of that character (e.g. \"…的男子<<<image_2>>>\").\n"
            "4. Each anchor `<<<image_k>>>` may appear ZERO or more times in any "
            "given cut — only anchor when the corresponding element is actually "
            "described in that cut. (E.g. a scene anchor goes in every cut where "
            "the location is named, but a character anchor only in cuts where "
            "that character is visible.) Do NOT invent indices outside [1.."
            f"{n_refs}].\n"
            "5. Anchor format is exactly `<<<image_k>>>` (triple angle brackets, "
            "lowercase \"image\", k is a 1-based integer). Place anchors "
            "immediately adjacent to the noun phrase, with no extra spaces in "
            "Chinese text.\n"
            "6. Output the SAME number of cuts as input, with cut_idx preserved.\n"
            "7. IMAGE CONSISTENCY: read each attached reference image and make "
            "sure the anchored text does not contradict it. In particular, fix "
            "any positional / directional wording that disagrees with the image — "
            "e.g. if image_k shows the character on the LEFT, never describe them "
            "as \"画面右侧的XXX\"; align left/right/foreground/background, facing "
            "direction, clothing colour and prop state to the image. Make ONLY "
            "such corrective edits; do not otherwise rewrite the sentence.\n\n"
            "[Output]\n"
            f"{format_instructions}"
        )

        # 多模态 user content：先逐张给出「label 文本 + 实际参考图」，再给全部 cut 的
        # visual_desc。让模型看到每个 <<<image_k>>> 对应的真实画面，从而正确放锚点并
        # 校正与图不符的方位/外观措辞。
        human_content: List[Dict] = []
        human_content.append({
            "type": "text",
            "text": (
                f"以下是本 shot 的 {n_refs} 张参考图（编号 1..{n_refs}，与 <<<image_k>>> 一一对应）。"
                "每张图前给出它代表的元素 label："
            ),
        })
        for i, (_p, label) in enumerate(reference_image_descriptors, start=1):
            human_content.append({"type": "text", "text": f"<<<image_{i}>>> = {label}"})
            try:
                _url = resolve_image_ref_for_llm(_p)
                human_content.append({"type": "image_url", "image_url": {"url": _url}})
            except Exception as _img_e:
                logging.warning(
                    f"_build_anchored_visual_descs: 解析参考图 #{i} ({_p}) 失败 "
                    f"({type(_img_e).__name__}: {_img_e})，该图退化为纯文本 label"
                )
        human_content.append({
            "type": "text",
            "text": (
                f"<CUTS count={len(cuts)}>\n{cuts_user_block}\n</CUTS>\n\n"
                "请按规则给每个 cut 的 visual_desc 注入 <<<image_k>>> 锚点，"
                "并在与参考图不一致处校正方位/外观措辞，按 schema 输出。"
            ),
        })

        messages = [
            {"role": "system", "content": system_content},
            {"role": "user", "content": human_content},
        ]

        try:
            resp: _AnchoredCutsResp = await self.chat_model.ainvoke(
                messages=messages, response_format=_AnchoredCutsResp
            )
        except Exception as e:
            logging.warning(
                f"_build_anchored_visual_descs LLM call failed "
                f"({type(e).__name__}: {e})"
            )
            return {}

        out: Dict[int, str] = {}
        import re as _re
        for ac in (getattr(resp, "cuts", None) or []):
            ci = int(getattr(ac, "cut_idx", -1))
            avd = (getattr(ac, "anchored_visual_desc", "") or "").strip()
            if ci not in valid_cut_idxs or not avd:
                continue
            anchors = _re.findall(r"<<<image_(\d+)>>>", avd)
            bad = [k for k in anchors if not (1 <= int(k) <= n_refs)]
            if bad:
                logging.warning(
                    f"_build_anchored_visual_descs cut {ci}: anchor indices "
                    f"out of range {bad} (valid 1..{n_refs}); skip this cut"
                )
                continue
            out[ci] = avd
        if not out:
            logging.warning(
                "_build_anchored_visual_descs: empty result — fallback to raw visual_desc"
            )
        return out

    async def _build_visual_refined_motion_descs(
        self,
        shot_description: "ShotDescription",
        panel_paths: List[str],
    ) -> Dict[int, str]:
        """让 VLM 看 N 张分镜 panel 图后，重写每个 cut 的 motion_desc。

        重点关注：
          1) cut 内画面与原 motion_desc 文本的视觉一致性微调（角色姿态、道具状态、
             场景细节以图为准）；
          2) cut N 末段镜头如何衔接到 cut N+1 的开局画面（折叠进 motion_desc 末尾，
             例如"末段镜头开始向左平移，为下一镜的右入做衔接"）；最后一 cut 仅含
             末段定格画面。

        Args:
            shot_description: 当前 shot；提供 internal_cuts 原 motion_desc / cut_idx。
            panel_paths: 已按 cut_idx 顺序排好的 N 张 panel 图绝对路径。

        Returns:
            Dict[cut_idx, refined_motion_desc]。VLM 失败 / 越界 / 空输出时返回 {}，
            调用方据此走 fallback（用原 motion_desc）。
        """
        from pydantic import BaseModel as _BM, Field as _F
        from dramachain_agent.utils.structured_output import build_schema_instruction as _bsi
        from dramachain_agent.utils.image import resolve_image_ref_for_llm

        cuts_raw = getattr(shot_description, "internal_cuts", None) or []
        cuts: List = []
        try:
            from dramachain_agent.interfaces.internal_cut import InternalCut as _IC
            for entry in cuts_raw:
                if isinstance(entry, dict):
                    cuts.append(_IC.model_validate(entry))
                else:
                    cuts.append(entry)
            cuts.sort(key=lambda c: c.cut_idx)
        except Exception:
            return {}

        if not cuts or not panel_paths:
            return {}
        if len(cuts) != len(panel_paths):
            log_warn(
                f"_build_visual_refined_motion_descs: cuts ({len(cuts)}) "
                f"与 panel_paths ({len(panel_paths)}) 数量不一致，跳过"
            )
            return {}

        N = len(cuts)
        valid_cut_idxs = {int(c.cut_idx) for c in cuts}

        class _CutRefined(_BM):
            cut_idx: int = _F(..., description="对应 internal_cuts 的 cut_idx")
            motion_desc: str = _F(
                ...,
                description=(
                    "重写后的 motion_desc。包含：(a) cut 内画面动作（与原 motion_desc "
                    "保持叙事意图，仅在画面对不上时按图微调）；(b) 处理与下一 cut 的衔接（最后一 cut 跳过此项）：\n"
                    "  - **连贯衔接（紧密相连）**：当本帧与下一帧画面在场景/主体/视角上高度连贯（同一场景、"
                    "    主体连续动作、构图渐变）时，**不要**写显式切镜句，而是把本 cut 的动作和镜头运动"
                    "    自然延伸到下一 panel 开局，整段读起来像一个流畅的长镜头。\n"
                    "  - **切镜衔接（视觉跳跃）**：当本帧与下一帧之间存在场景切换、时间跳跃、主体更换、"
                    "    机位剧烈变化时，在末段折叠一句明确的镜头调度（推/拉/摇/移/切/焦点转移/主体入画方向），"
                    "    如\"末段镜头开始向左平移，为下一镜的右入做衔接\"。\n"
                    "保留原文的中文描写风格、不要翻译、不要新增剧情。"
                ),
            )

        class _VisualRefinedResp(_BM):
            cuts: List[_CutRefined] = _F(
                ...,
                description=f"按 cut_idx 升序排列的 {N} 个 refined cut；cut_idx 必须与输入完全对应。",
            )

        format_instructions = _bsi(_VisualRefinedResp)
        system_content = (
            "[Role]\n"
            "你是电影分镜导演与镜头调度专家。你将收到一个 shot 的 N 张实际分镜帧画面（panel）"
            "及每帧对应的原 motion_desc 文本。你的任务是审视画面与文本的一致性，并重写每帧的 "
            "motion_desc，**特别关注跨 cut 的镜头衔接策略**。\n\n"
            "[Rules]\n"
            "1. 画面与原文不一致时以图为准微调（角色姿态、道具状态、场景细节、构图）。\n"
            "2. **关键判断**：对每对相邻 panel（cut N 与 cut N+1），先判断它们是否在视觉上紧密相连——\n"
            "   即同一场景、同一主体的连续动作、构图/机位仅发生渐变或小幅推进。\n"
            "3. 衔接策略二选一（最后一 cut 跳过此项，保留末段定格画面描写）：\n"
            "   (a) **连贯衔接（推荐用于紧密相连的相邻帧）**：把本 cut 的动作与镜头运动自然延伸至\n"
            "       下一 panel 的开局，整段读起来像一段流畅的长镜头，**不写**\"切到下一镜\"\"为下一镜衔接\"\n"
            "       这类显式切镜措辞——动作本身就是桥梁。\n"
            "       例：\"主角缓步走向门口，镜头跟随他的脚步同步右移，他的手已经触到门把。\"\n"
            "       （下一帧自然就是手推开门的画面，无需另起一句衔接。）\n"
            "   (b) **切镜衔接（用于视觉跳跃：场景切换/时间跳跃/主体更换/机位剧变）**：在末段折叠一句\n"
            "       明确的镜头调度（推 / 拉 / 摇 / 移 / 切 / 焦点转移 / 主体入画方向），\n"
            "       例：\"末段镜头从主体身后向右缓推，为下一镜的左入做衔接。\"\n"
            "4. 优先选择 (a)；只有当画面真的存在跳跃（不同地点 / 不同时间 / 不同主体 / 机位剧变）时才用 (b)。\n"
            "5. 保持中文描写风格与原文长度量级一致。**不要新增剧情、不要重写完整段落、不要翻译。**\n"
            "6. 输出必须包含全部 cut_idx，与输入数量一致。\n\n"
            "[Output]\n"
            f"{format_instructions}"
        )

        # 多模态 user content：每个 cut 一段文本 + 一张图，按 cut_idx 顺序交替。
        human_content: List[Dict] = []
        human_content.append({
            "type": "text",
            "text": f"以下是 shot 的 {N} 张分镜帧（按 cut_idx 升序）。",
        })
        for i, c in enumerate(cuts):
            md = (getattr(c, "motion_desc", None) or getattr(c, "visual_desc", None) or "").strip()
            human_content.append({
                "type": "text",
                "text": f"=== Cut {c.cut_idx} 原 motion_desc ===\n{md}",
            })
            try:
                _url = resolve_image_ref_for_llm(panel_paths[i])
            except Exception as e:
                log_warn(
                    f"_build_visual_refined_motion_descs: 解析 panel #{i} 失败 "
                    f"({type(e).__name__}: {e})，跳过 VLM 步骤"
                )
                return {}
            human_content.append({
                "type": "image_url",
                "image_url": {"url": _url},
            })
        human_content.append({
            "type": "text",
            "text": "请按上面规则重写每个 cut 的 motion_desc，按 schema 输出。",
        })

        messages = [
            {"role": "system", "content": system_content},
            {"role": "user", "content": human_content},
        ]

        try:
            resp: _VisualRefinedResp = await self.chat_model.ainvoke(
                messages=messages, response_format=_VisualRefinedResp
            )
        except Exception as e:
            log_warn(
                f"_build_visual_refined_motion_descs LLM call failed "
                f"({type(e).__name__}: {e})"
            )
            return {}

        refined: Dict[int, str] = {}
        for r in (getattr(resp, "cuts", None) or []):
            try:
                ci = int(r.cut_idx)
            except (TypeError, ValueError):
                continue
            md = (getattr(r, "motion_desc", "") or "").strip()
            if not md:
                continue
            refined[ci] = md

        # 校验：cut_idx 集合必须与输入完全一致；任一缺失即视为输出不可信，整体回退。
        if set(refined.keys()) != valid_cut_idxs:
            log_warn(
                f"_build_visual_refined_motion_descs: 输出 cut_idx {sorted(refined.keys())} "
                f"与输入 {sorted(valid_cut_idxs)} 不一致，回退"
            )
            return {}

        log_ok(
            f"_build_visual_refined_motion_descs: shot {shot_description.idx} "
            f"VLM 重写 {len(refined)} 个 cut 完成"
        )
        return refined

    async def _load_or_build_visual_refined_motion_descs(
        self,
        shot_description: "ShotDescription",
        panel_paths: List[str],
        build_if_missing: bool = True,
    ) -> Dict[int, str]:
        """带指纹缓存与 HITL 跳过的 ``_build_visual_refined_motion_descs`` 包装。

        缓存文件：``shots/<idx>/_visual_refined_motion_descs.json``，与 shot 同目录
        但**独立于 shot_description.json**，避免触发视频缓存自激（_is_video_cache_stale
        基于 shot_description.json mtime 判定）。

        指纹由 (panel mtimes, internal_cuts.motion_desc 内容 hash) 组成，任一变化即失效重跑。

        HITL 优先：shot_description.json 含 ``_video_prompt_override`` 时直接返回 {}，
        让用户手编 prompt 是最高优先级语义。

        ``build_if_missing``: 缓存未命中时是否调 VLM 重建。主路径传 True；cascade /
        regen 路径传 False（regen 已是用户主动触发，不引入额外 VLM 延迟，仅复用之前
        跑过的精修结果）。
        """
        import hashlib
        import json as _json

        shot_dir = os.path.join(self.working_dir, "shots", str(shot_description.idx))
        os.makedirs(shot_dir, exist_ok=True)
        cache_path = os.path.join(shot_dir, "_visual_refined_motion_descs.json")
        desc_path = os.path.join(shot_dir, "shot_description.json")

        # HITL 优先：用户编辑过 prompt 就跳过 VLM 重写。
        try:
            if os.path.isfile(desc_path):
                with open(desc_path, "r", encoding="utf-8") as f:
                    _raw = _json.load(f) or {}
                if (_raw.get("_video_prompt_override") or "").strip():
                    log_info(
                        f"shot {shot_description.idx} 含 _video_prompt_override，跳过 VLM 视觉精修"
                    )
                    return {}
        except Exception:
            pass

        # 计算指纹
        try:
            panel_mtimes = [round(os.path.getmtime(p), 3) for p in panel_paths]
        except OSError as e:
            log_warn(f"_load_or_build_visual_refined: 读 panel mtime 失败 ({e})，跳过 VLM")
            return {}

        cuts_raw = getattr(shot_description, "internal_cuts", None) or []
        cuts_text_blob = "\n||\n".join(
            ((getattr(c, "motion_desc", None) if not isinstance(c, dict) else c.get("motion_desc")) or "")
            for c in cuts_raw
        )
        cuts_hash = hashlib.sha256(cuts_text_blob.encode("utf-8")).hexdigest()

        # 命中缓存？
        if os.path.isfile(cache_path):
            try:
                with open(cache_path, "r", encoding="utf-8") as f:
                    cached = _json.load(f) or {}
                fp = cached.get("fingerprint") or {}
                if (
                    fp.get("panel_mtimes") == panel_mtimes
                    and fp.get("cuts_content_hash") == cuts_hash
                ):
                    refined_raw = cached.get("refined") or {}
                    refined = {}
                    for k, v in refined_raw.items():
                        try:
                            refined[int(k)] = v
                        except (TypeError, ValueError):
                            continue
                    if refined:
                        log_info(
                            f"shot {shot_description.idx} 复用 _visual_refined_motion_descs.json"
                            f"（{len(refined)} 个 cut）"
                        )
                        return refined
            except Exception as e:
                log_warn(f"读 {cache_path} 失败 ({type(e).__name__}: {e})，重跑 VLM")

        # cache miss + 不允许重建 → 直接 fallback
        if not build_if_missing:
            return {}

        # 调 VLM
        refined = await self._build_visual_refined_motion_descs(
            shot_description=shot_description,
            panel_paths=panel_paths,
        )
        if not refined:
            return {}

        # 落盘
        marker = ""
        try:
            _m = getattr(getattr(self.chat_model, "init_args", None), "marker", None)
            if not isinstance(_m, str):
                _m = getattr(self.chat_model, "marker", None)
            if isinstance(_m, str):
                marker = _m
        except Exception:
            pass
        payload = {
            "fingerprint": {
                "panel_mtimes": panel_mtimes,
                "cuts_content_hash": cuts_hash,
            },
            "refined": {str(k): v for k, v in refined.items()},
            "vlm_marker": marker,
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        try:
            with open(cache_path, "w", encoding="utf-8") as f:
                _json.dump(payload, f, ensure_ascii=False, indent=2)
        except Exception as e:
            log_warn(f"写 {cache_path} 失败 ({type(e).__name__}: {e})，本次仍生效但下次会重跑")

        return refined

    def _resolve_video_prompt(
        self,
        shot_description: "ShotDescription",
        video_mode: str,
        inference_params: Optional[Dict] = None,
        grid_params: Optional[Dict] = None,
        is_multi_keyframe: bool = False,
        refined_motion_descs: Optional[Dict[int, str]] = None,
    ) -> str:
        """Return the video prompt, preferring a HITL override if present.

        Also reads the latest ``motion_desc`` from disk in case it was
        updated by a cascade after the in-memory ShotDescription was loaded.

        ``is_multi_keyframe=True`` 表示路线 B（keyframe2v / N 张独立关键帧）；
        ``is_multi_keyframe=False`` 是路线 A 的 contact-sheet 合成图（或非宫格场景）。
        旧 ``grid_params`` 字段已废弃，仅为向前兼容保留 — 真要走 keyframe2v
        请显式传 ``is_multi_keyframe=True``。

        ``refined_motion_descs``: 可选 ``{cut_idx: refined_motion_desc}``，由
        ``_load_or_build_visual_refined_motion_descs`` VLM 视觉精修步骤产出。
        命中时优先替代原 motion_desc；缺失走原文。HITL override 仍优先级最高。
        """
        shot_dir = os.path.join(self.working_dir, "shots", str(shot_description.idx))
        desc_path = os.path.join(shot_dir, "shot_description.json")
        # 多宫格模式（路线 A composite-image / 路线 B multi-keyframe 都用底层
        # video_mode=refimg2v，由 internal_cuts 触发；路线差异由 is_multi_keyframe 决定）
        # 共用同一套节拍化 prompt（live action / Cut 1→N / no music / no subtitles）
        if (
            video_mode == "refimg2v"
            and self._has_internal_cuts(shot_description)
        ):
            try:
                with open(desc_path, "r", encoding="utf-8") as f:
                    raw = json.load(f) or {}
                override = raw.get("_video_prompt_override")
                if override:
                    style_text = getattr(self, "_style", "").strip()
                    if style_text:
                        return f"{override}\n视频风格要求：{style_text}"
                    return override
            except Exception:
                pass
            return self._build_composite_grid_video_prompt(
                shot_description=shot_description,
                inference_params=inference_params,
                video_mode=video_mode,
                is_multi_keyframe=is_multi_keyframe,
                refined_motion_descs=refined_motion_descs,
            )

        motion_desc = shot_description.motion_desc
        audio_desc = shot_description.audio_desc
        try:
            with open(desc_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            override = raw.get("_video_prompt_override")
            if override:
                style_text = getattr(self, '_style', '').strip()
                if style_text:
                    return f"{override}\n视频风格要求：{style_text}"
                return override
            if "motion_desc" in raw and isinstance(raw["motion_desc"], str):
                motion_desc = raw["motion_desc"]
            if "audio_desc" in raw and isinstance(raw["audio_desc"], str):
                audio_desc = raw["audio_desc"]
        except Exception:
            pass
        from dramachain_agent.utils.image import strip_script_ref_image_tags
        motion_desc = strip_script_ref_image_tags(motion_desc)
        return self._build_video_prompt(
            motion_desc=motion_desc,
            audio_desc=audio_desc,
            video_mode=video_mode,
            inference_params=inference_params,
        )

    async def _rewrite_prompt_for_moderation(
        self,
        prompt: str,
        block_reason: str = "",
        is_final: bool = False,
    ) -> str:
        """调用任务配置的大模型，对触发文本审核的视频提示词做**最小范围**改写。

        目标：仅中和会触发安全/内容审核的措辞（暴力、强制、血腥、敏感等），其余内容
        （叙事、镜头、画面结构、风格、``<<<image_k>>>`` 参考图锚点、``Cut N`` 节拍标记、
        台词等）逐字保留，使改写后的提示词在语义上尽量等价于原文但能通过审核。

        Args:
            prompt: 触发审核失败的原始（或上一轮改写后的）视频提示词。
            block_reason: 审核系统返回的拦截信息（可能为空），作为改写参考。
            is_final: 是否为**兜底轮**改写（3+2 策略下的最后两轮）。前几轮走"最小改动"策略
                （尽量只动必要处）；兜底轮则在"尽量少改动、尤其少动台词"的前提下，**更彻底地**
                清除所有可能触发审核的敏感点（避免反复改一两个词仍过不了审）。

        Returns:
            改写后的提示词；若 LLM 调用失败或返回空，则返回原 prompt（调用方据此判断
            是否真正发生了改写）。
        """
        from pydantic import BaseModel as _BM, Field as _F

        class _ModerationRewriteResp(_BM):
            rewritten_prompt: str = _F(
                description=(
                    "最小范围改写后的完整视频提示词。仅替换/弱化会触发内容审核的措辞，"
                    "其余文字、句序、Cut N 标记、<<<image_k>>> 锚点、风格要求等全部逐字保留；"
                    "且必须保持每处文字（尤其台词/对白）的原始语言不变（中文仍中文、英文仍英文，不翻译、不切换语言）。"
                )
            )
            changes: str = _F(
                default="",
                description="一句话说明改了哪些词以及为什么（便于人工复核）。",
            )

        system_prompt = (
            "你是一名负责让文生/图生视频提示词通过平台内容安全审核的编辑。"
            "你会收到一段【触发了文本审核失败】的视频提示词，请对它做**最小范围**改写，"
            "使其能够通过内容安全审核，同时最大程度保持原始语义、画面与叙事不变。\n\n"
            "[硬性规则]\n"
            "1. 只修改可能触发审核的措辞：弱化或中性化暴力、血腥、伤害、强制控制、武器伤人、"
            "   恐怖、色情低俗、违禁、政治敏感、辱骂等表达；用克制、含蓄、电影化的描述替代直白的暴力/敏感词。\n"
            "2. 其余内容必须逐字保留：镜头/构图/运镜、场景、人物外观、色调光影、风格要求、"
            "   ``Cut N`` 节拍标记、``<<<image_k>>>`` 参考图锚点、台词引号内容、时长/比例等参数描述，全部原样不动。\n"
            "3. 不要新增情节、不要删减镜头、不要翻译、不要改写风格、不要重排句子顺序；改动越少越好。\n"
            "4. 保留所有 ``<<<image_k>>>`` 锚点的数量、取值与相对位置。\n"
            "5. **语言一致性**：必须保持每处文字（尤其是台词/对白）的原始语言不变——"
            "   原文台词是中文就仍输出中文，是英文就仍输出英文；即使某句台词需要软化敏感词，"
            "   也只在其**原语言内**做最小替换，绝不翻译或切换语言。整段提示词的语言构成与原文一致。\n"
            "6. 输出必须是改写后的【完整】提示词正文（不是 diff、不是片段）。"
        )
        reason_hint = (
            f"\n\n【审核系统返回的拦截信息（供参考，可能为空）】\n{block_reason.strip()[:500]}"
            if block_reason and block_reason.strip()
            else ""
        )
        if is_final:
            # 兜底轮（3+2 策略下的最后两轮）：前几轮的最小改动没能过审，这几轮要求在
            # 「尽量少改动、尤其尽量不动台词」的前提下，把**所有**过于敏感、可能触发审核的点
            # 都改掉，不要再保守地只替换一两个词。台词仍须保持原语言。
            instruction = (
                "这是兜底改写轮：前几轮仅做极小改动仍未能过审。请在【尽量少改动、"
                "尤其尽量不改动台词】的前提下，把这段提示词里**所有**过于敏感、足以触发"
                "内容审核失败的点都一次性改掉，力求这一版过审；"
                "台词若必须调整也只在其原语言内做最小软化，绝不翻译或切换语言。"
                "请按 schema 输出完整改写结果：\n\n"
            )
        else:
            instruction = (
                "请对下面这段触发文本审核失败的视频提示词做最小范围改写，使其能够过审，"
                "并按 schema 输出完整改写结果：\n\n"
            )
        question = f"{instruction}【原始提示词】\n{prompt}{reason_hint}"
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ]
        try:
            resp: _ModerationRewriteResp = await self.chat_model.ainvoke(
                messages,
                response_format=_ModerationRewriteResp,
            )
            new_prompt = (resp.rewritten_prompt or "").strip()
            if new_prompt and new_prompt != prompt:
                logging.info(
                    "[审核改写] 提示词已最小改写以尝试过审；改动说明: %s",
                    (resp.changes or "(未提供)")[:200],
                )
                return new_prompt
        except Exception as e:
            logging.warning("[审核改写] LLM 改写提示词失败，沿用原 prompt: %r", e)
        return prompt

    def _get_moderation_rewrite_model(self, round_idx: int):
        """按改写轮次（1-based）取对应的改写模型；懒加载 + 缓存，失败回退 chat_model。

        ``_llm_moderation_rewrite_model_names`` 给出每轮使用的 component 配置名；轮次超出
        列表长度时取最后一个。任一模型加载失败则该轮回退到 ``self.chat_model``。
        """
        names = getattr(self, "_llm_moderation_rewrite_model_names", None) or []
        if not names:
            return self.chat_model
        idx = max(1, int(round_idx or 1))
        config_name = names[idx - 1] if idx <= len(names) else names[-1]

        cache = self._llm_moderation_rewrite_models
        if config_name not in cache:
            cache[config_name] = self._build_moderation_rewrite_model(config_name)
        return cache[config_name] or self.chat_model

    def _build_moderation_rewrite_model(self, config_name: str):
        """从 ``configs/components/llm/<config_name>.yaml`` 构建一个改写用 LLMVLMGenerator。

        构建失败（文件缺失 / 未配置 model / API Key 未设置等）返回 None，由调用方回退 chat_model。
        改写模型本身不注入审核改写守卫（默认 _moderation_rewrite_max_rounds=0），避免递归。
        """
        try:
            from dramachain_agent.paths import COMPONENTS_DIR
            from dramachain_agent.tools.llm_vlm_generator import LLMVLMGenerator, build_llm_kwargs

            cfg_path = os.path.join(
                COMPONENTS_DIR, "llm", f"{config_name}.yaml"
            )
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
            # component YAML：顶层 init_args；run config：chat_model.init_args。两者都兼容。
            node = cfg.get("chat_model", cfg)
            init_args = node["init_args"]
            model = LLMVLMGenerator(
                **build_llm_kwargs(init_args, node),
                rate_limiter=getattr(self.chat_model, "rate_limiter", None),
            )
            logging.info(
                "[LLM审核改写] 已加载改写模型 %s (marker=%s)",
                config_name, model.marker,
            )
            return model
        except Exception as e:
            logging.warning(
                "[LLM审核改写] 加载改写模型 %s 失败，该轮回退 chat_model: %r", config_name, e
            )
            return None

    def _set_llm_moderation_stage(self, label: Optional[str]) -> None:
        """标记接下来 chat_model 上的审核改写记录所属的 LLM 子阶段（角色提取 / 分镜设计…）。"""
        try:
            if self.chat_model is not None:
                self.chat_model._moderation_stage_label = label
        except Exception:
            pass

    def _flush_llm_moderation_rewrites(self) -> None:
        """把 chat_model 累积的 LLM 阶段审核改写记录落盘到 ``llm_moderation_rewrites.json``。

        供前端「分镜设计」区域统一展示「原始↔过审」对比（与图像/视频同样式）。每条补上本次
        各轮配置使用的改写模型名（``_llm_moderation_rewrite_model_names``）。best-effort：任何
        异常都不影响主流程。
        """
        try:
            records = list(getattr(self.chat_model, "moderation_rewrite_records", []) or [])
        except Exception:
            records = []
        if not records:
            return
        names = getattr(self, "_llm_moderation_rewrite_model_names", []) or []
        enriched = []
        for r in records:
            rounds = int(r.get("rounds") or 0)
            enriched.append({**r, "rewrite_models": names[:rounds] if names else []})
        try:
            out_path = os.path.join(self.working_dir, "llm_moderation_rewrites.json")
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(enriched, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logging.warning("写 llm_moderation_rewrites.json 失败（忽略）: %r", e)

    async def _rewrite_text_for_moderation(
        self,
        text: str,
        block_reason: str = "",
        is_final: bool = False,
        round_idx: int = 1,
    ) -> str:
        """对触发内容审核的 **LLM 阶段用户消息文本**（通常含剧本）做最小范围改写。

        与 ``_rewrite_prompt_for_moderation``（视频/图像提示词）同源同策略，但面向的是
        LLM 文本阶段（角色提取 / 分镜设计等）的输入：这类文本里既有剧本正文，也常拼着
        结构化输出格式指令、字段说明、``【人物小传】/【场景设计】/【正文】`` 等结构标记
        与 ``Element_SD_xxx`` 锚点。改写时必须把这些结构与指令逐字保留，只弱化会触发安全
        审核的措辞（暴力、儿童受暴、伤害、强制、血腥、违禁等），用克制、含蓄、电影化的
        描述替代直白敏感词，使其能过审且语义尽量等价。

        Args:
            text: 触发审核失败的原始（或上一轮改写后的）用户消息文本。
            block_reason: 审核系统返回的拦截信息（可能为空），供改写参考。
            is_final: 是否为**兜底轮**改写（3+2 策略下的最后两轮）。前几轮走"最小改动"；
                兜底轮在尽量少动台词的前提下，更彻底地清除所有可能触发审核的敏感点。
            round_idx: 改写轮次（1-based），决定本轮使用哪个改写模型。

        Returns:
            改写后的完整文本；若 LLM 调用失败或返回空 / 未改动，则返回原 ``text``
            （调用方据此判断是否真正发生了改写）。
        """
        from pydantic import BaseModel as _BM, Field as _F

        class _TextModerationRewriteResp(_BM):
            rewritten_text: str = _F(
                description=(
                    "最小范围改写后的【完整】文本。仅替换/弱化会触发内容审核的措辞，"
                    "其余文字、句序、结构标记（【】、Element_SD_xxx 等）、字段名/格式指令、"
                    "人物名、对白内容与其语言全部逐字保留（中文仍中文、英文仍英文，不翻译）。"
                )
            )
            changes: str = _F(
                default="",
                description="一句话说明改了哪些词以及为什么（便于人工复核）。",
            )

        system_prompt = (
            "你是一名负责让送往大模型的文本通过平台内容安全审核的编辑。"
            "你会收到一段【触发了内容审核失败】的文本（通常是剧本正文，可能还夹杂"
            "结构化输出的格式指令、字段说明与结构标记）。请对它做**最小范围**改写，"
            "使其能够通过内容安全审核，同时最大程度保持原始语义、剧情与结构不变。\n\n"
            "[硬性规则]\n"
            "1. 只修改可能触发审核的措辞：弱化或中性化暴力、儿童受暴 / 受伤、伤害、强制控制、"
            "   武器伤人、血腥、恐怖、色情低俗、违禁、政治敏感、辱骂等表达；"
            "   用克制、含蓄、电影化的描述替代直白的暴力/敏感词"
            "（例：把『摔倒大哭』改为『被吓得退到一旁』之类）。\n"
            "2. 其余内容必须逐字保留：结构标记（【人物小传】/【场景设计】/【正文】等）、"
            "   ``Element_SD_xxx`` 锚点、人物名、场景/外观/镜头描述、以及任何格式指令、"
            "   字段名、JSON/schema 说明、示例，全部原样不动。\n"
            "3. 不要新增情节、不要删减段落、不要翻译、不要改写风格、不要重排句子顺序；改动越少越好。\n"
            "4. **语言一致性**：保持每处文字（尤其台词/对白）的原始语言不变——"
            "   原文是中文就仍输出中文，是英文就仍输出英文；即使某句需软化敏感词，"
            "   也只在其**原语言内**做最小替换，绝不翻译或切换语言。\n"
            "5. 输出必须是改写后的【完整】文本正文（不是 diff、不是片段、不是摘要）。"
        )
        reason_hint = (
            f"\n\n【审核系统返回的拦截信息（供参考，可能为空）】\n{block_reason.strip()[:500]}"
            if block_reason and block_reason.strip()
            else ""
        )
        if is_final:
            instruction = (
                "这是兜底改写轮：前几轮仅做极小改动仍未能过审。请在【尽量少改动、"
                "尤其尽量不改动台词与结构/格式指令】的前提下，把这段文本里**所有**过于敏感、"
                "足以触发内容审核失败的点都一次性改掉，力求这一版过审；"
                "台词若必须调整也只在其原语言内做最小软化，绝不翻译或切换语言。"
                "请按 schema 输出完整改写结果：\n\n"
            )
        else:
            instruction = (
                "请对下面这段触发内容审核失败的文本做最小范围改写，使其能够过审，"
                "并按 schema 输出完整改写结果：\n\n"
            )
        question = f"{instruction}【原始文本】\n{text}{reason_hint}"
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ]
        # 本轮使用的改写模型（按 round_idx 选择更宽松的模型，区别于触发拦截的 chat_model）。
        rewrite_model = self._get_moderation_rewrite_model(round_idx)
        _rw_marker = getattr(rewrite_model, "marker", "?")
        try:
            # _skip_moderation_rewrite=True：避免改写调用自身再次触发改写守卫导致递归。
            resp: _TextModerationRewriteResp = await rewrite_model.ainvoke(
                messages,
                response_format=_TextModerationRewriteResp,
                _skip_moderation_rewrite=True,
            )
            new_text = (resp.rewritten_text or "").strip()
            if new_text and new_text != text:
                logging.info(
                    "[LLM审核改写] 第 %d 轮用 %s 改写文本以尝试过审；改动说明: %s",
                    round_idx, _rw_marker, (resp.changes or "(未提供)")[:200],
                )
                return new_text
        except Exception as e:
            logging.warning(
                "[LLM审核改写] 第 %d 轮用 %s 改写文本失败，沿用原文: %r",
                round_idx, _rw_marker, e,
            )
        return text

    async def _generate_single_video_with_moderation_guard(
        self,
        prompt: str,
        *,
        log_prefix: str = "",
        **gen_kwargs,
    ):
        """包装 ``video_generator.generate_single_video``，处理文本审核自动改写。

        逻辑（对所有视频生成模型生效，因为所有 generator 都暴露 generate_single_video）：
        当某个提示词连续触发文本审核失败（generator 内部已重试 MODERATION_MAX_ATTEMPTS
        次后 reraise ``ContentModerationError``）时，调用任务配置的大模型对提示词做最小
        范围改写并重投；如此循环直到过审，或达到 ``_video_moderation_rewrite_max_rounds``
        轮改写仍无法过审则放弃（reraise 最后一次审核异常）。

        Returns:
            ``(video_output, rewrite_record)``。``rewrite_record`` 为 None 表示首版提示词
            直接过审、无改写；否则是一个 dict，记录原始/最终提示词与各轮改写历史，供持久化
            与前端展示。
        """
        from dramachain_agent.utils.exceptions import ContentModerationError

        if not self._video_moderation_auto_rewrite:
            video_output = await self.video_generator.generate_single_video(
                prompt=prompt, **gen_kwargs
            )
            return video_output, None

        original_prompt = prompt
        current_prompt = prompt
        history: List[Dict] = []  # 每轮: {round, prompt, blocked, reason}
        max_rounds = max(0, int(self._video_moderation_rewrite_max_rounds or 0))

        attempt = 0
        while True:
            try:
                video_output = await self.video_generator.generate_single_video(
                    prompt=current_prompt, **gen_kwargs
                )
                # 过审成功
                if attempt == 0:
                    return video_output, None  # 首版即过，无改写
                rewrite_record = {
                    "rewritten": True,
                    "passed": True,
                    "rounds": attempt,
                    "original_prompt": original_prompt,
                    "final_prompt": current_prompt,
                    "history": history,
                }
                return video_output, rewrite_record
            except ContentModerationError as e:
                reason = str(e)
                history.append({
                    "round": attempt,
                    "prompt": current_prompt,
                    "blocked": True,
                    "reason": reason[:500],
                })
                if attempt >= max_rounds:
                    # 改写预算耗尽仍未过审：附带改写记录后 reraise
                    log_fail(
                        f"{log_prefix}文本审核改写 {attempt} 轮后仍未过审，放弃。"
                    )
                    try:
                        e._moderation_rewrite_record = {  # type: ignore[attr-defined]
                            "rewritten": attempt > 0,
                            "passed": False,
                            "rounds": attempt,
                            "original_prompt": original_prompt,
                            "final_prompt": current_prompt,
                            "history": history,
                        }
                    except Exception:
                        pass
                    raise
                attempt += 1
                # 3+2 策略：最后 2 轮（attempt 进入 max_rounds-1..max_rounds）改用更彻底的兜底改写策略
                _is_final_round = attempt > max_rounds - 2
                log_warn(
                    f"{log_prefix}提示词连续触发文本审核失败，"
                    f"调用大模型做第 {attempt} 轮{'（兜底）' if _is_final_round else '最小'}改写后重试。"
                )
                new_prompt = await self._rewrite_prompt_for_moderation(
                    current_prompt, block_reason=reason, is_final=_is_final_round
                )
                if new_prompt == current_prompt:
                    # 大模型未能改写（调用失败或返回原文）：再投也只会被同样拦截，直接放弃
                    log_fail(
                        f"{log_prefix}大模型未能改写提示词（沿用原文），停止重试。"
                    )
                    try:
                        e._moderation_rewrite_record = {  # type: ignore[attr-defined]
                            "rewritten": attempt > 1,
                            "passed": False,
                            "rounds": attempt - 1,
                            "original_prompt": original_prompt,
                            "final_prompt": current_prompt,
                            "history": history,
                        }
                    except Exception:
                        pass
                    raise
                current_prompt = new_prompt

    def _video_shot_failure_is_moderation(self, shot_idx) -> bool:
        """某 shot 的视频失败是否**纯属内容审核**（ContentModerationError / 提示词敏感）。

        依据：video_candidates/index.json 的 moderation_rewrite.passed==False（多轮改写
        仍未过审），或候选 *_FAILED.txt 含 ContentModerationError。一旦发现某候选失败
        标记**不含** ContentModerationError，即判为非审核失败，返回 False（保守）。
        用于：短剧批量任务模式下，整段视频全因审核失败时不视为致命错误（保留失败状态、不中断）。
        """
        vcd = os.path.join(self.working_dir, "shots", str(shot_idx), "video_candidates")
        moderation_evidence = False
        try:
            idx_path = os.path.join(vcd, "index.json")
            if os.path.exists(idx_path):
                with open(idx_path, encoding="utf-8") as f:
                    idx = json.load(f) or {}
                mr = idx.get("moderation_rewrite")
                if isinstance(mr, dict) and mr.get("passed") is False:
                    moderation_evidence = True
        except Exception:
            pass
        if os.path.isdir(vcd):
            for fn in os.listdir(vcd):
                if not fn.endswith("_FAILED.txt"):
                    continue
                try:
                    with open(os.path.join(vcd, fn), encoding="utf-8") as f:
                        txt = f.read()
                except Exception:
                    return False
                if "ContentModerationError" in txt:
                    moderation_evidence = True
                else:
                    return False
        return moderation_evidence

    @staticmethod
    def _pick_moderation_rewrite(candidates_info: List[Optional[Dict]]) -> Optional[Dict]:
        """从候选列表里挑一条 shot 级的审核改写记录用于持久化 / 前端展示。

        优先返回"已改写且过审"的记录；否则返回任意一条"已改写"的记录（含失败）。
        没有任何改写发生时返回 None。
        """
        fallback = None
        for c in candidates_info:
            if not isinstance(c, dict):
                continue
            rec = c.get("moderation_rewrite")
            if not rec or not rec.get("rewritten"):
                continue
            if rec.get("passed"):
                return rec
            if fallback is None:
                fallback = rec
        return fallback

    async def _safe_generate_frames_for_camera(
        self,
        camera: Camera,
        shot_descriptions: List[ShotDescription],
        characters: List[CharacterInScene],
        character_portraits_registry: Dict[str, Dict[str, Dict[str, str]]],
        allow_transition_assets: bool = True,
        force_last_frame: bool = False,
    ):
        _cam_shots = ','.join(str(i) for i in camera.active_shot_idxs)
        _frame_sub_key = f"camera_shots_{_cam_shots}"
        MetricsContext.update_stage("frames", sub_key=_frame_sub_key)
        _ft0 = time.time()
        try:
            await self.generate_frames_for_single_camera(
                camera=camera,
                shot_descriptions=shot_descriptions,
                characters=characters,
                character_portraits_registry=character_portraits_registry,
                allow_transition_assets=allow_transition_assets,
                force_last_frame=force_last_frame,
            )
            shot_desc_by_idx = {shot_description.idx: shot_description for shot_description in shot_descriptions}
            for shot_idx in camera.active_shot_idxs:
                shot_description = shot_desc_by_idx.get(shot_idx)
                if shot_description is None:
                    continue
                shot_dir = os.path.join(self.working_dir, "shots", f"{shot_idx}")
                required_paths = [
                    os.path.join(shot_dir, f"{frame_type}.png")
                    for frame_type in self._required_frame_types(shot_description)
                ]
                # keyframe2v：额外要求全部 panel 齐全（first_frame 只是 panel_0 拷贝）。
                kf_missing = self._keyframe2v_missing_panels(shot_description)
                if all(os.path.exists(path) for path in required_paths) and not kf_missing:
                    self._clear_shot_failed_marker(shot_idx, "frame")
                else:
                    missing = [p for p in required_paths if not os.path.exists(p)] + kf_missing
                    # 保留生成路径已写入的**具体**失败原因（如 ContentModerationError / 空生成审核），
                    # 不用泛化的「Required frames missing」覆盖——否则真因丢失，失败归因 / 过审打标失准。
                    # 仅当尚无标记时才写泛化兜底。
                    if not os.path.exists(os.path.join(shot_dir, "frame_FAILED.txt")):
                        self._write_shot_failed_marker(
                            shot_idx, "frame",
                            FileNotFoundError(f"Required frames missing after generation: {missing}"),
                        )
        except Exception as e:
            # Do not fail the whole pipeline; mark failures and unblock waiting video tasks.
            shot_desc_by_idx = {shot_description.idx: shot_description for shot_description in shot_descriptions}
            for shot_idx in camera.active_shot_idxs:
                shot_description = shot_desc_by_idx.get(shot_idx)
                if shot_description is None:
                    continue
                shot_dir = os.path.join(self.working_dir, "shots", f"{shot_idx}")
                required_paths = [
                    os.path.join(shot_dir, f"{frame_type}.png")
                    for frame_type in self._required_frame_types(shot_description)
                ]
                kf_missing = self._keyframe2v_missing_panels(shot_description)
                if all(os.path.exists(path) for path in required_paths) and not kf_missing:
                    self._clear_shot_failed_marker(shot_idx, "frame")
                elif not os.path.exists(os.path.join(shot_dir, "frame_FAILED.txt")):
                    # 同上：保留生成路径已写入的具体失败原因，不用相机级异常覆盖。
                    self._write_shot_failed_marker(shot_idx, "frame", e)
        finally:
            from dramachain_agent.utils.metrics_tracker import record_stage_time
            record_stage_time(self.working_dir, "frames", _frame_sub_key, time.time() - _ft0)
            # Ensure any waiting tasks won't hang forever.
            for shot_idx in camera.active_shot_idxs:
                try:
                    if shot_idx in self.frame_events:
                        for frame_type in ("first_frame", "last_frame"):
                            if frame_type in self.frame_events[shot_idx]:
                                self.frame_events[shot_idx][frame_type].set()
                except Exception:
                    pass

    def _is_multiref_bundle_mode(self) -> bool:
        """是否走"多参考 bundle"视频链路（multiref2v 或其变体 smartref2v）。

        两者共用:跳过 frames 阶段、抽取 scenes/props key_elements、bundle 装配 +
        refimg2v 视频生成。smartref 在此之上叠加继承帧逻辑,但底座完全复用 multiref。
        """
        return bool(
            getattr(self, "_multiref_enabled", False)
            or getattr(self, "_smartref_enabled", False)
        )

    async def _safe_generate_video_for_shot(self, shot_description: ShotDescription):
        shot_idx = shot_description.idx
        _video_sub_key = f"shot_{shot_idx}"
        MetricsContext.update_stage("videos", sub_key=_video_sub_key)
        _vt0 = time.time()
        try:
            await self.generate_video_for_single_shot(shot_description=shot_description)
            self._clear_shot_failed_marker(shot_idx, "video")
        except Exception as e:
            self._write_shot_failed_marker(shot_idx, "video", e)
        finally:
            from dramachain_agent.utils.metrics_tracker import record_stage_time
            record_stage_time(self.working_dir, "videos", _video_sub_key, time.time() - _vt0)

    def _resolve_default_video_path(self, shot_idx: int) -> Optional[str]:
        canonical_video = os.path.join(self.working_dir, "shots", f"{shot_idx}", "video.mp4")
        candidate_dir = os.path.join(self.working_dir, "shots", f"{shot_idx}", "video_candidates")
        default_candidate = os.path.join(candidate_dir, "video_0.mp4")
        if os.path.exists(canonical_video):
            return canonical_video
        if os.path.exists(default_candidate):
            return default_candidate
        return None

    def _try_concatenate_available_videos(self, shot_descriptions: List[ShotDescription], selection_map: Dict) -> Optional[str]:
        final_video_path = os.path.join(self.working_dir, "final_video.mp4")
        report_path = os.path.join(self.working_dir, "final_video_report.json")

        used: List[Dict] = []
        missing: List[int] = []
        open_failed: List[Dict] = []
        for shot_description in shot_descriptions:
            shot_idx = shot_description.idx
            selected_path = self._resolve_selected_video_path(shot_idx, selection_map)
            video_path = selected_path or self._resolve_default_video_path(shot_idx)
            if video_path and os.path.exists(video_path):
                used.append({"shot_idx": shot_idx, "path": os.path.relpath(video_path, self.working_dir)})
            else:
                missing.append(shot_idx)

        if not used:
            # Always write a report so UI can surface missing shots.
            try:
                with open(report_path, "w", encoding="utf-8") as f:
                    json.dump(
                        {
                            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                            "used": [],
                            "missing": missing,
                            "open_failed": [],
                        },
                        f,
                        ensure_ascii=False,
                        indent=2,
                    )
            except Exception:
                pass
            return None

        # Delay import: moviepy is heavy
        from moviepy import VideoFileClip, concatenate_videoclips

        video_clips = []
        used_ok: List[Dict] = []
        try:
            for item in used:
                video_path = os.path.join(self.working_dir, item["path"])
                try:
                    clip = VideoFileClip(video_path)
                except Exception as e:
                    open_failed.append(
                        {
                            "shot_idx": item.get("shot_idx"),
                            "path": item.get("path"),
                            "error": f"{type(e).__name__}: {e}",
                        }
                    )
                    continue
                video_clips.append(clip)
                used_ok.append(item)

            # Recompute missing: treat open-failed shots as missing so UI can retry.
            missing_extended = list(missing) + [x.get("shot_idx") for x in open_failed if isinstance(x.get("shot_idx"), int)]

            # Always write a report so UI can surface missing shots.
            try:
                with open(report_path, "w", encoding="utf-8") as f:
                    json.dump(
                        {
                            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                            "used": used_ok,
                            "missing": sorted(set(missing_extended)),
                            "open_failed": open_failed,
                        },
                        f,
                        ensure_ascii=False,
                        indent=2,
                    )
            except Exception:
                pass

            if not used_ok:
                return None

            # Normalize all clips to same resolution & fps to prevent
            # artifacts when mixing outputs from different video models.
            target_w, target_h = video_clips[0].size
            target_fps = video_clips[0].fps or 24
            normalized = []
            for clip in video_clips:
                c = clip
                cw, ch = c.size
                if cw != target_w or ch != target_h:
                    c = c.resized((target_w, target_h))
                if c.fps and c.fps != target_fps:
                    c = c.with_fps(target_fps)
                normalized.append(c)

            final_video = concatenate_videoclips(normalized)
            if os.path.exists(final_video_path):
                try:
                    os.remove(final_video_path)
                except Exception:
                    pass
            final_video.write_videofile(
                final_video_path,
                codec="libx264",
                audio_codec="aac",
                preset="medium",
                fps=target_fps,
                ffmpeg_params=["-pix_fmt", "yuv420p"],
                # logger=None：禁掉 moviepy 的 proglog/tqdm 进度条（"frame_index: 50%|… it/s"），
                # 否则最终视频编码会把数百行进度刷进 run.log，把真正的报错挤出"运行日志"末尾视窗。
                logger=None,
            )
            try:
                final_video.close()
            except Exception:
                pass
        finally:
            for clip in video_clips:
                try:
                    clip.close()
                except Exception:
                    pass

        return final_video_path

    def _load_selection_map(self) -> Dict:
        selection_path = os.path.join(self.working_dir, "selection.json")
        if not os.path.exists(selection_path):
            return {}
        try:
            with open(selection_path, "r", encoding="utf-8") as f:
                selection_map = json.load(f)
            if not isinstance(selection_map, dict):
                print(f"⚠️ selection.json is not an object; ignoring.")
                return {}
            print(f"✅ Loaded video selection from {selection_path}.")
            return selection_map
        except json.JSONDecodeError:
            print(f"⚠️ selection.json is invalid JSON; ignoring.")
            return {}

    def _load_frame_selection_map(self) -> Dict:
        selection_path = os.path.join(self.working_dir, "frame_selection.json")
        if not os.path.exists(selection_path):
            return {}
        try:
            with open(selection_path, "r", encoding="utf-8") as f:
                selection_map = json.load(f)
            if not isinstance(selection_map, dict):
                print("⚠️ frame_selection.json is not an object; ignoring.")
                return {}
            print(f"✅ Loaded frame selection from {selection_path}.")
            return selection_map
        except json.JSONDecodeError:
            print("⚠️ frame_selection.json is invalid JSON; ignoring.")
            return {}

    @staticmethod
    def _copy_file_best_effort(src: str, dst: str) -> None:
        try:
            shutil.copy2(src, dst)
        except Exception:
            try:
                shutil.copy(src, dst)
            except Exception:
                pass

    def _get_frame_selector_output_path(
        self,
        shot_idx: int,
        frame_type: str,
        candidate_id: Optional[int] = None,
    ) -> str:
        shot_dir = os.path.join(self.working_dir, "shots", f"{shot_idx}")
        if candidate_id is None:
            return os.path.join(shot_dir, f"{frame_type}_selector_output.json")
        candidate_dir = os.path.join(shot_dir, f"{frame_type}_candidates")
        return os.path.join(candidate_dir, f"candidate_{candidate_id}_selector_output.json")

    def _resolve_frame_candidate_path(
        self,
        shot_idx: int,
        frame_type: str,
        candidate_id: int,
    ) -> Optional[str]:
        candidate_dir = os.path.join(self.working_dir, "shots", f"{shot_idx}", f"{frame_type}_candidates")
        for ext in (".png", ".jpg", ".jpeg"):
            candidate_path = os.path.join(candidate_dir, f"candidate_{candidate_id}{ext}")
            if os.path.exists(candidate_path):
                return candidate_path
        return None

    def _collect_frame_candidates(self, shot_idx: int, frame_type: str) -> List[Tuple[int, str]]:
        candidate_dir = os.path.join(self.working_dir, "shots", f"{shot_idx}", f"{frame_type}_candidates")
        if not os.path.isdir(candidate_dir):
            return []
        results = []
        for fname in os.listdir(candidate_dir):
            match = re.match(r"candidate_(\d+)\.(png|jpe?g)$", fname, flags=re.IGNORECASE)
            if match:
                results.append((int(match.group(1)), os.path.join(candidate_dir, fname)))
        results.sort(key=lambda x: x[0])
        return results

    def _resolve_frame_candidate_selection(
        self,
        shot_idx: int,
        frame_type: str,
        selection_map: Optional[Dict] = None,
    ) -> Tuple[Optional[int], Optional[str]]:
        if not isinstance(selection_map, dict):
            selection_map = {}

        selected_id: Optional[int] = None
        item = selection_map.get(str(shot_idx), selection_map.get(shot_idx))
        if isinstance(item, dict):
            selected_raw = item.get(frame_type)
            if isinstance(selected_raw, int):
                selected_id = selected_raw
            elif isinstance(selected_raw, str) and selected_raw.isdigit():
                selected_id = int(selected_raw)

        if selected_id is not None:
            selected_path = self._resolve_frame_candidate_path(shot_idx, frame_type, selected_id)
            if selected_path:
                return selected_id, selected_path

        if self.selection_mode == "random":
            candidates = self._collect_frame_candidates(shot_idx, frame_type)
            if candidates:
                chosen = _random.choice(candidates)
                return chosen[0], chosen[1]
            return None, None

        default_path = self._resolve_frame_candidate_path(shot_idx, frame_type, 0)
        if default_path:
            return 0, default_path

        candidates = self._collect_frame_candidates(shot_idx, frame_type)
        if candidates:
            return candidates[0]
        return None, None

    def _is_frame_edit_active(self, shot_dir: str, frame_type: str) -> bool:
        """Check if a non-original edit version is active for the given frame type."""
        eh_path = os.path.join(shot_dir, "edit_history.json")
        if not os.path.exists(eh_path):
            return False
        try:
            with open(eh_path, "r", encoding="utf-8") as f:
                eh = json.load(f)
            active_ver = (eh.get("applied_versions") or {}).get(frame_type)
            if active_ver is None:
                return False
            for entry in eh.get("entries", []):
                if entry.get("edit_target") == frame_type and entry.get("version") == active_ver:
                    if entry.get("type") != "original":
                        print(f"⚡ Edit v{active_ver} active for {frame_type} — skipping overwrite")
                        return True
                    break
        except Exception:
            pass
        return False

    def _is_video_edit_active(self, shot_dir: str) -> bool:
        """Check if a non-original edit version is active for video."""
        eh_path = os.path.join(shot_dir, "edit_history.json")
        if not os.path.exists(eh_path):
            return False
        try:
            with open(eh_path, "r", encoding="utf-8") as f:
                eh = json.load(f)
            active_ver = (eh.get("applied_versions") or {}).get("video")
            if active_ver is None:
                return False
            for entry in eh.get("entries", []):
                if entry.get("edit_target") == "video" and entry.get("version") == active_ver:
                    if entry.get("type") != "original":
                        print(f"⚡ Edit v{active_ver} active for video — skipping overwrite")
                        return True
                    break
        except Exception:
            pass
        return False

    def _apply_selected_frame_candidate(
        self,
        shot_idx: int,
        frame_type: str,
        selection_map: Optional[Dict] = None,
    ) -> Optional[str]:
        shot_dir = os.path.join(self.working_dir, "shots", f"{shot_idx}")
        frame_image_path = os.path.join(shot_dir, f"{frame_type}.png")

        eh_path = os.path.join(shot_dir, "edit_history.json")
        if os.path.exists(eh_path):
            try:
                with open(eh_path, "r", encoding="utf-8") as f:
                    eh = json.load(f)
                active_ver = (eh.get("applied_versions") or {}).get(frame_type)
                if active_ver is not None:
                    for entry in eh.get("entries", []):
                        if entry.get("edit_target") == frame_type and entry.get("version") == active_ver:
                            if entry.get("type") != "original" and os.path.exists(frame_image_path):
                                print(f"⚡ Skipping candidate apply for shot {shot_idx} {frame_type}: "
                                      f"edit v{active_ver} is active.")
                                return frame_image_path
                            break
            except Exception:
                pass

        selected_id, candidate_path = self._resolve_frame_candidate_selection(
            shot_idx=shot_idx,
            frame_type=frame_type,
            selection_map=selection_map,
        )
        if not candidate_path:
            return None

        self._copy_file_best_effort(candidate_path, frame_image_path)

        if selected_id is not None:
            selector_src = self._get_frame_selector_output_path(shot_idx, frame_type, selected_id)
            selector_target = self._get_frame_selector_output_path(shot_idx, frame_type)
            if os.path.exists(selector_src):
                self._copy_file_best_effort(selector_src, selector_target)

        if os.path.exists(frame_image_path):
            return frame_image_path
        return None

    @staticmethod
    def _build_prompt_from_selector_output(selector_output: Dict) -> Tuple[List[str], str]:
        reference_image_paths: List[str] = []
        prompt_lines: List[str] = []
        pairs = selector_output.get("reference_image_path_and_text_pairs") or []
        if isinstance(pairs, list):
            for idx, item in enumerate(pairs):
                if not (isinstance(item, (list, tuple)) and len(item) >= 2):
                    continue
                reference_image_paths.append(item[0])
                prompt_lines.append(f"Image {idx}: {item[1]}")

        text_prompt = selector_output.get("text_prompt") or ""
        if text_prompt:
            prompt_lines.append("")
            prompt_lines.append(text_prompt)
        prompt = "\n".join(prompt_lines).strip()
        return reference_image_paths, prompt

    def _build_character_reference_pairs(
        self,
        visible_characters: List[CharacterInScene],
        character_portraits_registry: Dict[str, Dict[str, Dict[str, str]]],
    ) -> List[Tuple[str, str]]:
        available_image_path_and_text_pairs: List[Tuple[str, str]] = []
        for visible_character in visible_characters:
            identifier_in_scene = visible_character.identifier_in_scene
            registry_item = character_portraits_registry.get(identifier_in_scene)
            if not registry_item:
                print(f"⚠️ Missing character portrait for '{identifier_in_scene}', skipping portrait references for this character.")
                continue
            for _, item in registry_item.items():
                # Normalize the registry path to absolute. Inherited characters'
                # registry entries (written by inherited_assets._build_portraits_
                # registry) historically stored working_dir-RELATIVE paths, while
                # the main portrait stage stores ABSOLUTE paths. Downstream callers
                # filter with os.path.exists(p); a relative path fails that check
                # whenever the pipeline cwd ≠ working_dir, silently dropping every
                # inherited character's portrait from the reference set (composite
                # grid / keyframes then used only the scene image). Resolve here so
                # both conventions — and any legacy on-disk registries — work.
                _p = item.get("path") or ""
                if _p and not os.path.isabs(_p):
                    _abs = os.path.join(self.working_dir, _p)
                    if os.path.exists(_abs):
                        _p = _abs
                available_image_path_and_text_pairs.append((_p, item["description"]))
        return available_image_path_and_text_pairs

    # character portrait 视图枚举顺序：front 永远先入候选（身份锚点），
    # 其它视图按既定顺序追加，供 _select_extra_views_for_multiref 裁剪。
    _CHAR_VIEW_ORDER: Tuple[str, ...] = ("front", "side", "back", "left", "right", "top", "bottom")

    # 首尾帧模式专用：父镜帧作为"前一片段"图像参考时注入的引导语。强调"同场景、
    # 保持环境/背景/光线/风格一致以做衔接，但这是新机位角度，应按描述重新构图、
    # 用所给肖像放置人物"——区别于标准模式转场抽帧"构图背景已正确仅替换人物"的语义。
    _FF_LF_PARENT_REF_DESC = (
        "This image is a frame from the previous shot in the same scene. "
        "Keep the environment, background, overall lighting, color palette and visual "
        "style consistent with it for continuity. However, this is a NEW camera angle: "
        "re-compose the scene according to the shot description rather than copying its "
        "composition, and place or replace the characters using the provided character portraits."
    )

    def _build_character_reference_descriptors(
        self,
        visible_characters: List[CharacterInScene],
        character_portraits_registry: Dict[str, Dict[str, Dict[str, str]]],
    ) -> Tuple[List[Tuple[str, str]], List[Dict[str, str]]]:
        """构建角色肖像参考的 (descriptors, meta)，供 grid2v / keyframe2v 关键帧
        生成走与 multiref2v 视频阶段同一套「front 必留 + 其它按需」的视图裁剪。

        与 ``_build_character_reference_pairs`` 的区别：后者把 registry 里某角色
        的**全部视图**（front/side/back）一股脑返回；本函数额外产出与之一一对应
        的 ``meta``（``{"element_key": "char:<id>", "view": <view>}``），使调用方
        能把结果喂给 ``_select_extra_views_for_multiref`` —— 由 LLM 结合本 shot 的
        visual/motion 决定每个角色除 front 外是否再保留 1 张其它视图。这样关键帧
        生成不再无脑塞三视图（侧/背视图常常与镜头无关、还挤占模型注意力），而是
        对齐分镜视频生成的参考图选择策略。

        Returns:
            (descriptors, meta)：descriptors 为 (abs_path, label) 列表，meta 与之
            同序，front 视图始终在每个角色块的最前。
        """
        descriptors: List[Tuple[str, str]] = []
        meta: List[Dict[str, str]] = []
        for vc in visible_characters:
            cid = vc.identifier_in_scene
            entry = character_portraits_registry.get(cid) or {}
            if not isinstance(entry, dict) or not entry:
                print(f"⚠️ Missing character portrait for '{cid}', skipping portrait references for this character.")
                continue
            for view in self._CHAR_VIEW_ORDER:
                view_entry = entry.get(view)
                if not isinstance(view_entry, dict):
                    continue
                vpath = self._resolve_working_path(view_entry.get("path"))
                if not (vpath and os.path.exists(vpath)):
                    continue
                label = f"{view} portrait of character <{cid}>"
                descriptors.append((vpath, label))
                meta.append({"element_key": f"char:{cid}", "view": view})
        return descriptors, meta

    def _apply_frame_selection_map(self, selection_map: Dict):
        """将 frame_selection.json（或默认候选 0）应用到 shots/<idx>/first_frame.png / last_frame.png。"""
        if not isinstance(selection_map, dict):
            selection_map = {}

        shots_dir = os.path.join(self.working_dir, "shots")
        if not os.path.exists(shots_dir):
            return

        for shot_folder in os.listdir(shots_dir):
            shot_dir = os.path.join(shots_dir, shot_folder)
            if not os.path.isdir(shot_dir):
                continue
            try:
                shot_idx = int(shot_folder)
            except Exception:
                continue

            item = selection_map.get(str(shot_idx), selection_map.get(shot_idx, {}))
            if not isinstance(item, dict):
                item = {}

            required_frame_types = ("first_frame", "last_frame")
            shot_desc_path = os.path.join(shot_dir, "shot_description.json")
            if os.path.exists(shot_desc_path):
                try:
                    with open(shot_desc_path, "r", encoding="utf-8") as f:
                        shot_description = ShotDescription.model_validate(json.load(f))
                    required_frame_types = tuple(self._required_frame_types(shot_description))
                except Exception:
                    pass

            for frame_type in required_frame_types:
                candidate_dir = os.path.join(shot_dir, f"{frame_type}_candidates")
                if not os.path.exists(candidate_dir):
                    continue
                self._apply_selected_frame_candidate(
                    shot_idx=shot_idx,
                    frame_type=frame_type,
                    selection_map=selection_map,
                )

            if "last_frame" not in required_frame_types:
                for stale_path in (
                    os.path.join(shot_dir, "last_frame.png"),
                    os.path.join(shot_dir, "last_frame_selector_output.json"),
                ):
                    try:
                        if os.path.exists(stale_path):
                            os.remove(stale_path)
                    except Exception:
                        pass

    async def regenerate_video_for_single_shot(
        self,
        shot_description: ShotDescription,
        overwrite: bool = True,
    ):
        """
        基于当前分镜业务需要的参考帧重新生成分镜视频候选。

        - overwrite=True：删除旧候选后重新生成
        - overwrite=False：仅补齐缺失的候选
        """
        shot_idx = shot_description.idx
        shot_dir = os.path.join(self.working_dir, "shots", f"{shot_idx}")
        candidate_dir = os.path.join(shot_dir, "video_candidates")
        os.makedirs(candidate_dir, exist_ok=True)

        legacy_video_path = os.path.join(shot_dir, "video.mp4")
        index_path = os.path.join(candidate_dir, "index.json")

        if overwrite:
            try:
                for f in os.listdir(candidate_dir):
                    if (f.startswith("video_") and f.endswith(".mp4")) or f == "index.json":
                        try:
                            os.remove(os.path.join(candidate_dir, f))
                        except Exception:
                            pass
            except Exception:
                pass
            try:
                if os.path.exists(legacy_video_path):
                    os.remove(legacy_video_path)
            except Exception:
                pass
            try:
                if os.path.exists(index_path):
                    os.remove(index_path)
            except Exception:
                pass

        first_frame_path = os.path.join(shot_dir, "first_frame.png")
        last_frame_path = os.path.join(shot_dir, "last_frame.png")
        frame_paths: List[str] = []
        requires_last_frame = self._shot_requires_last_frame(shot_description)
        if os.path.exists(first_frame_path):
            frame_paths.append(first_frame_path)
        if requires_last_frame:
            if not os.path.exists(last_frame_path):
                raise FileNotFoundError(f"Missing reference frame for shot {shot_idx}: {last_frame_path}")
            frame_paths.append(last_frame_path)

        if not frame_paths:
            raise FileNotFoundError(f"No reference frames found for shot {shot_idx}.")

        video_mode = "flf2v" if len(frame_paths) == 2 else "ff2v"

        candidates_info = [None] * self.video_candidate_count

        async def _gen_video_candidate_regen(i):
            cpath = os.path.join(candidate_dir, f"video_{i}.mp4")
            fmarker = os.path.join(candidate_dir, f"video_{i}_FAILED.txt")
            vparams = dict(self.video_inference_params)
            seed_used = None
            if "seed" in vparams and isinstance(vparams["seed"], int):
                seed_used = vparams["seed"] + i
                vparams["seed"] = seed_used
            elif "seed" in vparams:
                seed_used = vparams["seed"]
            self._apply_adaptive_duration(vparams, shot_idx, video_mode)

            if (not overwrite) and os.path.exists(cpath):
                if not self._is_video_cache_stale(frame_paths, cpath, shot_idx):
                    return {
                        "index": i,
                        "path": os.path.relpath(cpath, self.working_dir),
                        "mode": video_mode,
                        "seed": seed_used,
                        "cached": True,
                        "ok": True,
                    }
                print(
                    f"🔄 Reference frames or shot_description newer than cached video — "
                    f"regenerating candidate {i} for shot {shot_idx} (regen path)."
                )

            print(f"🎬 Regenerating video for shot {shot_idx} (candidate {i}, mode: {video_mode})...")
            try:
                prompt = self._resolve_video_prompt(
                    shot_description=shot_description,
                    video_mode=video_mode,
                    inference_params=vparams,
                )
                video_output, _mod_rewrite = await self._generate_single_video_with_moderation_guard(
                    prompt=prompt,
                    log_prefix=f"Shot {shot_idx} 视频候选 #{i} (regen): ",
                    reference_image_paths=frame_paths,
                    mode=video_mode,
                    **vparams,
                )
                video_output.save(cpath)
                try:
                    if os.path.exists(fmarker):
                        os.remove(fmarker)
                except Exception:
                    pass
                return {
                    "index": i,
                    "path": os.path.relpath(cpath, self.working_dir),
                    "mode": video_mode,
                    "seed": seed_used,
                    "cached": False,
                    "ok": True,
                    "moderation_rewrite": _mod_rewrite,
                }
            except Exception as e:
                try:
                    with open(fmarker, "w", encoding="utf-8") as f:
                        f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}]\n")
                        f.write(f"{type(e).__name__}: {e}\n")
                        f.write(traceback.format_exc())
                except Exception:
                    pass
                return {
                    "index": i,
                    "path": os.path.relpath(cpath, self.working_dir),
                    "mode": video_mode,
                    "seed": seed_used,
                    "cached": False,
                    "ok": False,
                    "error": f"{type(e).__name__}: {e}",
                    "moderation_rewrite": getattr(e, "_moderation_rewrite_record", None),
                }

        results = await asyncio.gather(
            *[_gen_video_candidate_regen(i) for i in range(self.video_candidate_count)],
            return_exceptions=True,
        )
        for i, res in enumerate(results):
            if isinstance(res, dict):
                candidates_info[i] = res
            else:
                candidates_info[i] = {"index": i, "ok": False, "error": str(res)}
        candidates_info = [c for c in candidates_info if c is not None]

        index_payload = {
            "shot_idx": shot_idx,
            "mode": video_mode,
            "reference_frames": [p if p.startswith(("http://", "https://")) else os.path.relpath(p, self.working_dir) for p in frame_paths],
            "video_params": self.video_inference_params,
            "candidates": candidates_info,
        }
        _mod_rec = self._pick_moderation_rewrite(candidates_info)
        if _mod_rec:
            index_payload["moderation_rewrite"] = _mod_rec
        # NOTE: regenerate_video_for_single_shot 只走 ff2v/flf2v 标准模式，
        # 多宫格 / 多关键帧的分支只发生在 generate_video_for_single_shot 主路径上。
        if self.adaptive_duration and shot_idx in self.shot_durations:
            estimated = self.shot_durations[shot_idx]
            index_payload["estimated_duration"] = estimated
            index_payload["actual_duration"] = self._clamp_duration(estimated, video_mode)
        try:
            with open(index_path, "w", encoding="utf-8") as f:
                json.dump(index_payload, f, ensure_ascii=False, indent=4)
        except Exception:
            pass

        if not os.path.exists(legacy_video_path):
            available = [
                os.path.join(candidate_dir, f"video_{i}.mp4")
                for i in range(self.video_candidate_count)
                if os.path.exists(os.path.join(candidate_dir, f"video_{i}.mp4"))
            ]
            chosen = _random.choice(available) if self.selection_mode == "random" and available else (available[0] if available else None)
            if chosen:
                try:
                    shutil.copy(chosen, legacy_video_path)
                except Exception:
                    pass

    def _resolve_selected_video_path(self, shot_idx: int, selection_map: Dict) -> Optional[str]:
        if not selection_map:
            return None
        candidate_dir = os.path.join(self.working_dir, "shots", f"{shot_idx}", "video_candidates")
        selected_value = selection_map.get(str(shot_idx), selection_map.get(shot_idx))
        if isinstance(selected_value, int):
            selected_path = os.path.join(candidate_dir, f"video_{selected_value}.mp4")
        elif isinstance(selected_value, str):
            if os.path.isabs(selected_value):
                selected_path = selected_value
            else:
                selected_path = os.path.join(self.working_dir, selected_value)
                if not os.path.exists(selected_path):
                    selected_path = os.path.join(candidate_dir, selected_value)
        else:
            return None
        return selected_path if os.path.exists(selected_path) else None

    def _validate_selection(self, shot_descriptions: List[ShotDescription], selection_map: Dict):
        if not selection_map:
            return
        warnings = []
        for shot_description in shot_descriptions:
            shot_idx = shot_description.idx
            if str(shot_idx) not in selection_map and shot_idx not in selection_map:
                warnings.append(f"Missing selection for shot {shot_idx}.")
                continue
            if self._resolve_selected_video_path(shot_idx, selection_map) is None:
                warnings.append(f"Selection for shot {shot_idx} does not resolve to a file.")
        if warnings:
            print("⚠️ selection.json validation warnings:")
            for warning in warnings:
                print(f"   - {warning}")



    @classmethod
    def init_from_config(
        cls,
        config_path: str,
    ):
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)

        chat_model_args = config["chat_model"]["init_args"]

        from dramachain_agent.tools.llm_vlm_generator import LLMVLMGenerator, build_llm_kwargs

        # Create separate rate limiters for each service
        chat_model_rpm = config.get("chat_model", {}).get("max_requests_per_minute", None)
        chat_model_rpd = config.get("chat_model", {}).get("max_requests_per_day", None)
        image_generator_rpm = config.get("image_generator", {}).get("max_requests_per_minute", None)
        image_generator_rpd = config.get("image_generator", {}).get("max_requests_per_day", None)
        video_generator_rpm = config.get("video_generator", {}).get("max_requests_per_minute", None)
        video_generator_rpd = config.get("video_generator", {}).get("max_requests_per_day", None)

        chat_model_rate_limiter = RateLimiter(
            max_requests_per_minute=chat_model_rpm,
            max_requests_per_day=chat_model_rpd
        ) if (chat_model_rpm or chat_model_rpd) else None

        image_rate_limiter = RateLimiter(
            max_requests_per_minute=image_generator_rpm,
            max_requests_per_day=image_generator_rpd
        ) if (image_generator_rpm or image_generator_rpd) else None

        video_rate_limiter = RateLimiter(
            max_requests_per_minute=video_generator_rpm,
            max_requests_per_day=video_generator_rpd
        ) if (video_generator_rpm or video_generator_rpd) else None

        # Display rate limiting configuration
        if chat_model_rate_limiter:
            limits = []
            if chat_model_rpm:
                limits.append(f"{chat_model_rpm} req/min")
            if chat_model_rpd:
                limits.append(f"{chat_model_rpd} req/day")
            print(f"Chat model rate limiting: {', '.join(limits)}")

        if image_rate_limiter:
            limits = []
            if image_generator_rpm:
                limits.append(f"{image_generator_rpm} req/min")
            if image_generator_rpd:
                limits.append(f"{image_generator_rpd} req/day")
            print(f"Image generator rate limiting: {', '.join(limits)}")

        if video_rate_limiter:
            limits = []
            if video_generator_rpm:
                limits.append(f"{video_generator_rpm} req/min")
            if video_generator_rpd:
                limits.append(f"{video_generator_rpd} req/day")
            print(f"Video generator rate limiting: {', '.join(limits)}")

        # YAML 只需 provider + model + 可选参数；密钥来自环境变量。
        chat_model = LLMVLMGenerator(
            **build_llm_kwargs(chat_model_args, config.get("chat_model", {})),
            rate_limiter=chat_model_rate_limiter,
        )
        print(f"✓ Chat model: {chat_model.marker}")

        image_generator_cls_module, image_generator_cls_name = config["image_generator"]["class_path"].rsplit(".", 1)
        image_generator_cls = getattr(importlib.import_module(image_generator_cls_module), image_generator_cls_name)
        image_generator_args = config["image_generator"]["init_args"]
        image_generator_args["rate_limiter"] = image_rate_limiter
        image_generator = _TrackedGeneratorWrapper(image_generator_cls(**image_generator_args), "image")

        video_generator_cls_module, video_generator_cls_name = config["video_generator"]["class_path"].rsplit(".", 1)
        video_generator_cls = getattr(importlib.import_module(video_generator_cls_module), video_generator_cls_name)
        video_generator_args = config["video_generator"]["init_args"]
        video_generator_args["rate_limiter"] = video_rate_limiter
        video_generator = _TrackedGeneratorWrapper(video_generator_cls(**video_generator_args), "video")

        # 读取推理参数
        image_inference_params = config.get("image_generator", {}).get("inference_params", {})
        video_inference_params = config.get("video_generator", {}).get("inference_params", {})
        image_candidate_count = config.get("image_generator", {}).get("candidate_count", 1)
        character_candidate_count = config.get("image_generator", {}).get("character_candidate_count", image_candidate_count)
        video_candidate_count = config.get("video_generator", {}).get("candidate_count", 1)
        
        if image_inference_params:
            print(f"Image inference params: {image_inference_params}")
        if video_inference_params:
            print(f"Video inference params: {video_inference_params}")
        if image_candidate_count:
            print(f"Image candidate count: {image_candidate_count}")
        if character_candidate_count:
            print(f"Character candidate count: {character_candidate_count}")
        if video_candidate_count:
            print(f"Video candidate count: {video_candidate_count}")

        # ── 自适应时长配置 ──
        adaptive_duration = config.get("adaptive_duration", False)
        supported_durations = config.get("video_generator", {}).get("supported_durations")
        if adaptive_duration:
            print(f"✓ Adaptive duration enabled (supported: {supported_durations})")

        # ── 视频时长感知分镜配置 ──
        duration_aware_storyboard = config.get("duration_aware_storyboard", False)
        # 「高级视频模型」默认强制开启 duration-aware storyboard：这些模型共同特点是
        # 单段最大时长远超 LLM 默认 pacing 假设的 5s（seedance_2_5=4~30s、
        # wan_3_0=2~30s、minimax_h3=4~15s），关掉时 design_storyboard /
        # decompose 仍按 5s 节奏拆 shot，单 shot 内容密度与模型能力严重不匹配；
        # 同时它们也是 refimg2v 多参考图能力较强的模型，是高级路线 (grid2v /
        # keyframe2v / multiref2v) 的承载体。前端 _GRID_SUPPORTED_VIDEO_PATTERNS
        # 与本集合保持同一组语义（"高级视频模型" 与 "DAS 默认开启" 强绑定）。
        # 识别口径用 class_path 解析出的生成器类（见 _video_generator_requires_das）。
        _video_class_path = (config.get("video_generator", {}) or {}).get("class_path", "")
        if (not duration_aware_storyboard) and _video_generator_requires_das(video_generator_cls):
            duration_aware_storyboard = True
            print(
                f"✓ Duration-aware storyboard auto-enabled "
                f"(video_generator={_video_class_path} supports long shots; "
                f"override config.duration_aware_storyboard=False)"
            )
        if duration_aware_storyboard:
            print(f"✓ Duration-aware storyboard enabled")

        # ── 多参考生视频（multiref2v）配置 — 与宫格生视频互斥 ──
        # 先读 multiref / composite_grid，便于：
        #   1) 在打印 composite_grid 状态前完成互斥裁决；
        #   2) 让 flf2v_supported 闸门 mode-aware（高级模式跳过该检查）。
        multiref_cfg = config.get("multiref", {}) or {}
        multiref_enabled = bool(multiref_cfg.get("enabled", False))

        # ── smartref2v 配置（multiref2v 的智能继承帧变体）──
        # 与 multiref / composite_grid 互斥，smartref 优先。复用 multiref 全部基建。
        smartref_cfg = config.get("smartref", {}) or {}
        smartref_enabled = bool(smartref_cfg.get("enabled", False))
        if smartref_enabled and multiref_enabled:
            print(
                "⚠️ smartref.enabled=True 与 multiref.enabled=True 互斥，"
                "已自动关闭 multiref（smartref 复用其基建并叠加继承帧逻辑）。"
            )
            multiref_enabled = False

        # ── 宫格合成图（多宫格生视频）配置 ──
        composite_grid_cfg = config.get("composite_grid", {}) or {}
        composite_grid_enabled = bool(composite_grid_cfg.get("enabled", True))
        # multiref / smartref 与 composite_grid 互斥：前者优先，强制关闭 composite_grid。
        # 这一步必须发生在打印 composite_grid 状态之前。
        if (multiref_enabled or smartref_enabled) and composite_grid_enabled:
            print(
                "⚠️ multiref/smartref.enabled=True 与 composite_grid.enabled=True 互斥，"
                "已自动关闭 composite_grid。"
            )
            composite_grid_enabled = False

        # ── 首尾帧模式（standard 的"去视频转场"变体）配置 ──
        # 属 standard 家族：保留摄像机树，仅在帧阶段以父镜帧作图像参考替代视频转场。
        # 与 multiref / smartref / composite_grid 互斥（高级模式优先）。
        ff_lf_mode_cfg = config.get("ff_lf_mode", {}) or {}
        ff_lf_mode_enabled = bool(ff_lf_mode_cfg.get("enabled", False))
        if ff_lf_mode_enabled and (multiref_enabled or smartref_enabled or composite_grid_enabled):
            print(
                "⚠️ ff_lf_mode.enabled=True 与 multiref/smartref/composite_grid 互斥，"
                "已自动关闭 ff_lf_mode（高级模式优先）。"
            )
            ff_lf_mode_enabled = False
        composite_grid_fallback_to_standard = bool(
            composite_grid_cfg.get("fallback_to_standard", False)
        )
        try:
            composite_grid_max_cuts_per_shot = int(
                composite_grid_cfg.get("max_cuts_per_shot", 6)
            )
        except (TypeError, ValueError):
            composite_grid_max_cuts_per_shot = 6
        # VLM 视觉精修：grid2v / keyframe2v 视频生成前看分镜图重写 motion_desc。
        # 默认开启 —— 显著提升镜头衔接质量；如需关闭可在 composite_grid 配置块里
        # 显式写 visual_refine_with_vlm: false。
        composite_grid_visual_refine_with_vlm = bool(
            composite_grid_cfg.get("visual_refine_with_vlm", True)
        )
        # multi_panel_strategy 决定 internal_cuts 走哪条路：
        # grid2v (默认，合成图一次生成 → refimg2v) | keyframe2v (关键帧多次生成 → refimg2v)
        _strategy_raw = str(
            composite_grid_cfg.get("strategy", "grid2v")
        ).strip().lower()
        multi_panel_strategy = _strategy_raw
        if multi_panel_strategy not in ("grid2v", "keyframe2v"):
            print(
                f"⚠️ composite_grid.strategy={_strategy_raw!r} 不合法，回退到 grid2v"
            )
            multi_panel_strategy = "grid2v"
        # 是否启用了任一高级模式（影响下方 flf2v_supported 闸门 mode-aware 行为）
        _any_advanced_mode_enabled = bool(
            multiref_enabled or smartref_enabled or composite_grid_enabled
        )

        # ── 强制 ff2v：跳过 last_frame 生成 + 视频调用锁定 ff2v ──
        force_ff2v_only = config.get("force_ff2v_only", False)
        # 视频组件可在自身 YAML 顶层声明 `flf2v_supported: false`—— pipeline 无视用户的
        # force_ff2v_only 设置，强制开启。这避免了"选了不支持 flf2v 的视频模型却忘了开
        # force_ff2v_only"导致 pipeline 在 medium/large variation_type 的 shot 触发底层
        # generator 抛 NonRetryable。
        #
        # **mode-aware 例外**：当任务启用了任一高级模式（grid2v / keyframe2v / multiref2v）时，
        # 该闸门跳过 —— 因为高级模式天然不依赖 flf2v 路径（统一走 refimg2v），与
        # flf2v_supported=false 的视频模型完全兼容。
        _video_cfg_for_caps = config.get("video_generator", {}) or {}
        _video_supports_flf2v = bool(_video_cfg_for_caps.get("flf2v_supported", True))
        # 该视频模型是否具备 refimg2v（参考图生视频）能力：YAML init_args.refimg2v_model 非空。
        _refimg2v_model = (_video_cfg_for_caps.get("init_args", {}) or {}).get("refimg2v_model")
        _has_refimg2v = bool(_refimg2v_model)
        # flf2v→refimg2v 降级开关（详见 __init__ self._flf2v_refimg2v_fallback 注释）。
        flf2v_refimg2v_fallback = False
        if not _video_supports_flf2v:
            if _any_advanced_mode_enabled:
                print(
                    "ⓘ 当前 video 组件声明不支持 flf2v，但已启用高级模式 "
                    "(grid2v / keyframe2v / multiref2v)，跳过自动 force_ff2v_only "
                    "—— 高级模式统一走 refimg2v，不依赖 flf2v 路径。"
                )
            elif _has_refimg2v and not force_ff2v_only:
                # 不支持 flf2v 但有 refimg2v 能力 → 走降级而非强制 ff2v：
                # 需尾帧的 shot 照常生成 first+last，视频调用用 refimg2v([首,尾]) 近似首尾帧，
                # 保留尾帧信息（优于直接丢弃尾帧的 force_ff2v_only）。
                flf2v_refimg2v_fallback = True
                print(
                    "ⓘ 当前 video 组件不支持 flf2v 但具备 refimg2v 能力 → 启用 flf2v→refimg2v 降级："
                    "需尾帧的 shot 将用 refimg2v(首帧+尾帧) 生成，而非强制 ff2v 丢弃尾帧。"
                )
            else:
                # 无 refimg2v 能力（某些不支持参考图输入的视频模型），或用户已显式 force_ff2v_only → 强制 ff2v。
                if not force_ff2v_only:
                    print(
                        f"⚠️ 当前 video 组件声明不支持 flf2v（flf2v_supported: false）且无 refimg2v 能力 → "
                        f"自动启用 force_ff2v_only（用户配置 force_ff2v_only={force_ff2v_only} 被忽略）"
                    )
                force_ff2v_only = True
        if force_ff2v_only:
            print(f"✓ force_ff2v_only enabled — 所有 shot 强制走 ff2v，跳过 last_frame 生成")

        # ── Per-model 参考图数量上限（YAML 顶层 max_reference_images） ──
        # 用于 keyframe2v cuts 上限收紧 + multiref bundle 装配后裁剪 + storyboard
        # prompt 注入提示。None / 缺失 = 不限（与改造前等价）。
        _raw_max_ref = _video_cfg_for_caps.get("max_reference_images")
        try:
            max_reference_images: Optional[int] = (
                int(_raw_max_ref) if _raw_max_ref is not None else None
            )
            if max_reference_images is not None and max_reference_images <= 0:
                max_reference_images = None
        except (TypeError, ValueError):
            max_reference_images = None
        # 统一 cap override（短剧批量任务·高级范式「统一参考图 cap」）：取 min(模型自身 cap, override)。
        # 语义为「封顶」——能力高于 override 的模型被收敛到 override（如 9→7，使同一份参考图
        # bundle 可被全桶模型复用、批量任务受控变量一致）；能力低于 override 的模型保留自身上限
        # （不被强行抬高、不会超 cap 被拒）。None/缺失 = 不干预（现状行为）。
        _raw_cap_override = config.get("max_reference_images_override")
        try:
            _cap_override = int(_raw_cap_override) if _raw_cap_override is not None else None
            if _cap_override is not None and _cap_override <= 0:
                _cap_override = None
        except (TypeError, ValueError):
            _cap_override = None
        if _cap_override is not None:
            _eff = _cap_override if max_reference_images is None else min(max_reference_images, _cap_override)
            if _eff != max_reference_images:
                print(
                    f"✓ max_reference_images_override={_cap_override} — 参考图 cap 由 "
                    f"{max_reference_images} 收敛为 min({max_reference_images}, {_cap_override})={_eff}"
                )
            max_reference_images = _eff
        if max_reference_images is not None:
            print(
                f"✓ max_reference_images={max_reference_images} — keyframe2v cuts 上限 "
                f"取 min(9, {max_reference_images})；multiref bundle 超 cap 时由 LLM 选 "
                f"{max_reference_images} 张最关键参考图"
            )

        if smartref_enabled:
            print(
                "✓ smartref enabled — 复用 multiref 基建（跳过 frames + key_elements 参考图），"
                "并按镜头继承关系拓扑分波生成 + VLM 选父 clip 末帧作为继承参考图"
            )
        elif multiref_enabled:
            print(
                "✓ multiref enabled — 跳过 frames 阶段，每个 shot 直接 refimg2v "
                "用 character/scene/prop 关键元素图作为参考"
            )
        elif composite_grid_enabled:
            print(
                f"✓ composite_grid enabled "
                f"(strategy={multi_panel_strategy}, "
                f"fallback_to_standard={composite_grid_fallback_to_standard}, "
                f"max_cuts_per_shot={composite_grid_max_cuts_per_shot}) — "
                f"含 internal_cuts (≥2) 的 shot 将生成宫格合成图并走 refimg2v"
            )
        else:
            print(
                "ⓘ composite_grid disabled — 含 internal_cuts 的 shot 将回退到标准 ff2v/flf2v 流程"
            )

        # ── AutoJudger 配置 ──
        selection_mode = config.get("selection_mode", "manual")
        staged_adaptive = config.get("staged_adaptive", True)
        judger_vlm_client = None
        judger_score_threshold = config.get("judger_score_threshold", 7)
        max_judger_iterations = config.get("max_judger_iterations", 3)
        max_portrait_iterations = config.get("max_portrait_iterations")
        max_frame_iterations = config.get("max_frame_iterations")
        max_video_iterations = config.get("max_video_iterations")
        judger_retry_candidates = config.get("judger_retry_candidates", 3)

        if selection_mode in ("auto_fixed", "auto_adaptive"):
            judger_cfg = config.get("judger")
            if judger_cfg and isinstance(judger_cfg, dict):
                judger_init = judger_cfg.get("init_args", {})
                judger_rpm = judger_cfg.get("max_requests_per_minute")
                judger_rpd = judger_cfg.get("max_requests_per_day")
                judger_rate_limiter = RateLimiter(
                    max_requests_per_minute=judger_rpm,
                    max_requests_per_day=judger_rpd,
                ) if (judger_rpm or judger_rpd) else None

                from dramachain_agent.auto_judger.vlm_client import JudgerVLMClient
                _vfb = judger_cfg.get("video_frame_fallback", False)
                _judger_kwargs: dict = {
                    **build_llm_kwargs(judger_init, judger_cfg),
                    "rate_limiter": judger_rate_limiter,
                    "video_frame_fallback": _vfb,
                    "video_max_frames": judger_cfg.get("video_max_frames", 8),
                }
                judger_vlm_client = JudgerVLMClient(**_judger_kwargs)
                print(f"✓ AutoJudger VLM client initialized (mode={selection_mode}, "
                      f"model={judger_vlm_client.marker}, video_frame_fallback={_vfb})")
                if selection_mode == "auto_adaptive":
                    print(f"  ↳ staged_adaptive={'ON' if staged_adaptive else 'OFF'} (分阶段迭代{'启用' if staged_adaptive else '禁用'})")

        # ── smartref VLM 客户端解析 ──
        # 继承帧选取需要"看图"的能力。无需单独配置 VLM —— 直接复用 LLM 组件的模型
        # （需为多模态模型）。解析优先级：
        #   1) 已构造的 judger_vlm_client（auto_fixed / auto_adaptive 模式下）；
        #   2) smartref.vlm 显式覆盖（可选；写 init_args 块，或直接写 provider / model）；
        #   3) 默认 = LLM 组件的 init_args（chat_model_args）。
        # 通过 JudgerVLMClient 包一层以复用其本地图片 → 远端 URL / base64 的解析能力。
        smartref_vlm_client = None
        if smartref_enabled:
            smartref_vlm_client = judger_vlm_client
            if smartref_vlm_client is None:
                _sv_cfg = (smartref_cfg.get("vlm") or {}) if isinstance(smartref_cfg, dict) else {}
                _sv_args = _sv_cfg.get("init_args") or (_sv_cfg if _sv_cfg.get("model") else chat_model_args)
                try:
                    from dramachain_agent.auto_judger.vlm_client import JudgerVLMClient
                    # temperature=None：不强加温度参数（部分推理模型不接受 temperature，
                    # JudgerVLMClient 默认 0.4 会触发 HTTP 400）。
                    smartref_vlm_client = JudgerVLMClient(
                        **{**build_llm_kwargs(_sv_args), "temperature": None},
                        video_frame_fallback=False,
                    )
                    print(f"✓ smartref 继承帧选取复用 LLM 组件模型 (model={smartref_vlm_client.marker})")
                except ValueError as _sv_e:
                    print(
                        f"ⓘ smartref 无可用模型配置（{_sv_e}）；"
                        "继承帧选择将降级回 scene 图兜底"
                    )
                    smartref_vlm_client = None
                except Exception as _sv_e:
                    print(
                        f"⚠️ smartref VLM client 构造失败 ({type(_sv_e).__name__}: {_sv_e})；"
                        "继承帧选择将降级回 scene 图兜底"
                    )
                    smartref_vlm_client = None

        pipeline = cls(
            chat_model=chat_model,
            image_generator=image_generator,
            video_generator=video_generator,
            working_dir=config["working_dir"],
            image_inference_params=image_inference_params,
            video_inference_params=video_inference_params,
            image_candidate_count=image_candidate_count,
            video_candidate_count=video_candidate_count,
            selection_mode=selection_mode,
            judger_vlm_client=judger_vlm_client,
            judger_score_threshold=judger_score_threshold,
            max_judger_iterations=max_judger_iterations,
            max_portrait_iterations=max_portrait_iterations,
            max_frame_iterations=max_frame_iterations,
            max_video_iterations=max_video_iterations,
            judger_retry_candidates=judger_retry_candidates,
            adaptive_duration=adaptive_duration,
            supported_durations=supported_durations,
            max_shot_duration_override=config.get("max_shot_duration_override"),
            staged_adaptive=staged_adaptive,
            duration_aware_storyboard=duration_aware_storyboard,
            force_ff2v_only=force_ff2v_only,
            flf2v_refimg2v_fallback=flf2v_refimg2v_fallback,
            composite_grid_enabled=composite_grid_enabled,
            composite_grid_fallback_to_standard=composite_grid_fallback_to_standard,
            composite_grid_max_cuts_per_shot=composite_grid_max_cuts_per_shot,
            composite_grid_visual_refine_with_vlm=composite_grid_visual_refine_with_vlm,
            multi_panel_strategy=multi_panel_strategy,
            multiref_enabled=multiref_enabled,
            smartref_enabled=smartref_enabled,
            smartref_vlm_client=smartref_vlm_client,
            ff_lf_mode_enabled=ff_lf_mode_enabled,
            max_reference_images=max_reference_images,
        )
        pipeline.character_candidate_count = character_candidate_count
        return pipeline

    # ─────────────────────────────────────────────────────────────────
    # Multi-episode series — cross-task asset inheritance hooks
    # ─────────────────────────────────────────────────────────────────

    async def _materialize_and_dispatch_inherited_assets(self, *, script: str) -> None:
        """Idempotent entry point for the multi-episode inheritance feature.

        Called from ``_run_pipeline`` start. Performs four things:

          1. ``materialize_inherited_assets()`` — hardlinks portraits,
             merges characters.json, copies key_elements/script_reference_images,
             injects style. No-op when no manifest is present.
          2. Dispatches portrait regeneration tasks for characters whose
             ``regenerate_portrait=true``. Awaited synchronously here because
             the pipeline's portrait stage will refuse to re-generate over an
             existing portrait directory.
          3. Kicks off a background ``asyncio.Task`` that writes
             ``episode_recap.txt``. Awaited by ``_await_recap_task_if_any``
             before storyboard.
          4. Refreshes ``self._inherit_report`` for downstream visibility.

        Errors are logged but never propagate: a failed recap leaves the
        storyboard without a recap, and missing assets are skipped and reported.
        """
        from dramachain_agent.pipelines.inherited_assets import (
            materialize_inherited_assets,
            InheritedAssetsTampering,
        )

        self._inherit_report = None
        self._recap_task = None

        try:
            report = materialize_inherited_assets(self.working_dir)
        except InheritedAssetsTampering as e:
            log_error(f"继承资产物化失败：{e}")
            raise
        except Exception as e:
            # Schema / conflict errors → fail fast (web should have caught them)
            log_error(f"继承资产物化失败（schema/conflict）：{type(e).__name__}: {e}")
            raise

        self._inherit_report = report
        if report.skipped:
            return

        log_info(
            f"继承资产物化：角色 {len(report.materialized_characters)}，"
            f"关键元素 {len(report.materialized_key_elements)}，"
            f"参考图 {report.materialized_ref_images}，"
            f"耗时 {report.materialize_seconds:.2f}s"
            + (f" ⚠️ 断链源 {report.broken_sources}" if report.broken_sources else "")
        )

        # 2. Portrait regeneration (parallel, but awaited before pipeline continues)
        if report.regenerated_portrait_characters:
            await self._regenerate_inherited_portraits(report)

        # 2b. Scene/prop「本集修订」重生成：物化层把需要演变的继承场景标了
        #     _regen_from_inherited，这里以继承图为锚 + 合并描述重生成（保几何换状态）。
        try:
            await self._regenerate_inherited_scenes()
        except Exception as e:
            log_warn(f"继承场景本集修订重生成调度失败（不阻断）：{type(e).__name__}: {e}")

        # 3. Recap LLM (background task — awaited before storyboard)
        # recap（前情提要）唯一用途是喂给 design_storyboard 生成本集分镜。若 storyboard.json
        # 已存在（reuse=llm_text/frames/videos 复用了文本、或续跑），design_storyboard 会直接
        # 从盘加载、根本不消费 recap → 此时生成 recap 是无谓的 LLM 调用（典型：图像/视频模型对比
        # 复用源文本）。故仅在本集 storyboard 需要(重新)生成时才跑 recap。
        if os.path.exists(os.path.join(self.working_dir, "storyboard.json")):
            log_skip("⏭️  storyboard 已复用/已存在 → 跳过前情提要(recap)生成（不影响复用文本）")
            self._recap_task = None
        else:
            self._recap_task = asyncio.create_task(self._maybe_generate_recap(report, script=script))

    async def _regenerate_inherited_scenes(self) -> None:
        """继承场景/道具的「本集修订」重生成（对齐角色 portrait 重生成）。

        扫描 key_elements_registry.json 里被物化层标记 ``_regen_from_inherited`` 的条目，
        以其继承图为可视锚点（保留建筑/几何/身份）+ 合并后的描述（含【本集修订】）重生成
        front，并以新 front 为锚重生成其它视图。best-effort：任一条目失败则保留原继承图，
        不阻断流水线。续跑时重生成完会清掉标记，不会重复。
        """
        registry_path = os.path.join(self.working_dir, "key_elements_registry.json")
        gen = getattr(self, "key_element_image_generator", None)
        if gen is None or not os.path.exists(registry_path):
            return
        try:
            with open(registry_path, "r", encoding="utf-8") as f:
                reg = json.load(f)
        except (OSError, json.JSONDecodeError):
            return
        entries = reg if isinstance(reg, list) else (list(reg.values()) if isinstance(reg, dict) else [])
        targets = [e for e in entries if isinstance(e, dict) and e.get("_regen_from_inherited")]
        if not targets:
            return

        from dramachain_agent.interfaces import KeyElement
        style = getattr(self, "_style", "") or ""

        def _unshare_inode(path: str) -> None:
            """断开 hardlink：物化层把继承图 hardlink 进本任务（与源集共用 inode），
            若直接 ``save()`` 原地写会**同时改写源集资产**、且导致本集重生成结果与源
            图永远字节相同（同一 inode）。这里先把内容拷到新 inode 再原子替换，使本集
            该图成为独立文件——源集保持不变、本集重生成才能真正落到自己的图上。"""
            try:
                if os.path.exists(path) and os.stat(path).st_nlink > 1:
                    tmp = f"{path}.unshare.tmp"
                    shutil.copy2(path, tmp)
                    os.replace(tmp, path)
            except OSError as ue:
                log_warn(f"  ⚠ 断开 hardlink 失败（可能改写源集图）：{path}: {ue}")

        def _record_prompt(img) -> dict:
            """读出本次实际下发的 prompt + 参考图，参考图绝对路径换算成
            working_dir 相对路径（前端 /media/ 静态路由用相对路径）。对齐正常
            生成路径的 image_prompts 落盘格式，供前端展示「生图模型输入 prompt」。"""
            refs: list[str] = []
            _wd_abs = os.path.abspath(self.working_dir)
            for p in (getattr(img, "prompt_reference_paths", None) or []):
                if not p:
                    continue
                try:
                    _p_abs = os.path.abspath(p)
                    if os.path.isabs(p) and os.path.commonpath([_p_abs, _wd_abs]) == _wd_abs:
                        refs.append(os.path.relpath(_p_abs, _wd_abs))
                    else:
                        refs.append(p)
                except Exception:
                    refs.append(p)
            return {
                "text_prompt": getattr(img, "text_prompt", "") or "",
                "reference_images": refs,
            }

        log_info(f"继承资产：{len(targets)} 个场景/道具需要本集修订重生成")
        changed = False
        for e in targets:
            eid = e.get("element_id") or e.get("name")
            try:
                paths = e.get("image_paths") or {}
                front_rel = paths.get("front") or e.get("image_path")
                if not front_rel:
                    continue
                front_abs = os.path.join(self.working_dir, front_rel)
                if not os.path.exists(front_abs):
                    continue
                el = KeyElement.model_validate({
                    k: v for k, v in e.items()
                    if not str(k).startswith("_") and k not in ("image_path", "image_paths", "errors", "image_prompts")
                })
                # 收集本次重生成实际下发的 prompt，回写 registry.image_prompts 供前端展示。
                view_prompts: dict[str, dict] = {}
                # front：以继承图为同视图锚（保几何换状态/光照）
                img = await gen.generate(
                    element=el, view="front", style=style,
                    variant_anchor_image_path=front_abs,
                )
                # 锚图已被 gen.generate 读取/上传完毕；写回前先断开与源集共用的 inode，
                # 避免原地写改写源集资产、并让本集重生成结果真正独立于源图。
                _unshare_inode(front_abs)
                img.save(front_abs)
                view_prompts["front"] = _record_prompt(img)
                # 其它视图：以新 front 为锚重生成（沿用既有多视图链路）
                for v in (el.views or []):
                    if v == "front":
                        continue
                    vrel = paths.get(v)
                    if not vrel:
                        continue
                    vabs = os.path.join(self.working_dir, vrel)
                    try:
                        vimg = await gen.generate(element=el, view=v, style=style, front_image_path=front_abs)
                        _unshare_inode(vabs)
                        vimg.save(vabs)
                        view_prompts[v] = _record_prompt(vimg)
                    except Exception as ve:
                        log_warn(f"  ✗ {eid}/{v} 本集修订重生成失败（保留原图）：{ve}")
                if view_prompts:
                    e["image_prompts"] = view_prompts
                e.pop("_regen_from_inherited", None)
                changed = True
                log_ok(f"  ✓ 继承场景本集修订重生成：{eid}")
            except Exception as ex:
                log_warn(f"  ✗ 继承场景重生成失败（保留原图）：{eid}: {type(ex).__name__}: {ex}")
        if changed:
            try:
                with open(registry_path, "w", encoding="utf-8") as f:
                    json.dump(reg, f, ensure_ascii=False, indent=2)
            except OSError:
                pass

    async def _regenerate_inherited_portraits(self, report) -> None:
        """Regenerate portraits for characters with static-feature evolution.

        Reads the manifest to find the regenerate_portrait=true entries plus
        their reference portraits (recorded in report.materialized_characters).
        Runs them in parallel; updates character_portraits_registry.json with
        the front.png entries. Side and back views are NOT generated here —
        the pipeline's normal portrait stage (which sees an incomplete dir)
        will fill them in via the standard generate_side/back flow.
        """
        from dramachain_agent.pipelines.portrait_regenerator import regenerate_portrait

        targets = []
        for mc in report.materialized_characters:
            if mc.method == "regenerate" and mc.reference_portrait_path:
                targets.append(mc)

        if not targets:
            return

        log_info(f"继承资产：{len(targets)} 个角色 portrait 需要静态特征演变重生成")

        # Read merged characters.json so we have idx + merged static_features
        chars_path = os.path.join(self.working_dir, "characters.json")
        if not os.path.exists(chars_path):
            log_warn("portrait 重生成跳过：characters.json 缺失")
            return
        with open(chars_path, "r", encoding="utf-8") as f:
            new_chars = json.load(f)
        chars_by_name = {c["identifier_in_scene"]: c for c in new_chars}

        async def _one(mc):
            char = chars_by_name.get(mc.name)
            if char is None:
                log_warn(f"portrait 重生成跳过：{mc.name} 不在 characters.json")
                return
            # 续跑保留：front.png 已重生成则跳过（避免每次续跑重复生图、刷新 mtime
            # 进而触发下游帧/视频缓存失效）。
            front_path = os.path.join(
                self.working_dir, "character_portraits",
                f"{char['idx']}_{mc.name}", "front.png",
            )
            if getattr(self, "_resume_keep_existing", False) and os.path.exists(front_path):
                log_info(f"续跑：{mc.name} front.png 已存在，跳过 portrait 重生成")
                return
            result = await regenerate_portrait(
                target_working_dir=self.working_dir,
                character_name=mc.name,
                character_index=char["idx"],
                reference_portrait_path=mc.reference_portrait_path,
                merged_static_features=char.get("static_features", ""),
                style=self._style or "",
                image_generator=self.image_generator,
                image_inference_params=getattr(self, "image_inference_params", {}) or {},
                is_visible=bool(char.get("is_visible", True)),
            )
            if result.success:
                log_ok(f"portrait 重生成完成：{mc.name} ({result.duration_seconds:.1f}s)")
                mc.regenerate_seconds = result.duration_seconds
            else:
                log_error(f"portrait 重生成失败：{mc.name} → {result.error}")

        regen_t0 = time.time()
        await asyncio.gather(*[_one(mc) for mc in targets], return_exceptions=False)
        report.portrait_regenerate_seconds = round(time.time() - regen_t0, 3)

        # Refresh registry to include regenerated front portraits.
        # (build_portraits_registry walks the dir, so just re-running from
        # inherited_assets is the simplest path.)
        try:
            from dramachain_agent.pipelines.inherited_assets import _build_portraits_registry
            _build_portraits_registry(self.working_dir, new_chars, report)
        except Exception as e:
            log_warn(f"portrait registry 刷新失败（不阻断）：{e}")

    async def _maybe_generate_recap(self, report, *, script: str) -> None:
        """Background task: write episode_recap.txt for the next-episode storyboard.

        Reads the manifest's ``previous_episodes`` list (plural). For each
        entry:

          - ``user_override_recap`` non-null → its text is preserved verbatim
            and concatenated into the final recap (no LLM call needed for
            that entry; the LLM still runs over the remaining entries unless
            all are overrides).
          - ``auto_recap_enabled=False`` → that entry contributes only what
            the user already wrote (override, if present) — no LLM input.
          - Otherwise → its script + recap + compressed storyboard feed into
            the unified recap LLM prompt as one of N "previous episode"
            blocks; the LLM synthesises one coherent recap for the new
            episode using ALL provided context.

        Backward-compat: legacy manifests with only the singular
        ``previous_episode`` field already have it mirrored into
        ``previous_episodes[0]`` by the schema validator, so this code path
        works for old and new manifests identically.
        """
        from dramachain_agent.interfaces.inherited_assets import (
            InheritedAssetsManifest,
            RecapRequest,
            RecapStatus,
        )
        from dramachain_agent.agents.episode_recap_writer import EpisodeRecapWriter

        manifest_path = os.path.join(self.working_dir, "inherited_assets.json")
        if not os.path.exists(manifest_path):
            return

        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                manifest = InheritedAssetsManifest.model_validate(json.load(f))
        except Exception as e:
            log_warn(f"recap 跳过：manifest 读取失败 {e}")
            return

        prev_eps = list(manifest.previous_episodes or [])
        if not prev_eps:
            return

        recap_path = os.path.join(self.working_dir, "episode_recap.txt")
        recap_meta_path = os.path.join(self.working_dir, "episode_recap.meta.json")
        failed_path = os.path.join(self.working_dir, "episode_recap.FAILED.txt")

        # 续跑保留：recap 已生成则不重复调 LLM / 覆盖已有结果（多集非第一集续跑时，
        # 该 hook 每次都会被触发；用户若要重新生成会先删此文件，故以文件存在性为准）。
        if getattr(self, "_resume_keep_existing", False) and \
                os.path.exists(recap_path) and os.path.getsize(recap_path) > 0:
            log_info("续跑：episode_recap.txt 已存在，跳过 recap 重新生成")
            return

        # Clean stale FAILED marker
        if os.path.exists(failed_path):
            try:
                os.remove(failed_path)
            except OSError:
                pass

        source_ids = [pe.source_task_id for pe in prev_eps]
        source_task_display = ", ".join(source_ids)

        # ── All-override fast path ────────────────────────────────────────
        # If every selected previous episode has a user_override_recap, the
        # final recap is just those overrides concatenated — no LLM call,
        # no source-task working_dir resolution needed.
        if all(pe.user_override_recap for pe in prev_eps):
            override_text = "\n\n---\n\n".join(
                (pe.user_override_recap or "").strip() for pe in prev_eps
            )
            with open(recap_path, "w", encoding="utf-8") as f:
                f.write(override_text)
            report.recap = RecapStatus(
                status="user_override",
                source_task=source_task_display,
                source_tasks=source_ids,
                generated_at=time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime()),
                char_count=len(override_text),
                covered_characters=[],
            )
            self._persist_inherit_report(report)
            return

        # ── All-disabled short-circuit ────────────────────────────────────
        # auto_recap_enabled=False means "user will hand-write later in Tab A".
        # If every entry is disabled, do nothing here (no file write).
        if all(not pe.auto_recap_enabled for pe in prev_eps):
            return

        # ── Resolve every entry's source working_dir ──────────────────────
        # Sources may be partially broken (one missing while others are fine).
        # We still call the LLM with the available sources rather than fail
        # the whole recap — broken ones are recorded but skipped.
        active_sources: list[tuple[object, str]] = []  # (pe, working_dir)
        for pe in prev_eps:
            if not pe.auto_recap_enabled:
                # disabled entry, skip from LLM input (its potential override
                # is handled in the all-override fast-path above when
                # applicable; mixed override+LLM is handled below at concat
                # time).
                continue
            src = next((s for s in manifest.source_tasks if s.task_id == pe.source_task_id), None)
            if src is None or not os.path.isdir(src.working_dir):
                log_warn(f"recap: 跳过断链来源 {pe.source_task_id}（working_dir 缺失）")
                continue
            active_sources.append((pe, src.working_dir))

        if not active_sources:
            self._write_recap_failed(
                failed_path,
                f"全部上一集 source 不可用：{source_task_display}",
            )
            report.recap = RecapStatus(
                status="failed",
                source_task=source_task_display,
                source_tasks=source_ids,
                error="all prev_sources missing",
            )
            self._persist_inherit_report(report)
            return

        # ── Aggregate context across active previous episodes ─────────────
        # Each previous episode contributes script + episode_recap.txt +
        # compressed storyboard. We label each block with its task_id so the
        # recap LLM can disentangle them and synthesise one coherent recap.
        script_blocks: list[str] = []
        recap_blocks: list[str] = []
        storyboard_blocks: list[str] = []

        for pe, prev_dir in active_sources:
            tag = pe.source_task_id
            ps = self._read_text_safe(os.path.join(prev_dir, "script_canonical.txt")) \
                or self._read_text_safe(os.path.join(prev_dir, "script.txt")) \
                or ""
            if ps:
                script_blocks.append(f"===== [Episode {tag}] script =====\n{ps}")
            pr = self._read_text_safe(os.path.join(prev_dir, "episode_recap.txt"))
            # If this entry also has a user_override_recap, it takes precedence
            # over the previously-persisted recap file when feeding the LLM.
            if pe.user_override_recap:
                pr = pe.user_override_recap
            if pr:
                recap_blocks.append(f"===== [Episode {tag}] recap =====\n{pr}")
            sb = self._compress_prev_storyboard(prev_dir)
            if sb:
                storyboard_blocks.append(f"===== [Episode {tag}] storyboard =====\n{sb}")

        prev_script_aggregated = "\n\n".join(script_blocks)
        prev_recap_aggregated = "\n\n".join(recap_blocks) if recap_blocks else None
        prev_storyboard_aggregated = "\n\n".join(storyboard_blocks)

        # Inherited character names from new task's characters.json
        chars_path = os.path.join(self.working_dir, "characters.json")
        inherited_names: list[str] = []
        if os.path.exists(chars_path):
            try:
                with open(chars_path, "r", encoding="utf-8") as f:
                    inherited_names = [c.get("identifier_in_scene", "") for c in json.load(f)]
            except (json.JSONDecodeError, OSError):
                pass

        request = RecapRequest(
            previous_storyboard_compressed=prev_storyboard_aggregated,
            previous_script_canonical=prev_script_aggregated,
            previous_recap=prev_recap_aggregated,
            inherited_character_names=[n for n in inherited_names if n],
        )

        recap_t0 = time.time()
        try:
            writer = EpisodeRecapWriter(chat_model=self.chat_model)
            response = await writer.write_recap(request)
            with open(recap_path, "w", encoding="utf-8") as f:
                f.write(response.recap_text or "")
            meta = {
                "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime()),
                "duration_seconds": round(time.time() - recap_t0, 3),
                "char_count": len(response.recap_text or ""),
                "covered_characters": response.covered_characters,
                "source_task": source_task_display,
                "source_tasks": source_ids,
            }
            with open(recap_meta_path, "w", encoding="utf-8") as f:
                json.dump(meta, f, ensure_ascii=False, indent=2)
            report.recap = RecapStatus(
                status="success",
                source_task=source_task_display,
                source_tasks=source_ids,
                generated_at=meta["generated_at"],
                char_count=meta["char_count"],
                covered_characters=response.covered_characters,
            )
            log_ok(
                f"前情提要生成完成（{meta['char_count']} 字，"
                f"{meta['duration_seconds']:.1f}s，"
                f"汇总 {len(active_sources)} 集上下文）"
            )
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            log_warn(f"前情提要生成失败（不阻断主流程）：{err}")
            self._write_recap_failed(failed_path, err)
            report.recap = RecapStatus(
                status="failed",
                source_task=source_task_display,
                source_tasks=source_ids,
                error=err,
            )

        self._persist_inherit_report(report)

    async def _await_recap_task_if_any(self) -> None:
        """Block until recap LLM finishes (best-effort)."""
        task = getattr(self, "_recap_task", None)
        if task is None:
            return
        try:
            await task
        except Exception as e:
            log_warn(f"recap 后台任务抛出（已被内部 catch，仅日志）：{e}")

    @staticmethod
    def _read_text_safe(path: str) -> str | None:
        if not os.path.exists(path):
            return None
        try:
            with open(path, "r", encoding="utf-8") as f:
                return f.read().strip()
        except OSError:
            return None

    @staticmethod
    def _compress_prev_storyboard(prev_dir: str) -> str:
        """Render storyboard.json as compact prose for the recap LLM.

        Keeps ``idx``, ``visual_desc`` (truncated), ``audio_desc`` (truncated)
        per shot. Total budget targets ~3-5k tokens.
        """
        sb_path = os.path.join(prev_dir, "storyboard.json")
        if not os.path.exists(sb_path):
            return ""
        try:
            with open(sb_path, "r", encoding="utf-8") as f:
                shots = json.load(f)
        except (json.JSONDecodeError, OSError):
            return ""

        lines: list[str] = []
        for shot in shots:
            if not isinstance(shot, dict):
                continue
            idx = shot.get("idx", "?")
            visual = (shot.get("visual_desc") or "").strip()
            audio = (shot.get("audio_desc") or "").strip()
            if len(visual) > 400:
                visual = visual[:400] + "…"
            if len(audio) > 200:
                audio = audio[:200] + "…"
            lines.append(f"[Shot {idx}] {visual}\n  audio: {audio}")
        return "\n".join(lines)

    def _persist_inherit_report(self, report) -> None:
        """Re-write inherit_report.json with updated recap status."""
        from dramachain_agent.pipelines.inherited_assets import REPORT_FILENAME, _report_to_dict
        try:
            with open(os.path.join(self.working_dir, REPORT_FILENAME), "w", encoding="utf-8") as f:
                json.dump(_report_to_dict(report), f, ensure_ascii=False, indent=2)
        except OSError as e:
            log_warn(f"inherit_report.json 持久化失败：{e}")

    @staticmethod
    def _write_recap_failed(path: str, msg: str) -> None:
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write(msg)
        except OSError:
            pass

    async def _run_pipeline(
        self,
        script: str,
        user_requirement: str,
        style: str,
        stop_after_stage: Optional[Literal["llm_text", "characters", "frames", "videos"]] = None,
        characters: List[CharacterInScene] = None,
        character_portraits_registry: Optional[Dict[str, Dict[str, Dict[str, str]]]] = None,
    ) -> PipelineStageResult:
        # Store style as instance attribute so all downstream methods can access it
        self._style = style or ""

        # ── Initialize metrics tracking context ──
        MetricsContext.set(working_dir=self.working_dir, stage="init")
        _stage_timers: dict[str, float] = {}
        _wd = self.working_dir

        stage_banner("初始化 Pipeline")
        config_summary({
            "working_dir": short_path(_wd),
            "chat_model": self.chat_model,
            "image_gen": type(self.image_generator).__name__,
            "video_gen": type(self.video_generator).__name__,
            "selection": self.selection_mode,
            "img_candidates": self.image_candidate_count,
            "vid_candidates": self.video_candidate_count,
        })

        # ── Multi-episode series: cross-task asset inheritance ─────────────
        # If <working_dir>/inherited_assets.json exists, materialize inherited
        # characters / portraits / key_elements / ref_images / style here, and
        # kick off recap LLM + portrait regeneration in parallel.
        # If the manifest is absent (independent task), this is a fast no-op.
        # Failures in this section are non-fatal — pipeline continues with whatever
        # was successfully materialized; broken assets are recorded in
        # inherit_report.json for the web UI to surface.
        await self._materialize_and_dispatch_inherited_assets(script=script)


        # Compute max shot duration for duration-aware storyboard design
        self._max_shot_duration = self._compute_max_shot_duration()
        if self._max_shot_duration is not None:
            log_info(f"时长感知分镜: max_shot_duration = {self._max_shot_duration}s")

        # ── Load script reference images and rewrite script ──
        from dramachain_agent.utils.image import load_script_reference_images, rewrite_script_image_refs
        self._script_ref_images = load_script_reference_images(self.working_dir)
        if self._script_ref_images:
            print(f"📎 Loaded {len(self._script_ref_images)} script reference images")
            script = await rewrite_script_image_refs(self.chat_model, script, self._script_ref_images)
            canonical_path = os.path.join(self.working_dir, "script_canonical.txt")
            with open(canonical_path, "w", encoding="utf-8") as f:
                f.write(script)
            print(f"📝 Script references standardized → script_canonical.txt")
        else:
            self._script_ref_images = []

        if characters is None:
            stage_banner("角色提取")
            self._set_llm_moderation_stage("角色提取")
            mark_stage_start(self.working_dir, "characters")
            MetricsContext.update_stage("characters")
            _chars_t0 = time.time()
            characters = await self.extract_characters(script=script, reference_images=self._script_ref_images)
            from dramachain_agent.utils.metrics_tracker import record_stage_time
            record_stage_time(self.working_dir, "characters", None, time.time() - _chars_t0)

        character_portraits_registry_task: Optional[asyncio.Task] = None
        character_portraits_registry_path = os.path.join(self.working_dir, "character_portraits_registry.json")
        # stop_after_stage="llm_text": 跳过肖像生成，仅跑 characters + storyboard + camera_tree + shot_description
        if stop_after_stage != "llm_text" and character_portraits_registry is None:
            _loaded_registry = None
            if os.path.exists(character_portraits_registry_path):
                with open(character_portraits_registry_path, "r", encoding="utf-8") as f:
                    _loaded_registry = json.load(f)
                print(f"🚀 Loaded {len(_loaded_registry)} character portraits from existing file.")

            # Check if all characters are present in the loaded registry;
            # if any are missing, trigger supplementary generation.
            _all_present = False
            if _loaded_registry is not None:
                _missing = [
                    c.identifier_in_scene for c in characters
                    if c.identifier_in_scene not in _loaded_registry
                ]
                if _missing:
                    print(f"⚠️ Registry incomplete, missing portraits for: {_missing}. Triggering supplementary generation...")
                else:
                    _all_present = True
                    character_portraits_registry = _loaded_registry

            if not _all_present:
                stage_banner("角色肖像生成")
                mark_stage_start(self.working_dir, "portraits")
                MetricsContext.update_stage("portraits")
                character_portraits_registry_task = asyncio.create_task(
                    self.generate_character_portraits(
                        characters=characters,
                        character_portraits_registry=_loaded_registry,
                        style=style,
                    )
                )

        # ── 判断是否走分阶段自适应 or 固定选优（两者都需要串行化） ──
        is_fixed_judge = (
            self.selection_mode == "auto_fixed"
            and self._portrait_judger is not None
        )
        is_staged_adaptive = (
            self.selection_mode == "auto_adaptive"
            and self.staged_adaptive
            and self.judger_vlm_client is not None
        )
        is_legacy_adaptive = (
            self.selection_mode == "auto_adaptive"
            and not self.staged_adaptive
            and self.judger_vlm_client is not None
        )
        needs_serial = is_fixed_judge or is_staged_adaptive

        # 分阶段自适应：提前构造 controller（跨阶段复用同一实例以保持迭代状态）
        _adaptive_controller = None
        if is_staged_adaptive or is_legacy_adaptive:
            from dramachain_agent.auto_judger.adaptive_controller import AdaptiveController
            _adaptive_controller = AdaptiveController(
                pipeline=self,
                vlm_client=self.judger_vlm_client,
                score_threshold=self.judger_score_threshold,
                max_iterations=self.max_judger_iterations,
                max_portrait_iterations=self.max_portrait_iterations,
                max_frame_iterations=self.max_frame_iterations,
                max_video_iterations=self.max_video_iterations,
                retry_candidates=self.judger_retry_candidates,
                portrait_judger=self._portrait_judger,
                frame_judger=self._frame_judger,
                video_judger=self._video_judger,
            )

        if stop_after_stage == "characters":
            if character_portraits_registry_task is not None:
                character_portraits_registry = await character_portraits_registry_task
                try:
                    with open(character_portraits_registry_path, "w", encoding="utf-8") as f:
                        json.dump(character_portraits_registry, f, ensure_ascii=False, indent=4)
                except Exception:
                    pass
                print(
                    f"☑️ Generated {len(character_portraits_registry)} character portraits and saved to {character_portraits_registry_path}."
                )

            missing_required_portraits = self._collect_missing_required_portraits(
                characters=characters,
                character_portraits_registry=character_portraits_registry,
            )
            if missing_required_portraits:
                missing_summary = ", ".join(
                    f"{item['character']} missing {', '.join(item['missing_views'])}"
                    for item in missing_required_portraits
                )
                raise RuntimeError(f"Character portrait stage incomplete: {missing_summary}")

            if is_fixed_judge:
                character_portraits_registry = await self._judge_portraits_inline(
                    characters=characters,
                    character_portraits_registry=character_portraits_registry,
                    style=style,
                )

            if is_staged_adaptive:
                await _adaptive_controller.optimize_portraits(
                    characters=characters,
                    character_portraits_registry=character_portraits_registry,
                    style=style, script=script,
                )

            # stop_after_stage=="characters"：在返回之前抽取场景图（grid / multiref 模式）
            # 让"角色 portraits + 场景图"作为一个完整的视觉资产层一并产出，
            # 与下游"复用 characters 档"语义对齐（angle 列表 = 角色图 + 场景图）。
            _ke_should_extract_chars_stop = (
                self._is_multiref_bundle_mode()
                or getattr(self, "_composite_grid_enabled", False)
            )
            if _ke_should_extract_chars_stop:
                _ke_scenes_only_chars_stop = (
                    not self._is_multiref_bundle_mode()
                    and getattr(self, "_composite_grid_enabled", False)
                )
                await self._extract_key_elements(
                    script=script,
                    characters=characters,
                    scenes_only=_ke_scenes_only_chars_stop,
                )

            return PipelineStageResult(
                completed_stage="characters",
                stopped_early=True,
                result_path=character_portraits_registry_path,
            )

        async def _design_shots():
            stage_banner("分镜设计")
            self._set_llm_moderation_stage("分镜设计")
            mark_stage_start(self.working_dir, "storyboard")
            MetricsContext.update_stage("storyboard")
            _storyboard_t0 = time.time()
            # 注：force_ff2v_only=True 时 user_requirement 已在更上层（batch.py /
            # shared_batch.py 写 user_requirement.txt 之前）由
            # ``dramachain_agent.utils.requirement_hint.compute_effective_user_requirement`` 注入了硬约束
            # hint 并落盘，本处接到的 user_requirement 已是 augmented 版本，无需重复增强。

            # Multi-episode: ensure recap LLM has finished writing episode_recap.txt
            # before storyboard reads it. Safe no-op when no inheritance is set up.
            await self._await_recap_task_if_any()

            storyboard = await self.design_storyboard(
                script=script,
                characters=characters,
                user_requirement=user_requirement,
                style=style,
                max_shot_duration=self._max_shot_duration,
                reference_images=self._script_ref_images,
                working_dir=self.working_dir,
            )

            # decompose_visual_descriptions 会在 multiref / grid 模式下读取本 registry，
            # 把可用 element_ids 喂给 LLM 让其填 key_element_ids 字段。
            # （registry 已在 _extract_key_elements 阶段—storyboard 之前—落盘）
            shot_descriptions = await self.decompose_visual_descriptions(
                shot_brief_descriptions=storyboard,
                characters=characters,
                style=style,
                max_shot_duration=self._max_shot_duration,
                reference_images=self._script_ref_images,
            )

            # grid2v / keyframe2v：用一次全局 pass 统一定锚每个 shot 的场景参考图，
            # 修正 per-shot decompose 因孤立推断（紧凑特写缺地点线索）造成的场景误配。
            # best-effort：失败时保留逐镜分配，不阻塞流水线。
            await self._assign_scene_anchors_global(
                shot_briefs=storyboard,
                shot_descriptions=shot_descriptions,
            )
            from dramachain_agent.utils.metrics_tracker import record_stage_time
            record_stage_time(self.working_dir, "storyboard", None, time.time() - _storyboard_t0)

            # 摄像机树（LLM 父子推断）只对 standard（父首帧→转场抽帧）与 smartref
            # （继承关系种子）有实际作用；grid2v / keyframe2v / multiref2v 不消费父子边，
            # 故跳过这一环节（不调 LLM、不标记 stage）。grid/keyframe 的 frames 阶段仍
            # 需要按 cam_idx 的机位分组，所以 infer_tree=False 时仍返回分组（parent_* 全 None）。
            _skip_camera_tree = (
                getattr(self, "_multiref_enabled", False)
                or getattr(self, "_composite_grid_enabled", False)
            )
            if _skip_camera_tree:
                camera_tree = await self.construct_camera_tree(
                    shot_descriptions=shot_descriptions,
                    infer_tree=False,
                )
                log_skip(
                    "⏭️  跳过摄像机树环节（grid2v / keyframe2v / multiref2v 不消费父子边，"
                    "仅按 cam_idx 分组供帧阶段使用）"
                )
            else:
                mark_stage_start(self.working_dir, "camera_tree")
                MetricsContext.update_stage("camera_tree")
                _camera_t0 = time.time()
                camera_tree = await self.construct_camera_tree(
                    shot_descriptions=shot_descriptions,
                )
                record_stage_time(self.working_dir, "camera_tree", None, time.time() - _camera_t0)

            # smartref2v：不再单独用 LLM 判定镜头继承关系（continuation_from /
            # is_scene_continuous）。继承父镜直接复用**摄像机树的父节点**
            # （cam.parent_shot_idx），视频阶段据此等父视频、抽段末帧、VLM 选继承帧。
            # 这样两套关系合并为一棵树（摄像机树），树分叉时视频阶段可恢复并行。
            return storyboard, shot_descriptions, camera_tree

        # ── 多参考生视频 / grid 路线：在分镜设计之前抽取场景元素并生成参考图 ──
        # 顺序：characters → portraits → key_elements → storyboard → camera_tree。
        # 把 _extract_key_elements 提前到 _design_shots 之前的目的：
        #   1. 在 UI / progress chip 上让"场景图"阶段紧跟"肖像生成"，与角色 portrait
        #      一起作为"视觉参考资产"集中展示，而不是混在 storyboard 阶段中间。
        #   2. 让下游 decompose 在装配 <KEY_ELEMENTS_AVAILABLE> 时拿到的是已落盘
        #      的完整 registry，避免在同一阶段内既写 storyboard 又抽 key_elements
        #      的隐式时序耦合。
        # 这里只依赖 script + characters，不依赖 storyboard 输出；与 portraits 异步
        # 任务并发执行（需 await portraits 时再独立 await）。
        _ke_should_extract = (
            self._is_multiref_bundle_mode()
            or getattr(self, "_composite_grid_enabled", False)
        )
        if _ke_should_extract:
            _ke_scenes_only = (
                not self._is_multiref_bundle_mode()
                and getattr(self, "_composite_grid_enabled", False)
            )
            await self._extract_key_elements(
                script=script,
                characters=characters,
                scenes_only=_ke_scenes_only,
                # 只到分镜（llm_text）时仅产出文本、跳过参考图生成（避免占位图浪费）
                text_only=(stop_after_stage == "llm_text"),
            )

        try:
            storyboard, shot_descriptions, camera_tree = await asyncio.create_task(_design_shots())
        finally:
            # 落盘 LLM 阶段审核改写记录（成功/失败都写，供前端「分镜设计」展示原始↔过审）。
            self._flush_llm_moderation_rewrites()

        # ── 自适应时长估算 ──
        if self.adaptive_duration:
            mark_stage_start(self.working_dir, "duration_estimation")
            MetricsContext.update_stage("duration_estimation")
            _dur_t0 = time.time()
            await self._estimate_shot_durations(shot_descriptions)
            from dramachain_agent.utils.metrics_tracker import record_stage_time
            record_stage_time(self.working_dir, "duration_estimation", None, time.time() - _dur_t0)

        # ── stop_after_stage="llm_text": LLM 文本阶段完成后立即停止（不跑肖像/帧图/视频） ──
        if stop_after_stage == "llm_text":
            storyboard_path = os.path.join(self.working_dir, "storyboard.json")
            return PipelineStageResult(
                completed_stage="llm_text",
                stopped_early=True,
                result_path=storyboard_path,
            )

        if character_portraits_registry_task is not None:
            character_portraits_registry = await character_portraits_registry_task
            character_portraits_registry_path = os.path.join(self.working_dir, "character_portraits_registry.json")
            try:
                with open(character_portraits_registry_path, "w", encoding="utf-8") as f:
                    json.dump(character_portraits_registry, f, ensure_ascii=False, indent=4)
            except Exception:
                pass
            print(
                f"☑️ Generated {len(character_portraits_registry)} character portraits and saved to {character_portraits_registry_path}."
            )

        # ── AutoJudger 固定选优：肖像环节完成后立即评分选优 ──
        if is_fixed_judge:
            character_portraits_registry = await self._judge_portraits_inline(
                characters=characters,
                character_portraits_registry=character_portraits_registry,
                style=style,
            )

        # ── 分阶段自适应：肖像环节完成后立即迭代优化 ──
        if is_staged_adaptive:
            await _adaptive_controller.optimize_portraits(
                characters=characters,
                character_portraits_registry=character_portraits_registry,
                style=style, script=script,
                shot_descriptions=shot_descriptions,
            )

        # ── Multi-reference video mode: SKIP frames stage entirely ──
        # 多参考生视频模式下，frames 阶段不生成任何 first_frame.png / last_frame.png /
        # 合成图。把 stage marker 标记为已完成（skipped），预 set 所有 shot 的
        # frame_events 信号，然后直接跑 video_tasks；之后 fall through 到 standard
        # 流程末尾的失败检查 + selection / 拼接逻辑（与标准模式共用）。
        _multiref_skipped_frames_videos = False
        if self._is_multiref_bundle_mode():
            _is_smartref = getattr(self, "_smartref_enabled", False)
            _mode_label = "smartref" if _is_smartref else "multiref"
            stage_banner(f"{_mode_label}生视频：跳过 frames 阶段 ({len(shot_descriptions)} shots)")
            mark_stage_start(self.working_dir, "frames")
            MetricsContext.update_stage("frames")
            _frames_t0 = time.time()
            for sd in shot_descriptions:
                events = self.frame_events.get(sd.idx) or {}
                for ev in events.values():
                    try:
                        ev.set()
                    except Exception:
                        pass
            from dramachain_agent.utils.metrics_tracker import record_stage_time
            record_stage_time(self.working_dir, "frames", None, time.time() - _frames_t0)
            log_skip(
                f"⏭️  frames stage skipped ({_mode_label} enabled) — "
                f"{len(shot_descriptions)} shots will go straight to refimg2v"
            )

            if stop_after_stage == "frames":
                # 共享改写阶段：分叉前把"与视频模型无关"的参考图 bundle + 锚点
                # motion_desc 只算一次并落盘（multiref，非 smartref）。各视频模型分支
                # copy 走这份预备产物后只生成，不再各自重选图/重锚点 → 视频对比公平。
                try:
                    await self.prepare_video_prompts(shot_descriptions)
                except Exception as _pe:
                    log_warn(
                        f"prepare_video_prompts 失败（{type(_pe).__name__}: {_pe}）；"
                        "视频分支将各自改写"
                    )
                return PipelineStageResult(
                    completed_stage="frames",
                    stopped_early=True,
                    result_path=os.path.join(self.working_dir, "shots"),
                )

            stage_banner(f"视频生成 ({len(shot_descriptions)} shots, {_mode_label} refimg2v)")
            mark_stage_start(self.working_dir, "videos")
            MetricsContext.update_stage("videos")
            _videos_t0 = time.time()
            self._pre_clean_failed_shots(shot_descriptions, "video")
            if _is_smartref:
                # smartref：按镜头继承图拓扑分波，父 clip 先生成 → 选继承帧 → 子 clip。
                await self._run_smartref_video_stage(shot_descriptions)
            else:
                video_tasks = [
                    self._safe_generate_video_for_shot(shot_description=sd)
                    for sd in shot_descriptions
                ]
                await asyncio.gather(*video_tasks, return_exceptions=True)
            record_stage_time(self.working_dir, "videos", None, time.time() - _videos_t0)
            _multiref_skipped_frames_videos = True

        # ── Frames stage (standard path; skipped when multiref enabled) ──
        if _multiref_skipped_frames_videos:
            # multiref 路径已在上方完成 frames-skip + videos；fall through 到下方
            # 共享的失败检查 + selection_map + 拼接逻辑（与 standard 路径相同）。
            pass
        else:
            stage_banner(f"首尾帧生成 ({len(shot_descriptions)} shots)")
            mark_stage_start(self.working_dir, "frames")
            MetricsContext.update_stage("frames")
            _frames_t0 = time.time()
    
            # Pre-clean: for shots that previously failed, remove stale FAILED markers
            # and purge zero-byte (corrupted) candidate files so they get regenerated.
            self._pre_clean_failed_shots(shot_descriptions, "frame")
            self._pre_clean_failed_shots(shot_descriptions, "video")
    
            frame_tasks = [
                self._safe_generate_frames_for_camera(
                    camera=camera,
                    shot_descriptions=shot_descriptions,
                    characters=characters,
                    character_portraits_registry=character_portraits_registry,
                    allow_transition_assets=stop_after_stage != "frames",
                    force_last_frame=False,
                )
                for camera in camera_tree
            ]
    
            if needs_serial:
                # 固定选优 / 分阶段自适应：串行化——先完成所有帧图，优化后再生成视频
                await asyncio.gather(*frame_tasks, return_exceptions=True)
    
                if is_fixed_judge:
                    await self._judge_frames_inline(
                        shot_descriptions=shot_descriptions,
                        style=style,
                        script=script,
                    )
    
                if is_staged_adaptive:
                    await _adaptive_controller.optimize_frames(
                        characters=characters,
                        shot_descriptions=shot_descriptions,
                        character_portraits_registry=character_portraits_registry,
                        style=style, script=script,
                    )
    
                # Check for frame-level failures in serial mode
                failed_frames_serial = [
                    sd.idx for sd in shot_descriptions
                    if os.path.exists(os.path.join(self.working_dir, "shots", str(sd.idx), "frame_FAILED.txt"))
                ]
                if failed_frames_serial and len(failed_frames_serial) == len(shot_descriptions):
                    raise RuntimeError(
                        f"帧图生成阶段全部失败 ({len(failed_frames_serial)}/{len(shot_descriptions)} shots)。"
                        f"请检查图片生成 API 是否可用。失败的 shots: {failed_frames_serial}"
                    )
                elif failed_frames_serial:
                    print(
                        f"⚠️ 帧图生成阶段部分失败 ({len(failed_frames_serial)}/{len(shot_descriptions)} shots)，"
                        f"继续执行可用 shots。失败的 shots: {failed_frames_serial}"
                    )
    
                if stop_after_stage == "frames":
                    from dramachain_agent.utils.metrics_tracker import record_stage_time
                    record_stage_time(self.working_dir, "frames", None, time.time() - _frames_t0)
                    return PipelineStageResult(
                        completed_stage="frames",
                        stopped_early=True,
                        result_path=os.path.join(self.working_dir, "shots"),
                    )
    
                # ── Videos stage (serial path) ──
                from dramachain_agent.utils.metrics_tracker import record_stage_time
                record_stage_time(self.working_dir, "frames", None, time.time() - _frames_t0)
                stage_banner(f"视频生成 ({len(shot_descriptions)} shots)")
                mark_stage_start(self.working_dir, "videos")
                MetricsContext.update_stage("videos")
                _videos_t0 = time.time()
    
                video_tasks = [
                    self._safe_generate_video_for_shot(shot_description=sd)
                    for sd in shot_descriptions
                ]
                await asyncio.gather(*video_tasks, return_exceptions=True)
    
                if is_fixed_judge:
                    await self._judge_videos_inline(
                        shot_descriptions=shot_descriptions,
                        style=style,
                        script=script,
                    )
    
                if is_staged_adaptive:
                    await _adaptive_controller.optimize_videos(
                        characters=characters,
                        shot_descriptions=shot_descriptions,
                        character_portraits_registry=character_portraits_registry,
                        style=style, script=script,
                    )
                    await _adaptive_controller.finalize_report(
                        characters=characters,
                        shot_descriptions=shot_descriptions,
                        style=style, script=script,
                    )
    
                # Check for video-level failures in serial mode
                failed_videos_serial = [
                    sd.idx for sd in shot_descriptions
                    if os.path.exists(os.path.join(self.working_dir, "shots", str(sd.idx), "video_FAILED.txt"))
                ]
                if failed_videos_serial and len(failed_videos_serial) == len(shot_descriptions):
                    raise RuntimeError(
                        f"视频生成阶段全部失败 ({len(failed_videos_serial)}/{len(shot_descriptions)} shots)。"
                        f"请检查视频生成 API 是否可用。失败的 shots: {failed_videos_serial}"
                    )
                elif failed_videos_serial:
                    print(
                        f"⚠️ 视频生成阶段部分失败 ({len(failed_videos_serial)}/{len(shot_descriptions)} shots)，"
                        f"继续执行可用 shots。失败的 shots: {failed_videos_serial}"
                    )
    
            elif stop_after_stage == "frames" and self.selection_mode != "auto_adaptive":
                await asyncio.gather(*frame_tasks, return_exceptions=True)
    
                from dramachain_agent.utils.metrics_tracker import record_stage_time
                record_stage_time(self.working_dir, "frames", None, time.time() - _frames_t0)
    
                missing_required_frames = self._collect_missing_required_frames(
                    shot_descriptions,
                    force_last_frame=False,
                )
                if missing_required_frames:
                    missing_summary = ", ".join(
                        f"shot {item['shot_idx']} missing {', '.join(item['missing_frame_types'])}"
                        for item in missing_required_frames
                    )
                    raise RuntimeError(f"Frame stage incomplete: {missing_summary}")
    
                return PipelineStageResult(
                    completed_stage="frames",
                    stopped_early=True,
                    result_path=os.path.join(self.working_dir, "shots"),
                )
    
            else:
                video_tasks = [
                    self._safe_generate_video_for_shot(shot_description=shot_description)
                    for shot_description in shot_descriptions
                ]
                # In parallel mode, frames and videos run concurrently
                MetricsContext.update_stage("frames_and_videos")
                await asyncio.gather(*frame_tasks, *video_tasks, return_exceptions=True)
                _fv_wall_elapsed = time.time() - _frames_t0
                from dramachain_agent.utils.metrics_tracker import record_stage_time
                record_stage_time(self.working_dir, "frames", None, _fv_wall_elapsed)
                record_stage_time(self.working_dir, "videos", None, _fv_wall_elapsed)

        # ── Check for stage-level failures ──
        # Scan for FAILED markers. All-fail → fatal; partial-fail → warn & continue
        # so that available shots can still produce the final video.
        failed_frames = []
        failed_videos = []
        for sd in shot_descriptions:
            shot_dir = os.path.join(self.working_dir, "shots", str(sd.idx))
            if os.path.exists(os.path.join(shot_dir, "frame_FAILED.txt")):
                failed_frames.append(sd.idx)
            if os.path.exists(os.path.join(shot_dir, "video_FAILED.txt")):
                failed_videos.append(sd.idx)
        total_shots = len(shot_descriptions)
        if failed_frames and len(failed_frames) == total_shots:
            raise RuntimeError(
                f"帧图生成阶段全部失败 ({len(failed_frames)}/{total_shots} shots)。"
                f"请检查图片生成 API 是否可用。失败的 shots: {failed_frames}"
            )
        elif failed_frames:
            print(
                f"⚠️ 帧图生成阶段部分失败 ({len(failed_frames)}/{total_shots} shots)，"
                f"继续执行可用 shots。失败的 shots: {failed_frames}"
            )
        if failed_videos and len(failed_videos) == total_shots:
            # 短剧批量任务：整段视频全失败时，若**全部都是内容审核(提示词敏感)拦截**，则不视为
            # 致命错误（保留失败标记/状态，但让本次 run 以 partial_success 收尾，不抛异常）——
            # 便于上层编排器(series_runner)区分"审核失败"与"API 不可用"，前者不连累后续集。
            if all(self._video_shot_failure_is_moderation(idx) for idx in failed_videos):
                print(
                    f"⚠️ 视频生成阶段全部失败 ({len(failed_videos)}/{total_shots} shots)，"
                    f"但均为内容审核(提示词敏感)拦截 —— 保留失败状态，不视为致命错误。"
                    f"失败的 shots: {failed_videos}"
                )
            else:
                raise RuntimeError(
                    f"视频生成阶段全部失败 ({len(failed_videos)}/{total_shots} shots)。"
                    f"请检查视频生成 API 是否可用。失败的 shots: {failed_videos}"
                )
        elif failed_videos:
            print(
                f"⚠️ 视频生成阶段部分失败 ({len(failed_videos)}/{total_shots} shots)，"
                f"继续执行可用 shots。失败的 shots: {failed_videos}"
            )

        if stop_after_stage == "videos" and self.selection_mode != "auto_adaptive":
            return PipelineStageResult(
                completed_stage="videos",
                stopped_early=True,
                result_path=os.path.join(self.working_dir, "shots"),
            )

        # ── AutoJudger: 传统瀑布式自适应迭代（staged_adaptive=False 时） ──
        if is_legacy_adaptive:
            await _adaptive_controller.run_adaptive_loop(
                characters=characters,
                shot_descriptions=shot_descriptions,
                character_portraits_registry=character_portraits_registry,
                style=style,
                script=script,
            )

        selection_map = self._load_selection_map()
        self._validate_selection(shot_descriptions, selection_map)
        final_video_path = self._try_concatenate_available_videos(shot_descriptions, selection_map)

        # Collect all partial failures for the final summary
        all_failed_shots = sorted(set(failed_frames + failed_videos))

        if final_video_path:
            print(f"☑️ Concatenated available videos, saved to {final_video_path}.")
            if all_failed_shots:
                print(
                    f"⚠️ Pipeline 部分完成：已拼接可用视频 ({total_shots - len(all_failed_shots)}/{total_shots} shots)，"
                    f"但以下 shots 生成失败: {all_failed_shots}。"
                    f"失败帧: {failed_frames or '无'}, 失败视频: {failed_videos or '无'}。"
                    f"可续跑重试失败的 shots。"
                )
            return PipelineStageResult(
                completed_stage="final",
                stopped_early=False,
                result_path=final_video_path,
            )

        print("⚠️ No videos available to concatenate; skipping final video.")
        return PipelineStageResult(
            completed_stage="final",
            stopped_early=False,
            result_path=os.path.join(self.working_dir, "final_video.mp4"),
        )

    async def _judge_portraits_inline(
        self,
        characters: List,
        character_portraits_registry: Dict,
        style: str,
    ) -> Dict:
        """固定选优：以三视图组为整体单位评判，从 N 组中选出最优组。
        已有评判结果的角色会跳过（支持断点续跑）。
        API 调用失败时抛出 JudgerAPIError 中断任务。
        """
        import re as _re
        from dramachain_agent.auto_judger.base_judger import BaseJudger
        from dramachain_agent.auto_judger.models import JudgeContext, JudgerAPIError
        from dramachain_agent.auto_judger.portrait_judger import PortraitGroupCandidate

        print("\n" + "="*60)
        print("[AutoJudger] 肖像阶段评分选优（三视图组整体评判）")
        print("="*60)
        for char in characters:
            identifier = char.identifier_in_scene
            char_dir = os.path.join(self.working_dir, "character_portraits", f"{char.idx}_{identifier}")

            save_path = os.path.join(char_dir, "portrait_group_judge_result.json")
            existing_result = BaseJudger.load_result(save_path)
            if existing_result and existing_result.scores:
                print(f"  {identifier}: 已有评判结果 (best=组 #{existing_result.best_candidate_index})，跳过")
                self._apply_portrait_group_selection(char, char_dir, existing_result)
                continue

            all_group_ids: dict[int, dict[str, str]] = {}
            for view in ("front", "side", "back"):
                cand_dir = os.path.join(char_dir, f"{view}_candidates")
                if not os.path.isdir(cand_dir):
                    continue
                for fname in sorted(os.listdir(cand_dir)):
                    m = _re.match(r"candidate_(\d+)\.(png|jpe?g)$", fname, _re.IGNORECASE)
                    if m:
                        gid = int(m.group(1))
                        all_group_ids.setdefault(gid, {})[view] = os.path.join(cand_dir, fname)

            complete_groups = [
                PortraitGroupCandidate(
                    group_index=gid,
                    front_path=views.get("front", ""),
                    side_path=views.get("side", ""),
                    back_path=views.get("back", ""),
                )
                for gid, views in sorted(all_group_ids.items())
                if len(views) >= 2
            ]

            if len(complete_groups) <= 1:
                print(f"  {identifier}: 仅 {len(complete_groups)} 组候选，跳过评判")
                continue

            print(f"\n  [Judger] 评分 {identifier} 三视图组 ({len(complete_groups)} 组候选)...")

            desc_parts = [f"角色: {identifier}"]
            if hasattr(char, "static_description") and char.static_description:
                desc_parts.append(char.static_description)
            elif hasattr(char, "static_features") and char.static_features:
                desc_parts.append(char.static_features)

            context = JudgeContext(
                stage="portrait",
                target_description="\n".join(desc_parts),
                style=style,
                character_name=identifier,
                script_reference_images=getattr(self, '_script_ref_images', None) or None,
            )
            result = await self._portrait_judger.judge_groups(complete_groups, context)

            self._portrait_judger.save_result(result, save_path)

            for s in result.scores:
                marker = " <-- BEST" if s.candidate_index == result.best_candidate_index else ""
                print(f"    组 #{s.candidate_index}: {s.score}/10{marker}")
                if s.reasoning:
                    print(f"      reasoning: {s.reasoning[:200]}")
                if s.strengths:
                    print(f"      strengths: {', '.join(s.strengths[:3])}")
                if s.weaknesses:
                    print(f"      weaknesses: {', '.join(s.weaknesses[:3])}")

            self._apply_portrait_group_selection(char, char_dir, result, complete_groups)
            if result.overall_analysis:
                print(f"  [analysis] {result.overall_analysis[:200]}")

        reg_path = os.path.join(self.working_dir, "character_portraits_registry.json")
        if os.path.exists(reg_path):
            with open(reg_path, "r", encoding="utf-8") as f:
                character_portraits_registry.update(json.load(f))
        print("[AutoJudger] 肖像阶段评分选优完成\n")
        return character_portraits_registry

    def _apply_portrait_group_selection(
        self, char, char_dir: str, result, complete_groups=None,
    ):
        """将评判结果中的最优组应用到文件系统（复制图片 + 写选择记录）。"""
        import re as _re
        from dramachain_agent.auto_judger.portrait_judger import PortraitGroupCandidate

        best_idx = result.best_candidate_index
        identifier = char.identifier_in_scene

        if complete_groups is None:
            all_group_ids: dict[int, dict[str, str]] = {}
            for view in ("front", "side", "back"):
                cand_dir = os.path.join(char_dir, f"{view}_candidates")
                if not os.path.isdir(cand_dir):
                    continue
                for fname in sorted(os.listdir(cand_dir)):
                    m = _re.match(r"candidate_(\d+)\.(png|jpe?g)$", fname, _re.IGNORECASE)
                    if m:
                        gid = int(m.group(1))
                        all_group_ids.setdefault(gid, {})[view] = os.path.join(cand_dir, fname)
            complete_groups = [
                PortraitGroupCandidate(
                    group_index=gid,
                    front_path=views.get("front", ""),
                    side_path=views.get("side", ""),
                    back_path=views.get("back", ""),
                )
                for gid, views in sorted(all_group_ids.items())
                if len(views) >= 2
            ]

        best_group = next((g for g in complete_groups if g.group_index == best_idx), None)
        if best_group:
            _skip_portrait_copy = False
            _peh_path = os.path.join(char_dir, "edit_history.json")
            if os.path.exists(_peh_path):
                try:
                    with open(_peh_path, "r", encoding="utf-8") as _pf:
                        _peh = json.load(_pf)
                    _pav = (_peh.get("applied_versions") or {}).get("portrait_group")
                    if _pav is not None:
                        for _pe in _peh.get("entries", []):
                            if (_pe.get("edit_target") == "portrait_group"
                                    and _pe.get("version") == _pav
                                    and _pe.get("type") != "original"):
                                _skip_portrait_copy = True
                                print(f"⚡ Skipping portrait group selection for {identifier}: "
                                      f"edit v{_pav} is active.")
                                break
                except Exception:
                    pass
            if not _skip_portrait_copy:
                for view, path in [("front", best_group.front_path), ("side", best_group.side_path), ("back", best_group.back_path)]:
                    if path and os.path.exists(path):
                        dst = os.path.join(char_dir, f"{view}.png")
                        # 断开 hardlink：继承肖像（carry_portraits）整目录 hardlink 自源集，
                        # 直接 copy2 原地写会改写源集肖像。先删目标（删一个 link 不动源集
                        # 那个 link），再 copy 出独立新文件。
                        if os.path.exists(dst):
                            try:
                                os.remove(dst)
                            except OSError:
                                pass
                        shutil.copy2(path, dst)

            sel_path = os.path.join(self.working_dir, "character_portrait_selection.json")
            sel_data = {}
            if os.path.exists(sel_path):
                with open(sel_path, "r", encoding="utf-8") as f:
                    sel_data = json.load(f)
            cname_key = f"{char.idx}_{identifier}"
            sel_data[cname_key] = {"front": best_idx, "side": best_idx, "back": best_idx}
            with open(sel_path, "w", encoding="utf-8") as f:
                json.dump(sel_data, f, ensure_ascii=False, indent=2)

            best_score = max(s.score for s in result.scores) if result.scores else 0
            print(f"  => {identifier}: 选中组 #{best_idx} (score={best_score})")

    async def _judge_frames_inline(
        self,
        shot_descriptions: List,
        style: str,
        script: str,
    ):
        """固定选优：帧图生成完毕后，对每个 shot 的首尾帧候选评分选优。

        对含首帧+尾帧的 shot，以 (first_frame_k, last_frame_k) 为单位成对评判，
        避免独立选优导致的语义割裂。仅含首帧的 shot 仍使用单帧评判。
        已有评判结果的 shot 会跳过（支持断点续跑）。
        API 调用失败时抛出 JudgerAPIError 中断任务。
        """
        import re as _re
        from dramachain_agent.auto_judger.base_judger import BaseJudger
        from dramachain_agent.auto_judger.models import CandidateInfo, JudgeContext
        from dramachain_agent.auto_judger.frame_judger import PairedCandidateInfo

        print("\n" + "="*60)
        print("[AutoJudger] 帧图阶段评分选优")
        print("="*60)
        script_ref_imgs = getattr(self, '_script_ref_images', None) or None

        for sd in shot_descriptions:
            shot_idx = sd.idx
            shot_dir = os.path.join(self.working_dir, "shots", str(shot_idx))
            needs_last = self._shot_requires_last_frame(sd)

            if needs_last:
                await self._judge_frames_inline_paired(
                    sd, shot_dir, style, script, script_ref_imgs, _re, BaseJudger,
                )
            else:
                await self._judge_frames_inline_single(
                    sd, shot_dir, "first_frame", style, script, script_ref_imgs, _re, BaseJudger,
                )

        print("[AutoJudger] 帧图阶段评分选优完成\n")

    async def _judge_frames_inline_single(
        self, sd, shot_dir: str, frame_type: str,
        style: str, script: str, script_ref_imgs,
        _re, BaseJudger,
    ):
        """单帧类型评判（仅首帧的 shot）。"""
        from dramachain_agent.auto_judger.models import CandidateInfo, JudgeContext

        shot_idx = sd.idx
        save_path = os.path.join(shot_dir, f"{frame_type}_judge_result.json")
        existing_result = BaseJudger.load_result(save_path)
        if existing_result and existing_result.scores:
            print(f"  shot_{shot_idx}/{frame_type}: 已有评判结果 (best=#{existing_result.best_candidate_index})，跳过")
            if not self._is_frame_edit_active(shot_dir, frame_type):
                best_src = os.path.join(shot_dir, f"{frame_type}_candidates",
                                        f"candidate_{existing_result.best_candidate_index}.png")
                best_dst = os.path.join(shot_dir, f"{frame_type}.png")
                if os.path.exists(best_src):
                    shutil.copy2(best_src, best_dst)
            return

        cand_dir = os.path.join(shot_dir, f"{frame_type}_candidates")
        if not os.path.isdir(cand_dir):
            return
        candidates = []
        for fname in sorted(os.listdir(cand_dir)):
            m = _re.match(r"candidate_(\d+)\.(png|jpe?g)$", fname, _re.IGNORECASE)
            if m:
                candidates.append(CandidateInfo(index=int(m.group(1)),
                                                path=os.path.join(cand_dir, fname)))
        if len(candidates) <= 1:
            return

        print(f"\n  [Judger] 评分 shot_{shot_idx}/{frame_type} ({len(candidates)} 个候选)...")
        ref_materials: list[tuple[str, str]] = []
        sel_path = os.path.join(shot_dir, f"{frame_type}_selector_output.json")
        if os.path.isfile(sel_path):
            try:
                with open(sel_path, "r", encoding="utf-8") as _f:
                    sel_data = json.load(_f)
                for pair in sel_data.get("reference_image_path_and_text_pairs", []):
                    if isinstance(pair, (list, tuple)) and len(pair) >= 2 and os.path.exists(pair[0]):
                        ref_materials.append((pair[0], pair[1]))
            except Exception:
                pass
        desc = sd.ff_desc if frame_type == "first_frame" else (sd.lf_desc or sd.ff_desc)
        context = JudgeContext(
            stage="frame", target_description=desc,
            reference_materials=ref_materials,
            style=style, script=script,
            shot_description=sd.model_dump(),
            frame_type=frame_type, shot_idx=shot_idx,
            script_reference_images=script_ref_imgs,
        )
        result = await self._frame_judger.judge(candidates, context)
        self._frame_judger.save_result(result, save_path)

        self._print_judge_scores(result)

        if not self._is_frame_edit_active(shot_dir, frame_type):
            best_src = os.path.join(cand_dir, f"candidate_{result.best_candidate_index}.png")
            best_dst = os.path.join(shot_dir, f"{frame_type}.png")
            if os.path.exists(best_src):
                shutil.copy2(best_src, best_dst)
        best_score = max(s.score for s in result.scores) if result.scores else 0
        print(f"  => shot_{shot_idx}/{frame_type} candidate_{result.best_candidate_index} (score={best_score})")
        if result.overall_analysis:
            print(f"  [analysis] {result.overall_analysis[:150]}")

    async def _judge_frames_inline_paired(
        self, sd, shot_dir: str,
        style: str, script: str, script_ref_imgs,
        _re, BaseJudger,
    ):
        """成对评判首尾帧候选（含首帧+尾帧的 shot）。

        以 (first_frame_k, last_frame_k) 为单位整体评分，选出最优候选对后
        将两张帧都复制为主文件。结果保存为 frame_pair_judge_result.json。
        """
        from dramachain_agent.auto_judger.models import JudgeContext
        from dramachain_agent.auto_judger.frame_judger import PairedCandidateInfo

        shot_idx = sd.idx
        pair_save_path = os.path.join(shot_dir, "frame_pair_judge_result.json")

        existing_pair_result = BaseJudger.load_result(pair_save_path)
        if existing_pair_result and existing_pair_result.scores:
            best = existing_pair_result.best_candidate_index
            print(f"  shot_{shot_idx}/frame_pair: 已有配对评判结果 (best=pair #{best})，跳过")
            for ft in ("first_frame", "last_frame"):
                if not self._is_frame_edit_active(shot_dir, ft):
                    best_src = os.path.join(shot_dir, f"{ft}_candidates", f"candidate_{best}.png")
                    best_dst = os.path.join(shot_dir, f"{ft}.png")
                    if os.path.exists(best_src):
                        shutil.copy2(best_src, best_dst)
            return

        ff_cand_dir = os.path.join(shot_dir, "first_frame_candidates")
        lf_cand_dir = os.path.join(shot_dir, "last_frame_candidates")
        if not os.path.isdir(ff_cand_dir) or not os.path.isdir(lf_cand_dir):
            missing = []
            if not os.path.isdir(ff_cand_dir):
                missing.append("first_frame_candidates")
            if not os.path.isdir(lf_cand_dir):
                missing.append("last_frame_candidates")
            print(f"  ⚠️ shot_{shot_idx}/frame_pair: 候选目录缺失 {missing}，跳过配对评判")
            return

        ff_by_idx: dict[int, str] = {}
        for fname in sorted(os.listdir(ff_cand_dir)):
            m = _re.match(r"candidate_(\d+)\.(png|jpe?g)$", fname, _re.IGNORECASE)
            if m:
                ff_by_idx[int(m.group(1))] = os.path.join(ff_cand_dir, fname)

        lf_by_idx: dict[int, str] = {}
        for fname in sorted(os.listdir(lf_cand_dir)):
            m = _re.match(r"candidate_(\d+)\.(png|jpe?g)$", fname, _re.IGNORECASE)
            if m:
                lf_by_idx[int(m.group(1))] = os.path.join(lf_cand_dir, fname)

        paired_indices = sorted(set(ff_by_idx) & set(lf_by_idx))
        if not paired_indices:
            print(f"  ⚠️ shot_{shot_idx}/frame_pair: 首尾帧候选无交集 "
                  f"(ff={sorted(ff_by_idx)}, lf={sorted(lf_by_idx)})，跳过配对评判")
            return
        if len(paired_indices) == 1:
            idx = paired_indices[0]
            print(f"  shot_{shot_idx}/frame_pair: 仅 1 组候选对 (idx={idx})，直接选用")
            for ft, src in [("first_frame", ff_by_idx[idx]), ("last_frame", lf_by_idx[idx])]:
                if not self._is_frame_edit_active(shot_dir, ft):
                    shutil.copy2(src, os.path.join(shot_dir, f"{ft}.png"))
            return

        pairs = [
            PairedCandidateInfo(
                index=idx,
                first_frame_path=ff_by_idx[idx],
                last_frame_path=lf_by_idx[idx],
            )
            for idx in paired_indices
        ]

        print(f"\n  [Judger] 成对评分 shot_{shot_idx} ({len(pairs)} 组首尾帧候选对)...")

        ref_materials: list[tuple[str, str]] = []
        for ft in ("first_frame", "last_frame"):
            sel_path = os.path.join(shot_dir, f"{ft}_selector_output.json")
            if os.path.isfile(sel_path):
                try:
                    with open(sel_path, "r", encoding="utf-8") as _f:
                        sel_data = json.load(_f)
                    for pair in sel_data.get("reference_image_path_and_text_pairs", []):
                        if isinstance(pair, (list, tuple)) and len(pair) >= 2 and os.path.exists(pair[0]):
                            if (pair[0], pair[1]) not in ref_materials:
                                ref_materials.append((pair[0], pair[1]))
                except Exception:
                    pass
        paired_desc = f"首帧: {sd.ff_desc}"
        if sd.lf_desc:
            paired_desc += f"\n尾帧: {sd.lf_desc}"
        context = JudgeContext(
            stage="frame", target_description=paired_desc,
            reference_materials=ref_materials,
            style=style, script=script,
            shot_description=sd.model_dump(),
            frame_type="frame_pair", shot_idx=shot_idx,
            script_reference_images=script_ref_imgs,
        )
        result = await self._frame_judger.judge_paired_candidates(pairs, context)
        self._frame_judger.save_result(result, pair_save_path)

        self._print_judge_scores(result, label="pair")

        best = result.best_candidate_index
        for ft in ("first_frame", "last_frame"):
            cand_dir = os.path.join(shot_dir, f"{ft}_candidates")
            if not self._is_frame_edit_active(shot_dir, ft):
                best_src = os.path.join(cand_dir, f"candidate_{best}.png")
                best_dst = os.path.join(shot_dir, f"{ft}.png")
                if os.path.exists(best_src):
                    shutil.copy2(best_src, best_dst)

        best_score = max(s.score for s in result.scores) if result.scores else 0
        print(f"  => shot_{shot_idx}/frame_pair pair_{best} (score={best_score})")
        if result.overall_analysis:
            print(f"  [analysis] {result.overall_analysis[:150]}")

    @staticmethod
    def _print_judge_scores(result, label: str = ""):
        """打印评判结果的分数明细。"""
        prefix = f"{label}_" if label else ""
        for s in result.scores:
            marker = " <-- BEST" if s.candidate_index == result.best_candidate_index else ""
            print(f"    {prefix}candidate_{s.candidate_index}: {s.score}/10{marker}")
            if s.reasoning:
                print(f"      reasoning: {s.reasoning[:120]}")
            if s.strengths:
                print(f"      strengths: {', '.join(s.strengths[:3])}")
            if s.weaknesses:
                print(f"      weaknesses: {', '.join(s.weaknesses[:3])}")

    async def _judge_videos_inline(
        self,
        shot_descriptions: List,
        style: str,
        script: str,
    ):
        """固定选优：视频生成完毕后，对每个 shot 的视频候选评分选优。
        已有评判结果的 shot 会跳过（支持断点续跑）。
        API 调用失败时抛出 JudgerAPIError 中断任务。
        """
        import re as _re
        from dramachain_agent.auto_judger.base_judger import BaseJudger
        from dramachain_agent.auto_judger.models import CandidateInfo, JudgeContext

        print("\n" + "="*60)
        print("[AutoJudger] 视频阶段评分选优")
        print("="*60)
        for sd in shot_descriptions:
            shot_idx = sd.idx
            shot_dir = os.path.join(self.working_dir, "shots", str(shot_idx))

            save_path = os.path.join(shot_dir, "video_judge_result.json")
            existing_result = BaseJudger.load_result(save_path)
            if existing_result and existing_result.scores:
                print(f"  shot_{shot_idx}/video: 已有评判结果 (best=#{existing_result.best_candidate_index})，跳过")
                if not self._is_video_edit_active(shot_dir):
                    cand_dir = os.path.join(shot_dir, "video_candidates")
                    best_src = os.path.join(cand_dir, f"video_{existing_result.best_candidate_index}.mp4")
                    best_dst = os.path.join(shot_dir, "video.mp4")
                    if os.path.exists(best_src):
                        shutil.copy2(best_src, best_dst)
                continue

            cand_dir = os.path.join(shot_dir, "video_candidates")
            if not os.path.isdir(cand_dir):
                continue
            candidates = []
            for fname in sorted(os.listdir(cand_dir)):
                m = _re.match(r"video_(\d+)\.mp4$", fname)
                if m:
                    candidates.append(CandidateInfo(index=int(m.group(1)), path=os.path.join(cand_dir, fname)))
            if len(candidates) <= 1:
                continue

            print(f"\n  [Judger] 评分 shot_{shot_idx}/video ({len(candidates)} 个候选)...")
            ref_materials = []
            ff_path = os.path.join(shot_dir, "first_frame.png")
            if os.path.exists(ff_path):
                ref_materials.append((ff_path, f"First frame for shot {shot_idx}"))
            lf_path = os.path.join(shot_dir, "last_frame.png")
            if os.path.exists(lf_path):
                ref_materials.append((lf_path, f"Last frame for shot {shot_idx}"))

            context = JudgeContext(
                stage="video", target_description=sd.motion_desc,
                reference_materials=ref_materials,
                style=style, script=script,
                shot_description=sd.model_dump(), shot_idx=shot_idx,
                script_reference_images=getattr(self, '_script_ref_images', None) or None,
            )
            result = await self._video_judger.judge(candidates, context)
            self._video_judger.save_result(result, save_path)

            for s in result.scores:
                marker = " <-- BEST" if s.candidate_index == result.best_candidate_index else ""
                print(f"    video_{s.candidate_index}: {s.score}/10{marker}")
                if s.reasoning:
                    print(f"      reasoning: {s.reasoning[:120]}")
                if s.strengths:
                    print(f"      strengths: {', '.join(s.strengths[:3])}")
                if s.weaknesses:
                    print(f"      weaknesses: {', '.join(s.weaknesses[:3])}")

            if not self._is_video_edit_active(shot_dir):
                best_src = os.path.join(cand_dir, f"video_{result.best_candidate_index}.mp4")
                best_dst = os.path.join(shot_dir, "video.mp4")
                if os.path.exists(best_src):
                    shutil.copy2(best_src, best_dst)
            best_score = max(s.score for s in result.scores) if result.scores else 0
            print(f"  => shot_{shot_idx}/video video_{result.best_candidate_index} (score={best_score})")
            if result.overall_analysis:
                print(f"  [analysis] {result.overall_analysis[:150]}")
        print("[AutoJudger] 视频阶段评分选优完成\n")

    async def run_until_stage(
        self,
        script: str,
        user_requirement: str,
        style: str,
        stop_after_stage: Literal["llm_text", "characters", "frames", "videos"],
        characters: List[CharacterInScene] = None,
        character_portraits_registry: Optional[Dict[str, Dict[str, Dict[str, str]]]] = None,
    ) -> PipelineStageResult:
        if stop_after_stage not in {"llm_text", "characters", "frames", "videos"}:
            raise ValueError(f"Unsupported stop_after_stage: {stop_after_stage}")
        return await self._run_pipeline(
            script=script,
            user_requirement=user_requirement,
            style=style,
            stop_after_stage=stop_after_stage,
            characters=characters,
            character_portraits_registry=character_portraits_registry,
        )

    async def __call__(
        self,
        script: str,
        user_requirement: str,
        style: str,
        characters: List[CharacterInScene] = None,
        character_portraits_registry: Optional[Dict[str, Dict[str, Dict[str, str]]]] = None,
    ):
        result = await self._run_pipeline(
            script=script,
            user_requirement=user_requirement,
            style=style,
            stop_after_stage=None,
            characters=characters,
            character_portraits_registry=character_portraits_registry,
        )
        return result.result_path


    async def generate_frames_for_single_camera(
        self,
        camera: Camera,
        shot_descriptions: List[ShotDescription],
        characters: List[CharacterInScene],
        character_portraits_registry: Dict[str, Dict[str, Dict[str, str]]],
        allow_transition_assets: bool = True,
        force_last_frame: bool = False,
    ):
        # 1. generate the first_frame of the first shot of the camera
        first_shot_idx = camera.active_shot_idxs[0]
        first_shot_dir = os.path.join(self.working_dir, "shots", f"{first_shot_idx}")
        os.makedirs(first_shot_dir, exist_ok=True)
        first_shot_ff_path = os.path.join(first_shot_dir, "first_frame.png")

        ff_candidate_dir = os.path.join(first_shot_dir, "first_frame_candidates")
        os.makedirs(ff_candidate_dir, exist_ok=True)

        try:
            desired_candidate_count = max(1, int(getattr(self, "image_candidate_count", 1)))
        except (TypeError, ValueError):
            desired_candidate_count = 1

        # 兼容旧数据：如果已有 first_frame.png 但候选目录为空，则把它作为 candidate_0
        candidate_0_path = os.path.join(ff_candidate_dir, "candidate_0.png")
        if os.path.exists(first_shot_ff_path) and not os.path.exists(candidate_0_path):
            try:
                shutil.copy(first_shot_ff_path, candidate_0_path)
            except Exception:
                pass

        # ── 宫格合成图模式：若第一个 shot 启用 internal_cuts，先走合成图路径 ──
        first_shot_uses_composite = self._has_internal_cuts(
            shot_descriptions[first_shot_idx]
        )
        if first_shot_uses_composite and not self._skip_composite_if_resumed(first_shot_idx):
            _strategy = getattr(self, "_multi_panel_strategy", "grid2v")
            log_info(
                f"Shot {first_shot_idx} 检测到 internal_cuts，走多宫格路径 (strategy={_strategy})"
            )
            try:
                if _strategy == "keyframe2v":
                    await self.generate_panel_frames_for_shot(
                        shot_description=shot_descriptions[first_shot_idx],
                        characters=characters,
                        character_portraits_registry=character_portraits_registry,
                        first_shot_ff_path_and_text_pair=None,
                    )
                else:
                    await self.generate_composite_grid_for_shot(
                        shot_description=shot_descriptions[first_shot_idx],
                        characters=characters,
                        character_portraits_registry=character_portraits_registry,
                        first_shot_ff_path_and_text_pair=None,
                    )
            except Exception as e:
                log_warn(
                    f"Shot {first_shot_idx} 合成图主流程异常: {type(e).__name__}: {e}"
                )

        missing_candidate_indices = [
            i
            for i in range(desired_candidate_count)
            if not os.path.exists(os.path.join(ff_candidate_dir, f"candidate_{i}.png"))
        ]
        # 合成图模式下不重复生成 first_frame 候选（合成图本身已映射为 first_frame.png）
        if first_shot_uses_composite:
            missing_candidate_indices = []

        if missing_candidate_indices:
            print(
                f"🖼️ Starting first_frame candidate generation for shot {first_shot_idx} "
                f"(missing {len(missing_candidate_indices)}/{desired_candidate_count})..."
            )

        available_image_path_and_text_pairs = self._build_character_reference_pairs(
            visible_characters=[characters[idx] for idx in shot_descriptions[first_shot_idx].ff_vis_char_idxs],
            character_portraits_registry=character_portraits_registry,
        )

        from dramachain_agent.utils.image import extract_script_ref_image_indices, get_script_ref_image_urls
        _first_sd = shot_descriptions[first_shot_idx]
        _ref_indices = extract_script_ref_image_indices(_first_sd.ff_desc)
        if not _ref_indices:
            _ref_indices = extract_script_ref_image_indices(_first_sd.visual_desc)
        if _ref_indices and getattr(self, '_script_ref_images', None):
            for url, desc in get_script_ref_image_urls(_ref_indices, self._script_ref_images):
                available_image_path_and_text_pairs.append((url, desc))

        new_camera_image_path: Optional[str] = None

        # 首尾帧模式：换机位时**不调视频生成模型**做转场抽帧，直接以父镜帧（优先尾帧、
        # 否则首帧）作为图像参考注入候选生成，让图像模型按描述重绘新机位首帧。仍等待
        # 父镜首帧就绪（维持摄像机树拓扑顺序，纯图像依赖、无视频模型介入）。
        if (
            getattr(self, "_ff_lf_mode_enabled", False)
            and camera.parent_shot_idx is not None
            and missing_candidate_indices
        ):
            _ff_lf_parent_idx = camera.parent_shot_idx
            await self.frame_events[_ff_lf_parent_idx]["first_frame"].wait()
            _ff_lf_parent_dir = os.path.join(self.working_dir, "shots", f"{_ff_lf_parent_idx}")
            _ff_lf_parent_lf = os.path.join(_ff_lf_parent_dir, "last_frame.png")
            _ff_lf_parent_ff = os.path.join(_ff_lf_parent_dir, "first_frame.png")
            _ff_lf_parent_ref = _ff_lf_parent_lf if os.path.exists(_ff_lf_parent_lf) else _ff_lf_parent_ff
            if os.path.exists(_ff_lf_parent_ref):
                available_image_path_and_text_pairs.append(
                    (_ff_lf_parent_ref, self._FF_LF_PARENT_REF_DESC)
                )
                print(
                    f"🧩 首尾帧模式：shot {first_shot_idx} 以父镜 shot {_ff_lf_parent_idx} 的"
                    f"{'尾' if _ff_lf_parent_ref == _ff_lf_parent_lf else '首'}帧作图像参考（跳过视频转场）"
                )

        # generate the first_frame based on the shot_description.ff_desc
        # 标准模式：用父镜首帧 → 视频转场 → 抽新机位帧（new_camera_image）作主参考。
        # 首尾帧模式跳过本块（视频模型不介入帧生成）。
        if (
            allow_transition_assets
            and not getattr(self, "_ff_lf_mode_enabled", False)
            and camera.parent_shot_idx is not None
            and missing_candidate_indices
        ):
            parent_shot_idx = camera.parent_shot_idx
            await self.frame_events[parent_shot_idx]["first_frame"].wait()
            parent_shot_ff_path = os.path.join(self.working_dir, "shots", f"{parent_shot_idx}", "first_frame.png")
            transition_video_path = os.path.join(first_shot_dir, f"transition_video_from_shot_{parent_shot_idx}.mp4")

            need_transition_assets = (camera.missing_info is not None) or (0 in missing_candidate_indices)
            if need_transition_assets:
                transition_ok = False
                if os.path.exists(transition_video_path):
                    print(f"🚀 Skipped generating transition assist video for shot {first_shot_idx} from shot {parent_shot_idx}, already exists.")
                    transition_ok = True
                else:
                    try:
                        print(f"🧩 Starting transition assist video (for new camera image) for shot {first_shot_idx} from shot {parent_shot_idx}...")
                        transition_video_output = await self.camera_image_generator.generate_transition_video(
                            first_shot_visual_desc=shot_descriptions[parent_shot_idx].visual_desc,
                            second_shot_visual_desc=shot_descriptions[first_shot_idx].visual_desc,
                            first_shot_ff_path=parent_shot_ff_path,
                        )
                        transition_video_output.save(transition_video_path)
                        print(f"☑️ Generated transition assist video for shot {first_shot_idx} from shot {parent_shot_idx}, saved to {transition_video_path}.")
                        transition_ok = True
                    except Exception as e:
                        logging.warning(f"⚠️ Transition video for shot {first_shot_idx} failed ({type(e).__name__}), falling back to direct frame generation: {e}")

                if transition_ok and os.path.exists(transition_video_path):
                    new_camera_image_path = os.path.join(first_shot_dir, f"new_camera_{camera.idx}.png")
                    if os.path.exists(new_camera_image_path):
                        print(f"🚀 Skipped generating new camera image for shot {first_shot_idx}, already exists.")
                    else:
                        print(f"🖼️ Starting new camera image generation for shot {first_shot_idx}...")
                        new_camera_image = self.camera_image_generator.get_new_camera_image(transition_video_path)
                        new_camera_image.save(new_camera_image_path)
                        print(f"☑️ Generated new camera image for shot {first_shot_idx} (not completed), saved to {new_camera_image_path}.")

        # 为抽卡生成 prompt：优先使用 new_camera_image（如有），否则使用候选 0 作为主参考。
        # 首尾帧模式跳过本块（父镜参考已在上方以"前一片段帧"形式注入，不走 new_camera）。
        if (
            not getattr(self, "_ff_lf_mode_enabled", False)
            and camera.parent_shot_idx is not None
            and (camera.missing_info is not None or desired_candidate_count > 1)
        ):
            primary_ref_path = None
            if new_camera_image_path and os.path.exists(new_camera_image_path):
                primary_ref_path = new_camera_image_path
            elif os.path.exists(candidate_0_path):
                primary_ref_path = candidate_0_path

            if primary_ref_path:
                if camera.missing_info is not None:
                    ref_desc = (
                        "The composition and background are correct but some elements may be wrong. "
                        "The wrong elements should be replaced.\n"
                        f"Wrong elements: {camera.missing_info}.\n"
                        "You must select this image as the main reference and replace the characters in the image with the provided character portraits. "
                        "Don't change the background."
                    )
                else:
                    ref_desc = (
                        "The composition and background are correct. "
                        "You must select this image as the main reference and replace the characters in the image with the provided character portraits. "
                        "Don't change the background."
                    )
                available_image_path_and_text_pairs.append((primary_ref_path, ref_desc))

        if missing_candidate_indices:
            # 父镜头完全覆盖且无需修复：默认 candidate_0 使用 new_camera_image（如有），只为额外候选抽卡生成更多。
            # 首尾帧模式不走 new_camera 直拷捷径（父镜是另一机位角度，必须经图像模型按描述重绘），
            # 故 not ff_lf 时才进入；ff_lf 一律落到下方通用 else 分支（用注入的父镜帧参考重新生成）。
            if (
                not getattr(self, "_ff_lf_mode_enabled", False)
                and camera.parent_shot_idx is not None
                and camera.missing_info is None
            ):
                if 0 in missing_candidate_indices:
                    # candidate_0 默认使用 new_camera_image（来自转场视频抽帧）
                    if new_camera_image_path and os.path.exists(new_camera_image_path):
                        try:
                            shutil.copy(new_camera_image_path, candidate_0_path)
                        except Exception:
                            pass
                        missing_candidate_indices = [i for i in missing_candidate_indices if i != 0]

                if missing_candidate_indices:
                    ff_selector_output_path = os.path.join(first_shot_dir, "first_frame_selector_output.json")
                    if os.path.exists(ff_selector_output_path):
                        with open(ff_selector_output_path, 'r', encoding='utf-8') as f:
                            ff_selector_output = json.load(f)
                        print(f"🚀 Loaded existing reference image selection and prompt for first_frame of shot {first_shot_idx} from {ff_selector_output_path}.")
                    else:
                        print(f"🔍 Selecting reference images and generating prompt for first_frame of shot {first_shot_idx}...")
                        ff_selector_output = await self.reference_image_selector.select_reference_images_and_generate_prompt(
                            available_image_path_and_text_pairs=available_image_path_and_text_pairs,
                            frame_description=shot_descriptions[first_shot_idx].ff_desc,
                            style=getattr(self, '_style', ''),
                        )
                        with open(ff_selector_output_path, 'w', encoding='utf-8') as f:
                            json.dump(ff_selector_output, f, ensure_ascii=False, indent=4)
                        print(f"☑️ Selected reference images and generated prompt for first_frame of shot {first_shot_idx}, saved to {ff_selector_output_path}.")

                    reference_image_paths, prompt = self._build_prompt_from_selector_output(ff_selector_output)

                    base_params = dict(self.image_inference_params or {})
                    base_seed = base_params.get("seed") if isinstance(base_params.get("seed"), int) else None

                    async def _gen_ff_candidate_with_parent(cid):
                        cpath = os.path.join(ff_candidate_dir, f"candidate_{cid}.png")
                        p = dict(base_params)
                        if base_seed is not None:
                            p["seed"] = base_seed + cid
                        print(f"🎴 Generating first_frame candidate {cid} for shot {first_shot_idx}...")
                        img: ImageOutput = await self.image_generator.generate_single_image(
                            prompt=prompt,
                            reference_image_paths=reference_image_paths,
                            **p,
                        )
                        img.save(cpath)
                        print(f"☑️ Generated first_frame candidate {cid} for shot {first_shot_idx}, saved to {cpath}.")

                    await asyncio.gather(
                        *[_gen_ff_candidate_with_parent(cid) for cid in missing_candidate_indices],
                        return_exceptions=True,
                    )
            else:
                ff_selector_output_path = os.path.join(first_shot_dir, "first_frame_selector_output.json")
                if os.path.exists(ff_selector_output_path):
                    with open(ff_selector_output_path, 'r', encoding='utf-8') as f:
                        ff_selector_output = json.load(f)
                    print(f"🚀 Loaded existing reference image selection and prompt for first_frame of shot {first_shot_idx} from {ff_selector_output_path}.")
                else:
                    print(f"🔍 Selecting reference images and generating prompt for first_frame of shot {first_shot_idx}...")
                    if available_image_path_and_text_pairs:
                        ff_selector_output = await self.reference_image_selector.select_reference_images_and_generate_prompt(
                            available_image_path_and_text_pairs=available_image_path_and_text_pairs,
                            frame_description=shot_descriptions[first_shot_idx].ff_desc,
                            style=getattr(self, '_style', ''),
                        )
                    else:
                        ff_selector_output = {
                            "reference_image_path_and_text_pairs": [],
                            "text_prompt": shot_descriptions[first_shot_idx].ff_desc,
                        }
                    with open(ff_selector_output_path, 'w', encoding='utf-8') as f:
                        json.dump(ff_selector_output, f, ensure_ascii=False, indent=4)
                    print(f"☑️ Selected reference images and generated prompt for first_frame of shot {first_shot_idx}, saved to {ff_selector_output_path}.")

                reference_image_paths, prompt = self._build_prompt_from_selector_output(ff_selector_output)

                base_params = dict(self.image_inference_params or {})
                base_seed = base_params.get("seed") if isinstance(base_params.get("seed"), int) else None

                async def _gen_ff_candidate_no_parent(cid):
                    cpath = os.path.join(ff_candidate_dir, f"candidate_{cid}.png")
                    p = dict(base_params)
                    if base_seed is not None:
                        p["seed"] = base_seed + cid
                    print(f"🎴 Generating first_frame candidate {cid} for shot {first_shot_idx}...")
                    img: ImageOutput = await self.image_generator.generate_single_image(
                        prompt=prompt,
                        reference_image_paths=reference_image_paths,
                        **p,
                    )
                    img.save(cpath)
                    print(f"☑️ Generated first_frame candidate {cid} for shot {first_shot_idx}, saved to {cpath}.")

                await asyncio.gather(
                    *[_gen_ff_candidate_no_parent(cid) for cid in missing_candidate_indices],
                    return_exceptions=True,
                )

        # 应用显式帧选择（如果有），默认使用候选 0，将候选图复制到 first_frame.png 供后续视频生成使用
        frame_selection_map = self._load_frame_selection_map()
        self._apply_selected_frame_candidate(
            shot_idx=first_shot_idx,
            frame_type="first_frame",
            selection_map=frame_selection_map,
        )

        if os.path.exists(first_shot_ff_path):
            print(f"☑️ Prepared first_frame for shot {first_shot_idx}, saved to {first_shot_ff_path}.")
            if not self.frame_events[first_shot_idx]["first_frame"].is_set():
                self.frame_events[first_shot_idx]["first_frame"].set()
        else:
            print(f"⚠️ first_frame for shot {first_shot_idx} does not exist, skipping event set.")


        # 2. generate the following frames of the camera
        all_frame_tasks = []

        first_shot_description = shot_descriptions[first_shot_idx]
        if self._requires_last_frame_for_stage(first_shot_description, force_last_frame=force_last_frame):
            all_frame_tasks.append(
                self.generate_grouped_last_frame_for_single_shot(
                    shot_description=first_shot_description,
                    visible_characters=[characters[idx] for idx in first_shot_description.lf_vis_char_idxs],
                    character_portraits_registry=character_portraits_registry,
                )
            )

        for shot_idx in camera.active_shot_idxs[1:]:
            shot_description = shot_descriptions[shot_idx]
            # ── 多宫格模式优先：跳过 ff/lf 双帧或 ff 单帧分支 ──
            if self._has_internal_cuts(shot_description):
                _strategy = getattr(self, "_multi_panel_strategy", "grid2v")
                # 续跑保留：该 shot 宫格/关键帧已就绪则跳过，避免重复调图像大模型
                if self._skip_composite_if_resumed(shot_idx):
                    continue
                if _strategy == "keyframe2v":
                    all_frame_tasks.append(
                        self.generate_panel_frames_for_shot(
                            shot_description=shot_description,
                            characters=characters,
                            character_portraits_registry=character_portraits_registry,
                            first_shot_ff_path_and_text_pair=(
                                first_shot_ff_path,
                                shot_descriptions[first_shot_idx].ff_desc,
                            ),
                        )
                    )
                else:
                    all_frame_tasks.append(
                        self.generate_composite_grid_for_shot(
                            shot_description=shot_description,
                            characters=characters,
                            character_portraits_registry=character_portraits_registry,
                            first_shot_ff_path_and_text_pair=(
                                first_shot_ff_path,
                                shot_descriptions[first_shot_idx].ff_desc,
                            ),
                        )
                    )
                continue
            if self._requires_last_frame_for_stage(shot_description, force_last_frame=force_last_frame):
                all_frame_tasks.append(
                    self.generate_grouped_frames_for_single_shot(
                        shot_description=shot_description,
                        first_shot_ff_path_and_text_pair=(first_shot_ff_path, shot_descriptions[first_shot_idx].ff_desc),
                        characters=characters,
                        character_portraits_registry=character_portraits_registry,
                    )
                )
                continue
            all_frame_tasks.append(self.generate_frame_for_single_shot(
                shot_idx=shot_idx,
                frame_type="first_frame",
                first_shot_ff_path_and_text_pair=(first_shot_ff_path, shot_descriptions[first_shot_idx].ff_desc),
                frame_desc=shot_description.ff_desc,
                visual_desc=shot_description.visual_desc,
                visible_characters=[characters[idx] for idx in shot_description.ff_vis_char_idxs],
                character_portraits_registry=character_portraits_registry,
            ))

        if all_frame_tasks:
            await asyncio.gather(*all_frame_tasks, return_exceptions=True)



    async def generate_video_for_single_shot(
        self,
        shot_description: ShotDescription,
    ):
        # 续跑保留：已有可用视频的 shot 直接跳过整段视频阶段（覆盖所有范式），
        # 避免为已成功 shot 重做 prompt 改写 / 参考装配 / 视频生成等大模型调用。
        if self._skip_video_if_resumed(shot_description.idx):
            return

        # ============================================================================
        # MULTI-REFERENCE DISPATCH (multiref2v / smartref2v) — 优先级最高，与宫格 / 标准均互斥
        # ============================================================================
        # 多参考生视频模式：跳过帧收集，直接拼出 reference_image_paths：
        #   = [可见角色的 front portrait] + [shot.key_element_ids 引用的 scene/prop 图]
        # video_mode 固定为 refimg2v；prompt 由 _build_multiref_video_prompt 拼装。
        # smartref2v 复用同一 bundle 函数，仅额外注入继承帧（见 _generate_video_for_single_shot_multiref）。
        if self._is_multiref_bundle_mode():
            await self._generate_video_for_single_shot_multiref(shot_description)
            return

        # ============================================================================
        # MULTI-PANEL DISPATCH (internal_cuts) — 优先级高于标准模式
        # ============================================================================
        # 若 shot 启用 internal_cuts，根据 multi_panel_strategy 决定走哪条路：
        #   strategy="grid2v"     (路线 A) → 先生成单张大宫格合成图 → 切成 N 张子图
        #                                    → N 张子图作为 refimg2v 的多张参考
        #                                    （喂入逻辑与路线 B 完全一致）
        #   strategy="keyframe2v" (路线 B) → N 张独立关键帧 → refimg2v 多张参考
        # 两条路线的差异**仅在前置图像生成阶段**（路线 A 一次性产出宫格再切片，
        # 路线 B 单张独立生成）；视频生成 prompt 与 reference_image_paths 完全一致，
        # 都按 `is_multi_keyframe=True` 处理。
        _strategy = getattr(self, "_multi_panel_strategy", "grid2v")
        composite_mode = (
            self._has_internal_cuts(shot_description) and _strategy == "grid2v"
        )
        keyframe2v_auto_mode = (
            self._has_internal_cuts(shot_description) and _strategy == "keyframe2v"
        )
        composite_panel_paths: List[str] = []
        composite_grid_cfg: Optional[Dict] = None
        if composite_mode:
            # 等待合成图就绪（first_frame event 被 generate_composite_grid_for_shot 设置）
            try:
                await self.frame_events[shot_description.idx]["first_frame"].wait()
            except Exception:
                pass

            # 优先使用内存中的 composite_grid_config
            composite_grid_cfg = (
                getattr(shot_description, "composite_grid_config", None)
                if hasattr(shot_description, "composite_grid_config")
                else None
            )
            # 否则尝试从 shot_description.json 重新加载（用于断点续跑等场景）
            if not composite_grid_cfg:
                _sd_path = os.path.join(
                    self.working_dir, "shots",
                    str(shot_description.idx), "shot_description.json",
                )
                try:
                    if os.path.exists(_sd_path):
                        with open(_sd_path, "r", encoding="utf-8") as f:
                            _sd_raw = json.load(f) or {}
                        composite_grid_cfg = _sd_raw.get("composite_grid_config")
                except Exception:
                    pass

            # 收集 cropped_panel_paths（grid2v：喂入切好的子图，与 keyframe2v 对齐）
            _raw_panels: List[str] = []
            if composite_grid_cfg:
                _raw_panels = list(composite_grid_cfg.get("cropped_panel_paths") or [])
            # 兼容历史 cfg 只持久化了 composite_image_path 时，从 grid_panels 目录扫盘
            if not _raw_panels:
                _panels_dir = os.path.join(
                    self.working_dir, "shots",
                    str(shot_description.idx), "grid_panels",
                )
                if os.path.isdir(_panels_dir):
                    _raw_panels = sorted(
                        [
                            os.path.join(_panels_dir, fn)
                            for fn in os.listdir(_panels_dir)
                            if fn.startswith("panel_") and fn.endswith(".png")
                        ],
                        key=lambda p: int(
                            os.path.splitext(os.path.basename(p))[0].split("_")[-1]
                        ),
                    )

            # 路径解析：相对路径补成 working_dir 绝对路径；机器迁移兜底
            for p in _raw_panels:
                if not isinstance(p, str) or not p:
                    continue
                _abs = p if os.path.isabs(p) else os.path.join(self.working_dir, p)
                if not os.path.exists(_abs):
                    # 兜底：尝试 working_dir/shots/<idx>/grid_panels/<basename>
                    _fb = os.path.join(
                        self.working_dir, "shots",
                        str(shot_description.idx), "grid_panels",
                        os.path.basename(p),
                    )
                    if os.path.exists(_fb):
                        _abs = _fb
                if os.path.exists(_abs):
                    composite_panel_paths.append(_abs)

            if not composite_panel_paths:
                log_warn(
                    f"Shot {shot_description.idx} 标记为 composite-grid 但切片子图缺失，"
                    f"回退到标准模式（请检查 shots/{shot_description.idx}/grid_panels/）"
                )
                composite_mode = False

        # ── keyframe2v 自动模式（路线 B，由 internal_cuts 触发）等待面板帧就绪 ──
        if keyframe2v_auto_mode:
            try:
                await self.frame_events[shot_description.idx]["first_frame"].wait()
            except Exception:
                pass
            # 加载内存或 disk 上的 grid_config
            _gc = getattr(shot_description, "grid_config", None)
            if not _gc:
                _sd_path = os.path.join(
                    self.working_dir, "shots",
                    str(shot_description.idx), "shot_description.json",
                )
                try:
                    if os.path.exists(_sd_path):
                        with open(_sd_path, "r", encoding="utf-8") as f:
                            _sd_raw = json.load(f) or {}
                        _gc = _sd_raw.get("grid_config")
                        if _gc:
                            shot_description.grid_config = _gc
                except Exception:
                    pass
            if not _gc:
                log_warn(
                    f"Shot {shot_description.idx} 标记为 keyframe2v 但 grid_config 缺失，回退标准模式"
                )
                keyframe2v_auto_mode = False

        # ============================================================================
        # GRID MODE DETECTION AND PREPARATION (路线 B keyframe2v — N 张独立关键帧)
        # ============================================================================
        # 路线 B 的 N 张独立关键帧也用 CompositeGridImageConfig 表达：
        #   composite_image_path = None
        #   cropped_panel_paths  = [N 张独立关键帧绝对路径]
        #   cuts                 = N 个 InternalCut（按时间序）
        # 与路线 A 共用同一份模型，仅靠 composite_image_path 是否非空区分。
        grid_mode = False
        keyframe2v_cfg: Optional[CompositeGridImageConfig] = None

        if not composite_mode and hasattr(shot_description, 'grid_config') and shot_description.grid_config:
            try:
                # 仅支持 keyframe2v 自动模式（_strategy="keyframe2v"，由 generate_panel_frames_for_shot 写入）。
                grid_config_dict = shot_description.grid_config if isinstance(shot_description.grid_config, dict) else shot_description.grid_config.dict()
                if keyframe2v_auto_mode and grid_config_dict.get("_strategy") == "keyframe2v":
                    panel_rel_paths = grid_config_dict.get("panel_paths") or []
                    panel_abs_paths = [
                        p if os.path.isabs(p) else os.path.join(self.working_dir, p)
                        for p in panel_rel_paths
                    ]
                    missing = [p for p in panel_abs_paths if not os.path.exists(p)]
                    if missing:
                        raise FileNotFoundError(
                            f"keyframe2v 面板帧缺失: {missing[:3]}"
                        )
                    # internal_cuts 已由 storyboard 写入 shot_description；用作 cuts 字段
                    _cuts_raw = getattr(shot_description, "internal_cuts", None) or []
                    _cuts: List[InternalCut] = []
                    for entry in _cuts_raw:
                        if isinstance(entry, dict):
                            _cuts.append(InternalCut.model_validate(entry))
                        else:
                            _cuts.append(entry)
                    _cuts.sort(key=lambda c: c.cut_idx)
                    keyframe2v_cfg = CompositeGridImageConfig(
                        cuts=_cuts,
                        # 路线 B (keyframe2v) 不需要 grid_rows / grid_cols：
                        # N 张独立关键帧按时间顺序送入 refimg2v，没有 grid 排布概念。
                        # composite_grid_generator 落盘的 grid_config_dict 里仍会带这两
                        # 个字段（为了 grid 文件命名 / 老路径兼容），这里直接忽略。
                        grid_rows=None,
                        grid_cols=None,
                        composite_image_path=None,  # 路线 B 没有单张大图
                        cropped_panel_paths=panel_abs_paths,
                    )
                    grid_mode = True
                    log_info(
                        f"Shot {shot_description.idx} 路线 B keyframe2v 自动模式: "
                        f"{len(panel_abs_paths)} 张独立关键帧 (无 grid 排布)"
                    )
                else:
                    log_warn(
                        f"Shot {shot_description.idx} 含 grid_config 但非路线 B 自动模式，"
                        f"降级到 ff2v/flf2v 标准模式"
                    )
                    grid_mode = False
            except Exception as e:
                log_warn(f"Shot {shot_description.idx} grid config validation failed: {e}, falling back to standard mode")
                grid_mode = False

        # ============================================================================
        # STANDARD MODE: FRAME COLLECTION AND VIDEO MODE SELECTION
        # ============================================================================
        required_frame_types = self._required_frame_types(shot_description)

        await self.frame_events[shot_description.idx]["first_frame"].wait()
        if "last_frame" in required_frame_types:
            await self.frame_events[shot_description.idx]["last_frame"].wait()

        frame_paths = [
            os.path.join(self.working_dir, "shots", f"{shot_description.idx}", f"{frame_type}.png")
            for frame_type in required_frame_types
        ]
        for p in frame_paths:
            if not os.path.exists(p):
                raise FileNotFoundError(f"Missing reference frame for shot {shot_description.idx}: {p}")

        # ============================================================================
        # VIDEO MODE DETERMINATION: COMPOSITE-GRID vs MULTI-KEYFRAME vs STANDARD
        # ============================================================================
        # 路线 A (grid2v) 与路线 B (keyframe2v) 都使用底层 video_mode="refimg2v"，
        # 喂入相同形状的输入：N 张按时间顺序排列的独立子图（路线 A 由合成图切片得到，
        # 路线 B 直接独立生成）。两者从视频生成模型角度完全一致，prompt 也都按
        # is_multi_keyframe=True 走"N 张独立关键帧"文案。
        if composite_mode and composite_panel_paths:
            # grid2v：N 张切片子图作为 refimg2v 多张参考（与 keyframe2v 行为一致）。
            # 低上限模型（cap < 9）已在 storyboard + 宫格生成阶段被强制为
            # 2×2（4 张），不会在此超过参考图上限，故这里不再做单张合成图回退。
            video_mode = "refimg2v"
            frame_paths = list(composite_panel_paths)
            grid_params = None
            log_info(
                f"Shot {shot_description.idx} using composite-grid (route A) → refimg2v "
                f"with {len(frame_paths)} cropped panels (按时间顺序)"
            )
        elif grid_mode and keyframe2v_cfg:
            # 路线 B：N 张独立关键帧也走 refimg2v；不再使用 grid_rows/cols 概念。
            video_mode = "refimg2v"
            frame_paths = list(keyframe2v_cfg.cropped_panel_paths)
            if len(frame_paths) < 1:
                raise ValueError(
                    f"Shot {shot_description.idx} keyframe2v: 关键帧数量必须 ≥ 1（当前 {len(frame_paths)}）"
                )
            # grid_params 留 None：_resolve_video_prompt / _build_composite_grid_video_prompt
            # 在 grid_rows/cols 为 None 时会跳过 "grid position" 文案，只保留按时间顺序
            # 的 Cut N 描述。
            grid_params = None
            log_info(
                f"Shot {shot_description.idx} using multi-keyframe (route B) → refimg2v "
                f"with {len(frame_paths)} keyframes (按时间顺序，无 grid 排布)"
            )
        else:
            # Standard mode: 1 or 2 frames
            # 1 张图片 -> ff2v (首帧生视频)
            # 2 张图片 -> flf2v (首尾帧生视频)
            #   例外：模型不支持 flf2v 但有 refimg2v 能力时（self._flf2v_refimg2v_fallback），
            #   把 [首帧, 尾帧] 作为 2 张参考图走 refimg2v 近似首尾帧（保留尾帧信息）。
            if len(frame_paths) == 2:
                video_mode = "refimg2v" if self._flf2v_refimg2v_fallback else "flf2v"
            else:
                video_mode = "ff2v"
            grid_params = None


        # ── 可选 VLM 视觉精修（grid2v / keyframe2v 模式专用）──
        # panels 已就绪、视频还没跑的窗口期，让 VLM 看分镜图重写 motion_desc，
        # 重点把 cut N 末段镜头如何衔接 cut N+1 的开局画面折叠进去。
        # 仅 grid2v / keyframe2v（is_multi_keyframe=True 路径）触发；标准 ff2v / flf2v
        # 不参与（panels 不存在）。HITL override / 缓存命中由 wrapper 函数处理。
        # 一次调用结果在所有 video_candidate 间共享（避免每 candidate 重复 VLM）。
        refined_motion_descs: Dict[int, str] = {}
        _is_multi_kf_for_vlm = bool(
            (composite_mode and composite_panel_paths)
            or (grid_mode and keyframe2v_cfg)
        )
        if self._visual_refine_with_vlm and _is_multi_kf_for_vlm and frame_paths:
            try:
                refined_motion_descs = await self._load_or_build_visual_refined_motion_descs(
                    shot_description=shot_description,
                    panel_paths=frame_paths,
                )
            except Exception as e:
                log_warn(
                    f"Shot {shot_description.idx} 视觉精修异常 "
                    f"({type(e).__name__}: {e})，回退原 motion_desc"
                )
                refined_motion_descs = {}

        candidate_dir = os.path.join(self.working_dir, "shots", f"{shot_description.idx}", "video_candidates")
        os.makedirs(candidate_dir, exist_ok=True)
        candidates_info = [None] * self.video_candidate_count

        async def _gen_video_candidate(i):
            cpath = os.path.join(candidate_dir, f"video_{i}.mp4")
            fmarker = os.path.join(candidate_dir, f"video_{i}_FAILED.txt")
            vparams = dict(self.video_inference_params)
            seed_used = None
            if "seed" in vparams and isinstance(vparams["seed"], int):
                seed_used = vparams["seed"] + i
                vparams["seed"] = seed_used
            elif "seed" in vparams:
                seed_used = vparams["seed"]
            self._apply_adaptive_duration(vparams, shot_description.idx, video_mode)
            # 路线 B (keyframe2v) 不再有 grid_rows / grid_cols；prompt 文案直接基于
            # is_multi_keyframe=True 写"N 张独立关键帧按时间顺序"，不带 grid 坐标。


            if os.path.exists(cpath):
                if not self._is_video_cache_stale(frame_paths, cpath, shot_description.idx):
                    print(f"🚀 Skipped generating candidate {i} for shot {shot_description.idx}, already exists.")
                    return {
                        "index": i,
                        "path": os.path.relpath(cpath, self.working_dir),
                        "mode": video_mode,
                        "seed": seed_used,
                        "cached": True,
                        "ok": True,
                    }
                print(
                    f"🔄 Reference frames or shot_description newer than cached video — "
                    f"regenerating candidate {i} for shot {shot_description.idx}."
                )

            log_info(f"Shot {shot_description.idx} 视频候选 #{i} 生成中 (mode={video_mode})")
            try:
                prompt = self._resolve_video_prompt(
                    shot_description=shot_description,
                    video_mode=video_mode,
                    inference_params=vparams,
                    # grid2v 喂入切片子图后与 keyframe2v 行为完全一致，
                    # prompt 同样按"N 张独立关键帧"叙事（is_multi_keyframe=True）。
                    is_multi_keyframe=bool(
                        (grid_mode and keyframe2v_cfg)
                        or (composite_mode and composite_panel_paths)
                    ),
                    # 闭包捕获 — VLM 视觉精修结果（可能为空 dict 表示未启用 / fallback）
                    refined_motion_descs=refined_motion_descs or None,
                )
                video_output, _mod_rewrite = await self._generate_single_video_with_moderation_guard(
                    prompt=prompt,
                    log_prefix=f"Shot {shot_description.idx} 视频候选 #{i}: ",
                    reference_image_paths=frame_paths,
                    mode=video_mode,
                    **vparams,
                )
                video_output.save(cpath)
                try:
                    if os.path.exists(fmarker):
                        os.remove(fmarker)
                except Exception:
                    pass
                log_ok(f"Shot {shot_description.idx} 视频候选 #{i} → {short_path(cpath, self.working_dir)}")

                # Record keyframe2v metrics if applicable (路线 B：多关键帧 + refimg2v)
                if keyframe2v_cfg:
                    try:
                        auto_record_api_call(
                            api_type="video",
                            model=getattr(self.video_generator, '__class__', type(None)).__name__,
                            status="success",
                            extra={
                                "multi_panel_strategy": "keyframe2v",
                                "panel_count": len(frame_paths),
                            },
                        )
                    except Exception as metrics_e:
                        log_warn(f"Failed to record keyframe2v metrics: {metrics_e}")
                return {
                    "index": i,
                    "path": os.path.relpath(cpath, self.working_dir),
                    "mode": video_mode,
                    "seed": seed_used,
                    "cached": False,
                    "ok": True,
                    "moderation_rewrite": _mod_rewrite,
                }
            except Exception as e:
                try:
                    with open(fmarker, "w", encoding="utf-8") as f:
                        f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}]\n")
                        f.write(f"{type(e).__name__}: {e}\n")
                        f.write(traceback.format_exc())
                except Exception:
                    pass
                log_fail(f"Shot {shot_description.idx} 视频候选 #{i}: {type(e).__name__}: {str(e)[:150]}")

                # Record keyframe2v failure metrics if applicable (路线 B)
                if keyframe2v_cfg:
                    try:
                        auto_record_api_call(
                            api_type="video",
                            model=getattr(self.video_generator, '__class__', type(None)).__name__,
                            status="failure",
                            extra={
                                "multi_panel_strategy": "keyframe2v",
                                "panel_count": len(frame_paths),
                                "error_message": str(e)[:200],
                            },
                        )
                    except Exception as metrics_e:
                        log_warn(f"Failed to record keyframe2v failure metrics: {metrics_e}")
                return {
                    "index": i,
                    "path": os.path.relpath(cpath, self.working_dir),
                    "mode": video_mode,
                    "seed": seed_used,
                    "cached": False,
                    "ok": False,
                    "error": f"{type(e).__name__}: {e}",
                    "moderation_rewrite": getattr(e, "_moderation_rewrite_record", None),
                }

        results = await asyncio.gather(
            *[_gen_video_candidate(i) for i in range(self.video_candidate_count)],
            return_exceptions=True,
        )
        for i, res in enumerate(results):
            if isinstance(res, dict):
                candidates_info[i] = res
            else:
                candidates_info[i] = {"index": i, "ok": False, "error": str(res)}
        candidates_info = [c for c in candidates_info if c is not None]

        index_path = os.path.join(candidate_dir, "index.json")
        index_payload = {
            "shot_idx": shot_description.idx,
            "mode": video_mode,
            "reference_frames": [p if p.startswith(("http://", "https://")) else os.path.relpath(p, self.working_dir) for p in frame_paths],
            "video_params": self.video_inference_params,
            "candidates": candidates_info,
        }
        _mod_rec = self._pick_moderation_rewrite(candidates_info)
        if _mod_rec:
            index_payload["moderation_rewrite"] = _mod_rec

        # Add grid metadata so mirrors / artifacts can identify this shot as
        # multi-keyframe (grid2v / keyframe2v). Both modes now feed N panel
        # images to refimg2v; the only difference is whether the panels came
        # from slicing a single composite image (grid2v) or were generated
        # independently (keyframe2v). Mirrors key off ``grid_config._strategy``.
        if grid_mode and keyframe2v_cfg:
            # keyframe2v
            index_payload["grid_config"] = {
                # 路线 B 不再带 grid_rows / grid_cols：N 张独立关键帧
                # 按时间顺序送入 refimg2v，不需要 grid 排布。仅保留 panel_paths
                # 用于诊断 / 复用。
                "panel_paths": [
                    os.path.relpath(p, self.working_dir) for p in keyframe2v_cfg.cropped_panel_paths
                ],
                "_strategy": "keyframe2v",
            }
        elif composite_mode and composite_panel_paths:
            # grid2v：合成图切片后的 N 张子图。索引里同样写入 grid_config，
            # 让前端 mirror 能识别为"多关键帧"模式 → prompt 走
            # _build_composite_grid_video_prompt(is_multi_keyframe=True)，与
            # 后端实际下发对齐。grid_rows / grid_cols 从 composite_grid_cfg
            # 读取（grid2v 仍维持 2×2 / 3×3 布局，仅用作 UI 展示元信息，不影响
            # video prompt 文案——已统一走"N 张独立分镜关键帧"路径）。
            _gcfg = composite_grid_cfg or {}
            _gp = {
                "panel_paths": [
                    os.path.relpath(p, self.working_dir) for p in composite_panel_paths
                ],
                "_strategy": "grid2v",
            }
            _gr = _gcfg.get("grid_rows") if isinstance(_gcfg, dict) else None
            _gc = _gcfg.get("grid_cols") if isinstance(_gcfg, dict) else None
            if _gr and _gc:
                _gp["grid_rows"] = _gr
                _gp["grid_cols"] = _gc
            index_payload["grid_config"] = _gp

        if self.adaptive_duration and shot_description.idx in self.shot_durations:
            estimated = self.shot_durations[shot_description.idx]
            index_payload["estimated_duration"] = estimated
            index_payload["actual_duration"] = self._clamp_duration(estimated, video_mode)
        with open(index_path, "w", encoding="utf-8") as f:
            json.dump(index_payload, f, ensure_ascii=False, indent=4)

        legacy_video_path = os.path.join(self.working_dir, "shots", f"{shot_description.idx}", "video.mp4")
        if not os.path.exists(legacy_video_path):
            available = [
                os.path.join(candidate_dir, f"video_{i}.mp4")
                for i in range(self.video_candidate_count)
                if os.path.exists(os.path.join(candidate_dir, f"video_{i}.mp4"))
            ]
            chosen = _random.choice(available) if self.selection_mode == "random" and available else (available[0] if available else None)
            if chosen:
                shutil.copy(chosen, legacy_video_path)
                print(f"✅ Copied default candidate to legacy path for shot {shot_description.idx}.")
            else:
                raise FileNotFoundError(f"No video candidates were generated for shot {shot_description.idx}.")

    async def _select_extra_views_for_multiref(
        self,
        shot_description: ShotDescription,
        descriptors: List[Tuple[str, str]],
        meta: List[Dict[str, str]],
    ) -> Tuple[List[Tuple[str, str]], List[Dict[str, str]]]:
        """让 LLM 给每个元素选出最多 1 张非 front 视图保留（也允许 0 张）。

        当一个角色 / 关键元素被生成出 2+ 张视图时（例如角色的 front + side +
        back，或荔枝筐的 front + top），不应该把全部视图都丢进 refimg2v 让模型
        自己揣摩。这里调一次 LLM，让它结合 ``motion_desc`` / ``visual_desc``
        判断哪个视图（如有）最贴合本 shot 的运镜与动作语义。

        - front 永远保留（身份锚点，从不送进 LLM 的可选列表）。
        - 每个 element 最多再保留 1 张其它视图；不需要就 0 张。
        - 若所有元素都只有 front 一张（裁剪后 == 裁剪前），不浪费 LLM 调用，
          直接返回原序列。

        Args:
            shot_description: 当前 shot；提供 motion_desc / visual_desc 作为决策上下文。
            descriptors: ``_record_ref`` 收集到的全部 (path, label) 对。
            meta: 与 descriptors 一一对应的 ``{"element_key", "view"}`` 元数据。

        Returns:
            (filtered_descriptors, filtered_meta)：保留的描述符与对应元数据，
            前缀都是 front 视图，后跟 LLM 选中的非 front 视图（按原相对顺序）。
        """
        from pydantic import BaseModel as _BM, Field as _F
        from dramachain_agent.utils.structured_output import build_schema_instruction as _bsi

        assert len(descriptors) == len(meta), "descriptors / meta length mismatch"

        # 按 element_key 分组
        by_key: Dict[str, List[int]] = {}
        for i, m in enumerate(meta):
            by_key.setdefault(m["element_key"], []).append(i)

        # 找出所有 "有非 front 候选" 的元素，即真正需要 LLM 决策的；其余直接保留 front
        decision_blocks: List[Dict] = []  # for prompt
        for ek, idxs in by_key.items():
            extra_idxs = [i for i in idxs if meta[i]["view"] != "front"]
            if not extra_idxs:
                continue  # 只有 front，不进 LLM
            decision_blocks.append({
                "element_key": ek,
                "front_label": next(
                    (descriptors[i][1] for i in idxs if meta[i]["view"] == "front"),
                    "(no front; element is non-character or legacy registry)",
                ),
                "extra_options": [
                    {"index": i, "view": meta[i]["view"], "label": descriptors[i][1]}
                    for i in extra_idxs
                ],
            })

        if not decision_blocks:
            # 没有任何元素拥有非 front 视图，无需调 LLM
            return descriptors, meta

        # ── 构造 LLM Schema ──
        class _ElementChoice(_BM):
            element_key: str = _F(
                description=(
                    "Element identifier as given in the input list (e.g. "
                    "'char:爸爸' or 'ke:Element_BambooLycheeBasket')."
                )
            )
            keep_extra_view: Optional[str] = _F(
                default=None,
                description=(
                    "Name of the ONE extra view to keep for this element, or "
                    "null to drop all extras and keep ONLY the front view. "
                    "Must match one of the candidate view names listed for "
                    "this element."
                ),
            )

        class _ViewSelectionResp(_BM):
            selections: List[_ElementChoice] = _F(
                description=(
                    "One entry PER element listed in <CANDIDATES>. The order "
                    "may differ from input but every element_key from the "
                    "input MUST appear exactly once. For each element, choose "
                    "either ONE extra view to keep (matching one of the "
                    "candidate view names) or null to keep only its front view."
                )
            )

        # ── 构造 prompt ──
        block_lines: List[str] = []
        for blk in decision_blocks:
            block_lines.append(f"- element_key: {blk['element_key']}")
            block_lines.append(f"  front_anchor: {blk['front_label']}")
            block_lines.append("  extra_view_options:")
            for opt in blk["extra_options"]:
                block_lines.append(f"    - view: {opt['view']}  ({opt['label']})")
        candidate_block = "\n".join(block_lines)

        format_instructions = _bsi(_ViewSelectionResp)
        system_content = (
            "[Role]\n"
            "You are a film-production assistant choosing which non-front "
            "reference view (if any) a video model should see for each "
            "element in the current shot.\n\n"
            "[Task]\n"
            "Each element listed in <CANDIDATES> already has its FRONT view "
            "kept unconditionally as the identity anchor. Your job is, for "
            "each element, to either:\n"
            "  (a) pick exactly ONE additional view from its extra_view_options "
            "if that angle is genuinely useful for THIS shot's motion / "
            "framing (e.g. character turning away → 'back'; prop shown from "
            "above → 'top'; subject in side profile → 'side' or 'left'/'right'), or\n"
            "  (b) keep_extra_view=null when no extra angle adds value — be "
            "conservative; extra references cost the model attention budget.\n\n"
            "[Decision rules]\n"
            "1. Read the shot's motion / visual descriptions carefully. Only "
            "add a view that the camera or subject's pose actually demands.\n"
            "2. For static / front-on shots → null is the right answer.\n"
            "3. Never invent a view name; only pick from the listed "
            "extra_view_options for that element.\n"
            "4. Output one selection per element_key in <CANDIDATES>; do not "
            "skip elements.\n\n"
            "[Output]\n"
            f"{format_instructions}"
        )

        motion_desc = (shot_description.motion_desc or "").strip()
        visual_desc = (shot_description.visual_desc or "").strip()
        user_content = (
            f"<SHOT_VISUAL_DESC>\n{visual_desc}\n</SHOT_VISUAL_DESC>\n\n"
            f"<SHOT_MOTION_DESC>\n{motion_desc}\n</SHOT_MOTION_DESC>\n\n"
            f"<CANDIDATES total_elements={len(decision_blocks)}>\n"
            f"{candidate_block}\n"
            f"</CANDIDATES>\n"
        )

        messages = [
            {"role": "system", "content": system_content},
            {"role": "user", "content": user_content},
        ]

        resp: _ViewSelectionResp = await self.chat_model.ainvoke(
            messages=messages, response_format=_ViewSelectionResp
        )

        # 校验 + 应用：组建 keep set
        keep_extra: Dict[str, Optional[str]] = {}
        for sel in (resp.selections or []):
            ek = (sel.element_key or "").strip()
            if not ek or ek not in by_key:
                continue
            kv = (sel.keep_extra_view or None)
            if isinstance(kv, str):
                kv = kv.strip().lower() or None
            # 校验 kv 必须在该元素的 extra_options 内
            if kv is not None:
                allowed_views = {
                    meta[i]["view"]
                    for i in by_key[ek]
                    if meta[i]["view"] != "front"
                }
                if kv not in allowed_views:
                    log_warn(
                        f"_select_extra_views_for_multiref: element {ek} "
                        f"selected view '{kv}' not in allowed {sorted(allowed_views)}; "
                        "dropping all extras for this element"
                    )
                    kv = None
            keep_extra[ek] = kv

        # 元素若 LLM 没返回选择，按"保守"策略只保留 front
        for ek in by_key.keys():
            keep_extra.setdefault(ek, None)

        # 重建保留列表：按原顺序遍历，front 全保 + 命中的 extra view 保
        kept_descriptors: List[Tuple[str, str]] = []
        kept_meta: List[Dict[str, str]] = []
        for desc, m in zip(descriptors, meta):
            view = m["view"]
            ek = m["element_key"]
            if view == "front":
                kept_descriptors.append(desc)
                kept_meta.append(m)
                continue
            if keep_extra.get(ek) == view:
                kept_descriptors.append(desc)
                kept_meta.append(m)

        # 日志：哪些元素加了 extra view
        added = {ek: v for ek, v in keep_extra.items() if v}
        dropped_total = len(descriptors) - len(kept_descriptors)
        if added:
            log_info(
                f"Shot {shot_description.idx} multiref view selection: kept extra views "
                f"{added}; dropped {dropped_total} non-essential view(s)"
            )
        else:
            log_info(
                f"Shot {shot_description.idx} multiref view selection: no extra views "
                f"kept (all elements front-only); dropped {dropped_total} non-essential view(s)"
            )

        return kept_descriptors, kept_meta

    async def _select_top_n_multiref_refs(
        self,
        shot_description: ShotDescription,
        descriptors: List[Tuple[str, str]],
        n: int,
    ) -> List[Tuple[str, str]]:
        """LLM-driven cap：当 multiref bundle 超出模型 max_reference_images 时，
        让 chat_model 在所有候选 descriptors 中挑出 n 个对该 shot 叙事最关键的。

        Args:
            shot_description: 当前 shot；提供 motion_desc / visual_desc 作为决策上下文。
            descriptors: 全部候选 (abs_path, label) 对，按装配顺序排列
                （角色 portrait → scene 元素图 → prop 元素图）。
            n: 目标保留数量（必须 ≥ 1，且 < len(descriptors)；调用方已校验）。

        Returns:
            descriptors 的一个子集（保留输入相对顺序），长度恰好为 n。
            LLM 选择失败 / 输出非法时抛异常，由调用方做 fallback。

        设计要点：
        - LLM 只输出索引列表，不需要 rewrite labels；保持 prompt 短小、token 廉价。
        - 强约束 indices ⊆ [0, len(descriptors)) 且 len == n；越界 / 重复都会抛错。
        - 输入按"角色优先 → scene → prop"已排好；prompt 中明确"主角 portrait 通常
          是最高优先级"（角色身份是 refimg2v 视觉一致性的根基）。
        """
        from pydantic import BaseModel as _BM, Field as _F
        from dramachain_agent.utils.structured_output import build_schema_instruction as _bsi

        if n <= 0 or n >= len(descriptors):
            # 调用方应已避开，但兜底
            return descriptors[:max(0, n)]

        class _SelectionResp(_BM):
            indices: List[int] = _F(
                description=(
                    f"Indices of the {n} reference images to KEEP, drawn from the "
                    f"candidate list. Must contain EXACTLY {n} unique integers in "
                    f"the range [0, {len(descriptors)})."
                ),
                examples=[list(range(n))],
            )

        candidate_lines = []
        for i, (_path, label) in enumerate(descriptors):
            candidate_lines.append(f"  [{i}] {label}")
        candidate_block = "\n".join(candidate_lines)

        motion_desc = (shot_description.motion_desc or "").strip()
        visual_desc = (shot_description.visual_desc or "").strip()

        format_instructions = _bsi(_SelectionResp)
        system_content = (
            "[Role]\n"
            "You are a film-production assistant choosing which reference images a "
            "video model should see for one shot.\n\n"
            "[Task]\n"
            f"The video model accepts at most {n} reference images per shot. The shot "
            f"has more than {n} candidates assembled (visible character portraits + "
            f"scene element images + prop element images). Pick exactly {n} that are "
            f"the most narratively essential for THIS shot — prioritise:\n"
            "1. Front portraits of every character actually visible in the shot's "
            "motion description (character identity is the foundation of video "
            "consistency; never drop a visible main character).\n"
            "2. The single scene image that best represents this shot's location.\n"
            "3. Props that are explicitly handled, named, or focal in the motion "
            "description; deprioritise props only mentioned in passing.\n"
            "4. When an element has multiple views (front / side / back / top), keep "
            "only the view(s) most relevant to the shot's camera angle and action.\n\n"
            f"Output the indices of the kept references as integers in [0, "
            f"{len(descriptors)}). Output EXACTLY {n} indices, all unique. "
            "Preserve the original ordering between the kept indices "
            "(i.e. output them in ascending order).\n\n"
            "[Output]\n"
            f"{format_instructions}"
        )

        user_content = (
            f"<SHOT_VISUAL_DESC>\n{visual_desc}\n</SHOT_VISUAL_DESC>\n\n"
            f"<SHOT_MOTION_DESC>\n{motion_desc}\n</SHOT_MOTION_DESC>\n\n"
            f"<CANDIDATE_REFERENCES total={len(descriptors)}>\n"
            f"{candidate_block}\n"
            f"</CANDIDATE_REFERENCES>\n"
        )

        messages = [
            {"role": "system", "content": system_content},
            {"role": "user", "content": user_content},
        ]

        resp: _SelectionResp = await self.chat_model.ainvoke(
            messages=messages, response_format=_SelectionResp
        )

        # 校验：长度 == n、索引唯一、范围合法
        idxs = list(resp.indices or [])
        idxs = [int(i) for i in idxs if isinstance(i, int) or (isinstance(i, str) and i.isdigit())]
        seen = set()
        clean: List[int] = []
        for i in idxs:
            if 0 <= i < len(descriptors) and i not in seen:
                seen.add(i)
                clean.append(i)
        if len(clean) > n:
            clean = clean[:n]
        # 输出按升序保留输入顺序（prompt 已要求；这里再保险一次）
        clean.sort()

        # 不足 n 时用未选中的"次优"索引（按原顺序）补齐 — 保证返回长度恰好 n
        if len(clean) < n:
            for i in range(len(descriptors)):
                if i not in seen:
                    clean.append(i)
                    seen.add(i)
                    if len(clean) >= n:
                        break
            clean.sort()

        return [descriptors[i] for i in clean[:n]]

    async def _prepare_multiref_shot_prompt(
        self,
        shot_description: ShotDescription,
        cap: Optional[int] = None,
        smartref_cont_ref: Optional[dict] = None,
    ) -> Dict[str, Any]:
        """共享改写：装配 multiref 参考图 bundle（确定性收集 + LLM 视图裁剪 +
        按 cap 的 LLM 超限选图）并产出锚点 motion_desc。

        该结果**与被对比的视频模型无关**（只依赖 LLM/Image 产物 + cap），因此可在
        分叉前的共享阶段只算一次（见 ``prepare_video_prompts``），各视频模型分支
        复用同一份，保证同一共享单元内视频提示词字节级一致。

        Args:
            shot_description: 当前 shot。
            cap: 本共享单元的 ``max_reference_images``（同 cap 桶内一致）；None 时
                回退到 ``self._max_reference_images``。
            smartref_cont_ref: 仅 smartref 链路非 None（继承帧）；multiref 共享预备
                恒为 None（smartref 不纳入共享，保持每分支改写）。

        Returns:
            dict：``reference_descriptors`` (List[(abs_path, label)]，提交顺序)、
            ``frame_paths``、``video_mode`` ("refimg2v"/"t2v")、``anchored_motion_desc``
            （"" 表示回退顶部 reference 列表布局）、``cont_descriptor``（smartref 专用）。
        """
        shot_idx = shot_description.idx
        shot_dir = os.path.join(self.working_dir, "shots", f"{shot_idx}")
        os.makedirs(shot_dir, exist_ok=True)

        # ── 1) 收集 reference_image_paths + 描述（用于 prompt <<<image_n>>> 标记） ──
        reference_descriptors: List[Tuple[str, str]] = []  # (abs_path, label)
        # 与 ``reference_descriptors`` 一一对应的元数据，供下面 LLM 视图裁剪
        # （front + 至多 1 张其它视图）使用：
        #   - element_key：稳定标识，character 用 ``char:<cid>``，key element 用
        #     ``ke:<element_id>``；同一 element_key 的多条目会被裁剪到 ≤2。
        #   - view：``front`` / ``side`` / ``back`` / ``left`` / ``right`` / ``top`` / ``bottom``
        ref_meta: List[Dict[str, str]] = []

        def _record_ref(path: str, label: str, element_key: str, view: str) -> None:
            reference_descriptors.append((path, label))
            ref_meta.append({"element_key": element_key, "view": view})

        # 1a. 角色 portrait（front 始终；side / back / 其它视图作为 LLM 候选，
        # 是否真的纳入下发集合由 _select_extra_views_for_multiref 按剧情决定）
        portraits_path = os.path.join(self.working_dir, "character_portraits_registry.json")
        char_registry: Dict = {}
        if os.path.exists(portraits_path):
            try:
                with open(portraits_path, "r", encoding="utf-8") as f:
                    char_registry = json.load(f) or {}
            except Exception as e:
                logging.debug(f"读取 character_portraits_registry 失败: {e}")

        visible_char_idxs = sorted(
            set(shot_description.ff_vis_char_idxs or [])
            | set(shot_description.lf_vis_char_idxs or [])
        )
        # registry 是 {identifier_in_scene: {"front": {"path", "description"}, ...}}；
        # 我们这里只能按"出现在 registry 里且 idx 命中"过滤。需要 idx→identifier 映射。
        characters_list = self._read_characters_from_disk()
        idx_to_id: Dict[int, str] = {
            int(c.idx): c.identifier_in_scene for c in characters_list
        } if characters_list else {}
        # character registry 视图枚举顺序：front 永远先入候选，其它视图按既定
        # 顺序追加；下游裁剪时 front 不会被丢弃。
        _CHAR_VIEW_ORDER = ("front", "side", "back", "left", "right", "top", "bottom")
        for cidx in visible_char_idxs:
            cid = idx_to_id.get(int(cidx))
            if not cid:
                continue
            entry = char_registry.get(cid) or {}
            for view in _CHAR_VIEW_ORDER:
                view_entry = entry.get(view)
                if not isinstance(view_entry, dict):
                    continue
                vpath = self._resolve_working_path(view_entry.get("path"))
                if not (vpath and os.path.exists(vpath)):
                    continue
                if view == "front":
                    label = f"front portrait of character <{cid}>"
                else:
                    label = f"{view} portrait of character <{cid}>"
                _record_ref(vpath, label, f"char:{cid}", view)

        # 1b. scene + prop 图（按 shot.key_element_ids，保留 LLM 给出的顺序）
        # 每个元素可能有多视图。这里把所有已生成视图都列入候选，是否真的纳入
        # 下发集合由后面的 _select_extra_views_for_multiref 按剧情决定 —
        # 每个元素最终最多保留 front + 1 张其它视图。
        from dramachain_agent.interfaces import CANONICAL_VIEW_ORDER
        ke_registry = self._load_available_key_elements()
        ke_by_id: Dict[str, dict] = {
            (el.get("element_id") or ""): el for el in ke_registry if el.get("element_id")
        }
        for eid in (shot_description.key_element_ids or []):
            el = ke_by_id.get(eid)
            if not el:
                continue
            etype = el.get("type", "element")
            ename = el.get("name") or eid

            # 优先读新格式 image_paths dict；缺失时回退到老格式 image_path（只 front）
            paths_map = el.get("image_paths") or {}
            view_paths: List[tuple] = []
            if isinstance(paths_map, dict) and paths_map:
                # 按 canonical 顺序枚举（front 总在最前）
                for view in CANONICAL_VIEW_ORDER:
                    rel = paths_map.get(view)
                    if not rel:
                        continue
                    abs_path = os.path.join(self.working_dir, rel) if not os.path.isabs(rel) else rel
                    if os.path.exists(abs_path):
                        view_paths.append((view, abs_path))
            else:
                legacy = el.get("image_path")
                if legacy:
                    abs_path = os.path.join(self.working_dir, legacy) if not os.path.isabs(legacy) else legacy
                    if os.path.exists(abs_path):
                        view_paths.append(("front", abs_path))

            if not view_paths:
                continue
            for view, abs_path in view_paths:
                # 多视图时把 view 写入 label，方便 prompt 顶部 <<<image_n>>> 标记
                view_suffix = "" if (len(view_paths) == 1 and view == "front") else f" / {view} view"
                _record_ref(
                    abs_path,
                    f"{etype} reference [{eid}] {ename}{view_suffix}",
                    f"ke:{eid}",
                    view,
                )

        # ── 1b.6) 跨 shot scene 延续兜底 ──
        # 当本 shot 的 key_element_ids 经过解析后没有任何 scene 元素进入 bundle 时
        # （通常因为 LLM 在 decompose 阶段未能从 visual_desc 推断出地点 —— 如反应
        # 镜头、特写串），向上查找最近一个含 scene 的 shot 复用其 scene 参考图。
        # 不修改 shot_description.json；仅在 bundle 装配时临时补一张 front 视图。
        # 角色 portrait 不受此分支影响（角色由 ff_vis_char_idxs / lf_vis_char_idxs
        # 驱动，已在 1a 收集完毕）；prop 同样按本 shot 显式声明的 id 走，不继承。
        _already_has_scene = any(
            m.get("element_key", "").startswith("ke:")
            and ke_by_id.get(m["element_key"][3:], {}).get("type") == "scene"
            for m in ref_meta
        )
        if not _already_has_scene:
            if shot_idx > 0:
                inherited = self._find_inherited_scene_for_shot(shot_idx, ke_by_id)
                if inherited:
                    eid = inherited.get("element_id", "")
                    ename = inherited.get("name") or eid
                    # 只取 front 视图：继承场景图是兜底锚点，front 已足够稳定地点
                    # 一致性，无需让 _select_extra_views 再决定一轮非 front 视图。
                    paths_map = inherited.get("image_paths") or {}
                    front_rel = paths_map.get("front") if isinstance(paths_map, dict) else None
                    if not front_rel:
                        front_rel = inherited.get("image_path")  # legacy 兼容
                    if front_rel:
                        abs_path = front_rel if os.path.isabs(front_rel) \
                            else os.path.join(self.working_dir, front_rel)
                        if os.path.exists(abs_path):
                            _record_ref(
                                abs_path,
                                f"scene reference [{eid}] {ename} (inherited from earlier shot)",
                                f"ke:{eid}",
                                "front",
                            )
                            log_info(
                                f"Shot {shot_idx} multiref: no scene in key_element_ids; "
                                f"inheriting scene [{eid}] {ename} from earlier shot"
                            )
            else:
                log_info(
                    f"Shot {shot_idx} multiref: no scene in key_element_ids "
                    f"and shot is first in sequence; no inheritance possible"
                )

        # ── 1b.5) 视图裁剪：每个元素最多 front + 1 张其它视图 ──
        # 同一元素（角色 / 关键元素）若收集到多张视图，调一次 LLM 让它根据
        # motion_desc / visual_desc 选出最多 1 张非 front 视图保留（也允许选 0
        # 张）。front 永远保留，作为身份锚点。LLM 失败时降级为只保留 front，
        # 行为最保守 —— 与"侧/背视图再加"的旧默认一致。
        if reference_descriptors and any(
            len([m for m in ref_meta if m["element_key"] == k]) > 1
            for k in {m["element_key"] for m in ref_meta}
        ):
            try:
                reference_descriptors, ref_meta = await self._select_extra_views_for_multiref(
                    shot_description=shot_description,
                    descriptors=reference_descriptors,
                    meta=ref_meta,
                )
            except Exception as _e:
                log_warn(
                    f"Shot {shot_idx} multiref: extra-view selection failed "
                    f"({type(_e).__name__}: {_e}); 降级为每元素仅保留 front"
                )
                _front_only: List[Tuple[str, str]] = []
                _front_meta: List[Dict[str, str]] = []
                for desc, meta in zip(reference_descriptors, ref_meta):
                    if meta.get("view") == "front":
                        _front_only.append(desc)
                        _front_meta.append(meta)
                reference_descriptors, ref_meta = _front_only, _front_meta

        # ── 1c) Per-model cap：若超出 max_reference_images，让 LLM 选 N 张最重要的 ──
        # 当前模型最多支持 N 张参考图（YAML 顶层 max_reference_images 声明，
        # 例如 seedance_2_5=30、wan_3_0=10、minimax_h3=9）。
        # 超出时不简单按顺序硬截断 —— 调一次 LLM 二次挑选最关键的 N 张，保证：
        #   - 主角 portrait 不被遗漏；
        #   - 关键剧情场景 / 道具优先于次要元素；
        #   - 如果某元素有多视图，但只有部分对当前 shot 关键，能精准取舍。
        # 失败时优雅 fallback 为前 N 项硬截断。
        # smartref：继承帧是受保护的"第一参考图"，不参与 cap 裁剪 —— 为它预留 1 个
        # 槽位，其余参考图在 cap-1 预算内挑选，最后把继承帧前置（image_1）。
        cont_descriptor: Optional[Tuple[str, str]] = None
        if smartref_cont_ref and smartref_cont_ref.get("path") and os.path.exists(smartref_cont_ref["path"]):
            _guid = (smartref_cont_ref.get("guidance") or "").strip()
            _cont_label = (
                "continuity hand-off frame from the previous shot — keep its composition, "
                "camera framing, scene and lighting as the starting point"
            )
            if _guid:
                _cont_label += f". {_guid}"
            cont_descriptor = (smartref_cont_ref["path"], _cont_label)
            # 避免继承帧与已收集参考图重复路径
            reference_descriptors = [
                (p, l) for (p, l) in reference_descriptors if p != smartref_cont_ref["path"]
            ]

        if cap is None:
            cap = getattr(self, "_max_reference_images", None)
        _effective_cap = (cap - 1) if (cap and cont_descriptor) else cap
        if _effective_cap and len(reference_descriptors) > _effective_cap:
            log_info(
                f"Shot {shot_idx} multiref bundle has {len(reference_descriptors)} "
                f"references but effective cap is {_effective_cap}"
                f"{' (1 slot reserved for smartref continuity frame)' if cont_descriptor else ''}; "
                "invoking LLM-driven selector."
            )
            try:
                reference_descriptors = await self._select_top_n_multiref_refs(
                    shot_description=shot_description,
                    descriptors=reference_descriptors,
                    n=_effective_cap,
                )
            except Exception as e:
                logging.warning(
                    f"_select_top_n_multiref_refs failed for shot {shot_idx} "
                    f"({type(e).__name__}: {e}); falling back to first-{_effective_cap} truncation"
                )
                reference_descriptors = reference_descriptors[:_effective_cap]

        # 继承帧前置为 image_1（受保护，不被 cap 裁剪）
        if cont_descriptor:
            reference_descriptors = [cont_descriptor] + reference_descriptors
            log_info(
                f"Shot {shot_idx} smartref: 继承帧前置为 image_1（继承自 shot "
                f"{smartref_cont_ref.get('parent_shot_idx')}）"
            )

        frame_paths = [p for p, _ in reference_descriptors]

        # ── 2) 决定 video_mode + log ──
        if frame_paths:
            video_mode = "refimg2v"
            log_info(
                f"Shot {shot_idx} using multi-reference (multiref2v) → refimg2v "
                f"with {len(frame_paths)} reference image(s): "
                f"{[label for _, label in reference_descriptors]}"
            )
        else:
            video_mode = "t2v"
            log_warn(
                f"Shot {shot_idx} multiref: no reference image collected (no visible "
                f"character portraits + no resolvable key_element_ids); falling back to t2v"
            )

        # ── 2.5) 让 LLM 把 <<<image_n>>> 锚点内联到 motion_desc 中 ──
        # 失败时返回空串，_build_multiref_video_prompt 会自动 fallback 回旧版
        # "顶部 reference 列表 + 原 motion_desc" 布局。所有候选共用同一份
        # anchored 文本（候选间只差 seed，不差 prompt 语义），因此只调一次。
        anchored_motion_desc = ""
        if frame_paths:
            try:
                anchored_motion_desc = await self._build_anchored_motion_desc(
                    shot_description=shot_description,
                    reference_image_descriptors=reference_descriptors,
                )
                if anchored_motion_desc:
                    log_info(
                        f"Shot {shot_idx} multiref: motion_desc anchored with "
                        f"{len(frame_paths)} <<<image_n>>> markers inlined"
                    )
                else:
                    log_warn(
                        f"Shot {shot_idx} multiref: anchored motion_desc empty; "
                        "using top-list fallback layout"
                    )
            except Exception as e:
                log_warn(
                    f"Shot {shot_idx} multiref: anchoring failed "
                    f"({type(e).__name__}: {e}); using top-list fallback layout"
                )
                anchored_motion_desc = ""

        return {
            "reference_descriptors": reference_descriptors,
            "frame_paths": frame_paths,
            "video_mode": video_mode,
            "anchored_motion_desc": anchored_motion_desc,
            "cont_descriptor": cont_descriptor,
        }

    def _persist_prepared_multiref_prompt(
        self, shot_dir: str, prepared: Dict[str, Any]
    ) -> None:
        """把 ``_prepare_multiref_shot_prompt`` 的结果落盘到 shot_description.json：
        ``_resolved_ref_bundle``（路径+label+顺序，路径相对 working_dir 存储）+
        ``_anchored_motion_desc``。前端展示与视频阶段"有则复用"都读这两个字段。
        fallback（无锚点）时显式清空 ``_anchored_motion_desc``，避免旧 run 残留。
        """
        sd_path = os.path.join(shot_dir, "shot_description.json")
        payload: Dict = {}
        if os.path.exists(sd_path):
            try:
                with open(sd_path, "r", encoding="utf-8") as f:
                    payload = json.load(f) or {}
            except Exception:
                payload = {}
        bundle: List[Dict[str, str]] = []
        for item in (prepared.get("reference_descriptors") or []):
            try:
                p, label = item
            except (TypeError, ValueError):
                continue
            if isinstance(p, str) and p.startswith(("http://", "https://")):
                rel = p
            else:
                try:
                    rel = os.path.relpath(p, self.working_dir)
                except (TypeError, ValueError):
                    rel = p
            bundle.append({"path": rel, "label": label})
        payload["_resolved_ref_bundle"] = bundle
        anchored = (prepared.get("anchored_motion_desc") or "").strip()
        if anchored:
            payload["_anchored_motion_desc"] = anchored
        else:
            payload.pop("_anchored_motion_desc", None)
        try:
            with open(sd_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
        except Exception as _persist_e:
            logging.warning(
                f"Failed to persist multiref prepared prompt to {sd_path}: "
                f"{type(_persist_e).__name__}: {_persist_e}"
            )

    def _load_prepared_multiref_prompt(
        self, shot_description: "ShotDescription", shot_dir: str
    ) -> Optional[Dict[str, Any]]:
        """读取共享阶段预备的 ``_resolved_ref_bundle`` + ``_anchored_motion_desc``。

        命中（已预备且引用图在本目录可解析）时返回与 ``_prepare_multiref_shot_prompt``
        同构的 dict，视频阶段据此直接生成、不再调 LLM/VLM 重选图/重锚点。未预备
        （无 ``_resolved_ref_bundle`` 字段）或引用图缺失 → 返回 None，调用方回退到
        分支内改写（``_prepare_multiref_shot_prompt``）。
        """
        sd_path = os.path.join(shot_dir, "shot_description.json")
        if not os.path.exists(sd_path):
            return None
        try:
            with open(sd_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError):
            return None
        if not isinstance(data, dict):
            return None
        bundle = data.get("_resolved_ref_bundle")
        if not isinstance(bundle, list):
            return None
        reference_descriptors: List[Tuple[str, str]] = []
        for item in bundle:
            if not isinstance(item, dict):
                continue
            p = item.get("path")
            label = item.get("label") or ""
            if not p:
                continue
            if isinstance(p, str) and p.startswith(("http://", "https://")):
                abs_p = p
            else:
                abs_p = p if os.path.isabs(p) else os.path.join(self.working_dir, p)
                if not os.path.exists(abs_p):
                    log_warn(
                        f"Shot {shot_description.idx} multiref: 预备 bundle 引用缺失 "
                        f"{abs_p}；回退分支内改写"
                    )
                    return None
            reference_descriptors.append((abs_p, label))
        # cap 兜底：预备/继承的 bundle 可能用别的视频模型 cap 选出（reuse 跨 cap 桶、
        # 或源任务视频模型 cap 不同）。若超出本模型 max_reference_images，则视为失效、
        # 回退分支内按当前 cap 重算，避免把超额参考图硬塞给小 cap 视频模型。
        _cap = getattr(self, "_max_reference_images", None)
        if _cap and len(reference_descriptors) > _cap:
            log_warn(
                f"Shot {shot_description.idx} multiref: 预备 bundle 有 "
                f"{len(reference_descriptors)} 张参考图，超出当前模型 cap={_cap}；"
                "回退分支内按当前 cap 重算"
            )
            return None
        frame_paths = [p for p, _ in reference_descriptors]
        video_mode = "refimg2v" if frame_paths else "t2v"
        anchored = (data.get("_anchored_motion_desc") or "").strip()
        return {
            "reference_descriptors": reference_descriptors,
            "frame_paths": frame_paths,
            "video_mode": video_mode,
            "anchored_motion_desc": anchored,
            "cont_descriptor": None,
        }

    async def _resolve_multiref_prepared(
        self,
        shot_description: "ShotDescription",
        shot_dir: str,
        shot_idx: int,
        smartref_cont_ref: Optional[dict],
    ) -> Dict[str, Any]:
        """视频阶段取参考图 bundle + 锚点：优先复用共享阶段预备产物（非 smartref），
        缺失时分支内现算并落盘（兼容非共享的独立完整 run）。"""
        if not smartref_cont_ref:
            loaded = self._load_prepared_multiref_prompt(shot_description, shot_dir)
            if loaded is not None:
                log_info(
                    f"Shot {shot_idx} multiref: 复用共享预备的参考图 bundle + 锚点"
                    f"（{len(loaded['frame_paths'])} 张参考图，跳过分支内重选图/重锚点）"
                )
                return loaded
        prepared = await self._prepare_multiref_shot_prompt(
            shot_description=shot_description,
            cap=getattr(self, "_max_reference_images", None),
            smartref_cont_ref=smartref_cont_ref,
        )
        self._persist_prepared_multiref_prompt(shot_dir, prepared)
        return prepared

    async def prepare_video_prompts(
        self, shot_descriptions: List["ShotDescription"]
    ) -> None:
        """共享改写阶段（分叉前只跑一次）：预产出"与视频模型无关"的视频提示词派生
        产物并落盘，各视频模型分支随后只"有则复用"，从而同一共享单元（同 cap 桶）内
        所有视频模型拿到字节级一致的提示词。

        - multiref：参考图 bundle + 锚点 motion_desc（``_prepare_multiref_shot_prompt``）。
        - grid（grid2v / keyframe2v）：合成图与 ``_anchored_visual_descs`` 已在帧图阶段
          共享；这里补做视频阶段那一步逐分支的 VLM 视觉精修
          （``_visual_refined_motion_descs.json``），改为共享单元只算一次。
        - smartref：继承帧依赖逐分支父 clip 末帧，保持每分支改写 → no-op。
        - 标准 ff2v：无派生改写 → no-op。
        """
        if getattr(self, "_smartref_enabled", False):
            return
        # 记账兜底：reuse-shared 路径直接调本方法、不经过 _run_pipeline，故 MetricsContext
        # 未初始化 → 本阶段的选图/锚点(LLM/VLM) 调用解析不到 working_dir 而漏记到
        # api_call.log / _metrics.json（前端「API 调用」「时耗/Token」看不到这些 LLM 调用）。
        # 仅在上下文缺失时补设（非 reuse / grid 经 run_until_stage 已设好，不覆盖）。
        try:
            _ctx = MetricsContext.get()
            if not _ctx or not _ctx.get("working_dir"):
                MetricsContext.set(working_dir=self.working_dir, stage="video_prompts")
        except Exception:
            pass
        if getattr(self, "_multiref_enabled", False):
            await self._prepare_multiref_video_prompts(shot_descriptions)
        elif getattr(self, "_composite_grid_enabled", False):
            await self._prepare_grid_video_prompts(shot_descriptions)

    async def _prepare_multiref_video_prompts(
        self, shot_descriptions: List["ShotDescription"]
    ) -> None:
        cap = getattr(self, "_max_reference_images", None)

        async def _one(sd: "ShotDescription") -> None:
            shot_dir = os.path.join(self.working_dir, "shots", f"{sd.idx}")
            os.makedirs(shot_dir, exist_ok=True)
            try:
                prepared = await self._prepare_multiref_shot_prompt(
                    shot_description=sd, cap=cap, smartref_cont_ref=None,
                )
                self._persist_prepared_multiref_prompt(shot_dir, prepared)
            except Exception as e:
                log_warn(
                    f"prepare_video_prompts: shot {sd.idx} 预备失败 "
                    f"({type(e).__name__}: {e})；视频阶段将回退到分支内改写"
                )

        await asyncio.gather(
            *[_one(sd) for sd in shot_descriptions], return_exceptions=True
        )
        log_ok(
            f"共享视频提示词预备完成：{len(shot_descriptions)} shots（multiref, cap={cap}）"
        )

    def _resolve_grid_panel_paths_from_disk(self, shot_idx: int) -> List[str]:
        """从盘上 ``shots/<idx>/grid_panels/panel_*.png`` 解析切片/关键帧路径（按序号
        升序）。grid2v（合成图切片）与 keyframe2v（关键帧本体）两条路线都落在该目录，
        故共享改写阶段可据此做视觉精修而无需重跑帧图阶段的内存态 grid_config。"""
        panels_dir = os.path.join(
            self.working_dir, "shots", str(shot_idx), "grid_panels"
        )
        if not os.path.isdir(panels_dir):
            return []
        try:
            panels = sorted(
                [
                    os.path.join(panels_dir, fn)
                    for fn in os.listdir(panels_dir)
                    if fn.startswith("panel_") and fn.endswith(".png")
                ],
                key=lambda p: int(
                    os.path.splitext(os.path.basename(p))[0].split("_")[-1]
                ),
            )
        except (ValueError, OSError):
            return []
        return [p for p in panels if os.path.exists(p) and os.path.getsize(p) > 0]

    async def _prepare_grid_video_prompts(
        self, shot_descriptions: List["ShotDescription"]
    ) -> None:
        """grid 共享改写：把视频阶段逐分支的 VLM 视觉精修
        （``_load_or_build_visual_refined_motion_descs``）前移到共享单元只算一次并落盘
        ``_visual_refined_motion_descs.json``。各视频分支复制该缓存后按指纹命中复用、
        不再各自调 VLM → 桶内 grid 视频提示词一致。``_anchored_visual_descs`` 已在帧图
        阶段产出并随帧图共享，无需在此重复。

        未开启视觉精修（``visual_refine_with_vlm: false``）时无派生改写 → no-op。
        """
        if not getattr(self, "_visual_refine_with_vlm", False):
            return

        async def _one(sd: "ShotDescription") -> None:
            if not self._has_internal_cuts(sd):
                return
            panels = self._resolve_grid_panel_paths_from_disk(sd.idx)
            if not panels:
                return
            try:
                await self._load_or_build_visual_refined_motion_descs(
                    shot_description=sd, panel_paths=panels, build_if_missing=True,
                )
            except Exception as e:
                log_warn(
                    f"prepare_video_prompts(grid): shot {sd.idx} 视觉精修预备失败 "
                    f"({type(e).__name__}: {e})；视频阶段将回退到分支内精修"
                )

        await asyncio.gather(
            *[_one(sd) for sd in shot_descriptions], return_exceptions=True
        )
        log_ok(
            f"共享视频提示词预备完成：{len(shot_descriptions)} shots（grid 视觉精修）"
        )

    async def _generate_video_for_single_shot_multiref(
        self,
        shot_description: ShotDescription,
    ):
        """
        多参考生视频（multiref2v）模式：跳过帧收集，按 shot.key_element_ids 与
        ff_vis_char_idxs / lf_vis_char_idxs 直接组装 reference_image_paths，调用
        ``video_generator.generate_single_video(mode="refimg2v")``。

        参考图 bundle 与锚点 motion_desc 通过 ``_resolve_multiref_prepared`` 取得：
        优先复用共享阶段（``prepare_video_prompts``）预备的产物——同一共享单元内
        各视频模型据此拿到字节级一致的提示词；无预备产物时分支内现算并落盘。
        最终若 reference_image_paths 为空，降级为 t2v 模式（仅文本驱动）。
        """
        shot_idx = shot_description.idx
        shot_dir = os.path.join(self.working_dir, "shots", f"{shot_idx}")
        os.makedirs(shot_dir, exist_ok=True)

        # smartref2v：本 shot 是否已备好"继承帧"（来自父 clip 末帧 + VLM 选定）。
        # 仅 smartref 模式且 _run_smartref_video_stage 选中时非空；multiref 永远为 None，
        # 故下方所有 smartref 分支对 multiref2v 链路零影响。
        smartref_cont_ref = None
        if getattr(self, "_smartref_enabled", False):
            smartref_cont_ref = getattr(self, "_smartref_continuation_ref", {}).get(shot_idx)

        prepared = await self._resolve_multiref_prepared(
            shot_description=shot_description,
            shot_dir=shot_dir,
            shot_idx=shot_idx,
            smartref_cont_ref=smartref_cont_ref,
        )
        reference_descriptors = prepared["reference_descriptors"]
        frame_paths = prepared["frame_paths"]
        video_mode = prepared["video_mode"]
        anchored_motion_desc = prepared["anchored_motion_desc"]
        cont_descriptor = prepared.get("cont_descriptor")

        # ── 3) Run candidates (复用与标准路径相同的 candidate 文件名约定) ──
        candidate_dir = os.path.join(shot_dir, "video_candidates")
        os.makedirs(candidate_dir, exist_ok=True)
        candidates_info = [None] * self.video_candidate_count

        async def _gen_candidate(i):
            cpath = os.path.join(candidate_dir, f"video_{i}.mp4")
            fmarker = os.path.join(candidate_dir, f"video_{i}_FAILED.txt")
            vparams = dict(self.video_inference_params)
            seed_used = None
            if "seed" in vparams and isinstance(vparams["seed"], int):
                seed_used = vparams["seed"] + i
                vparams["seed"] = seed_used
            elif "seed" in vparams:
                seed_used = vparams["seed"]
            self._apply_adaptive_duration(vparams, shot_idx, video_mode)

            if os.path.exists(cpath):
                if not self._is_video_cache_stale(frame_paths, cpath, shot_idx):
                    return {
                        "index": i,
                        "path": os.path.relpath(cpath, self.working_dir),
                        "mode": video_mode,
                        "seed": seed_used,
                        "cached": True,
                        "ok": True,
                    }

            log_info(f"Shot {shot_idx} multiref 视频候选 #{i} 生成中 (mode={video_mode})")
            try:
                prompt = self._build_multiref_video_prompt(
                    shot_description=shot_description,
                    reference_image_descriptors=reference_descriptors,
                    anchored_motion_desc=anchored_motion_desc,
                )
                # smartref：在 prompt 顶部显式声明继承帧（image_1）的衔接意图，
                # 即便 anchoring 失败也能让视频模型明确"从这一帧的画面继续"。
                if cont_descriptor:
                    _guid = (smartref_cont_ref.get("guidance") or "").strip()
                    _prefix = (
                        "This shot visually continues from the previous shot. image_1 is "
                        "the continuity hand-off frame: start from its composition, camera "
                        "framing, scene and lighting."
                    )
                    if _guid:
                        _prefix += f" {_guid}"
                    prompt = _prefix + "\n\n" + prompt
                video_output, _mod_rewrite = await self._generate_single_video_with_moderation_guard(
                    prompt=prompt,
                    log_prefix=f"Shot {shot_idx} multiref 视频候选 #{i}: ",
                    reference_image_paths=frame_paths,
                    mode=video_mode,
                    **vparams,
                )
                video_output.save(cpath)
                try:
                    if os.path.exists(fmarker):
                        os.remove(fmarker)
                except Exception:
                    pass
                log_ok(f"Shot {shot_idx} multiref 视频候选 #{i} → {short_path(cpath, self.working_dir)}")
                try:
                    auto_record_api_call(
                        api_type="video",
                        model=getattr(self.video_generator, '__class__', type(None)).__name__,
                        status="success",
                        extra={
                            "mode": "multiref2v",
                            "ref_count": len(frame_paths),
                            "video_mode": video_mode,
                        },
                    )
                except Exception as metrics_e:
                    log_warn(f"Failed to record multiref metrics: {metrics_e}")
                return {
                    "index": i,
                    "path": os.path.relpath(cpath, self.working_dir),
                    "mode": video_mode,
                    "seed": seed_used,
                    "cached": False,
                    "ok": True,
                    "moderation_rewrite": _mod_rewrite,
                }
            except Exception as e:
                try:
                    with open(fmarker, "w", encoding="utf-8") as f:
                        f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}]\n")
                        f.write(f"{type(e).__name__}: {e}\n")
                        f.write(traceback.format_exc())
                except Exception:
                    pass
                log_fail(f"Shot {shot_idx} multiref 视频候选 #{i}: {type(e).__name__}: {str(e)[:150]}")
                return {
                    "index": i,
                    "path": os.path.relpath(cpath, self.working_dir),
                    "mode": video_mode,
                    "seed": seed_used,
                    "cached": False,
                    "ok": False,
                    "error": f"{type(e).__name__}: {e}",
                    "moderation_rewrite": getattr(e, "_moderation_rewrite_record", None),
                }

        results = await asyncio.gather(
            *[_gen_candidate(i) for i in range(self.video_candidate_count)],
            return_exceptions=True,
        )
        for i, res in enumerate(results):
            if isinstance(res, dict):
                candidates_info[i] = res
            else:
                candidates_info[i] = {"index": i, "ok": False, "error": str(res)}
        candidates_info = [c for c in candidates_info if c is not None]

        # 4) Persist candidates index.json (与标准路径同 schema)
        index_path = os.path.join(candidate_dir, "index.json")
        index_payload = {
            "shot_idx": shot_idx,
            "mode": video_mode,
            "reference_frames": [
                p if p.startswith(("http://", "https://"))
                else os.path.relpath(p, self.working_dir)
                for p in frame_paths
            ],
            "reference_labels": [label for _, label in reference_descriptors],
            "video_params": self.video_inference_params,
            "candidates": candidates_info,
            "multiref": True,
            "key_element_ids": list(shot_description.key_element_ids or []),
        }
        _mod_rec = self._pick_moderation_rewrite(candidates_info)
        if _mod_rec:
            index_payload["moderation_rewrite"] = _mod_rec
        if self.adaptive_duration and shot_idx in self.shot_durations:
            estimated = self.shot_durations[shot_idx]
            index_payload["estimated_duration"] = estimated
            index_payload["actual_duration"] = self._clamp_duration(estimated, video_mode)
        with open(index_path, "w", encoding="utf-8") as f:
            json.dump(index_payload, f, ensure_ascii=False, indent=4)

        # 5) Post-success: 任何一个候选成功则不写 video_FAILED.txt；全部失败则写
        any_ok = any(isinstance(r, dict) and r.get("ok") for r in candidates_info)
        if not any_ok:
            try:
                with open(os.path.join(shot_dir, "video_FAILED.txt"), "w", encoding="utf-8") as f:
                    f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] all multiref candidates failed\n")
            except Exception:
                pass
        else:
            # 复用旧版 legacy video.mp4 兜底（与标准路径一致）
            legacy_video_path = os.path.join(shot_dir, "video.mp4")
            available = [
                os.path.join(self.working_dir, c["path"])
                for c in candidates_info
                if isinstance(c, dict) and c.get("ok") and c.get("path")
            ]
            if available:
                try:
                    shutil.copy(available[0], legacy_video_path)
                except Exception:
                    pass

    def _read_characters_from_disk(self) -> List[CharacterInScene]:
        """Helper for multiref: load characters from .working_dir/characters.json
        (or whichever file the pipeline persists). Returns empty list on error.
        """
        candidates = [
            os.path.join(self.working_dir, "characters.json"),
            os.path.join(self.working_dir, "scene_characters.json"),
        ]
        for path in candidates:
            if os.path.exists(path):
                try:
                    with open(path, "r", encoding="utf-8") as f:
                        data = json.load(f) or []
                    return [CharacterInScene.model_validate(c) for c in data]
                except Exception:
                    continue
        return []

    async def generate_frame_for_single_shot(
        self,
        shot_idx: int,
        frame_type: Literal["first_frame", "last_frame"],
        first_shot_ff_path_and_text_pair: Optional[Tuple[str, str]],
        frame_desc: str,
        visible_characters: List[CharacterInScene],
        character_portraits_registry: Dict[str, Dict[str, Dict[str, str]]],
        extra_reference_pairs: Optional[List[Tuple[str, str]]] = None,
        visual_desc: str = "",
    ) -> ImageOutput:

        frame_image_path = os.path.join(self.working_dir, "shots", f"{shot_idx}", f"{frame_type}.png")
        shot_dir = os.path.dirname(frame_image_path)
        candidate_dir = os.path.join(shot_dir, f"{frame_type}_candidates")
        os.makedirs(candidate_dir, exist_ok=True)

        try:
            desired_candidate_count = max(1, int(getattr(self, "image_candidate_count", 1)))
        except (TypeError, ValueError):
            desired_candidate_count = 1

        # 兼容旧数据：如果已有 {frame_type}.png 但候选目录为空，则把它作为 candidate_0
        candidate_0_path = os.path.join(candidate_dir, "candidate_0.png")
        if os.path.exists(frame_image_path) and not os.path.exists(candidate_0_path):
            try:
                shutil.copy(frame_image_path, candidate_0_path)
            except Exception:
                pass

        missing_candidate_indices = [
            i
            for i in range(desired_candidate_count)
            if not os.path.exists(os.path.join(candidate_dir, f"candidate_{i}.png"))
        ]

        if missing_candidate_indices:
            print(
                f"🖼️ Starting {frame_type} candidate generation for shot {shot_idx} "
                f"(missing {len(missing_candidate_indices)}/{desired_candidate_count})..."
            )
            available_image_path_and_text_pairs = self._build_character_reference_pairs(
                visible_characters=visible_characters,
                character_portraits_registry=character_portraits_registry,
            )
            if first_shot_ff_path_and_text_pair and os.path.exists(first_shot_ff_path_and_text_pair[0]):
                available_image_path_and_text_pairs.append(first_shot_ff_path_and_text_pair)
            if extra_reference_pairs:
                available_image_path_and_text_pairs.extend(extra_reference_pairs)

            from dramachain_agent.utils.image import extract_script_ref_image_indices, get_script_ref_image_urls
            _ref_indices = extract_script_ref_image_indices(frame_desc)
            if not _ref_indices and visual_desc:
                _ref_indices = extract_script_ref_image_indices(visual_desc)
            if _ref_indices and getattr(self, '_script_ref_images', None):
                for url, desc in get_script_ref_image_urls(_ref_indices, self._script_ref_images):
                    available_image_path_and_text_pairs.append((url, desc))

            selector_output_path = self._get_frame_selector_output_path(shot_idx, frame_type)
            force_reselect = bool(extra_reference_pairs)
            if os.path.exists(selector_output_path) and not force_reselect:
                with open(selector_output_path, 'r', encoding='utf-8') as f:
                    selector_output = json.load(f)
                print(f"🚀 Loaded existing reference image selection and prompt for {frame_type} frame of shot {shot_idx} from {selector_output_path}.")
            else:
                print(f"🔍 Selecting reference images and generating prompt for {frame_type} frame of shot {shot_idx}...")
                selector_output = await self.reference_image_selector.select_reference_images_and_generate_prompt(
                    available_image_path_and_text_pairs=available_image_path_and_text_pairs,
                    frame_description=frame_desc,
                    style=getattr(self, '_style', ''),
                )
                with open(selector_output_path, 'w', encoding='utf-8') as f:
                    json.dump(selector_output, f, ensure_ascii=False, indent=4)
                print(f"☑️ Selected reference images and generated prompt for {frame_type} frame of shot {shot_idx}, saved to {selector_output_path}.")

            reference_image_paths, prompt = self._build_prompt_from_selector_output(selector_output)

            base_params = dict(self.image_inference_params or {})
            base_seed = base_params.get("seed") if isinstance(base_params.get("seed"), int) else None

            async def _gen_frame_candidate(cid):
                cpath = os.path.join(candidate_dir, f"candidate_{cid}.png")
                fmarker = os.path.join(candidate_dir, f"candidate_{cid}_FAILED.txt")
                p = dict(base_params)
                if base_seed is not None:
                    p["seed"] = base_seed + cid
                print(f"🎴 Generating {frame_type} candidate {cid} for shot {shot_idx}...")
                try:
                    img: ImageOutput = await self.image_generator.generate_single_image(
                        prompt=prompt,
                        reference_image_paths=reference_image_paths,
                        **p,
                    )
                    img.save(cpath)
                    try:
                        if os.path.exists(fmarker):
                            os.remove(fmarker)
                    except Exception:
                        pass
                    print(f"☑️ Generated {frame_type} candidate {cid} for shot {shot_idx}, saved to {cpath}.")
                except Exception as e:
                    try:
                        with open(fmarker, "w", encoding="utf-8") as f:
                            f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}]\n")
                            f.write(f"{type(e).__name__}: {e}\n")
                            f.write(traceback.format_exc())
                    except Exception:
                        pass
                    print(f"⚠️ Failed to generate {frame_type} candidate {cid} for shot {shot_idx}: {e}")

            await asyncio.gather(
                *[_gen_frame_candidate(cid) for cid in missing_candidate_indices],
                return_exceptions=True,
            )

        # 应用显式帧选择（如果有），将候选图复制到 {frame_type}.png，供后续视频生成使用
        frame_selection_map = self._load_frame_selection_map()
        self._apply_selected_frame_candidate(
            shot_idx=shot_idx,
            frame_type=frame_type,
            selection_map=frame_selection_map,
        )
        if not os.path.exists(frame_image_path):
            raise FileNotFoundError(f"{frame_type}.png was not created for shot {shot_idx} (no successful candidates).")


        # allow standalone usage (e.g., regenerating a single frame from the Web UI) where frame_events may not be initialized
        try:
            if shot_idx in self.frame_events and frame_type in self.frame_events[shot_idx]:
                self.frame_events[shot_idx][frame_type].set()
        except Exception:
            pass
        return frame_image_path

    async def generate_composite_grid_for_shot(
        self,
        shot_description: ShotDescription,
        characters: List[CharacterInScene],
        character_portraits_registry: Dict[str, Dict[str, Dict[str, str]]],
        first_shot_ff_path_and_text_pair: Optional[Tuple[str, str]] = None,
    ) -> str:
        """
        为启用 internal_cuts 的镜头生成宫格合成图（contact sheet）。

        - 合成图通过 GPT Image 2 一次生成（refimg2v 模式的单张参考图）
        - 同时拷贝为 first_frame.png 以兼容现有 frame_events 检查
        - 失败时**不跨范式兜底**：写 frame_FAILED 标记后抛出，让该 shot 在本范式内如实
          失败（不再回退标准 ff2v，避免 grid2v 空 ff_desc 触发「prompt 不能为空」）

        Returns: 合成图绝对路径
        """
        shot_idx = shot_description.idx
        shot_dir = os.path.join(self.working_dir, "shots", str(shot_idx))
        os.makedirs(shot_dir, exist_ok=True)

        # 收集可见角色的肖像参考（合成图模式：取所有内部节拍中出现的角色）
        all_char_idxs: List[int] = []
        cuts = getattr(shot_description, "internal_cuts", None) or []
        for cut in cuts:
            ids = (
                cut.get("vis_char_idxs", [])
                if isinstance(cut, dict)
                else getattr(cut, "vis_char_idxs", [])
            )
            for cid in ids or []:
                if cid not in all_char_idxs:
                    all_char_idxs.append(cid)

        visible_characters = [
            characters[i] for i in all_char_idxs if 0 <= i < len(characters)
        ]
        # 角色肖像参考：对齐 multiref2v 视频阶段的策略 —— front 必留，其它视图
        # （side/back/...）作为候选交给 LLM 按本 shot 的镜头/动作语义按需裁剪
        # （每角色至多再保留 1 张）。避免无脑塞三视图，挤占模型注意力。
        _char_desc, _char_meta = self._build_character_reference_descriptors(
            visible_characters=visible_characters,
            character_portraits_registry=character_portraits_registry,
        )
        try:
            _char_desc, _char_meta = await self._select_extra_views_for_multiref(
                shot_description=shot_description,
                descriptors=_char_desc,
                meta=_char_meta,
            )
        except Exception as _sve:
            # 裁剪失败（如 LLM 预算不足/超时）时退化为「仅保留 front」，而非保留全部视图：
            # 保留全部会把每角色 front+side+back 都塞进参考图，挤占生图模型注意力、还可能
            # 超 max_reference_images 触发二次 LLM 选择再次失败。front 是身份锚点，足够兜底。
            _front_pairs = [
                d for d, m in zip(_char_desc, _char_meta) if m.get("view") == "front"
            ]
            _front_meta = [m for m in _char_meta if m.get("view") == "front"]
            _char_desc, _char_meta = _front_pairs, _front_meta
            log_warn(
                f"Shot {shot_idx} grid2v 角色视图裁剪失败 "
                f"({type(_sve).__name__}: {_sve}); 退化为仅保留 front 视图"
            )
        ref_pairs: List[Tuple[str, str]] = list(_char_desc)
        if first_shot_ff_path_and_text_pair and os.path.exists(
            first_shot_ff_path_and_text_pair[0]
        ):
            ref_pairs.append(first_shot_ff_path_and_text_pair)

        # 取 video_inference_params.ratio 决定每个格子比例（默认 16:9）
        video_ratio = "16:9"
        try:
            vparams = getattr(self, "video_inference_params", {}) or {}
            if vparams.get("ratio"):
                video_ratio = str(vparams["ratio"])
            elif vparams.get("aspect_ratio"):
                video_ratio = str(vparams["aspect_ratio"])
        except Exception:
            pass

        log_info(
            f"Shot {shot_idx} 启动宫格合成图生成 "
            f"({len(cuts)} cuts, ratio={video_ratio}, refs={len(ref_pairs)})"
        )

        # ── LLM 注入 <<<image_n>>> 锚点到每个 cut 的 visual_desc ──
        # 与 multiref2v 的 _build_anchored_motion_desc 同源；锚点编号 1..N 与
        # 实际喂给 image_generator 的 reference_image_paths 顺序一致：
        #   image_1 = scene（如有）/ 否则 image_1 = 首个 portrait
        #   image_2..N = 其余 portraits
        _scene_image_path = self._resolve_shot_scene_image(shot_description)
        _anchored_descriptors: List[Tuple[str, str]] = []
        if _scene_image_path and os.path.exists(_scene_image_path):
            _anchored_descriptors.append((_scene_image_path, "scene reference"))
        for _p, _desc in ref_pairs:
            if _p and os.path.exists(_p) and _p != _scene_image_path:
                _anchored_descriptors.append((_p, _desc or ""))
        anchored_visual_descs: Dict[int, str] = {}
        try:
            cuts_dict_list = [
                c if isinstance(c, dict) else c.model_dump() for c in cuts
            ]
            anchored_visual_descs = await self._build_anchored_visual_descs(
                cuts=cuts_dict_list,
                reference_image_descriptors=_anchored_descriptors,
            )
            if anchored_visual_descs:
                log_info(
                    f"Shot {shot_idx} grid2v: visual_desc anchored across "
                    f"{len(anchored_visual_descs)}/{len(cuts)} cuts "
                    f"(refs={len(_anchored_descriptors)})"
                )
        except Exception as e:
            log_warn(
                f"Shot {shot_idx} grid2v anchoring failed "
                f"({type(e).__name__}: {e}); 使用原 visual_desc"
            )
            anchored_visual_descs = {}

        # 持久化 anchored_visual_descs 到 shot_description.json
        if anchored_visual_descs:
            try:
                _sd_path = os.path.join(shot_dir, "shot_description.json")
                _sd_payload: Dict = {}
                if os.path.exists(_sd_path):
                    try:
                        with open(_sd_path, "r", encoding="utf-8") as _sdf:
                            _sd_payload = json.load(_sdf) or {}
                    except Exception:
                        _sd_payload = {}
                _sd_payload["_anchored_visual_descs"] = {
                    str(k): v for k, v in anchored_visual_descs.items()
                }
                with open(_sd_path, "w", encoding="utf-8") as _sdf:
                    json.dump(_sd_payload, _sdf, ensure_ascii=False, indent=4)
            except Exception as _pe:
                logging.debug(f"持久化 _anchored_visual_descs 失败: {_pe}")

        try:
            cfg = await self.composite_grid_generator.generate_composite_image(
                shot_idx=shot_idx,
                shot_description=shot_description,
                video_ratio=video_ratio,
                reference_image_path_and_text_pairs=ref_pairs,
                style=getattr(self, "_style", ""),
                working_dir=self.working_dir,
                also_copy_to_first_frame=True,
                scene_image_path=_scene_image_path,
                anchored_visual_descs=anchored_visual_descs or None,
                reference_image_descriptors=_anchored_descriptors,
            )
        except Exception as e:
            log_warn(
                f"Shot {shot_idx} 合成图生成失败: {type(e).__name__}: {e}"
            )
            # 策略【对所有模型统一】：一种生成范式失败时**不跨范式兜底**。
            # grid2v 失败不再回退标准 ff2v —— 旧回退会用 grid2v 恒为空的 ff_desc 拼出
            # 空 prompt，触发「prompt 不能为空」等无效调用并掩盖真因。这里写 frame_FAILED
            # 标记（保留真实失败原因，供失败归因/打标），并抛出让该 shot 在本范式内如实失败。
            # 注：``_composite_grid_fallback_to_standard`` 配置已废弃、此路径不再消费。
            self._write_shot_failed_marker(shot_idx, "frame", e)
            raise

        # 持久化 composite_grid_config 元数据到 shot_description.json（供视频阶段查询）
        try:
            sd_path = os.path.join(shot_dir, "shot_description.json")
            sd_data: Dict = {}
            if os.path.exists(sd_path):
                with open(sd_path, "r", encoding="utf-8") as f:
                    sd_data = json.load(f) or {}
            sd_data["composite_grid_config"] = cfg.model_dump()
            with open(sd_path, "w", encoding="utf-8") as f:
                json.dump(sd_data, f, ensure_ascii=False, indent=4)
        except Exception as e:
            logging.debug(f"持久化 composite_grid_config 失败: {e}")

        # 同步到内存对象（供同进程后续阶段直接使用）
        try:
            shot_description.composite_grid_config = cfg.model_dump()
        except Exception:
            pass

        # 设置 frame_events 信号（合成图同时作为 first_frame）
        try:
            if shot_idx in self.frame_events and "first_frame" in self.frame_events[shot_idx]:
                self.frame_events[shot_idx]["first_frame"].set()
        except Exception:
            pass

        log_ok(
            f"Shot {shot_idx} 合成图就绪: "
            f"{short_path(cfg.composite_image_path or '', self.working_dir)}"
        )
        return cfg.composite_image_path or ""

    async def generate_panel_frames_for_shot(
        self,
        shot_description: ShotDescription,
        characters: List[CharacterInScene],
        character_portraits_registry: Dict[str, Dict[str, Dict[str, str]]],
        first_shot_ff_path_and_text_pair: Optional[Tuple[str, str]] = None,
    ) -> List[str]:
        """
        路线 B (keyframe2v 业务策略)：为含 internal_cuts 的 shot 多次调用 image_generator
        生成 N 张独立关键帧（每个节拍一张）。

        与路线 A (grid2v 业务策略, composite image) 的核心差异：
        - 不调用 GPT Image 2 一次画 contact-sheet
        - 而是对每个 cut 独立调用 image_generator，得到 N 张分立的 png
        - 每张图作为后续视频阶段底层 video_mode=refimg2v 的一个 reference panel；
          Cut N→grid 位置的时序信息由 pipeline 在 prompt 里注入
        - 同时把 panel_0.png 拷贝为 first_frame.png（向后兼容下游路径检查）
        - 把生成的元数据写入 shot_description.json 的 grid_config
          （供后续视频阶段 + 前端关键帧卡片读取，标记 _strategy="keyframe2v"）
        """
        shot_idx = shot_description.idx
        shot_dir = os.path.join(self.working_dir, "shots", str(shot_idx))
        os.makedirs(shot_dir, exist_ok=True)
        panels_dir = os.path.join(shot_dir, "grid_panels")
        os.makedirs(panels_dir, exist_ok=True)

        # 解析 cuts
        cuts_raw = getattr(shot_description, "internal_cuts", None) or []
        try:
            from dramachain_agent.interfaces.internal_cut import InternalCut as _IC
            cuts = [
                _IC.model_validate(c) if isinstance(c, dict) else c
                for c in cuts_raw
            ]
            cuts.sort(key=lambda c: c.cut_idx)
        except Exception as e:
            raise ValueError(f"Shot {shot_idx} internal_cuts 解析失败: {e}")
        if len(cuts) < 2:
            raise ValueError(f"Shot {shot_idx} internal_cuts < 2，无法走 keyframe2v 路径")

        # 路线 B (keyframe2v 业务策略)：N 张独立关键帧分别作为参考输入。N 由 storyboard agent 决定，
        # 应当 ∈ [3, 9]；此处仅做防御性 trim/floor，不改变网格语义。
        # 网格行列只用作 panels_meta 写入与日志展示，**不**强制 2×2/3×3 —
        # 视频生成时是 N 张独立 reference_image，不存在物理拼图。
        video_ratio = "16:9"
        try:
            vparams = getattr(self, "video_inference_params", {}) or {}
            video_ratio = str(vparams.get("ratio") or vparams.get("aspect_ratio") or "16:9")
        except Exception:
            pass
        # 极端兜底：n < 2 上面已报错；n > 9 截到 9
        if len(cuts) > 9:
            log_info(f"Shot {shot_idx} keyframe2v 兜底: cuts={len(cuts)} 超过 9，截到 9")
            cuts = cuts[:9]
        # 路线 B 不再使用 grid 概念：N 张独立关键帧按时间顺序送入 refimg2v。
        # 仅保留 cuts 顺序与 panel_paths 一一对应即可，不需要 grid_rows / grid_cols。

        # 收集可见角色肖像
        all_char_idxs: List[int] = []
        for c in cuts:
            for cid in (c.vis_char_idxs or []):
                if cid not in all_char_idxs:
                    all_char_idxs.append(cid)
        visible_characters = [
            characters[i] for i in all_char_idxs if 0 <= i < len(characters)
        ]
        # 角色肖像参考：与 multiref2v 视频阶段 / grid2v 一致 —— front 必留，
        # 其它视图按本 shot 镜头/动作语义由 LLM 按需裁剪（每角色至多再留 1 张）。
        _char_desc, _char_meta = self._build_character_reference_descriptors(
            visible_characters=visible_characters,
            character_portraits_registry=character_portraits_registry,
        )
        try:
            _char_desc, _char_meta = await self._select_extra_views_for_multiref(
                shot_description=shot_description,
                descriptors=_char_desc,
                meta=_char_meta,
            )
        except Exception as _sve:
            # 裁剪失败（如 LLM 预算不足/超时）时退化为「仅保留 front」，而非保留全部视图：
            # 保留全部会把每角色 front+side+back 都塞进参考图，挤占生图模型注意力、还可能
            # 超 max_reference_images 触发二次 LLM 选择再次失败。front 是身份锚点，足够兜底。
            _front_pairs = [
                d for d, m in zip(_char_desc, _char_meta) if m.get("view") == "front"
            ]
            _front_meta = [m for m in _char_meta if m.get("view") == "front"]
            _char_desc, _char_meta = _front_pairs, _front_meta
            log_warn(
                f"Shot {shot_idx} keyframe2v 角色视图裁剪失败 "
                f"({type(_sve).__name__}: {_sve}); 退化为仅保留 front 视图"
            )
        ref_pairs: List[Tuple[str, str]] = list(_char_desc)
        if first_shot_ff_path_and_text_pair and os.path.exists(
            first_shot_ff_path_and_text_pair[0]
        ):
            ref_pairs.append(first_shot_ff_path_and_text_pair)

        # 单 panel 生成
        # ── 解析场景图（grid 路线下每 shot ≤ 1 个 scene_id）──
        # 在闭包外解析一次，所有 cut 共用同一张 scene 图。
        scene_path = self._resolve_shot_scene_image(shot_description)

        # ── LLM 注入 <<<image_n>>> 锚点（与 grid2v 共用 helper）──
        # 全 shot 一次 LLM 调用，把 N 个 cut 的 visual_desc 都写成 anchored 版本。
        # image_1 = scene（如有）/ 否则 = 首个 portrait；image_2..N = 其余 portraits。
        _anchored_descriptors: List[Tuple[str, str]] = []
        if scene_path and os.path.exists(scene_path):
            _anchored_descriptors.append((scene_path, "scene reference"))
        for _p, _desc in ref_pairs:
            if _p and os.path.exists(_p) and _p != scene_path:
                _anchored_descriptors.append((_p, _desc or ""))
        anchored_visual_descs: Dict[int, str] = {}
        try:
            cuts_dict_list = [
                c if isinstance(c, dict) else c.model_dump() for c in cuts
            ]
            anchored_visual_descs = await self._build_anchored_visual_descs(
                cuts=cuts_dict_list,
                reference_image_descriptors=_anchored_descriptors,
            )
            if anchored_visual_descs:
                log_info(
                    f"Shot {shot_idx} keyframe2v: visual_desc anchored across "
                    f"{len(anchored_visual_descs)}/{len(cuts)} cuts "
                    f"(refs={len(_anchored_descriptors)})"
                )
        except Exception as e:
            log_warn(
                f"Shot {shot_idx} keyframe2v anchoring failed "
                f"({type(e).__name__}: {e}); 使用原 visual_desc"
            )
            anchored_visual_descs = {}
        # 持久化到 shot_description.json
        if anchored_visual_descs:
            try:
                _sd_path = os.path.join(shot_dir, "shot_description.json")
                _sd_payload: Dict = {}
                if os.path.exists(_sd_path):
                    try:
                        with open(_sd_path, "r", encoding="utf-8") as _sdf:
                            _sd_payload = json.load(_sdf) or {}
                    except Exception:
                        _sd_payload = {}
                _sd_payload["_anchored_visual_descs"] = {
                    str(k): v for k, v in anchored_visual_descs.items()
                }
                with open(_sd_path, "w", encoding="utf-8") as _sdf:
                    json.dump(_sd_payload, _sdf, ensure_ascii=False, indent=4)
            except Exception as _pe:
                logging.debug(f"持久化 _anchored_visual_descs 失败: {_pe}")

        async def _gen_one_panel(cut) -> str:
            panel_idx = cut.cut_idx
            panel_path = os.path.join(panels_dir, f"panel_{panel_idx}.png")
            panel_prompt_path = os.path.join(panels_dir, f"panel_{panel_idx}_prompt.json")

            # ── 装配 reference_image_paths：场景 Image1 + 角色 image2..N ──
            ref_paths: List[str] = []
            scene_used = False
            if scene_path and os.path.exists(scene_path):
                ref_paths.append(scene_path)
                scene_used = True
            for p, _ in ref_pairs:
                if p and os.path.exists(p) and p != scene_path:
                    ref_paths.append(p)

            # ── 拼 prompt：reference 列表 + 场景锚定句 + (anchored) visual_desc + 风格 ──
            # 优先使用 anchored_visual_desc（含 <<<image_n>>> 锚点）；fallback 走原文。
            style_text = (getattr(self, "_style", "") or "").strip()
            anchored_vd = anchored_visual_descs.get(int(panel_idx))
            visual_desc_text = (anchored_vd or cut.visual_desc or "").strip()

            prompt_parts: List[str] = []
            # 顶部 reference 列表块（与 multiref2v anchored prompt 风格一致）
            if _anchored_descriptors:
                _ref_lines = [
                    f"This shot uses {len(_anchored_descriptors)} reference image(s):"
                ]
                for _n, (_pp, _lbl) in enumerate(_anchored_descriptors, start=1):
                    _ref_lines.append(f"  <<<image_{_n}>>>: {_lbl or '(no label)'}")
                prompt_parts.append("\n".join(_ref_lines))
            if scene_used:
                prompt_parts.append(
                    "Image1 is the scene where the story happens. "
                    "The other images are used for character reference. "
                    "Keep the style of the generated image consistent with the character and scene image. "
                    "Strictly prohibit any form of text overlays, including speech bubbles, "
                    "dialogue boxes, subtitles, and timestamps within the frame. "
                    "The character must remain identical to the reference (matches reference 100%). "
                    "Maintain the same location, lighting mood, and visual aesthetic as the scene."
                )
            prompt_parts.append(visual_desc_text)
            if style_text:
                prompt_parts.append(f"视觉风格：{style_text}")
            prompt = "\n\n".join(prompt_parts)

            # 缓存命中：图片已存在；如 prompt 文件缺失则按当前逻辑事后回补一份
            # （前端展示分镜关键帧 prompt 用），避免历史任务 / 缓存复用任务前端
            # 看不到 prompt。
            if os.path.exists(panel_path):
                if not os.path.exists(panel_prompt_path):
                    try:
                        from datetime import datetime as _dt
                        with open(panel_prompt_path, "w", encoding="utf-8") as _pf:
                            json.dump({
                                "text_prompt": prompt,
                                "reference_image_paths": list(ref_paths),
                                "scene_anchor_used": scene_used,
                                "scene_image_path": scene_path if scene_used else None,
                                "cut_idx": panel_idx,
                                "ts": _dt.now().isoformat(),
                                "_backfilled_from_cache": True,
                            }, _pf, ensure_ascii=False, indent=2)
                    except Exception as _be:
                        logging.debug(f"panel_{panel_idx}_prompt.json 回补失败: {_be}")
                return panel_path

            # 先落盘 panel-level prompt + 参考图路径（对齐 grid2v 的 composite_grid_prompt.json）：
            # 在调用图像模型**之前**写盘，使得即使生图失败（内容审核 / API 错误）该
            # panel 也保留「最终 prompt + 参考图」，供前端「编辑并重生成」入口复用。
            try:
                from datetime import datetime as _dt
                prompt_record = {
                    "text_prompt": prompt,
                    "reference_image_paths": list(ref_paths),
                    "scene_anchor_used": scene_used,
                    "scene_image_path": scene_path if scene_used else None,
                    "cut_idx": panel_idx,
                    "ts": _dt.now().isoformat(),
                }
                with open(panel_prompt_path, "w", encoding="utf-8") as _pf:
                    json.dump(prompt_record, _pf, ensure_ascii=False, indent=2)
            except Exception as _pe:
                logging.debug(f"panel_{panel_idx}_prompt.json 写入失败: {_pe}")

            base_params = dict(self.image_inference_params or {})
            log_info(
                f"Shot {shot_idx} keyframe2v panel #{panel_idx} 生成中 "
                f"(scene={'yes' if scene_used else 'no'}, refs={len(ref_paths)})"
            )
            img: ImageOutput = await self.image_generator.generate_single_image(
                prompt=prompt,
                reference_image_paths=ref_paths,
                **base_params,
            )
            img.save(panel_path)
            log_ok(
                f"Shot {shot_idx} keyframe2v panel #{panel_idx} → "
                f"{short_path(panel_path, self.working_dir)}"
            )
            return panel_path

        # 并行生成所有 panel
        panel_paths = await asyncio.gather(
            *[_gen_one_panel(c) for c in cuts],
            return_exceptions=False,
        )

        # 把 panel_0.png 拷贝为 first_frame.png（兼容下游 first_frame 路径检查）
        first_panel = panel_paths[0]
        first_frame_path = os.path.join(shot_dir, "first_frame.png")
        try:
            shutil.copy(first_panel, first_frame_path)
        except Exception as e:
            logging.debug(f"copy panel_0 -> first_frame.png 失败: {e}")

        # 构造 grid_config 元数据写入 shot_description.json
        # （供视频阶段 + 前端 keyframe2v 卡片复用）。
        # 路线 B 没有 grid 概念：panels_meta 仅记录每个 panel 对应哪个 cut + 缩略图 prompt，
        # 不带 grid_row / grid_col。
        panels_meta = []
        for cut, ppath in zip(cuts, panel_paths):
            panels_meta.append({
                "cut_idx": cut.cut_idx,
                "shot_idx": shot_idx,
                "frame_type": "first",
                "panel_path": os.path.relpath(ppath, self.working_dir),
                "panel_prompt": cut.visual_desc,
                "duration": cut.duration_hint,
            })
        grid_config = {
            "panels": panels_meta,
            "panel_paths": [
                os.path.relpath(p, self.working_dir) for p in panel_paths
            ],
            "_strategy": "keyframe2v",
        }
        try:
            sd_path = os.path.join(shot_dir, "shot_description.json")
            sd_data: Dict = {}
            if os.path.exists(sd_path):
                with open(sd_path, "r", encoding="utf-8") as f:
                    sd_data = json.load(f) or {}
            sd_data["grid_config"] = grid_config
            with open(sd_path, "w", encoding="utf-8") as f:
                json.dump(sd_data, f, ensure_ascii=False, indent=4)
        except Exception as e:
            logging.debug(f"持久化 grid_config (route A) 失败: {e}")
        try:
            shot_description.grid_config = grid_config
        except Exception:
            pass

        # 设置 frame_events 信号
        try:
            if shot_idx in self.frame_events and "first_frame" in self.frame_events[shot_idx]:
                self.frame_events[shot_idx]["first_frame"].set()
        except Exception:
            pass

        log_ok(
            f"Shot {shot_idx} keyframe2v 面板帧就绪: {len(panel_paths)} panels (按时间顺序)"
        )
        return list(panel_paths)

    async def generate_grouped_last_frame_for_single_shot(
        self,
        shot_description: ShotDescription,
        visible_characters: List[CharacterInScene],
        character_portraits_registry: Dict[str, Dict[str, Dict[str, str]]],
    ) -> str:
        shot_idx = shot_description.idx
        frame_type = "last_frame"
        frame_image_path = os.path.join(self.working_dir, "shots", f"{shot_idx}", f"{frame_type}.png")
        candidate_dir = os.path.join(self.working_dir, "shots", f"{shot_idx}", f"{frame_type}_candidates")
        os.makedirs(candidate_dir, exist_ok=True)

        try:
            desired_candidate_count = max(1, int(getattr(self, "image_candidate_count", 1)))
        except (TypeError, ValueError):
            desired_candidate_count = 1

        first_frame_candidate_ids = [
            candidate_id
            for candidate_id in range(desired_candidate_count)
            if self._resolve_frame_candidate_path(shot_idx, "first_frame", candidate_id)
        ]
        if not first_frame_candidate_ids:
            raise FileNotFoundError(
                f"first_frame candidates are required before grouped last_frame generation for shot {shot_idx}."
            )

        available_portrait_pairs = self._build_character_reference_pairs(
            visible_characters=visible_characters,
            character_portraits_registry=character_portraits_registry,
        )

        from dramachain_agent.utils.image import extract_script_ref_image_indices, get_script_ref_image_urls
        _ref_indices = extract_script_ref_image_indices(shot_description.lf_desc)
        if not _ref_indices:
            _ref_indices = extract_script_ref_image_indices(shot_description.visual_desc)
        if _ref_indices and getattr(self, '_script_ref_images', None):
            for url, desc in get_script_ref_image_urls(_ref_indices, self._script_ref_images):
                available_portrait_pairs.append((url, desc))

        base_params = dict(self.image_inference_params or {})
        base_seed = base_params.get("seed") if isinstance(base_params.get("seed"), int) else None

        async def _gen_last_frame_candidate(candidate_id: int):
            first_frame_candidate_path = self._resolve_frame_candidate_path(shot_idx, "first_frame", candidate_id)
            if not first_frame_candidate_path:
                return

            candidate_path = os.path.join(candidate_dir, f"candidate_{candidate_id}.png")
            failed_marker = os.path.join(candidate_dir, f"candidate_{candidate_id}_FAILED.txt")
            selector_output_path = self._get_frame_selector_output_path(shot_idx, frame_type, candidate_id)
            selector_existed = os.path.exists(selector_output_path)

            if selector_existed:
                with open(selector_output_path, "r", encoding="utf-8") as f:
                    selector_output = json.load(f)
                print(
                    f"🚀 Loaded grouped selector output for {frame_type} candidate {candidate_id} "
                    f"of shot {shot_idx} from {selector_output_path}."
                )
            else:
                print(f"🔍 Selecting reference images and generating prompt for {frame_type} candidate {candidate_id} of shot {shot_idx}...")
                selector_output = await self.reference_image_selector.select_reference_images_and_generate_prompt(
                    available_image_path_and_text_pairs=available_portrait_pairs + [
                        (first_frame_candidate_path, shot_description.ff_desc)
                    ],
                    frame_description=shot_description.lf_desc,
                    style=getattr(self, '_style', ''),
                )
                with open(selector_output_path, "w", encoding="utf-8") as f:
                    json.dump(selector_output, f, ensure_ascii=False, indent=4)
                print(
                    f"☑️ Selected reference images and generated prompt for {frame_type} candidate {candidate_id} "
                    f"of shot {shot_idx}, saved to {selector_output_path}."
                )

            # Old data may already have candidate images generated from a shared first_frame reference.
            # Missing per-candidate selector output is treated as stale and forces regeneration here.
            if os.path.exists(candidate_path) and selector_existed:
                return

            reference_image_paths, prompt = self._build_prompt_from_selector_output(selector_output)
            params = dict(base_params)
            if base_seed is not None:
                params["seed"] = base_seed + 1000000 + candidate_id

            print(f"🎴 Generating grouped {frame_type} candidate {candidate_id} for shot {shot_idx}...")
            try:
                img: ImageOutput = await self.image_generator.generate_single_image(
                    prompt=prompt,
                    reference_image_paths=reference_image_paths,
                    **params,
                )
                img.save(candidate_path)
                try:
                    if os.path.exists(failed_marker):
                        os.remove(failed_marker)
                except Exception:
                    pass
                print(f"☑️ Generated grouped {frame_type} candidate {candidate_id} for shot {shot_idx}, saved to {candidate_path}.")
            except Exception as e:
                try:
                    with open(failed_marker, "w", encoding="utf-8") as f:
                        f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}]\n")
                        f.write(f"{type(e).__name__}: {e}\n")
                        f.write(traceback.format_exc())
                except Exception:
                    pass
                print(f"⚠️ Failed to generate grouped {frame_type} candidate {candidate_id} for shot {shot_idx}: {e}")

        await asyncio.gather(
            *[_gen_last_frame_candidate(candidate_id) for candidate_id in first_frame_candidate_ids],
            return_exceptions=True,
        )

        frame_selection_map = self._load_frame_selection_map()
        self._apply_selected_frame_candidate(
            shot_idx=shot_idx,
            frame_type=frame_type,
            selection_map=frame_selection_map,
        )
        if not os.path.exists(frame_image_path):
            raise FileNotFoundError(f"{frame_type}.png was not created for shot {shot_idx} (no successful grouped candidates).")

        try:
            if shot_idx in self.frame_events and frame_type in self.frame_events[shot_idx]:
                self.frame_events[shot_idx][frame_type].set()
        except Exception:
            pass
        return frame_image_path

    async def generate_grouped_frames_for_single_shot(
        self,
        shot_description: ShotDescription,
        first_shot_ff_path_and_text_pair: Tuple[str, str],
        characters: List[CharacterInScene],
        character_portraits_registry: Dict[str, Dict[str, Dict[str, str]]],
    ) -> None:
        await self.generate_frame_for_single_shot(
            shot_idx=shot_description.idx,
            frame_type="first_frame",
            first_shot_ff_path_and_text_pair=first_shot_ff_path_and_text_pair,
            frame_desc=shot_description.ff_desc,
            visual_desc=shot_description.visual_desc,
            visible_characters=[characters[idx] for idx in shot_description.ff_vis_char_idxs],
            character_portraits_registry=character_portraits_registry,
        )
        if self._shot_requires_last_frame(shot_description):
            await self.generate_grouped_last_frame_for_single_shot(
                shot_description=shot_description,
                visible_characters=[characters[idx] for idx in shot_description.lf_vis_char_idxs],
                character_portraits_registry=character_portraits_registry,
            )

    async def regenerate_frames_for_single_shot(
        self,
        shot_description: ShotDescription,
        characters: List[CharacterInScene],
        character_portraits_registry: Dict[str, Dict[str, Dict[str, str]]],
        extra_reference_pairs: Optional[List[Tuple[str, str]]] = None,
    ) -> None:
        """自适应迭代专用：重新生成单个 shot 的首帧（及尾帧）。

        自动查找该 shot 所属 camera 的第一个 shot 首帧作为参考。
        extra_reference_pairs: 额外参考图列表 [(path, description), ...]，
            用于跨镜头一致性修复时注入 anchor 帧作为参考。

        若 shot 启用 internal_cuts（宫格合成图模式），则改为重新生成合成图，
        而非走标准 ff/lf 帧生成。
        """
        shot_idx = shot_description.idx

        # ── 多宫格模式：按 strategy 分发 ──
        if self._has_internal_cuts(shot_description):
            shot_dir = os.path.join(self.working_dir, "shots", str(shot_idx))
            # 删除旧产物，强制重新生成
            for stale in ("composite_grid.png", "first_frame.png"):
                p = os.path.join(shot_dir, stale)
                if os.path.exists(p):
                    try:
                        os.remove(p)
                    except Exception:
                        pass
            panels_dir = os.path.join(shot_dir, "grid_panels")
            if os.path.isdir(panels_dir):
                try:
                    shutil.rmtree(panels_dir)
                except Exception:
                    pass
            # 重置 frame_events
            try:
                if shot_idx in self.frame_events:
                    self.frame_events[shot_idx]["first_frame"] = asyncio.Event()
                    if "last_frame" in self.frame_events[shot_idx]:
                        self.frame_events[shot_idx]["last_frame"] = asyncio.Event()
            except Exception:
                pass
            _strategy = getattr(self, "_multi_panel_strategy", "grid2v")
            if _strategy == "keyframe2v":
                await self.generate_panel_frames_for_shot(
                    shot_description=shot_description,
                    characters=characters,
                    character_portraits_registry=character_portraits_registry,
                    first_shot_ff_path_and_text_pair=None,
                )
            else:
                await self.generate_composite_grid_for_shot(
                    shot_description=shot_description,
                    characters=characters,
                    character_portraits_registry=character_portraits_registry,
                    first_shot_ff_path_and_text_pair=None,
                )
            return

        camera_tree_path = os.path.join(self.working_dir, "camera_tree.json")
        first_shot_ff_path = None
        first_shot_ff_desc = ""

        if os.path.exists(camera_tree_path):
            with open(camera_tree_path, "r", encoding="utf-8") as f:
                cameras = json.load(f)
            for cam in cameras:
                if shot_idx in cam.get("active_shot_idxs", []):
                    first_shot_idx = cam["active_shot_idxs"][0]
                    first_shot_ff_path = os.path.join(
                        self.working_dir, "shots", str(first_shot_idx), "first_frame.png",
                    )
                    sd_path = os.path.join(
                        self.working_dir, "shots", str(first_shot_idx), "shot_description.json",
                    )
                    if os.path.exists(sd_path):
                        with open(sd_path, "r", encoding="utf-8") as f:
                            first_shot_ff_desc = json.load(f).get("ff_desc", "")
                    break

        if not first_shot_ff_path or not os.path.exists(first_shot_ff_path):
            candidate_ff = os.path.join(
                self.working_dir, "shots", str(shot_idx), "first_frame.png",
            )
            if os.path.exists(candidate_ff):
                first_shot_ff_path = candidate_ff
                first_shot_ff_desc = shot_description.ff_desc
            else:
                first_shot_ff_path = None

        pair = (first_shot_ff_path, first_shot_ff_desc) if first_shot_ff_path else None

        await self.generate_frame_for_single_shot(
            shot_idx=shot_idx,
            frame_type="first_frame",
            first_shot_ff_path_and_text_pair=pair,
            frame_desc=shot_description.ff_desc,
            visual_desc=shot_description.visual_desc,
            visible_characters=[characters[idx] for idx in shot_description.ff_vis_char_idxs],
            character_portraits_registry=character_portraits_registry,
            extra_reference_pairs=extra_reference_pairs,
        )

        if self._shot_requires_last_frame(shot_description):
            await self.generate_grouped_last_frame_for_single_shot(
                shot_description=shot_description,
                visible_characters=[characters[idx] for idx in shot_description.lf_vis_char_idxs],
                character_portraits_registry=character_portraits_registry,
            )

    async def construct_camera_tree(
        self,
        shot_descriptions: List[ShotDescription],
        *,
        infer_tree: bool = True,
    ):
        """构建摄像机分组 / 树。

        ``infer_tree=True``（standard / smartref）：按 cam_idx 分组后再调 LLM 推断
        机位父子关系（parent_cam_idx / parent_shot_idx / missing_info）。
        ``infer_tree=False``（grid2v / keyframe2v / multiref2v）：仅做 cam_idx 机位
        分组，跳过 LLM 父子推断（parent_* 全 None）。这些模式不消费父子边，但
        grid / keyframe 的帧阶段仍需要机位分组（active_shot_idxs）。
        """
        camera_tree_path = os.path.join(self.working_dir, "camera_tree.json")

        if os.path.exists(camera_tree_path):
            with open(camera_tree_path, "r", encoding="utf-8") as f:
                camera_tree = json.load(f)
            camera_tree = [Camera.model_validate(camera) for camera in camera_tree]
            # "父序号 < 子序号"约束**仅对 smartref**生效：smartref 用摄像机树父节点
            # 决定继承父镜、视频阶段需父先生成。标准模式按覆盖关系选父（允许后序号
            # 的更广镜头作父），不修复。resume 时若是 smartref 旧产物含非法父边，
            # 一并修复并回写。
            if getattr(self, "_smartref_enabled", False) and self._enforce_camera_parent_ordering(camera_tree):
                try:
                    with open(camera_tree_path, "w", encoding="utf-8") as f:
                        json.dump([c.model_dump() for c in camera_tree], f, ensure_ascii=False, indent=4)
                except OSError:
                    pass
            print(f"🚀 Loaded {len(camera_tree)} cameras from existing file.")
            return camera_tree

        cameras: List[Camera] = []
        cam_by_idx: Dict[int, Camera] = {}
        for shot_description in shot_descriptions:
            cam = cam_by_idx.get(shot_description.cam_idx)
            if cam is None:
                cam = Camera(idx=shot_description.cam_idx, active_shot_idxs=[shot_description.idx])
                cameras.append(cam)
                cam_by_idx[shot_description.cam_idx] = cam
            else:
                cam.active_shot_idxs.append(shot_description.idx)

        if not infer_tree:
            # 仅分组，跳过 LLM 父子推断。仍落盘供帧阶段 resume + 前端展示使用。
            with open(camera_tree_path, "w", encoding="utf-8") as f:
                json.dump([camera.model_dump() for camera in cameras], f, ensure_ascii=False, indent=4)
            print(f"✅ Grouped {len(cameras)} cameras (skipped tree inference) and saved to {camera_tree_path}.")
            return cameras

        # "父序号 < 子序号"约束仅对 smartref 生效：提示侧追加强约束 + 生成后确定性
        # 兜底修复（非法父边降级为根）。标准模式按覆盖关系自由选父，不加约束/不修复。
        _strict = getattr(self, "_smartref_enabled", False)
        camera_tree = await self.camera_image_generator.construct_camera_tree(
            cameras=cameras,
            shot_descs=shot_descriptions,
            strict_parent_ordering=_strict,
        )
        if _strict:
            self._enforce_camera_parent_ordering(camera_tree)
        with open(camera_tree_path, "w", encoding="utf-8") as f:
            json.dump([camera.model_dump() for camera in camera_tree], f, ensure_ascii=False, indent=4)
        print(f"✅ Constructed camera tree and saved to {camera_tree_path}.")
        return camera_tree

    @staticmethod
    def _enforce_camera_parent_ordering(cameras: List["Camera"]) -> bool:
        """强制摄像机树满足"父节点序号 < 子节点序号"，非法父边降级为根节点。

        **仅在 smartref 模式调用**（由 construct_camera_tree 内按 _smartref_enabled 门控）。
        标准模式不调用本修复——标准模式按覆盖关系选父，允许后序号的更广镜头作父。

        为什么 smartref 需要：smartref 用摄像机树父节点决定"继承父镜"，视频阶段按树
        拓扑分波（父 clip 先生成 → 抽段末帧 → 子 clip 选继承帧）。若出现"序号大的作为
        序号小的父节点"（如 CAMERA_2 作 CAMERA_1 的父、shot 5 作 shot 4 的父），既违反
        时序语义，也可能在并发调度里形成等待环/死锁。LLM 偶有违例，这里做确定性修复：
        把非法父边整体置 None（该机位成为独立根，不做继承），同时清空仅在有父时才有
        意义的 missing_info / is_parent_fully_covers_child。

        判定：父 cam_idx ≥ 子 cam_idx，或父 shot_idx ≥ 子机位首个 shot_idx，或父机位
        首个 shot_idx ≥ 子机位首个 shot_idx —— 任一成立即视为非法。

        Returns: 是否发生了修复（供调用方决定是否回写文件）。
        """
        cam_by_idx = {c.idx: c for c in cameras}
        changed = False
        for cam in cameras:
            if getattr(cam, "parent_cam_idx", None) is None and getattr(cam, "parent_shot_idx", None) is None:
                continue
            child_first = min(cam.active_shot_idxs) if cam.active_shot_idxs else cam.idx
            parent_cam = cam_by_idx.get(cam.parent_cam_idx) if cam.parent_cam_idx is not None else None
            parent_first = (
                min(parent_cam.active_shot_idxs)
                if (parent_cam and parent_cam.active_shot_idxs)
                else cam.parent_shot_idx
            )
            invalid = (
                (cam.parent_cam_idx is not None and cam.parent_cam_idx >= cam.idx)
                or (cam.parent_shot_idx is not None and cam.parent_shot_idx >= child_first)
                or (parent_first is not None and parent_first >= child_first)
            )
            if invalid:
                logging.warning(
                    f"camera_tree: CAM {cam.idx}(首 shot {child_first}) 的父节点 "
                    f"(parent_cam={cam.parent_cam_idx}, parent_shot={cam.parent_shot_idx}) "
                    "序号不小于子节点，违反「父序号 < 子序号」约束 → 降级为根节点（无转场继承）。"
                )
                cam.parent_cam_idx = None
                cam.parent_shot_idx = None
                cam.is_parent_fully_covers_child = None
                cam.missing_info = None
                changed = True
        return changed

    # ─────────────────────────────────────────────────────────────────
    # smartref2v — 继承帧选择（继承父 = 摄像机树父节点）
    # ─────────────────────────────────────────────────────────────────

    def _resolve_parent_video_for_inherit(self, parent_idx: int) -> Optional[str]:
        """找父 shot 可用的视频（优先 canonical video.mp4，其次首个成功候选）。"""
        shot_dir = os.path.join(self.working_dir, "shots", str(parent_idx))
        canonical = os.path.join(shot_dir, "video.mp4")
        if os.path.exists(canonical) and os.path.getsize(canonical) > 0:
            return canonical
        cand_dir = os.path.join(shot_dir, "video_candidates")
        if os.path.isdir(cand_dir):
            for i in range(max(1, getattr(self, "video_candidate_count", 1))):
                cpath = os.path.join(cand_dir, f"video_{i}.mp4")
                fmarker = os.path.join(cand_dir, f"video_{i}_FAILED.txt")
                if os.path.exists(cpath) and os.path.getsize(cpath) > 0 and not os.path.exists(fmarker):
                    return cpath
        return None

    async def _select_continuation_frame(
        self,
        shot_description: ShotDescription,
        candidates: List[dict],
        inherit_intent: str,
        parent_idx: Optional[int] = None,
    ) -> Optional[dict]:
        """让 VLM 从父 clip 的多个"段末帧"里选下一镜应承接的那一帧，并给指引。

        Returns: {"path": str, "guidance": str} 或 None（VLM 不可用/拒绝继承/失败）。

        无论继承与否，都会把 VLM 的完整判断（should_inherit / chosen_index /
        reason / guidance + 候选列表）落盘到 ``<候选目录>/_continuation_choice.json``，
        便于事后排查"为什么继承/为什么拒绝"。
        """
        vlm = getattr(self, "_smartref_vlm_client", None)
        if vlm is None or not candidates:
            return None

        # 决策记录落盘 helper：写到候选帧所在目录（shots/<idx>/inherit_candidates/）。
        def _persist_choice(decision: dict):
            try:
                _dir = os.path.dirname(candidates[0].get("path", "")) if candidates else ""
                if not _dir:
                    return
                rec = {
                    "shot_idx": shot_description.idx,
                    "parent_shot_idx": parent_idx,
                    "candidates": [
                        {"segment_idx": c.get("segment_idx", i),
                         "time": c.get("time"),
                         "path": os.path.relpath(c.get("path", ""), self.working_dir)}
                        for i, c in enumerate(candidates)
                    ],
                    "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    **decision,
                }
                with open(os.path.join(_dir, "_continuation_choice.json"), "w", encoding="utf-8") as f:
                    json.dump(rec, f, ensure_ascii=False, indent=2)
            except Exception as _pe:
                log_warn(f"Shot {shot_description.idx} smartref: 决策记录落盘失败 ({type(_pe).__name__}: {_pe})")

        from pydantic import BaseModel as _BM, Field as _F
        from dramachain_agent.utils.structured_output import build_schema_instruction as _bsi

        class _ContChoice(_BM):
            should_inherit: bool = _F(
                description=(
                    "True if ONE of the candidate end-frames is a good visual "
                    "starting point for the next shot (camera/scene continues). "
                    "False if none fit (e.g. the next shot is a different setup) — "
                    "then the pipeline falls back to scene reference images."
                )
            )
            chosen_index: Optional[int] = _F(
                default=None,
                description=(
                    "The 0-based index (image_k → k-1) of the chosen candidate "
                    "end-frame. Required when should_inherit is true; null otherwise."
                ),
            )
            guidance: str = _F(
                default="",
                description=(
                    "One or two sentences, in the SAME language as the shot text, "
                    "telling the video model how to continue from the chosen frame: "
                    "what composition/background to keep and what changes for this "
                    "shot. Empty when should_inherit is false."
                ),
            )
            reason: str = _F(
                default="",
                description=(
                    "REQUIRED in ALL cases (whether should_inherit is true or false). "
                    "One or two sentences, in the SAME language as the shot text, "
                    "explaining WHY you decided to inherit (and why that specific "
                    "frame) OR why none of the candidate end-frames is a suitable "
                    "visual continuation for the next shot."
                ),
            )

        n = len(candidates)
        cand_lines = []
        for i, c in enumerate(candidates):
            _kind = c.get("kind", "segment_end")
            if _kind == "first":
                _desc = "the FIRST frame (opening composition) of the previous clip"
            elif _kind == "last":
                _desc = "the LAST frame (closing composition) of the previous clip"
            else:
                _desc = f"end-frame of internal segment #{c.get('segment_idx', i)} of the previous clip"
            cand_lines.append(f"  image_{i + 1}: {_desc}")
        cand_block = "\n".join(cand_lines)

        visual = (shot_description.visual_desc or "").strip()
        motion = (shot_description.motion_desc or "").strip()
        intent = (inherit_intent or "").strip()
        format_instructions = _bsi(_ContChoice)

        text = (
            "[Role]\n"
            "You are a film editor choosing the continuity hand-off frame between two "
            "consecutive shots.\n\n"
            "[Context]\n"
            "The previous clip (which may contain several internal cuts) ends in one of "
            f"the {n} candidate end-frames provided as images (image_1..image_{n}). Each "
            "is the stable last frame of one internal segment:\n"
            f"{cand_block}\n\n"
            "The NEXT shot to be generated is described as:\n"
            f"  visual: {visual}\n"
            f"  motion: {motion}\n"
            f"  intended hand-off: {intent or '(none provided)'}\n\n"
            "[Task]\n"
            "Pick the ONE candidate end-frame the next shot should visually continue "
            "from (the frame whose composition/scene best matches where the next shot "
            "begins). If none is a good continuation, set should_inherit=false. "
            "ALWAYS fill `reason` explaining your decision (why inherit / why not).\n\n"
            "[Output]\n"
            f"{format_instructions}"
        )

        image_paths = [c["path"] for c in candidates]
        try:
            resp: _ContChoice = await vlm.chat(
                text=text,
                images=image_paths,
                response_format=_ContChoice,
                reset=True,
            )
        except Exception as e:
            log_warn(
                f"Shot {shot_description.idx} smartref: VLM 选帧失败 "
                f"({type(e).__name__}: {e})；降级回 scene 图兜底"
            )
            _persist_choice({"outcome": "vlm_error", "error": f"{type(e).__name__}: {e}",
                             "should_inherit": None, "chosen_index": None,
                             "chosen_path": None, "guidance": "", "reason": ""})
            return None

        _reason = (getattr(resp, "reason", "") or "").strip() if resp else ""
        _guidance = (getattr(resp, "guidance", "") or "").strip() if resp else ""

        if not resp or not resp.should_inherit:
            log_info(
                f"Shot {shot_description.idx} smartref: VLM 判定不继承父 clip 末帧；"
                f"降级回 scene 图兜底（理由：{_reason or '未给出'}）"
            )
            _persist_choice({"outcome": "declined", "should_inherit": False,
                             "chosen_index": None, "chosen_path": None,
                             "guidance": "", "reason": _reason})
            return None
        ci = resp.chosen_index
        if ci is None or not (0 <= int(ci) < n):
            log_warn(
                f"Shot {shot_description.idx} smartref: VLM chosen_index={ci} 非法；"
                "降级回 scene 图兜底"
            )
            _persist_choice({"outcome": "invalid_index", "should_inherit": True,
                             "chosen_index": ci, "chosen_path": None,
                             "guidance": _guidance, "reason": _reason})
            return None
        chosen = candidates[int(ci)]
        _persist_choice({"outcome": "inherited", "should_inherit": True,
                         "chosen_index": int(ci),
                         "chosen_path": os.path.relpath(chosen["path"], self.working_dir),
                         "guidance": _guidance, "reason": _reason})
        return {"path": chosen["path"], "guidance": _guidance}

    async def _prepare_smartref_continuation_ref(
        self,
        shot_description: ShotDescription,
        parent_idx: Optional[int],
    ) -> Optional[dict]:
        """为某个 shot 准备继承帧：定位父视频 → 切段末帧 → VLM 选帧 + 指引。

        ``parent_idx`` 来自**摄像机树的父节点**（该 shot 所属机位的 parent_shot_idx）。
        任一环节缺失/失败 → 返回 None（该 shot 降级为普通 multiref：scene 图兜底）。
        """
        if parent_idx is None:
            return None
        # 无 VLM 时继承帧无法选取，直接降级（不浪费时间抽段末帧）。
        if getattr(self, "_smartref_vlm_client", None) is None:
            return None

        parent_video = self._resolve_parent_video_for_inherit(int(parent_idx))
        if not parent_video:
            log_info(
                f"Shot {shot_description.idx} smartref: 父 shot {parent_idx} 无可用视频；"
                "降级回 scene 图兜底"
            )
            return None

        out_dir = os.path.join(self.working_dir, "shots", str(shot_description.idx), "inherit_candidates")
        try:
            candidates = self.camera_image_generator.extract_segment_end_frames(
                video_path=parent_video,
                output_dir=out_dir,
            )
        except Exception as e:
            log_warn(
                f"Shot {shot_description.idx} smartref: 切分父 clip 末帧失败 "
                f"({type(e).__name__}: {e})；降级回 scene 图兜底"
            )
            return None
        if not candidates:
            return None

        chosen = await self._select_continuation_frame(
            shot_description=shot_description,
            candidates=candidates,
            inherit_intent="",  # 摄像机树父，无单独 LLM 给出的 inherit_intent
            parent_idx=int(parent_idx),
        )
        if not chosen:
            return None
        chosen["parent_shot_idx"] = int(parent_idx)
        log_ok(
            f"Shot {shot_description.idx} smartref: 选定继承帧 "
            f"{short_path(chosen['path'], self.working_dir)}（继承自 shot {parent_idx}）"
        )
        return chosen

    def _load_camera_parent_by_shot(self) -> Dict[int, Optional[int]]:
        """从 camera_tree.json 推导每个 shot 的继承父 shot。

        继承父 = 该 shot 所属机位的 ``parent_shot_idx``（摄像机树父节点）。根机位
        （parent_shot_idx=None）下的 shot 不继承。``_enforce_camera_parent_ordering``
        已保证父 shot 严格早于子机位首 shot，故视频阶段拓扑调度不会死锁/成环。
        """
        path = os.path.join(self.working_dir, "camera_tree.json")
        mapping: Dict[int, Optional[int]] = {}
        try:
            with open(path, "r", encoding="utf-8") as f:
                cams = json.load(f)
        except (OSError, ValueError):
            return mapping
        for cam in cams or []:
            if not isinstance(cam, dict):
                continue
            p = cam.get("parent_shot_idx")
            for sidx in (cam.get("active_shot_idxs") or []):
                try:
                    mapping[int(sidx)] = (int(p) if p is not None else None)
                except (TypeError, ValueError):
                    continue
        return mapping

    async def _run_smartref_video_stage(
        self,
        shot_descriptions: List[ShotDescription],
    ) -> None:
        """smartref 视频阶段：按**摄像机树**事件驱动拓扑分波调度。

        - 每个 shot 的继承父 = 其所属机位的 camera_tree.parent_shot_idx。
        - 根机位下的 shot（无父）立即并发。
        - 有父的 shot 先 await 父 shot 视频完成事件，再据父视频段末帧选继承帧、
          注入 bundle，最后生成自身视频。父必为更早 shot（_enforce_camera_parent_ordering
          已保证），故不会死锁/成环；摄像机树分叉时多个子 shot 可并行。
        - 父视频失败也会 set 事件（finally），子 shot 不会永久阻塞；继承帧准备失败
          时该 shot 自动降级为普通 multiref（scene 图兜底）。
        """
        parent_by_shot = self._load_camera_parent_by_shot()
        self._smartref_video_events = {sd.idx: asyncio.Event() for sd in shot_descriptions}
        self._smartref_continuation_ref = {}
        events = self._smartref_video_events

        async def _run_one(sd: ShotDescription):
            try:
                # 续跑保留：已有可用视频则跳过继承帧准备 + 视频生成（事件仍在 finally
                # 中置位，保证依赖本 shot 的后续继承 shot 不被阻塞）。
                if getattr(self, "_resume_keep_existing", False) and \
                        self._shot_has_usable_video_local(sd.idx):
                    log_info(f"续跑：Shot {sd.idx} 已有可用视频，跳过 smartref 继承帧准备与视频生成")
                    return
                parent_idx = parent_by_shot.get(sd.idx)
                if parent_idx is not None and parent_idx in events:
                    # 等父 clip 生成完毕，再据其末帧选继承参考
                    await events[parent_idx].wait()
                    try:
                        cont = await self._prepare_smartref_continuation_ref(sd, parent_idx)
                        if cont:
                            self._smartref_continuation_ref[sd.idx] = cont
                    except Exception as e:
                        log_warn(
                            f"Shot {sd.idx} smartref: 继承帧准备异常 "
                            f"({type(e).__name__}: {e})；降级回 scene 图兜底"
                        )
                await self._safe_generate_video_for_shot(shot_description=sd)
            finally:
                ev = events.get(sd.idx)
                if ev is not None:
                    ev.set()

        await asyncio.gather(
            *[_run_one(sd) for sd in shot_descriptions],
            return_exceptions=True,
        )



    async def extract_characters(
        self,
        script: str,
        reference_images: Optional[List] = None,
    ):
        save_path = os.path.join(self.working_dir, "characters.json")

        if os.path.exists(save_path):
            with open(save_path, "r", encoding="utf-8") as f:
                characters = json.load(f)

            # Multi-episode inheritance: characters.json may contain inherited
            # characters (marked _inherited=true). We need to run LLM extraction
            # to discover NEW characters in this episode's script, while keeping
            # inherited ones untouched.
            has_inherited = any(
                isinstance(c, dict) and c.get("_inherited")
                for c in characters
            )
            if has_inherited:
                inherited_names = {
                    c.get("identifier_in_scene", "") for c in characters
                    if isinstance(c, dict) and c.get("_inherited")
                }
                # Build a hint for the LLM so it knows which characters already
                # exist and won't re-extract them under different names/aliases.
                inherited_hint_lines = []
                for c in characters:
                    if isinstance(c, dict) and c.get("_inherited"):
                        name = c.get("identifier_in_scene", "")
                        sf = (c.get("static_features") or "")[:200]
                        inherited_hint_lines.append(f"  - {name}：{sf}")
                inherited_hint = "\n".join(inherited_hint_lines)
                # Prepend instruction to the script so character_extractor sees it
                _hint_header = (
                    "【重要提示 — 已有角色列表】\n"
                    "以下角色已从上一集继承，无论剧本中用什么称呼"
                    "（别名/代词/职位称呼如'皇帝''陛下'等），"
                    "只要指的是同一人就不要重新提取。"
                    "只提取下方列表中确实不存在的全新角色。\n"
                )
                extraction_script = (
                    _hint_header
                    + inherited_hint + "\n"
                    + "—— 以下是本集剧本，请仅提取上述列表中没有的新角色 ——\n\n"
                    + script
                )

                print(f"🔗 {len(inherited_names)} 个继承角色已就位，正在检查本集是否有新增角色...")
                try:
                    new_chars = await self.character_extractor.extract_characters(extraction_script, reference_images=reference_images)
                    max_idx = max((c.get("idx", 0) for c in characters), default=-1)
                    added = 0
                    for nc in new_chars:
                        if nc.identifier_in_scene not in inherited_names:
                            max_idx += 1
                            nc_dict = nc.model_dump()
                            nc_dict["idx"] = max_idx
                            characters.append(nc_dict)
                            added += 1
                    if added:
                        print(f"✅ 发现 {added} 个本集新增角色，追加到角色列表（共 {len(characters)} 个）")
                    else:
                        print(f"✅ 本集无新增角色（沿用 {len(inherited_names)} 个继承角色）")
                except Exception as e:
                    logging.warning(f"增量角色提取失败（不阻断，沿用继承角色）：{e}")
                # Remove _inherited markers — no longer needed downstream
                for c in characters:
                    if isinstance(c, dict):
                        c.pop("_inherited", None)
                # Persist merged result
                with open(save_path, "w", encoding="utf-8") as f:
                    json.dump(characters, f, ensure_ascii=False, indent=4)

            characters = [CharacterInScene.model_validate(character) for character in characters]
            characters = self._normalize_unique_characters(characters, persist_path=save_path)
            print(f"🚀 Loaded {len(characters)} characters from existing file.")
        else:
            characters = await self.character_extractor.extract_characters(script, reference_images=reference_images)
            characters = self._normalize_unique_characters(characters)
            with open(save_path, "w", encoding="utf-8") as f:
                json.dump([character.model_dump() for character in characters], f, ensure_ascii=False, indent=4)
            print(f"✅ Extracted {len(characters)} characters from script and saved to {save_path}.")

        # 复用/继承兜底：旧集 characters.json 没有 voice_style 字段，继承后为空；
        # 这里对所有可见但缺 voice_style 的角色补齐音色，并回写 characters.json。
        characters = await self._backfill_missing_voice_styles(characters, save_path)

        # 同样兜底 speaker_alias（稳定代称）：复用/继承角色或 speaker_alias 上线前
        # 生成的 characters.json 缺该字段。补齐后所有 [Speaker] 行与 voicestyle 代称
        # 才能跨 shot 统一，避免随场景漂移（抓痕/泪痕等瞬时状态）。
        characters = await self._backfill_missing_speaker_aliases(characters, save_path)

        for character in characters:
            self.character_portrait_events[character.idx] = asyncio.Event()

        return characters

    async def _backfill_missing_voice_styles(
        self,
        characters: List[CharacterInScene],
        save_path: str,
    ) -> List[CharacterInScene]:
        """对可见但缺 ``voice_style`` 的角色补齐音色（一次 LLM 调用），并回写盘。

        失败时不阻断主流程，原样返回（缺 voice_style 的角色在 video prompt 里
        只是不出现在 Voice Style 段，安全降级）。
        """
        try:
            missing = [
                c for c in characters
                if getattr(c, "is_visible", True) and not (getattr(c, "voice_style", "") or "").strip()
            ]
            if not missing:
                return characters
            log_info(f"🎙️ {len(missing)} 个角色缺少 voice_style（多为复用/继承角色），正在补齐...")
            mapping = await self.character_extractor.generate_voice_styles(characters)
            if not mapping:
                return characters
            updated: List[CharacterInScene] = []
            changed = 0
            for c in characters:
                vs = mapping.get(c.identifier_in_scene)
                if vs and not (getattr(c, "voice_style", "") or "").strip():
                    c = c.model_copy(update={"voice_style": vs})
                    changed += 1
                updated.append(c)
            if changed:
                try:
                    with open(save_path, "w", encoding="utf-8") as f:
                        json.dump([c.model_dump() for c in updated], f, ensure_ascii=False, indent=4)
                except Exception as e:
                    log_warn(f"回写补齐后的 voice_style 到 characters.json 失败: {e}")
                # 失效 speaker-normalize 缓存，让后续 video prompt 读到新 voice_style
                if hasattr(self, "_cached_characters_for_speaker"):
                    self._cached_characters_for_speaker = "_unset"
                log_ok(f"☑️ 已为 {changed} 个角色补齐 voice_style")
            return updated
        except Exception as e:
            log_warn(f"voice_style 补齐失败（不阻断）：{type(e).__name__}: {e}")
            return characters

    async def _backfill_missing_speaker_aliases(
        self,
        characters: List[CharacterInScene],
        save_path: str,
    ) -> List[CharacterInScene]:
        """对可见但缺 ``speaker_alias`` 的角色补齐稳定代称（一次 LLM 调用），并回写盘。

        失败时不阻断主流程，原样返回（缺 speaker_alias 的角色在 video prompt 装配时
        会回退到 static_features 截断式 canonical，安全降级）。
        """
        try:
            missing = [
                c for c in characters
                if getattr(c, "is_visible", True) and not (getattr(c, "speaker_alias", "") or "").strip()
            ]
            if not missing:
                return characters
            log_info(f"🪪 {len(missing)} 个角色缺少 speaker_alias（多为复用/继承角色），正在补齐...")
            mapping = await self.character_extractor.generate_speaker_aliases(characters)
            if not mapping:
                return characters
            updated: List[CharacterInScene] = []
            changed = 0
            for c in characters:
                alias = mapping.get(c.identifier_in_scene)
                if alias and not (getattr(c, "speaker_alias", "") or "").strip():
                    c = c.model_copy(update={"speaker_alias": alias})
                    changed += 1
                updated.append(c)
            if changed:
                try:
                    with open(save_path, "w", encoding="utf-8") as f:
                        json.dump([c.model_dump() for c in updated], f, ensure_ascii=False, indent=4)
                except Exception as e:
                    log_warn(f"回写补齐后的 speaker_alias 到 characters.json 失败: {e}")
                # 失效 speaker-normalize 缓存，让后续 video prompt 读到新 speaker_alias
                if hasattr(self, "_cached_characters_for_speaker"):
                    self._cached_characters_for_speaker = "_unset"
                log_ok(f"☑️ 已为 {changed} 个角色补齐 speaker_alias")
            return updated
        except Exception as e:
            log_warn(f"speaker_alias 补齐失败（不阻断）：{type(e).__name__}: {e}")
            return characters

    def _normalize_unique_characters(
        self,
        characters: List[CharacterInScene],
        persist_path: Optional[str] = None,
    ) -> List[CharacterInScene]:
        """Enforce unique ``identifier_in_scene`` and contiguous ``idx`` 0..N-1.

        When an LLM returns duplicate identifiers (e.g., two entries both named
        "林夏" for different ages / life stages), downstream stages that key by
        identifier — portrait directories, portrait registry, visible-character
        lookups — would collide, causing file overwrites and prompt/image
        mismatches. Rename each duplicate by appending ``_v2`` / ``_v3`` / … so
        every entry becomes uniquely addressable while preserving its features.
        """
        used_identifiers: set = set()
        normalized: List[CharacterInScene] = []
        rewrites: List[tuple] = []
        for new_idx, character in enumerate(characters):
            original = character.identifier_in_scene
            new_id = original
            if new_id in used_identifiers:
                suffix_n = 2
                while f"{original}_v{suffix_n}" in used_identifiers:
                    suffix_n += 1
                new_id = f"{original}_v{suffix_n}"
                rewrites.append((original, new_id))
            used_identifiers.add(new_id)
            updates: Dict = {"idx": new_idx}
            if new_id != original:
                updates["identifier_in_scene"] = new_id
            if updates != {"idx": character.idx}:
                character = character.model_copy(update=updates)
            normalized.append(character)

        if rewrites:
            for original, new_id in rewrites:
                log_warn(
                    f"Duplicate character identifier '{original}' detected; "
                    f"renamed duplicate to '{new_id}' to avoid portrait/prompt collisions"
                )
            if persist_path and os.path.exists(persist_path):
                try:
                    with open(persist_path, "w", encoding="utf-8") as f:
                        json.dump([c.model_dump() for c in normalized], f, ensure_ascii=False, indent=4)
                except Exception as e:
                    log_warn(f"Failed to persist normalized characters.json: {e}")
        return normalized


    async def generate_character_portraits(
        self,
        characters: List[CharacterInScene],
        character_portraits_registry: Optional[Dict[str, Dict[str, Dict[str, str]]]],
        style: str,
    ):
        _portraits_wall_t0 = time.time()
        character_portraits_registry_path = os.path.join(self.working_dir, "character_portraits_registry.json")
        if character_portraits_registry is None:
            if os.path.exists(character_portraits_registry_path):
                with open(character_portraits_registry_path, 'r', encoding='utf-8') as f:
                    character_portraits_registry = json.load(f)
            else:
                character_portraits_registry = {}


        tasks = [
            self.generate_portraits_for_single_character(character, style)
            for character in characters
            if character.identifier_in_scene not in character_portraits_registry
            and character.is_visible  # 不可见角色不生成参考图
        ]
        if tasks:
            failed_chars: list[str] = []
            for future in asyncio.as_completed(tasks):
                try:
                    result = await future
                    character_portraits_registry.update(result)
                    with open(character_portraits_registry_path, 'w', encoding='utf-8') as f:
                        json.dump(character_portraits_registry, f, ensure_ascii=False, indent=4)
                except Exception as e:
                    failed_chars.append(str(e))
                    logging.error(f"❌ Portrait generation task failed: {e}")

            from dramachain_agent.utils.metrics_tracker import record_stage_time
            record_stage_time(self.working_dir, "portraits", None, time.time() - _portraits_wall_t0)

            if failed_chars:
                msg = f"角色肖像生成失败 ({len(failed_chars)} 个角色): {'; '.join(failed_chars)}"
                logging.error(msg)
                raise RuntimeError(msg)

            print(f"✅ Completed character portrait generation for {len(characters)} characters.")
        else:
            print("🚀 All characters already have portraits, skipping portrait generation.")
        return character_portraits_registry


    async def generate_portraits_for_single_character(
        self,
        character: CharacterInScene,
        style: str,
    ):
        _char_key = f"char_{character.idx}_{character.identifier_in_scene}"
        MetricsContext.update_stage("portraits", sub_key=_char_key)
        _char_t0 = time.time()

        character_dir = os.path.join(self.working_dir, "character_portraits", f"{character.idx}_{character.identifier_in_scene}")
        os.makedirs(character_dir, exist_ok=True)

        target_count = getattr(self, "character_candidate_count", 1)
        errors: List[str] = []

        async def _generate_view_candidates(view_key: str, gen_coro_fn, gen_args: tuple):
            """生成某个视图的所有候选图片，返回成功数量"""
            candidate_dir = os.path.join(character_dir, f"{view_key}_candidates")
            os.makedirs(candidate_dir, exist_ok=True)

            existing = [f for f in os.listdir(candidate_dir) if f.startswith("candidate_") and f.endswith((".png", ".jpg", ".jpeg"))]
            if len(existing) >= target_count:
                return len(existing)

            print(f"🎴 Generating {view_key} view candidates for {character.identifier_in_scene} (target: {target_count})...")
            success_count = len(existing)
            missing_ids = [
                i for i in range(target_count)
                if not os.path.exists(os.path.join(candidate_dir, f"candidate_{i}.png"))
            ]

            async def _gen_one_view_candidate(i):
                cpath = os.path.join(candidate_dir, f"candidate_{i}.png")
                try:
                    output = await gen_coro_fn(*gen_args)
                    output.save(cpath)
                    print(f"  ☑️ {view_key} candidate {i} saved for {character.identifier_in_scene}")
                    return True
                except Exception as e:
                    err_msg = f"{view_key} candidate {i} for {character.identifier_in_scene}: {e}"
                    errors.append(err_msg)
                    logging.error(f"❌ Failed to generate {err_msg}")
                    return False

            if missing_ids:
                results = await asyncio.gather(
                    *[_gen_one_view_candidate(i) for i in missing_ids],
                    return_exceptions=True,
                )
                for res in results:
                    if res is True:
                        success_count += 1

            default_path = os.path.join(character_dir, f"{view_key}.png")
            candidate_0 = os.path.join(candidate_dir, "candidate_0.png")

            skip_copy = False
            eh_path = os.path.join(character_dir, "edit_history.json")
            if os.path.exists(eh_path):
                try:
                    with open(eh_path, "r", encoding="utf-8") as _ehf:
                        _eh = json.load(_ehf)
                    _av = (_eh.get("applied_versions") or {}).get("portrait_group")
                    if _av is not None:
                        for _ent in _eh.get("entries", []):
                            if (_ent.get("edit_target") == "portrait_group"
                                    and _ent.get("version") == _av
                                    and _ent.get("type") != "original"):
                                skip_copy = True
                                print(f"⚡ Skipping candidate copy for {character.identifier_in_scene} {view_key}: "
                                      f"edit v{_av} is active.")
                                break
                except Exception:
                    pass

            if not skip_copy and not os.path.exists(default_path) and os.path.exists(candidate_0):
                shutil.copy(candidate_0, default_path)

            return success_count

        from dramachain_agent.utils.image import extract_script_ref_image_indices, get_script_ref_image_urls
        _char_desc = character.static_features or ""
        _char_ref_indices = extract_script_ref_image_indices(_char_desc)

        if not _char_ref_indices:
            _char_ref_indices = self._find_char_ref_images_from_script(character.identifier_in_scene)

        _script_ref_urls = []
        if _char_ref_indices and getattr(self, '_script_ref_images', None):
            _script_ref_url_pairs = get_script_ref_image_urls(_char_ref_indices, self._script_ref_images)
            _script_ref_urls = [url for url, _ in _script_ref_url_pairs]
            if _script_ref_urls:
                logging.info(f"🖼️ Found {len(_script_ref_urls)} script reference image(s) for character {character.identifier_in_scene}")

        # 持久化"实际下发到图片 API 的 prompt"。共享 ``build_front_portrait_prompt``
        # 这一唯一来源 — agent 怎么写就怎么持久化，不再在这里复刻 ``Features:``
        # 拼装规则，避免 agent 改了之后这里的展示又跟实际生成漂移。
        from dramachain_agent.agents.character_portraits_generator import build_front_portrait_prompt
        _front_prompt_text = build_front_portrait_prompt(character, style)
        _portrait_prompt_path = os.path.join(character_dir, "portrait_prompt.json")
        if not os.path.exists(_portrait_prompt_path):
            _prompt_data = {
                "text_prompt": _front_prompt_text,
                "reference_image_paths": _script_ref_urls or [],
            }
            with open(_portrait_prompt_path, "w", encoding="utf-8") as _pf:
                json.dump(_prompt_data, _pf, ensure_ascii=False, indent=2)

        try:
            # 1. Front View
            front_ok = await _generate_view_candidates(
                "front",
                self.character_portraits_generator.generate_front_portrait,
                (character, style, _script_ref_urls or None),
            )

            front_portrait_path = os.path.join(character_dir, "front.png")
            if not os.path.exists(front_portrait_path):
                err = f"Portrait generation for {character.identifier_in_scene} failed: missing views ['front'] (all candidates failed)"
                logging.error(f"❌ {err}")
                errors.append(err)
                self._save_portrait_error(character_dir, errors)
                raise RuntimeError(err)

            # 2 & 3. Side + Back Views (parallel, both depend only on front)
            await asyncio.gather(
                _generate_view_candidates(
                    "side",
                    self.character_portraits_generator.generate_side_portrait,
                    (character, front_portrait_path, style),
                ),
                _generate_view_candidates(
                    "back",
                    self.character_portraits_generator.generate_back_portrait,
                    (character, front_portrait_path, style),
                ),
            )

            side_portrait_path = os.path.join(character_dir, "side.png")
            back_portrait_path = os.path.join(character_dir, "back.png")

            missing_views = []
            for vname, vpath in [("side", side_portrait_path), ("back", back_portrait_path)]:
                if not os.path.exists(vpath):
                    missing_views.append(vname)

            if missing_views:
                self._save_portrait_error(character_dir, errors)
                msg = (f"Portrait generation for {character.identifier_in_scene} failed: "
                       f"missing views {missing_views} (all candidates failed)")
                logging.error(f"❌ {msg}")
                raise RuntimeError(msg)

            if errors:
                self._save_portrait_error(character_dir, errors)
                print(f"⚠️ Portrait generation for {character.identifier_in_scene} completed with {len(errors)} error(s) but all views exist.")
            else:
                print(f"☑️ Completed character portrait generation for {character.identifier_in_scene}.")

            return {
                character.identifier_in_scene: {
                    "front": {
                        "path": front_portrait_path,
                        "description": f"A front view portrait of {character.identifier_in_scene}.",
                    },
                    "side": {
                        "path": side_portrait_path,
                        "description": f"A side view portrait of {character.identifier_in_scene}.",
                    },
                    "back": {
                        "path": back_portrait_path,
                        "description": f"A back view portrait of {character.identifier_in_scene}.",
                    },
                }
            }
        finally:
            from dramachain_agent.utils.metrics_tracker import record_stage_time
            record_stage_time(self.working_dir, "portraits", _char_key, time.time() - _char_t0)
            if character.idx in self.character_portrait_events:
                self.character_portrait_events[character.idx].set()

    def _find_char_ref_images_from_script(self, char_name: str) -> list[int]:
        """Scan the canonical script for script_reference_image_N near a character name.

        Searches each line/sentence for co-occurrence of the character name and
        any script_reference_image_N marker, returning matched indices.
        Falls back to empty list if no canonical script is available.
        """
        import re
        canonical_path = os.path.join(self.working_dir, "script_canonical.txt")
        if not os.path.isfile(canonical_path):
            return []
        try:
            with open(canonical_path, "r", encoding="utf-8") as f:
                text = f.read()
        except Exception:
            return []
        indices: set[int] = set()
        for line in re.split(r'[\n。；;，,]', text):
            if char_name in line:
                for m in re.finditer(r'script_reference_image_(\d+)', line):
                    indices.add(int(m.group(1)))
        if indices:
            logging.info(f"🔍 Found ref images {sorted(indices)} for '{char_name}' from canonical script")
        return sorted(indices)

    @staticmethod
    def _save_portrait_error(character_dir: str, errors: List[str]):
        try:
            err_path = os.path.join(character_dir, "portrait_errors.txt")
            with open(err_path, "w", encoding="utf-8") as f:
                f.write("\n".join(errors))
        except Exception:
            pass



    def _resolve_target_language(self) -> str:
        """Resolve the target dialogue language for this run.

        Order of precedence:
          1. ``self._language`` instance attribute (set by ``_run_pipeline`` /
             explicitly by callers), if already resolved.
          2. ``<working_dir>/language.txt`` (the persisted form written by the
             batch runners alongside ``style.txt``).
          3. Empty string → keep the original script language (default,
             fully backward compatible).

        The resolved value is cached on ``self._language`` so the file is read
        at most once per pipeline instance.
        """
        cached = getattr(self, "_language", None)
        if cached is not None:
            return cached
        lang = ""
        try:
            lang_path = os.path.join(self.working_dir, "language.txt")
            if os.path.exists(lang_path):
                with open(lang_path, "r", encoding="utf-8") as f:
                    lang = f.read().strip()
        except OSError:
            lang = ""
        self._language = lang
        return lang

    async def design_storyboard(
        self,
        script: str,
        characters: List[CharacterInScene],
        user_requirement: str,
        style: str = "",
        max_shot_duration: Optional[int] = None,
        reference_images: Optional[List] = None,
        working_dir: Optional[str] = None,
    ):
        storyboard_path = os.path.join(self.working_dir, "storyboard.json")
        if os.path.exists(storyboard_path):
            with open(storyboard_path, 'r', encoding='utf-8') as f:
                storyboard = json.load(f)
            storyboard = [ShotBriefDescription.model_validate(shot) for shot in storyboard]
            print(f"🚀 Loaded {len(storyboard)} shot brief descriptions from existing file.")
        else:
            print(f"🔍 Designing storyboard...")
            storyboard = await self.storyboard_artist.design_storyboard(
                script=script,
                characters=characters,
                user_requirement=user_requirement,
                style=style,
                max_shot_duration=max_shot_duration,
                reference_images=reference_images,
                working_dir=working_dir or self.working_dir,
                language=self._resolve_target_language(),
            )
            with open(storyboard_path, 'w', encoding='utf-8') as f:
                json.dump([shot.model_dump() for shot in storyboard], f, ensure_ascii=False, indent=4)
            print(f"✅ Designed storyboard and saved to {storyboard_path}.")

        for shot_brief_description in storyboard:
            self.shot_desc_events[shot_brief_description.idx] = asyncio.Event()

        return storyboard



    async def decompose_visual_descriptions(
        self,
        shot_brief_descriptions: List[ShotBriefDescription],
        characters: List[CharacterInScene],
        style: str = "",
        max_shot_duration: Optional[int] = None,
        reference_images: Optional[List] = None,
    ):
        # multiref / grid 模式下，把 task-level key_elements_registry 暴露给每个 shot 的
        # decompose 调用（让 LLM 在 shot 的 key_element_ids 字段里挑选合法 id）。
        # grid 路线 registry 仅含 scene（_extract_key_elements scenes_only=True 已过滤）。
        available_key_elements: Optional[List[dict]] = None
        if (
            self._is_multiref_bundle_mode()  # multiref / smartref
            or getattr(self, "_composite_grid_enabled", False)
        ):
            available_key_elements = self._load_available_key_elements()

        tasks = [
            self.decompose_visual_description_for_single_shot_brief_description(
                shot_brief_description, characters, style=style, max_shot_duration=max_shot_duration,
                reference_images=reference_images,
                available_key_elements=available_key_elements,
            )
            for shot_brief_description in shot_brief_descriptions
        ]

        shot_descriptions = await asyncio.gather(*tasks)
        return shot_descriptions

    def _load_available_key_elements(self) -> List[dict]:
        """Read key_elements_registry.json (if exists) and return a list of dicts
        for storyboard prompt injection. Empty list when registry not yet generated.
        """
        registry_path = os.path.join(self.working_dir, "key_elements_registry.json")
        if not os.path.exists(registry_path):
            return []
        try:
            with open(registry_path, "r", encoding="utf-8") as f:
                data = json.load(f) or []
            if isinstance(data, list):
                return data
            # Support {"elements": [...]} envelope just in case
            if isinstance(data, dict) and isinstance(data.get("elements"), list):
                return data["elements"]
        except Exception as e:
            logging.warning(f"Failed to load key_elements_registry.json: {e}")
        return []

    def _scene_anchors_sidecar_path(self) -> str:
        return os.path.join(self.working_dir, "scene_anchors.json")

    def _load_scene_anchor_overrides(self) -> Dict[int, dict]:
        """读取 scene_anchors.json 侧车（全局场景锚定 pass 的产物）。

        结构：``{"version": 1, "assignments": {"<idx>": {"scene_id", "view"}}}``。
        缺失 / 损坏时返回空 dict（调用方按旧逻辑降级）。
        """
        path = self._scene_anchors_sidecar_path()
        if not os.path.exists(path):
            return {}
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f) or {}
            raw = data.get("assignments") if isinstance(data, dict) else None
            if not isinstance(raw, dict):
                return {}
            out: Dict[int, dict] = {}
            for k, v in raw.items():
                if not isinstance(v, dict):
                    continue
                try:
                    out[int(k)] = v
                except (TypeError, ValueError):
                    continue
            return out
        except Exception:
            return {}

    async def _assign_scene_anchors_global(
        self,
        shot_briefs: List,
        shot_descriptions: List,
    ) -> None:
        """grid2v / keyframe2v：用一次全局 LLM pass 统一分配每个 shot 的场景锚定。

        动机见 ``StoryboardArtist.assign_scene_anchors`` docstring —— per-shot
        decompose 各自孤立推断 scene_id，紧凑特写/插入镜头缺地点线索时容易把
        镜头误锚到别的场景（如把寝殿内的镜头标成走廊），导致下游喂错场景参考图。

        本方法在 decompose 完成后运行：把全部 shot 的 visual_desc + 场景目录一并
        交给 LLM，按"位置连续性"统一定锚，并：
          - 覆盖每个 shot_description.key_element_ids = [scene_id]（仅有变更时回写盘）；
          - 落盘侧车 scene_anchors.json（含 per-shot view），供 _resolve_shot_scene_image
            选 front / back 视图，并作为断点续跑标记。

        全程 best-effort：任何异常都保留 decompose 阶段的原始 per-shot 分配，不阻塞流水线。
        断点续跑：scene_anchors.json 已存在时直接套用，不再调用 LLM。
        """
        # 仅 grid 路线（grid2v / keyframe2v）参与；multiref / standard 不走这里。
        if getattr(self, "_multiref_enabled", False) or not getattr(self, "_composite_grid_enabled", False):
            return
        if not shot_descriptions:
            return

        scenes = [
            el for el in (self._load_available_key_elements() or [])
            if isinstance(el, dict) and el.get("type") == "scene" and el.get("element_id")
        ]
        if not scenes:
            return

        # 断点续跑：已分配过则直接套用侧车，跳过 LLM。
        existing = self._load_scene_anchor_overrides()
        assignments: Dict[int, dict]
        if existing:
            assignments = existing
            print("🔁 复用已存在的 scene_anchors.json（跳过全局场景锚定）")
        else:
            # 用 shot brief 的 visual_desc 做匹配（比 decompose 后的 motion_desc 更含地点信息）。
            briefs_by_idx = {
                getattr(b, "idx", None): b for b in (shot_briefs or [])
            }
            shots_payload: List[dict] = []
            for sd in shot_descriptions:
                idx = getattr(sd, "idx", None)
                if idx is None:
                    continue
                brief = briefs_by_idx.get(idx)
                vdesc = getattr(brief, "visual_desc", None) or getattr(sd, "motion_desc", None) or ""
                shots_payload.append({"idx": idx, "visual_desc": vdesc})
            try:
                assignments = await self.storyboard_artist.assign_scene_anchors(
                    shots=shots_payload,
                    scenes=scenes,
                    style=getattr(self, "_style", "") or "",
                )
            except Exception as e:
                logging.warning(
                    f"全局场景锚定失败（{type(e).__name__}: {e}）；保留 decompose 的逐镜分配"
                )
                return
            if not assignments:
                return
            # 落盘侧车（含 view），供视图选择 + 续跑复用。
            try:
                with open(self._scene_anchors_sidecar_path(), "w", encoding="utf-8") as f:
                    json.dump(
                        {"version": 1, "assignments": {str(k): v for k, v in assignments.items()}},
                        f, ensure_ascii=False, indent=2,
                    )
            except Exception as e:
                logging.debug(f"写 scene_anchors.json 失败: {e}")

        # 应用到 shot_descriptions：仅在 scene_id 有变更时回写 shot_description.json，
        # 避免无谓的 mtime 抖动触发下游缓存重生。
        changed = 0
        for sd in shot_descriptions:
            idx = getattr(sd, "idx", None)
            if idx is None or idx not in assignments:
                continue
            new_sid = (assignments[idx] or {}).get("scene_id")
            if not new_sid:
                continue
            old_ids = list(getattr(sd, "key_element_ids", None) or [])
            if old_ids == [new_sid]:
                continue
            sd.key_element_ids = [new_sid]
            changed += 1
            print(
                f"🎯 shot {idx} 场景锚定：{old_ids or '[]'} → ['{new_sid}']"
                f"（view={(assignments[idx] or {}).get('view', 'front')}）"
            )
            sd_path = os.path.join(self.working_dir, "shots", f"{idx}", "shot_description.json")
            try:
                if os.path.exists(sd_path):
                    with open(sd_path, "r", encoding="utf-8") as f:
                        payload = json.load(f) or {}
                else:
                    payload = sd.model_dump()
                payload["key_element_ids"] = [new_sid]
                os.makedirs(os.path.dirname(sd_path), exist_ok=True)
                with open(sd_path, "w", encoding="utf-8") as f:
                    json.dump(payload, f, ensure_ascii=False, indent=4)
            except Exception as e:
                logging.debug(f"回写 shot {idx} key_element_ids 失败: {e}")
        if changed:
            print(f"✅ 全局场景锚定：修正了 {changed}/{len(shot_descriptions)} 个 shot 的场景参考")

    def _resolve_shot_scene_image(self, shot_description) -> Optional[str]:
        """解析本 shot 应使用的 scene 参考图绝对路径（grid2v / keyframe2v）。

        优先级：
          1. scene_anchors.json 侧车（全局场景锚定 pass 的产物）—— 给出 scene_id + view，
             按 view 选 front / back（缺失则回退 front）；
          2. 侧车缺失时回退到 shot.key_element_ids[0] + front 视图。

        grid2v / keyframe2v 路线下每 shot ≤ 1 个 scene_id（[Scene anchor] 硬约束）。
        返回 None 表示该 shot 无场景图：
          - 无可用 scene_id（侧车与 key_element_ids 均空）；
          - registry 不存在 / 加载失败；
          - 引用的 element_id 不在 registry / 不是 type='scene'；
          - registry 条目缺对应视图图。
        所有 None 路径都让下游装配安全降级（不传 scene 锚定句、不传 scene ref 图）。
        """
        scene_id: Optional[str] = None
        want_view = "front"
        idx = getattr(shot_description, "idx", None)
        if idx is not None:
            override = self._load_scene_anchor_overrides().get(idx)
            if isinstance(override, dict) and override.get("scene_id"):
                scene_id = str(override.get("scene_id"))
                want_view = str(override.get("view") or "front").strip().lower()

        if scene_id is None:
            ids = getattr(shot_description, "key_element_ids", None) or []
            if not ids:
                return None
            scene_id = ids[0]

        try:
            registry = self._load_available_key_elements()
        except Exception:
            return None
        for elem in registry or []:
            if not isinstance(elem, dict):
                continue
            if elem.get("element_id") == scene_id and elem.get("type") == "scene":
                paths_map = elem.get("image_paths") if isinstance(elem.get("image_paths"), dict) else {}
                # 按请求视图取图；缺该视图 → 回退 front → 回退老格式 image_path。
                rel = (paths_map or {}).get(want_view) or (paths_map or {}).get("front")
                if not rel:
                    rel = elem.get("image_path") if isinstance(elem.get("image_path"), str) else None
                if rel:
                    abs_path = os.path.join(self.working_dir, rel)
                    if os.path.exists(abs_path):
                        return abs_path
                    # 请求视图文件不存在时，再兜底 front。
                    front_rel = (paths_map or {}).get("front")
                    if front_rel:
                        front_abs = os.path.join(self.working_dir, front_rel)
                        if os.path.exists(front_abs):
                            return front_abs
        return None

    def _find_inherited_scene_for_shot(
        self,
        shot_idx: int,
        ke_by_id: Dict[str, dict],
    ) -> Optional[dict]:
        """multiref2v 跨 shot scene 延续兜底：向上查找最近一个 key_element_ids
        含 scene 类型元素的 shot，返回该 scene 的 element dict。

        用于 ``_generate_video_for_single_shot_multiref``：当本 shot 的
        ``key_element_ids`` 在 bundle 装配后没有任何 scene 元素入选时（通常因为
        LLM 在 decompose 阶段未能从 visual_desc 推断出地点），从前序 shot 继承
        最近用过的 scene 参考图，避免跨 shot 同地点的视觉漂移。

        策略：从 ``shot_idx - 1`` 起逐步向 0 回退，读 shots/<i>/
        shot_description.json，遍历该 shot 的 ``key_element_ids``，命中第一个
        ``type == "scene"`` 的元素即返回（按 LLM 给出的 id 顺序）。

        边界：
          - ``shot_idx <= 0`` 直接返回 ``None``（首 shot 无可继承）
          - 单个 shot_description.json 缺失 / JSON 损坏 / schema 异常 → 跳过该
            idx 继续向上回退，不阻塞兜底
          - 全部向上扫描完仍无命中 → ``None``，调用方应保持现有行为

        并发安全：本方法只读磁盘上 decompose 阶段已落盘的 shot_description.json
        （`_decompose_visual_description_for_single_shot` 在视频阶段开始前已
        对所有 shot 完成持久化），video 阶段 `asyncio.gather` 并发调用时各 shot
        独立读自己的前序文件，无竞态。
        """
        if shot_idx <= 0 or not ke_by_id:
            return None
        for prev_idx in range(shot_idx - 1, -1, -1):
            prev_sd_path = os.path.join(
                self.working_dir, "shots", str(prev_idx), "shot_description.json"
            )
            if not os.path.exists(prev_sd_path):
                continue
            try:
                with open(prev_sd_path, "r", encoding="utf-8") as f:
                    prev_sd = json.load(f) or {}
            except Exception as e:
                logging.debug(
                    f"_find_inherited_scene_for_shot: skip shot {prev_idx} "
                    f"({type(e).__name__}: {e})"
                )
                continue
            prev_eids = prev_sd.get("key_element_ids") or []
            if not isinstance(prev_eids, list):
                continue
            for eid in prev_eids:
                if not isinstance(eid, str):
                    continue
                el = ke_by_id.get(eid)
                if el and el.get("type") == "scene":
                    return el
        return None

    async def _extract_key_elements(
        self,
        script: str,
        characters: List[CharacterInScene],
        scenes_only: bool = False,
        text_only: bool = False,
    ) -> List[dict]:
        """
        多参考生视频（multiref2v）/ grid 路线（grid2v / keyframe2v）共用：

        1) 调用 KeyElementsExtractor 从 script + characters 抽取 scenes/props 列表；
        2) 并发为每条元素生成 1 张参考图（image_generator.generate_single_image）；
        3) 落盘 ``key_elements_registry.json``（list of element dicts，
           包含 image_path 字段，相对 working_dir）。

        若 registry 已存在且每条元素都有有效 image_path，则跳过抽取与生成（断点续跑）。
        返回最终的 element dict 列表（dict 中含 image_path 等）。

        ``scenes_only`` 为 True 时（grid2v / keyframe2v 调用），抽取后过滤掉
        type != "scene" 的元素 — grid 路线的 shot 只锚定场景，不引用 prop。
        """
        registry_path = os.path.join(self.working_dir, "key_elements_registry.json")

        # ── 断点续跑 / 跨子任务复用 ─────────────────────────────────────
        # registry 有三种状态：
        #   A) 完整 — 元素 + 全部图片都在磁盘上
        #      → 直接 return，跳过 LLM 抽取与图像生成
        #   B) 仅文本 — 元素列表完整但 image_paths/image_path 全为空（来自
        #      llm_text 复用模式 copy_llm_artifacts 剥掉的产物）
        #      → 跳过 LLM 抽取，把 cached 元素恢复成 KeyElement 对象后直接
        #         进入图像生成阶段，省掉一次 KeyElementsExtractor 调用且让
        #         不同分支共享同一份元素清单
        #   C) 残缺 — 元素列表中有些条目缺图（生成失败 / 文件被删）
        #      → 当前简化策略：fall through 到完整重跑（覆盖 cache）。后续
        #         可优化为只补缺失视图，但需要更精细的元素 diff 逻辑。
        cached_list: List[dict] = []
        if os.path.exists(registry_path):
            try:
                with open(registry_path, "r", encoding="utf-8") as f:
                    cached = json.load(f) or []
                cached_list = cached if isinstance(cached, list) else cached.get("elements", [])

                def _registry_entry_complete(el: dict) -> bool:
                    if not isinstance(el, dict):
                        return False
                    paths_map = el.get("image_paths") or {}
                    if isinstance(paths_map, dict) and paths_map:
                        # 新格式：image_paths 中至少 front 路径存在且文件存在
                        front_rel = paths_map.get("front")
                        if not front_rel:
                            return False
                        if not os.path.exists(os.path.join(self.working_dir, front_rel)):
                            return False
                        # 其它视图允许缺失（生成失败的会被 _gen_one 跳过），但既然已落盘
                        # 就要求文件实际存在（否则视为残缺，强制重跑）
                        for view, rel in paths_map.items():
                            if rel and not os.path.exists(os.path.join(self.working_dir, rel)):
                                return False
                        return True
                    # 老格式：仅 image_path 字符串
                    legacy = el.get("image_path")
                    return bool(legacy) and os.path.exists(os.path.join(self.working_dir, legacy))

                def _registry_entry_text_only(el: dict) -> bool:
                    """状态 B：有元素文本但 image 字段全空 / 不存在 — 来自
                    跨子任务 llm_text 复用（image 字段被剥掉）。"""
                    if not isinstance(el, dict):
                        return False
                    if not (el.get("element_id") and el.get("description")):
                        return False
                    paths_map = el.get("image_paths") or {}
                    if isinstance(paths_map, dict) and paths_map:
                        return False  # 有路径 → 走完整性校验分支
                    return not bool(el.get("image_path"))

                def _registry_entry_has_text(el: dict) -> bool:
                    """文本完整：有 element_id + description（不论是否已有图）。"""
                    return isinstance(el, dict) and bool(el.get("element_id")) and bool(el.get("description"))

                if cached_list and all(_registry_entry_complete(el) for el in cached_list):
                    # Check if these are inherited entries — if so, we still need
                    # to run extraction for NEW elements from this episode's script.
                    # Inherited entries (images already on disk) won't be regenerated.
                    has_inherited = any(
                        isinstance(el, dict) and el.get("_inherited")
                        for el in cached_list
                    )
                    # 续跑：registry 已完整（含本集首跑时抽取并落盘的新增元素），
                    # 即使仍带 _inherited 标记也直接复用，避免每次续跑重跑
                    # KeyElementsExtractor LLM、重写 registry（刷新 mtime → 下游缓存失效）。
                    if has_inherited and not getattr(self, "_resume_keep_existing", False):
                        log_info(
                            f"🔗 key_elements_registry 含 {len(cached_list)} 条继承条目，"
                            "继续提取本集可能新增的关键元素..."
                        )
                        # Don't return — fall through to extraction.
                        # cached_list will be used for merging at the end.
                    else:
                        if has_inherited:
                            log_info(
                                f"🚀 续跑：复用完整 key_elements_registry.json"
                                f"（{len(cached_list)} 条，含继承条目），跳过重新抽取"
                            )
                        else:
                            log_info(
                                f"🚀 复用 key_elements_registry.json（{len(cached_list)} 条元素）"
                            )
                        return cached_list
            except Exception as e:
                logging.debug(f"key_elements_registry 复用失败: {e}")
                cached_list = []

        # 状态 B（广义「文本权威」）：registry 每条都有 element_id + description（文本完整）
        # 且**不含 _inherited 标记** → 文本是权威的，跳过 LLM 抽取，仅对缺图的视图补生成。
        # 覆盖三类（走到这里说明非"全部完整"——state A 已 return）：
        #   - llm_text 复用（image 字段被剥，纯文本）→ 重新生成全部参考图；
        #   - 图像模型对比：跨集继承的元素图已按 element_id 路由（部分条目带 image_paths）→
        #     只补缺图，保持复用源的元素文本与数量不变（不再误触发 LLM 重抽 → 数量漂移）；
        #   - 续跑（自身 run 的 registry，部分图已生成）→ 只补缺图，不重抽文本。
        # 含 _inherited 标记的「正常跨集继承」仍走下方 LLM 抽取以发现本集新增元素。
        text_only_cache: bool = False
        cached_elements: List[KeyElement] = []
        _no_inherited = not any(
            isinstance(el, dict) and el.get("_inherited") for el in cached_list
        )
        if cached_list and _no_inherited and all(_registry_entry_has_text(el) for el in cached_list):
            try:
                cached_elements = [KeyElement.model_validate(el) for el in cached_list]
                text_only_cache = True
                _n_img = sum(
                    1 for el in cached_list
                    if isinstance(el, dict) and (el.get("image_paths") or el.get("image_path"))
                )
                log_info(
                    f"🚀 复用 key_elements 文本（{len(cached_elements)} 条，文本权威）"
                    f"— 跳过 LLM 抽取；{_n_img} 条已有图（继承/续跑）将保留，仅对缺图视图补生成"
                )
            except Exception as e:
                logging.warning(
                    f"key_elements text cache 反序列化失败 ({type(e).__name__}: {e})；"
                    "回退到完整 LLM 抽取"
                )
                text_only_cache = False
                cached_elements = []

        _ke_banner_label = (
            "场景图生成"
            if scenes_only
            else "关键元素抽取 + 参考图生成"
        )
        stage_banner(_ke_banner_label)
        self._set_llm_moderation_stage("关键元素抽取")
        mark_stage_start(self.working_dir, "key_elements")
        MetricsContext.update_stage("key_elements")
        _t0 = time.time()

        # 1) LLM 抽取（text_only_cache 时跳过）
        if text_only_cache:
            elements = cached_elements
        else:
            # 把已继承的关键元素（cached_list 中带 _inherited=True 的条目）
            # 喂给 KeyElementsExtractor，避免它"看不见上一集已有 Element_X
            # 的事实"重抽出语义重复条目（典型场景：上集已经有某个场景的"夜间
            # 版"参考图，本集剧本继续在同一场景里展开，旧实现会让 LLM 又
            # 抽出一个语义相同但 element_id 不同的"日间版"，占用一次生图、
            # 形成两个本应共享同一物理空间的不同参考图）。Agent 内部还会
            # 对 LLM 没听话直接复用 inherited element_id 的输出做兜底过滤；
            # 真要做"破坏 / 翻新 / 天气巨变"等实质变体时，LLM 应当填
            # ``variant_of`` 字段指向继承条目的 element_id，pipeline 后续
            # 生 front 时会把继承图作为 reference 锚定建筑结构。
            _inherited_hint: List[dict] = []
            if cached_list:
                for el in cached_list:
                    if isinstance(el, dict) and el.get("_inherited"):
                        _inherited_hint.append(el)
            if _inherited_hint:
                log_info(
                    f"🔗 已向 KeyElementsExtractor 注入 {len(_inherited_hint)} 条继承元素提示，"
                    "LLM 将仅抽取本集真正新增的元素"
                )
            log_info("🔍 抽取场景与道具关键元素...")
            elements = await self.key_elements_extractor.extract(
                script=script,
                characters=characters,
                inherited_elements=_inherited_hint or None,
            )
        # grid 路线（scenes_only=True）：滤掉 prop / character，仅保留 scene。
        # 在落盘 / 生图之前 filter，避免给 grid 路线生成不会被 shot 引用的 prop 参考图。
        if scenes_only and elements:
            _before = len(elements)
            elements = [
                e for e in elements
                if (
                    (e.get("type") if isinstance(e, dict) else getattr(e, "type", None))
                    == "scene"
                )
            ]
            log_info(
                f"grid 路线场景过滤：保留 {len(elements)}/{_before} 个 (scene-only)"
            )
        if not elements:
            log_warn("⚠️ key_elements_extractor 未返回任何元素 — 多参考视频将仅用角色 portrait 作参考")
            empty_payload: List[dict] = []
            with open(registry_path, "w", encoding="utf-8") as f:
                json.dump(empty_payload, f, ensure_ascii=False, indent=2)
            from dramachain_agent.utils.metrics_tracker import record_stage_time
            record_stage_time(self.working_dir, "key_elements", None, time.time() - _t0)
            return empty_payload

        log_info(
            f"✓ 抽取到 {len(elements)} 条关键元素 "
            f"(scenes={sum(1 for e in elements if e.type == 'scene')}, "
            f"props={sum(1 for e in elements if e.type == 'prop')})"
        )

        # Pre-persist: write a "text-only" registry so the frontend can show
        # the element list immediately (before images are generated). Each
        # element has its metadata but empty image_paths — frontend renders
        # them with "未生成" placeholder. As images complete, the registry is
        # incrementally updated (see as_completed loop below).
        _pre_results = []
        if cached_list:
            for el in cached_list:
                if isinstance(el, dict) and el.get("_inherited"):
                    _pre_results.append(el)
        for el in elements:
            d = el.model_dump() if hasattr(el, "model_dump") else dict(el)
            d.setdefault("image_paths", {})
            d.setdefault("image_path", None)
            _pre_results.append(d)
        try:
            with open(registry_path, "w", encoding="utf-8") as f:
                json.dump(_pre_results, f, ensure_ascii=False, indent=2)
        except OSError:
            pass

        # text_only：仅产出关键元素的文本 registry（供分镜 decompose 选 key_element_ids），
        # 跳过参考图生成。用于 stop_after_stage="llm_text"（只到分镜）—— 分镜只用文本，
        # 此时生图纯属浪费（占位图问题），故提前返回。后续真正出图的阶段（characters 及
        # 之后、或复用 llm_text 文本后的新图像模型）会按 text-only cache 重新补图。
        if text_only:
            from dramachain_agent.utils.metrics_tracker import record_stage_time
            record_stage_time(self.working_dir, "key_elements", None, time.time() - _t0)
            log_info(f"⏭️  截止于分镜：仅产出 {len(elements)} 条关键元素文本，跳过参考图生成")
            return _pre_results

        # 2) 并发生成参考图。失败的元素不阻塞其它元素 — 该元素的 image_path 留空
        #    （后续视频阶段会跳过没有图的 element_id）。
        ke_dir = os.path.join(self.working_dir, "key_elements")
        scenes_dir = os.path.join(ke_dir, "scenes")
        props_dir = os.path.join(ke_dir, "props")
        os.makedirs(scenes_dir, exist_ok=True)
        os.makedirs(props_dir, exist_ok=True)

        # 视频比例从 video_inference_params 推断（fallback 16:9）
        aspect_ratio = "16:9"
        try:
            vp = self.video_inference_params or {}
            aspect_ratio = (
                vp.get("aspect_ratio")
                or vp.get("ratio")
                or "16:9"
            )
        except Exception:
            pass
        style = getattr(self, "_style", "") or ""

        # ── Variant lineage map (cross-episode) ──────────────────────────
        # 已继承元素（image 已落盘）按 element_id → 绝对路径建一个查询表，供下方
        # _gen_one 在 `el.variant_of` 命中时把那张继承图作为可视锚点喂给
        # image generator。
        _variant_ref_map: Dict[str, str] = {}
        # 跨集：继承元素的 **全部视图**（view → 绝对路径），用于场景系列的跨集角度优先
        # 锚定（夜晚变体的 top 优先复用第1集的 top；没有则用 front 直推 top+换光）。
        _variant_ref_views: Dict[str, Dict[str, str]] = {}
        if cached_list:
            for _el in cached_list:
                if not isinstance(_el, dict) or not _el.get("_inherited"):
                    continue
                _eid = _el.get("element_id")
                if not _eid:
                    continue
                _paths = _el.get("image_paths") or {}
                if not isinstance(_paths, dict):
                    _paths = {}
                # 收集所有已落盘视图
                _views_abs: Dict[str, str] = {}
                for _vname, _vrel in _paths.items():
                    if not _vrel:
                        continue
                    _vabs = os.path.join(self.working_dir, _vrel)
                    if os.path.exists(_vabs) and os.path.getsize(_vabs) > 0:
                        _views_abs[_vname] = _vabs
                # legacy 单 image_path 视作 front
                if "front" not in _views_abs and _el.get("image_path"):
                    _lp = os.path.join(self.working_dir, _el["image_path"])
                    if os.path.exists(_lp):
                        _views_abs["front"] = _lp
                if _views_abs:
                    _variant_ref_views[_eid] = _views_abs
                    if "front" in _views_abs:
                        _variant_ref_map[_eid] = _views_abs["front"]

        # ── Intra-batch lineage (single-episode、含多状态同一场景的情形) ──
        # LLM 也可以在 **同一批新抽元素之间** 声明 variant_of：例如
        # `Element_PalaceHall_Pristine` 是基，`Element_PalaceHall_Ransacked`
        # 是它的变体（同一物理场景，不同状态）。这种 intra-batch 关系下，
        # 基元素 front.png 还没生成，所以变体必须 **等基生完** 才能拿基的
        # front.png 作为锚点。下面：
        #   1) 建 elements_by_id：变体定位基元素的元数据
        #   2) 做拓扑校验（剥掉 self-ref / 指向不存在 id / 环），把不合法的
        #      variant_of 静默置 None。环里所有节点都解除关系（最朴素），
        #      避免互相等待死锁。
        #   3) 为每个本批元素创建 asyncio.Event；_gen_one 在 FRONT 落盘后
        #      set 自己的 event；变体 _gen_one 在 FRONT 生图前 await 基的
        #      event，再按预测路径拿基的 front.png 作 anchor。
        elements_by_id: Dict[str, KeyElement] = {
            el.element_id: el for el in elements if el.element_id
        }
        # 校验 & 清洗 variant_of
        _intra_base_ids: set[str] = set()
        for _el in elements:
            vo = getattr(_el, "variant_of", None) or None
            if not vo:
                continue
            if vo == _el.element_id:
                log_warn(
                    f"⚠️ KE variant_of self-ref: {_el.element_id} — 已置 None"
                )
                _el.variant_of = None
                continue
            if vo in _variant_ref_map or vo in elements_by_id:
                if vo in elements_by_id:
                    _intra_base_ids.add(vo)
                continue
            # 指向既不在 inherited 也不在本批的 id — 静默忽略，避免 _gen_one
            # 因等待不存在的 event 死锁。
            log_warn(
                f"⚠️ KE variant_of {_el.element_id!r} 指向未知 id {vo!r}，已置 None"
            )
            _el.variant_of = None
        # 环检测：从每个有 variant_of 的节点 DFS，遇到回环就把环里所有节点
        # 的 variant_of 全部置 None。
        def _detect_cycle(start_id: str) -> list[str] | None:
            seen: dict[str, bool] = {}  # id -> True if currently in path
            stack: list[str] = []
            cur = start_id
            while cur:
                if seen.get(cur):
                    # 找到环：从 cur 回溯到它在 stack 里的首次出现
                    if cur in stack:
                        i = stack.index(cur)
                        return stack[i:]
                    return None
                seen[cur] = True
                stack.append(cur)
                nxt_el = elements_by_id.get(cur)
                if nxt_el is None:
                    return None  # 走出本批，不会环
                nxt = getattr(nxt_el, "variant_of", None) or None
                if not nxt:
                    return None
                cur = nxt
            return None

        for _el in list(elements):
            if not getattr(_el, "variant_of", None):
                continue
            cyc = _detect_cycle(_el.element_id)
            if cyc:
                log_warn(
                    f"⚠️ KE variant_of 环检测：{' → '.join(cyc)} → 环内所有节点 variant_of 置 None"
                )
                for cid in cyc:
                    ce = elements_by_id.get(cid)
                    if ce is not None:
                        ce.variant_of = None

        # 给每个本批元素的每个 (element_id, view) 建一个"该视图完成"事件。
        # 用途：
        #   - 变体在生 FRONT 前 await 自己 base 的 (base, 'front') 事件（跨时段换光）。
        #   - 变体在生某非 front 视图 V 前 await base 的 (base, V) 事件（**角度优先**：
        #     同角度换时段，如 top/night 以 top/dusk 为锚），实现场景系列的最近邻锚定。
        # inherited 来源不需要 event（图已在盘上，走 _variant_ref_map）。
        def _element_views(_el) -> List[str]:
            _vs = list(getattr(_el, "views", None) or ["front"])
            if "front" not in _vs:
                _vs = ["front"] + _vs
            # 去重保序
            _seen = set(); _out = []
            for _v in _vs:
                if _v in _seen:
                    continue
                _seen.add(_v); _out.append(_v)
            return _out

        view_ready_events: Dict[tuple, asyncio.Event] = {}
        for _el in elements:
            if not _el.element_id:
                continue
            for _v in _element_views(_el):
                view_ready_events[(_el.element_id, _v)] = asyncio.Event()

        async def _gen_one(el: KeyElement) -> dict:
            """Generate all requested views for a single element.

            Strategy:
              1) Generate ``front`` — usually with no reference; but if the
                 element declares ``variant_of=<inherited element_id>`` AND
                 that inherited element has a front.png on disk, pass it as
                 reference so the new variant inherits architecture / identity
                 (the description still drives the state change).
              2) For every other view in ``el.views``, generate in parallel
                 using the just-produced ``front.png`` as the reference image
                 (mirrors how ``character_portraits_generator.py`` chains
                 side/back from front).
            Failures of non-front views do not abort the element; the failed
            view is simply omitted from ``image_paths``.
            """
            target_dir = scenes_dir if el.type == "scene" else props_dir
            element_dir = os.path.join(target_dir, el.element_id)
            os.makedirs(element_dir, exist_ok=True)

            requested_views: List[str] = list(el.views or ["front"])
            if "front" not in requested_views:
                requested_views = ["front"] + requested_views
            # 去重保序（KeyElement validator 已做，这里再防御一次）
            seen = set()
            ordered_views: List[str] = []
            for v in requested_views:
                if v in seen:
                    continue
                seen.add(v)
                ordered_views.append(v)

            generated_paths: Dict[str, str] = {}
            errors: Dict[str, str] = {}
            # view → {text_prompt, reference_images(relative to working_dir)}
            # 落进 registry 的 image_prompts 字段，供前端展示"生图模型输入 prompt"。
            view_prompts: Dict[str, dict] = {}

            def _record_prompt(img) -> dict:
                """从 image_generator 返回的 ImageOutput 上读出本次实际下发的
                prompt + 参考图，把参考图绝对路径换算成 working_dir 相对路径
                （前端 /media/ 静态路由用相对路径）。"""
                refs: List[str] = []
                _wd_abs = os.path.abspath(self.working_dir)
                for p in (getattr(img, "prompt_reference_paths", None) or []):
                    if not p:
                        continue
                    try:
                        _p_abs = os.path.abspath(p)
                        if os.path.isabs(p) and os.path.commonpath([_p_abs, _wd_abs]) == _wd_abs:
                            refs.append(os.path.relpath(_p_abs, _wd_abs))
                        else:
                            refs.append(p)
                    except Exception:
                        refs.append(p)
                return {
                    "text_prompt": getattr(img, "text_prompt", "") or "",
                    "reference_images": refs,
                }

            # ── 解析 variant 参考图 ─────────────────────────────────────────
            # 顺序：先看 cross-episode（inherited，图已落盘）→ 再看 intra-batch
            # （base 是本批另一个元素，需要等 base 的 FRONT event）。
            # variant_of=None 或指向无效 id（已在上面校验阶段被置 None）→ 无锚点。
            variant_ref_path: Optional[str] = None
            variant_of_id = getattr(el, "variant_of", None) or None
            if variant_of_id and variant_of_id in _variant_ref_map:
                # Case A: cross-episode inherited base — image 已在盘上。
                variant_ref_path = _variant_ref_map[variant_of_id]
            elif variant_of_id and (variant_of_id, "front") in view_ready_events:
                # Case B: intra-batch base — await 它先生 FRONT，再用其
                # 预测路径作为锚点。注意上面已经做过 self-ref + 环检测，
                # 这里不会出现互等死锁。
                base_el = elements_by_id.get(variant_of_id)
                if base_el is not None:
                    log_info(
                        f"  ⏳ {el.element_id}/front: 等待 base 元素 {variant_of_id!r} "
                        "的 front.png 生成完成 ..."
                    )
                    try:
                        await asyncio.wait_for(
                            view_ready_events[(variant_of_id, "front")].wait(),
                            timeout=1800,  # 与 image generation 默认 timeout 同量级
                        )
                    except asyncio.TimeoutError:
                        log_warn(
                            f"  ⚠️ {el.element_id}/front: 等待 base {variant_of_id} "
                            "超时（基生图卡住或失败），改为从零生图"
                        )
                    else:
                        base_target_dir = scenes_dir if base_el.type == "scene" else props_dir
                        _base_front = os.path.join(base_target_dir, variant_of_id, "front.png")
                        if os.path.exists(_base_front) and os.path.getsize(_base_front) > 0:
                            variant_ref_path = _base_front
                        else:
                            log_warn(
                                f"  ⚠️ {el.element_id}/front: base {variant_of_id} 的 "
                                "front.png 未成功落盘，改为从零生图"
                            )

            # ── 1) front 视图 ──────────────────────────────────────────────
            front_target = os.path.join(element_dir, "front.png")
            front_rel: Optional[str] = None
            if os.path.exists(front_target) and os.path.getsize(front_target) > 0:
                front_rel = os.path.relpath(front_target, self.working_dir)
                generated_paths["front"] = front_rel
                log_skip(f"  → {el.element_id}/front: 已存在 {short_path(front_target, self.working_dir)}")
                # 仍要 signal event：变体可能等着 base 的 front 事件
                _ev = view_ready_events.get((el.element_id, "front"))
                if _ev is not None and not _ev.is_set():
                    _ev.set()
            else:
                try:
                    _gen_kwargs: Dict = dict(
                        element=el,
                        view="front",
                        style=style,
                        aspect_ratio=aspect_ratio,
                    )
                    if variant_ref_path:
                        # 走 image_generator 的 variant-anchor 分支：把锚点图作为
                        # 首张 reference image 同时在 prompt 末尾追加 [Variant
                        # anchor] 指令，要求保留原图的建筑结构 / 几何 / 道具布局，
                        # 只应用描述里写的状态变化。
                        _gen_kwargs["variant_anchor_image_path"] = variant_ref_path
                        _is_intra = (variant_of_id, "front") in view_ready_events
                        _src_label = "本批 base" if _is_intra else "继承元素"
                        log_info(
                            f"  🔗 {el.element_id}/front: 以{_src_label} {variant_of_id!r} "
                            f"({short_path(variant_ref_path, self.working_dir)}) 作为可视锚点生成变体"
                        )
                    img: ImageOutput = await self.key_element_image_generator.generate(
                        **_gen_kwargs
                    )
                    img.save(front_target)
                    front_rel = os.path.relpath(front_target, self.working_dir)
                    generated_paths["front"] = front_rel
                    view_prompts["front"] = _record_prompt(img)
                    log_ok(f"  ✓ {el.element_id}/front ({el.type}) → {short_path(front_target, self.working_dir)}")
                except Exception as e:
                    log_warn(f"  ✗ {el.element_id}/front ({el.type}) 生成失败: {type(e).__name__}: {str(e)[:120]}")
                    errors["front"] = f"{type(e).__name__}: {e}"
                finally:
                    # 无论成功失败，都 set event，避免等待者死锁。
                    # （失败时变体会在上方 wait_for 之后检查文件存在性 → 找不到
                    # 文件就 fallback 从零生图，符合"失败不阻塞其它元素"语义。）
                    _ev = view_ready_events.get((el.element_id, "front"))
                    if _ev is not None and not _ev.is_set():
                        _ev.set()

            # ── 2) 其它视图：必须有 front 才能继续 ─────────────────────────
            other_views = [v for v in ordered_views if v != "front"]
            if other_views and front_rel:
                front_abs = os.path.join(self.working_dir, front_rel)

                # 场景系列·最近邻锚定（变体元素的某视图 V）：
                #   优先级：
                #   (a) base 同视图 V（同角度换时段，如 top/night ← top/dusk）→ sameview
                #   (b) 跨集继承 base 的同视图 V → sameview
                #   (c) 跨集继承 base 的 front（或任一已继承视图）→ crossview：一步直推
                #       目标视图 V + 目标时段（如 front-afternoon → top-night），尽量复用第1集已有图
                #   (d) 回退本元素自己的 front（同时段换角度）→ front
                async def _resolve_view_anchor(view: str):
                    """返回 (mode, anchor_path)。mode ∈ {'sameview','crossview','front'}：
                    - sameview：anchor 是同一 view（保构图换光/换状态）→ variant_anchor_image_path
                    - crossview：anchor 是不同 view（保身份，换视角+换状态一步出）→ cross_view_anchor_image_path
                    - front：本元素 front 作多视图一致性锚 → front_image_path"""
                    base_id = getattr(el, "variant_of", None) or None
                    if not base_id:
                        return "front", front_abs
                    # (a) intra-batch base 的同视图：等其事件再用
                    if (base_id, view) in view_ready_events:
                        base_el = elements_by_id.get(base_id)
                        base_target_dir = scenes_dir if (base_el and base_el.type == "scene") else props_dir
                        base_view_abs = os.path.join(base_target_dir, base_id, f"{view}.png")
                        try:
                            await asyncio.wait_for(view_ready_events[(base_id, view)].wait(), timeout=1800)
                        except asyncio.TimeoutError:
                            log_warn(f"  ⚠️ {el.element_id}/{view}: 等待 base {base_id} 同视图超时，回退本元素 front 锚")
                        if os.path.exists(base_view_abs) and os.path.getsize(base_view_abs) > 0:
                            log_info(
                                f"  🔗 {el.element_id}/{view}: 角度优先以 base {base_id!r} 的同视图为锚（同角度换时段）"
                            )
                            return "sameview", base_view_abs
                        return "front", front_abs
                    # 跨集继承 base：复用其已有视图
                    inh = _variant_ref_views.get(base_id) or {}
                    if view in inh:
                        # (b) 同视图直接复用换光
                        log_info(
                            f"  🔗 {el.element_id}/{view}: 角度优先以继承 base {base_id!r} 的同视图为锚（同角度换时段）"
                        )
                        return "sameview", inh[view]
                    if inh:
                        # (c) 没有同视图 → 用 front（或任一继承视图）一步直推「换视角+换时段」
                        _anchor = inh.get("front") or next(iter(inh.values()))
                        log_info(
                            f"  🔗 {el.element_id}/{view}: 以继承 base {base_id!r} 的 front 直推 {view}+换时段"
                            f"（{short_path(_anchor, self.working_dir)}）"
                        )
                        return "crossview", _anchor
                    # (d) 回退：本元素 front（同时段换角度）
                    return "front", front_abs

                async def _gen_view(view: str) -> tuple:
                    target = os.path.join(element_dir, f"{view}.png")
                    try:
                        if os.path.exists(target) and os.path.getsize(target) > 0:
                            log_skip(f"  → {el.element_id}/{view}: 已存在 {short_path(target, self.working_dir)}")
                            return view, os.path.relpath(target, self.working_dir), None, None
                        _mode, anchor_path = await _resolve_view_anchor(view)
                        _gv_kwargs: Dict = dict(element=el, view=view, style=style, aspect_ratio=aspect_ratio)
                        if _mode == "sameview":
                            _gv_kwargs["variant_anchor_image_path"] = anchor_path
                        elif _mode == "crossview":
                            _gv_kwargs["cross_view_anchor_image_path"] = anchor_path
                        else:
                            _gv_kwargs["front_image_path"] = anchor_path
                        img: ImageOutput = await self.key_element_image_generator.generate(**_gv_kwargs)
                        img.save(target)
                        log_ok(
                            f"  ✓ {el.element_id}/{view} ({el.type}) → {short_path(target, self.working_dir)}"
                        )
                        return view, os.path.relpath(target, self.working_dir), None, _record_prompt(img)
                    except Exception as ve:
                        log_warn(
                            f"  ✗ {el.element_id}/{view} ({el.type}) 生成失败: "
                            f"{type(ve).__name__}: {str(ve)[:120]}"
                        )
                        return view, None, f"{type(ve).__name__}: {ve}", None
                    finally:
                        # 无论成败都 signal 本视图事件，避免下游同角度变体死等。
                        _vev = view_ready_events.get((el.element_id, view))
                        if _vev is not None and not _vev.is_set():
                            _vev.set()

                view_results = await asyncio.gather(
                    *[_gen_view(v) for v in other_views],
                    return_exceptions=False,
                )
                for view, rel, err, prec in view_results:
                    if rel:
                        generated_paths[view] = rel
                    elif err:
                        errors[view] = err
                    if prec:
                        view_prompts[view] = prec
            elif other_views and not front_rel:
                log_warn(
                    f"  ⚠️ {el.element_id}: front 视图生成失败，其它 {len(other_views)} "
                    f"个视图 ({other_views}) 全部跳过（缺少身份锚点）"
                )

            # 防御：确保本元素所有 (element_id, view) 事件都已置位，避免下游同角度
            # 变体在某视图被跳过/失败时死等到超时（角度优先锚定的等待者会回退 front）。
            for _v in ordered_views:
                _vev = view_ready_events.get((el.element_id, _v))
                if _vev is not None and not _vev.is_set():
                    _vev.set()

            d = el.model_dump()
            d["image_paths"] = generated_paths
            # 向后兼容：保留旧的 image_path 字段指向 front（老代码 / 老 registry 的读取者复用）
            d["image_path"] = generated_paths.get("front")
            # 把每个视图实际下发给生图模型的 prompt + 参考图记录下来，供前端
            # 「生图模型输入 Prompt」折叠块展示（跳过已存在未重生成的视图）。
            if view_prompts:
                d["image_prompts"] = view_prompts
            if errors:
                d["errors"] = errors
            return d

        # ── 增量生图 + 增量落盘 ────────────────────────────────────────
        # 关键设计：前面 pre-persist 已经把 inherited + LLM 抽出的 N 条文本元
        # 素全部写进 registry（LLM 抽出的条目 image_paths 暂时为空）。这里
        # 用 _gen_one 并发跑生图，每跑完一条就 **就地更新 registry 里对应那条
        # 的 image_paths**，而 **不会** 让 registry 的总条目数缩水回去。
        #
        # 旧实现是个 bug 源头：用一个空 list `results` 起步，每次 as_completed
        # 完成后 append + 整体覆写 registry。这样从盘面上看 registry 的总
        # 条目数会从 (inherited 数) 单调递增到 (inherited + N) — 在中间每个
        # 时刻磁盘上每一条恰好都"有图"，前端 progress 就会显示成 4/4 ✓
        # 5/5 ✓ ……（误判已完成）。fix 后 registry 总条目数从一开始就是 N
        # 个（含尚未生图的占位），前端看到的是稳定的 y，x 单调从 inherited
        # 数增长到 inherited + N。
        rolling_results = list(_pre_results)
        # 建立 element_id → 在 rolling_results 里的索引，O(1) 定位每条更新位置。
        # 注意：同名条目（element_id 冲突）取最后一个的索引——KeyElementsExtractor
        # 已经保证抽出来的 elements 之间不重名；inherited 与 LLM 抽出条目同
        # element_id 时，pre-persist 时 inherited 在前、LLM 在后，map 里
        # 留 LLM 那条（生图完了直接覆盖那条占位），inherited 那条留在前面
        # 不动 — 这与下方 "Final merge" 兼容地保留了同名 inherited 不丢。
        _rid_to_idx: Dict[str, int] = {}
        for i, el in enumerate(rolling_results):
            if isinstance(el, dict):
                eid = el.get("element_id")
                if eid:
                    _rid_to_idx[eid] = i

        def _persist_rolling() -> None:
            try:
                with open(registry_path, "w", encoding="utf-8") as f:
                    json.dump(rolling_results, f, ensure_ascii=False, indent=2)
            except OSError:
                pass

        tasks_futures = [asyncio.ensure_future(_gen_one(el)) for el in elements]
        for future in asyncio.as_completed(tasks_futures):
            result = await future
            eid = result.get("element_id") if isinstance(result, dict) else None
            if eid and eid in _rid_to_idx:
                # 就地替换占位条目，**保留** registry 整体顺序与总条目数。
                rolling_results[_rid_to_idx[eid]] = result
            else:
                # LLM 抽出后 element_id 与 pre-persist 里没对上（罕见 —
                # 例如 element_id 在 model_dump 后变 None / KeyElementsExtractor
                # 内部重命名），fallback 到追加，保证不丢条目。
                rolling_results.append(result)
                if eid:
                    _rid_to_idx[eid] = len(rolling_results) - 1
            _persist_rolling()

        # Final merge: ensure inherited entries that LLM didn't re-discover are kept.
        # 与旧实现等价的防御逻辑 — rolling_results 是从 pre-persist 复制出来的
        # 全集，所以正常路径下 inherited 早就在 rolling_results 里；这里只在
        # rolling_results 缺失某条 inherited 时补回（仅当上面的 fallback 没把
        # 占位条目误覆盖时才会触发）。
        if cached_list:
            existing_ids = {r.get("element_id") for r in rolling_results if isinstance(r, dict)}
            preserved = 0
            for el in cached_list:
                if isinstance(el, dict) and el.get("_inherited"):
                    if el.get("element_id") not in existing_ids:
                        rolling_results.append(el)
                        preserved += 1
            if preserved:
                log_info(
                    f"🔗 补回 {preserved} 条继承关键元素 + 本集生图 "
                    f"{len(rolling_results) - preserved} 条"
                )

        results = rolling_results
        with open(registry_path, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        log_ok(f"☑️ key_elements_registry.json saved ({len(results)} entries)")

        from dramachain_agent.utils.metrics_tracker import record_stage_time
        record_stage_time(self.working_dir, "key_elements", None, time.time() - _t0)
        return results


    async def decompose_visual_description_for_single_shot_brief_description(
        self,
        shot_brief_description: ShotBriefDescription,
        characters: List[CharacterInScene],
        style: str = "",
        max_shot_duration: Optional[int] = None,
        reference_images: Optional[List] = None,
        available_key_elements: Optional[List[dict]] = None,
    ):
        shot_description_path = os.path.join(self.working_dir, "shots", f"{shot_brief_description.idx}", "shot_description.json")
        os.makedirs(os.path.dirname(shot_description_path), exist_ok=True)

        if os.path.exists(shot_description_path):
            with open(shot_description_path, 'r', encoding='utf-8') as f:
                shot_description = ShotDescription.model_validate(json.load(f))
            print(f"🚀 Loaded shot {shot_brief_description.idx} description from existing file.")
        else:
            shot_description = await self.storyboard_artist.decompose_visual_description(
                shot_brief_desc=shot_brief_description,
                characters=characters,
                style=style,
                max_shot_duration=max_shot_duration,
                reference_images=reference_images,
                force_internal_cuts=bool(getattr(self, "_composite_grid_enabled", False)),
                multi_panel_strategy=getattr(self, "_multi_panel_strategy", "grid2v"),
                # smartref 属 multiref 家族：decompose 同样走 multiref 分支（分配 scene+prop
                # key_element_ids、internal_cuts=[]），否则会退回标准模式导致 key_element_ids 为空。
                multiref_enabled=self._is_multiref_bundle_mode(),
                available_key_elements=available_key_elements,
                max_reference_images=getattr(self, "_max_reference_images", None),
                language=self._resolve_target_language(),
            )
            with open(shot_description_path, 'w', encoding='utf-8') as f:
                json.dump(shot_description.model_dump(), f, ensure_ascii=False, indent=4)
            print(f"✅ Decomposed visual description for shot {shot_brief_description.idx} and saved to {shot_description_path}.")

        self.shot_desc_events[shot_brief_description.idx].set()

        if self._shot_requires_last_frame(shot_description):
            self.frame_events[shot_brief_description.idx] = {
                "first_frame": asyncio.Event(),
                "last_frame": asyncio.Event(),
            }
        else:
            self.frame_events[shot_brief_description.idx] = {
                "first_frame": asyncio.Event(),
            }

        return shot_description
