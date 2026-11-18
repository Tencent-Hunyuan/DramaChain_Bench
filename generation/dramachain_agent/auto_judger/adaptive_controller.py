"""AdaptiveController — 自适应迭代控制器 (v4: 支持分阶段迭代 + 传统瀑布式)。

支持两种运行模式：

1. 分阶段模式 (staged) — 模拟 HITL，每阶段生成后立即优化，无需级联重生成：
     optimize_portraits  → optimize_frames (含跨镜头一致性) → optimize_videos → finalize_report

2. 传统瀑布模式 (legacy) — 全流程跑完再分层迭代（含级联重生成）：
     run_adaptive_loop (Phase 1 → cascade → Phase 2 → cascade → Phase 2.5 → Phase 3 → Phase 4)

每个 Phase 的内部迭代策略：
  第一次低分 → retry（不改 prompt，重生成 N 个候选选最优）
  仍然低分 → modify（VLM 分析+修改 prompt+重生成）
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import shutil
import time
from typing import TYPE_CHECKING, Any, Optional

from dramachain_agent.auto_judger.models import (
    AdaptiveIterationRecord,
    CandidateInfo,
    CandidateScore,
    CrossShotCoherenceResult,
    FileModification,
    FramePairConsistencyItem,
    FramePairConsistencyResult,
    ImprovementSuggestion,
    JudgeContext,
    JudgeResult,
    JudgerAPIError,
    ShotCoherenceIssue,
    WindowCoherenceResult,
)
from dramachain_agent.auto_judger.portrait_judger import PortraitGroupCandidate, PortraitJudger
from dramachain_agent.auto_judger.frame_judger import FrameJudger, PairedCandidateInfo
from dramachain_agent.auto_judger.video_judger import VideoJudger
from dramachain_agent.auto_judger.vlm_client import JudgerVLMClient, invalidate_image_cache, invalidate_video_cache
from dramachain_agent.utils.metrics_tracker import MetricsContext
from dramachain_agent.utils.log_utils import stage_banner, sub_stage, log_ok, log_info, log_warn, log_error, log_fail, short_path

if TYPE_CHECKING:
    from dramachain_agent.pipelines.script2video_pipeline import Script2VideoPipeline

logger = logging.getLogger(__name__)


class AdaptiveController:
    """全局自适应迭代控制器。"""

    def __init__(
        self,
        pipeline: "Script2VideoPipeline",
        vlm_client: JudgerVLMClient,
        score_threshold: int = 7,
        max_iterations: int = 3,
        max_portrait_iterations: int | None = None,
        max_frame_iterations: int | None = None,
        max_video_iterations: int | None = None,
        retry_candidates: int = 3,
        portrait_judger: PortraitJudger | None = None,
        frame_judger: FrameJudger | None = None,
        video_judger: VideoJudger | None = None,
    ):
        self.pipeline = pipeline
        self.vlm_client = vlm_client
        self.score_threshold = score_threshold
        self.max_iterations = max_iterations
        self._stage_max_iterations = {
            "portrait": max_portrait_iterations if max_portrait_iterations is not None else max_iterations,
            "frame": max_frame_iterations if max_frame_iterations is not None else max_iterations,
            "video": max_video_iterations if max_video_iterations is not None else max_iterations,
        }
        self.retry_candidates = retry_candidates

        self.portrait_judger = portrait_judger or PortraitJudger(vlm_client)
        self.frame_judger = frame_judger or FrameJudger(vlm_client)
        self.video_judger = video_judger or VideoJudger(vlm_client)

        self.iteration_log: list[AdaptiveIterationRecord] = []
        self._key_history: dict[str, list[dict]] = {}
        self._retry_history: dict[str, int] = {}
        self._global_iter: int = 0
        self._judge_events: list[dict] = []
        self._error_count: int = 0
        self._video_cascade_depth: int = 0
        self._passed_keys: set[str] = set()
        self._passed_results: dict[str, tuple] = {}
        self._best_known_scores: dict[str, int] = {}
        self._regen_pending_keys: set[str] = set()
        self._current_pre_action_scores: dict[str, int] | None = None
        self._key_frame_types: dict[str, str] = {}
        self._completed_stage_summaries: dict[str, dict] = {}
        self._candidate_count_lock = asyncio.Lock()
        self._scoring_sem = asyncio.Semaphore(5)

    @property
    def _script_ref_images_for_context(self) -> list[dict] | None:
        """Return pipeline script reference images if available, else None."""
        imgs = getattr(self.pipeline, '_script_ref_images', None)
        return imgs if imgs else None

    # ------------------------------------------------------------------
    # 实时进度推送（写 _judge_progress.json 供 Web 轮询读取）
    # ------------------------------------------------------------------

    def _emit_judge_progress(self, **kwargs):
        """Write real-time judge progress to _judge_progress.json for Web UI polling."""
        working_dir = getattr(self.pipeline, "working_dir", None)
        if not working_dir:
            return
        ts = time.strftime("%H:%M:%S")
        if "event" in kwargs:
            self._judge_events.append({"ts": ts, "msg": kwargs.pop("event")})
            if len(self._judge_events) > 40:
                self._judge_events = self._judge_events[-30:]
        progress = {
            "active": kwargs.get("active", True),
            "phase": kwargs.get("phase", ""),
            "phase_label": kwargs.get("phase_label", ""),
            "phase_idx": kwargs.get("phase_idx", 0),
            "total_phases": kwargs.get("total_phases", 4),
            "iteration": kwargs.get("iteration", 0),
            "max_iterations": kwargs.get("max_iterations", self._stage_max_iterations.get(kwargs.get("phase", ""), self.max_iterations)),
            "stage_max_iterations": self._stage_max_iterations,
            "status": kwargs.get("status", ""),
            "status_label": kwargs.get("status_label", ""),
            "scores": kwargs.get("scores", {}),
            "threshold": self.score_threshold,
            "passed_count": kwargs.get("passed_count", 0),
            "total_count": kwargs.get("total_count", 0),
            "current_action": kwargs.get("current_action"),
            "judging_keys": kwargs.get("judging_keys", []),
            "detail_scores": kwargs.get("detail_scores", {}),
            "pair_check_results": kwargs.get("pair_check_results", None),
            "coherence_results": kwargs.get("coherence_results", None),
            "repair_actions": kwargs.get("repair_actions", []),
            "strategy_used": kwargs.get("strategy_used", ""),
            "pre_action_scores": self._current_pre_action_scores,
            "error_count": self._error_count,
            "events": list(self._judge_events),
            "stage_summaries": self._completed_stage_summaries or None,
            "final_summary": kwargs.get("final_summary", None),
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        path = os.path.join(working_dir, "_judge_progress.json")
        try:
            os.makedirs(working_dir, exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                json.dump(progress, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.debug("Failed to write judge progress: %s", e)

    def _build_stage_summary(self, stage: str) -> dict | None:
        """Build summary for a single completed stage."""
        stage_labels = {"portrait": "肖像", "frame": "帧图", "video": "视频"}
        prefix = f"{stage}_"
        keys = {k: v for k, v in self._best_known_scores.items() if k.startswith(prefix)}
        if not keys:
            return None
        items = []
        for k, score in sorted(keys.items()):
            passed = score >= self.score_threshold
            item = {"key": k, "score": score, "passed": passed}
            ft = self._key_frame_types.get(k)
            if ft:
                item["frame_type"] = ft
            items.append(item)
        passed_count = sum(1 for i in items if i["passed"])
        total_count = len(items)
        last_rec = None
        for rec in reversed(self.iteration_log):
            if rec.stage == stage:
                last_rec = rec
                break
        strategy = last_rec.strategy_used if last_rec else ""
        return {
            "stage": stage,
            "label": stage_labels.get(stage, stage),
            "items": items,
            "passed_count": passed_count,
            "total_count": total_count,
            "strategy": strategy,
            "avg_score": round(sum(i["score"] for i in items) / total_count, 1) if total_count else 0,
        }

    def _build_final_summary(self) -> dict:
        """Build per-stage final results summary for the done panel.

        Rebuilds from ``_best_known_scores`` for up-to-date numbers while
        preserving the exit-strategy recorded in ``_completed_stage_summaries``
        (e.g. ``max_iter_reached``) which the iteration log does not store.
        """
        summary: dict[str, dict] = {}
        for stage in ("portrait", "frame", "video"):
            s = self._build_stage_summary(stage)
            if s:
                cached = self._completed_stage_summaries.get(stage)
                if cached and cached.get("strategy"):
                    s["strategy"] = cached["strategy"]
                summary[stage] = s
        return summary

    # ------------------------------------------------------------------
    # 主入口
    # ------------------------------------------------------------------

    async def run_adaptive_loop(
        self,
        characters: list,
        shot_descriptions: list,
        character_portraits_registry: dict,
        style: str = "",
        script: str = "",
    ) -> dict[str, Any]:
        """运行分层自适应迭代循环（portrait → frame → video 瀑布式）。"""
        working_dir = self.pipeline.working_dir
        try:
            return await self._run_adaptive_loop_inner(
                characters, shot_descriptions, character_portraits_registry,
                style, script,
            )
        except Exception:
            self._save_iteration_log(working_dir)
            raise

    async def _run_adaptive_loop_inner(
        self,
        characters: list,
        shot_descriptions: list,
        character_portraits_registry: dict,
        style: str = "",
        script: str = "",
    ) -> dict[str, Any]:
        working_dir = self.pipeline.working_dir
        global_iter = 0

        # ── Phase 1: Portrait ──
        stage_banner("Phase 1: Portrait 质量优化")
        MetricsContext.update_stage("auto_judger", sub_key="portrait_scoring")
        self._emit_judge_progress(
            phase="portrait", phase_label="Portrait 质量优化",
            phase_idx=1, status="started", status_label="阶段开始",
            event="🎨 Phase 1: Portrait 质量优化 开始",
        )
        global_iter, portrait_modified = await self._run_stage_loop(
            "portrait", global_iter, characters, shot_descriptions,
            character_portraits_registry, style, script,
        )

        # Cascade: portrait 修改 → 重生成受影响的 frame + video
        if portrait_modified:
            cascade = self._cascade_from_stage_changes(
                "portrait", portrait_modified, shot_descriptions, characters,
            )
            if cascade["frame"] or cascade["video"]:
                global_iter += 1
                print(f"\n  🔗 Portrait 级联重生成: {len(cascade['frame'])} frames, {len(cascade['video'])} videos")
                self._snapshot_before_regeneration(
                    global_iter, cascade, characters, shot_descriptions,
                    stage="portrait_cascade",
                )
                try:
                    await self._execute_regenerations(
                        cascade, characters, shot_descriptions,
                        character_portraits_registry, style, script,
                    )
                except RuntimeError:
                    raise
                except Exception as e:
                    logger.error("Portrait cascade regeneration failed: %s", e)

        # ── Phase 2: Frame ──
        stage_banner("Phase 2: Frame 质量优化")
        MetricsContext.update_stage("auto_judger", sub_key="frame_scoring")
        self._emit_judge_progress(
            phase="frame", phase_label="Frame 质量优化",
            phase_idx=2, status="started", status_label="阶段开始",
            event="🖼️ Phase 2: Frame 质量优化 开始",
        )
        global_iter, frame_modified = await self._run_stage_loop(
            "frame", global_iter, characters, shot_descriptions,
            character_portraits_registry, style, script,
        )

        # Cascade: frame 修改 → 更新 motion_desc → 重生成受影响的 video
        # motion_desc update: only for shots with actual description file changes
        # video regeneration: all modified shots (both retry and modify change frame images)
        if frame_modified:
            desc_changed = set()
            for rec in self.iteration_log:
                for mod in rec.file_modifications_applied:
                    if mod.field_path in ("ff_desc", "lf_desc"):
                        match = re.search(r"shots/(\d+)/", mod.file_path)
                        if match and match.group(1) in frame_modified:
                            desc_changed.add(match.group(1))
            if desc_changed:
                print(f"\n  🔗 Frame 级联: 更新 {len(desc_changed)} 个 shot 的 motion_desc (描述改动)")
                try:
                    await self._cascade_motion_desc_for_modified_frames(
                        desc_changed, shot_descriptions,
                    )
                except Exception as e:
                    logger.error("Frame cascade motion_desc update failed: %s", e)
            else:
                print(f"\n  🔗 Frame 级联: {len(frame_modified)} 个 shot 仅 retry 改动，跳过 motion_desc 更新")
            cascade = {"portrait": set(), "frame": set(), "video": frame_modified}
            global_iter += 1
            print(f"  🔗 Frame 级联重生成: {len(cascade['video'])} videos")
            self._snapshot_before_regeneration(
                global_iter, cascade, characters, shot_descriptions,
                stage="frame_cascade",
            )
            try:
                await self._execute_regenerations(
                    cascade, characters, shot_descriptions,
                    character_portraits_registry, style, script,
                )
            except RuntimeError:
                raise
            except Exception as e:
                logger.error("Frame cascade regeneration failed: %s", e)

        # ── Phase 3: Video ──
        stage_banner("Phase 3: Video 质量优化")
        MetricsContext.update_stage("auto_judger", sub_key="video_scoring")
        self._emit_judge_progress(
            phase="video", phase_label="Video 质量优化",
            phase_idx=3, status="started", status_label="阶段开始",
            event="🎬 Phase 3: Video 质量优化 开始",
        )
        global_iter, _ = await self._run_stage_loop(
            "video", global_iter, characters, shot_descriptions,
            character_portraits_registry, style, script,
        )

        # ── Phase 4: Save & done ──
        MetricsContext.update_stage("auto_judger", sub_key="final_report")
        self._save_iteration_log(working_dir)
        self._emit_judge_progress(
            active=False, phase="done", phase_label="全部完成",
            phase_idx=4, total_phases=4, status="done", status_label="Judge 完成",
            event="✅ AutoJudger 全部阶段完成",
            final_summary=self._build_final_summary(),
        )
        return {
            "iterations": len(self.iteration_log),
            "log_path": os.path.join(working_dir, "adaptive_iteration_log.json"),
        }

    # ------------------------------------------------------------------
    # 分阶段公有方法（staged 模式，由管线在每阶段完成后逐一调用）
    # ------------------------------------------------------------------

    async def optimize_portraits(
        self,
        characters: list,
        character_portraits_registry: dict,
        style: str = "",
        script: str = "",
        shot_descriptions: list | None = None,
    ) -> set[str]:
        """Phase 1: 迭代优化 Portraits 直到达标或停滞。

        在分阶段模式下调用，此时下游帧图/视频尚未生成，因此不做级联。
        返回被修改过的角色 identifier 集合。
        """
        stage_banner("[Staged] Phase 1: Portrait 质量优化")
        MetricsContext.update_stage("auto_judger", sub_key="portrait_scoring")
        self._emit_judge_progress(
            phase="portrait", phase_label="Portrait 质量优化",
            phase_idx=1, status="started", status_label="阶段开始",
            event="🎨 Phase 1: Portrait 质量优化 开始",
        )
        sd = shot_descriptions or []
        try:
            self._global_iter, portrait_modified = await self._run_stage_loop(
                "portrait", self._global_iter, characters, sd,
                character_portraits_registry, style, script,
            )
        except Exception:
            self._save_iteration_log(self.pipeline.working_dir)
            raise
        self._save_iteration_log(self.pipeline.working_dir)
        return portrait_modified

    async def optimize_frames(
        self,
        characters: list,
        shot_descriptions: list,
        character_portraits_registry: dict,
        style: str = "",
        script: str = "",
    ) -> set[str]:
        """Phase 2: 迭代优化 Frames（以首尾帧配对为评分单位）。

        在分阶段模式下调用，此时视频尚未生成，因此不做 video 级联。
        返回被修改过的 shot identifier 集合。
        """
        stage_banner("[Staged] Phase 2: Frame 质量优化（配对评分）")
        MetricsContext.update_stage("auto_judger", sub_key="frame_scoring")
        self._emit_judge_progress(
            phase="frame", phase_label="Frame 质量优化",
            phase_idx=2, status="started", status_label="阶段开始",
            event="🖼️ Phase 2: Frame 配对质量优化 开始",
        )
        try:
            self._global_iter, frame_modified = await self._run_stage_loop(
                "frame", self._global_iter, characters, shot_descriptions,
                character_portraits_registry, style, script,
            )
        except Exception:
            self._save_iteration_log(self.pipeline.working_dir)
            raise
        self._save_iteration_log(self.pipeline.working_dir)
        return frame_modified

    async def optimize_videos(
        self,
        characters: list,
        shot_descriptions: list,
        character_portraits_registry: dict,
        style: str = "",
        script: str = "",
    ) -> None:
        """Phase 5: 迭代优化 Videos 直到达标或停滞。"""
        stage_banner("[Staged] Phase 3: Video 质量优化")
        MetricsContext.update_stage("auto_judger", sub_key="video_scoring")
        self._emit_judge_progress(
            phase="video", phase_label="Video 质量优化",
            phase_idx=3, status="started", status_label="阶段开始",
            event="🎬 Phase 3: Video 质量优化 开始",
        )
        try:
            self._global_iter, _ = await self._run_stage_loop(
                "video", self._global_iter, characters, shot_descriptions,
                character_portraits_registry, style, script,
            )
        except Exception:
            self._save_iteration_log(self.pipeline.working_dir)
            raise
        self._save_iteration_log(self.pipeline.working_dir)

    async def optimize_video_transitions(
        self,
        characters: list,
        shot_descriptions: list,
        character_portraits_registry: dict,
        style: str = "",
        script: str = "",
    ) -> None:
        """Phase 5.5 (Staged): 跨 Shot 视频衔接连贯性检查与修复。"""
        stage_banner("[Staged] Phase 5.5: 跨 Shot 视频衔接连贯性检查")
        MetricsContext.update_stage("auto_judger", sub_key="video_transition")
        self._emit_judge_progress(
            phase="video_transition", phase_label="视频衔接检查",
            phase_idx=4, total_phases=4, status="started", status_label="阶段开始",
            event="🎬 Phase 5.5: 视频衔接检查 开始",
        )
        try:
            self._global_iter = await self._video_transition_fix(
                self._global_iter, shot_descriptions, characters,
                character_portraits_registry, style, script,
            )
        except Exception:
            self._save_iteration_log(self.pipeline.working_dir)
            raise
        self._save_iteration_log(self.pipeline.working_dir)

    async def finalize_report(
        self,
        characters: list,
        shot_descriptions: list,
        style: str = "",
        script: str = "",
    ) -> dict[str, Any]:
        """Phase 4: 保存迭代日志，关闭进度。"""
        MetricsContext.update_stage("auto_judger", sub_key="final_report")
        self._save_iteration_log(self.pipeline.working_dir)
        self._emit_judge_progress(
            active=False, phase="done", phase_label="全部完成",
            phase_idx=4, total_phases=4, status="done", status_label="Judge 完成",
            event="✅ AutoJudger 全部阶段完成",
            final_summary=self._build_final_summary(),
        )
        return {
            "iterations": len(self.iteration_log),
            "log_path": os.path.join(
                self.pipeline.working_dir, "adaptive_iteration_log.json",
            ),
        }

    # ------------------------------------------------------------------
    # 各阶段评分（单候选评分模式，并行 + 断点续跑 + 三视图组评判）
    # ------------------------------------------------------------------

    async def _score_portraits(
        self, characters, registry, style,
        all_results, all_contexts,
    ):
        """以角色为单位、三视图组整体评判肖像质量。"""
        _sem = self._scoring_sem

        async def _score_char(char):
            identifier = char.identifier_in_scene
            char_dir = os.path.join(
                self.pipeline.working_dir, "character_portraits",
                f"{char.idx}_{identifier}",
            )
            key = f"portrait_{identifier}"

            if key in self._passed_keys and key in self._passed_results:
                cached_result, cached_ctx = self._passed_results[key]
                score = max((s.score for s in cached_result.scores), default=0)
                print(f"    portrait/{identifier}: {score}/10 (passed, skipped)")
                return key, cached_result, cached_ctx

            save_path = os.path.join(char_dir, "portrait_group_judge_result.json")

            existing = self.portrait_judger.load_result(save_path)
            if existing is not None:
                score = max((s.score for s in existing.scores), default=0)
                print(f"    portrait/{identifier}: {score}/10 (cached)")
                desc = self._get_character_description(char)
                ref_materials = self._get_portrait_refs(registry, identifier, "all")
                ctx = JudgeContext(
                    stage="portrait", target_description=desc,
                    reference_materials=ref_materials, style=style,
                    character_name=identifier,
                    script_reference_images=self._script_ref_images_for_context,
                )
                return key, existing, ctx

            group = PortraitGroupCandidate(group_index=0)
            for view, attr in [("front", "front_path"), ("side", "side_path"), ("back", "back_path")]:
                path = os.path.join(char_dir, f"{view}.png")
                if os.path.isfile(path):
                    setattr(group, attr, path)

            if not (group.front_path or group.side_path or group.back_path):
                logger.warning("Portrait files missing for %s — scoring as 1", key)
                fail_result = JudgeResult(
                    stage="portrait", best_candidate_index=0,
                    scores=[CandidateScore(candidate_index=0, score=1, reasoning="产物文件缺失: 三视图均不存在")],
                    overall_analysis="产物文件缺失: 角色肖像三视图均不存在，无法评分",
                )
                ctx = JudgeContext(
                    stage="portrait", target_description=self._get_character_description(char),
                    reference_materials=[], style=style, character_name=identifier,
                    script_reference_images=self._script_ref_images_for_context,
                )
                return key, fail_result, ctx

            desc = self._get_character_description(char)
            ref_materials = self._get_portrait_refs(registry, identifier, "all")
            ctx = JudgeContext(
                stage="portrait", target_description=desc,
                reference_materials=ref_materials, style=style,
                character_name=identifier,
                script_reference_images=self._script_ref_images_for_context,
            )
            result = await self.portrait_judger.judge_groups(
                [group], ctx, force_evaluate=True,
            )
            self.portrait_judger.save_result(result, save_path)

            score = max((s.score for s in result.scores), default=0)
            print(f"    portrait/{identifier}: {score}/10")
            return key, result, ctx

        async def _throttled_score_char(c):
            async with _sem:
                return await _score_char(c)

        tasks = [_throttled_score_char(c) for c in characters]
        outcomes = await asyncio.gather(*tasks, return_exceptions=True)
        for outcome in outcomes:
            if outcome is None:
                continue
            if isinstance(outcome, Exception):
                logger.error("Portrait scoring failed: %s", outcome)
                self._error_count += 1
                continue
            key, result, ctx = outcome
            all_results[key] = result
            all_contexts[key] = ctx

    async def _score_frame_pairs(
        self, shot_descriptions, registry, style, script,
        all_results, all_contexts,
    ):
        """Score frames per-shot: paired (first+last) for medium/large, single for small."""
        _sem = self._scoring_sem

        async def _score_shot(sd):
            shot_idx = sd.idx
            shot_dir = os.path.join(self.pipeline.working_dir, "shots", str(shot_idx))
            key = f"frame_{shot_idx}"
            needs_last = self.pipeline._shot_requires_last_frame(sd)

            if key in self._passed_keys and key in self._passed_results:
                cached_result, cached_ctx = self._passed_results[key]
                score = max((s.score for s in cached_result.scores), default=0)
                print(f"    frame/shot_{shot_idx}: {score}/10 (passed, skipped)")
                return key, cached_result, cached_ctx

            ff_path = os.path.join(shot_dir, "first_frame.png")
            if not os.path.isfile(ff_path):
                logger.warning("First frame missing for %s — scoring as 1", key)
                fail_result = JudgeResult(
                    stage="frame", best_candidate_index=0,
                    scores=[CandidateScore(candidate_index=0, score=1, reasoning="产物文件缺失: first_frame.png")],
                    overall_analysis="产物文件 first_frame.png 不存在，无法评分",
                )
                ctx = JudgeContext(
                    stage="frame", target_description=sd.ff_desc,
                    reference_materials=[], style=style, script=script,
                    shot_description=sd.model_dump(), frame_type="frame_pair" if needs_last else "first_frame",
                    shot_idx=shot_idx, script_reference_images=self._script_ref_images_for_context,
                )
                return key, fail_result, ctx

            if needs_last:
                lf_path = os.path.join(shot_dir, "last_frame.png")
                if not os.path.isfile(lf_path):
                    logger.warning("Last frame missing for %s — scoring as 1", key)
                    fail_result = JudgeResult(
                        stage="frame", best_candidate_index=0,
                        scores=[CandidateScore(candidate_index=0, score=1, reasoning="产物文件缺失: last_frame.png")],
                        overall_analysis="产物文件 last_frame.png 不存在，无法评分",
                    )
                    ctx = JudgeContext(
                        stage="frame", target_description=sd.ff_desc,
                        reference_materials=[], style=style, script=script,
                        shot_description=sd.model_dump(), frame_type="frame_pair",
                        shot_idx=shot_idx, script_reference_images=self._script_ref_images_for_context,
                    )
                    return key, fail_result, ctx

            # Try cached result
            if needs_last:
                save_path = os.path.join(shot_dir, "frame_pair_judge_result.json")
            else:
                save_path = os.path.join(shot_dir, "first_frame_judge_result.json")

            existing = self.frame_judger.load_result(save_path)
            if existing is not None:
                score = max((s.score for s in existing.scores), default=0)
                label = "pair" if needs_last else "first_frame"
                print(f"    frame/shot_{shot_idx}/{label}: {score}/10 (cached)")
                ref_materials = self._get_frame_refs(shot_dir, "first_frame", registry, sd)
                ctx = JudgeContext(
                    stage="frame", target_description=sd.ff_desc,
                    reference_materials=ref_materials, style=style, script=script,
                    shot_description=sd.model_dump(),
                    frame_type="frame_pair" if needs_last else "first_frame",
                    shot_idx=shot_idx,
                    script_reference_images=self._script_ref_images_for_context,
                )
                return key, existing, ctx

            ref_materials = self._get_frame_refs(shot_dir, "first_frame", registry, sd)
            if needs_last:
                lf_refs = self._get_frame_refs(shot_dir, "last_frame", registry, sd)
                ref_materials = ref_materials + lf_refs

            if needs_last:
                pair = PairedCandidateInfo(
                    index=0,
                    first_frame_path=ff_path,
                    last_frame_path=os.path.join(shot_dir, "last_frame.png"),
                )
                ctx = JudgeContext(
                    stage="frame", target_description=sd.ff_desc,
                    reference_materials=ref_materials, style=style, script=script,
                    shot_description=sd.model_dump(),
                    frame_type="frame_pair", shot_idx=shot_idx,
                    script_reference_images=self._script_ref_images_for_context,
                )
                result = await self.frame_judger.judge_paired_candidates(
                    [pair], ctx, force_evaluate=True,
                )
            else:
                candidate = CandidateInfo(index=0, path=ff_path)
                ctx = JudgeContext(
                    stage="frame", target_description=sd.ff_desc,
                    reference_materials=ref_materials, style=style, script=script,
                    shot_description=sd.model_dump(),
                    frame_type="first_frame", shot_idx=shot_idx,
                    script_reference_images=self._script_ref_images_for_context,
                )
                result = await self.frame_judger.judge(
                    [candidate], ctx, force_evaluate=True,
                )

            self.frame_judger.save_result(result, save_path)
            score = max((s.score for s in result.scores), default=0)
            _ft = "frame_pair" if needs_last else "first_frame"
            self._key_frame_types[key] = _ft
            label = "pair" if needs_last else "first_frame"
            print(f"    frame/shot_{shot_idx}/{label}: {score}/10")
            return key, result, ctx

        async def _throttled_score_shot(sd):
            async with _sem:
                return await _score_shot(sd)

        tasks = [_throttled_score_shot(sd) for sd in shot_descriptions]
        outcomes = await asyncio.gather(*tasks, return_exceptions=True)
        for outcome in outcomes:
            if outcome is None:
                continue
            if isinstance(outcome, Exception):
                logger.error("Frame scoring failed: %s", outcome)
                self._error_count += 1
                continue
            key, result, ctx = outcome
            all_results[key] = result
            all_contexts[key] = ctx

    async def _score_videos(
        self, shot_descriptions, style, script,
        all_results, all_contexts,
    ):
        sd_by_idx = {sd.idx: sd for sd in shot_descriptions}
        sorted_sds = sorted(shot_descriptions, key=lambda sd: sd.idx)
        _idx_to_pos = {sd.idx: i for i, sd in enumerate(sorted_sds)}
        _sem = self._scoring_sem

        async def _score_single(sd):
            shot_idx = sd.idx
            shot_dir = os.path.join(self.pipeline.working_dir, "shots", str(shot_idx))
            key = f"video_{shot_idx}"

            if key in self._passed_keys and key in self._passed_results:
                cached_result, cached_ctx = self._passed_results[key]
                score = max((s.score for s in cached_result.scores), default=0)
                print(f"    video/shot_{shot_idx}: {score}/10 (passed, skipped)")
                return key, cached_result, cached_ctx

            video_path = os.path.join(shot_dir, "video.mp4")
            if not os.path.isfile(video_path):
                logger.warning("Video file missing for %s — scoring as 1", key)
                fail_result = JudgeResult(
                    stage="video", best_candidate_index=0,
                    scores=[CandidateScore(candidate_index=0, score=1, reasoning="产物文件缺失: video.mp4")],
                    overall_analysis="产物文件 video.mp4 不存在，无法评分",
                )
                ctx = JudgeContext(
                    stage="video", target_description=sd.motion_desc,
                    reference_materials=[], style=style, script=script,
                    shot_description=sd.model_dump(), shot_idx=shot_idx,
                    script_reference_images=self._script_ref_images_for_context,
                )
                return key, fail_result, ctx

            pos = _idx_to_pos.get(shot_idx, -1)
            prev_sd = sorted_sds[pos - 1] if pos > 0 else None
            next_sd = sorted_sds[pos + 1] if 0 <= pos < len(sorted_sds) - 1 else None
            prev_motion = prev_sd.motion_desc if prev_sd else ""
            next_motion = next_sd.motion_desc if next_sd else ""

            save_path = os.path.join(shot_dir, "video_judge_result.json")

            existing = self.video_judger.load_result(save_path)
            if existing is not None:
                score = max((s.score for s in existing.scores), default=0)
                print(f"    video/shot_{shot_idx}: {score}/10 (cached)")
                ref_materials = self._get_video_refs(shot_dir, sd)
                ctx = JudgeContext(
                    stage="video", target_description=sd.motion_desc,
                    reference_materials=ref_materials,
                    style=style, script=script,
                    shot_description=sd.model_dump(), shot_idx=shot_idx,
                    prev_shot_desc=prev_motion, next_shot_desc=next_motion,
                    script_reference_images=self._script_ref_images_for_context,
                )
                return key, existing, ctx

            # Collect all video candidates if available
            cand_dir = os.path.join(shot_dir, "video_candidates")
            candidates = []
            if os.path.isdir(cand_dir):
                cand_files = sorted(
                    [f for f in os.listdir(cand_dir) if f.endswith(".mp4")],
                    key=lambda x: int(re.search(r"(\d+)", x).group(1)) if re.search(r"(\d+)", x) else 0,
                )
                for i, fname in enumerate(cand_files):
                    cpath = os.path.join(cand_dir, fname)
                    if os.path.isfile(cpath):
                        candidates.append(CandidateInfo(index=i, path=cpath))

            # Fallback to single video.mp4 if no candidates directory
            if not candidates:
                candidates = [CandidateInfo(index=0, path=video_path)]

            ref_materials = self._get_video_refs(shot_dir, sd)

            ctx = JudgeContext(
                stage="video", target_description=sd.motion_desc,
                reference_materials=ref_materials, style=style, script=script,
                shot_description=sd.model_dump(), shot_idx=shot_idx,
                prev_shot_desc=prev_motion, next_shot_desc=next_motion,
                script_reference_images=self._script_ref_images_for_context,
            )
            result = await self.video_judger.judge(
                candidates, ctx, force_evaluate=(len(candidates) == 1),
            )
            self.video_judger.save_result(result, save_path)

            score = max((s.score for s in result.scores), default=0)
            n_cands = len(candidates)
            print(f"    video/shot_{shot_idx}: {score}/10 ({n_cands} candidate{'s' if n_cands > 1 else ''})")
            return key, result, ctx

        async def _throttled_score_single(sd):
            async with _sem:
                return await _score_single(sd)

        tasks = [_throttled_score_single(sd) for sd in shot_descriptions]
        outcomes = await asyncio.gather(*tasks, return_exceptions=True)
        for outcome in outcomes:
            if outcome is None:
                continue
            if isinstance(outcome, Exception):
                logger.error("Video scoring failed: %s", outcome)
                self._error_count += 1
                continue
            key, result, ctx = outcome
            all_results[key] = result
            all_contexts[key] = ctx

    # ------------------------------------------------------------------
    # Dialogue / line protection — shared-stage content is immutable
    # ------------------------------------------------------------------

    # Fields that must NEVER be modified by the adaptive controller.
    # audio_desc contains dialogue lines finalised in the shared stage.
    PROTECTED_FIELDS: set[str] = {"audio_desc", "visual_desc"}

    @staticmethod
    def _extract_dialogue_segments(text: str) -> list[str]:
        """Extract dialogue segments from a description string.

        Recognised patterns:
          - says: "..."  /  says: '...'
          - Narration: "..."  /  Narration: '...'
          - [Speaker] Name (Emotion): ...
          - quoted speech "..." preceded by character action verbs

        Returns a list of raw dialogue strings (the quoted content only).
        """
        segments: list[str] = []
        # Pattern 1: says: "..." or says: '...'
        for m in re.finditer(r'says:\s*["\'](.+?)["\']', text):
            segments.append(m.group(1))
        # Pattern 2: Narration: "..." or Narration: '...'
        for m in re.finditer(r'Narration:\s*["\'](.+?)["\']', text):
            segments.append(m.group(1))
        # Pattern 3: [Speaker] Name (Emotion): dialogue text (until newline)
        for m in re.finditer(r'\[Speaker\]\s*[^:]+:\s*(.+)', text):
            segments.append(m.group(1).strip())
        return segments

    @classmethod
    def _verify_dialogue_preserved(cls, old_text: str, new_text: str) -> tuple[bool, list[str]]:
        """Check that all dialogue segments in *old_text* are present in *new_text*.

        Returns (all_preserved, list_of_missing_segments).
        """
        old_segments = cls._extract_dialogue_segments(old_text)
        if not old_segments:
            return True, []
        missing = [seg for seg in old_segments if seg not in new_text]
        return len(missing) == 0, missing

    @staticmethod
    def _extract_narrative_elements(text: str) -> tuple[list[str], list[str]]:
        """Extract narrative core elements from a description for preservation checking.

        Returns (character_actions, scene_keywords):
          - character_actions: "<Character> + verb phrase" patterns
          - scene_keywords: key nouns/locations extracted from the text
        """
        character_actions: list[str] = []
        # Pattern: <CharName> followed by action verbs (Chinese or English)
        for m in re.finditer(r'<([^>]+)>\s*(?:\([^)]*\)\s*)?([^<\n,，。.;；]{4,60})', text):
            char_name = m.group(1).strip()
            action = m.group(2).strip()
            # Skip if it's just a dialogue marker
            if action.startswith(('says:', 'Narration:')):
                continue
            character_actions.append(f"<{char_name}> {action}")

        scene_keywords: list[str] = []
        return character_actions, scene_keywords

    @classmethod
    def _verify_narrative_preserved(cls, old_text: str, new_text: str) -> tuple[bool, list[str]]:
        """Verify that core narrative elements are preserved in the new text.

        Checks:
        1. Character action references are retained (fuzzy: character name must appear)
        2. Text similarity is above threshold (rejects wholesale rewrites)

        Returns (preserved, list_of_issues).
        """
        issues: list[str] = []
        old_actions, _ = cls._extract_narrative_elements(old_text)

        # Check 1: character names from action patterns must still appear
        for action in old_actions:
            char_match = re.match(r'<([^>]+)>', action)
            if char_match:
                char_name = char_match.group(1)
                if char_name not in new_text:
                    issues.append(f"角色 <{char_name}> 在修改后的描述中消失")

        # Check 2: text similarity — reject if new text diverges too much
        # Use simple word overlap ratio as a fast proxy
        old_words = set(re.findall(r'[\w\u4e00-\u9fff]+', old_text.lower()))
        new_words = set(re.findall(r'[\w\u4e00-\u9fff]+', new_text.lower()))
        if old_words:
            overlap = len(old_words & new_words) / len(old_words)
            if overlap < 0.35:
                issues.append(f"文本相似度过低 ({overlap:.0%})，修改幅度过大可能偏离原始叙事")

        return len(issues) == 0, issues

    # ------------------------------------------------------------------
    # 改进建议增强：自动生成 FileModification
    # ------------------------------------------------------------------

    def _enrich_suggestions_with_file_mods(
        self,
        suggestions: list[ImprovementSuggestion],
        result: JudgeResult,
        context: JudgeContext,
        shot_descriptions: list,
    ):
        """根据 VLM 返回的改进建议，自动推断需要修改的文件和字段。"""
        for s in suggestions:
            if s.file_modifications:
                continue

            if s.target_stage == "frame" and s.suggested_prompt_modification:
                try:
                    shot_idx = int(s.target_identifier)
                except (ValueError, TypeError):
                    continue
                sd_path = os.path.join(
                    self.pipeline.working_dir, "shots", str(shot_idx),
                    "shot_description.json",
                )
                if not os.path.isfile(sd_path):
                    continue

                field = "ff_desc" if context.frame_type == "first_frame" else "lf_desc"
                old_val = context.target_description
                new_val = s.suggested_prompt_modification

                # ── Dialogue protection ──
                preserved, missing = self._verify_dialogue_preserved(old_val, new_val)
                if not preserved:
                    logger.warning(
                        "Dialogue protection: VLM suggestion for shot %d/%s drops dialogue lines %s — skipping modification",
                        shot_idx, field, missing,
                    )
                    print(f"      ⚠️ 台词保护: shot_{shot_idx}/{field} 的修改建议丢失了台词内容，已拒绝该修改")
                    continue

                # ── Narrative protection ──
                narr_ok, narr_issues = self._verify_narrative_preserved(old_val, new_val)
                if not narr_ok:
                    logger.warning(
                        "Narrative protection: VLM suggestion for shot %d/%s violates narrative constraints: %s — skipping",
                        shot_idx, field, narr_issues,
                    )
                    print(f"      🛡️ 叙事保护: shot_{shot_idx}/{field} 的修改建议偏离原始叙事: {'; '.join(narr_issues)}，已拒绝")
                    continue

                s.file_modifications.append(FileModification(
                    file_path=os.path.relpath(sd_path, self.pipeline.working_dir),
                    field_path=field,
                    action="update",
                    old_value=old_val,
                    new_value=new_val,
                    reason=s.issue_description,
                ))

            elif s.target_stage == "video" and s.suggested_prompt_modification:
                try:
                    shot_idx = int(s.target_identifier)
                except (ValueError, TypeError):
                    continue
                sd_path = os.path.join(
                    self.pipeline.working_dir, "shots", str(shot_idx),
                    "shot_description.json",
                )
                if not os.path.isfile(sd_path):
                    continue
                old_val = context.shot_description.get("motion_desc", "")
                new_val = s.suggested_prompt_modification

                # ── Dialogue protection: verify lines are preserved ──
                preserved, missing = self._verify_dialogue_preserved(old_val, new_val)
                if not preserved:
                    logger.warning(
                        "Dialogue protection: VLM suggestion for shot %d/motion_desc drops dialogue lines %s — skipping modification",
                        shot_idx, missing,
                    )
                    print(f"      ⚠️ 台词保护: shot_{shot_idx}/motion_desc 的修改建议丢失了台词内容，已拒绝该修改")
                    continue

                # ── Narrative protection: verify core narrative elements preserved ──
                narr_ok, narr_issues = self._verify_narrative_preserved(old_val, new_val)
                if not narr_ok:
                    logger.warning(
                        "Narrative protection: VLM suggestion for shot %d/motion_desc violates narrative constraints: %s — skipping",
                        shot_idx, narr_issues,
                    )
                    print(f"      🛡️ 叙事保护: shot_{shot_idx}/motion_desc 的修改建议偏离原始叙事: {'; '.join(narr_issues)}，已拒绝")
                    continue

                s.file_modifications.append(FileModification(
                    file_path=os.path.relpath(sd_path, self.pipeline.working_dir),
                    field_path="motion_desc",
                    action="update",
                    old_value=old_val,
                    new_value=new_val,
                    reason=s.issue_description,
                ))

            elif s.target_stage == "portrait" and s.suggested_prompt_modification:
                char_name = s.target_identifier
                chars_path = os.path.join(self.pipeline.working_dir, "characters.json")
                if not os.path.isfile(chars_path):
                    continue
                try:
                    with open(chars_path, "r", encoding="utf-8") as f:
                        chars_data = json.load(f)
                except Exception:
                    continue
                char_idx = None
                for i, c in enumerate(chars_data):
                    if c.get("identifier_in_scene") == char_name:
                        char_idx = i
                        break
                if char_idx is None:
                    continue
                old_val = chars_data[char_idx].get("static_features", "")
                new_val = s.suggested_prompt_modification

                s.file_modifications.append(FileModification(
                    file_path="characters.json",
                    field_path=f"{char_idx}.static_features",
                    action="update",
                    old_value=old_val,
                    new_value=new_val,
                    reason=s.issue_description,
                ))

    # ------------------------------------------------------------------
    # 文件修改执行
    # ------------------------------------------------------------------

    def _apply_file_modification(self, mod: FileModification, working_dir: str) -> bool:
        """执行单个文件修改动作。"""
        # ── Protected field guard: reject modifications to immutable fields ──
        if mod.field_path:
            final_field = mod.field_path.split(".")[-1]
            if final_field in self.PROTECTED_FIELDS:
                logger.warning(
                    "Dialogue protection: rejected modification to protected field '%s' in %s",
                    mod.field_path, mod.file_path,
                )
                print(f"      🛡️ 台词保护: 拒绝修改受保护字段 '{mod.field_path}' ({mod.file_path})")
                return False

        abs_path = os.path.join(working_dir, mod.file_path)
        if not os.path.isfile(abs_path):
            logger.warning("File not found for modification: %s", abs_path)
            return False

        try:
            if abs_path.endswith(".json") and mod.field_path:
                with open(abs_path, "r", encoding="utf-8") as f:
                    data = json.load(f)

                keys = mod.field_path.split(".")
                obj = data
                for k in keys[:-1]:
                    if k.isdigit() and isinstance(obj, list):
                        idx = int(k)
                        if 0 <= idx < len(obj):
                            obj = obj[idx]
                        else:
                            logger.warning("List index %s out of range in %s", k, abs_path)
                            return False
                    elif isinstance(obj, dict) and k in obj:
                        obj = obj[k]
                    else:
                        logger.warning("Field path %s not found in %s", mod.field_path, abs_path)
                        return False

                final_key = keys[-1]
                if final_key.isdigit() and isinstance(obj, list):
                    idx = int(final_key)
                    if 0 <= idx < len(obj):
                        obj[idx] = mod.new_value
                    else:
                        logger.warning("List index %s out of range", final_key)
                        return False
                elif isinstance(obj, dict):
                    obj[final_key] = mod.new_value
                else:
                    logger.warning("Cannot set field %s on non-dict/list", final_key)
                    return False

                if final_key == "motion_desc" and isinstance(data, dict):
                    data.pop("_video_prompt_override", None)

                with open(abs_path, "w", encoding="utf-8") as f:
                    json.dump(data, f, ensure_ascii=False, indent=4)
                return True

            else:
                logger.warning("Unsupported file modification: non-JSON or missing field_path for %s", abs_path)
                return False

        except Exception as e:
            logger.error("Failed to apply modification to %s: %s", abs_path, e)
            return False

    def _sync_file_mods_to_memory(
        self,
        applied_mods: list[FileModification],
        shot_descriptions: list,
        characters: list | None = None,
    ):
        """将已执行的文件修改同步回内存对象（ShotDescription / CharacterInScene）。"""
        sd_by_idx = {sd.idx: sd for sd in shot_descriptions}
        for mod in applied_mods:
            # Sync shot_description changes
            match = re.search(r"shots/(\d+)/shot_description\.json", mod.file_path)
            if match and mod.field_path:
                shot_idx = int(match.group(1))
                sd = sd_by_idx.get(shot_idx)
                if sd is None:
                    continue
                field = mod.field_path.split(".")[-1]
                if hasattr(sd, field):
                    setattr(sd, field, mod.new_value)
                    logger.info(
                        "Synced shot %d field '%s' to in-memory ShotDescription",
                        shot_idx, field,
                    )
                continue

            # Sync characters.json changes to in-memory CharacterInScene
            if mod.file_path == "characters.json" and mod.field_path and characters:
                keys = mod.field_path.split(".")
                if len(keys) >= 2 and keys[0].isdigit():
                    char_idx = int(keys[0])
                    field = keys[-1]
                    if 0 <= char_idx < len(characters):
                        char = characters[char_idx]
                        if hasattr(char, field):
                            setattr(char, field, mod.new_value)
                            logger.info(
                                "Synced character[%d] field '%s' to in-memory CharacterInScene",
                                char_idx, field,
                            )

    # ------------------------------------------------------------------
    # Frame -> motion_desc cascade
    # ------------------------------------------------------------------

    async def _cascade_motion_desc_for_modified_frames(
        self,
        modified_shot_ids: set[str],
        shot_descriptions: list,
    ):
        """When ff_desc/lf_desc are modified, regenerate motion_desc + variation_type.

        Prevents stale motion descriptions from being used for video
        generation and evaluation after frame descriptions are rewritten.
        """
        if not modified_shot_ids:
            return

        from dramachain_agent.agents.storyboard_artist import StoryboardArtist

        sd_by_idx = {sd.idx: sd for sd in shot_descriptions}
        artist = StoryboardArtist(chat_model=self.pipeline.chat_model)

        for shot_id_str in modified_shot_ids:
            shot_idx = int(shot_id_str)
            sd = sd_by_idx.get(shot_idx)
            if sd is None:
                continue

            shot_dir = os.path.join(
                self.pipeline.working_dir, "shots", str(shot_idx),
            )
            desc_path = os.path.join(shot_dir, "shot_description.json")
            if not os.path.isfile(desc_path):
                continue

            try:
                with open(desc_path, "r", encoding="utf-8") as f:
                    raw = json.load(f)

                ff_desc = raw.get("ff_desc", "")
                lf_desc = raw.get("lf_desc", "")
                visual_desc = raw.get("visual_desc", "")
                if not visual_desc:
                    continue

                result = await artist.regenerate_motion_desc(
                    ff_desc=ff_desc, lf_desc=lf_desc, visual_desc=visual_desc,
                )

                with open(desc_path, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                raw["motion_desc"] = result["motion_desc"]
                if result.get("variation_type"):
                    raw["variation_type"] = result["variation_type"]
                raw.pop("_video_prompt_override", None)
                with open(desc_path, "w", encoding="utf-8") as f:
                    json.dump(raw, f, ensure_ascii=False, indent=4)

                sd.motion_desc = result["motion_desc"]
                if result.get("variation_type") and hasattr(sd, "variation_type"):
                    sd.variation_type = result["variation_type"]

                logger.info(
                    "Cascaded motion_desc + variation_type for shot %d "
                    "after frame description change", shot_idx,
                )
            except Exception as exc:
                logger.warning(
                    "Failed to cascade motion_desc for shot %d: %s",
                    shot_idx, exc,
                )

    # ------------------------------------------------------------------
    # 智能级联
    # ------------------------------------------------------------------

    def _find_low_score_keys(
        self, all_results: dict[str, JudgeResult], stage_filter: str | None = None,
    ) -> list[str]:
        low = []
        for key, result in all_results.items():
            if stage_filter and result.stage != stage_filter:
                continue
            if not result.scores:
                continue
            best = max(s.score for s in result.scores)
            if best < self.score_threshold:
                low.append(key)
        return low

    def _compute_cascade_targets(
        self, suggestions, shot_descriptions, characters, registry,
    ) -> dict[str, set]:
        """返回 {stage: set_of_identifiers} 需要重生成的目标。"""
        targets: dict[str, set] = {"portrait": set(), "frame": set(), "video": set()}

        for s in suggestions:
            targets[s.target_stage].add(s.target_identifier)

        if targets["portrait"]:
            affected_chars = targets["portrait"]
            for sd in shot_descriptions:
                visible_char_idxs = set(sd.ff_vis_char_idxs) | set(sd.lf_vis_char_idxs)
                for char_idx in visible_char_idxs:
                    if char_idx < len(characters) and characters[char_idx].identifier_in_scene in affected_chars:
                        targets["frame"].add(str(sd.idx))
                        targets["video"].add(str(sd.idx))
                        break

        for shot_id in list(targets["frame"]):
            targets["video"].add(shot_id)

        return targets

    def _snapshot_before_regeneration(
        self, iteration: int, targets: dict[str, set],
        characters: list, shot_descriptions: list,
        stage: str = "", sub_iteration: int = 0,
    ):
        """在重生成前，将即将被替换的产物复制到快照目录（保留原文件，防止重试失败时丢失）。

        归档包括主产物文件（PNG/MP4）、judge result、selector output，
        以及 candidates 目录（如存在），方便版本回溯和恢复。
        """
        working_dir = self.pipeline.working_dir
        snap_dir = os.path.join(working_dir, "_adaptive_snapshots", f"iter_{iteration}")
        if os.path.isdir(snap_dir):
            manifest_path = os.path.join(snap_dir, "manifest.json")
            if os.path.isfile(manifest_path):
                logger.info("Snapshot dir %s already complete, skipping", snap_dir)
                return
            logger.warning("Snapshot dir %s exists but no manifest (incomplete?) — re-snapshotting", snap_dir)
            shutil.rmtree(snap_dir)

        has_any = False

        for char_name in targets.get("portrait", set()):
            char = next((c for c in characters if c.identifier_in_scene == char_name), None)
            if char is None:
                continue
            src_dir = os.path.join(
                working_dir, "character_portraits", f"{char.idx}_{char_name}",
            )
            dst_dir = os.path.join(
                snap_dir, "character_portraits", f"{char.idx}_{char_name}",
            )
            files_to_move = []
            for view in ("front", "side", "back"):
                files_to_move.append(f"{view}.png")
                files_to_move.append(f"{view}_judge_result.json")
            files_to_move.append("portrait_group_judge_result.json")

            for fname in files_to_move:
                src = os.path.join(src_dir, fname)
                if os.path.isfile(src):
                    os.makedirs(dst_dir, exist_ok=True)
                    shutil.copy2(src, os.path.join(dst_dir, fname))
                    has_any = True

            for view in ("front", "side", "back"):
                cand_src = os.path.join(src_dir, f"{view}_candidates")
                if os.path.isdir(cand_src) and os.listdir(cand_src):
                    cand_dst = os.path.join(dst_dir, f"{view}_candidates")
                    shutil.copytree(cand_src, cand_dst, dirs_exist_ok=True)
                    has_any = True

        sd_by_idx = {sd.idx: sd for sd in shot_descriptions}
        for shot_id_str in targets.get("frame", set()):
            shot_idx = int(shot_id_str)
            sd = sd_by_idx.get(shot_idx)
            if sd is None:
                continue
            src_dir = os.path.join(working_dir, "shots", str(shot_idx))
            dst_dir = os.path.join(snap_dir, "shots", str(shot_idx))

            for frame_type in self.pipeline._required_frame_types(sd):
                for fname in (
                    f"{frame_type}.png",
                    f"{frame_type}_judge_result.json",
                    f"{frame_type}_selector_output.json",
                ):
                    src = os.path.join(src_dir, fname)
                    if os.path.isfile(src):
                        os.makedirs(dst_dir, exist_ok=True)
                        shutil.copy2(src, os.path.join(dst_dir, fname))
                        has_any = True

                cand_src = os.path.join(src_dir, f"{frame_type}_candidates")
                if os.path.isdir(cand_src) and os.listdir(cand_src):
                    cand_dst = os.path.join(dst_dir, f"{frame_type}_candidates")
                    shutil.copytree(cand_src, cand_dst, dirs_exist_ok=True)
                    has_any = True

            pair_judge = os.path.join(src_dir, "frame_pair_judge_result.json")
            if os.path.isfile(pair_judge):
                os.makedirs(dst_dir, exist_ok=True)
                shutil.copy2(pair_judge, os.path.join(dst_dir, "frame_pair_judge_result.json"))
                has_any = True

        for shot_id_str in targets.get("video", set()):
            shot_idx = int(shot_id_str)
            src_dir = os.path.join(working_dir, "shots", str(shot_idx))
            dst_dir = os.path.join(snap_dir, "shots", str(shot_idx))

            for fname in ("video.mp4", "video_judge_result.json"):
                src = os.path.join(src_dir, fname)
                if os.path.isfile(src):
                    os.makedirs(dst_dir, exist_ok=True)
                    shutil.copy2(src, os.path.join(dst_dir, fname))
                    has_any = True

            cand_src = os.path.join(src_dir, "video_candidates")
            if os.path.isdir(cand_src) and os.listdir(cand_src):
                cand_dst = os.path.join(dst_dir, "video_candidates")
                shutil.copytree(cand_src, cand_dst, dirs_exist_ok=True)
                has_any = True

        if has_any:
            manifest = {
                "iteration": iteration,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "stage": stage,
                "sub_iteration": sub_iteration,
                "portrait_targets": sorted(targets.get("portrait", set())),
                "frame_targets": sorted(targets.get("frame", set())),
                "video_targets": sorted(targets.get("video", set())),
            }
            os.makedirs(snap_dir, exist_ok=True)
            with open(os.path.join(snap_dir, "manifest.json"), "w", encoding="utf-8") as f:
                json.dump(manifest, f, ensure_ascii=False, indent=2)
            print(f"  📸 已归档迭代 #{iteration} 快照 → {snap_dir}")

    async def _execute_regenerations(
        self, targets, characters, shot_descriptions,
        registry, style, script,
    ) -> tuple[list[str], list[str]]:
        """Execute regeneration for targets (shot-level parallel). Returns (actions, failures)."""
        actions: list[str] = []
        failures: list[str] = []
        _regen_sem = asyncio.Semaphore(3)

        for char_name in targets.get("portrait", set()):
            char = next((c for c in characters if c.identifier_in_scene == char_name), None)
            if char is None:
                continue
            char_dir = os.path.join(
                self.pipeline.working_dir, "character_portraits",
                f"{char.idx}_{char_name}",
            )
            self._clean_portrait_group_artifacts(char_dir)

            try:
                print(f"  🔄 重生成角色肖像: {char_name}")
                new_reg = await self.pipeline.generate_portraits_for_single_character(char, style)
                registry.update(new_reg)
                reg_path = os.path.join(self.pipeline.working_dir, "character_portraits_registry.json")
                with open(reg_path, "w", encoding="utf-8") as f:
                    json.dump(registry, f, ensure_ascii=False, indent=4)
                actions.append(f"regen_portrait:{char_name}")
            except Exception as e:
                logger.error("Failed to regenerate portrait for %s: %s", char_name, e)
                self._restore_portraits_from_snapshot(char_dir)
                failures.append(f"portrait:{char_name}")
                print(f"  ❌ 重生成角色肖像失败: {char_name} — {e}")

        sd_by_idx = {sd.idx: sd for sd in shot_descriptions}

        async def _regen_frame(shot_id_str):
            async with _regen_sem:
                shot_idx = int(shot_id_str)
                sd = sd_by_idx.get(shot_idx)
                if sd is None:
                    return None
                shot_dir = os.path.join(self.pipeline.working_dir, "shots", str(shot_idx))
                _frame_types = list(self.pipeline._required_frame_types(sd))
                for ft in _frame_types:
                    self._clean_frame_artifacts(shot_dir, ft)
                try:
                    print(f"  🔄 重生成帧图: shot_{shot_idx}")
                    await self.pipeline.regenerate_frames_for_single_shot(
                        shot_description=sd,
                        characters=characters,
                        character_portraits_registry=registry,
                    )
                    return ("ok", f"regen_frame:{shot_idx}", shot_dir, _frame_types)
                except Exception as e:
                    logger.error("Failed to regenerate frames for shot %d: %s", shot_idx, e)
                    self._restore_frames_from_snapshot(shot_dir, _frame_types)
                    print(f"  ❌ 重生成帧图失败: shot_{shot_idx} — {e}")
                    return ("fail", f"frame:{shot_idx}", shot_dir, _frame_types)

        frame_targets = list(targets.get("frame", set()))
        if frame_targets:
            frame_results = await asyncio.gather(*[_regen_frame(s) for s in frame_targets], return_exceptions=True)
            for r in frame_results:
                if r is None or isinstance(r, Exception):
                    if isinstance(r, Exception):
                        logger.error("Frame regen task error: %s", r)
                    continue
                if r[0] == "ok":
                    actions.append(r[1])
                else:
                    failures.append(r[1])

        async def _regen_video(shot_id_str):
            async with _regen_sem:
                shot_idx = int(shot_id_str)
                sd = sd_by_idx.get(shot_idx)
                if sd is None:
                    return None
                shot_dir = os.path.join(self.pipeline.working_dir, "shots", str(shot_idx))
                self._clean_video_artifacts(shot_dir)
                try:
                    print(f"  🔄 重生成视频: shot_{shot_idx}")
                    await self.pipeline.regenerate_video_for_single_shot(sd, overwrite=True)
                    return ("ok", f"regen_video:{shot_idx}")
                except Exception as e:
                    logger.error("Failed to regenerate video for shot %d: %s", shot_idx, e)
                    self._restore_video_from_snapshot(shot_dir)
                    print(f"  ❌ 重生成视频失败: shot_{shot_idx} — {e}")
                    return ("fail", f"video:{shot_idx}")

        video_targets = list(targets.get("video", set()))
        if video_targets:
            video_results = await asyncio.gather(*[_regen_video(s) for s in video_targets], return_exceptions=True)
            for r in video_results:
                if r is None or isinstance(r, Exception):
                    if isinstance(r, Exception):
                        logger.error("Video regen task error: %s", r)
                    continue
                if r[0] == "ok":
                    actions.append(r[1])
                else:
                    failures.append(r[1])

        if failures and not actions:
            raise RuntimeError(
                f"重生成全部失败 ({len(failures)} 项): {', '.join(failures)}"
            )

        return actions, failures

    # ------------------------------------------------------------------
    # 参考素材构建
    # ------------------------------------------------------------------

    @staticmethod
    def _get_character_description(char) -> str:
        parts = [f"Character: {char.identifier_in_scene}"]
        if hasattr(char, "static_features") and char.static_features:
            parts.append(f"Appearance: {char.static_features}")
        return "\n".join(parts)

    @staticmethod
    def _get_portrait_refs(registry, identifier, view) -> list[tuple[str, str]]:
        refs = []
        entry = registry.get(identifier)
        if not isinstance(entry, dict):
            return refs
        for v, info in entry.items():
            if v == view:
                continue
            path = info.get("path", "")
            desc = info.get("description", "")
            if path and os.path.exists(path):
                refs.append((path, desc))
        return refs

    @staticmethod
    def _get_frame_refs(shot_dir, frame_type, registry, sd) -> list[tuple[str, str]]:
        refs = []
        selector_path = os.path.join(shot_dir, f"{frame_type}_selector_output.json")
        if os.path.isfile(selector_path):
            try:
                with open(selector_path, "r", encoding="utf-8") as f:
                    selector = json.load(f)
                pairs = selector.get("reference_image_path_and_text_pairs", [])
                for pair in pairs:
                    if isinstance(pair, (list, tuple)) and len(pair) >= 2:
                        if os.path.exists(pair[0]):
                            refs.append((pair[0], pair[1]))
            except Exception:
                pass
        return refs

    @staticmethod
    def _get_video_refs(shot_dir, sd) -> list[tuple[str, str]]:
        refs = []
        ff_path = os.path.join(shot_dir, "first_frame.png")
        if os.path.exists(ff_path):
            refs.append((ff_path, f"First frame for shot {sd.idx}"))
        lf_path = os.path.join(shot_dir, "last_frame.png")
        if os.path.exists(lf_path):
            refs.append((lf_path, f"Last frame for shot {sd.idx}"))
        return refs

    def _get_judger_for_stage(self, stage: str):
        return {"portrait": self.portrait_judger, "frame": self.frame_judger, "video": self.video_judger}.get(stage)

    def _get_candidate_visual_paths(
        self, stage: str, context: JudgeContext, characters: list,
    ) -> tuple[list[str] | None, list[str] | None]:
        """提取当前候选的图片/视频路径，供 analyze_for_improvement 传给 VLM。"""
        if stage == "portrait":
            identifier = context.character_name
            char = next(
                (c for c in characters if c.identifier_in_scene == identifier), None,
            )
            if char is None:
                return None, None
            char_dir = os.path.join(
                self.pipeline.working_dir, "character_portraits",
                f"{char.idx}_{identifier}",
            )
            images = [
                os.path.join(char_dir, f"{v}.png")
                for v in ("front", "side", "back")
                if os.path.isfile(os.path.join(char_dir, f"{v}.png"))
            ]
            return images or None, None

        if stage == "frame":
            shot_dir = os.path.join(
                self.pipeline.working_dir, "shots", str(context.shot_idx),
            )
            img = os.path.join(shot_dir, f"{context.frame_type}.png")
            return ([img] if os.path.isfile(img) else None), None

        if stage == "video":
            shot_dir = os.path.join(
                self.pipeline.working_dir, "shots", str(context.shot_idx),
            )
            vid = os.path.join(shot_dir, "video.mp4")
            return None, ([vid] if os.path.isfile(vid) else None)

        return None, None

    # ------------------------------------------------------------------
    # 分层迭代核心
    # ------------------------------------------------------------------

    async def _process_single_low_key(
        self, key, stage, all_results, all_contexts,
        characters, shot_descriptions, registry, style, script,
        global_iter,
    ) -> dict:
        """Process a single low-scoring key (retry or modify). Returns result dict."""
        result = all_results[key]
        context = all_contexts[key]
        identifier = self._extract_identifier(key, stage)
        score = max((s.score for s in result.scores), default=0)
        retry_count = self._retry_history.get(key, 0)
        use_modify = retry_count >= 1

        if not use_modify:
            print(f"    🎲 策略=retry（抽卡重试）— {key} (score={score}/10)")
            try:
                best_score, retry_result = await self._retry_with_candidates(
                    stage, key, identifier, context,
                    characters, shot_descriptions, registry, style, script,
                    original_score=score,
                )
            except (JudgerAPIError, Exception) as retry_err:
                logger.error("Retry failed for %s (keeping original score %d): %s", key, score, retry_err)
                best_score = score
                return {
                    "strategy": "retry", "retry_count": retry_count + 1,
                    "new_score": score, "score_changed": False,
                    "detail_entry": None, "history_entry": None,
                    "_had_error": True,
                }

            detail_entry = None
            retry_all_scores = None
            rolled_back = (
                best_score == score
                and retry_result is not None
                and retry_result.scores
                and max((s.score for s in retry_result.scores), default=0) < score
            )
            if retry_result and retry_result.scores:
                all_results[key] = retry_result
                new_best = max(retry_result.scores, key=lambda s: s.score, default=None)
                if new_best:
                    detail_entry = {
                        "score": new_best.score,
                        "reasoning": new_best.reasoning,
                        "strengths": new_best.strengths,
                        "weaknesses": new_best.weaknesses,
                        "overall_analysis": retry_result.overall_analysis,
                    }
                    if new_best.character_consistency is not None:
                        detail_entry["dimensions"] = {
                            "character_consistency": new_best.character_consistency,
                            "first_frame_match": new_best.first_frame_match,
                            "background_stability": new_best.background_stability,
                            "motion_accuracy": new_best.motion_accuracy,
                            "dialogue_sync": new_best.dialogue_sync,
                            "visual_smoothness": new_best.visual_smoothness,
                        }
                retry_all_scores = [
                    {"candidate_index": s.candidate_index, "score": s.score, "reasoning": s.reasoning}
                    for s in retry_result.scores
                ]
            return {
                "strategy": "retry",
                "retry_count": retry_count + 1,
                "new_score": best_score,
                "score_changed": best_score != score,
                "detail_entry": detail_entry,
                "history_entry": {
                    "iteration": global_iter, "strategy": "retry",
                    "old_score": score, "new_score": best_score,
                    "retry_candidate_scores": retry_all_scores,
                    "rolled_back": rolled_back,
                },
            }
        else:
            print(f"    🔧 策略=modify（分析+改词）— {key} (score={score}/10, 已retry {retry_count}次)")
            judger = self._get_judger_for_stage(stage)
            if judger is None:
                return {
                    "strategy": "modify", "retry_count": retry_count + 1,
                    "new_score": score, "has_file_changes": False,
                    "suggestions": [], "applied_mods": [],
                    "history_entry": None,
                }
            cand_imgs, cand_vids = self._get_candidate_visual_paths(stage, context, characters)
            if context.script_reference_images:
                _sr_urls = [
                    r.get("cos_url") or r.get("local_path", "")
                    for r in context.script_reference_images
                    if r.get("cos_url") or r.get("local_path")
                ]
                if _sr_urls:
                    cand_imgs = _sr_urls + (cand_imgs or [])
            history = self._key_history.get(key, [])
            best_candidate = max(result.scores, key=lambda s: s.score, default=None)
            try:
                stage_suggestions = await judger.analyze_for_improvement(
                    result, context,
                    candidate_images=cand_imgs,
                    candidate_videos=cand_vids,
                    iteration_history=history,
                )
            except (JudgerAPIError, Exception) as modify_err:
                logger.error("Modify analysis failed for %s: %s", key, modify_err)
                return {
                    "strategy": "modify", "retry_count": retry_count + 1,
                    "new_score": score, "has_file_changes": False,
                    "suggestions": [], "applied_mods": [],
                    "history_entry": None, "detail_entry": None,
                    "_had_error": True,
                }

            self._enrich_suggestions_with_file_mods(
                stage_suggestions, result, context, shot_descriptions,
            )
            local_applied = []
            has_file_changes = False
            for s in stage_suggestions:
                if s.action_type == "modify" and s.suggested_prompt_modification:
                    for mod in s.file_modifications:
                        if self._apply_file_modification(mod, self.pipeline.working_dir):
                            local_applied.append(mod)
                            has_file_changes = True
                            print(f"      📝 已修改: {mod.file_path} [{mod.field_path}]")

            return {
                "strategy": "modify",
                "retry_count": retry_count + 1,
                "new_score": score,
                "has_file_changes": has_file_changes,
                "suggestions": stage_suggestions,
                "applied_mods": local_applied,
                "history_entry": {
                    "iteration": global_iter, "strategy": "modify",
                    "old_score": score,
                    "weaknesses": best_candidate.weaknesses if best_candidate else [],
                    "overall_analysis": result.overall_analysis,
                    "suggestion_summary": "; ".join(
                        s.issue_description for s in stage_suggestions
                    ),
                },
                "detail_entry": None,
            }

    async def _run_stage_loop(
        self, stage: str, global_iter: int,
        characters: list, shot_descriptions: list, registry: dict,
        style: str, script: str,
    ) -> tuple[int, set[str]]:
        """针对单一阶段的内部迭代循环。

        Returns:
            (updated_global_iter, modified_identifiers)
        """
        score_history: list[dict[str, int]] = []
        modified_ids: set[str] = set()
        self._error_count = 0
        _exited_early = False

        _phase_map = {"portrait": (1, "Portrait"), "frame": (2, "Frame"), "video": (3, "Video")}
        _pidx, _plabel = _phase_map.get(stage, (0, stage))
        _stage_max = self._stage_max_iterations.get(stage, self.max_iterations)

        for sub_iter in range(1, _stage_max + 1):
            global_iter += 1
            sub_stage(f"{stage} 迭代 {sub_iter}/{_stage_max} (全局 #{global_iter})")

            _pre_passed = set(self._passed_keys)

            # Build judging_keys for this stage to show in frontend
            _judging_keys = []
            if stage == "portrait":
                _judging_keys = [f"portrait_{c.identifier_in_scene}" for c in characters]
            elif stage == "frame":
                _judging_keys = [f"frame_{sd.idx}" for sd in shot_descriptions]
            elif stage == "video":
                _judging_keys = [f"video_{sd.idx}" for sd in shot_descriptions]

            self._current_pre_action_scores = None
            self._emit_judge_progress(
                phase=stage, phase_label=f"{_plabel} 质量优化",
                phase_idx=_pidx, iteration=sub_iter,
                status="scoring", status_label="VLM 评分中...",
                judging_keys=_judging_keys,
                event=f"── {stage} 迭代 {sub_iter}/{_stage_max} ──",
            )

            # 0.5 Clear stale judge-result caches for non-passed keys so
            #     the VLM is actually called each iteration (not just reading
            #     old results from a previous round).
            if sub_iter > 1:
                self._clear_stale_judge_caches(stage, shot_descriptions, characters)

            # 1. Score this stage
            all_results: dict[str, JudgeResult] = {}
            all_contexts: dict[str, JudgeContext] = {}
            try:
                await self._score_stage(
                    stage, all_results, all_contexts,
                    characters, shot_descriptions, registry, style, script,
                )
            except Exception as score_err:
                self._error_count += 1
                logger.error("Scoring stage %s failed: %s", stage, score_err)
                self._emit_judge_progress(
                    phase=stage, phase_label=f"{_plabel} 质量优化",
                    phase_idx=_pidx, iteration=sub_iter,
                    status="error", status_label="评分失败",
                    event=f"❌ {stage} 评分失败: {score_err}",
                )
                if self._error_count >= 3:
                    err_msg = f"❌ {stage} 阶段评分连续 {self._error_count} 次失败，中断评判"
                    self._record_iteration(
                        global_iter, stage, all_results, [], [],
                        "fatal_scoring_failed", sub_iteration=sub_iter,
                        exclude_keys=_pre_passed,
                    )
                    raise RuntimeError(err_msg) from score_err
                continue

            # Build scores dict and detail_scores for progress display
            _scores = {}
            _detail_scores = {}
            for k, v in all_results.items():
                if v.stage == stage and k not in _pre_passed:
                    best = max(v.scores, key=lambda s: s.score, default=None)
                    _scores[k] = best.score if best else 0
                    if best:
                        ds_entry = {
                            "stage": stage,
                            "score": best.score,
                            "reasoning": best.reasoning,
                            "strengths": best.strengths,
                            "weaknesses": best.weaknesses,
                            "overall_analysis": v.overall_analysis,
                        }
                        ctx = all_contexts.get(k)
                        if ctx and hasattr(ctx, "frame_type") and ctx.frame_type:
                            ds_entry["frame_type"] = ctx.frame_type
                        if best.character_consistency is not None:
                            ds_entry["dimensions"] = {
                                "character_consistency": best.character_consistency,
                                "first_frame_match": best.first_frame_match,
                                "background_stability": best.background_stability,
                                "motion_accuracy": best.motion_accuracy,
                                "dialogue_sync": best.dialogue_sync,
                                "visual_smoothness": best.visual_smoothness,
                            }
                        if len(v.scores) > 1:
                            ds_entry["all_candidates"] = []
                            ds_entry["best_candidate_index"] = best.candidate_index
                            for cs in v.scores:
                                c_entry = {
                                    "candidate_index": cs.candidate_index,
                                    "score": cs.score,
                                    "reasoning": cs.reasoning,
                                    "strengths": cs.strengths,
                                    "weaknesses": cs.weaknesses,
                                }
                                if cs.character_consistency is not None:
                                    c_entry["dimensions"] = {
                                        "character_consistency": cs.character_consistency,
                                        "first_frame_match": cs.first_frame_match,
                                        "background_stability": cs.background_stability,
                                        "motion_accuracy": cs.motion_accuracy,
                                        "dialogue_sync": cs.dialogue_sync,
                                        "visual_smoothness": cs.visual_smoothness,
                                    }
                                ds_entry["all_candidates"].append(c_entry)
                        _detail_scores[k] = ds_entry
            # Capture raw VLM evaluation scores BEFORE score-floor.
            _raw_eval_scores = dict(_scores)

            # 1.1b Apply score-floor from best-known (VLM noise protection).
            # Skip keys whose images were regenerated (modify-regen) — their
            # old best-known score no longer applies to the new content.
            for k in list(_scores):
                if k in self._regen_pending_keys:
                    self._regen_pending_keys.discard(k)
                    continue
                prev_best = self._best_known_scores.get(k, 0)
                if _scores[k] < prev_best:
                    print(f"    ⚡ {k}: re-eval {_scores[k]} < best-known {prev_best}, 保持高分")
                    _scores[k] = prev_best
            for k, s in _scores.items():
                self._best_known_scores[k] = max(self._best_known_scores.get(k, 0), s)

            _passed = sum(1 for s in _scores.values() if s >= self.score_threshold)

            # 1.2 Check for empty scoring results (VLM down or all tasks failed)
            _stage_keys = [k for k, v in all_results.items() if v.stage == stage]
            if _judging_keys and not _stage_keys:
                err_msg = f"❌ {stage} 阶段全部评分失败（{len(_judging_keys)}项均无结果），无法继续"
                logger.error(err_msg)
                print(f"  {err_msg}")
                self._emit_judge_progress(
                    phase=stage, phase_label=f"{_plabel} 质量优化",
                    phase_idx=_pidx, iteration=sub_iter,
                    status="error", status_label="评分全部失败",
                    scores=_scores, passed_count=0, total_count=len(_judging_keys),
                    event=err_msg,
                )
                self._record_iteration(
                    global_iter, stage, all_results, [], [], "fatal_scoring_failed",
                    sub_iteration=sub_iter, exclude_keys=_pre_passed,
                )
                raise RuntimeError(err_msg)
            elif _judging_keys and len(_stage_keys) < len(_judging_keys):
                logger.warning(
                    "%d/%d items in stage %s have no scoring result (scoring task failed)",
                    len(_judging_keys) - len(_stage_keys), len(_judging_keys), stage,
                )

            # 1.5 Fatal check: if ALL items are missing files, abort
            # Skip on first sub-iter since earlier phases (pair fix / coherence fix) may
            # have legitimately invalidated videos; the retry loop will regenerate them.
            _missing_keys = [
                k for k, v in all_results.items()
                if v.stage == stage and v.overall_analysis and "产物文件" in v.overall_analysis and "不存在" in v.overall_analysis
            ]
            if _missing_keys and len(_missing_keys) == len(_stage_keys) and sub_iter > 1:
                err_msg = f"❌ {stage} 阶段全部产物文件缺失({len(_missing_keys)}项)，无法继续评判"
                logger.error(err_msg)
                print(f"  {err_msg}")
                self._emit_judge_progress(
                    phase=stage, phase_label=f"{_plabel} 质量优化",
                    phase_idx=_pidx, iteration=sub_iter,
                    status="error", status_label="产物全部缺失",
                    scores=_scores, passed_count=0, total_count=len(_scores),
                    detail_scores=_detail_scores,
                    event=err_msg,
                )
                self._record_iteration(
                    global_iter, stage, all_results, [], [], "fatal_missing_files",
                    sub_iteration=sub_iter, exclude_keys=_pre_passed,
                )
                raise RuntimeError(err_msg)
            elif _missing_keys and len(_missing_keys) == len(_stage_keys) and sub_iter == 1:
                logger.warning(
                    "%s stage: all %d items missing files on first sub-iter "
                    "(likely invalidated by prior phases), will attempt regeneration",
                    stage, len(_missing_keys),
                )
            elif _missing_keys:
                logger.warning(
                    "%d/%d items in stage %s have missing files: %s",
                    len(_missing_keys), len(_stage_keys), stage, _missing_keys,
                )

            # 1.9 Track passed keys — skip them in future iterations.
            # Use the protected _scores (which includes best-known floor)
            # so that a key whose retry once reached the threshold is
            # not downgraded by VLM noise.
            for k, v in all_results.items():
                if v.stage != stage:
                    continue
                effective = _scores.get(k, 0)
                if effective >= self.score_threshold and k not in self._passed_keys:
                    self._passed_keys.add(k)
                    self._passed_results[k] = (v, all_contexts.get(k))

            # 2. Find low scores for this stage.
            # Filter through _scores (which has score-floor protection) so
            # that keys whose best-known score already meets the threshold
            # are not re-processed.
            low_keys = self._find_low_score_keys(all_results, stage_filter=stage)
            low_keys = [k for k in low_keys if _scores.get(k, 0) < self.score_threshold]
            if not low_keys:
                print(f"  ✅ {stage} 阶段所有环节评分 ≥ {self.score_threshold}")
                self._record_iteration(
                    global_iter, stage, all_results, [], [], "all_passed",
                    sub_iteration=sub_iter, exclude_keys=_pre_passed,
                )
                _ss = self._build_stage_summary(stage)
                if _ss:
                    self._completed_stage_summaries[stage] = _ss
                self._emit_judge_progress(
                    phase=stage, phase_label=f"{_plabel} 质量优化",
                    phase_idx=_pidx, iteration=sub_iter,
                    status="passed", status_label="全部达标 ✓",
                    scores=_scores, passed_count=_passed, total_count=len(_scores),
                    detail_scores=_detail_scores,
                    event=f"✅ {stage} 阶段全部达标 ({_passed}/{len(_scores)} ≥ {self.score_threshold})",
                )
                _exited_early = True
                break

            # 3. Multi-dimensional stagnation check
            current_scores = {
                k: max((s.score for s in v.scores), default=0)
                for k, v in all_results.items() if v.stage == stage and k not in _pre_passed
            }
            if self._check_stagnation(stage, current_scores, score_history):
                if score_history:
                    # Use protected _scores (with score-floor) for rollback
                    # comparison — not raw current_scores.  Otherwise VLM
                    # noise (raw=5 while best_known=7) can trigger a rollback
                    # that overwrites good retry-selected content with an
                    # older, worse snapshot.
                    rolled = self._rollback_regressed_keys(
                        stage, _scores, self._best_known_scores,
                        characters, shot_descriptions,
                    )
                    if rolled:
                        print(f"  ⏪ 停滞退出前回滚了 {len(rolled)} 个退化项")

                self._record_iteration(
                    global_iter, stage, all_results, [], [], "stagnation_exit",
                    sub_iteration=sub_iter, exclude_keys=_pre_passed,
                )
                _ss = self._build_stage_summary(stage)
                if _ss:
                    self._completed_stage_summaries[stage] = _ss
                self._emit_judge_progress(
                    phase=stage, phase_label=f"{_plabel} 质量优化",
                    phase_idx=_pidx, iteration=sub_iter,
                    status="stagnation", status_label="停滞终止",
                    scores=_scores, passed_count=_passed, total_count=len(_scores),
                    detail_scores=_detail_scores,
                    event=f"⚠️ {stage} 阶段停滞，提前终止",
                )
                _exited_early = True
                break
            score_history.append(current_scores)

            _pre_action_scores = dict(_raw_eval_scores)

            print(f"  ⚠️ {stage} 阶段发现 {len(low_keys)} 个低分: {low_keys}")
            self._current_pre_action_scores = _pre_action_scores
            self._emit_judge_progress(
                phase=stage, phase_label=f"{_plabel} 质量优化",
                phase_idx=_pidx, iteration=sub_iter,
                status="optimizing", status_label=f"优化中 ({len(low_keys)} 项低分)",
                scores=_scores, passed_count=_passed, total_count=len(_scores),
                detail_scores=_detail_scores,
                event=f"⚠️ 发现 {len(low_keys)} 项低分: {', '.join(low_keys[:5])}{'...' if len(low_keys) > 5 else ''}",
            )

            # 4. Snapshot before any changes
            regen_ids = {self._extract_identifier(k, stage) for k in low_keys}
            snap_targets: dict[str, set] = {"portrait": set(), "frame": set(), "video": set()}
            snap_targets[stage] = regen_ids
            self._snapshot_before_regeneration(
                global_iter, snap_targets, characters, shot_descriptions,
                stage=stage, sub_iteration=sub_iter,
            )

            # 5. Process low-scoring keys in parallel (Semaphore-limited)
            all_suggestions: list[ImprovementSuggestion] = []
            applied_mods: list[FileModification] = []
            modify_regen_ids: set[str] = set()
            strategies_used: set[str] = set()
            _lowkey_sem = asyncio.Semaphore(3)

            async def _process_low_key(key):
                async with _lowkey_sem:
                    return await self._process_single_low_key(
                        key, stage, all_results, all_contexts,
                        characters, shot_descriptions, registry, style, script,
                        global_iter,
                    )

            lk_tasks = [_process_low_key(k) for k in low_keys]
            lk_outcomes = await asyncio.gather(*lk_tasks, return_exceptions=True)

            _batch_error_count = 0
            for key, outcome in zip(low_keys, lk_outcomes):
                if isinstance(outcome, Exception):
                    logger.error("Unexpected error processing %s: %s", key, outcome)
                    _batch_error_count += 1
                    continue
                lk_result = outcome
                if lk_result.get("_had_error"):
                    _batch_error_count += 1
                identifier = self._extract_identifier(key, stage)
                strategies_used.add(lk_result["strategy"])
                self._retry_history[key] = lk_result["retry_count"]
                if lk_result["strategy"] == "retry":
                    if lk_result.get("score_changed"):
                        modified_ids.add(identifier)
                    if lk_result["new_score"] >= self.score_threshold:
                        self._retry_history.pop(key, None)
                    _scores[key] = lk_result["new_score"]
                else:
                    all_suggestions.extend(lk_result.get("suggestions", []))
                    for mod in lk_result.get("applied_mods", []):
                        applied_mods.append(mod)
                    if lk_result.get("has_file_changes"):
                        modify_regen_ids.add(identifier)
                        modified_ids.add(identifier)
                    elif lk_result.get("suggestions"):
                        modify_regen_ids.add(identifier)
                        print(f"      ⚠️ {key}: 修改建议被保护机制拒绝，回退为重新生成")
                    _scores[key] = lk_result.get("new_score", _scores.get(key, 0))
                if lk_result.get("history_entry"):
                    self._key_history.setdefault(key, []).append(lk_result["history_entry"])
                if key in _detail_scores or lk_result.get("detail_entry"):
                    if lk_result.get("detail_entry"):
                        _detail_scores[key] = lk_result["detail_entry"]

            # Update best-known scores after actions and mark newly-passed keys
            for k, s in _scores.items():
                self._best_known_scores[k] = max(self._best_known_scores.get(k, 0), s)
                if s >= self.score_threshold and k not in self._passed_keys:
                    self._passed_keys.add(k)
                    if k in all_results and k in all_contexts:
                        self._passed_results[k] = (all_results[k], all_contexts[k])

            self._error_count += _batch_error_count
            _passed = sum(1 for s in _scores.values() if s >= self.score_threshold)
            if _batch_error_count > 0 and _batch_error_count >= len(low_keys):
                err_msg = f"❌ {stage} 阶段本轮 {_batch_error_count}/{len(low_keys)} 个 key 全部失败，中断评判"
                logger.error(err_msg)
                self._record_iteration(
                    global_iter, stage, all_results, [], [], "fatal_too_many_errors",
                    sub_iteration=sub_iter, exclude_keys=_pre_passed,
                )
                raise RuntimeError(err_msg)
            if self._error_count >= len(low_keys) * 2:
                err_msg = f"❌ {stage} 阶段累计错误 {self._error_count} 次过多，中断评判"
                logger.error(err_msg)
                self._record_iteration(
                    global_iter, stage, all_results, [], [], "fatal_too_many_errors",
                    sub_iteration=sub_iter, exclude_keys=_pre_passed,
                )
                raise RuntimeError(err_msg)

            # 6. Sync file mods
            if applied_mods:
                self._sync_file_mods_to_memory(applied_mods, shot_descriptions, characters=characters)

            # 6.5 Cascade: if frame descriptions changed, update motion_desc
            if stage == "frame" and applied_mods:
                desc_changed_shots = set()
                for mod in applied_mods:
                    if mod.field_path in ("ff_desc", "lf_desc"):
                        match = re.search(r"shots/(\d+)/", mod.file_path)
                        if match:
                            desc_changed_shots.add(match.group(1))
                if desc_changed_shots:
                    print(f"      🔗 级联更新 motion_desc: shot {desc_changed_shots}")
                    try:
                        await self._cascade_motion_desc_for_modified_frames(
                            desc_changed_shots, shot_descriptions,
                        )
                    except Exception as cascade_err:
                        logger.error("Cascade motion_desc update failed: %s", cascade_err)

            # 7. Execute regeneration for modify-strategy keys
            if modify_regen_ids:
                # Mark regenerated keys so the score-floor is skipped in the
                # next evaluation (the images are about to change).
                # We do NOT clear _best_known_scores — the historical best is
                # still needed for the post-loop rollback comparison.
                for rid in modify_regen_ids:
                    rkey = f"{stage}_{rid}"
                    self._regen_pending_keys.add(rkey)
                regen_targets: dict[str, set] = {"portrait": set(), "frame": set(), "video": set()}
                regen_targets[stage] = modify_regen_ids
                try:
                    _regen_actions, _regen_failures = await self._execute_regenerations(
                        regen_targets, characters, shot_descriptions,
                        registry, style, script,
                    )
                    if _regen_failures:
                        logger.warning(
                            "Partial regeneration failure in %s: %d succeeded, %d failed",
                            stage, len(_regen_actions), len(_regen_failures),
                        )
                except RuntimeError as regen_err:
                    err_msg = f"❌ {stage} 阶段重生成全部失败: {regen_err}"
                    logger.error(err_msg)
                    print(f"  {err_msg}")
                    self._emit_judge_progress(
                        phase=stage, phase_label=f"{_plabel} 质量优化",
                        phase_idx=_pidx, iteration=sub_iter,
                        status="error", status_label="重生成全部失败",
                        scores=_scores, passed_count=_passed, total_count=len(_scores),
                        detail_scores=_detail_scores,
                        event=err_msg,
                    )
                    self._record_iteration(
                        global_iter, stage, all_results, all_suggestions, applied_mods,
                        "fatal_regen_failed", sub_iteration=sub_iter,
                        exclude_keys=_pre_passed,
                    )
                    raise
                except Exception as regen_err:
                    logger.error("Regeneration failed for %s: %s", stage, regen_err)

            # 8. Record iteration
            strat = "mixed" if len(strategies_used) > 1 else (
                next(iter(strategies_used)) if strategies_used else ""
            )
            self._record_iteration(
                global_iter, stage, all_results, all_suggestions, applied_mods, strat,
                sub_iteration=sub_iter, exclude_keys=_pre_passed,
                extra_data={"pre_action_scores": _pre_action_scores},
            )

        if score_history:
            final_scores = {
                k: max((s.score for s in v.scores), default=0)
                for k, v in all_results.items() if v.stage == stage and k not in self._passed_keys
            }
            # Apply score-floor for non-regen keys.  Without this, VLM noise
            # (raw=5 when retry achieved 7) would trigger a rollback that
            # overwrites good content.  Keys in _regen_pending_keys are
            # excluded — their images changed, so the old best-known score
            # no longer describes the current files and we DO want rollback
            # to restore the known-good snapshot.
            for k in list(final_scores):
                if k not in self._regen_pending_keys:
                    best = self._best_known_scores.get(k, 0)
                    if final_scores[k] < best:
                        final_scores[k] = best
            rolled = self._rollback_regressed_keys(
                stage, final_scores, self._best_known_scores,
                characters, shot_descriptions,
            )
            if rolled:
                print(f"  ⏪ {stage} 阶段结束前回滚了 {len(rolled)} 个退化项")

        if not _exited_early:
            _ss = self._build_stage_summary(stage)
            if _ss:
                _ss["strategy"] = "max_iter_reached"
                self._completed_stage_summaries[stage] = _ss
            _stage_scores = {
                k: v for k, v in self._best_known_scores.items()
                if k.startswith(f"{stage}_")
            }
            _final_passed = sum(1 for s in _stage_scores.values() if s >= self.score_threshold)
            _final_total = len(_stage_scores)
            self._emit_judge_progress(
                phase=stage, phase_label=f"{_plabel} 质量优化",
                phase_idx=_pidx, iteration=_stage_max,
                status="max_iter_reached", status_label=f"迭代次数用尽 ({_stage_max}次)",
                scores=_stage_scores,
                passed_count=_final_passed, total_count=_final_total,
                event=f"⚠️ {stage} 阶段达到最大迭代次数 {_stage_max}，选择当前最优结果",
            )

        return global_iter, modified_ids

    async def _score_stage(
        self, stage: str,
        all_results: dict, all_contexts: dict,
        characters, shot_descriptions, registry, style, script,
    ):
        """Dispatch scoring to the appropriate stage method."""
        if stage == "portrait":
            await self._score_portraits(characters, registry, style, all_results, all_contexts)
        elif stage == "frame":
            await self._score_frame_pairs(shot_descriptions, registry, style, script, all_results, all_contexts)
        elif stage == "video":
            await self._score_videos(shot_descriptions, style, script, all_results, all_contexts)

    def _extract_identifier(self, key: str, stage: str) -> str:
        """Extract the logical identifier (shot index or char name) from a scoring key."""
        if stage == "portrait":
            return key.replace("portrait_", "", 1)
        if stage == "frame":
            return key.replace("frame_", "", 1)
        if stage == "video":
            return key.replace("video_", "", 1)
        return key

    def _record_iteration(
        self, iteration: int, stage: str,
        results: dict[str, JudgeResult],
        suggestions: list[ImprovementSuggestion],
        applied_mods: list[FileModification],
        strategy: str,
        sub_iteration: int = 0,
        extra_data: dict | None = None,
        exclude_keys: set[str] | None = None,
    ):
        filtered = {k: v for k, v in results.items() if k not in exclude_keys} if exclude_keys else results
        init_data = dict(
            iteration=iteration,
            stage=stage,
            sub_iteration=sub_iteration,
            stage_scores={k: v.model_dump() for k, v in filtered.items()},
            suggestions=suggestions,
            file_modifications_applied=applied_mods,
            actions_taken=[f"stage={stage}", f"strategy={strategy}"],
            improved=bool(suggestions or applied_mods),
            strategy_used=strategy,
        )
        if extra_data:
            init_data.update(extra_data)
        record = AdaptiveIterationRecord(**init_data)
        self.iteration_log.append(record)
        self._save_iteration_log(self.pipeline.working_dir)

    def _cascade_from_stage_changes(
        self, source_stage: str, modified_ids: set[str],
        shot_descriptions: list, characters: list,
    ) -> dict[str, set]:
        """Compute cascade targets from stage-level changes."""
        targets: dict[str, set] = {"portrait": set(), "frame": set(), "video": set()}
        if source_stage == "portrait":
            for sd in shot_descriptions:
                visible = set(sd.ff_vis_char_idxs) | set(sd.lf_vis_char_idxs)
                for cidx in visible:
                    if cidx < len(characters) and characters[cidx].identifier_in_scene in modified_ids:
                        targets["frame"].add(str(sd.idx))
                        targets["video"].add(str(sd.idx))
                        break
        elif source_stage == "frame":
            targets["video"] = {str(sid) for sid in modified_ids}
        return targets

    # ------------------------------------------------------------------
    # "先抽卡再改词"策略
    # ------------------------------------------------------------------

    async def _retry_with_candidates(
        self, stage: str, key: str, identifier: str,
        context: JudgeContext,
        characters: list, shot_descriptions: list, registry: dict,
        style: str, script: str,
        original_score: int = 0,
    ) -> tuple[int, "JudgeResult | None"]:
        """Generate N candidates, judge, select best.

        Returns ``(effective_score, retry_judge_result)``.
        *retry_judge_result* contains every candidate's score so the caller
        can expose them in the iteration log.

        If the best new score is worse than *original_score*, the previous
        version is restored from the latest snapshot and *original_score* is
        returned — ensuring we never regress.
        """
        if stage == "portrait":
            return await self._retry_portrait_candidates(
                identifier, style, registry, context, characters,
                original_score=original_score,
            )
        elif stage == "frame":
            shot_idx = int(identifier)
            sd = next((s for s in shot_descriptions if s.idx == shot_idx), None)
            if sd is None:
                return 0, None
            return await self._retry_frame_candidates(
                sd, context, registry, characters, style, script,
                original_score=original_score,
            )
        elif stage == "video":
            shot_idx = int(identifier)
            sd = next((s for s in shot_descriptions if s.idx == shot_idx), None)
            if sd is None:
                return 0, None
            return await self._retry_video_candidates(
                sd, context, style, script,
                original_score=original_score,
            )
        return 0, None

    async def _retry_portrait_candidates(
        self, identifier: str, style: str, registry: dict,
        context: JudgeContext, characters: list,
        original_score: int = 0,
    ) -> tuple[int, "JudgeResult | None"]:
        """Retry portrait by generating N candidate groups and selecting best."""
        char = next(
            (c for c in characters if c.identifier_in_scene == identifier), None,
        )
        if char is None:
            return 0, None

        char_dir = os.path.join(
            self.pipeline.working_dir, "character_portraits",
            f"{char.idx}_{identifier}",
        )

        self._clean_portrait_group_artifacts(char_dir)
        group_result_path = os.path.join(char_dir, "portrait_group_judge_result.json")

        async with self._candidate_count_lock:
            orig_count = getattr(self.pipeline, "character_candidate_count", 1)
            self.pipeline.character_candidate_count = self.retry_candidates
            try:
                new_reg = await self.pipeline.generate_portraits_for_single_character(char, style)
                registry.update(new_reg)
            except Exception:
                self._restore_portraits_from_snapshot(char_dir)
                raise
            finally:
                self.pipeline.character_candidate_count = orig_count

        # Build groups from candidates
        groups: list[PortraitGroupCandidate] = []
        for i in range(self.retry_candidates):
            group = PortraitGroupCandidate(group_index=i)
            for view in ("front", "side", "back"):
                cand_path = os.path.join(char_dir, f"{view}_candidates", f"candidate_{i}.png")
                if os.path.isfile(cand_path):
                    setattr(group, f"{view}_path", cand_path)
            if group.front_path or group.side_path or group.back_path:
                groups.append(group)

        if not groups:
            self._restore_portraits_from_snapshot(char_dir)
            return 0, None

        try:
            result = await self.portrait_judger.judge_groups(groups, context, force_evaluate=True)
            best_cs = max(result.scores, key=lambda s: s.score) if result.scores else None
            best_idx = best_cs.candidate_index if best_cs else result.best_candidate_index
            best_score = best_cs.score if best_cs else 0

            if best_score < original_score:
                print(f"      ⏪ retry 退化: {identifier} new={best_score}/10 < original={original_score}/10, 回滚到上一版本")
                self._restore_portraits_from_snapshot(char_dir)
                self.portrait_judger.save_result(result, group_result_path)
                return original_score, result

            for view in ("front", "side", "back"):
                best_cand = os.path.join(char_dir, f"{view}_candidates", f"candidate_{best_idx}.png")
                main_file = os.path.join(char_dir, f"{view}.png")
                if os.path.isfile(best_cand):
                    shutil.copy(best_cand, main_file)

            self.portrait_judger.save_result(result, group_result_path)

            reg_path = os.path.join(self.pipeline.working_dir, "character_portraits_registry.json")
            with open(reg_path, "w", encoding="utf-8") as f:
                json.dump(registry, f, ensure_ascii=False, indent=4)
        except Exception:
            self._restore_portraits_from_snapshot(char_dir)
            raise

        print(f"      ✅ retry 完成: {identifier} best={best_score}/10 (from {len(groups)} groups)")
        return best_score, result

    async def _retry_frame_candidates(
        self, sd, context: JudgeContext, registry: dict,
        characters: list, style: str, script: str,
        original_score: int = 0,
    ) -> tuple[int, "JudgeResult | None"]:
        """Retry frame by generating N candidates and selecting best.

        对含首帧+尾帧的 shot，自动升级为成对 retry+评判，避免独立选优的语义割裂。
        """
        shot_idx = sd.idx
        needs_last = self.pipeline._shot_requires_last_frame(sd)

        if needs_last:
            return await self._retry_frame_pair_candidates(
                sd, context, registry, characters, style, script,
                original_score=original_score,
            )

        return await self._retry_frame_single_candidates(
            sd, context, registry, characters, style, script,
            original_score=original_score,
        )

    async def _retry_frame_single_candidates(
        self, sd, context: JudgeContext, registry: dict,
        characters: list, style: str, script: str,
        original_score: int = 0,
    ) -> tuple[int, "JudgeResult | None"]:
        """Retry 单帧类型候选。"""
        shot_idx = sd.idx
        shot_dir = os.path.join(self.pipeline.working_dir, "shots", str(shot_idx))
        frame_type = context.frame_type

        _fts = [frame_type]
        self._clean_frame_artifacts(shot_dir, frame_type)
        cand_dir = os.path.join(shot_dir, f"{frame_type}_candidates")

        async with self._candidate_count_lock:
            orig_count = getattr(self.pipeline, "image_candidate_count", 1)
            self.pipeline.image_candidate_count = self.retry_candidates
            try:
                await self.pipeline.regenerate_frames_for_single_shot(
                    shot_description=sd,
                    characters=characters,
                    character_portraits_registry=registry,
                )
            except Exception:
                self._restore_frames_from_snapshot(shot_dir, _fts)
                raise
            finally:
                self.pipeline.image_candidate_count = orig_count

        candidates = []
        for i in range(self.retry_candidates):
            cpath = os.path.join(cand_dir, f"candidate_{i}.png")
            if os.path.isfile(cpath):
                candidates.append(CandidateInfo(index=i, path=cpath))

        if not candidates:
            main_file = os.path.join(shot_dir, f"{frame_type}.png")
            if os.path.isfile(main_file):
                return 5, None
            self._restore_frames_from_snapshot(shot_dir, _fts)
            return 0, None

        try:
            result = await self.frame_judger.judge(candidates, context, force_evaluate=True)
            best_cs = max(result.scores, key=lambda s: s.score) if result.scores else None
            best_idx = best_cs.candidate_index if best_cs else result.best_candidate_index
            best_score = best_cs.score if best_cs else 0

            if best_score < original_score:
                print(f"      ⏪ retry 退化: shot_{shot_idx}/{frame_type} new={best_score}/10 < original={original_score}/10, 回滚到上一版本")
                self._restore_frames_from_snapshot(shot_dir, _fts)
                save_path = os.path.join(shot_dir, f"{frame_type}_judge_result.json")
                self.frame_judger.save_result(result, save_path)
                return original_score, result

            best_cand = os.path.join(cand_dir, f"candidate_{best_idx}.png")
            main_file = os.path.join(shot_dir, f"{frame_type}.png")
            if os.path.isfile(best_cand):
                shutil.copy(best_cand, main_file)

            save_path = os.path.join(shot_dir, f"{frame_type}_judge_result.json")
            self.frame_judger.save_result(result, save_path)
        except Exception:
            self._restore_frames_from_snapshot(shot_dir, _fts)
            raise

        print(f"      ✅ retry 完成: shot_{shot_idx}/{frame_type} best={best_score}/10 (from {len(candidates)} candidates)")
        return best_score, result

    async def _retry_frame_pair_candidates(
        self, sd, context: JudgeContext, registry: dict,
        characters: list, style: str, script: str,
        original_score: int = 0,
    ) -> tuple[int, "JudgeResult | None"]:
        """Retry 首尾帧候选对——以 (first_frame_k, last_frame_k) 为单位整体评判。

        清理两种帧类型，重新生成后收集配对候选，用 judge_paired_candidates 选最优对。
        """

        shot_idx = sd.idx
        shot_dir = os.path.join(self.pipeline.working_dir, "shots", str(shot_idx))

        _fts = list(self.pipeline._required_frame_types(sd))
        for ft in _fts:
            self._clean_frame_artifacts(shot_dir, ft)

        async with self._candidate_count_lock:
            orig_count = getattr(self.pipeline, "image_candidate_count", 1)
            self.pipeline.image_candidate_count = self.retry_candidates
            try:
                await self.pipeline.regenerate_frames_for_single_shot(
                    shot_description=sd,
                    characters=characters,
                    character_portraits_registry=registry,
                )
            except Exception:
                self._restore_frames_from_snapshot(shot_dir, _fts)
                raise
            finally:
                self.pipeline.image_candidate_count = orig_count

        ff_cand_dir = os.path.join(shot_dir, "first_frame_candidates")
        lf_cand_dir = os.path.join(shot_dir, "last_frame_candidates")

        pairs: list[PairedCandidateInfo] = []
        for i in range(self.retry_candidates):
            ff_path = os.path.join(ff_cand_dir, f"candidate_{i}.png")
            lf_path = os.path.join(lf_cand_dir, f"candidate_{i}.png")
            if os.path.isfile(ff_path) and os.path.isfile(lf_path):
                pairs.append(PairedCandidateInfo(
                    index=i, first_frame_path=ff_path, last_frame_path=lf_path,
                ))

        if not pairs:
            self._restore_frames_from_snapshot(shot_dir, _fts)
            return 0, None

        try:
            pair_ctx = JudgeContext(
                stage="frame",
                target_description=sd.ff_desc,
                reference_materials=context.reference_materials,
                style=style, script=script,
                shot_description=sd.model_dump(),
                frame_type="frame_pair", shot_idx=shot_idx,
                script_reference_images=self._script_ref_images_for_context,
            )
            result = await self.frame_judger.judge_paired_candidates(pairs, pair_ctx, force_evaluate=True)
            best_cs = max(result.scores, key=lambda s: s.score) if result.scores else None
            best_idx = best_cs.candidate_index if best_cs else result.best_candidate_index
            best_score = best_cs.score if best_cs else 0

            if best_score < original_score:
                print(f"      ⏪ retry 退化: shot_{shot_idx}/frame_pair new={best_score}/10 < original={original_score}/10, 回滚到上一版本")
                self._restore_frames_from_snapshot(shot_dir, _fts)
                save_path = os.path.join(shot_dir, "frame_pair_judge_result.json")
                self.frame_judger.save_result(result, save_path)
                return original_score, result

            for ft, cand_dir in [("first_frame", ff_cand_dir), ("last_frame", lf_cand_dir)]:
                best_cand = os.path.join(cand_dir, f"candidate_{best_idx}.png")
                main_file = os.path.join(shot_dir, f"{ft}.png")
                if os.path.isfile(best_cand):
                    shutil.copy(best_cand, main_file)

            save_path = os.path.join(shot_dir, "frame_pair_judge_result.json")
            self.frame_judger.save_result(result, save_path)
        except Exception:
            self._restore_frames_from_snapshot(shot_dir, _fts)
            raise

        print(f"      ✅ retry 完成: shot_{shot_idx}/frame_pair best_pair={best_idx} score={best_score}/10 (from {len(pairs)} pairs)")
        return best_score, result

    async def _retry_video_candidates(
        self, sd, context: JudgeContext, style: str, script: str,
        original_score: int = 0,
    ) -> tuple[int, "JudgeResult | None"]:
        """Retry video by generating N candidates and selecting best."""
        shot_idx = sd.idx
        shot_dir = os.path.join(self.pipeline.working_dir, "shots", str(shot_idx))

        self._clean_video_artifacts(shot_dir)

        async with self._candidate_count_lock:
            orig_count = getattr(self.pipeline, "video_candidate_count", 1)
            self.pipeline.video_candidate_count = self.retry_candidates
            try:
                await self.pipeline.regenerate_video_for_single_shot(sd, overwrite=True)
            except Exception:
                self._restore_video_from_snapshot(shot_dir)
                raise
            finally:
                self.pipeline.video_candidate_count = orig_count

        cand_dir = os.path.join(shot_dir, "video_candidates")
        candidates = []
        for i in range(self.retry_candidates):
            cpath = os.path.join(cand_dir, f"video_{i}.mp4")
            if os.path.isfile(cpath):
                candidates.append(CandidateInfo(index=i, path=cpath))

        if not candidates:
            self._restore_video_from_snapshot(shot_dir)
            return 0, None

        try:
            result = await self.video_judger.judge(candidates, context, force_evaluate=True)
            best_cs = max(result.scores, key=lambda s: s.score) if result.scores else None
            best_idx = best_cs.candidate_index if best_cs else result.best_candidate_index
            best_score = best_cs.score if best_cs else 0

            if best_score < original_score:
                print(f"      ⏪ retry 退化: shot_{shot_idx}/video new={best_score}/10 < original={original_score}/10, 回滚到上一版本")
                self._restore_video_from_snapshot(shot_dir)
                save_path = os.path.join(shot_dir, "video_judge_result.json")
                self.video_judger.save_result(result, save_path)
                return original_score, result

            best_cand = os.path.join(cand_dir, f"video_{best_idx}.mp4")
            main_file = os.path.join(shot_dir, "video.mp4")
            if os.path.isfile(best_cand):
                shutil.copy(best_cand, main_file)

            save_path = os.path.join(shot_dir, "video_judge_result.json")
            self.video_judger.save_result(result, save_path)
        except Exception:
            self._restore_video_from_snapshot(shot_dir)
            raise

        print(f"      ✅ retry 完成: shot_{shot_idx}/video best={best_score}/10 (from {len(candidates)} candidates)")
        return best_score, result

    # ------------------------------------------------------------------
    # 多维度停滞判定
    # ------------------------------------------------------------------

    def _check_stagnation(
        self, stage: str,
        current_scores: dict[str, int],
        score_history: list[dict[str, int]],
    ) -> bool:
        """Multi-dimensional stagnation detection.

        Conditions (any triggers exit):
          1. Pass rate + avg score unchanged for 2 consecutive rounds.
          2. Single-key oscillation: a key crosses the threshold back and forth 3+ times.
          3. Single-key regression warning (score drops > 2).
        """
        if len(score_history) < 1:
            return False

        def _pass_rate(scores: dict[str, int]) -> float:
            if not scores:
                return 0.0
            return sum(1 for v in scores.values() if v >= self.score_threshold) / len(scores)

        def _avg_score(scores: dict[str, int]) -> float:
            if not scores:
                return 0.0
            return sum(scores.values()) / len(scores)

        cur_pass = _pass_rate(current_scores)
        cur_avg = _avg_score(current_scores)
        prev_pass = _pass_rate(score_history[-1])
        prev_avg = _avg_score(score_history[-1])

        pass_stale = cur_pass <= prev_pass
        avg_stale = cur_avg <= prev_avg

        if len(score_history) >= 2:
            prev2_pass = _pass_rate(score_history[-2])
            prev2_avg = _avg_score(score_history[-2])
            if pass_stale and prev_pass <= prev2_pass and avg_stale and prev_avg <= prev2_avg:
                print(f"  ⚠️ {stage} 阶段连续 2 轮达标率+平均分均未提升，提前终止")
                return True

        # Oscillation detection: key crosses threshold 3+ times across history
        if len(score_history) >= 2:
            all_rounds = score_history + [current_scores]
            for key in current_scores:
                crossings = 0
                for i in range(1, len(all_rounds)):
                    prev_s = all_rounds[i - 1].get(key)
                    cur_s = all_rounds[i].get(key)
                    if prev_s is not None and cur_s is not None:
                        prev_passed = prev_s >= self.score_threshold
                        cur_passed = cur_s >= self.score_threshold
                        if prev_passed != cur_passed:
                            crossings += 1
                if crossings >= 3:
                    print(f"  ⚠️ {stage} 阶段 key {key} 分数在阈值附近反复震荡 ({crossings} 次跨越)，提前终止")
                    return True

        for key, score in current_scores.items():
            if key in score_history[-1]:
                delta = score - score_history[-1][key]
                if delta <= -2:
                    logger.warning(
                        "%s key %s score dropped by %d (from %d to %d)",
                        stage, key, abs(delta), score_history[-1][key], score,
                    )

        return False

    # ------------------------------------------------------------------
    # 首尾帧配对一致性检查
    # ------------------------------------------------------------------

    async def _check_frame_pair_consistency(
        self, global_iter: int,
        shot_descriptions: list, characters: list, registry: dict,
        style: str, script: str,
        max_pair_rounds: int = 2,
    ) -> int:
        """Phase 2a: 首尾帧配对一致性检查与修复。

        对所有需要尾帧的 shot 评判首尾帧配对的物理/叙事一致性。
        根据 VLM 诊断的 root_cause 选择不同修复策略。

        Returns:
            updated global_iter
        """
        working_dir = self.pipeline.working_dir
        sd_by_idx = {sd.idx: sd for sd in shot_descriptions}

        pair_shots = [
            sd for sd in shot_descriptions
            if sd.variation_type in ("medium", "large")
        ]
        if not pair_shots:
            print("\n  ⏩ 跳过首尾帧配对检查（所有 shot 均为 small variation）")
            return global_iter

        stage_banner("Phase 2a: 首尾帧配对一致性检查")

        self._error_count = 0
        _pair_repaired_last_round = False
        for pair_round in range(1, max_pair_rounds + 1):
            _pair_repaired_last_round = False
            print(f"\n  ── 配对检查 第 {pair_round}/{max_pair_rounds} 轮 ──")

            async def _judge_one_pair(sd):
                shot_dir = os.path.join(working_dir, "shots", str(sd.idx))
                ff_path = os.path.join(shot_dir, "first_frame.png")
                lf_path = os.path.join(shot_dir, "last_frame.png")
                if not os.path.isfile(ff_path) or not os.path.isfile(lf_path):
                    return None
                return await self.frame_judger.judge_pair(
                    shot_idx=sd.idx,
                    first_frame_path=ff_path,
                    last_frame_path=lf_path,
                    ff_desc=sd.ff_desc,
                    lf_desc=sd.lf_desc,
                    motion_desc=sd.motion_desc,
                    variation_type=sd.variation_type,
                    script_reference_images=self._script_ref_images_for_context,
                )

            results = await asyncio.gather(
                *[_judge_one_pair(sd) for sd in pair_shots],
                return_exceptions=True,
            )

            inconsistent: list[FramePairConsistencyItem] = []
            _eval_failed_count = 0
            for r in results:
                if r is None or isinstance(r, Exception):
                    if isinstance(r, Exception):
                        logger.error("Pair judge error: %s", r)
                        self._error_count += 1
                    continue
                if r.root_cause == "evaluation_failed":
                    _eval_failed_count += 1
                    self._error_count += 1
                    print(f"    🔴 shot_{r.shot_idx} 配对检查 VLM 调用失败: {r.issue_description[:120]}")
                    continue
                if r.is_consistent:
                    print(f"    ✅ shot_{r.shot_idx} 配对一致 (score={r.consistency_score}/10)")
                else:
                    print(f"    ⚠️ shot_{r.shot_idx} 配对不一致 (score={r.consistency_score}/10, "
                          f"root_cause={r.root_cause}): {r.issue_description[:150]}")
                    inconsistent.append(r)

            if _eval_failed_count:
                print(f"    🔴 共 {_eval_failed_count} 个 shot 配对检查 VLM 调用失败（不触发修复）")

            pair_result = FramePairConsistencyResult(
                items=[r for r in results if isinstance(r, FramePairConsistencyItem)],
                all_consistent=len(inconsistent) == 0 and _eval_failed_count == 0,
                summary=(
                    f"{len(inconsistent)} 个不一致, {_eval_failed_count} 个 VLM 失败"
                    if inconsistent or _eval_failed_count
                    else "所有配对一致"
                ),
            )
            result_path = os.path.join(working_dir, f"frame_pair_consistency_round_{pair_round}.json")
            with open(result_path, "w", encoding="utf-8") as f:
                json.dump(pair_result.model_dump(), f, ensure_ascii=False, indent=2)

            self._emit_judge_progress(
                phase="pair_check", phase_label="首尾帧配对检查",
                phase_idx=3, iteration=pair_round,
                status="pair_check_scored" if pair_result.all_consistent else "pair_check_issues",
                status_label=f"配对检查完成 (第{pair_round}轮)" if pair_result.all_consistent else f"发现 {len(inconsistent)} 个不一致",
                pair_check_results=pair_result.model_dump(),
                event=f"🔗 配对检查第{pair_round}轮: {pair_result.summary}",
            )

            if pair_result.all_consistent:
                print(f"\n  ✅ 首尾帧配对检查通过（第 {pair_round} 轮）")
                break

            if self._error_count >= 3:
                err_msg = f"❌ 配对检查阶段 VLM 连续 {self._error_count} 次错误，中断配对检查"
                logger.error(err_msg)
                self._emit_judge_progress(
                    phase="pair_check", phase_label="首尾帧配对检查",
                    phase_idx=3, iteration=pair_round,
                    status="error", status_label="VLM 错误过多，中断",
                    event=err_msg,
                )
                break

            if not inconsistent:
                print(f"\n  ℹ️ 无真实不一致项（仅 VLM 评估失败），跳过修复")
                continue

            global_iter += 1
            print(f"\n  🔧 配对修复 (全局 #{global_iter}): 修复 {len(inconsistent)} 个不一致帧对")

            pair_fix_shot_ids = {str(item.shot_idx) for item in inconsistent}
            pair_snap_targets: dict[str, set] = {
                "portrait": set(),
                "frame": pair_fix_shot_ids,
                "video": pair_fix_shot_ids,
            }
            self._snapshot_before_regeneration(
                global_iter, pair_snap_targets, characters, shot_descriptions,
                stage="pair_fix", sub_iteration=pair_round,
            )

            _repair_actions = []
            for item in inconsistent:
                sd = sd_by_idx.get(item.shot_idx)
                if sd is None:
                    continue
                shot_dir = os.path.join(working_dir, "shots", str(item.shot_idx))
                rc = item.root_cause

                _rc_labels = {
                    "description_conflict": "描述冲突 → 微调分镜描述",
                    "first_frame_deviation": "首帧偏差 → 重生成首帧+级联尾帧",
                    "both_deviation": "双帧偏差 → 按序重生成首帧+尾帧",
                    "last_frame_deviation": "尾帧偏差 → 仅重生成尾帧",
                }
                _repair_actions.append({
                    "shot_idx": item.shot_idx,
                    "root_cause": rc,
                    "action": _rc_labels.get(rc, rc),
                    "issue": item.issue_description[:200],
                    "score": item.consistency_score,
                })

                if rc == "description_conflict":
                    print(f"    📝 shot_{item.shot_idx}: 描述冲突 → 微调分镜描述（保留主体语义）")
                    await self._fix_description_conflict(sd, item)
                    regen_first = True
                    regen_last = True
                elif rc == "first_frame_deviation":
                    print(f"    🔄 shot_{item.shot_idx}: 首帧偏差 → 重生成首帧+级联尾帧")
                    regen_first = True
                    regen_last = True
                elif rc == "both_deviation":
                    print(f"    🔄 shot_{item.shot_idx}: 双帧偏差 → 按序重生成首帧+尾帧")
                    regen_first = True
                    regen_last = True
                else:
                    print(f"    🔄 shot_{item.shot_idx}: 尾帧偏差 → 仅重生成尾帧")
                    regen_first = False
                    regen_last = True

                frame_types_to_regen = []
                if regen_first:
                    frame_types_to_regen.append("first_frame")
                if regen_last:
                    frame_types_to_regen.append("last_frame")

                for ft in frame_types_to_regen:
                    self._clean_frame_artifacts(shot_dir, ft)

                _regen_ok = False
                try:
                    await self.pipeline.regenerate_frames_for_single_shot(
                        shot_description=sd,
                        characters=characters,
                        character_portraits_registry=registry,
                    )
                    _regen_ok = True
                except Exception as e:
                    self._error_count += 1
                    logger.error("Pair fix regen failed for shot %d: %s", item.shot_idx, e)
                    self._restore_frames_from_snapshot(shot_dir, frame_types_to_regen)

                if _regen_ok:
                    self._invalidate_video_for_shot(shot_dir)

            _pair_repaired_last_round = True
            self._emit_judge_progress(
                phase="pair_check", phase_label="首尾帧配对检查",
                phase_idx=3, iteration=pair_round,
                status="pair_check_fixing", status_label=f"配对修复中 (第{pair_round}轮)",
                repair_actions=_repair_actions,
                event=f"🔧 配对修复第{pair_round}轮完成: 修复 {len(_repair_actions)} 个帧对",
            )

            self._record_iteration(
                global_iter, "pair_fix", {}, [], [],
                f"frame_pair_fix_round_{pair_round}",
                sub_iteration=pair_round,
                extra_data={"pair_check_results": pair_result.model_dump(), "repair_actions": _repair_actions},
            )

        # Verification pass: if we did repairs in the last round, do a final check-only pass
        if _pair_repaired_last_round and pair_round == max_pair_rounds and self._error_count < 3:
            print(f"\n  🔍 配对修复验证（最终轮后验证）")
            verify_results = await asyncio.gather(
                *[_judge_one_pair(sd) for sd in pair_shots],
                return_exceptions=True,
            )
            verify_items = [r for r in verify_results if isinstance(r, FramePairConsistencyItem)]
            _verify_eval_failed = [r for r in verify_items if r.root_cause == "evaluation_failed"]
            for _vef in _verify_eval_failed:
                self._error_count += 1
                print(f"    🔴 shot_{_vef.shot_idx} 验证阶段 VLM 调用失败")
            still_bad = [r for r in verify_items if not r.is_consistent and r.root_cause != "evaluation_failed"]
            _verify_all_ok = len(still_bad) == 0 and len(_verify_eval_failed) == 0
            verify_result = FramePairConsistencyResult(
                items=verify_items,
                all_consistent=_verify_all_ok,
                summary=(
                    f"验证: {len(still_bad)} 个仍不一致, {len(_verify_eval_failed)} 个 VLM 失败"
                    if still_bad or _verify_eval_failed
                    else "验证: 全部已修复"
                ),
            )
            vpath = os.path.join(working_dir, "frame_pair_consistency_verify.json")
            with open(vpath, "w", encoding="utf-8") as f:
                json.dump(verify_result.model_dump(), f, ensure_ascii=False, indent=2)
            status = "pair_check_verified" if verify_result.all_consistent else "pair_check_verify_failed"
            self._emit_judge_progress(
                phase="pair_check", phase_label="首尾帧配对检查",
                phase_idx=3, iteration=pair_round,
                status=status,
                status_label="✓ 修复已验证" if verify_result.all_consistent else f"⚠ 仍有 {len(still_bad)} 项不一致",
                pair_check_results=verify_result.model_dump(),
                event=f"🔍 配对验证: {verify_result.summary}",
            )
            if still_bad:
                for r in still_bad:
                    print(f"    ⚠️ shot_{r.shot_idx} 仍不一致 (score={r.consistency_score}/10)")

        return global_iter

    async def _fix_description_conflict(self, sd, pair_item: FramePairConsistencyItem):
        """微调分镜描述以消除首尾帧之间的描述矛盾。

        约束：只能微调措辞细节（空间方位用词、模糊表述具体化），
        不能改变背景设定、人物动作/对话等主体框架。
        """
        from pydantic import BaseModel as _BM, Field as _F

        class _DescFixResponse(_BM):
            ff_desc: str = _F(..., description="修正后的首帧描述")
            lf_desc: str = _F(..., description="修正后的尾帧描述")
            motion_desc: str = _F(..., description="修正后的运动描述")

        prompt = (
            f"[Shot {sd.idx} 分镜描述冲突修复]\n"
            f"首帧描述: {sd.ff_desc}\n"
            f"尾帧描述: {sd.lf_desc}\n"
            f"运动描述: {sd.motion_desc}\n\n"
            f"发现的矛盾: {pair_item.issue_description}\n\n"
            "请微调以上描述以消除矛盾。\n\n"
            "**严格约束**：\n"
            "- 不得改变场景背景设定\n"
            "- 不得改变人物做了什么、说了什么（台词必须原封不动保留）\n"
            "- 不得改变镜头的整体叙事意图\n"
            "- 只能微调空间方位措辞、模糊表述具体化、消除物理上的歧义\n"
            "- 修改幅度尽可能小\n\n"
            "请返回修正后的三段描述。"
        )
        try:
            resp = await self.vlm_client.chat(
                text=prompt, images=[], reset=True,
                response_format=_DescFixResponse,
            )
            if isinstance(resp, _DescFixResponse):
                updated_fields: dict[str, str] = {}
                if resp.ff_desc:
                    d_ok, d_missing = self._verify_dialogue_preserved(sd.ff_desc, resp.ff_desc)
                    n_ok, n_issues = self._verify_narrative_preserved(sd.ff_desc, resp.ff_desc)
                    if d_ok and n_ok:
                        sd.ff_desc = resp.ff_desc
                        updated_fields["ff_desc"] = resp.ff_desc
                    else:
                        reasons = d_missing + n_issues
                        logger.warning("Desc fix for shot %d/ff_desc blocked: %s", sd.idx, reasons)
                if resp.lf_desc:
                    d_ok, d_missing = self._verify_dialogue_preserved(sd.lf_desc, resp.lf_desc)
                    n_ok, n_issues = self._verify_narrative_preserved(sd.lf_desc, resp.lf_desc)
                    if d_ok and n_ok:
                        sd.lf_desc = resp.lf_desc
                        updated_fields["lf_desc"] = resp.lf_desc
                    else:
                        reasons = d_missing + n_issues
                        logger.warning("Desc fix for shot %d/lf_desc blocked: %s", sd.idx, reasons)
                if resp.motion_desc:
                    d_ok, d_missing = self._verify_dialogue_preserved(sd.motion_desc, resp.motion_desc)
                    n_ok, n_issues = self._verify_narrative_preserved(sd.motion_desc, resp.motion_desc)
                    if d_ok and n_ok:
                        sd.motion_desc = resp.motion_desc
                        updated_fields["motion_desc"] = resp.motion_desc
                    else:
                        reasons = d_missing + n_issues
                        logger.warning("Desc fix for shot %d/motion_desc blocked: %s", sd.idx, reasons)

                if updated_fields:
                    sd_path = os.path.join(
                        self.pipeline.working_dir, "shots", str(sd.idx), "shot_description.json",
                    )
                    if os.path.isfile(sd_path):
                        with open(sd_path, "r", encoding="utf-8") as f:
                            raw = json.load(f)
                        for field, val in updated_fields.items():
                            raw[field] = val
                        if "motion_desc" in updated_fields:
                            raw.pop("_video_prompt_override", None)
                        with open(sd_path, "w", encoding="utf-8") as f:
                            json.dump(raw, f, ensure_ascii=False, indent=4)
                    print(f"    📝 shot_{sd.idx}: 分镜描述已微调 ({', '.join(updated_fields.keys())})")
            else:
                logger.warning("Description fix for shot %d: unexpected response type %s", sd.idx, type(resp))
        except Exception as e:
            logger.error("Description conflict fix failed for shot %d: %s", sd.idx, e)

    # ------------------------------------------------------------------
    # 跨 Shot 全面连贯性检查（替代旧的角色一致性审视）
    # ------------------------------------------------------------------

    def _build_window_context(
        self, window_sds: list, characters: list, style: str, script: str,
    ) -> tuple[list[str], list[str], str]:
        """为一个滑动窗口构建 VLM 输入（图片路径列表、图片标注列表、文本上下文）。"""
        working_dir = self.pipeline.working_dir
        image_paths: list[str] = []
        image_labels: list[str] = []
        shot_texts: list[str] = []

        for sd in window_sds:
            shot_dir = os.path.join(working_dir, "shots", str(sd.idx))
            ff_path = os.path.join(shot_dir, "first_frame.png")
            if os.path.isfile(ff_path):
                image_paths.append(ff_path)
                image_labels.append(f"Shot {sd.idx} 首帧")
            lf_path = os.path.join(shot_dir, "last_frame.png")
            if os.path.isfile(lf_path):
                image_paths.append(lf_path)
                image_labels.append(f"Shot {sd.idx} 尾帧")

            shot_texts.append(
                f"--- Shot {sd.idx} (variation={sd.variation_type}) ---\n"
                f"  Visual: {(sd.visual_desc or '')[:300]}\n"
                f"  首帧描述: {(sd.ff_desc or '')[:300]}\n"
                f"  尾帧描述: {(sd.lf_desc or '')[:300]}\n"
                f"  运动描述: {(sd.motion_desc or '')[:300]}"
            )

        visible_chars = set()
        for sd in window_sds:
            for cidx in list(sd.ff_vis_char_idxs) + list(sd.lf_vis_char_idxs):
                if cidx < len(characters):
                    visible_chars.add(cidx)

        char_texts = []
        for cidx in sorted(visible_chars):
            char = characters[cidx]
            char_texts.append(self._get_character_description(char))

        context_parts = ["[Shot Descriptions]"]
        context_parts.extend(shot_texts)
        if char_texts:
            context_parts.append("\n[Characters]")
            context_parts.extend(char_texts)
        if style:
            context_parts.append(f"\n[Style] {style}")
        if script:
            context_parts.append(f"\n[Script]\n{script[:1000]}")

        return image_paths, image_labels, "\n".join(context_parts)

    async def _cross_shot_coherence_check(
        self, shot_descriptions: list, characters: list, style: str, script: str,
    ) -> CrossShotCoherenceResult:
        """滑动窗口跨 Shot 全面连贯性检查。

        窗口大小 W=3, 步长 S=2（重叠 1 shot）。
        """
        sorted_sds = sorted(shot_descriptions, key=lambda sd: sd.idx)
        n = len(sorted_sds)
        if n < 2:
            return CrossShotCoherenceResult(all_coherent=True, summary="镜头数不足，跳过连贯性检查")

        W, S = 3, 2

        async def _check_window(window_sds):
            image_paths, image_labels, context_text = self._build_window_context(
                window_sds, characters, style, script,
            )
            if len(image_paths) < 2:
                return WindowCoherenceResult(
                    window_shots=[sd.idx for sd in window_sds],
                    coherence_score=10,
                    analysis="图片不足，跳过",
                )
            return await self.frame_judger.judge_cross_shot_coherence(
                window_shots=[sd.idx for sd in window_sds],
                image_paths=image_paths,
                image_labels=image_labels,
                shot_context_text=context_text,
            )

        windows = []
        for start in range(0, n, S):
            window = sorted_sds[start:start + W]
            if len(window) < 2:
                break
            windows.append(window)

        results = await asyncio.gather(
            *[_check_window(w) for w in windows],
            return_exceptions=True,
        )

        window_results: list[WindowCoherenceResult] = []
        problem_shots: set[int] = set()
        _exception_count = 0
        for r in results:
            if isinstance(r, Exception):
                logger.error("Coherence check window error: %s", r)
                self._error_count += 1
                _exception_count += 1
                continue
            window_results.append(r)
            for iss in r.issues:
                if iss.severity >= 7:
                    problem_shots.add(iss.shot_idx)

        all_coherent = len(problem_shots) == 0 and _exception_count == 0

        return CrossShotCoherenceResult(
            windows=window_results,
            all_coherent=all_coherent,
            summary=(
                "所有窗口连贯性良好" if all_coherent
                else f"{len(problem_shots)} 个 shot 存在严重连贯性问题"
            ),
            problematic_shots=sorted(problem_shots),
        )

    async def _cross_shot_coherence_fix(
        self, global_iter: int,
        characters: list, shot_descriptions: list, registry: dict,
        style: str, script: str,
        max_fix_rounds: int = 2,
    ) -> int:
        """Phase 2.5: 跨 Shot 全面连贯性检查 + 修复循环。

        替代旧的 _cross_shot_consistency_fix。

        Returns:
            updated global_iter
        """
        sorted_sds = sorted(shot_descriptions, key=lambda sd: sd.idx)
        if len(sorted_sds) < 2:
            print("\n  ⏩ 跳过跨 Shot 连贯性检查（镜头数 < 2）")
            return global_iter

        stage_banner("Phase 2.5: 跨 Shot 全面连贯性检查与修复")

        sd_by_idx = {sd.idx: sd for sd in shot_descriptions}

        self._error_count = 0
        _coherence_repaired_last_round = False
        for fix_round in range(1, max_fix_rounds + 1):
            _coherence_repaired_last_round = False
            print(f"\n  ── 连贯性检查 第 {fix_round}/{max_fix_rounds} 轮 ──")

            coherence = await self._cross_shot_coherence_check(
                shot_descriptions, characters, style, script,
            )

            result_path = os.path.join(
                self.pipeline.working_dir,
                f"cross_shot_coherence_round_{fix_round}.json",
            )
            with open(result_path, "w", encoding="utf-8") as f:
                json.dump(coherence.model_dump(), f, ensure_ascii=False, indent=2)

            _coherence_eval_failed = 0
            for wr in coherence.windows:
                if wr.issues:
                    for iss in wr.issues:
                        if iss.dimension == "evaluation_failed":
                            _coherence_eval_failed += 1
                            self._error_count += 1
                            print(f"    🔴 shot_{iss.shot_idx} 连贯性检查 VLM 调用失败: {iss.description[:120]}")
                        else:
                            severity_icon = "🔴" if iss.severity >= 7 else "🟡"
                            print(f"    {severity_icon} shot_{iss.shot_idx} [{iss.dimension}] "
                                  f"(severity={iss.severity}): {iss.description[:150]}")
                else:
                    print(f"    ✅ 窗口 {wr.window_shots} 连贯性良好 (score={wr.coherence_score}/10)")

            if _coherence_eval_failed:
                print(f"    🔴 共 {_coherence_eval_failed} 个窗口连贯性检查 VLM 调用失败（不触发修复）")

            self._emit_judge_progress(
                phase="coherence", phase_label="跨 Shot 连贯性检查",
                phase_idx=4, iteration=fix_round,
                status="coherence_scored" if coherence.all_coherent else "coherence_issues",
                status_label=f"连贯性检查完成 (第{fix_round}轮)" if coherence.all_coherent else f"发现 {len(coherence.problematic_shots)} 个问题 shot",
                coherence_results=coherence.model_dump(),
                event=f"🔍 连贯性检查第{fix_round}轮: {coherence.summary}",
            )

            if coherence.all_coherent:
                print(f"\n  ✅ 跨 Shot 连贯性检查通过（第 {fix_round} 轮）")
                break

            if self._error_count >= 3:
                err_msg = f"❌ 连贯性检查阶段 VLM 连续 {self._error_count} 次错误，中断连贯性检查"
                logger.error(err_msg)
                self._emit_judge_progress(
                    phase="coherence", phase_label="跨 Shot 连贯性检查",
                    phase_idx=4, iteration=fix_round,
                    status="error", status_label="VLM 错误过多，中断",
                    event=err_msg,
                )
                break

            severe_issues = [
                iss
                for wr in coherence.windows
                for iss in wr.issues
                if iss.severity >= 7 and iss.dimension != "evaluation_failed"
            ]
            if not severe_issues:
                print("  ℹ️ 仅有轻微问题或 VLM 评估失败，无需修复")
                break

            severe_issues.sort(key=lambda i: i.severity, reverse=True)
            shots_to_fix: set[int] = set()
            fix_plan: dict[int, ShotCoherenceIssue] = {}
            for iss in severe_issues:
                if iss.shot_idx not in fix_plan:
                    fix_plan[iss.shot_idx] = iss
                    shots_to_fix.add(iss.shot_idx)

            global_iter += 1
            print(f"\n  🔧 连贯性修复 (全局 #{global_iter}): 修复 {len(shots_to_fix)} 个 shot")

            snap_targets: dict[str, set] = {
                "portrait": set(),
                "frame": {str(idx) for idx in shots_to_fix},
                "video": {str(idx) for idx in shots_to_fix},
            }
            self._snapshot_before_regeneration(
                global_iter, snap_targets, characters, shot_descriptions,
                stage="coherence_fix", sub_iteration=fix_round,
            )

            for shot_idx in sorted(shots_to_fix):
                sd = sd_by_idx.get(shot_idx)
                if sd is None:
                    continue
                iss = fix_plan[shot_idx]
                shot_dir = os.path.join(self.pipeline.working_dir, "shots", str(shot_idx))

                extra_refs = self._build_neighbor_refs(shot_idx, sd_by_idx)

                if iss.problematic_frame == "last_frame":
                    _fts_to_regen = ["last_frame"]
                    print(f"    🔄 重生成尾帧: shot_{shot_idx}")
                elif iss.problematic_frame == "first_frame":
                    _fts_to_regen = list(self.pipeline._required_frame_types(sd))
                    print(f"    🔄 重生成首帧+级联尾帧: shot_{shot_idx}")
                else:
                    _fts_to_regen = list(self.pipeline._required_frame_types(sd))
                    print(f"    🔄 重生成全部帧: shot_{shot_idx}")

                for ft in _fts_to_regen:
                    self._clean_frame_artifacts(shot_dir, ft)

                _regen_ok = False
                try:
                    await self.pipeline.regenerate_frames_for_single_shot(
                        shot_description=sd,
                        characters=characters,
                        character_portraits_registry=registry,
                        extra_reference_pairs=extra_refs,
                    )
                    _regen_ok = True
                except Exception as e:
                    self._error_count += 1
                    logger.error("Coherence fix regen failed for shot %d: %s", shot_idx, e)
                    self._restore_frames_from_snapshot(shot_dir, _fts_to_regen)

                if _regen_ok:
                    self._invalidate_video_for_shot(shot_dir)

            _coherence_repair_actions = [
                {
                    "shot_idx": idx,
                    "dimension": fix_plan[idx].dimension,
                    "severity": fix_plan[idx].severity,
                    "issue": fix_plan[idx].description[:200],
                    "problematic_frame": fix_plan[idx].problematic_frame,
                    "suggested_fix": fix_plan[idx].suggested_fix[:200],
                }
                for idx in sorted(shots_to_fix) if idx in fix_plan
            ]

            _coherence_repaired_last_round = True
            self._emit_judge_progress(
                phase="coherence", phase_label="跨 Shot 连贯性检查",
                phase_idx=4, iteration=fix_round,
                status="coherence_fixing", status_label=f"连贯性修复中 (第{fix_round}轮)",
                repair_actions=_coherence_repair_actions,
                event=f"🔧 连贯性修复第{fix_round}轮完成: 修复 {len(shots_to_fix)} 个 shot",
            )

            self._record_iteration(
                global_iter, "coherence_fix", {}, [], [],
                f"cross_shot_coherence_fix_round_{fix_round}",
                sub_iteration=fix_round,
                extra_data={"coherence_results": coherence.model_dump(), "repair_actions": _coherence_repair_actions},
            )

        # Verification pass: if we did repairs in the last round, verify affected windows
        if _coherence_repaired_last_round and fix_round == max_fix_rounds and self._error_count < 3:
            print(f"\n  🔍 连贯性修复验证（最终轮后验证）")
            verify_coherence = await self._cross_shot_coherence_check(
                shot_descriptions, characters, style, script,
            )
            vpath = os.path.join(
                self.pipeline.working_dir,
                "cross_shot_coherence_verify.json",
            )
            with open(vpath, "w", encoding="utf-8") as f:
                json.dump(verify_coherence.model_dump(), f, ensure_ascii=False, indent=2)
            _verify_eval_failed = [
                iss for wr in verify_coherence.windows for iss in wr.issues
                if iss.dimension == "evaluation_failed"
            ]
            for _vef in _verify_eval_failed:
                self._error_count += 1
                print(f"    🔴 shot_{_vef.shot_idx} 验证阶段 VLM 调用失败")
            still_severe = [
                iss for wr in verify_coherence.windows for iss in wr.issues
                if iss.severity >= 7 and iss.dimension != "evaluation_failed"
            ]
            _verify_ok = not still_severe and not _verify_eval_failed
            status = "coherence_verified" if _verify_ok else "coherence_verify_failed"
            self._emit_judge_progress(
                phase="coherence", phase_label="跨 Shot 连贯性检查",
                phase_idx=4, iteration=fix_round,
                status=status,
                status_label=(
                    "✓ 连贯性已验证" if _verify_ok
                    else f"⚠ 仍有 {len(still_severe)} 个严重问题, {len(_verify_eval_failed)} 个 VLM 失败"
                ),
                coherence_results=verify_coherence.model_dump(),
                event=(
                    f"🔍 连贯性验证: {'通过' if _verify_ok else f'仍有 {len(still_severe)} 个严重问题, {len(_verify_eval_failed)} 个 VLM 失败'}"
                ),
            )
            if still_severe:
                for iss in still_severe:
                    print(f"    ⚠️ shot_{iss.shot_idx} [{iss.dimension}] severity={iss.severity}: {iss.description[:100]}")

        return global_iter

    # ------------------------------------------------------------------
    # Phase 5.5: 跨 Shot 视频衔接连贯性检查（镜头切换感知）
    # ------------------------------------------------------------------

    def _load_camera_tree(self) -> list[dict]:
        """Load camera_tree.json from working_dir, returning list of Camera dicts."""
        ct_path = os.path.join(self.pipeline.working_dir, "camera_tree.json")
        if not os.path.isfile(ct_path):
            return []
        try:
            with open(ct_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return []

    @staticmethod
    def _classify_shot_transition(
        shot_a_cam_idx: int, shot_b_cam_idx: int, cameras: list[dict],
    ) -> str:
        """Classify the transition between two adjacent shots.

        Returns: "continuous" | "soft_cut" | "hard_cut"
        """
        if shot_a_cam_idx == shot_b_cam_idx:
            return "continuous"
        cam_by_idx = {c["idx"]: c for c in cameras}
        cam_a = cam_by_idx.get(shot_a_cam_idx)
        cam_b = cam_by_idx.get(shot_b_cam_idx)
        if cam_a and cam_b:
            parent_a = cam_a.get("parent_cam_idx")
            parent_b = cam_b.get("parent_cam_idx")
            if (parent_a == cam_b.get("idx") or
                parent_b == cam_a.get("idx") or
                (parent_a is not None and parent_a == parent_b)):
                return "soft_cut"
        return "hard_cut"

    async def _check_video_transition_coherence(
        self, shot_descriptions: list, characters: list, style: str, script: str,
    ) -> dict:
        """Phase 5.5: Check video-level transition coherence between adjacent shots.

        Extracts first/last frames from each shot's video, classifies transitions,
        and evaluates coherence with appropriate strictness per transition type.
        """
        sorted_sds = sorted(shot_descriptions, key=lambda sd: sd.idx)
        if len(sorted_sds) < 2:
            return {"all_coherent": True, "pairs": [], "summary": "镜头数不足"}

        cameras = self._load_camera_tree()
        working_dir = self.pipeline.working_dir
        pairs = []

        for i in range(len(sorted_sds) - 1):
            sd_a, sd_b = sorted_sds[i], sorted_sds[i + 1]
            transition_type = self._classify_shot_transition(
                sd_a.cam_idx, sd_b.cam_idx, cameras,
            )

            shot_dir_a = os.path.join(working_dir, "shots", str(sd_a.idx))
            shot_dir_b = os.path.join(working_dir, "shots", str(sd_b.idx))

            # Use last_frame of shot A and first_frame of shot B for transition check
            lf_a = os.path.join(shot_dir_a, "last_frame.png")
            ff_b = os.path.join(shot_dir_b, "first_frame.png")

            images = []
            labels = []
            if os.path.isfile(lf_a):
                images.append(lf_a)
                labels.append(f"Shot {sd_a.idx} 尾帧")
            if os.path.isfile(ff_b):
                images.append(ff_b)
                labels.append(f"Shot {sd_b.idx} 首帧")

            pair_info = {
                "shot_a": sd_a.idx, "shot_b": sd_b.idx,
                "transition_type": transition_type,
                "coherent": True, "issues": [], "severity": 0,
            }

            if len(images) < 2:
                pairs.append(pair_info)
                continue

            if transition_type == "hard_cut":
                # Only check style consistency for hard cuts, via VLM
                try:
                    context_text = (
                        f"这是两个不同场景的镜头切换（硬切）。\n"
                        f"Shot {sd_a.idx}: {sd_a.visual_desc[:200]}\n"
                        f"Shot {sd_b.idx}: {sd_b.visual_desc[:200]}\n"
                        f"仅评估整体画风/色调的统一性，不要求运动或姿态连续。"
                    )
                    result = await self.frame_judger.judge_cross_shot_coherence(
                        window_shots=[sd_a.idx, sd_b.idx],
                        image_paths=images, image_labels=labels,
                        shot_context_text=context_text,
                    )
                    for issue in (result.issues or []):
                        if issue.dimension == "evaluation_failed":
                            self._error_count += 1
                            logger.warning("Video transition VLM failed for hard_cut %d->%d: %s",
                                           sd_a.idx, sd_b.idx, issue.description[:120])
                            continue
                        if issue.severity >= 8:
                            pair_info["issues"].append({
                                "dimension": issue.dimension,
                                "severity": issue.severity,
                                "description": issue.description,
                                "type": "warning",
                            })
                            pair_info["severity"] = max(pair_info["severity"], issue.severity)
                except Exception as e:
                    logger.warning("Video transition check failed for hard_cut %d->%d: %s", sd_a.idx, sd_b.idx, e)
            else:
                # Full check for continuous / soft_cut
                check_desc = "连续镜头" if transition_type == "continuous" else "同场景换机位"
                context_text = (
                    f"这是{check_desc}（{transition_type}）。\n"
                    f"Shot {sd_a.idx} motion: {sd_a.motion_desc[:300]}\n"
                    f"Shot {sd_b.idx} motion: {sd_b.motion_desc[:300]}\n"
                )
                if transition_type == "continuous":
                    context_text += "请严格检查：运动方向连贯性、角色姿态连续性、色调一致性、背景延续性。"
                else:
                    context_text += "请检查：色调/光影一致性、角色外观一致性（允许姿态/运动方向不连续）。"

                try:
                    result = await self.frame_judger.judge_cross_shot_coherence(
                        window_shots=[sd_a.idx, sd_b.idx],
                        image_paths=images, image_labels=labels,
                        shot_context_text=context_text,
                    )
                    for issue in (result.issues or []):
                        if issue.dimension == "evaluation_failed":
                            self._error_count += 1
                            logger.warning("Video transition VLM failed for %s %d->%d: %s",
                                           transition_type, sd_a.idx, sd_b.idx, issue.description[:120])
                            continue
                        if issue.severity >= 6:
                            pair_info["coherent"] = False
                            pair_info["issues"].append({
                                "dimension": issue.dimension,
                                "severity": issue.severity,
                                "description": issue.description,
                                "suggested_fix": issue.suggested_fix,
                                "type": "error",
                            })
                            pair_info["severity"] = max(pair_info["severity"], issue.severity)
                except Exception as e:
                    logger.warning("Video transition check failed for %s %d->%d: %s", transition_type, sd_a.idx, sd_b.idx, e)

            pairs.append(pair_info)

        all_coherent = all(p["coherent"] for p in pairs)
        return {
            "all_coherent": all_coherent,
            "pairs": pairs,
            "summary": "所有视频衔接连贯" if all_coherent else f"{sum(1 for p in pairs if not p['coherent'])} 对衔接存在问题",
        }

    async def _video_transition_fix(
        self, global_iter: int,
        shot_descriptions: list, characters: list, registry: dict,
        style: str, script: str,
        max_fix_rounds: int = 2,
    ) -> int:
        """Fix video transition coherence issues by regenerating problematic shot videos."""
        working_dir = self.pipeline.working_dir
        self._error_count = 0

        for fix_round in range(1, max_fix_rounds + 1):
            result = await self._check_video_transition_coherence(
                shot_descriptions, characters, style, script,
            )

            save_path = os.path.join(working_dir, f"video_transition_coherence_round_{fix_round}.json")
            with open(save_path, "w", encoding="utf-8") as f:
                json.dump(result, f, ensure_ascii=False, indent=2)

            self._emit_judge_progress(
                phase="video_transition", phase_label="视频衔接检查",
                phase_idx=4, iteration=fix_round, total_phases=4,
                status="video_transition_check",
                status_label=f"视频衔接检查 (轮次 {fix_round}/{max_fix_rounds})",
                event=f"🎬 视频衔接检查 轮次 {fix_round}: {'✓ 全部连贯' if result['all_coherent'] else result['summary']}",
            )

            if result["all_coherent"]:
                print(f"    ✅ 视频衔接检查: 所有相邻 shot 视频衔接连贯")
                break

            if self._error_count >= 3:
                err_msg = f"❌ 视频衔接检查阶段 VLM 连续 {self._error_count} 次错误，中断"
                logger.error(err_msg)
                self._emit_judge_progress(
                    phase="video_transition", phase_label="视频衔接检查",
                    phase_idx=4, iteration=fix_round, total_phases=4,
                    status="error", status_label="VLM 错误过多，中断",
                    event=err_msg,
                )
                break

            # Collect shots to fix (only non-hard_cut pairs with issues)
            shots_to_fix: set[int] = set()
            for pair in result["pairs"]:
                if not pair["coherent"]:
                    shots_to_fix.add(pair["shot_b"])

            if not shots_to_fix:
                break

            global_iter += 1
            print(f"    🔧 视频衔接修复 轮次 {fix_round} (全局 #{global_iter}): shot {shots_to_fix}")
            regen_targets: dict[str, set] = {
                "portrait": set(), "frame": set(),
                "video": {str(idx) for idx in shots_to_fix},
            }
            self._snapshot_before_regeneration(
                global_iter, regen_targets, characters, shot_descriptions,
                stage="video_transition_fix", sub_iteration=fix_round,
            )
            try:
                await self._execute_regenerations(
                    regen_targets, characters, shot_descriptions,
                    registry, style, script,
                )
            except RuntimeError:
                raise
            except Exception as e:
                logger.error("Video transition fix regen failed: %s", e)
                self._error_count += 1

            self._record_iteration(
                global_iter, "video_transition_fix",
                {}, [], [], "video_transition_fix",
                extra_data={"coherence_results": result},
            )

        return global_iter

    async def _cross_shot_coherence_report(
        self, shot_descriptions: list, characters: list, style: str, script: str,
    ):
        """Phase 7: 最终跨 Shot 连贯性报告（只审视不修复），输出供人工审核。"""
        sorted_sds = sorted(shot_descriptions, key=lambda sd: sd.idx)
        if len(sorted_sds) < 2:
            print("\n  ⏩ 跳过最终连贯性报告（镜头数 < 2）")
            return

        stage_banner("Phase 7: 最终跨 Shot 连贯性报告")

        coherence = await self._cross_shot_coherence_check(
            shot_descriptions, characters, style, script,
        )

        report_path = os.path.join(
            self.pipeline.working_dir, "cross_shot_coherence_final.json",
        )
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(coherence.model_dump(), f, ensure_ascii=False, indent=2)

        if coherence.all_coherent:
            print("  ✅ 最终连贯性报告: 所有 shot 连贯性良好")
        else:
            print(f"  ⚠️ 最终连贯性报告: {coherence.summary}")
            for wr in coherence.windows:
                for iss in wr.issues:
                    if iss.severity >= 5:
                        print(f"    - shot_{iss.shot_idx} [{iss.dimension}] "
                              f"severity={iss.severity}: {iss.description[:150]}")
        print(f"  📄 报告已保存: {report_path}")

    # ------------------------------------------------------------------
    # 退化回滚 — 确保优化过程不会劣于初始状态
    # ------------------------------------------------------------------

    def _rollback_regressed_keys(
        self, stage: str, current_scores: dict[str, int],
        best_known_scores: dict[str, int],
        characters: list, shot_descriptions: list,
    ) -> list[str]:
        """Compare current scores with the best-known scores.

        For any key that regressed below its best-known score, scan
        snapshots from **newest to oldest** to find the most recent
        snapshot with valid files and force-restore from it.  This
        prefers the latest "good" version (e.g. a retry-selected
        candidate) over the earliest initial version.

        Returns list of keys that were rolled back.
        """
        regressed = {
            k: best_known_scores[k]
            for k in current_scores
            if k in best_known_scores and current_scores[k] < best_known_scores[k]
        }
        if not regressed:
            return []

        snap_base = os.path.join(self.pipeline.working_dir, "_adaptive_snapshots")
        if not os.path.isdir(snap_base):
            return []

        snap_dirs = sorted(
            (d for d in os.listdir(snap_base) if d.startswith("iter_")),
            key=lambda d: int(d[5:]) if d[5:].isdigit() else 0,
            reverse=True,
        )

        rolled_back: list[str] = []
        sd_by_idx = {sd.idx: sd for sd in shot_descriptions}

        for key, best_score in regressed.items():
            identifier = self._extract_identifier(key, stage)

            for snap_name in snap_dirs:
                snap_dir = os.path.join(snap_base, snap_name)
                restored = False

                if stage == "portrait":
                    char = next(
                        (c for c in characters if c.identifier_in_scene == identifier),
                        None,
                    )
                    if not char:
                        break
                    char_folder = f"{char.idx}_{identifier}"
                    snap_char = os.path.join(snap_dir, "character_portraits", char_folder)
                    if not os.path.isdir(snap_char):
                        continue
                    dst_dir = os.path.join(
                        self.pipeline.working_dir, "character_portraits", char_folder,
                    )
                    for view in ("front", "side", "back"):
                        for fname in (f"{view}.png", f"{view}_judge_result.json"):
                            src = os.path.join(snap_char, fname)
                            dst = os.path.join(dst_dir, fname)
                            if os.path.isfile(src):
                                shutil.copy2(src, dst)
                                restored = True
                    group_jr = os.path.join(snap_char, "portrait_group_judge_result.json")
                    if os.path.isfile(group_jr):
                        shutil.copy2(group_jr, os.path.join(dst_dir, "portrait_group_judge_result.json"))

                elif stage == "frame":
                    shot_idx = int(identifier)
                    sd = sd_by_idx.get(shot_idx)
                    if not sd:
                        break
                    snap_shot = os.path.join(snap_dir, "shots", str(shot_idx))
                    if not os.path.isdir(snap_shot):
                        continue
                    dst_dir = os.path.join(
                        self.pipeline.working_dir, "shots", str(shot_idx),
                    )
                    for ft in self.pipeline._required_frame_types(sd):
                        for fname in (
                            f"{ft}.png",
                            f"{ft}_judge_result.json",
                            f"{ft}_selector_output.json",
                        ):
                            src = os.path.join(snap_shot, fname)
                            dst = os.path.join(dst_dir, fname)
                            if os.path.isfile(src):
                                shutil.copy2(src, dst)
                                restored = True
                    pair_jr = os.path.join(snap_shot, "frame_pair_judge_result.json")
                    if os.path.isfile(pair_jr):
                        shutil.copy2(pair_jr, os.path.join(dst_dir, "frame_pair_judge_result.json"))

                elif stage == "video":
                    snap_shot = os.path.join(snap_dir, "shots", str(identifier))
                    if not os.path.isdir(snap_shot):
                        continue
                    for fname in ("video.mp4", "video_judge_result.json"):
                        src = os.path.join(snap_shot, fname)
                        dst = os.path.join(
                            self.pipeline.working_dir, "shots", str(identifier), fname,
                        )
                        if os.path.isfile(src):
                            shutil.copy2(src, dst)
                            restored = True

                if restored:
                    print(
                        f"      ⏪ 回滚 {key}: {current_scores[key]}→{best_score} "
                        f"(从 {snap_name} 恢复)"
                    )
                    rolled_back.append(key)
                    break

        return rolled_back

    # ------------------------------------------------------------------
    # 快照恢复（统一恢复机制，替代 .bak）
    # ------------------------------------------------------------------

    def _latest_snapshot_dir(self) -> str | None:
        """查找最新的自适应迭代快照目录。"""
        snap_base = os.path.join(self.pipeline.working_dir, "_adaptive_snapshots")
        if not os.path.isdir(snap_base):
            return None
        max_iter = -1
        for d in os.listdir(snap_base):
            if d.startswith("iter_"):
                try:
                    n = int(d[5:])
                    if n > max_iter:
                        max_iter = n
                except ValueError:
                    pass
        if max_iter < 0:
            return None
        return os.path.join(snap_base, f"iter_{max_iter}")

    @staticmethod
    def _needs_restore(dst: str) -> bool:
        """Check if a file is missing or corrupted (0 bytes)."""
        if not os.path.isfile(dst):
            return True
        try:
            return os.path.getsize(dst) == 0
        except OSError:
            return True

    def _restore_portraits_from_snapshot(self, char_dir: str):
        """从最新快照恢复肖像文件（重生成失败时调用）。"""
        snap = self._latest_snapshot_dir()
        if not snap:
            return
        char_name = os.path.basename(char_dir)
        snap_char = os.path.join(snap, "character_portraits", char_name)
        if not os.path.isdir(snap_char):
            return
        for view in ("front", "side", "back"):
            dst = os.path.join(char_dir, f"{view}.png")
            if self._needs_restore(dst):
                src = os.path.join(snap_char, f"{view}.png")
                if os.path.isfile(src):
                    shutil.copy2(src, dst)

    def _restore_frames_from_snapshot(self, shot_dir: str, frame_types: list[str]):
        """从最新快照恢复帧文件（重生成失败时调用）。"""
        snap = self._latest_snapshot_dir()
        if not snap:
            return
        shot_name = os.path.basename(shot_dir)
        snap_shot = os.path.join(snap, "shots", shot_name)
        if not os.path.isdir(snap_shot):
            return
        for ft in frame_types:
            dst = os.path.join(shot_dir, f"{ft}.png")
            if self._needs_restore(dst):
                src = os.path.join(snap_shot, f"{ft}.png")
                if os.path.isfile(src):
                    shutil.copy2(src, dst)

    def _restore_video_from_snapshot(self, shot_dir: str):
        """从最新快照恢复视频文件（重生成失败时调用）。"""
        snap = self._latest_snapshot_dir()
        if not snap:
            return
        shot_name = os.path.basename(shot_dir)
        snap_shot = os.path.join(snap, "shots", shot_name)
        dst = os.path.join(shot_dir, "video.mp4")
        if self._needs_restore(dst):
            src = os.path.join(snap_shot, "video.mp4")
            if os.path.isfile(src):
                shutil.copy2(src, dst)

    # ------------------------------------------------------------------
    # 肖像修复辅助方法
    # ------------------------------------------------------------------

    def _clean_portrait_artifacts(self, char_dir: str, view: str):
        """清理某角色某视图的产出文件（用于重生成前）。

        直接删除旧产物；恢复由快照目录保证。
        """
        portrait_png = os.path.join(char_dir, f"{view}.png")
        invalidate_image_cache(portrait_png)
        if os.path.exists(portrait_png):
            os.remove(portrait_png)
        for stale in (os.path.join(char_dir, f"{view}_judge_result.json"),):
            if os.path.exists(stale):
                os.remove(stale)
        cand_dir = os.path.join(char_dir, f"{view}_candidates")
        if os.path.isdir(cand_dir):
            shutil.rmtree(cand_dir)
        os.makedirs(cand_dir, exist_ok=True)

    def _clean_portrait_group_artifacts(self, char_dir: str):
        """清理角色三视图产出（用于整组重生成前）。

        judge result 由 _clear_stale_judge_caches 统一清理。
        """
        for view in ("front", "side", "back"):
            self._clean_portrait_artifacts(char_dir, view)

    # ------------------------------------------------------------------
    # 帧修复辅助方法
    # ------------------------------------------------------------------

    def _clean_frame_artifacts(self, shot_dir: str, frame_type: str):
        """清理某个 shot 某帧类型的产出文件（用于重生成前）。

        删除旧产物（主帧、候选、selector）；恢复由快照目录保证。
        judge result 由 _clear_stale_judge_caches 统一清理。
        """
        frame_png = os.path.join(shot_dir, f"{frame_type}.png")
        invalidate_image_cache(frame_png)
        if os.path.exists(frame_png):
            os.remove(frame_png)
        selector_output = os.path.join(shot_dir, f"{frame_type}_selector_output.json")
        if os.path.exists(selector_output):
            os.remove(selector_output)
        cand_dir = os.path.join(shot_dir, f"{frame_type}_candidates")
        if os.path.isdir(cand_dir):
            shutil.rmtree(cand_dir)
            os.makedirs(cand_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # 视频修复辅助方法
    # ------------------------------------------------------------------

    def _clear_stale_judge_caches(self, stage: str, shot_descriptions, characters):
        """Remove cached judge result files and stale candidate dirs for non-passed keys.

        This prevents stale scores from being reused when the modify strategy's
        file modifications were rejected by protection but no regeneration occurred.
        Also cleans up candidate directories left over from a previous retry so
        that the next snapshot captures a consistent state (no orphaned candidates
        alongside a freshly re-evaluated single-candidate judge result).
        """
        wd = self.pipeline.working_dir
        removed = 0
        if stage == "portrait":
            for c in characters:
                key = f"portrait_{c.identifier_in_scene}"
                if key in self._passed_keys:
                    continue
                char_dir = os.path.join(wd, "character_portraits", f"{c.idx}_{c.identifier_in_scene}")
                p = os.path.join(char_dir, "portrait_group_judge_result.json")
                if os.path.isfile(p):
                    os.remove(p)
                    removed += 1
                for view in ("front", "side", "back"):
                    cand_dir = os.path.join(char_dir, f"{view}_candidates")
                    if os.path.isdir(cand_dir) and os.listdir(cand_dir):
                        shutil.rmtree(cand_dir)
                        removed += 1
        elif stage == "frame":
            for sd in shot_descriptions:
                key = f"frame_{sd.idx}"
                if key in self._passed_keys:
                    continue
                shot_dir = os.path.join(wd, "shots", str(sd.idx))
                for prefix in ("first_frame", "last_frame", "frame_pair"):
                    p = os.path.join(shot_dir, f"{prefix}_judge_result.json")
                    if os.path.isfile(p):
                        os.remove(p)
                        removed += 1
                for prefix in ("first_frame", "last_frame"):
                    cand_dir = os.path.join(shot_dir, f"{prefix}_candidates")
                    if os.path.isdir(cand_dir) and os.listdir(cand_dir):
                        shutil.rmtree(cand_dir)
                        removed += 1
        elif stage == "video":
            for sd in shot_descriptions:
                key = f"video_{sd.idx}"
                if key in self._passed_keys:
                    continue
                shot_dir = os.path.join(wd, "shots", str(sd.idx))
                p = os.path.join(shot_dir, "video_judge_result.json")
                if os.path.isfile(p):
                    os.remove(p)
                    removed += 1
                cand_dir = os.path.join(shot_dir, "video_candidates")
                if os.path.isdir(cand_dir) and os.listdir(cand_dir):
                    shutil.rmtree(cand_dir)
                    removed += 1
        if removed:
            print(f"    🗑️ 清除 {removed} 个旧评分/候选缓存 ({stage})")

    def _clean_video_artifacts(self, shot_dir: str):
        """清理某 shot 的视频产出文件（用于重生成前）。

        直接删除旧产物；恢复由快照目录保证。
        注意：不删除 judge result 文件——由 _clear_stale_judge_caches
        在下一轮评估前统一清理。这样即使是最后一轮迭代的
        modify-regeneration，旧评分也不会丢失。
        """
        video_path = os.path.join(shot_dir, "video.mp4")
        invalidate_video_cache(video_path)
        if os.path.exists(video_path):
            os.remove(video_path)
        cand_dir = os.path.join(shot_dir, "video_candidates")
        if os.path.isdir(cand_dir):
            shutil.rmtree(cand_dir)
            os.makedirs(cand_dir, exist_ok=True)

    def _invalidate_video_for_shot(self, shot_dir: str):
        """使某个 shot 的视频产出失效（帧修改后级联）。

        快照已存档视频，直接删除即可。后续视频阶段会重新生成。
        judge result 由 _clear_stale_judge_caches 统一清理。
        """
        video_path = os.path.join(shot_dir, "video.mp4")
        invalidate_video_cache(video_path)
        if os.path.exists(video_path):
            os.remove(video_path)
        cand_dir = os.path.join(shot_dir, "video_candidates")
        if os.path.isdir(cand_dir):
            shutil.rmtree(cand_dir)
        os.makedirs(cand_dir, exist_ok=True)

    def _build_neighbor_refs(
        self, shot_idx: int, sd_by_idx: dict,
    ) -> list[tuple[str, str]]:
        """为跨 Shot 连贯性修复构建相邻 shot 的帧参考。

        通过排序后的 shot idx 列表找到真正的前后邻居（不假设 idx 连续）。
        """
        working_dir = self.pipeline.working_dir
        refs: list[tuple[str, str]] = []

        sorted_idxs = sorted(sd_by_idx.keys())
        try:
            pos = sorted_idxs.index(shot_idx)
        except ValueError:
            return refs

        neighbors = []
        if pos > 0:
            neighbors.append(("prev", sorted_idxs[pos - 1]))
        if pos < len(sorted_idxs) - 1:
            neighbors.append(("next", sorted_idxs[pos + 1]))

        for direction, neighbor_idx in neighbors:
            neighbor_dir = os.path.join(working_dir, "shots", str(neighbor_idx))

            if direction == "prev":
                lf_path = os.path.join(neighbor_dir, "last_frame.png")
                ff_path = os.path.join(neighbor_dir, "first_frame.png")
                if os.path.isfile(lf_path):
                    refs.append((
                        lf_path,
                        f"[相邻衔接参考] 前一镜头 shot_{neighbor_idx} 的尾帧，"
                        f"当前 shot 的首帧应与其自然衔接",
                    ))
                elif os.path.isfile(ff_path):
                    refs.append((
                        ff_path,
                        f"[相邻衔接参考] 前一镜头 shot_{neighbor_idx} 的首帧",
                    ))
            else:
                ff_path = os.path.join(neighbor_dir, "first_frame.png")
                if os.path.isfile(ff_path):
                    refs.append((
                        ff_path,
                        f"[相邻衔接参考] 后一镜头 shot_{neighbor_idx} 的首帧，"
                        f"当前 shot 的尾帧应与其自然衔接",
                    ))
        return refs

    # ------------------------------------------------------------------
    # 持久化
    # ------------------------------------------------------------------

    def _save_iteration_log(self, working_dir: str, extra_fields: dict | None = None):
        log_path = os.path.join(working_dir, "adaptive_iteration_log.json")
        payload = [rec.model_dump() for rec in self.iteration_log]
        if extra_fields:
            for idx, fields in extra_fields.items():
                if 0 <= idx < len(payload):
                    payload[idx].update(fields)
        # Fallback: infer stage from actions_taken for records missing it
        for rec in payload:
            if not rec.get('stage'):
                for action in rec.get('actions_taken', []):
                    if action.startswith('stage='):
                        rec['stage'] = action.split('=', 1)[1]
                        break
        os.makedirs(working_dir, exist_ok=True)
        with open(log_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        print(f"📋 迭代日志已保存: {log_path}")
