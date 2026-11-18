"""PortraitJudger — 角色肖像候选评判器。

评判以三视图组（front + side + back）为整体单位，
从 N 组候选中选出整体最优的一组，而非逐视角独立选择。
"""

from __future__ import annotations

import logging
from typing import Any, List

from pydantic import BaseModel, Field

from dramachain_agent.auto_judger.base_judger import BaseJudger
from dramachain_agent.auto_judger.models import (
    CandidateInfo,
    CandidateScore,
    ImprovementSuggestion,
    JudgeContext,
    JudgeResult,
    JudgerAPIError,
)
from dramachain_agent.auto_judger.vlm_client import JudgerVLMClient

logger = logging.getLogger(__name__)


# ── VLM 输出结构 ──────────────────────────────────────────────

class _PortraitGroupScoreItem(BaseModel):
    group_index: int = Field(..., description="候选组编号 (0-based)")
    score: int = Field(..., ge=1, le=10, description="整组综合评分 1-10")
    reasoning: str = Field(..., description="详细的评分分析理由")
    strengths: list[str] = Field(default_factory=list, description="优点列表")
    weaknesses: list[str] = Field(default_factory=list, description="缺点列表")

class _PortraitGroupJudgeResponse(BaseModel):
    scores: list[_PortraitGroupScoreItem] = Field(..., description="每组候选的评分")
    best_group_index: int = Field(..., description="最佳候选组编号")
    overall_analysis: str = Field(default="", description="整体分析总结")

class _PortraitImprovementItem(BaseModel):
    issue_description: str = Field(..., description="问题描述")
    suggested_prompt_modification: str = Field(default="", description="建议的 prompt 修改")
    priority: int = Field(default=3, ge=1, le=5, description="Priority 1-5")
    action_type: str = Field(default="modify", description="行动类型: retry（直接重试）/ modify（修改 prompt）")

class _PortraitImprovementResponse(BaseModel):
    suggestions: list[_PortraitImprovementItem] = Field(default_factory=list)


# ── 三视图组候选数据结构 ──────────────────────────────────────
class PortraitGroupCandidate(BaseModel):
    """一组三视图候选（front + side + back）"""
    group_index: int = Field(..., description="候选组编号 (0-based)")
    front_path: str = Field(default="", description="正面图路径")
    side_path: str = Field(default="", description="侧面图路径")
    back_path: str = Field(default="", description="背面图路径")


# ── Judger 实现 ──────────────────────────────────────────────

PORTRAIT_GROUP_SYSTEM_PROMPT = """\
[Role]
你是一名资深影视导演兼角色设计总监，拥有丰富的影视角色视觉设计经验。你的职责是从导演的全局视角评估角色三视图的质量——这些三视图将作为后续所有分镜中该角色的唯一参考基准，因此必须确保角色在多镜头中具备高辨识度和一致性。

[Task]
你将看到多组角色三视图候选（每组包含正面、侧面、背面三张图片），请以整组为单位进行综合评判。

评分维度（按重要性排序）：

1. **三视图内部一致性**（权重最高）：
   - 同一组的正面/侧面/背面是否明确属于同一角色？
   - 面部五官、发型轮廓、体型比例在三个视角间是否保持一致？
   - 服装款式、颜色、纹理细节在三个视角间是否严格统一？
   - 体型轮廓线（肩宽、身高比例、四肢粗细）在不同视角下是否合理衔接？

2. **角色特征与描述匹配度**：
   - 性别、年龄段、面部特征、体型是否与文字描述准确对应？
   - 发型、服装、配饰等细节是否与描述一致？
   - 角色整体气质是否符合描述中的性格暗示？

3. **多镜头辨识度**：
   - 该角色是否具备足够鲜明的视觉特征，在不同场景和镜头中能被观众轻松辨认？
   - 角色的标志性特征（发色、服装颜色、配饰等）是否足够突出？

4. **画面质量与风格**：
   - 清晰度是否足够？是否存在黑边、白边、噪点？
   - 是否符合指定的视觉风格（如写实、动画、赛博朋克等）？
   - 视角准确性：正面图是否为正面视角，侧面图是否为侧面视角，背面图是否为背面视角？

[评分标尺（1-10 分）]
  10分 — 专业级：可直接用于成片，无任何瑕疵，三视图完美统一
  9分  — 优秀：极少量可忽略的小问题，整体质量极高
  8分  — 良好：有少量不影响整体的小瑕疵，三视图高度一致
  7分  — 合格：达到基本质量要求，存在可改进空间
  6分  — 基本可用：有明显但不严重的问题，如轻微的视角不一致
  5分  — 勉强：问题较多但角色主体可辨识，存在明显的跨视图不一致
  4分  — 不合格：存在严重质量问题，角色辨识度低或风格严重不匹配
  3分  — 差：多个维度存在严重缺陷，三视图一致性很差
  2分  — 很差：几乎不可用，角色形象严重失真
  1分  — 极差：完全不符合要求

请以整组为单位评分 1-10，选出整体最优的候选组。评分时请严格参照以上标尺，避免所有候选都集中在某一分数段。

[Language]
请使用中文回答。所有 reasoning、strengths、weaknesses、overall_analysis 字段必须使用中文。
"""

PORTRAIT_GROUP_SYSTEM_PROMPT_WITH_REF = """\
[Role]
你是一名资深影视导演兼角色设计总监，拥有丰富的影视角色视觉设计经验。你的职责是从导演的全局视角评估角色三视图的质量——这些三视图将作为后续所有分镜中该角色的唯一参考基准，因此必须确保角色在多镜头中具备高辨识度和一致性。

[Task]
你将看到多组角色三视图候选（每组包含正面、侧面、背面三张图片），以及用户在剧本中提供的角色参考图片。请以整组为单位进行综合评判。

评分维度（按重要性排序）：

1. **三视图内部一致性**（权重最高）：
   - 同一组的正面/侧面/背面是否明确属于同一角色？
   - 面部五官、发型轮廓、体型比例在三个视角间是否保持一致？
   - 服装款式、颜色、纹理细节在三个视角间是否严格统一？
   - 体型轮廓线（肩宽、身高比例、四肢粗细）在不同视角下是否合理衔接？

2. **剧本参考图匹配度**（权重高）：
   - 用户在剧本中提供了角色参考图片（标注为 Script Reference Image），这些图片展示了角色应该呈现的视觉形象。
   - 候选三视图中的角色是否与参考图中的角色在关键视觉特征上一致（面部特征、发型、服装风格、体型等）？
   - 参考图所展示的角色气质、风格是否在三视图中得到忠实还原？
   - 注意：参考图可能只展示部分视角或特定场景，评判时应关注可比较的视觉特征，而非要求像素级匹配。

3. **角色特征与描述匹配度**：
   - 性别、年龄段、面部特征、体型是否与文字描述准确对应？
   - 发型、服装、配饰等细节是否与描述一致？
   - 角色整体气质是否符合描述中的性格暗示？

4. **多镜头辨识度**：
   - 该角色是否具备足够鲜明的视觉特征，在不同场景和镜头中能被观众轻松辨认？
   - 角色的标志性特征（发色、服装颜色、配饰等）是否足够突出？

5. **画面质量与风格**：
   - 清晰度是否足够？是否存在黑边、白边、噪点？
   - 是否符合指定的视觉风格（如写实、动画、赛博朋克等）？
   - 视角准确性：正面图是否为正面视角，侧面图是否为侧面视角，背面图是否为背面视角？

[评分标尺（1-10 分）]
  10分 — 专业级：可直接用于成片，无任何瑕疵，三视图完美统一，与参考图高度匹配
  9分  — 优秀：极少量可忽略的小问题，整体质量极高，与参考图高度吻合
  8分  — 良好：有少量不影响整体的小瑕疵，三视图高度一致，与参考图基本匹配
  7分  — 合格：达到基本质量要求，存在可改进空间
  6分  — 基本可用：有明显但不严重的问题，如轻微的视角不一致或与参考图有偏差
  5分  — 勉强：问题较多但角色主体可辨识，存在明显的跨视图不一致或与参考图差异较大
  4分  — 不合格：存在严重质量问题，角色辨识度低或与参考图严重不符
  3分  — 差：多个维度存在严重缺陷，三视图一致性很差
  2分  — 很差：几乎不可用，角色形象严重失真
  1分  — 极差：完全不符合要求

请以整组为单位评分 1-10，选出整体最优的候选组。评分时请严格参照以上标尺，避免所有候选都集中在某一分数段。

[Language]
请使用中文回答。所有 reasoning、strengths、weaknesses、overall_analysis 字段必须使用中文。
"""


class PortraitJudger(BaseJudger):
    """角色肖像评判器 — 以三视图组为单位评判。"""

    stage_name = "portrait"

    async def judge_groups(
        self,
        groups: list[PortraitGroupCandidate],
        context: JudgeContext,
        force_evaluate: bool = False,
    ) -> JudgeResult:
        """以三视图组为单位评判，从 N 组中选出最优组。

        Args:
            force_evaluate: 为 True 时即使只有 1 组也调用 VLM 进行真实评分
                            （auto_adaptive 模式需要真实质量评分）。
        """
        if not groups:
            return JudgeResult(stage=self.stage_name, scores=[], best_candidate_index=0, overall_analysis="No candidates")

        if len(groups) == 1 and not force_evaluate:
            single_score = CandidateScore(
                candidate_index=0, score=5,
                reasoning="单候选未经 VLM 评估，默认中位分", strengths=[], weaknesses=["未进行 VLM 真实评判"],
            )
            return JudgeResult(stage=self.stage_name, scores=[single_score], best_candidate_index=0, overall_analysis="仅一组候选")

        self.vlm_client.reset_conversation()

        script_ref_imgs = context.script_reference_images or []
        has_script_refs = bool(script_ref_imgs)
        system_prompt = PORTRAIT_GROUP_SYSTEM_PROMPT_WITH_REF if has_script_refs else PORTRAIT_GROUP_SYSTEM_PROMPT

        prompt_parts = [
            system_prompt,
            f"\n[Character Description]\n{context.target_description}",
            f"\n[Style]\n{context.style}" if context.style else "",
            f"\n[Character Name]\n{context.character_name}" if context.character_name else "",
        ]

        all_images: list[str] = []

        if has_script_refs:
            script_ref_desc_parts: list[str] = []
            for i, ref in enumerate(script_ref_imgs):
                url = ref.get("cos_url") or ref.get("local_path", "")
                if url:
                    script_ref_desc_parts.append(
                        f"Script Reference Image {i} (Image {len(all_images)}): {ref.get('filename', '')}"
                    )
                    all_images.append(url)
            if script_ref_desc_parts:
                prompt_parts.append("\n[Script Reference Images]\n" + "\n".join(script_ref_desc_parts))

        group_desc_parts: list[str] = []
        for g in groups:
            views = []
            img_offset = len(all_images)
            for view, path in [("正面", g.front_path), ("侧面", g.side_path), ("背面", g.back_path)]:
                if path:
                    views.append(f"{view}(Image {img_offset})")
                    all_images.append(path)
                    img_offset = len(all_images)
            group_desc_parts.append(f"候选组 {g.group_index}: {', '.join(views)}")

        prompt_parts.append("\n[Candidate Groups]\n" + "\n".join(group_desc_parts))
        prompt_parts.append("\n请以整组为单位综合评分，并选出最优候选组。")

        prompt = "\n".join(p for p in prompt_parts if p)

        try:
            resp: _PortraitGroupJudgeResponse = await self.vlm_client.chat(
                text=prompt,
                images=all_images,
                response_format=_PortraitGroupJudgeResponse,
                reset=True,
            )
        except Exception as e:
            logger.error("PortraitJudger group VLM call failed: %s", e)
            raise JudgerAPIError(f"肖像组评判 VLM 调用失败: {e}") from e

        scores = [
            CandidateScore(
                candidate_index=s.group_index,
                score=s.score,
                reasoning=s.reasoning,
                strengths=s.strengths,
                weaknesses=s.weaknesses,
            )
            for s in resp.scores
        ]

        scored_indices = {s.candidate_index for s in scores}
        expected_indices = {g.group_index for g in groups}
        missing_indices = expected_indices - scored_indices

        if missing_indices and len(groups) > 1:
            logger.warning(
                "Portrait VLM returned %d/%d group scores, supplementing %d missing: %s",
                len(scores), len(groups), len(missing_indices), sorted(missing_indices),
            )
            for gi in sorted(missing_indices):
                g = next(grp for grp in groups if grp.group_index == gi)
                try:
                    single_result = await self.judge_groups([g], context, force_evaluate=True)
                    if single_result.scores:
                        s = single_result.scores[0]
                        s.candidate_index = gi
                        scores.append(s)
                except Exception as e:
                    logger.warning("Supplementary scoring for portrait group %d failed: %s", gi, e)

        valid_indices = {g.group_index for g in groups}
        best_idx = self._select_best(scores)
        if best_idx not in valid_indices:
            best_idx = resp.best_group_index
        if best_idx not in valid_indices:
            best_idx = groups[0].group_index

        return JudgeResult(
            stage=self.stage_name,
            scores=scores,
            best_candidate_index=best_idx,
            overall_analysis=resp.overall_analysis,
        )

    async def judge(
        self,
        candidates: list[CandidateInfo],
        context: JudgeContext,
        force_evaluate: bool = False,
    ) -> JudgeResult:
        """兼容接口：按单图候选评判（仅在 adaptive 等模式中可能用到）。"""
        if not candidates:
            return JudgeResult(stage=self.stage_name, scores=[], best_candidate_index=0, overall_analysis="No candidates")
        if len(candidates) == 1 and not force_evaluate:
            single_score = CandidateScore(candidate_index=0, score=5, reasoning="单候选未经 VLM 评估，默认中位分", strengths=[], weaknesses=["未进行 VLM 真实评判"])
            return JudgeResult(stage=self.stage_name, scores=[single_score], best_candidate_index=0, overall_analysis="仅一个候选")

        groups = [PortraitGroupCandidate(group_index=c.index, front_path=c.path) for c in candidates]
        return await self.judge_groups(groups, context, force_evaluate=force_evaluate)

    async def analyze_for_improvement(
        self,
        current_result: JudgeResult,
        context: JudgeContext,
        candidate_images: list[str] | None = None,
        candidate_videos: list[str] | None = None,
        iteration_history: list[dict] | None = None,
    ) -> list[ImprovementSuggestion]:
        prompt = self._build_improvement_prompt(context, current_result, iteration_history=iteration_history)
        prompt += (
            "\n\n请从导演和角色设计总监的角度，重点关注以下方面给出改进建议：\n"
            "- 如果三视图内部不一致（服装、发型、体型在不同视角间差异大），请建议强化描述中的具体视觉锚点（如明确服装颜色、款式、配饰位置）。\n"
            "- 如果角色特征与描述不匹配，请建议更具体的描述文本，避免模糊词汇。\n"
            "- 如果角色缺乏多镜头辨识度（特征不够鲜明），请建议增加标志性视觉元素。\n"
            "- 如果风格不匹配，请建议在 prompt 中加入明确的风格关键词。\n"
        )

        try:
            resp: _PortraitImprovementResponse = await self.vlm_client.chat(
                text=prompt,
                images=candidate_images,
                response_format=_PortraitImprovementResponse,
                reset=True,
            )
        except Exception as e:
            logger.error("PortraitJudger improvement analysis failed: %s", e)
            return []

        identifier = context.character_name or ""
        suggestions = []
        for item in resp.suggestions:
            suggestions.append(ImprovementSuggestion(
                target_stage="portrait",
                target_identifier=identifier,
                issue_description=item.issue_description,
                suggested_prompt_modification=item.suggested_prompt_modification,
                priority=item.priority,
                action_type=item.action_type,
                cascade_targets=["frame", "video"],
            ))
        return suggestions
