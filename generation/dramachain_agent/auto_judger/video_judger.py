"""VideoJudger — 视频候选评判器。

通过 video_url 将候选视频直接传给 VLM（Gemini Flash judger），
结合首帧/尾帧参考图和 motion_desc 进行评判。

评分维度：
  1. 首帧一致性（视频起始帧与参考首帧的匹配度）
  2. 运动描述准确性（视频运动是否忠实于 motion_desc）
  3. 画面稳定性（无闪烁、无突变）
  4. 视觉连贯性（角色一致性、场景不跳切）
  5. 台词/语音一致性（角色说话内容、口型、表情情绪与音频描述的匹配度）
"""

from __future__ import annotations

import asyncio
import logging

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

logger = logging.getLogger(__name__)


# ── VLM 输出结构 ──────────────────────────────────────────────

class _VideoScoreItem(BaseModel):
    candidate_index: int = Field(..., description="Candidate index (0-based)")
    score: int = Field(..., ge=1, le=10, description="Overall score 1-10")
    reasoning: str = Field(..., description="详细的评分分析理由")
    strengths: list[str] = Field(default_factory=list, description="优点列表")
    weaknesses: list[str] = Field(default_factory=list, description="缺点列表")

class _VideoJudgeResponse(BaseModel):
    scores: list[_VideoScoreItem] = Field(..., description="Scores for each candidate")
    best_candidate_index: int = Field(..., description="Index of the best candidate")
    overall_analysis: str = Field(default="", description="整体分析总结")

class _SingleVideoScoreResponse(BaseModel):
    """VLM response for scoring a single candidate video."""
    score: int = Field(..., ge=1, le=10, description="Overall score 1-10")
    character_consistency: int = Field(..., ge=1, le=10, description="角色运动中的一致性 (1-10)")
    first_frame_match: int = Field(..., ge=1, le=10, description="首帧一致性 (1-10)")
    background_stability: int = Field(..., ge=1, le=10, description="背景一致性与稳定性 (1-10)")
    motion_accuracy: int = Field(..., ge=1, le=10, description="运动描述准确性 (1-10)")
    dialogue_sync: int = Field(default=10, ge=1, le=10, description="台词/语音与表演一致性 (1-10)，无对白时默认满分")
    visual_smoothness: int = Field(..., ge=1, le=10, description="画面稳定性与流畅度 (1-10)")
    reasoning: str = Field(..., description="详细的评分分析理由")
    strengths: list[str] = Field(default_factory=list, description="优点列表")
    weaknesses: list[str] = Field(default_factory=list, description="缺点列表")

class _VideoImprovementItem(BaseModel):
    issue_description: str = Field(..., description="问题描述")
    suggested_prompt_modification: str = Field(default="", description="建议的 prompt 修改")
    priority: int = Field(default=3, ge=1, le=5, description="Priority 1-5")
    action_type: str = Field(default="modify", description="行动类型: retry（直接重试）/ modify（修改 prompt）")
    target_dimension: str = Field(default="", description="针对的评分维度: character_consistency/first_frame_match/background_stability/motion_accuracy/dialogue_sync/visual_smoothness")
    cascade_to_frame: bool = Field(default=False, description="是否需要级联回溯到帧图阶段修复")

class _VideoImprovementResponse(BaseModel):
    suggestions: list[_VideoImprovementItem] = Field(default_factory=list)


# ── Judger 实现 ──────────────────────────────────────────────

VIDEO_SYSTEM_PROMPT = """\
[Role]
你是一名资深影视导演，专注于镜头语言和运动表现的评判。你需要从导演的全局视角评估视频片段——它不仅是一个独立的视频，更是完整影片中的一个镜头，需要在技术质量和叙事功能上都达到要求。

[Task]
评估候选视频片段的质量。你将看到：
- 参考帧图：该视频应当匹配的首帧（和可能的尾帧）
- 运动描述：视频中应当发生的动作和运动
- 音频描述：预期的声音/对话
- 候选视频：需要你评判的视频

评分维度（按重要性排序）：

1. **角色运动中的一致性**（权重最高）：
   - 角色的面部特征、发型、服装在视频全程是否保持稳定？
   - 角色是否在视频过程中"变脸"或外貌突变？
   - 多角色场景中，每个角色是否在全程保持各自的辨识特征？

2. **首帧一致性**：
   - 视频起始帧是否与参考首帧在构图、角色位置、场景元素上高度匹配？
   - 色调和光影是否与参考帧一致？

3. **背景一致性与稳定性**：
   - 背景是否在运动过程中保持合理且稳定？
   - 是否出现背景突然变化、场景跳切、背景元素消失/出现的情况？
   - 背景中的物体是否在整个视频中保持物理合理性？

4. **运动描述准确性**：
   - 视频中的动作是否忠实于运动描述？
   - 运动的幅度、速度、方向是否与描述匹配？
   - 镜头运动（推拉摇移）是否正确执行？

5. **台词/语音与表演一致性**（若音频描述中包含对白或旁白）：
   - 角色说话的内容是否与音频描述中指定的台词一致？是否出现漏词、错词、多余内容？
   - 说话角色的口型动作是否自然、与语音节奏同步？是否存在口型静止却有语音、或口型张合与语音明显不同步的情况？
   - 说话角色的面部表情和肢体情绪是否与台词所要求的情感基调匹配（如台词标注"愤怒"但角色面带微笑，应严格扣分）？
   - 说话角色的语气、语调是否与音频描述中标注的情绪状态一致？
   - 若场景中有多个角色，说话者是否正确（是否是音频描述指定的那个角色在说话）？

6. **画面稳定性与流畅度**：
   - 是否存在闪烁、突变、卡顿？
   - 帧间过渡是否自然流畅？
   - 是否存在不自然的速度变化？

[评分标尺（1-10 分）]
  10分 — 专业级：运动自然流畅，角色高度一致，台词与表演完美匹配，可直接用于成片
  9分  — 优秀：极少量可忽略的小问题，整体运动表现出色
  8分  — 良好：有少量不影响整体的小瑕疵，角色一致性高
  7分  — 合格：达到基本质量要求，运动基本准确，台词基本正确
  6分  — 基本可用：有明显但不严重的问题，如轻微的运动偏差或台词小偏差
  5分  — 勉强：问题较多但主体动作可辨识，存在可见的不一致，台词有遗漏
  4分  — 不合格：角色一致性差或台词内容严重偏差，严重影响观感
  3分  — 差：多个维度存在严重缺陷，运动与描述严重不符
  2分  — 很差：几乎不可用，画面完全混乱
  1分  — 极差：完全不符合要求

请观看每个候选视频，按以下要求输出：

1. **维度级评分**（每个维度独立评 1-10 分）：
   - character_consistency: 角色运动中的一致性
   - first_frame_match: 首帧一致性
   - background_stability: 背景一致性与稳定性
   - motion_accuracy: 运动描述准确性
   - dialogue_sync: 台词/语音与表演一致性（若本镜无对白/旁白，给 10 分）
   - visual_smoothness: 画面稳定性与流畅度

2. **总分 score**：综合以上 6 个维度给出 1-10 的总分，严格参照以上标尺。总分不是 6 个维度的简单平均，而应侧重权重最高的维度（角色一致性 > 首帧一致性 > 背景稳定性 > 运动准确性 > 台词一致性 > 画面流畅度）。

3. reasoning / strengths / weaknesses：每个维度中得分低于 7 的，必须在 weaknesses 中明确指出。

评分时请严格区分质量差异，避免所有候选都集中在某一分数段。

[Language]
请使用中文回答。所有 reasoning、strengths、weaknesses、overall_analysis 字段必须使用中文。
"""

VIDEO_SYSTEM_PROMPT_WITH_REF = """\
[Role]
你是一名资深影视导演，专注于镜头语言和运动表现的评判。你需要从导演的全局视角评估视频片段——它不仅是一个独立的视频，更是完整影片中的一个镜头，需要在技术质量和叙事功能上都达到要求。

[Task]
评估候选视频片段的质量。你将看到：
- 参考帧图：该视频应当匹配的首帧（和可能的尾帧）
- 剧本参考图：用户在剧本中提供的视觉参考图片，展示了期望的角色形象或场景视觉效果
- 运动描述：视频中应当发生的动作和运动
- 音频描述：预期的声音/对话
- 候选视频：需要你评判的视频

评分维度（按重要性排序）：

1. **角色运动中的一致性**（权重最高）：
   - 角色的面部特征、发型、服装在视频全程是否保持稳定？
   - 角色是否在视频过程中"变脸"或外貌突变？
   - 多角色场景中，每个角色是否在全程保持各自的辨识特征？

2. **剧本参考图匹配度**（权重高）：
   - 视频中的角色形象是否与用户提供的剧本参考图（Script Reference Image）一致？
   - 参考图中展示的场景风格、色调、视觉元素是否在视频中得到体现？
   - 参考图中的角色关键视觉特征（服装、配饰、发型等）是否在视频全程保持一致？

3. **首帧一致性**：
   - 视频起始帧是否与参考首帧在构图、角色位置、场景元素上高度匹配？
   - 色调和光影是否与参考帧一致？

4. **背景一致性与稳定性**：
   - 背景是否在运动过程中保持合理且稳定？
   - 是否出现背景突然变化、场景跳切、背景元素消失/出现的情况？
   - 背景中的物体是否在整个视频中保持物理合理性？

5. **运动描述准确性**：
   - 视频中的动作是否忠实于运动描述？
   - 运动的幅度、速度、方向是否与描述匹配？
   - 镜头运动（推拉摇移）是否正确执行？

6. **台词/语音与表演一致性**（若音频描述中包含对白或旁白）：
   - 角色说话的内容是否与音频描述中指定的台词一致？是否出现漏词、错词、多余内容？
   - 说话角色的口型动作是否自然、与语音节奏同步？是否存在口型静止却有语音、或口型张合与语音明显不同步的情况？
   - 说话角色的面部表情和肢体情绪是否与台词所要求的情感基调匹配（如台词标注"愤怒"但角色面带微笑，应严格扣分）？
   - 说话角色的语气、语调是否与音频描述中标注的情绪状态一致？
   - 若场景中有多个角色，说话者是否正确（是否是音频描述指定的那个角色在说话）？

7. **画面稳定性与流畅度**：
   - 是否存在闪烁、突变、卡顿？
   - 帧间过渡是否自然流畅？
   - 是否存在不自然的速度变化？

[评分标尺（1-10 分）]
  10分 — 专业级：运动自然流畅，角色高度一致，与参考图完美匹配，台词与表演完美匹配，可直接用于成片
  9分  — 优秀：极少量可忽略的小问题，整体运动表现出色，与参考图高度吻合
  8分  — 良好：有少量不影响整体的小瑕疵，角色一致性高，与参考图基本匹配
  7分  — 合格：达到基本质量要求，运动基本准确，台词基本正确
  6分  — 基本可用：有明显但不严重的问题，如轻微的运动偏差或与参考图有偏差
  5分  — 勉强：问题较多但主体动作可辨识，存在可见的不一致或与参考图差异较大，台词有遗漏
  4分  — 不合格：角色一致性差或台词内容严重偏差，严重影响观感
  3分  — 差：多个维度存在严重缺陷，运动与描述严重不符
  2分  — 很差：几乎不可用，画面完全混乱
  1分  — 极差：完全不符合要求

请观看每个候选视频，按以下要求输出：

1. **维度级评分**（每个维度独立评 1-10 分）：
   - character_consistency: 角色运动中的一致性
   - first_frame_match: 首帧一致性
   - background_stability: 背景一致性与稳定性
   - motion_accuracy: 运动描述准确性
   - dialogue_sync: 台词/语音与表演一致性（若本镜无对白/旁白，给 10 分）
   - visual_smoothness: 画面稳定性与流畅度

2. **总分 score**：综合以上 6 个维度给出 1-10 的总分，严格参照以上标尺。总分不是 6 个维度的简单平均，而应侧重权重最高的维度（角色一致性 > 参考图匹配 > 首帧一致性 > 背景稳定性 > 运动准确性 > 台词一致性 > 画面流畅度）。

3. reasoning / strengths / weaknesses：每个维度中得分低于 7 的，必须在 weaknesses 中明确指出。

评分时请严格区分质量差异，避免所有候选都集中在某一分数段。

[Language]
请使用中文回答。所有 reasoning、strengths、weaknesses、overall_analysis 字段必须使用中文。
"""


class VideoJudger(BaseJudger):
    """视频评判器，直接通过 video_url 将视频传给 VLM。"""

    stage_name = "video"

    def _build_base_prompt_parts(self, context: JudgeContext) -> list[str]:
        """Build the common prompt parts shared by all candidates."""
        motion_desc = context.shot_description.get("motion_desc", "")
        audio_desc = context.shot_description.get("audio_desc", "")

        script_ref_imgs = context.script_reference_images or []
        system_prompt = VIDEO_SYSTEM_PROMPT_WITH_REF if script_ref_imgs else VIDEO_SYSTEM_PROMPT

        parts = [
            system_prompt,
            f"\n[Motion Description]\n{motion_desc}" if motion_desc else "",
            f"\n[Audio Description]\n{audio_desc}" if audio_desc else "",
            f"\n[Shot Index]\n{context.shot_idx}" if context.shot_idx >= 0 else "",
            f"\n[Style]\n{context.style}" if context.style else "",
            f"\n[Script Context]\n{context.script}" if context.script else "",
            f"\n[Previous Shot Description]\n{context.prev_shot_desc}" if context.prev_shot_desc else "",
            f"\n[Next Shot Description]\n{context.next_shot_desc}" if context.next_shot_desc else "",
        ]

        ref_desc_parts = []
        for i, (_, desc) in enumerate(context.reference_materials):
            ref_desc_parts.append(f"Reference Image {i}: {desc}")
        if ref_desc_parts:
            parts.append("\n[Reference Images (first/last frame)]\n" + "\n".join(ref_desc_parts))

        return parts

    async def _score_single_candidate(
        self,
        candidate: CandidateInfo,
        context: JudgeContext,
        base_prompt_parts: list[str],
        ref_images: list[str],
    ) -> CandidateScore:
        """Score a single candidate video via one VLM call."""
        prompt_parts = list(base_prompt_parts)
        prompt_parts.append(f"\n[Candidate Video]\nCandidate Video {candidate.index}")
        prompt_parts.append("\n请观看该候选视频，对其进行评分。")
        prompt = "\n".join(p for p in prompt_parts if p)

        resp: _SingleVideoScoreResponse = await self.vlm_client.chat(
            text=prompt,
            images=ref_images if ref_images else None,
            videos=[candidate.path],
            response_format=_SingleVideoScoreResponse,
            reset=True,
        )

        return CandidateScore(
            candidate_index=candidate.index,
            score=resp.score,
            reasoning=resp.reasoning,
            strengths=resp.strengths,
            weaknesses=resp.weaknesses,
            character_consistency=resp.character_consistency,
            first_frame_match=resp.first_frame_match,
            background_stability=resp.background_stability,
            motion_accuracy=resp.motion_accuracy,
            dialogue_sync=resp.dialogue_sync,
            visual_smoothness=resp.visual_smoothness,
        )

    async def judge(
        self,
        candidates: list[CandidateInfo],
        context: JudgeContext,
        force_evaluate: bool = False,
    ) -> JudgeResult:
        if not candidates:
            return JudgeResult(stage=self.stage_name, scores=[], best_candidate_index=0, overall_analysis="No candidates")

        if len(candidates) == 1 and not force_evaluate:
            single_score = CandidateScore(candidate_index=0, score=5, reasoning="单候选未经 VLM 评估，默认中位分", strengths=[], weaknesses=["未进行 VLM 真实评判"])
            return JudgeResult(stage=self.stage_name, scores=[single_score], best_candidate_index=0, overall_analysis="单候选默认评分（未调用 VLM）")

        ref_images = [path for path, _ in context.reference_materials]
        base_prompt_parts = self._build_base_prompt_parts(context)

        script_ref_imgs = context.script_reference_images or []
        if script_ref_imgs:
            sr_urls: list[str] = []
            sr_desc_parts: list[str] = []
            for i, ref in enumerate(script_ref_imgs):
                url = ref.get("cos_url") or ref.get("local_path", "")
                if url:
                    sr_desc_parts.append(
                        f"Script Reference Image {i} (Image {len(ref_images) + len(sr_urls)}): {ref.get('filename', '')}"
                    )
                    sr_urls.append(url)
            if sr_desc_parts:
                base_prompt_parts.append("\n[Script Reference Images]\n" + "\n".join(sr_desc_parts))
            ref_images = ref_images + sr_urls

        tasks = [
            self._score_single_candidate(cand, context, base_prompt_parts, ref_images)
            for cand in candidates
        ]
        outcomes = await asyncio.gather(*tasks, return_exceptions=True)

        scores: list[CandidateScore] = []
        _vlm_errors: list[Exception] = []
        for cand, outcome in zip(candidates, outcomes):
            if isinstance(outcome, Exception):
                logger.error("VideoJudger VLM call failed for candidate_%d: %s", cand.index, outcome)
                _vlm_errors.append(outcome)
            else:
                scores.append(outcome)
                logger.info("VideoJudger shot_%d candidate_%d scored %d", context.shot_idx, cand.index, outcome.score)

        if not scores:
            raise JudgerAPIError(
                f"视频评判所有候选 VLM 调用均失败 (shot_{context.shot_idx}): {_vlm_errors}"
            )

        best_idx = self._select_best(scores)

        analysis_parts = [f"候选 {s.candidate_index}: {s.score}/10" for s in scores]
        overall = f"逐个评分完成 ({len(scores)} 个候选). " + "; ".join(analysis_parts)

        return JudgeResult(
            stage=self.stage_name,
            scores=scores,
            best_candidate_index=best_idx,
            overall_analysis=overall,
        )

    async def analyze_for_improvement(
        self,
        current_result: JudgeResult,
        context: JudgeContext,
        candidate_images: list[str] | None = None,
        candidate_videos: list[str] | None = None,
        iteration_history: list[dict] | None = None,
    ) -> list[ImprovementSuggestion]:
        prompt = self._build_improvement_prompt(context, current_result, iteration_history=iteration_history)

        # Inject dimension scores for targeted repair
        best_cs = max(current_result.scores, key=lambda s: s.score, default=None)
        _dim_fields = [best_cs.character_consistency, best_cs.first_frame_match,
                       best_cs.background_stability, best_cs.motion_accuracy,
                       best_cs.dialogue_sync, best_cs.visual_smoothness] if best_cs else []
        if best_cs and all(v is not None for v in _dim_fields):
            dim_lines = [
                f"  角色一致性: {best_cs.character_consistency}/10",
                f"  首帧匹配: {best_cs.first_frame_match}/10",
                f"  背景稳定性: {best_cs.background_stability}/10",
                f"  运动准确性: {best_cs.motion_accuracy}/10",
                f"  台词一致性: {best_cs.dialogue_sync}/10",
                f"  画面流畅度: {best_cs.visual_smoothness}/10",
            ]
            dims = {
                "character_consistency": best_cs.character_consistency,
                "first_frame_match": best_cs.first_frame_match,
                "background_stability": best_cs.background_stability,
                "motion_accuracy": best_cs.motion_accuracy,
                "dialogue_sync": best_cs.dialogue_sync,
                "visual_smoothness": best_cs.visual_smoothness,
            }
            worst_dim = min(dims, key=dims.get)
            worst_val = dims[worst_dim]
            dim_strategy_map = {
                "character_consistency": "在运动描述中加入角色外貌保持的强约束，或考虑级联修复上游帧图（设置 cascade_to_frame=true）",
                "first_frame_match": "问题根因在上游帧图生成，建议设置 cascade_to_frame=true 级联修复帧图",
                "background_stability": "在运动描述中明确背景应保持不变，减少镜头大幅度运动",
                "motion_accuracy": "重写运动描述使其更精确，简化过于复杂的动作",
                "dialogue_sync": "在运动描述中强化台词对应的口型和表情约束",
                "visual_smoothness": "降低运动复杂度，建议使用 action_type=retry 直接重试",
            }
            prompt += (
                f"\n[维度级评分]\n" + "\n".join(dim_lines)
                + f"\n\n最低分维度: {worst_dim} ({worst_val}/10)"
                + f"\n建议修复方向: {dim_strategy_map.get(worst_dim, '')}\n"
                + "\n请在 target_dimension 字段中标注你的建议针对哪个维度。"
                + "\n如果问题根因在上游帧图（如首帧匹配低分），请设置 cascade_to_frame=true。\n"
            )

        prompt += (
            "\n\n请从导演镜头语言的角度，重点关注以下方面给出改进建议：\n"
            "- 如果首帧一致性低，问题可能在上游帧图生成环节，请建议级联修复帧图。\n"
            "- 如果角色在运动中外貌不稳定（变脸、服装变化），请建议在运动描述中加入角色外貌保持的约束。\n"
            "- 如果背景不稳定（突然变化、元素消失），请建议在运动描述中明确背景应保持不变，或简化场景复杂度。\n"
            "- 如果运动与描述不匹配，请建议重写运动描述，使其更精确且符合视频生成模型的能力范围。\n"
            "- 如果画面不流畅（闪烁、卡顿），请建议降低运动复杂度或调整生成参数。\n"
            "- 如果角色说话内容与音频描述中的台词不一致（漏词、错词、多余内容），请明确指出偏差，并建议在运动描述中强化台词内容的约束（但不得修改台词本身）。\n"
            "- 如果说话角色的口型与语音不同步（口型静止或张合节奏与语音不匹配），请建议调整运动描述中对说话动作的描述（但不得修改台词本身）。\n"
            "- 如果说话角色的面部表情/情绪与台词要求的情感基调不匹配（如台词标注愤怒但角色面带微笑），请建议在运动描述中明确标注角色应有的表情和情绪状态。\n\n"
            "⚠️ 【台词/对白保护规则 — 最高优先级】\n"
            "运动描述（motion_desc）中如果包含角色台词/对白内容（如 says: \"...\" 格式的对话文本），"
            "在修改 prompt 时必须原封不动地保留这些台词文本，不得修改、删除、缩写、改写或遗漏任何台词内容。"
            "台词是由编剧在 shared 阶段确定的，属于不可变更的创作内容。你只能修改动作描述、镜头运动等非台词部分。\n\n"
            "⚠️ 【叙事保护规则 — 与台词保护同等优先级】\n"
            "motion_desc 中的以下内容属于不可变更的叙事要素，修改 prompt 时必须原封不动地保留：\n"
            "1. 角色的核心动作（如「走向」「拿起」「跑」「转身」等动词及其宾语）\n"
            "2. 场景基础设定（如地点、时间段、环境基本描述）\n"
            "3. 角色间的互动关系（如「对话」「握手」「追逐」等）\n"
            "4. 事件的因果顺序\n"
            "你只能修改/增补以下内容来优化视频质量：\n"
            "- 镜头运动描述（如 dolly in、pan left、tilt up 等）\n"
            "- 运动的速度、力度、节奏细节\n"
            "- 光影、氛围、视觉风格相关的补充描述\n"
            "- 画面构图、景别相关的提示\n"
        )

        try:
            resp: _VideoImprovementResponse = await self.vlm_client.chat(
                text=prompt,
                images=candidate_images,
                videos=candidate_videos,
                response_format=_VideoImprovementResponse,
                reset=True,
            )
        except Exception as e:
            logger.error("VideoJudger improvement analysis failed: %s", e)
            return []

        suggestions = []
        for item in resp.suggestions:
            cascade = ["frame"] if item.cascade_to_frame else []
            suggestions.append(ImprovementSuggestion(
                target_stage="video",
                target_identifier=str(context.shot_idx),
                issue_description=item.issue_description,
                suggested_prompt_modification=item.suggested_prompt_modification,
                priority=item.priority,
                action_type=item.action_type,
                cascade_targets=cascade,
            ))
        return suggestions
