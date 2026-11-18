"""BaseJudger — 所有阶段评判器的抽象基类。

每个具体 Judger（PortraitJudger / FrameJudger / VideoJudger）需要实现：
  - judge()                  : 固定选优模式的核心方法
  - analyze_for_improvement(): 自适应模式的分析方法
"""

from __future__ import annotations

import json
import logging
import os
from abc import ABC, abstractmethod
from typing import Any

from dramachain_agent.auto_judger.models import (
    CandidateInfo,
    CandidateScore,
    ImprovementSuggestion,
    JudgeContext,
    JudgeResult,
)
from dramachain_agent.auto_judger.vlm_client import JudgerVLMClient

logger = logging.getLogger(__name__)


class BaseJudger(ABC):
    """抽象评判器基类，所有阶段 Judger 共享的骨架逻辑。"""

    stage_name: str = "base"

    def __init__(self, vlm_client: JudgerVLMClient):
        self.vlm_client = vlm_client

    # ------------------------------------------------------------------
    # 必须实现的抽象方法
    # ------------------------------------------------------------------

    @abstractmethod
    async def judge(
        self,
        candidates: list[CandidateInfo],
        context: JudgeContext,
        force_evaluate: bool = False,
    ) -> JudgeResult:
        """对一组候选进行评分，返回含最佳候选索引的 JudgeResult。

        Args:
            force_evaluate: 为 True 时即使只有 1 个候选也调用 VLM 真实评分，
                            用于 auto_adaptive 模式获取真实质量分数。
        """
        ...

    @abstractmethod
    async def analyze_for_improvement(
        self,
        current_result: JudgeResult,
        context: JudgeContext,
        candidate_images: list[str] | None = None,
        candidate_videos: list[str] | None = None,
        iteration_history: list[dict] | None = None,
    ) -> list[ImprovementSuggestion]:
        """基于当前评分结果，生成自适应改进建议。

        Args:
            candidate_images: 当前候选的图片路径列表（让 VLM 看到实际产物）。
            candidate_videos: 当前候选的视频路径列表。
            iteration_history: 该 key 的历史迭代记录列表（含策略和分数变化）。
        """
        ...

    # ------------------------------------------------------------------
    # 通用辅助方法（子类可复用 / 覆盖）
    # ------------------------------------------------------------------

    def _build_score_prompt(self, context: JudgeContext) -> str:
        """构建通用评分引导 prompt，子类可覆盖以定制。"""
        return (
            "你是一名资深影视导演，从专业视角评估 AI 生成的视觉内容质量。\n"
            "请为每个候选按 1-10 分制评分，严格参照以下标尺：\n"
            "  10分—专业级(无瑕疵) | 9分—优秀 | 8分—良好 | 7分—合格 | 6分—基本可用 | 5分—勉强 | 4分—不合格 | 3分—差 | 2分—很差 | 1分—极差\n\n"
            "对每个候选，请提供：\n"
            "  - score（整数 1-10，必须严格区分质量差异，不要所有候选都给近似分数）\n"
            "  - reasoning（详细分析，需从导演视角说明对整体影片质量的影响）\n"
            "  - strengths（优点列表）\n"
            "  - weaknesses（不足列表，特别关注 AI 生成的典型瑕疵）\n"
            f"\n目标描述：\n{context.target_description}\n"
            "请使用中文回答。所有 reasoning、strengths、weaknesses、overall_analysis、issue_description、suggested_prompt_modification 字段必须使用中文。"
        )

    def _build_improvement_prompt(
        self, context: JudgeContext, result: JudgeResult,
        iteration_history: list[dict] | None = None,
    ) -> str:
        """构建自适应改进分析 prompt，含历史迭代记录和行动策略选择。"""
        scores_text = "\n".join(
            f"  候选 {s.candidate_index}: 分数={s.score}/10, 不足={s.weaknesses}"
            for s in result.scores
        )
        prompt = (
            "你是一名资深影视导演，正在审片过程中发现了质量问题。\n"
            "请基于以下评分结果，从导演的专业视角分析问题的根本原因，并给出具体的、可操作的改进建议。\n\n"
            "分析要求：\n"
            "1. 根因分析：不只描述表面现象，要分析导致低分的根本原因（是 prompt 描述不够精确？是参考图不够清晰？是生成模型的局限性？）\n"
            "2. 叙事影响：该问题如果不修复，会如何影响最终影片的整体观感和叙事连贯性？\n"
            "3. 可操作建议：给出具体的 prompt 修改文本，而非笼统的建议。新 prompt 应该直接可用于替换原有描述。\n\n"
            f"阶段: {result.stage}\n"
            f"评分结果:\n{scores_text}\n"
            f"整体分析: {result.overall_analysis}\n\n"
            f"当前目标描述:\n{context.target_description}\n"
            f"风格: {context.style}\n\n"
        )

        if iteration_history:
            history_lines = []
            for h in iteration_history:
                strat = h.get("strategy", "unknown")
                old_s = h.get("old_score", "?")
                new_s = h.get("new_score", "?")
                summary = h.get("suggestion_summary", "")
                line = f"  迭代 #{h.get('iteration', '?')}: 策略={strat}, 分数变化: {old_s}→{new_s}"
                if summary:
                    line += f", 修改内容: {summary}"
                weaknesses = h.get("weaknesses", [])
                if weaknesses:
                    line += f", 主要弱点: {'; '.join(weaknesses[:3])}"
                analysis = h.get("overall_analysis", "")
                if analysis:
                    line += f", 总体分析: {analysis[:150]}"
                history_lines.append(line)
            prompt += (
                "[历史迭代记录]\n"
                "以下是之前的改进尝试及其效果：\n"
                + "\n".join(history_lines) + "\n"
                "请不要重复之前无效的建议，尝试不同的改进方向。"
                "尤其关注「弱点」和「总体分析」中反复出现的问题，说明之前的修复策略可能未触及根本原因。\n\n"
            )

        prompt += (
            "请为每个问题提供：\n"
            "  - issue_description（问题描述：明确指出具体的质量缺陷及其位置）\n"
            "  - suggested_prompt_modification（建议的新 prompt 文本：直接给出可替换的完整描述。如果 action_type 为 retry 则可留空）\n"
            "  - priority（1-5，数字越大越紧急。5=严重影响成片质量必须立即修复，1=锦上添花可暂缓）\n"
            "  - action_type（行动策略，必须从以下二选一）：\n"
            "      \"retry\" — 问题属于 AI 生成的随机性瑕疵（如纹理涂抹、光影不自然、色彩偏差），不需要修改描述，直接重新生成即可\n"
            "      \"modify\" — 问题属于 prompt 描述不准确导致的内容偏差（场景错误、动作不对、角色特征不匹配），需要修改描述后重新生成\n\n"
            "⚠️ 【台词/对白保护规则 — 最高优先级】\n"
            "描述中如果包含角色台词/对白内容（如 says: \"...\"、[Speaker] xxx: \"...\" 等格式的对话文本），"
            "在修改 prompt 时必须原封不动地保留这些台词文本，不得修改、删除、缩写、改写或遗漏任何台词内容。"
            "台词是由编剧在 shared 阶段确定的，属于不可变更的创作内容。"
            "你只能修改视觉描述、动作描述、场景描述、构图描述等非台词部分。\n\n"
            "⚠️ 【叙事保护规则 — 与台词保护同等优先级】\n"
            "描述中的以下叙事核心要素不可变更：(1) 角色的核心动作及其宾语，(2) 场景基础设定，"
            "(3) 角色间的互动关系，(4) 事件的因果顺序。"
            "你只能修改/增补：镜头运动、速度节奏、光影氛围、构图景别等视觉质量相关的描述。\n\n"
            "请使用中文回答。所有 issue_description、suggested_prompt_modification 字段必须使用中文。"
        )
        return prompt

    def _select_best(self, scores: list[CandidateScore]) -> int:
        """从评分列表中选出最佳候选索引。返回 -1 如果无可选项。"""
        if not scores:
            return -1
        return max(scores, key=lambda s: s.score).candidate_index

    def save_result(self, result: JudgeResult, save_path: str):
        """将评判结果持久化为 JSON。"""
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(result.model_dump(), f, ensure_ascii=False, indent=2)
        logger.info("Saved judge result to %s", save_path)

    @staticmethod
    def load_result(path: str) -> JudgeResult | None:
        """从磁盘加载已有评判结果（断点续跑时跳过重复评判）。"""
        if not os.path.isfile(path):
            return None
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return JudgeResult.model_validate(data)
        except Exception:
            return None
