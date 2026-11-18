"""AutoJudger 统一数据模型"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class JudgerAPIError(Exception):
    """Judger VLM API 调用失败时抛出的异常，用于中断任务而非产生虚假评分。"""
    pass


class CandidateInfo(BaseModel):
    """单个候选的描述信息"""
    index: int = Field(..., description="候选编号")
    path: str = Field(..., description="候选文件路径（图片或视频）")
    metadata: dict[str, Any] = Field(default_factory=dict, description="阶段特定元数据")


class JudgeContext(BaseModel):
    """评判所需的上下文信息"""
    stage: str = Field(..., description="阶段标识: portrait / frame / video")
    target_description: str = Field(..., description="目标描述文本（角色描述 / 帧描述 / motion_desc）")
    reference_materials: list[tuple[str, str]] = Field(
        default_factory=list,
        description="参考素材列表 [(path, description), ...]",
    )
    script: str = Field(default="", description="原始剧本文本")
    shot_description: dict[str, Any] = Field(default_factory=dict, description="ShotDescription（帧 / 视频阶段）")
    style: str = Field(default="", description="风格描述")
    character_name: str = Field(default="", description="角色名（肖像阶段）")
    view_type: str = Field(default="", description="视角类型 front / side / back（肖像阶段）")
    frame_type: str = Field(default="", description="帧类型 first_frame / last_frame（帧阶段）")
    shot_idx: int = Field(default=-1, description="分镜编号（帧 / 视频阶段）")
    prev_shot_desc: str = Field(default="", description="前一镜头的运动描述（视频阶段，用于衔接评判）")
    next_shot_desc: str = Field(default="", description="后一镜头的运动描述（视频阶段，用于衔接评判）")
    script_reference_images: list[dict] | None = Field(default=None, description="剧本参考图列表 [{id, filename, cos_url, local_path}, ...]")


class CandidateScore(BaseModel):
    """单个候选的评分结果"""
    model_config = {"extra": "allow"}

    candidate_index: int = Field(..., description="候选编号")
    score: int = Field(..., ge=1, le=10, description="评分 (1-10)")
    reasoning: str = Field(..., description="详细归因分析")
    strengths: list[str] = Field(default_factory=list, description="优势")
    weaknesses: list[str] = Field(default_factory=list, description="不足")

    # Video 维度级评分（仅 video 阶段填充，portrait/frame 阶段为 None）
    character_consistency: int | None = Field(default=None, ge=1, le=10, description="角色运动一致性 (1-10)")
    first_frame_match: int | None = Field(default=None, ge=1, le=10, description="首帧一致性 (1-10)")
    background_stability: int | None = Field(default=None, ge=1, le=10, description="背景稳定性 (1-10)")
    motion_accuracy: int | None = Field(default=None, ge=1, le=10, description="运动描述准确性 (1-10)")
    dialogue_sync: int | None = Field(default=None, ge=1, le=10, description="台词/语音一致性 (1-10)")
    visual_smoothness: int | None = Field(default=None, ge=1, le=10, description="画面流畅度 (1-10)")


class JudgeResult(BaseModel):
    """一组候选的评判汇总"""
    stage: str = Field(..., description="阶段标识")
    scores: list[CandidateScore] = Field(default_factory=list, description="各候选评分")
    best_candidate_index: int = Field(..., description="最佳候选编号")
    overall_analysis: str = Field(default="", description="整体分析")


class FileModification(BaseModel):
    """自适应模式下的具体文件修改动作"""
    file_path: str = Field(..., description="目标文件的相对路径（相对于 working_dir）")
    field_path: str = Field(default="", description="JSON 文件中要修改的字段路径，如 'ff_desc' 或 'motion_desc'")
    action: str = Field(default="update", description="动作类型: update / replace_image / append_prompt")
    old_value: str = Field(default="", description="原始值（用于确认和日志）")
    new_value: str = Field(..., description="新值")
    reason: str = Field(default="", description="修改原因")


class ImprovementSuggestion(BaseModel):
    """自适应模式下的改进建议"""
    target_stage: str = Field(..., description="目标阶段: portrait / frame / video")
    target_identifier: str = Field(..., description="目标标识（角色名 或 shot_idx）")
    issue_description: str = Field(..., description="问题描述")
    suggested_prompt_modification: str = Field(default="", description="建议的 prompt 修改内容")
    suggested_reference_changes: list[str] = Field(default_factory=list, description="建议替换或新增的参考图")
    file_modifications: list[FileModification] = Field(default_factory=list, description="具体文件修改动作列表")
    priority: int = Field(default=3, ge=1, le=5, description="优先级 (1-5，越高越优先)")
    cascade_targets: list[str] = Field(default_factory=list, description="需要级联重生成的下游标识列表")
    action_type: str = Field(default="modify", description="行动类型: retry（直接重试）/ modify（修改 prompt）")


class FramePairConsistencyItem(BaseModel):
    """单个 shot 的首尾帧配对一致性评判结果"""
    shot_idx: int = Field(..., description="shot 编号")
    is_consistent: bool = Field(..., description="首尾帧之间是否物理/叙事一致")
    consistency_score: int = Field(default=10, ge=1, le=10, description="配对一致性评分 (1-10)")
    problematic_frame: str = Field(default="", description="问题帧: first_frame / last_frame / both / 空串(一致时)")
    root_cause: str = Field(
        default="",
        description="问题归因: first_frame_deviation / last_frame_deviation / both_deviation / description_conflict",
    )
    issue_description: str = Field(default="", description="不一致问题的具体描述")
    suggested_fix: str = Field(default="", description="VLM 建议的修复方向")


class FramePairConsistencyResult(BaseModel):
    """所有 shot 的首尾帧配对一致性评判聚合结果"""
    items: list[FramePairConsistencyItem] = Field(default_factory=list)
    all_consistent: bool = Field(default=True, description="所有帧对是否都一致")
    summary: str = Field(default="", description="整体摘要")


class ShotCoherenceIssue(BaseModel):
    """滑动窗口内检测到的单条跨 Shot 连贯性问题"""
    shot_idx: int = Field(..., description="有问题的 shot 编号")
    related_shot_idx: int = Field(default=-1, description="与之冲突的相邻 shot 编号, -1 表示自身内部问题")
    dimension: str = Field(
        ...,
        description="问题维度: narrative_flow / scene_continuity / character_consistency / physical_plausibility",
    )
    severity: int = Field(..., ge=1, le=10, description="严重程度 (1-10)")
    description: str = Field(..., description="问题描述")
    problematic_frame: str = Field(default="", description="问题帧: first_frame / last_frame / both")
    suggested_fix: str = Field(default="", description="修复建议")


class WindowCoherenceResult(BaseModel):
    """一个滑动窗口的跨 Shot 连贯性检查结果"""
    window_shots: list[int] = Field(..., description="窗口包含的 shot 编号列表")
    coherence_score: int = Field(default=10, ge=1, le=10, description="整体连贯性评分 (1-10)")
    issues: list[ShotCoherenceIssue] = Field(default_factory=list, description="检测到的问题列表")
    analysis: str = Field(default="", description="整体分析")


class CrossShotCoherenceResult(BaseModel):
    """跨 Shot 全面连贯性检查聚合结果 (替代旧的 CrossShotConsistencyResult)"""
    windows: list[WindowCoherenceResult] = Field(default_factory=list)
    all_coherent: bool = Field(default=True, description="所有窗口是否都连贯")
    summary: str = Field(default="", description="整体摘要")
    problematic_shots: list[int] = Field(default_factory=list, description="有问题的 shot 编号聚合")


class PairRepairAction(BaseModel):
    """配对检查修复动作"""
    shot_idx: int = Field(..., description="shot 编号")
    root_cause: str = Field(default="", description="问题归因")
    action: str = Field(default="", description="修复动作描述")
    issue: str = Field(default="", description="问题描述")
    score: int = Field(default=0, description="一致性评分")


class CoherenceRepairAction(BaseModel):
    """连贯性修复动作"""
    shot_idx: int = Field(..., description="shot 编号")
    dimension: str = Field(default="", description="问题维度")
    severity: int = Field(default=0, description="严重程度")
    issue: str = Field(default="", description="问题描述")
    problematic_frame: str = Field(default="", description="问题帧")
    suggested_fix: str = Field(default="", description="修复建议")


class AdaptiveIterationRecord(BaseModel):
    """单轮自适应迭代的记录"""
    model_config = {"extra": "allow"}

    iteration: int = Field(..., description="迭代轮次")
    stage: str = Field(default="", description="阶段标识: portrait / frame / video / pair_fix / coherence_fix")
    sub_iteration: int = Field(default=0, description="阶段内子轮次")
    stage_scores: dict[str, Any] = Field(
        default_factory=dict,
        description="各阶段评分 {stage_key: JudgeResult.model_dump()}",
    )
    suggestions: list[ImprovementSuggestion] = Field(default_factory=list)
    file_modifications_applied: list[FileModification] = Field(default_factory=list, description="本轮实际执行的文件修改")
    actions_taken: list[str] = Field(default_factory=list, description="实际执行的动作")
    improved: bool = Field(default=False, description="本轮是否有改善")
    strategy_used: str = Field(default="", description="本轮使用的策略: retry / modify / mixed")
    pair_check_results: dict[str, Any] | None = Field(default=None, description="配对检查结果（pair_fix 阶段）")
    coherence_results: dict[str, Any] | None = Field(default=None, description="连贯性检查结果（coherence_fix 阶段）")
    repair_actions: list[dict[str, Any]] = Field(default_factory=list, description="修复动作列表")
