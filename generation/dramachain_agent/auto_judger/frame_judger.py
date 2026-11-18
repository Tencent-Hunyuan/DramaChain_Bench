"""FrameJudger — 首尾帧候选评判器。

评分维度：
  1. 角色一致性（与参考肖像的外貌匹配度）
  2. 空间布局一致性（角色位置、场景构图、透视关系）
  3. 描述准确性（与 ff_desc / lf_desc 的语义匹配）
  4. 画面质量（清晰度、无黑边）
"""

from __future__ import annotations

import logging

from pydantic import BaseModel, Field

from dramachain_agent.auto_judger.base_judger import BaseJudger
from dramachain_agent.auto_judger.models import (
    CandidateInfo,
    CandidateScore,
    FramePairConsistencyItem,
    ImprovementSuggestion,
    JudgeContext,
    JudgeResult,
    JudgerAPIError,
    ShotCoherenceIssue,
    WindowCoherenceResult,
)

logger = logging.getLogger(__name__)


# ── VLM 输出结构 ──────────────────────────────────────────────

class _FrameScoreItem(BaseModel):
    candidate_index: int = Field(..., description="Candidate index (0-based)")
    score: int = Field(..., ge=1, le=10, description="Overall score 1-10")
    reasoning: str = Field(..., description="详细的评分分析理由")
    strengths: list[str] = Field(default_factory=list, description="优点列表")
    weaknesses: list[str] = Field(default_factory=list, description="缺点列表")

class _FrameJudgeResponse(BaseModel):
    scores: list[_FrameScoreItem] = Field(..., description="Scores for each candidate")
    best_candidate_index: int = Field(..., description="Index of the best candidate")
    overall_analysis: str = Field(default="", description="整体分析总结")

class _PairScoreItem(BaseModel):
    pair_index: int = Field(..., description="Candidate pair index (0-based)")
    score: int = Field(..., ge=1, le=10, description="Overall pair score 1-10")
    first_frame_quality: int = Field(default=5, ge=1, le=10, description="首帧单独质量 1-10")
    last_frame_quality: int = Field(default=5, ge=1, le=10, description="尾帧单独质量 1-10")
    pair_coherence: int = Field(default=5, ge=1, le=10, description="首尾帧配对一致性 1-10")
    reasoning: str = Field(..., description="详细的评分分析理由")
    strengths: list[str] = Field(default_factory=list, description="优点列表")
    weaknesses: list[str] = Field(default_factory=list, description="缺点列表")

class _PairJudgeResponse(BaseModel):
    scores: list[_PairScoreItem] = Field(..., description="Scores for each candidate pair")
    best_pair_index: int = Field(..., description="Index of the best candidate pair")
    overall_analysis: str = Field(default="", description="整体分析总结")


class PairedCandidateInfo(BaseModel):
    """一组首尾帧候选对的信息"""
    index: int = Field(..., description="候选对编号")
    first_frame_path: str = Field(..., description="首帧候选图片路径")
    last_frame_path: str = Field(..., description="尾帧候选图片路径")


class _FrameImprovementItem(BaseModel):
    issue_description: str = Field(..., description="问题描述")
    suggested_prompt_modification: str = Field(default="", description="建议的 prompt 修改")
    suggested_reference_changes: list[str] = Field(default_factory=list, description="Reference changes")
    priority: int = Field(default=3, ge=1, le=5, description="Priority 1-5")
    action_type: str = Field(default="modify", description="行动类型: retry（直接重试）/ modify（修改 prompt）")

class _FrameImprovementResponse(BaseModel):
    suggestions: list[_FrameImprovementItem] = Field(default_factory=list)


# ── 首尾帧配对一致性 VLM 输出结构 ─────────────────────────────

class _FramePairJudgeResponse(BaseModel):
    shot_idx: int = Field(..., description="Shot 编号")
    is_consistent: bool = Field(..., description="首尾帧配对是否一致")
    consistency_score: int = Field(default=10, ge=1, le=10, description="一致性评分 1-10")
    problematic_frame: str = Field(default="", description="问题帧: first_frame / last_frame / both / 空串")
    root_cause: str = Field(
        default="",
        description="问题归因: first_frame_deviation / last_frame_deviation / both_deviation / description_conflict",
    )
    issue_description: str = Field(default="", description="具体问题描述")
    suggested_fix: str = Field(default="", description="修复方向建议")


# ── 跨 Shot 连贯性 VLM 输出结构 ──────────────────────────────

class _ShotCoherenceIssueVLM(BaseModel):
    shot_idx: int = Field(..., description="有问题的 shot 编号")
    related_shot_idx: int = Field(default=-1, description="与之冲突的相邻 shot 编号")
    dimension: str = Field(..., description="narrative_flow / scene_continuity / character_consistency / physical_plausibility")
    severity: int = Field(default=5, ge=1, le=10, description="严重程度 1-10")
    description: str = Field(default="", description="问题描述")
    problematic_frame: str = Field(default="", description="first_frame / last_frame / both")
    suggested_fix: str = Field(default="", description="修复建议")

class _WindowCoherenceResponse(BaseModel):
    coherence_score: int = Field(default=10, ge=1, le=10, description="整体连贯性评分 1-10")
    issues: list[_ShotCoherenceIssueVLM] = Field(default_factory=list, description="问题列表")
    analysis: str = Field(default="", description="整体分析")


# ── Judger 实现 ──────────────────────────────────────────────

FRAME_SYSTEM_PROMPT = """\
[Role]
你是一名资深影视导演，从分镜叙事的角度评判画面质量。你需要将每一帧视为完整影片中的一个镜头——它不仅要在技术上合格，还要在叙事上服务于整体故事。

[Task]
评估候选帧图（首帧或尾帧）的质量。你将看到：
- 参考肖像图：该镜头中出场角色的标准三视图
- 目标描述：该帧应呈现的画面内容
- 候选帧图：需要你评判的图片

评分维度（按重要性排序）：

1. **角色一致性**（权重最高）：
   - 画面中的角色是否与参考肖像在面部特征、发型、服装、体型上高度匹配？
   - 角色的辨识度是否足够——观众能否一眼认出这是同一角色？
   - 多个角色同时出场时，每个角色是否都保持了各自的独特特征？

2. **背景一致性**：
   - 场景环境是否与描述中的设定一致（室内/室外、时间、天气、地点）？
   - 背景中的物体、建筑、自然元素是否合理且与故事设定匹配？
   - 同一场景的不同镜头中，背景是否保持连贯（如果提供了剧本上下文）？

3. **叙事构图**：
   - 画面构图是否服务于故事情绪和节奏？
   - 角色的位置、姿态是否传达了正确的情感和动作意图？
   - 视角和景深选择是否合理？

4. **描述准确性**：
   - 画面内容是否准确反映了目标描述中提到的动作、场景、物体？
   - 角色的姿态和表情是否与描述一致？

5. **画面质量**：
   - 清晰度、色彩、光影是否自然？
   - 是否存在黑边、白边、噪点？

[评分标尺（1-10 分）]
  10分 — 专业级：构图精美，角色完美匹配参考，可直接用于成片
  9分  — 优秀：极少量可忽略的小问题，整体效果出色
  8分  — 良好：有少量不影响整体的小瑕疵，角色辨识度高
  7分  — 合格：达到基本质量要求，角色基本匹配
  6分  — 基本可用：有明显但不严重的问题，如轻微的角色特征偏差
  5分  — 勉强：问题较多但画面主体可辨识，存在明显的描述偏差
  4分  — 不合格：存在严重质量问题，角色无法辨认或场景严重不匹配
  3分  — 差：多个维度存在严重缺陷，画面与描述严重不符
  2分  — 很差：几乎不可用，角色形象严重失真
  1分  — 极差：完全不符合要求

请为每个候选评分 1-10，选出最佳候选。评分时请严格参照以上标尺，避免所有候选都集中在某一分数段。

[Language]
请使用中文回答。所有 reasoning、strengths、weaknesses、overall_analysis 字段必须使用中文。
"""

FRAME_SYSTEM_PROMPT_WITH_REF = """\
[Role]
你是一名资深影视导演，从分镜叙事的角度评判画面质量。你需要将每一帧视为完整影片中的一个镜头——它不仅要在技术上合格，还要在叙事上服务于整体故事。

[Task]
评估候选帧图（首帧或尾帧）的质量。你将看到：
- 参考肖像图：该镜头中出场角色的标准三视图
- 剧本参考图：用户在剧本中提供的视觉参考图片，展示了期望的视觉效果或角色形象
- 目标描述：该帧应呈现的画面内容
- 候选帧图：需要你评判的图片

评分维度（按重要性排序）：

1. **角色一致性**（权重最高）：
   - 画面中的角色是否与参考肖像在面部特征、发型、服装、体型上高度匹配？
   - 角色的辨识度是否足够——观众能否一眼认出这是同一角色？
   - 多个角色同时出场时，每个角色是否都保持了各自的独特特征？

2. **剧本参考图匹配度**（权重高）：
   - 候选帧的视觉效果是否与用户提供的剧本参考图（Script Reference Image）一致？
   - 参考图中展示的场景元素、色调、构图风格是否在候选帧中得到体现？
   - 参考图中的角色形象细节（服装、配饰、表情等）是否被准确还原？
   - 注意：参考图提供的是视觉方向参考，评判时关注整体风格和关键特征的匹配度。

3. **背景一致性**：
   - 场景环境是否与描述中的设定一致（室内/室外、时间、天气、地点）？
   - 背景中的物体、建筑、自然元素是否合理且与故事设定匹配？
   - 同一场景的不同镜头中，背景是否保持连贯（如果提供了剧本上下文）？

4. **叙事构图**：
   - 画面构图是否服务于故事情绪和节奏？
   - 角色的位置、姿态是否传达了正确的情感和动作意图？
   - 视角和景深选择是否合理？

5. **描述准确性**：
   - 画面内容是否准确反映了目标描述中提到的动作、场景、物体？
   - 角色的姿态和表情是否与描述一致？

6. **画面质量**：
   - 清晰度、色彩、光影是否自然？
   - 是否存在黑边、白边、噪点？

[评分标尺（1-10 分）]
  10分 — 专业级：构图精美，角色完美匹配参考，与剧本参考图高度吻合，可直接用于成片
  9分  — 优秀：极少量可忽略的小问题，整体效果出色，与参考图高度匹配
  8分  — 良好：有少量不影响整体的小瑕疵，角色辨识度高，与参考图基本匹配
  7分  — 合格：达到基本质量要求，角色基本匹配
  6分  — 基本可用：有明显但不严重的问题，如轻微的角色特征偏差或与参考图有偏差
  5分  — 勉强：问题较多但画面主体可辨识，存在明显的描述偏差或与参考图差异较大
  4分  — 不合格：存在严重质量问题，角色无法辨认或场景严重不匹配
  3分  — 差：多个维度存在严重缺陷，画面与描述严重不符
  2分  — 很差：几乎不可用，角色形象严重失真
  1分  — 极差：完全不符合要求

请为每个候选评分 1-10，选出最佳候选。评分时请严格参照以上标尺，避免所有候选都集中在某一分数段。

[Language]
请使用中文回答。所有 reasoning、strengths、weaknesses、overall_analysis 字段必须使用中文。
"""

FRAME_PAIR_SYSTEM_PROMPT = """\
[Role]
你是一名资深影视导演，正在审查同一镜头的首帧与尾帧之间的物理和叙事连贯性。

[Task]
你将看到同一 shot 的两张画面：
- 图片 1 = 首帧 (First Frame)
- 图片 2 = 尾帧 (Last Frame)

以及该 shot 的分镜描述（首帧描述、尾帧描述、运动描述）。

请从以下维度评判首尾帧之间的一致性：

1. **空间连续性**：物体/角色的空间位置关系在首尾帧间是否构成合理的运动轨迹？
   例如：首帧中角色 A 在角色 B 左侧，运动描述未提及位置互换，尾帧中 A 不应在 B 右侧。

2. **物理合理性**：状态变化是否符合物理规律？物体大小比例是否合理过渡？

3. **运动方向一致性**：运动描述所述的运动方向、速度感是否与画面变化吻合？

4. **叙事连贯性**：首帧的"起始状态"和尾帧的"终止状态"是否服务于该 shot 的叙事意图？

[Root Cause Diagnosis - 关键要求]
如果判定不一致，你**必须**明确诊断问题的根本原因：

- `first_frame_deviation`：首帧的构图/空间布局有问题，导致无法自然过渡到尾帧描述的终态
- `last_frame_deviation`：尾帧偏离了首帧+运动描述所暗示的合理终态
- `both_deviation`：两帧都存在与各自描述的偏差
- `description_conflict`：两帧各自都与描述匹配，但首帧描述、尾帧描述、运动描述之间存在逻辑矛盾

**不要默认假设尾帧一定是错误方** — 请客观分析。

[Language]
请使用中文回答所有文字字段。
"""

FRAME_PAIR_SYSTEM_PROMPT_WITH_REF = """\
[Role]
你是一名资深影视导演，正在审查同一镜头的首帧与尾帧之间的物理和叙事连贯性。

[Task]
你将看到同一 shot 的两张画面：
- 图片 1 = 首帧 (First Frame)
- 图片 2 = 尾帧 (Last Frame)

以及该 shot 的分镜描述（首帧描述、尾帧描述、运动描述）和用户在剧本中提供的参考图片（Script Reference Image）。

请从以下维度评判首尾帧之间的一致性：

1. **空间连续性**：物体/角色的空间位置关系在首尾帧间是否构成合理的运动轨迹？
   例如：首帧中角色 A 在角色 B 左侧，运动描述未提及位置互换，尾帧中 A 不应在 B 右侧。

2. **物理合理性**：状态变化是否符合物理规律？物体大小比例是否合理过渡？

3. **运动方向一致性**：运动描述所述的运动方向、速度感是否与画面变化吻合？

4. **叙事连贯性**：首帧的"起始状态"和尾帧的"终止状态"是否服务于该 shot 的叙事意图？

5. **剧本参考图一致性**：首尾帧中的角色形象、场景元素是否与剧本参考图中展示的视觉效果保持一致？

[Root Cause Diagnosis - 关键要求]
如果判定不一致，你**必须**明确诊断问题的根本原因：

- `first_frame_deviation`：首帧的构图/空间布局有问题，导致无法自然过渡到尾帧描述的终态
- `last_frame_deviation`：尾帧偏离了首帧+运动描述所暗示的合理终态
- `both_deviation`：两帧都存在与各自描述的偏差
- `description_conflict`：两帧各自都与描述匹配，但首帧描述、尾帧描述、运动描述之间存在逻辑矛盾

**不要默认假设尾帧一定是错误方** — 请客观分析。

[Language]
请使用中文回答所有文字字段。
"""

CROSS_SHOT_COHERENCE_PROMPT = """\
[Role]
你是一名资深影视导演，正在对成片前的连续分镜画面进行全面连贯性审查。\
你需要审视这些画面是否作为一段连续影片"讲得通"。

[Task]
审查以下连续镜头的画面，结合每个镜头的分镜描述，从四个维度评判：

1. **叙事衔接**：
   - 相邻镜头的画面是否构成流畅的视觉叙事？
   - 前一镜头的结束画面（尾帧，如有）与下一镜头的开始画面（首帧）之间是否衔接自然？
   - 是否有跳跃感、缺失关键过渡？

2. **场景连续性**：
   - 同一场景内的连续镜头，背景环境（建筑、家具、光照、天气）是否保持一致？
   - 场景切换（从室内到室外、从白天到夜晚等）是否与分镜描述吻合？
   - 是否有不应出现的场景变化（如同一个房间但家具布局突变）？

3. **角色剧情一致性**（非纯外貌一致性）：
   - 如果分镜描述中角色未发生变化，角色外貌（面部、发型、服装）应保持一致
   - 如果分镜描述中角色经历了变化（受伤、换装、时间流逝等），外貌变化应与描述吻合
   - 不要因为角色姿态、拍摄角度不同就判定为不一致
   - 关注角色数量是否正确（不应凭空出现或消失，除非分镜描述了进出场）

4. **物理合理性**：
   - 物体和角色的位置、大小、状态变化是否符合物理常识？
   - 前后帧之间的物理状态变化是否可能在连续时间内发生？

[评分标尺（1-10 分）]
  10分 — 完美连贯：像一部精心剪辑的电影，画面流畅自然
  8分  — 良好：有极少量可忽略的不连贯，不影响观感
  6分  — 可接受：有明显但不严重的衔接问题
  4分  — 问题显著：存在多处明显不连贯，影响观影体验
  2分  — 严重不连贯：画面之间几乎没有连贯性
  1分  — 完全断裂

[重要提示]
- 只报告**确实存在**的问题，不要凭空编造
- severity ≥ 7 的问题才需要修复，轻微问题仅记录即可
- 每个问题必须指明 problematic_frame（first_frame / last_frame / both）以便定向修复
- suggested_fix 中不要建议改变分镜描述的主体内容（背景设定、人物做了什么说了什么），\
只能建议改善画面生成质量

[Language]
请使用中文回答所有文字字段。
"""


FRAME_PAIR_CANDIDATE_PROMPT = """\
[Role]
你是一名资深影视导演，从分镜叙事的角度评判画面质量。你需要将每一组首尾帧视为同一镜头的起点和终点——它们不仅各自要在技术上合格，更要作为一个整体服务于镜头的叙事意图。

[Task]
你将看到 N 组候选首尾帧对。每组包含一张首帧和一张尾帧，它们将共同定义一个镜头的视觉起止状态并用于生成视频。
你还将看到参考肖像图（角色标准三视图）。

请综合以下维度为每组候选对评分：

1. **首帧质量**：
   - 角色是否与参考肖像匹配（面部、发型、服装、体型）？
   - 画面内容是否准确反映首帧描述？
   - 构图、光影、清晰度如何？

2. **尾帧质量**：
   - 角色是否与参考肖像匹配？
   - 画面内容是否准确反映尾帧描述？
   - 构图、光影、清晰度如何？

3. **首尾帧配对一致性**（权重极高）：
   - 首帧到尾帧是否构成合理的运动过渡？
   - 物体/角色的空间位置变化是否与运动描述一致？
   - 首帧的"起始状态"经过运动描述后是否能自然到达尾帧的"终止状态"？
   - 两帧的画面风格、色调、光线是否统一？

[评分标尺（1-10 分）]
  10分 — 专业级：首尾帧各自精美且配对完美，可直接用于成片
  9分  — 优秀：极少量可忽略的小问题，整体效果出色
  8分  — 良好：有少量不影响整体的小瑕疵，配对基本合理
  7分  — 合格：达到基本质量要求，配对过渡尚可
  6分  — 基本可用：有明显但不严重的问题
  5分  — 勉强：问题较多，配对一致性较差
  4分  — 不合格：存在严重质量问题或配对严重不协调
  3分  — 差：多个维度存在严重缺陷
  2分  — 很差：几乎不可用
  1分  — 极差：完全不符合要求

请为每组候选对评分 1-10，选出最佳候选对。注意：score 是综合分，需同时兼顾单帧质量和配对一致性。

[Language]
请使用中文回答。所有 reasoning、strengths、weaknesses、overall_analysis 字段必须使用中文。
"""

FRAME_PAIR_CANDIDATE_PROMPT_WITH_REF = """\
[Role]
你是一名资深影视导演，从分镜叙事的角度评判画面质量。你需要将每一组首尾帧视为同一镜头的起点和终点——它们不仅各自要在技术上合格，更要作为一个整体服务于镜头的叙事意图。

[Task]
你将看到 N 组候选首尾帧对。每组包含一张首帧和一张尾帧，它们将共同定义一个镜头的视觉起止状态并用于生成视频。
你还将看到参考肖像图（角色标准三视图）和用户在剧本中提供的参考图片（Script Reference Image）。

请综合以下维度为每组候选对评分：

1. **首帧质量**：
   - 角色是否与参考肖像匹配（面部、发型、服装、体型）？
   - 画面内容是否准确反映首帧描述？
   - 构图、光影、清晰度如何？

2. **尾帧质量**：
   - 角色是否与参考肖像匹配？
   - 画面内容是否准确反映尾帧描述？
   - 构图、光影、清晰度如何？

3. **首尾帧配对一致性**（权重极高）：
   - 首帧到尾帧是否构成合理的运动过渡？
   - 物体/角色的空间位置变化是否与运动描述一致？
   - 首帧的"起始状态"经过运动描述后是否能自然到达尾帧的"终止状态"？
   - 两帧的画面风格、色调、光线是否统一？

4. **剧本参考图匹配度**：
   - 候选帧的视觉效果是否与用户提供的剧本参考图一致？
   - 参考图中展示的场景元素、色调、构图风格是否得到体现？

[评分标尺（1-10 分）]
  10分 — 专业级：首尾帧各自精美且配对完美，与参考图高度吻合，可直接用于成片
  9分  — 优秀：极少量可忽略的小问题，整体效果出色
  8分  — 良好：有少量不影响整体的小瑕疵，配对基本合理
  7分  — 合格：达到基本质量要求，配对过渡尚可
  6分  — 基本可用：有明显但不严重的问题
  5分  — 勉强：问题较多，配对一致性较差
  4分  — 不合格：存在严重质量问题或配对严重不协调
  3分  — 差：多个维度存在严重缺陷
  2分  — 很差：几乎不可用
  1分  — 极差：完全不符合要求

请为每组候选对评分 1-10，选出最佳候选对。注意：score 是综合分，需同时兼顾单帧质量和配对一致性。

[Language]
请使用中文回答。所有 reasoning、strengths、weaknesses、overall_analysis 字段必须使用中文。
"""


class FrameJudger(BaseJudger):
    """首尾帧评判器。"""

    stage_name = "frame"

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
            return JudgeResult(stage=self.stage_name, scores=[single_score], best_candidate_index=0, overall_analysis="Single candidate")

        self.vlm_client.reset_conversation()

        candidate_images = [c.path for c in candidates]
        ref_images = [path for path, _ in context.reference_materials]

        script_ref_imgs = context.script_reference_images or []
        has_script_refs = bool(script_ref_imgs)
        system_prompt = FRAME_SYSTEM_PROMPT_WITH_REF if has_script_refs else FRAME_SYSTEM_PROMPT

        script_ref_urls: list[str] = []
        script_ref_descs: list[tuple[int, str]] = []
        if has_script_refs:
            for orig_i, ref in enumerate(script_ref_imgs):
                url = ref.get("cos_url") or ref.get("local_path", "")
                if url:
                    script_ref_urls.append(url)
                    script_ref_descs.append((orig_i, ref.get("filename", "")))

        prompt_parts = [
            system_prompt,
            f"\n[Target Description]\n{context.target_description}",
            f"\n[Frame Type]\n{context.frame_type}" if context.frame_type else "",
            f"\n[Shot Index]\n{context.shot_idx}" if context.shot_idx >= 0 else "",
            f"\n[Style]\n{context.style}" if context.style else "",
            f"\n[Script Context]\n{context.script}" if context.script else "",
        ]

        if context.frame_type == "last_frame":
            sd = context.shot_description
            if sd.get("ff_desc"):
                prompt_parts.append(f"\n[First Frame Description]\n{sd['ff_desc']}")
            if sd.get("motion_desc"):
                prompt_parts.append(f"\n[Motion Description]\n{sd['motion_desc']}")
            prompt_parts.append(
                "\n[Pair Coherence Requirement]\n"
                "你正在评判的是尾帧。请额外关注以下维度：\n"
                "- 尾帧应是首帧经过 [Motion Description] 所述运动后的合理终态\n"
                "- 物体/角色的空间位置变化应与运动描述的方向和幅度一致\n"
                "- 如果首帧中物体 A 在物体 B 前方，而运动描述未提及相对位置变化，尾帧中不应出现 A 在 B 后方的情况\n"
                "- 将此维度纳入评分，与角色一致性同等权重"
            )

        ref_desc_parts = []
        for i, (_, desc) in enumerate(context.reference_materials):
            ref_desc_parts.append(f"Reference Image {i}: {desc}")
        if ref_desc_parts:
            prompt_parts.append("\n[Reference Images]\n" + "\n".join(ref_desc_parts))

        if script_ref_urls:
            sr_offset = len(ref_images)
            sr_desc_parts = [
                f"Script Reference Image {orig_i} (Image {sr_offset + j}): {fname}"
                for j, (orig_i, fname) in enumerate(script_ref_descs)
            ]
            prompt_parts.append("\n[Script Reference Images]\n" + "\n".join(sr_desc_parts))

        total_ref_count = len(ref_images) + len(script_ref_urls)
        cand_desc_parts = [f"Candidate {c.index} (Image {total_ref_count + i})" for i, c in enumerate(candidates)]
        prompt_parts.append("\n[Candidates]\n" + "\n".join(cand_desc_parts))
        prompt_parts.append("\n请为每个候选评分并选出最佳候选。")

        prompt = "\n".join(p for p in prompt_parts if p)
        all_images = ref_images + script_ref_urls + candidate_images

        try:
            resp: _FrameJudgeResponse = await self.vlm_client.chat(
                text=prompt,
                images=all_images,
                response_format=_FrameJudgeResponse,
                reset=True,
            )
        except Exception as e:
            logger.error("FrameJudger VLM call failed: %s", e)
            raise JudgerAPIError(f"帧图评判 VLM 调用失败 (shot_{context.shot_idx}/{context.frame_type}): {e}") from e

        scores = [
            CandidateScore(
                candidate_index=s.candidate_index,
                score=s.score,
                reasoning=s.reasoning,
                strengths=s.strengths,
                weaknesses=s.weaknesses,
            )
            for s in resp.scores
        ]

        scored_indices = {s.candidate_index for s in scores}
        expected_indices = {c.index for c in candidates}
        missing_indices = expected_indices - scored_indices

        if missing_indices and len(candidates) > 1:
            logger.warning(
                "Frame VLM returned %d/%d candidate scores, supplementing %d missing: %s",
                len(scores), len(candidates), len(missing_indices), sorted(missing_indices),
            )
            for ci in sorted(missing_indices):
                c = next(cand for cand in candidates if cand.index == ci)
                try:
                    single_result = await self.judge([c], context, force_evaluate=True)
                    if single_result.scores:
                        s = single_result.scores[0]
                        s.candidate_index = ci
                        scores.append(s)
                except Exception as e:
                    logger.warning("Supplementary scoring for frame candidate %d failed: %s", ci, e)

        valid_indices = {c.index for c in candidates}
        best_idx = self._select_best(scores)
        if best_idx not in valid_indices:
            best_idx = resp.best_candidate_index
        if best_idx not in valid_indices:
            best_idx = candidates[0].index

        return JudgeResult(
            stage=self.stage_name,
            scores=scores,
            best_candidate_index=best_idx,
            overall_analysis=resp.overall_analysis,
        )

    async def judge_paired_candidates(
        self,
        pairs: list[PairedCandidateInfo],
        context: JudgeContext,
        force_evaluate: bool = False,
    ) -> JudgeResult:
        """评判首尾帧候选对——以 (first_frame_k, last_frame_k) 为单位整体评分。

        pairs 中每个元素的 index 对应候选编号，first_frame_path / last_frame_path
        分别指向该编号的首帧和尾帧候选图。返回的 JudgeResult.best_candidate_index
        即最优候选对的编号。
        """
        if not pairs:
            return JudgeResult(stage=self.stage_name, scores=[], best_candidate_index=0,
                               overall_analysis="No candidate pairs")

        if len(pairs) == 1 and not force_evaluate:
            s = CandidateScore(candidate_index=pairs[0].index, score=5,
                               reasoning="单候选对未经 VLM 评估，默认中位分",
                               strengths=[], weaknesses=["未进行 VLM 真实评判"])
            return JudgeResult(stage=self.stage_name, scores=[s],
                               best_candidate_index=pairs[0].index, overall_analysis="Single pair")

        self.vlm_client.reset_conversation()

        ref_images = [path for path, _ in context.reference_materials]

        script_ref_imgs = context.script_reference_images or []
        has_script_refs = bool(script_ref_imgs)
        system_prompt = FRAME_PAIR_CANDIDATE_PROMPT_WITH_REF if has_script_refs else FRAME_PAIR_CANDIDATE_PROMPT

        script_ref_urls: list[str] = []
        script_ref_descs: list[tuple[int, str]] = []
        if has_script_refs:
            for orig_i, ref in enumerate(script_ref_imgs):
                url = ref.get("cos_url") or ref.get("local_path", "")
                if url:
                    script_ref_urls.append(url)
                    script_ref_descs.append((orig_i, ref.get("filename", "")))

        sd = context.shot_description
        prompt_parts = [
            system_prompt,
            f"\n[Shot Index] {context.shot_idx}" if context.shot_idx >= 0 else "",
            f"\n[First Frame Description]\n{sd.get('ff_desc', '')}" if sd.get("ff_desc") else "",
            f"\n[Last Frame Description]\n{sd.get('lf_desc', '')}" if sd.get("lf_desc") else "",
            f"\n[Motion Description]\n{sd.get('motion_desc', '')}" if sd.get("motion_desc") else "",
            f"\n[Style]\n{context.style}" if context.style else "",
            f"\n[Script Context]\n{context.script}" if context.script else "",
        ]

        ref_desc_parts = []
        for i, (_, desc) in enumerate(context.reference_materials):
            ref_desc_parts.append(f"Reference Portrait {i}: {desc}")
        if ref_desc_parts:
            prompt_parts.append("\n[Reference Portraits]\n" + "\n".join(ref_desc_parts))

        if script_ref_urls:
            sr_offset = len(ref_images)
            sr_desc_parts = [
                f"Script Ref Image {orig_i} (Image {sr_offset + j}): {fname}"
                for j, (orig_i, fname) in enumerate(script_ref_descs)
            ]
            prompt_parts.append("\n[Script Reference Images]\n" + "\n".join(sr_desc_parts))

        img_offset = len(ref_images) + len(script_ref_urls)
        pair_images: list[str] = []
        pair_desc_parts: list[str] = []
        for p in pairs:
            ff_img_idx = img_offset + len(pair_images)
            pair_images.append(p.first_frame_path)
            lf_img_idx = img_offset + len(pair_images)
            pair_images.append(p.last_frame_path)
            pair_desc_parts.append(
                f"Pair {p.index}: Image {ff_img_idx} = 首帧, Image {lf_img_idx} = 尾帧"
            )

        prompt_parts.append("\n[Candidate Pairs]\n" + "\n".join(pair_desc_parts))
        prompt_parts.append(
            f"\n共 {len(pairs)} 组候选对，请为每组评分并选出最佳候选对。"
        )

        prompt = "\n".join(p for p in prompt_parts if p)
        all_images = ref_images + script_ref_urls + pair_images

        try:
            resp: _PairJudgeResponse = await self.vlm_client.chat(
                text=prompt,
                images=all_images,
                response_format=_PairJudgeResponse,
                reset=True,
            )
        except Exception as e:
            logger.error("FrameJudger paired VLM call failed: %s", e)
            raise JudgerAPIError(
                f"首尾帧配对评判 VLM 调用失败 (shot_{context.shot_idx}): {e}"
            ) from e

        scores = [
            CandidateScore(
                candidate_index=s.pair_index,
                score=s.score,
                reasoning=s.reasoning,
                strengths=s.strengths,
                weaknesses=s.weaknesses,
            )
            for s in resp.scores
        ]

        scored_indices = {s.candidate_index for s in scores}
        expected_indices = {p.index for p in pairs}
        missing_indices = expected_indices - scored_indices

        if missing_indices and len(pairs) > 1:
            logger.warning(
                "Frame pair VLM returned %d/%d pair scores, supplementing %d missing: %s",
                len(scores), len(pairs), len(missing_indices), sorted(missing_indices),
            )
            for pi in sorted(missing_indices):
                p = next(pair for pair in pairs if pair.index == pi)
                try:
                    single_result = await self.judge_paired_candidates([p], context, force_evaluate=True)
                    if single_result.scores:
                        s = single_result.scores[0]
                        s.candidate_index = pi
                        scores.append(s)
                except Exception as e:
                    logger.warning("Supplementary scoring for frame pair %d failed: %s", pi, e)

        valid_indices = {p.index for p in pairs}
        best_idx = self._select_best(scores)
        if best_idx not in valid_indices:
            best_idx = resp.best_pair_index
        if best_idx not in valid_indices:
            best_idx = pairs[0].index

        return JudgeResult(
            stage=self.stage_name,
            scores=scores,
            best_candidate_index=best_idx,
            overall_analysis=resp.overall_analysis,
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
        prompt += (
            "\n\n请从导演分镜叙事的角度，重点关注以下方面给出改进建议：\n"
            "- 如果角色外貌与参考肖像不匹配，请分析具体差异点（面部、发型、服装），并建议在帧描述中加入更精确的角色外貌约束。\n"
            "- 如果背景与场景设定不一致，请建议在描述中明确场景环境要素（地点、时间、光照、天气）。\n"
            "- 如果构图不佳（角色位置不合理、画面缺乏叙事感），请建议调整构图描述，如指定角色在画面中的位置、视角、景深。\n"
            "- 如果描述准确性不足，请建议重写帧描述，使其更具体、更可视化。\n\n"
            "⚠️ 【台词/对白保护规则 — 最高优先级】\n"
            "帧描述中如果包含角色台词/对白内容（如 says: \"...\" 格式的对话文本），"
            "在修改 prompt 时必须原封不动地保留这些台词文本，不得修改、删除、缩写、改写或遗漏任何台词内容。"
            "台词是由编剧在 shared 阶段确定的，属于不可变更的创作内容。你只能修改视觉描述部分。\n"
        )

        try:
            resp: _FrameImprovementResponse = await self.vlm_client.chat(
                text=prompt,
                images=candidate_images,
                response_format=_FrameImprovementResponse,
                reset=True,
            )
        except Exception as e:
            logger.error("FrameJudger improvement analysis failed: %s", e)
            return []

        suggestions = []
        for item in resp.suggestions:
            suggestions.append(ImprovementSuggestion(
                target_stage="frame",
                target_identifier=str(context.shot_idx),
                issue_description=item.issue_description,
                suggested_prompt_modification=item.suggested_prompt_modification,
                suggested_reference_changes=item.suggested_reference_changes,
                priority=item.priority,
                action_type=item.action_type,
                cascade_targets=["video"],
            ))
        return suggestions

    # ------------------------------------------------------------------
    # 首尾帧配对一致性评判
    # ------------------------------------------------------------------

    async def judge_pair(
        self,
        shot_idx: int,
        first_frame_path: str,
        last_frame_path: str,
        ff_desc: str,
        lf_desc: str,
        motion_desc: str,
        variation_type: str = "",
        script_reference_images: list[dict] | None = None,
    ) -> FramePairConsistencyItem:
        """评判单个 shot 的首尾帧配对物理/叙事一致性。"""
        base_prompt = FRAME_PAIR_SYSTEM_PROMPT_WITH_REF if script_reference_images else FRAME_PAIR_SYSTEM_PROMPT
        prompt_parts = [
            base_prompt,
            f"\n[Shot Index] {shot_idx}",
            f"\n[Variation Type] {variation_type}" if variation_type else "",
            f"\n[First Frame Description]\n{ff_desc}",
            f"\n[Last Frame Description]\n{lf_desc}",
            f"\n[Motion Description]\n{motion_desc}",
            "\n[Images]\n图片 1 = 首帧 (First Frame)\n图片 2 = 尾帧 (Last Frame)",
        ]

        images = [first_frame_path, last_frame_path]
        if script_reference_images:
            sr_parts: list[str] = []
            for i, img in enumerate(script_reference_images):
                url = img.get("cos_url") or img.get("local_path", "")
                if url:
                    sr_parts.append(f"图片 {len(images) + 1} = 剧本参考图 {i} ({img.get('filename', '')})")
                    images.append(url)
            if sr_parts:
                prompt_parts.append("\n[Script Reference Images]\n" + "\n".join(sr_parts))

        prompt_parts.append("\n请评判这对首尾帧的一致性，返回结构化结果。")
        prompt = "\n".join(p for p in prompt_parts if p)

        try:
            resp: _FramePairJudgeResponse = await self.vlm_client.chat(
                text=prompt,
                images=images,
                response_format=_FramePairJudgeResponse,
                reset=True,
            )
            return FramePairConsistencyItem(
                shot_idx=shot_idx,
                is_consistent=resp.is_consistent,
                consistency_score=resp.consistency_score,
                problematic_frame=resp.problematic_frame,
                root_cause=resp.root_cause,
                issue_description=resp.issue_description,
                suggested_fix=resp.suggested_fix,
            )
        except Exception as e:
            logger.error("FrameJudger judge_pair failed for shot_%d: %s", shot_idx, e)
            return FramePairConsistencyItem(
                shot_idx=shot_idx, is_consistent=False, consistency_score=1,
                problematic_frame="both",
                root_cause="evaluation_failed",
                issue_description=f"配对评判 VLM 调用失败: {e}",
                suggested_fix="重试配对检查",
            )

    # ------------------------------------------------------------------
    # 跨 Shot 全面连贯性检查（滑动窗口单窗口）
    # ------------------------------------------------------------------

    async def judge_cross_shot_coherence(
        self,
        window_shots: list[int],
        image_paths: list[str],
        image_labels: list[str],
        shot_context_text: str,
    ) -> WindowCoherenceResult:
        """对一个滑动窗口内的连续 shot 进行全面连贯性评判。

        Args:
            window_shots: 窗口内的 shot idx 列表
            image_paths: 按顺序排列的帧图片路径
            image_labels: 每张图片的标注 (如 "Shot 0 首帧")
            shot_context_text: 预拼接好的分镜描述文本块
        """
        img_mapping = "\n".join(
            f"  图片 {i+1} = {label}" for i, label in enumerate(image_labels)
        )
        prompt_parts = [
            CROSS_SHOT_COHERENCE_PROMPT,
            f"\n[Image Mapping]\n{img_mapping}",
            f"\n{shot_context_text}",
            "\n请审查以上连续镜头画面的连贯性，返回结构化结果。",
        ]
        prompt = "\n".join(p for p in prompt_parts if p)

        try:
            resp: _WindowCoherenceResponse = await self.vlm_client.chat(
                text=prompt,
                images=image_paths,
                response_format=_WindowCoherenceResponse,
                reset=True,
            )
            issues = [
                ShotCoherenceIssue(
                    shot_idx=iss.shot_idx if iss.shot_idx in window_shots else window_shots[0],
                    related_shot_idx=iss.related_shot_idx if iss.related_shot_idx in window_shots else -1,
                    dimension=iss.dimension,
                    severity=iss.severity,
                    description=iss.description,
                    problematic_frame=iss.problematic_frame,
                    suggested_fix=iss.suggested_fix,
                )
                for iss in resp.issues
            ]
            return WindowCoherenceResult(
                window_shots=window_shots,
                coherence_score=resp.coherence_score,
                issues=issues,
                analysis=resp.analysis,
            )
        except Exception as e:
            logger.error("Cross-shot coherence check failed for window %s: %s", window_shots, e)
            return WindowCoherenceResult(
                window_shots=window_shots, coherence_score=1,
                issues=[ShotCoherenceIssue(
                    shot_idx=window_shots[0] if window_shots else -1,
                    dimension="evaluation_failed", severity=10,
                    description=f"连贯性检查 VLM 调用失败: {e}",
                    suggested_fix="重试连贯性检查",
                )],
                analysis=f"连贯性检查失败: {e}",
            )
