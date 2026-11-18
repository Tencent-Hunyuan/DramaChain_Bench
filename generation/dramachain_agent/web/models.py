"""Pydantic request models for the DramaChain Agent web API."""

from pydantic import BaseModel, Field

# Re-export multi-episode schemas so route modules don't need to dig into
# interfaces/. Keeps the web layer's public surface in one place.
from dramachain_agent.interfaces.inherited_assets import (  # noqa: F401 (re-exported)
    InheritedAssetsManifest,
    AssetReuseRecommendRequest,
    AssetReuseRecommendation,
    SourceTaskInventory,
)


class TaskSubmitRequest(BaseModel):
    task_name: str
    pipeline_type: str = "shared"
    llm: list[str]
    image: list[str]
    video: list[str]
    script_dataset: str = "examples/script_dataset.json"
    script_ids: list[str] | None = None
    script_sample: int | None = None
    script_seed: int | None = None
    style: str = "动漫风格"  # 漫剧预设（configs/styles/manju.yaml）；真人剧填 "写实，真人风格"
    language: str = ""  # 台词语言：空=跟随剧本原文；如 "English" 则最终视频人物台词翻译为英语
    requirement: str = ""
    parallel: int = 2
    export: bool = False
    generate_report: bool = True
    stop_after_stage: str | None = None
    keep_shared: bool = True
    human_in_loop: bool = False
    character_candidate_count: int = Field(default=1, ge=1, le=10)
    frame_candidate_count: int = Field(default=1, ge=1, le=10)
    video_candidate_count: int = Field(default=1, ge=1, le=10)
    selection_mode: str = Field(default="manual", description="manual / random / hitl / auto_fixed / auto_adaptive")
    judger: str = Field(default="gemini_3_flash.yaml", description="Judger VLM 组件文件名")
    judger_score_threshold: int = Field(default=7, ge=1, le=10, description="自适应模式最低可接受分数 (10分制)")
    max_judger_iterations: int = Field(default=3, ge=1, le=10, description="自适应模式全局最大迭代数（顶层约束）")
    max_portrait_iterations: int | None = Field(default=None, ge=1, le=10, description="肖像环节最大迭代数（为空则使用全局值）")
    max_frame_iterations: int | None = Field(default=None, ge=1, le=10, description="帧图环节最大迭代数（为空则使用全局值）")
    max_video_iterations: int | None = Field(default=None, ge=1, le=10, description="视频环节最大迭代数（为空则使用全局值）")
    judger_retry_candidates: int = Field(default=3, ge=1, le=10, description="自适应模式 retry 策略候选数")
    adaptive_duration: bool = Field(default=False, description="启用自适应时长：根据 shot 内容复杂度自动调整每个 shot 的视频时长")
    duration_aware_storyboard: bool = Field(default=False, description="启用视频时长感知的分镜设计：根据视频模型的时长能力优化分镜数量和内容密度")
    max_shot_duration_override: int | None = Field(default=None, ge=1, le=60, description="DAS 跨桶时用户显式指定的「分镜最长单镜时长」（秒）。共享模式多视频且各模型最长时长不一致时，覆盖按 video[0] 推断的值。")
    ref_cap_override: int | None = Field(default=None, ge=1, le=9, description="短剧批量任务·高级范式「统一参考图 cap」（张）。设置后共享帧/bundle 与各视频分支按 min(模型 max_reference_images, 此值) 收敛，使同桶模型复用同一份参考图集合（受控变量）；不被强行抬高、不会超 cap 被拒。")
    key_element_style_aware: bool = Field(default=False, description="关键元素（场景/道具）参考图按题材切换措辞：漫剧走插画措辞并注入反写实约束，真人剧保持实拍措辞。默认 False = 一律用固定的默认 prompt，保证不同图像模型之间可比。仅本任务生效（spawn 时注入 DRAMACHAIN_AGENT_KEY_ELEMENT_STYLE_AWARE），不影响并行的其它对比。")
    reuse_from_task: str | None = Field(default=None, description="复用数据的源任务 ID")
    reuse_from_subtask: str | None = Field(default=None, description="复用数据的源子任务目录名")
    reuse_stage: str | None = Field(default=None, description="复用到哪个阶段: llm_text / characters / frames / videos")
    # ── Multi-panel grid（高级视频模型：seedance_2_5 / wan_3_0 / minimax_h3
    #    建议开启；参考图上限 < 9 → grid2v 强制 2×2）
    composite_grid_enabled: bool = Field(
        default=False,
        description="启用宫格生视频；含 ≥2 个 internal_cuts 的 shot 走宫格模式",
    )
    multi_panel_strategy: str = Field(
        default="grid2v",
        description="grid2v=路线 A（一张合成图，一次生成 → refimg2v）/ keyframe2v=路线 B（N 张关键帧，多次生成 → refimg2v + prompt 注入）",
    )
    # ── Multi-reference video（与宫格生视频互斥；高级模型 seedance_2_5 / wan_3_0 /
    #    minimax_h3 支持）
    multiref_enabled: bool = Field(
        default=False,
        description="启用多参考生视频：跳过 frames 阶段，每个 shot 直接用关键元素 (角色/场景/道具) 参考图走 refimg2v。与 composite_grid_enabled 互斥。",
    )
    # ── Smart-reference video（multiref 的智能继承帧变体；复用 multiref 基建）
    smartref_enabled: bool = Field(
        default=False,
        description="启用智能继承生视频：在 multiref2v 基础上，按镜头继承关系拓扑生成，并用 VLM 从父 clip 末帧选继承参考图。与 multiref / composite_grid 互斥（smartref 优先）。",
    )
    # ── 首尾帧模式（标准模式的"去视频转场"变体）──
    ff_lf_mode_enabled: bool = Field(
        default=False,
        description=(
            "启用首尾帧模式：保留摄像机树（infer_tree=True，与标准模式产物 schema 一致），"
            "但帧阶段换机位时不再调视频生成模型做转场抽帧，改为直接以父镜帧（前一片段的"
            "首/尾帧）作为图像参考重绘新机位首帧。去掉视频模型对首尾帧生成的影响 —— 短剧"
            "批量任务时帧图与视频模型解耦，视频模型成为干净的受控变量。属标准家族，与 "
            "multiref / smartref / composite_grid 互斥（高级模式优先）。"
        ),
    )
    # ── Multi-episode series：跨 task 资产继承 ─────────────────────
    inherited_assets: dict | None = Field(
        default=None,
        description=(
            "跨集资产继承 manifest。结构对应 dramachain_agent.interfaces.inherited_assets.InheritedAssetsManifest；"
            "为 null 表示独立集（与历史行为完全等价）。提交时由 web 层校验并落盘到 "
            "<new_task>/inherited_assets.json，pipeline 启动时会自动物化。"
        ),
    )


class SeriesCreateRequest(BaseModel):
    """整组多集连续生成：选一个归档，按 episode 顺序依次生成各集。

    执行方式由 ``pipeline_type`` 决定（见该字段说明）：
    - ``regular``：每个「模型组合」(LLM × Image × Video) 跑一条独立系列；
    - ``shared``（默认）：按 (LLM,Image) 分组，组内多个视频模型共享前置阶段（分镜/
      参考图/帧图）只跑一遍再 fan-out 到各视频模型。
    同一系列内各集使用相同组合。第 1 集独立生成，第 x 集（x>1）继承第 1..x-1 集已完成
    产物，人物/元素复用直接采纳 LLM 推荐（全自动，无人工审核）。
    """
    archive: str = Field(..., min_length=1, description="要整组生成的归档名称（其下剧本按 episode 升序作为各集）")
    series_name: str = Field(default="", description="系列名称（即表单「任务名称」）；作为分组名与各集任务名前缀。为空则用归档名")
    pipeline_type: str = Field(
        default="shared",
        description=(
            "批量执行方式："
            "shared=共享阶段（按 (LLM,Image) 分组，每组每集前置只跑一遍再 fan-out 到该组全部视频模型）；"
            "regular=笛卡尔积（每个 (LLM,Image,Video) 组合各跑一条独立系列，前置按视频模型数重复）。"
            "shared 模式下若组内视频模型对所选高级模式支持不一致、或开启 duration-aware 且时长能力不同，"
            "会自动把不兼容的视频模型拆出独立执行（降级为笛卡尔积）。"
        ),
    )
    llm: list[str] = Field(..., min_length=1, description="LLM 组件（可多选，每个组合一条系列）")
    image: list[str] = Field(..., min_length=1, description="Image 组件")
    video: list[str] = Field(..., min_length=1, description="Video 组件")
    style: str = Field(default="动漫风格")
    language: str = Field(default="")
    requirement: str = Field(default="")
    export: bool = Field(default=False)
    generate_report: bool = Field(default=True)
    keep_shared: bool = Field(default=True)
    concurrency: int | None = Field(
        default=None, ge=1, le=32,
        description=(
            "整体并发数（统一旋钮）：同时控制两层并发——"
            "① 并行执行单元数：不同 (LLM, Image, Video) 组合同时跑的数量；"
            "② 单集内视频模型并发数：共享单元一集任务含多个视频模型分支时同时出片的数量。"
            "默认 None=不设上限（执行单元尽可能并行、视频模型串行，保持原行为）；"
            "短剧默认传 1（全部串行，峰值并发最低、最不易触发厂商 API 限流）。调大可整体加速，"
            "代价是对厂商 API 的瞬时并发与配额压力上升。"
        ),
    )
    adaptive_duration: bool = Field(default=False)
    duration_aware_storyboard: bool = Field(default=False)
    max_shot_duration_override: int | None = Field(default=None, ge=1, le=60, description="DAS 跨桶时用户自选的「分镜最长单镜时长」（秒）。设置后：共享单元不再按时长能力拆分（跨桶视频并入同一单元），分镜统一按此时长设计。")
    ref_cap_override: int | None = Field(default=None, ge=1, le=9, description="短剧批量任务·高级范式「统一参考图 cap」（张）。设置后：multiref/grid 高级范式下，能力 ≥ 此值的视频模型按 min(模型 cap, 此值) 收敛到同一参考图桶（共享前置只跑一遍），能力 < 此值的保留自身上限独立分桶。")
    key_element_style_aware: bool = Field(default=False, description="关键元素（场景/道具）参考图按题材切换措辞：漫剧走插画措辞并注入反写实约束。默认 False = 一律用固定的默认 prompt，保证不同图像模型之间逐字可比。逐集传递到子任务，仅本系列生效。")
    duration_tiering: bool = Field(default=False, description="短剧批量任务专用：按 configs/short_drama_duration_tiers.yaml 的规则把视频模型分桶，每个桶各自的「分镜最长单镜时长」由该桶 duration 决定（与 max_shot_duration_override 的全局单值不同）。仅短剧批量任务自动开启；未命中任何 tier 的模型回退按 max(supported_durations) 分桶。")
    selection_mode: str = Field(default="manual", description="manual / random / auto_fixed / auto_adaptive（hitl 会被强制降级为 manual，系列需全自动）")
    judger: str = Field(default="gemini_3_flash.yaml")
    judger_score_threshold: int = Field(default=7, ge=1, le=10)
    max_judger_iterations: int = Field(default=3, ge=1, le=10)
    max_portrait_iterations: int | None = Field(default=None, ge=1, le=10, description="肖像环节最大迭代数（auto_adaptive，空=用全局值）")
    max_frame_iterations: int | None = Field(default=None, ge=1, le=10, description="帧图环节最大迭代数（auto_adaptive，空=用全局值）")
    max_video_iterations: int | None = Field(default=None, ge=1, le=10, description="视频环节最大迭代数（auto_adaptive，空=用全局值）")
    judger_retry_candidates: int = Field(default=3, ge=1, le=10)
    character_candidate_count: int = Field(default=1, ge=1, le=10)
    frame_candidate_count: int = Field(default=1, ge=1, le=10)
    video_candidate_count: int = Field(default=1, ge=1, le=10)
    composite_grid_enabled: bool = Field(default=False)
    multi_panel_strategy: str = Field(default="grid2v")
    multiref_enabled: bool = Field(default=False)
    smartref_enabled: bool = Field(default=False)
    ff_lf_mode_enabled: bool = Field(default=False, description="启用首尾帧模式（标准家族：保留摄像机树，帧阶段以父镜帧作图像参考替代视频转场）")
    # ── 对比/评测：逐集复用某个历史系列（同归档）某组合的前序阶段产物 ──
    # 三字段齐全才生效；生效时本次系列各集逐集复用源系列对应集的该组合产物（作为固定
    # 前置，保证测某模型维度时前置一致），并自动按"独立集"运行（不做跨集人物继承）。
    reuse_from_series: str | None = Field(default=None, description="复用源系列 id（同归档的历史对比系列）")
    reuse_from_combo: str | None = Field(default=None, description="复用源组合标签（源系列 runs 的键，如 llm×image×video）")
    reuse_stage: str | None = Field(default=None, description="复用到哪个阶段: llm_text / characters / frames")
    full_probe_id: str | None = Field(default=None, description="所属全流程对比 id（若本系列是全流程对比的某一段）；用于任务列表「续跑全流程」按钮联动")
    benchmark_dim: str | None = Field(default=None, description="对比维度 llm / image / video / augment（augment=增补模型对比，把新模型并入已有 full_probe 对应阶段）；用于任务命名只显示变量组件 + 占位/前序标注")
    stop_after_stage: str | None = Field(
        default=None,
        description=(
            "截止阶段（characters/frames/videos），空或 null 表示完整流程；对系列内每一集生效。"
            "禁止取 llm_text：后续集需继承前面已完成的人物肖像，停在肖像之前会中断继承。"
        ),
    )
    recommend_llm: str | None = Field(default=None, description="资产复用推荐所用 LLM 组件文件名；为空则用各集的 LLM 组合或安全默认")


class FullProbeAugmentRequest(BaseModel):
    """增补模型对比：把新模型按类型并入已有 full_probe 的对应阶段。

    各列表为组件文件名（如 ``gpt_image_2.yaml``，可带或不带 .yaml）。后端按类型路由：
    llm→阶段①、image→阶段②、video→匹配时长桶的阶段③，并复用 probe 固定上游 → 与第一批并列。
    """
    llm: list[str] = Field(default_factory=list)
    image: list[str] = Field(default_factory=list)
    video: list[str] = Field(default_factory=list)


class CustomSubtaskRequest(BaseModel):
    """自定义子任务配置"""
    subtask_name: str = Field(..., description="子任务名称（用作目录名）")
    script_id: str = Field(..., description="剧本 ID")
    llm: str = Field(..., description="LLM 组件文件名")
    image: str = Field(..., description="Image 组件文件名")
    video: str = Field(..., description="Video 组件文件名")
    style: str = Field(default="动漫风格", description="风格描述（默认漫剧；真人剧填 '写实，真人风格'）")
    language: str = Field(default="", description="台词语言：空=跟随剧本原文；如 'English' 则人物台词翻译为英语")
    requirement: str = Field(default="", description="需求描述")
    selection_mode: str = Field(default="manual", description="manual / random / hitl / auto_fixed / auto_adaptive")
    character_candidate_count: int = Field(default=1, ge=1, le=10)
    frame_candidate_count: int = Field(default=1, ge=1, le=10)
    video_candidate_count: int = Field(default=1, ge=1, le=10)
    judger: str = Field(default="gemini_3_flash.yaml", description="Judger VLM 组件文件名")
    judger_score_threshold: int = Field(default=7, ge=1, le=10)
    max_judger_iterations: int = Field(default=3, ge=1, le=10)
    max_portrait_iterations: int | None = Field(default=None, ge=1, le=10)
    max_frame_iterations: int | None = Field(default=None, ge=1, le=10)
    max_video_iterations: int | None = Field(default=None, ge=1, le=10)
    judger_retry_candidates: int = Field(default=3, ge=1, le=10)
    adaptive_duration: bool = False
    duration_aware_storyboard: bool = False
    export: bool = False
    generate_report: bool = True
    stop_after_stage: str | None = None
    share_from: str | None = Field(default=None, description="从指定的已完成子任务复制上游产物")
    share_stage: str | None = Field(default=None, description="复用到哪个阶段: llm_text / characters / frames / videos")
    # 高级视频模式（与主任务对齐；自定义子任务可显式声明）
    composite_grid_enabled: bool = Field(default=False, description="启用宫格生视频")
    multi_panel_strategy: str = Field(default="grid2v", description="grid2v / keyframe2v")
    multiref_enabled: bool = Field(default=False, description="启用多参考生视频")
    smartref_enabled: bool = Field(default=False, description="启用智能继承生视频（multiref 变体）")
    ff_lf_mode_enabled: bool = Field(default=False, description="启用首尾帧模式（标准家族：保留摄像机树，帧阶段以父镜帧作图像参考替代视频转场）")


class SharedSubtaskRequest(BaseModel):
    """shared 模式子任务配置（任务完成后追加新子任务变体）"""
    subtask_name: str = Field(..., description="子任务名称（用作目录名）")
    script_id: str | None = Field(default=None, description="剧本 ID（多剧本任务时必填）")
    video: str = Field(..., description="Video 组件文件名（必填，任何 split_point 下均可修改）")
    image: str | None = Field(default=None, description="Image 组件文件名（仅 split_point=llm 时可修改）")
    video_candidate_count: int = Field(default=1, ge=1, le=10)
    frame_candidate_count: int = Field(default=1, ge=1, le=10, description="仅 split_point=llm 时有效")
    adaptive_duration: bool = Field(default=False, description="自适应时长")
    duration_aware_storyboard: bool = Field(default=False, description="视频时长感知分镜")
    selection_mode: str = Field(
        default="manual",
        description="manual / random / auto_fixed（禁止 hitl，因为 HITL 需要从 characters 阶段开始）",
    )
    judger: str = Field(default="gemini_3_flash.yaml", description="Judger VLM 组件文件名")
    judger_score_threshold: int = Field(default=7, ge=1, le=10)
    max_judger_iterations: int = Field(default=3, ge=1, le=10)
    max_portrait_iterations: int | None = Field(default=None, ge=1, le=10)
    max_frame_iterations: int | None = Field(default=None, ge=1, le=10)
    max_video_iterations: int | None = Field(default=None, ge=1, le=10)
    judger_retry_candidates: int = Field(default=3, ge=1, le=10)
    stop_after_stage: str | None = Field(default=None, description="执行到哪个阶段停止")
    export: bool = Field(default=False, description="是否导出报告")
    generate_report: bool = Field(default=True, description="完成后自动生成分析报告")
    reuse_from: str | None = Field(default=None, description="复用产物的源子任务目录名")
    reuse_stage: str | None = Field(default=None, description="复用截止环节: llm_text / characters / frames")


class ResumeRequest(BaseModel):
    """断点续跑请求，可选替换 judger 配置"""
    judger: str | None = Field(default=None, description="新的 Judger VLM 组件文件名，留空则沿用原配置")


class RegenerateRequest(BaseModel):
    """重新生成请求：从指定阶段起删除产物并重跑（保留该阶段之前的产物）。"""
    from_stage: str = Field(description="重新生成的起始阶段：llm_text | characters | frames | videos")


class CandidateSelectRequest(BaseModel):
    """候选选择：帧图/视频多候选人工选优"""
    select_type: str  # "frame" | "video"
    frame_type: str | None = None  # "first_frame" | "last_frame" (for frame selection)
    candidate_index: int


class RegenerateRequest(BaseModel):
    """单项重抽"""
    regen_type: str  # "frame" | "video"
    frame_type: str | None = None  # "first_frame" | "last_frame"
    count: int = Field(default=3, ge=1, le=10)
    overwrite: bool = True


class ScriptAddRequest(BaseModel):
    id: str
    script: str
    script_name: str = ""
    category1: str = ""
    category2: str = ""
    category3: str = ""
    tags: list[str] = []
    reference_images: list[dict] = []
    # ── 归档（archive）：自由命名的归档名；同一归档内用 episode 标记集数 ──
    archive: str = Field(default="", description="归档名称（自由命名）；为空表示未归档")
    episode: int | None = Field(default=None, ge=1, description="同一归档内的集数（1,2,3…）；为空表示未设置")


class ScriptUpdateRequest(BaseModel):
    script: str | None = None
    script_name: str | None = None
    category: str | None = None
    tags: list[str] | None = None
    reference_images: list[dict] | None = None
    archive: str | None = Field(default=None, description="归档名称；空串=清空归档")
    episode: int | None = Field(default=None, ge=1, description="集数（1,2,3…）")
    # episode 用 None 既表示"不修改"也表示"清空"，二者无法区分。前端如需显式清空集数，
    # 传 clear_episode=true。
    clear_episode: bool = Field(default=False, description="为 true 时把 episode 清空为 null")


class ArchiveAssignRequest(BaseModel):
    """把若干现有剧本移入某个归档（可选自动编号集数）。"""
    script_ids: list[str] = Field(..., min_length=1, description="要移入归档的剧本 ID 列表")
    archive: str = Field(..., description="目标归档名称；传空串 = 从归档中移出（设为未归档）")
    start_episode: int | None = Field(
        default=None, ge=1,
        description="若提供，则按 script_ids 顺序从该集数起自动编号（start, start+1, …）；为空则不改动集数",
    )


class ArchiveRenameRequest(BaseModel):
    """重命名归档（批量更新该归档下所有剧本）。"""
    old: str = Field(..., min_length=1, description="原归档名")
    new: str = Field(..., min_length=1, description="新归档名")


class ArchiveDissolveRequest(BaseModel):
    """解散归档：把该归档下所有剧本的 archive 置空（剧本本身保留）。"""
    archive: str = Field(..., min_length=1, description="要解散的归档名")


class CharacterRegenRequest(BaseModel):
    """角色肖像重抽"""
    count: int = Field(default=3, ge=1, le=10)
    overwrite: bool = True


class CharacterSelectRequest(BaseModel):
    """角色肖像候选选择（按组）"""
    candidate_index: int


class UpdateJudgerRequest(BaseModel):
    judger: str = Field(..., description="新的 Judger VLM 组件文件名")


class UpdateTaskConfigRequest(BaseModel):
    parallel: int | None = Field(default=None, ge=1, le=32, description="并行度")
    export: bool | None = Field(default=None, description="完成后上传对象存储")
    generate_report: bool | None = Field(default=None, description="完成后自动生成分析报告")
    keep_shared: bool | None = Field(default=None, description="保留共享中间目录")
    adaptive_duration: bool | None = Field(default=None, description="自适应时长")
    duration_aware_storyboard: bool | None = Field(default=None, description="视频时长感知分镜")
    judger_score_threshold: int | None = Field(default=None, ge=1, le=10, description="Judger 分数阈值")
    max_judger_iterations: int | None = Field(default=None, ge=1, le=10, description="Judger 全局最大迭代数")
    max_portrait_iterations: int | None = Field(default=None, ge=1, le=10, description="肖像环节最大迭代数")
    max_frame_iterations: int | None = Field(default=None, ge=1, le=10, description="帧图环节最大迭代数")
    max_video_iterations: int | None = Field(default=None, ge=1, le=10, description="视频环节最大迭代数")
    stop_after_stage: str | None = Field(default=None, description="截止阶段（llm_text/characters/frames/videos），空或null表示完整流程")


# ── 自由编辑模式 ──────────────────────────────────────────────

class FrameEditRequest(BaseModel):
    """自由编辑模式：使用自定义 prompt 和参考图生成新帧"""
    frame_type: str = Field(..., description="first_frame | last_frame")
    text_prompt: str = Field(..., description="用户编辑后的文字 prompt")
    reference_image_paths: list[str] = Field(default=[], description="参考图路径列表（相对 WORK_DIR）")
    edit_note: str = Field(default="", description="编辑说明")
    count: int = Field(default=1, ge=1, le=5, description="生成候选数量")


class VideoEditRequest(BaseModel):
    """自由编辑模式：使用自定义 prompt 重新生成视频"""
    text_prompt: str = Field(..., description="用户编辑后的视频 prompt")
    edit_note: str = Field(default="", description="编辑说明")
    count: int = Field(default=1, ge=1, le=3, description="生成候选数量")


class CompositeGridEditRequest(BaseModel):
    """自由编辑模式（grid2v）：用自定义的「最终合成图 prompt」重新生成整张宫格合成图。

    参考图沿用该 shot 已有的集合（场景图 + 角色肖像），不在本请求内改动 —— 与
    composite_grid_prompt.json.reference_image_paths 保持一致。直接用编辑后的
    text_prompt 调 image_generator（跳过 LLM 重锚定），成图后重新切分 panels。
    """
    text_prompt: str = Field(..., description="用户编辑后的合成图最终 prompt（实际下发图像模型）")
    edit_note: str = Field(default="", description="编辑说明")
    count: int = Field(default=1, ge=1, le=5, description="生成候选数量")


class PanelFrameEditRequest(BaseModel):
    """自由编辑模式（keyframe2v）：用自定义 prompt 单独重生成某一张关键帧 panel。

    参考图沿用该 panel 已有的集合（panel_{idx}_prompt.json.reference_image_paths），
    不在本请求内改动。逐 panel 独立版本线（edit_target = panel_{idx}）。
    """
    panel_idx: int = Field(..., ge=0, description="要重生成的 panel/cut 序号（cut_idx）")
    text_prompt: str = Field(..., description="用户编辑后的该 panel 生图 prompt")
    edit_note: str = Field(default="", description="编辑说明")
    count: int = Field(default=1, ge=1, le=5, description="生成候选数量")


class ReferenceImageEditRequest(BaseModel):
    """参考图 AI 编辑：基于原图 + 指令生成新参考图"""
    frame_type: str = Field(..., description="first_frame | last_frame")
    source_image_path: str = Field(..., description="原图路径（相对 WORK_DIR）")
    edit_instruction: str = Field(..., description="编辑指令")


class EditHistoryRestoreRequest(BaseModel):
    """恢复到编辑历史某个版本"""
    edit_target: str = Field(..., description="first_frame | last_frame | video | composite_grid | panel_<idx>")
    version: int = Field(..., description="要恢复的版本号")
    candidate_index: int = Field(default=0, description="该版本中使用第几个候选")


class CharacterPortraitEditRequest(BaseModel):
    """自由编辑模式：使用自定义 prompt 和参考图重新生成角色三视图"""
    char_dir_name: str = Field(..., description="角色目录名，如 0_林夏")
    text_prompt: str = Field(..., description="用户编辑后的正面肖像 prompt")
    reference_image_paths: list[str] = Field(default=[], description="参考图路径列表（相对 WORK_DIR）")
    style: str = Field(default="", description="风格描述")
    edit_note: str = Field(default="", description="编辑说明")


class CharacterPortraitRestoreRequest(BaseModel):
    """恢复角色肖像到编辑历史某个版本"""
    char_dir_name: str = Field(..., description="角色目录名")
    version: int = Field(..., description="要恢复的版本号")


# ── 手动触发评分 ──────────────────────────────────────────────

class ManualJudgeRequest(BaseModel):
    """手动触发 AutoJudger 评分"""
    judger: str = Field(..., description="Judger 组件文件名，如 gemini_3_flash.yaml")
    stages: list[str] = Field(..., description="要评判的阶段列表: portraits / frames / videos")


# ── 批量分享 ──────────────────────────────────────────────────

class CreateShareCollectionRequest(BaseModel):
    """创建批量分享集合"""
    task_ids: list[str] = Field(..., min_length=1, description="要分享的任务 ID 列表")
    title: str | None = Field(default=None, description="集合标题（可选）")


# ── 任务分组 ─────────────────────────────────────────────────

class BatchAssignGroupRequest(BaseModel):
    """批量指派/取消分组。group_name 传 null 或空串即从组中移除。"""
    task_ids: list[str] = Field(..., min_length=1, description="任务 ID 列表")
    group_name: str | None = Field(default=None, max_length=100, description="分组名；null 或空串 = 取消分组")


class RenameGroupRequest(BaseModel):
    """重命名分组（批量修改该组所有成员的 group_name）"""
    old_name: str = Field(..., min_length=1, max_length=100)
    new_name: str = Field(..., min_length=1, max_length=100)


class DissolveGroupRequest(BaseModel):
    """解散分组（批量把该组所有成员的 group_name 置为 null）"""
    name: str = Field(..., min_length=1, max_length=100)


class UpdateGroupMetaRequest(BaseModel):
    """更新分组的附加元信息（描述/颜色/emoji）。None = 不修改该字段；空串
    会被后端当作清空。该端点不需要组事先存在，首次编辑即创建 meta entry。"""
    name: str = Field(..., min_length=1, max_length=100)
    description: str | None = Field(default=None, max_length=200)
    color: str | None = Field(default=None, max_length=20,
        description="预设色板的 token（purple/blue/cyan/green/yellow/orange/red/gray 等）")
    emoji: str | None = Field(default=None, max_length=8)


class BatchTidsRequest(BaseModel):
    """简单的批量操作请求：只需要一个 task_ids 列表。"""
    task_ids: list[str] = Field(..., min_length=1, description="任务 ID 列表")


# ── Multi-episode series：recap / inherit endpoints ─────────────────

class RecapSaveRequest(BaseModel):
    """用户在 Tab A 编辑的前情提要文本。"""
    text: str = Field(..., max_length=2000, description="前情提要正文（上限 2000 字硬截）")


class AssetPoolPreviewRequest(BaseModel):
    """继承向导：选好源任务后，拉取它们的资产清单。"""
    task_ids: list[str] = Field(..., min_length=1, description="选中的源 task_id 列表")


class AssetPoolRecommendRequest(BaseModel):
    """继承向导：粘贴本集剧本后，请 LLM 推荐要复用的资产。"""
    source_task_ids: list[str] = Field(..., min_length=1)
    current_episode_script: str = Field(..., min_length=1, description="本集剧本，作为推荐核心依据")
    previous_episode_task_id: str | None = Field(default=None, description="若已选定上一集，把对应 recap 喂给 LLM 提升推荐质量")
    llm: str | None = Field(default=None, description="推荐用 LLM 组件文件名（取自任务表单当前选择），为空则用安全默认（gpt_5_5）。")


# ── Grid Video Generation ──────────────────────────────────────
# (独立"宫格生视频"页面已移除；多宫格能力已整合进 TaskSubmitRequest 的
#  composite_grid_enabled / multi_panel_strategy 字段，由 pipeline 内置 prompt
#  pipelines/composite_grid_generator.py 生成宫格图，并按 strategy 路由到
#  refimg2v 或 grid2v。)
