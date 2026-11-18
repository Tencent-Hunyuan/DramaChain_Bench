"""统一数据契约：输入 Sample + 输出 Review/Verdict。

输出的 verdict.dims 按 L1 → L2 逐维组织，可逐维对照人工标注做 meta-eval。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

# ---------------------------------------------------------------- 输入


@dataclass
class Sample:
    prompt_id: str
    stage: str = "video"                  # storyboard|image|video|episode
    paradigm: Optional[str] = None        # fflf2v|grid2v|keyframe2v|multiref2v
    shot_scope: str = "single"            # single|cross
    prompt: str = ""
    reference_urls: List[str] = field(default_factory=list)
    video_res_url: str = ""
    video_model: str = ""
    meta_info: Dict[str, Any] = field(default_factory=dict)

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "Sample":
        known = {f for f in Sample.__dataclass_fields__}  # type: ignore[attr-defined]
        kw = {k: v for k, v in d.items() if k in known}
        return Sample(**kw)

    @property
    def drama_id(self) -> str:
        return str(self.meta_info.get("drama_id") or "unknown_drama")


# ---------------------------------------------------------------- 输出


@dataclass
class Marker:
    """证据定位。type 按 stage/scope 取：
    text | imgbbox | frame | seg | shot | shot_range。"""
    type: str = "text"
    t: Optional[float] = None
    tstart: Optional[float] = None
    tend: Optional[float] = None
    frame_index: Optional[int] = None
    frame_url: Optional[str] = None
    shot_id: Optional[str] = None
    shot_range: Optional[List[str]] = None
    bbox: List[Dict[str, Any]] = field(default_factory=list)
    note: str = ""
    tags: List[str] = field(default_factory=list)


@dataclass
class DimResult:
    """单个 L2 维度的评测结果。"""
    k: str
    name: str
    axis: str
    tier: str
    # agentic 判分是 1~5 的整数；多模型逐维平均可能带小数；None = loss_mask / 失败
    score: Optional[float] = None
    loss_mask: bool = False               # 范式/对话门控不适用
    confidence: float = 0.0
    needs_human: bool = False             # T3 维度判官置信度低，建议人工复核
    tags: List[str] = field(default_factory=list)
    reason: str = ""
    metrics: Dict[str, Any] = field(default_factory=dict)
    markers: List[Marker] = field(default_factory=list)
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    api_calls: List[Dict[str, Any]] = field(default_factory=list)   # 按时间序的 API 调用记录（tool + vlm）
    usage: Dict[str, Any] = field(default_factory=dict)
    log: str = ""


@dataclass
class Verdict:
    dims: Dict[str, Any] = field(default_factory=dict)   # {l1_key: {L1_score, L2:{k:DimResult}}}
    overall: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Review:
    model_marker: str = ""
    active_dims: List[str] = field(default_factory=list)
    masked_dims: List[str] = field(default_factory=list)
    master_plan: Dict[str, Any] = field(default_factory=dict)  # 主 agent 集中选维决策（透明/审计）
    verdict: Verdict = field(default_factory=Verdict)
    usage_main_agent: Dict[str, Any] = field(default_factory=dict)
    usage_subagents: Dict[str, Any] = field(default_factory=dict)
    n_subagent_calls: int = 0
    tool_call_summary: List[Dict[str, Any]] = field(default_factory=list)
    execution_failed: bool = False           # 全部维度失败 / 无可评维度
    failed_dims: List[Dict[str, Any]] = field(default_factory=list)  # 部分维度失败 [{k,name,error}]，支持续跑
    error: Optional[str] = None
    ran_at: str = ""
    finished_at: str = ""
    duration_sec: float = 0.0
    log_path: str = ""


def dimresult_from_dict(d: Dict[str, Any]) -> "DimResult":
    """从已持久化的 verdict L2 条目重建 DimResult（用于续跑时携带已成功维度）。

    markers 保持为普通 dict（不还原成 Marker），to_jsonable 输出等价，parse_verdict 亦不依赖其类型。
    """
    known = {f for f in DimResult.__dataclass_fields__}  # type: ignore[attr-defined]
    return DimResult(**{k: v for k, v in d.items() if k in known})


def to_jsonable(obj: Any) -> Any:
    """递归把 dataclass / Marker / DimResult 转成可 JSON 序列化的 dict。"""
    if isinstance(obj, (Sample, Marker, DimResult, Verdict, Review)):
        return to_jsonable(asdict(obj))
    if isinstance(obj, dict):
        return {k: to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    return obj


def failed_dims_error(failed_dims: List[Dict[str, Any]]) -> str:
    """部分维度失败时 review.error 的统一写法（agentic 与多模型合并共用）。"""
    return f"{len(failed_dims)} dimension(s) failed: " + ", ".join(x["k"] for x in failed_dims)


def result_record(sample: Sample, review: Any) -> Dict[str, Any]:
    """一条评测结果：样本标识字段 + review。各评测模式与流水线共用这一份字段表。"""
    return {"prompt_id": sample.prompt_id, "stage": sample.stage, "paradigm": sample.paradigm,
            "shot_scope": sample.shot_scope, "video_model": sample.video_model,
            "drama_id": sample.drama_id, "review": to_jsonable(review)}
