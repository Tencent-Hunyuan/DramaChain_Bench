"""Judge 抽象：给定一个维度 + 样本 + 取证产物，产出 5 档分 + 归因 + 证据。

真实实现（VLM 网关 / 小模型）只需实现 `judge()`。MockJudge 用于离线跑通全链路。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class JudgeRequest:
    sample: Any                       # contract.Sample
    dim: Dict[str, Any]              # 维度元信息（含 rubric/tags/tier/method）
    evidence: Dict[str, Any] = field(default_factory=dict)  # 工具取证产物
    media: Any = None                # tools.media.MediaCtx（含本地抽帧，供帧回退）


@dataclass
class JudgeResponse:
    score: Optional[int]
    na: bool = False                  # 维度不适用（VLM 判 N/A）→ 记 loss_mask，不计入聚合、不算失败
    confidence: float = 0.0
    tags: List[str] = field(default_factory=list)
    reason: str = ""
    metrics: Dict[str, Any] = field(default_factory=dict)
    markers: List[Dict[str, Any]] = field(default_factory=list)
    usage: Dict[str, Any] = field(default_factory=dict)
    calls: List[Dict[str, Any]] = field(default_factory=list)   # 本维度实际发生的 API 调用记录（vlm，含重试）


class Judge:
    name: str = "base"

    async def judge(self, req: JudgeRequest) -> JudgeResponse:  # pragma: no cover
        raise NotImplementedError
