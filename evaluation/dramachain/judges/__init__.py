from .base import Judge, JudgeRequest, JudgeResponse
from .mock import MockJudge


def get_judge(name: str, marker: str | None = None) -> Judge:
    """构造判官。name：agentic（大模型逐维判分，可调工具）| mock（离线确定性分数）。"""
    if name == "mock":
        return MockJudge()
    if name == "agentic":
        from .agentic import AgenticJudge
        return AgenticJudge(marker=marker) if marker else AgenticJudge()
    raise ValueError(f"unknown judge: {name} (agentic | mock)")


__all__ = ["Judge", "JudgeRequest", "JudgeResponse", "MockJudge", "get_judge"]
