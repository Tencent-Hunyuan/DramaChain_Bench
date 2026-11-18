"""Metrics tracker for pipeline execution — records time and token usage per stage/sub-stage.

Writes to ``_metrics.json`` in the subtask working directory.
Thread-safe via file-level locking.

Usage — automatic token tracking via context variable::

    from dramachain_agent.utils.metrics_tracker import MetricsContext

    # At pipeline entry point:
    MetricsContext.set(working_dir="/path/to/subtask", stage="portraits", sub_key="char_0")

    # After any LLM call, call:
    auto_record_token_usage(model="gpt-5.5", usage=api.last_usage)
"""

import contextvars
import json
import logging
import os
import threading
import time
from datetime import datetime
from typing import Any, Optional

_lock = threading.Lock()

# ── Context variable for automatic metrics tracking ──
_metrics_ctx: contextvars.ContextVar[dict | None] = contextvars.ContextVar("_metrics_ctx", default=None)


class MetricsContext:
    """Manage the current metrics context (working_dir + stage + sub_key).

    This allows LLM clients to automatically record token usage without
    needing explicit working_dir/stage parameters at every call site.
    """

    @staticmethod
    def set(working_dir: str, stage: str, sub_key: str | None = None):
        _metrics_ctx.set({"working_dir": working_dir, "stage": stage, "sub_key": sub_key})

    @staticmethod
    def update_stage(stage: str, sub_key: str | None = None):
        ctx = _metrics_ctx.get()
        if ctx:
            # Create a new dict so concurrent asyncio Tasks don't share the same object
            _metrics_ctx.set({**ctx, "stage": stage, "sub_key": sub_key})

    @staticmethod
    def update_sub_key(sub_key: str | None):
        ctx = _metrics_ctx.get()
        if ctx:
            # Create a new dict so concurrent asyncio Tasks don't share the same object
            _metrics_ctx.set({**ctx, "sub_key": sub_key})

    @staticmethod
    def get() -> dict | None:
        return _metrics_ctx.get()

    @staticmethod
    def clear():
        _metrics_ctx.set(None)


def auto_record_token_usage(model: str, usage: dict | None):
    """Record token usage using the current MetricsContext.

    Call this after every LLM API call. If no context is set or usage is None,
    this is a no-op.
    """
    if not usage:
        return
    ctx = _metrics_ctx.get()
    if not ctx or not ctx.get("working_dir"):
        return
    # Support multiple field name conventions:
    # OpenAI standard: prompt_tokens / completion_tokens / total_tokens
    # OpenAI-compat cost_info: input_tokens / output_tokens / total_tokens
    # Gemini: promptTokenCount / candidatesTokenCount / totalTokenCount
    prompt_tokens = (
        usage.get("prompt_tokens")
        or usage.get("input_tokens")
        or usage.get("promptTokenCount")
        or 0
    ) or 0
    completion_tokens = (
        usage.get("completion_tokens")
        or usage.get("output_tokens")
        or usage.get("candidatesTokenCount")
        or 0
    ) or 0
    total_tokens = (
        usage.get("total_tokens")
        or usage.get("totalTokenCount")
        or 0
    ) or (prompt_tokens + completion_tokens)
    # reasoning / thinking tokens（由 LLMVLMGenerator._normalize_usage 统一成
    # ``reasoning_tokens``；也兼容 Gemini 原生 ``thoughtsTokenCount`` 等）。
    # 它已经被计入 completion_tokens，这里单独拉出来供前端细粒度展示思考占比。
    reasoning_tokens = (
        usage.get("reasoning_tokens")
        or usage.get("thoughtsTokenCount")
        or 0
    ) or 0
    if total_tokens == 0:
        return
    record_token_usage(
        working_dir=ctx["working_dir"],
        stage=ctx["stage"],
        sub_key=ctx.get("sub_key"),
        model=model,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        reasoning_tokens=reasoning_tokens,
        extra={k: v for k, v in usage.items()
               if k not in ("prompt_tokens", "completion_tokens",
                            "total_tokens", "reasoning_tokens") and v},
    )


def _read_metrics(working_dir: str) -> dict:
    """Read existing metrics from disk."""
    path = os.path.join(working_dir, "_metrics.json")
    if os.path.isfile(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {"stages": {}, "token_usage": [], "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}


def _write_metrics(working_dir: str, data: dict):
    """Write metrics to disk."""
    path = os.path.join(working_dir, "_metrics.json")
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    except Exception as e:
        logging.warning("Failed to write metrics: %s", e)


class StageTimer:
    """Context manager for timing a pipeline stage or sub-stage.

    Usage::

        with StageTimer(working_dir, "portraits", sub_key="char_0_Alice"):
            # ... do work ...
            pass
    """

    def __init__(self, working_dir: str, stage: str, sub_key: str | None = None):
        self.working_dir = working_dir
        self.stage = stage
        self.sub_key = sub_key
        self._start: float = 0

    def __enter__(self):
        self._start = time.time()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        elapsed = time.time() - self._start
        record_stage_time(self.working_dir, self.stage, self.sub_key, elapsed)
        return False


def record_stage_time(working_dir: str, stage: str, sub_key: str | None, elapsed_seconds: float):
    """Record elapsed time for a stage or sub-stage.

    Stages pre-populated by ``merge_shared_metrics`` (``from_shared=True``)
    are protected:
    - Sub-key updates are always skipped (cache reads of shared artifacts
      must not trigger a sum-recalculation that destroys the wall-clock
      override stored in ``elapsed_seconds``).
    - Non-sub-key updates with near-zero elapsed are skipped.
    - Non-sub-key updates with significant elapsed clear ``from_shared``
      (the branch is taking ownership, e.g. adaptive judger regeneration).
    """
    with _lock:
        data = _read_metrics(working_dir)
        stages = data.setdefault("stages", {})
        stage_data = stages.setdefault(stage, {"elapsed_seconds": 0, "sub_stages": {}, "started_at": None, "ended_at": None})

        if stage_data.get("from_shared"):
            if sub_key:
                return
            if elapsed_seconds < _SKIP_THRESHOLD_SECONDS:
                return
            stage_data.pop("from_shared", None)

        # 断点续跑/重跑保护：某阶段在后续运行命中磁盘缓存（characters.json /
        # storyboard.json / shot_durations.json 等已存在）时会近乎瞬时返回，
        # record_stage_time 携带的 elapsed≈0。但 token_summary 是**跨运行累计**的，
        # 若用 ~0 覆盖此前记录的真实耗时，就会出现"0.0s + 大量 token"的错觉。
        # 因此：当本次耗时 < 阈值且此前已记录到有意义的耗时时，保留旧值不覆盖
        # （与 from_shared 的保护思路一致）。
        if sub_key:
            subs = stage_data.setdefault("sub_stages", {})
            existing_sub = subs.get(sub_key) or {}
            prev_sub_elapsed = existing_sub.get("elapsed_seconds", 0) or 0
            if not (elapsed_seconds < _SKIP_THRESHOLD_SECONDS and prev_sub_elapsed >= _SKIP_THRESHOLD_SECONDS):
                # 复制旧 dict 以保留可能已记录的 token_summary，仅更新耗时/时间戳
                new_sub = dict(existing_sub)
                new_sub["elapsed_seconds"] = round(elapsed_seconds, 2)
                new_sub["ended_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                subs[sub_key] = new_sub
            stage_data["elapsed_seconds"] = round(sum(s.get("elapsed_seconds", 0) for s in subs.values()), 2)
        else:
            prev_elapsed = stage_data.get("elapsed_seconds", 0) or 0
            if elapsed_seconds < _SKIP_THRESHOLD_SECONDS and prev_elapsed >= _SKIP_THRESHOLD_SECONDS:
                return  # 缓存命中再跑，不用 ~0 覆盖此前真实耗时
            stage_data["elapsed_seconds"] = round(elapsed_seconds, 2)

        stage_data["ended_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        _write_metrics(working_dir, data)


def mark_stage_start(working_dir: str, stage: str):
    """Mark the start time of a stage.

    If the stage was pre-populated from shared metrics, the original
    ``started_at`` timestamp is preserved.
    """
    with _lock:
        data = _read_metrics(working_dir)
        stages = data.setdefault("stages", {})
        stage_data = stages.setdefault(stage, {"elapsed_seconds": 0, "sub_stages": {}, "started_at": None, "ended_at": None})
        if stage_data.get("from_shared"):
            return
        stage_data["started_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        _write_metrics(working_dir, data)


def record_token_usage(
    working_dir: str,
    stage: str,
    sub_key: str | None,
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    total_tokens: int,
    reasoning_tokens: int = 0,
    extra: dict | None = None,
):
    """Record a single LLM call's token usage.

    ``reasoning_tokens`` 是 thinking 模型内部推理消耗的 tokens 数量。它已被
    计入 ``completion_tokens``（所有 adapter 都这么算），这里额外单列出来供
    前端细粒度展示思考占比（"总共 X / 其中 thinking Y"）。
    """
    with _lock:
        data = _read_metrics(working_dir)
        usage_list = data.setdefault("token_usage", [])
        entry: dict[str, Any] = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "stage": stage,
            "model": model,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
        }
        if reasoning_tokens:
            entry["reasoning_tokens"] = reasoning_tokens
        if sub_key:
            entry["sub_key"] = sub_key
        if extra:
            entry["extra"] = extra
        usage_list.append(entry)

        # Stage-level aggregate
        stages = data.setdefault("stages", {})
        stage_data = stages.setdefault(stage, {"elapsed_seconds": 0, "sub_stages": {}, "started_at": None, "ended_at": None})
        token_summary = stage_data.setdefault(
            "token_summary",
            {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "reasoning_tokens": 0},
        )
        # 向后兼容：老 _metrics.json 里可能没 reasoning_tokens key
        token_summary.setdefault("reasoning_tokens", 0)
        token_summary["prompt_tokens"] += prompt_tokens
        token_summary["completion_tokens"] += completion_tokens
        token_summary["total_tokens"] += total_tokens
        token_summary["reasoning_tokens"] += reasoning_tokens

        # Sub-stage aggregate
        if sub_key:
            subs = stage_data.setdefault("sub_stages", {})
            sub_data = subs.setdefault(sub_key, {"elapsed_seconds": 0})
            sub_token = sub_data.setdefault(
                "token_summary",
                {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "reasoning_tokens": 0},
            )
            sub_token.setdefault("reasoning_tokens", 0)
            sub_token["prompt_tokens"] += prompt_tokens
            sub_token["completion_tokens"] += completion_tokens
            sub_token["total_tokens"] += total_tokens
            sub_token["reasoning_tokens"] += reasoning_tokens

        _write_metrics(working_dir, data)


def record_api_call(
    working_dir: str,
    api_type: str,
    model: str,
    stage: str | None = None,
    sub_key: str | None = None,
    status: str = "success",
    extra: dict | None = None,
):
    """Record a single image/video API call.

    api_type: "image" or "video"
    """
    with _lock:
        data = _read_metrics(working_dir)
        calls = data.setdefault("api_calls", [])
        entry: dict[str, Any] = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "api_type": api_type,
            "model": model,
            "status": status,
        }
        if stage:
            entry["stage"] = stage
        if sub_key:
            entry["sub_key"] = sub_key
        if extra:
            entry["extra"] = extra
        calls.append(entry)
        _write_metrics(working_dir, data)


def auto_record_api_call(api_type: str, model: str, status: str = "success", extra: dict | None = None):
    """Record an API call using the current MetricsContext. No-op if no context."""
    ctx = _metrics_ctx.get()
    if not ctx or not ctx.get("working_dir"):
        return
    record_api_call(
        working_dir=ctx["working_dir"],
        api_type=api_type,
        model=model,
        stage=ctx.get("stage"),
        sub_key=ctx.get("sub_key"),
        status=status,
        extra=extra,
    )


def get_metrics_summary(working_dir: str) -> dict | None:
    """Read and return the full metrics data for a subtask.

    Also attaches ``pipeline_elapsed_seconds`` from the pipeline run state
    if available, providing accurate wall-clock time instead of the
    potentially-inflated sum of overlapping stages.
    """
    path = os.path.join(working_dir, "_metrics.json")
    if not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        run_state_path = os.path.join(working_dir, ".pipeline_run_state.json")
        if os.path.isfile(run_state_path):
            try:
                with open(run_state_path, "r", encoding="utf-8") as f:
                    rs = json.load(f)
                sa, ea = rs.get("started_at"), rs.get("ended_at")
                if sa and ea:
                    t0 = datetime.strptime(sa, "%Y-%m-%d %H:%M:%S")
                    t1 = datetime.strptime(ea, "%Y-%m-%d %H:%M:%S")
                    branch_elapsed = max(0, (t1 - t0).total_seconds())
                    shared_elapsed = data.get("shared_pipeline_elapsed_seconds", 0)
                    data["pipeline_elapsed_seconds"] = branch_elapsed + shared_elapsed
            except Exception:
                pass
        # When the branch pipeline hasn't completed yet (no ended_at),
        # fall back to the shared pipeline's wall-clock time if available.
        # This avoids the inflated stageTimeSum caused by parallel stages.
        if "pipeline_elapsed_seconds" not in data:
            shared_elapsed = data.get("shared_pipeline_elapsed_seconds", 0)
            if shared_elapsed > 0:
                data["pipeline_elapsed_seconds"] = shared_elapsed
        return data
    except Exception:
        return None


_SKIP_THRESHOLD_SECONDS = 1.0


def merge_shared_metrics(shared_dir: str, branch_dir: str):
    """Merge shared-stage metrics into a branch subtask's ``_metrics.json``.

    For stages where the branch recorded near-zero elapsed time (file was
    loaded from cache rather than re-generated), the shared stage's real
    time and token data is used instead.  Shared ``token_usage`` entries
    for those stages are also prepended.

    Safe to call multiple times — already-merged entries (with
    ``from_shared``) are skipped.
    """
    shared_data = _read_metrics(shared_dir)
    branch_data = _read_metrics(branch_dir)

    shared_stages = shared_data.get("stages", {})
    branch_stages = branch_data.setdefault("stages", {})

    merged_stage_names: set[str] = set()

    for stage_name, shared_stage in shared_stages.items():
        branch_stage = branch_stages.get(stage_name)
        shared_elapsed = shared_stage.get("elapsed_seconds", 0) or 0
        shared_tokens = (shared_stage.get("token_summary") or {}).get("total_tokens", 0) or 0
        if shared_elapsed <= 0 and shared_tokens <= 0:
            continue
        branch_elapsed = (branch_stage or {}).get("elapsed_seconds", 0) or 0
        already_merged = (branch_stage or {}).get("from_shared", False)
        if already_merged:
            continue
        if branch_stage is None or branch_elapsed < _SKIP_THRESHOLD_SECONDS:
            replacement = dict(shared_stage)
            replacement["from_shared"] = True
            branch_stages[stage_name] = replacement
            merged_stage_names.add(stage_name)

    if merged_stage_names:
        branch_usage = branch_data.setdefault("token_usage", [])
        existing_ts = {(e.get("timestamp"), e.get("stage"), e.get("model")) for e in branch_usage}
        shared_usage = shared_data.get("token_usage", [])
        prepend = []
        for entry in shared_usage:
            if entry.get("stage") not in merged_stage_names:
                continue
            key = (entry.get("timestamp"), entry.get("stage"), entry.get("model"))
            if key in existing_ts:
                continue
            tagged = dict(entry)
            tagged["from_shared"] = True
            prepend.append(tagged)
        branch_data["token_usage"] = prepend + branch_usage

        branch_api_calls = branch_data.setdefault("api_calls", [])
        existing_api_ts = {(e.get("timestamp"), e.get("api_type"), e.get("model")) for e in branch_api_calls}
        shared_api_calls = shared_data.get("api_calls", [])
        api_prepend = []
        for entry in shared_api_calls:
            if entry.get("stage") not in merged_stage_names:
                continue
            key = (entry.get("timestamp"), entry.get("api_type"), entry.get("model"))
            if key in existing_api_ts:
                continue
            tagged = dict(entry)
            tagged["from_shared"] = True
            api_prepend.append(tagged)
        branch_data["api_calls"] = api_prepend + branch_api_calls

    # Carry the shared pipeline's wall-clock time so downstream consumers
    # can compute the true total (shared + branch).
    shared_run_state = os.path.join(shared_dir, ".pipeline_run_state.json")
    if os.path.isfile(shared_run_state):
        try:
            with open(shared_run_state, "r", encoding="utf-8") as f:
                srs = json.load(f)
            sa, ea = srs.get("started_at"), srs.get("ended_at")
            if sa and ea:
                t0 = datetime.strptime(sa, "%Y-%m-%d %H:%M:%S")
                t1 = datetime.strptime(ea, "%Y-%m-%d %H:%M:%S")
                branch_data["shared_pipeline_elapsed_seconds"] = max(0, (t1 - t0).total_seconds())
        except Exception:
            pass

    _write_metrics(branch_dir, branch_data)