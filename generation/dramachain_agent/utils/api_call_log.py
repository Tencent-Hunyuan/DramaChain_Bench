"""Per-subtask API call log (JSON Lines).

Every LLM / image / video API call made during a subtask run is appended as
one JSON line to ``{working_dir}/api_call.log`` so operators can reconstruct
the full call history post-hoc — prompt in, response/error out, timing,
token usage — without having to cross-reference ``run.log`` with
``_metrics.json``.

Each record is a flat dict with stable top-level keys:

    {
      "ts": "2025-01-01 12:34:56.789",
      "api_type": "llm" | "image" | "video",
      "model":    "<marker or class name>",
      "stage":    "portraits",              # from MetricsContext if set
      "sub_key":  "char_0_林夏",
      "status":   "success" | "failed",
      "duration_ms": 12345.6,
      "input":    { ... family-specific ... },
      "output":   { ... family-specific ... } | null,
      "usage":    { prompt_tokens, completion_tokens, ... } | null,  # LLM only
      "error":    "<exception repr>"        | null,
    }

Long base64 payloads (data URIs, raw image bytes inline) and multi-KB text
fields are auto-truncated to a small head preview plus a ``(truncated,
total N chars)`` marker — the full artifact already sits in the pipeline
output directory, we don't need another copy here.
"""

from __future__ import annotations

import json
import logging
import os
import re
from datetime import datetime
from typing import Any, Optional


_API_LOG_FILENAME = "api_call.log"

# Data URI preview: keep the prefix (so the MIME type stays visible) and a
# short head of the base64 payload so you can still eyeball it for sanity.
_DATA_URI_HEAD = 80
# Plain long strings (non-URI): show a generous prefix so short refusal-style
# responses still land in full, but cap multi-KB bodies at a readable length.
_STRING_SOFT_LIMIT = 4000
_STRING_BASE64_SUSPECT_HEAD = 120

_DATA_URI_RE = re.compile(r"^(data:[^;,]+;base64,)(.+)$", re.DOTALL)
_BASE64_CHARS_RE = re.compile(r"^[A-Za-z0-9+/=\s]+$")


def _truncate_value(value: Any, depth: int = 0) -> Any:
    """Recursively shorten long base64 / raw strings inside an input or
    output dict. Leaves small values (short strings, ints, floats, bools)
    unchanged so the log stays greppable."""
    if depth > 12:
        return "<depth-limit>"
    if isinstance(value, str):
        m = _DATA_URI_RE.match(value)
        if m:
            payload = m.group(2)
            head = payload[:_DATA_URI_HEAD]
            return f"{m.group(1)}{head}...(base64 truncated, {len(payload)} chars)"
        if len(value) > _STRING_SOFT_LIMIT:
            sample = value[:_STRING_BASE64_SUSPECT_HEAD]
            if _BASE64_CHARS_RE.match(sample):
                return f"{sample}...(truncated, {len(value)} chars, looks like raw base64)"
            return f"{value[:_STRING_SOFT_LIMIT]}...(truncated, {len(value)} chars)"
        return value
    if isinstance(value, dict):
        return {k: _truncate_value(v, depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_truncate_value(v, depth + 1) for v in value]
    if isinstance(value, bytes):
        return f"<{len(value)} bytes>"
    return value


def _resolve_working_dir(explicit: Optional[str]) -> Optional[str]:
    if explicit:
        return explicit
    try:
        from dramachain_agent.utils.metrics_tracker import MetricsContext
        ctx = MetricsContext.get()
        if ctx:
            return ctx.get("working_dir")
    except Exception:
        pass
    return None


def _resolve_stage_ctx() -> tuple[Optional[str], Optional[str]]:
    try:
        from dramachain_agent.utils.metrics_tracker import MetricsContext
        ctx = MetricsContext.get()
        if ctx:
            return ctx.get("stage"), ctx.get("sub_key")
    except Exception:
        pass
    return None, None


def record_api_call(
    *,
    api_type: str,
    model: str,
    input: dict,
    output: Optional[dict] = None,
    status: str = "success",
    error: Optional[str] = None,
    duration_ms: Optional[float] = None,
    usage: Optional[dict] = None,
    working_dir: Optional[str] = None,
) -> None:
    """Append one entry to ``{working_dir}/api_call.log``. No-op when a
    working_dir cannot be resolved (standalone test / apitest path)."""
    wd = _resolve_working_dir(working_dir)
    if not wd or not os.path.isdir(wd):
        return

    stage, sub_key = _resolve_stage_ctx()
    record = {
        "ts": datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
        "api_type": api_type,
        "model": model,
        "stage": stage,
        "sub_key": sub_key,
        "status": status,
        "duration_ms": round(duration_ms, 1) if duration_ms is not None else None,
        "input": _truncate_value(input) if input is not None else None,
        "output": _truncate_value(output) if output is not None else None,
        "usage": usage,
        "error": _truncate_value(error) if error is not None else None,
    }

    try:
        path = os.path.join(wd, _API_LOG_FILENAME)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    except Exception as e:
        logging.debug("Failed to write api_call.log: %s", e)
