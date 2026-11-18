# -*- coding: utf-8 -*-
"""
统一日志格式工具
提供阶段横幅、分级打印、路径缩短、API 错误截断等。
所有输出走 print()，与 run.log 的 stdout 重定向保持一致。
"""

import os
import json

_BANNER_WIDTH = 60


def stage_banner(title: str) -> None:
    """打印大阶段分割线"""
    sep = "=" * _BANNER_WIDTH
    print(f"\n{sep}")
    print(f"[阶段] {title}")
    print(sep)


def sub_stage(title: str) -> None:
    """打印子阶段标题"""
    print(f"\n  ── {title} ──")


def log_ok(msg: str) -> None:
    print(f"  [完成] {msg}")


def log_info(msg: str) -> None:
    print(f"  [信息] {msg}")


def log_skip(msg: str) -> None:
    print(f"  [跳过] {msg}")


def log_warn(msg: str) -> None:
    print(f"  [警告] {msg}")


def log_error(msg: str) -> None:
    print(f"  [错误] {msg}")


def log_fail(msg: str) -> None:
    print(f"  [失败] {msg}")


def log_api(model: str, request_id: str = "", extra: str = "") -> None:
    """记录一次 API 调用（模型 + request_id + 可选补充）"""
    parts = [f"model={model}"]
    if request_id:
        parts.append(f"req={request_id[:12]}")
    if extra:
        parts.append(extra)
    print(f"  [API] {' | '.join(parts)}")


def log_retry(func_name: str, attempt: int, max_attempts: int,
              reason: str, model: str = "", request_id: str = "") -> None:
    """记录 API 重试（精简格式）"""
    parts = [f"{func_name} 重试 {attempt}/{max_attempts}"]
    if model:
        parts.append(f"model={model}")
    if request_id:
        parts.append(f"req={request_id[:12]}")
    parts.append(reason[:150])
    print(f"  [重试] {' | '.join(parts)}")


def short_path(full_path: str, working_dir: str = "") -> str:
    """将绝对路径转为相对于 working_dir 的短路径"""
    if not full_path:
        return full_path
    if working_dir and full_path.startswith(working_dir):
        rel = os.path.relpath(full_path, working_dir)
        return f"./{rel}"
    base = os.path.basename(full_path)
    parent = os.path.basename(os.path.dirname(full_path))
    return f".../{parent}/{base}"


def truncate_api_error(response: dict | str, max_len: int = 200) -> str:
    """从 API 错误响应中提取关键信息（code, msg 摘要, request_id）"""
    if isinstance(response, str):
        try:
            response = json.loads(response)
        except (json.JSONDecodeError, TypeError):
            return str(response)[:max_len]
    if not isinstance(response, dict):
        return str(response)[:max_len]

    code = response.get("code", "?")
    msg = str(response.get("msg", ""))
    req_id = response.get("request_id", "")

    # 从 msg 中提取核心错误信息
    core_msg = msg
    if "message\":" in msg:
        try:
            start = msg.index('"message":') + len('"message":')
            end = msg.index('"', start + 2)
            end = msg.index('"', end + 1)
            core_msg = msg[start:end].strip().strip('"')
        except (ValueError, IndexError):
            pass
    if len(core_msg) > max_len:
        core_msg = core_msg[:max_len] + "..."

    parts = [f"code={code}"]
    if core_msg:
        parts.append(core_msg)
    if req_id:
        parts.append(f"req={req_id[:12]}")
    return " | ".join(parts)


def config_summary(items: dict) -> None:
    """打印配置摘要（key=value 对齐）"""
    if not items:
        return
    max_key = max(len(str(k)) for k in items)
    for k, v in items.items():
        print(f"  {str(k).ljust(max_key)}  {v}")
