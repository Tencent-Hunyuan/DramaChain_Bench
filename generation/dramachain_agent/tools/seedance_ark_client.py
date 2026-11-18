# -*- coding: utf-8 -*-
"""火山方舟（Volcengine Ark）Seedance 视频生成官方 API 客户端（Content Generation Tasks）。

    1. 创建任务：POST {base_url}/api/v3/contents/generations/tasks → 返回 ``id``（cgt- 开头）
    2. 轮询查询：GET  {base_url}/api/v3/contents/generations/tasks/{task_id}
       直到 ``status == succeeded``（拿到 content.video_url）或 failed/cancelled/expired

鉴权：``Authorization: Bearer <方舟 API Key>``。

本模块抽出**协议层纯逻辑**（auth 头 / content 与 body 构建 / 错误提取）与两种 I/O 实现
（同步 requests 供脚本串行调用、异步 aiohttp 供 pipeline 并发调用），被
``VideoGeneratorSeedanceArkAPI`` 使用，确保 body / auth / 轮询口径单点维护、不漂移。
"""

from __future__ import annotations

import logging
import random
import time
from typing import Any, Dict, List, Optional, Tuple

import requests

SUBMIT_PATH = "/api/v3/contents/generations/tasks"
TASK_PATH = "/api/v3/contents/generations/tasks/{task_id}"

# 终态状态集合（创建返回 HTTP 200 只表示任务已受理，必须轮询 status 才知成败）。
_TERMINAL_OK = "succeeded"
_TERMINAL_FAIL = ("failed", "cancelled", "canceled", "expired")

# 官方支持的输出宽高比；``adaptive`` 表示跟随输入素材/模型自选。
VALID_RATIOS = ("16:9", "4:3", "1:1", "3:4", "9:16", "21:9", "adaptive")
# 下发的输出分辨率档位；其它取值回落 720p。
VALID_RESOLUTIONS = ("480p", "720p")
# 时长：4~30 秒整数，或 -1 表示由模型自动选择。
MIN_DURATION, MAX_DURATION = 4, 30
AUTO_DURATION = -1

# 首帧 / 首尾帧任务的输出比例强制跟随首帧图，只接受 ``adaptive``；传具体比例会在
# **创建阶段**就返回 HTTP 400 (InvalidParameter.TaskTypeConstraint)。
_ADAPTIVE_ONLY_MODES = ("ff2v", "flf2v")

# 单请求素材上限：最多 30 张图片。
MAX_REFERENCE_IMAGES = 30


def build_auth_header(api_key: str) -> str:
    return f"Bearer {api_key}"


def build_content(mode: str, prompt: str, image_urls: Optional[List[str]] = None) -> List[dict]:
    """按模式构建 Ark ``content[]`` 多模态数组。

    模型按 ``content[].role`` 与提示词意图判定任务类型，不同类型对 ratio/duration
    约束不同（见 :func:`build_payload`）：

      - t2v      : 仅 text
      - ff2v     : text + role=first_frame
      - flf2v    : text + role=first_frame + role=last_frame
      - refimg2v : text + N × role=reference_image（≤30 张）

    图片支持公网 URL 与 Base64 Data URI 两种传入方式（**视频素材只能公网 URL**，
    本 adapter 当前不走视频参考路径）。
    """
    image_urls = image_urls or []
    content: List[dict] = [{"type": "text", "text": prompt or ""}]

    def _img(url: str, role: str) -> dict:
        return {"type": "image_url", "image_url": {"url": url}, "role": role}

    if mode == "t2v":
        return content
    if mode == "ff2v":
        if not image_urls:
            raise ValueError("ff2v 模式需要 1 张首帧图")
        content.append(_img(image_urls[0], "first_frame"))
        return content
    if mode == "flf2v":
        if len(image_urls) < 2:
            raise ValueError("flf2v 模式需要 2 张图（首帧 + 尾帧）")
        content.append(_img(image_urls[0], "first_frame"))
        content.append(_img(image_urls[1], "last_frame"))
        return content
    if mode == "refimg2v":
        if not image_urls:
            raise ValueError("refimg2v 模式需要至少 1 张参考图")
        content.extend(_img(u, "reference_image") for u in image_urls[:MAX_REFERENCE_IMAGES])
        return content
    raise ValueError(f"Seedance 不支持的 mode: {mode}（仅 t2v / ff2v / flf2v / refimg2v）")


def normalize_duration(duration: Any) -> int:
    """把 duration 收敛到官方取值：4~30 的整数，或 -1（模型自动选择）。"""
    try:
        value = int(duration)
    except (TypeError, ValueError):
        return MAX_DURATION
    if value == AUTO_DURATION:
        return AUTO_DURATION
    return max(MIN_DURATION, min(MAX_DURATION, value))


def normalize_ratio(ratio: Optional[str], mode: str) -> str:
    """把 ratio 收敛到官方枚举，并对首帧/首尾帧任务强制 ``adaptive``。

    首帧、首尾帧任务的输出比例跟随首帧图，只接受 ``adaptive``；传具体比例会在**创建
    阶段**直接 HTTP 400。此处静默改写而不是报错：pipeline 的 ratio 是全局画幅配置，
    与该 mode 约束无关，让调用方为此分叉没有意义。
    """
    if mode in _ADAPTIVE_ONLY_MODES:
        return "adaptive"
    value = str(ratio or "adaptive").strip()
    return value if value in VALID_RATIOS else "adaptive"


def build_payload(model: str, mode: str, content: List[dict],
                  *,
                  resolution: Optional[str] = None,
                  ratio: Optional[str] = None,
                  duration: Optional[Any] = None,
                  generate_audio: Optional[bool] = None,
                  watermark: Optional[bool] = None,
                  output_format: Optional[str] = None,
                  return_last_frame: Optional[bool] = None,
                  seed: Optional[int] = None) -> dict:
    """构建创建任务请求体。

    ⚠ 绝不下发 ``camera_fixed``：Seedance 2.x 不支持该字段，传了会在创建期返回 HTTP 400。
    其它模型遗留的 ``camerafixed`` inference_param 因此在 adapter 入口被吞掉。
    """
    body: Dict[str, Any] = {"model": model, "content": content}

    res = str(resolution or "").strip().lower()
    body["resolution"] = res if res in VALID_RESOLUTIONS else "720p"
    body["ratio"] = normalize_ratio(ratio, mode)
    body["duration"] = normalize_duration(duration)
    if generate_audio is not None:
        body["generate_audio"] = bool(generate_audio)
    if watermark is not None:
        body["watermark"] = bool(watermark)
    fmt = str(output_format or "mp4").strip().lower()
    body["output_format"] = fmt if fmt in ("mp4", "mov") else "mp4"
    if return_last_frame is not None:
        body["return_last_frame"] = bool(return_last_frame)
    if seed is not None:
        try:
            body["seed"] = int(seed)
        except (TypeError, ValueError):
            pass
    return body


def _extract_error(payload: Any) -> Tuple[str, str]:
    """从创建/查询响应体提取 (code, message)。

    两条失败路径的错误体结构**不同**，必须分别处理：
      - 创建期同步 4xx：``error`` 含 code / message / param / type
      - 创建后异步 failed：``error`` **只有** code / message（没有 param / type）
    """
    if not isinstance(payload, dict):
        return "", str(payload)[:400]
    err = payload.get("error")
    if isinstance(err, dict):
        return str(err.get("code") or ""), str(err.get("message") or "")
    return str(payload.get("code") or ""), str(payload.get("message") or payload.get("msg") or "")


def _ok_result(task: dict, task_id: str, elapsed: float) -> dict:
    content = (task or {}).get("content") or {}
    return {
        "ok": True,
        "video_url": content.get("video_url"),
        "last_frame_url": content.get("last_frame_url"),
        "task_id": task_id,
        "usage": (task or {}).get("usage") or {},
        # 终态回显的 ratio / duration 可能与请求值不同（adaptive 跟随素材、duration=-1
        # 由模型自选），据此做等值断言会误判，仅作观测记录。
        "ratio": (task or {}).get("ratio"),
        "duration": (task or {}).get("duration"),
        "elapsed": round(elapsed, 2),
    }


def _fail_result(error: str, *, code: str = "", task_id: Optional[str] = None,
                 status: Optional[str] = None, http_status: Optional[int] = None,
                 elapsed: float = 0.0) -> dict:
    return {"ok": False, "error": error, "code": code, "task_id": task_id,
            "task_status": status, "http_status": http_status, "elapsed": round(elapsed, 2)}


def _headers(api_key: str, *, json_body: bool) -> dict:
    headers = {"Authorization": build_auth_header(api_key)}
    if json_body:
        headers["Content-Type"] = "application/json"
    return headers


def _normalize_base_url(base_url: str) -> str:
    if not base_url.startswith(("http://", "https://")):
        base_url = f"https://{base_url}"
    return base_url.rstrip("/")


def _poll_sleep(poll_interval: float) -> float:
    """轮询间隔加 ±15% 抖动，错开并发任务的查询时刻。"""
    return max(1.0, poll_interval) * random.uniform(0.85, 1.15)


def submit_and_poll_sync(base_url: str, api_key: str, payload: dict, *,
                         submit_timeout: int = 120,
                         poll_interval: float = 15.0,
                         total_timeout: float = 1800.0,
                         query_timeout: int = 120) -> dict:
    """同步提交 + 轮询（供脚本 / 命令行串行调用）。

    返回 dict：
      - 成功：{"ok": True, "video_url", "last_frame_url", "task_id", "usage",
              "ratio", "duration", "elapsed"}
      - 失败：{"ok": False, "error", "code", "task_id", "task_status",
              "http_status", "elapsed"}
    """
    base_url = _normalize_base_url(base_url)
    submit_headers = _headers(api_key, json_body=True)
    query_headers = _headers(api_key, json_body=False)
    t0 = time.time()

    # ── Step 1: 创建任务 ──
    try:
        r = requests.post(base_url + SUBMIT_PATH, headers=submit_headers, json=payload,
                          timeout=submit_timeout)
    except requests.exceptions.Timeout:
        return _fail_result(f"创建任务超时（>{submit_timeout}s）", elapsed=time.time() - t0)
    except Exception as e:  # noqa: BLE001
        return _fail_result(f"创建任务异常: {e}", elapsed=time.time() - t0)

    try:
        sj = r.json()
    except Exception:  # noqa: BLE001
        return _fail_result(f"创建任务返回非 JSON: {r.text[:300]}", http_status=r.status_code,
                            elapsed=time.time() - t0)
    if r.status_code != 200:
        code, msg = _extract_error(sj)
        return _fail_result(f"创建任务 HTTP {r.status_code}: {msg or str(sj)[:400]}",
                            code=code, http_status=r.status_code, elapsed=time.time() - t0)
    task_id = (sj or {}).get("id")
    if not task_id:
        code, msg = _extract_error(sj)
        return _fail_result(msg or f"创建任务无 id: {str(sj)[:300]}", code=code,
                            elapsed=time.time() - t0)

    # ── Step 2: 轮询查询 ──
    deadline = t0 + total_timeout
    task_url = base_url + TASK_PATH.format(task_id=task_id)
    while time.time() < deadline:
        time.sleep(_poll_sleep(poll_interval))
        try:
            qr = requests.get(task_url, headers=query_headers, timeout=query_timeout)
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError):
            # 单次 HTTP 超时/连接重置只重试该次查询，不据此判定生成失败。
            continue
        if qr.status_code == 429 or qr.status_code >= 500:
            continue
        try:
            task = qr.json()
        except Exception:  # noqa: BLE001
            continue
        if qr.status_code != 200:
            code, msg = _extract_error(task)
            return _fail_result(f"查询 HTTP {qr.status_code}: {msg or qr.text[:400]}",
                                code=code, task_id=task_id, http_status=qr.status_code,
                                elapsed=time.time() - t0)
        status = str((task or {}).get("status") or "").lower()
        if status == _TERMINAL_OK:
            return _ok_result(task, task_id, time.time() - t0)
        if status in _TERMINAL_FAIL:
            code, msg = _extract_error(task)
            return _fail_result(msg or f"任务 {status}", code=code, task_id=task_id,
                                status=status, elapsed=time.time() - t0)

    return _fail_result(f"轮询超时（task_id={task_id}, >{total_timeout}s）",
                        task_id=task_id, status="TIMEOUT", elapsed=time.time() - t0)


async def submit_and_poll_async(session, base_url: str, api_key: str, payload: dict, *,
                                submit_timeout: int = 120,
                                poll_interval: float = 15.0,
                                total_timeout: float = 1800.0,
                                query_timeout: int = 120,
                                rate_limiter=None) -> dict:
    """异步提交 + 轮询（供 pipeline 并发调用）。``session`` 为 aiohttp.ClientSession。

    rate_limiter：若提供，则在**每次** HTTP 请求（创建任务 + 每次查询）前
    ``await acquire()``，使 submit 与 query 都计入 RPM 配额。

    返回 dict 结构与 :func:`submit_and_poll_sync` 一致。
    """
    import asyncio

    import aiohttp

    base_url = _normalize_base_url(base_url)
    model = str(payload.get("model") or "")
    submit_headers = _headers(api_key, json_body=True)
    query_headers = _headers(api_key, json_body=False)
    t0 = time.time()

    # ── Step 1: 创建任务 ──
    if rate_limiter is not None:
        await rate_limiter.acquire()
    try:
        async with session.post(base_url + SUBMIT_PATH, headers=submit_headers, json=payload,
                                timeout=aiohttp.ClientTimeout(total=submit_timeout)) as resp:
            try:
                sj = await resp.json(content_type=None)
            except Exception:  # noqa: BLE001
                sj = {"_raw": (await resp.text())[:400]}
            if resp.status != 200:
                code, msg = _extract_error(sj)
                return _fail_result(f"创建任务 HTTP {resp.status}: {msg or str(sj)[:400]}",
                                    code=code, http_status=resp.status, elapsed=time.time() - t0)
    except (aiohttp.ClientError, asyncio.TimeoutError) as e:
        return _fail_result(f"创建任务网络异常: {type(e).__name__}: {e}", elapsed=time.time() - t0)

    task_id = (sj or {}).get("id")
    if not task_id:
        code, msg = _extract_error(sj)
        return _fail_result(msg or f"创建任务无 id: {str(sj)[:300]}", code=code,
                            elapsed=time.time() - t0)
    logging.info("Seedance 任务已创建 task_id=%s model=%s", task_id, model)

    # ── Step 2: 轮询查询 ──
    deadline = t0 + total_timeout
    task_url = base_url + TASK_PATH.format(task_id=task_id)
    while time.time() < deadline:
        await asyncio.sleep(_poll_sleep(poll_interval))
        if rate_limiter is not None:
            await rate_limiter.acquire()
        try:
            async with session.get(task_url, headers=query_headers,
                                   timeout=aiohttp.ClientTimeout(total=query_timeout)) as qresp:
                # 429/5xx 与单次超时只重试该次查询：queued/running 不是失败，
                # 判定失败只依据终态 status 或调用方总预算耗尽。
                if qresp.status == 429 or qresp.status >= 500:
                    continue
                try:
                    task = await qresp.json(content_type=None)
                except Exception:  # noqa: BLE001
                    continue
                if qresp.status != 200:
                    code, msg = _extract_error(task)
                    return _fail_result(f"查询 HTTP {qresp.status}: {msg or str(task)[:400]}",
                                        code=code, task_id=task_id, http_status=qresp.status,
                                        elapsed=time.time() - t0)
        except (aiohttp.ClientError, asyncio.TimeoutError):
            continue
        status = str((task or {}).get("status") or "").lower()
        if status == _TERMINAL_OK:
            return _ok_result(task, task_id, time.time() - t0)
        if status in _TERMINAL_FAIL:
            code, msg = _extract_error(task)
            return _fail_result(msg or f"任务 {status}", code=code, task_id=task_id,
                                status=status, elapsed=time.time() - t0)

    return _fail_result(f"轮询超时（task_id={task_id}, >{total_timeout}s）",
                        task_id=task_id, status="TIMEOUT", elapsed=time.time() - t0)
