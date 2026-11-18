# -*- coding: utf-8 -*-
"""阿里云百炼（Model Studio / DashScope）万相 3.0 视频生成官方 API 客户端。

    1. 创建任务：POST {base_url}/api/v1/services/aigc/video-generation/video-synthesis
       （请求头必须带 ``X-DashScope-Async: enable``）→ 返回 output.task_id
    2. 轮询查询：GET  {base_url}/api/v1/tasks/{task_id}（无 body）
       直到 output.task_status == SUCCEEDED（拿到 output.video_url）或 FAILED/CANCELED/UNKNOWN
    3. 取消任务：POST {base_url}/api/v1/tasks/{task_id}/cancel（仅 PENDING 可取消）

鉴权：``Authorization: Bearer <百炼 API Key>``。模型、``base_url`` 与 API Key 必须属于同一地域。
"""

from __future__ import annotations

import logging
import random
import time
from typing import Any, Dict, List, Optional, Tuple

import requests

MODEL_NAME = "wan3.0-video"

SUBMIT_PATH = "/api/v1/services/aigc/video-generation/video-synthesis"
TASK_PATH = "/api/v1/tasks/{task_id}"
CANCEL_PATH = "/api/v1/tasks/{task_id}/cancel"

_TERMINAL_OK = "SUCCEEDED"
_TERMINAL_FAIL = ("FAILED", "CANCELED", "CANCELLED", "UNKNOWN")

# 官方支持的输出宽高比。注意**没有** 21:9（那是 MiniMax-H3 才有的档）。
VALID_RATIOS = ("adaptive", "16:9", "4:3", "1:1", "3:4", "9:16")
# 输出分辨率三档，大写 P；官方默认 1080P。
VALID_RESOLUTIONS = ("480P", "720P", "1080P")
# 时长：无视频输入时 2~30 秒；-1 表示智能时长由模型决定。
# 有视频输入时「输入时长 + 输出时长 ≤ 30」，该约束依赖素材实际时长，只能由上游校验。
MIN_DURATION, MAX_DURATION = 2, 30
AUTO_DURATION = -1

# 单请求素材上限。
MAX_REFERENCE_IMAGES = 10
MAX_REFERENCE_VIDEOS = 5
MAX_REFERENCE_AUDIOS = 5
# 提示词上限 20000 字符。
MAX_PROMPT_CHARS = 20000

# media 组合互斥规则：
#   组 A（首尾帧模式）与组 B（全能参考模式）不能同时出现；file 与 link 也互斥。
_GROUP_A_TYPES = ("first_frame", "last_frame")
_GROUP_B_TYPES = ("reference_image", "reference_video", "reference_audio", "file", "link")

# 视频延长场景：reference_video + 含延长意图的 prompt，此时 ratio 必须 adaptive。
_EXTEND_MODES = ("extend",)


def build_auth_header(api_key: str) -> str:
    return f"Bearer {api_key}"


def build_media(mode: str,
                image_urls: Optional[List[str]] = None,
                video_urls: Optional[List[str]] = None,
                audio_urls: Optional[List[str]] = None,
                file_url: Optional[str] = None,
                link_url: Optional[str] = None) -> List[dict]:
    """按模式构建 ``input.media[]`` 数组。

    模式与 media 类型的对应：
      - t2v      : 无 media（prompt 与 media 二选一必填，t2v 靠 prompt）
      - ff2v     : first_frame
      - flf2v    : first_frame + last_frame
      - refimg2v : reference_image（≤10）+ 可选 reference_video（≤5）/
                   reference_audio（≤5）/ file（≤1）/ link（≤1）
      - extend   : reference_video（视频延长，靠 prompt 表达延长意图）

    ⚠ 组 A（first_frame/last_frame）与组 B（reference_*/file/link）互斥；file 与 link 互斥。
    """
    image_urls = image_urls or []
    video_urls = video_urls or []
    audio_urls = audio_urls or []
    media: List[dict] = []

    if mode == "t2v":
        return media
    if mode == "ff2v":
        if not image_urls:
            raise ValueError("ff2v 模式需要 1 张首帧图")
        media.append({"type": "first_frame", "url": image_urls[0]})
        return media
    if mode == "flf2v":
        if len(image_urls) < 2:
            raise ValueError("flf2v 模式需要 2 张图（首帧 + 尾帧）")
        media.append({"type": "first_frame", "url": image_urls[0]})
        media.append({"type": "last_frame", "url": image_urls[1]})
        return media
    if mode == "extend":
        if not video_urls:
            raise ValueError("extend（视频延长）模式需要至少 1 段参考视频")
        media.extend({"type": "reference_video", "url": u}
                     for u in video_urls[:MAX_REFERENCE_VIDEOS])
        return media
    if mode == "refimg2v":
        if not (image_urls or video_urls or audio_urls or file_url or link_url):
            raise ValueError("refimg2v 模式需要至少 1 个参考素材")
        media.extend({"type": "reference_image", "url": u}
                     for u in image_urls[:MAX_REFERENCE_IMAGES])
        media.extend({"type": "reference_video", "url": u}
                     for u in video_urls[:MAX_REFERENCE_VIDEOS])
        media.extend({"type": "reference_audio", "url": u}
                     for u in audio_urls[:MAX_REFERENCE_AUDIOS])
        if file_url and link_url:
            raise ValueError("file 与 link 互斥，不能同时传入")
        if file_url:
            media.append({"type": "file", "url": file_url})
        if link_url:
            media.append({"type": "link", "url": link_url})
        return media
    raise ValueError(
        f"Wan3.0 不支持的 mode: {mode}（仅 t2v / ff2v / flf2v / refimg2v / extend）")


def assert_media_groups_not_mixed(media: List[dict]) -> None:
    """本地前置校验 media 组合互斥，避免白跑一次创建请求换回异步 FAILED。

    ⚠ 这类错误**不是**创建期 400：创建仍返回 HTTP 200 且 task_status=PENDING，
    要轮询到终态才看到 FAILED + InvalidParameter，所以本地拦截能省掉一整轮轮询。
    """
    types = {m.get("type") for m in media if isinstance(m, dict) and m.get("type")}
    if types & set(_GROUP_A_TYPES) and types & set(_GROUP_B_TYPES):
        raise ValueError(
            "Wan3.0 首尾帧模式 (first_frame/last_frame) 与全能参考模式 "
            "(reference_image/video/audio、file、link) 互斥，不能出现在同一请求中"
        )
    if "file" in types and "link" in types:
        raise ValueError("Wan3.0 的 file 与 link 互斥，不能同时传入")


def normalize_duration(duration: Any) -> int:
    """把 duration 收敛到官方取值：2~30 的整数，或 -1（智能时长）。"""
    try:
        value = int(duration)
    except (TypeError, ValueError):
        return 5
    if value == AUTO_DURATION:
        return AUTO_DURATION
    return max(MIN_DURATION, min(MAX_DURATION, value))


def normalize_resolution(resolution: Optional[str]) -> str:
    """把 resolution 收敛到 480P / 720P / 1080P（大小写归一）。

    非法值回落 1080P —— 与官方默认一致（不传 resolution 时上游就按 1080P 出片），
    这样"传了非法值"与"没传"两条路径的结果不会分叉。
    """
    value = str(resolution or "").strip().upper()
    if not value.endswith("P") and value.isdigit():
        value += "P"
    return value if value in VALID_RESOLUTIONS else "1080P"


def normalize_ratio(ratio: Optional[str], mode: str) -> str:
    """把 ratio 收敛到官方枚举，并对视频延长场景强制 ``adaptive``。

    视频延长（reference_video + 延长意图 prompt）官方要求 ratio 必须是 adaptive；
    此处静默改写而不是报错，理由同其它 generator：pipeline 的 ratio 是全局画幅配置，
    与该 mode 约束无关，让调用方为此分叉没有意义。
    """
    if mode in _EXTEND_MODES:
        return "adaptive"
    value = str(ratio or "").strip()
    return value if value in VALID_RATIOS else "adaptive"


def build_payload(mode: str, prompt: str, media: Optional[List[dict]] = None, *,
                  resolution: Optional[str] = None,
                  ratio: Optional[str] = None,
                  duration: Optional[Any] = None,
                  audio: Optional[bool] = None,
                  prompt_extend: Optional[bool] = None,
                  watermark: Optional[bool] = None,
                  seed: Optional[int] = None,
                  model: str = MODEL_NAME) -> dict:
    """构建创建任务请求体 ``{model, input, parameters}``。

    ⚠ media 含 ``file`` 或 ``link`` 时 ``prompt_extend`` 必须为 true，传 false 任务会以
    InvalidParameter 失败。这里直接强制改写。
    """
    media = media or []
    text = prompt or ""
    if len(text) > MAX_PROMPT_CHARS:
        logging.warning("Wan3.0 提示词 %d 字符超过上限 %d，已截断", len(text), MAX_PROMPT_CHARS)
        text = text[:MAX_PROMPT_CHARS]
    if not text and not media:
        raise ValueError("Wan3.0 的 prompt 与 media 至少要有一个非空")

    input_obj: Dict[str, Any] = {"prompt": text}
    if media:
        input_obj["media"] = media

    params: Dict[str, Any] = {
        "resolution": normalize_resolution(resolution),
        "ratio": normalize_ratio(ratio, mode),
        "duration": normalize_duration(duration),
    }
    if audio is not None:
        params["audio"] = bool(audio)
    if watermark is not None:
        params["watermark"] = bool(watermark)

    has_file_or_link = any(m.get("type") in ("file", "link") for m in media)
    if has_file_or_link:
        if prompt_extend is False:
            logging.warning("Wan3.0 media 含 file/link 时 prompt_extend 必须为 true，已强制改写")
        params["prompt_extend"] = True
    elif prompt_extend is not None:
        params["prompt_extend"] = bool(prompt_extend)

    if seed is not None:
        try:
            params["seed"] = int(seed)
        except (TypeError, ValueError):
            pass

    return {"model": model, "input": input_obj, "parameters": params}


def _extract_error(payload: Any) -> Tuple[str, str]:
    """从创建/查询响应体提取 (code, message)。

    两条失败路径的结构**不同**：
      - 请求失败（HTTP 非 200）：顶层 ``code`` / ``message``，无 output
      - 任务失败：HTTP 200 + ``output.task_status=FAILED``，错误在 output.code / message
    """
    if not isinstance(payload, dict):
        return "", str(payload)[:400]
    out = payload.get("output")
    if isinstance(out, dict) and (out.get("code") or out.get("message")):
        return str(out.get("code") or ""), str(out.get("message") or "")
    return str(payload.get("code") or ""), str(payload.get("message") or payload.get("msg") or "")


def _ok_result(body: dict, task_id: str, elapsed: float) -> dict:
    out = (body or {}).get("output") or {}
    usage = (body or {}).get("usage") or {}
    return {
        "ok": True,
        "video_url": out.get("video_url"),
        "task_id": task_id,
        "orig_prompt": out.get("orig_prompt"),
        "usage": usage,
        # 终态回显仅作观测：adaptive 会跟随素材、duration=-1 由模型自选，
        # 据此做等值断言会误判。
        "ratio": usage.get("ratio"),
        "duration": usage.get("output_video_duration") or usage.get("duration"),
        "resolution": usage.get("SR"),
        "fps": usage.get("fps"),
        "elapsed": round(elapsed, 2),
    }


def _fail_result(error: str, *, code: str = "", task_id: Optional[str] = None,
                 status: Optional[str] = None, http_status: Optional[int] = None,
                 elapsed: float = 0.0) -> dict:
    return {"ok": False, "error": error, "code": code, "task_id": task_id,
            "task_status": status, "http_status": http_status, "elapsed": round(elapsed, 2)}


def _normalize_base_url(base_url: str) -> str:
    if not base_url.startswith(("http://", "https://")):
        base_url = f"https://{base_url}"
    return base_url.rstrip("/")


def _poll_sleep(poll_interval: float) -> float:
    """轮询间隔加 ±15% 抖动（官方建议间隔约 15 秒）。"""
    return max(1.0, poll_interval) * random.uniform(0.85, 1.15)


def cancel_task_sync(base_url: str, api_key: str, task_id: str, *, timeout: int = 60) -> dict:
    """取消任务。仅 PENDING 可取消；已 RUNNING 会被上游拒。"""
    base_url = _normalize_base_url(base_url)
    try:
        r = requests.post(base_url + CANCEL_PATH.format(task_id=task_id),
                          headers={"Authorization": build_auth_header(api_key)}, timeout=timeout)
        try:
            return {"http_status": r.status_code, "response": r.json()}
        except Exception:  # noqa: BLE001
            return {"http_status": r.status_code, "response": r.text[:300]}
    except Exception as e:  # noqa: BLE001
        return {"http_status": -1, "response": f"{type(e).__name__}: {e}"}


def submit_and_poll_sync(base_url: str, api_key: str, payload: dict, *,
                         submit_timeout: int = 120,
                         poll_interval: float = 15.0,
                         total_timeout: float = 3600.0,
                         query_timeout: int = 120) -> dict:
    """同步提交 + 轮询（供脚本 / 命令行串行调用）。

    返回 dict：
      - 成功：{"ok": True, "video_url", "task_id", "orig_prompt", "usage",
              "ratio", "duration", "resolution", "fps", "elapsed"}
      - 失败：{"ok": False, "error", "code", "task_id", "task_status",
              "http_status", "elapsed"}
    """
    base_url = _normalize_base_url(base_url)
    auth = build_auth_header(api_key)
    submit_headers = {"Content-Type": "application/json",
                      "X-DashScope-Async": "enable", "Authorization": auth}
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
    task_id = ((sj or {}).get("output") or {}).get("task_id")
    if not task_id:
        code, msg = _extract_error(sj)
        return _fail_result(msg or f"创建任务无 task_id: {str(sj)[:300]}", code=code,
                            elapsed=time.time() - t0)

    # ── Step 2: 轮询查询 ──
    deadline = t0 + total_timeout
    task_url = base_url + TASK_PATH.format(task_id=task_id)
    query_headers = {"Authorization": auth}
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
            body = qr.json()
        except Exception:  # noqa: BLE001
            continue
        if qr.status_code != 200:
            code, msg = _extract_error(body)
            return _fail_result(f"查询 HTTP {qr.status_code}: {msg or qr.text[:400]}",
                                code=code, task_id=task_id, http_status=qr.status_code,
                                elapsed=time.time() - t0)
        status = str(((body or {}).get("output") or {}).get("task_status") or "").upper()
        if status == _TERMINAL_OK:
            return _ok_result(body, task_id, time.time() - t0)
        if status in _TERMINAL_FAIL:
            code, msg = _extract_error(body)
            return _fail_result(msg or f"任务 {status}", code=code, task_id=task_id,
                                status=status, elapsed=time.time() - t0)

    return _fail_result(f"轮询超时（task_id={task_id}, >{total_timeout}s）",
                        task_id=task_id, status="TIMEOUT", elapsed=time.time() - t0)


async def submit_and_poll_async(session, base_url: str, api_key: str, payload: dict, *,
                                submit_timeout: int = 120,
                                poll_interval: float = 15.0,
                                total_timeout: float = 3600.0,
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
    model = str(payload.get("model") or MODEL_NAME)
    auth = build_auth_header(api_key)
    submit_headers = {"Content-Type": "application/json",
                      "X-DashScope-Async": "enable", "Authorization": auth}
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

    task_id = ((sj or {}).get("output") or {}).get("task_id")
    if not task_id:
        code, msg = _extract_error(sj)
        return _fail_result(msg or f"创建任务无 task_id: {str(sj)[:300]}", code=code,
                            elapsed=time.time() - t0)
    logging.info("Wan3.0 任务已创建 task_id=%s model=%s", task_id, model)

    # ── Step 2: 轮询查询 ──
    deadline = t0 + total_timeout
    task_url = base_url + TASK_PATH.format(task_id=task_id)
    query_headers = {"Authorization": auth}
    while time.time() < deadline:
        await asyncio.sleep(_poll_sleep(poll_interval))
        if rate_limiter is not None:
            await rate_limiter.acquire()
        try:
            async with session.get(task_url, headers=query_headers,
                                   timeout=aiohttp.ClientTimeout(total=query_timeout)) as qresp:
                # 429/5xx 与单次超时只重试该次查询：PENDING/RUNNING 不是失败，
                # 判定失败只依据终态 task_status 或调用方总预算耗尽。
                if qresp.status == 429 or qresp.status >= 500:
                    continue
                try:
                    body = await qresp.json(content_type=None)
                except Exception:  # noqa: BLE001
                    continue
                if qresp.status != 200:
                    code, msg = _extract_error(body)
                    return _fail_result(f"查询 HTTP {qresp.status}: {msg or str(body)[:400]}",
                                        code=code, task_id=task_id, http_status=qresp.status,
                                        elapsed=time.time() - t0)
        except (aiohttp.ClientError, asyncio.TimeoutError):
            continue
        status = str(((body or {}).get("output") or {}).get("task_status") or "").upper()
        if status == _TERMINAL_OK:
            return _ok_result(body, task_id, time.time() - t0)
        if status in _TERMINAL_FAIL:
            code, msg = _extract_error(body)
            return _fail_result(msg or f"任务 {status}", code=code, task_id=task_id,
                                status=status, elapsed=time.time() - t0)

    return _fail_result(f"轮询超时（task_id={task_id}, >{total_timeout}s）",
                        task_id=task_id, status="TIMEOUT", elapsed=time.time() - t0)
