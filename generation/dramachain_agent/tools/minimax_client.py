# -*- coding: utf-8 -*-
"""MiniMax 视频生成 V2 官方 API 客户端（MiniMax-H3，异步任务）。

MiniMax-H3 **只在 V2 接口上提供**：V1 ``/v1/video_generation`` 的模型枚举里没有
``MiniMax-H3``，故本模块只实现 V2 链路。

    1. 创建任务：POST {base_url}/v2/video_generation          → 返回 ``task_id``
    2. 轮询查询：GET  {base_url}/v2/query/video_generation/{task_id}
       直到 ``task.status == succeeded``（拿 task.content.url）或 failed/cancelled
    3. 取消任务：DELETE {base_url}/v2/video_generation/{task_id}（仅 queued 阶段可取消且不扣费）

鉴权：``Authorization: Bearer <MiniMax API Key>``。国内站 ``https://api.minimaxi.com``，
国际站 ``https://api.minimax.io``。

本模块抽出**协议层纯逻辑**（auth 头 / content 与 body 构建 / 错误提取）与两种 I/O
实现（同步 requests 供脚本串行调用、异步 aiohttp 供 pipeline 并发调用），
与 ``tools/seedance_ark_client.py`` 的分层保持一致。
"""

from __future__ import annotations

import logging
import random
import time
from typing import Any, Dict, List, Optional, Tuple

import requests

MODEL_NAME = "MiniMax-H3"

SUBMIT_PATH = "/v2/video_generation"
QUERY_PATH = "/v2/query/video_generation/{task_id}"
CANCEL_PATH = "/v2/video_generation/{task_id}"
CONTEXT_IR_PATH = "/v2/h3_context_ir"
REGENERATION_PATH = "/v2/video_regeneration"

# 终态状态集合。创建返回 HTTP 200 只表示任务已受理，必须轮询 task.status 才知成败；
# 业务失败放在查询结果 HTTP 200 的 task.status=failed 里。
_TERMINAL_OK = "succeeded"
_TERMINAL_FAIL = ("failed", "cancelled", "canceled")

# 官方支持的输出宽高比。
VALID_RATIOS = ("adaptive", "21:9", "16:9", "4:3", "1:1", "3:4", "9:16")
# 文生视频**不得**传 adaptive（无输入素材可参照），传了创建期即 400。
_T2V_FORBIDDEN_RATIO = "adaptive"
_T2V_FALLBACK_RATIO = "16:9"

# 输出分辨率仅 768P / 2K（大写）。
VALID_RESOLUTIONS = ("768P", "2K")
# 时长：4~15 秒整数，无 -1 智能时长档。
MIN_DURATION, MAX_DURATION = 4, 15

# 单请求素材上限。
MAX_REFERENCE_IMAGES = 9
MAX_REFERENCE_VIDEOS = 3
MAX_REFERENCE_AUDIOS = 3
# 提示词上限 7000 字符。
MAX_PROMPT_CHARS = 7000

# 首尾帧角色与参考角色互斥，混用时创建阶段直接 400。
_FRAME_ROLES = ("first_frame", "last_frame")
_REFERENCE_ROLES = ("reference_image", "reference_video", "reference_audio")


def build_auth_header(api_key: str) -> str:
    return f"Bearer {api_key}"


def build_content(mode: str, prompt: str,
                  image_urls: Optional[List[str]] = None,
                  video_urls: Optional[List[str]] = None,
                  audio_urls: Optional[List[str]] = None) -> List[dict]:
    """按模式构建 ``content[]`` 多模态数组。

    模型按 ``content[].role`` 判定任务类型：

      - t2v      : 仅 text
      - ff2v     : text + role=first_frame
      - flf2v    : text + role=first_frame + role=last_frame
      - refimg2v : text + N × role=reference_image（≤9 张），可另挂参考视频/音频

    ⚠ 组 A（first_frame / last_frame）与组 B（reference_*）互斥，混用创建期 400。
    本函数要求 refimg2v 至少有一张参考图（参考视频/音频只作为附加素材）。
    """
    image_urls = image_urls or []
    video_urls = video_urls or []
    audio_urls = audio_urls or []

    text = prompt or ""
    if len(text) > MAX_PROMPT_CHARS:
        logging.warning("MiniMax-H3 提示词 %d 字符超过上限 %d，已截断", len(text), MAX_PROMPT_CHARS)
        text = text[:MAX_PROMPT_CHARS]
    # content 必须包含一个非空 text 项。
    content: List[dict] = [{"type": "text", "text": text}]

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
        for u in video_urls[:MAX_REFERENCE_VIDEOS]:
            content.append({"type": "video_url", "video_url": {"url": u},
                            "role": "reference_video"})
        for u in audio_urls[:MAX_REFERENCE_AUDIOS]:
            content.append({"type": "audio_url", "audio_url": {"url": u},
                            "role": "reference_audio"})
        return content
    raise ValueError(f"MiniMax-H3 不支持的 mode: {mode}（仅 t2v / ff2v / flf2v / refimg2v）")


def assert_roles_not_mixed(content: List[dict]) -> None:
    """本地前置校验首尾帧与参考角色互斥，避免白跑一次创建请求换回 400。"""
    roles = {c.get("role") for c in content if isinstance(c, dict) and c.get("role")}
    if roles & set(_FRAME_ROLES) and roles & set(_REFERENCE_ROLES):
        raise ValueError(
            "MiniMax-H3 首尾帧角色 (first_frame/last_frame) 与参考角色 "
            "(reference_image/video/audio) 互斥，不能出现在同一请求中"
        )


def normalize_duration(duration: Any) -> int:
    """把 duration 收敛到官方取值 4~15 的整数（该模型无 -1 智能时长档）。"""
    try:
        value = int(duration)
    except (TypeError, ValueError):
        return MIN_DURATION
    return max(MIN_DURATION, min(MAX_DURATION, value))


def normalize_resolution(resolution: Optional[str]) -> str:
    """把 resolution 收敛到 768P / 2K（大小写归一，非法值回落 768P）。"""
    value = str(resolution or "").strip().upper()
    if value in ("768", "768P"):
        return "768P"
    if value in ("2K", "2048P", "1440P"):
        return "2K"
    return "768P"


def normalize_ratio(ratio: Optional[str], mode: str) -> str:
    """把 ratio 收敛到官方枚举，并对文生视频禁用 ``adaptive``。

    文生视频没有输入素材可参照，传 ``adaptive`` 在创建期直接 400，故静默改写为
    16:9 而不是报错：pipeline 的 ratio 是全局画幅配置，为该约束分叉没有意义。

    图生视频（首帧 / 首尾帧）的比例由输入图片决定，上游忽略传入的具体比例；多模态参考
    可显式指定比例。因此有素材的模式保留调用方给出的合法比例，不强制改成 adaptive。
    """
    value = str(ratio or "").strip()
    if value not in VALID_RATIOS:
        value = _T2V_FALLBACK_RATIO if mode == "t2v" else "adaptive"
    if mode == "t2v" and value == _T2V_FORBIDDEN_RATIO:
        logging.debug("MiniMax-H3 文生视频不接受 ratio=adaptive，已改写为 %s", _T2V_FALLBACK_RATIO)
        return _T2V_FALLBACK_RATIO
    return value


def build_payload(mode: str, content: List[dict], *,
                  resolution: Optional[str] = None,
                  ratio: Optional[str] = None,
                  duration: Optional[Any] = None,
                  watermark: Optional[bool] = None,
                  model: str = MODEL_NAME) -> dict:
    """构建创建任务请求体。

    ⚠ ``aigc_watermark`` 只接受布尔值，字符串 ``"true"`` 会被上游 400。
    """
    body: Dict[str, Any] = {
        "model": model,
        "content": content,
        "resolution": normalize_resolution(resolution),
        "duration": normalize_duration(duration),
        "ratio": normalize_ratio(ratio, mode),
    }
    if watermark is not None:
        body["aigc_watermark"] = bool(watermark)
    return body


def build_regeneration_payload(content: List[dict], base_video_url: str, *,
                               ratio: Optional[str] = None,
                               duration: Optional[Any] = None,
                               model: str = MODEL_NAME) -> dict:
    """构建 768P → 2K 视频再生成请求体。

    再生成**不是通用超分**：必须保留生成源视频时的最终 prompt 与全部原始素材，再
    追加唯一一个 ``type=video_url`` / ``role=base_video`` 源视频项，目标分辨率固定 2K。
    """
    items = list(content) + [{"type": "video_url", "video_url": {"url": base_video_url},
                              "role": "base_video"}]
    return {"model": model, "content": items, "resolution": "2K",
            "duration": normalize_duration(duration),
            "ratio": normalize_ratio(ratio, "refimg2v")}


def _extract_error(payload: Any) -> Tuple[str, str]:
    """从创建/查询响应体提取 (code, message)。

    两条失败路径的错误体结构**不同**：
      - 创建期同步 4xx：``{"type":"error","error":{"type","message","http_code"}}``
      - 创建后异步 failed：``{"task":{"status":"failed","error":{"code","message"}}}``
        （调用方传入的是 task 子对象）
    """
    if not isinstance(payload, dict):
        return "", str(payload)[:400]
    err = payload.get("error")
    if isinstance(err, dict):
        code = str(err.get("code") or err.get("http_code") or err.get("type") or "")
        return code, str(err.get("message") or "")
    if isinstance(err, str):
        return "", err
    base = payload.get("base_resp")
    if isinstance(base, dict):
        return str(base.get("status_code") or ""), str(base.get("status_msg") or "")
    return str(payload.get("code") or ""), str(payload.get("message") or payload.get("msg") or "")


def _ok_result(task: dict, task_id: str, elapsed: float) -> dict:
    content = (task or {}).get("content") or {}
    return {
        "ok": True,
        # h3_context_ir 任务没有 url、返回的是增强提示词 content.prompt。
        "video_url": content.get("url"),
        "prompt": content.get("prompt"),
        "task_id": task_id,
        "usage": (task or {}).get("usage") or {},
        # 终态回显的 ratio / resolution 仅作观测：adaptive 会跟随素材，据此做等值断言会误判。
        "ratio": (task or {}).get("ratio"),
        "duration": (task or {}).get("duration"),
        "resolution": (task or {}).get("resolution"),
        "task_type": (task or {}).get("task_type"),
        "modality": (task or {}).get("modality"),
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
    """轮询间隔加 ±15% 抖动（官方示例建议间隔 10 秒）。"""
    return max(1.0, poll_interval) * random.uniform(0.85, 1.15)


def cancel_task_sync(base_url: str, api_key: str, task_id: str, *, timeout: int = 60) -> dict:
    """取消/删除任务。仅 queued 阶段取消不扣费；已 running 会返回错误。"""
    base_url = _normalize_base_url(base_url)
    try:
        r = requests.delete(base_url + CANCEL_PATH.format(task_id=task_id),
                            headers=_headers(api_key, json_body=False), timeout=timeout)
        try:
            return {"http_status": r.status_code, "response": r.json()}
        except Exception:  # noqa: BLE001
            return {"http_status": r.status_code, "response": r.text[:300]}
    except Exception as e:  # noqa: BLE001
        return {"http_status": -1, "response": f"{type(e).__name__}: {e}"}


def submit_and_poll_sync(base_url: str, api_key: str, payload: dict, *,
                         submit_path: str = SUBMIT_PATH,
                         submit_timeout: int = 190,
                         poll_interval: float = 10.0,
                         total_timeout: float = 1800.0,
                         query_timeout: int = 190) -> dict:
    """同步提交 + 轮询（供脚本 / 命令行串行调用）。

    返回 dict：
      - 成功：{"ok": True, "video_url", "prompt", "task_id", "usage", "ratio",
              "duration", "resolution", "task_type", "modality", "elapsed"}
      - 失败：{"ok": False, "error", "code", "task_id", "task_status",
              "http_status", "elapsed"}
    """
    base_url = _normalize_base_url(base_url)
    submit_headers = _headers(api_key, json_body=True)
    query_headers = _headers(api_key, json_body=False)
    t0 = time.time()

    # ── Step 1: 创建任务 ──
    try:
        r = requests.post(base_url + submit_path, headers=submit_headers, json=payload,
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
    task_id = (sj or {}).get("task_id")
    if not task_id:
        code, msg = _extract_error(sj)
        return _fail_result(msg or f"创建任务无 task_id: {str(sj)[:300]}", code=code,
                            elapsed=time.time() - t0)

    # ── Step 2: 轮询查询 ──
    deadline = t0 + total_timeout
    query_url = base_url + QUERY_PATH.format(task_id=task_id)
    while time.time() < deadline:
        time.sleep(_poll_sleep(poll_interval))
        try:
            qr = requests.get(query_url, headers=query_headers, timeout=query_timeout)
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
        task = (body or {}).get("task") or {}
        status = str(task.get("status") or "").lower()
        if status == _TERMINAL_OK:
            return _ok_result(task, task_id, time.time() - t0)
        if status in _TERMINAL_FAIL:
            code, msg = _extract_error(task)
            return _fail_result(msg or f"任务 {status}", code=code, task_id=task_id,
                                status=status, elapsed=time.time() - t0)

    return _fail_result(f"轮询超时（task_id={task_id}, >{total_timeout}s）",
                        task_id=task_id, status="TIMEOUT", elapsed=time.time() - t0)


async def submit_and_poll_async(session, base_url: str, api_key: str, payload: dict, *,
                                submit_path: str = SUBMIT_PATH,
                                submit_timeout: int = 190,
                                poll_interval: float = 10.0,
                                total_timeout: float = 1800.0,
                                query_timeout: int = 190,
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
    submit_headers = _headers(api_key, json_body=True)
    query_headers = _headers(api_key, json_body=False)
    t0 = time.time()

    # ── Step 1: 创建任务 ──
    if rate_limiter is not None:
        await rate_limiter.acquire()
    try:
        async with session.post(base_url + submit_path, headers=submit_headers, json=payload,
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

    task_id = (sj or {}).get("task_id")
    if not task_id:
        code, msg = _extract_error(sj)
        return _fail_result(msg or f"创建任务无 task_id: {str(sj)[:300]}", code=code,
                            elapsed=time.time() - t0)
    logging.info("MiniMax-H3 任务已创建 task_id=%s model=%s", task_id, model)

    # ── Step 2: 轮询查询 ──
    deadline = t0 + total_timeout
    query_url = base_url + QUERY_PATH.format(task_id=task_id)
    while time.time() < deadline:
        await asyncio.sleep(_poll_sleep(poll_interval))
        if rate_limiter is not None:
            await rate_limiter.acquire()
        try:
            async with session.get(query_url, headers=query_headers,
                                   timeout=aiohttp.ClientTimeout(total=query_timeout)) as qresp:
                # 429/5xx 与单次超时只重试该次查询：queued/running 不是失败，
                # 判定失败只依据终态 status 或调用方总预算耗尽。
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
        task = (body or {}).get("task") or {}
        status = str(task.get("status") or "").lower()
        if status == _TERMINAL_OK:
            return _ok_result(task, task_id, time.time() - t0)
        if status in _TERMINAL_FAIL:
            code, msg = _extract_error(task)
            return _fail_result(msg or f"任务 {status}", code=code, task_id=task_id,
                                status=status, elapsed=time.time() - t0)

    return _fail_result(f"轮询超时（task_id={task_id}, >{total_timeout}s）",
                        task_id=task_id, status="TIMEOUT", elapsed=time.time() - t0)
