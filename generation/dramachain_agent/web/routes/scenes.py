"""场景资产管理 API（grid2v / keyframe2v 路线主用，与 multiref 共用 KeyElement
type='scene' 数据；本路由聚焦于 type='scene' 子集，不涉及 prop）。

作用域：subtask 级 — 与 edit / artifacts 一致，对应单条子任务的 working_dir。
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
from typing import List, Optional

from fastapi import APIRouter, File, HTTPException, UploadFile

from ..helpers import (
    append_task_log,
    get_subtask_working_dir,
    read_json,
    write_json,
)


logger = logging.getLogger(__name__)

router = APIRouter()


# ---------------------------------------------------------------------------
# helpers — pure functions, easy to test
# ---------------------------------------------------------------------------


def _registry_path(working_dir: str) -> str:
    return os.path.join(working_dir, "key_elements_registry.json")


def _read_registry(working_dir: str) -> list:
    p = _registry_path(working_dir)
    if not os.path.exists(p):
        return []
    data = read_json(p) or []
    if isinstance(data, dict):
        # 兼容老格式 {"elements": [...]}
        data = data.get("elements", [])
    return data if isinstance(data, list) else []


def _write_registry(working_dir: str, registry: list) -> None:
    write_json(_registry_path(working_dir), registry)


def _find_referenced_shots(working_dir: str, scene_id: str) -> List[int]:
    """扫描 shots/*/shot_description.json，返回引用了该 scene_id 的 shot_idx 列表（升序）。

    用于 DELETE 安全检查 + 「场景」Tab 卡片显示反向引用。
    无 shots/ 目录时返回 []（任务尚未跑到 storyboard 阶段）。
    """
    shots_dir = os.path.join(working_dir, "shots")
    if not os.path.isdir(shots_dir):
        return []
    referenced: List[int] = []
    for entry in sorted(os.listdir(shots_dir)):
        sd_path = os.path.join(shots_dir, entry, "shot_description.json")
        if not os.path.exists(sd_path):
            continue
        try:
            with open(sd_path, "r", encoding="utf-8") as f:
                sd = json.load(f) or {}
            ids = sd.get("key_element_ids") or []
            if isinstance(ids, list) and scene_id in ids:
                try:
                    referenced.append(int(entry))
                except ValueError:
                    continue
        except Exception:
            continue
    return sorted(referenced)


def _scene_dir(working_dir: str, element_id: str) -> str:
    return os.path.join(working_dir, "key_elements", "scenes", element_id)


def _front_rel(element_id: str) -> str:
    return f"key_elements/scenes/{element_id}/front.png"


def _validate_element_id(eid: str) -> None:
    if not eid or not eid.startswith("Element_") or eid == "Element_":
        raise HTTPException(400, "element_id 必须以 Element_ 开头并包含至少一个字符")
    # 防御：阻止路径穿越
    if "/" in eid or ".." in eid or "\\" in eid:
        raise HTTPException(400, f"element_id 含非法字符: {eid!r}")


# ---------------------------------------------------------------------------
# endpoints
# ---------------------------------------------------------------------------


@router.get("/api/tasks/{tid}/subtasks/{sname}/scenes")
async def api_list_scenes(tid: str, sname: str):
    """列出该子任务的所有场景（type='scene'），附带每个场景的引用 shot 列表。"""
    sd = get_subtask_working_dir(tid, sname)
    scenes = [e for e in _read_registry(sd) if isinstance(e, dict) and e.get("type") == "scene"]
    for s in scenes:
        eid = s.get("element_id") or ""
        s["referenced_shots"] = _find_referenced_shots(sd, eid) if eid else []
    return scenes


@router.put("/api/tasks/{tid}/subtasks/{sname}/scenes/{element_id}")
async def api_update_scene(tid: str, sname: str, element_id: str, payload: dict):
    """更新场景的文本字段（name / slugline / description / views）。

    不会自动重生成图片；如需重生需另调 ``/scenes/{element_id}/regenerate``。
    """
    _validate_element_id(element_id)
    sd = get_subtask_working_dir(tid, sname)
    registry = _read_registry(sd)
    target: Optional[dict] = None
    for s in registry:
        if isinstance(s, dict) and s.get("element_id") == element_id and s.get("type") == "scene":
            target = s
            break
    if not target:
        raise HTTPException(404, f"scene {element_id!r} 不存在")
    for k in ("name", "slugline", "description", "views"):
        if k in payload:
            target[k] = payload[k]
    _write_registry(sd, registry)
    append_task_log(tid, f"[scene] {sname}/{element_id} 文本字段更新")
    return {"ok": True, "element_id": element_id}


@router.post("/api/tasks/{tid}/subtasks/{sname}/scenes/{element_id}/regenerate")
async def api_regenerate_scene(tid: str, sname: str, element_id: str):
    """删掉现有 front.png + .FAILED.txt，派发后台任务重生该场景图。"""
    _validate_element_id(element_id)
    sd = get_subtask_working_dir(tid, sname)
    registry = _read_registry(sd)
    target = next(
        (s for s in registry
         if isinstance(s, dict) and s.get("element_id") == element_id and s.get("type") == "scene"),
        None,
    )
    if not target:
        raise HTTPException(404, f"scene {element_id!r} 不存在")

    front_rel = (target.get("image_paths") or {}).get("front") or _front_rel(element_id)
    front_abs = os.path.join(sd, front_rel)
    if os.path.exists(front_abs):
        try:
            os.remove(front_abs)
        except OSError:
            pass
    failed_marker = os.path.join(_scene_dir(sd, element_id), ".FAILED.txt")
    if os.path.exists(failed_marker):
        try:
            os.remove(failed_marker)
        except OSError:
            pass

    # 派发后台重生任务（不阻塞 HTTP 返回）
    try:
        from ..task_runner import schedule_scene_regeneration
        schedule_scene_regeneration(tid=tid, sname=sname, element_id=element_id)
    except Exception as e:
        logger.warning(f"schedule_scene_regeneration 派发失败: {e}")
        raise HTTPException(500, f"派发后台任务失败: {e}")
    append_task_log(tid, f"[scene] {sname}/{element_id} 重生任务已派发")
    return {"ok": True, "element_id": element_id, "message": "regeneration scheduled"}


@router.post("/api/tasks/{tid}/subtasks/{sname}/scenes")
async def api_create_scene(tid: str, sname: str, payload: dict):
    """手动新增一条场景记录（不自动生图，由用户决定是否随后调 regenerate）。"""
    sd = get_subtask_working_dir(tid, sname)
    eid = (payload.get("element_id") or "").strip()
    _validate_element_id(eid)
    registry = _read_registry(sd)
    if any(isinstance(e, dict) and e.get("element_id") == eid for e in registry):
        raise HTTPException(409, f"element_id {eid!r} 已存在")
    new_scene = {
        "element_id": eid,
        "type": "scene",
        "name": payload.get("name", ""),
        "slugline": payload.get("slugline"),
        "description": payload.get("description", ""),
        "views": payload.get("views", ["front"]),
        "image_paths": {},
    }
    registry.append(new_scene)
    _write_registry(sd, registry)
    append_task_log(tid, f"[scene] {sname}/{eid} 手动添加")
    return new_scene


@router.post("/api/tasks/{tid}/subtasks/{sname}/scenes/{element_id}/upload")
async def api_upload_scene_image(
    tid: str, sname: str, element_id: str, file: UploadFile = File(...)
):
    """用户上传一张图替换当前场景图。原图（如有）备份为 front_llm.png。"""
    _validate_element_id(element_id)
    sd = get_subtask_working_dir(tid, sname)
    registry = _read_registry(sd)
    target = next(
        (s for s in registry
         if isinstance(s, dict) and s.get("element_id") == element_id and s.get("type") == "scene"),
        None,
    )
    if not target:
        raise HTTPException(404, f"scene {element_id!r} 不存在")
    scene_dir = _scene_dir(sd, element_id)
    os.makedirs(scene_dir, exist_ok=True)
    front_abs = os.path.join(scene_dir, "front.png")
    if os.path.exists(front_abs):
        backup = os.path.join(scene_dir, "front_llm.png")
        try:
            shutil.move(front_abs, backup)
        except OSError:
            pass
    raw = await file.read()
    if not raw:
        raise HTTPException(400, "上传文件为空")
    with open(front_abs, "wb") as f:
        f.write(raw)
    target["image_paths"] = target.get("image_paths") or {}
    target["image_paths"]["front"] = _front_rel(element_id)
    _write_registry(sd, registry)
    append_task_log(tid, f"[scene] {sname}/{element_id} 用户上传图替换")
    return {"ok": True, "element_id": element_id, "size_bytes": len(raw)}


@router.delete("/api/tasks/{tid}/subtasks/{sname}/scenes/{element_id}")
async def api_delete_scene(tid: str, sname: str, element_id: str):
    """删除场景；若被任何 shot 引用则拒绝（409 + referenced_shots 列表）。"""
    _validate_element_id(element_id)
    sd = get_subtask_working_dir(tid, sname)
    referenced = _find_referenced_shots(sd, element_id)
    if referenced:
        raise HTTPException(
            409,
            detail={
                "message": "该场景被以下 shot 引用，无法删除",
                "referenced_shots": referenced,
            },
        )
    registry = _read_registry(sd)
    new_registry = [
        e for e in registry
        if not (isinstance(e, dict)
                and e.get("element_id") == element_id
                and e.get("type") == "scene")
    ]
    if len(new_registry) == len(registry):
        raise HTTPException(404, f"scene {element_id!r} 不存在")
    _write_registry(sd, new_registry)
    scene_dir = _scene_dir(sd, element_id)
    if os.path.isdir(scene_dir):
        shutil.rmtree(scene_dir, ignore_errors=True)
    append_task_log(tid, f"[scene] {sname}/{element_id} 已删除")
    return {"ok": True, "element_id": element_id}
