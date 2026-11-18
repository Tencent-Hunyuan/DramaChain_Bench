"""API routes for candidate selection and regeneration (frames, videos, characters)."""

import asyncio
import logging
import os
import shutil
import traceback

from fastapi import APIRouter, HTTPException

from ..config import WORK_DIR
from ..helpers import (
    append_task_log,
    get_subtask_working_dir,
    load_subtask_config,
    read_json,
    write_json,
)
from ..models import (
    CandidateSelectRequest,
    CharacterRegenRequest,
    CharacterSelectRequest,
    RegenerateRequest,
)
from ..state import _active_regens, _active_regens_lock
from ..task_runner import invalidate_downstream_for_character

router = APIRouter()


def _resolve_edit_history_candidate(shot_dir: str, edit_target: str, candidate_index: int) -> str | None:
    """Resolve a candidate path from free-edit history when the
    standard candidates directory doesn't contain the file.

    edit_target: "video", "first_frame", or "last_frame"
    """
    eh_path = os.path.join(shot_dir, "edit_history.json")
    eh = read_json(eh_path) if os.path.isfile(eh_path) else None
    if not isinstance(eh, dict):
        return None
    ver = eh.get("applied_versions", {}).get(edit_target)
    if ver is None:
        return None
    for entry in eh.get("entries", []):
        if entry.get("edit_target") == edit_target and entry.get("version") == ver:
            rp = entry.get("result_paths") or []
            if candidate_index < len(rp):
                rel_path = rp[candidate_index]
                abs_path = os.path.join(WORK_DIR, rel_path) if not os.path.isabs(rel_path) else rel_path
                if os.path.isfile(abs_path):
                    return abs_path
            break
    return None


@router.post("/api/tasks/{tid}/subtasks/{sname}/shots/{shot_idx}/select")
async def api_select_candidate(tid: str, sname: str, shot_idx: int, req: CandidateSelectRequest):
    """候选选择：帧图/视频多候选人工选优"""
    sd = get_subtask_working_dir(tid, sname)

    shot_dir = os.path.join(sd, "shots", str(shot_idx))
    if not os.path.isdir(shot_dir):
        raise HTTPException(404, f"Shot {shot_idx} 不存在")

    if req.select_type == "video":
        sel_path = os.path.join(sd, "selection.json")
        sel = read_json(sel_path) or {}
        sel[str(shot_idx)] = req.candidate_index
        write_json(sel_path, sel)

        src = os.path.join(shot_dir, "video_candidates", f"video_{req.candidate_index}.mp4")
        if not os.path.exists(src):
            src = _resolve_edit_history_candidate(shot_dir, "video", req.candidate_index)
            if not src:
                raise HTTPException(404, f"候选视频不存在: video_{req.candidate_index}.mp4")
        dst = os.path.join(shot_dir, "video.mp4")
        shutil.copy2(src, dst)

        for p in (os.path.join(sd, "final_video.mp4"), os.path.join(sd, "final_video_report.json"),
                  os.path.join(sd, "final_report.json")):
            try:
                if os.path.exists(p):
                    os.remove(p)
            except Exception:
                pass

        return {"ok": True, "message": f"已选择 Shot {shot_idx} 的视频候选 #{req.candidate_index}"}

    elif req.select_type == "frame":
        if req.frame_type not in ("first_frame", "last_frame"):
            raise HTTPException(400, "frame_type 必须为 first_frame 或 last_frame")

        sel_path = os.path.join(sd, "frame_selection.json")
        sel = read_json(sel_path) or {}
        shot_key = str(shot_idx)
        if shot_key not in sel:
            sel[shot_key] = {}
        sel[shot_key][req.frame_type] = req.candidate_index
        write_json(sel_path, sel)

        cand_dir = os.path.join(shot_dir, f"{req.frame_type}_candidates")
        src = None
        for ext in (".png", ".jpg", ".jpeg"):
            p = os.path.join(cand_dir, f"candidate_{req.candidate_index}{ext}")
            if os.path.exists(p):
                src = p
                break
        if not src:
            src = _resolve_edit_history_candidate(shot_dir, req.frame_type, req.candidate_index)
        if not src:
            raise HTTPException(404, f"候选帧不存在: candidate_{req.candidate_index}")
        dst = os.path.join(shot_dir, f"{req.frame_type}.png")
        shutil.copy2(src, dst)

        vc_dir = os.path.join(shot_dir, "video_candidates")
        if os.path.isdir(vc_dir):
            shutil.rmtree(vc_dir, ignore_errors=True)
        for p in (os.path.join(shot_dir, "video.mp4"), os.path.join(shot_dir, "video_FAILED.txt")):
            try:
                if os.path.exists(p):
                    os.remove(p)
            except Exception:
                pass
        for p in (os.path.join(sd, "final_video.mp4"), os.path.join(sd, "final_video_report.json"),
                  os.path.join(sd, "final_report.json")):
            try:
                if os.path.exists(p):
                    os.remove(p)
            except Exception:
                pass

        return {"ok": True, "message": f"已选择 Shot {shot_idx} 的{req.frame_type}候选 #{req.candidate_index}，下游视频已清理"}

    raise HTTPException(400, "select_type 必须为 frame 或 video")


@router.get("/api/tasks/{tid}/subtasks/{sname}/active-regens")
async def api_get_active_regens(tid: str, sname: str):
    prefix = f"{tid}__{sname}__"
    with _active_regens_lock:
        items = [v for k, v in _active_regens.items() if k.startswith(prefix)]
    return items


@router.post("/api/tasks/{tid}/subtasks/{sname}/shots/{shot_idx}/regenerate")
async def api_regenerate_shot(tid: str, sname: str, shot_idx: int, req: RegenerateRequest):
    """单项重抽：不满意某个 Shot 单独重新生成帧图或视频"""
    sd = get_subtask_working_dir(tid, sname)
    shot_dir = os.path.join(sd, "shots", str(shot_idx))
    if not os.path.isdir(shot_dir):
        raise HTTPException(404, f"Shot {shot_idx} 不存在")

    config = load_subtask_config(sd)

    regen_key = f"{tid}__{sname}__shot{shot_idx}__{req.regen_type}"
    label_map = {"frame": "帧图", "video": "视频"}
    with _active_regens_lock:
        _active_regens[regen_key] = {
            "type": "shot", "shot_idx": shot_idx,
            "regen_type": req.regen_type,
            "label": f"Shot {shot_idx} {label_map.get(req.regen_type, '')}重抽中",
        }

    append_task_log(tid, f"[重抽] 开始重抽 Shot {shot_idx} {label_map.get(req.regen_type, req.regen_type)} (count={req.count})")
    try:
        if req.regen_type == "frame":
            from ..regen_helpers import regenerate_shot_frame_candidates, shot_requires_last_frame

            frame_types_to_regen = []
            if req.frame_type == "both" or req.frame_type is None:
                frame_types_to_regen.append("first_frame")
                desc_path = os.path.join(shot_dir, "shot_description.json")
                desc = read_json(desc_path) or {}
                if shot_requires_last_frame(desc):
                    frame_types_to_regen.append("last_frame")
            elif req.frame_type in ("first_frame", "last_frame"):
                frame_types_to_regen.append(req.frame_type)
            else:
                raise HTTPException(400, "frame_type 必须为 first_frame / last_frame / both")

            errors = []
            total_count = 0
            for ft in frame_types_to_regen:
                ft_label = "首帧" if ft == "first_frame" else "尾帧"
                append_task_log(tid, f"[重抽]   生成 Shot {shot_idx} {ft_label}...")
                try:
                    count, err = await asyncio.to_thread(
                        regenerate_shot_frame_candidates,
                        working_dir=sd,
                        shot_idx=shot_idx,
                        frame_type=ft,
                        target_count=req.count,
                        overwrite=req.overwrite,
                        config=config,
                    )
                    if err:
                        errors.append(f"{ft}: {err}")
                        append_task_log(tid, f"[重抽]   Shot {shot_idx} {ft_label} 失败: {err}")
                    else:
                        total_count += count
                        append_task_log(tid, f"[重抽]   Shot {shot_idx} {ft_label} 完成 ({count} 个候选)")
                except Exception as e:
                    errors.append(f"{ft}: {e}")
                    append_task_log(tid, f"[重抽]   Shot {shot_idx} {ft_label} 异常: {e}")

            label = "首尾帧" if len(frame_types_to_regen) > 1 else ("首帧" if frame_types_to_regen[0] == "first_frame" else "尾帧")
            if errors and not total_count:
                append_task_log(tid, f"[重抽] Shot {shot_idx} {label}重抽失败")
                return {"ok": False, "error": "; ".join(errors)}
            msg = f"Shot {shot_idx} {label}重抽完成，每帧 {req.count} 张候选"
            if errors:
                msg += f"（部分失败: {'; '.join(errors)}）"
            append_task_log(tid, f"[重抽] {msg}")
            return {"ok": True, "count": total_count, "message": msg}

        elif req.regen_type == "video":
            append_task_log(tid, f"[重抽]   生成 Shot {shot_idx} 视频...")
            try:
                from ..regen_helpers import regenerate_shot_video_candidates
                count, err = await asyncio.to_thread(
                    regenerate_shot_video_candidates,
                    working_dir=sd,
                    shot_idx=shot_idx,
                    add_count=req.count,
                    overwrite=req.overwrite,
                    target_count=req.count if req.overwrite else None,
                    config=config,
                )
                if err:
                    append_task_log(tid, f"[重抽] Shot {shot_idx} 视频重抽失败: {err}")
                    return {"ok": False, "error": err, "count": count}
                msg = f"Shot {shot_idx} 视频重抽完成，共 {count} 个候选"
                append_task_log(tid, f"[重抽] {msg}")
                return {"ok": True, "count": count, "message": msg}
            except Exception as e:
                append_task_log(tid, f"[重抽] Shot {shot_idx} 视频重抽异常: {e}")
                raise HTTPException(500, f"视频重抽失败: {e}")

        raise HTTPException(400, "regen_type 必须为 frame 或 video")
    finally:
        with _active_regens_lock:
            _active_regens.pop(regen_key, None)


@router.post("/api/tasks/{tid}/subtasks/{sname}/regenerate-final-video")
async def api_regenerate_final_video(tid: str, sname: str):
    """根据当前选择的候选重新拼接最终视频"""
    sd = get_subtask_working_dir(tid, sname)
    regen_key = f"{tid}__{sname}__final_video"
    with _active_regens_lock:
        _active_regens[regen_key] = {
            "type": "final_video",
            "label": "最终视频拼接中",
        }
    append_task_log(tid, "[重抽] 开始重新拼接最终视频")
    try:
        from ..regen_helpers import load_selection_map, regenerate_final_video
        sel = load_selection_map(sd)
        result = await asyncio.to_thread(regenerate_final_video, sd, sel, strict=False)
        append_task_log(tid, f"[重抽] 最终视频拼接完成: {result}")
        return {"ok": True, "result": str(result)}
    except Exception as e:
        append_task_log(tid, f"[重抽] 最终视频拼接失败: {e}")
        raise HTTPException(500, f"最终视频重拼失败: {e}")
    finally:
        with _active_regens_lock:
            _active_regens.pop(regen_key, None)


@router.post("/api/tasks/{tid}/subtasks/{sname}/characters/{char_name}/regenerate")
async def api_regenerate_character_portrait(tid: str, sname: str, char_name: str,
                                            req: CharacterRegenRequest):
    """重抽某个角色的三视图肖像（以三视图组为单位）"""
    sd = get_subtask_working_dir(tid, sname)
    config = load_subtask_config(sd)

    style_path = os.path.join(sd, "style.txt")
    style = "动漫风格"
    if os.path.isfile(style_path):
        with open(style_path, "r", encoding="utf-8") as f:
            style = f.read().strip() or style

    from ..regen_helpers import (
        regenerate_character_portrait_candidate_group,
        resolve_character_portrait_dir_name,
    )

    characters_path = os.path.join(sd, "characters.json")
    chars_data = read_json(characters_path) or []
    char_idx = None
    for c in chars_data:
        if c.get("identifier_in_scene") == char_name:
            char_idx = c.get("idx")
            break

    if req.overwrite:
        portrait_dir_name = resolve_character_portrait_dir_name(sd, char_idx, char_name)
        if portrait_dir_name:
            character_dir = os.path.join(sd, "character_portraits", portrait_dir_name)
            for view_key in ("front", "side", "back"):
                cand_dir = os.path.join(character_dir, f"{view_key}_candidates")
                if os.path.isdir(cand_dir):
                    try:
                        shutil.rmtree(cand_dir)
                    except Exception:
                        pass
                os.makedirs(cand_dir, exist_ok=True)

    regen_key = f"{tid}__{sname}__char__{char_name}"
    with _active_regens_lock:
        _active_regens[regen_key] = {
            "type": "character", "char_name": char_name,
            "label": f"角色 {char_name} 三视图重抽中",
        }

    append_task_log(tid, f"[重抽] 开始重抽角色 {char_name} 三视图 (count={req.count}, 按组生成)")
    try:
        errors = []
        for candidate_id in range(req.count):
            append_task_log(tid, f"[重抽]   生成 {char_name} 第 {candidate_id} 组三视图 (front→side→back)...")
            try:
                _, err = await asyncio.to_thread(
                    regenerate_character_portrait_candidate_group,
                    working_dir=sd,
                    identifier_in_scene=char_name,
                    character_idx=char_idx,
                    candidate_id=candidate_id,
                    style=style,
                    config=config,
                )
                if err:
                    errors.append(f"组{candidate_id}: {err}")
                    append_task_log(tid, f"[重抽]   {char_name} 第 {candidate_id} 组失败: {err}")
                else:
                    append_task_log(tid, f"[重抽]   {char_name} 第 {candidate_id} 组完成")
            except Exception as e:
                tb = traceback.format_exc()
                logging.error("regenerate_character_portrait error group=%d: %s\n%s", candidate_id, e, tb)
                errors.append(f"组{candidate_id}: {e}")
                append_task_log(tid, f"[重抽]   {char_name} 第 {candidate_id} 组异常: {e}")

        invalidate_downstream_for_character(sd, char_name, char_idx)

        if errors and len(errors) == req.count:
            append_task_log(tid, f"[重抽] 角色 {char_name} 三视图重抽全部失败")
            return {"ok": False, "error": "; ".join(errors)}
        msg = f"角色 {char_name} 三视图重抽完成（{req.count} 组）" + (f"（部分失败: {'; '.join(errors)}）" if errors else "")
        append_task_log(tid, f"[重抽] {msg}")
        return {"ok": True, "message": msg}
    finally:
        with _active_regens_lock:
            _active_regens.pop(regen_key, None)


@router.post("/api/tasks/{tid}/subtasks/{sname}/characters/{char_name}/select")
async def api_select_character_portrait(tid: str, sname: str, char_name: str,
                                        req: CharacterSelectRequest):
    """选择角色肖像候选（按三视图组）"""
    sd = get_subtask_working_dir(tid, sname)

    characters_path = os.path.join(sd, "characters.json")
    chars_data = read_json(characters_path) or []
    char_idx = None
    for c in chars_data:
        if c.get("identifier_in_scene") == char_name:
            char_idx = c.get("idx")
            break

    from ..regen_helpers import resolve_character_portrait_dir_name

    portrait_dir_name = resolve_character_portrait_dir_name(sd, char_idx, char_name)
    if not portrait_dir_name:
        raise HTTPException(404, f"角色肖像目录不存在: {char_name}")
    character_dir = os.path.join(sd, "character_portraits", portrait_dir_name)
    if not os.path.isdir(character_dir):
        raise HTTPException(404, f"角色肖像目录不存在: {portrait_dir_name}")

    ci = req.candidate_index
    registry_path = os.path.join(sd, "character_portraits_registry.json")
    reg = read_json(registry_path) or {}
    if char_name not in reg:
        reg[char_name] = {}

    for view_key in ("front", "side", "back"):
        cand_dir = os.path.join(character_dir, f"{view_key}_candidates")
        src = None
        for ext in (".png", ".jpg", ".jpeg"):
            p = os.path.join(cand_dir, f"candidate_{ci}{ext}")
            if os.path.exists(p):
                src = p
                break
        if not src:
            raise HTTPException(404, f"候选组 #{ci} 的 {view_key} 视图不存在")
        dst = os.path.join(character_dir, f"{view_key}.png")
        shutil.copy2(src, dst)
        if view_key not in reg[char_name]:
            reg[char_name][view_key] = {}
        reg[char_name][view_key]["path"] = dst

    try:
        write_json(registry_path, reg)
    except Exception:
        pass

    sel_path = os.path.join(sd, "character_portrait_selection.json")
    try:
        sel = read_json(sel_path) or {}
        if portrait_dir_name not in sel:
            sel[portrait_dir_name] = {}
        for vk in ("front", "side", "back"):
            sel[portrait_dir_name][vk] = ci
        write_json(sel_path, sel)
    except Exception:
        pass

    return {
        "ok": True,
        "message": f"已选择 {char_name} 三视图组 #{ci}",
    }
