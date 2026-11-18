"""API routes for subtask management, custom subtasks, HITL, judger config, and export."""

import asyncio
import json
import logging
import os
import re
import signal
import shutil
import traceback
from datetime import datetime

import yaml
from fastapi import APIRouter, HTTPException, Request

from ..config import COMP_DIR, child_path, component_file, is_safe_name
from ..helpers import (
    append_task_log,
    find_batch_dir,
    is_alive,
    is_hidden_batch_entry,
    load_meta,
    log_path,
    meta_path,
    read_json,
    refresh_status,
    subtask_effective_state,
    task_config_dir,
    write_json,
)
from ..models import CustomSubtaskRequest, SharedSubtaskRequest, UpdateJudgerRequest
from ..progress import scan_subtask_progress, detect_advanced_mode as _detect_subtask_advanced_mode
from ..state import get_task_lock
from ..task_runner import (
    HITL_STAGE_ORDER,
    launch_custom_subtask,
    launch_subtask_run,
    swap_judger_config,
)
from dramachain_agent.reuse import copy_reuse_artifacts

router = APIRouter()


def _subtask_dir(bd: str, sname: str) -> str:
    """``bd/sname`` for a subtask name from the request; 400 unless it names an entry inside ``bd``."""
    return child_path(bd, sname, "子任务名称")


@router.get("/api/tasks/{tid}/subtasks")
async def api_list_subtasks(tid: str):
    meta = refresh_status(load_meta(tid))

    bd = meta.get("batch_dir")
    if not bd or not os.path.isdir(bd):
        return []

    subs = []
    for entry in sorted(os.listdir(bd)):
        sd = os.path.join(bd, entry)
        if not os.path.isdir(sd) or is_hidden_batch_entry(entry):
            continue
        is_shared = entry.startswith("_shared__")
        st = read_json(os.path.join(sd, ".pipeline_run_state.json")) or {}
        avail = {
            "characters": os.path.exists(os.path.join(sd, "characters.json")),
            "portraits": os.path.isdir(os.path.join(sd, "character_portraits")),
            "storyboard": os.path.exists(os.path.join(sd, "storyboard.json")),
            "camera_tree": os.path.exists(os.path.join(sd, "camera_tree.json")),
            "shots": os.path.isdir(os.path.join(sd, "shots")),
            "final_video": os.path.exists(os.path.join(sd, "final_video.mp4")),
            # multiref / grid 共用：key_elements_registry.json + key_elements/ 全套图
            # 是否就绪。grid 路线下 registry 仅含场景；multiref 含场景 + 道具。
            # 复用 characters 档时除了角色肖像还要把这套带过去。
            "key_elements": (
                os.path.exists(os.path.join(sd, "key_elements_registry.json"))
                and os.path.isdir(os.path.join(sd, "key_elements"))
            ),
        }
        sub_log = os.path.join(sd, "run.log")
        log_file = sub_log if os.path.isfile(sub_log) else None
        progress = scan_subtask_progress(sd, log_file=log_file)
        effective_state = subtask_effective_state(sd)
        sub_item: dict = {
            "name": entry,
            "is_shared": is_shared,
            "state": effective_state,
            "completed_stage": st.get("completed_stage"),
            "stopped_early": st.get("stopped_early", False),
            "started_at": st.get("started_at"),
            "ended_at": st.get("ended_at"),
            "error": st.get("error"),
            "available": avail,
            "progress": progress,
        }
        sub_cfg = read_json(os.path.join(sd, "_subtask_config.json"))
        if sub_cfg:
            sub_item["custom_config"] = sub_cfg
        subs.append(sub_item)
    return subs


@router.post("/api/tasks/{tid}/subtasks/{sname}/assemble-report")
async def api_assemble_report(tid: str, sname: str):
    """手动触发组装 final_report.json（仅本地，不上传）"""
    meta = load_meta(tid)
    bd = meta.get("batch_dir") or find_batch_dir(tid, meta)
    if not bd:
        raise HTTPException(404, "找不到任务工作目录")
    sd = _subtask_dir(bd, sname)
    if not os.path.isdir(sd):
        raise HTTPException(404, f"子任务目录不存在: {sname}")

    append_task_log(tid, f"[报告] 开始组装报告 ({sname})")
    try:
        from dramachain_agent.tools.export_report import assemble_report
        report_path = await asyncio.to_thread(assemble_report, sd)
        append_task_log(tid, f"[报告] 组装完成: {report_path}")
        return {"ok": True, "report_path": str(report_path)}
    except Exception as e:
        logging.error("assemble_report failed: %s", traceback.format_exc())
        append_task_log(tid, f"[报告] 组装失败: {e}")
        raise HTTPException(500, f"组装报告失败: {e}")


@router.post("/api/tasks/{tid}/subtasks/{sname}/export")
async def api_export_subtask(tid: str, sname: str):
    """手动触发上传对象存储（若 final_report.json 不存在则先组装）"""
    meta = load_meta(tid)
    bd = meta.get("batch_dir") or find_batch_dir(tid, meta)
    if not bd:
        raise HTTPException(404, "找不到任务工作目录")
    sd = _subtask_dir(bd, sname)
    if not os.path.isdir(sd):
        raise HTTPException(404, f"子任务目录不存在: {sname}")

    from dramachain_agent.utils.object_storage import storage_enabled

    if not storage_enabled():
        if not os.path.isfile(os.path.join(sd, "final_report.json")):
            try:
                from dramachain_agent.tools.export_report import assemble_report
                await asyncio.to_thread(assemble_report, sd)
            except Exception as e:
                logging.error("assemble_report failed: %s", traceback.format_exc())
                raise HTTPException(500, f"组装报告失败: {e}")
        append_task_log(tid, f"[导出] 未配置对象存储，报告仅保存在本地 ({sname})")
        raise HTTPException(400, "未配置对象存储（configs/global.yaml → storage），报告已保存在本地")

    append_task_log(tid, f"[导出] 开始上传对象存储 ({sname})")
    try:
        from dramachain_agent.tools.export_report import upload_report
        report_path = await asyncio.to_thread(upload_report, sd)
        append_task_log(tid, f"[导出] 上传完成: {report_path}")
        return {"ok": True, "report_path": str(report_path)}
    except Exception as e:
        logging.error("upload_report failed: %s", traceback.format_exc())
        append_task_log(tid, f"[导出] 上传失败: {e}")
        raise HTTPException(500, f"上传对象存储失败: {e}")


@router.post("/api/tasks/{tid}/subtasks/{sname}/rerun")
async def api_rerun_subtask(tid: str, sname: str):
    """单个子任务原地重跑：清空该子任务中间产物后重新执行"""
    lock = await get_task_lock(tid)
    async with lock:
        meta = refresh_status(load_meta(tid))
        if meta.get("pipeline_type") == "custom":
            raise HTTPException(400, "自定义模式请使用 custom-rerun 接口")
        updated = launch_subtask_run(meta, sname, clean=True)
    return {"task_id": tid, "sub": sname, "status": updated["status"]}


@router.post("/api/tasks/{tid}/subtasks/{sname}/resume")
async def api_resume_subtask(tid: str, sname: str):
    """单个子任务断点续跑"""
    lock = await get_task_lock(tid)
    async with lock:
        meta = refresh_status(load_meta(tid))
        if meta.get("pipeline_type") == "custom":
            raise HTTPException(400, "自定义模式请使用 start 接口")
        updated = launch_subtask_run(meta, sname, clean=False)
    return {"task_id": tid, "sub": sname, "status": updated["status"]}


@router.post("/api/tasks/{tid}/add-subtask")
async def api_add_subtask(tid: str, request: Request):
    """向任务添加一个新的子任务配置（支持 custom 和 shared 模式）"""
    lock = await get_task_lock(tid)
    async with lock:
        meta = refresh_status(load_meta(tid))
        pipeline_type = meta.get("pipeline_type", "custom")
        if pipeline_type not in ("custom", "shared"):
            raise HTTPException(400, "仅自定义模式或共享批量模式任务支持添加子任务")

        body = await request.json()
        if pipeline_type == "shared":
            try:
                req = SharedSubtaskRequest(**body)
            except Exception as e:
                raise HTTPException(422, f"请求参数校验失败: {e}")
            return await _add_shared_subtask(tid, meta, req)

        try:
            req = CustomSubtaskRequest(**body)
        except Exception as e:
            raise HTTPException(422, f"请求参数校验失败: {e}")

        bd = meta.get("batch_dir")
        if not bd or not os.path.isdir(bd):
            raise HTTPException(404, "任务工作目录不存在")

        safe_name = re.sub(r'[^\w\u4e00-\u9fff.-]', '_', req.subtask_name)
        if not is_safe_name(safe_name):
            raise HTTPException(400, "子任务名称无效")
        sd = _subtask_dir(bd, safe_name)
        if os.path.exists(sd):
            raise HTTPException(400, f"子任务已存在: {safe_name}")
        src_sd = _subtask_dir(bd, req.share_from) if req.share_from else None

        dataset_path = os.path.join(task_config_dir(tid, meta), "script_dataset.json")
        scripts = read_json(dataset_path) or []
        script_text = ""
        for s in scripts:
            if s.get("id") == req.script_id:
                script_text = s.get("script", "")
                break
        if not script_text:
            raise HTTPException(404, f"剧本 {req.script_id} 不存在或内容为空")

        from dramachain_agent.batch import assemble_config, apply_candidate_overrides, save_config

        judger_file = None
        effective_sm = req.selection_mode
        if effective_sm in ("auto_fixed", "auto_adaptive"):
            judger_file = req.judger
            component_file("judger", judger_file)
        for comp_type, name in (("llm", req.llm), ("image", req.image), ("video", req.video)):
            component_file(comp_type, name)

        try:
            config = assemble_config(req.llm, req.image, req.video, judger_file=judger_file)
        except FileNotFoundError as e:
            raise HTTPException(400, str(e))

        if effective_sm == "auto_adaptive":
            cand_overrides = {
                "character_candidate_count": 1,
                "frame_candidate_count": 1,
                "video_candidate_count": 1,
            }
        else:
            cand_overrides = {
                "character_candidate_count": req.character_candidate_count,
                "frame_candidate_count": req.frame_candidate_count,
                "video_candidate_count": req.video_candidate_count,
            }
        apply_candidate_overrides(config, cand_overrides)

        if effective_sm == "random":
            config["selection_mode"] = "random"
        if effective_sm in ("auto_fixed", "auto_adaptive"):
            config["selection_mode"] = effective_sm
            config["judger_score_threshold"] = req.judger_score_threshold
            config["max_judger_iterations"] = req.max_judger_iterations
            config["judger_retry_candidates"] = req.judger_retry_candidates
            for _sf in ("max_portrait_iterations", "max_frame_iterations", "max_video_iterations"):
                _sv = getattr(req, _sf, None)
                if _sv is not None:
                    config[_sf] = _sv
        if effective_sm == "hitl":
            config["stop_after_stage"] = "characters"
        elif req.stop_after_stage:
            config["stop_after_stage"] = req.stop_after_stage
        if req.adaptive_duration:
            config["adaptive_duration"] = True
        if req.duration_aware_storyboard:
            config["duration_aware_storyboard"] = True
        if req.export:
            config["export"] = True
        if not req.generate_report:
            config["generate_report"] = False

        # ── 高级视频模式块注入（与 tasks.py 主任务创建对齐）──
        # smartref 优先，互斥关闭 multiref / composite_grid；显式落盘 enabled 字段，
        # 避免 pipeline init_from_config 把缺失的 composite_grid 块当作 enabled=True。
        _sr_on = bool(getattr(req, "smartref_enabled", False))
        _mr_on = bool(getattr(req, "multiref_enabled", False)) and not _sr_on
        _cg_on = bool(getattr(req, "composite_grid_enabled", False)) and not _sr_on and not _mr_on
        config["smartref"] = {"enabled": _sr_on}
        config["multiref"] = {"enabled": _mr_on}
        if _cg_on:
            config["composite_grid"] = {
                "enabled": True,
                "strategy": (getattr(req, "multi_panel_strategy", "grid2v") or "grid2v").strip().lower(),
            }
        else:
            config["composite_grid"] = {"enabled": False}

        os.makedirs(sd, exist_ok=True)
        config["working_dir"] = sd
        save_config(config, os.path.join(sd, ".temp_config.yaml"))

        style = req.style
        language = getattr(req, "language", "") or ""
        requirement = req.requirement
        for fname, content in [("script.txt", script_text), ("style.txt", style),
                               ("user_requirement.txt", requirement), ("language.txt", language)]:
            with open(os.path.join(sd, fname), "w", encoding="utf-8") as f:
                f.write(content)

        subtask_meta = {
            "subtask_name": safe_name,
            "script_id": req.script_id,
            "llm": req.llm,
            "image": req.image,
            "video": req.video,
            "style": style,
            "language": language,
            "requirement": requirement,
            "selection_mode": effective_sm,
            "character_candidate_count": cand_overrides["character_candidate_count"],
            "frame_candidate_count": cand_overrides["frame_candidate_count"],
            "video_candidate_count": cand_overrides["video_candidate_count"],
            "adaptive_duration": req.adaptive_duration,
            "duration_aware_storyboard": req.duration_aware_storyboard,
            # 高级视频模式（standard / grid / multiref 三选一）持久化到 _subtask_config.json，
            # 让前端 detail.js 在渲染 reuse / share / HITL 弹窗时按当前模式切换文案。
            "composite_grid_enabled": _cg_on,
            "multiref_enabled": _mr_on,
            "smartref_enabled": _sr_on,
            "multi_panel_strategy": getattr(req, "multi_panel_strategy", "grid2v"),
            "export": req.export,
            "generate_report": req.generate_report,
            "share_from": req.share_from,
            "share_stage": req.share_stage,
            "stop_after_stage": config.get("stop_after_stage"),
            "judger": judger_file,
            "judger_score_threshold": req.judger_score_threshold if effective_sm == "auto_adaptive" else None,
            "max_judger_iterations": req.max_judger_iterations if effective_sm == "auto_adaptive" else None,
            "max_portrait_iterations": getattr(req, 'max_portrait_iterations', None) if effective_sm == "auto_adaptive" else None,
            "max_frame_iterations": getattr(req, 'max_frame_iterations', None) if effective_sm == "auto_adaptive" else None,
            "max_video_iterations": getattr(req, 'max_video_iterations', None) if effective_sm == "auto_adaptive" else None,
            "judger_retry_candidates": req.judger_retry_candidates if effective_sm == "auto_adaptive" else None,
        }
        write_json(os.path.join(sd, "_subtask_config.json"), subtask_meta)

        write_json(os.path.join(sd, ".pipeline_run_state.json"), {
            "state": "pending",
            "started_at": None,
            "ended_at": None,
            "error": None,
        })

        if req.share_from:
            if os.path.isdir(src_sd):
                stage = req.share_stage or "frames"
                # ── 高级模式复用兼容性校验（smartref 特例）──
                # 新任务模式（smartref 优先）
                _new_mode = "smartref" if _sr_on else ("multiref" if _mr_on else ("grid" if _cg_on else "standard"))
                _src_mode = _detect_subtask_advanced_mode(src_sd)
                _family = {"multiref", "smartref"}
                if _src_mode != _new_mode:
                    if _src_mode in _family and _new_mode in _family:
                        # frames/videos/llm_text 都带 storyboard + camera_tree（分镜设计）。
                        # multiref2v 的 camera_tree 是 infer_tree=False 退化树（无父子边、
                        # 无 shot_inheritance.json），与 smartref2v 的真实继承拓扑不互通，
                        # 故跨家族复用从 frames 档起即拦截，仅 characters（角色图+元素图）放行。
                        if stage in ("llm_text", "frames", "videos"):
                            raise HTTPException(
                                400,
                                f"「分镜设计(摄像机树)/视频」复用仅支持同模式（{_new_mode}→{_new_mode}）；"
                                f"复用源是 {_src_mode}：multiref2v 无真实摄像机树/继承拓扑，"
                                "其分镜设计与视频产物无法跨模式复用。"
                                "如需跨 multiref/smartref 复用，请把复用阶段改为「角色图 + 元素图」。",
                            )
                        # 「角色图 + 元素图」(characters)：smartref ↔ multiref 家族互通，放行
                    else:
                        raise HTTPException(
                            400,
                            f"复用源（{_src_mode}）与新子任务模式（{_new_mode}）不兼容，无法复用产物。",
                        )
                copy_reuse_artifacts(src_sd, sd, reuse_stage=stage)

    return {"task_id": tid, "subtask": safe_name, "status": "pending"}


async def _add_shared_subtask(tid: str, meta: dict, req: "SharedSubtaskRequest"):
    """shared 模式下向已完成任务追加新子任务变体，复用共享阶段产物。"""
    from dramachain_agent.shared_batch import (
        copy_llm_artifacts,
        copy_llm_image_artifacts,
        _fix_paths_after_copy,
        determine_split_point,
    )
    from dramachain_agent.batch import assemble_config, apply_candidate_overrides, save_config

    # 校验：禁止 hitl 模式
    if req.selection_mode == "hitl":
        raise HTTPException(400, "HITL 模式需要从角色生成阶段开始，不支持共享子任务")

    bd = meta.get("batch_dir")
    if not bd or not os.path.isdir(bd):
        raise HTTPException(404, "任务工作目录不存在")

    # 读取 _batch_meta.json
    batch_meta_path = os.path.join(bd, "_batch_meta.json")
    if not os.path.isfile(batch_meta_path):
        raise HTTPException(400, "找不到批量元信息文件 _batch_meta.json，无法添加子任务")
    with open(batch_meta_path, "r", encoding="utf-8") as f:
        import json as _json
        batch_meta = _json.load(f)

    # 确定 split_point
    split_point = batch_meta.get("split_point")
    if not split_point:
        split_point = determine_split_point(
            batch_meta.get("llm_list", []),
            batch_meta.get("image_list", []),
            batch_meta.get("video_list", []),
        )

    # 确定 script_id 和共享目录
    scripts = batch_meta.get("scripts", [])  # list of [script_id, script_text]
    if len(scripts) > 1:
        if not req.script_id:
            raise HTTPException(400, "该任务包含多个剧本，请在请求中指定 script_id")
        script_id = req.script_id
    else:
        script_id = scripts[0][0] if scripts else req.script_id
        if not script_id:
            raise HTTPException(400, "无法确定剧本 ID")

    shared_dir = child_path(bd, f"_shared__{script_id}", "剧本 ID")
    fallback_from_branch = False
    if not os.path.isdir(shared_dir):
        # When split_point == "all" (single combo), no _shared__ dir was created.
        # Fall back to using a completed branch directory as the artifact source.
        if split_point == "all":
            branch_source = None
            for entry in sorted(os.listdir(bd)):
                full = os.path.join(bd, entry)
                if (
                    not entry.startswith("_")
                    and os.path.isdir(full)
                    and entry.endswith(f"__{script_id}")
                    and os.path.isfile(os.path.join(full, "characters.json"))
                ):
                    branch_source = full
                    break
            if branch_source:
                shared_dir = branch_source
                fallback_from_branch = True
            else:
                raise HTTPException(400, f"共享阶段产物不存在且未找到可复用的已完成分支目录（script_id={script_id}），无法添加子任务。")
        else:
            raise HTTPException(400, f"共享阶段产物不存在（目录 _shared__{script_id} 未找到），无法添加子任务。可能共享产物已被清理（keep_shared=false）。")

    # 校验子任务名称
    safe_name = re.sub(r'[^\w\u4e00-\u9fff.-]', '_', req.subtask_name)
    if not is_safe_name(safe_name):
        raise HTTPException(400, "子任务名称无效")
    sd = _subtask_dir(bd, safe_name)
    if os.path.exists(sd):
        raise HTTPException(400, f"子任务已存在: {safe_name}")

    # ── Reuse validation ──
    reuse_from = req.reuse_from
    reuse_stage = req.reuse_stage
    reuse_source_dir = None
    if reuse_from:
        reuse_source_dir = _subtask_dir(bd, reuse_from)
        if not os.path.isdir(reuse_source_dir):
            raise HTTPException(400, f"复用源子任务目录不存在: {reuse_from}")
        if not reuse_stage or reuse_stage not in ("llm_text", "characters", "frames"):
            raise HTTPException(400, f"复用截止环节无效: {reuse_stage}，仅支持 llm_text / characters / frames")
        # Validate source subtask state is success — 按 reuse_stage 分级放宽 partial_success
        # (源仅 video 阶段有失败但 LLM/角色/帧产物完整时，llm_text/characters/frames
        #  这三档都不依赖 video.mp4，应允许复用。)
        src_state = read_json(os.path.join(reuse_source_dir, ".pipeline_run_state.json")) or {}
        src_state_val = src_state.get("state")
        src_eff = None
        if src_state_val != "success":
            from ..helpers import subtask_effective_state as _eff_state
            src_eff = _eff_state(reuse_source_dir)
        is_acceptable = src_state_val == "success" or src_eff == "success"
        if not is_acceptable and src_state_val == "partial_success":
            shot_fails = src_state.get("shot_failures") or []
            if reuse_stage in ("llm_text", "characters"):
                is_acceptable = True
            elif reuse_stage == "frames":
                has_frame_fail = any("frame_FAILED.txt" in f for f in shot_fails)
                if not has_frame_fail:
                    is_acceptable = True
        if not is_acceptable:
            raise HTTPException(400, f"复用源子任务 {reuse_from} 未完成（state={src_state_val}），无法复用")
        # Validate stop_after_stage does not conflict with reuse_stage
        if req.stop_after_stage:
            stage_order = ["llm_text", "characters", "frames", "videos"]
            reuse_idx = stage_order.index(reuse_stage) if reuse_stage in stage_order else -1
            stop_idx = stage_order.index(req.stop_after_stage) if req.stop_after_stage in stage_order else -1
            if stop_idx >= 0 and reuse_idx >= 0 and stop_idx <= reuse_idx:
                raise HTTPException(400, f"截止阶段 {req.stop_after_stage} 不能早于或等于复用截止环节 {reuse_stage}")

    # 确定 llm/image 组件（从 batch_meta 继承）
    llm_file = batch_meta.get("llm_list", [""])[0]
    if reuse_from and reuse_stage == "frames":
        # Reuse up to frames: image must match source subtask's image
        src_cfg = read_json(os.path.join(reuse_source_dir, "_subtask_config.json")) or {}
        image_file = src_cfg.get("image") or batch_meta.get("image_list", [""])[0]
    elif reuse_from and reuse_stage == "characters":
        # Reuse up to characters: user can freely choose image
        image_file = req.image or batch_meta.get("image_list", [""])[0]
    elif reuse_from and reuse_stage == "llm_text":
        # Reuse only LLM text: user can freely choose image (no portraits/frames reused)
        image_file = req.image or batch_meta.get("image_list", [""])[0]
    elif split_point == "llm":
        # split_point=llm：image 可由用户指定，否则继承
        image_file = req.image or batch_meta.get("image_list", [""])[0]
    else:
        # split_point=llm_image / all：image 已在共享阶段生成，继承
        image_file = batch_meta.get("image_list", [""])[0]
    video_file = req.video

    # 校验组件文件存在（请求里给的名字只能是 configs/components/ 下的文件名）
    component_file("video", video_file)
    if req.image:
        component_file("image", req.image)
    judger_file = None
    if req.selection_mode in ("auto_fixed", "auto_adaptive"):
        judger_file = req.judger
        component_file("judger", judger_file)
    try:
        config = assemble_config(llm_file, image_file, video_file, judger_file=judger_file)
    except FileNotFoundError as e:
        raise HTTPException(400, str(e))

    # 应用候选数覆盖
    cand_overrides = {
        "character_candidate_count": 1,
        "frame_candidate_count": req.frame_candidate_count,
        "video_candidate_count": req.video_candidate_count,
    }
    apply_candidate_overrides(config, cand_overrides)

    # 应用其他配置
    if req.selection_mode == "random":
        config["selection_mode"] = "random"
    elif req.selection_mode in ("auto_fixed", "auto_adaptive"):
        config["selection_mode"] = req.selection_mode
        config["judger_score_threshold"] = req.judger_score_threshold
        config["max_judger_iterations"] = req.max_judger_iterations
        config["judger_retry_candidates"] = req.judger_retry_candidates
        for _sf in ("max_portrait_iterations", "max_frame_iterations", "max_video_iterations"):
            _sv = getattr(req, _sf, None)
            if _sv is not None:
                config[_sf] = _sv
    if req.stop_after_stage:
        config["stop_after_stage"] = req.stop_after_stage
    if req.adaptive_duration:
        config["adaptive_duration"] = True
    if req.duration_aware_storyboard:
        config["duration_aware_storyboard"] = True
    if req.export:
        config["export"] = True
    if not req.generate_report:
        config["generate_report"] = False

    # 创建子任务目录
    os.makedirs(sd, exist_ok=True)
    config["working_dir"] = sd
    save_config(config, os.path.join(sd, ".temp_config.yaml"))

    # 复制产物：根据是否有复用源决定复制策略
    if reuse_from and reuse_source_dir:
        # ── Reuse mode: copy artifacts from source subtask ──
        from dramachain_agent.reuse import _fix_reuse_paths
        if reuse_stage == "llm_text":
            # Reuse only LLM text artifacts (no portraits, no frames, no videos)
            # copy_reuse_artifacts handles _fix_reuse_paths internally for llm_text
            copy_reuse_artifacts(reuse_source_dir, sd, reuse_stage="llm_text")
        elif reuse_stage == "characters":
            if split_point == "llm":
                # First copy LLM artifacts from shared dir, then character portraits + key_elements from source
                copy_llm_artifacts(shared_dir, sd)
                # Supplement with character_portraits from source subtask
                src_portraits = os.path.join(reuse_source_dir, "character_portraits")
                if os.path.isdir(src_portraits):
                    dst_portraits = os.path.join(sd, "character_portraits")
                    if os.path.exists(dst_portraits):
                        shutil.rmtree(dst_portraits)
                    shutil.copytree(src_portraits, dst_portraits)
                # 同步带过去 key_elements/（multiref 的 scenes + props，grid 的 scenes-only）
                # 与 character_portraits 一样属于"characters 阶段"产出，缺它会让新子任务
                # 重新调 KeyElementImageGenerator 生场景/道具图。
                src_key_elements = os.path.join(reuse_source_dir, "key_elements")
                if os.path.isdir(src_key_elements):
                    dst_key_elements = os.path.join(sd, "key_elements")
                    if os.path.exists(dst_key_elements):
                        shutil.rmtree(dst_key_elements)
                    shutil.copytree(src_key_elements, dst_key_elements)
                # key_elements_registry.json 也要从 source 取（覆盖 copy_llm_artifacts
                # 写入的 stripped 版 — source 版含完整 image_paths，能被 _extract_key_elements
                # 完整性校验直接复用，省掉 LLM 抽取 + 图像生成）。
                src_ke_reg = os.path.join(reuse_source_dir, "key_elements_registry.json")
                if os.path.isfile(src_ke_reg):
                    shutil.copy2(src_ke_reg, os.path.join(sd, "key_elements_registry.json"))
                # Fix paths: LLM artifacts may reference shared_dir, portraits/key_elements reference source
                _fix_reuse_paths(sd, shared_dir)
                _fix_reuse_paths(sd, reuse_source_dir)
            else:
                # split_point=llm_image or all: first copy LLM artifacts (storyboard, camera_tree,
                # shot_descriptions) from shared dir, then overlay character portraits from source
                copy_llm_artifacts(shared_dir, sd)
                # Now copy character portraits from source subtask (overwriting shared dir's)
                copy_reuse_artifacts(reuse_source_dir, sd, reuse_stage="characters")
                # Fix paths from both shared_dir and source
                _fix_reuse_paths(sd, shared_dir)
        elif reuse_stage == "frames":
            # Copy characters + frames from source subtask
            # copy_reuse_artifacts handles _fix_reuse_paths internally
            copy_reuse_artifacts(reuse_source_dir, sd, reuse_stage="frames")
    else:
        # ── Default mode: copy from shared directory ──
        if split_point == "llm":
            copy_llm_artifacts(shared_dir, sd)
        elif split_point in ("llm_image", "all"):
            # For "all": the branch dir contains full LLM+Image artifacts, copy them
            copy_llm_image_artifacts(shared_dir, sd)
            _fix_paths_after_copy(sd, shared_dir)

    # 写入文本文件（从共享目录继承）
    for fname in ("script.txt", "style.txt", "user_requirement.txt"):
        src = os.path.join(shared_dir, fname)
        dst = os.path.join(sd, fname)
        if os.path.isfile(src) and not os.path.exists(dst):
            shutil.copy2(src, dst)

    # 写入子任务配置
    subtask_meta = {
        "subtask_name": safe_name,
        "script_id": script_id,
        "llm": llm_file,
        "image": image_file,
        "video": video_file,
        "selection_mode": req.selection_mode,
        "frame_candidate_count": req.frame_candidate_count,
        "video_candidate_count": req.video_candidate_count,
        "adaptive_duration": req.adaptive_duration,
        "duration_aware_storyboard": req.duration_aware_storyboard,
        # 高级视频模式持久化（与 add-custom 子任务保持一致），支撑前端 UI 文案切换。
        "composite_grid_enabled": getattr(req, "composite_grid_enabled", False),
        "multiref_enabled": getattr(req, "multiref_enabled", False),
        "multi_panel_strategy": getattr(req, "multi_panel_strategy", "grid2v"),
        "export": req.export,
        "generate_report": req.generate_report,
        "stop_after_stage": req.stop_after_stage,
        "judger": judger_file,
        "judger_score_threshold": req.judger_score_threshold if req.selection_mode in ("auto_fixed", "auto_adaptive") else None,
        "max_judger_iterations": req.max_judger_iterations if req.selection_mode in ("auto_fixed", "auto_adaptive") else None,
        "max_portrait_iterations": getattr(req, 'max_portrait_iterations', None) if req.selection_mode in ("auto_fixed", "auto_adaptive") else None,
        "max_frame_iterations": getattr(req, 'max_frame_iterations', None) if req.selection_mode in ("auto_fixed", "auto_adaptive") else None,
        "max_video_iterations": getattr(req, 'max_video_iterations', None) if req.selection_mode in ("auto_fixed", "auto_adaptive") else None,
        "judger_retry_candidates": req.judger_retry_candidates if req.selection_mode in ("auto_fixed", "auto_adaptive") else None,
        "shared_from": os.path.basename(shared_dir) if fallback_from_branch else f"_shared__{script_id}",
        "split_point": split_point,
        "fallback_from_branch": fallback_from_branch,
        "reuse_from": reuse_from,
        "reuse_stage": reuse_stage,
    }
    write_json(os.path.join(sd, "_subtask_config.json"), subtask_meta)

    # 写入 pending 状态
    write_json(os.path.join(sd, ".pipeline_run_state.json"), {
        "state": "pending",
        "started_at": None,
        "ended_at": None,
        "error": None,
    })

    # 主动将任务整体状态更新为 idle（因为 refresh_status 只在 running 时才推断）
    meta["status"] = "idle"
    write_json(meta_path(tid), meta)

    return {"task_id": tid, "subtask": safe_name, "status": "pending"}


@router.post("/api/tasks/{tid}/subtasks/{sname}/start")
async def api_start_custom_subtask(tid: str, sname: str):
    """启动自定义子任务"""
    lock = await get_task_lock(tid)
    async with lock:
        meta = refresh_status(load_meta(tid))
        if meta.get("pipeline_type") != "custom":
            raise HTTPException(400, "仅自定义模式任务支持此操作")
        launch_custom_subtask(meta, sname, clean=False)
    return {"task_id": tid, "sub": sname, "status": "running"}


@router.post("/api/tasks/{tid}/subtasks/{sname}/custom-rerun")
async def api_rerun_custom_subtask(tid: str, sname: str):
    """重跑自定义子任务（清空产物后重新执行）"""
    lock = await get_task_lock(tid)
    async with lock:
        meta = refresh_status(load_meta(tid))
        if meta.get("pipeline_type") != "custom":
            raise HTTPException(400, "仅自定义模式任务支持此操作")
        launch_custom_subtask(meta, sname, clean=True)
    return {"task_id": tid, "sub": sname, "status": "running"}


@router.post("/api/tasks/{tid}/subtasks/{sname}/hitl-advance")
async def api_hitl_advance_custom_subtask(tid: str, sname: str):
    """HITL 子任务推进到下一阶段"""
    lock = await get_task_lock(tid)
    async with lock:
        meta = refresh_status(load_meta(tid))
        if meta.get("pipeline_type") != "custom":
            raise HTTPException(400, "仅自定义模式任务支持此操作")

        bd = meta.get("batch_dir")
        if not bd:
            raise HTTPException(404, "任务工作目录不存在")
        sd = _subtask_dir(bd, sname)
        if not os.path.isdir(sd):
            raise HTTPException(404, f"子任务不存在: {sname}")

        sub_cfg = read_json(os.path.join(sd, "_subtask_config.json")) or {}
        if sub_cfg.get("selection_mode") != "hitl":
            raise HTTPException(400, "该子任务不是 HITL 模式")

        st = read_json(os.path.join(sd, ".pipeline_run_state.json")) or {}
        completed_stage = st.get("completed_stage")

        non_none_stages = [s for s in HITL_STAGE_ORDER if s is not None]
        if completed_stage and completed_stage in non_none_stages:
            idx = HITL_STAGE_ORDER.index(completed_stage)
            next_stop = HITL_STAGE_ORDER[idx + 1] if idx + 1 < len(HITL_STAGE_ORDER) else None
        else:
            next_stop = HITL_STAGE_ORDER[0]

        sub_cfg_path = os.path.join(sd, ".temp_config.yaml")
        if os.path.isfile(sub_cfg_path):
            with open(sub_cfg_path, "r") as f:
                yaml_cfg = yaml.safe_load(f) or {}
            if next_stop:
                yaml_cfg["stop_after_stage"] = next_stop
            else:
                yaml_cfg.pop("stop_after_stage", None)
            with open(sub_cfg_path, "w") as f:
                yaml.dump(yaml_cfg, f, default_flow_style=False, allow_unicode=True)

        launch_custom_subtask(meta, sname, clean=False)

    # 高级视频模式（multiref / grid / standard）下 frames 阶段实际产物含义不同。
    _mr_enabled = False
    _grid_enabled = False
    try:
        if os.path.isfile(sub_cfg_path):
            with open(sub_cfg_path, "r") as _f:
                _yc = yaml.safe_load(_f) or {}
            _mr_enabled = bool((_yc.get("multiref") or {}).get("enabled"))
            _grid_enabled = bool((_yc.get("composite_grid") or {}).get("enabled")) and not _mr_enabled
    except Exception:
        pass
    if _mr_enabled:
        _frame_label = "关键元素生成"
    elif _grid_enabled:
        _frame_label = "分镜关键帧"
    else:
        _frame_label = "首尾帧生成"
    stage_labels = {
        "characters": "角色生成",
        "frames": _frame_label,
        "videos": "分镜视频生成",
    }
    next_label = stage_labels.get(next_stop, "最终视频拼接") if next_stop else "最终视频拼接"
    return {
        "task_id": tid,
        "sub": sname,
        "status": "running",
        "next_stage": next_stop,
        "next_stage_label": next_label,
    }


@router.post("/api/tasks/{tid}/subtasks/{sname}/cancel")
async def api_cancel_subtask(tid: str, sname: str):
    """取消正在运行的单个子任务，不影响其他子任务。"""
    lock = await get_task_lock(tid)
    async with lock:
        meta = load_meta(tid)
        bd = meta.get("batch_dir")

        # Validate subtask directory exists
        if not bd:
            raise HTTPException(404, f"任务工作目录不存在")
        sd = _subtask_dir(bd, sname)
        if not os.path.isdir(sd):
            raise HTTPException(404, f"子任务目录不存在: {sname}")

        active_pids = meta.get("active_pids", {})
        pid = active_pids.get(sname)

        # If pid not in active_pids or not alive, check .pipeline_run_state
        # to provide a better error message
        if not pid or not is_alive(pid):
            st_path = os.path.join(sd, ".pipeline_run_state.json")
            st = read_json(st_path) or {}
            sub_state = st.get("state", "unknown")
            if sub_state != "running":
                raise HTTPException(400, f"子任务 {sname} 当前状态为「{sub_state}」，不在运行中")
            # State file says running but pid is missing/dead.
            # Check if the subtask is running inside the main process
            # (launched via launch_resume, not as an independent subprocess).
            main_pid = meta.get("pid")
            if main_pid and is_alive(main_pid):
                raise HTTPException(
                    400,
                    f"子任务 {sname} 在主进程内运行（整体运行/续跑模式），"
                    f"无法单独取消。请使用「取消任务」来停止整个任务。"
                )
            # Main process is dead but state file still says running — force mark as cancelled
            st["state"] = "cancelled"
            st["ended_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            write_json(st_path, st)
            active_pids.pop(sname, None)
            meta["active_pids"] = active_pids
            meta = refresh_status(meta)
            write_json(meta_path(tid), meta)
            return {"ok": True, "message": f"子任务 {sname} 进程已丢失，已标记为取消"}

        # Kill the subtask process
        try:
            pgid = os.getpgid(pid)
            os.killpg(pgid, signal.SIGTERM)
            await asyncio.sleep(2)
            try:
                os.killpg(pgid, 0)
                os.killpg(pgid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        except ProcessLookupError:
            pass

        # Remove from active_pids
        active_pids.pop(sname, None)
        meta["active_pids"] = active_pids

        # Mark subtask state as cancelled
        st_path = os.path.join(sd, ".pipeline_run_state.json")
        st = read_json(st_path)
        if st and st.get("state") == "running":
            st["state"] = "cancelled"
            st["ended_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            write_json(st_path, st)

        # Refresh overall task status
        meta = refresh_status(meta)
        write_json(meta_path(tid), meta)

    return {"ok": True, "message": f"子任务 {sname} 已取消"}


@router.delete("/api/tasks/{tid}/subtasks/{sname}")
async def api_delete_subtask(tid: str, sname: str):
    """删除子任务（支持 custom 和 shared 模式）"""
    lock = await get_task_lock(tid)
    async with lock:
        meta = refresh_status(load_meta(tid))
        pipeline_type = meta.get("pipeline_type", "custom")
        if pipeline_type not in ("custom", "shared"):
            raise HTTPException(400, "仅自定义模式或共享批量模式任务支持删除子任务")

        # Shared mode: forbid deleting _shared__* directories
        if pipeline_type == "shared" and sname.startswith("_shared__"):
            raise HTTPException(400, "不允许删除共享阶段目录")

        active_pids = meta.get("active_pids", {})
        if sname in active_pids and is_alive(active_pids[sname]):
            raise HTTPException(400, f"子任务 {sname} 正在运行中，请先取消")

        bd = meta.get("batch_dir")
        if not bd:
            raise HTTPException(404, "任务工作目录不存在")
        sd = _subtask_dir(bd, sname)
        if not os.path.isdir(sd):
            raise HTTPException(404, f"子任务不存在: {sname}")

        shutil.rmtree(sd)
        if sname in active_pids:
            del active_pids[sname]
            meta["active_pids"] = active_pids
            write_json(meta_path(tid), meta)
    return {"ok": True, "message": f"子任务 {sname} 已删除"}


@router.post("/api/tasks/{tid}/update-judger")
async def api_update_judger(tid: str, req: UpdateJudgerRequest):
    """更新任务的 Judger 配置（仅限非运行中的 AutoJudger 任务）。"""
    lock = await get_task_lock(tid)
    async with lock:
        meta = refresh_status(load_meta(tid))
        if meta.get("status") == "running":
            raise HTTPException(400, "任务正在运行中，无法修改配置")
        cfg_data = meta.get("config", {})
        sm = cfg_data.get("selection_mode", "")
        if sm not in ("auto_fixed", "auto_adaptive"):
            raise HTTPException(400, "仅 AutoJudger 模式任务支持修改 Judger 配置")
        swap_judger_config(meta, req.judger)
    return {"task_id": tid, "judger": req.judger, "message": "Judger 配置已更新"}


@router.post("/api/tasks/{tid}/subtasks/{sname}/clear-errors")
async def api_clear_errors(tid: str, sname: str):
    """清除子任务的所有 *_FAILED.txt 错误标记文件，使红色错误提示消失。

    同时清 .pipeline_run_state.json 里的 error 字段（顶层红字来源）。保留
    state 字段不动：state="error" 仍是断点续跑的判定条件（见 batch.py
    scan_for_resume），清掉会让 resume 漏扫。
    """
    meta = load_meta(tid)
    bd = meta.get("batch_dir")
    if not bd:
        raise HTTPException(404, "任务目录不存在")

    sd = _subtask_dir(bd, sname)
    if not os.path.isdir(sd):
        raise HTTPException(404, f"子任务目录不存在: {sname}")

    removed = 0
    shots_dir = os.path.join(sd, "shots")
    if os.path.isdir(shots_dir):
        for sn in os.listdir(shots_dir):
            sdir = os.path.join(shots_dir, sn)
            if not os.path.isdir(sdir):
                continue
            for kind in ("frame", "video"):
                fp = os.path.join(sdir, f"{kind}_FAILED.txt")
                if os.path.exists(fp):
                    try:
                        os.remove(fp)
                        removed += 1
                    except OSError:
                        pass

    run_state_path = os.path.join(sd, ".pipeline_run_state.json")
    run_state_cleared = False
    if os.path.isfile(run_state_path):
        try:
            with open(run_state_path, "r", encoding="utf-8") as f:
                st = json.load(f)
        except (OSError, json.JSONDecodeError):
            st = None
        if isinstance(st, dict) and st.get("error"):
            st["error"] = None
            try:
                with open(run_state_path, "w", encoding="utf-8") as f:
                    json.dump(st, f, ensure_ascii=False, indent=2)
                run_state_cleared = True
            except OSError:
                pass

    msg = f"已清除 {removed} 个错误标记文件"
    if run_state_cleared:
        msg += "，并清空顶层错误信息"
    return {"message": msg, "removed_count": removed,
            "run_state_cleared": run_state_cleared}


@router.post("/api/tasks/{tid}/subtasks/{sname}/clear-judge-results")
async def api_clear_judge_results(tid: str, sname: str):
    """清除子任务的所有 judger 评判结果文件，以便重新触发评判。"""
    meta = load_meta(tid)
    bd = meta.get("batch_dir")
    if not bd:
        raise HTTPException(404, "任务目录不存在")

    sd = _subtask_dir(bd, sname)
    if not os.path.isdir(sd):
        raise HTTPException(404, f"子任务目录不存在: {sname}")

    removed = 0
    for root, dirs, files in os.walk(sd):
        for f in files:
            if f.endswith("_judge_result.json"):
                try:
                    os.remove(os.path.join(root, f))
                    removed += 1
                except OSError:
                    pass
    return {"message": f"已清除 {removed} 个评判结果文件", "removed_count": removed}


@router.get("/api/tasks/{tid}/subtasks/{sname}/log")
async def api_get_subtask_log(tid: str, sname: str, tail: int = 300):
    """Return per-subtask run log. Tries per-subtask run.log first, then falls
    back to extracting the subtask section from the unified task log."""
    meta = load_meta(tid)
    bd = meta.get("batch_dir", "")
    MAX_LINE = 2000

    def _truncate(lines):
        # 先滤掉 moviepy/tqdm 进度条噪声，再取末尾 tail 行——否则末尾视窗会被最终视频编码的
        # "frame_index: …%" 进度条刷满，把真正的报错挤出"运行日志"（即用户反馈的"看不全"）。
        from ..helpers import strip_progress_bars
        lines, dropped = strip_progress_bars(list(lines))
        out = []
        for ln in lines[-tail:]:
            out.append(ln[:MAX_LINE] + f"... [truncated, total {len(ln)} chars]\n" if len(ln) > MAX_LINE else ln)
        if dropped:
            out.insert(0, f"[已折叠 {dropped} 行视频编码进度条噪声]\n")
        return "".join(out)

    sub_log = os.path.join(_subtask_dir(bd, sname), "run.log") if bd else ""
    if sub_log and os.path.isfile(sub_log):
        with open(sub_log, "r", encoding="utf-8") as f:
            return {"log": _truncate(f.readlines())}

    unified = log_path(tid)
    if not os.path.isfile(unified):
        return {"log": ""}

    with open(unified, "r", encoding="utf-8") as f:
        all_lines = f.readlines()

    HEADER_RE = re.compile(r"^===\s*子任务[:：]\s*(.+?)\s*===")
    segments: list[str] = []
    capturing = False
    for line in all_lines:
        m = HEADER_RE.search(line)
        if m:
            capturing = m.group(1).strip() == sname
            if capturing:
                segments.append(line)
            continue
        if capturing:
            segments.append(line)

    if segments:
        return {"log": _truncate(segments)}

    START_RE = re.compile(r"^\[START\]\s+")
    WD_RE = re.compile(r"working_dir:\s+\S*/" + re.escape(sname) + r"\s*$")
    capturing = False
    for line in all_lines:
        if START_RE.match(line):
            capturing = False
        if WD_RE.search(line):
            capturing = True
        if capturing:
            segments.append(line)

    if segments:
        return {"log": _truncate(segments)}

    return {"log": _truncate(all_lines)}


# ── API call history (per-subtask api_call.log) ───────────────────────────

@router.get("/api/tasks/{tid}/subtasks/{sname}/api-calls")
async def api_get_subtask_api_calls(tid: str, sname: str, tail: int = 500):
    """Return parsed entries of ``{subtask}/api_call.log`` (JSON Lines).

    Each record is one LLM / image / video API call with input, output,
    status, duration, and token usage (if LLM). Unparseable lines are
    returned verbatim under ``raw``. The pipeline appends a line per call
    in dramachain_agent.utils.api_call_log.record_api_call().
    """
    meta = load_meta(tid)
    if not meta:
        raise HTTPException(404, "task not found")
    bd = meta.get("batch_dir") or find_batch_dir(tid, meta)
    if not bd:
        raise HTTPException(404, "task working directory not found")
    sd = _subtask_dir(bd, sname)
    if not os.path.isdir(sd):
        raise HTTPException(404, "subtask not found")

    log_path = os.path.join(sd, "api_call.log")
    if not os.path.isfile(log_path):
        return {"records": [], "total": 0, "stats": {}}

    records: list[dict] = []
    with open(log_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except Exception:
                records.append({"raw": line, "parse_error": True})

    stats: dict = {
        "total": len(records),
        "by_type": {},
        "by_status": {"success": 0, "failed": 0},
    }
    for r in records:
        t = r.get("api_type", "unknown")
        stats["by_type"][t] = stats["by_type"].get(t, 0) + 1
        s = r.get("status")
        if s in stats["by_status"]:
            stats["by_status"][s] += 1

    # Return the most recent ``tail`` entries (tail=0 → all)
    if tail and len(records) > tail:
        records = records[-tail:]
    return {"records": records, "total": stats["total"], "stats": stats}


# ── Metrics (time & token usage) ──────────────────────────────────────────

@router.get("/api/tasks/{tid}/subtasks/{sname}/metrics")
async def api_get_subtask_metrics(tid: str, sname: str):
    """Return time and token usage metrics for a subtask."""
    from dramachain_agent.utils.metrics_tracker import get_metrics_summary

    meta = load_meta(tid)
    if not meta:
        raise HTTPException(404, "task not found")
    bd = meta.get("batch_dir") or find_batch_dir(tid, meta)
    if not bd:
        raise HTTPException(404, "task working directory not found")
    sd = _subtask_dir(bd, sname)
    if not os.path.isdir(sd):
        raise HTTPException(404, "subtask not found")
    metrics = get_metrics_summary(sd)

    # 暴露高级生成范式给前端，使阶段标签（帧图生成→宫格/关键帧生成等）符合范式
    advanced_video_mode = "standard"
    multi_panel_strategy = None
    tc_path = os.path.join(sd, ".temp_config.yaml")
    if os.path.isfile(tc_path):
        try:
            import yaml as _yaml
            with open(tc_path, "r", encoding="utf-8") as _f:
                _tc = _yaml.safe_load(_f) or {}
            _sr = _tc.get("smartref") or {}
            _mr = _tc.get("multiref") or {}
            _cg = _tc.get("composite_grid") or {}
            _smart = isinstance(_sr, dict) and bool(_sr.get("enabled"))
            _multi = isinstance(_mr, dict) and bool(_mr.get("enabled"))
            _grid = isinstance(_cg, dict) and bool(_cg.get("enabled", True))
            if isinstance(_cg, dict):
                multi_panel_strategy = _cg.get("strategy")
            if _smart:
                advanced_video_mode = "smartref"
            elif _multi:
                advanced_video_mode = "multiref"
            elif _grid:
                advanced_video_mode = "grid"
        except Exception:
            pass
    return {
        "metrics": metrics,
        "advanced_video_mode": advanced_video_mode,
        "multi_panel_strategy": multi_panel_strategy,
    }
