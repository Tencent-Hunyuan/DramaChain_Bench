"""API routes for task CRUD, submission, cancel, rerun, and resume."""

import asyncio
import os
import re
import shutil
import signal
import subprocess
import sys
import uuid as _uuid
from datetime import datetime

import yaml
from fastapi import APIRouter, HTTPException, Query

from dramachain_agent.paths import AGENT_HOME, add_source_root_to_pythonpath

from ..config import (
    ARCHIVE_DIR, BATCH_RUNS_DIR, CURRENT_DIR, DELETED_DIR, FAVORITE_DIR, SCRIPT_REF_IMAGES_DIR,
    SHARE_COLLECTIONS_DIR, WEB_TASKS_DIR, WORK_DIR, check_task_id, child_path, component_file, is_safe_name, is_within,
)
from ..helpers import (
    delete_group_meta,
    effective_keep_shared,
    is_hidden_batch_entry,
    iter_task_metas,
    load_all_scripts,
    load_groups_meta,
    load_meta,
    log_path,
    meta_path,
    read_json,
    refresh_status,
    rename_group_meta,
    replace_paths_in_tree,
    task_config_dir,
    upsert_group_meta,
    write_json,
)
from ..models import (
    BatchAssignGroupRequest,
    BatchTidsRequest,
    CreateShareCollectionRequest,
    DissolveGroupRequest,
    RecapSaveRequest,
    RegenerateRequest,
    RenameGroupRequest,
    ResumeRequest,
    TaskSubmitRequest,
    UpdateGroupMetaRequest,
    UpdateTaskConfigRequest,
)
from ..state import get_task_lock
from ..task_runner import (
    HITL_STAGE_ORDER,
    clean_batch_from_stage,
    get_actual_completed_stage,
    hitl_advance_stage,
    hitl_reset_stage,
    launch_resume,
    mark_running_subtasks_cancelled,
    swap_judger_config,
)

router = APIRouter()


def _task_name_exists(name: str, exclude_tid: str | None = None) -> bool:
    """Check if any active (non-archived, non-deleted) task already uses this name."""
    for fname in os.listdir(WEB_TASKS_DIR):
        if not fname.endswith(".json"):
            continue
        tid = fname[:-5]
        if tid == exclude_tid:
            continue
        meta = read_json(os.path.join(WEB_TASKS_DIR, fname))
        if not meta or meta.get("status") in ("archived", "deleted"):
            continue
        if meta.get("task_name") == name:
            return True
    return False


def _copy_script_ref_images_to_task(scripts: list[dict], task_work: str):
    """Hard-link (or copy) script reference images from global dir to task workspace."""
    needed_ids: set[str] = set()
    for s in scripts:
        ref_imgs = s.get("reference_images") or []
        if not isinstance(ref_imgs, list):
            continue
        for img in ref_imgs:
            if not isinstance(img, dict):
                continue
            img_id = img.get("id", "")
            if img_id:
                needed_ids.add(img_id)
    if not needed_ids:
        return
    if not os.path.isdir(SCRIPT_REF_IMAGES_DIR):
        print(f"[WARN] Script ref images dir not found: {SCRIPT_REF_IMAGES_DIR}")
        return
    dest_dir = os.path.join(task_work, "script_reference_images")
    os.makedirs(dest_dir, exist_ok=True)
    found_ids: set[str] = set()
    for fname in os.listdir(SCRIPT_REF_IMAGES_DIR):
        fid = os.path.splitext(fname)[0]
        if fid in needed_ids:
            found_ids.add(fid)
            src = os.path.join(SCRIPT_REF_IMAGES_DIR, fname)
            dst = os.path.join(dest_dir, fname)
            if not os.path.exists(dst):
                try:
                    os.link(src, dst)
                except OSError:
                    shutil.copy2(src, dst)
    missing = needed_ids - found_ids
    if missing:
        print(f"[WARN] Script ref images not found in global dir: {missing}")


def _validated_manifest(raw: dict):
    """inherited_assets 清单：schema 校验，外加流水线据以读写文件的字段——源任务目录须在工作目录内，
    角色 / 关键元素的源名与改名须是单级名字（它们会拼进目标目录名）。"""
    from dramachain_agent.interfaces.inherited_assets import InheritedAssetsManifest
    try:
        manifest = InheritedAssetsManifest.model_validate(raw)
    except Exception as e:
        raise HTTPException(400, f"inherited_assets manifest schema 校验失败：{e}")
    for st in manifest.source_tasks:
        wd = st.working_dir if os.path.isabs(st.working_dir) else os.path.join(str(AGENT_HOME), st.working_dir)
        if not is_within(WORK_DIR, wd):
            raise HTTPException(400, f"inherited_assets 的源任务目录必须位于工作目录内: {st.working_dir}")
    for item in (*manifest.characters, *manifest.key_elements):
        for name in (item.source_name, item.rename_to):
            if name is not None and not is_safe_name(name):
                raise HTTPException(400, f"inherited_assets 里的名称不能含路径: {name!r}")
    return manifest


@router.post("/api/tasks")
async def api_submit_task(req: TaskSubmitRequest):
    if _task_name_exists(req.task_name):
        raise HTTPException(400, f"任务名重复：已存在同名任务「{req.task_name}」，请修改任务名称")

    # ── 请求里指向文件的字段先全部校验，不通过时不创建任何目录 ──
    judger_path = src_bd = src_sd = manifest_obj = None
    if req.pipeline_type != "custom":
        for comp_type, names in (("llm", req.llm), ("image", req.image), ("video", req.video)):
            for name in names:
                component_file(comp_type, name)
        if req.selection_mode in ("auto_fixed", "auto_adaptive"):
            judger_path = component_file("judger", req.judger)
        if req.reuse_from_task and req.reuse_from_subtask and req.reuse_stage:
            src_meta = refresh_status(load_meta(req.reuse_from_task))
            src_bd = src_meta.get("batch_dir") if src_meta else None
            if not src_bd or not os.path.isdir(src_bd):
                raise HTTPException(400, f"源任务 {req.reuse_from_task} 的 batch_dir 不存在")
            src_sd = child_path(src_bd, req.reuse_from_subtask, "源子任务名")
            if not os.path.isdir(src_sd):
                raise HTTPException(400, f"源子任务目录不存在: {req.reuse_from_subtask}")
        if req.inherited_assets:
            manifest_obj = _validated_manifest(req.inherited_assets)

    tid = str(_uuid.uuid4())[:8]

    # ── 统一提前创建 batch_dir，所有配置文件直接存入其中 ──
    safe_name = re.sub(r'[^\w\u4e00-\u9fff-]', '_', req.task_name)[:40]
    if req.pipeline_type == "custom":
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        batch_dir = os.path.join(CURRENT_DIR, f"{safe_name}_{tid}_{ts}")
    else:
        batch_dir = os.path.join(CURRENT_DIR, f"{safe_name}_{tid}")
    os.makedirs(batch_dir, exist_ok=True)

    all_scripts = load_all_scripts()
    dataset_for_task = [{k: v for k, v in s.items() if k != "_source"} for s in all_scripts]
    dataset_path = os.path.join(batch_dir, "script_dataset.json")
    write_json(dataset_path, dataset_for_task)

    _copy_script_ref_images_to_task(dataset_for_task, batch_dir)

    # ── Custom 模式：只创建任务目录，不启动子进程 ──
    if req.pipeline_type == "custom":
        config_snapshot = {
            "task_name": req.task_name,
            "pipeline_type": "custom",
            "style": req.style,
            "language": req.language,
            "requirement": req.requirement,
            "script_dataset": dataset_path,
        }
        if req.script_ids:
            config_snapshot["script_ids"] = req.script_ids
        meta = {
            "task_id": tid,
            "task_name": req.task_name,
            "pipeline_type": "custom",
            "pid": None,
            "active_pids": {},
            "status": "idle",
            "submitted_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "batch_dir": batch_dir,
            "config": config_snapshot,
        }
        write_json(meta_path(tid), meta)
        return {"task_id": tid, "status": "idle"}

    cfg = {
        "task_name": req.task_name,
        "output_dir": CURRENT_DIR,
        "parallel": req.parallel,
        "export": req.export,
        "generate_report": req.generate_report,
        "style": req.style,
        "language": req.language,
        "requirement": req.requirement,
        "script_dataset": dataset_path,
    }

    if req.pipeline_type == "shared":
        cfg["llm"] = req.llm[0] if len(req.llm) == 1 else req.llm
        cfg["image"] = req.image[0] if len(req.image) == 1 else req.image
        cfg["video"] = req.video[0] if len(req.video) == 1 else req.video
    else:
        cfg["llm"] = req.llm
        cfg["image"] = req.image
        cfg["video"] = req.video

    if req.script_ids:
        cfg["script_ids"] = req.script_ids
    if req.script_sample:
        cfg["script_sample"] = req.script_sample
    if req.script_seed is not None:
        cfg["script_seed"] = req.script_seed
    # ── 选择模式处理 ──
    effective_selection_mode = req.selection_mode
    if req.human_in_loop and effective_selection_mode == "manual":
        effective_selection_mode = "hitl"

    if effective_selection_mode == "hitl":
        cfg["stop_after_stage"] = "characters"
    elif req.stop_after_stage:
        cfg["stop_after_stage"] = req.stop_after_stage

    if effective_selection_mode == "random":
        cfg["selection_mode"] = "random"
    if effective_selection_mode in ("auto_fixed", "auto_adaptive"):
        cfg["selection_mode"] = effective_selection_mode
        with open(judger_path, "r") as jf:
            cfg["judger"] = yaml.safe_load(jf)
        cfg["judger_score_threshold"] = req.judger_score_threshold
        cfg["max_judger_iterations"] = req.max_judger_iterations
        cfg["judger_retry_candidates"] = req.judger_retry_candidates
        if req.max_portrait_iterations is not None:
            cfg["max_portrait_iterations"] = req.max_portrait_iterations
        if req.max_frame_iterations is not None:
            cfg["max_frame_iterations"] = req.max_frame_iterations
        if req.max_video_iterations is not None:
            cfg["max_video_iterations"] = req.max_video_iterations

    if req.keep_shared:
        cfg["keep_shared"] = True
    # 批量 CLI 在缺这个键时按开启处理，关闭也必须显式写出
    cfg["adaptive_duration"] = bool(req.adaptive_duration)
    if req.duration_aware_storyboard:
        cfg["duration_aware_storyboard"] = True
    if req.max_shot_duration_override:
        cfg["max_shot_duration_override"] = int(req.max_shot_duration_override)
    if getattr(req, "ref_cap_override", None):
        cfg["max_reference_images_override"] = int(req.ref_cap_override)
    # smartref 是 multiref 的智能继承帧变体，与 multiref / composite_grid 互斥（smartref 优先）。
    _smartref_enabled = bool(getattr(req, "smartref_enabled", False))
    _multiref_enabled = bool(req.multiref_enabled)
    _composite_grid_enabled = bool(req.composite_grid_enabled)
    _ff_lf_enabled = bool(getattr(req, "ff_lf_mode_enabled", False))
    if _smartref_enabled:
        _multiref_enabled = False
        _composite_grid_enabled = False
    # 首尾帧模式属标准家族（保留摄像机树、产 ff/lf 帧），任一高级模式开启时强制关闭。
    if _smartref_enabled or _multiref_enabled or _composite_grid_enabled:
        _ff_lf_enabled = False
    if _composite_grid_enabled and _multiref_enabled:
        # 互斥校验：前端已做 radio 四选一，但后端仍兜底拒绝歧义请求
        raise HTTPException(
            status_code=400,
            detail="composite_grid_enabled 与 multiref_enabled 互斥，不能同时启用",
        )
    if _composite_grid_enabled:
        _strategy_norm = (req.multi_panel_strategy or "grid2v").strip().lower()
        cfg["composite_grid"] = {
            "enabled": True,
            "strategy": _strategy_norm,
        }
    else:
        # 标准模式（advanced_video_mode = 'standard'）必须显式落盘 enabled=False。
        # 不写块会被 pipeline init_from_config 当作 enabled=True 兜底（见
        # Script2VideoPipeline.init_from_config 里 composite_grid 的 .get("enabled", True)），
        # 导致标准模式任务也跑宫格合成图分发逻辑——属路由 bug。
        cfg["composite_grid"] = {"enabled": False}
    if _multiref_enabled:
        cfg["multiref"] = {"enabled": True}
    else:
        # 与 composite_grid 对称处理：显式 enabled=False 落盘，避免上游默认值漂移。
        # 当前 pipeline multiref 默认 False、本字段无害；显式写入是防御性对齐。
        cfg["multiref"] = {"enabled": False}
    # smartref：multiref 的智能继承帧变体。显式落盘 enabled，便于 progress / pipeline 识别。
    cfg["smartref"] = {"enabled": _smartref_enabled}
    # 首尾帧模式（标准家族）：显式落盘 enabled，供 progress / pipeline / 复用谱系识别。
    cfg["ff_lf_mode"] = {"enabled": _ff_lf_enabled}
    if effective_selection_mode == "auto_adaptive":
        cfg["character_candidate_count"] = 1
        cfg["frame_candidate_count"] = 1
        cfg["video_candidate_count"] = 1
    else:
        cfg["character_candidate_count"] = req.character_candidate_count
        cfg["frame_candidate_count"] = req.frame_candidate_count
        cfg["video_candidate_count"] = req.video_candidate_count

    # ── 复用旧任务产物（src_bd / src_sd 已在函数开头校验） ──
    if src_sd:
        # ── advanced-mode 兼容性硬约束 ──
        # 复用源是 multiref → 新任务也必须 multiref（用 key_elements/ 做参考图）
        # 复用源是 grid    → 新任务也必须 grid    （用 composite_grid.png / panels）
        # 复用源是 standard → 新任务也必须 standard（用 first_frame/last_frame）
        # 否则产物 schema 与下游 video stage 期望不匹配，pipeline 必然炸或行为
        # 错乱（例如 multiref 任务读不到 ff/lf；standard 任务找不到 key_elements
        # 触发重新抽取从而抹掉复用语义）。前端已锁定 radio，这里再做服务端
        # double-check 兜底。
        _src_cfg: dict = {}
        _src_cfg_path = os.path.join(src_sd, ".temp_config.yaml")
        if os.path.isfile(_src_cfg_path):
            try:
                with open(_src_cfg_path, "r", encoding="utf-8") as _f:
                    _src_cfg = yaml.safe_load(_f) or {}
            except Exception:
                _src_cfg = {}
        # 兜底：早期任务的 .temp_config.yaml 可能缺某些高级/首尾帧模式块（历史 bug，
        # 尤其 ff_lf_mode 曾未传递到子任务）。缺失时回退读源任务批次 config.yaml 补齐这些块，
        # 避免源模式被误判为 standard 而拒绝同模式复用。
        for _mode_key in ("composite_grid", "multiref", "smartref", "ff_lf_mode"):
            if _mode_key not in _src_cfg:
                _bc_path = os.path.join(src_bd, "config.yaml")
                if os.path.isfile(_bc_path):
                    try:
                        with open(_bc_path, "r", encoding="utf-8") as _bf:
                            _bc_cfg = yaml.safe_load(_bf) or {}
                        for _k in ("composite_grid", "multiref", "smartref", "ff_lf_mode"):
                            if _k not in _src_cfg and _k in _bc_cfg:
                                _src_cfg[_k] = _bc_cfg[_k]
                    except Exception:
                        pass
                break
        _sr_block = _src_cfg.get("smartref") if isinstance(_src_cfg.get("smartref"), dict) else {}
        _src_smartref = bool(_sr_block.get("enabled")) or bool(_src_cfg.get("smartref_enabled"))
        _mr_block = _src_cfg.get("multiref") if isinstance(_src_cfg.get("multiref"), dict) else {}
        _src_multiref = (not _src_smartref) and (
            bool(_mr_block.get("enabled")) or bool(_src_cfg.get("multiref_enabled"))
        )
        _cg_block = _src_cfg.get("composite_grid") if isinstance(_src_cfg.get("composite_grid"), dict) else {}
        _src_grid = (not _src_smartref) and (not _src_multiref) and (
            bool(_cg_block.get("enabled", True))
            and bool(_src_cfg.get("composite_grid_enabled", True))
        )
        _fl_block = _src_cfg.get("ff_lf_mode") if isinstance(_src_cfg.get("ff_lf_mode"), dict) else {}
        _src_ff_lf = (not _src_smartref) and (not _src_multiref) and (not _src_grid) and (
            bool(_fl_block.get("enabled")) or bool(_src_cfg.get("ff_lf_mode_enabled"))
        )
        # Map to canonical mode string
        if _src_smartref:
            _src_mode = "smartref"
        elif _src_multiref:
            _src_mode = "multiref"
        elif _src_grid:
            _src_mode = "grid"
        elif _src_ff_lf:
            _src_mode = "ff_lf"
        else:
            _src_mode = "standard"
        # New task's mode (from this request) — smartref 优先（与 tasks 配置注入同序）
        if getattr(req, "smartref_enabled", False):
            _new_mode = "smartref"
        elif req.multiref_enabled:
            _new_mode = "multiref"
        elif req.composite_grid_enabled:
            _new_mode = "grid"
        elif getattr(req, "ff_lf_mode_enabled", False):
            _new_mode = "ff_lf"
        else:
            _new_mode = "standard"
        # ── 兼容性规则 ──
        # 1) 同模式：始终允许。
        # 2) smartref ↔ multiref 跨家族：
        #      - 仅「角色图 + 元素图」(characters) 允许跨家族复用 —— 角色 portrait
        #        与 key_elements 参考图是图像生成阶段产物，两模式 schema 完全一致。
        #      - 「分镜设计(摄像机树)」(llm_text / frames) 及视频 (videos)：拒绝 ——
        #        multiref2v 走 infer_tree=False，camera_tree.json 是退化树（父子边
        #        全 None、无 shot_inheritance.json）；smartref2v 依赖真实摄像机树 +
        #        继承拓扑来驱动继承帧调度。把 multiref 的退化分镜设计/视频塞进
        #        smartref（或反之）会丢失/错配继承语义，故从 frames 档起即拦截。
        # 2b) standard ↔ ff_lf 跨家族（标准家族）：
        #      - 「角色图」(characters) 及更早（llm_text 见下统一拦截规则）：schema 完全
        #        一致（都产真实摄像机树 + ff/lf 帧），可跨模式复用 —— 正是短剧批量任务
        #        「上游固定、只变帧生成方式」的控制变量场景。
        #      - 「帧图 / 视频」(frames / videos)：拒绝跨模式 —— 帧像素由不同方式生成
        #        （standard=视频转场抽帧；ff_lf=父镜帧图像参考），复用帧会把源模式的帧
        #        塞进新模式，破坏受控变量语义。
        # 3) 其它跨模式（grid↔*, multiref↔standard 等）：拒绝。
        _family_mr = {"multiref", "smartref"}
        _family_std = {"standard", "ff_lf"}

        def _same_family(a: str, b: str) -> bool:
            return (a in _family_mr and b in _family_mr) or (a in _family_std and b in _family_std)

        # frames/videos 复用都带 storyboard + camera_tree（分镜设计），llm_text 同理；
        # 跨家族（含标准家族跨模式）时这些阶段一律拦截，仅 characters 放行。
        _reuse_blocks_cross_family = req.reuse_stage in ("llm_text", "frames", "videos")
        if _src_mode == _new_mode:
            pass  # 同模式始终兼容
        elif _same_family(_src_mode, _new_mode):
            if _reuse_blocks_cross_family:
                raise HTTPException(
                    400,
                    f"「分镜设计/帧图/视频」复用仅支持同模式（{_new_mode}→{_new_mode}）；"
                    f"复用源是 {_src_mode}：跨模式复用这些阶段会把源模式的帧/分镜产物"
                    f"塞进 {_new_mode}，破坏产物 schema 或受控变量语义。"
                    "如需跨模式复用，请把复用截止环节改为「角色图 + 元素图」(characters)。"
                )
            # characters：同家族（multiref↔smartref / standard↔ff_lf）互通
        else:
            raise HTTPException(
                400,
                f"复用源（{_src_mode}）与新任务高级模式（{_new_mode}）不兼容；"
                "复用要求两端 advanced-mode 兼容以保证产物 schema 匹配。"
                "请把新任务切到与源相同（或同家族的非视频复用：standard↔ff_lf / "
                "smartref↔multiref）模式后再提交。"
            )

        # grid 模式下进一步校验 multi_panel_strategy（grid2v / keyframe2v）一致 —
        # 两条子路线产物布局不同：
        #   grid2v   → composite_grid.png（单张大宫格合成图）
        #   keyframe2v → grid_panels/panel_<n>.png（N 张独立关键帧）
        # 跨子路线复用必然炸（复用进来的图根本对不上目标 pipeline 期望的 reference
        # 集合形态），因此哪怕父级 mode 都是 grid，子路线也必须严格对齐。
        if _src_mode == "grid":
            _src_strat = (_cg_block.get("strategy")
                          or _src_cfg.get("multi_panel_strategy")
                          or "grid2v")
            _src_strat = str(_src_strat).strip().lower()
            if _src_strat not in ("grid2v", "keyframe2v"):
                _src_strat = "grid2v"
            _new_strat = (req.multi_panel_strategy or "grid2v").strip().lower()
            if _new_strat not in ("grid2v", "keyframe2v"):
                _new_strat = "grid2v"
            if _src_strat != _new_strat:
                raise HTTPException(
                    400,
                    f"复用源宫格路线（{_src_strat}）与新任务路线（{_new_strat}）不一致；"
                    "grid2v 与 keyframe2v 产物布局不同（前者单张合成图、后者 N 张关键帧），"
                    "跨路线复用无法装配 reference。请把新任务切到与源相同的宫格路线后再提交。"
                )

        cfg["reuse_source_dir"] = src_sd
        cfg["reuse_stage"] = req.reuse_stage

        # ── 风格 / 台词语言必须与复用源一致 ──
        # 复用的产物（角色图/帧图/分镜/视频）已按源任务的 style + language 生成；
        # 新任务若改用别的风格 / 台词语言会与复用资产割裂。前端已锁定这两个字段，
        # 这里做服务端兜底：用源子任务的 style.txt / language.txt（权威源）覆盖请求值。
        # 注意：style / language **不在** .temp_config.yaml 里（后者只存模型配置），
        # 早期从 .temp_config.yaml 读会永远读到空 → 覆盖失效。
        from dramachain_agent.utils.task_text_assets import read_task_style, read_task_language

        _src_style = read_task_style(src_sd)
        if _src_style:
            cfg["style"] = _src_style
        # language 空串=跟随剧本原文，是有效语义；源持久化过该值就对齐（含空串），
        # None（任何来源都没存）则保留请求值。
        _src_lang = read_task_language(src_sd)
        if _src_lang is not None:
            cfg["language"] = _src_lang

    # ── 多集继承：风格 / 台词语言必须与「继承 style 的源任务」一致 ──
    # manifest.style 指向某历史源任务，继承的资产即按该源的 style + language 生成。
    # 在写入 config.yaml 前用该源的 style.txt / language.txt（权威源）覆盖请求值，
    # 让风格 / 台词语言随 config → style.txt/language.txt 自然流入 pipeline。
    # 注意：这两个字段 **不在** 源 .temp_config.yaml 里（后者只存模型配置）；早期从
    # .temp_config.yaml 读会永远读到空，导致英文 ep1 继承出来的 ep2 退化成中文。
    if req.inherited_assets:
        _inh = req.inherited_assets if isinstance(req.inherited_assets, dict) else {}
        _style_block = _inh.get("style") or {}
        _style_src = _style_block.get("source_task_id") if isinstance(_style_block, dict) else None
        if _style_src:
            _inh_wd = None
            for _st in (_inh.get("source_tasks") or []):
                if isinstance(_st, dict) and _st.get("task_id") == _style_src:
                    _inh_wd = _st.get("working_dir")
                    break
            if _inh_wd and os.path.isdir(_inh_wd):
                from dramachain_agent.utils.task_text_assets import read_task_style, read_task_language

                _inh_style = read_task_style(_inh_wd)
                if _inh_style:
                    cfg["style"] = _inh_style
                # 空串=跟随剧本原文，是有效语义；None=源没持久化，保留请求值。
                _inh_lang = read_task_language(_inh_wd)
                if _inh_lang is not None:
                    cfg["language"] = _inh_lang

    cfg_path = os.path.join(batch_dir, "config.yaml")
    with open(cfg_path, "w", encoding="utf-8") as f:
        yaml.dump(cfg, f, default_flow_style=False, allow_unicode=True)

    if req.pipeline_type == "shared":
        cmd = [sys.executable, "-m", "dramachain_agent", "shared",
               "--config", cfg_path, "--batch-dir", batch_dir]
    else:
        cmd = [sys.executable, "-m", "dramachain_agent", "batch",
               "--batch-config", cfg_path, "--batch-dir", batch_dir]

    log_f = open(log_path(tid), "w", encoding="utf-8")
    env = add_source_root_to_pythonpath(os.environ.copy())
    env["PYTHONUNBUFFERED"] = "1"
    # 关键元素图「按题材切换措辞」是**任务级**开关：只注入本子进程的环境，
    # 并行运行、沿用默认 prompt 的其它对比不受影响。
    # 不设该字段时完全不写这个变量 → 沿用进程默认（关），行为与改动前一致。
    if getattr(req, "key_element_style_aware", False):
        from dramachain_agent.agents.key_element_image_generator import _STYLE_AWARE_ENV
        env[_STYLE_AWARE_ENV] = "1"
    proc = subprocess.Popen(
        cmd, stdout=log_f, stderr=subprocess.STDOUT,
        cwd=str(AGENT_HOME), start_new_session=True, env=env,
    )

    config_snapshot = req.model_dump()
    config_snapshot["selection_mode"] = effective_selection_mode
    if effective_selection_mode == "auto_adaptive":
        config_snapshot["character_candidate_count"] = 1
        config_snapshot["frame_candidate_count"] = 1
        config_snapshot["video_candidate_count"] = 1
    if effective_selection_mode == "hitl":
        config_snapshot["stop_after_stage"] = "characters"
    meta = {
        "task_id": tid,
        "task_name": req.task_name,
        "pipeline_type": req.pipeline_type,
        "pid": proc.pid,
        "active_pids": {},
        "status": "running",
        "submitted_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "batch_dir": batch_dir,
        "config": config_snapshot,
    }
    # ── Multi-episode series：写 inherited_assets.json + 维护反向索引 ──
    # 落到 batch_dir，pipeline 首次运行时会从 batch_dir 复制到 subtask working_dir。
    # 清单已在函数开头校验（schema 错误以 400 返回，而不是运行几分钟后才在流水线里失败）。
    if manifest_obj is not None:
        from dramachain_agent.pipelines.inherited_assets import MANIFEST_FILENAME

        manifest_path = os.path.join(batch_dir, MANIFEST_FILENAME)
        with open(manifest_path, "w", encoding="utf-8") as f:
            import json as _json
            _json.dump(manifest_obj.model_dump(), f, ensure_ascii=False, indent=2)

        meta["inherited_from"] = [st.task_id for st in manifest_obj.source_tasks]
        # is_episode_of: legacy single-value index of "this task's recap parent".
        # With multi-select previous_episodes, keep the first entry here for
        # back-compat with old readers (list views, lineage badge). The full
        # list lives in inherited_assets.json's previous_episodes.
        if manifest_obj.previous_episodes:
            meta["is_episode_of"] = manifest_obj.previous_episodes[0].source_task_id
        elif manifest_obj.previous_episode is not None:
            meta["is_episode_of"] = manifest_obj.previous_episode.source_task_id

    write_json(meta_path(tid), meta)
    return {"task_id": tid, "status": "running"}


# ── 任务分组 helpers ─────────────────────────────────────────

# sentinel 值，用于列表端点 ?group= 查询参数表达"未分组"。__all__ 保留但当前未使用
# （不传 ?group= 即为全部），预留以防前端需要显式传递。
_GROUP_SENTINEL_NONE = "__none__"
_GROUP_RESERVED_NAMES = frozenset({_GROUP_SENTINEL_NONE, "__all__"})

# 组名禁止的字符：路径分隔符、控制字符。仅限定一个保守集合，CJK/字母/数字/空格/-/_/#
# 等都允许，以免用户习惯被打断。
_GROUP_NAME_INVALID_CHARS = re.compile(r"[\x00-\x1f/\\]")


def _normalize_group_name(raw: str | None) -> str | None:
    """把用户输入的分组名归一化为存储形式。空串/纯空白 → None。"""
    if raw is None:
        return None
    s = raw.strip()
    return s or None


def _validate_group_name(name: str) -> str:
    """校验分组名合法性，返回归一化后的名字；不通过则 raise 400。"""
    s = (name or "").strip()
    if not s:
        raise HTTPException(400, "分组名不能为空")
    if len(s) > 50:
        raise HTTPException(400, "分组名不能超过 50 字符")
    if _GROUP_NAME_INVALID_CHARS.search(s):
        raise HTTPException(400, "分组名含非法字符（禁止 / \\ 或控制字符）")
    if s in _GROUP_RESERVED_NAMES:
        raise HTTPException(400, f"「{s}」是保留名称，不可用作分组名")
    return s


def _group_parent_name(name: str | None) -> str | None:
    """短剧批量任务分组「二级目录」约定：``剧本名·阶段·时长·多集系列`` → 父级 ``剧本名·多集系列``。
    至少 3 段且以「多集系列」结尾才算子分组；否则返回 None（顶层分组）。
    与前端 web/js/tasks.js 的 _groupParentName 保持一致。"""
    segs = str(name or "").split("·")
    if len(segs) >= 3 and segs[-1] == "多集系列":
        return f"{segs[0]}·多集系列"
    return None


def _match_group(meta_group: str | None, filter_val: str | None,
                 parent_val: str | None = None) -> bool:
    """列表端点共用的分组过滤判定。

    ``parent_val`` 非空（``?group_parent=``）：按「二级目录」聚合——命中父分组本身
    或其任一子分组（剧本名·阶段·时长·多集系列）。否则按 ``?group=`` 精确匹配。
    """
    if parent_val is not None:
        return meta_group == parent_val or _group_parent_name(meta_group) == parent_val
    if filter_val is None:
        return True
    if filter_val == _GROUP_SENTINEL_NONE:
        return meta_group is None
    return meta_group == filter_val


def _task_list_item(meta: dict, *, favorited_default: bool | None = None) -> dict:
    """构造列表端点返回的单任务 payload（统一包含 group_name 等字段）。"""
    item = {
        k: meta.get(k) for k in
        ("task_id", "task_name", "pipeline_type", "status",
         "submitted_at", "finished_at", "config", "run_mode")
    }
    if favorited_default is None:
        item["favorited"] = bool(meta.get("favorited"))
    else:
        item["favorited"] = favorited_default
    bd = meta.get("batch_dir")
    item["batch_dir_name"] = os.path.basename(bd) if bd else None
    _cfg = meta.get("config", {})
    _pt = meta.get("pipeline_type") or _cfg.get("pipeline_type")
    item["keep_shared_effective"] = (
        effective_keep_shared(bd, _cfg) if _pt == "shared" else False
    )
    item["group_name"] = meta.get("group_name") or None
    item["series_id"] = meta.get("series_id") or None
    item["series_episode"] = meta.get("series_episode")
    item["series_combo"] = meta.get("series_combo") or None
    item["full_probe_id"] = meta.get("full_probe_id") or None
    # 部分失败任务：其全部失败是否都源于内容审核（prompt 过审）。供列表打标签。
    item["moderation_only"] = bool(meta.get("moderation_only"))
    # 子任务（分支）数量：供列表项判断是否显示「切换为自定义模式」（需 >1 个分支）。
    # 仅统计真实子任务目录，排除 _shared__* / _ 前缀内部目录与隐藏项。
    sub_count = 0
    if bd and os.path.isdir(bd):
        try:
            for e in os.listdir(bd):
                if e.startswith("_") or is_hidden_batch_entry(e):
                    continue
                if os.path.isdir(os.path.join(bd, e)):
                    sub_count += 1
        except OSError:
            pass
    item["subtask_count"] = sub_count
    return item


@router.get("/api/tasks")
async def api_list_tasks(group: str | None = Query(default=None, max_length=100),
                         group_parent: str | None = Query(default=None, max_length=60)):
    tasks = []
    for fname in os.listdir(WEB_TASKS_DIR):
        if not fname.endswith(".json"):
            continue
        meta = read_json(os.path.join(WEB_TASKS_DIR, fname))
        if not meta or "task_id" not in meta:
            continue
        if meta.get("status") in ("archived", "deleted"):
            continue
        if not _match_group(meta.get("group_name"), group, group_parent):
            continue
        meta = refresh_status(meta)
        tasks.append(_task_list_item(meta))
    tasks.sort(key=lambda t: t.get("submitted_at") or "", reverse=True)
    return tasks


@router.get("/api/tasks/favorites")
async def api_list_favorite_tasks(group: str | None = Query(default=None, max_length=100),
                                  group_parent: str | None = Query(default=None, max_length=60)):
    """列出所有收藏的任务（不含已归档/已删除）。"""
    tasks = []
    for fname in os.listdir(WEB_TASKS_DIR):
        if not fname.endswith(".json"):
            continue
        meta = read_json(os.path.join(WEB_TASKS_DIR, fname))
        if not meta or "task_id" not in meta:
            continue
        if not meta.get("favorited"):
            continue
        if meta.get("status") in ("archived", "deleted"):
            continue
        if not _match_group(meta.get("group_name"), group, group_parent):
            continue
        meta = refresh_status(meta)
        tasks.append(_task_list_item(meta, favorited_default=True))
    tasks.sort(key=lambda t: t.get("submitted_at") or "", reverse=True)
    return tasks


@router.get("/api/tasks/archived")
async def api_list_archived_tasks(group: str | None = Query(default=None, max_length=100),
                                  group_parent: str | None = Query(default=None, max_length=60)):
    """列出所有已归档的任务。"""
    tasks = []
    for fname in os.listdir(WEB_TASKS_DIR):
        if not fname.endswith(".json"):
            continue
        meta = read_json(os.path.join(WEB_TASKS_DIR, fname))
        if not meta or "task_id" not in meta:
            continue
        if meta.get("status") != "archived":
            continue
        if not _match_group(meta.get("group_name"), group, group_parent):
            continue
        item = _task_list_item(meta)
        item["archived_at"] = meta.get("archived_at")
        tasks.append(item)
    tasks.sort(key=lambda t: t.get("archived_at") or "", reverse=True)
    return tasks


@router.get("/api/tasks/{tid}")
async def api_get_task(tid: str):
    meta = refresh_status(load_meta(tid))
    cfg = meta.get("config", {})
    bd = meta.get("batch_dir")
    pt = meta.get("pipeline_type") or cfg.get("pipeline_type")
    meta["keep_shared_effective"] = effective_keep_shared(bd, cfg) if pt == "shared" else False
    if cfg.get("human_in_loop") and meta.get("status") == "waiting_human":
        actual = get_actual_completed_stage(meta)
        non_none = [s for s in HITL_STAGE_ORDER if s is not None]
        if actual and actual in non_none:
            idx = HITL_STAGE_ORDER.index(actual)
            nxt = HITL_STAGE_ORDER[idx + 1] if idx + 1 < len(HITL_STAGE_ORDER) else None
        else:
            nxt = HITL_STAGE_ORDER[0]
        # 高级视频模式（multiref / grid / standard）下 frames 阶段实际产物名不同：
        #   - multiref：frames 阶段被跳过 → 「关键元素生成」
        #   - grid：    含 internal_cuts 的 shot 走宫格合成图或多关键帧 → 「分镜关键帧」
        #               （grid2v / keyframe2v 两条路共用此标签）
        #   - standard：「首尾帧生成」
        # （HITL_STAGE_ORDER 仍保留 'frames' 作为占位 — pipeline 内部把 frames
        # 视为完成而非跳过，所以推进逻辑不需要改。）
        _multiref_active = bool((cfg.get("multiref") or {}).get("enabled"))
        _grid_active = bool((cfg.get("composite_grid") or {}).get("enabled")) and not _multiref_active
        if _multiref_active:
            _frame_label = "关键元素生成"
        elif _grid_active:
            _frame_label = "分镜关键帧"
        else:
            _frame_label = "首尾帧生成"
        labels = {
            "characters": "角色生成",
            "frames": _frame_label,
            "videos": "分镜视频生成",
        }
        meta["hitl_completed_stage"] = actual
        meta["hitl_next_stage"] = nxt
        meta["hitl_next_stage_label"] = labels.get(nxt, "最终视频拼接") if nxt else "最终视频拼接"

    # 注入 effective_user_requirement：force_ff2v_only=True 时（包含 video YAML
    # flf2v_supported=false 的自动强制路径）显示 hint+原始；否则等于原始 requirement。
    # 配置 Tab 据此让用户完整看到 LLM 实际收到的 requirement。
    try:
        from dramachain_agent.utils.requirement_hint import (
            compute_effective_user_requirement,
            resolve_effective_force_ff2v_only,
        )
        _effective_force = resolve_effective_force_ff2v_only(cfg)
        cfg["effective_user_requirement"] = compute_effective_user_requirement(
            cfg.get("requirement"),
            force_ff2v_only=_effective_force,
        )
    except Exception:
        pass  # 增强字段失败不影响任务详情主路径

    # ── advanced-mode 校正：meta.json 里的 multiref_enabled / composite_grid_enabled
    # 是 task 创建时落盘的，可能与子任务实际跑出来的模式不一致（旧任务 / 外部 CLI
    # 创建路径 / 字段被改写过 等）。前端复用时锁的就是这两个字段，错了会让
    # grid 任务被误锁成 standard。这里扫一眼子任务的 ``progress.advanced_video_mode``
    # （由 web/progress.py 综合 .temp_config.yaml + 磁盘产物得出，是最权威源），
    # 任一子任务跑出来是 grid / multiref → 强制 patch 任务级 config 字段。
    # 不写盘 meta.json，仅修改本次返回值，避免锁定历史 meta 的副作用。
    try:
        from ..progress import (
            _is_composite_grid_mode, _is_multiref_mode, _is_smartref_mode, _get_grid_strategy,
        )
        if bd and os.path.isdir(bd):
            inferred_smartref = False
            inferred_multiref = False
            inferred_grid = False
            inferred_strategy: str | None = None
            for entry in os.listdir(bd):
                sd = os.path.join(bd, entry)
                if not os.path.isdir(sd) or entry.startswith(("_shared__", ".")):
                    continue
                if _is_smartref_mode(sd):
                    inferred_smartref = True
                    break  # smartref 优先，不用再扫
                if _is_multiref_mode(sd):
                    inferred_multiref = True
                    break  # multiref 优先于 grid
                if _is_composite_grid_mode(sd):
                    inferred_grid = True
                    if not inferred_strategy:
                        inferred_strategy = _get_grid_strategy(sd)
            if inferred_smartref:
                if not cfg.get("smartref_enabled"):
                    cfg["smartref_enabled"] = True
                cfg["multiref_enabled"] = False
                cfg["composite_grid_enabled"] = False
            elif inferred_multiref:
                if not cfg.get("multiref_enabled"):
                    cfg["multiref_enabled"] = True
                cfg["composite_grid_enabled"] = False
            elif inferred_grid:
                if not cfg.get("composite_grid_enabled"):
                    cfg["composite_grid_enabled"] = True
                if inferred_strategy and not cfg.get("multi_panel_strategy"):
                    cfg["multi_panel_strategy"] = inferred_strategy
    except Exception:
        pass  # 校正失败不影响主路径
    return meta


@router.get("/api/tasks/{tid}/log")
async def api_get_log(tid: str, tail: int = 200):
    load_meta(tid)
    lp = log_path(tid)
    if not os.path.exists(lp):
        return {"log": ""}
    MAX_LINE = 2000
    with open(lp, "r", encoding="utf-8") as f:
        lines = f.readlines()
    # 先滤掉 moviepy/tqdm 进度条噪声，再取末尾 tail 行——否则末尾视窗会被编码进度刷屏、
    # 把真正的报错挤出去（"运行日志看不全"）。
    from ..helpers import strip_progress_bars
    lines, _dropped = strip_progress_bars(lines)
    truncated = []
    for ln in lines[-tail:]:
        if len(ln) > MAX_LINE:
            truncated.append(ln[:MAX_LINE] + f"... [truncated, total {len(ln)} chars]\n")
        else:
            truncated.append(ln)
    if _dropped:
        truncated.insert(0, f"[已折叠 {_dropped} 行视频编码进度条噪声]\n")
    return {"log": "".join(truncated)}


@router.post("/api/tasks/{tid}/cancel")
async def api_cancel_task(tid: str):
    lock = await get_task_lock(tid)
    async with lock:
        meta = load_meta(tid)
        if meta.get("status") not in ("running", "waiting_human"):
            raise HTTPException(400, "任务不在运行中")

        async def _kill_pid(p: int):
            try:
                pgid = os.getpgid(p)
                os.killpg(pgid, signal.SIGTERM)
                await asyncio.sleep(2)
                try:
                    os.killpg(pgid, 0)
                    os.killpg(pgid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            except ProcessLookupError:
                pass

        pid = meta.get("pid")
        if pid:
            await _kill_pid(pid)

        active_pids: dict = meta.get("active_pids", {})
        for sname, ap in list(active_pids.items()):
            await _kill_pid(ap)
        meta["active_pids"] = {}

        meta["status"] = "cancelled"
        meta["finished_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        write_json(meta_path(tid), meta)

        mark_running_subtasks_cancelled(meta)

    return {"status": "cancelled"}


@router.post("/api/tasks/{tid}/favorite")
async def api_toggle_favorite(tid: str):
    """切换任务收藏状态，同时物理移动 batch_dir。"""
    lock = await get_task_lock(tid)
    async with lock:
        meta = load_meta(tid)
        if meta.get("status") == "running":
            raise HTTPException(400, "运行中的任务不能切换收藏状态")

        new_fav = not meta.get("favorited", False)
        batch_dir = meta.get("batch_dir")

        if batch_dir and os.path.isdir(batch_dir):
            if new_fav:
                dest = os.path.join(FAVORITE_DIR, os.path.basename(batch_dir))
            else:
                dest = os.path.join(CURRENT_DIR, os.path.basename(batch_dir))
            if os.path.exists(dest):
                dest = dest + f"_{tid[:8]}"
            shutil.move(batch_dir, dest)
            replace_paths_in_tree(dest, batch_dir, dest)
            meta["batch_dir"] = dest

        meta["favorited"] = new_fav
        write_json(meta_path(tid), meta)
        return {"ok": True, "favorited": meta["favorited"]}


@router.post("/api/tasks/{tid}/rename")
async def api_rename_task(tid: str, body: dict):
    """重命名任务（别名），底层 task_id 和目录不变。"""
    new_name = (body.get("task_name") or "").strip()
    if not new_name:
        raise HTTPException(400, "任务名称不能为空")
    if len(new_name) > 100:
        raise HTTPException(400, "任务名称不能超过100个字符")
    if _task_name_exists(new_name, exclude_tid=tid):
        raise HTTPException(400, f"任务名重复：已存在同名任务「{new_name}」")
    meta = load_meta(tid)
    meta["task_name"] = new_name
    write_json(meta_path(tid), meta)
    return {"ok": True, "task_name": new_name}


def _do_archive_task(tid: str) -> dict:
    """核心归档逻辑（不加锁，调用方负责）。raise HTTPException on failure.

    返回 {"skipped": bool, "reason": str | None}，已归档/不存在时 skipped=True。
    单任务端点和批量端点都走这里。"""
    meta = read_json(meta_path(tid))
    if not isinstance(meta, dict) or "task_id" not in meta:
        return {"skipped": True, "reason": "任务不存在"}
    if meta.get("status") == "running":
        return {"skipped": True, "reason": "运行中的任务需先取消"}
    if meta.get("status") == "archived":
        return {"skipped": True, "reason": "任务已归档"}

    batch_dir = meta.get("batch_dir")
    if batch_dir and os.path.isdir(batch_dir):
        dest = os.path.join(ARCHIVE_DIR, os.path.basename(batch_dir))
        if os.path.exists(dest):
            dest = dest + f"_{tid[:8]}"
        shutil.move(batch_dir, dest)
        replace_paths_in_tree(dest, batch_dir, dest)
        meta["batch_dir"] = dest

    meta.pop("favorited", None)
    meta["status"] = "archived"
    meta["archived_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    write_json(meta_path(tid), meta)
    return {"skipped": False, "reason": None}


def _do_soft_delete_task(tid: str) -> dict:
    """核心软删除逻辑（不加锁）。返回同 _do_archive_task。"""
    meta = read_json(meta_path(tid))
    if not isinstance(meta, dict) or "task_id" not in meta:
        return {"skipped": True, "reason": "任务不存在"}
    if meta.get("status") == "running":
        return {"skipped": True, "reason": "运行中的任务需先取消"}
    if meta.get("status") == "deleted":
        return {"skipped": True, "reason": "任务已删除"}

    batch_dir = meta.get("batch_dir")
    if batch_dir and os.path.isdir(batch_dir):
        dest = os.path.join(DELETED_DIR, os.path.basename(batch_dir))
        if os.path.exists(dest):
            dest = dest + f"_{tid[:8]}"
        shutil.move(batch_dir, dest)
        replace_paths_in_tree(dest, batch_dir, dest)
        meta["batch_dir"] = dest

    meta.pop("favorited", None)
    meta["_pre_delete_status"] = meta.get("status")
    meta["status"] = "deleted"
    meta["deleted_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    write_json(meta_path(tid), meta)
    # 系列任务全删 → 一并清理系列记录
    _sid = meta.get("series_id")
    if _sid:
        try:
            from ..series_runner import cleanup_series_if_empty
            cleanup_series_if_empty(_sid)
        except Exception:
            pass
    return {"skipped": False, "reason": None}


@router.post("/api/tasks/{tid}/archive")
async def api_archive_task(tid: str):
    """归档任务：移动 batch_dir 到归档目录，meta 标记为 archived。"""
    lock = await get_task_lock(tid)
    async with lock:
        res = _do_archive_task(tid)
    if res["skipped"] and res["reason"] not in ("任务已归档",):
        # 真的失败（running 等），给前端 400
        if res["reason"] == "任务不存在":
            raise HTTPException(404, res["reason"])
        raise HTTPException(400, res["reason"])
    return {"ok": True}


@router.post("/api/tasks/{tid}/soft-delete")
async def api_soft_delete_task(tid: str):
    """假删除：将 batch_dir 移动到 delete任务/ 目录，meta 标记为 deleted。"""
    lock = await get_task_lock(tid)
    async with lock:
        res = _do_soft_delete_task(tid)
    if res["skipped"] and res["reason"] not in ("任务已删除",):
        if res["reason"] == "任务不存在":
            raise HTTPException(404, res["reason"])
        raise HTTPException(400, res["reason"])
    return {"ok": True}


def _check_task_ids(tids: list[str]) -> None:
    """批量接口先校验全部 id，任何一个不合法都整体拒绝（400），不做部分处理。"""
    for tid in tids:
        check_task_id(tid)


@router.post("/api/tasks/batch-archive")
async def api_batch_archive(req: BatchTidsRequest):
    """批量归档：逐 tid 加锁归档。运行中/已归档等会被 skipped 列出，不中断整体流程。"""
    _check_task_ids(req.task_ids)
    archived = 0
    skipped: list[dict] = []
    for tid in req.task_ids:
        lock = await get_task_lock(tid)
        async with lock:
            res = _do_archive_task(tid)
        if res["skipped"]:
            skipped.append({"task_id": tid, "reason": res["reason"]})
        else:
            archived += 1
    return {"archived": archived, "skipped": skipped,
            "message": f"已归档 {archived} 个任务" + (f"，{len(skipped)} 个跳过" if skipped else "")}


@router.post("/api/tasks/batch-soft-delete")
async def api_batch_soft_delete(req: BatchTidsRequest):
    """批量软删除：逐 tid 加锁删除。"""
    _check_task_ids(req.task_ids)
    deleted = 0
    skipped: list[dict] = []
    for tid in req.task_ids:
        lock = await get_task_lock(tid)
        async with lock:
            res = _do_soft_delete_task(tid)
        if res["skipped"]:
            skipped.append({"task_id": tid, "reason": res["reason"]})
        else:
            deleted += 1
    return {"deleted": deleted, "skipped": skipped,
            "message": f"已删除 {deleted} 个任务" + (f"，{len(skipped)} 个跳过" if skipped else "")}


@router.delete("/api/tasks/{tid}")
async def api_delete_task(tid: str):
    """永久删除任务（仅允许删除已归档任务）。"""
    meta = load_meta(tid)
    if meta.get("status") == "running":
        raise HTTPException(400, "请先取消运行中的任务")
    _sid = meta.get("series_id")
    batch_dir = meta.get("batch_dir")
    if batch_dir and os.path.isdir(batch_dir):
        shutil.rmtree(batch_dir)
    for p in (meta_path(tid), log_path(tid)):
        if os.path.exists(p):
            os.remove(p)
    td = os.path.join(WEB_TASKS_DIR, tid)
    if os.path.isdir(td):
        shutil.rmtree(td)
    # 系列任务全删 → 一并清理系列记录
    if _sid:
        try:
            from ..series_runner import cleanup_series_if_empty
            cleanup_series_if_empty(_sid)
        except Exception:
            pass
    return {"ok": True}


@router.post("/api/tasks/{tid}/restore")
async def api_restore_task(tid: str):
    """从归档恢复任务：移回 batch_dir 到当前任务目录，meta 标记为 finished。"""
    meta = load_meta(tid)
    if meta.get("status") != "archived":
        raise HTTPException(400, "只能恢复已归档的任务")

    batch_dir = meta.get("batch_dir")
    if batch_dir and os.path.isdir(batch_dir):
        dest = os.path.join(CURRENT_DIR, os.path.basename(batch_dir))
        if os.path.exists(dest):
            dest = dest + f"_{tid[:8]}"
        shutil.move(batch_dir, dest)
        replace_paths_in_tree(dest, batch_dir, dest)
        meta["batch_dir"] = dest

    meta["status"] = "finished"
    meta.pop("archived_at", None)
    write_json(meta_path(tid), meta)
    return {"ok": True}


@router.post("/api/tasks/{tid}/rerun")
async def api_rerun_task(tid: str):
    """原地重跑：清空中间产物后重新执行"""
    lock = await get_task_lock(tid)
    async with lock:
        meta = refresh_status(load_meta(tid))
        if meta.get("pipeline_type") == "custom":
            raise HTTPException(400, "自定义模式任务请在子任务级别操作重跑")
        cfg_data = meta.get("config", {})
        if cfg_data.get("human_in_loop"):
            hitl_reset_stage(meta)
        updated = launch_resume(meta, clean=True)
    return {"task_id": tid, "status": updated["status"]}


@router.post("/api/tasks/{tid}/rerun-from-shared")
async def api_rerun_from_shared(tid: str):
    """从共享阶段重跑：保留共享阶段产物，仅重建分支并重新执行后续流程。
    仅适用于 pipeline_type='shared' 且 keep_shared=True 的任务。"""
    lock = await get_task_lock(tid)
    async with lock:
        meta = refresh_status(load_meta(tid))
        pt = meta.get("pipeline_type", "")
        if pt != "shared":
            raise HTTPException(400, "仅共享模式任务支持此操作")
        cfg_data = meta.get("config", {})
        batch_dir = meta.get("batch_dir", "")
        if not batch_dir or not os.path.isdir(batch_dir):
            raise HTTPException(404, "找不到任务工作目录")
        if not effective_keep_shared(batch_dir, cfg_data):
            raise HTTPException(400, "仅在「保留共享目录」选项开启时可用（或批量目录 _batch_meta.json 未标记保留共享）")
        has_shared = any(
            e.startswith("_shared__") and os.path.isdir(os.path.join(batch_dir, e))
            for e in os.listdir(batch_dir)
        )
        if not has_shared:
            raise HTTPException(400, "未找到共享阶段目录，可能已被清理，请使用「原地重跑」")
        if cfg_data.get("human_in_loop"):
            hitl_reset_stage(meta)
        updated = launch_resume(meta, clean=False, rerun_from_shared=True)
    return {"task_id": tid, "status": updated["status"]}


@router.post("/api/tasks/{tid}/regenerate")
async def api_regenerate_task(tid: str, req: RegenerateRequest):
    """重新生成：从指定阶段起删除产物并重跑（保留该阶段之前已生成的产物）。

    - from_stage='llm_text'：等价于原地重跑（清空全部，含剧本分析）。
    - 其余阶段（characters/frames/videos）：删除该阶段及下游产物后断点续跑，
      流水线按"产物是否存在"重新生成对应阶段，上游产物原样复用。
    合并了原「原地重跑」与「从共享阶段重跑」两个入口。"""
    valid = {"llm_text", "characters", "frames", "videos"}
    if req.from_stage not in valid:
        raise HTTPException(400, f"无效的阶段: {req.from_stage}")
    lock = await get_task_lock(tid)
    async with lock:
        meta = refresh_status(load_meta(tid))
        if meta.get("pipeline_type") == "custom":
            raise HTTPException(400, "自定义模式任务请在子任务级别操作重新生成")
        cfg_data = meta.get("config", {})
        if cfg_data.get("human_in_loop"):
            hitl_reset_stage(meta)

        if req.from_stage == "llm_text":
            updated = launch_resume(meta, clean=True)
        else:
            batch_dir = meta.get("batch_dir", "")
            if not batch_dir or not os.path.isdir(batch_dir):
                raise HTTPException(404, "找不到任务工作目录")
            clean_batch_from_stage(batch_dir, req.from_stage)
            updated = launch_resume(meta, clean=False)
    return {"task_id": tid, "status": updated["status"], "from_stage": req.from_stage}


@router.post("/api/tasks/{tid}/resume")
async def api_resume_task(tid: str, req: ResumeRequest | None = None):
    """断点续跑：在已有进度基础上继续执行失败/未完成的子任务。
    可通过 body.judger 指定新的 Judger VLM 组件文件名，替换后续使用的裁判模型。"""
    lock = await get_task_lock(tid)
    async with lock:
        meta = refresh_status(load_meta(tid))
        if meta.get("pipeline_type") == "custom":
            raise HTTPException(400, "自定义模式任务请在子任务级别操作续跑")
        cfg_data = meta.get("config", {})

        if req and req.judger:
            sm = cfg_data.get("selection_mode", "")
            if sm in ("auto_fixed", "auto_adaptive"):
                swap_judger_config(meta, req.judger)

        if cfg_data.get("human_in_loop"):
            hitl_advance_stage(meta)

        # 续跑单集：仅断点续跑当前这一个任务自身（补跑失败/缺失部分、跳过已完成阶段）。
        # 系列级 / 组合级续跑由独立按钮（续跑系列 → /api/series/{id}/resume、
        # 续跑组合 → /api/series/{id}/resume-combo）显式触发，这里不再隐式转发，
        # 避免"续跑单集"误跑整条系列。
        updated = launch_resume(meta, clean=False)
    return {"task_id": tid, "status": updated["status"]}


@router.post("/api/tasks/{tid}/update-config")
async def api_update_task_config(tid: str, req: UpdateTaskConfigRequest):
    """更新任务配置（并行度、上传COS、自适应时长），仅限非运行中的任务。"""
    lock = await get_task_lock(tid)
    async with lock:
        meta = refresh_status(load_meta(tid))
        if meta.get("status") == "running":
            raise HTTPException(400, "任务正在运行中，无法修改配置")

        cfg_data = meta.setdefault("config", {})
        updated_fields = {}
        _nullable_fields = {"max_portrait_iterations", "max_frame_iterations", "max_video_iterations",
                            "stop_after_stage"}
        _valid_stop_stages = {"llm_text", "characters", "frames", "videos"}
        for field in ("parallel", "export", "generate_report", "keep_shared",
                       "adaptive_duration", "duration_aware_storyboard",
                       "judger_score_threshold", "max_judger_iterations",
                       "max_portrait_iterations", "max_frame_iterations", "max_video_iterations",
                       "stop_after_stage"):
            if field not in req.model_fields_set:
                continue
            val = getattr(req, field)
            if field == "stop_after_stage":
                if val == "":
                    val = None
                if val is not None and val not in _valid_stop_stages:
                    raise HTTPException(400, f"截止阶段必须为 {'/'.join(_valid_stop_stages)} 之一或留空")
            if val is None and field in _nullable_fields:
                cfg_data.pop(field, None)
                updated_fields[field] = None
            elif val is not None:
                cfg_data[field] = val
                updated_fields[field] = val
        if not updated_fields:
            raise HTTPException(400, "未提供需要更新的字段")

        write_json(meta_path(tid), meta)

        cfg_yaml_path = os.path.join(task_config_dir(tid, meta), "config.yaml")
        if os.path.isfile(cfg_yaml_path):
            try:
                with open(cfg_yaml_path, "r", encoding="utf-8") as f:
                    cfg_yaml = yaml.safe_load(f) or {}
                for k, v in updated_fields.items():
                    if v is None:
                        cfg_yaml.pop(k, None)
                    else:
                        cfg_yaml[k] = v
                with open(cfg_yaml_path, "w", encoding="utf-8") as f:
                    yaml.dump(cfg_yaml, f, default_flow_style=False, allow_unicode=True)
            except Exception:
                pass

        tc_fields = {k: v for k, v in updated_fields.items() if k in ("export", "generate_report", "adaptive_duration", "duration_aware_storyboard",
                                                                        "judger_score_threshold", "max_judger_iterations",
                                                                        "max_portrait_iterations", "max_frame_iterations", "max_video_iterations",
                                                                        "stop_after_stage")}
        if tc_fields:
            batch_dir = meta.get("batch_dir")
            if batch_dir and os.path.isdir(batch_dir):
                for entry in os.listdir(batch_dir):
                    if is_hidden_batch_entry(entry):
                        continue
                    tc_path = os.path.join(batch_dir, entry, ".temp_config.yaml")
                    if not os.path.isfile(tc_path):
                        continue
                    try:
                        with open(tc_path, "r", encoding="utf-8") as f:
                            tc = yaml.safe_load(f) or {}
                        for k, v in tc_fields.items():
                            if v is None:
                                tc.pop(k, None)
                            else:
                                tc[k] = v
                        with open(tc_path, "w", encoding="utf-8") as f:
                            yaml.dump(tc, f, default_flow_style=False, allow_unicode=True)
                    except Exception:
                        pass

        if "keep_shared" in updated_fields:
            batch_dir = meta.get("batch_dir")
            if batch_dir and os.path.isdir(batch_dir):
                bm_path = os.path.join(batch_dir, "_batch_meta.json")
                if os.path.isfile(bm_path):
                    try:
                        bm = read_json(bm_path) or {}
                        bm["keep_shared"] = updated_fields["keep_shared"]
                        write_json(bm_path, bm)
                    except Exception:
                        pass

    return {"task_id": tid, "updated": updated_fields, "message": "配置已更新"}


@router.get("/api/tasks/{tid}/shared-dirs")
async def api_get_shared_dirs(tid: str):
    """查询 shared 任务下所有 _shared__* 目录的存在状态及对应 script_id 列表。
    供前端表单校验共享产物是否存在，以决定是否允许添加新子任务。"""
    meta = load_meta(tid)
    pt = meta.get("pipeline_type") or meta.get("config", {}).get("pipeline_type", "")
    if pt != "shared":
        raise HTTPException(400, "仅共享模式任务支持此操作")

    batch_dir = meta.get("batch_dir", "")
    if not batch_dir or not os.path.isdir(batch_dir):
        raise HTTPException(404, "找不到任务工作目录")

    # 扫描所有 _shared__* 目录
    shared_dirs = []
    for entry in sorted(os.listdir(batch_dir)):
        if not entry.startswith("_shared__"):
            continue
        full_path = os.path.join(batch_dir, entry)
        if not os.path.isdir(full_path):
            continue
        script_id = entry[len("_shared__"):]
        shared_dirs.append({
            "script_id": script_id,
            "dir_name": entry,
            "exists": True,
        })

    # 读取 _batch_meta.json 获取所有 script_id（包括共享目录已被清理的）
    meta_file = os.path.join(batch_dir, "_batch_meta.json")
    all_script_ids = []
    split_point = None
    if os.path.isfile(meta_file):
        batch_meta = read_json(meta_file) or {}
        scripts = batch_meta.get("scripts", [])
        # scripts 格式为 [[script_id, script_text], ...]
        all_script_ids = [s[0] if isinstance(s, (list, tuple)) else s for s in scripts]
        split_point = batch_meta.get("split_point")

    # 补充 _batch_meta.json 中有但共享目录已被清理的 script_id
    existing_ids = {d["script_id"] for d in shared_dirs}
    for sid in all_script_ids:
        if sid not in existing_ids:
            shared_dirs.append({
                "script_id": sid,
                "dir_name": f"_shared__{sid}",
                "exists": False,
            })

    has_shared = any(d["exists"] for d in shared_dirs)

    # When split_point == "all" (every component has only one model),
    # no _shared__* directory was created during the initial run.
    # In this case, look for a completed branch directory that can serve
    # as the artifact source for new subtasks.
    fallback_branch = None
    if not has_shared and split_point == "all" and all_script_ids:
        for sid in all_script_ids:
            # Find a branch directory whose name ends with __<script_id>
            # and contains completed artifacts (characters.json as indicator).
            for entry in sorted(os.listdir(batch_dir)):
                full = os.path.join(batch_dir, entry)
                if (
                    not entry.startswith("_")
                    and os.path.isdir(full)
                    and entry.endswith(f"__{sid}")
                    and os.path.isfile(os.path.join(full, "characters.json"))
                ):
                    fallback_branch = entry
                    has_shared = True
                    # Mark this script_id as available via fallback
                    for d in shared_dirs:
                        if d["script_id"] == sid:
                            d["exists"] = True
                            d["fallback_branch"] = entry
                            break
                    else:
                        shared_dirs.append({
                            "script_id": sid,
                            "dir_name": f"_shared__{sid}",
                            "exists": True,
                            "fallback_branch": entry,
                        })
                    break

    return {
        "task_id": tid,
        "split_point": split_point,
        "shared_dirs": shared_dirs,
        "has_shared": has_shared,
        "fallback_branch": fallback_branch,
    }


@router.post("/api/tasks/{tid}/convert-to-custom")
async def api_convert_to_custom(tid: str):
    """Convert a shared-mode task to custom subtask mode (irreversible).

    - Validates: pipeline_type must be 'shared' and status must not be 'running'.
    - Updates meta.pipeline_type and meta.config.pipeline_type to 'custom'.
    - Creates batch_dir if it doesn't exist.
    - Clears HITL state markers if the task was in waiting_human state.
    - Generates _subtask_config.json for each existing subtask directory
      (skipping _shared__* dirs and hidden entries).
    """
    lock = await get_task_lock(tid)
    async with lock:
        meta = refresh_status(load_meta(tid))

        # ── Validation ──
        pt = meta.get("pipeline_type") or meta.get("config", {}).get("pipeline_type", "")
        if pt != "shared":
            raise HTTPException(400, "仅共享模式任务支持切换为自定义模式")
        if meta.get("status") == "running":
            raise HTTPException(400, "请先停止运行中的任务再切换模式")

        # ── Core mode switch ──
        meta["pipeline_type"] = "custom"
        cfg = meta.setdefault("config", {})
        cfg["pipeline_type"] = "custom"

        # ── Ensure batch_dir exists ──
        batch_dir = meta.get("batch_dir")
        if not batch_dir:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            safe_name = re.sub(r'[^\w\u4e00-\u9fff-]', '_', meta.get("task_name", "task"))[:40]
            batch_dir = os.path.join(CURRENT_DIR, f"{safe_name}_{tid}_{ts}")
            meta["batch_dir"] = batch_dir
        os.makedirs(batch_dir, exist_ok=True)

        # ── Clear HITL state if waiting_human ──
        if meta.get("status") == "waiting_human":
            meta["status"] = "idle"
            cfg.pop("stop_after_stage", None)
            cfg.pop("human_in_loop", None)

        # ── Generate _subtask_config.json for existing subtask dirs ──
        # Read _batch_meta.json for global defaults
        batch_meta_path = os.path.join(batch_dir, "_batch_meta.json")
        batch_meta = read_json(batch_meta_path) or {}

        for entry in os.listdir(batch_dir):
            entry_path = os.path.join(batch_dir, entry)
            if not os.path.isdir(entry_path):
                continue
            # Skip _shared__* dirs and hidden entries
            if entry.startswith("_shared__") or entry.startswith("_") or is_hidden_batch_entry(entry):
                continue

            sub_cfg_path = os.path.join(entry_path, "_subtask_config.json")
            if os.path.isfile(sub_cfg_path):
                continue  # Already has config, don't overwrite

            # Extract component info from .temp_config.yaml
            tc_path = os.path.join(entry_path, ".temp_config.yaml")
            tc = {}
            if os.path.isfile(tc_path):
                try:
                    with open(tc_path, "r", encoding="utf-8") as f:
                        tc = yaml.safe_load(f) or {}
                except Exception:
                    pass

            # Determine component file names from _component_sources or config
            sources = tc.get("_component_sources", {})
            llm_file = sources.get("llm", cfg.get("llm", [""])[0] if isinstance(cfg.get("llm"), list) else cfg.get("llm", ""))
            image_file = sources.get("image", cfg.get("image", [""])[0] if isinstance(cfg.get("image"), list) else cfg.get("image", ""))
            video_file = sources.get("video", cfg.get("video", [""])[0] if isinstance(cfg.get("video"), list) else cfg.get("video", ""))

            # Extract script_id from directory name (format: llm_image_video__script_id)
            script_id = ""
            if "__" in entry:
                script_id = entry.rsplit("__", 1)[-1]

            subtask_config = {
                "subtask_name": entry,
                "script_id": script_id,
                "llm": llm_file,
                "image": image_file,
                "video": video_file,
                "style": tc.get("style", cfg.get("style", "")),
                "requirement": tc.get("requirement", cfg.get("requirement", "")),
                "selection_mode": tc.get("selection_mode", cfg.get("selection_mode", "manual")),
                "character_candidate_count": tc.get("character_candidate_count", cfg.get("character_candidate_count", 1)),
                "frame_candidate_count": tc.get("frame_candidate_count", cfg.get("frame_candidate_count", 1)),
                "video_candidate_count": tc.get("video_candidate_count", cfg.get("video_candidate_count", 1)),
                "adaptive_duration": tc.get("adaptive_duration", cfg.get("adaptive_duration", False)),
                "duration_aware_storyboard": tc.get("duration_aware_storyboard", cfg.get("duration_aware_storyboard", False)),
                "export": tc.get("export", cfg.get("export", False)),
                "generate_report": tc.get("generate_report", cfg.get("generate_report", True)),
                "stop_after_stage": tc.get("stop_after_stage"),
                "judger": sources.get("judger", cfg.get("judger", "")),
            }
            write_json(sub_cfg_path, subtask_config)

        # ── Persist ──
        meta["active_pids"] = meta.get("active_pids", {})
        write_json(meta_path(tid), meta)

    return {"task_id": tid, "pipeline_type": "custom", "message": "已切换为自定义子任务模式"}


# ═══════════════════════════════════════════════════════════════
# 批量分享集合
# ═══════════════════════════════════════════════════════════════

@router.post("/api/share-collections")
async def api_create_share_collection(req: CreateShareCollectionRequest):
    """创建批量分享集合，返回集合 ID。"""
    _check_task_ids(req.task_ids)
    col_id = _uuid.uuid4().hex[:8]
    col_data = {
        "collection_id": col_id,
        "task_ids": req.task_ids,
        "title": req.title,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    col_path = os.path.join(SHARE_COLLECTIONS_DIR, f"{col_id}.json")
    write_json(col_path, col_data)
    return {"collection_id": col_id, "task_count": len(req.task_ids)}


@router.get("/api/share-collections/{col_id}")
async def api_get_share_collection(col_id: str):
    """获取分享集合详情及其包含的任务列表。"""
    if not re.fullmatch(r'[a-f0-9]{6,16}', col_id):
        raise HTTPException(400, "无效的集合 ID")
    col_path = os.path.join(SHARE_COLLECTIONS_DIR, f"{col_id}.json")
    if not os.path.isfile(col_path):
        raise HTTPException(404, "分享集合不存在或已过期")
    col_data = read_json(col_path)
    if not col_data:
        raise HTTPException(404, "分享集合数据损坏")

    tasks = []
    for tid in col_data.get("task_ids", []):
        try:
            meta = load_meta(tid)
        except Exception:
            continue
        meta = refresh_status(meta)
        item = {
            k: meta.get(k) for k in
            ("task_id", "task_name", "pipeline_type", "status",
             "submitted_at", "finished_at", "config", "run_mode")
        }
        item["favorited"] = False
        bd = meta.get("batch_dir")
        item["batch_dir_name"] = os.path.basename(bd) if bd else None
        _cfg = meta.get("config", {})
        _pt = meta.get("pipeline_type") or _cfg.get("pipeline_type")
        item["keep_shared_effective"] = (
            effective_keep_shared(bd, _cfg) if _pt == "shared" else False
        )
        tasks.append(item)

    return {
        "collection_id": col_data.get("collection_id", col_id),
        "title": col_data.get("title"),
        "created_at": col_data.get("created_at"),
        "tasks": tasks,
    }


# ── 任务分组 routes ──────────────────────────────────────────

@router.post("/api/tasks/batch-assign-group")
async def api_batch_assign_group(req: BatchAssignGroupRequest):
    """批量指派/取消分组。group_name 为 null 或空串时从组中移除。"""
    target = _normalize_group_name(req.group_name)
    if target is not None:
        target = _validate_group_name(target)
    _check_task_ids(req.task_ids)

    updated = 0
    skipped: list[dict] = []
    for tid in req.task_ids:
        lock = await get_task_lock(tid)
        async with lock:
            meta = read_json(meta_path(tid))
            if not isinstance(meta, dict) or "task_id" not in meta:
                skipped.append({"task_id": tid, "reason": "任务不存在"})
                continue
            if meta.get("status") == "deleted":
                skipped.append({"task_id": tid, "reason": "任务已删除"})
                continue
            if meta.get("group_name") == target:
                continue
            meta["group_name"] = target
            write_json(meta_path(tid), meta)
            updated += 1

    msg = f"已为 {updated} 个任务设置分组「{target}」" if target else f"已将 {updated} 个任务移出分组"
    return {"updated": updated, "skipped": skipped, "group_name": target, "message": msg}


@router.get("/api/groups")
async def api_list_groups():
    """列出所有分组及其成员数量。扫描所有 task meta 去重聚合，合并 _groups.json 元信息。"""
    from collections import defaultdict
    stats: dict[str, dict[str, int]] = defaultdict(lambda: {"task_count": 0, "archived_count": 0})
    # 每个分组的「开始时间」= 组内最早任务的 submitted_at（供前端下拉按开始时间排序）
    first_submitted: dict[str, str] = {}
    ungrouped_active = 0
    ungrouped_archived = 0

    for _tid, meta in iter_task_metas(include_deleted=False):
        name = meta.get("group_name") or None
        status = meta.get("status")
        is_archived = (status == "archived")
        if name is None:
            if is_archived:
                ungrouped_archived += 1
            else:
                ungrouped_active += 1
            continue
        if is_archived:
            stats[name]["archived_count"] += 1
        else:
            stats[name]["task_count"] += 1
        ts = meta.get("submitted_at")
        if ts:
            cur = first_submitted.get(name)
            if cur is None or ts < cur:
                first_submitted[name] = ts

    all_meta = load_groups_meta()
    # 合并 meta 信息；孤儿 meta（组里已无任务）也暴露出来，前端可以展示并让用户清理
    known_names = set(stats.keys()) | set(all_meta.keys())

    def _build(name: str) -> dict:
        s = stats.get(name, {"task_count": 0, "archived_count": 0})
        m = all_meta.get(name) or {}
        return {
            "name": name,
            "task_count": s["task_count"],
            "archived_count": s["archived_count"],
            "description": m.get("description") or "",
            "color": m.get("color") or "",
            "emoji": m.get("emoji") or "",
            "first_submitted_at": first_submitted.get(name) or "",
        }

    groups = sorted([_build(n) for n in known_names], key=lambda g: g["name"])
    return {
        "groups": groups,
        "ungrouped": {"task_count": ungrouped_active, "archived_count": ungrouped_archived},
    }


@router.post("/api/groups/rename")
async def api_rename_group(req: RenameGroupRequest):
    """将所有 group_name==old_name 的任务改为 new_name。同步迁移 meta entry。"""
    old = _validate_group_name(req.old_name)
    new = _validate_group_name(req.new_name)
    if old == new:
        return {"updated": 0, "message": "新旧名称相同，未做变更"}

    matched_tids = [tid for tid, m in iter_task_metas() if (m.get("group_name") or None) == old]

    updated = 0
    for tid in matched_tids:
        lock = await get_task_lock(tid)
        async with lock:
            meta = read_json(meta_path(tid))
            if not isinstance(meta, dict):
                continue
            if (meta.get("group_name") or None) != old:
                continue
            meta["group_name"] = new
            write_json(meta_path(tid), meta)
            updated += 1

    # 同步迁移 _groups.json 里的描述/颜色/emoji
    rename_group_meta(old, new)

    return {"updated": updated, "old_name": old, "new_name": new,
            "message": f"已将 {updated} 个任务从分组「{old}」迁移到「{new}」"}


@router.post("/api/groups/dissolve")
async def api_dissolve_group(req: DissolveGroupRequest):
    """解散分组：把所有成员的 group_name 置为 null，同时删除 meta entry。"""
    name = _validate_group_name(req.name)
    matched_tids = [tid for tid, m in iter_task_metas() if (m.get("group_name") or None) == name]

    updated = 0
    for tid in matched_tids:
        lock = await get_task_lock(tid)
        async with lock:
            meta = read_json(meta_path(tid))
            if not isinstance(meta, dict):
                continue
            if (meta.get("group_name") or None) != name:
                continue
            meta["group_name"] = None
            write_json(meta_path(tid), meta)
            updated += 1

    # 同步清理 _groups.json 里的 meta
    delete_group_meta(name)

    return {"updated": updated, "name": name,
            "message": f"已解散分组「{name}」，{updated} 个任务变为未分组"}


@router.patch("/api/groups/meta")
async def api_update_group_meta(req: UpdateGroupMetaRequest):
    """更新分组附加元信息（描述/颜色/emoji）。组不需要事先存在，首次编辑即创建 entry。"""
    name = _validate_group_name(req.name)
    patch: dict = {}
    if req.description is not None:
        desc = req.description.strip()
        patch["description"] = desc if desc else None  # 空串清空
    if req.color is not None:
        c = req.color.strip()
        patch["color"] = c if c else None
    if req.emoji is not None:
        e = req.emoji.strip()
        patch["emoji"] = e if e else None
    if not patch:
        return {"ok": True, "message": "无变更字段", "meta": upsert_group_meta(name, {})}
    entry = upsert_group_meta(name, patch)
    return {"ok": True, "name": name, "meta": entry, "message": "分组元信息已更新"}


# ─────────────────────────────────────────────────────────────────────
# Multi-episode series — recap + inherit endpoints
# ─────────────────────────────────────────────────────────────────────


def _resolve_primary_subtask(tid: str) -> tuple[str, str]:
    """Return (subtask_name, subtask_dir) for the task's primary subtask.

    "Primary" = the first non-hidden, non-shared subtask under batch_dir.
    For multi-episode v1 every task is single-subtask, so this is unambiguous.
    Raises HTTPException(404) when no subtask exists yet (pipeline still
    spinning up — recap and inherit Tabs are conditional on this anyway).
    """
    meta = load_meta(tid)
    bd = meta.get("batch_dir")
    if not bd or not os.path.isdir(bd):
        raise HTTPException(404, f"任务 {tid} 的 batch_dir 不存在")
    for entry in sorted(os.listdir(bd)):
        sd = os.path.join(bd, entry)
        if not os.path.isdir(sd) or is_hidden_batch_entry(entry):
            continue
        if entry.startswith("_shared__"):
            continue
        return entry, sd
    raise HTTPException(404, f"任务 {tid} 暂无可用 subtask")


@router.get("/api/tasks/{tid}/recap")
async def api_get_recap(tid: str):
    """Read episode_recap.txt + meta. 404 when no inheritance is set up."""
    _, sd = _resolve_primary_subtask(tid)
    from dramachain_agent.pipelines.inherited_assets import MANIFEST_FILENAME

    if not os.path.exists(os.path.join(sd, MANIFEST_FILENAME)):
        raise HTTPException(404, "本任务未配置跨集继承，无前情提要")

    recap_path = os.path.join(sd, "episode_recap.txt")
    meta_path_recap = os.path.join(sd, "episode_recap.meta.json")
    failed_path = os.path.join(sd, "episode_recap.FAILED.txt")

    text = ""
    status = "pending"
    error = None
    if os.path.exists(failed_path):
        status = "failed"
        try:
            with open(failed_path, "r", encoding="utf-8") as f:
                error = f.read().strip()
        except OSError:
            pass
    if os.path.exists(recap_path):
        try:
            with open(recap_path, "r", encoding="utf-8") as f:
                text = f.read()
            status = "success"
        except OSError as e:
            error = str(e)

    meta_block = read_json(meta_path_recap) or {}

    # Detect override vs auto from the manifest. Multi-select aware: the
    # recap is treated as user-override iff ANY previous_episodes entry has
    # a non-empty user_override_recap (since the pipeline's all-override
    # fast-path writes verbatim text). auto_enabled is True iff at least one
    # entry is auto-enabled (matches the pipeline's "any auto-enabled →
    # run LLM" semantics).
    is_override = False
    auto_enabled = True
    try:
        with open(os.path.join(sd, MANIFEST_FILENAME), "r", encoding="utf-8") as f:
            import json as _json
            man = _json.load(f)
        prev_list = (man or {}).get("previous_episodes") or []
        if not isinstance(prev_list, list) or not prev_list:
            # Fall back to legacy singular if plural isn't populated (loading
            # an old manifest before schema migration kicks in at the raw
            # JSON level).
            legacy = (man or {}).get("previous_episode") or {}
            prev_list = [legacy] if legacy else []
        if prev_list:
            is_override = any(
                isinstance(pe, dict) and bool(pe.get("user_override_recap"))
                for pe in prev_list
            )
            auto_enabled = any(
                isinstance(pe, dict) and bool(pe.get("auto_recap_enabled", True))
                for pe in prev_list
            )
    except (OSError, ValueError):
        pass

    if is_override:
        status = "user_override"
    elif not auto_enabled and not text:
        status = "disabled"

    return {
        "task_id": tid,
        "status": status,
        "text": text,
        "char_count": len(text),
        "meta": meta_block,
        "error": error,
        "auto_recap_enabled": auto_enabled,
        "is_user_override": is_override,
    }


@router.post("/api/tasks/{tid}/recap")
async def api_save_recap(tid: str, req: RecapSaveRequest):
    """User saves an edited recap. Persists into episode_recap.txt + sets the
    manifest's user_override_recap field so pipeline reruns won't blow it away.
    """
    _, sd = _resolve_primary_subtask(tid)
    from dramachain_agent.pipelines.inherited_assets import MANIFEST_FILENAME, MARKER_FILENAME

    manifest_path = os.path.join(sd, MANIFEST_FILENAME)
    if not os.path.exists(manifest_path):
        raise HTTPException(404, "未配置继承，无法保存 recap")

    text = (req.text or "").strip()
    if len(text) > 2000:
        text = text[:2000]

    # Write text file
    with open(os.path.join(sd, "episode_recap.txt"), "w", encoding="utf-8") as f:
        f.write(text)

    # Patch manifest's user_override_recap on EVERY previous_episodes entry
    # (and the legacy singular `previous_episode` for back-compat readers).
    # When multi-select is in play we treat the user's edit as applying to
    # the whole multi-source recap — the pipeline's all-override fast-path
    # then writes the user's text verbatim and skips the LLM. This is the
    # least-surprising behaviour for the Tab A edit UI which presents a
    # single text box rather than per-source overrides.
    import json as _json
    with open(manifest_path, "r", encoding="utf-8") as f:
        man = _json.load(f)
    prev_list = man.get("previous_episodes") or []
    if not isinstance(prev_list, list):
        prev_list = []
    legacy_single = man.get("previous_episode") or {}
    # If neither field has any entries, create a default singular shell so
    # the manifest still records that the user has supplied a hand-written
    # recap. The empty source_task_id mirrors the pre-multi-select behaviour.
    if not prev_list and not legacy_single:
        man["previous_episode"] = {
            "source_task_id": "",
            "auto_recap_enabled": True,
            "user_override_recap": text,
        }
        man["previous_episodes"] = [man["previous_episode"]]
    else:
        # Update every entry's user_override_recap, then mirror the first
        # entry back into the legacy singular field for older readers.
        if prev_list:
            for pe in prev_list:
                if isinstance(pe, dict):
                    pe["user_override_recap"] = text
            man["previous_episodes"] = prev_list
            man["previous_episode"] = dict(prev_list[0])
        else:
            # Only the legacy singular exists — promote it into a plural
            # list of 1 so subsequent reads stay consistent.
            legacy_single["user_override_recap"] = text
            man["previous_episode"] = legacy_single
            man["previous_episodes"] = [dict(legacy_single)]
    with open(manifest_path, "w", encoding="utf-8") as f:
        _json.dump(man, f, ensure_ascii=False, indent=2)

    # Also clear FAILED marker if present (recap is now "user-fixed")
    failed_path = os.path.join(sd, "episode_recap.FAILED.txt")
    if os.path.exists(failed_path):
        try:
            os.remove(failed_path)
        except OSError:
            pass

    # The manifest mtime just changed → on next pipeline run, the tampering
    # check would refuse to re-materialize. But that's correct behavior:
    # editing the recap is the *only* allowed mutation, and the recap is
    # NOT downstream of materialization — so we update the marker's recorded
    # mtime to the new value to keep the rest of inheritance consistent.
    marker_path = os.path.join(sd, MARKER_FILENAME)
    if os.path.exists(marker_path):
        try:
            with open(marker_path, "r", encoding="utf-8") as f:
                marker = _json.load(f)
            marker["manifest_mtime"] = os.path.getmtime(manifest_path)
            with open(marker_path, "w", encoding="utf-8") as f:
                _json.dump(marker, f, ensure_ascii=False, indent=2)
        except (OSError, ValueError):
            pass

    return {"ok": True, "char_count": len(text)}


@router.post("/api/tasks/{tid}/recap/regenerate")
async def api_regenerate_recap(tid: str):
    """Force recap LLM to re-run. Clears user_override_recap, deletes the txt
    file and FAILED marker. The next pipeline pass picks it up; if the task
    has already finished, the user must use 续跑 to actually re-run.
    """
    _, sd = _resolve_primary_subtask(tid)
    from dramachain_agent.pipelines.inherited_assets import MANIFEST_FILENAME

    manifest_path = os.path.join(sd, MANIFEST_FILENAME)
    if not os.path.exists(manifest_path):
        raise HTTPException(404, "未配置继承，无法重新生成 recap")

    # Clear user_override_recap on BOTH the plural and the legacy singular
    # form so the next pipeline pass falls into the LLM regeneration branch
    # consistently regardless of which field a reader consults.
    import json as _json
    with open(manifest_path, "r", encoding="utf-8") as f:
        man = _json.load(f)
    prev_list = man.get("previous_episodes") or []
    if isinstance(prev_list, list):
        for pe in prev_list:
            if isinstance(pe, dict):
                pe["user_override_recap"] = None
        man["previous_episodes"] = prev_list
    if man.get("previous_episode"):
        man["previous_episode"]["user_override_recap"] = None
    with open(manifest_path, "w", encoding="utf-8") as f:
        _json.dump(man, f, ensure_ascii=False, indent=2)

    for fname in ("episode_recap.txt", "episode_recap.FAILED.txt", "episode_recap.meta.json"):
        p = os.path.join(sd, fname)
        if os.path.exists(p):
            try:
                os.remove(p)
            except OSError:
                pass

    return {"ok": True, "message": "recap 已清除，下次续跑或直接重抽 storyboard 时会重新生成"}


@router.get("/api/tasks/{tid}/inherited-assets")
async def api_get_inherited_assets(tid: str):
    """Return manifest + materialization report + broken-inheritance status."""
    _, sd = _resolve_primary_subtask(tid)
    from dramachain_agent.pipelines.inherited_assets import (
        MANIFEST_FILENAME,
        REPORT_FILENAME,
        detect_broken_inheritance,
    )

    manifest_path = os.path.join(sd, MANIFEST_FILENAME)
    if not os.path.exists(manifest_path):
        raise HTTPException(404, "本任务未配置跨集继承")

    import json as _json
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = _json.load(f)

    report = read_json(os.path.join(sd, REPORT_FILENAME)) or {}
    broken = detect_broken_inheritance(sd, transitive=True)

    return {
        "task_id": tid,
        "manifest": manifest,
        "report": report,
        "broken": broken,
    }


@router.post("/api/tasks/{tid}/inherit/rematerialize")
async def api_rematerialize_inherited(tid: str):
    """Delete the .inherited_materialized marker so the pipeline rebuilds
    inherited assets on next run. Idempotent.

    Note: this does NOT trigger storyboard re-run. Users who also want
    storyboard to re-run must use the existing 续跑 + reuse_stage flow.
    """
    _, sd = _resolve_primary_subtask(tid)
    from dramachain_agent.pipelines.inherited_assets import MANIFEST_FILENAME, MARKER_FILENAME

    if not os.path.exists(os.path.join(sd, MANIFEST_FILENAME)):
        raise HTTPException(404, "本任务未配置跨集继承")

    marker = os.path.join(sd, MARKER_FILENAME)
    if os.path.exists(marker):
        try:
            os.remove(marker)
        except OSError as e:
            raise HTTPException(500, f"删除标记文件失败：{e}")

    return {
        "ok": True,
        "message": "已清除物化标记。下次 pipeline 启动时会重新物化。",
    }


@router.get("/api/tasks/{tid}/next-episode-prefill")
async def api_next_episode_prefill(tid: str):
    """Build a draft inherited_assets manifest for "再起下一集".

    Strategy:
      a. ``source_tasks`` = current task's ``inherited_from`` ∪ {current self}
         (i.e. previous episode's pool plus the current task — natural accumulation)
      b. ``previous_episode`` = current self
      c. Default carry: every character/key_element this task ended with;
         source field points at the most-recent source for each item (current self).
      d. Style: inherits this task's style source.
      e. Script: empty — user pastes the new episode.
    """
    _, sd = _resolve_primary_subtask(tid)
    meta = load_meta(tid)

    # Find the candidate_id for the current subtask
    sname = os.path.basename(sd)
    self_cid = f"{tid}::{sname}"

    # Read characters + key_elements + ref_images from current task to seed defaults
    import json as _json
    new_source_tasks = [{
        "task_id": self_cid,
        "task_name": (meta.get("task_name") or tid) + "/" + sname,
        "working_dir": sd,
    }]

    # Pull existing inherited_from to extend the pool
    from dramachain_agent.pipelines.inherited_assets import MANIFEST_FILENAME
    existing_manifest_path = os.path.join(sd, MANIFEST_FILENAME)
    if os.path.exists(existing_manifest_path):
        try:
            with open(existing_manifest_path, "r", encoding="utf-8") as f:
                existing = _json.load(f)
            for st in existing.get("source_tasks", []):
                if not any(s["task_id"] == st["task_id"] for s in new_source_tasks):
                    new_source_tasks.append(st)
        except (OSError, ValueError):
            pass

    # Build character defaults from self's characters.json
    char_inherits: list[dict] = []
    chars_path = os.path.join(sd, "characters.json")
    if os.path.exists(chars_path):
        try:
            with open(chars_path, "r", encoding="utf-8") as f:
                chars = _json.load(f)
            for c in chars:
                char_inherits.append({
                    "source_name": c.get("identifier_in_scene", ""),
                    "rename_to": None,
                    "portrait_source_task_id": self_cid,
                    "static_features_source_task_id": self_cid,
                    "carry_static_features": True,
                    "carry_portraits": True,
                    "static_features_override": None,
                    "regenerate_portrait": False,
                })
        except (OSError, ValueError):
            pass

    # Build key_elements defaults
    ke_inherits: list[dict] = []
    ke_path = os.path.join(sd, "key_elements_registry.json")
    if os.path.exists(ke_path):
        try:
            with open(ke_path, "r", encoding="utf-8") as f:
                ke = _json.load(f)
            for name in ke.keys():
                ke_inherits.append({
                    "source_task_id": self_cid,
                    "source_name": name,
                    "rename_to": None,
                })
        except (OSError, ValueError):
            pass

    # Reference images (renumbered automatically; here we just list the source indices)
    ref_inherits: list[dict] = []
    ref_dir = os.path.join(sd, "script_reference_images")
    if os.path.isdir(ref_dir):
        for entry in sorted(os.listdir(ref_dir)):
            stem, _ = os.path.splitext(entry)
            try:
                idx = int(stem)
            except ValueError:
                continue
            ref_inherits.append({
                "source_task_id": self_cid,
                "source_index": idx,
                "label_override": None,
            })

    draft = {
        "version": 1,
        "source_tasks": new_source_tasks,
        "characters": char_inherits,
        "key_elements": ke_inherits,
        "script_reference_images": ref_inherits,
        "style": {"source_task_id": self_cid},
        # Emit the plural form (preferred). The schema validator mirrors this
        # back into the singular field for any legacy reader still reaching
        # for `previous_episode`.
        "previous_episodes": [{
            "source_task_id": self_cid,
            "auto_recap_enabled": True,
            "user_override_recap": None,
        }],
    }
    return {"task_id": tid, "draft": draft}
