"""Subprocess management, HITL stage control, Judger config swapping,
directory cleanup, and artifact copying utilities."""

import json
import logging
import os
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime

import yaml
from fastapi import HTTPException

from dramachain_agent.paths import AGENT_HOME, SOURCE_ROOT, add_source_root_to_pythonpath

from .config import COMP_DIR, child_path
from .helpers import (
    find_batch_dir,
    is_alive,
    is_hidden_batch_entry,
    log_path,
    load_meta,
    meta_path,
    read_json,
    task_config_dir,
    write_json,
)

# ── Constants ─────────────────────────────────────────────────

_KEEP_FILES = {".temp_config.yaml", "script.txt", "style.txt", "language.txt", "user_requirement.txt",
               "_batch_meta.json", "_subtask_config.json"}

HITL_STAGE_ORDER = ["characters", "frames", "videos", None]

# 上游 sibling sharing — copy_upstream_artifacts 把这些目录 / 文件从一个子任务
# 复用到另一个子任务（同任务内 fork 用）。
#   - character_portraits/  : 标准角色肖像（所有路线共用）
#   - key_elements/         : multiref 全套（scenes + props）+ grid / keyframe
#                             路线的场景图（scenes_only 过滤后只含 scene 子目录）
_SHARE_UPSTREAM_DIRS = ("character_portraits", "key_elements")
# 顶层文件中：
#   - key_elements_registry.json 是 LLM 抽取出的元素清单（含 description / views /
#     image_paths）。multiref / grid 路线都用；缺它会触发 _extract_key_elements
#     重新做 LLM 抽取与图像生成。
_SHARE_UPSTREAM_FILES = (
    "characters.json",
    "storyboard.json",
    "camera_tree.json",
    "key_elements_registry.json",
)


# ── Config refresh on rerun ───────────────────────────────────

def _refresh_temp_config(sd: str):
    """Re-assemble component YAML configs from disk for a subtask directory.

    Reads ``_component_sources`` from the existing ``.temp_config.yaml``
    (or falls back to ``_subtask_config.json``) to determine which YAML
    files were originally used, then calls ``assemble_config`` to read the
    *current* version of those files.  Only ``chat_model``,
    ``image_generator``, ``video_generator`` (and ``judger`` if tracked)
    are replaced; all other settings are preserved.
    """
    tc_path = os.path.join(sd, ".temp_config.yaml")
    if not os.path.isfile(tc_path):
        return

    try:
        with open(tc_path, "r", encoding="utf-8") as f:
            old_cfg = yaml.safe_load(f) or {}
    except Exception:
        return

    sources = old_cfg.get("_component_sources")
    if not sources:
        sub_cfg_path = os.path.join(sd, "_subtask_config.json")
        sub_cfg = read_json(sub_cfg_path) if os.path.isfile(sub_cfg_path) else None
        if sub_cfg and sub_cfg.get("llm") and sub_cfg.get("image") and sub_cfg.get("video"):
            sources = {
                "llm": sub_cfg["llm"],
                "image": sub_cfg["image"],
                "video": sub_cfg["video"],
            }
            if sub_cfg.get("judger"):
                sources["judger"] = sub_cfg["judger"]

    if not sources or not all(sources.get(k) for k in ("llm", "image", "video")):
        logging.warning("无法刷新配置 (缺少 _component_sources): %s", sd)
        return

    try:
        from dramachain_agent.batch import assemble_config
        fresh = assemble_config(
            sources["llm"], sources["image"], sources["video"],
            judger_file=sources.get("judger"),
        )
    except Exception as exc:
        logging.warning("重新组装配置失败 (%s): %s", sd, exc)
        return

    for key in ("chat_model", "image_generator", "video_generator", "judger", "_component_sources"):
        if key in fresh:
            old_cfg[key] = fresh[key]

    try:
        with open(tc_path, "w", encoding="utf-8") as f:
            yaml.dump(old_cfg, f, default_flow_style=False, allow_unicode=True)
        logging.info("已刷新组件配置: %s", sd)
    except Exception as exc:
        logging.warning("写回 .temp_config.yaml 失败 (%s): %s", sd, exc)


# ── Directory cleanup ─────────────────────────────────────────

def clean_subtask_dir(sd: str):
    """Remove all intermediate artifacts from a subtask working directory,
    keeping only the config and input text files so --resume treats it as incomplete."""
    if not os.path.isdir(sd):
        return
    for entry in os.listdir(sd):
        if entry in _KEEP_FILES:
            continue
        fp = os.path.join(sd, entry)
        if os.path.isdir(fp):
            shutil.rmtree(fp)
        else:
            os.remove(fp)


def clean_batch_dir(batch_dir: str):
    """Clean all subtask intermediate artifacts in a batch directory."""
    if not batch_dir or not os.path.isdir(batch_dir):
        return
    summary_path = os.path.join(batch_dir, "batch_summary.json")
    if os.path.exists(summary_path):
        os.remove(summary_path)
    for entry in sorted(os.listdir(batch_dir)):
        sd = os.path.join(batch_dir, entry)
        if not os.path.isdir(sd) or is_hidden_batch_entry(entry):
            continue
        clean_subtask_dir(sd)


def clean_shared_batch_for_rerun(batch_dir: str):
    """Clean a shared-pipeline batch directory for full rerun.

    - ``_shared__*`` directories are cleaned (contents removed, directory kept)
      so that ``--resume`` detects them as needing re-execution.
    - Branch directories (non-``_shared__``) are **deleted entirely** so they
      disappear from the subtask list and get recreated after the shared stage.
    - ``batch_summary.json`` is removed; ``_batch_meta.json`` is preserved.
    """
    if not batch_dir or not os.path.isdir(batch_dir):
        return
    for fname in ("batch_summary.json",):
        fp = os.path.join(batch_dir, fname)
        if os.path.exists(fp):
            os.remove(fp)
    for entry in sorted(os.listdir(batch_dir)):
        sd = os.path.join(batch_dir, entry)
        if not os.path.isdir(sd) or is_hidden_batch_entry(entry):
            continue
        if entry.startswith("_shared__"):
            clean_subtask_dir(sd)
        else:
            shutil.rmtree(sd, ignore_errors=True)


def clean_branches_for_shared_rerun(batch_dir: str):
    """Clean only branch directories, preserving shared stage artifacts.

    Used for "从共享阶段重跑": keeps ``_shared__*`` directories fully intact
    (all artifacts preserved) and deletes all branch directories so they get
    recreated from the existing shared data.

    ``--resume`` will detect the shared dirs as needing re-branching (no
    ``.pipeline_run_state.json``), re-run the pipeline (which skips generation
    since artifacts exist), then copy to new branches and execute them.
    """
    if not batch_dir or not os.path.isdir(batch_dir):
        return
    for fname in ("batch_summary.json",):
        fp = os.path.join(batch_dir, fname)
        if os.path.exists(fp):
            os.remove(fp)
    for entry in sorted(os.listdir(batch_dir)):
        sd = os.path.join(batch_dir, entry)
        if not os.path.isdir(sd) or is_hidden_batch_entry(entry):
            continue
        if entry.startswith("_shared__"):
            pass
        else:
            shutil.rmtree(sd, ignore_errors=True)


# ── Per-stage regeneration cleanup ────────────────────────────
# 「重新生成」按阶段清理：删除目标阶段及其下游产物、保留上游，再配合 --resume
# 让流水线按"产物是否存在"重新生成（characters / key_elements / frames / videos
# 阶段的跳过判定均基于产物存在性，已确认）。产物分层与 copy_reuse_artifacts 对称
# （后者是"拷贝到某阶段为止"，此处是"删除某阶段及之后"）。
#
# 范式说明：multiref2v / smartref2v 不产出 shot 级首尾帧（元素参考图在
# character/image 阶段产出于 key_elements/），故其 frames 档无意义——前端不展示
# frames 选项；后端 _clean_frame_products 对这两种范式是 no-op，安全。

_REGEN_STAGES = ("characters", "frames", "videos")  # llm_text 走整体 clean=True


def _rm_file(p: str):
    try:
        if os.path.isfile(p):
            os.remove(p)
    except OSError:
        pass


def _rm_dir(p: str):
    if os.path.isdir(p):
        shutil.rmtree(p, ignore_errors=True)


def _clean_video_products(wd: str):
    """删除视频阶段产物：每 shot 视频/候选/选择/判定/编辑 + 顶层最终拼接视频。"""
    _rm_file(os.path.join(wd, "final_video.mp4"))
    _rm_file(os.path.join(wd, "final_video_report.json"))
    _rm_file(os.path.join(wd, "selection.json"))
    shots = os.path.join(wd, "shots")
    if not os.path.isdir(shots):
        return
    for sn in os.listdir(shots):
        sp = os.path.join(shots, sn)
        if not os.path.isdir(sp):
            continue
        _rm_file(os.path.join(sp, "video.mp4"))
        _rm_dir(os.path.join(sp, "video_candidates"))
        _rm_file(os.path.join(sp, "video_judge_result.json"))
        _rm_file(os.path.join(sp, "video_selector_output.json"))
        _rm_dir(os.path.join(sp, "video_edits"))


def _clean_frame_products(wd: str):
    """删除分镜帧阶段产物：首尾帧/候选/选择/判定/编辑 + 多宫格 grid 产物 + frame_selection。
    multiref2v / smartref2v 任务无这些产物，整体 no-op。"""
    _rm_file(os.path.join(wd, "frame_selection.json"))
    shots = os.path.join(wd, "shots")
    if not os.path.isdir(shots):
        return
    for sn in os.listdir(shots):
        sp = os.path.join(shots, sn)
        if not os.path.isdir(sp):
            continue
        for ft in ("first_frame", "last_frame"):
            _rm_file(os.path.join(sp, f"{ft}.png"))
            _rm_dir(os.path.join(sp, f"{ft}_candidates"))
            _rm_file(os.path.join(sp, f"{ft}_selector_output.json"))
            _rm_file(os.path.join(sp, f"{ft}_judge_result.json"))
            _rm_dir(os.path.join(sp, f"{ft}_edits"))
        _rm_file(os.path.join(sp, "composite_grid.png"))
        _rm_dir(os.path.join(sp, "grid_panels"))


def _clean_character_products(wd: str):
    """删除角色/元素图像阶段产物：立绘 + 元素参考图。保留 LLM 文本设计
    （characters.json / key_elements_registry.json），仅重做图像、不重抽文本。"""
    _rm_dir(os.path.join(wd, "character_portraits"))
    _rm_file(os.path.join(wd, "character_portraits_registry.json"))
    _rm_dir(os.path.join(wd, "key_elements"))


def clean_from_stage(wd: str, from_stage: str):
    """删除 from_stage 及其所有下游阶段的产物（保留上游）。
    from_stage ∈ {characters, frames, videos}（llm_text 由整体 clean 处理）。"""
    if from_stage not in _REGEN_STAGES:
        raise ValueError(f"Invalid from_stage: {from_stage}")
    lvl = _REGEN_STAGES.index(from_stage)
    _clean_video_products(wd)            # videos 是最下游，任何档都删
    if lvl <= 1:
        _clean_frame_products(wd)
    if lvl <= 0:
        _clean_character_products(wd)


def clean_batch_from_stage(batch_dir: str, from_stage: str):
    """对批量目录下所有子任务（共享目录 _shared__* + 各分支）按阶段清理。
    对不含该阶段产物的目录（如共享目录里没有视频）是 no-op。"""
    if not batch_dir or not os.path.isdir(batch_dir):
        return
    summary = os.path.join(batch_dir, "batch_summary.json")
    if os.path.exists(summary):
        os.remove(summary)
    for entry in sorted(os.listdir(batch_dir)):
        d = os.path.join(batch_dir, entry)
        if not os.path.isdir(d) or is_hidden_batch_entry(entry):
            continue
        clean_from_stage(d, from_stage)


# ── HITL stage management ─────────────────────────────────────

def hitl_set_stop_stage(meta: dict, stage: str | None):
    """Set stop_after_stage in meta and config.yaml."""
    cfg = meta.get("config", {})
    cfg["stop_after_stage"] = stage
    meta["config"] = cfg
    write_json(meta_path(meta["task_id"]), meta)

    tid = meta["task_id"]
    cfg_path = os.path.join(task_config_dir(tid, meta), "config.yaml")
    if os.path.isfile(cfg_path):
        with open(cfg_path, "r", encoding="utf-8") as f:
            yaml_cfg = yaml.safe_load(f) or {}
        if stage:
            yaml_cfg["stop_after_stage"] = stage
        else:
            yaml_cfg.pop("stop_after_stage", None)
        with open(cfg_path, "w", encoding="utf-8") as f:
            yaml.dump(yaml_cfg, f, default_flow_style=False, allow_unicode=True)


def hitl_advance_stage(meta: dict):
    """Advance stop_after_stage based on the pipeline's actual completed stage."""
    actual_completed = get_actual_completed_stage(meta)
    non_none_stages = [s for s in HITL_STAGE_ORDER if s is not None]
    if actual_completed and actual_completed in non_none_stages:
        idx = HITL_STAGE_ORDER.index(actual_completed)
        next_stop = HITL_STAGE_ORDER[idx + 1] if idx + 1 < len(HITL_STAGE_ORDER) else None
    else:
        next_stop = HITL_STAGE_ORDER[0]
    hitl_set_stop_stage(meta, next_stop)


def get_actual_completed_stage(meta: dict) -> str | None:
    """Read the actual completed_stage from the pipeline run state files."""
    batch_dir = meta.get("batch_dir") or find_batch_dir(meta["task_id"], meta)
    if not batch_dir or not os.path.isdir(batch_dir):
        return None
    for entry in os.listdir(batch_dir):
        if is_hidden_batch_entry(entry):
            continue
        state_path = os.path.join(batch_dir, entry, ".pipeline_run_state.json")
        if os.path.isfile(state_path):
            state = read_json(state_path)
            if state and state.get("completed_stage"):
                return state["completed_stage"]
    return None


def hitl_reset_stage(meta: dict):
    """Reset HITL stop_after_stage to the first checkpoint (for rerun)."""
    hitl_set_stop_stage(meta, "characters")


# ── Judger config swap ────────────────────────────────────────

def swap_judger_config(meta: dict, new_judger_filename: str):
    """在续跑前替换 judger 配置：更新 meta、config.yaml、_batch_meta.json 及各分支 .temp_config.yaml。"""
    judger_path = child_path(os.path.join(COMP_DIR, "judger"), new_judger_filename, "Judger 配置文件名")
    if not os.path.isfile(judger_path):
        raise HTTPException(404, f"Judger 配置文件不存在: {new_judger_filename}")

    with open(judger_path, "r", encoding="utf-8") as jf:
        new_judger_dict = yaml.safe_load(jf)

    tid = meta["task_id"]
    cfg_data = meta.setdefault("config", {})
    cfg_data["judger"] = new_judger_filename
    cfg_data["judger_dict"] = new_judger_dict

    cfg_yaml_path = os.path.join(task_config_dir(tid, meta), "config.yaml")
    if os.path.isfile(cfg_yaml_path):
        with open(cfg_yaml_path, "r", encoding="utf-8") as f:
            cfg_yaml = yaml.safe_load(f) or {}
        cfg_yaml["judger"] = new_judger_dict
        with open(cfg_yaml_path, "w", encoding="utf-8") as f:
            yaml.dump(cfg_yaml, f, default_flow_style=False, allow_unicode=True)

    batch_dir = meta.get("batch_dir")
    if batch_dir and os.path.isdir(batch_dir):
        bm_path = os.path.join(batch_dir, "_batch_meta.json")
        if os.path.isfile(bm_path):
            with open(bm_path, "r", encoding="utf-8") as f:
                bm = json.load(f)
            bm["judger_file"] = new_judger_filename
            bm["judger_dict"] = new_judger_dict
            with open(bm_path, "w", encoding="utf-8") as f:
                json.dump(bm, f, ensure_ascii=False, indent=2)

        for entry in os.listdir(batch_dir):
            if is_hidden_batch_entry(entry):
                continue
            tc_path = os.path.join(batch_dir, entry, ".temp_config.yaml")
            if os.path.isfile(tc_path):
                with open(tc_path, "r", encoding="utf-8") as f:
                    tc = yaml.safe_load(f) or {}
                tc["judger"] = new_judger_dict
                with open(tc_path, "w", encoding="utf-8") as f:
                    yaml.dump(tc, f, default_flow_style=False, allow_unicode=True)

    write_json(meta_path(tid), meta)
    logging.info("Judger 配置已替换: %s → %s", tid, new_judger_filename)


# ── Subprocess launching ──────────────────────────────────────

def launch_resume(meta: dict, clean: bool, *, rerun_from_shared: bool = False) -> dict:
    """Rerun (clean=True) or resume (clean=False) an existing task in-place.

    When *rerun_from_shared* is True, only branch directories are deleted while
    shared stage artifacts are preserved.  ``--resume`` then re-branches from
    the existing shared data without regenerating shared artifacts.
    Returns updated meta dict."""
    tid = meta["task_id"]
    old_pid = meta.get("pid")
    if old_pid:
        try:
            os.waitpid(old_pid, os.WNOHANG)
        except ChildProcessError:
            pass
    if old_pid and is_alive(old_pid):
        if meta.get("status") == "running":
            raise HTTPException(400, "任务进程仍在运行中，请先点击「取消任务」后再执行重跑")
        try:
            os.killpg(os.getpgid(old_pid), signal.SIGTERM)
            time.sleep(2)
            if is_alive(old_pid):
                os.killpg(os.getpgid(old_pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        meta.pop("pid", None)
        write_json(meta_path(tid), meta)

    batch_dir = meta.get("batch_dir")
    if not batch_dir:
        batch_dir = find_batch_dir(tid, meta)
        if batch_dir:
            meta["batch_dir"] = batch_dir
            write_json(meta_path(tid), meta)

    if batch_dir and os.path.isdir(batch_dir):
        if clean or rerun_from_shared:
            is_shared = meta.get("pipeline_type", "shared") == "shared"
            if rerun_from_shared and is_shared:
                clean_branches_for_shared_rerun(batch_dir)
            elif is_shared:
                # Check if any _shared__ directories exist.  When split_point
                # is "all" (single combo), no _shared__ dir was created during
                # the initial run.  In that case fall back to clean_batch_dir
                # which preserves directory structure so --resume can detect
                # incomplete branches.
                has_shared_dirs = any(
                    e.startswith("_shared__") and os.path.isdir(os.path.join(batch_dir, e))
                    for e in os.listdir(batch_dir)
                )
                if has_shared_dirs:
                    clean_shared_batch_for_rerun(batch_dir)
                else:
                    clean_batch_dir(batch_dir)
            else:
                clean_batch_dir(batch_dir)

        # 续跑/重跑一律从磁盘重新读取 component YAML 覆盖 .temp_config.yaml 中的
        # chat_model / image_generator / video_generator / judger 四个 key，
        # 让用户更新 configs/components/ 下的 YAML 后续跑即可生效（常见场景：
        # 换同一模型版本的不同服务商接口，如 azure ↔ openai 直连）。
        # 必须在 candidate_overrides / runtime_flags 之前，避免刷新覆盖这些覆写。
        for _entry in os.listdir(batch_dir):
            if is_hidden_batch_entry(_entry):
                continue
            _sd = os.path.join(batch_dir, _entry)
            if os.path.isdir(_sd) and os.path.isfile(os.path.join(_sd, ".temp_config.yaml")):
                _refresh_temp_config(_sd)

        old_summary = os.path.join(batch_dir, "batch_summary.json")
        if os.path.exists(old_summary):
            os.remove(old_summary)

        cfg_data = meta.get("config", {})

        co = {}
        for k in ("character_candidate_count", "frame_candidate_count", "video_candidate_count"):
            v = cfg_data.get(k)
            if v is not None:
                co[k] = v
        if co:
            batch_meta_path = os.path.join(batch_dir, "_batch_meta.json")
            if os.path.isfile(batch_meta_path):
                try:
                    bm = read_json(batch_meta_path) or {}
                    if bm.get("candidate_overrides") != co:
                        bm["candidate_overrides"] = co
                        write_json(batch_meta_path, bm)
                except Exception:
                    pass
            from dramachain_agent.batch import apply_candidate_overrides
            for entry in os.listdir(batch_dir):
                if is_hidden_batch_entry(entry):
                    continue
                tc_path = os.path.join(batch_dir, entry, ".temp_config.yaml")
                if not os.path.isfile(tc_path):
                    continue
                try:
                    with open(tc_path, "r", encoding="utf-8") as f:
                        tc = yaml.safe_load(f) or {}
                    apply_candidate_overrides(tc, co)
                    with open(tc_path, "w", encoding="utf-8") as f:
                        yaml.dump(tc, f, default_flow_style=False, allow_unicode=True)
                except Exception:
                    pass

        # ── Sync keep_shared from meta.config → _batch_meta.json
        if cfg_data.get("keep_shared") is not None:
            batch_meta_path = os.path.join(batch_dir, "_batch_meta.json")
            if os.path.isfile(batch_meta_path):
                try:
                    bm = read_json(batch_meta_path) or {}
                    if bm.get("keep_shared") != cfg_data["keep_shared"]:
                        bm["keep_shared"] = cfg_data["keep_shared"]
                        write_json(batch_meta_path, bm)
                except Exception:
                    pass

        # ── Sync runtime flags (adaptive_duration, duration_aware_storyboard)
        # from meta.config → _batch_meta.json + each branch .temp_config.yaml
        _runtime_flags = {}
        for _flag in ("adaptive_duration", "duration_aware_storyboard",
                       "judger_score_threshold", "max_judger_iterations",
                       "max_portrait_iterations", "max_frame_iterations", "max_video_iterations",
                       "force_ff2v_only", "composite_grid", "multiref"):
            _val = cfg_data.get(_flag)
            if _val is not None:
                _runtime_flags[_flag] = _val
        if _runtime_flags:
            batch_meta_path = os.path.join(batch_dir, "_batch_meta.json")
            if os.path.isfile(batch_meta_path):
                try:
                    bm = read_json(batch_meta_path) or {}
                    _changed = False
                    for _k, _v in _runtime_flags.items():
                        if bm.get(_k) != _v:
                            bm[_k] = _v
                            _changed = True
                    if _changed:
                        write_json(batch_meta_path, bm)
                except Exception:
                    pass
            for entry in os.listdir(batch_dir):
                if is_hidden_batch_entry(entry):
                    continue
                tc_path = os.path.join(batch_dir, entry, ".temp_config.yaml")
                if not os.path.isfile(tc_path):
                    continue
                try:
                    with open(tc_path, "r", encoding="utf-8") as f:
                        tc = yaml.safe_load(f) or {}
                    _changed = False
                    for _k, _v in _runtime_flags.items():
                        if tc.get(_k) != _v:
                            tc[_k] = _v
                            _changed = True
                    if _changed:
                        with open(tc_path, "w", encoding="utf-8") as f:
                            yaml.dump(tc, f, default_flow_style=False, allow_unicode=True)
                except Exception:
                    pass

        pt = meta.get("pipeline_type", "shared")
        subcommand = "shared" if pt == "shared" else "batch"

        cmd = [sys.executable, "-m", "dramachain_agent", subcommand,
               "--resume", batch_dir]
        parallel = cfg_data.get("parallel")
        if parallel:
            cmd.extend(["--parallel", str(parallel)])
        if cfg_data.get("export"):
            cmd.append("--export")
        if not cfg_data.get("generate_report", True):
            cmd.append("--no-report")
        sas = cfg_data.get("stop_after_stage")
        if sas:
            cmd.extend(["--stop-after-stage", sas])
    else:
        raise HTTPException(404, "找不到任务的工作目录，无法重跑")

    is_clean = clean or rerun_from_shared
    log_f = open(log_path(tid), "a" if not is_clean else "w", encoding="utf-8")
    if rerun_from_shared:
        log_f.write(f"\n{'='*60}\n")
        log_f.write(f"=== 从共享阶段重跑 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ===\n")
        log_f.write(f"{'='*60}\n\n")
    elif not clean:
        log_f.write(f"\n{'='*60}\n")
        log_f.write(f"=== 断点续跑 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ===\n")
        log_f.write(f"{'='*60}\n\n")
    env = add_source_root_to_pythonpath(os.environ.copy())
    env["PYTHONUNBUFFERED"] = "1"
    proc = subprocess.Popen(
        cmd, stdout=log_f, stderr=subprocess.STDOUT,
        cwd=str(AGENT_HOME), start_new_session=True, env=env,
    )

    meta["pid"] = proc.pid
    meta["status"] = "running"
    meta["run_mode"] = "rerun" if is_clean else "resume"
    meta.pop("finished_at", None)
    write_json(meta_path(tid), meta)
    return meta


def _restore_shared_artifacts(batch_dir: str, shared_dir: str, subtask_dir: str):
    """Copy shared-stage artifacts back into a cleaned subtask directory.

    Reads ``_batch_meta.json`` to determine the ``split_point`` and calls
    the appropriate copy function from ``shared_batch`` so that the
    pipeline detects the existing artifacts and skips those stages.
    """
    bm_path = os.path.join(batch_dir, "_batch_meta.json")
    bm = read_json(bm_path) if os.path.isfile(bm_path) else None
    if not bm:
        logging.warning("无法读取 _batch_meta.json，跳过共享产物复制: %s", batch_dir)
        return

    split_point = bm.get("split_point", "")
    if split_point not in ("llm", "llm_image", "all"):
        return

    try:
        from dramachain_agent.shared_batch import (
            copy_llm_artifacts,
            copy_llm_image_artifacts,
            _fix_paths_after_copy,
        )
    except ImportError as exc:
        logging.warning("导入 shared_batch 失败，跳过共享产物复制: %s", exc)
        return

    if split_point == "llm":
        copy_llm_artifacts(shared_dir, subtask_dir)
        logging.info("已从共享目录复制 LLM 产物到子任务: %s", subtask_dir)
    elif split_point in ("llm_image", "all"):
        copy_llm_image_artifacts(shared_dir, subtask_dir)
        _fix_paths_after_copy(subtask_dir, shared_dir)
        logging.info("已从共享目录复制 LLM+Image 产物到子任务: %s", subtask_dir)


def launch_subtask_run(meta: dict, sname: str, clean: bool) -> dict:
    """Run or rerun a single subtask within a batch.
    Supports concurrent retries of multiple subtasks by tracking pids
    per-subtask in meta['active_pids'].
    Returns updated meta dict."""
    tid = meta["task_id"]

    # Per-subtask pid tracking (supports concurrent retries)
    active_pids: dict = meta.get("active_pids") or {}
    existing_pid = active_pids.get(sname)
    if existing_pid and is_alive(existing_pid):
        raise HTTPException(400, f"子任务 {sname} 正在运行中，请等待完成或先取消任务")
    # Clean up stale pid entry
    if existing_pid:
        active_pids.pop(sname, None)

    bd = meta.get("batch_dir")
    if not bd:
        bd = find_batch_dir(tid, meta)
        if bd:
            meta["batch_dir"] = bd
            write_json(meta_path(tid), meta)
    if not bd or not os.path.isdir(bd):
        raise HTTPException(404, "找不到任务工作目录")

    sd = child_path(bd, sname, "子任务名称")
    if not os.path.isdir(sd):
        raise HTTPException(404, f"子任务不存在: {sname}")

    if clean:
        clean_subtask_dir(sd)
    # 续跑/重跑都刷新 .temp_config.yaml（换服务商接口等场景生效）
    _refresh_temp_config(sd)

    old_summary = os.path.join(bd, "batch_summary.json")
    if os.path.exists(old_summary):
        os.remove(old_summary)

    cfg_data = meta.get("config", {})
    do_export = cfg_data.get("export", False)
    do_report = cfg_data.get("generate_report", True)
    sas = cfg_data.get("stop_after_stage")

    # Derive shared_dir for pre/post merge of shared-stage metrics
    _sname_parts = sname.split("__", 1)
    _shared_dir = os.path.join(bd, f"_shared__{_sname_parts[1]}") if len(_sname_parts) == 2 else ""

    # For shared-pipeline subtask rerun: copy shared-stage artifacts back
    # so the pipeline skips already-completed shared stages.
    if clean and meta.get("pipeline_type") == "shared" and _shared_dir and os.path.isdir(_shared_dir):
        _restore_shared_artifacts(bd, _shared_dir, sd)

    runner_code = f"""
import asyncio, sys, os, yaml
import logging as _logging
for _noisy in ("openai", "httpx", "httpcore", "urllib3", "aiohttp"):
    _logging.getLogger(_noisy).setLevel(_logging.WARNING)
sys.path.insert(0, {repr(str(SOURCE_ROOT))})
os.chdir({repr(str(AGENT_HOME))})
from dramachain_agent.batch import run_single_task

task_dir = {repr(sd)}
shared_dir = {repr(_shared_dir)}

def _try_merge_shared():
    if shared_dir and os.path.isdir(shared_dir):
        try:
            from dramachain_agent.utils.metrics_tracker import merge_shared_metrics
            merge_shared_metrics(shared_dir, task_dir)
        except Exception as e:
            print(f"  merge_shared_metrics: {{e}}")

_try_merge_shared()

config_path = os.path.join(task_dir, ".temp_config.yaml")
with open(config_path) as f:
    config = yaml.safe_load(f)

def _read(name):
    p = os.path.join(task_dir, name)
    return open(p).read() if os.path.isfile(p) else ""

asyncio.run(run_single_task(
    config=config,
    config_label=os.path.basename(task_dir),
    script=_read("script.txt"),
    style=_read("style.txt"),
    language=_read("language.txt"),
    requirement=_read("user_requirement.txt"),
    working_dir=task_dir,
    semaphore=asyncio.Semaphore(1),
    task_label="[子任务{'重跑' if clean else '续跑'}] " + os.path.basename(task_dir),
    export={repr(do_export)},
    generate_report={repr(do_report)},
    stop_after_stage={repr(sas)},
    resume={repr(not clean)},
))

_try_merge_shared()
"""

    mode_label = "重跑" if clean else "续跑"
    ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    with open(log_path(tid), "a", encoding="utf-8") as _uf:
        _uf.write(f"\n{'='*60}\n=== 子任务{mode_label}: {sname} — {ts} — 日志 → run.log ===\n{'='*60}\n\n")

    sub_log = os.path.join(sd, "run.log")
    sub_log_f = open(sub_log, "a" if not clean else "w", encoding="utf-8")
    sub_log_f.write(f"\n{'='*60}\n")
    sub_log_f.write(f"=== 子任务{mode_label} {ts} ===\n")
    sub_log_f.write(f"=== 子任务: {sname} ===\n")
    sub_log_f.write(f"{'='*60}\n\n")

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    proc = subprocess.Popen(
        [sys.executable, "-c", runner_code],
        stdout=sub_log_f, stderr=subprocess.STDOUT,
        cwd=str(AGENT_HOME), start_new_session=True, env=env,
    )

    active_pids[sname] = proc.pid
    meta["active_pids"] = active_pids
    meta["status"] = "running"
    meta["run_mode"] = f"subtask-{mode_label}"
    meta.pop("finished_at", None)
    write_json(meta_path(tid), meta)
    return meta


def launch_custom_subtask(meta: dict, sname: str, clean: bool = False) -> dict:
    """Start (or rerun) a single custom subtask. Supports parallel execution
    by tracking pids in meta['active_pids']."""
    tid = meta["task_id"]
    bd = meta.get("batch_dir")
    if not bd or not os.path.isdir(bd):
        raise HTTPException(404, "任务工作目录不存在")

    sd = child_path(bd, sname, "子任务名称")
    if not os.path.isdir(sd):
        raise HTTPException(404, f"子任务不存在: {sname}")

    active_pids = meta.get("active_pids", {})
    existing_pid = active_pids.get(sname)
    if existing_pid and is_alive(existing_pid):
        raise HTTPException(400, f"子任务 {sname} 已在运行中 (pid={existing_pid})")

    if clean:
        clean_subtask_dir(sd)
    # 续跑/重跑都刷新 .temp_config.yaml（换服务商接口等场景生效）
    _refresh_temp_config(sd)

    sub_cfg_path = os.path.join(sd, ".temp_config.yaml")
    if not os.path.isfile(sub_cfg_path):
        raise HTTPException(400, f"子任务配置文件缺失: {sname}")

    sub_cfg = {}
    try:
        with open(sub_cfg_path, "r") as f:
            sub_cfg = yaml.safe_load(f) or {}
    except Exception:
        pass
    do_export = sub_cfg.get("export", False)
    do_report = sub_cfg.get("generate_report", True)
    sas = sub_cfg.get("stop_after_stage")

    _sname_parts = sname.split("__", 1)
    _shared_dir = os.path.join(bd, f"_shared__{_sname_parts[1]}") if len(_sname_parts) == 2 else ""

    runner_code = f"""
import asyncio, sys, os, yaml
import logging as _logging
for _noisy in ("openai", "httpx", "httpcore", "urllib3", "aiohttp"):
    _logging.getLogger(_noisy).setLevel(_logging.WARNING)
sys.path.insert(0, {repr(str(SOURCE_ROOT))})
os.chdir({repr(str(AGENT_HOME))})
from dramachain_agent.batch import run_single_task

task_dir = {repr(sd)}
shared_dir = {repr(_shared_dir)}

def _try_merge_shared():
    if shared_dir and os.path.isdir(shared_dir):
        try:
            from dramachain_agent.utils.metrics_tracker import merge_shared_metrics
            merge_shared_metrics(shared_dir, task_dir)
        except Exception as e:
            print(f"  merge_shared_metrics: {{e}}")

_try_merge_shared()

config_path = os.path.join(task_dir, ".temp_config.yaml")
with open(config_path) as f:
    config = yaml.safe_load(f)

def _read(name):
    p = os.path.join(task_dir, name)
    return open(p).read() if os.path.isfile(p) else ""

asyncio.run(run_single_task(
    config=config,
    config_label=os.path.basename(task_dir),
    script=_read("script.txt"),
    style=_read("style.txt"),
    language=_read("language.txt"),
    requirement=_read("user_requirement.txt"),
    working_dir=task_dir,
    semaphore=asyncio.Semaphore(1),
    task_label="[自定义子任务] " + os.path.basename(task_dir),
    export={repr(do_export)},
    generate_report={repr(do_report)},
    stop_after_stage={repr(sas)},
    resume={repr(not clean)},
))

_try_merge_shared()
"""

    mode_label = "重跑" if clean else "启动"
    ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    with open(log_path(tid), "a", encoding="utf-8") as _uf:
        _uf.write(f"\n{'='*60}\n=== 自定义子任务{mode_label}: {sname} — {ts} — 日志 → run.log ===\n{'='*60}\n\n")

    sub_log = os.path.join(sd, "run.log")
    sub_log_f = open(sub_log, "a" if not clean else "w", encoding="utf-8")
    sub_log_f.write(f"\n{'='*60}\n")
    sub_log_f.write(f"=== 自定义子任务{mode_label} {ts} ===\n")
    sub_log_f.write(f"=== 子任务: {sname} ===\n")
    sub_log_f.write(f"{'='*60}\n\n")

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    proc = subprocess.Popen(
        [sys.executable, "-c", runner_code],
        stdout=sub_log_f, stderr=subprocess.STDOUT,
        cwd=str(AGENT_HOME), start_new_session=True, env=env,
    )

    active_pids[sname] = proc.pid
    meta["active_pids"] = active_pids
    meta["status"] = "running"
    meta.pop("finished_at", None)
    write_json(meta_path(tid), meta)
    return meta


# ── Subtask cancellation helpers ──────────────────────────────

def mark_running_subtasks_cancelled(meta: dict):
    """Mark all subtask .pipeline_run_state.json files that are still 'running' as 'cancelled'."""
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    bd = meta.get("batch_dir")
    if not bd or not os.path.isdir(bd):
        return
    for entry in os.listdir(bd):
        sd = os.path.join(bd, entry)
        if not os.path.isdir(sd) or is_hidden_batch_entry(entry):
            continue
        st_path = os.path.join(sd, ".pipeline_run_state.json")
        st = read_json(st_path)
        if st and st.get("state") == "running":
            st["state"] = "cancelled"
            st["ended_at"] = now
            write_json(st_path, st)


# ── Upstream artifact copying ─────────────────────────────────

def copy_upstream_artifacts(src_dir: str, dst_dir: str):
    """Copy upstream pipeline artifacts from one subtask to another for sharing."""
    for fname in _SHARE_UPSTREAM_FILES:
        src = os.path.join(src_dir, fname)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(dst_dir, fname))
    def _ignore_edit_history(dirpath, names):
        return [n for n in names if n == "edit_history.json" or n.startswith("portrait_edits")]

    for dname in _SHARE_UPSTREAM_DIRS:
        src = os.path.join(src_dir, dname)
        if os.path.isdir(src):
            dst = os.path.join(dst_dir, dname)
            if os.path.exists(dst):
                shutil.rmtree(dst)
            shutil.copytree(src, dst, ignore=_ignore_edit_history)
    src_shots = os.path.join(src_dir, "shots")
    if os.path.isdir(src_shots):
        dst_shots = os.path.join(dst_dir, "shots")
        os.makedirs(dst_shots, exist_ok=True)
        for shot_name in os.listdir(src_shots):
            src_shot = os.path.join(src_shots, shot_name)
            if not os.path.isdir(src_shot):
                continue
            dst_shot = os.path.join(dst_shots, shot_name)
            os.makedirs(dst_shot, exist_ok=True)
            for fname in ("shot_description.json",):
                src_f = os.path.join(src_shot, fname)
                if os.path.isfile(src_f):
                    shutil.copy2(src_f, os.path.join(dst_shot, fname))
            for frame_name in ("first_frame", "last_frame"):
                src_f = os.path.join(src_shot, f"{frame_name}.png")
                if os.path.isfile(src_f):
                    shutil.copy2(src_f, os.path.join(dst_shot, f"{frame_name}.png"))
                src_cand = os.path.join(src_shot, f"{frame_name}_candidates")
                if os.path.isdir(src_cand):
                    dst_cand = os.path.join(dst_shot, f"{frame_name}_candidates")
                    if os.path.exists(dst_cand):
                        shutil.rmtree(dst_cand)
                    shutil.copytree(src_cand, dst_cand)
                for aux in (f"{frame_name}_selector_output.json",):
                    src_a = os.path.join(src_shot, aux)
                    if os.path.isfile(src_a):
                        shutil.copy2(src_a, os.path.join(dst_shot, aux))


# ── Downstream invalidation after portrait update ─────────────

def invalidate_downstream_for_character(sd: str, char_name: str, char_idx):
    """角色肖像更新后，清除受影响 shot 的帧图和视频产物"""
    from .regen_helpers import invalidate_shot_video_outputs

    shots_root = os.path.join(sd, "shots")
    if not os.path.isdir(shots_root):
        return
    for d in os.listdir(shots_root):
        if not d.isdigit():
            continue
        shot_idx = int(d)
        shot_dir = os.path.join(shots_root, d)
        desc_path = os.path.join(shot_dir, "shot_description.json")
        if not os.path.isfile(desc_path):
            continue
        try:
            desc = read_json(desc_path) or {}
        except Exception:
            continue
        ff_chars = desc.get("ff_vis_char_idxs") or []
        lf_chars = desc.get("lf_vis_char_idxs") or []
        if char_idx not in ff_chars and char_idx not in lf_chars:
            continue
        marker = os.path.join(shot_dir, "upstream_invalidated.txt")
        try:
            with open(marker, "w", encoding="utf-8") as f:
                f.write(f"Reason: character portrait updated\nCharacter: {char_name} (idx={char_idx})\n")
        except Exception:
            pass
        for p in (
            os.path.join(shot_dir, "first_frame_selector_output.json"),
            os.path.join(shot_dir, "last_frame_selector_output.json"),
            os.path.join(shot_dir, "first_frame.png"),
            os.path.join(shot_dir, "last_frame.png"),
            os.path.join(shot_dir, "frame_FAILED.txt"),
        ):
            try:
                if os.path.exists(p):
                    os.remove(p)
            except Exception:
                pass
        for cand_dir_name in ("first_frame_candidates", "last_frame_candidates"):
            cdir = os.path.join(shot_dir, cand_dir_name)
            if os.path.isdir(cdir):
                try:
                    shutil.rmtree(cdir)
                except Exception:
                    pass
        invalidate_shot_video_outputs(sd, shot_idx)


# ── Component config building ─────────────────────────────────

def build_component_config(llm: str, image: str, video: str) -> dict:
    """Build a merged config dict from component YAML files."""
    key_map = {"llm": "chat_model", "image": "image_generator", "video": "video_generator"}
    assembled = {}
    for comp_type, fname in [("llm", llm), ("image", image), ("video", video)]:
        fp = os.path.join(COMP_DIR, comp_type, fname if fname.endswith(".yaml") else fname + ".yaml")
        if os.path.isfile(fp):
            with open(fp, "r", encoding="utf-8") as f:
                assembled[key_map[comp_type]] = yaml.safe_load(f) or {}
    return assembled


# ── Scene asset regeneration (grid2v / keyframe2v / multiref) ─────────────

def schedule_scene_regeneration(*, tid: str, sname: str, element_id: str) -> None:
    """派发后台异步任务：重新生成该场景图。

    入参：
      - tid: 任务 id（仅用于日志写入路径）
      - sname: 子任务名（决定 working_dir）
      - element_id: 要重生的 scene 的 element_id

    任务在事件循环里以 fire-and-forget 形式启动；返回结果不通过此调用，调用方
    仅作为派发触发器。前端通过轮询 ``/api/tasks/{tid}/subtasks/{sname}/scenes``
    检查 image_paths.front 是否就绪。

    实现：构造 ``Script2VideoPipeline`` 实例（用子任务的 .temp_config.yaml），
    调 ``image_generator.generate_single_image`` 用场景的 description 当 prompt，
    无参考图（场景是 t2i），保存到 ``key_elements/scenes/{eid}/front.png``，
    并把相对路径写回 ``key_elements_registry.json`` 的 image_paths.front。
    """
    import asyncio as _asyncio

    async def _run():
        from .helpers import (
            append_task_log,
            get_subtask_working_dir,
            read_json,
            write_json,
        )
        try:
            sd = get_subtask_working_dir(tid, sname)
            registry_path = os.path.join(sd, "key_elements_registry.json")
            registry = read_json(registry_path) or []
            target = next(
                (s for s in registry
                 if isinstance(s, dict)
                 and s.get("element_id") == element_id
                 and s.get("type") == "scene"),
                None,
            )
            if not target:
                logging.warning(
                    f"schedule_scene_regeneration: scene {element_id} not found "
                    f"in registry for {sname}"
                )
                return

            # 构造 pipeline（沿用子任务 .temp_config.yaml 的所有 model 配置）
            from dramachain_agent.pipelines.script2video_pipeline import Script2VideoPipeline
            cfg_path = os.path.join(sd, ".temp_config.yaml")
            if not os.path.isfile(cfg_path):
                append_task_log(
                    tid, f"[scene] {sname}/{element_id} 重生失败：找不到 .temp_config.yaml"
                )
                return
            pipeline = Script2VideoPipeline.init_from_config(config_path=cfg_path)

            # 视频比例从 video_inference_params 推断
            aspect_ratio = "16:9"
            try:
                vp = pipeline.video_inference_params or {}
                aspect_ratio = (
                    vp.get("aspect_ratio") or vp.get("ratio") or "16:9"
                )
            except Exception:
                pass

            base_params = dict(pipeline.image_inference_params or {})
            description = (target.get("description") or "").strip()
            if not description:
                append_task_log(
                    tid,
                    f"[scene] {sname}/{element_id} 重生失败：description 为空",
                )
                return

            from dramachain_agent.interfaces.image_output import ImageOutput  # type: ignore

            img: ImageOutput = await pipeline.image_generator.generate_single_image(
                prompt=description,
                reference_image_paths=[],
                **base_params,
            )

            scene_dir = os.path.join(sd, "key_elements", "scenes", element_id)
            os.makedirs(scene_dir, exist_ok=True)
            front_abs = os.path.join(scene_dir, "front.png")
            # 断开 hardlink：继承场景图可能与源集共用 inode（物化层 hardlink 进来）。
            # 直接原地写会改写源集资产，且结果与源图共用 inode。先拷到新 inode 再原子
            # 替换，使本集这张图独立、源集保持不变。
            try:
                if os.path.exists(front_abs) and os.stat(front_abs).st_nlink > 1:
                    _tmp = f"{front_abs}.unshare.tmp"
                    shutil.copy2(front_abs, _tmp)
                    os.replace(_tmp, front_abs)
            except OSError as _ue:
                logging.warning(f"schedule_scene_regeneration: 断开 hardlink 失败 {front_abs}: {_ue}")
            img.save(front_abs)

            # 写回 registry
            registry = read_json(registry_path) or []
            for s in registry:
                if isinstance(s, dict) and s.get("element_id") == element_id:
                    s["image_paths"] = s.get("image_paths") or {}
                    s["image_paths"]["front"] = (
                        f"key_elements/scenes/{element_id}/front.png"
                    )
                    break
            write_json(registry_path, registry)
            append_task_log(tid, f"[scene] {sname}/{element_id} 重生完成")
        except Exception as e:
            logging.exception(f"schedule_scene_regeneration {sname}/{element_id} failed")
            try:
                from .helpers import append_task_log
                append_task_log(
                    tid,
                    f"[scene] {sname}/{element_id} 重生失败: {type(e).__name__}: {e}",
                )
            except Exception:
                pass

    _asyncio.create_task(_run())
