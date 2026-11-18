"""API routes for manual (on-demand) AutoJudger scoring.

Allows users to trigger VLM-based quality evaluation on completed subtask
artifacts, independent of the pipeline's built-in auto-judge modes.
Each invocation produces a timestamped run stored under
``{subtask_dir}/_manual_judge_runs/{run_id}/``.
"""

import asyncio
import logging
import os
import re
import uuid as _uuid
from datetime import datetime

import yaml
from fastapi import APIRouter, HTTPException

from ..config import COMP_DIR, child_path
from ..helpers import (
    append_task_log,
    get_subtask_working_dir,
    read_json,
    write_json,
)
from ..models import ManualJudgeRequest
from ..state import _active_regens, _active_regens_lock

router = APIRouter()
logger = logging.getLogger(__name__)

MANUAL_JUDGE_DIR = "_manual_judge_runs"


# ── helpers ───────────────────────────────────────────────────

def _runs_root(sd: str) -> str:
    return os.path.join(sd, MANUAL_JUDGE_DIR)


def _run_dir(sd: str, run_id: str) -> str:
    return os.path.join(sd, MANUAL_JUDGE_DIR, run_id)


def _generate_run_id() -> str:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    short = _uuid.uuid4().hex[:6]
    return f"{ts}_{short}"


def _load_run_meta(rd: str) -> dict | None:
    return read_json(os.path.join(rd, "meta.json"))


def _save_run_meta(rd: str, meta: dict):
    write_json(os.path.join(rd, "meta.json"), meta)


def _save_run_results(rd: str, results: dict):
    write_json(os.path.join(rd, "results.json"), results)


def _build_vlm_client(judger_cfg: dict):
    """Construct a JudgerVLMClient from a parsed judger YAML config dict."""
    from dramachain_agent.auto_judger.vlm_client import JudgerVLMClient
    from dramachain_agent.tools.llm_vlm_generator import build_llm_kwargs
    from dramachain_agent.utils.rate_limiter import RateLimiter

    init_args = judger_cfg.get("init_args") or {}
    rpm = judger_cfg.get("max_requests_per_minute")
    rpd = judger_cfg.get("max_requests_per_day")
    rate_limiter = RateLimiter(
        max_requests_per_minute=rpm,
        max_requests_per_day=rpd,
    ) if (rpm or rpd) else None

    return JudgerVLMClient(
        **build_llm_kwargs(init_args, judger_cfg),
        rate_limiter=rate_limiter,
        video_frame_fallback=judger_cfg.get("video_frame_fallback", False),
        video_max_frames=judger_cfg.get("video_max_frames", 8),
    )


# ── POST: trigger manual judge ────────────────────────────────

@router.post("/api/tasks/{tid}/subtasks/{sname}/manual-judge")
async def api_manual_judge(tid: str, sname: str, req: ManualJudgeRequest):
    sd = get_subtask_working_dir(tid, sname)

    valid_stages = {"portraits", "frames", "videos"}
    for s in req.stages:
        if s not in valid_stages:
            raise HTTPException(400, f"无效的阶段: {s}，可选: {sorted(valid_stages)}")
    if not req.stages:
        raise HTTPException(400, "至少选择一个评判阶段")

    judger_path = child_path(os.path.join(COMP_DIR, "judger"), req.judger, "Judger 配置文件名")
    if not os.path.isfile(judger_path):
        raise HTTPException(404, f"Judger 配置文件不存在: {req.judger}")

    regen_key = f"{tid}__{sname}__manual_judge"
    with _active_regens_lock:
        if regen_key in _active_regens:
            raise HTTPException(409, "该子任务正在执行手动评分，请等待完成后再试")
        _active_regens[regen_key] = {
            "type": "manual_judge",
            "label": f"手动评分中 ({req.judger})",
        }

    run_id = _generate_run_id()
    rd = _run_dir(sd, run_id)
    os.makedirs(rd, exist_ok=True)

    meta = {
        "run_id": run_id,
        "judger": req.judger,
        "stages": list(req.stages),
        "status": "running",
        "error": None,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "finished_at": None,
    }
    _save_run_meta(rd, meta)

    append_task_log(tid, f"[手动评分] 开始 (run={run_id}, judger={req.judger}, stages={req.stages})")

    asyncio.create_task(_bg_manual_judge(
        tid=tid, sname=sname, sd=sd,
        rd=rd, run_id=run_id,
        judger_path=judger_path,
        stages=list(req.stages),
        regen_key=regen_key,
    ))

    return {"ok": True, "run_id": run_id, "status": "running"}


# ── GET: list history ─────────────────────────────────────────

@router.get("/api/tasks/{tid}/subtasks/{sname}/manual-judge-history")
async def api_manual_judge_history(tid: str, sname: str):
    sd = get_subtask_working_dir(tid, sname)
    root = _runs_root(sd)
    if not os.path.isdir(root):
        return {"runs": []}

    runs = []
    for entry in sorted(os.listdir(root), reverse=True):
        rd = os.path.join(root, entry)
        if not os.path.isdir(rd):
            continue
        meta = _load_run_meta(rd)
        if not meta:
            continue
        item = dict(meta)
        results = read_json(os.path.join(rd, "results.json"))
        if results:
            summary = {}
            for stage_key in ("portraits", "frames", "videos"):
                stage_data = results.get(stage_key, {})
                if not stage_data:
                    continue
                scores = []
                for _k, jr in stage_data.items():
                    if isinstance(jr, dict) and "scores" in jr:
                        for s in jr["scores"]:
                            if isinstance(s, dict) and "score" in s:
                                scores.append(s["score"])
                    elif isinstance(jr, dict):
                        for _vk, vjr in jr.items():
                            if isinstance(vjr, dict) and "scores" in vjr:
                                for s in vjr["scores"]:
                                    if isinstance(s, dict) and "score" in s:
                                        scores.append(s["score"])
                if scores:
                    summary[stage_key] = {
                        "count": len(scores),
                        "avg": round(sum(scores) / len(scores), 1),
                        "max": max(scores),
                        "min": min(scores),
                    }
            item["score_summary"] = summary
        runs.append(item)

    return {"runs": runs}


# ── GET: single run detail ────────────────────────────────────

@router.get("/api/tasks/{tid}/subtasks/{sname}/manual-judge-history/{run_id}")
async def api_manual_judge_detail(tid: str, sname: str, run_id: str):
    sd = get_subtask_working_dir(tid, sname)
    rd = _run_dir(sd, run_id)
    if not os.path.isdir(rd):
        raise HTTPException(404, f"评分记录不存在: {run_id}")

    meta = _load_run_meta(rd)
    if not meta:
        raise HTTPException(404, f"评分记录元数据丢失: {run_id}")

    results = read_json(os.path.join(rd, "results.json"))
    return {"meta": meta, "results": results or {}}


# ── GET: poll status ──────────────────────────────────────────

@router.get("/api/tasks/{tid}/subtasks/{sname}/manual-judge-status/{run_id}")
async def api_manual_judge_status(tid: str, sname: str, run_id: str):
    sd = get_subtask_working_dir(tid, sname)
    rd = _run_dir(sd, run_id)
    meta = _load_run_meta(rd)
    if not meta:
        raise HTTPException(404, f"评分记录不存在: {run_id}")
    return {"run_id": run_id, "status": meta.get("status"), "error": meta.get("error")}


# ── background worker ─────────────────────────────────────────

async def _bg_manual_judge(
    *,
    tid: str,
    sname: str,
    sd: str,
    rd: str,
    run_id: str,
    judger_path: str,
    stages: list[str],
    regen_key: str,
):
    """Background task that runs the VLM judging pipeline."""
    results: dict = {"portraits": {}, "frames": {}, "videos": {}}
    try:
        with open(judger_path, "r", encoding="utf-8") as f:
            judger_cfg = yaml.safe_load(f) or {}

        vlm_client = _build_vlm_client(judger_cfg)

        script_text = ""
        script_path = os.path.join(sd, "script.txt")
        if os.path.isfile(script_path):
            with open(script_path, "r", encoding="utf-8") as f:
                script_text = f.read().strip()

        style_text = ""
        style_path = os.path.join(sd, "style.txt")
        if os.path.isfile(style_path):
            with open(style_path, "r", encoding="utf-8") as f:
                style_text = f.read().strip()

        characters = read_json(os.path.join(sd, "characters.json")) or []

        # ── portraits ──
        if "portraits" in stages:
            append_task_log(tid, f"[手动评分] run={run_id} 开始肖像评判...")
            results["portraits"] = await _judge_portraits(
                vlm_client, sd, characters, style_text,
            )
            append_task_log(tid, f"[手动评分] run={run_id} 肖像评判完成")

        # ── frames ──
        if "frames" in stages:
            append_task_log(tid, f"[手动评分] run={run_id} 开始帧图评判...")
            results["frames"] = await _judge_frames(
                vlm_client, sd, style_text, script_text,
            )
            append_task_log(tid, f"[手动评分] run={run_id} 帧图评判完成")

        # ── videos ──
        if "videos" in stages:
            append_task_log(tid, f"[手动评分] run={run_id} 开始视频评判...")
            results["videos"] = await _judge_videos(
                vlm_client, sd, style_text, script_text,
            )
            append_task_log(tid, f"[手动评分] run={run_id} 视频评判完成")

        _save_run_results(rd, results)

        meta = _load_run_meta(rd) or {}
        meta["status"] = "completed"
        meta["finished_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        _save_run_meta(rd, meta)

        append_task_log(tid, f"[手动评分] run={run_id} 全部完成")

    except Exception as exc:
        logger.error("Manual judge run %s failed: %s", run_id, exc, exc_info=True)
        _save_run_results(rd, results)
        meta = _load_run_meta(rd) or {}
        meta["status"] = "failed"
        meta["error"] = str(exc)
        meta["finished_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        _save_run_meta(rd, meta)
        append_task_log(tid, f"[手动评分] run={run_id} 失败: {exc}")
    finally:
        with _active_regens_lock:
            _active_regens.pop(regen_key, None)


# ── stage-specific judge logic ────────────────────────────────

async def _judge_portraits(
    vlm_client,
    sd: str,
    characters: list[dict],
    style: str,
) -> dict:
    from dramachain_agent.auto_judger.models import CandidateInfo, JudgeContext
    from dramachain_agent.auto_judger.portrait_judger import PortraitGroupCandidate, PortraitJudger

    judger = PortraitJudger(vlm_client)
    portraits_dir = os.path.join(sd, "character_portraits")
    out: dict = {}

    if not os.path.isdir(portraits_dir):
        return out

    for char_dir_name in sorted(os.listdir(portraits_dir)):
        char_dir = os.path.join(portraits_dir, char_dir_name)
        if not os.path.isdir(char_dir):
            continue

        parts = char_dir_name.split("_", 1)
        identifier = parts[1] if len(parts) > 1 else char_dir_name

        all_group_ids: dict[int, dict[str, str]] = {}
        for view in ("front", "side", "back"):
            cand_dir = os.path.join(char_dir, f"{view}_candidates")
            if not os.path.isdir(cand_dir):
                continue
            for fname in sorted(os.listdir(cand_dir)):
                m = re.match(r"candidate_(\d+)\.(png|jpe?g)$", fname, re.IGNORECASE)
                if m:
                    gid = int(m.group(1))
                    all_group_ids.setdefault(gid, {})[view] = os.path.join(cand_dir, fname)

        complete_groups = [
            PortraitGroupCandidate(
                group_index=gid,
                front_path=views.get("front", ""),
                side_path=views.get("side", ""),
                back_path=views.get("back", ""),
            )
            for gid, views in sorted(all_group_ids.items())
            if len(views) >= 2
        ]

        if not complete_groups:
            canonical_paths = []
            for view in ("front", "side", "back"):
                vp = os.path.join(char_dir, f"{view}.png")
                if os.path.isfile(vp):
                    canonical_paths.append(vp)
            if not canonical_paths:
                continue
            complete_groups = [PortraitGroupCandidate(
                group_index=0,
                front_path=os.path.join(char_dir, "front.png") if os.path.isfile(os.path.join(char_dir, "front.png")) else "",
                side_path=os.path.join(char_dir, "side.png") if os.path.isfile(os.path.join(char_dir, "side.png")) else "",
                back_path=os.path.join(char_dir, "back.png") if os.path.isfile(os.path.join(char_dir, "back.png")) else "",
            )]

        desc_parts = [f"角色: {identifier}"]
        for ch in characters:
            if isinstance(ch, dict) and ch.get("identifier_in_scene") == identifier:
                static = ch.get("static_features") or ch.get("static_description") or ""
                if static:
                    desc_parts.append(static)
                break

        context = JudgeContext(
            stage="portrait",
            target_description="\n".join(desc_parts),
            style=style,
            character_name=identifier,
        )

        result = await judger.judge_groups(complete_groups, context, force_evaluate=True)
        out[char_dir_name] = {"group": result.model_dump()}

    return out


async def _judge_frames(
    vlm_client,
    sd: str,
    style: str,
    script: str,
) -> dict:
    from dramachain_agent.auto_judger.frame_judger import FrameJudger
    from dramachain_agent.auto_judger.models import CandidateInfo, JudgeContext

    judger = FrameJudger(vlm_client)
    shots_dir = os.path.join(sd, "shots")
    out: dict = {}

    if not os.path.isdir(shots_dir):
        return out

    for sn in sorted(os.listdir(shots_dir), key=lambda x: int(x) if x.isdigit() else x):
        shot_dir = os.path.join(shots_dir, sn)
        if not os.path.isdir(shot_dir) or not sn.isdigit():
            continue

        shot_idx = int(sn)
        desc_data = read_json(os.path.join(shot_dir, "shot_description.json")) or {}

        vt = (desc_data.get("variation_type") or "").lower()
        frame_types = ["first_frame"]
        if vt in ("medium", "large"):
            frame_types.append("last_frame")

        for frame_type in frame_types:
            cand_dir = os.path.join(shot_dir, f"{frame_type}_candidates")
            candidates = []
            if os.path.isdir(cand_dir):
                for fname in sorted(os.listdir(cand_dir)):
                    m = re.match(r"candidate_(\d+)\.(png|jpe?g)$", fname, re.IGNORECASE)
                    if m:
                        candidates.append(CandidateInfo(
                            index=int(m.group(1)),
                            path=os.path.join(cand_dir, fname),
                        ))

            if not candidates:
                canonical = os.path.join(shot_dir, f"{frame_type}.png")
                if os.path.isfile(canonical):
                    candidates.append(CandidateInfo(index=0, path=canonical))

            if not candidates:
                continue

            # 用 `or ""` 而不是 get 的默认值：shot_description 里的 ff_desc / lf_desc 常常是
            # **键存在但值为 null**，而 get(k, "") 的默认值只在键缺失时生效，
            # 键在值为 None 时照样返回 None，JudgeContext.target_description 是 str 会直接
            # ValidationError，导致整个 run 的帧评测失败。
            desc = (desc_data.get("ff_desc") if frame_type == "first_frame"
                    else desc_data.get("lf_desc")) or ""
            context = JudgeContext(
                stage="frame",
                target_description=desc,
                style=style,
                script=script,
                shot_description=desc_data,
                frame_type=frame_type,
                shot_idx=shot_idx,
            )

            result = await judger.judge(candidates, context, force_evaluate=True)
            key = f"{sn}_{frame_type}"
            out[key] = result.model_dump()

    return out


async def _judge_videos(
    vlm_client,
    sd: str,
    style: str,
    script: str,
) -> dict:
    from dramachain_agent.auto_judger.models import CandidateInfo, JudgeContext
    from dramachain_agent.auto_judger.video_judger import VideoJudger

    judger = VideoJudger(vlm_client)
    shots_dir = os.path.join(sd, "shots")
    out: dict = {}

    if not os.path.isdir(shots_dir):
        return out

    for sn in sorted(os.listdir(shots_dir), key=lambda x: int(x) if x.isdigit() else x):
        shot_dir = os.path.join(shots_dir, sn)
        if not os.path.isdir(shot_dir) or not sn.isdigit():
            continue

        shot_idx = int(sn)
        desc_data = read_json(os.path.join(shot_dir, "shot_description.json")) or {}

        cand_dir = os.path.join(shot_dir, "video_candidates")
        candidates = []
        if os.path.isdir(cand_dir):
            for fname in sorted(os.listdir(cand_dir)):
                m = re.match(r"video_(\d+)\.mp4$", fname)
                if m:
                    candidates.append(CandidateInfo(
                        index=int(m.group(1)),
                        path=os.path.join(cand_dir, fname),
                    ))

        if not candidates:
            canonical = os.path.join(shot_dir, "video.mp4")
            if os.path.isfile(canonical):
                candidates.append(CandidateInfo(index=0, path=canonical))

        if not candidates:
            continue

        ref_materials: list[tuple[str, str]] = []
        ff_path = os.path.join(shot_dir, "first_frame.png")
        if os.path.isfile(ff_path):
            ref_materials.append((ff_path, f"First frame for shot {shot_idx}"))
        lf_path = os.path.join(shot_dir, "last_frame.png")
        if os.path.isfile(lf_path):
            ref_materials.append((lf_path, f"Last frame for shot {shot_idx}"))

        # 同 _judge_frames：motion_desc 可能是「键存在但值为 null」，get 的默认值不生效。
        motion_desc = desc_data.get("motion_desc") or ""
        context = JudgeContext(
            stage="video",
            target_description=motion_desc,
            reference_materials=ref_materials,
            style=style,
            script=script,
            shot_description=desc_data,
            shot_idx=shot_idx,
        )

        result = await judger.judge(candidates, context, force_evaluate=True)
        out[sn] = result.model_dump()

    return out
