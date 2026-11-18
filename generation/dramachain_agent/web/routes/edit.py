"""API routes for free-edit mode: edit prompts, reference images, and browse edit history."""

import asyncio
import json
import logging
import os
import shutil
import uuid
from datetime import datetime
from typing import List

from fastapi import APIRouter, File, HTTPException, Query, UploadFile

from ..config import WORK_DIR, child_path, is_within
from ..helpers import (
    append_task_log,
    build_multiref_video_prompt_for_display,
    get_subtask_working_dir,
    load_subtask_config,
    read_json,
    rel,
    resolve_ref_image_path,
    write_json,
)
from ..models import (
    CharacterPortraitEditRequest,
    CharacterPortraitRestoreRequest,
    CompositeGridEditRequest,
    EditHistoryRestoreRequest,
    FrameEditRequest,
    PanelFrameEditRequest,
    ReferenceImageEditRequest,
    VideoEditRequest,
)
from ..state import _active_regens, _active_regens_lock

router = APIRouter()

_logger = logging.getLogger(__name__)


# ── helpers ───────────────────────────────────────────────────

_UPLOAD_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}


def _upload_ext(filename: str | None) -> str:
    """Extension for a stored upload; anything but a known image extension becomes ``.png``."""
    ext = os.path.splitext(filename or "")[1].lower()
    return ext if ext in _UPLOAD_IMAGE_EXTS else ".png"


def _work_file(path: str) -> str:
    """Absolute path for a WORK_DIR-relative (or absolute) path from a request; 400 outside WORK_DIR."""
    full = path if os.path.isabs(path) else os.path.join(WORK_DIR, path)
    if not is_within(WORK_DIR, full):
        raise HTTPException(400, f"路径必须位于工作目录内: {path}")
    return full


def _edit_history_path(shot_dir: str) -> str:
    return os.path.join(shot_dir, "edit_history.json")


def _load_edit_history(shot_dir: str) -> dict:
    path = _edit_history_path(shot_dir)
    data = read_json(path)
    if isinstance(data, dict) and "entries" in data:
        if "applied_versions" not in data:
            data["applied_versions"] = {}
        return data
    return {"entries": [], "applied_versions": {}}


def _save_edit_history(shot_dir: str, history: dict):
    write_json(_edit_history_path(shot_dir), history)


def _next_version(history: dict, edit_target: str | None = None) -> int:
    entries = history["entries"]
    if edit_target:
        entries = [e for e in entries if e.get("edit_target") == edit_target]
    if not entries:
        return 0
    return max(e["version"] for e in entries) + 1


def _ensure_original_snapshot(
    shot_dir: str,
    edit_target: str,
    history: dict,
    working_dir: str,
):
    """If no v0 exists for *edit_target*, capture the current state as the original version."""
    existing_targets = {e["edit_target"] for e in history["entries"]}
    if edit_target in existing_targets:
        return

    entry: dict = {
        "version": _next_version(history, edit_target),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "edit_target": edit_target,
        "type": "original",
        "edit_note": "",
    }

    if edit_target in ("first_frame", "last_frame"):
        so_path = os.path.join(shot_dir, f"{edit_target}_selector_output.json")
        so = read_json(so_path) or {}
        pairs = so.get("reference_image_path_and_text_pairs") or []
        converted = []
        for pair in pairs:
            if isinstance(pair, list) and len(pair) >= 2:
                converted.append([resolve_ref_image_path(pair[0]), pair[1]])
        entry["text_prompt"] = so.get("text_prompt", "")
        entry["reference_images"] = converted

        cand_dir = os.path.join(shot_dir, f"{edit_target}_candidates")
        result_paths = []
        if os.path.isdir(cand_dir):
            for f in sorted(os.listdir(cand_dir)):
                if f.startswith("candidate_") and f.lower().endswith((".png", ".jpg", ".jpeg")):
                    result_paths.append(rel(os.path.join(cand_dir, f)))
        if not result_paths:
            canonical = os.path.join(shot_dir, f"{edit_target}.png")
            if os.path.isfile(canonical):
                result_paths.append(rel(canonical))
        entry["result_paths"] = result_paths
        entry["applied_result"] = result_paths[0] if result_paths else ""

    elif edit_target == "video":
        desc_path = os.path.join(shot_dir, "shot_description.json")
        desc = read_json(desc_path) or {}
        from dramachain_agent.utils.video_prompt import build_video_generation_prompt
        from dramachain_agent.utils.video_prompt import load_working_dir_video_generator_config

        vid_cfg = load_working_dir_video_generator_config(working_dir)
        vt = (desc.get("variation_type") or "small").lower()
        video_mode = "flf2v" if vt in ("large", "medium") else "ff2v"

        _style_path = os.path.join(working_dir, "style.txt")
        _style_text = ""
        if os.path.isfile(_style_path):
            try:
                with open(_style_path, "r", encoding="utf-8") as _sf:
                    _style_text = _sf.read().strip()
            except Exception:
                pass

        # Speaker 代称统一化用 characters
        _chars_for_speaker: list = []
        try:
            _cp = os.path.join(working_dir, "characters.json")
            if os.path.isfile(_cp):
                _cdata = read_json(_cp) or []
                if isinstance(_cdata, list):
                    _chars_for_speaker = [c for c in _cdata if isinstance(c, dict)]
        except Exception:
            _chars_for_speaker = []

        # multiref2v 模式：reference_frames 来自 video_candidates/index.json，
        # 没有 first_frame/last_frame；prompt 用 anchored 版本（与 pipeline 下发一致）。
        # 通过 video_candidates/index.json 的 ``multiref`` 字段判定 — 这是 pipeline
        # 在 multiref 路径写入的唯一结构性标志。
        vc_index_path = os.path.join(shot_dir, "video_candidates", "index.json")
        vc_index = read_json(vc_index_path) if os.path.isfile(vc_index_path) else {}
        is_multiref_shot = bool(vc_index and vc_index.get("multiref"))

        # grid2v / keyframe2v 模式：通过 internal_cuts 是否非空 + composite_grid_config /
        # grid_config 区分。与 pipelines/script2video_pipeline.py:_build_composite_grid_video_prompt
        # 保持 Storyboard 模板一致：Storyboard Content（顶部强调"每帧作关键帧"+
        # 逐 cut 时间窗 motion）+ Storyboard Audio Description（仅 SFX）+ Storyboard
        # Dialogue（仅 [Speaker]，相邻 cut 同句台词合并）+ 视频风格要求 + 固定收尾约束。
        # grid2v 也按 N 张切片子图喂入，与 keyframe2v 行为一致；prompt 不再区分。
        _internal_cuts = desc.get("internal_cuts") or []
        is_grid_shot = (not is_multiref_shot) and bool(_internal_cuts)
        # 路线区分仅用于参考帧路径回填（路线 A 用 composite_grid_config.cropped_panel_paths，
        # 路线 B 用 grid_config.panel_paths）；prompt 文案两条路线完全一致。
        _gc = desc.get("grid_config") or {}
        is_keyframe2v = is_grid_shot and (_gc.get("_strategy") == "keyframe2v")

        if is_multiref_shot:
            ref_labels = list(vc_index.get("reference_labels") or [])
            prompt = build_multiref_video_prompt_for_display(
                shot_desc_data=desc,
                reference_labels=ref_labels,
                style_text=_style_text,
                characters=_chars_for_speaker,
            )
        elif is_grid_shot:
            # 与 pipelines/script2video_pipeline.py:_build_composite_grid_video_prompt
            # 共用 helper（utils/grid_video_prompt.py），保证编辑对话框初值与 pipeline
            # 实际下发的 prompt 完全一致。
            # _total 优先级：actual_duration（pipeline 已 clamp 的真实秒数） →
            # YAML inference_params.duration_seconds/duration（adaptive off）。
            # grid2v 与 keyframe2v 都按 is_multi_keyframe=True 走"N 张独立分镜关键帧"
            # 叙事；编辑对话框只为 N 张多帧路径打开，不会对单张 contact-sheet 历史
            # 布局触发。
            from dramachain_agent.utils.grid_video_prompt import (
                build_grid_video_prompt_for_display as _build_grid_vp,
                coerce_duration_seconds as _coerce_dur,
            )
            _total = _coerce_dur((vc_index or {}).get("actual_duration"))
            if _total is None and isinstance(vid_cfg, dict):
                _ip = vid_cfg.get("inference_params") or {}
                _total = (
                    _coerce_dur(_ip.get("duration_seconds"))
                    or _coerce_dur(_ip.get("duration"))
                )
            # 加载 VLM 视觉精修结果（与 artifacts.py / evaluation.py 同一 helper）。
            from ..helpers import load_visual_refined_motion_descs
            _refined = load_visual_refined_motion_descs(shot_dir)
            prompt = _build_grid_vp(
                shot_desc_data=desc or {},
                is_multi_keyframe=True,
                total_duration=_total,
                style_text=_style_text,
                refined_motion_descs=_refined,
                characters=_chars_for_speaker,
            )
        else:
            prompt = build_video_generation_prompt(
                motion_desc=desc.get("motion_desc"),
                audio_desc=desc.get("audio_desc"),
                video_generator_ref=vid_cfg.get("class_path", ""),
                inference_params=vid_cfg.get("inference_params"),
                mode=video_mode,
                style=_style_text,
                characters=_chars_for_speaker,
            )
        entry["text_prompt"] = prompt

        frame_paths = []
        if is_multiref_shot:
            # multiref：用 index.json 持久化的 reference_frames（角色 portrait + 元素图）
            for rel_p in (vc_index.get("reference_frames") or []):
                if not isinstance(rel_p, str):
                    continue
                if rel_p.startswith(("http://", "https://")):
                    frame_paths.append(rel_p)
                    continue
                abs_p = os.path.join(working_dir, rel_p)
                if os.path.isfile(abs_p):
                    frame_paths.append(rel(abs_p))
        elif is_grid_shot:
            # grid2v：cropped_panel_paths（合成图切片后的 N 张子图）
            # keyframe2v：grid_config.panel_paths（N 张独立关键帧）
            # 两种模式都喂 N 张子图给 refimg2v，与 pipeline 行为一致。
            if is_keyframe2v:
                for rel_p in (_gc.get("panel_paths") or []):
                    if not isinstance(rel_p, str):
                        continue
                    abs_p = rel_p if os.path.isabs(rel_p) else os.path.join(working_dir, rel_p)
                    if os.path.isfile(abs_p):
                        frame_paths.append(rel(abs_p))
            else:
                _cgc = desc.get("composite_grid_config") or {}
                _panel_paths = _cgc.get("cropped_panel_paths") or []
                for rel_p in _panel_paths:
                    if not isinstance(rel_p, str):
                        continue
                    abs_p = rel_p if os.path.isabs(rel_p) else os.path.join(working_dir, rel_p)
                    if os.path.isfile(abs_p):
                        frame_paths.append(rel(abs_p))
                # 兜底：若 cfg 未持久化 cropped_panel_paths，扫盘 grid_panels/ 目录
                if not frame_paths:
                    _panels_dir = os.path.join(shot_dir, "grid_panels")
                    if os.path.isdir(_panels_dir):
                        for fn in sorted(
                            (f for f in os.listdir(_panels_dir)
                             if f.startswith("panel_") and f.endswith(".png")),
                            key=lambda p: int(os.path.splitext(p)[0].split("_")[-1]),
                        ):
                            frame_paths.append(rel(os.path.join(_panels_dir, fn)))
        else:
            ff = os.path.join(shot_dir, "first_frame.png")
            if os.path.isfile(ff):
                frame_paths.append(rel(ff))
            lf = os.path.join(shot_dir, "last_frame.png")
            if os.path.isfile(lf):
                frame_paths.append(rel(lf))
        entry["reference_frames"] = frame_paths

        vc_dir = os.path.join(shot_dir, "video_candidates")
        result_paths = []
        if os.path.isdir(vc_dir):
            for f in sorted(os.listdir(vc_dir)):
                if f.endswith(".mp4"):
                    result_paths.append(rel(os.path.join(vc_dir, f)))
        if not result_paths:
            vp = os.path.join(shot_dir, "video.mp4")
            if os.path.isfile(vp):
                result_paths.append(rel(vp))
        entry["result_paths"] = result_paths
        entry["applied_result"] = result_paths[0] if result_paths else ""

    elif edit_target == "composite_grid":
        # grid2v：快照当前合成图 + composite_grid_prompt.json 的最终 prompt + 参考图
        cg_prompt = read_json(os.path.join(shot_dir, "composite_grid_prompt.json")) or {}
        entry["text_prompt"] = cg_prompt.get("text_prompt", "")
        entry["reference_images"] = [
            [resolve_ref_image_path(p), ""]
            for p in (cg_prompt.get("reference_image_paths") or [])
            if isinstance(p, str)
        ]
        result_paths = []
        cg_png = os.path.join(shot_dir, "composite_grid.png")
        if os.path.isfile(cg_png):
            result_paths.append(rel(cg_png))
        entry["result_paths"] = result_paths
        entry["applied_result"] = result_paths[0] if result_paths else ""

    elif edit_target.startswith("panel_"):
        # keyframe2v：快照该 panel 当前关键帧 + panel_{idx}_prompt.json 的 prompt + 参考图
        try:
            _pidx = int(edit_target.split("_", 1)[1])
        except (ValueError, IndexError):
            _pidx = -1
        pp = read_json(
            os.path.join(shot_dir, "grid_panels", f"panel_{_pidx}_prompt.json")
        ) or {}
        entry["text_prompt"] = pp.get("text_prompt", "")
        entry["reference_images"] = [
            [resolve_ref_image_path(p), ""]
            for p in (pp.get("reference_image_paths") or [])
            if isinstance(p, str)
        ]
        result_paths = []
        panel_png = os.path.join(shot_dir, "grid_panels", f"panel_{_pidx}.png")
        if os.path.isfile(panel_png):
            result_paths.append(rel(panel_png))
        entry["result_paths"] = result_paths
        entry["applied_result"] = result_paths[0] if result_paths else ""

    history["entries"].append(entry)
    if edit_target not in history.get("applied_versions", {}):
        history["applied_versions"][edit_target] = entry["version"]


def _sync_selector_output(shot_dir: str, frame_type: str, text_prompt: str, ref_paths: list):
    """Overwrite selector_output.json so the main view reflects the latest prompt/refs."""
    so_path = os.path.join(shot_dir, f"{frame_type}_selector_output.json")
    so = read_json(so_path) or {}
    so["text_prompt"] = text_prompt
    so["reference_image_path_and_text_pairs"] = [
        [os.path.join(WORK_DIR, rp) if not os.path.isabs(rp) else rp, ""]
        for rp in ref_paths
    ]
    write_json(so_path, so)


def _sync_selector_output_from_entry(shot_dir: str, entry: dict):
    """Restore selector_output.json from a history entry (for version restore)."""
    edit_target = entry.get("edit_target", "")
    if edit_target not in ("first_frame", "last_frame"):
        return
    so_path = os.path.join(shot_dir, f"{edit_target}_selector_output.json")
    so = read_json(so_path) or {}
    if "text_prompt" in entry:
        so["text_prompt"] = entry["text_prompt"]
    ref_images = entry.get("reference_images") or []
    so["reference_image_path_and_text_pairs"] = [
        [os.path.join(WORK_DIR, r[0]) if (r[0] and not os.path.isabs(r[0])) else r[0], r[1] if len(r) > 1 else ""]
        for r in ref_images
    ]
    write_json(so_path, so)


def _mark_frame_edited(shot_dir: str, frame_type: str, user_prompt: str):
    """Record frame edit metadata and mark motion_desc as stale.

    Does NOT overwrite ff_desc/lf_desc — those remain as the original
    structured descriptions from storyboard decomposition.  The user's
    free-form generation prompt is stored in a separate metadata field.
    """
    desc_path = os.path.join(shot_dir, "shot_description.json")
    desc = read_json(desc_path)
    if not isinstance(desc, dict):
        return
    meta_field = "_edited_ff_prompt" if frame_type == "first_frame" else "_edited_lf_prompt"
    desc[meta_field] = user_prompt
    desc["_motion_desc_stale"] = {
        "since": datetime.now().isoformat(timespec="seconds"),
        "trigger": f"{frame_type}_edit",
        "user_prompt": user_prompt,
    }
    write_json(desc_path, desc)


def _mark_video_edited(shot_dir: str, user_prompt: str):
    """Store the user's video prompt as an override.

    Does NOT overwrite motion_desc — the original LLM-decomposed value
    stays intact.  Pipeline video generation checks for this override
    and uses it directly (skipping build_video_generation_prompt wrapping).
    """
    desc_path = os.path.join(shot_dir, "shot_description.json")
    desc = read_json(desc_path)
    if not isinstance(desc, dict):
        return
    desc["_video_prompt_override"] = user_prompt
    write_json(desc_path, desc)


def _clear_edit_overrides(shot_dir: str, target: str) -> bool:
    """Clear edit-related override fields when restoring to original version.

    Returns ``True`` if the other frame still has an edit override (meaning
    a cascade is still needed).
    """
    desc_path = os.path.join(shot_dir, "shot_description.json")
    desc = read_json(desc_path)
    if not isinstance(desc, dict):
        return False
    changed = False
    other_frame_still_edited = False
    if target in ("first_frame", "last_frame"):
        meta_field = "_edited_ff_prompt" if target == "first_frame" else "_edited_lf_prompt"
        other_field = "_edited_lf_prompt" if target == "first_frame" else "_edited_ff_prompt"
        if desc.pop(meta_field, None) is not None:
            changed = True
        other_frame_still_edited = bool(desc.get(other_field))
        if other_frame_still_edited:
            desc["_motion_desc_stale"] = {
                "since": datetime.now().isoformat(timespec="seconds"),
                "trigger": f"{'last_frame' if target == 'first_frame' else 'first_frame'}_edit",
                "user_prompt": desc.get(other_field, ""),
            }
            changed = True
        elif desc.pop("_motion_desc_stale", None) is not None:
            changed = True
    elif target == "video":
        if desc.pop("_video_prompt_override", None) is not None:
            changed = True
    if changed:
        write_json(desc_path, desc)
    return other_frame_still_edited


def _create_chat_model_from_config(config: dict):
    """Instantiate only the chat_model from a pipeline config dict."""
    from dramachain_agent.tools.llm_vlm_generator import LLMVLMGenerator, build_llm_kwargs

    cm_cfg = config.get("chat_model", {})
    args = cm_cfg.get("init_args", {})
    return LLMVLMGenerator(**build_llm_kwargs(args, cm_cfg))


async def _cascade_update_motion_desc(tid: str, sd: str, shot_dir: str, shot_idx: int):
    """Best-effort LLM call to regenerate motion_desc + variation_type after a frame edit."""
    desc_path = os.path.join(shot_dir, "shot_description.json")
    try:
        desc = read_json(desc_path)
        if not isinstance(desc, dict) or not desc.get("_motion_desc_stale"):
            return

        ff_desc = desc.get("ff_desc", "")
        lf_desc = desc.get("lf_desc", "")
        visual_desc = desc.get("visual_desc", "")
        if not visual_desc:
            return

        ff_edit = desc.get("_edited_ff_prompt", "")
        lf_edit = desc.get("_edited_lf_prompt", "")

        config = load_subtask_config(sd)
        chat_model = _create_chat_model_from_config(config)

        from dramachain_agent.agents.storyboard_artist import StoryboardArtist
        artist = StoryboardArtist(chat_model=chat_model)

        result = await artist.regenerate_motion_desc(
            ff_desc=ff_desc,
            lf_desc=lf_desc,
            visual_desc=visual_desc,
            ff_edit_prompt=ff_edit,
            lf_edit_prompt=lf_edit,
        )

        desc = read_json(desc_path)
        if isinstance(desc, dict):
            old_motion = desc.get("motion_desc", "")
            desc["motion_desc"] = result["motion_desc"]
            if result.get("variation_type"):
                desc["variation_type"] = result["variation_type"]
            desc.pop("_motion_desc_stale", None)
            had_override = desc.get("_video_prompt_override")
            if had_override and old_motion != result["motion_desc"]:
                desc.pop("_video_prompt_override", None)
                append_task_log(
                    tid,
                    f"[级联更新] Shot {shot_idx} 之前的视频 Prompt 自定义已失效"
                    f"（运动描述已变更），已恢复为自动生成",
                )
            write_json(desc_path, desc)
            append_task_log(
                tid,
                f"[级联更新] Shot {shot_idx} motion_desc + variation_type "
                f"已根据编辑后的帧描述重新生成",
            )
    except Exception as exc:
        _logger.warning("motion_desc cascade update failed for shot %s: %s", shot_idx, exc)
        try:
            desc = read_json(desc_path)
            if isinstance(desc, dict) and desc.get("_motion_desc_stale"):
                stale = desc["_motion_desc_stale"]
                if not isinstance(stale, dict):
                    stale = {"since": "", "trigger": "unknown"}
                stale["failed"] = True
                stale["error"] = str(exc)[:200]
                desc["_motion_desc_stale"] = stale
                write_json(desc_path, desc)
        except Exception:
            pass
        append_task_log(tid, f"[级联更新] Shot {shot_idx} motion_desc 更新失败: {exc}")


def _invalidate_downstream_for_frame(sd: str, shot_dir: str, shot_idx: int):
    """Clear video artifacts when a frame changes — mirrors selection.py logic."""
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


def _grid_dims_for_shot(shot_dir: str) -> tuple[int, int, int, str]:
    """推断 grid2v shot 的 (grid_rows, grid_cols, num_cuts, cell_aspect_ratio)。

    优先级：composite_grid_config → composite_grid_prompt.json → 由 internal_cuts
    数量推断（≤4 → 2×2；否则 3×3）。
    """
    sd_raw = read_json(os.path.join(shot_dir, "shot_description.json")) or {}
    cfg = sd_raw.get("composite_grid_config") or {}
    rows = cfg.get("grid_rows")
    cols = cfg.get("grid_cols")
    cell = cfg.get("cell_aspect_ratio")
    n = len(sd_raw.get("internal_cuts") or [])
    if not (rows and cols):
        cgp = read_json(os.path.join(shot_dir, "composite_grid_prompt.json")) or {}
        rows = rows or cgp.get("grid_rows")
        cols = cols or cgp.get("grid_cols")
        cell = cell or cgp.get("video_ratio")
        n = n or (cgp.get("n_cuts") or 0)
    if not (rows and cols):
        rows, cols = (2, 2) if (n or 4) <= 4 else (3, 3)
    if not n:
        n = int(rows) * int(cols)
    return int(rows), int(cols), int(n), (cell or "16:9")


def _apply_composite_grid_candidate(sd: str, shot_dir: str, shot_idx: int, src_png: str):
    """把合成图候选应用为 canonical composite_grid.png：重切 panels + 更新
    composite_grid_config + 同步 first_frame.png + 清 FAILED 标记 + 失效下游视频。"""
    from dramachain_agent.utils.composite_image_utils import (
        crop_composite_to_panels,
        validate_composite_image,
    )

    composite_path = os.path.join(shot_dir, "composite_grid.png")
    # 恢复「原始版本」时 src 就是 canonical 本身，跳过自复制（否则 SameFileError）。
    if os.path.realpath(src_png) != os.path.realpath(composite_path):
        shutil.copyfile(src_png, composite_path)
    try:
        validate_composite_image(composite_path)
    except Exception:
        pass

    rows, cols, n_cuts, cell = _grid_dims_for_shot(shot_dir)
    panels_dir = os.path.join(shot_dir, "grid_panels")
    if os.path.isdir(panels_dir):
        for fn in os.listdir(panels_dir):
            if fn.startswith("panel_") and fn.endswith(".png"):
                try:
                    os.remove(os.path.join(panels_dir, fn))
                except Exception:
                    pass
    panel_paths = crop_composite_to_panels(
        composite_image_path=composite_path,
        grid_rows=rows,
        grid_cols=cols,
        output_dir=panels_dir,
        num_cuts=n_cuts,
    )

    sd_path = os.path.join(shot_dir, "shot_description.json")
    sd_raw = read_json(sd_path) or {}
    cfg = sd_raw.get("composite_grid_config") or {}
    cfg["composite_image_path"] = composite_path
    cfg["cropped_panel_paths"] = panel_paths
    cfg["grid_rows"] = rows
    cfg["grid_cols"] = cols
    cfg["cell_aspect_ratio"] = cell
    sd_raw["composite_grid_config"] = cfg
    write_json(sd_path, sd_raw)

    ff = os.path.join(shot_dir, "first_frame.png")
    try:
        shutil.copyfile(composite_path, ff)
    except Exception:
        pass
    _fp = os.path.join(shot_dir, "frame_FAILED.txt")
    if os.path.exists(_fp):
        try:
            os.remove(_fp)
        except Exception:
            pass
    _invalidate_downstream_for_frame(sd, shot_dir, shot_idx)


def _apply_panel_candidate(
    sd: str, shot_dir: str, shot_idx: int, panel_idx: int, src_png: str, text_prompt: str
):
    """把关键帧候选应用为 canonical grid_panels/panel_{idx}.png：更新 panel prompt
    json +（若 panel_0）同步 first_frame.png + 清 FAILED 标记 + 失效下游视频。

    canonical 文件名固定（panel_{idx}.png），故 grid_config.panel_paths / panels
    的相对路径无需改动，覆盖文件即可（前端按 mtime 刷新）。
    """
    panels_dir = os.path.join(shot_dir, "grid_panels")
    os.makedirs(panels_dir, exist_ok=True)
    panel_png = os.path.join(panels_dir, f"panel_{panel_idx}.png")
    # 恢复「原始版本」时 src 就是 canonical 本身，跳过自复制（否则 SameFileError）。
    if os.path.realpath(src_png) != os.path.realpath(panel_png):
        shutil.copyfile(src_png, panel_png)

    pp_path = os.path.join(panels_dir, f"panel_{panel_idx}_prompt.json")
    pp = read_json(pp_path) or {}
    pp["text_prompt"] = text_prompt
    pp["cut_idx"] = panel_idx
    write_json(pp_path, pp)

    if panel_idx == 0:
        ff = os.path.join(shot_dir, "first_frame.png")
        try:
            shutil.copyfile(panel_png, ff)
        except Exception:
            pass
    _fp = os.path.join(shot_dir, "frame_FAILED.txt")
    if os.path.exists(_fp):
        try:
            os.remove(_fp)
        except Exception:
            pass
    _invalidate_downstream_for_frame(sd, shot_dir, shot_idx)


def _invalidate_downstream_for_video(sd: str, shot_idx: int | None = None):
    for p in (os.path.join(sd, "final_video.mp4"), os.path.join(sd, "final_video_report.json"),
              os.path.join(sd, "final_report.json")):
        try:
            if os.path.exists(p):
                os.remove(p)
        except Exception:
            pass
    if shot_idx is not None:
        _clear_video_selection_for_shot(sd, shot_idx)


def _clear_video_selection_for_shot(sd: str, shot_idx: int):
    """Remove the shot entry from selection.json so final video uses canonical video.mp4."""
    sel_path = os.path.join(sd, "selection.json")
    sel = read_json(sel_path)
    if not isinstance(sel, dict):
        return
    key = str(shot_idx)
    if key in sel:
        del sel[key]
        write_json(sel_path, sel)


def _find_entry(history: dict, version: int, edit_target: str):
    for e in history["entries"]:
        if e["version"] == version and e.get("edit_target") == edit_target:
            return e
    return None


# ── edit-frame ────────────────────────────────────────────────

@router.post("/api/tasks/{tid}/subtasks/{sname}/shots/{shot_idx}/edit-frame")
async def api_edit_frame(tid: str, sname: str, shot_idx: int, req: FrameEditRequest):
    sd = get_subtask_working_dir(tid, sname)
    shot_dir = os.path.join(sd, "shots", str(shot_idx))
    if not os.path.isdir(shot_dir):
        raise HTTPException(404, f"Shot {shot_idx} 不存在")
    if req.frame_type not in ("first_frame", "last_frame"):
        raise HTTPException(400, "frame_type 必须为 first_frame 或 last_frame")
    for rp in req.reference_image_paths:
        _work_file(rp)

    # ── 拒绝在 composite-grid 模式下编辑首/尾帧 ──
    sd_json = os.path.join(shot_dir, "shot_description.json")
    try:
        if os.path.exists(sd_json):
            with open(sd_json, "r", encoding="utf-8") as _f:
                _sd_raw = json.load(_f) or {}
            _cuts = _sd_raw.get("internal_cuts") or []
            if isinstance(_cuts, list) and len(_cuts) >= 2:
                raise HTTPException(
                    400,
                    f"Shot {shot_idx} 处于多宫格合成图模式（{len(_cuts)} 个 internal_cuts），"
                    f"请在合成图编辑入口操作；若要回退到标准首尾帧模式，请清空 internal_cuts。",
                )
    except HTTPException:
        raise
    except Exception:
        pass

    regen_key = f"{tid}__{sname}__edit_frame__shot{shot_idx}__{req.frame_type}"
    with _active_regens_lock:
        if regen_key in _active_regens:
            raise HTTPException(409, f"Shot {shot_idx} {req.frame_type} 正在生成中，请稍候")
        _active_regens[regen_key] = {
            "type": "edit_frame", "shot_idx": shot_idx,
            "frame_type": req.frame_type,
            "label": f"Shot {shot_idx} {req.frame_type} 自由编辑生成中",
        }

    try:
        config = load_subtask_config(sd)
        history = _load_edit_history(shot_dir)
        _ensure_original_snapshot(shot_dir, req.frame_type, history, sd)
        version = _next_version(history, req.frame_type)

        entry = {
            "version": version,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "edit_target": req.frame_type,
            "type": "prompt_edit",
            "status": "generating",
            "text_prompt": req.text_prompt,
            "reference_images": [[rp, ""] for rp in req.reference_image_paths],
            "result_paths": [],
            "applied_result": "",
            "edit_note": req.edit_note,
        }
        history["entries"].append(entry)
        history["applied_versions"][req.frame_type] = version
        _save_edit_history(shot_dir, history)
    except Exception:
        with _active_regens_lock:
            _active_regens.pop(regen_key, None)
        raise

    append_task_log(tid, f"[自由编辑] Shot {shot_idx} {req.frame_type} 开始生成 (v{version}, count={req.count})")

    asyncio.create_task(_bg_frame_edit(
        tid=tid, sname=sname, shot_idx=shot_idx,
        frame_type=req.frame_type, text_prompt=req.text_prompt,
        reference_image_paths=list(req.reference_image_paths),
        count=req.count, version=version, config=config,
        sd=sd, shot_dir=shot_dir, regen_key=regen_key,
    ))

    return {
        "ok": True,
        "version": version,
        "status": "generating",
        "message": f"Shot {shot_idx} {req.frame_type} 编辑已提交，生成中… (v{version})",
    }


async def _bg_frame_edit(*, tid, sname, shot_idx, frame_type, text_prompt,
                         reference_image_paths, count, version, config,
                         sd, shot_dir, regen_key):
    """Background task that performs the actual frame generation."""
    try:
        from ..regen_helpers import generate_frame_with_custom_prompt

        generated, err = await asyncio.to_thread(
            generate_frame_with_custom_prompt,
            working_dir=sd, shot_idx=shot_idx, frame_type=frame_type,
            text_prompt=text_prompt, reference_image_paths=reference_image_paths,
            count=count, version=version, config=config,
        )

        history = _load_edit_history(shot_dir)
        target_entry = _find_entry(history, version, frame_type)

        if not target_entry:
            _logger.warning(
                "edit_history entry lost for shot %s %s v%s (concurrent write); re-inserting",
                shot_idx, frame_type, version,
            )
            target_entry = {
                "version": version,
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "edit_target": frame_type,
                "type": "prompt_edit",
                "text_prompt": text_prompt,
                "reference_images": [
                    [rp, ""] for rp in reference_image_paths
                ],
                "result_paths": [],
                "applied_result": "",
                "edit_note": "",
            }
            history["entries"].append(target_entry)

        if not generated:
            target_entry["status"] = "failed"
            target_entry["error"] = str(err or "生成结果为空")
            _save_edit_history(shot_dir, history)
            append_task_log(tid, f"[自由编辑] Shot {shot_idx} {frame_type} v{version} 失败: {err or '生成结果为空'}")
            return

        result_paths = [rel(p) for p in generated]
        target_entry.pop("status", None)
        target_entry["result_paths"] = result_paths
        target_entry["applied_result"] = result_paths[0]
        if err:
            target_entry["edit_note"] = (target_entry.get("edit_note") or "") + f" (partial: {err})"

        cur_applied = history["applied_versions"].get(frame_type)
        user_restored_other = (
            cur_applied is not None
            and cur_applied != version
            and any(
                e.get("version") == cur_applied
                and e.get("edit_target") == frame_type
                and e.get("result_paths")
                and not e.get("status")
                for e in history["entries"]
            )
        )
        if not user_restored_other:
            canonical = os.path.join(shot_dir, f"{frame_type}.png")
            shutil.copyfile(generated[0], canonical)
            _invalidate_downstream_for_frame(sd, shot_dir, shot_idx)
            history["applied_versions"][frame_type] = version
            _sync_selector_output(shot_dir, frame_type, text_prompt, reference_image_paths)
            _mark_frame_edited(shot_dir, frame_type, text_prompt)
        _save_edit_history(shot_dir, history)

        append_task_log(tid, f"[自由编辑] Shot {shot_idx} {frame_type} v{version} 完成 ({len(generated)} 个候选)")

        if not user_restored_other:
            asyncio.create_task(_cascade_update_motion_desc(tid, sd, shot_dir, shot_idx))

    except Exception as exc:
        try:
            history = _load_edit_history(shot_dir)
            target_entry = _find_entry(history, version, frame_type)
            if target_entry:
                target_entry["status"] = "failed"
                target_entry["error"] = str(exc)
            _save_edit_history(shot_dir, history)
        except Exception:
            pass
        append_task_log(tid, f"[自由编辑] Shot {shot_idx} {frame_type} v{version} 异常: {exc}")
    finally:
        with _active_regens_lock:
            _active_regens.pop(regen_key, None)


# ── edit-video ────────────────────────────────────────────────

@router.post("/api/tasks/{tid}/subtasks/{sname}/shots/{shot_idx}/edit-video")
async def api_edit_video(tid: str, sname: str, shot_idx: int, req: VideoEditRequest):
    sd = get_subtask_working_dir(tid, sname)
    shot_dir = os.path.join(sd, "shots", str(shot_idx))
    if not os.path.isdir(shot_dir):
        raise HTTPException(404, f"Shot {shot_idx} 不存在")

    regen_key = f"{tid}__{sname}__edit_video__shot{shot_idx}"
    with _active_regens_lock:
        if regen_key in _active_regens:
            raise HTTPException(409, f"Shot {shot_idx} 视频正在生成中，请稍候")
        _active_regens[regen_key] = {
            "type": "edit_video", "shot_idx": shot_idx,
            "label": f"Shot {shot_idx} 视频自由编辑生成中",
        }

    try:
        config = load_subtask_config(sd)
        history = _load_edit_history(shot_dir)
        _ensure_original_snapshot(shot_dir, "video", history, sd)
        version = _next_version(history, "video")

        frame_paths = []
        for fp in ("first_frame.png", "last_frame.png"):
            fpp = os.path.join(shot_dir, fp)
            if os.path.isfile(fpp):
                frame_paths.append(rel(fpp))

        entry = {
            "version": version,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "edit_target": "video",
            "type": "prompt_edit",
            "status": "generating",
            "text_prompt": req.text_prompt,
            "reference_frames": frame_paths,
            "result_paths": [],
            "applied_result": "",
            "edit_note": req.edit_note,
        }
        history["entries"].append(entry)
        history["applied_versions"]["video"] = version
        _save_edit_history(shot_dir, history)
    except Exception:
        with _active_regens_lock:
            _active_regens.pop(regen_key, None)
        raise

    append_task_log(tid, f"[自由编辑] Shot {shot_idx} video 开始生成 (v{version}, count={req.count})")

    asyncio.create_task(_bg_video_edit(
        tid=tid, sname=sname, shot_idx=shot_idx,
        text_prompt=req.text_prompt, count=req.count,
        version=version, config=config,
        sd=sd, shot_dir=shot_dir, regen_key=regen_key,
    ))

    return {
        "ok": True,
        "version": version,
        "status": "generating",
        "message": f"Shot {shot_idx} 视频编辑已提交，生成中… (v{version})",
    }


async def _bg_video_edit(*, tid, sname, shot_idx, text_prompt, count,
                         version, config, sd, shot_dir, regen_key):
    """Background task that performs the actual video generation."""
    try:
        from ..regen_helpers import generate_video_with_custom_prompt

        generated, err = await asyncio.to_thread(
            generate_video_with_custom_prompt,
            working_dir=sd, shot_idx=shot_idx,
            text_prompt=text_prompt, count=count,
            version=version, config=config,
        )

        history = _load_edit_history(shot_dir)
        target_entry = _find_entry(history, version, "video")

        if not target_entry:
            _logger.warning(
                "edit_history entry lost for shot %s video v%s (concurrent write); re-inserting",
                shot_idx, version,
            )
            target_entry = {
                "version": version,
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "edit_target": "video",
                "type": "prompt_edit",
                "text_prompt": text_prompt,
                "result_paths": [],
                "applied_result": "",
                "edit_note": "",
            }
            history["entries"].append(target_entry)

        if not generated:
            target_entry["status"] = "failed"
            target_entry["error"] = str(err or "生成结果为空")
            _save_edit_history(shot_dir, history)
            append_task_log(tid, f"[自由编辑] Shot {shot_idx} video v{version} 失败: {err or '生成结果为空'}")
            return

        result_paths = [rel(p) for p in generated]
        target_entry.pop("status", None)
        target_entry["result_paths"] = result_paths
        target_entry["applied_result"] = result_paths[0]
        if err:
            target_entry["edit_note"] = (target_entry.get("edit_note") or "") + f" (partial: {err})"

        cur_vid = history["applied_versions"].get("video")
        user_restored_other = (
            cur_vid is not None
            and cur_vid != version
            and any(
                e.get("version") == cur_vid
                and e.get("edit_target") == "video"
                and e.get("result_paths")
                and not e.get("status")
                for e in history["entries"]
            )
        )
        if not user_restored_other:
            canonical = os.path.join(shot_dir, "video.mp4")
            shutil.copyfile(generated[0], canonical)
            _invalidate_downstream_for_video(sd, shot_idx)
            history["applied_versions"]["video"] = version
            _mark_video_edited(shot_dir, text_prompt)
        _save_edit_history(shot_dir, history)

        append_task_log(tid, f"[自由编辑] Shot {shot_idx} video v{version} 完成 ({len(generated)} 个候选)")

    except Exception as exc:
        try:
            history = _load_edit_history(shot_dir)
            target_entry = _find_entry(history, version, "video")
            if target_entry:
                target_entry["status"] = "failed"
                target_entry["error"] = str(exc)
            _save_edit_history(shot_dir, history)
        except Exception:
            pass
        append_task_log(tid, f"[自由编辑] Shot {shot_idx} video v{version} 异常: {exc}")
    finally:
        with _active_regens_lock:
            _active_regens.pop(regen_key, None)


# ── edit-reference-image ──────────────────────────────────────

@router.post("/api/tasks/{tid}/subtasks/{sname}/shots/{shot_idx}/edit-reference-image")
async def api_edit_reference_image(tid: str, sname: str, shot_idx: int, req: ReferenceImageEditRequest):
    sd = get_subtask_working_dir(tid, sname)
    shot_dir = os.path.join(sd, "shots", str(shot_idx))
    if not os.path.isdir(shot_dir):
        raise HTTPException(404, f"Shot {shot_idx} 不存在")
    if req.frame_type not in ("first_frame", "last_frame"):
        raise HTTPException(400, "frame_type 必须为 first_frame 或 last_frame")
    source_image_path = _work_file(req.source_image_path)

    config = load_subtask_config(sd)
    history = _load_edit_history(shot_dir)
    version = _next_version(history, req.frame_type)

    regen_key = f"{tid}__{sname}__edit_ref__shot{shot_idx}__{req.frame_type}__v{version}"
    with _active_regens_lock:
        _active_regens[regen_key] = {
            "type": "edit_ref", "shot_idx": shot_idx,
            "label": f"Shot {shot_idx} 参考图编辑中",
        }

    try:
        from ..regen_helpers import edit_reference_image

        result_path, err = await asyncio.to_thread(
            edit_reference_image,
            working_dir=sd,
            shot_idx=shot_idx,
            frame_type=req.frame_type,
            source_image_path=source_image_path,
            edit_instruction=req.edit_instruction,
            version=version,
            config=config,
        )
        if err:
            raise HTTPException(500, f"参考图编辑失败: {err}")

        return {
            "ok": True,
            "result_path": rel(result_path),
            "message": "参考图编辑完成",
        }
    finally:
        with _active_regens_lock:
            _active_regens.pop(regen_key, None)


# ── upload-reference-image ────────────────────────────────────

@router.post("/api/tasks/{tid}/subtasks/{sname}/shots/{shot_idx}/upload-reference-image")
async def api_upload_reference_image(
    tid: str, sname: str, shot_idx: int,
    frame_type: str = Query(..., description="first_frame | last_frame"),
    file: UploadFile = File(...),
):
    sd = get_subtask_working_dir(tid, sname)
    shot_dir = os.path.join(sd, "shots", str(shot_idx))
    if not os.path.isdir(shot_dir):
        raise HTTPException(404, f"Shot {shot_idx} 不存在")
    if frame_type not in ("first_frame", "last_frame"):
        raise HTTPException(400, "frame_type 必须为 first_frame 或 last_frame")

    upload_dir = os.path.join(shot_dir, f"{frame_type}_edits", "uploads")
    os.makedirs(upload_dir, exist_ok=True)

    fname = f"upload_{uuid.uuid4().hex[:8]}{_upload_ext(file.filename)}"
    dest = os.path.join(upload_dir, fname)
    content = await file.read()
    with open(dest, "wb") as f:
        f.write(content)

    return {
        "ok": True,
        "path": rel(dest),
        "message": "上传成功",
    }


# ── edit-status (lightweight poll endpoint) ───────────────────

@router.get("/api/tasks/{tid}/subtasks/{sname}/shots/{shot_idx}/edit-status")
async def api_edit_status(
    tid: str, sname: str, shot_idx: int,
    edit_target: str | None = Query(default=None, description="first_frame | last_frame | video"),
):
    """Return entries that still have a status (generating / failed)."""
    sd = get_subtask_working_dir(tid, sname)
    shot_dir = os.path.join(sd, "shots", str(shot_idx))
    if not os.path.isdir(shot_dir):
        return {"active": []}

    history = _load_edit_history(shot_dir)
    dirty = False
    active = []
    for e in history["entries"]:
        st = e.get("status")
        if not st:
            continue
        if edit_target and e.get("edit_target") != edit_target:
            continue
        if st == "generating":
            et = e.get("edit_target", "")
            if et in ("first_frame", "last_frame"):
                rk = f"{tid}__{sname}__edit_frame__shot{shot_idx}__{et}"
            elif et == "video":
                rk = f"{tid}__{sname}__edit_video__shot{shot_idx}"
            elif et == "composite_grid":
                rk = f"{tid}__{sname}__edit_composite_grid__shot{shot_idx}"
            elif et.startswith("panel_"):
                rk = f"{tid}__{sname}__edit_panel__shot{shot_idx}__p{et.split('_', 1)[1]}"
            else:
                rk = None
            if rk and rk not in _active_regens:
                e["status"] = "failed"
                e["error"] = "生成任务丢失（服务可能已重启），请重新提交"
                dirty = True
                st = "failed"
        active.append({
            "version": e["version"],
            "edit_target": e.get("edit_target"),
            "status": st,
            "timestamp": e.get("timestamp"),
            "error": e.get("error"),
        })
    if dirty:
        _save_edit_history(shot_dir, history)
    return {"active": active}


# ── edit-history ──────────────────────────────────────────────

@router.get("/api/tasks/{tid}/subtasks/{sname}/shots/{shot_idx}/edit-history")
async def api_get_edit_history(
    tid: str, sname: str, shot_idx: int,
    edit_target: str | None = Query(default=None, description="first_frame | last_frame | video — 不传则返回全部"),
):
    sd = get_subtask_working_dir(tid, sname)
    shot_dir = os.path.join(sd, "shots", str(shot_idx))
    if not os.path.isdir(shot_dir):
        raise HTTPException(404, f"Shot {shot_idx} 不存在")

    history = _load_edit_history(shot_dir)
    entries = history["entries"]
    if edit_target:
        entries = [e for e in entries if e.get("edit_target") == edit_target]

    return {"entries": entries, "applied_versions": history.get("applied_versions", {})}


# ── restore-edit ──────────────────────────────────────────────

@router.post("/api/tasks/{tid}/subtasks/{sname}/shots/{shot_idx}/restore-edit")
async def api_restore_edit(tid: str, sname: str, shot_idx: int, req: EditHistoryRestoreRequest):
    sd = get_subtask_working_dir(tid, sname)
    shot_dir = os.path.join(sd, "shots", str(shot_idx))
    if not os.path.isdir(shot_dir):
        raise HTTPException(404, f"Shot {shot_idx} 不存在")

    history = _load_edit_history(shot_dir)
    target_entry = None
    for e in history["entries"]:
        if e["version"] == req.version and e.get("edit_target") == req.edit_target:
            target_entry = e
            break
    if not target_entry:
        raise HTTPException(404, f"版本 {req.version} (target={req.edit_target}) 不存在")

    result_paths = target_entry.get("result_paths") or []
    ci = min(req.candidate_index, len(result_paths) - 1) if result_paths else -1

    need_motion_cascade = False

    if req.edit_target in ("first_frame", "last_frame"):
        if ci < 0:
            raise HTTPException(400, "该版本无可用候选")
        src_rel = result_paths[ci]
        src = os.path.join(WORK_DIR, src_rel) if not os.path.isabs(src_rel) else src_rel
        if not os.path.isfile(src):
            raise HTTPException(404, f"候选文件不存在: {src_rel}")
        canonical = os.path.join(shot_dir, f"{req.edit_target}.png")
        shutil.copyfile(src, canonical)
        _invalidate_downstream_for_frame(sd, shot_dir, shot_idx)

        target_entry["applied_result"] = src_rel
        _sync_selector_output_from_entry(shot_dir, target_entry)

        if target_entry.get("type") == "original":
            other_still_edited = _clear_edit_overrides(shot_dir, req.edit_target)
            if other_still_edited:
                need_motion_cascade = True
        else:
            restored_prompt = target_entry.get("text_prompt", "")
            if restored_prompt:
                _mark_frame_edited(shot_dir, req.edit_target, restored_prompt)
                need_motion_cascade = True

    elif req.edit_target == "video":
        if ci < 0:
            raise HTTPException(400, "该版本无可用候选")
        src_rel = result_paths[ci]
        src = os.path.join(WORK_DIR, src_rel) if not os.path.isabs(src_rel) else src_rel
        if not os.path.isfile(src):
            raise HTTPException(404, f"候选文件不存在: {src_rel}")
        canonical = os.path.join(shot_dir, "video.mp4")
        shutil.copyfile(src, canonical)
        _invalidate_downstream_for_video(sd, shot_idx)

        target_entry["applied_result"] = src_rel

        if target_entry.get("type") == "original":
            _clear_edit_overrides(shot_dir, "video")
        else:
            restored_prompt = target_entry.get("text_prompt", "")
            if restored_prompt:
                _mark_video_edited(shot_dir, restored_prompt)

    elif req.edit_target == "composite_grid":
        if ci < 0:
            raise HTTPException(400, "该版本无可用候选")
        src_rel = result_paths[ci]
        src = os.path.join(WORK_DIR, src_rel) if not os.path.isabs(src_rel) else src_rel
        if not os.path.isfile(src):
            raise HTTPException(404, f"候选文件不存在: {src_rel}")
        _apply_composite_grid_candidate(sd, shot_dir, shot_idx, src)
        target_entry["applied_result"] = src_rel
        # 同步 composite_grid_prompt.json 的 text_prompt，使前端展示与已应用版本一致
        restored_prompt = target_entry.get("text_prompt", "")
        if restored_prompt:
            _cgp_path = os.path.join(shot_dir, "composite_grid_prompt.json")
            _cgp = read_json(_cgp_path) or {}
            _cgp["text_prompt"] = restored_prompt
            write_json(_cgp_path, _cgp)

    elif req.edit_target.startswith("panel_"):
        if ci < 0:
            raise HTTPException(400, "该版本无可用候选")
        try:
            _pidx = int(req.edit_target.split("_", 1)[1])
        except (ValueError, IndexError):
            raise HTTPException(400, f"非法 panel edit_target: {req.edit_target}")
        src_rel = result_paths[ci]
        src = os.path.join(WORK_DIR, src_rel) if not os.path.isabs(src_rel) else src_rel
        if not os.path.isfile(src):
            raise HTTPException(404, f"候选文件不存在: {src_rel}")
        _apply_panel_candidate(
            sd, shot_dir, shot_idx, _pidx, src, target_entry.get("text_prompt", "")
        )
        target_entry["applied_result"] = src_rel

    else:
        raise HTTPException(
            400, "edit_target 必须为 first_frame / last_frame / video / composite_grid / panel_<idx>"
        )

    history["applied_versions"][req.edit_target] = req.version
    _save_edit_history(shot_dir, history)

    append_task_log(tid, f"[自由编辑] Shot {shot_idx} {req.edit_target} 恢复到 v{req.version}")

    if need_motion_cascade:
        asyncio.create_task(_cascade_update_motion_desc(tid, sd, shot_dir, shot_idx))

    return {
        "ok": True,
        "message": f"已恢复 Shot {shot_idx} {req.edit_target} 到 v{req.version}",
    }


@router.post("/api/tasks/{tid}/subtasks/{sname}/shots/{shot_idx}/retry-motion-cascade")
async def api_retry_motion_cascade(tid: str, sname: str, shot_idx: int):
    """Manually retry a failed motion_desc cascade update."""
    sd = get_subtask_working_dir(tid, sname)
    shot_dir = os.path.join(sd, "shots", str(shot_idx))
    if not os.path.isdir(shot_dir):
        raise HTTPException(404, f"Shot {shot_idx} 目录不存在")

    desc_path = os.path.join(shot_dir, "shot_description.json")
    desc = read_json(desc_path)
    if not isinstance(desc, dict) or not desc.get("_motion_desc_stale"):
        return {"ok": True, "message": "motion_desc 不需要更新"}

    stale = desc["_motion_desc_stale"]
    if isinstance(stale, dict):
        stale.pop("failed", None)
        stale.pop("error", None)
        stale["since"] = datetime.now().isoformat(timespec="seconds")
        write_json(desc_path, desc)

    asyncio.create_task(_cascade_update_motion_desc(tid, sd, shot_dir, shot_idx))
    return {"ok": True, "message": f"已重新触发 Shot {shot_idx} motion_desc 级联更新"}


# ══════════════════════════════════════════════════════════════
# Character Portrait Free Edit
# ══════════════════════════════════════════════════════════════

def _char_edit_history_path(char_dir: str) -> str:
    return os.path.join(char_dir, "edit_history.json")


def _load_char_edit_history(char_dir: str) -> dict:
    path = _char_edit_history_path(char_dir)
    data = read_json(path)
    if isinstance(data, dict) and "entries" in data:
        if "applied_versions" not in data:
            data["applied_versions"] = {}
        return data
    return {"entries": [], "applied_versions": {}}


def _save_char_edit_history(char_dir: str, history: dict):
    write_json(_char_edit_history_path(char_dir), history)


def _char_next_version(history: dict) -> int:
    if not history["entries"]:
        return 0
    return max(e["version"] for e in history["entries"]) + 1


def _resolve_char_dir(sd: str, char_dir_name: str) -> str:
    char_dir = child_path(os.path.join(sd, "character_portraits"), char_dir_name, "角色目录名")
    if not os.path.isdir(char_dir):
        raise HTTPException(404, f"角色目录不存在: {char_dir_name}")
    return char_dir


def _ensure_char_original_snapshot(char_dir: str, history: dict, sd: str):
    """If no original entry exists for portrait_group, capture the current state."""
    et = "portrait_group"
    if any(e.get("edit_target") == et for e in history["entries"]):
        return

    parts = os.path.basename(char_dir).split("_", 1)
    identifier = parts[1] if len(parts) > 1 else os.path.basename(char_dir)

    chars_path = os.path.join(sd, "characters.json")
    chars = read_json(chars_path) or []
    char_desc = ""
    for ch in chars:
        if isinstance(ch, dict) and ch.get("identifier_in_scene") == identifier:
            static = ch.get("static_features") or ""
            char_desc = static
            break

    style_path = os.path.join(sd, "style.txt")
    style_text = ""
    if os.path.isfile(style_path):
        try:
            with open(style_path, "r", encoding="utf-8") as f:
                style_text = f.read().strip()
        except Exception:
            pass

    version = _char_next_version(history)
    backup_dir = os.path.join(char_dir, "portrait_edits", f"v{version}")
    os.makedirs(backup_dir, exist_ok=True)

    ref_images = []
    result_paths = []
    for view in ("front", "side", "back"):
        src = os.path.join(char_dir, f"{view}.png")
        if os.path.isfile(src):
            dst = os.path.join(backup_dir, f"{view}.png")
            shutil.copyfile(src, dst)
            result_paths.append(rel(dst))
            ref_images.append([rel(dst), f"{view} view"])
        else:
            result_paths.append("")
    entry = {
        "version": version,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "edit_target": et,
        "type": "original",
        "edit_note": "",
        "text_prompt": char_desc,
        "style": style_text,
        "reference_images": ref_images,
        "result_paths": result_paths,
        "applied_result": result_paths[0] if result_paths else "",
    }
    history["entries"].append(entry)
    if et not in history.get("applied_versions", {}):
        history["applied_versions"][et] = version


def _update_portrait_registry(sd: str, char_dir: str):
    """Update character_portraits_registry.json to point to the canonical files."""
    reg_path = os.path.join(sd, "character_portraits_registry.json")
    reg = read_json(reg_path) or {}
    parts = os.path.basename(char_dir).split("_", 1)
    identifier = parts[1] if len(parts) > 1 else os.path.basename(char_dir)
    for view in ("front", "side", "back"):
        vp = os.path.join(char_dir, f"{view}.png")
        if os.path.isfile(vp):
            reg.setdefault(identifier, {})[view] = {
                "path": vp,
                "description": f"A {view} view portrait of {identifier}.",
            }
    write_json(reg_path, reg)


# ── edit-character-portrait ──────────────────────────────────

@router.post("/api/tasks/{tid}/subtasks/{sname}/edit-character-portrait")
async def api_edit_character_portrait(tid: str, sname: str, req: CharacterPortraitEditRequest):
    sd = get_subtask_working_dir(tid, sname)
    char_dir = _resolve_char_dir(sd, req.char_dir_name)
    for rp in req.reference_image_paths:
        _work_file(rp)

    regen_key = f"{tid}__{sname}__edit_char__{req.char_dir_name}"
    with _active_regens_lock:
        if regen_key in _active_regens:
            raise HTTPException(409, f"角色 {req.char_dir_name} 正在生成中，请稍候")
        _active_regens[regen_key] = {
            "type": "edit_character_portrait",
            "char_dir_name": req.char_dir_name,
            "label": f"角色 {req.char_dir_name} 自由编辑生成中",
        }

    try:
        config = load_subtask_config(sd)
        history = _load_char_edit_history(char_dir)
        _ensure_char_original_snapshot(char_dir, history, sd)
        version = _char_next_version(history)

        entry = {
            "version": version,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "edit_target": "portrait_group",
            "type": "prompt_edit",
            "status": "generating",
            "text_prompt": req.text_prompt,
            "style": req.style,
            "reference_images": [[rp, ""] for rp in req.reference_image_paths],
            "result_paths": [],
            "applied_result": "",
            "edit_note": req.edit_note,
        }
        history["entries"].append(entry)
        history["applied_versions"]["portrait_group"] = version
        _save_char_edit_history(char_dir, history)
    except Exception:
        with _active_regens_lock:
            _active_regens.pop(regen_key, None)
        raise

    append_task_log(tid, f"[自由编辑] 角色 {req.char_dir_name} 开始肖像生成 (v{version})")

    asyncio.create_task(_bg_character_edit(
        tid=tid, sname=sname,
        char_dir_name=req.char_dir_name,
        text_prompt=req.text_prompt,
        reference_image_paths=list(req.reference_image_paths),
        style=req.style,
        version=version, config=config,
        sd=sd, char_dir=char_dir, regen_key=regen_key,
    ))

    return {
        "ok": True,
        "version": version,
        "status": "generating",
        "message": f"角色 {req.char_dir_name} 肖像编辑已提交 (v{version})",
    }


async def _bg_character_edit(
    *,
    tid: str, sname: str,
    char_dir_name: str,
    text_prompt: str,
    reference_image_paths: list,
    style: str,
    version: int, config: dict,
    sd: str, char_dir: str, regen_key: str,
):
    try:
        from ..regen_helpers import generate_character_portrait_with_custom_prompt
        results, err = await asyncio.to_thread(
            generate_character_portrait_with_custom_prompt,
            working_dir=sd,
            char_dir_name=char_dir_name,
            text_prompt=text_prompt,
            reference_image_paths=reference_image_paths,
            style=style,
            version=version,
            config=config,
        )

        history = _load_char_edit_history(char_dir)
        target_entry = None
        for e in history["entries"]:
            if e["version"] == version and e.get("edit_target") == "portrait_group":
                target_entry = e
                break

        if err and "front" not in results:
            if target_entry:
                target_entry["status"] = "failed"
                target_entry["error"] = str(err)
            _save_char_edit_history(char_dir, history)
            append_task_log(tid, f"[自由编辑] 角色 {char_dir_name} v{version} 失败: {err}")
            return

        result_paths = []
        for view in ("front", "side", "back"):
            if view in results:
                result_paths.append(rel(results[view]))
            else:
                result_paths.append("")

        if target_entry:
            target_entry.pop("status", None)
            target_entry["result_paths"] = result_paths
            target_entry["applied_result"] = result_paths[0]
            if err:
                target_entry["edit_note"] = (target_entry.get("edit_note") or "") + f" (partial: {err})"

        cur_pg = history["applied_versions"].get("portrait_group")
        pg_switched = cur_pg is not None and cur_pg != version and not any(
            e.get("version") == cur_pg and e.get("status") == "generating"
            for e in history["entries"] if e.get("edit_target") == "portrait_group"
        )
        if not pg_switched:
            for view in ("front", "side", "back"):
                if view in results:
                    canonical = os.path.join(char_dir, f"{view}.png")
                    shutil.copyfile(results[view], canonical)
            _update_portrait_registry(sd, char_dir)
            parts = char_dir_name.split("_", 1)
            char_idx = int(parts[0]) if parts[0].isdigit() else 0
            char_name = parts[1] if len(parts) > 1 else char_dir_name
            try:
                from dramachain_agent.web.task_runner import invalidate_downstream_for_character
                invalidate_downstream_for_character(sd, char_name, char_idx)
            except Exception as ie:
                append_task_log(tid, f"[自由编辑] 角色下游失效清理异常: {ie}")
            history["applied_versions"]["portrait_group"] = version
        _save_char_edit_history(char_dir, history)

        append_task_log(tid, f"[自由编辑] 角色 {char_dir_name} v{version} 完成")

    except Exception as exc:
        try:
            history = _load_char_edit_history(char_dir)
            for e in history["entries"]:
                if e["version"] == version and e.get("edit_target") == "portrait_group":
                    e["status"] = "failed"
                    e["error"] = str(exc)
                    break
            _save_char_edit_history(char_dir, history)
        except Exception:
            pass
        append_task_log(tid, f"[自由编辑] 角色 {char_dir_name} v{version} 异常: {exc}")
    finally:
        with _active_regens_lock:
            _active_regens.pop(regen_key, None)


# ── character-portrait-edit-history / status ──────────────────

@router.get("/api/tasks/{tid}/subtasks/{sname}/character-portrait-edit-history")
async def api_char_edit_history(tid: str, sname: str, char_dir_name: str = Query(...)):
    sd = get_subtask_working_dir(tid, sname)
    char_dir = _resolve_char_dir(sd, char_dir_name)
    history = _load_char_edit_history(char_dir)
    return {
        "entries": history["entries"],
        "applied_versions": history.get("applied_versions", {}),
    }


@router.get("/api/tasks/{tid}/subtasks/{sname}/character-portrait-edit-status")
async def api_char_edit_status(tid: str, sname: str, char_dir_name: str = Query(...)):
    sd = get_subtask_working_dir(tid, sname)
    char_dir = _resolve_char_dir(sd, char_dir_name)
    history = _load_char_edit_history(char_dir)
    dirty = False
    active = []
    rk = f"{tid}__{sname}__edit_char__{char_dir_name}"
    for e in history["entries"]:
        st = e.get("status")
        if not st:
            continue
        if st == "generating" and rk not in _active_regens:
            e["status"] = "failed"
            e["error"] = "生成任务丢失（服务可能已重启），请重新提交"
            dirty = True
            st = "failed"
        active.append(e)
    if dirty:
        _save_char_edit_history(char_dir, history)
    return {"active": active}


# ── upload-character-reference ────────────────────────────────

@router.post("/api/tasks/{tid}/subtasks/{sname}/upload-character-reference")
async def api_upload_char_ref(
    tid: str, sname: str,
    char_dir_name: str = Query(...),
    file: UploadFile = File(...),
):
    sd = get_subtask_working_dir(tid, sname)
    char_dir = _resolve_char_dir(sd, char_dir_name)
    upload_dir = os.path.join(char_dir, "uploaded_refs")
    os.makedirs(upload_dir, exist_ok=True)
    fname = f"{uuid.uuid4().hex[:12]}{_upload_ext(file.filename)}"
    dest = os.path.join(upload_dir, fname)
    data = await file.read()
    with open(dest, "wb") as f:
        f.write(data)
    return {"ok": True, "path": rel(dest)}


# ── restore-character-portrait ────────────────────────────────

@router.post("/api/tasks/{tid}/subtasks/{sname}/restore-character-portrait")
async def api_restore_char_portrait(tid: str, sname: str, req: CharacterPortraitRestoreRequest):
    sd = get_subtask_working_dir(tid, sname)
    char_dir = _resolve_char_dir(sd, req.char_dir_name)
    history = _load_char_edit_history(char_dir)

    target_entry = None
    for e in history["entries"]:
        if e["version"] == req.version and e.get("edit_target") == "portrait_group":
            target_entry = e
            break
    if not target_entry:
        raise HTTPException(404, f"版本 {req.version} 不存在")

    result_paths = target_entry.get("result_paths") or []
    if not result_paths or not any(result_paths):
        raise HTTPException(400, "该版本无可用结果")

    for i, view in enumerate(("front", "side", "back")):
        if i < len(result_paths) and result_paths[i]:
            src_rel = result_paths[i]
            src = os.path.join(WORK_DIR, src_rel) if not os.path.isabs(src_rel) else src_rel
            if os.path.isfile(src):
                canonical = os.path.join(char_dir, f"{view}.png")
                if os.path.realpath(src) != os.path.realpath(canonical):
                    shutil.copyfile(src, canonical)

    _update_portrait_registry(sd, char_dir)

    parts = req.char_dir_name.split("_", 1)
    char_idx = int(parts[0]) if parts[0].isdigit() else 0
    char_name = parts[1] if len(parts) > 1 else req.char_dir_name
    try:
        from dramachain_agent.web.task_runner import invalidate_downstream_for_character
        invalidate_downstream_for_character(sd, char_name, char_idx)
    except Exception:
        pass

    history["applied_versions"]["portrait_group"] = req.version
    _save_char_edit_history(char_dir, history)

    append_task_log(tid, f"[自由编辑] 角色 {req.char_dir_name} 恢复到 v{req.version}")
    return {"ok": True, "message": f"角色 {req.char_dir_name} 已恢复到 v{req.version}"}


# ──────────────────────────────────────────────────────────────────────────────
# 多宫格合成图（composite-grid / refimg2v）相关端点
# ──────────────────────────────────────────────────────────────────────────────

from pydantic import BaseModel, Field as _PField


class InternalCutsUpdateRequest(BaseModel):
    internal_cuts: list = _PField(
        description="InternalCut 列表（dict 形式）；空列表或 None 表示退出宫格模式"
    )
    regenerate: bool = _PField(
        default=False,
        description="是否立即触发宫格合成图重新生成（异步），仅在 internal_cuts 非空时有效",
    )


class KeyElementIdsUpdateRequest(BaseModel):
    key_element_ids: List[str] = _PField(
        default_factory=list,
        description=(
            "shot 引用的 element_id 列表。grid2v / keyframe2v 路线最多 1 个 scene_id；"
            "multiref 路线可多个；空列表表示该 shot 无场景锚定。"
        ),
    )


@router.get("/api/tasks/{tid}/subtasks/{sname}/shots/{shot_idx}/composite-grid")
async def api_get_composite_grid(tid: str, sname: str, shot_idx: int):
    """读取 shot 的 internal_cuts 与已生成的合成图元数据。"""
    sd = get_subtask_working_dir(tid, sname)
    shot_dir = os.path.join(sd, "shots", str(shot_idx))
    if not os.path.isdir(shot_dir):
        raise HTTPException(404, f"Shot {shot_idx} 不存在")
    sd_json = os.path.join(shot_dir, "shot_description.json")
    raw = read_json(sd_json) or {}
    composite_path = os.path.join(shot_dir, "composite_grid.png")
    panels_dir = os.path.join(shot_dir, "grid_panels")
    panels = []
    if os.path.isdir(panels_dir):
        try:
            panels = sorted(
                (
                    os.path.relpath(os.path.join(panels_dir, p), sd)
                    for p in os.listdir(panels_dir)
                    if p.startswith("panel_") and p.endswith((".png", ".jpg", ".webp"))
                ),
                key=lambda fn: int(os.path.splitext(os.path.basename(fn))[0].split("_")[-1] or 0),
            )
        except Exception:
            panels = []
    return {
        "shot_idx": shot_idx,
        "internal_cuts": raw.get("internal_cuts") or [],
        "composite_grid_config": raw.get("composite_grid_config"),
        "composite_grid_path": (
            os.path.relpath(composite_path, sd)
            if os.path.exists(composite_path) else None
        ),
        "grid_panels": panels,
    }


@router.put("/api/tasks/{tid}/subtasks/{sname}/shots/{shot_idx}/internal-cuts")
async def api_update_internal_cuts(
    tid: str, sname: str, shot_idx: int, req: InternalCutsUpdateRequest,
):
    """设置/更新/清除 shot 的 internal_cuts。

    提交空列表会清除该字段，shot 回退到标准 ff2v/flf2v 流程。
    可选 regenerate=true 触发合成图异步重生成。
    """
    sd = get_subtask_working_dir(tid, sname)
    shot_dir = os.path.join(sd, "shots", str(shot_idx))
    if not os.path.isdir(shot_dir):
        raise HTTPException(404, f"Shot {shot_idx} 不存在")
    sd_json = os.path.join(shot_dir, "shot_description.json")
    raw = read_json(sd_json) or {}

    # 验证 cuts 结构
    cuts = req.internal_cuts or []
    if cuts:
        try:
            from dramachain_agent.interfaces.internal_cut import InternalCut
            validated = [InternalCut.model_validate(c) for c in cuts]
            cuts = [c.model_dump() for c in validated]
        except Exception as e:
            raise HTTPException(400, f"internal_cuts 格式不合法: {e}")
        if len(cuts) < 2:
            raise HTTPException(
                400,
                f"宫格模式至少需要 2 个 internal_cuts，当前 {len(cuts)} 个；"
                f"如需关闭宫格模式请提交空列表 []",
            )

    raw["internal_cuts"] = cuts if cuts else None
    if not cuts:
        raw["composite_grid_config"] = None
    write_json(sd_json, raw)
    append_task_log(
        tid, f"[multi-grid] Shot {shot_idx} internal_cuts 更新（{len(cuts)} cuts）"
    )

    # 触发合成图重生成（仅在新模式下）
    if cuts and req.regenerate:
        regen_key = f"{tid}__{sname}__composite_grid__shot{shot_idx}"
        with _active_regens_lock:
            if regen_key in _active_regens:
                return {
                    "ok": True, "internal_cuts_count": len(cuts),
                    "regenerate": "queued (already running)",
                }
            _active_regens[regen_key] = {
                "type": "composite_grid", "shot_idx": shot_idx,
                "label": f"Shot {shot_idx} 宫格合成图生成中",
            }
        asyncio.create_task(
            _bg_composite_grid_regen(tid=tid, sname=sname, shot_idx=shot_idx, regen_key=regen_key)
        )
        return {"ok": True, "internal_cuts_count": len(cuts), "regenerate": "started"}

    return {"ok": True, "internal_cuts_count": len(cuts)}


@router.put("/api/tasks/{tid}/subtasks/{sname}/shots/{shot_idx}/key-element-ids")
async def api_update_key_element_ids(
    tid: str, sname: str, shot_idx: int, req: KeyElementIdsUpdateRequest,
):
    """设置/更新 shot 的 key_element_ids（场景 / 道具锚定）。

    - **grid2v / keyframe2v 路线**：最多 1 个 scene_id；超出会拒绝。
    - **multiref 路线**：可多个；按 scene-first / prop-second 顺序。
    - 入参 element_id 必须存在于 ``key_elements_registry.json``。
    - 不会自动重生成关键帧；用户在前端再点 "↻ 重生分镜帧" 触发。
    """
    sd = get_subtask_working_dir(tid, sname)
    shot_dir = os.path.join(sd, "shots", str(shot_idx))
    if not os.path.isdir(shot_dir):
        raise HTTPException(404, f"Shot {shot_idx} 不存在")
    sd_json = os.path.join(shot_dir, "shot_description.json")
    raw = read_json(sd_json) or {}

    new_ids = list(req.key_element_ids or [])
    if any(not isinstance(x, str) or not x for x in new_ids):
        raise HTTPException(400, "key_element_ids 必须是非空 str 列表")

    # 模式判定：grid 路线（含 keyframe2v）以 internal_cuts 非空 + 非 multiref 为标志。
    # multiref 路线由 video_candidates/index.json 的 multiref 字段标志（与 edit-video 一致）。
    vc_index_path = os.path.join(shot_dir, "video_candidates", "index.json")
    vc_index = read_json(vc_index_path) if os.path.isfile(vc_index_path) else {}
    is_multiref_shot = bool(vc_index and vc_index.get("multiref"))
    is_grid_shot = (not is_multiref_shot) and bool(raw.get("internal_cuts"))

    if is_grid_shot and len(new_ids) > 1:
        raise HTTPException(
            400,
            f"grid2v / keyframe2v 路线每 shot 最多 1 个 scene_id，当前提交 {len(new_ids)} 个",
        )

    # 白名单校验：所有 id 必须在 registry 内
    if new_ids:
        registry_path = os.path.join(sd, "key_elements_registry.json")
        if not os.path.isfile(registry_path):
            raise HTTPException(
                400, "尚未生成 key_elements_registry.json，无法分配 element_id"
            )
        registry = read_json(registry_path) or []
        valid_ids: set = {
            e.get("element_id") for e in registry
            if isinstance(e, dict) and e.get("element_id")
        }
        # grid 路线再加一层 scene-only 校验
        if is_grid_shot:
            valid_ids = {
                e.get("element_id") for e in registry
                if isinstance(e, dict) and e.get("type") == "scene" and e.get("element_id")
            }
        bad = [i for i in new_ids if i not in valid_ids]
        if bad:
            raise HTTPException(
                400,
                f"以下 element_id 不在 registry{'（仅 scene）' if is_grid_shot else ''}内: {bad}",
            )

    raw["key_element_ids"] = new_ids
    write_json(sd_json, raw)
    append_task_log(
        tid, f"[scene] Shot {shot_idx} key_element_ids 更新: {new_ids}"
    )
    return {"ok": True, "key_element_ids": new_ids}


async def _bg_composite_grid_regen(*, tid: str, sname: str, shot_idx: int, regen_key: str):
    """后台任务：调用 pipeline 的 generate_composite_grid_for_shot 重新生成合成图。"""
    try:
        sd = get_subtask_working_dir(tid, sname)
        # 读取 shot_description / characters / portraits 注册表
        shot_json = os.path.join(sd, "shots", str(shot_idx), "shot_description.json")
        portraits_path = os.path.join(sd, "character_portraits_registry.json")
        chars_path = os.path.join(sd, "characters.json")
        from dramachain_agent.interfaces import ShotDescription, CharacterInScene  # type: ignore

        sd_raw = read_json(shot_json) or {}
        characters_raw = read_json(chars_path) or []
        portraits_registry = read_json(portraits_path) or {}

        characters = [
            CharacterInScene.model_validate(c) for c in (characters_raw or [])
        ]
        shot_description = ShotDescription.model_validate(sd_raw)

        # 构建 pipeline 实例（init_from_config 读 .temp_config.yaml；style 从
        # style.txt 注入，否则合成图 prompt 的 Global style 会丢失）
        from dramachain_agent.pipelines.script2video_pipeline import Script2VideoPipeline
        cfg_path = os.path.join(sd, ".temp_config.yaml")
        pipeline = Script2VideoPipeline.init_from_config(config_path=cfg_path)
        _style_path = os.path.join(sd, "style.txt")
        if os.path.isfile(_style_path):
            try:
                with open(_style_path, "r", encoding="utf-8") as _sf:
                    pipeline._style = _sf.read().strip()
            except Exception:
                pass
        pipeline.frame_events.setdefault(shot_idx, {})
        pipeline.frame_events[shot_idx]["first_frame"] = asyncio.Event()

        # 删除旧产物
        for stale in ("composite_grid.png", "first_frame.png"):
            p = os.path.join(sd, "shots", str(shot_idx), stale)
            if os.path.exists(p):
                try:
                    os.remove(p)
                except Exception:
                    pass
        panels_dir = os.path.join(sd, "shots", str(shot_idx), "grid_panels")
        if os.path.isdir(panels_dir):
            try:
                shutil.rmtree(panels_dir)
            except Exception:
                pass

        await pipeline.generate_composite_grid_for_shot(
            shot_description=shot_description,
            characters=characters,
            character_portraits_registry=portraits_registry,
        )
        append_task_log(tid, f"[multi-grid] Shot {shot_idx} 合成图重生成完成")
    except Exception as e:
        _logger.exception("composite_grid regen failed")
        append_task_log(
            tid, f"[multi-grid] Shot {shot_idx} 合成图重生成失败: {type(e).__name__}: {e}"
        )
    finally:
        with _active_regens_lock:
            _active_regens.pop(regen_key, None)


# ──────────────────────────────────────────────────────────────────────────────
# 宫格合成图 / 关键帧「自定义 prompt 编辑重生成」（对齐 ff/lf2v 自由编辑）
# ──────────────────────────────────────────────────────────────────────────────

def _subtask_multi_panel_strategy(sd: str) -> str | None:
    """读取子任务 .temp_config.yaml 的 composite_grid.strategy（enabled 时）。

    用于路线判定的兜底：keyframe2v 失败 shot 的 grid_config 尚未落盘（需全部
    panel 成功才写），此时仅凭 shot_description 无法区分 grid2v / keyframe2v，
    必须回退到任务级策略。
    """
    try:
        import yaml
        with open(os.path.join(sd, ".temp_config.yaml"), "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        cg = cfg.get("composite_grid") or {}
        if cg.get("enabled"):
            return cg.get("strategy")
    except Exception:
        pass
    return None


def _detect_grid_route(shot_dir: str, sd: str | None = None) -> str:
    """判断该 shot 属于哪条宫格路线：'grid2v' | 'keyframe2v' | ''（非宫格）。

    优先看 shot 的 grid_config._strategy（成功生成后落盘）；失败 shot 无 grid_config
    时回退到任务级 composite_grid.strategy（.temp_config.yaml）。
    """
    sd_raw = read_json(os.path.join(shot_dir, "shot_description.json")) or {}
    cuts = sd_raw.get("internal_cuts") or []
    if not (isinstance(cuts, list) and len(cuts) >= 2):
        return ""
    gc = sd_raw.get("grid_config") or {}
    if isinstance(gc, dict) and gc.get("_strategy") == "keyframe2v":
        return "keyframe2v"
    # 兜底：任务级策略（失败 shot 尚未写 grid_config）
    if sd is None:
        sd = os.path.dirname(os.path.dirname(os.path.abspath(shot_dir)))
    if _subtask_multi_panel_strategy(sd) == "keyframe2v":
        return "keyframe2v"
    return "grid2v"


# ── grid2v：编辑最终合成图 prompt 并重生成 ──────────────────────

@router.post("/api/tasks/{tid}/subtasks/{sname}/shots/{shot_idx}/edit-composite-grid")
async def api_edit_composite_grid(tid: str, sname: str, shot_idx: int, req: CompositeGridEditRequest):
    sd = get_subtask_working_dir(tid, sname)
    shot_dir = os.path.join(sd, "shots", str(shot_idx))
    if not os.path.isdir(shot_dir):
        raise HTTPException(404, f"Shot {shot_idx} 不存在")

    route = _detect_grid_route(shot_dir, sd)
    if route == "keyframe2v":
        raise HTTPException(
            400, f"Shot {shot_idx} 为 keyframe2v（N 张独立关键帧），请用 edit-panel-frame 逐 panel 编辑"
        )
    if route != "grid2v":
        raise HTTPException(400, f"Shot {shot_idx} 非 grid2v 宫格合成图 shot（无 ≥2 个 internal_cuts）")

    regen_key = f"{tid}__{sname}__edit_composite_grid__shot{shot_idx}"
    with _active_regens_lock:
        if regen_key in _active_regens:
            raise HTTPException(409, f"Shot {shot_idx} 合成图正在生成中，请稍候")
        _active_regens[regen_key] = {
            "type": "edit_composite_grid", "shot_idx": shot_idx,
            "label": f"Shot {shot_idx} 合成图自由编辑生成中",
        }

    try:
        config = load_subtask_config(sd)
        history = _load_edit_history(shot_dir)
        _ensure_original_snapshot(shot_dir, "composite_grid", history, sd)
        version = _next_version(history, "composite_grid")

        cg_prompt = read_json(os.path.join(shot_dir, "composite_grid_prompt.json")) or {}
        ref_paths = [
            resolve_ref_image_path(p)
            for p in (cg_prompt.get("reference_image_paths") or [])
            if isinstance(p, str)
        ]

        entry = {
            "version": version,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "edit_target": "composite_grid",
            "type": "prompt_edit",
            "status": "generating",
            "text_prompt": req.text_prompt,
            "reference_images": [[rp, ""] for rp in ref_paths],
            "result_paths": [],
            "applied_result": "",
            "edit_note": req.edit_note,
        }
        history["entries"].append(entry)
        history["applied_versions"]["composite_grid"] = version
        _save_edit_history(shot_dir, history)
    except Exception:
        with _active_regens_lock:
            _active_regens.pop(regen_key, None)
        raise

    append_task_log(tid, f"[自由编辑] Shot {shot_idx} 合成图开始生成 (v{version}, count={req.count})")

    asyncio.create_task(_bg_composite_grid_edit(
        tid=tid, sname=sname, shot_idx=shot_idx,
        text_prompt=req.text_prompt, reference_image_paths=ref_paths,
        count=req.count, version=version, config=config,
        sd=sd, shot_dir=shot_dir, regen_key=regen_key,
    ))

    return {
        "ok": True, "version": version, "status": "generating",
        "message": f"Shot {shot_idx} 合成图编辑已提交，生成中… (v{version})",
    }


async def _bg_composite_grid_edit(*, tid, sname, shot_idx, text_prompt,
                                  reference_image_paths, count, version, config,
                                  sd, shot_dir, regen_key):
    try:
        from ..regen_helpers import generate_composite_frame_with_custom_prompt

        generated, err = await asyncio.to_thread(
            generate_composite_frame_with_custom_prompt,
            working_dir=sd, shot_idx=shot_idx, text_prompt=text_prompt,
            reference_image_paths=reference_image_paths, count=count,
            version=version, config=config,
        )

        history = _load_edit_history(shot_dir)
        target_entry = _find_entry(history, version, "composite_grid")
        if not target_entry:
            target_entry = {
                "version": version,
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "edit_target": "composite_grid", "type": "prompt_edit",
                "text_prompt": text_prompt,
                "reference_images": [[rp, ""] for rp in reference_image_paths],
                "result_paths": [], "applied_result": "", "edit_note": "",
            }
            history["entries"].append(target_entry)

        if not generated:
            target_entry["status"] = "failed"
            target_entry["error"] = str(err or "生成结果为空")
            _save_edit_history(shot_dir, history)
            append_task_log(tid, f"[自由编辑] Shot {shot_idx} 合成图 v{version} 失败: {err or '生成结果为空'}")
            return

        result_paths = [rel(p) for p in generated]
        target_entry.pop("status", None)
        target_entry["result_paths"] = result_paths
        target_entry["applied_result"] = result_paths[0]
        if err:
            target_entry["edit_note"] = (target_entry.get("edit_note") or "") + f" (partial: {err})"

        cur_applied = history["applied_versions"].get("composite_grid")
        user_restored_other = (
            cur_applied is not None and cur_applied != version
            and any(
                e.get("version") == cur_applied
                and e.get("edit_target") == "composite_grid"
                and e.get("result_paths") and not e.get("status")
                for e in history["entries"]
            )
        )
        if not user_restored_other:
            _apply_composite_grid_candidate(sd, shot_dir, shot_idx, generated[0])
            history["applied_versions"]["composite_grid"] = version
        _save_edit_history(shot_dir, history)
        append_task_log(tid, f"[自由编辑] Shot {shot_idx} 合成图 v{version} 完成 ({len(generated)} 个候选)")

    except Exception as exc:
        try:
            history = _load_edit_history(shot_dir)
            target_entry = _find_entry(history, version, "composite_grid")
            if target_entry:
                target_entry["status"] = "failed"
                target_entry["error"] = str(exc)
            _save_edit_history(shot_dir, history)
        except Exception:
            pass
        append_task_log(tid, f"[自由编辑] Shot {shot_idx} 合成图 v{version} 异常: {exc}")
    finally:
        with _active_regens_lock:
            _active_regens.pop(regen_key, None)


# ── keyframe2v：逐 panel 编辑 prompt 并重生成单张关键帧 ──────────

@router.post("/api/tasks/{tid}/subtasks/{sname}/shots/{shot_idx}/edit-panel-frame")
async def api_edit_panel_frame(tid: str, sname: str, shot_idx: int, req: PanelFrameEditRequest):
    sd = get_subtask_working_dir(tid, sname)
    shot_dir = os.path.join(sd, "shots", str(shot_idx))
    if not os.path.isdir(shot_dir):
        raise HTTPException(404, f"Shot {shot_idx} 不存在")

    route = _detect_grid_route(shot_dir, sd)
    if route != "keyframe2v":
        raise HTTPException(
            400,
            f"Shot {shot_idx} 非 keyframe2v；grid2v 请用 edit-composite-grid 编辑整张合成图",
        )

    panel_idx = req.panel_idx
    edit_target = f"panel_{panel_idx}"
    regen_key = f"{tid}__{sname}__edit_panel__shot{shot_idx}__p{panel_idx}"
    with _active_regens_lock:
        if regen_key in _active_regens:
            raise HTTPException(409, f"Shot {shot_idx} panel {panel_idx} 正在生成中，请稍候")
        _active_regens[regen_key] = {
            "type": "edit_panel_frame", "shot_idx": shot_idx, "panel_idx": panel_idx,
            "label": f"Shot {shot_idx} 关键帧 #{panel_idx} 自由编辑生成中",
        }

    try:
        config = load_subtask_config(sd)
        history = _load_edit_history(shot_dir)
        _ensure_original_snapshot(shot_dir, edit_target, history, sd)
        version = _next_version(history, edit_target)

        pp = read_json(
            os.path.join(shot_dir, "grid_panels", f"panel_{panel_idx}_prompt.json")
        ) or {}
        ref_paths = [
            resolve_ref_image_path(p)
            for p in (pp.get("reference_image_paths") or [])
            if isinstance(p, str)
        ]
        # 兜底：历史/失败 shot 无 panel prompt json 时，按 keyframe2v 逻辑重建参考图
        # （场景 + 角色肖像），使失败态重生成也能拿到正确参考集合。
        if not ref_paths:
            try:
                from .artifacts import _reconstruct_panel_prompts
                _sd_raw = read_json(os.path.join(shot_dir, "shot_description.json")) or {}
                _rc = _reconstruct_panel_prompts(sd, shot_dir, _sd_raw, force_keyframe2v=True)
                for _e in _rc:
                    if _e.get("cut_idx") == panel_idx:
                        ref_paths = [p for p in (_e.get("reference_images") or []) if isinstance(p, str)]
                        break
            except Exception as _re:
                _logger.debug("panel %s 参考图重建失败: %s", panel_idx, _re)

        entry = {
            "version": version,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "edit_target": edit_target,
            "type": "prompt_edit",
            "status": "generating",
            "text_prompt": req.text_prompt,
            "reference_images": [[rp, ""] for rp in ref_paths],
            "result_paths": [],
            "applied_result": "",
            "edit_note": req.edit_note,
        }
        history["entries"].append(entry)
        history["applied_versions"][edit_target] = version
        _save_edit_history(shot_dir, history)
    except Exception:
        with _active_regens_lock:
            _active_regens.pop(regen_key, None)
        raise

    append_task_log(tid, f"[自由编辑] Shot {shot_idx} 关键帧 #{panel_idx} 开始生成 (v{version}, count={req.count})")

    asyncio.create_task(_bg_panel_frame_edit(
        tid=tid, sname=sname, shot_idx=shot_idx, panel_idx=panel_idx,
        text_prompt=req.text_prompt, reference_image_paths=ref_paths,
        count=req.count, version=version, config=config,
        sd=sd, shot_dir=shot_dir, regen_key=regen_key, edit_target=edit_target,
    ))

    return {
        "ok": True, "version": version, "status": "generating",
        "message": f"Shot {shot_idx} 关键帧 #{panel_idx} 编辑已提交，生成中… (v{version})",
    }


async def _bg_panel_frame_edit(*, tid, sname, shot_idx, panel_idx, text_prompt,
                               reference_image_paths, count, version, config,
                               sd, shot_dir, regen_key, edit_target):
    try:
        from ..regen_helpers import generate_panel_frame_with_custom_prompt

        generated, err = await asyncio.to_thread(
            generate_panel_frame_with_custom_prompt,
            working_dir=sd, shot_idx=shot_idx, panel_idx=panel_idx,
            text_prompt=text_prompt, reference_image_paths=reference_image_paths,
            count=count, version=version, config=config,
        )

        history = _load_edit_history(shot_dir)
        target_entry = _find_entry(history, version, edit_target)
        if not target_entry:
            target_entry = {
                "version": version,
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "edit_target": edit_target, "type": "prompt_edit",
                "text_prompt": text_prompt,
                "reference_images": [[rp, ""] for rp in reference_image_paths],
                "result_paths": [], "applied_result": "", "edit_note": "",
            }
            history["entries"].append(target_entry)

        if not generated:
            target_entry["status"] = "failed"
            target_entry["error"] = str(err or "生成结果为空")
            _save_edit_history(shot_dir, history)
            append_task_log(tid, f"[自由编辑] Shot {shot_idx} 关键帧 #{panel_idx} v{version} 失败: {err or '生成结果为空'}")
            return

        result_paths = [rel(p) for p in generated]
        target_entry.pop("status", None)
        target_entry["result_paths"] = result_paths
        target_entry["applied_result"] = result_paths[0]
        if err:
            target_entry["edit_note"] = (target_entry.get("edit_note") or "") + f" (partial: {err})"

        cur_applied = history["applied_versions"].get(edit_target)
        user_restored_other = (
            cur_applied is not None and cur_applied != version
            and any(
                e.get("version") == cur_applied
                and e.get("edit_target") == edit_target
                and e.get("result_paths") and not e.get("status")
                for e in history["entries"]
            )
        )
        if not user_restored_other:
            _apply_panel_candidate(sd, shot_dir, shot_idx, panel_idx, generated[0], text_prompt)
            history["applied_versions"][edit_target] = version
        _save_edit_history(shot_dir, history)
        append_task_log(tid, f"[自由编辑] Shot {shot_idx} 关键帧 #{panel_idx} v{version} 完成 ({len(generated)} 个候选)")

    except Exception as exc:
        try:
            history = _load_edit_history(shot_dir)
            target_entry = _find_entry(history, version, edit_target)
            if target_entry:
                target_entry["status"] = "failed"
                target_entry["error"] = str(exc)
            _save_edit_history(shot_dir, history)
        except Exception:
            pass
        append_task_log(tid, f"[自由编辑] Shot {shot_idx} 关键帧 #{panel_idx} v{version} 异常: {exc}")
    finally:
        with _active_regens_lock:
            _active_regens.pop(regen_key, None)
