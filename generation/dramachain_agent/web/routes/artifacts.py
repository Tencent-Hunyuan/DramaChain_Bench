"""API routes for artifact browsing and judge results."""

import filecmp
import json
import logging
import os
import re
import shutil
from typing import Any, List

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

_logger = logging.getLogger(__name__)

from ..config import WORK_DIR
from ..helpers import (
    build_multiref_video_prompt_for_display,
    find_selected_candidate,
    get_subtask_working_dir,
    load_meta,
    read_json,
    refresh_status,
    rel,
    resolve_ref_image_path,
)
from dramachain_agent.utils.grid_video_prompt import (
    build_grid_video_prompt_for_display,
    coerce_duration_seconds,
)

router = APIRouter()


def _resolve_frame_selector_output_path(
    sd: str, sdir: str, shot_name: str, frame_type: str
) -> str | None:
    """解析某帧 selector_output.json 的实际路径。

    优先返回 shot 目录下的顶层 ``{frame_type}_selector_output.json``；当它缺失
    时（典型场景：last_frame 分组生成里候选全部失败、还没产生被选中的顶层副本），
    回退到候选目录 ``{frame_type}_candidates/candidate_{i}_selector_output.json``，
    让前端在图片尚未生成时也能展示 prompt 与参考图。

    回退顺序：
      1. 顶层 ``{frame_type}_selector_output.json``
      2. ``frame_selection.json`` 中记录的被选中候选索引
      3. 候选目录中编号最小的 ``candidate_*_selector_output.json``
    """
    top_path = os.path.join(sdir, f"{frame_type}_selector_output.json")
    if os.path.exists(top_path):
        return top_path

    cand_dir = os.path.join(sdir, f"{frame_type}_candidates")
    if not os.path.isdir(cand_dir):
        return None

    def _candidate_path(idx: int) -> str:
        return os.path.join(cand_dir, f"candidate_{idx}_selector_output.json")

    selection_map = read_json(os.path.join(sd, "frame_selection.json")) or {}
    item = selection_map.get(shot_name)
    selected_raw = item.get(frame_type) if isinstance(item, dict) else None
    selected_id = None
    if isinstance(selected_raw, int):
        selected_id = selected_raw
    elif isinstance(selected_raw, str) and selected_raw.isdigit():
        selected_id = int(selected_raw)
    if selected_id is not None:
        p = _candidate_path(selected_id)
        if os.path.exists(p):
            return p

    candidate_ids = sorted(
        int(m.group(1))
        for f in os.listdir(cand_dir)
        if (m := re.fullmatch(r"candidate_(\d+)_selector_output\.json", f))
    )
    for idx in candidate_ids:
        p = _candidate_path(idx)
        if os.path.exists(p):
            return p
    return None


def _reconstruct_composite_grid_prompt(
    sd: str, sdir: str, shot_desc_data: dict
) -> dict | None:
    """实时重建 grid2v 合成图生成 prompt（不写盘）。

    用途：composite_grid.png 已存在但 composite_grid_prompt.json 缺失（prompt
    持久化功能上线之前生成的任务）。从 shot_description.json + style.txt +
    key_elements_registry.json 三处现有数据，按当前 build_composite_prompt 逻辑
    重组一份给前端展示。

    Returns: 与 si["composite_grid_prompt"] 同 schema 的 dict，或 None（失败）。
    """
    try:
        from dramachain_agent.interfaces.internal_cut import InternalCut
        from dramachain_agent.pipelines.composite_grid_generator import (
            CompositeGridGenerator,
            SCENE_ANCHOR_PROMPT_PREFIX,
        )
    except Exception as _e:
        _logger.debug("composite_grid_prompt 重建：import 失败 %s", _e)
        return None
    cuts_raw = shot_desc_data.get("internal_cuts") or []
    if not cuts_raw or len(cuts_raw) < 2:
        return None
    try:
        cuts = [InternalCut.model_validate(c) for c in cuts_raw]
    except Exception:
        return None
    if len(cuts) == 4:
        rows, cols = 2, 2
    elif len(cuts) == 9:
        rows, cols = 3, 3
    else:
        return None  # 路线 A 必须是 4 或 9
    cgcfg = shot_desc_data.get("composite_grid_config") or {}
    cell_aspect = cgcfg.get("cell_aspect_ratio") or "16:9"

    # 读 style.txt
    style_text = ""
    try:
        sp = os.path.join(sd, "style.txt")
        if os.path.isfile(sp):
            with open(sp, "r", encoding="utf-8") as _sf:
                style_text = _sf.read().strip()
    except Exception:
        pass

    # 解析场景图：shot.key_element_ids[0] → registry → image_paths.front
    scene_abs = None
    ids = shot_desc_data.get("key_element_ids") or []
    if ids:
        try:
            registry = read_json(os.path.join(sd, "key_elements_registry.json")) or []
            scene_id = ids[0]
            for el in registry or []:
                if (
                    isinstance(el, dict)
                    and el.get("element_id") == scene_id
                    and el.get("type") == "scene"
                ):
                    front_rel = (el.get("image_paths") or {}).get("front") if isinstance(el.get("image_paths"), dict) else None
                    if not front_rel and isinstance(el.get("image_path"), str):
                        front_rel = el.get("image_path")
                    if front_rel:
                        cand = os.path.join(sd, front_rel)
                        if os.path.exists(cand):
                            scene_abs = cand
                    break
        except Exception:
            pass

    gen = CompositeGridGenerator(image_generator=None)
    try:
        prompt_text = gen.build_composite_prompt(
            cuts=cuts, grid_rows=rows, grid_cols=cols,
            cell_aspect_ratio=cell_aspect, style=style_text,
        )
    except Exception as _e:
        _logger.debug("build_composite_prompt 重建失败: %s", _e)
        return None
    scene_used = bool(scene_abs)
    if scene_used:
        prompt_text = SCENE_ANCHOR_PROMPT_PREFIX.format(
            grid_rows=rows, grid_cols=cols, N=len(cuts)
        ) + prompt_text

    # 重建 reference_image_paths：scene 首位 + 角色 portraits（当前 shot 涉及）
    refs: list[str] = []
    seen: set = set()
    if scene_used:
        refs.append(scene_abs)
        seen.add(os.path.abspath(scene_abs))
    try:
        portraits_reg_path = os.path.join(sd, "character_portraits_registry.json")
        portraits_reg = read_json(portraits_reg_path) if os.path.isfile(portraits_reg_path) else {}
        chars_path = os.path.join(sd, "characters.json")
        chars = read_json(chars_path) if os.path.isfile(chars_path) else []
        ff_idxs = shot_desc_data.get("ff_vis_char_idxs") or []
        for ci in ff_idxs:
            if not isinstance(ci, int) or ci < 0 or ci >= len(chars):
                continue
            cobj = chars[ci]
            cname = cobj.get("identifier_in_scene") if isinstance(cobj, dict) else None
            if not cname:
                continue
            entry = portraits_reg.get(cname) if isinstance(portraits_reg, dict) else None
            if not isinstance(entry, dict):
                continue
            front = entry.get("front") if isinstance(entry, dict) else None
            if isinstance(front, dict):
                front_path = front.get("path") or front.get("image_path")
            elif isinstance(front, str):
                front_path = front
            else:
                front_path = None
            if not front_path:
                continue
            abs_path = front_path if os.path.isabs(front_path) else os.path.join(sd, front_path)
            if not os.path.exists(abs_path):
                continue
            key = os.path.abspath(abs_path)
            if key in seen:
                continue
            seen.add(key)
            refs.append(abs_path)
    except Exception as _e:
        _logger.debug("重建 reference_image_paths 失败: %s", _e)

    return {
        "text_prompt": prompt_text,
        "reference_images": [resolve_ref_image_path(p) for p in refs],
        "scene_anchor_used": scene_used,
        "scene_image_path": resolve_ref_image_path(scene_abs) if scene_abs else None,
        "grid_rows": rows,
        "grid_cols": cols,
        "n_cuts": len(cuts),
        "_reconstructed": True,
    }


def _reconstruct_panel_prompts(
    sd: str, sdir: str, shot_desc_data: dict, force_keyframe2v: bool = False
) -> list[dict]:
    """实时重建 keyframe2v 各 panel 的生成 prompt（不写盘）。

    ``force_keyframe2v=True``（调用方已确认该 shot 是 keyframe2v，如任务级
    multi_panel_strategy）：即使 panel 尚未生成（帧生成失败 / 历史任务无 prompt
    json）也重建，供前端「编辑并重生成」入口在失败态复用（生图基底 = 各 cut 的
    visual_desc + 场景/角色参考图）。
    """
    panels_dir = os.path.join(sdir, "grid_panels")
    _has_dir = os.path.isdir(panels_dir)
    if not _has_dir and not force_keyframe2v:
        return []
    # 仅当该 shot 是 keyframe2v 路径时重建：
    #   - 调用方 force_keyframe2v（任务级 strategy 已确认），或
    #   - shot_description.grid_config._strategy == "keyframe2v"，或
    #   - panel_*.png 存在但 composite_grid.png 不存在（防御性 — 早期 keyframe2v
    #     任务可能没写 grid_config 字段；grid2v 切片必有 composite_grid.png）。
    gc = shot_desc_data.get("grid_config") or {}
    is_keyframe2v_strategy = gc.get("_strategy") == "keyframe2v"
    has_composite = os.path.isfile(os.path.join(sdir, "composite_grid.png"))
    has_panels = _has_dir and any(
        fn.startswith("panel_") and fn.endswith(".png")
        for fn in os.listdir(panels_dir)
    )
    if not (force_keyframe2v or is_keyframe2v_strategy or (has_panels and not has_composite)):
        return []
    cuts = shot_desc_data.get("internal_cuts") or []
    if not cuts:
        return []

    style_text = ""
    try:
        sp = os.path.join(sd, "style.txt")
        if os.path.isfile(sp):
            with open(sp, "r", encoding="utf-8") as _sf:
                style_text = _sf.read().strip()
    except Exception:
        pass

    # 解析场景图（与 _reconstruct_composite_grid_prompt 相同逻辑）
    scene_abs = None
    ids = shot_desc_data.get("key_element_ids") or []
    if ids:
        try:
            registry = read_json(os.path.join(sd, "key_elements_registry.json")) or []
            scene_id = ids[0]
            for el in registry or []:
                if (
                    isinstance(el, dict)
                    and el.get("element_id") == scene_id
                    and el.get("type") == "scene"
                ):
                    front_rel = (el.get("image_paths") or {}).get("front") if isinstance(el.get("image_paths"), dict) else None
                    if not front_rel and isinstance(el.get("image_path"), str):
                        front_rel = el.get("image_path")
                    if front_rel:
                        cand = os.path.join(sd, front_rel)
                        if os.path.exists(cand):
                            scene_abs = cand
                    break
        except Exception:
            pass

    # 角色 portraits 参考集合（按 ff_vis_char_idxs 解析，与 pipeline 一致）
    char_refs: list[str] = []
    try:
        portraits_reg_path = os.path.join(sd, "character_portraits_registry.json")
        portraits_reg = read_json(portraits_reg_path) if os.path.isfile(portraits_reg_path) else {}
        chars_path = os.path.join(sd, "characters.json")
        chars = read_json(chars_path) if os.path.isfile(chars_path) else []
        ff_idxs = shot_desc_data.get("ff_vis_char_idxs") or []
        for ci in ff_idxs:
            if not isinstance(ci, int) or ci < 0 or ci >= len(chars):
                continue
            cobj = chars[ci]
            cname = cobj.get("identifier_in_scene") if isinstance(cobj, dict) else None
            if not cname:
                continue
            entry = portraits_reg.get(cname) if isinstance(portraits_reg, dict) else None
            if not isinstance(entry, dict):
                continue
            front = entry.get("front")
            if isinstance(front, dict):
                front_path = front.get("path") or front.get("image_path")
            elif isinstance(front, str):
                front_path = front
            else:
                front_path = None
            if not front_path:
                continue
            abs_path = front_path if os.path.isabs(front_path) else os.path.join(sd, front_path)
            if os.path.exists(abs_path):
                char_refs.append(abs_path)
    except Exception:
        pass

    out: list[dict] = []
    scene_used = bool(scene_abs)
    for c in cuts:
        if not isinstance(c, dict):
            continue
        cut_idx = c.get("cut_idx")
        panel_png = os.path.join(panels_dir, f"panel_{cut_idx}.png")
        if not force_keyframe2v and not os.path.exists(panel_png):
            continue  # 非 force 模式仅对已生成的 panel 重建
        visual = (c.get("visual_desc") or "").strip()
        prompt_parts: list[str] = []
        if scene_used:
            prompt_parts.append(
                "Image1 is the scene where the story happens. "
                "The other images are used for character reference. "
                "Keep the style of the generated image consistent with the character and scene image. "
                "Strictly prohibit any form of text overlays, including speech bubbles, "
                "dialogue boxes, subtitles, and timestamps within the frame. "
                "The character must remain identical to the reference (matches reference 100%). "
                "Maintain the same location, lighting mood, and visual aesthetic as the scene."
            )
        prompt_parts.append(visual)
        if style_text:
            prompt_parts.append(f"视觉风格：{style_text}")
        prompt_text = "\n".join(prompt_parts)

        ref_paths: list[str] = []
        seen: set = set()
        if scene_used:
            ref_paths.append(scene_abs)
            seen.add(os.path.abspath(scene_abs))
        for cp in char_refs:
            k = os.path.abspath(cp)
            if k in seen:
                continue
            seen.add(k)
            ref_paths.append(cp)

        out.append({
            "cut_idx": cut_idx,
            "text_prompt": prompt_text,
            "reference_images": [resolve_ref_image_path(p) for p in ref_paths],
            "scene_anchor_used": scene_used,
            "scene_image_path": resolve_ref_image_path(scene_abs) if scene_abs else None,
            "_reconstructed": True,
        })
    return out


def _find_selected_edit_candidate(canonical_path: str, rel_paths: list[str]) -> int | None:
    """Compare the canonical file against edit-history candidate paths
    and return the matching index, or None."""
    if not os.path.isfile(canonical_path):
        return None
    canonical_size = os.path.getsize(canonical_path)
    for idx, rp in enumerate(rel_paths):
        if not rp:
            continue
        abs_p = os.path.join(WORK_DIR, rp) if not os.path.isabs(rp) else rp
        if not os.path.isfile(abs_p):
            continue
        if os.path.getsize(abs_p) != canonical_size:
            continue
        try:
            if filecmp.cmp(canonical_path, abs_p, shallow=False):
                return idx
        except Exception as _e:
            _logger.debug("artifact read error: %s", _e)
    return None


@router.get("/api/tasks/{tid}/subtasks/{sname}/judge-results")
async def api_get_judge_results(tid: str, sname: str):
    """查询 AutoJudger 评分结果"""
    sd = get_subtask_working_dir(tid, sname)
    results: dict = {"portraits": {}, "frames": {}, "videos": {}, "adaptive_log": None}

    portraits_dir = os.path.join(sd, "character_portraits")
    if os.path.isdir(portraits_dir):
        for char_dir_name in sorted(os.listdir(portraits_dir)):
            char_path = os.path.join(portraits_dir, char_dir_name)
            if not os.path.isdir(char_path):
                continue
            char_results = {}
            for view in ("front", "side", "back"):
                jr_path = os.path.join(char_path, f"{view}_judge_result.json")
                if os.path.isfile(jr_path):
                    try:
                        with open(jr_path, "r", encoding="utf-8") as f:
                            char_results[view] = json.load(f)
                    except Exception as _e:
                        _logger.debug("artifact read error: %s", _e)
            if char_results:
                results["portraits"][char_dir_name] = char_results

    shots_dir = os.path.join(sd, "shots")
    if os.path.isdir(shots_dir):
        for shot_name in sorted(os.listdir(shots_dir)):
            shot_path = os.path.join(shots_dir, shot_name)
            if not os.path.isdir(shot_path):
                continue
            pair_jr_path = os.path.join(shot_path, "frame_pair_judge_result.json")
            if os.path.isfile(pair_jr_path):
                try:
                    with open(pair_jr_path, "r", encoding="utf-8") as f:
                        results["frames"][f"{shot_name}_frame_pair"] = json.load(f)
                except Exception as _e:
                    _logger.debug("artifact read error: %s", _e)
            else:
                for frame_type in ("first_frame", "last_frame"):
                    jr_path = os.path.join(shot_path, f"{frame_type}_judge_result.json")
                    if os.path.isfile(jr_path):
                        try:
                            with open(jr_path, "r", encoding="utf-8") as f:
                                results["frames"][f"{shot_name}_{frame_type}"] = json.load(f)
                        except Exception as _e:
                            _logger.debug("artifact read error: %s", _e)
            video_jr = os.path.join(shot_path, "video_judge_result.json")
            if os.path.isfile(video_jr):
                try:
                    with open(video_jr, "r", encoding="utf-8") as f:
                        results["videos"][shot_name] = json.load(f)
                except Exception as _e:
                    _logger.debug("artifact read error: %s", _e)

    adaptive_log_path = os.path.join(sd, "adaptive_iteration_log.json")
    if os.path.isfile(adaptive_log_path):
        try:
            with open(adaptive_log_path, "r", encoding="utf-8") as f:
                results["adaptive_log"] = json.load(f)
        except Exception as _e:
            _logger.debug("artifact read error: %s", _e)

    return results


@router.get("/api/tasks/{tid}/subtasks/{sname}/artifacts")
async def api_get_artifacts(tid: str, sname: str):
    meta = refresh_status(load_meta(tid))
    bd = meta.get("batch_dir")
    if not bd:
        raise HTTPException(404, "批量目录未找到")
    sd = os.path.join(bd, sname)
    if not os.path.isdir(sd):
        raise HTTPException(404, f"子任务不存在: {sname}")

    # 读子任务级 force_ff2v_only 开关，决定是否渲染 last_frame Tab
    # （pipeline 已直接屏蔽 last_frame 生成，这里前端展示同步对齐避免空 Tab）
    force_ff2v_only = False
    multiref_enabled = False
    smartref_enabled = False
    composite_grid_enabled = False
    multi_panel_strategy = None
    image_ref_cap = None
    short_drama_mode = False
    tc_path = os.path.join(sd, ".temp_config.yaml")
    if os.path.isfile(tc_path):
        try:
            import yaml as _yaml
            with open(tc_path, "r", encoding="utf-8") as _f:
                _tc = _yaml.safe_load(_f) or {}
            force_ff2v_only = bool(_tc.get("force_ff2v_only", False))
            short_drama_mode = bool(_tc.get("short_drama_mode", False))
            # 图像编辑参考图上限：生成器会预截断到前 N 张。据 class_path 下发给前端。
            _img_cls = str((_tc.get("image_generator") or {}).get("class_path", ""))
            if _img_cls.endswith("ImageGeneratorNanobananaGoogleAPI"):
                image_ref_cap = 3
            elif _img_cls.endswith("ImageGeneratorSeedreamArkAPI"):
                image_ref_cap = 10
            elif _img_cls.endswith("ImageGeneratorOpenAIAPI"):
                image_ref_cap = 16
            _sr = _tc.get("smartref") or {}
            if isinstance(_sr, dict):
                smartref_enabled = bool(_sr.get("enabled"))
            _mr = _tc.get("multiref") or {}
            if isinstance(_mr, dict):
                multiref_enabled = bool(_mr.get("enabled"))
            _cg = _tc.get("composite_grid") or {}
            if isinstance(_cg, dict):
                # composite_grid 默认 enabled=True；只有用户写 enabled=False 才不算开
                composite_grid_enabled = bool(_cg.get("enabled", True))
                multi_panel_strategy = _cg.get("strategy")
            # smartref（multiref 变体）/ multiref 与 composite_grid 互斥：前者优先。
            if smartref_enabled:
                multiref_enabled = False
                composite_grid_enabled = False
            elif multiref_enabled:
                composite_grid_enabled = False
        except Exception:
            pass

    # 短剧批量任务模式：.temp_config.yaml 未显式声明 short_drama_mode 时，按以下顺序兜底：
    #   1) 批次级 config.yaml（subtask 父目录）的 short_drama_mode；
    #   2) 自动识别短剧批次 —— 子任务名 sname 含 'sd_drama'，或批次 config 的
    #      script_ids 以 'sd_drama' 命名（短剧编排产出的脚本统一前缀）。
    # 仅此模式下前端展示「前序对比 ↔ 改写后」的统一 prompt 血缘。
    if not short_drama_mode:
        try:
            if "sd_drama" in str(sname or "").lower():
                short_drama_mode = True
        except Exception:
            pass
    if not short_drama_mode:
        try:
            import yaml as _yaml2
            _batch_cfg_path = os.path.join(os.path.dirname(sd), "config.yaml")
            if os.path.isfile(_batch_cfg_path):
                with open(_batch_cfg_path, "r", encoding="utf-8") as _bf:
                    _batch_cfg = _yaml2.safe_load(_bf) or {}
                if bool(_batch_cfg.get("short_drama_mode", False)):
                    short_drama_mode = True
                else:
                    _sids = _batch_cfg.get("script_ids") or []
                    if isinstance(_sids, list) and any(
                        "sd_drama" in str(_s).lower() for _s in _sids
                    ):
                        short_drama_mode = True
        except Exception:
            pass

    result: dict = {
        "_short_drama_mode": bool(short_drama_mode),
        "_advanced_video_mode": (
            "smartref" if smartref_enabled
            else ("multiref" if multiref_enabled
            else ("grid" if composite_grid_enabled else "standard"))
        ),
        "_multiref_enabled": multiref_enabled,
        "_smartref_enabled": smartref_enabled,
        "_composite_grid_enabled": composite_grid_enabled,
        "_force_ff2v_only": bool(force_ff2v_only),
    }
    if multi_panel_strategy:
        result["_multi_panel_strategy"] = str(multi_panel_strategy)
    if image_ref_cap is not None:
        result["_image_ref_cap"] = int(image_ref_cap)

    # Script text
    sp = os.path.join(sd, "script.txt")
    if os.path.exists(sp):
        with open(sp, "r", encoding="utf-8") as f:
            result["script"] = f.read()

    # Script reference images
    srip = os.path.join(sd, "script_reference_images.json")
    if os.path.exists(srip):
        sri_data = read_json(srip)
        if isinstance(sri_data, list):
            for item in sri_data:
                if not isinstance(item, dict):
                    continue
                if item.get("preview_url"):
                    continue
                lp = item.get("local_path", "")
                if lp:
                    abs_lp = lp if os.path.isabs(lp) else os.path.join(sd, lp)
                    if os.path.exists(abs_lp):
                        item["preview_url"] = rel(abs_lp)
        result["script_reference_images"] = sri_data

    # Characters
    cp = os.path.join(sd, "characters.json")
    if os.path.exists(cp):
        result["characters"] = read_json(cp)

    # Character portraits (with group-based candidates)
    pp = os.path.join(sd, "character_portraits")
    if os.path.isdir(pp):
        portraits = {}
        for cname in sorted(os.listdir(pp)):
            cdir = os.path.join(pp, cname)
            if not os.path.isdir(cdir):
                continue
            imgs = {"_char_dir_name": cname}
            for view in ("front", "side", "back"):
                ip = os.path.join(cdir, f"{view}.png")
                if os.path.exists(ip):
                    imgs[view] = f"{rel(ip)}?_v={int(os.path.getmtime(ip))}"
                cand_dir = os.path.join(cdir, f"{view}_candidates")
                if os.path.isdir(cand_dir):
                    cands = [
                        rel(os.path.join(cand_dir, img))
                        for img in sorted(os.listdir(cand_dir))
                        if img.endswith((".png", ".jpg", ".jpeg"))
                        and img.startswith("candidate_")
                    ]
                    if cands:
                        imgs[f"{view}_candidates"] = cands

            all_ids: dict[int, dict] = {}
            for view in ("front", "side", "back"):
                cand_dir = os.path.join(cdir, f"{view}_candidates")
                if not os.path.isdir(cand_dir):
                    continue
                for f in os.listdir(cand_dir):
                    m = re.match(r"candidate_(\d+)\.(png|jpe?g)$", f, flags=re.IGNORECASE)
                    if m:
                        idx = int(m.group(1))
                        all_ids.setdefault(idx, {})[view] = rel(os.path.join(cand_dir, f))

            groups = []
            for gid in sorted(all_ids.keys()):
                g = all_ids[gid]
                if len(g) == 3:
                    groups.append({"idx": gid, "front": g["front"], "side": g["side"], "back": g["back"]})
            if groups:
                imgs["portrait_groups"] = groups

            sel_path = os.path.join(sd, "character_portrait_selection.json")
            sel_data = read_json(sel_path) or {}
            char_sel = sel_data.get(cname)
            if isinstance(char_sel, dict):
                vals = [char_sel.get(v) for v in ("front", "side", "back")]
                if all(isinstance(v, int) for v in vals) and len(set(vals)) == 1:
                    imgs["group_selected_idx"] = vals[0]

            judge_results = {}
            group_jr_path = os.path.join(cdir, "portrait_group_judge_result.json")
            if os.path.isfile(group_jr_path):
                try:
                    with open(group_jr_path, "r", encoding="utf-8") as jf:
                        judge_results["group"] = json.load(jf)
                except Exception as _e:
                    _logger.debug("artifact read error: %s", _e)
            else:
                for view in ("front", "side", "back"):
                    jr_path = os.path.join(cdir, f"{view}_judge_result.json")
                    if os.path.isfile(jr_path):
                        try:
                            with open(jr_path, "r", encoding="utf-8") as jf:
                                judge_results[view] = json.load(jf)
                        except Exception as _e:
                            _logger.debug("artifact read error: %s", _e)
            if judge_results:
                imgs["judge_results"] = judge_results

            # ── portrait generation prompt ──
            portrait_prompt_path = os.path.join(cdir, "portrait_prompt.json")
            pp_data = None
            if os.path.isfile(portrait_prompt_path):
                pp_data = read_json(portrait_prompt_path)

            if not pp_data and result.get("characters"):
                _char_match = None
                for _ci in result["characters"]:
                    if isinstance(_ci, dict) and cname.endswith(_ci.get("identifier_in_scene", "\x00")):
                        _char_match = _ci
                        break
                if _char_match:
                    _sf = _char_match.get("static_features", "") or ""
                    _id = _char_match.get("identifier_in_scene", "")
                    _sty_path = os.path.join(sd, "style.txt")
                    _sty = ""
                    if os.path.isfile(_sty_path):
                        try:
                            with open(_sty_path, "r", encoding="utf-8") as _sf2:
                                _sty = _sf2.read().strip()
                        except Exception:
                            pass
                    # Reuse the agent's single source of truth for the
                    # front-portrait prompt — guarantees the displayed text
                    # always matches what was (or would be) sent to the image
                    # API, regardless of how the agent shapes "Features:" in
                    # the future.
                    try:
                        from dramachain_agent.agents.character_portraits_generator import (
                            build_front_portrait_prompt,
                        )
                        from dramachain_agent.interfaces import CharacterInScene as _CIS
                        _char_obj = _CIS(
                            idx=int(_char_match.get("idx", 0) or 0),
                            identifier_in_scene=_id,
                            is_visible=bool(_char_match.get("is_visible", True)),
                            static_features=_sf,
                        )
                        _text_prompt = build_front_portrait_prompt(_char_obj, _sty)
                    except Exception as _e:
                        _logger.debug("portrait prompt fallback build failed: %s", _e)
                        # Hard fallback: just echo static_features without any
                        # wrapping — still better than re-introducing the
                        # legacy "(static)/(dynamic)" template that no longer
                        # matches the agent.
                        _text_prompt = (
                            f"Generate a full-body, front-view portrait of character {_id} "
                            "based on the following description, with a pure white background. "
                            "The character should be centered in the image, occupying most of the frame. "
                            "Gazing straight ahead. Standing with arms relaxed at sides. Natural expression.\n"
                            f"Features: {_sf}\nStyle: {_sty}"
                        )
                    pp_data = {
                        "text_prompt": _text_prompt,
                        "reference_image_paths": [],
                    }
                    _sri_path = os.path.join(sd, "script_reference_images.json")
                    if os.path.isfile(_sri_path):
                        _sri = read_json(_sri_path) or []
                        if _sri:
                            from dramachain_agent.utils.image import extract_script_ref_image_indices
                            _idx_list = extract_script_ref_image_indices(_sf + " " + _df)
                            if not _idx_list:
                                _can_path = os.path.join(sd, "script_canonical.txt")
                                if os.path.isfile(_can_path):
                                    try:
                                        _can_text = open(_can_path, "r", encoding="utf-8").read()
                                        for _line in re.split(r'[\n。；;，,]', _can_text):
                                            if _id in _line:
                                                _idx_list.extend(
                                                    int(m) for m in re.findall(r'script_reference_image_(\d+)', _line)
                                                )
                                    except Exception:
                                        pass
                            for _ri in sorted(set(_idx_list)):
                                if 0 <= _ri < len(_sri):
                                    _url = _sri[_ri].get("cos_url") or _sri[_ri].get("local_path", "")
                                    if _url:
                                        pp_data["reference_image_paths"].append(_url)

            if isinstance(pp_data, dict):
                ref_paths = pp_data.get("reference_image_paths") or []
                converted_refs = []
                # Support pre-converted format: reference_images: [[path, label], ...]
                # (written by portrait_regenerator for inherited portraits)
                pre_converted = pp_data.get("reference_images") or []
                if pre_converted and isinstance(pre_converted, list) and isinstance(pre_converted[0], list):
                    for pair in pre_converted:
                        if isinstance(pair, list) and len(pair) >= 2:
                            rp = pair[0]
                            label = pair[1] or "reference_image"
                            if isinstance(rp, str):
                                if rp.startswith("http"):
                                    converted_refs.append([rp, label])
                                else:
                                    converted_refs.append([resolve_ref_image_path(rp), label])
                else:
                    for rp_item in ref_paths:
                        if isinstance(rp_item, str):
                            if rp_item.startswith("http"):
                                converted_refs.append([rp_item, "script_reference_image"])
                            else:
                                converted_refs.append([resolve_ref_image_path(rp_item), "reference_image"])
                imgs["portrait_prompt"] = {
                    "text_prompt": pp_data.get("text_prompt", ""),
                    "reference_images": converted_refs,
                }

            # ── per-view 生图 prompt（front / side / back）──────────────────
            # 与场景/关键元素的多视图 prompt 展示对齐：
            #   - front：复用上面已构建的 portrait_prompt（含脚本参考图）。
            #   - side / back：agent 的静态模板（仅替换 identifier，参考图 =
            #     该角色的 front.png）。从 agent 模块导入模板，保持「实际下发
            #     prompt」的单一来源，避免在此重复实现造成漂移。
            try:
                from dramachain_agent.agents.character_portraits_generator import (
                    prompt_template_side as _PT_SIDE,
                    prompt_template_back as _PT_BACK,
                )
                _ident = None
                for _ci in (result.get("characters") or []):
                    if isinstance(_ci, dict) and cname.endswith(_ci.get("identifier_in_scene", "\x00")):
                        _ident = _ci.get("identifier_in_scene")
                        break
                if not _ident:
                    _ident = cname.split("_", 1)[-1] if "_" in cname else cname
                _front_url = imgs.get("front")
                _front_ref = [[_front_url, "front portrait"]] if _front_url else []
                _view_prompts = {}
                if isinstance(imgs.get("portrait_prompt"), dict):
                    _view_prompts["front"] = imgs["portrait_prompt"]
                _view_prompts["side"] = {
                    "text_prompt": _PT_SIDE.format(identifier=_ident).strip(),
                    "reference_images": _front_ref,
                }
                _view_prompts["back"] = {
                    "text_prompt": _PT_BACK.format(identifier=_ident).strip(),
                    "reference_images": _front_ref,
                }
                imgs["portrait_view_prompts"] = _view_prompts
            except Exception as _e:
                _logger.debug("portrait view prompts build failed: %s", _e)

            # ── character portrait edit history ──
            char_eh_path = os.path.join(cdir, "edit_history.json")
            try:
                if os.path.isfile(char_eh_path):
                    char_eh = read_json(char_eh_path)
                    if isinstance(char_eh, dict) and "entries" in char_eh:
                        imgs["edit_history"] = char_eh["entries"]
                        imgs["edit_applied_versions"] = char_eh.get("applied_versions", {})

                        cav = imgs["edit_applied_versions"]
                        pg_ver = cav.get("portrait_group")
                        if pg_ver is not None:
                            for eh_e in char_eh["entries"]:
                                if (eh_e.get("edit_target") == "portrait_group"
                                        and eh_e.get("version") == pg_ver):
                                    if eh_e.get("type") != "original":
                                        if eh_e.get("text_prompt"):
                                            imgs["current_text_prompt"] = eh_e["text_prompt"]
                                        if eh_e.get("style"):
                                            imgs["current_style"] = eh_e["style"]
                                        rp = eh_e.get("result_paths") or []
                                        if rp and not eh_e.get("status"):
                                            edit_group = {}
                                            for vi, vk in enumerate(("front", "side", "back")):
                                                if vi < len(rp) and rp[vi]:
                                                    edit_group[vk] = rp[vi]
                                            if len(edit_group) == 3:
                                                imgs["portrait_groups"] = [
                                                    {"idx": -1, "front": edit_group["front"],
                                                     "side": edit_group["side"], "back": edit_group["back"]}
                                                ]
                                                imgs.pop("group_selected_idx", None)
                                    break
            except Exception as _e:
                _logger.debug("artifact read error: %s", _e)

            portraits[cname] = imgs
        result["portraits"] = portraits

    # Key elements (multiref2v 模式专用：scenes / props 参考图集合)
    # 落盘格式：working_dir/key_elements_registry.json — list of element dicts，
    # 每条含 element_id / type / name / slugline / description / views /
    # image_paths (view → 相对 working_dir 的路径)。
    ker_path = os.path.join(sd, "key_elements_registry.json")
    if os.path.exists(ker_path):
        try:
            kr_raw = read_json(ker_path) or []
            kr_list = kr_raw if isinstance(kr_raw, list) else (
                kr_raw.get("elements", []) if isinstance(kr_raw, dict) else []
            )
            key_elements = []
            for el in kr_list:
                if not isinstance(el, dict):
                    continue
                # 把相对路径转成 web 可访问的 URL（带 mtime 防缓存）
                view_urls = {}
                paths_map = el.get("image_paths") or {}
                if isinstance(paths_map, dict):
                    for view, rel_path in paths_map.items():
                        if not rel_path:
                            continue
                        abs_p = os.path.join(sd, rel_path)
                        if os.path.exists(abs_p):
                            view_urls[view] = f"{rel(abs_p)}?_v={int(os.path.getmtime(abs_p))}"
                # 老格式 image_path（迁移之前的数据）
                legacy = el.get("image_path")
                if legacy and "front" not in view_urls:
                    abs_p = os.path.join(sd, legacy)
                    if os.path.exists(abs_p):
                        view_urls["front"] = f"{rel(abs_p)}?_v={int(os.path.getmtime(abs_p))}"
                # 生图模型输入 prompt（pipeline._extract_key_elements 落盘的
                # image_prompts: {view: {text_prompt, reference_images:[相对路径]}}），
                # 把参考图相对路径转成 web 可访问 URL 供前端折叠块展示。
                # 注：_inherited 元素是从上一集复用图、未在本集重新生成，故无
                # image_prompts —— 前端折叠块自然省略。
                raw_prompts = el.get("image_prompts") or {}
                conv_prompts = {}
                if isinstance(raw_prompts, dict):
                    for _view, _pr in raw_prompts.items():
                        if not isinstance(_pr, dict):
                            continue
                        conv_refs = []
                        for _r in (_pr.get("reference_images") or []):
                            _rp = _r[0] if isinstance(_r, (list, tuple)) and _r else _r
                            if not isinstance(_rp, str) or not _rp:
                                continue
                            if _rp.startswith("http"):
                                conv_refs.append(_rp)
                                continue
                            _abs = os.path.join(sd, _rp)
                            if os.path.exists(_abs):
                                conv_refs.append(f"{rel(_abs)}?_v={int(os.path.getmtime(_abs))}")
                            else:
                                conv_refs.append(_rp)
                        conv_prompts[_view] = {
                            "text_prompt": _pr.get("text_prompt", ""),
                            "reference_images": conv_refs,
                        }
                key_elements.append({
                    "element_id": el.get("element_id"),
                    "type": el.get("type"),
                    "name": el.get("name"),
                    "slugline": el.get("slugline"),
                    "description": el.get("description"),
                    "views": el.get("views") or list(view_urls.keys()) or ["front"],
                    "image_urls": view_urls,
                    "image_prompts": conv_prompts,
                })
            if key_elements:
                result["key_elements"] = key_elements
        except Exception:
            pass

    # ── Multi-episode inheritance info ──────────────────────────────
    # If this subtask inherited assets, attach the report so the frontend
    # can render a "复用资产" section with proper badges.
    inherit_manifest_path = os.path.join(sd, "inherited_assets.json")
    inherit_report_path = os.path.join(sd, "inherit_report.json")
    if os.path.exists(inherit_manifest_path):
        try:
            inherit_manifest = read_json(inherit_manifest_path) or {}
            inherit_report = read_json(inherit_report_path) or {}
            # Build inherited key_elements with image URLs for frontend rendering
            inherited_ke = []
            for mc in inherit_report.get("materialized_characters", []):
                pass  # characters already rendered normally
            # key_elements: if key_elements_registry.json exists AND items were
            # inherited, mark them. Use materialized_key_elements from report.
            inherited_ke_names = set(inherit_report.get("materialized_key_elements", []))
            if inherited_ke_names and "key_elements" in result:
                for ke in result["key_elements"]:
                    ke_name = ke.get("element_id") or ke.get("name", "")
                    if ke_name in inherited_ke_names:
                        ke["_inherited"] = True
            # Also mark inherited characters
            inherited_char_names = set()
            for mc in inherit_report.get("materialized_characters", []):
                if isinstance(mc, dict):
                    inherited_char_names.add(mc.get("name", ""))
            if inherited_char_names and "characters" in result:
                for ch in result.get("characters") or []:
                    if isinstance(ch, dict) and ch.get("identifier_in_scene") in inherited_char_names:
                        ch["_inherited"] = True
                        # Find method
                        for mc in inherit_report.get("materialized_characters", []):
                            if isinstance(mc, dict) and mc.get("name") == ch["identifier_in_scene"]:
                                ch["_inherit_method"] = mc.get("method", "")
                                break

            result["_inheritance"] = {
                "enabled": True,
                "source_tasks": inherit_manifest.get("source_tasks", []),
                "materialized_characters": inherit_report.get("materialized_characters", []),
                "materialized_key_elements": inherit_report.get("materialized_key_elements", []),
                "materialized_ref_images": inherit_report.get("materialized_ref_images", 0),
                "style_inherited_from": inherit_report.get("style_inherited_from"),
                "recap": inherit_report.get("recap"),
                "broken_sources": inherit_report.get("broken_sources", []),
            }

            # If key_elements were inherited but the tab wouldn't normally show
            # (because the task is not multiref/grid), still include them in
            # the result so the frontend can render the "复用资产" section.
            if inherited_ke_names and "key_elements" not in result:
                # Re-read and serve them — same logic as above
                if os.path.exists(ker_path):
                    try:
                        kr_raw = read_json(ker_path) or []
                        kr_list = kr_raw if isinstance(kr_raw, list) else (
                            kr_raw.get("elements", []) if isinstance(kr_raw, dict) else []
                        )
                        key_elements_inherited = []
                        for el in kr_list:
                            if not isinstance(el, dict):
                                continue
                            view_urls = {}
                            paths_map = el.get("image_paths") or {}
                            if isinstance(paths_map, dict):
                                for view, rel_path in paths_map.items():
                                    if not rel_path:
                                        continue
                                    abs_p = os.path.join(sd, rel_path)
                                    if os.path.exists(abs_p):
                                        view_urls[view] = f"{rel(abs_p)}?_v={int(os.path.getmtime(abs_p))}"
                            legacy = el.get("image_path")
                            if legacy and "front" not in view_urls:
                                abs_p = os.path.join(sd, legacy)
                                if os.path.exists(abs_p):
                                    view_urls["front"] = f"{rel(abs_p)}?_v={int(os.path.getmtime(abs_p))}"
                            _raw_prompts = el.get("image_prompts") or {}
                            _conv_prompts = {}
                            if isinstance(_raw_prompts, dict):
                                for _view, _pr in _raw_prompts.items():
                                    if not isinstance(_pr, dict):
                                        continue
                                    _conv_refs = []
                                    for _r in (_pr.get("reference_images") or []):
                                        _rp = _r[0] if isinstance(_r, (list, tuple)) and _r else _r
                                        if not isinstance(_rp, str) or not _rp:
                                            continue
                                        if _rp.startswith("http"):
                                            _conv_refs.append(_rp)
                                            continue
                                        _abs = os.path.join(sd, _rp)
                                        if os.path.exists(_abs):
                                            _conv_refs.append(f"{rel(_abs)}?_v={int(os.path.getmtime(_abs))}")
                                        else:
                                            _conv_refs.append(_rp)
                                    _conv_prompts[_view] = {
                                        "text_prompt": _pr.get("text_prompt", ""),
                                        "reference_images": _conv_refs,
                                    }
                            key_elements_inherited.append({
                                "element_id": el.get("element_id"),
                                "type": el.get("type"),
                                "name": el.get("name"),
                                "slugline": el.get("slugline"),
                                "description": el.get("description"),
                                "views": el.get("views") or list(view_urls.keys()) or ["front"],
                                "image_urls": view_urls,
                                "image_prompts": _conv_prompts,
                                "_inherited": True,
                            })
                        if key_elements_inherited:
                            result["key_elements"] = key_elements_inherited
                    except Exception:
                        pass
        except Exception:
            pass

    # Storyboard
    sbp = os.path.join(sd, "storyboard.json")
    if os.path.exists(sbp):
        _sb = read_json(sbp) or []
        # storyboard.json 本身只含 visual_desc / audio_desc；首尾帧 prompt
        # （ff_desc / lf_desc，标准 ff/lf2v 模式由 LLM 对比阶段产出）落在各
        # shots/{idx}/shot_description.json。这里合并进来，供前端「分镜设计」
        # 展示对比阶段产出的首尾帧 prompt（进阶模式为 None，自然省略）。
        if isinstance(_sb, list):
            for _entry in _sb:
                if not isinstance(_entry, dict):
                    continue
                _idx = _entry.get("idx")
                if _idx is None:
                    continue
                _sdp = os.path.join(sd, "shots", str(_idx), "shot_description.json")
                if not os.path.exists(_sdp):
                    continue
                _sdd = read_json(_sdp) or {}
                # ff/lf_desc：标准 ff/lf2v 的生图基底；motion_desc：生视频基底；
                # internal_cuts：grid2v/keyframe2v 各 cut 的生图基底（visual_desc）。
                # 短剧批量任务模式下前端「分镜设计」据此展示模型无关的前序对比 prompt。
                for _k in ("ff_desc", "lf_desc", "variation_type", "variation_reason",
                           "motion_desc", "internal_cuts"):
                    if not _entry.get(_k) and _sdd.get(_k):
                        _entry[_k] = _sdd.get(_k)
        result["storyboard"] = _sb

    # LLM 阶段内容审核自动改写记录（角色提取 / 分镜设计 / 关键元素抽取等输入因敏感词
    # 触发审核失败后，由 pipeline 调用更宽松的模型做最小改写过审后写入）。供前端「分镜
    # 设计」区域统一展示「原始↔过审」对比（与图像/视频审核改写同样式）。
    lmrp = os.path.join(sd, "llm_moderation_rewrites.json")
    if os.path.exists(lmrp):
        _lmr = read_json(lmrp) or []
        if isinstance(_lmr, list) and _lmr:
            result["llm_moderation_rewrites"] = _lmr

    # Camera tree
    ctp = os.path.join(sd, "camera_tree.json")
    if os.path.exists(ctp):
        result["camera_tree"] = read_json(ctp)

    # Shots
    shots_dir = os.path.join(sd, "shots")
    shot_durations_map: dict | None = None
    dur_path = os.path.join(sd, "shot_durations.json")
    if os.path.isfile(dur_path):
        shot_durations_map = read_json(dur_path)
    if os.path.isdir(shots_dir):
        shots = {}
        entries = sorted(os.listdir(shots_dir),
                         key=lambda x: int(x) if x.isdigit() else x)
        for sn in entries:
            sdir = os.path.join(shots_dir, sn)
            if not os.path.isdir(sdir):
                continue
            si: dict = {}

            dp = os.path.join(sdir, "shot_description.json")
            shot_desc_data: dict | None = None
            if os.path.exists(dp):
                shot_desc_data = read_json(dp)
                si["description"] = shot_desc_data
                stale_info = (shot_desc_data or {}).get("_motion_desc_stale")
                if stale_info:
                    if isinstance(stale_info, dict):
                        si["motion_desc_stale"] = {
                            "status": "failed" if stale_info.get("failed") else "updating",
                            "since": stale_info.get("since", ""),
                            "error": stale_info.get("error", ""),
                        }
                    else:
                        si["motion_desc_stale"] = {"status": "updating"}
                override = (shot_desc_data or {}).get("_video_prompt_override")
                if override:
                    si["video_prompt_override"] = override

            vt = (shot_desc_data or {}).get("variation_type")
            needs_last_frame = (not force_ff2v_only) and vt in ("medium", "large")

            frame_types_to_show = ["first_frame"]
            if needs_last_frame:
                frame_types_to_show.append("last_frame")

            for fr in frame_types_to_show:
                fp = os.path.join(sdir, f"{fr}.png")
                if os.path.exists(fp):
                    si[fr] = f"{rel(fp)}?_v={int(os.path.getmtime(fp))}"
                cand_name = f"{fr}_candidates"
                cand_dir = os.path.join(sdir, cand_name)
                if os.path.isdir(cand_dir):
                    cand_files = sorted(
                        f for f in os.listdir(cand_dir)
                        if f.endswith((".png", ".jpg", ".webp")) and f.startswith("candidate_")
                    )
                    si[cand_name] = [rel(os.path.join(cand_dir, img)) for img in cand_files]
                    sel_idx = find_selected_candidate(fp, cand_dir)
                    if sel_idx is not None:
                        si[f"{fr}_selected_idx"] = sel_idx

            vp = os.path.join(sdir, "video.mp4")
            if os.path.exists(vp):
                si["video"] = f"{rel(vp)}?_v={int(os.path.getmtime(vp))}"

            vcd = os.path.join(sdir, "video_candidates")
            if os.path.isdir(vcd):
                vid_files = sorted(f for f in os.listdir(vcd) if f.endswith(".mp4"))
                si["video_candidates"] = [rel(os.path.join(vcd, v)) for v in vid_files]
                sel_idx = find_selected_candidate(vp, vcd, prefix="video_")
                if sel_idx is not None:
                    si["video_selected_idx"] = sel_idx

            # ── Video reference frames exposed for the videos tab ──
            # video_candidates/index.json carries the exact reference image set the
            # video model was given. Three flavours:
            #   - multiref2v: character portraits + scene/prop element images, with
            #     reference_labels (the <<<image_n>>> manifest).
            #   - grid2v 路线 A: a single composite grid image (path to composite_grid.png).
            #   - grid2v 路线 B (keyframe2v): N independent panel images.
            # All three need a uniform "video_references" list so the frontend can
            # show them next to the video prompt.
            vci_path = os.path.join(sdir, "video_candidates", "index.json")
            if os.path.isfile(vci_path):
                try:
                    vci = read_json(vci_path) or {}
                    # 文本审核自动改写记录（pipeline 在 prompt 连续触发审核失败时调用
                    # 大模型最小改写过审后写入）。供前端打标签 + 折叠对比原始/过审提示词。
                    _mod_rewrite = vci.get("moderation_rewrite")
                    if isinstance(_mod_rewrite, dict) and _mod_rewrite.get("rewritten"):
                        si["video_prompt_moderation_rewrite"] = _mod_rewrite
                    ref_paths = vci.get("reference_frames") or []
                    ref_labels = vci.get("reference_labels") or []
                    grid_cfg_in_vci = vci.get("grid_config") or {}
                    is_multiref_shot = bool(vci.get("multiref"))
                    is_keyframe2v_shot = (
                        isinstance(grid_cfg_in_vci, dict)
                        and grid_cfg_in_vci.get("_strategy") == "keyframe2v"
                    )
                    # grid2v 三种持久化形态识别：
                    #   panel_split：当前主路径，index.json.grid_config._strategy == "grid2v"，
                    #               reference_frames 是 N 张切片子图（panel_*.png）。
                    #   single_image：历史任务，grid_config 不存在，reference_frames 是
                    #               单张 composite_grid.png——通过 endswith 兜底识别。
                    #   panel_split_legacy_meta：早期切片任务（grid_config 还未写入
                    #               index.json 的过渡期），reference_frames 已经是 N 张
                    #               grid_panels/panel_*.png——通过路径模式兜底识别。
                    # 三种形态都需要在前端被认作 grid_video_references，否则会回落到
                    # build_video_generation_prompt 兜底，与 pipeline 实际下发的 prompt
                    # 不一致。
                    is_grid_panel_split = (
                        isinstance(grid_cfg_in_vci, dict)
                        and grid_cfg_in_vci.get("_strategy") == "grid2v"
                    )
                    is_grid_single_image = (
                        not is_multiref_shot and not is_keyframe2v_shot
                        and not is_grid_panel_split
                        and len(ref_paths) == 1
                        and isinstance(ref_paths[0], str)
                        and ref_paths[0].endswith("composite_grid.png")
                    )
                    # 早期切片任务（grid_config 缺失但 reference_frames 已是 panels）：
                    # 全部 ref_paths 都匹配 ``shots/<idx>/grid_panels/panel_*.png``，
                    # 且 mode == refimg2v，认为是 grid 模式（无法精确区分 grid2v/keyframe2v，
                    # 但两条路线 prompt 完全一致，统一按 grid_video_references 即可）。
                    # 这里默认归到 grid2v，避免与 keyframe2v 显示文案冲突。
                    is_grid_panel_split_legacy_meta = False
                    if (
                        not is_multiref_shot
                        and not is_keyframe2v_shot
                        and not is_grid_panel_split
                        and not is_grid_single_image
                        and (vci.get("mode") or "") == "refimg2v"
                        and len(ref_paths) >= 2
                    ):
                        _all_panels = all(
                            isinstance(rp, str)
                            and "/grid_panels/panel_" in rp.replace("\\", "/")
                            and rp.endswith(".png")
                            for rp in ref_paths
                        )
                        if _all_panels:
                            is_grid_panel_split_legacy_meta = True
                    is_grid_route_a_shot = (
                        is_grid_panel_split
                        or is_grid_single_image
                        or is_grid_panel_split_legacy_meta
                    )

                    def _label_for(i, rp_rel):
                        if i < len(ref_labels) and ref_labels[i]:
                            return ref_labels[i]
                        if is_keyframe2v_shot:
                            return f"Cut {i + 1} 关键帧"
                        if is_grid_panel_split or is_grid_panel_split_legacy_meta:
                            return f"Cut {i + 1} 切片"
                        if is_grid_single_image:
                            return "宫格合成图（contact sheet）"
                        # multiref but missing labels: best-effort from path
                        return os.path.basename(rp_rel) if isinstance(rp_rel, str) else ""

                    ref_pairs = []
                    for i, rp_rel in enumerate(ref_paths):
                        if not isinstance(rp_rel, str):
                            continue
                        abs_p = os.path.join(sd, rp_rel)
                        if os.path.exists(abs_p):
                            url = f"{rel(abs_p)}?_v={int(os.path.getmtime(abs_p))}"
                            ref_pairs.append({
                                "url": url,
                                "label": _label_for(i, rp_rel),
                                "rel": rp_rel,
                            })
                    # Determine which advanced-mode bucket this shot belongs to so
                    # the frontend renders the right header text + caption style.
                    if is_multiref_shot:
                        si["multiref_references"] = ref_pairs
                        kids = vci.get("key_element_ids") or []
                        if kids:
                            si["key_element_ids"] = kids
                    elif is_keyframe2v_shot or is_grid_route_a_shot:
                        si["grid_video_references"] = ref_pairs
                        si["grid_video_route"] = (
                            "keyframe2v" if is_keyframe2v_shot else "grid2v"
                        )
                    si["video_mode"] = vci.get("mode") or "refimg2v"
                except Exception:
                    pass

            for fm in ("frame_FAILED.txt", "video_FAILED.txt"):
                if os.path.exists(os.path.join(sdir, fm)):
                    si[fm.replace(".txt", "")] = True

            # ── Composite grid（多宫格合成图）暴露 ──
            internal_cuts = (shot_desc_data or {}).get("internal_cuts") or []
            composite_grid_cfg = (shot_desc_data or {}).get("composite_grid_config")
            if internal_cuts:
                si["internal_cuts"] = internal_cuts
                si["composite_grid_mode"] = True
            cg_path = os.path.join(sdir, "composite_grid.png")
            if os.path.exists(cg_path):
                si["composite_grid"] = (
                    f"{rel(cg_path)}?_v={int(os.path.getmtime(cg_path))}"
                )
                si["composite_grid_mode"] = True
            panels_dir = os.path.join(sdir, "grid_panels")
            if os.path.isdir(panels_dir):
                panel_files = sorted(
                    (f for f in os.listdir(panels_dir)
                     if f.startswith("panel_") and f.endswith((".png", ".jpg", ".webp"))),
                    key=lambda fn: int(
                        os.path.splitext(fn)[0].split("_")[-1] or 0
                    ),
                )
                si["grid_panels"] = [
                    rel(os.path.join(panels_dir, p)) for p in panel_files
                ]
            if composite_grid_cfg:
                # 仅暴露轻量字段，避免 cuts 重复（已在 internal_cuts 里）
                si["composite_grid_meta"] = {
                    "grid_rows": composite_grid_cfg.get("grid_rows"),
                    "grid_cols": composite_grid_cfg.get("grid_cols"),
                    "cell_aspect_ratio": composite_grid_cfg.get("cell_aspect_ratio"),
                }

            # ── Keyframe2v（路线 B：N 张独立关键帧 + role/position 元数据）暴露 ──
            grid_cfg = (shot_desc_data or {}).get("grid_config")
            grid_cfg_is_route_b = (
                isinstance(grid_cfg, dict)
                and grid_cfg.get("_strategy") == "keyframe2v"
            )
            # 路线 A：grid_config 存在但不是 keyframe2v —— 即旧路径 grid2v 元数据。
            grid_cfg_is_route_a = bool(grid_cfg) and not grid_cfg_is_route_b
            # 路线 B：internal_cuts + grid_config (_strategy=keyframe2v) 都存在 → 优先展示关键帧卡片
            # 路线 B 时取消 composite_grid_mode 标志（避免合成图卡片误触发）
            if grid_cfg_is_route_b:
                si.pop("composite_grid_mode", None)
                si.pop("composite_grid", None)
                si.pop("composite_grid_meta", None)
            # 渲染条件：grid_config 存在且 (是路线 B 自动模式 或 没有 internal_cuts 占用)
            if grid_cfg and (grid_cfg_is_route_b or not internal_cuts):
                grid_rows = grid_cfg.get("grid_rows")
                grid_cols = grid_cfg.get("grid_cols")
                grid_panels_meta = grid_cfg.get("panels") or []
                grid2v_panel_paths = []
                for i_panel, panel in enumerate(grid_panels_meta):
                    if not isinstance(panel, dict):
                        continue
                    p_shot = panel.get("shot_idx")
                    p_ftype = panel.get("frame_type", "first")
                    # 路线 B 不再带 grid_row / grid_col：fallback 用 cut_idx 作为顺序号
                    p_row = panel.get("grid_row")
                    p_col = panel.get("grid_col")
                    p_cut_idx = panel.get("cut_idx", i_panel)
                    panel_entry = {
                        "shot_idx": p_shot,
                        "frame_type": p_ftype,
                        "grid_row": p_row,
                        "grid_col": p_col,
                        "cut_idx": p_cut_idx,
                        "frame_path": None,
                    }
                    # 路线 A 自动模式：panels[*] 直接带 panel_path（相对 working_dir）
                    direct_path = panel.get("panel_path")
                    if direct_path:
                        abs_path = (
                            direct_path if os.path.isabs(direct_path)
                            else os.path.join(sd, direct_path)
                        )
                        if os.path.exists(abs_path):
                            panel_entry["frame_path"] = (
                                f"{rel(abs_path)}?_v={int(os.path.getmtime(abs_path))}"
                            )
                    # 旧 grid2v 路径：panels[*] 引用其他 shot 的 first/last_frame
                    elif p_shot is not None:
                        candidate = os.path.join(
                            shots_dir, str(p_shot),
                            f"{'first_frame' if p_ftype == 'first' else 'last_frame'}.png",
                        )
                        if os.path.exists(candidate):
                            panel_entry["frame_path"] = (
                                f"{rel(candidate)}?_v={int(os.path.getmtime(candidate))}"
                            )
                    grid2v_panel_paths.append(panel_entry)

                si["grid_config_mode"] = True
                si["grid2v_strategy"] = (
                    "auto" if grid_cfg_is_route_b else "legacy"
                )
                si["grid2v_meta"] = {
                    # 路线 B (keyframe2v) 不再带 grid_rows / grid_cols（None），
                    # 前端需要据此切换为"按时间顺序"展示而非"网格排版"。
                    "grid_rows": grid_rows,
                    "grid_cols": grid_cols,
                    "is_keyframe2v": bool(grid_cfg_is_route_b),
                    "layout_prompt": grid_cfg.get("layout_prompt"),
                    "transition_type": grid_cfg.get("transition_type"),
                    "panel_count": len(grid_panels_meta),
                }
                si["grid2v_panels"] = grid2v_panel_paths
                # 路线 A 也官方原生协议 internal_cuts 的描述文本到面板上（便于前端显示 visual_desc）
                if grid_cfg_is_route_a and internal_cuts:
                    si["internal_cuts"] = internal_cuts

            for ft in frame_types_to_show:
                so_path = _resolve_frame_selector_output_path(sd, sdir, sn, ft)
                if so_path:
                    so = read_json(so_path) or {}
                    pairs = so.get("reference_image_path_and_text_pairs") or []
                    converted = []
                    for pair in pairs:
                        if isinstance(pair, list) and len(pair) >= 2:
                            converted.append([resolve_ref_image_path(pair[0]), pair[1]])
                    si[f"{ft}_prompt"] = {
                        "text_prompt": so.get("text_prompt", ""),
                        "reference_images": converted,
                    }

            # ── grid2v · 合成图生成 prompt（composite_grid_prompt.json）──
            # 与 video_prompt 同等地位 — 让用户看清合成图是怎么"被生成"的：
            # 含 SCENE_ANCHOR_PROMPT_PREFIX + build_composite_prompt 的文本，
            # 以及实际喂入 image_generator 的 reference_image_paths（含场景图首位）。
            cg_prompt_path = os.path.join(sdir, "composite_grid_prompt.json")
            if os.path.exists(cg_prompt_path):
                try:
                    cg_p = read_json(cg_prompt_path) or {}
                    converted_refs = []
                    for rp in (cg_p.get("reference_image_paths") or []):
                        if isinstance(rp, str):
                            converted_refs.append(resolve_ref_image_path(rp))
                    scene_rel = cg_p.get("scene_image_path")
                    if scene_rel and isinstance(scene_rel, str):
                        scene_rel = resolve_ref_image_path(scene_rel)
                    si["composite_grid_prompt"] = {
                        "text_prompt": cg_p.get("text_prompt", ""),
                        "reference_images": converted_refs,
                        "scene_anchor_used": bool(cg_p.get("scene_anchor_used")),
                        "scene_image_path": scene_rel,
                        "grid_rows": cg_p.get("grid_rows"),
                        "grid_cols": cg_p.get("grid_cols"),
                        "n_cuts": cg_p.get("n_cuts"),
                    }
                except Exception as _e:
                    _logger.debug("composite_grid_prompt 读取失败: %s", _e)
            elif os.path.exists(os.path.join(sdir, "composite_grid.png")):
                # API 层兜底：composite_grid.png 已存在但 prompt 文件缺失
                # （prompt 持久化功能上线之前生成的任务）。按当前 build_composite_prompt
                # 逻辑实时重建一份给前端展示，**不**写盘（避免污染老任务的工作目录）。
                try:
                    _reconstructed = _reconstruct_composite_grid_prompt(sd, sdir, shot_desc_data)
                    if _reconstructed:
                        si["composite_grid_prompt"] = _reconstructed
                except Exception as _e:
                    _logger.debug("composite_grid_prompt 实时重建失败: %s", _e)

            # ── keyframe2v · 各 panel 的生成 prompt（panel_{idx}_prompt.json）──
            # 落在 grid_panels/ 目录，每个 panel 一份 JSON。前端按 cut_idx 排序后
            # 列出，与 panel 缩略图对齐展示。
            panels_dir_local = os.path.join(sdir, "grid_panels")
            panel_prompts: List[dict] = []
            if os.path.isdir(panels_dir_local):
                try:
                    panel_files = sorted(
                        fn for fn in os.listdir(panels_dir_local)
                        if fn.startswith("panel_") and fn.endswith("_prompt.json")
                    )
                    for fn in panel_files:
                        try:
                            pp_data = read_json(os.path.join(panels_dir_local, fn)) or {}
                        except Exception:
                            continue
                        converted_refs = []
                        for rp in (pp_data.get("reference_image_paths") or []):
                            if isinstance(rp, str):
                                converted_refs.append(resolve_ref_image_path(rp))
                        scene_rel = pp_data.get("scene_image_path")
                        if scene_rel and isinstance(scene_rel, str):
                            scene_rel = resolve_ref_image_path(scene_rel)
                        panel_prompts.append({
                            "cut_idx": pp_data.get("cut_idx"),
                            "text_prompt": pp_data.get("text_prompt", ""),
                            "reference_images": converted_refs,
                            "scene_anchor_used": bool(pp_data.get("scene_anchor_used")),
                            "scene_image_path": scene_rel,
                        })
                except Exception as _e:
                    _logger.debug("panel_prompts 扫描失败: %s", _e)
            # 兜底重建：keyframe2v 若有 cut 缺失 prompt json（帧生成失败 / 部分失败 /
            # 历史任务），从 internal_cuts + 场景/角色参考图为**缺失的 cut** 补齐，
            # 使每个 cut 都有可编辑入口（尤其是那张失败、最需要重生成的关键帧）。
            _kf_by_strategy = (multi_panel_strategy == "keyframe2v") or (
                ((shot_desc_data or {}).get("grid_config") or {}).get("_strategy") == "keyframe2v"
            )
            _kf_cuts = (shot_desc_data or {}).get("internal_cuts") or []
            if _kf_by_strategy and len(_kf_cuts) >= 2:
                _have = {p.get("cut_idx") for p in panel_prompts}
                _missing = [
                    c.get("cut_idx") for c in _kf_cuts
                    if isinstance(c, dict) and c.get("cut_idx") is not None
                    and c.get("cut_idx") not in _have
                ]
                if _missing:
                    try:
                        _rc = _reconstruct_panel_prompts(
                            sd, sdir, shot_desc_data, force_keyframe2v=True
                        )
                        _rc_by = {e.get("cut_idx"): e for e in _rc}
                        for _ci in _missing:
                            if _ci in _rc_by:
                                panel_prompts.append(_rc_by[_ci])
                    except Exception as _e:
                        _logger.debug("panel_prompts 补齐失败: %s", _e)
            elif not panel_prompts:
                # 非 keyframe2v 的历史兜底（早期切片任务无 prompt json 等）保持原逻辑
                try:
                    _rc = _reconstruct_panel_prompts(sd, sdir, shot_desc_data)
                    if _rc:
                        panel_prompts = _rc
                except Exception as _e:
                    _logger.debug("panel_prompts 重建失败: %s", _e)
            if panel_prompts:
                panel_prompts.sort(
                    key=lambda d: (d.get("cut_idx") if isinstance(d.get("cut_idx"), int) else 999)
                )
                si["panel_prompts"] = panel_prompts

            shot_judge: dict = {}
            for ft in frame_types_to_show:
                fjr = os.path.join(sdir, f"{ft}_judge_result.json")
                if os.path.isfile(fjr):
                    try:
                        with open(fjr, "r", encoding="utf-8") as jf:
                            shot_judge[f"{ft}_judge"] = json.load(jf)
                    except Exception as _e:
                        _logger.debug("artifact read error: %s", _e)
            vjr = os.path.join(sdir, "video_judge_result.json")
            if os.path.isfile(vjr):
                try:
                    with open(vjr, "r", encoding="utf-8") as jf:
                        shot_judge["video_judge"] = json.load(jf)
                except Exception as _e:
                    _logger.debug("artifact read error: %s", _e)
            if shot_judge:
                si["judge_results"] = shot_judge

            if shot_durations_map and sn in shot_durations_map:
                si["adaptive_duration"] = {
                    "estimated": shot_durations_map[sn],
                }
                idx_path = os.path.join(sdir, "video_candidates", "index.json")
                idx_data = read_json(idx_path) if os.path.isfile(idx_path) else None
                if idx_data and "actual_duration" in idx_data:
                    si["adaptive_duration"]["actual"] = idx_data["actual_duration"]

            si["needs_last_frame"] = needs_last_frame

            # ── edit history (free-edit mode) ──
            eh_path = os.path.join(sdir, "edit_history.json")
            try:
                if os.path.isfile(eh_path):
                    eh = read_json(eh_path)
                    if isinstance(eh, dict) and "entries" in eh:
                        si["edit_history"] = eh["entries"]
                        si["edit_applied_versions"] = eh.get("applied_versions", {})
            except Exception as _e:
                _logger.debug("artifact read error: %s", _e)

            # ── video prompt (for video edit dialog pre-fill) ──
            if shot_desc_data:
                try:
                    from dramachain_agent.utils.video_prompt import build_video_generation_prompt
                    from dramachain_agent.utils.video_prompt import load_working_dir_video_generator_config
                    vid_cfg = load_working_dir_video_generator_config(sd)
                    _sty = ""
                    _sty_path = os.path.join(sd, "style.txt")
                    if os.path.isfile(_sty_path):
                        try:
                            with open(_sty_path, "r", encoding="utf-8") as _sf:
                                _sty = _sf.read().strip()
                        except Exception:
                            pass
                    # Speaker 代称统一化：读 characters.json 一次（grid + standard 共用）
                    _chars_for_speaker: list = []
                    try:
                        _cp = os.path.join(sd, "characters.json")
                        if os.path.isfile(_cp):
                            with open(_cp, "r", encoding="utf-8") as _cf:
                                _cdata = json.load(_cf) or []
                            if isinstance(_cdata, list):
                                _chars_for_speaker = [c for c in _cdata if isinstance(c, dict)]
                    except Exception:
                        _chars_for_speaker = []
                    if multiref_enabled or smartref_enabled:
                        # multiref / smartref 模式专用 prompt：优先用 pipeline 持久化的
                        # _anchored_motion_desc（带内联 <<<image_n>>> 锚点），
                        # fallback 才走老版"顶部列表块 + 原 motion_desc"。
                        # 拼装规则与 pipelines/script2video_pipeline.py:
                        # _build_multiref_video_prompt 完全一致 — 共享 helper
                        # 实现，避免再次复刻漂移。
                        # smartref 是 multiref 家族（同样 refimg2v + anchored prompt），
                        # 实际下发即 anchored 版，故展示也必须走本分支而非标准 builder。
                        ref_labels_for_prompt = []
                        if isinstance(si.get("multiref_references"), list):
                            ref_labels_for_prompt = [
                                r.get("label", "") for r in si["multiref_references"] if isinstance(r, dict)
                            ]
                        computed_vp = build_multiref_video_prompt_for_display(
                            shot_desc_data=shot_desc_data,
                            reference_labels=ref_labels_for_prompt,
                            style_text=_sty,
                            characters=_chars_for_speaker,
                        )
                        # 打标前后区分（与 keyframe2v 的 visually-refined 标签同思路）：
                        # _anchored_motion_desc 存在即视为"已打标"，额外提供"打标前"原始版本
                        # 供前端对比展示。
                        _anchored_present = bool(
                            (shot_desc_data or {}).get("_anchored_motion_desc")
                        )
                        si["image_anchored"] = _anchored_present
                        # 前序对比生视频基底（full）：关闭 image 锚点的完整拼装
                        # （motion_desc + 台词/音效 + Voice Style + 风格）。
                        _mr_unanchored = build_multiref_video_prompt_for_display(
                            shot_desc_data=shot_desc_data,
                            reference_labels=ref_labels_for_prompt,
                            style_text=_sty,
                            characters=_chars_for_speaker,
                            use_anchored=False,
                        )
                        si["video_prompt_prior"] = _mr_unanchored
                        if _anchored_present:
                            si["video_prompt_unanchored"] = _mr_unanchored
                    elif si.get("grid_video_references"):
                        # 宫格模式（grid2v / keyframe2v）的 video prompt 重建 —— 委托
                        # 共享 helper（utils/grid_video_prompt.py），与
                        # pipelines/script2video_pipeline.py:_build_composite_grid_video_prompt
                        # 输出完全一致。
                        # _total 优先级：
                        #   1) video_candidates/index.json 的 actual_duration（pipeline
                        #      已 clamp 的真实生成秒数 — adaptive_duration 模式下与每个
                        #      shot 真实视频时长对齐）；
                        #   2) fallback YAML inference_params.duration_seconds/duration
                        #      （adaptive off 任务）。
                        # 字符串型 duration（部分 YAML：duration: '5'）由 helper
                        # 内部的 coerce_duration_seconds 统一 normalize。
                        # grid2v 与 keyframe2v 都按 is_multi_keyframe=True 走"N 张独立
                        # 分镜关键帧"叙事；只有单张 contact-sheet 历史布局才会走非
                        # multi-keyframe 路径，但那种任务 reference 数为 1，本节 render
                        # 已显式判定为 single-image，到此分支必然是 N 张多帧。
                        _idx_path = os.path.join(sdir, "video_candidates", "index.json")
                        _idx_data = read_json(_idx_path) if os.path.isfile(_idx_path) else None
                        _total = coerce_duration_seconds((_idx_data or {}).get("actual_duration"))
                        if _total is None and isinstance(vid_cfg, dict):
                            _ip = vid_cfg.get("inference_params") or {}
                            _total = (
                                coerce_duration_seconds(_ip.get("duration_seconds"))
                                or coerce_duration_seconds(_ip.get("duration"))
                            )
                        # 加载 VLM 视觉精修结果（如果开启了 visual_refine_with_vlm
                        # 并已落盘）。命中时 helper 用 refined 替代每个 cut 的
                        # motion_desc，与 pipeline 实际下发对齐。
                        from ..helpers import load_visual_refined_motion_descs
                        _refined = load_visual_refined_motion_descs(sdir)
                        if _refined:
                            si["visual_refined"] = True
                        computed_vp = build_grid_video_prompt_for_display(
                            shot_desc_data=shot_desc_data or {},
                            is_multi_keyframe=True,
                            total_duration=_total,
                            style_text=_sty,
                            refined_motion_descs=_refined,
                            characters=_chars_for_speaker,
                        )
                        # 前序对比生视频基底（full）：关闭 VLM 视觉精修的完整拼装。
                        si["video_prompt_prior"] = (
                            build_grid_video_prompt_for_display(
                                shot_desc_data=shot_desc_data or {},
                                is_multi_keyframe=True,
                                total_duration=_total,
                                style_text=_sty,
                                refined_motion_descs=None,
                                characters=_chars_for_speaker,
                            )
                            if _refined else computed_vp
                        )
                    elif (
                        composite_grid_enabled
                        and len((shot_desc_data or {}).get("internal_cuts") or []) >= 2
                    ):
                        # 宫格范式（grid2v/keyframe2v）但视频阶段尚未跑（如任务停在
                        # LLM 对比阶段）：grid_video_references 尚未落盘，但 shot 已带
                        # internal_cuts(≥2)，即必走宫格路线。此时用 grid builder 还原
                        # 「前序对比生视频基底」（各 cut 的合成叙事），而非退回标准单段
                        # motion_desc 拼装——后者会让基底文本失真且与最终误判为"一致"。
                        # 最终 Prompt 会在视频阶段经 VLM 跨镜头精修/参考图锚点改写后产出，
                        # 这里仅提供基底（refined=None），不宣称 prior == final 的标准范式。
                        _total_g = None
                        if isinstance(vid_cfg, dict):
                            _ip_g = vid_cfg.get("inference_params") or {}
                            _total_g = (
                                coerce_duration_seconds(_ip_g.get("duration_seconds"))
                                or coerce_duration_seconds(_ip_g.get("duration"))
                            )
                        computed_vp = build_grid_video_prompt_for_display(
                            shot_desc_data=shot_desc_data or {},
                            is_multi_keyframe=True,
                            total_duration=_total_g,
                            style_text=_sty,
                            refined_motion_descs=None,
                            characters=_chars_for_speaker,
                        )
                        si["video_prompt_prior"] = computed_vp
                    else:
                        vt_str = (shot_desc_data.get("variation_type") or "small").lower()
                        v_mode = "flf2v" if vt_str in ("large", "medium") else "ff2v"
                        computed_vp = build_video_generation_prompt(
                            motion_desc=shot_desc_data.get("motion_desc"),
                            audio_desc=shot_desc_data.get("audio_desc"),
                            video_generator_ref=vid_cfg.get("class_path", ""),
                            inference_params=vid_cfg.get("inference_params"),
                            mode=v_mode,
                            style=_sty,
                            characters=_chars_for_speaker,
                        )
                        # 标准 ff/lf2v：最终即前序字段的确定性拼装，无 LLM 改写，
                        # 故前序基底 == 最终。
                        si["video_prompt_prior"] = computed_vp
                    si["video_prompt"] = computed_vp
                    si["computed_video_prompt"] = computed_vp
                except Exception as _e:
                    _logger.debug("artifact read error: %s", _e)

            # ── override display data with active edit version ──
            av = si.get("edit_applied_versions") or {}
            eh_entries = si.get("edit_history") or []

            for ft in frame_types_to_show:
                ft_ver = av.get(ft)
                if ft_ver is None:
                    continue
                for eh_entry in eh_entries:
                    if eh_entry.get("edit_target") == ft and eh_entry.get("version") == ft_ver:
                        rp = eh_entry.get("result_paths") or []
                        if eh_entry.get("type") != "original" and rp and not eh_entry.get("status"):
                            si[f"{ft}_candidates"] = rp
                            si[f"{ft}_selected_idx"] = _find_selected_edit_candidate(
                                os.path.join(sdir, f"{ft}.png"), rp)
                            si["_edit_active_frame"] = ft
                        if eh_entry.get("type") != "original" and eh_entry.get("text_prompt"):
                            eh_refs = eh_entry.get("reference_images", [])
                            resolved_refs = []
                            for r in eh_refs:
                                if isinstance(r, list) and len(r) >= 2:
                                    resolved_refs.append([resolve_ref_image_path(r[0]), r[1]])
                                else:
                                    resolved_refs.append(r)
                            si[f"{ft}_prompt"] = {
                                "text_prompt": eh_entry["text_prompt"],
                                "reference_images": resolved_refs,
                            }
                        break

            vid_ver = av.get("video")
            if vid_ver is not None:
                for eh_entry in eh_entries:
                    if eh_entry.get("edit_target") == "video" and eh_entry.get("version") == vid_ver:
                        if eh_entry.get("type") != "original" and eh_entry.get("text_prompt"):
                            si["video_prompt"] = eh_entry["text_prompt"]
                        rp = eh_entry.get("result_paths") or []
                        if eh_entry.get("type") != "original" and rp and not eh_entry.get("status"):
                            si["video_candidates"] = rp
                            si["video_selected_idx"] = _find_selected_edit_candidate(vp, rp)
                        break

            shots[sn] = si

        camera_tree = result.get("camera_tree") or []
        if camera_tree and shots:
            edited_shots = set()
            for sn_key, si_val in shots.items():
                desc_data = si_val.get("description") or {}
                if desc_data.get("_edited_ff_prompt") or desc_data.get("_edited_lf_prompt"):
                    edited_shots.add(int(sn_key) if sn_key.isdigit() else sn_key)
            if edited_shots:
                for cam in camera_tree:
                    active = cam.get("active_shot_idxs") or []
                    if len(active) < 2:
                        continue
                    anchor = active[0]
                    if anchor in edited_shots:
                        for dep_idx in active[1:]:
                            dep_key = str(dep_idx)
                            if dep_key in shots:
                                shots[dep_key].setdefault("warnings", []).append(
                                    f"同摄像机 anchor Shot {anchor} 的帧已被编辑，"
                                    f"本 Shot 的参考帧可能不一致"
                                )

        result["shots"] = shots

    # Final video
    fvp = os.path.join(sd, "final_video.mp4")
    if os.path.exists(fvp):
        result["final_video"] = rel(fvp)

    # Final video report
    fvrp = os.path.join(sd, "final_video_report.json")
    if os.path.exists(fvrp):
        result["final_video_report"] = read_json(fvrp)

    # Final report (--export / assemble)
    frp = os.path.join(sd, "final_report.json")
    if os.path.exists(frp):
        result["final_report"] = read_json(frp)
    result["_media_prefix"] = rel(sd)

    # Adaptive iteration log
    adaptive_log_path = os.path.join(sd, "adaptive_iteration_log.json")
    if os.path.isfile(adaptive_log_path):
        try:
            with open(adaptive_log_path, "r", encoding="utf-8") as f:
                result["adaptive_log"] = json.load(f)
        except Exception as _e:
            _logger.debug("artifact read error: %s", _e)

    # Frame pair consistency results (all rounds + verify)
    def _extract_round_num(fname, prefix):
        m = re.search(prefix + r"(\d+)", fname)
        return int(m.group(1)) if m else 999999

    pair_check_results = []
    pair_files = [
        f for f in os.listdir(sd)
        if f.startswith("frame_pair_consistency_") and f.endswith(".json")
    ]
    pair_files.sort(key=lambda f: (
        0 if "round_" in f else 1,
        _extract_round_num(f, "round_"),
        f,
    ))
    for fname in pair_files:
        pdata = read_json(os.path.join(sd, fname))
        if pdata:
            pair_check_results.append(pdata)
    if pair_check_results:
        result["pair_check_results"] = pair_check_results

    # Cross-shot coherence results (all rounds + verify + final)
    coherence_results = []
    coherence_files = [
        f for f in os.listdir(sd)
        if (f.startswith("cross_shot_coherence_") and f.endswith(".json"))
    ]
    coherence_files.sort(key=lambda f: (
        0 if "round_" in f else (1 if "verify" in f else 2),
        _extract_round_num(f, "round_"),
        f,
    ))
    for fname in coherence_files:
        cdata = read_json(os.path.join(sd, fname))
        if cdata:
            coherence_results.append({"file": fname, "data": cdata})
    if coherence_results:
        result["coherence_results"] = coherence_results

    # Adaptive snapshots
    snap_root = os.path.join(sd, "_adaptive_snapshots")
    if os.path.isdir(snap_root):
        snapshots: dict[str, Any] = {}
        for iter_name in sorted(os.listdir(snap_root)):
            iter_dir = os.path.join(snap_root, iter_name)
            if not os.path.isdir(iter_dir) or not iter_name.startswith("iter_"):
                continue
            try:
                iter_num = iter_name.split("_", 1)[1]
            except IndexError:
                continue

            snap: dict[str, Any] = {}

            manifest_path = os.path.join(iter_dir, "manifest.json")
            if os.path.isfile(manifest_path):
                snap["manifest"] = read_json(manifest_path)

            snap_portraits_dir = os.path.join(iter_dir, "character_portraits")
            if os.path.isdir(snap_portraits_dir):
                snap_portraits: dict[str, Any] = {}
                for cname in sorted(os.listdir(snap_portraits_dir)):
                    cdir2 = os.path.join(snap_portraits_dir, cname)
                    if not os.path.isdir(cdir2):
                        continue
                    pdata: dict[str, Any] = {}
                    for view in ("front", "side", "back"):
                        ip = os.path.join(cdir2, f"{view}.png")
                        if os.path.isfile(ip):
                            pdata[view] = rel(ip)
                        snap_cand_dir = os.path.join(cdir2, f"{view}_candidates")
                        if os.path.isdir(snap_cand_dir):
                            cands = [
                                rel(os.path.join(snap_cand_dir, img))
                                for img in sorted(os.listdir(snap_cand_dir))
                                if img.endswith((".png", ".jpg", ".jpeg"))
                                and img.startswith("candidate_")
                            ]
                            if cands:
                                pdata[f"{view}_candidates"] = cands

                    snap_all_ids: dict[int, dict] = {}
                    for view in ("front", "side", "back"):
                        snap_cand_dir = os.path.join(cdir2, f"{view}_candidates")
                        if not os.path.isdir(snap_cand_dir):
                            continue
                        for cf in os.listdir(snap_cand_dir):
                            cm = re.match(r"candidate_(\d+)\.(png|jpe?g)$", cf, flags=re.IGNORECASE)
                            if cm:
                                cidx = int(cm.group(1))
                                snap_all_ids.setdefault(cidx, {})[view] = rel(os.path.join(snap_cand_dir, cf))
                    snap_groups = []
                    for gid in sorted(snap_all_ids.keys()):
                        g = snap_all_ids[gid]
                        if len(g) == 3:
                            snap_groups.append({"idx": gid, "front": g["front"], "side": g["side"], "back": g["back"]})
                    if snap_groups:
                        pdata["portrait_groups"] = snap_groups

                    group_jr = os.path.join(cdir2, "portrait_group_judge_result.json")
                    if os.path.isfile(group_jr):
                        pdata["judge_results"] = {"group": read_json(group_jr)}
                    else:
                        jr_data: dict = {}
                        for view in ("front", "side", "back"):
                            vj = os.path.join(cdir2, f"{view}_judge_result.json")
                            if os.path.isfile(vj):
                                jr_data[view] = read_json(vj)
                        if jr_data:
                            pdata["judge_results"] = jr_data
                    if pdata:
                        snap_portraits[cname] = pdata
                if snap_portraits:
                    snap["portraits"] = snap_portraits

            snap_shots_dir = os.path.join(iter_dir, "shots")
            if os.path.isdir(snap_shots_dir):
                snap_shots: dict[str, Any] = {}
                for sn2 in sorted(os.listdir(snap_shots_dir), key=lambda x: int(x) if x.isdigit() else x):
                    sdir2 = os.path.join(snap_shots_dir, sn2)
                    if not os.path.isdir(sdir2):
                        continue
                    sdata: dict[str, Any] = {}
                    for fname in ("first_frame.png", "last_frame.png"):
                        fp = os.path.join(sdir2, fname)
                        if os.path.isfile(fp):
                            sdata[fname.replace(".png", "")] = rel(fp)
                    for ft_cand in ("first_frame_candidates", "last_frame_candidates"):
                        ft_cand_dir = os.path.join(sdir2, ft_cand)
                        if os.path.isdir(ft_cand_dir):
                            cands = [
                                rel(os.path.join(ft_cand_dir, img))
                                for img in sorted(os.listdir(ft_cand_dir))
                                if img.endswith((".png", ".jpg", ".jpeg"))
                                and img.startswith("candidate_")
                            ]
                            if cands:
                                sdata[ft_cand] = cands
                    vp2 = os.path.join(sdir2, "video.mp4")
                    if os.path.isfile(vp2):
                        sdata["video"] = rel(vp2)
                    vid_cand_dir = os.path.join(sdir2, "video_candidates")
                    if os.path.isdir(vid_cand_dir):
                        vcands = [
                            rel(os.path.join(vid_cand_dir, vf))
                            for vf in sorted(os.listdir(vid_cand_dir))
                            if vf.endswith((".mp4", ".webm"))
                        ]
                        if vcands:
                            sdata["video_candidates"] = vcands
                    jr: dict = {}
                    for jname in ("first_frame_judge_result.json", "last_frame_judge_result.json", "frame_pair_judge_result.json", "video_judge_result.json"):
                        jp = os.path.join(sdir2, jname)
                        if os.path.isfile(jp):
                            jr_key = jname.replace("_judge_result.json", "_judge")
                            jr[jr_key] = read_json(jp)
                    if jr:
                        sdata["judge_results"] = jr
                    if sdata:
                        snap_shots[sn2] = sdata
                if snap_shots:
                    snap["shots"] = snap_shots

            if snap:
                snapshots[iter_num] = snap
        if snapshots:
            result["adaptive_snapshots"] = snapshots

    return result


# ── Adaptive snapshot restore ─────────────────────────────────


class RestoreSnapshotRequest(BaseModel):
    iteration: int


@router.post("/api/tasks/{tid}/subtasks/{sname}/restore-adaptive-snapshot")
async def api_restore_adaptive_snapshot(tid: str, sname: str, req: RestoreSnapshotRequest):
    """将工作区产物恢复到指定自适应迭代快照的版本。

    从 _adaptive_snapshots/iter_{N}/ 读取 manifest，把快照中的
    portraits / frames / videos 文件复制回工作目录，覆盖当前版本。
    """
    sd = get_subtask_working_dir(tid, sname)
    snap_dir = os.path.join(sd, "_adaptive_snapshots", f"iter_{req.iteration}")
    if not os.path.isdir(snap_dir):
        raise HTTPException(404, f"快照 iter_{req.iteration} 不存在")

    manifest_path = os.path.join(snap_dir, "manifest.json")
    manifest = read_json(manifest_path) or {}

    restored: dict[str, list[str]] = {"portraits": [], "frames": [], "videos": []}

    try:
        from dramachain_agent.auto_judger.vlm_client import invalidate_image_cache, invalidate_video_cache
    except ImportError:
        invalidate_image_cache = invalidate_video_cache = lambda _: None

    copy_errors: list[str] = []

    snap_portraits_dir = os.path.join(snap_dir, "character_portraits")
    if os.path.isdir(snap_portraits_dir):
        for cname in os.listdir(snap_portraits_dir):
            snap_cdir = os.path.join(snap_portraits_dir, cname)
            if not os.path.isdir(snap_cdir):
                continue
            dst_cdir = os.path.join(sd, "character_portraits", cname)
            os.makedirs(dst_cdir, exist_ok=True)
            _copied_any = False
            for view in ("front", "side", "back"):
                src = os.path.join(snap_cdir, f"{view}.png")
                if os.path.isfile(src):
                    dst = os.path.join(dst_cdir, f"{view}.png")
                    try:
                        invalidate_image_cache(dst)
                        shutil.copy2(src, dst)
                        _copied_any = True
                    except OSError as e:
                        copy_errors.append(f"portrait {cname}/{view}: {e}")
            for jname in ("portrait_group_judge_result.json",
                          "front_judge_result.json", "side_judge_result.json", "back_judge_result.json"):
                src = os.path.join(snap_cdir, jname)
                if os.path.isfile(src):
                    try:
                        shutil.copy2(src, os.path.join(dst_cdir, jname))
                    except OSError as e:
                        copy_errors.append(f"portrait {cname}/{jname}: {e}")
            if _copied_any:
                restored["portraits"].append(cname)

    snap_shots_dir = os.path.join(snap_dir, "shots")
    if os.path.isdir(snap_shots_dir):
        for shot_name in os.listdir(snap_shots_dir):
            snap_sdir = os.path.join(snap_shots_dir, shot_name)
            if not os.path.isdir(snap_sdir):
                continue
            dst_sdir = os.path.join(sd, "shots", shot_name)
            os.makedirs(dst_sdir, exist_ok=True)

            for frame_name in ("first_frame.png", "last_frame.png"):
                src = os.path.join(snap_sdir, frame_name)
                if os.path.isfile(src):
                    dst = os.path.join(dst_sdir, frame_name)
                    try:
                        invalidate_image_cache(dst)
                        shutil.copy2(src, dst)
                        restored["frames"].append(f"shot_{shot_name}/{frame_name}")
                    except OSError as e:
                        copy_errors.append(f"frame {shot_name}/{frame_name}: {e}")

            for jname in ("first_frame_judge_result.json", "last_frame_judge_result.json",
                          "frame_pair_judge_result.json",
                          "first_frame_selector_output.json", "last_frame_selector_output.json"):
                src = os.path.join(snap_sdir, jname)
                if os.path.isfile(src):
                    try:
                        shutil.copy2(src, os.path.join(dst_sdir, jname))
                    except OSError as e:
                        copy_errors.append(f"judge {shot_name}/{jname}: {e}")

            video_src = os.path.join(snap_sdir, "video.mp4")
            if os.path.isfile(video_src):
                dst = os.path.join(dst_sdir, "video.mp4")
                try:
                    invalidate_video_cache(dst)
                    shutil.copy2(video_src, dst)
                    restored["videos"].append(f"shot_{shot_name}")
                except OSError as e:
                    copy_errors.append(f"video {shot_name}: {e}")

            video_jr = os.path.join(snap_sdir, "video_judge_result.json")
            if os.path.isfile(video_jr):
                try:
                    shutil.copy2(video_jr, os.path.join(dst_sdir, "video_judge_result.json"))
                except OSError as e:
                    copy_errors.append(f"video_judge {shot_name}: {e}")

    total = len(restored["portraits"]) + len(restored["frames"]) + len(restored["videos"])
    if total == 0:
        err_detail = f"快照中无可恢复的产物"
        if copy_errors:
            err_detail += f" (复制错误: {'; '.join(copy_errors[:5])})"
        raise HTTPException(400, err_detail)

    from ..helpers import append_task_log
    msg = (f"[自适应恢复] 已恢复到迭代 #{req.iteration} 快照 "
           f"({len(restored['portraits'])} 角色, {len(restored['frames'])} 帧, {len(restored['videos'])} 视频)")
    if copy_errors:
        msg += f" (部分失败: {len(copy_errors)} 项)"
    append_task_log(tid, msg)

    result = {
        "ok": True,
        "iteration": req.iteration,
        "manifest": manifest,
        "restored": restored,
        "message": f"已恢复到迭代 #{req.iteration} 快照 ({total} 个产物)",
    }
    if copy_errors:
        result["warnings"] = copy_errors
    return result
