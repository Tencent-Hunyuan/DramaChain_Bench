#!/usr/bin/env python3
"""
DramaChain Agent 报告导出工具

用法（RUN_DIR 为一次运行的目录，如 .working_dir/batch_runs/demo_1a2b3c4d/gpt_5_5-nano_banana_2-veo_3_1__sample_001）:
    python -m dramachain_agent.tools.export_report RUN_DIR
    python -m dramachain_agent.tools.export_report RUN_DIR --force
    python -m dramachain_agent.tools.export_report RUN_DIR --assemble-only

功能:
    assemble_report  — 扫描 working_dir，组装结构化 final_report.json（仅本地路径，不上传）。
    upload_report     — 读取已有 final_report.json，遍历 local_path 上传到对象存储，回写 cos_url。
    export_report     — 兼容入口，依次调用 assemble + upload。
"""

import argparse
import base64
import json
import os
import sys
import time
from pathlib import Path

from dramachain_agent.utils.object_storage import StorageDisabledError, get_upload_dir, storage_enabled, upload_file
from dramachain_agent.utils.video_prompt import build_video_generation_prompt, load_working_dir_video_generator_config

_UPLOAD_CACHE_FILENAME = ".upload_cache.json"
_PIPELINE_RUN_STATE_FILENAME = ".pipeline_run_state.json"


def _read_json(path: str):
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _read_text(path: str) -> str:
    if not os.path.exists(path):
        return ""
    with open(path, "r", encoding="utf-8") as f:
        return f.read().strip()


def _shot_requires_last_frame(shot_description) -> bool:
    if not isinstance(shot_description, dict):
        return True
    variation_type = shot_description.get("variation_type")
    if variation_type is None:
        return True
    return str(variation_type).lower() in {"medium", "large"}


# ---------------------------------------------------------------------------
# 高级生成范式（grid2v / keyframe2v / multiref2v / smartref2v）适配
#
# 报告组装/上传原先只针对标准首尾帧（ff2v / flf2v）设计。下面这组 helper
# 把各高级模式落盘的额外产物（合成图 / 宫格切片 / 关键帧 / 关键元素参考图 /
# smartref 继承候选帧）一并纳入报告，命名沿用 web/routes/artifacts.py 的词汇，
# 保证「报告分析」与「实时产物面板」展示一致，且这些媒体能被上传链路覆盖。
# ---------------------------------------------------------------------------

def _load_advanced_mode_config(working_dir: str) -> dict:
    """读取 .temp_config.yaml 判定本子任务的高级视频生成模式。

    与 web/routes/artifacts.py::api_get_artifacts 的判定逻辑保持一致：
    smartref > multiref > composite_grid（互斥，前者优先）。
    """
    multiref_enabled = smartref_enabled = composite_grid_enabled = False
    multi_panel_strategy = None
    force_ff2v_only = False
    tc_path = os.path.join(working_dir, ".temp_config.yaml")
    if os.path.isfile(tc_path):
        try:
            import yaml as _yaml
            with open(tc_path, "r", encoding="utf-8") as f:
                tc = _yaml.safe_load(f) or {}
            force_ff2v_only = bool(tc.get("force_ff2v_only", False))
            sr = tc.get("smartref") or {}
            if isinstance(sr, dict):
                smartref_enabled = bool(sr.get("enabled"))
            mr = tc.get("multiref") or {}
            if isinstance(mr, dict):
                multiref_enabled = bool(mr.get("enabled"))
            cg = tc.get("composite_grid") or {}
            if isinstance(cg, dict):
                # composite_grid 默认 enabled=True；只有显式 enabled=False 才关闭
                composite_grid_enabled = bool(cg.get("enabled", True))
                multi_panel_strategy = cg.get("strategy")
            if smartref_enabled:
                multiref_enabled = False
                composite_grid_enabled = False
            elif multiref_enabled:
                composite_grid_enabled = False
        except Exception:
            pass
    mode = (
        "smartref" if smartref_enabled
        else ("multiref" if multiref_enabled
        else ("grid" if composite_grid_enabled else "standard"))
    )
    return {
        "advanced_video_mode": mode,
        "multiref_enabled": multiref_enabled,
        "smartref_enabled": smartref_enabled,
        "composite_grid_enabled": composite_grid_enabled,
        "multi_panel_strategy": str(multi_panel_strategy) if multi_panel_strategy else None,
        "force_ff2v_only": force_ff2v_only,
    }


def _frame_has_content(frame: dict | None) -> bool:
    """首/尾帧条目是否有实际内容（落定帧或候选图）。无内容则视为冗余空字段。"""
    if not isinstance(frame, dict):
        return False
    return bool(frame.get("local_path")) or bool(frame.get("candidates"))


def _load_visual_refined(shot_dir: str) -> dict | None:
    """读取 shots/<idx>/_visual_refined_motion_descs.json，返回 {cut_idx:int -> desc}。"""
    data = _read_json(os.path.join(shot_dir, "_visual_refined_motion_descs.json"))
    if isinstance(data, dict):
        refined = data.get("refined")
        if isinstance(refined, dict):
            out = {}
            for k, v in refined.items():
                try:
                    out[int(k)] = v
                except (TypeError, ValueError):
                    continue
            return out or None
    return None


def _localize_ref_image_paths(paths, working_dir: str, fallback_dir: str) -> list:
    """把一组参考图路径（绝对/相对/http）转成报告内的媒体引用列表。

    - http(s) → {"url": p}（不上传）
    - 本地存在的文件 → {"local_path": rel}（rel 相对 working_dir，上传链路可覆盖）
    - 不存在 → 跳过
    """
    out: list = []
    for i, p in enumerate(paths or []):
        if not isinstance(p, str) or not p:
            continue
        if _is_http_url(p):
            out.append({"url": p})
            continue
        abs_p = _resolve_existing_path(p, working_dir)
        if abs_p is None:
            continue
        rel = _build_upload_rel_path(abs_p, working_dir, fallback_dir, f"ref_{i}")
        out.append({"local_path": rel})
    return out


def _detect_video_references_local(working_dir: str, video_index: dict | None) -> dict:
    """从 video_candidates/index.json 识别高级模式的视频参考图集合。

    镜像 web/routes/artifacts.py 的识别逻辑（multiref / keyframe2v / grid2v 三态
    及历史兜底），返回需合并到 shot dict 的字段（引用统一用 {local_path} 以便
    上传链路覆盖）。``reference_frames`` 路径相对 working_dir 落盘，故 existence
    检查与 local_path 都以 working_dir 为基准。
    """
    out: dict = {}
    if not isinstance(video_index, dict):
        return out

    mod_rewrite = video_index.get("moderation_rewrite")
    if isinstance(mod_rewrite, dict) and mod_rewrite.get("rewritten"):
        out["video_prompt_moderation_rewrite"] = mod_rewrite

    ref_paths = video_index.get("reference_frames") or []
    ref_labels = video_index.get("reference_labels") or []
    grid_cfg = video_index.get("grid_config") or {}
    is_multiref_shot = bool(video_index.get("multiref"))
    is_keyframe2v_shot = (
        isinstance(grid_cfg, dict) and grid_cfg.get("_strategy") == "keyframe2v"
    )
    is_grid_panel_split = (
        isinstance(grid_cfg, dict) and grid_cfg.get("_strategy") == "grid2v"
    )
    is_grid_single_image = (
        not is_multiref_shot and not is_keyframe2v_shot and not is_grid_panel_split
        and len(ref_paths) == 1 and isinstance(ref_paths[0], str)
        and ref_paths[0].endswith("composite_grid.png")
    )
    is_grid_panel_split_legacy_meta = False
    if (
        not is_multiref_shot and not is_keyframe2v_shot and not is_grid_panel_split
        and not is_grid_single_image and (video_index.get("mode") or "") == "refimg2v"
        and len(ref_paths) >= 2
    ):
        if all(
            isinstance(rp, str)
            and "/grid_panels/panel_" in rp.replace("\\", "/")
            and rp.endswith(".png")
            for rp in ref_paths
        ):
            is_grid_panel_split_legacy_meta = True
    is_grid_route_a = (
        is_grid_panel_split or is_grid_single_image or is_grid_panel_split_legacy_meta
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
        return os.path.basename(rp_rel) if isinstance(rp_rel, str) else ""

    ref_pairs = []
    for i, rp_rel in enumerate(ref_paths):
        if not isinstance(rp_rel, str):
            continue
        abs_p = rp_rel if os.path.isabs(rp_rel) else os.path.join(working_dir, rp_rel)
        if os.path.exists(abs_p):
            local_path = (
                os.path.relpath(abs_p, working_dir).replace(os.sep, "/")
                if os.path.isabs(rp_rel) else rp_rel
            )
            ref_pairs.append({
                "local_path": local_path,
                "label": _label_for(i, rp_rel),
            })

    if is_multiref_shot:
        out["multiref_references"] = ref_pairs
        kids = video_index.get("key_element_ids") or []
        if kids:
            out["key_element_ids"] = kids
    elif is_keyframe2v_shot or is_grid_route_a:
        out["grid_video_references"] = ref_pairs
        out["grid_video_route"] = "keyframe2v" if is_keyframe2v_shot else "grid2v"
    out["video_mode"] = video_index.get("mode") or "refimg2v"
    return out


def _collect_key_elements_local(working_dir: str) -> list | None:
    """收集 key_elements_registry.json（multiref/smartref/grid 的场景/道具参考图集）。

    引用统一用 {local_path}，命名沿用 artifacts.py 的字段（element_id/type/name/
    slugline/description/views/image_prompts），但 image_views 用 {view:{local_path}}
    以便上传链路覆盖（artifacts.py 用 image_urls=web URL，报告侧不同）。
    """
    ker = _read_json(os.path.join(working_dir, "key_elements_registry.json"))
    if not ker:
        return None
    kr_list = ker if isinstance(ker, list) else (
        ker.get("elements", []) if isinstance(ker, dict) else []
    )
    out: list = []
    for el in kr_list:
        if not isinstance(el, dict):
            continue
        view_imgs: dict = {}
        paths_map = el.get("image_paths") or {}
        if isinstance(paths_map, dict):
            for view, rp in paths_map.items():
                if rp and os.path.exists(os.path.join(working_dir, rp)):
                    view_imgs[view] = {"local_path": rp}
        legacy = el.get("image_path")
        if legacy and "front" not in view_imgs and os.path.exists(os.path.join(working_dir, legacy)):
            view_imgs["front"] = {"local_path": legacy}

        raw_prompts = el.get("image_prompts") or {}
        conv_prompts: dict = {}
        if isinstance(raw_prompts, dict):
            for view, pr in raw_prompts.items():
                if not isinstance(pr, dict):
                    continue
                refs = _localize_ref_image_paths(
                    [
                        (r[0] if isinstance(r, (list, tuple)) and r else r)
                        for r in (pr.get("reference_images") or [])
                    ],
                    working_dir,
                    "key_elements/_prompt_references",
                )
                conv_prompts[view] = {
                    "text_prompt": pr.get("text_prompt", ""),
                    "reference_images": refs,
                }
        out.append({
            "element_id": el.get("element_id"),
            "type": el.get("type"),
            "name": el.get("name"),
            "slugline": el.get("slugline"),
            "description": el.get("description"),
            "views": el.get("views") or list(view_imgs.keys()) or ["front"],
            "image_views": view_imgs,
            "image_prompts": conv_prompts,
        })
    return out or None


def _collect_shot_advanced_artifacts(sd: str, rel: str, shot_desc, working_dir: str) -> dict:
    """收集单个 shot 的高级模式产物（合成图/切片/关键帧/各类生成 prompt/继承候选）。

    引用统一用 {local_path}（相对 working_dir），交由 _walk_and_upload 回填 cos_url。
    返回需合并到该 shot 报告 dict 的字段。
    """
    si: dict = {}
    shot_desc = shot_desc if isinstance(shot_desc, dict) else {}

    # ── internal_cuts / composite_grid（grid2v 路线 A）──
    internal_cuts = shot_desc.get("internal_cuts") or []
    if internal_cuts:
        si["internal_cuts"] = internal_cuts
        si["composite_grid_mode"] = True

    cg_path = os.path.join(sd, "composite_grid.png")
    if os.path.exists(cg_path):
        si["composite_grid"] = {"local_path": f"{rel}/composite_grid.png"}
        si["composite_grid_mode"] = True

    panels_dir = os.path.join(sd, "grid_panels")
    if os.path.isdir(panels_dir):
        panel_files = sorted(
            (f for f in os.listdir(panels_dir)
             if f.startswith("panel_") and f.endswith((".png", ".jpg", ".jpeg", ".webp"))),
            key=lambda fn: int(os.path.splitext(fn)[0].split("_")[-1] or 0)
            if os.path.splitext(fn)[0].split("_")[-1].isdigit() else 0,
        )
        if panel_files:
            si["grid_panels"] = [
                {"local_path": f"{rel}/grid_panels/{p}"} for p in panel_files
            ]

    composite_grid_cfg = shot_desc.get("composite_grid_config")
    if composite_grid_cfg:
        si["composite_grid_meta"] = {
            "grid_rows": composite_grid_cfg.get("grid_rows"),
            "grid_cols": composite_grid_cfg.get("grid_cols"),
            "cell_aspect_ratio": composite_grid_cfg.get("cell_aspect_ratio"),
        }

    # ── keyframe2v（路线 B：N 张独立关键帧 + role/position 元数据）──
    grid_cfg = shot_desc.get("grid_config")
    grid_cfg_is_route_b = (
        isinstance(grid_cfg, dict) and grid_cfg.get("_strategy") == "keyframe2v"
    )
    grid_cfg_is_route_a = bool(grid_cfg) and not grid_cfg_is_route_b
    if grid_cfg_is_route_b:
        # 路线 B 取消合成图标志，避免合成图卡片误触发
        si.pop("composite_grid_mode", None)
        si.pop("composite_grid", None)
        si.pop("composite_grid_meta", None)
    if grid_cfg and (grid_cfg_is_route_b or not internal_cuts):
        grid_panels_meta = grid_cfg.get("panels") or []
        panel_entries = []
        for i_panel, panel in enumerate(grid_panels_meta):
            if not isinstance(panel, dict):
                continue
            entry = {
                "shot_idx": panel.get("shot_idx"),
                "frame_type": panel.get("frame_type", "first"),
                "grid_row": panel.get("grid_row"),
                "grid_col": panel.get("grid_col"),
                "cut_idx": panel.get("cut_idx", i_panel),
                "frame": None,
            }
            direct_path = panel.get("panel_path")
            if direct_path:
                abs_path = (
                    direct_path if os.path.isabs(direct_path)
                    else os.path.join(working_dir, direct_path)
                )
                if os.path.exists(abs_path):
                    entry["frame"] = {
                        "local_path": os.path.relpath(abs_path, working_dir).replace(os.sep, "/")
                    }
            elif panel.get("shot_idx") is not None:
                p_shot = panel.get("shot_idx")
                p_ftype = panel.get("frame_type", "first")
                candidate = os.path.join(
                    working_dir, "shots", str(p_shot),
                    f"{'first_frame' if p_ftype == 'first' else 'last_frame'}.png",
                )
                if os.path.exists(candidate):
                    entry["frame"] = {
                        "local_path": os.path.relpath(candidate, working_dir).replace(os.sep, "/")
                    }
            panel_entries.append(entry)
        si["grid_config_mode"] = True
        si["grid2v_strategy"] = "auto" if grid_cfg_is_route_b else "legacy"
        si["grid2v_meta"] = {
            "grid_rows": grid_cfg.get("grid_rows"),
            "grid_cols": grid_cfg.get("grid_cols"),
            "is_keyframe2v": bool(grid_cfg_is_route_b),
            "layout_prompt": grid_cfg.get("layout_prompt"),
            "transition_type": grid_cfg.get("transition_type"),
            "panel_count": len(grid_panels_meta),
        }
        si["grid2v_panels"] = panel_entries
        if grid_cfg_is_route_a and internal_cuts and "internal_cuts" not in si:
            si["internal_cuts"] = internal_cuts

    # ── grid2v · 合成图生成 prompt（composite_grid_prompt.json）──
    cg_prompt = _read_json(os.path.join(sd, "composite_grid_prompt.json"))
    if isinstance(cg_prompt, dict):
        scene_path = cg_prompt.get("scene_image_path")
        scene_ref = None
        if scene_path:
            _loc = _localize_ref_image_paths([scene_path], working_dir, "shots")
            scene_ref = _loc[0] if _loc else None
        si["composite_grid_prompt"] = {
            "text_prompt": cg_prompt.get("text_prompt", ""),
            "reference_images": _localize_ref_image_paths(
                cg_prompt.get("reference_image_paths"), working_dir, f"{rel}/grid_references"
            ),
            "scene_anchor_used": bool(cg_prompt.get("scene_anchor_used")),
            "scene_image": scene_ref,
            "grid_rows": cg_prompt.get("grid_rows"),
            "grid_cols": cg_prompt.get("grid_cols"),
            "n_cuts": cg_prompt.get("n_cuts"),
        }

    # ── keyframe2v · 各 panel 生成 prompt（grid_panels/panel_{idx}_prompt.json）──
    if os.path.isdir(panels_dir):
        panel_prompts = []
        for fn in sorted(f for f in os.listdir(panels_dir) if f.startswith("panel_") and f.endswith("_prompt.json")):
            pp = _read_json(os.path.join(panels_dir, fn))
            if not isinstance(pp, dict):
                continue
            scene_path = pp.get("scene_image_path")
            scene_ref = None
            if scene_path:
                _loc = _localize_ref_image_paths([scene_path], working_dir, "shots")
                scene_ref = _loc[0] if _loc else None
            panel_prompts.append({
                "cut_idx": pp.get("cut_idx"),
                "text_prompt": pp.get("text_prompt", ""),
                "reference_images": _localize_ref_image_paths(
                    pp.get("reference_image_paths"), working_dir, f"{rel}/grid_references"
                ),
                "scene_anchor_used": bool(pp.get("scene_anchor_used")),
                "scene_image": scene_ref,
            })
        if panel_prompts:
            panel_prompts.sort(
                key=lambda d: d.get("cut_idx") if isinstance(d.get("cut_idx"), int) else 999
            )
            si["panel_prompts"] = panel_prompts

    # ── smartref · 继承候选帧（inherit_candidates/seg_*.png + 决策 json）──
    inherit_dir = os.path.join(sd, "inherit_candidates")
    if os.path.isdir(inherit_dir):
        segs = sorted(
            f for f in os.listdir(inherit_dir)
            if f.startswith("seg_") and f.endswith((".png", ".jpg", ".jpeg"))
        )
        if segs:
            si["inherit_candidates"] = [
                {"local_path": f"{rel}/inherit_candidates/{f}"} for f in segs
            ]
        choice = _read_json(os.path.join(inherit_dir, "_continuation_choice.json"))
        if choice:
            si["continuation_choice"] = choice

    return si


def _build_actual_video_prompt(
    shot_description: dict | None,
    video_generator_cfg: dict | None,
    video_index: dict | None,
    style: str = "",
    *,
    mode: str = "standard",
    shot_dir: str | None = None,
    reference_labels: list | None = None,
    characters: list | None = None,
    grid_refs_present: bool = False,
) -> str:
    if not isinstance(shot_description, dict):
        return ""

    # ── multiref / smartref：refimg2v + anchored prompt（与 pipeline 实际下发一致）──
    if mode in ("multiref", "smartref"):
        try:
            from dramachain_agent.utils.multiref_video_prompt import build_multiref_video_prompt_for_display
            return build_multiref_video_prompt_for_display(
                shot_desc_data=shot_description,
                reference_labels=reference_labels or [],
                style_text=style,
                characters=characters,
            )
        except Exception:
            pass  # 缺 web 依赖时回退标准 builder

    # ── grid2v / keyframe2v：Storyboard 多关键帧 prompt ──
    if grid_refs_present and shot_description.get("internal_cuts"):
        try:
            from dramachain_agent.utils.grid_video_prompt import (
                build_grid_video_prompt_for_display,
                coerce_duration_seconds,
            )
            total = None
            if isinstance(video_index, dict):
                total = coerce_duration_seconds(video_index.get("actual_duration"))
            if total is None and isinstance(video_generator_cfg, dict):
                ip = video_generator_cfg.get("inference_params") or {}
                total = (
                    coerce_duration_seconds(ip.get("duration_seconds"))
                    or coerce_duration_seconds(ip.get("duration"))
                )
            refined = _load_visual_refined(shot_dir) if shot_dir else None
            return build_grid_video_prompt_for_display(
                shot_desc_data=shot_description,
                is_multi_keyframe=True,
                total_duration=total,
                style_text=style,
                refined_motion_descs=refined,
                characters=characters,
            )
        except Exception:
            pass

    # ── 标准 ff2v / flf2v ──
    motion_desc = shot_description.get("motion_desc", "")
    audio_desc = shot_description.get("audio_desc", "")

    if not motion_desc and not audio_desc:
        return ""

    effective_video_cfg = video_generator_cfg if isinstance(video_generator_cfg, dict) else {}
    effective_video_index = video_index if isinstance(video_index, dict) else {}

    inference_params = effective_video_cfg.get("inference_params")
    if not isinstance(inference_params, dict):
        inference_params = effective_video_index.get("video_params")
    if not isinstance(inference_params, dict):
        inference_params = {}

    video_mode = effective_video_index.get("mode")
    if not isinstance(video_mode, str) or not video_mode.strip():
        video_mode = "flf2v" if _shot_requires_last_frame(shot_description) else "ff2v"

    return build_video_generation_prompt(
        motion_desc=motion_desc,
        audio_desc=audio_desc,
        video_generator_ref=effective_video_cfg.get("class_path"),
        inference_params=inference_params,
        mode=video_mode,
        style=style,
    )


def _upload_if_exists(filepath: str, dir_name: str, filename: str, cache: dict, force: bool) -> str | None:
    if not os.path.exists(filepath):
        return None
    cache_key = os.path.abspath(filepath)

    if not force and cache_key in cache:
        cached = cache[cache_key]
        if isinstance(cached, dict):
            stat = os.stat(filepath)
            if stat.st_mtime_ns == cached.get("mtime_ns") and stat.st_size == cached.get("size"):
                return cached["url"]
        elif isinstance(cached, str):
            pass
        else:
            pass

    stat = os.stat(filepath)
    url = upload_file(filepath, dir_name, filename)
    cache[cache_key] = {"url": url, "mtime_ns": stat.st_mtime_ns, "size": stat.st_size}
    return url


def _is_http_url(value: str) -> bool:
    return isinstance(value, str) and value.startswith(("http://", "https://"))


def _resolve_existing_path(path_value: str, working_dir: str) -> str | None:
    if not isinstance(path_value, str) or not path_value:
        return None

    expanded = os.path.expanduser(path_value)
    candidates: list[str] = []
    if os.path.isabs(expanded):
        candidates.append(os.path.normpath(expanded))
    else:
        candidates.append(os.path.normpath(os.path.abspath(expanded)))
        candidates.append(os.path.normpath(os.path.join(working_dir, expanded)))

    seen: set[str] = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        if os.path.exists(candidate):
            return candidate
    return None


def _build_upload_rel_path(abs_path: str, working_dir: str, fallback_dir: str, fallback_name: str) -> str:
    try:
        if os.path.commonpath([working_dir, abs_path]) == working_dir:
            return os.path.relpath(abs_path, working_dir).replace(os.sep, "/")
    except ValueError:
        pass

    ext = os.path.splitext(abs_path)[1].lower()
    return f"{fallback_dir}/{fallback_name}{ext}"


def _materialize_selector_output_local(
    selector_output: dict | None,
    working_dir: str,
    rel_root: str,
    frame_type: str,
):
    """Collect selector output with local_path references (no upload)."""
    if not isinstance(selector_output, dict):
        return selector_output

    selector_report = dict(selector_output)
    pairs = selector_report.get("reference_image_path_and_text_pairs")
    if not isinstance(pairs, list):
        return selector_report

    normalized_pairs = []
    for idx, pair in enumerate(pairs):
        if not isinstance(pair, (list, tuple)) or len(pair) < 2:
            normalized_pairs.append(pair)
            continue

        path_value = pair[0]
        if _is_http_url(path_value):
            normalized_pairs.append(list(pair))
            continue

        abs_path = _resolve_existing_path(path_value, working_dir)
        if abs_path is None:
            normalized_pairs.append(list(pair))
            continue

        rel_path = _build_upload_rel_path(
            abs_path, working_dir,
            f"{rel_root}/{frame_type}_selector_references",
            f"reference_{idx}",
        )
        pair_with_path = list(pair)
        pair_with_path[0] = rel_path
        normalized_pairs.append(pair_with_path)

    selector_report["reference_image_path_and_text_pairs"] = normalized_pairs
    selector_report.pop("reference_image_source_path_and_text_pairs", None)
    return selector_report


def _materialize_selector_output(
    selector_output: dict | None,
    working_dir: str,
    rel_root: str,
    frame_type: str,
    upload,
    errors: list[str],
):
    if not isinstance(selector_output, dict):
        return selector_output

    selector_report = dict(selector_output)
    pairs = selector_report.get("reference_image_path_and_text_pairs")
    if not isinstance(pairs, list):
        return selector_report

    normalized_pairs = []
    for idx, pair in enumerate(pairs):
        if not isinstance(pair, (list, tuple)) or len(pair) < 2:
            normalized_pairs.append(pair)
            continue

        path_value = pair[0]
        if _is_http_url(path_value):
            normalized_pairs.append(list(pair))
            continue

        abs_path = _resolve_existing_path(path_value, working_dir)
        if abs_path is None:
            normalized_pairs.append(list(pair))
            errors.append(
                f"{rel_root}/{frame_type}_selector_output.json reference_image[{idx}] 路径不存在或不可访问"
            )
            continue

        rel_path = _build_upload_rel_path(
            abs_path,
            working_dir,
            f"{rel_root}/{frame_type}_selector_references",
            f"reference_{idx}",
        )
        url = upload(abs_path, rel_path)
        pair_with_url = list(pair)
        if url:
            pair_with_url[0] = url
        normalized_pairs.append(pair_with_url)

    selector_report["reference_image_path_and_text_pairs"] = normalized_pairs
    selector_report["reference_image_url_and_text_pairs"] = [list(pair) if isinstance(pair, (list, tuple)) else pair for pair in normalized_pairs]
    selector_report.pop("reference_image_source_path_and_text_pairs", None)
    return selector_report


def _load_upload_cache(working_dir: str, report_path: str, force: bool) -> dict:
    if force:
        return {}

    cache_path = os.path.join(working_dir, _UPLOAD_CACHE_FILENAME)
    cache = _read_json(cache_path)
    if isinstance(cache, dict):
        print(f"载入缓存文件 {_UPLOAD_CACHE_FILENAME}，{len(cache)} 个文件已上传，将跳过。")
        return cache

    existing_report = _read_json(report_path)
    legacy_cache = existing_report.get("_upload_cache") if isinstance(existing_report, dict) else None
    if isinstance(legacy_cache, dict):
        print(f"载入 final_report.json 中的旧缓存，{len(legacy_cache)} 个文件已上传，将迁移到 {_UPLOAD_CACHE_FILENAME}。")
        return legacy_cache

    return {}


def _collect_adaptive_snapshots_local(working_dir: str) -> list[dict] | None:
    """Scan _adaptive_snapshots/, collect local_path references (no upload)."""
    snap_root = os.path.join(working_dir, "_adaptive_snapshots")
    if not os.path.isdir(snap_root):
        return None

    snap_entries = sorted(
        (d for d in os.listdir(snap_root) if d.startswith("iter_") and os.path.isdir(os.path.join(snap_root, d))),
        key=lambda d: int(d.split("_", 1)[1]) if d.split("_", 1)[1].isdigit() else 0,
    )
    if not snap_entries:
        return None

    snapshots: list[dict] = []
    for iter_name in snap_entries:
        iter_dir = os.path.join(snap_root, iter_name)
        manifest = _read_json(os.path.join(iter_dir, "manifest.json"))
        if not manifest:
            continue

        snap_rel = f"_adaptive_snapshots/{iter_name}"
        snap: dict = {"manifest": manifest, "portraits": {}, "shots": {}}

        portraits_dir = os.path.join(iter_dir, "character_portraits")
        if os.path.isdir(portraits_dir):
            for cname in sorted(os.listdir(portraits_dir)):
                cdir = os.path.join(portraits_dir, cname)
                if not os.path.isdir(cdir):
                    continue
                pdata: dict = {"views": {}, "judge_results": {}, "candidates": {}}
                for view in ("front", "side", "back"):
                    img = os.path.join(cdir, f"{view}.png")
                    if os.path.isfile(img):
                        pdata["views"][view] = f"{snap_rel}/character_portraits/{cname}/{view}.png"
                    jr = _read_json(os.path.join(cdir, f"{view}_judge_result.json"))
                    if jr:
                        pdata["judge_results"][view] = jr
                    cand_dir = os.path.join(cdir, f"{view}_candidates")
                    if os.path.isdir(cand_dir):
                        cands = []
                        for cf in sorted(os.listdir(cand_dir)):
                            if cf.endswith((".png", ".jpg", ".jpeg")):
                                cands.append(f"{snap_rel}/character_portraits/{cname}/{view}_candidates/{cf}")
                        if cands:
                            pdata["candidates"][view] = cands
                group_jr = _read_json(os.path.join(cdir, "portrait_group_judge_result.json"))
                if group_jr:
                    pdata["judge_results"]["group"] = group_jr
                if any(v for v in pdata.values() if v):
                    snap["portraits"][cname] = pdata

        shots_dir = os.path.join(iter_dir, "shots")
        if os.path.isdir(shots_dir):
            for sname in sorted(os.listdir(shots_dir), key=lambda x: int(x) if x.isdigit() else 0):
                sdir = os.path.join(shots_dir, sname)
                if not os.path.isdir(sdir):
                    continue
                sdata: dict = {"frames": {}, "video": None, "judge_results": {}, "candidates": {}}
                for ft in ("first_frame", "last_frame"):
                    img = os.path.join(sdir, f"{ft}.png")
                    if os.path.isfile(img):
                        sdata["frames"][ft] = f"{snap_rel}/shots/{sname}/{ft}.png"
                    cand_dir = os.path.join(sdir, f"{ft}_candidates")
                    if os.path.isdir(cand_dir):
                        cands = []
                        for cf in sorted(os.listdir(cand_dir)):
                            if cf.endswith((".png", ".jpg", ".jpeg")):
                                cands.append(f"{snap_rel}/shots/{sname}/{ft}_candidates/{cf}")
                        if cands:
                            sdata["candidates"][ft] = cands
                vid = os.path.join(sdir, "video.mp4")
                if os.path.isfile(vid):
                    sdata["video"] = f"{snap_rel}/shots/{sname}/video.mp4"
                vid_cand_dir = os.path.join(sdir, "video_candidates")
                if os.path.isdir(vid_cand_dir):
                    vcands = []
                    for vf in sorted(os.listdir(vid_cand_dir)):
                        if vf.endswith(".mp4"):
                            vcands.append(f"{snap_rel}/shots/{sname}/video_candidates/{vf}")
                    if vcands:
                        sdata["candidates"]["video"] = vcands
                for jr_name in ("first_frame_judge_result.json", "last_frame_judge_result.json",
                                "frame_pair_judge_result.json", "video_judge_result.json"):
                    jr = _read_json(os.path.join(sdir, jr_name))
                    if jr:
                        sdata["judge_results"][jr_name.replace("_judge_result.json", "")] = jr
                if any(v for v in sdata.values() if v):
                    snap["shots"][sname] = sdata

        if not snap["portraits"]:
            del snap["portraits"]
        if not snap["shots"]:
            del snap["shots"]
        snapshots.append(snap)
        print(f"  #{manifest.get('iteration', '?')} ({manifest.get('stage', '?')})")

    return snapshots if snapshots else None


def _collect_adaptive_snapshots(working_dir: str, upload_fn, errors: list[str]) -> list[dict] | None:
    """Scan _adaptive_snapshots/, upload all media, return structured snapshot list."""
    snap_root = os.path.join(working_dir, "_adaptive_snapshots")
    if not os.path.isdir(snap_root):
        return None

    snap_entries = sorted(
        (d for d in os.listdir(snap_root) if d.startswith("iter_") and os.path.isdir(os.path.join(snap_root, d))),
        key=lambda d: int(d.split("_", 1)[1]) if d.split("_", 1)[1].isdigit() else 0,
    )
    if not snap_entries:
        return None

    snapshots: list[dict] = []
    for iter_name in snap_entries:
        iter_dir = os.path.join(snap_root, iter_name)
        manifest = _read_json(os.path.join(iter_dir, "manifest.json"))
        if not manifest:
            continue

        snap_rel = f"_adaptive_snapshots/{iter_name}"
        snap: dict = {"manifest": manifest, "portraits": {}, "shots": {}}

        portraits_dir = os.path.join(iter_dir, "character_portraits")
        if os.path.isdir(portraits_dir):
            for cname in sorted(os.listdir(portraits_dir)):
                cdir = os.path.join(portraits_dir, cname)
                if not os.path.isdir(cdir):
                    continue
                pdata: dict = {"views": {}, "judge_results": {}, "candidates": {}}
                for view in ("front", "side", "back"):
                    img = os.path.join(cdir, f"{view}.png")
                    if os.path.isfile(img):
                        pdata["views"][view] = upload_fn(img, f"{snap_rel}/character_portraits/{cname}/{view}.png")
                    jr = _read_json(os.path.join(cdir, f"{view}_judge_result.json"))
                    if jr:
                        pdata["judge_results"][view] = jr
                    cand_dir = os.path.join(cdir, f"{view}_candidates")
                    if os.path.isdir(cand_dir):
                        cands = []
                        for cf in sorted(os.listdir(cand_dir)):
                            if cf.endswith((".png", ".jpg", ".jpeg")):
                                url = upload_fn(os.path.join(cand_dir, cf),
                                                f"{snap_rel}/character_portraits/{cname}/{view}_candidates/{cf}")
                                if url:
                                    cands.append(url)
                        if cands:
                            pdata["candidates"][view] = cands
                group_jr = _read_json(os.path.join(cdir, "portrait_group_judge_result.json"))
                if group_jr:
                    pdata["judge_results"]["group"] = group_jr
                if any(v for v in pdata.values() if v):
                    snap["portraits"][cname] = pdata

        shots_dir = os.path.join(iter_dir, "shots")
        if os.path.isdir(shots_dir):
            for sname in sorted(os.listdir(shots_dir), key=lambda x: int(x) if x.isdigit() else 0):
                sdir = os.path.join(shots_dir, sname)
                if not os.path.isdir(sdir):
                    continue
                sdata: dict = {"frames": {}, "video": None, "judge_results": {}, "candidates": {}}
                for ft in ("first_frame", "last_frame"):
                    img = os.path.join(sdir, f"{ft}.png")
                    if os.path.isfile(img):
                        sdata["frames"][ft] = upload_fn(img, f"{snap_rel}/shots/{sname}/{ft}.png")
                    cand_dir = os.path.join(sdir, f"{ft}_candidates")
                    if os.path.isdir(cand_dir):
                        cands = []
                        for cf in sorted(os.listdir(cand_dir)):
                            if cf.endswith((".png", ".jpg", ".jpeg")):
                                url = upload_fn(os.path.join(cand_dir, cf),
                                                f"{snap_rel}/shots/{sname}/{ft}_candidates/{cf}")
                                if url:
                                    cands.append(url)
                        if cands:
                            sdata["candidates"][ft] = cands
                vid = os.path.join(sdir, "video.mp4")
                if os.path.isfile(vid):
                    sdata["video"] = upload_fn(vid, f"{snap_rel}/shots/{sname}/video.mp4")
                vid_cand_dir = os.path.join(sdir, "video_candidates")
                if os.path.isdir(vid_cand_dir):
                    vcands = []
                    for vf in sorted(os.listdir(vid_cand_dir)):
                        if vf.endswith(".mp4"):
                            url = upload_fn(os.path.join(vid_cand_dir, vf),
                                            f"{snap_rel}/shots/{sname}/video_candidates/{vf}")
                            if url:
                                vcands.append(url)
                    if vcands:
                        sdata["candidates"]["video"] = vcands
                for jr_name in ("first_frame_judge_result.json", "last_frame_judge_result.json",
                                "frame_pair_judge_result.json", "video_judge_result.json"):
                    jr = _read_json(os.path.join(sdir, jr_name))
                    if jr:
                        sdata["judge_results"][jr_name.replace("_judge_result.json", "")] = jr
                if any(v for v in sdata.values() if v):
                    snap["shots"][sname] = sdata

        if not snap["portraits"]:
            del snap["portraits"]
        if not snap["shots"]:
            del snap["shots"]
        snapshots.append(snap)
        print(f"  #{manifest.get('iteration', '?')} ({manifest.get('stage', '?')})")

    return snapshots if snapshots else None


def _upload_edit_history_assets(working_dir: str, characters: list, shot_indices: list,
                                upload_fn):
    """Upload media files referenced in edit_history.json entries."""
    for char in characters:
        idx = char.get("idx", 0)
        name = char.get("name", f"char_{idx}")
        portraits_dir = os.path.join(working_dir, "character_portraits")
        char_dirs = [d for d in os.listdir(portraits_dir) if d.startswith(f"{idx}_")] if os.path.isdir(portraits_dir) else []
        if not char_dirs:
            continue
        char_dir = os.path.join(portraits_dir, char_dirs[0])
        eh = _read_json(os.path.join(char_dir, "edit_history.json"))
        if not isinstance(eh, dict):
            continue
        for entry in eh.get("entries", []):
            for rp in entry.get("result_paths", []):
                if isinstance(rp, str) and not rp.startswith("http"):
                    abs_path = os.path.join(working_dir, rp) if not os.path.isabs(rp) else rp
                    if os.path.isfile(abs_path):
                        rel_path = os.path.relpath(abs_path, working_dir).replace(os.sep, "/")
                        upload_fn(abs_path, rel_path)

    for shot_idx in shot_indices:
        sd = os.path.join(working_dir, "shots", str(shot_idx))
        eh = _read_json(os.path.join(sd, "edit_history.json"))
        if not isinstance(eh, dict):
            continue
        for entry in eh.get("entries", []):
            for rp in entry.get("result_paths", []):
                if isinstance(rp, str) and not rp.startswith("http"):
                    abs_path = os.path.join(working_dir, rp) if not os.path.isabs(rp) else rp
                    if os.path.isfile(abs_path):
                        rel_path = os.path.relpath(abs_path, working_dir).replace(os.sep, "/")
                        upload_fn(abs_path, rel_path)


# ---------------------------------------------------------------------------
# assemble_report — 仅本地组装，不上传
# ---------------------------------------------------------------------------

def assemble_report(working_dir: str) -> str:
    """扫描 working_dir 生成 final_report.json（仅本地路径），不连接对象存储。

    Returns:
        report_path — final_report.json 的绝对路径。
    """
    working_dir = os.path.abspath(working_dir)
    subtask_name = os.path.basename(working_dir)
    batch_name = os.path.basename(os.path.dirname(working_dir))
    task_id = f"{batch_name}/{subtask_name}" if batch_name else subtask_name

    report_path = os.path.join(working_dir, "final_report.json")

    def _local(filepath: str, rel_path: str) -> str | None:
        """Return rel_path if local file exists, else None."""
        if os.path.exists(filepath):
            return rel_path
        return None

    # --- 1. Meta ---
    print("=== 收集元信息 ===")
    meta = {
        "task_id": task_id,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "script": _read_text(os.path.join(working_dir, "script.txt")),
        "style": _read_text(os.path.join(working_dir, "style.txt")),
        "user_requirement": _read_text(os.path.join(working_dir, "user_requirement.txt")),
    }

    _sc = _read_json(os.path.join(working_dir, "_subtask_config.json"))
    script_id = (_sc or {}).get("script_id", "")
    if script_id:
        meta["script_id"] = script_id
    dataset = _read_json(os.path.join(working_dir, "script_dataset.json"))
    if not isinstance(dataset, list):
        parent_ds = os.path.join(os.path.dirname(os.path.abspath(working_dir)), "script_dataset.json")
        dataset = _read_json(parent_ds)
    if isinstance(dataset, list) and script_id:
        for ds_entry in dataset:
            if ds_entry.get("id") == script_id:
                for k in ("script_name", "category1", "category2", "category3", "tags"):
                    v = ds_entry.get(k)
                    if v:
                        meta[k] = v
                break

    run_state = _read_json(os.path.join(working_dir, _PIPELINE_RUN_STATE_FILENAME))
    if isinstance(run_state, dict):
        for key in ("requested_stop_stage", "completed_stage", "stopped_early"):
            if key in run_state:
                meta[key] = run_state.get(key)
    is_frames_stage = (
        meta.get("completed_stage") == "frames" and bool(meta.get("stopped_early"))
    )
    skip_intermediate_camera_assets = is_frames_stage

    # --- 1b. Advanced video generation mode (grid2v / keyframe2v / multiref / smartref) ---
    adv = _load_advanced_mode_config(working_dir)
    advanced_video_mode = adv["advanced_video_mode"]
    is_bundle_mode = advanced_video_mode in ("multiref", "smartref")
    meta["advanced_video_mode"] = advanced_video_mode
    meta["multiref_enabled"] = adv["multiref_enabled"]
    meta["smartref_enabled"] = adv["smartref_enabled"]
    meta["composite_grid_enabled"] = adv["composite_grid_enabled"]
    meta["force_ff2v_only"] = adv["force_ff2v_only"]
    if adv["multi_panel_strategy"]:
        meta["multi_panel_strategy"] = adv["multi_panel_strategy"]
    print(f"  高级生成模式: {advanced_video_mode}"
          + (f" / {adv['multi_panel_strategy']}" if adv['multi_panel_strategy'] else ""))

    # --- 2. Characters ---
    print("=== 收集角色肖像 ===")
    characters_raw = _read_json(os.path.join(working_dir, "characters.json")) or []
    characters = []
    portraits_dir = os.path.join(working_dir, "character_portraits")

    for char in characters_raw:
        idx = char["idx"]
        name = char.get("identifier_in_scene", f"char_{idx}")
        char_dirs = [d for d in os.listdir(portraits_dir) if d.startswith(f"{idx}_")] if os.path.isdir(portraits_dir) else []
        char_dir_name = char_dirs[0] if char_dirs else f"{idx}_{name}"
        char_dir = os.path.join(portraits_dir, char_dir_name)

        portraits = {}
        for view in ("front", "side", "back"):
            default_path = os.path.join(char_dir, f"{view}.png")
            local_path = _local(default_path, f"character_portraits/{char_dir_name}/{view}.png")
            candidates = []
            cand_dir = os.path.join(char_dir, f"{view}_candidates")
            if os.path.isdir(cand_dir):
                for cf in sorted(os.listdir(cand_dir)):
                    if cf.endswith((".png", ".jpg", ".jpeg")):
                        rel = f"character_portraits/{char_dir_name}/{view}_candidates/{cf}"
                        if os.path.exists(os.path.join(cand_dir, cf)):
                            candidates.append({"local_path": rel})
            selected = 0
            if os.path.exists(default_path) and candidates:
                import filecmp
                for ci, cand_path_local in enumerate(
                    os.path.join(cand_dir, cf)
                    for cf in sorted(os.listdir(cand_dir))
                    if cf.endswith((".png", ".jpg", ".jpeg"))
                ):
                    if os.path.exists(cand_path_local) and filecmp.cmp(default_path, cand_path_local, shallow=False):
                        selected = ci
                        break
            portraits[view] = {"local_path": local_path, "candidates": candidates, "selected_index": selected}

        char_judge_results = {}
        group_jr = _read_json(os.path.join(char_dir, "portrait_group_judge_result.json"))
        if group_jr:
            char_judge_results["group"] = group_jr
        for view in ("front", "side", "back"):
            view_jr = _read_json(os.path.join(char_dir, f"{view}_judge_result.json"))
            if view_jr:
                char_judge_results[view] = view_jr
        char_edit_history = _read_json(os.path.join(char_dir, "edit_history.json"))

        characters.append({
            "idx": idx,
            "name": name,
            "static_features": char.get("static_features", ""),
            "dynamic_features": char.get("dynamic_features", ""),
            "is_visible": char.get("is_visible", True),
            "portraits": portraits,
            "judge_results": char_judge_results if char_judge_results else None,
            "edit_history": char_edit_history,
        })

    # --- 3. Storyboard / Camera Tree ---
    print("=== 收集分镜与摄像机树 ===")
    storyboard = _read_json(os.path.join(working_dir, "storyboard.json")) or []
    camera_tree = _read_json(os.path.join(working_dir, "camera_tree.json")) or []

    # --- 4. Shots ---
    print("=== 收集分镜资产 ===")
    shots_dir = os.path.join(working_dir, "shots")
    shot_indices = sorted(int(d) for d in os.listdir(shots_dir) if d.isdigit()) if os.path.isdir(shots_dir) else []

    video_selection = _read_json(os.path.join(working_dir, "selection.json")) or {}
    frame_selection = _read_json(os.path.join(working_dir, "frame_selection.json")) or {}
    video_generator_cfg = load_working_dir_video_generator_config(working_dir)

    shots = []
    for shot_idx in shot_indices:
        sd = os.path.join(shots_dir, str(shot_idx))
        rel = f"shots/{shot_idx}"
        sk = str(shot_idx)

        shot_desc = _read_json(os.path.join(sd, "shot_description.json"))
        _sdesc = shot_desc if isinstance(shot_desc, dict) else {}

        # 首尾帧字段仅在标准首尾帧范式下有意义，按模式决定是否输出（避免冗余空字段）：
        #   - multiref / smartref：整个 frames 阶段被跳过，无首尾帧概念；
        #   - grid2v / keyframe2v（含 internal_cuts 或已生成合成图/切片）：由合成图 /
        #     关键帧承载，first_frame.png 仅是镜像别名，报告改用 composite_grid /
        #     grid_panels 表达，不再冗余输出 first_frame / last_frame；
        #   - 标准范式：输出 first_frame；仅 medium/large（或 frames 阶段停止）输出 last_frame。
        shot_has_grid = bool(_sdesc.get("internal_cuts")) \
            or os.path.exists(os.path.join(sd, "composite_grid.png")) \
            or bool(_sdesc.get("grid_config"))
        emit_standard_frames = (not is_bundle_mode) and (not shot_has_grid)
        requires_last_frame = (
            emit_standard_frames
            and (is_frames_stage or _shot_requires_last_frame(shot_desc))
        )

        fs = frame_selection.get(sk, {})

        def _process_frame_local(frame_type: str) -> dict:
            lp = _local(os.path.join(sd, f"{frame_type}.png"), f"{rel}/{frame_type}.png")
            selector = _materialize_selector_output_local(
                _read_json(os.path.join(sd, f"{frame_type}_selector_output.json")),
                working_dir, rel, frame_type,
            )
            candidates = []
            cand_dir = os.path.join(sd, f"{frame_type}_candidates")
            if os.path.isdir(cand_dir):
                for cf in sorted(os.listdir(cand_dir)):
                    if cf.endswith((".png", ".jpg", ".jpeg")):
                        candidates.append({"local_path": f"{rel}/{frame_type}_candidates/{cf}"})
            selected = fs.get(frame_type, 0) if isinstance(fs, dict) else 0
            return {"local_path": lp, "selector_output": selector, "candidates": candidates, "selected_index": selected}

        first_frame = _process_frame_local("first_frame") if emit_standard_frames else None
        last_frame = _process_frame_local("last_frame") if requires_last_frame else None

        video_index = _read_json(os.path.join(sd, "video_candidates", "index.json"))

        # 高级模式视频参考图集合（multiref / grid2v / keyframe2v）
        video_refs = _detect_video_references_local(working_dir, video_index)
        _ref_labels = [
            r.get("label", "")
            for r in (video_refs.get("multiref_references") or [])
            if isinstance(r, dict)
        ]
        _grid_refs_present = bool(video_refs.get("grid_video_references"))

        actual_video_prompt = _build_actual_video_prompt(
            shot_description=shot_desc, video_generator_cfg=video_generator_cfg, video_index=video_index,
            style=meta.get("style", ""),
            mode=advanced_video_mode, shot_dir=sd,
            reference_labels=_ref_labels, characters=characters_raw,
            grid_refs_present=_grid_refs_present,
        )
        video_local = _local(os.path.join(sd, "video.mp4"), f"{rel}/video.mp4")
        video_candidates = []
        vc_dir = os.path.join(sd, "video_candidates")
        if os.path.isdir(vc_dir):
            for vf in sorted(os.listdir(vc_dir)):
                if vf.endswith(".mp4"):
                    video_candidates.append({"local_path": f"{rel}/video_candidates/{vf}"})

        video_selected = video_selection.get(sk, video_selection.get(shot_idx, 0))

        transition_local = None
        new_cam_local = None
        if not skip_intermediate_camera_assets:
            for tf in os.listdir(sd) if os.path.isdir(sd) else []:
                if tf.startswith("transition_video_") and tf.endswith(".mp4"):
                    transition_local = f"{rel}/{tf}"
                    break
            for nf in os.listdir(sd) if os.path.isdir(sd) else []:
                if nf.startswith("new_camera_") and nf.endswith(".png"):
                    new_cam_local = f"{rel}/{nf}"
                    break

        judge_results = {}
        for jr_name in ("frame_pair_judge_result.json",
                        "first_frame_judge_result.json",
                        "last_frame_judge_result.json",
                        "video_judge_result.json"):
            jr_path = os.path.join(sd, jr_name)
            jr_data = _read_json(jr_path)
            if jr_data:
                judge_results[jr_name.replace("_judge_result.json", "")] = jr_data

        shot_edit_history = _read_json(os.path.join(sd, "edit_history.json"))

        # 仅输出有内容的字段，避免空 first_frame/last_frame、null transition/judge 等
        # 冗余字段污染报告（不同生成范式只保留各自相关字段）。
        shot_entry = {
            "idx": shot_idx,
            "shot_description": shot_desc,
            "video": {
                "local_path": video_local,
                "index": video_index,
                "candidates": video_candidates,
                "selected_index": video_selected,
                "actual_prompt": actual_video_prompt,
            },
        }
        if _frame_has_content(first_frame):
            shot_entry["first_frame"] = first_frame
        if _frame_has_content(last_frame):
            shot_entry["last_frame"] = last_frame
        if transition_local:
            shot_entry["transition_video_local_path"] = transition_local
        if new_cam_local:
            shot_entry["new_camera_image_local_path"] = new_cam_local
        if judge_results:
            shot_entry["judge_results"] = judge_results
        if shot_edit_history:
            shot_entry["edit_history"] = shot_edit_history

        # 合并高级模式视频参考图字段（multiref_references / grid_video_references /
        # grid_video_route / key_element_ids / video_mode / moderation_rewrite）。
        shot_entry.update(video_refs)
        # 合并高级模式 shot 级产物（合成图 / 切片 / 关键帧 / 各类生成 prompt / 继承候选）。
        shot_entry.update(_collect_shot_advanced_artifacts(sd, rel, shot_desc, working_dir))

        shots.append(shot_entry)

    # --- 5. Final Video ---
    print("=== 收集最终视频 ===")
    final_video_local = _local(os.path.join(working_dir, "final_video.mp4"), "final_video.mp4")
    final_video_report = _read_json(os.path.join(working_dir, "final_video_report.json"))

    # --- 5.5. Metrics ---
    print("=== 收集耗时与 Token 统计 ===")
    metrics_data = _read_json(os.path.join(working_dir, "_metrics.json"))
    metrics_summary = None
    if isinstance(metrics_data, dict) and metrics_data.get("stages"):
        stages = metrics_data["stages"]
        # Prefer pipeline wall-clock time from run state over sum of stages.
        # For branch tasks that inherited shared-stage metrics, also add the
        # shared pipeline's wall-clock time so the total reflects both phases.
        total_elapsed = None
        _run_state = _read_json(os.path.join(working_dir, ".pipeline_run_state.json"))
        if isinstance(_run_state, dict) and _run_state.get("started_at") and _run_state.get("ended_at"):
            try:
                from datetime import datetime as _dt
                _t0 = _dt.strptime(_run_state["started_at"], "%Y-%m-%d %H:%M:%S")
                _t1 = _dt.strptime(_run_state["ended_at"], "%Y-%m-%d %H:%M:%S")
                branch_elapsed = max(0, (_t1 - _t0).total_seconds())
                shared_elapsed = 0
                if isinstance(metrics_data, dict):
                    shared_elapsed = metrics_data.get("shared_pipeline_elapsed_seconds", 0) or 0
                total_elapsed = branch_elapsed + shared_elapsed
            except Exception:
                pass
        if total_elapsed is None:
            total_elapsed = sum(s.get("elapsed_seconds", 0) for s in stages.values())
        total_prompt = 0
        total_completion = 0
        total_tokens = 0
        total_reasoning = 0   # thinking 模型的推理 token 量（已含在 completion 内）
        total_calls = len(metrics_data.get("token_usage", []))
        stage_summaries = {}
        for sname, sdata in stages.items():
            ts = sdata.get("token_summary", {})
            stage_summaries[sname] = {
                "elapsed_seconds": round(sdata.get("elapsed_seconds", 0), 2),
                "prompt_tokens": ts.get("prompt_tokens", 0),
                "completion_tokens": ts.get("completion_tokens", 0),
                "reasoning_tokens": ts.get("reasoning_tokens", 0),
                "total_tokens": ts.get("total_tokens", 0),
            }
            total_prompt += ts.get("prompt_tokens", 0)
            total_completion += ts.get("completion_tokens", 0)
            total_tokens += ts.get("total_tokens", 0)
            total_reasoning += ts.get("reasoning_tokens", 0)
            subs = sdata.get("sub_stages")
            if isinstance(subs, dict):
                sub_summaries = {}
                for sk2, sd2 in subs.items():
                    sts = sd2.get("token_summary", {})
                    sub_summaries[sk2] = {
                        "elapsed_seconds": round(sd2.get("elapsed_seconds", 0), 2),
                        "prompt_tokens": sts.get("prompt_tokens", 0),
                        "completion_tokens": sts.get("completion_tokens", 0),
                        "reasoning_tokens": sts.get("reasoning_tokens", 0),
                        "total_tokens": sts.get("total_tokens", 0),
                    }
                stage_summaries[sname]["sub_stages"] = sub_summaries
        metrics_summary = {
            "total_elapsed_seconds": round(total_elapsed, 2),
            "total_prompt_tokens": total_prompt,
            "total_completion_tokens": total_completion,
            "total_reasoning_tokens": total_reasoning,
            "total_tokens": total_tokens,
            "total_llm_calls": total_calls,
            "stages": stage_summaries,
        }
        print(f"  总耗时: {total_elapsed:.1f}s, LLM 调用: {total_calls}, 总 Token: {total_tokens}")

    # --- 5.6. Adaptive Judge Iteration Log ---
    print("=== 收集自适应 Judge 迭代日志 ===")
    adaptive_log = _read_json(os.path.join(working_dir, "adaptive_iteration_log.json"))
    if adaptive_log:
        print(f"  迭代记录: {len(adaptive_log) if isinstance(adaptive_log, list) else '?'} 条")
    else:
        print("  (无)")

    # --- 5.7. Subtask Config ---
    print("=== 收集子任务配置 ===")
    subtask_config = _read_json(os.path.join(working_dir, "_subtask_config.json"))
    if subtask_config:
        print(f"  image={subtask_config.get('image', '?')}, video={subtask_config.get('video', '?')}")
    else:
        print("  (无)")

    # --- 5.8. Adaptive Snapshots ---
    print("=== 收集自适应迭代快照 ===")
    adaptive_snapshots = _collect_adaptive_snapshots_local(working_dir)
    if adaptive_snapshots:
        print(f"  快照迭代数: {len(adaptive_snapshots)}")
    else:
        print("  (无)")

    # --- 5.9. Script Reference Images ---
    print("=== 收集剧本参考图片 ===")
    script_ref_images = None
    sri_manifest = _read_json(os.path.join(working_dir, "script_reference_images.json"))
    if isinstance(sri_manifest, list) and sri_manifest:
        collected = []
        for item in sri_manifest:
            if not isinstance(item, dict):
                continue
            entry = dict(item)
            lp = entry.get("local_path", "")
            if lp and not os.path.isabs(lp):
                entry["local_path"] = lp
            elif lp:
                entry["local_path"] = os.path.relpath(lp, working_dir).replace(os.sep, "/")
            collected.append(entry)
        script_ref_images = collected
        print(f"  参考图: {len(collected)} 张")
    else:
        print("  (无)")

    # --- 5.10. Key Elements (multiref / smartref / grid 的场景/道具参考图) ---
    print("=== 收集关键元素参考图 ===")
    key_elements = _collect_key_elements_local(working_dir)
    if key_elements:
        n_scenes = sum(1 for e in key_elements if e.get("type") == "scene")
        n_props = sum(1 for e in key_elements if e.get("type") == "prop")
        print(f"  关键元素: {len(key_elements)} 个（场景 {n_scenes} / 道具 {n_props}）")
    else:
        print("  (无)")

    # --- 6. Assemble ---
    report = {
        "meta": meta,
        "characters": characters,
        "camera_tree": camera_tree,
        "storyboard": storyboard,
        "shots": shots,
        "key_elements": key_elements,
        "selections": {
            "video": video_selection,
            "frame": frame_selection,
        },
        "final_video": {
            "local_path": final_video_local,
            "report": final_video_report,
        },
        "metrics": metrics_summary,
        "adaptive_judge_log": adaptive_log,
        "adaptive_snapshots": adaptive_snapshots if adaptive_snapshots else None,
        "subtask_config": subtask_config,
        "script_reference_images": script_ref_images,
        "cos_uploaded": False,
        "errors": None,
    }

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"\n=== 报告组装完成 ===")
    print(f"  报告输出: {report_path}")
    return report_path


# ---------------------------------------------------------------------------
# upload_report — 读取 final_report.json，上传 local_path 到对象存储，回写 cos_url
# ---------------------------------------------------------------------------

def _walk_and_upload(obj, working_dir: str, upload_fn, depth: int = 0):
    """Recursively walk the report dict/list, uploading local_path entries."""
    if depth > 30:
        return obj
    if isinstance(obj, dict):
        lp = obj.get("local_path")
        if isinstance(lp, str) and lp and not _is_http_url(lp) and "cos_url" not in obj:
            abs_path = os.path.join(working_dir, lp)
            if os.path.exists(abs_path):
                url = upload_fn(abs_path, lp)
                if url:
                    obj["cos_url"] = url
        for key in ("transition_video_local_path", "new_camera_image_local_path"):
            val = obj.get(key)
            if isinstance(val, str) and val and not _is_http_url(val):
                url_key = key.replace("local_path", "cos_url")
                if url_key not in obj:
                    abs_path = os.path.join(working_dir, val)
                    if os.path.exists(abs_path):
                        url = upload_fn(abs_path, val)
                        if url:
                            obj[url_key] = url
        for k, v in list(obj.items()):
            if k in ("local_path", "cos_url") or k.endswith("_cos_url") or k.endswith("_local_path"):
                continue
            obj[k] = _walk_and_upload(v, working_dir, upload_fn, depth + 1)
        return obj
    if isinstance(obj, list):
        for i, item in enumerate(obj):
            obj[i] = _walk_and_upload(item, working_dir, upload_fn, depth + 1)
        return obj
    if isinstance(obj, str) and not _is_http_url(obj) and len(obj) < 300 and "\n" not in obj:
        if obj.endswith((".png", ".jpg", ".jpeg", ".mp4")):
            abs_path = os.path.join(working_dir, obj)
            if os.path.exists(abs_path):
                url = upload_fn(abs_path, obj)
                return url if url else obj
    return obj


def upload_report(working_dir: str, force: bool = False) -> str:
    """读取 final_report.json，遍历 local_path 上传到对象存储，回写 cos_url。

    未配置对象存储时抛 ``StorageDisabledError``（不做任何改动）。

    Returns:
        report_path — 更新后的 final_report.json 绝对路径。
    """
    if not storage_enabled():
        raise StorageDisabledError(
            "object storage is not configured (configs/global.yaml → storage); the report stays local"
        )
    working_dir = os.path.abspath(working_dir)
    report_path = os.path.join(working_dir, "final_report.json")

    if not os.path.exists(report_path):
        print("final_report.json 不存在，先执行 assemble_report...")
        assemble_report(working_dir)

    report = _read_json(report_path)
    if not isinstance(report, dict):
        raise ValueError(f"final_report.json 格式异常: {report_path}")

    subtask_name = os.path.basename(working_dir)
    batch_name = os.path.basename(os.path.dirname(working_dir))
    task_id = f"{batch_name}/{subtask_name}" if batch_name else subtask_name
    base_dir = f"{get_upload_dir('export_report_base')}{task_id}/"

    upload_cache = _load_upload_cache(working_dir, report_path, force)
    errors: list[str] = []
    uploaded_count = 0

    def upload(filepath: str, rel_path: str) -> str | None:
        nonlocal uploaded_count
        filename = rel_path.replace(os.sep, "/")
        try:
            url = _upload_if_exists(filepath, base_dir, filename, upload_cache, force)
            if url:
                uploaded_count += 1
                print(f"  [{uploaded_count}] {rel_path}")
            return url
        except Exception as e:
            errors.append(f"{rel_path}: {e}")
            print(f"  [ERROR] {rel_path}: {e}")
            return None

    print("=== 上传报告资产到对象存储 ===")
    _walk_and_upload(report, working_dir, upload, depth=0)

    # Upload edit history assets
    print("=== 上传编辑历史资产 ===")
    shot_indices = [sh["idx"] for sh in report.get("shots", []) if isinstance(sh, dict)]
    _upload_edit_history_assets(working_dir, report.get("characters", []), shot_indices, upload)

    # Upload script reference images that only have local_path
    sri = report.get("script_reference_images")
    if isinstance(sri, list):
        for item in sri:
            if not isinstance(item, dict):
                continue
            if item.get("cos_url"):
                continue
            lp = item.get("local_path", "")
            if not lp:
                continue
            abs_path = os.path.join(working_dir, lp) if not os.path.isabs(lp) else lp
            if not os.path.isfile(abs_path):
                sri_dir = os.path.join(working_dir, "script_reference_images")
                alt = os.path.join(sri_dir, os.path.basename(lp))
                if os.path.isfile(alt):
                    abs_path = alt
            if os.path.isfile(abs_path):
                url = upload(abs_path, os.path.relpath(abs_path, working_dir).replace(os.sep, "/"))
                if url:
                    item["cos_url"] = url

    report["cos_uploaded"] = True
    if errors:
        report["errors"] = errors

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    cache_path = os.path.join(working_dir, _UPLOAD_CACHE_FILENAME)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(upload_cache, f, ensure_ascii=False, indent=2)

    print(f"\n=== 对象存储上传完成 ===")
    print(f"  上传文件数: {uploaded_count}")
    print(f"  错误数: {len(errors)}")
    print(f"  报告输出: {report_path}")
    return report_path


# ---------------------------------------------------------------------------
# export_report — 兼容入口（assemble + upload）
# ---------------------------------------------------------------------------

def export_report(working_dir: str, force: bool = False) -> str:
    """兼容入口：先组装报告，再上传对象存储。"""
    assemble_report(working_dir)
    return upload_report(working_dir, force=force)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DramaChain Agent 报告导出：扫描 working_dir，生成 final_report.json，可选上传到对象存储")
    parser.add_argument("working_dir", help="运行目录路径，如 .working_dir/batch_runs/demo_1a2b3c4d/gpt_5_5-nano_banana_2-veo_3_1__sample_001")
    parser.add_argument("--force", action="store_true", help="强制重新上传所有文件（忽略缓存）")
    parser.add_argument("--assemble-only", action="store_true", help="仅组装报告，不上传对象存储")
    args = parser.parse_args()

    if not os.path.isdir(args.working_dir):
        print(f"错误: {args.working_dir} 不是有效目录")
        sys.exit(1)

    if args.assemble_only:
        assemble_report(args.working_dir)
    elif not storage_enabled():
        assemble_report(args.working_dir)
        print("⚠️ 对象存储未配置，报告仅保存在本地")
    else:
        export_report(args.working_dir, force=args.force)
