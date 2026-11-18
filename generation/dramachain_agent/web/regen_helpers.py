"""Regeneration and free-edit helpers used by the web routes."""

import os
import re
import shutil
import json
import asyncio
import logging
from datetime import datetime
from typing import Optional, Dict, List, Tuple
import yaml


CHARACTER_VIEW_KEYS: Tuple[str, str, str] = ("front", "side", "back")


def save_config(config: dict, config_path: str):
    """保存配置文件"""
    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, allow_unicode=True)


def load_selection_map(working_dir: str) -> Dict:
    selection_path = os.path.join(working_dir, "selection.json")
    if not os.path.exists(selection_path):
        return {}
    try:
        with open(selection_path, "r", encoding="utf-8") as f:
            selection_map = json.load(f)
        if isinstance(selection_map, dict):
            return selection_map
    except Exception:
        pass
    return {}


def invalidate_final_delivery_outputs(working_dir: str, remove_video: bool = True):
    paths = [
        os.path.join(working_dir, "final_video_report.json"),
        os.path.join(working_dir, "final_report.json"),
        os.path.join(working_dir, ".upload_cache.json"),
    ]
    if remove_video:
        paths.insert(0, os.path.join(working_dir, "final_video.mp4"))

    for path in paths:
        try:
            if os.path.exists(path):
                os.remove(path)
        except Exception:
            pass


def shot_requires_last_frame(shot_description) -> bool:
    variation_type = None
    if isinstance(shot_description, dict):
        variation_type = shot_description.get("variation_type")
    else:
        variation_type = getattr(shot_description, "variation_type", None)

    if variation_type is None:
        return True
    return str(variation_type).lower() in {"medium", "large"}


def load_character_portrait_selection_map(working_dir: str) -> Dict:
    selection_path = os.path.join(working_dir, "character_portrait_selection.json")
    if not os.path.exists(selection_path):
        return {}
    try:
        with open(selection_path, "r", encoding="utf-8") as f:
            selection_map = json.load(f)
        if isinstance(selection_map, dict):
            return selection_map
    except Exception:
        pass
    return {}


def save_character_portrait_selection_map(working_dir: str, selection_map: Dict):
    selection_path = os.path.join(working_dir, "character_portrait_selection.json")
    with open(selection_path, "w", encoding="utf-8") as f:
        json.dump(selection_map, f, ensure_ascii=False, indent=4)


def _resolve_char_selection_item(selection_map: Dict, char_key: str, identifier_in_scene: str) -> Optional[Dict]:
    if not isinstance(selection_map, dict):
        return None
    item = selection_map.get(char_key)
    if isinstance(item, dict):
        return item
    item = selection_map.get(identifier_in_scene)
    if isinstance(item, dict):
        return item
    return None


def resolve_selected_character_portrait_candidate_path(
    working_dir: str,
    char_key: str,
    identifier_in_scene: str,
    view_key: str,
    selection_map: Dict,
) -> Optional[str]:
    if not selection_map:
        return None

    character_dir = os.path.join(working_dir, "character_portraits", char_key)
    candidate_dir = os.path.join(character_dir, f"{view_key}_candidates")
    item = _resolve_char_selection_item(selection_map, char_key, identifier_in_scene)
    selected_value = (item or {}).get(view_key) if isinstance(item, dict) else None

    candidate_path: Optional[str] = None
    if isinstance(selected_value, int):
        for ext in (".png", ".jpg", ".jpeg"):
            p = os.path.join(candidate_dir, f"candidate_{selected_value}{ext}")
            if os.path.exists(p):
                candidate_path = p
                break
    elif isinstance(selected_value, str):
        if selected_value.isdigit():
            idx = int(selected_value)
            for ext in (".png", ".jpg", ".jpeg"):
                p = os.path.join(candidate_dir, f"candidate_{idx}{ext}")
                if os.path.exists(p):
                    candidate_path = p
                    break
        elif os.path.isabs(selected_value):
            candidate_path = selected_value
        else:
            candidate_path = os.path.join(working_dir, selected_value)
            if not os.path.exists(candidate_path):
                candidate_path = os.path.join(candidate_dir, selected_value)

    if not candidate_path:
        return None
    return candidate_path if os.path.exists(candidate_path) else None


def _remove_portrait_references_from_selector_outputs(working_dir: str, character_paths: List[str]):
    if not character_paths:
        return
    normalized_paths = {
        os.path.normcase(os.path.abspath(p))
        for p in character_paths
        if isinstance(p, str)
    }
    if not normalized_paths:
        return

    shots_root = os.path.join(working_dir, "shots")
    if not os.path.exists(shots_root):
        return

    for d in os.listdir(shots_root):
        if not str(d).isdigit():
            continue
        shot_dir = os.path.join(shots_root, d)
        for frame_type in ("first_frame", "last_frame"):
            selector_path = os.path.join(shot_dir, f"{frame_type}_selector_output.json")
            if not os.path.exists(selector_path):
                continue
            try:
                with open(selector_path, "r", encoding="utf-8") as f:
                    selector_output = json.load(f)
            except Exception:
                continue
            if not isinstance(selector_output, dict):
                continue
            pairs = selector_output.get("reference_image_path_and_text_pairs") or []
            if not isinstance(pairs, list):
                continue

            filtered_pairs = []
            changed = False
            for pair in pairs:
                if not (isinstance(pair, (list, tuple)) and len(pair) >= 2):
                    filtered_pairs.append(pair)
                    continue
                p = pair[0]
                abs_p = os.path.normcase(os.path.abspath(p)) if isinstance(p, str) else None
                if abs_p and abs_p in normalized_paths:
                    changed = True
                    continue
                filtered_pairs.append(pair)

            if not changed:
                continue

            selector_output["reference_image_path_and_text_pairs"] = filtered_pairs
            try:
                with open(selector_path, "w", encoding="utf-8") as f:
                    json.dump(selector_output, f, ensure_ascii=False, indent=4)
            except Exception:
                pass


def apply_character_portrait_selection_map(working_dir: str, selection_map: Dict):
    portraits_path = os.path.join(working_dir, "character_portraits_registry.json")
    if not os.path.exists(portraits_path):
        return

    try:
        with open(portraits_path, "r", encoding="utf-8") as f:
            registry = json.load(f)
    except Exception:
        registry = {}
    if not isinstance(registry, dict):
        registry = {}

    portraits_root = os.path.join(working_dir, "character_portraits")
    if not os.path.exists(portraits_root):
        return

    selection_dict = selection_map if isinstance(selection_map, dict) else {}
    affected_char_indices: set[int] = set()
    changed_paths: List[str] = []

    for d in os.listdir(portraits_root):
        char_dir = os.path.join(portraits_root, d)
        if not os.path.isdir(char_dir):
            continue
        char_key = d
        parts = str(d).split("_", 1)
        if len(parts) != 2:
            continue
        idx_part, identifier = parts[0], parts[1]
        try:
            char_idx = int(idx_part)
        except Exception:
            char_idx = None

        item = _resolve_char_selection_item(selection_dict, char_key, identifier)
        if not isinstance(item, dict):
            continue

        for view_key in CHARACTER_VIEW_KEYS:
            selected_path = resolve_selected_character_portrait_candidate_path(
                working_dir=working_dir,
                char_key=char_key,
                identifier_in_scene=identifier,
                view_key=view_key,
                selection_map=selection_dict,
            )
            if not selected_path:
                continue

            ext = os.path.splitext(selected_path)[1].lower() or ".png"
            target_path = os.path.join(char_dir, f"{view_key}{ext}")
            canonical_target = os.path.join(char_dir, f"{view_key}.png")
            try:
                import filecmp

                if os.path.exists(target_path) and filecmp.cmp(selected_path, target_path, shallow=False):
                    pass
                else:
                    shutil.copy2(selected_path, target_path)
                    if char_idx is not None:
                        affected_char_indices.add(char_idx)
                    changed_paths.append(target_path)

                if target_path != canonical_target:
                    if os.path.exists(canonical_target) and filecmp.cmp(target_path, canonical_target, shallow=False):
                        pass
                    else:
                        shutil.copy2(target_path, canonical_target)
                        if char_idx is not None:
                            affected_char_indices.add(char_idx)
                        changed_paths.append(canonical_target)
            except Exception:
                try:
                    shutil.copy(selected_path, target_path)
                    if target_path != canonical_target:
                        shutil.copy(target_path, canonical_target)
                    if char_idx is not None:
                        affected_char_indices.add(char_idx)
                    changed_paths.extend([target_path, canonical_target])
                except Exception:
                    continue

            reg_item = registry.get(identifier)
            if isinstance(reg_item, dict):
                view_item = reg_item.get(view_key)
                if isinstance(view_item, dict):
                    view_item["path"] = canonical_target

    changed = bool(changed_paths)

    if changed:
        try:
            with open(portraits_path, "w", encoding="utf-8") as f:
                json.dump(registry, f, ensure_ascii=False, indent=4)
        except Exception:
            pass

        _remove_portrait_references_from_selector_outputs(working_dir, changed_paths)

        # portrait changed -> invalidate all affected shot frame/video outputs
        shots_root = os.path.join(working_dir, "shots")
        if os.path.exists(shots_root) and affected_char_indices:
            affected_shots: List[int] = []
            for d in os.listdir(shots_root):
                if not str(d).isdigit():
                    continue
                shot_idx = int(d)
                shot_dir = os.path.join(shots_root, d)
                shot_desc_path = os.path.join(shot_dir, "shot_description.json")
                if not os.path.exists(shot_desc_path):
                    continue
                try:
                    with open(shot_desc_path, "r", encoding="utf-8") as f:
                        sd = json.load(f)
                except Exception:
                    continue
                ff = sd.get("ff_vis_char_idxs") or []
                lf = sd.get("lf_vis_char_idxs") or []
                if any((ci in ff or ci in lf) for ci in affected_char_indices):
                    affected_shots.append(shot_idx)
                    try:
                        marker = os.path.join(shot_dir, "upstream_invalidated.txt")
                        with open(marker, "w", encoding="utf-8") as f:
                            f.write(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}]\n")
                            f.write("Reason: character portrait selection updated\n")
                    except Exception:
                        pass
                    for p in (
                        os.path.join(shot_dir, "first_frame_selector_output.json"),
                        os.path.join(shot_dir, "last_frame_selector_output.json"),
                        os.path.join(shot_dir, "first_frame.png"),
                        os.path.join(shot_dir, "last_frame.png"),
                    ):
                        try:
                            if os.path.exists(p):
                                os.remove(p)
                        except Exception:
                            pass
                    for cand_dir in ("first_frame_candidates", "last_frame_candidates"):
                        cdir = os.path.join(shot_dir, cand_dir)
                        if os.path.exists(cdir):
                            try:
                                shutil.rmtree(cdir)
                            except Exception:
                                pass
                    invalidate_shot_video_outputs(working_dir, shot_idx)

            if affected_shots:
                try:
                    fsel_path = os.path.join(working_dir, "frame_selection.json")
                    if os.path.exists(fsel_path):
                        with open(fsel_path, "r", encoding="utf-8") as f:
                            frame_sel = json.load(f)
                        if isinstance(frame_sel, dict):
                            for sid in affected_shots:
                                frame_sel.pop(str(sid), None)
                            with open(fsel_path, "w", encoding="utf-8") as f:
                                json.dump(frame_sel, f, ensure_ascii=False, indent=4)
                except Exception:
                    pass

                try:
                    sel_path = os.path.join(working_dir, "selection.json")
                    if os.path.exists(sel_path):
                        with open(sel_path, "r", encoding="utf-8") as f:
                            video_sel = json.load(f)
                        if isinstance(video_sel, dict):
                            for sid in affected_shots:
                                video_sel.pop(str(sid), None)
                            with open(sel_path, "w", encoding="utf-8") as f:
                                json.dump(video_sel, f, ensure_ascii=False, indent=4)
                except Exception:
                    pass

    return changed


def resolve_character_portrait_dir_name(
    working_dir: str,
    character_idx: Optional[int],
    identifier_in_scene: str,
) -> Optional[str]:
    portrait_base_dir = os.path.join(working_dir, "character_portraits")
    if not os.path.exists(portrait_base_dir):
        return None

    portrait_dirs = []
    for d in os.listdir(portrait_base_dir):
        if not os.path.isdir(os.path.join(portrait_base_dir, d)):
            continue
        if isinstance(character_idx, int) and d.startswith(f"{character_idx}_"):
            return d
        if identifier_in_scene and identifier_in_scene in d:
            portrait_dirs.append(d)
    if portrait_dirs:
        portrait_dirs.sort()
        return portrait_dirs[0]

    if isinstance(character_idx, int):
        return f"{character_idx}_{identifier_in_scene}"
    return None


def get_character_portrait_candidates(character_dir: str, view_key: str) -> List[Dict[str, str]]:
    candidate_dir = os.path.join(character_dir, f"{view_key}_candidates")
    if not os.path.exists(candidate_dir):
        return []

    candidate_items: List[Dict[str, str]] = []
    for f in os.listdir(candidate_dir):
        m = re.match(r"candidate_(\d+)\.(png|jpe?g)$", f, flags=re.IGNORECASE)
        if not m:
            continue
        idx = int(m.group(1))
        candidate_items.append({"idx": idx, "path": os.path.join(candidate_dir, f)})
    candidate_items.sort(key=lambda x: x["idx"])
    return candidate_items


def get_character_portrait_group_candidate_ids(character_dir: str) -> List[int]:
    common_ids: Optional[set[int]] = None
    for view_key in CHARACTER_VIEW_KEYS:
        ids = {item["idx"] for item in get_character_portrait_candidates(character_dir, view_key)}
        if common_ids is None:
            common_ids = ids
        else:
            common_ids &= ids
    return sorted(common_ids or [])


def resolve_selected_character_portrait_group_candidate_id(
    selection_map: Dict,
    char_key: str,
    identifier_in_scene: str,
    candidate_ids: List[int],
) -> Optional[int]:
    item = _resolve_char_selection_item(selection_map, char_key, identifier_in_scene)
    if not isinstance(item, dict):
        return None

    parsed_ids: List[int] = []
    for view_key in CHARACTER_VIEW_KEYS:
        selected_raw = item.get(view_key)
        if isinstance(selected_raw, int):
            parsed_ids.append(selected_raw)
        elif isinstance(selected_raw, str) and selected_raw.isdigit():
            parsed_ids.append(int(selected_raw))
        else:
            return None

    if len(set(parsed_ids)) != 1:
        return None

    selected_id = parsed_ids[0]
    if selected_id not in candidate_ids:
        return None
    return selected_id


def invalidate_shot_video_outputs(working_dir: str, shot_idx: int):
    """当上游（首尾帧/角色肖像）变化后，清理该 shot 的分镜视频与最终视频产物（best-effort）。"""
    shot_dir = os.path.join(working_dir, "shots", f"{shot_idx}")
    if not os.path.exists(shot_dir):
        return

    # clear video outputs (stale after frames/portraits changed)
    try:
        vdir = os.path.join(shot_dir, "video_candidates")
        if os.path.exists(vdir):
            shutil.rmtree(vdir)
    except Exception:
        pass
    for p in (
        os.path.join(shot_dir, "video.mp4"),
        os.path.join(shot_dir, "video_FAILED.txt"),
    ):
        try:
            if os.path.exists(p):
                os.remove(p)
        except Exception:
            pass

    # clear selection for this shot
    try:
        sel_path = os.path.join(working_dir, "selection.json")
        if os.path.exists(sel_path):
            with open(sel_path, "r", encoding="utf-8") as f:
                sm = json.load(f)
            if isinstance(sm, dict):
                sm.pop(str(shot_idx), None)
                with open(sel_path, "w", encoding="utf-8") as f:
                    json.dump(sm, f, ensure_ascii=False, indent=4)
    except Exception:
        pass

    # force final delivery regen (best-effort)
    invalidate_final_delivery_outputs(working_dir)


def resolve_selected_video_path(working_dir: str, shot_idx: int, selection_map: Dict) -> Optional[str]:
    if not selection_map:
        return None
    candidate_dir = os.path.join(working_dir, "shots", f"{shot_idx}", "video_candidates")
    selected_value = selection_map.get(str(shot_idx), selection_map.get(shot_idx))
    selected_path: Optional[str] = None
    if isinstance(selected_value, int):
        selected_path = os.path.join(candidate_dir, f"video_{selected_value}.mp4")
    elif isinstance(selected_value, str):
        if selected_value.isdigit():
            selected_path = os.path.join(candidate_dir, f"video_{int(selected_value)}.mp4")
        elif os.path.isabs(selected_value):
            selected_path = selected_value
        else:
            selected_path = os.path.join(working_dir, selected_value)
            if not os.path.exists(selected_path):
                selected_path = os.path.join(candidate_dir, selected_value)
    if not selected_path:
        return None
    return selected_path if os.path.exists(selected_path) else None


def regenerate_final_video(working_dir: str, selection_map: Dict, strict: bool = False) -> str:
    shots_dir = os.path.join(working_dir, "shots")
    if not os.path.exists(shots_dir):
        raise FileNotFoundError(f"shots dir not found: {shots_dir}")

    shot_indices: List[int] = []
    for d in os.listdir(shots_dir):
        if not os.path.isdir(os.path.join(shots_dir, d)):
            continue
        try:
            shot_indices.append(int(d))
        except ValueError:
            continue
    shot_indices.sort()
    if not shot_indices:
        raise ValueError("No shots found to concatenate.")

    final_video_path = os.path.join(working_dir, "final_video.mp4")
    report_path = os.path.join(working_dir, "final_video_report.json")
    invalidate_final_delivery_outputs(working_dir, remove_video=True)

    # 延迟导入：避免模块导入时加载 moviepy 过慢
    from moviepy import VideoFileClip, concatenate_videoclips

    missing: List[int] = []
    open_failed: List[Dict[str, str]] = []
    resolved_paths: List[Tuple[int, str]] = []
    for shot_idx in shot_indices:
        candidate_dir = os.path.join(shots_dir, f"{shot_idx}", "video_candidates")
        selected_path = resolve_selected_video_path(working_dir, shot_idx, selection_map)
        if selected_path:
            resolved_paths.append((shot_idx, selected_path))
            continue
        canonical_video = os.path.join(shots_dir, f"{shot_idx}", "video.mp4")
        default_candidate = os.path.join(candidate_dir, "video_0.mp4")
        if os.path.exists(canonical_video):
            resolved_paths.append((shot_idx, canonical_video))
        elif os.path.exists(default_candidate):
            resolved_paths.append((shot_idx, default_candidate))
        else:
            missing.append(shot_idx)

    if missing and strict:
        raise FileNotFoundError(f"Missing videos for shots: {missing}")
    if not resolved_paths:
        # write a report even when nothing is available
        try:
            with open(report_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "used": [],
                        "missing": missing,
                        "open_failed": [],
                    },
                    f,
                    ensure_ascii=False,
                    indent=2,
                )
        except Exception:
            pass
        raise ValueError("No videos available to concatenate.")

    video_clips = []
    try:
        used = []
        for shot_idx, video_path in resolved_paths:
            try:
                clip = VideoFileClip(video_path)
            except Exception as e:
                open_failed.append(
                    {
                        "shot_idx": str(shot_idx),
                        "path": os.path.relpath(video_path, working_dir),
                        "error": f"{type(e).__name__}: {e}",
                    }
                )
                continue
            video_clips.append(clip)
            used.append({"shot_idx": shot_idx, "path": os.path.relpath(video_path, working_dir)})

        missing_extended = list(missing) + [int(x["shot_idx"]) for x in open_failed if str(x.get("shot_idx", "")).isdigit()]
        try:
            with open(report_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "used": used,
                        "missing": sorted(set(missing_extended)),
                        "open_failed": open_failed,
                    },
                    f,
                    ensure_ascii=False,
                    indent=2,
                )
        except Exception:
            pass

        if not video_clips:
            raise ValueError("No videos could be opened for concatenation.")

        target_w, target_h = video_clips[0].size
        target_fps = video_clips[0].fps or 24
        normalized = []
        for c in video_clips:
            cw, ch = c.size
            if cw != target_w or ch != target_h:
                c = c.resized((target_w, target_h))
            if c.fps and c.fps != target_fps:
                c = c.with_fps(target_fps)
            normalized.append(c)

        final_video = concatenate_videoclips(normalized)
        final_video.write_videofile(
            final_video_path,
            codec="libx264",
            audio_codec="aac",
            preset="medium",
            fps=target_fps,
            ffmpeg_params=["-pix_fmt", "yuv420p"],
        )
        try:
            final_video.close()
        except Exception:
            pass
    finally:
        for clip in video_clips:
            try:
                clip.close()
            except Exception:
                pass

    return final_video_path


def run_coro_in_new_loop(coro):
    """在新的事件循环中运行异步任务（供同步调用方执行 async API）。"""
    loop = asyncio.new_event_loop()
    try:
        asyncio.set_event_loop(loop)
        return loop.run_until_complete(coro)
    finally:
        try:
            loop.run_until_complete(loop.shutdown_asyncgens())
        except Exception:
            pass
        try:
            loop.run_until_complete(loop.shutdown_default_executor())
        except Exception:
            pass
        try:
            loop.close()
        except Exception:
            pass


def regenerate_shot_frame_candidates(
    working_dir: str,
    shot_idx: int,
    frame_type: str,
    target_count: int,
    overwrite: bool,
    config: Dict,
) -> Tuple[int, Optional[str]]:
    """
    为某个 shot 的 first_frame/last_frame 生成候选图（抽卡）。
    返回 (目标候选数量, error_message)。
    """
    from dramachain_agent.pipelines.script2video_pipeline import Script2VideoPipeline
    from dramachain_agent.interfaces import ShotDescription, CharacterInScene

    try:
        target_count = max(1, int(target_count))
    except Exception:
        target_count = 1

    shot_dir = os.path.join(working_dir, "shots", f"{shot_idx}")
    os.makedirs(shot_dir, exist_ok=True)
    shot_desc_path = os.path.join(shot_dir, "shot_description.json")
    if not os.path.exists(shot_desc_path):
        return (0, f"shot_description.json 不存在: {shot_desc_path}")

    try:
        with open(shot_desc_path, "r", encoding="utf-8") as f:
            shot_description = ShotDescription.model_validate(json.load(f))
    except Exception as e:
        return (0, f"读取 shot_description.json 失败: {e}")

    requires_last_frame = shot_requires_last_frame(shot_description)

    characters_path = os.path.join(working_dir, "characters.json")
    portraits_path = os.path.join(working_dir, "character_portraits_registry.json")
    if not os.path.exists(characters_path):
        return (0, f"characters.json 不存在: {characters_path}")
    if not os.path.exists(portraits_path):
        return (0, f"character_portraits_registry.json 不存在: {portraits_path}")

    try:
        with open(characters_path, "r", encoding="utf-8") as f:
            characters = [CharacterInScene.model_validate(c) for c in json.load(f)]
    except Exception as e:
        return (0, f"读取 characters.json 失败: {e}")

    try:
        with open(portraits_path, "r", encoding="utf-8") as f:
            character_portraits_registry = json.load(f)
    except Exception as e:
        return (0, f"读取 character_portraits_registry.json 失败: {e}")

    if frame_type not in ("first_frame", "last_frame"):
        return (0, f"不支持的 frame_type: {frame_type}")
    if frame_type == "last_frame" and not requires_last_frame:
        return (0, f"Shot {shot_idx} 的 variation_type 不需要尾帧。")

    candidate_dir = os.path.join(shot_dir, f"{frame_type}_candidates")
    os.makedirs(candidate_dir, exist_ok=True)

    if overwrite:
        # 清空旧候选（保留 selector_output 以复用 prompt）
        try:
            for f in os.listdir(candidate_dir):
                if re.match(r"candidate_(\d+)\.(png|jpe?g)$", f, flags=re.IGNORECASE) or f.endswith("_FAILED.txt"):
                    try:
                        os.remove(os.path.join(candidate_dir, f))
                    except Exception:
                        pass
        except Exception:
            pass
        try:
            frame_path = os.path.join(shot_dir, f"{frame_type}.png")
            if os.path.exists(frame_path):
                os.remove(frame_path)
        except Exception:
            pass
        # 首尾帧重抽会使下游分镜视频/最终视频失效：先清理旧视频结果，避免“看起来没变”
        invalidate_shot_video_outputs(working_dir, shot_idx)
    else:
        # 不覆盖：至少补齐到 target_count
        max_idx = -1
        try:
            for f in os.listdir(candidate_dir):
                m = re.match(r"candidate_(\d+)\.(png|jpe?g)$", f, flags=re.IGNORECASE)
                if m:
                    max_idx = max(max_idx, int(m.group(1)))
        except Exception:
            max_idx = -1
        current_count = max_idx + 1
        target_count = max(target_count, current_count)

    # 复用 pipeline 的 prompt/selector_output 缓存与 seed 规则
    temp_config_path = os.path.join(working_dir, ".temp_config.yaml")
    cfg = dict(config or {})
    cfg["working_dir"] = working_dir
    save_config(cfg, temp_config_path)
    pipeline = Script2VideoPipeline.init_from_config(config_path=temp_config_path)
    pipeline.image_candidate_count = target_count
    # 抽卡语义：如果配置里显式设置了 seed，则每次 overwrite 抽卡都对 seed 做一次扰动，
    # 避免“重抽但结果完全一样”的体感（仍保持同一次抽卡内 candidate_id 可复现）。
    if overwrite:
        try:
            import time as _time

            seed = (pipeline.image_inference_params or {}).get("seed")
            if isinstance(seed, int):
                pipeline.image_inference_params = dict(pipeline.image_inference_params or {})
                pipeline.image_inference_params["seed"] = seed + (int(_time.time() * 1000) % 1000000)
        except Exception:
            pass

    if frame_type == "first_frame":
        frame_desc = shot_description.ff_desc
        vis_idxs = shot_description.ff_vis_char_idxs or []
    else:
        frame_desc = shot_description.lf_desc
        vis_idxs = shot_description.lf_vis_char_idxs or []

    try:
        visible_characters = [characters[i] for i in vis_idxs if isinstance(i, int) and 0 <= i < len(characters)]
    except Exception:
        visible_characters = []

    # 参考帧：last_frame 必须有 first_frame；first_frame 则允许无参考帧（退化为直接用文本+角色肖像出图）
    ref_path = os.path.join(shot_dir, "first_frame.png")
    if not os.path.exists(ref_path):
        for ext in (".png", ".jpg", ".jpeg"):
            p = os.path.join(shot_dir, "first_frame_candidates", f"candidate_0{ext}")
            if os.path.exists(p):
                ref_path = p
                break

    def _build_portrait_pairs() -> List[Tuple[str, str]]:
        pairs: List[Tuple[str, str]] = []
        try:
            for vc in visible_characters:
                item = character_portraits_registry.get(vc.identifier_in_scene)
                if not isinstance(item, dict):
                    continue
                for view_key in ("front", "side", "back"):
                    view = item.get(view_key) or {}
                    path = view.get("path")
                    desc = view.get("description") or f"{vc.identifier_in_scene} {view_key}"
                    if isinstance(path, str) and os.path.exists(path):
                        pairs.append((path, desc))
        except Exception:
            pairs = []
        return pairs

    async def _regen_without_reference_first_frame():
        candidate_dir = os.path.join(shot_dir, f"{frame_type}_candidates")
        os.makedirs(candidate_dir, exist_ok=True)
        selector_output_path = os.path.join(shot_dir, f"{frame_type}_selector_output.json")

        pairs = _build_portrait_pairs()
        selector_output = {
            "reference_image_path_and_text_pairs": pairs,
            "text_prompt": frame_desc,
        }
        try:
            with open(selector_output_path, "w", encoding="utf-8") as f:
                json.dump(selector_output, f, ensure_ascii=False, indent=4)
        except Exception:
            pass

        reference_image_paths = [p for p, _ in pairs]
        base_params = dict(pipeline.image_inference_params or {})
        base_seed = base_params.get("seed") if isinstance(base_params.get("seed"), int) else None
        for candidate_id in range(target_count):
            candidate_path = os.path.join(candidate_dir, f"candidate_{candidate_id}.png")
            failed_marker = os.path.join(candidate_dir, f"candidate_{candidate_id}_FAILED.txt")
            params = dict(base_params)
            if base_seed is not None:
                params["seed"] = base_seed + candidate_id
            try:
                img = await pipeline.image_generator.generate_single_image(
                    prompt=frame_desc,
                    reference_image_paths=reference_image_paths,
                    **params,
                )
                img.save(candidate_path)
                try:
                    if os.path.exists(failed_marker):
                        os.remove(failed_marker)
                except Exception:
                    pass
            except Exception as e:
                try:
                    with open(failed_marker, "w", encoding="utf-8") as f:
                        f.write(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}]\n")
                        f.write(f"{type(e).__name__}: {e}\n")
                except Exception:
                    pass

        # apply candidate_0 -> first_frame.png
        frame_path = os.path.join(shot_dir, f"{frame_type}.png")
        try:
            c0 = os.path.join(candidate_dir, "candidate_0.png")
            if os.path.exists(c0):
                shutil.copy(c0, frame_path)
        except Exception:
            pass

        if not os.path.exists(frame_path):
            raise FileNotFoundError("first_frame.png was not created (no successful candidates).")

    async def _regen():
        if frame_type == "first_frame" and (not os.path.exists(ref_path)):
            await _regen_without_reference_first_frame()
            return
        if frame_type == "last_frame" and (not os.path.exists(ref_path)):
            raise FileNotFoundError("缺少首帧参考：请先生成首帧（first_frame.png）再生成尾帧。")

        await pipeline.generate_frame_for_single_shot(
            shot_idx=shot_idx,
            frame_type=frame_type,
            first_shot_ff_path_and_text_pair=(ref_path, shot_description.ff_desc),
            frame_desc=frame_desc,
            visible_characters=visible_characters,
            character_portraits_registry=character_portraits_registry,
        )

    try:
        run_coro_in_new_loop(_regen())
    except Exception as e:
        failed_path = os.path.join(shot_dir, "frame_FAILED.txt")
        try:
            import traceback as _traceback

            with open(failed_path, "w", encoding="utf-8") as f:
                f.write(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}]\n")
                f.write(f"Kind: {frame_type} regen\n")
                f.write(f"{type(e).__name__}: {e}\n\n")
                f.write(_traceback.format_exc())
        except Exception:
            pass
        return (target_count, str(e))

    # 若该 shot 曾因上游变更被清理（upstream_invalidated.txt），当首/尾帧都已重新生成后移除标记
    try:
        marker = os.path.join(shot_dir, "upstream_invalidated.txt")
        if os.path.exists(marker):
            required_paths = [os.path.join(shot_dir, "first_frame.png")]
            if requires_last_frame:
                required_paths.append(os.path.join(shot_dir, "last_frame.png"))
            if all(os.path.exists(path) for path in required_paths):
                os.remove(marker)
    except Exception:
        pass

    # 若当前分镜需要的参考帧都存在，则认为帧生成已恢复，清理旧的 frame_FAILED.txt（best-effort）
    try:
        required_paths = [os.path.join(shot_dir, "first_frame.png")]
        if requires_last_frame:
            required_paths.append(os.path.join(shot_dir, "last_frame.png"))
        if all(os.path.exists(path) for path in required_paths):
            failed_marker = os.path.join(shot_dir, "frame_FAILED.txt")
            if os.path.exists(failed_marker):
                os.remove(failed_marker)
    except Exception:
        pass

    return (target_count, None)


def regenerate_shot_video_candidates(
    working_dir: str,
    shot_idx: int,
    add_count: int,
    overwrite: bool,
    target_count: Optional[int],
    config: Dict,
) -> Tuple[int, Optional[str]]:
    """
    为某个 shot 追加生成候选视频（抽卡）或覆盖重生成。
    返回 (目标候选数量, error_message)。
    """
    from dramachain_agent.pipelines.script2video_pipeline import Script2VideoPipeline
    from dramachain_agent.interfaces import ShotDescription

    shot_dir = os.path.join(working_dir, "shots", f"{shot_idx}")
    os.makedirs(shot_dir, exist_ok=True)
    shot_desc_path = os.path.join(shot_dir, "shot_description.json")
    if not os.path.exists(shot_desc_path):
        return (0, f"shot_description.json 不存在: {shot_desc_path}")

    try:
        with open(shot_desc_path, "r", encoding="utf-8") as f:
            shot_description = ShotDescription.model_validate(json.load(f))
    except Exception as e:
        return (0, f"读取 shot_description.json 失败: {e}")

    candidate_dir = os.path.join(shot_dir, "video_candidates")
    os.makedirs(candidate_dir, exist_ok=True)
    max_idx = -1
    for f in os.listdir(candidate_dir):
        m = re.match(r"video_(\d+)\.mp4$", f)
        if m:
            max_idx = max(max_idx, int(m.group(1)))
    current_count = max_idx + 1

    if target_count is not None:
        try:
            target_count = max(1, int(target_count))
        except Exception:
            target_count = 1
        if not overwrite:
            target_count = max(target_count, current_count)
    else:
        if overwrite:
            target_count = max(1, current_count)
        else:
            try:
                add_count = max(1, int(add_count))
            except Exception:
                add_count = 1
            target_count = max(1, current_count + add_count)

    temp_config_path = os.path.join(working_dir, ".temp_config.yaml")
    cfg = dict(config or {})
    cfg["working_dir"] = working_dir
    save_config(cfg, temp_config_path)
    pipeline = Script2VideoPipeline.init_from_config(config_path=temp_config_path)
    pipeline.video_candidate_count = target_count

    durations_path = os.path.join(working_dir, "shot_durations.json")
    if pipeline.adaptive_duration and os.path.isfile(durations_path):
        try:
            with open(durations_path, "r", encoding="utf-8") as _f:
                pipeline.shot_durations = {int(k): int(v) for k, v in json.load(_f).items()}
        except Exception:
            pass

    async def _regen():
        await pipeline.regenerate_video_for_single_shot(shot_description=shot_description, overwrite=overwrite)

    try:
        run_coro_in_new_loop(_regen())
    except Exception as e:
        failed_path = os.path.join(shot_dir, "video_FAILED.txt")
        try:
            import traceback as _traceback

            with open(failed_path, "w", encoding="utf-8") as f:
                f.write(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}]\n")
                f.write("Kind: video regen\n")
                f.write(f"{type(e).__name__}: {e}\n\n")
                f.write(_traceback.format_exc())
        except Exception:
            pass
        return (target_count, str(e))

    # 分镜视频变化会使最终视频与导出轨迹失效，强制用户重新合成 / 重新导出
    invalidate_final_delivery_outputs(working_dir)

    # best-effort: clear stale failure marker if any
    try:
        failed_marker = os.path.join(shot_dir, "video_FAILED.txt")
        if os.path.exists(failed_marker):
            os.remove(failed_marker)
    except Exception:
        pass

    return (target_count, None)


def generate_frame_with_custom_prompt(
    working_dir: str,
    shot_idx: int,
    frame_type: str,
    text_prompt: str,
    reference_image_paths: List[str],
    count: int,
    version: int,
    config: Dict,
) -> Tuple[List[str], Optional[str]]:
    """使用用户自定义 prompt 和参考图生成帧图。

    返回 (生成的文件路径列表, error_message)。
    产物落盘到 {shot_dir}/{frame_type}_edits/v{version}/ 目录。
    """
    from dramachain_agent.pipelines.script2video_pipeline import Script2VideoPipeline

    if frame_type not in ("first_frame", "last_frame"):
        return ([], f"不支持的 frame_type: {frame_type}")

    count = max(1, min(count, 5))
    shot_dir = os.path.join(working_dir, "shots", f"{shot_idx}")
    edit_dir = os.path.join(shot_dir, f"{frame_type}_edits", f"v{version}")
    os.makedirs(edit_dir, exist_ok=True)

    temp_config_path = os.path.join(working_dir, ".temp_config.yaml")
    cfg = dict(config or {})
    cfg["working_dir"] = working_dir
    save_config(cfg, temp_config_path)
    pipeline = Script2VideoPipeline.init_from_config(config_path=temp_config_path)

    abs_ref_paths = []
    from dramachain_agent.web.config import WORK_DIR
    for rp in reference_image_paths:
        p = rp if os.path.isabs(rp) else os.path.join(WORK_DIR, rp)
        if os.path.isfile(p):
            abs_ref_paths.append(p)

    params = dict(pipeline.image_inference_params or {})

    generated: List[str] = []

    async def _gen():
        # 自由编辑：审核拦截不重试（与底层 generate_single_image 的重试判定处于同一
        # task 上下文，确保跨 to_thread / 新事件循环后仍生效）。用户会自行改 prompt，
        # 对同一被拦 prompt 空转重试只会让前端长时间「生成中」。
        from dramachain_agent.utils.retry import free_edit_no_moderation_retry
        free_edit_no_moderation_retry.set(True)
        for i in range(count):
            cpath = os.path.join(edit_dir, f"candidate_{i}.png")
            p = dict(params)
            if "seed" in p and isinstance(p["seed"], int):
                p["seed"] = p["seed"] + i
            try:
                img = await pipeline.image_generator.generate_single_image(
                    prompt=text_prompt,
                    reference_image_paths=abs_ref_paths,
                    **p,
                )
                img.save(cpath)
                generated.append(cpath)
            except Exception as e:
                logging.warning("generate_frame_with_custom_prompt candidate %d failed: %s", i, e)

    try:
        run_coro_in_new_loop(_gen())
    except Exception as e:
        return (generated, str(e))

    if not generated:
        return (generated, "所有候选生成均失败")
    return (generated, None)


def generate_composite_frame_with_custom_prompt(
    working_dir: str,
    shot_idx: int,
    text_prompt: str,
    reference_image_paths: List[str],
    count: int,
    version: int,
    config: Dict,
) -> Tuple[List[str], Optional[str]]:
    """grid2v：用自定义「最终合成图 prompt」+ 现有参考图重新生成整张宫格合成图。

    与 generate_frame_with_custom_prompt 同构 —— 直接调 image_generator（跳过
    CompositeGridGenerator 的 prompt 构建/LLM 重锚定），产物落到
    ``{shot_dir}/composite_grid_edits/v{version}/candidate_i.png``。
    切分 panels / 更新 composite_grid_config / 同步 first_frame.png 由调用方
    （dramachain_agent.web.routes.edit._bg_composite_grid_edit）在「应用」时完成。

    返回 (生成的文件路径列表, error_message)。
    """
    from dramachain_agent.pipelines.script2video_pipeline import Script2VideoPipeline

    count = max(1, min(count, 5))
    shot_dir = os.path.join(working_dir, "shots", f"{shot_idx}")
    edit_dir = os.path.join(shot_dir, "composite_grid_edits", f"v{version}")
    os.makedirs(edit_dir, exist_ok=True)

    temp_config_path = os.path.join(working_dir, ".temp_config.yaml")
    cfg = dict(config or {})
    cfg["working_dir"] = working_dir
    save_config(cfg, temp_config_path)
    pipeline = Script2VideoPipeline.init_from_config(config_path=temp_config_path)

    from dramachain_agent.web.config import WORK_DIR
    abs_ref_paths = []
    for rp in reference_image_paths:
        p = rp if os.path.isabs(rp) else os.path.join(WORK_DIR, rp)
        if os.path.isfile(p):
            abs_ref_paths.append(p)

    params = dict(pipeline.image_inference_params or {})
    generated: List[str] = []

    async def _gen():
        # 自由编辑：审核拦截不重试（与底层 generate_single_image 的重试判定处于同一
        # task 上下文，确保跨 to_thread / 新事件循环后仍生效）。用户会自行改 prompt，
        # 对同一被拦 prompt 空转重试只会让前端长时间「生成中」。
        from dramachain_agent.utils.retry import free_edit_no_moderation_retry
        free_edit_no_moderation_retry.set(True)
        for i in range(count):
            cpath = os.path.join(edit_dir, f"candidate_{i}.png")
            p = dict(params)
            if "seed" in p and isinstance(p["seed"], int):
                p["seed"] = p["seed"] + i
            try:
                img = await pipeline.image_generator.generate_single_image(
                    prompt=text_prompt,
                    reference_image_paths=abs_ref_paths,
                    **p,
                )
                img.save(cpath)
                generated.append(cpath)
            except Exception as e:
                logging.warning(
                    "generate_composite_frame_with_custom_prompt candidate %d failed: %s",
                    i, e,
                )

    try:
        run_coro_in_new_loop(_gen())
    except Exception as e:
        return (generated, str(e))

    if not generated:
        return (generated, "所有候选生成均失败")
    return (generated, None)


def generate_panel_frame_with_custom_prompt(
    working_dir: str,
    shot_idx: int,
    panel_idx: int,
    text_prompt: str,
    reference_image_paths: List[str],
    count: int,
    version: int,
    config: Dict,
) -> Tuple[List[str], Optional[str]]:
    """keyframe2v：用自定义 prompt + 该 panel 现有参考图重生成单张关键帧 panel。

    产物落到 ``{shot_dir}/panel_{panel_idx}_edits/v{version}/candidate_i.png``。
    复制为 grid_panels/panel_{idx}.png / 更新 grid_config / 同步 first_frame.png
    由调用方（dramachain_agent.web.routes.edit._bg_panel_frame_edit）在「应用」时完成。

    返回 (生成的文件路径列表, error_message)。
    """
    from dramachain_agent.pipelines.script2video_pipeline import Script2VideoPipeline

    count = max(1, min(count, 5))
    shot_dir = os.path.join(working_dir, "shots", f"{shot_idx}")
    edit_dir = os.path.join(shot_dir, f"panel_{panel_idx}_edits", f"v{version}")
    os.makedirs(edit_dir, exist_ok=True)

    temp_config_path = os.path.join(working_dir, ".temp_config.yaml")
    cfg = dict(config or {})
    cfg["working_dir"] = working_dir
    save_config(cfg, temp_config_path)
    pipeline = Script2VideoPipeline.init_from_config(config_path=temp_config_path)

    from dramachain_agent.web.config import WORK_DIR
    abs_ref_paths = []
    for rp in reference_image_paths:
        p = rp if os.path.isabs(rp) else os.path.join(WORK_DIR, rp)
        if os.path.isfile(p):
            abs_ref_paths.append(p)

    params = dict(pipeline.image_inference_params or {})
    generated: List[str] = []

    async def _gen():
        # 自由编辑：审核拦截不重试（与底层 generate_single_image 的重试判定处于同一
        # task 上下文，确保跨 to_thread / 新事件循环后仍生效）。用户会自行改 prompt，
        # 对同一被拦 prompt 空转重试只会让前端长时间「生成中」。
        from dramachain_agent.utils.retry import free_edit_no_moderation_retry
        free_edit_no_moderation_retry.set(True)
        for i in range(count):
            cpath = os.path.join(edit_dir, f"candidate_{i}.png")
            p = dict(params)
            if "seed" in p and isinstance(p["seed"], int):
                p["seed"] = p["seed"] + i
            try:
                img = await pipeline.image_generator.generate_single_image(
                    prompt=text_prompt,
                    reference_image_paths=abs_ref_paths,
                    **p,
                )
                img.save(cpath)
                generated.append(cpath)
            except Exception as e:
                logging.warning(
                    "generate_panel_frame_with_custom_prompt candidate %d failed: %s",
                    i, e,
                )

    try:
        run_coro_in_new_loop(_gen())
    except Exception as e:
        return (generated, str(e))

    if not generated:
        return (generated, "所有候选生成均失败")
    return (generated, None)


def edit_reference_image(
    working_dir: str,
    shot_idx: int,
    frame_type: str,
    source_image_path: str,
    edit_instruction: str,
    version: int,
    config: Dict,
) -> Tuple[Optional[str], Optional[str]]:
    """使用 AI 编辑参考图：基于原图 + 指令生成新参考图。

    返回 (新图路径, error_message)。
    """
    from dramachain_agent.pipelines.script2video_pipeline import Script2VideoPipeline

    shot_dir = os.path.join(working_dir, "shots", f"{shot_idx}")
    edit_dir = os.path.join(shot_dir, f"{frame_type}_edits", f"v{version}")
    os.makedirs(edit_dir, exist_ok=True)

    from dramachain_agent.web.config import WORK_DIR
    abs_src = source_image_path if os.path.isabs(source_image_path) else os.path.join(WORK_DIR, source_image_path)
    if not os.path.isfile(abs_src):
        return (None, f"原图不存在: {source_image_path}")

    temp_config_path = os.path.join(working_dir, ".temp_config.yaml")
    cfg = dict(config or {})
    cfg["working_dir"] = working_dir
    save_config(cfg, temp_config_path)
    pipeline = Script2VideoPipeline.init_from_config(config_path=temp_config_path)

    params = dict(pipeline.image_inference_params or {})
    result_path: Optional[str] = None

    existing = [f for f in os.listdir(edit_dir) if f.startswith("ref_edited_")] if os.path.isdir(edit_dir) else []
    idx = len(existing)
    out_path = os.path.join(edit_dir, f"ref_edited_{idx}.png")

    async def _gen():
        nonlocal result_path
        img = await pipeline.image_generator.generate_single_image(
            prompt=edit_instruction,
            reference_image_paths=[abs_src],
            **params,
        )
        img.save(out_path)
        result_path = out_path

    try:
        run_coro_in_new_loop(_gen())
    except Exception as e:
        return (None, str(e))

    return (result_path, None)


def generate_character_portrait_with_custom_prompt(
    working_dir: str,
    char_dir_name: str,
    text_prompt: str,
    reference_image_paths: List[str],
    style: str,
    version: int,
    config: Dict,
) -> Tuple[Dict[str, str], Optional[str]]:
    """Generate a portrait group (front/side/back) with a custom prompt.

    Returns ({view: abs_path, ...}, error_message).
    Products are saved to {char_dir}/portrait_edits/v{version}/.
    """
    from dramachain_agent.pipelines.script2video_pipeline import Script2VideoPipeline

    char_dir = os.path.join(working_dir, "character_portraits", char_dir_name)
    edit_dir = os.path.join(char_dir, "portrait_edits", f"v{version}")
    os.makedirs(edit_dir, exist_ok=True)

    temp_config_path = os.path.join(working_dir, ".temp_config.yaml")
    cfg = dict(config or {})
    cfg["working_dir"] = working_dir
    save_config(cfg, temp_config_path)
    pipeline = Script2VideoPipeline.init_from_config(config_path=temp_config_path)

    from dramachain_agent.web.config import WORK_DIR
    abs_ref_paths = []
    for rp in reference_image_paths:
        p = rp if os.path.isabs(rp) else os.path.join(WORK_DIR, rp)
        if os.path.isfile(p):
            abs_ref_paths.append(p)

    params = dict(pipeline.image_inference_params or {})
    results: Dict[str, str] = {}

    async def _gen():
        front_path = os.path.join(edit_dir, "front.png")
        p = dict(params)
        portrait_instructions = (
            "Generate a full-body, front-view portrait with a pure white background. "
            "The character should be centered in the image, occupying most of the frame. "
            "Gazing straight ahead. Standing with arms relaxed at sides. Natural expression."
        )
        front_prompt = f"{portrait_instructions}\n{text_prompt}"
        if style:
            front_prompt += f"\nStyle: {style}"
        try:
            img = await pipeline.image_generator.generate_single_image(
                prompt=front_prompt,
                reference_image_paths=abs_ref_paths,
                **p,
            )
            img.save(front_path)
            results["front"] = front_path
        except Exception as e:
            logging.warning("character portrait edit front failed: %s", e)
            raise RuntimeError(f"Front portrait generation failed: {e}")

        from dramachain_agent.agents.character_portraits_generator import prompt_template_side, prompt_template_back
        parts = char_dir_name.split("_", 1)
        identifier = parts[1] if len(parts) > 1 else char_dir_name

        async def _gen_side():
            side_path = os.path.join(edit_dir, "side.png")
            side_prompt = prompt_template_side.format(identifier=identifier)
            try:
                img_s = await pipeline.image_generator.generate_single_image(
                    prompt=side_prompt,
                    reference_image_paths=[front_path],
                    **params,
                )
                img_s.save(side_path)
                results["side"] = side_path
            except Exception as e:
                logging.warning("character portrait edit side failed: %s", e)

        async def _gen_back():
            back_path = os.path.join(edit_dir, "back.png")
            back_prompt = prompt_template_back.format(identifier=identifier)
            try:
                img_b = await pipeline.image_generator.generate_single_image(
                    prompt=back_prompt,
                    reference_image_paths=[front_path],
                    **params,
                )
                img_b.save(back_path)
                results["back"] = back_path
            except Exception as e:
                logging.warning("character portrait edit back failed: %s", e)

        await asyncio.gather(_gen_side(), _gen_back(), return_exceptions=True)

    try:
        run_coro_in_new_loop(_gen())
    except Exception as e:
        return (results, str(e))

    if "front" not in results:
        return (results, "Front portrait generation failed — side/back skipped.")
    return (results, None)


def generate_video_with_custom_prompt(
    working_dir: str,
    shot_idx: int,
    text_prompt: str,
    count: int,
    version: int,
    config: Dict,
) -> Tuple[List[str], Optional[str]]:
    """使用用户自定义 prompt 重新生成视频。

    返回 (生成的视频路径列表, error_message)。
    产物落盘到 {shot_dir}/video_edits/v{version}/ 目录。

    支持所有三种视频生成模式（与 web/routes/edit.py:_ensure_original_snapshot
    判定逻辑对齐，避免漂移）：
      - multiref2v：参考图取 video_candidates/index.json 的 reference_frames
        （角色 portrait + 关键元素图），video_mode=refimg2v；
      - grid2v / keyframe2v：参考图取宫格切片或独立关键帧 panel 路径，
        video_mode=refimg2v；
      - standard：保留原 ff2v / flf2v 行为，依赖 first_frame.png /
        last_frame.png。
    """
    from dramachain_agent.pipelines.script2video_pipeline import Script2VideoPipeline
    from dramachain_agent.interfaces import ShotDescription

    count = max(1, min(count, 3))
    shot_dir = os.path.join(working_dir, "shots", f"{shot_idx}")
    edit_dir = os.path.join(shot_dir, "video_edits", f"v{version}")
    os.makedirs(edit_dir, exist_ok=True)

    shot_desc_path = os.path.join(shot_dir, "shot_description.json")
    if not os.path.exists(shot_desc_path):
        return ([], f"shot_description.json 不存在: {shot_desc_path}")
    try:
        with open(shot_desc_path, "r", encoding="utf-8") as f:
            shot_desc_raw = json.load(f)
        shot_description = ShotDescription.model_validate(shot_desc_raw)
    except Exception as e:
        return ([], f"读取 shot_description.json 失败: {e}")

    # ── 模式判定（与 web/routes/edit.py:_ensure_original_snapshot 对齐）──
    vc_index_path = os.path.join(shot_dir, "video_candidates", "index.json")
    vc_index = {}
    if os.path.isfile(vc_index_path):
        try:
            with open(vc_index_path, "r", encoding="utf-8") as _f:
                vc_index = json.load(_f) or {}
        except Exception:
            vc_index = {}
    is_multiref = bool(vc_index.get("multiref"))

    # Fallback: if index.json doesn't exist or lacks multiref flag, check
    # .temp_config.yaml — the task may be multiref but video hasn't been
    # generated yet for this shot (e.g., user editing prompt before first run).
    if not is_multiref:
        _tc_path = os.path.join(working_dir, ".temp_config.yaml")
        if os.path.isfile(_tc_path):
            try:
                with open(_tc_path, "r", encoding="utf-8") as _f:
                    _tc = yaml.safe_load(_f) or {}
                _mr_cfg = _tc.get("multiref") or {}
                if isinstance(_mr_cfg, dict) and _mr_cfg.get("enabled"):
                    is_multiref = True
            except Exception:
                pass
    internal_cuts = shot_desc_raw.get("internal_cuts") or []
    is_grid = (not is_multiref) and bool(internal_cuts)
    grid_cfg = shot_desc_raw.get("grid_config") or {}
    is_keyframe2v = is_grid and grid_cfg.get("_strategy") == "keyframe2v"

    frame_paths: List[str] = []

    if is_multiref:
        # 多参考：reference_frames 可能是 working_dir 相对路径，也可能是 http(s) URL
        for rel_p in (vc_index.get("reference_frames") or []):
            if not isinstance(rel_p, str) or not rel_p:
                continue
            if rel_p.startswith(("http://", "https://")):
                frame_paths.append(rel_p)
                continue
            abs_p = rel_p if os.path.isabs(rel_p) else os.path.join(working_dir, rel_p)
            if os.path.isfile(abs_p):
                frame_paths.append(abs_p)
        # Fallback: if index.json has no reference_frames (video never generated
        # for this shot), build them from character_portraits + key_elements —
        # same sources the pipeline would use.
        if not frame_paths:
            # Collect character portraits (front view)
            _portraits_dir = os.path.join(working_dir, "character_portraits")
            if os.path.isdir(_portraits_dir):
                for _cdir in sorted(os.listdir(_portraits_dir)):
                    _fp = os.path.join(_portraits_dir, _cdir, "front.png")
                    if os.path.isfile(_fp):
                        frame_paths.append(_fp)
            # Collect key_element images referenced by this shot
            _ke_ids = shot_desc_raw.get("key_element_ids") or []
            if _ke_ids:
                _ke_reg_path = os.path.join(working_dir, "key_elements_registry.json")
                if os.path.isfile(_ke_reg_path):
                    try:
                        with open(_ke_reg_path, "r", encoding="utf-8") as _f:
                            _ke_reg = json.load(_f) or []
                        if isinstance(_ke_reg, list):
                            _ke_by_id = {e.get("element_id"): e for e in _ke_reg if isinstance(e, dict)}
                        else:
                            _ke_by_id = _ke_reg if isinstance(_ke_reg, dict) else {}
                        for _kid in _ke_ids:
                            _entry = _ke_by_id.get(_kid)
                            if not _entry:
                                continue
                            _paths = _entry.get("image_paths") or {}
                            _img = _paths.get("front") or _entry.get("image_path") or ""
                            if _img:
                                _abs = _img if os.path.isabs(_img) else os.path.join(working_dir, _img)
                                if os.path.isfile(_abs):
                                    frame_paths.append(_abs)
                    except Exception:
                        pass
        if not frame_paths:
            return ([], "multiref 模式：参考图为空（video_candidates/index.json 缺失且角色/关键元素图未就位）")
        video_mode = "refimg2v"
    elif is_grid:
        if is_keyframe2v:
            # 路线 B：N 张独立关键帧
            for rel_p in (grid_cfg.get("panel_paths") or []):
                if not isinstance(rel_p, str) or not rel_p:
                    continue
                abs_p = rel_p if os.path.isabs(rel_p) else os.path.join(working_dir, rel_p)
                if os.path.isfile(abs_p):
                    frame_paths.append(abs_p)
        else:
            # 路线 A (grid2v)：合成图切片
            _cgc = shot_desc_raw.get("composite_grid_config") or {}
            for rel_p in (_cgc.get("cropped_panel_paths") or []):
                if not isinstance(rel_p, str) or not rel_p:
                    continue
                abs_p = rel_p if os.path.isabs(rel_p) else os.path.join(working_dir, rel_p)
                if os.path.isfile(abs_p):
                    frame_paths.append(abs_p)
            # 兜底：cfg 未持久化 cropped_panel_paths 时扫盘 grid_panels/
            if not frame_paths:
                _panels_dir = os.path.join(shot_dir, "grid_panels")
                if os.path.isdir(_panels_dir):
                    try:
                        for fn in sorted(
                            (f for f in os.listdir(_panels_dir)
                             if f.startswith("panel_") and f.endswith((".png", ".jpg", ".webp"))),
                            key=lambda p: int(os.path.splitext(p)[0].split("_")[-1]),
                        ):
                            frame_paths.append(os.path.join(_panels_dir, fn))
                    except Exception:
                        pass
        if not frame_paths:
            return ([], f"宫格模式：参考 panel 路径为空（route={'keyframe2v' if is_keyframe2v else 'grid2v'}）")
        video_mode = "refimg2v"
    else:
        # 标准模式：ff2v / flf2v
        requires_last_frame = shot_requires_last_frame(shot_description)
        first_frame_path = os.path.join(shot_dir, "first_frame.png")
        last_frame_path = os.path.join(shot_dir, "last_frame.png")
        if not os.path.isfile(first_frame_path):
            return ([], "首帧不存在，无法生成视频")
        frame_paths = [first_frame_path]
        if requires_last_frame and os.path.isfile(last_frame_path):
            video_mode = "flf2v"
            frame_paths.append(last_frame_path)
        else:
            video_mode = "ff2v"

    temp_config_path = os.path.join(working_dir, ".temp_config.yaml")
    cfg = dict(config or {})
    cfg["working_dir"] = working_dir
    save_config(cfg, temp_config_path)
    pipeline = Script2VideoPipeline.init_from_config(config_path=temp_config_path)

    durations_path = os.path.join(working_dir, "shot_durations.json")
    if pipeline.adaptive_duration and os.path.isfile(durations_path):
        try:
            with open(durations_path, "r", encoding="utf-8") as _f:
                pipeline.shot_durations = {int(k): int(v) for k, v in json.load(_f).items()}
        except Exception:
            pass

    vparams = dict(pipeline.video_inference_params or {})
    if pipeline.adaptive_duration and shot_idx in pipeline.shot_durations:
        pipeline._apply_adaptive_duration(vparams, shot_idx, video_mode)

    final_prompt = text_prompt
    style_path = os.path.join(working_dir, "style.txt")
    if os.path.isfile(style_path):
        try:
            with open(style_path, "r", encoding="utf-8") as _sf:
                _style_text = _sf.read().strip()
            if _style_text and f"视频风格要求：{_style_text}" not in final_prompt:
                final_prompt = f"{final_prompt}\n视频风格要求：{_style_text}"
        except Exception:
            pass

    generated: List[str] = []

    async def _gen():
        for i in range(count):
            cpath = os.path.join(edit_dir, f"video_{i}.mp4")
            p = dict(vparams)
            if "seed" in p and isinstance(p["seed"], int):
                p["seed"] = p["seed"] + i
            try:
                video_output = await pipeline.video_generator.generate_single_video(
                    prompt=final_prompt,
                    reference_image_paths=frame_paths,
                    mode=video_mode,
                    **p,
                )
                video_output.save(cpath)
                generated.append(cpath)
            except Exception as e:
                logging.warning("generate_video_with_custom_prompt candidate %d failed: %s", i, e)

    try:
        run_coro_in_new_loop(_gen())
    except Exception as e:
        return (generated, str(e))

    if not generated:
        return (generated, "所有视频候选生成均失败")

    invalidate_final_delivery_outputs(working_dir)
    return (generated, None)


def regenerate_character_portrait_candidate_group(
    working_dir: str,
    identifier_in_scene: str,
    character_idx: Optional[int],
    candidate_id: int,
    style: str,
    config: Dict,
) -> Tuple[int, Optional[str]]:
    """
    重抽某一组角色肖像候选。
    每组按 front_i -> side_i -> back_i 顺序生成，并让 side/back 参考同组 front。
    """
    from dramachain_agent.pipelines.script2video_pipeline import Script2VideoPipeline
    from dramachain_agent.interfaces import CharacterInScene
    from dramachain_agent.agents.character_portraits_generator import (
        prompt_template_front,
        prompt_template_side,
        prompt_template_back,
    )

    characters_path = os.path.join(working_dir, "characters.json")
    if not os.path.exists(characters_path):
        return (0, f"characters.json 不存在: {characters_path}")

    try:
        with open(characters_path, "r", encoding="utf-8") as f:
            characters = [CharacterInScene.model_validate(c) for c in json.load(f)]
    except Exception as e:
        return (0, f"读取 characters.json 失败: {e}")

    target = None
    if isinstance(character_idx, int):
        for c in characters:
            if getattr(c, "idx", None) == character_idx:
                target = c
                break
    if target is None:
        for c in characters:
            if c.identifier_in_scene == identifier_in_scene:
                target = c
                break
    if target is None:
        return (0, f"未找到角色: {identifier_in_scene}")

    portrait_dir_name = resolve_character_portrait_dir_name(working_dir, target.idx, target.identifier_in_scene)
    if not portrait_dir_name:
        portrait_dir_name = f"{target.idx}_{target.identifier_in_scene}"
    character_dir = os.path.join(working_dir, "character_portraits", portrait_dir_name)
    os.makedirs(character_dir, exist_ok=True)

    candidate_dirs: Dict[str, str] = {}
    for view_key in CHARACTER_VIEW_KEYS:
        candidate_dir = os.path.join(character_dir, f"{view_key}_candidates")
        os.makedirs(candidate_dir, exist_ok=True)
        candidate_dirs[view_key] = candidate_dir
        for ext in (".png", ".jpg", ".jpeg"):
            try:
                p = os.path.join(candidate_dir, f"candidate_{candidate_id}{ext}")
                if os.path.exists(p):
                    os.remove(p)
            except Exception:
                pass
        try:
            failed_path = os.path.join(candidate_dir, f"candidate_{candidate_id}_FAILED.txt")
            if os.path.exists(failed_path):
                os.remove(failed_path)
        except Exception:
            pass

    temp_config_path = os.path.join(working_dir, ".temp_config.yaml")
    cfg = dict(config or {})
    cfg["working_dir"] = working_dir
    save_config(cfg, temp_config_path)
    pipeline = Script2VideoPipeline.init_from_config(config_path=temp_config_path)

    try:
        import time as _time

        seed = (pipeline.image_inference_params or {}).get("seed")
        if isinstance(seed, int):
            pipeline.image_inference_params = dict(pipeline.image_inference_params or {})
            pipeline.image_inference_params["seed"] = seed + (int(_time.time() * 1000) % 1000000)
    except Exception:
        pass

    def _build_prompt(view_key: str) -> str:
        if view_key == "front":
            features = target.static_features or ""
            return prompt_template_front.format(
                identifier=target.identifier_in_scene,
                features=features,
                style=style,
            )
        if view_key == "side":
            return prompt_template_side.format(identifier=target.identifier_in_scene)
        return prompt_template_back.format(identifier=target.identifier_in_scene)

    async def _generate_one(view_key: str, front_ref_path: Optional[str] = None) -> Optional[str]:
        candidate_dir = candidate_dirs[view_key]
        candidate_path = os.path.join(candidate_dir, f"candidate_{candidate_id}.png")
        failed_marker = os.path.join(candidate_dir, f"candidate_{candidate_id}_FAILED.txt")
        base_params = dict(pipeline.image_inference_params or {})
        base_seed = base_params.get("seed") if isinstance(base_params.get("seed"), int) else None
        if base_seed is not None:
            base_params["seed"] = base_seed + candidate_id

        try:
            prompt = _build_prompt(view_key)
            if view_key == "front":
                img = await pipeline.image_generator.generate_single_image(
                    prompt=prompt,
                    **base_params,
                )
            else:
                if not front_ref_path:
                    raise FileNotFoundError("缺少同组 front 参考图。")
                img = await pipeline.image_generator.generate_single_image(
                    prompt=prompt,
                    reference_image_paths=[front_ref_path],
                    **base_params,
                )
            if img is None:
                raise RuntimeError("image generator returned None")
            img.save(candidate_path)
            try:
                if os.path.exists(failed_marker):
                    os.remove(failed_marker)
            except Exception:
                pass
            return candidate_path
        except Exception as e:
            try:
                with open(failed_marker, "w", encoding="utf-8") as f:
                    f.write(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}]\n")
                    f.write(f"{type(e).__name__}: {e}\n")
            except Exception:
                pass
            raise

    async def _regen():
        front_path = await _generate_one("front")
        await _generate_one("side", front_ref_path=front_path)
        await _generate_one("back", front_ref_path=front_path)

    try:
        run_coro_in_new_loop(_regen())
    except Exception as e:
        failed_path = os.path.join(character_dir, f"group_{candidate_id}_regen_FAILED.txt")
        try:
            with open(failed_path, "w", encoding="utf-8") as f:
                f.write(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}]\n")
                f.write(f"{type(e).__name__}: {e}\n")
        except Exception:
            pass
        return (candidate_id, str(e))

    try:
        selection_map = load_character_portrait_selection_map(working_dir)
        if not isinstance(selection_map, dict):
            selection_map = {}

        current_item = _resolve_char_selection_item(selection_map, portrait_dir_name, target.identifier_in_scene)
        if not isinstance(current_item, dict):
            current_item = {}
            selection_map[portrait_dir_name] = current_item

        group_candidate_ids = get_character_portrait_group_candidate_ids(character_dir)
        selected_group_id = resolve_selected_character_portrait_group_candidate_id(
            selection_map,
            portrait_dir_name,
            target.identifier_in_scene,
            group_candidate_ids,
        )
        if selected_group_id is None:
            if candidate_id in group_candidate_ids:
                selected_group_id = candidate_id
            elif 0 in group_candidate_ids:
                selected_group_id = 0
            elif group_candidate_ids:
                selected_group_id = group_candidate_ids[0]

        if selected_group_id is not None:
            for view_key in CHARACTER_VIEW_KEYS:
                current_item[view_key] = selected_group_id

        save_character_portrait_selection_map(working_dir, selection_map)
        apply_character_portrait_selection_map(working_dir, selection_map)
    except Exception:
        pass

    return (candidate_id, None)


