"""Cross-task artifact reuse: copy a finished run's artifacts into a new working dir.

Used by the batch runners (``reuse_source_dir`` / ``reuse_stage``) and by the web
backend; must not depend on the web package.
"""

import json
import os
import shutil

from dramachain_agent import paths

_REUSE_CHARACTERS_TOP_FILES = (
    "characters.json",
    "character_portraits_registry.json",
    # multiref2v: key_elements_registry.json 是与角色 portrait 同一阶段产出的
    # LLM-text + image 复合产物（KeyElementsExtractor 决定列表，
    # KeyElementImageGenerator 渲染 scene/prop 参考图）。任何"复用 characters"
    # 档以上的复用模式，都应同时带上它，否则 fork 后会重新做一次 LLM 抽取
    # + 重新生成全部元素图，纯粹浪费 token 与图像 API 调用。
    "key_elements_registry.json",
)
_REUSE_FRAMES_TOP_FILES = (
    "storyboard.json",
    "camera_tree.json",
    # 自适应分镜时长（LLM 估算结果，与分镜同源、与被对比的视频模型无关）。随分镜一并复用，
    # 否则每个复用分支会各自重跑 DurationEstimator（LLM 不确定）→ 同一分镜的视频时长在
    # 各视频模型间漂移。复用后估算统一，再由 _clamp_duration 按各模型 supported_durations
    # 收敛（跨时长能力桶的差异属固有，由分桶/ max_shot_duration_override 处理）。
    "shot_durations.json",
    "frame_selection.json",
    # 历史遗留：早期 smartref2v 用 shot_inheritance.json 存镜头继承关系（现已改为
    # 直接复用摄像机树父节点，不再产出此文件）。保留在清单里仅为兼容旧任务复用——
    # 文件不存在时 copy 静默跳过，对新任务无影响。
    "shot_inheritance.json",
)
_REUSE_VIDEOS_TOP_FILES = (
    "selection.json",
)


def copy_reuse_artifacts(source_dir: str, target_dir: str, reuse_stage: str):
    """Copy pipeline artifacts from a completed subtask to a new working dir.

    ``reuse_stage`` controls how much is copied:
      - "llm_text": LLM text artifacts only (characters.json, storyboard.json,
        camera_tree.json, shots/*/shot_description.json, script_reference_images*)
        — no character_portraits, no frames, no videos. Use when swapping the
        Image model while keeping all LLM-produced text designs.
      - "characters": characters + character_portraits (but NOT storyboard/camera_tree)
      - "frames": characters + storyboard/frames
      - "videos": characters + storyboard/frames + videos
    """
    if reuse_stage not in ("llm_text", "characters", "frames", "videos"):
        raise ValueError(f"Invalid reuse_stage: {reuse_stage}")

    os.makedirs(target_dir, exist_ok=True)

    # --- llm_text: delegate to shared_batch.copy_llm_artifacts ---
    if reuse_stage == "llm_text":
        from dramachain_agent.shared_batch import copy_llm_artifacts
        copy_llm_artifacts(source_dir, target_dir)
        _fix_reuse_paths(target_dir, source_dir)
        return

    stage_levels = ["characters", "frames", "videos"]
    level = stage_levels.index(reuse_stage)

    # --- characters ---
    for fname in _REUSE_CHARACTERS_TOP_FILES:
        src = os.path.join(source_dir, fname)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(target_dir, fname))

    # 复用整体 registry 后，把 _inherited=True 标记剥掉。这些标记来自源任务
    # 自己的跨集继承历史（例如：ep2 当年自己从 ep1 继承了 1 条场景，registry
    # 里就有 1 条 _inherited=True 条目）。把它们原样拷到新任务后，pipeline 的
    # _extract_key_elements 会读到 has_inherited=True → fall through 触发 LLM
    # 重新抽取，进而把 reuse 拷过来的非 _inherited 条目整片覆盖掉（pre-persist
    # 只保留 _inherited 条目 + LLM 新抽出的条目）。具体表现：
    #   - 用户期望 reuse 5 个场景 → 实际只剩 1 个 inherited + N 个本集 LLM
    #     重新抽的（场景名甚至会变）
    #   - 进度显示从 4/4 ✓ "跳"到 2/2 → 5/5（registry 在 LLM pre-persist 时
    #     被重写一次又一次）
    # 剥掉 _inherited 标记后，registry 里所有条目都视为"本任务自己产出"，
    # pipeline 走"完全复用 → return cached_list"分支，跳过 LLM 抽取与生图。
    src_ke_registry = os.path.join(source_dir, "key_elements_registry.json")
    if os.path.isfile(src_ke_registry):
        dst_ke_registry = os.path.join(target_dir, "key_elements_registry.json")
        try:
            with open(dst_ke_registry, "r", encoding="utf-8") as f:
                ke_data = json.load(f)
            stripped = False
            if isinstance(ke_data, list):
                for entry in ke_data:
                    if isinstance(entry, dict) and entry.pop("_inherited", None) is not None:
                        stripped = True
            elif isinstance(ke_data, dict):
                for entry in ke_data.values():
                    if isinstance(entry, dict) and entry.pop("_inherited", None) is not None:
                        stripped = True
            if stripped:
                with open(dst_ke_registry, "w", encoding="utf-8") as f:
                    json.dump(ke_data, f, ensure_ascii=False, indent=2)
        except (OSError, json.JSONDecodeError):
            pass

    src_portraits = os.path.join(source_dir, "character_portraits")
    if os.path.isdir(src_portraits):
        dst_portraits = os.path.join(target_dir, "character_portraits")
        if os.path.exists(dst_portraits):
            shutil.rmtree(dst_portraits)
        shutil.copytree(src_portraits, dst_portraits)

    # multiref2v：key_elements/{scenes,props}/<element_id>/<view>.png 是与
    # character_portraits/ 同一图像生成阶段产出的参考图集合。复用 characters
    # 时一并整目录拷过去，pipeline 的 _extract_key_elements 断点续跑会通过
    # registry 完整性校验直接 return，跳过 LLM 抽取与图像生成。
    src_key_elements = os.path.join(source_dir, "key_elements")
    if os.path.isdir(src_key_elements):
        dst_key_elements = os.path.join(target_dir, "key_elements")
        if os.path.exists(dst_key_elements):
            shutil.rmtree(dst_key_elements)
        shutil.copytree(src_key_elements, dst_key_elements)

    if level < 1:
        _fix_reuse_paths(target_dir, source_dir)
        return

    # --- frames (includes storyboard / camera_tree / shot frames) ---
    for fname in _REUSE_FRAMES_TOP_FILES:
        src = os.path.join(source_dir, fname)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(target_dir, fname))

    src_shots = os.path.join(source_dir, "shots")
    if os.path.isdir(src_shots):
        dst_shots = os.path.join(target_dir, "shots")
        os.makedirs(dst_shots, exist_ok=True)
        for shot_name in sorted(os.listdir(src_shots)):
            src_shot = os.path.join(src_shots, shot_name)
            if not os.path.isdir(src_shot):
                continue
            dst_shot = os.path.join(dst_shots, shot_name)
            os.makedirs(dst_shot, exist_ok=True)

            # shot description
            _copy_if_exists(src_shot, dst_shot, "shot_description.json")

            # frame images, candidates, selector outputs, judge results, edit dirs
            for frame_type in ("first_frame", "last_frame"):
                _copy_if_exists(src_shot, dst_shot, f"{frame_type}.png")
                _copy_dir_if_exists(src_shot, dst_shot, f"{frame_type}_candidates")
                _copy_if_exists(src_shot, dst_shot, f"{frame_type}_selector_output.json")
                _copy_if_exists(src_shot, dst_shot, f"{frame_type}_judge_result.json")
                _copy_dir_if_exists(src_shot, dst_shot, f"{frame_type}_edits")

            # 高级视频生成模式产物（与 ff/lf 互斥共存）：
            #   - grid · grid2v：单张大宫格合成图 composite_grid.png（视频生成
            #     时直接作为 refimg2v 的 reference 图本体）+ grid_panels/panel_<n>.png
            #     （切片，仅供 HITL 编辑界面展示／重抽某一格用，非视频参考图本体）
            #   - grid · keyframe2v：grid_panels/panel_<n>.png（N 张独立关键帧
            #     **本身就是** refimg2v 的 reference 图集合；不会产出 composite_grid.png，
            #     prompt 内会注入 "Cut N" 时序标记）+ 偶有 first_frame.png 用作 UI 缩略
            #   - multiref2v：本 shot 目录下没有任何帧图（pipeline 在 multiref
            #     stage 跳过 shot 级图像生成）；元素图全部在 task 顶层 key_elements/
            #     目录，已在上游 characters 块整目录 copy 过去
            # frames 档复用必须把这两类 grid 产物都尝试拷过去（_copy_if_exists 对
            # 不存在的文件是 no-op）：keyframe2v 任务 composite_grid.png 不存在
            # 就跳过；grid2v 任务 composite_grid.png 一定有就被拷走。grid_panels/
            # 在两条路线下都有产物（grid2v 是切片，keyframe2v 是关键帧本体）。
            _copy_if_exists(src_shot, dst_shot, "composite_grid.png")
            _copy_dir_if_exists(src_shot, dst_shot, "grid_panels")

            _copy_filtered_edit_history(src_shot, dst_shot, reuse_stage)

            # frames/videos 档复用时图像不变（同一 Image 模型；换 Image 的 llm_text 复用走
            # copy_llm_artifacts，派生缓存在那里剥离）。锚点改写（_anchored_motion_desc /
            # _anchored_visual_descs）与参考图 bundle（_resolved_ref_bundle）与被对比的视频
            # 模型无关，所以**保留**源任务的这些派生缓存 —— 视频模型对比（变 Video）下桶内各
            # 视频模型从同一源继承同一份锚点 → 视频提示词字节级一致。
            # 兜底：若目标视频模型的 max_reference_images 与源不一致（bundle 超出当前 cap），
            # 视频阶段 _load_prepared_multiref_prompt 会按当前 cap 校验并回退分支内重算，
            # 不会把超额参考图硬塞给小 cap 模型。

    if level < 2:
        _fix_reuse_paths(target_dir, source_dir)
        return

    # --- videos ---
    for fname in _REUSE_VIDEOS_TOP_FILES:
        src = os.path.join(source_dir, fname)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(target_dir, fname))

    if os.path.isdir(src_shots):
        dst_shots = os.path.join(target_dir, "shots")
        for shot_name in sorted(os.listdir(src_shots)):
            src_shot = os.path.join(src_shots, shot_name)
            if not os.path.isdir(src_shot):
                continue
            dst_shot = os.path.join(dst_shots, shot_name)
            os.makedirs(dst_shot, exist_ok=True)

            _copy_if_exists(src_shot, dst_shot, "video.mp4")
            _copy_dir_if_exists(src_shot, dst_shot, "video_candidates")
            _copy_if_exists(src_shot, dst_shot, "video_judge_result.json")
            _copy_if_exists(src_shot, dst_shot, "video_selector_output.json")
            _copy_dir_if_exists(src_shot, dst_shot, "video_edits")

    _fix_reuse_paths(target_dir, source_dir)


def _copy_if_exists(src_parent: str, dst_parent: str, name: str):
    src = os.path.join(src_parent, name)
    if os.path.isfile(src):
        shutil.copy2(src, os.path.join(dst_parent, name))


def _copy_dir_if_exists(src_parent: str, dst_parent: str, name: str):
    src = os.path.join(src_parent, name)
    if os.path.isdir(src):
        dst = os.path.join(dst_parent, name)
        if os.path.exists(dst):
            shutil.rmtree(dst)
        shutil.copytree(src, dst)


def _copy_filtered_edit_history(src_shot: str, dst_shot: str, reuse_stage: str):
    """Copy edit_history.json, keeping only entries for the reused stages."""
    src = os.path.join(src_shot, "edit_history.json")
    if not os.path.isfile(src):
        return
    try:
        with open(src, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return
    if not isinstance(data, dict):
        return

    if reuse_stage == "llm_text":
        allowed = set()  # llm_text: no edit history (no portraits/frames/videos reused)
    elif reuse_stage == "frames":
        allowed = {"first_frame", "last_frame"}
    else:
        allowed = {"first_frame", "last_frame", "video"}
    data["entries"] = [e for e in data.get("entries", []) if e.get("edit_target") in allowed]
    av = data.get("applied_versions")
    if isinstance(av, dict):
        data["applied_versions"] = {k: v for k, v in av.items() if k in allowed}

    dst = os.path.join(dst_shot, "edit_history.json")
    with open(dst, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def _fix_reuse_paths(target_dir: str, source_dir: str):
    """Replace source_dir references in JSON files with target_dir.

    Handles both absolute paths and relative paths (relative to WORK_DIR).
    """
    src_prefix = source_dir.rstrip("/")
    dst_prefix = target_dir.rstrip("/")
    if src_prefix == dst_prefix:
        return

    # Also compute relative-path variants (relative to WORK_DIR)
    work_dir = paths.work_dir().rstrip("/")
    src_rel = os.path.relpath(src_prefix, work_dir) if src_prefix.startswith(work_dir) else None
    dst_rel = os.path.relpath(dst_prefix, work_dir) if dst_prefix.startswith(work_dir) else None

    for root, _dirs, files in os.walk(target_dir):
        for fname in files:
            if not fname.endswith(".json"):
                continue
            fpath = os.path.join(root, fname)
            try:
                with open(fpath, "r", encoding="utf-8") as f:
                    content = f.read()
                changed = False
                # Fix absolute paths
                if src_prefix in content:
                    content = content.replace(src_prefix, dst_prefix)
                    changed = True
                # Fix relative paths (e.g. in edit_history.json)
                if src_rel and dst_rel and src_rel in content:
                    content = content.replace(src_rel, dst_rel)
                    changed = True
                if changed:
                    with open(fpath, "w", encoding="utf-8") as f:
                        f.write(content)
            except Exception:
                pass
