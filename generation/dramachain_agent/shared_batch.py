#!/usr/bin/env python3
"""
DramaChain Agent 共享阶段批量执行 CLI

固定前序组件只执行一次（共享产物），后续可变组件分叉并行执行，避免重复计算。
组件顺序：LLM → Image → Video。

分叉规则（按组件值的数量自动判断）：
  - 单值 = 固定，多值 = 可变
  - LLM 固定 + Image/Video 可变 → 共享 LLM 产物（角色/分镜/摄像机树）
  - LLM+Image 固定 + Video 可变 → 共享 LLM+Image 产物（含角色肖像和帧图）
  - 全部固定 → 等效单次 pipeline

用法:
  # 使用 YAML 配置文件（推荐）
  dramachain-agent shared --config examples/shared_batch.yaml

  # 命令行覆盖参数
  dramachain-agent shared --config examples/shared_batch.yaml \\
    --task-name "共享测试" --parallel 4

  # 直接指定组件（LLM + Image 固定，Video 可变）
  dramachain-agent shared \\
    --task-name "共享测试" \\
    --llm gpt_5_5.yaml \\
    --image gpt_image_2.yaml \\
    --video seedance_2_5.yaml wan_3_0.yaml \\
    --script-dataset examples/script_dataset.json

  # 只固定 LLM，Image + Video 均可变
  dramachain-agent shared \\
    --task-name "LLM共享测试" \\
    --llm gpt_5_5.yaml \\
    --image gpt_image_2.yaml seedream_5_pro.yaml \\
    --video seedance_2_5.yaml wan_3_0.yaml \\
    --script-dataset examples/script_dataset.json

  # 断点续跑：自动检测失败/不完整的分支任务并重跑
  dramachain-agent shared --resume .working_dir/batch_runs/demo_shared_1a2b3c4d
  dramachain-agent shared --resume .working_dir/batch_runs/demo_shared_1a2b3c4d --parallel 4

命令行里的相对路径先按当前目录解析，不存在时再按 AGENT_HOME（默认 generation/）
解析；随后进程切换到 AGENT_HOME，配置文件里的相对路径按 AGENT_HOME 解析。
"""

import argparse
import asyncio
import itertools
import json
import os
import shutil
import sys
import time
import traceback
import uuid as _uuid_mod
from datetime import datetime
from pathlib import Path
from typing import Optional

import yaml

from dramachain_agent.paths import AGENT_HOME, require_agent_home

from dramachain_agent.batch import (
    assemble_config,
    apply_candidate_overrides,
    exit_usage_error,
    missing_api_key_message,
    restore_reuse_source,
    save_config,
    setup_process,
    stem,
    load_script_dataset,
    resolve_cli_paths,
    run_single_task,
    scan_incomplete_tasks,
    COMP_DIR,
    PIPELINE_RUN_STATE_FILENAME,
    _write_run_state,
)
from dramachain_agent.utils.metrics_tracker import MetricsContext, StageTimer, mark_stage_start, merge_shared_metrics


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------

def _ensure_list(val):
    """将字符串或列表统一为列表；None 或空值抛异常。"""
    if val is None:
        raise ValueError("组件配置不能为空")
    if isinstance(val, str):
        return [val]
    if isinstance(val, list):
        if not val:
            raise ValueError("组件列表不能为空")
        return val
    raise ValueError(f"组件配置格式错误，期望字符串或列表，得到 {type(val).__name__}")


def _validate_component_files(llm_list, image_list, video_list):
    """校验所有组件 YAML 文件是否存在。"""
    for comp_type, files in [("llm", llm_list), ("image", image_list), ("video", video_list)]:
        for f in files:
            resolved = f if os.path.isfile(f) else os.path.join(COMP_DIR, comp_type, f)
            if not os.path.isfile(resolved):
                print(f"错误: {comp_type} 组件配置不存在: {f} (尝试路径: {resolved})", file=sys.stderr)
                sys.exit(1)


def _copy2(src: str, dst: str):
    """shutil.copy2 wrapper used as copytree copy_function."""
    shutil.copy2(src, dst)


# ---------------------------------------------------------------------------
# 共享策略判定
# ---------------------------------------------------------------------------

SPLIT_DESCRIPTIONS = {
    "none": "无共享（LLM 可变，等同常规批量执行）",
    "llm": "共享 LLM 产物（角色/分镜/摄像机树）→ 分叉 Image+Video",
    "llm_image": "共享 LLM+Image 产物（含角色肖像与帧图）→ 分叉 Video",
    "all": "全部固定（等同单次 pipeline 执行）",
}


def determine_split_point(llm_list, image_list, video_list) -> str:
    """
    根据各组件列表长度判定共享策略。

    Returns:
        "none"      - LLM 可变 → 无法共享
        "llm"       - 仅 LLM 固定 → 共享 LLM 阶段产物
        "llm_image" - LLM + Image 固定 → 共享到帧图阶段
        "all"       - 全部固定 → 单次执行
    """
    if len(llm_list) > 1:
        return "none"
    if len(image_list) > 1:
        return "llm"
    if len(video_list) > 1:
        return "llm_image"
    return "all"


# LLM+Image 共享目录会整体复制到每个视频分支，分支按断点机制跳过已有产物：共享阶段一旦
# 生成视频，所有视频分支都会沿用第一个视频模型的视频。
_SHARED_STAGE_STOPS = ("llm_text", "characters", "frames")


def shared_stage_stop(stop_after_stage: Optional[str]) -> str:
    """LLM+Image 共享阶段的截止阶段：llm_text / characters / frames 原样，其它值（含 None、videos）一律 frames。"""
    return stop_after_stage if stop_after_stage in _SHARED_STAGE_STOPS else "frames"


# ---------------------------------------------------------------------------
# 参考图片 manifest 写入（共享目录复用）
# ---------------------------------------------------------------------------

def _write_ref_images_manifest(shared_dir: str, reference_images: list[dict] | None) -> list[dict] | None:
    """Write script_reference_images.json to shared_dir with local_path filled.

    Copies image files from the parent directory's script_reference_images/
    into shared_dir/script_reference_images/ and supplements each manifest
    entry with a local_path pointing to the copied file.  This mirrors the
    logic in batch.run_single_task so that downstream code
    (build_multimodal_script_content) can fall back to local files when
    cos_url is unavailable.

    Returns the enriched reference_images list (with local_path) so that
    callers can pass it to agents instead of the original list.
    Returns None/original if reference_images is empty.
    """
    if not reference_images:
        return reference_images
    manifest_path = os.path.join(shared_dir, "script_reference_images.json")
    if os.path.exists(manifest_path):
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return reference_images

    parent_ref_dir = os.path.join(
        os.path.dirname(os.path.abspath(shared_dir)), "script_reference_images"
    )
    local_ref_dir = os.path.join(shared_dir, "script_reference_images")

    manifest = []
    for img_entry in reference_images:
        entry = dict(img_entry)
        img_id = entry.get("id", "")
        local_path = entry.get("local_path")

        if not local_path and img_id and os.path.isdir(parent_ref_dir):
            for fname_candidate in os.listdir(parent_ref_dir):
                if os.path.splitext(fname_candidate)[0] == img_id:
                    os.makedirs(local_ref_dir, exist_ok=True)
                    src = os.path.join(parent_ref_dir, fname_candidate)
                    dst = os.path.join(local_ref_dir, fname_candidate)
                    if not os.path.exists(dst):
                        shutil.copy2(src, dst)
                    local_path = dst
                    break

        entry["local_path"] = local_path
        manifest.append(entry)

    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    return manifest


# ---------------------------------------------------------------------------
# 共享阶段执行
# ---------------------------------------------------------------------------

async def _run_shared_llm_only(
    llm_file: str,
    image_file: str,
    video_file: str,
    script: str,
    requirement: str,
    style: str,
    shared_dir: str,
    stop_after_stage: Optional[str] = None,
    candidate_overrides: dict | None = None,
    judger_file: str | None = None,
    judger_dict: dict | None = None,
    selection_mode: str = "manual",
    judger_score_threshold: int = 7,
    max_judger_iterations: int = 3,
    judger_retry_candidates: int = 3,
    adaptive_duration: bool = True,
    duration_aware_storyboard: bool = False,
    max_shot_duration_override: int | None = None,
    force_ff2v_only: bool = False,
    composite_grid_cfg: dict | None = None,
    multiref_cfg: dict | None = None,
    smartref_cfg: dict | None = None,
    ff_lf_mode_cfg: dict | None = None,
    reference_images: list[dict] | None = None,
    language: str = "",
):
    """
    仅执行 LLM 依赖的阶段：角色提取、分镜设计、视觉描述分解、摄像机树构建。
    Image/Video 配置仅用于初始化 pipeline 实例，不实际调用。
    若 stop_after_stage="characters"，仅执行角色提取。
    """
    os.makedirs(shared_dir, exist_ok=True)

    config = assemble_config(llm_file, image_file, video_file, judger_file=judger_file)
    apply_candidate_overrides(config, candidate_overrides)
    if judger_dict and "judger" not in config:
        config["judger"] = judger_dict
    config["working_dir"] = shared_dir
    if selection_mode != "manual":
        config["selection_mode"] = selection_mode
        config["judger_score_threshold"] = judger_score_threshold
        config["max_judger_iterations"] = max_judger_iterations
        config["judger_retry_candidates"] = judger_retry_candidates
    if adaptive_duration:
        config["adaptive_duration"] = True
    if duration_aware_storyboard:
        config["duration_aware_storyboard"] = True
    if max_shot_duration_override:
        config["max_shot_duration_override"] = int(max_shot_duration_override)
    if force_ff2v_only:
        config["force_ff2v_only"] = True
    # 高级视频模式（smartref / multiref / composite_grid）+ 首尾帧模式（ff_lf，标准家族）
    # 原样传递到子任务 .temp_config.yaml；互斥校验由 Script2VideoPipeline.init_from_config 内部完成。
    if isinstance(composite_grid_cfg, dict):
        config["composite_grid"] = dict(composite_grid_cfg)
    if isinstance(multiref_cfg, dict):
        config["multiref"] = dict(multiref_cfg)
    if isinstance(smartref_cfg, dict):
        config["smartref"] = dict(smartref_cfg)
    if isinstance(ff_lf_mode_cfg, dict):
        config["ff_lf_mode"] = dict(ff_lf_mode_cfg)
    config_path = os.path.join(shared_dir, ".temp_config.yaml")
    save_config(config, config_path)

    # force_ff2v_only=True 时（含 video YAML flf2v_supported=false 的自动强制）
    # 给 user_requirement 注入硬约束 hint，让 design_storyboard 阶段 LLM 前置规避
    # "shot 中段引入新角色"。**augmented 版本落盘**到 user_requirement.txt，
    # 后续所有 LLM 调用 / 续跑读取都拿到同一份；force_ff2v_only=False 时直接落盘原始。
    # 注：resolve_effective_force_ff2v_only 已 mode-aware（高级模式 grid2v /
    # keyframe2v / multiref2v 启用时跳过 flf2v_supported 闸门，避免误注入 hint）。
    from dramachain_agent.utils.requirement_hint import compute_effective_user_requirement, resolve_effective_force_ff2v_only
    _effective_force = bool(force_ff2v_only) or resolve_effective_force_ff2v_only(config)
    requirement = compute_effective_user_requirement(requirement, force_ff2v_only=_effective_force)

    for fname, content in [
        ("script.txt", script),
        ("style.txt", style),
        ("user_requirement.txt", requirement),
        ("language.txt", language or ""),
    ]:
        with open(os.path.join(shared_dir, fname), "w", encoding="utf-8") as f:
            f.write(content)

    reference_images = _write_ref_images_manifest(shared_dir, reference_images) or reference_images

    print(f"\n  [共享-LLM] 开始执行 LLM 共享阶段...")
    t0 = time.time()

    from dramachain_agent.pipelines.script2video_pipeline import Script2VideoPipeline

    pipeline = Script2VideoPipeline.init_from_config(config_path=config_path)

    if reference_images:
        from dramachain_agent.utils.image import rewrite_script_image_refs
        try:
            script = await rewrite_script_image_refs(
                pipeline.chat_model, script, reference_images,
            )
            with open(os.path.join(shared_dir, "script_canonical.txt"), "w", encoding="utf-8") as f:
                f.write(script)
            print(f"  [共享-LLM] 剧本参考图引用已标准化")
        except Exception as e:
            print(f"  ⚠️ [共享-LLM] rewrite_script_image_refs failed: {e}, using original script")

    # ── Initialize metrics tracking for shared LLM stage ──
    MetricsContext.set(working_dir=shared_dir, stage="characters")

    mark_stage_start(shared_dir, "characters")
    with StageTimer(shared_dir, "characters"):
        characters = await pipeline.extract_characters(script, reference_images=reference_images)

    if stop_after_stage == "characters":
        elapsed = time.time() - t0
        print(f"  [共享-LLM] 完成 ({elapsed:.0f}s): {len(characters)} 角色 (截止于 characters)")
        _write_run_state(
            shared_dir,
            state="success",
            completed_stage="characters",
            stopped_early=True,
            started_at=datetime.fromtimestamp(t0).strftime("%Y-%m-%d %H:%M:%S"),
            ended_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        )
        return

    # Compute max_shot_duration for duration-aware storyboard
    pipeline._max_shot_duration = pipeline._compute_max_shot_duration()
    if pipeline._max_shot_duration is not None:
        print(f"  ⏱️ Duration-aware storyboard enabled: max_shot_duration = {pipeline._max_shot_duration}s")

    mark_stage_start(shared_dir, "storyboard")
    MetricsContext.update_stage("storyboard")
    with StageTimer(shared_dir, "storyboard"):
        storyboard = await pipeline.design_storyboard(
            script, characters, requirement, style=style,
            max_shot_duration=pipeline._max_shot_duration,
            reference_images=reference_images,
        )
        shot_descriptions = await pipeline.decompose_visual_descriptions(
            storyboard, characters, style=style,
            max_shot_duration=pipeline._max_shot_duration,
            reference_images=reference_images,
        )

    mark_stage_start(shared_dir, "camera_tree")
    MetricsContext.update_stage("camera_tree")
    with StageTimer(shared_dir, "camera_tree"):
        camera_tree = await pipeline.construct_camera_tree(shot_descriptions)

    elapsed = time.time() - t0
    print(
        f"  [共享-LLM] 完成 ({elapsed:.0f}s): "
        f"{len(characters)} 角色, {len(storyboard)} 分镜, {len(camera_tree)} 摄像机"
    )
    _write_run_state(
        shared_dir,
        state="success",
        completed_stage="camera_tree",
        stopped_early=False,
        started_at=datetime.fromtimestamp(t0).strftime("%Y-%m-%d %H:%M:%S"),
        ended_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    )


def _load_shot_descriptions_from_dir(working_dir: str) -> list:
    """从 ``working_dir/shots/<idx>/shot_description.json`` 加载 ShotDescription 列表
    （按 idx 升序）。复用上游产物的共享阶段不重跑 LLM，靠它拿到分镜来做视频提示词预备。
    解析失败的分镜静默跳过。"""
    from dramachain_agent.interfaces import ShotDescription
    shots_dir = os.path.join(working_dir, "shots")
    if not os.path.isdir(shots_dir):
        return []
    pairs: list[tuple[int, object]] = []
    for name in os.listdir(shots_dir):
        if not name.isdigit():
            continue
        sd_path = os.path.join(shots_dir, name, "shot_description.json")
        if not os.path.isfile(sd_path):
            continue
        try:
            with open(sd_path, "r", encoding="utf-8") as f:
                sd = ShotDescription.model_validate(json.load(f))
            pairs.append((int(name), sd))
        except Exception as e:
            print(f"  ⚠ 加载 shot_description 失败 {sd_path}: {type(e).__name__}: {e}")
    pairs.sort(key=lambda x: x[0])
    return [sd for _, sd in pairs]


async def _run_shared_llm_image(
    llm_file: str,
    image_file: str,
    video_file: str,
    script: str,
    requirement: str,
    style: str,
    shared_dir: str,
    stop_after_stage: str = "frames",
    candidate_overrides: dict | None = None,
    judger_file: str | None = None,
    judger_dict: dict | None = None,
    selection_mode: str = "manual",
    judger_score_threshold: int = 7,
    max_judger_iterations: int = 3,
    judger_retry_candidates: int = 3,
    adaptive_duration: bool = True,
    duration_aware_storyboard: bool = False,
    max_shot_duration_override: int | None = None,
    max_reference_images_override: int | None = None,
    force_ff2v_only: bool = False,
    composite_grid_cfg: dict | None = None,
    multiref_cfg: dict | None = None,
    smartref_cfg: dict | None = None,
    ff_lf_mode_cfg: dict | None = None,
    reference_images: list[dict] | None = None,
    max_portrait_iterations: int | None = None,
    max_frame_iterations: int | None = None,
    max_video_iterations: int | None = None,
    language: str = "",
    reuse_source_dir: str | None = None,
    reuse_stage: str | None = None,
):
    """
    执行 LLM + Image 依赖的阶段。
    stop_after_stage 控制执行范围："llm_text" / "characters" / "frames"（调用方用 shared_stage_stop 封顶）。
    Video 配置用于帧生成阶段的转场辅助视频。

    ``reuse_source_dir`` + ``reuse_stage``：非空时不从零生成，而是把上游
    复用产物（分镜/参考图/帧图）拷入 ``shared_dir``，再只跑一次"视频提示词预备"
    （``prepare_video_prompts``：bundle+选图+锚点，按本桶 cap = 本 video YAML 的
    ``max_reference_images``），落盘后由各视频分支复制复用 → 桶内提示词字节级一致。
    """
    os.makedirs(shared_dir, exist_ok=True)

    config = assemble_config(llm_file, image_file, video_file, judger_file=judger_file)
    apply_candidate_overrides(config, candidate_overrides)
    if judger_dict and "judger" not in config:
        config["judger"] = judger_dict
    config["working_dir"] = shared_dir
    if selection_mode != "manual":
        config["selection_mode"] = selection_mode
        config["judger_score_threshold"] = judger_score_threshold
        config["max_judger_iterations"] = max_judger_iterations
        config["judger_retry_candidates"] = judger_retry_candidates
    if adaptive_duration:
        config["adaptive_duration"] = True
    if duration_aware_storyboard:
        config["duration_aware_storyboard"] = True
    if max_shot_duration_override:
        config["max_shot_duration_override"] = int(max_shot_duration_override)
    # 统一参考图 cap（短剧批量任务·高级范式）：共享帧/bundle 预备按此 cap 收敛，使同桶各视频
    # 模型复用同一份参考图集合（受控变量）。pipeline init 按 min(模型 cap, override) 生效。
    if max_reference_images_override:
        config["max_reference_images_override"] = int(max_reference_images_override)
    if force_ff2v_only:
        config["force_ff2v_only"] = True
    # 高级视频模式（smartref / multiref / composite_grid）+ 首尾帧模式（ff_lf）原样传递，
    # 避免共享 LLM+Image 子任务默认走 composite_grid_enabled=True 而拍出错误的帧图，
    # 或丢失 ff_lf_mode 而退回标准视频转场帧。
    if isinstance(composite_grid_cfg, dict):
        config["composite_grid"] = dict(composite_grid_cfg)
    if isinstance(multiref_cfg, dict):
        config["multiref"] = dict(multiref_cfg)
    if isinstance(smartref_cfg, dict):
        config["smartref"] = dict(smartref_cfg)
    if isinstance(ff_lf_mode_cfg, dict):
        config["ff_lf_mode"] = dict(ff_lf_mode_cfg)
    if max_portrait_iterations is not None:
        config["max_portrait_iterations"] = max_portrait_iterations
    if max_frame_iterations is not None:
        config["max_frame_iterations"] = max_frame_iterations
    if max_video_iterations is not None:
        config["max_video_iterations"] = max_video_iterations
    config_path = os.path.join(shared_dir, ".temp_config.yaml")
    save_config(config, config_path)

    # 同 _run_shared_llm_only：force_ff2v_only=True 时给 requirement 注入硬约束 hint
    # 并落盘到 user_requirement.txt
    # 注：resolve_effective_force_ff2v_only 已 mode-aware。
    from dramachain_agent.utils.requirement_hint import compute_effective_user_requirement, resolve_effective_force_ff2v_only
    _effective_force = bool(force_ff2v_only) or resolve_effective_force_ff2v_only(config)
    requirement = compute_effective_user_requirement(requirement, force_ff2v_only=_effective_force)

    for fname, content in [
        ("script.txt", script),
        ("style.txt", style),
        ("user_requirement.txt", requirement),
        ("language.txt", language or ""),
    ]:
        with open(os.path.join(shared_dir, fname), "w", encoding="utf-8") as f:
            f.write(content)

    reference_images = _write_ref_images_manifest(shared_dir, reference_images) or reference_images

    t0 = time.time()

    from dramachain_agent.pipelines.script2video_pipeline import Script2VideoPipeline

    pipeline = Script2VideoPipeline.init_from_config(config_path=config_path)

    _is_grid = bool(
        isinstance(composite_grid_cfg, dict) and composite_grid_cfg.get("enabled")
        and not (isinstance(multiref_cfg, dict) and multiref_cfg.get("enabled"))
    )

    if reuse_source_dir and reuse_stage:
        # 复用上游产物 → 共享目录，再只跑一次"视频提示词预备"（按本桶 cap）。
        print(
            f"\n  [共享-LLM+Image·复用] 从 {reuse_source_dir} 复用"
            f"（stage={reuse_stage}）→ {'生成合成图 + ' if _is_grid else ''}视频提示词预备 ..."
        )
        from dramachain_agent.reuse import copy_reuse_artifacts
        copy_reuse_artifacts(reuse_source_dir, shared_dir, reuse_stage)
        # grid：合成图是帧图阶段产物且依赖本桶 cap（复用源多半未生成/cap 不同），故按本桶
        # cap 跑一遍帧图阶段（分镜/角色/元素从复用产物加载，不重跑 LLM/图像，仅生成合成图）。
        # multiref：跳过帧图，直接预备。
        if _is_grid:
            await pipeline.run_until_stage(
                script=script, user_requirement=requirement, style=style,
                stop_after_stage="frames",
            )
        shots = _load_shot_descriptions_from_dir(shared_dir)
        if shots:
            await pipeline.prepare_video_prompts(shots)
        else:
            print(
                "  [共享-LLM+Image·复用] ⚠ 未从复用产物加载到任何分镜"
                f"（{shared_dir}/shots 为空）；各视频分支将各自改写。"
            )
        completed_stage, stopped_early, result_path = "frames", True, os.path.join(shared_dir, "shots")
    else:
        stage_label = "角色肖像" if stop_after_stage == "characters" else "帧图"
        print(f"\n  [共享-LLM+Image] 开始执行 LLM+Image 共享阶段（到{stage_label}）...")
        result = await pipeline.run_until_stage(
            script=script,
            user_requirement=requirement,
            style=style,
            stop_after_stage=stop_after_stage,
        )
        completed_stage, stopped_early, result_path = (
            result.completed_stage, result.stopped_early, result.result_path,
        )
        # 非 reuse 共享生成：multiref 的视频提示词预备已在 run_until_stage 的 frames-skip
        # 钩子内完成；grid 的合成图与 _anchored_visual_descs 已在帧图阶段产出，但视觉精修
        # （_visual_refined_motion_descs）属视频阶段，这里补做一次共享预备。
        if _is_grid:
            shots = _load_shot_descriptions_from_dir(shared_dir)
            if shots:
                await pipeline.prepare_video_prompts(shots)

    elapsed = time.time() - t0
    print(f"  [共享-LLM+Image] 完成 ({elapsed:.0f}s): {result_path}")
    _write_run_state(
        shared_dir,
        state="success",
        completed_stage=completed_stage,
        stopped_early=stopped_early,
        started_at=datetime.fromtimestamp(t0).strftime("%Y-%m-%d %H:%M:%S"),
        ended_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    )


# ---------------------------------------------------------------------------
# 共享产物复制
# ---------------------------------------------------------------------------

# 视频阶段产物（与 reuse.py 的 videos 档一致，另含失败标记与 smartref 从父镜视频切出的续接帧）
_VIDEO_STAGE_TOP_LEVEL = {"final_video.mp4", "final_video_report.json", "selection.json"}
_VIDEO_STAGE_SHOT_ENTRIES = {
    "video.mp4",
    "video_candidates",
    "video_FAILED.txt",
    "video_judge_result.json",
    "video_selector_output.json",
    "video_edits",
    "inherit_candidates",
}


def copy_llm_artifacts(shared_dir: str, branch_dir: str):
    """
    复制 LLM 阶段产物到分支目录：
    characters.json, storyboard.json, camera_tree.json, shots/*/shot_description.json

    全部使用真实拷贝（非硬链接），因为这些 JSON 文件可能被各分支独立修改
    （auto_adaptive 改写描述、HITL 编辑、级联更新 motion_desc 等）。
    """
    os.makedirs(branch_dir, exist_ok=True)

    # shot_durations.json：自适应分镜时长（LLM 估算，与分镜同源、与被对比维度无关）随
    # LLM 文本产物一并复用，避免各分支重跑 DurationEstimator 导致同一分镜视频时长漂移。
    for fname in ("characters.json", "storyboard.json", "camera_tree.json", "shot_durations.json"):
        src = os.path.join(shared_dir, fname)
        dst = os.path.join(branch_dir, fname)
        if os.path.exists(src) and not os.path.exists(dst):
            shutil.copy2(src, dst)

    shots_src = os.path.join(shared_dir, "shots")
    if os.path.isdir(shots_src):
        for shot_name in sorted(os.listdir(shots_src)):
            shot_dir = os.path.join(shots_src, shot_name)
            if not os.path.isdir(shot_dir):
                continue
            desc_src = os.path.join(shot_dir, "shot_description.json")
            if os.path.exists(desc_src):
                dst_dir = os.path.join(branch_dir, "shots", shot_name)
                os.makedirs(dst_dir, exist_ok=True)
                desc_dst = os.path.join(dst_dir, "shot_description.json")
                if not os.path.exists(desc_dst):
                    shutil.copy2(desc_src, desc_dst)
                    # 剥离派生 prompt 缓存（visual refine 锚点 / image 锚点）——这些是
                    # 强依赖参考图集合 + 模型的 LLM 二次加工产物，复用换模型后会过期，
                    # 必须让新分支在 frames/video 阶段重跑而非沿用源结果。注意
                    # _anchored_visual_descs 在 pipeline fallback 时不会被清空，故在
                    # 拷贝时主动剥离。
                    try:
                        with open(desc_dst, "r", encoding="utf-8") as _df:
                            _dd = json.load(_df)
                        # _resolved_ref_bundle 是共享视频提示词预备产物（按 cap 解析
                        # 的参考图集合），强依赖具体 image 模型出的参考图；image 可变
                        # （split="llm"）时各分支参考图不同，必须剥离让分支重算。
                        if isinstance(_dd, dict) and (
                            _dd.pop("_anchored_motion_desc", None) is not None
                            or _dd.pop("_anchored_visual_descs", None) is not None
                            or _dd.pop("_resolved_ref_bundle", None) is not None
                        ):
                            with open(desc_dst, "w", encoding="utf-8") as _df:
                                json.dump(_dd, _df, ensure_ascii=False, indent=2)
                    except (OSError, ValueError):
                        pass

    ref_dir_src = os.path.join(shared_dir, "script_reference_images")
    ref_dir_dst = os.path.join(branch_dir, "script_reference_images")
    if os.path.isdir(ref_dir_src) and not os.path.exists(ref_dir_dst):
        shutil.copytree(ref_dir_src, ref_dir_dst, copy_function=_copy2)

    ref_json_src = os.path.join(shared_dir, "script_reference_images.json")
    ref_json_dst = os.path.join(branch_dir, "script_reference_images.json")
    if os.path.exists(ref_json_src) and not os.path.exists(ref_json_dst):
        shutil.copy2(ref_json_src, ref_json_dst)

    # multiref2v: key_elements_registry.json 中 LLM 抽取出的 element 列表
    # （ids / descriptions / views / type / name / slugline）属于"LLM 文本产物"，
    # 应随 llm_text 复用一并带过去 — 这样新分支在切换 image 模型时仍走同一份
    # 元素清单，而不是再调一次 KeyElementsExtractor 拿到（描述可能略不同的）
    # 新清单。但 image 路径字段 (image_paths / image_path / errors) 仍指向旧
    # 分支的物理图，不能跨分支共享，必须剥掉，让 _extract_key_elements 在新
    # image 模型下重新生成。
    # 同时剥掉 _inherited 标记：这是源任务自己的跨集继承遗留信息，对新分支
    # 没意义，反而会让 pipeline 误判分支「自己继承了上游」从而走错分支策略。
    ke_src = os.path.join(shared_dir, "key_elements_registry.json")
    ke_dst = os.path.join(branch_dir, "key_elements_registry.json")
    if os.path.exists(ke_src) and not os.path.exists(ke_dst):
        try:
            with open(ke_src, "r", encoding="utf-8") as f:
                _ke_payload = json.load(f) or []
        except Exception:
            _ke_payload = []
        _ke_list = _ke_payload if isinstance(_ke_payload, list) else _ke_payload.get("elements", [])
        _stripped: list = []
        for _el in _ke_list:
            if not isinstance(_el, dict):
                continue
            _clean = {k: v for k, v in _el.items() if k not in ("image_paths", "image_path", "image_prompts", "errors", "_inherited")}
            _stripped.append(_clean)
        with open(ke_dst, "w", encoding="utf-8") as f:
            json.dump(_stripped, f, ensure_ascii=False, indent=2)


def copy_llm_image_artifacts(shared_dir: str, branch_dir: str):
    """
    复制 LLM+Image 阶段全部产物到分支目录（排除配置/状态文件与视频阶段产物）。

    所有文件均使用真实拷贝（非硬链接），确保各分支完全独立，
    避免通过共享 inode 导致跨分支内容污染。

    视频阶段产物属于生成它的视频模型，复制过去会让分支跳过自己的视频生成；共享目录里若残留
    这类产物（例如截止点封顶之前生成的共享目录），这里一律不复制。
    """
    EXCLUDE_TOP_LEVEL = {
        ".temp_config.yaml",
        PIPELINE_RUN_STATE_FILENAME,
        "script.txt",
        "style.txt",
        "language.txt",
        "user_requirement.txt",
        "_metrics.json",
    } | _VIDEO_STAGE_TOP_LEVEL

    def _ignore(directory, contents):
        rel = os.path.relpath(directory, shared_dir)
        if rel == os.curdir:
            return [c for c in contents if c in EXCLUDE_TOP_LEVEL]
        if os.path.dirname(rel) == "shots":
            return [c for c in contents if c in _VIDEO_STAGE_SHOT_ENTRIES]
        return []

    shutil.copytree(
        shared_dir,
        branch_dir,
        dirs_exist_ok=True,
        ignore=_ignore,
        copy_function=_copy2,
    )

    ref_dir_src = os.path.join(shared_dir, "script_reference_images")
    ref_dir_dst = os.path.join(branch_dir, "script_reference_images")
    if os.path.isdir(ref_dir_src) and not os.path.exists(ref_dir_dst):
        shutil.copytree(ref_dir_src, ref_dir_dst, copy_function=_copy2)

    ref_json_src = os.path.join(shared_dir, "script_reference_images.json")
    ref_json_dst = os.path.join(branch_dir, "script_reference_images.json")
    if os.path.exists(ref_json_src) and not os.path.exists(ref_json_dst):
        shutil.copy2(ref_json_src, ref_json_dst)


def _fix_paths_after_copy(branch_dir: str, shared_dir: str):
    """
    修复分支目录中 JSON 文件里指向共享目录的路径引用。
    将所有 shared_dir 前缀替换为 branch_dir。
    """
    shared_norm = os.path.normpath(shared_dir)
    branch_norm = os.path.normpath(branch_dir)
    if shared_norm == branch_norm:
        return

    for root, _, files in os.walk(branch_dir):
        for fname in files:
            if not fname.endswith(".json"):
                continue
            fpath = os.path.join(root, fname)
            try:
                with open(fpath, "r", encoding="utf-8") as f:
                    content = f.read()
                if shared_norm not in content:
                    continue
                content = content.replace(shared_norm, branch_norm)
                with open(fpath, "w", encoding="utf-8") as f:
                    f.write(content)
            except Exception:
                pass


# ---------------------------------------------------------------------------
# 单脚本处理流程（共享 → 分叉）
# ---------------------------------------------------------------------------

async def _process_single_script(
    script_id: str,
    script_text: str,
    llm_list: list,
    image_list: list,
    video_list: list,
    split_point: str,
    batch_dir: str,
    semaphore: asyncio.Semaphore,
    style: str,
    requirement: str,
    do_export: bool,
    do_report: bool = True,
    language: str = "",
    stop_after_stage: Optional[str] = None,
    keep_shared: bool = False,
    candidate_overrides: dict | None = None,
    judger_file: str | None = None,
    judger_dict: dict | None = None,
    selection_mode: str = "manual",
    judger_score_threshold: int = 7,
    max_judger_iterations: int = 3,
    judger_retry_candidates: int = 3,
    adaptive_duration: bool = True,
    duration_aware_storyboard: bool = False,
    max_shot_duration_override: int | None = None,
    max_reference_images_override: int | None = None,
    force_ff2v_only: bool = False,
    composite_grid_cfg: dict | None = None,
    multiref_cfg: dict | None = None,
    smartref_cfg: dict | None = None,
    ff_lf_mode_cfg: dict | None = None,
    reuse_source_dir: str | None = None,
    reuse_stage: str | None = None,
    reference_images: list[dict] | None = None,
    max_portrait_iterations: int | None = None,
    max_frame_iterations: int | None = None,
    max_video_iterations: int | None = None,
) -> list[dict]:
    """处理单个剧本：先执行共享阶段，再分叉并行执行各组合。"""

    all_combos = list(itertools.product(llm_list, image_list, video_list))
    shared_dir = os.path.join(batch_dir, f"_shared__{script_id}")

    # ── Phase 1: 共享阶段 ──
    if split_point in ("llm", "llm_image"):
        try:
            async with semaphore:
                if split_point == "llm":
                    await _run_shared_llm_only(
                        llm_list[0], image_list[0], video_list[0],
                        script_text, requirement, style,
                        shared_dir,
                        stop_after_stage=stop_after_stage,
                        candidate_overrides=candidate_overrides,
                        judger_file=judger_file,
                        judger_dict=judger_dict,
                        selection_mode=selection_mode,
                        judger_score_threshold=judger_score_threshold,
                        max_judger_iterations=max_judger_iterations,
                        judger_retry_candidates=judger_retry_candidates,
                        adaptive_duration=adaptive_duration,
                        duration_aware_storyboard=duration_aware_storyboard,
                        max_shot_duration_override=max_shot_duration_override,
                        force_ff2v_only=force_ff2v_only,
                        composite_grid_cfg=composite_grid_cfg,
                        multiref_cfg=multiref_cfg,
                        smartref_cfg=smartref_cfg,
                        ff_lf_mode_cfg=ff_lf_mode_cfg,
                        reference_images=reference_images,
                        language=language,
                    )
                else:
                    effective_stop = shared_stage_stop(stop_after_stage)
                    await _run_shared_llm_image(
                        llm_list[0], image_list[0], video_list[0],
                        script_text, requirement, style,
                        shared_dir,
                        stop_after_stage=effective_stop,
                        candidate_overrides=candidate_overrides,
                        judger_file=judger_file,
                        judger_dict=judger_dict,
                        selection_mode=selection_mode,
                        judger_score_threshold=judger_score_threshold,
                        max_judger_iterations=max_judger_iterations,
                        judger_retry_candidates=judger_retry_candidates,
                        adaptive_duration=adaptive_duration,
                        duration_aware_storyboard=duration_aware_storyboard,
                        max_shot_duration_override=max_shot_duration_override,
                        max_reference_images_override=max_reference_images_override,
                        force_ff2v_only=force_ff2v_only,
                        composite_grid_cfg=composite_grid_cfg,
                        multiref_cfg=multiref_cfg,
                        smartref_cfg=smartref_cfg,
                        ff_lf_mode_cfg=ff_lf_mode_cfg,
                        reference_images=reference_images,
                        max_portrait_iterations=max_portrait_iterations,
                        max_frame_iterations=max_frame_iterations,
                        max_video_iterations=max_video_iterations,
                        language=language,
                        # reuse 激活时共享阶段走"复用上游 + 视频提示词预备"
                        # （而非从零生成）。非 reuse 时二者为 None → 正常生成。
                        reuse_source_dir=reuse_source_dir,
                        reuse_stage=reuse_stage,
                    )
        except Exception as e:
            missing_key = missing_api_key_message(e)
            print(f"\n[FAIL] 共享阶段失败 (script={script_id}): {missing_key or e}")
            if not missing_key:
                traceback.print_exc()
            return [
                {
                    "task": f"{stem(c[0])} × {stem(c[1])} × {stem(c[2])} × {script_id}",
                    "status": "error",
                    "error": f"共享阶段失败: {e}",
                    "elapsed": 0,
                    "completed_stage": None,
                    "stopped_early": False,
                    "report_path": None,
                    "requested_stop_stage": stop_after_stage,
                }
                for c in all_combos
            ]

    # ── Phase 2: 复制共享产物 + 分叉执行 ──
    branch_coros = []
    for llm_f, img_f, vid_f in all_combos:
        config_label = f"{stem(llm_f)} × {stem(img_f)} × {stem(vid_f)}"
        task_label = f"{config_label} × {script_id}"
        task_dir = os.path.join(
            batch_dir, f"{stem(llm_f)}-{stem(img_f)}-{stem(vid_f)}__{script_id}"
        )

        if split_point == "llm":
            copy_llm_artifacts(shared_dir, task_dir)
        elif split_point == "llm_image":
            copy_llm_image_artifacts(shared_dir, task_dir)
            _fix_paths_after_copy(task_dir, shared_dir)

        if split_point in ("llm", "llm_image") and os.path.isdir(shared_dir):
            try:
                merge_shared_metrics(shared_dir, task_dir)
            except Exception as e:
                print(f"  ⚠️ pre-merge metrics failed for {os.path.basename(task_dir)}: {e}")

        config = assemble_config(llm_f, img_f, vid_f, judger_file=judger_file)
        apply_candidate_overrides(config, candidate_overrides)
        if judger_dict and "judger" not in config:
            config["judger"] = judger_dict
        if selection_mode != "manual":
            config["selection_mode"] = selection_mode
            config["judger_score_threshold"] = judger_score_threshold
            config["max_judger_iterations"] = max_judger_iterations
            config["judger_retry_candidates"] = judger_retry_candidates
        if adaptive_duration:
            config["adaptive_duration"] = True
        if duration_aware_storyboard:
            config["duration_aware_storyboard"] = True
        # 统一参考图 cap 传递到各视频分支：分支复用共享 bundle（已按 cap 收敛），此处保证
        # keyframe2v cuts / bundle 校验等按同一 min(模型 cap, override) 口径，桶内字节级一致。
        if max_reference_images_override:
            config["max_reference_images_override"] = int(max_reference_images_override)
        if force_ff2v_only:
            config["force_ff2v_only"] = True
        # 高级视频模式（smartref / multiref / composite_grid）+ 首尾帧模式（ff_lf）原样传递到
        # 分支子任务，否则各分支 .temp_config.yaml 丢失这些块，会回落到 composite_grid
        # 默认 enabled=True / smartref 丢失而走错路（退回标准 ff2v/flf2v 帧图阶段）/ ff_lf 退回标准转场帧。
        if isinstance(composite_grid_cfg, dict):
            config["composite_grid"] = dict(composite_grid_cfg)
        if isinstance(multiref_cfg, dict):
            config["multiref"] = dict(multiref_cfg)
        if isinstance(smartref_cfg, dict):
            config["smartref"] = dict(smartref_cfg)
        if isinstance(ff_lf_mode_cfg, dict):
            config["ff_lf_mode"] = dict(ff_lf_mode_cfg)
        if max_portrait_iterations is not None:
            config["max_portrait_iterations"] = max_portrait_iterations
        if max_frame_iterations is not None:
            config["max_frame_iterations"] = max_frame_iterations
        if max_video_iterations is not None:
            config["max_video_iterations"] = max_video_iterations
        # split="none"（逐组合独立复用）才让分支自己 reuse 源；split in (llm,llm_image)
        # 时分支从 _shared__ 复制（llm_image 复用时共享阶段已完成 reuse + 预备，分支
        # 不应再次 reuse 源，否则会覆盖共享阶段产出的统一 bundle/锚点）。
        if reuse_source_dir and reuse_stage and split_point == "none":
            config["reuse_source_dir"] = reuse_source_dir
            config["reuse_stage"] = reuse_stage

        branch_coros.append(
            run_single_task(
                config=config,
                config_label=config_label,
                script=script_text,
                style=style,
                requirement=requirement,
                working_dir=task_dir,
                semaphore=semaphore,
                task_label=task_label,
                export=do_export,
                generate_report=do_report,
                stop_after_stage=stop_after_stage,
                reference_images=reference_images,
                language=language,
            )
        )

    results = await asyncio.gather(*branch_coros)

    # ── 合并共享阶段 metrics 到各分支 ──
    if split_point in ("llm", "llm_image") and os.path.isdir(shared_dir):
        for llm_f, img_f, vid_f in all_combos:
            branch_dir = os.path.join(
                batch_dir, f"{stem(llm_f)}-{stem(img_f)}-{stem(vid_f)}__{script_id}"
            )
            if os.path.isdir(branch_dir):
                try:
                    merge_shared_metrics(shared_dir, branch_dir)
                except Exception as e:
                    print(f"  ⚠️ merge_shared_metrics failed for {os.path.basename(branch_dir)}: {e}")

    # ── 清理共享目录 ──
    if not keep_shared and split_point in ("llm", "llm_image"):
        if os.path.isdir(shared_dir):
            try:
                shutil.rmtree(shared_dir)
                print(f"  [清理] 已删除共享目录: {shared_dir}")
            except Exception:
                pass

    return list(results)


# ---------------------------------------------------------------------------
# 摘要打印（本地版，提示正确的续跑命令）
# ---------------------------------------------------------------------------

def _shared_print_summary(results: list[dict], batch_dir: str, t_total: float):
    """打印批量执行摘要并写入 batch_summary.json。"""
    total = len(results)
    print(f"\n{'='*60}")
    print(f"=== 全部完成 ({t_total:.0f}s) ===")
    print(f"{'='*60}")
    ok = sum(1 for r in results if r["status"] == "ok")
    fail = sum(1 for r in results if r["status"] == "error")
    print(f"  成功: {ok}  失败: {fail}  总计: {total}")
    for r in results:
        status = "OK" if r["status"] == "ok" else "FAIL"
        print(f"  [{status}] {r['task']}  ({r['elapsed']:.0f}s)")

    summary_path = os.path.join(batch_dir, "batch_summary.json")
    os.makedirs(batch_dir, exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n  批量摘要: {summary_path}")

    if fail > 0:
        print(f"\n  提示: 有 {fail} 个任务失败，可使用以下命令断点续跑:")
        print(f"    dramachain-agent shared --resume {batch_dir}")


# ---------------------------------------------------------------------------
# 断点续跑
# ---------------------------------------------------------------------------

def _read_file_safe(path: str) -> str:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read().strip()
    except Exception:
        return ""


def _reconstruct_batch_meta(batch_dir: str) -> Optional[dict]:
    """从 batch_summary.json 反推批量元信息（兜底：_batch_meta.json 不存在时使用）。"""
    summary_path = os.path.join(batch_dir, "batch_summary.json")
    if not os.path.isfile(summary_path):
        return None
    try:
        with open(summary_path, "r", encoding="utf-8") as f:
            summary = json.load(f)
    except Exception:
        return None

    llm_set, image_set, video_set = set(), set(), set()
    script_ids = set()
    for entry in summary:
        task_str = entry.get("task", "")
        parts = task_str.split(" × ")
        if len(parts) == 4:
            llm_set.add(parts[0] + ".yaml")
            image_set.add(parts[1] + ".yaml")
            video_set.add(parts[2] + ".yaml")
            script_ids.add(parts[3])

    if not llm_set:
        return None

    llm_list = sorted(llm_set)
    image_list = sorted(image_set)
    video_list = sorted(video_set)
    split_point = determine_split_point(llm_list, image_list, video_list)

    ref_images_by_sid: dict[str, list[dict]] = {}
    for sid in script_ids:
        shared_dir = os.path.join(batch_dir, f"_shared__{sid}")
        manifest_path = os.path.join(shared_dir, "script_reference_images.json")
        if os.path.isfile(manifest_path):
            try:
                with open(manifest_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, list):
                    ref_images_by_sid[sid] = data
            except Exception:
                pass

    scripts = []
    for sid in sorted(script_ids):
        script_text = _read_file_safe(
            os.path.join(batch_dir, f"_shared__{sid}", "script.txt")
        )
        if script_text:
            scripts.append([sid, script_text, ref_images_by_sid.get(sid, [])])

    style = ""
    requirement = ""
    language = ""
    for sid in script_ids:
        shared_dir = os.path.join(batch_dir, f"_shared__{sid}")
        if os.path.isdir(shared_dir):
            style = _read_file_safe(os.path.join(shared_dir, "style.txt")) or style
            requirement = _read_file_safe(os.path.join(shared_dir, "user_requirement.txt")) or requirement
            language = _read_file_safe(os.path.join(shared_dir, "language.txt")) or language
            break

    print(f"  ℹ️ 从 batch_summary.json 反推批量元信息:")
    print(f"     LLM:   {llm_list}")
    print(f"     Image: {image_list}")
    print(f"     Video: {video_list}")
    print(f"     Split: {split_point}")

    return {
        "llm_list": llm_list,
        "image_list": image_list,
        "video_list": video_list,
        "split_point": split_point,
        "style": style,
        "language": language,
        "requirement": requirement,
        "keep_shared": False,
        "scripts": scripts,
    }


def _find_shared_stage_failures(batch_dir: str) -> set[str]:
    """从 batch_summary.json 中找出因共享阶段失败的 script_id 集合。"""
    summary_path = os.path.join(batch_dir, "batch_summary.json")
    if not os.path.isfile(summary_path):
        return set()
    try:
        with open(summary_path, "r", encoding="utf-8") as f:
            summary = json.load(f)
    except Exception:
        return set()

    failed_scripts = set()
    for entry in summary:
        if entry.get("status") == "error" and "共享阶段失败" in (entry.get("error") or ""):
            task_str = entry.get("task", "")
            parts = task_str.rsplit(" × ", 1)
            if len(parts) == 2:
                failed_scripts.add(parts[-1])
    return failed_scripts


async def _run_resume(args):
    """断点续跑模式：同时处理共享阶段失败和分支任务失败。"""

    batch_dir = args.resume
    parallel = args.parallel if args.parallel is not None else 1
    do_export = args.export if args.export is not None else False
    do_report = not args.no_report
    stop_after_stage = args.stop_after_stage

    # ── 1. 检测共享阶段失败的剧本 ──
    shared_failed_scripts = _find_shared_stage_failures(batch_dir)

    # 同时检测被清理过（无状态文件）或状态非 success 的 _shared__ 目录
    for _entry in sorted(os.listdir(batch_dir)):
        if not _entry.startswith("_shared__"):
            continue
        _sd = os.path.join(batch_dir, _entry)
        if not os.path.isdir(_sd):
            continue
        _sp = os.path.join(_sd, ".pipeline_run_state.json")
        _need_rerun = True
        if os.path.isfile(_sp):
            try:
                with open(_sp, "r", encoding="utf-8") as _f:
                    if json.load(_f).get("state") == "success":
                        _need_rerun = False
            except Exception:
                pass
        if _need_rerun:
            shared_failed_scripts.add(_entry.replace("_shared__", "", 1))

    meta_path = os.path.join(batch_dir, "_batch_meta.json")
    batch_meta = None
    if shared_failed_scripts and os.path.isfile(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            batch_meta = json.load(f)
    elif shared_failed_scripts:
        batch_meta = _reconstruct_batch_meta(batch_dir)
        if not batch_meta:
            print(f"  ⚠️ 检测到 {len(shared_failed_scripts)} 个共享阶段失败的剧本，"
                  f"但无法恢复批量元信息，无法自动重跑共享阶段。")
            shared_failed_scripts = set()

    # ── 2. 检测分支任务失败 ──
    incomplete_branches = scan_incomplete_tasks(batch_dir, stop_after_stage=stop_after_stage)
    incomplete_branches = [
        t for t in incomplete_branches
        if not os.path.basename(t["task_dir"]).startswith("_shared__")
    ]

    # ── 2.5 检测共享成功但分支缺失（从共享阶段重跑场景）──
    rebranch_scripts = set()
    if not batch_meta and os.path.isfile(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            batch_meta = json.load(f)
    if batch_meta:
        all_combos_for_check = list(itertools.product(
            batch_meta["llm_list"], batch_meta["image_list"], batch_meta["video_list"],
        ))
        for _entry in sorted(os.listdir(batch_dir)):
            if not _entry.startswith("_shared__"):
                continue
            _sd = os.path.join(batch_dir, _entry)
            if not os.path.isdir(_sd):
                continue
            _sid = _entry.replace("_shared__", "", 1)
            if _sid in shared_failed_scripts:
                continue
            _sp = os.path.join(_sd, ".pipeline_run_state.json")
            _is_success = False
            if os.path.isfile(_sp):
                try:
                    with open(_sp, "r", encoding="utf-8") as _f:
                        _is_success = json.load(_f).get("state") == "success"
                except Exception:
                    pass
            if not _is_success:
                continue
            for combo in all_combos_for_check:
                branch_name = f"{stem(combo[0])}-{stem(combo[1])}-{stem(combo[2])}__{_sid}"
                branch_dir = os.path.join(batch_dir, branch_name)
                if not os.path.isdir(branch_dir):
                    rebranch_scripts.add(_sid)
                    break

    if not shared_failed_scripts and not incomplete_branches and not rebranch_scripts:
        print(f"\n=== 共享批量断点续跑 ===")
        print(f"  批量目录: {batch_dir}")
        print(f"  所有任务均已成功完成，无需重跑。")
        return

    # ── 打印摘要 ──
    print(f"\n=== DramaChain Agent 共享批量断点续跑 ===")
    print(f"  批量目录: {batch_dir}")
    if shared_failed_scripts:
        print(f"  共享阶段失败: {len(shared_failed_scripts)} 个剧本 → 将重跑共享+分叉全流程")
        for sid in sorted(shared_failed_scripts):
            print(f"    - {sid}")
    if rebranch_scripts:
        print(f"  需重新分叉: {len(rebranch_scripts)} 个剧本 → 共享阶段完好，仅重建分支")
        for sid in sorted(rebranch_scripts):
            print(f"    - {sid}")
    if incomplete_branches:
        print(f"  分支任务失败: {len(incomplete_branches)} 个")
        for i, t in enumerate(incomplete_branches, 1):
            print(f"    [{i}] {t['task_name']}  原因: {t['reason']}")
    print(f"  并行度: {parallel}")
    if do_export:
        print(f"  导出报告: 是")
    if stop_after_stage:
        print(f"  截止阶段: {stop_after_stage}")
    print()

    semaphore = asyncio.Semaphore(parallel)
    t_start = time.time()
    all_results = []

    ref_images_map = {}
    if batch_meta:
        for entry in batch_meta.get("scripts", []):
            sid = entry[0]
            ref_imgs = entry[2] if len(entry) > 2 and entry[2] is not None else []
            ref_images_map[sid] = ref_imgs

    # ── 3. 重跑共享阶段失败的剧本（完整 shared → branch 流程）──
    if shared_failed_scripts and batch_meta:
        script_map = {entry[0]: entry[1] for entry in batch_meta["scripts"]}
        resume_all_combos = list(itertools.product(
            batch_meta["llm_list"], batch_meta["image_list"], batch_meta["video_list"],
        ))
        shared_coros = []
        shared_script_ids = []
        for sid in sorted(shared_failed_scripts):
            script_text = script_map.get(sid) or _read_file_safe(
                os.path.join(batch_dir, f"_shared__{sid}", "script.txt")
            )
            if not script_text:
                print(f"  [跳过] {sid}: 无法恢复剧本内容")
                continue
            shared_script_ids.append(sid)
            shared_coros.append(
                _process_single_script(
                    script_id=sid,
                    script_text=script_text,
                    llm_list=batch_meta["llm_list"],
                    image_list=batch_meta["image_list"],
                    video_list=batch_meta["video_list"],
                    split_point=batch_meta["split_point"],
                    batch_dir=batch_dir,
                    semaphore=semaphore,
                    style=batch_meta.get("style", ""),
                    language=batch_meta.get("language", ""),
                    requirement=batch_meta.get("requirement", ""),
                    do_export=do_export,
                    do_report=do_report,
                    stop_after_stage=stop_after_stage,
                    keep_shared=batch_meta.get("keep_shared", False),
                    candidate_overrides=batch_meta.get("candidate_overrides"),
                    judger_file=batch_meta.get("judger_file"),
                    judger_dict=batch_meta.get("judger_dict"),
                    selection_mode=batch_meta.get("selection_mode", "manual"),
                    judger_score_threshold=batch_meta.get("judger_score_threshold", 7),
                    max_judger_iterations=batch_meta.get("max_judger_iterations", 3),
                    judger_retry_candidates=batch_meta.get("judger_retry_candidates", 3),
                    adaptive_duration=batch_meta.get("adaptive_duration", True),
                    duration_aware_storyboard=batch_meta.get("duration_aware_storyboard", False),
                    max_shot_duration_override=batch_meta.get("max_shot_duration_override"),
                    max_reference_images_override=batch_meta.get("max_reference_images_override"),
                    force_ff2v_only=batch_meta.get("force_ff2v_only", False),
                    composite_grid_cfg=batch_meta.get("composite_grid"),
                    multiref_cfg=batch_meta.get("multiref"),
                    smartref_cfg=batch_meta.get("smartref"),
                    ff_lf_mode_cfg=batch_meta.get("ff_lf_mode"),
                    reference_images=ref_images_map.get(sid, []),
                    max_portrait_iterations=batch_meta.get("max_portrait_iterations"),
                    max_frame_iterations=batch_meta.get("max_frame_iterations"),
                    max_video_iterations=batch_meta.get("max_video_iterations"),
                )
            )
        if shared_coros:
            shared_results = await asyncio.gather(*shared_coros, return_exceptions=True)
            for i, res in enumerate(shared_results):
                if isinstance(res, list):
                    all_results.extend(res)
                elif isinstance(res, Exception):
                    sid = shared_script_ids[i]
                    print(f"\n[ERROR] 共享阶段重跑异常 (script={sid}): {res}")
                    traceback.print_exception(type(res), res, res.__traceback__)
                    for c in resume_all_combos:
                        all_results.append({
                            "task": f"{stem(c[0])} × {stem(c[1])} × {stem(c[2])} × {sid}",
                            "status": "error",
                            "error": f"共享阶段异常: {res}",
                            "elapsed": 0,
                            "completed_stage": None,
                            "stopped_early": False,
                            "report_path": None,
                            "requested_stop_stage": stop_after_stage,
                        })

    # ── 3.5 重新分叉：共享阶段完好，仅重建分支并执行 ──
    if rebranch_scripts and batch_meta:
        split_point = batch_meta["split_point"]
        rebranch_combos = list(itertools.product(
            batch_meta["llm_list"], batch_meta["image_list"], batch_meta["video_list"],
        ))
        script_map = {entry[0]: entry[1] for entry in batch_meta["scripts"]}
        rebranch_coros = []
        rebranch_labels = []
        for sid in sorted(rebranch_scripts):
            shared_dir = os.path.join(batch_dir, f"_shared__{sid}")
            script_text = script_map.get(sid) or _read_file_safe(
                os.path.join(shared_dir, "script.txt")
            )
            if not script_text:
                print(f"  [跳过] {sid}: 无法恢复剧本内容")
                continue
            rb_style = batch_meta.get("style", "")
            rb_language = batch_meta.get("language", "")
            rb_req = batch_meta.get("requirement", "")
            rb_ref = ref_images_map.get(sid, [])
            for llm_f, img_f, vid_f in rebranch_combos:
                config_label = f"{stem(llm_f)} × {stem(img_f)} × {stem(vid_f)}"
                task_label = f"[重建分支] {config_label} × {sid}"
                task_dir = os.path.join(
                    batch_dir, f"{stem(llm_f)}-{stem(img_f)}-{stem(vid_f)}__{sid}"
                )
                if split_point == "llm":
                    copy_llm_artifacts(shared_dir, task_dir)
                elif split_point == "llm_image":
                    copy_llm_image_artifacts(shared_dir, task_dir)
                    _fix_paths_after_copy(task_dir, shared_dir)

                if split_point in ("llm", "llm_image"):
                    try:
                        merge_shared_metrics(shared_dir, task_dir)
                    except Exception as _e:
                        print(f"  ⚠️ pre-merge metrics failed for {os.path.basename(task_dir)}: {_e}")

                config = assemble_config(llm_f, img_f, vid_f,
                                         judger_file=batch_meta.get("judger_file"))
                apply_candidate_overrides(config, batch_meta.get("candidate_overrides"))
                jd = batch_meta.get("judger_dict")
                if jd and "judger" not in config:
                    config["judger"] = jd
                sel_mode = batch_meta.get("selection_mode", "manual")
                if sel_mode != "manual":
                    config["selection_mode"] = sel_mode
                    config["judger_score_threshold"] = batch_meta.get("judger_score_threshold", 7)
                    config["max_judger_iterations"] = batch_meta.get("max_judger_iterations", 3)
                    config["judger_retry_candidates"] = batch_meta.get("judger_retry_candidates", 3)
                if batch_meta.get("adaptive_duration", True):
                    config["adaptive_duration"] = True
                if batch_meta.get("duration_aware_storyboard", False):
                    config["duration_aware_storyboard"] = True
                if batch_meta.get("force_ff2v_only", False):
                    config["force_ff2v_only"] = True
                # 重建分支续跑：把 batch_meta 里持久化的高级模式块原样写回分支 cfg。
                _cg = batch_meta.get("composite_grid")
                if isinstance(_cg, dict):
                    config["composite_grid"] = dict(_cg)
                _mr = batch_meta.get("multiref")
                if isinstance(_mr, dict):
                    config["multiref"] = dict(_mr)
                _sr = batch_meta.get("smartref")
                if isinstance(_sr, dict):
                    config["smartref"] = dict(_sr)
                _fl = batch_meta.get("ff_lf_mode")
                if isinstance(_fl, dict):
                    config["ff_lf_mode"] = dict(_fl)
                for _iter_key in ("max_portrait_iterations", "max_frame_iterations", "max_video_iterations"):
                    _iter_val = batch_meta.get(_iter_key)
                    if _iter_val is not None:
                        config[_iter_key] = _iter_val

                rebranch_labels.append(task_label)
                rebranch_coros.append(
                    run_single_task(
                        config=config,
                        config_label=config_label,
                        script=script_text,
                        style=rb_style,
                        requirement=rb_req,
                        working_dir=task_dir,
                        semaphore=semaphore,
                        task_label=task_label,
                        export=do_export,
                        generate_report=do_report,
                        stop_after_stage=stop_after_stage,
                        reference_images=rb_ref,
                        language=rb_language,
                    )
                )
        if rebranch_coros:
            rb_results = await asyncio.gather(*rebranch_coros, return_exceptions=True)
            for i, res in enumerate(rb_results):
                if isinstance(res, dict):
                    all_results.append(res)
                elif isinstance(res, Exception):
                    label = rebranch_labels[i] if i < len(rebranch_labels) else "unknown"
                    print(f"\n[ERROR] 重建分支异常 ({label}): {res}")
                    traceback.print_exception(type(res), res, res.__traceback__)
                    all_results.append({
                        "task": label,
                        "status": "error",
                        "error": f"重建分支异常: {res}",
                        "elapsed": 0,
                        "completed_stage": None,
                        "stopped_early": False,
                        "report_path": None,
                        "requested_stop_stage": stop_after_stage,
                    })
            # merge shared metrics into rebranched tasks
            for sid in sorted(rebranch_scripts):
                shared_dir = os.path.join(batch_dir, f"_shared__{sid}")
                if not os.path.isdir(shared_dir):
                    continue
                for llm_f, img_f, vid_f in rebranch_combos:
                    bd = os.path.join(batch_dir, f"{stem(llm_f)}-{stem(img_f)}-{stem(vid_f)}__{sid}")
                    if os.path.isdir(bd):
                        try:
                            merge_shared_metrics(shared_dir, bd)
                        except Exception as _e:
                            print(f"  ⚠️ merge_shared_metrics failed for {os.path.basename(bd)}: {_e}")

    # ── 4. 重跑分支级失败任务 ──
    if incomplete_branches:
        for t in incomplete_branches:
            td = t["task_dir"]
            bn = os.path.basename(td)
            parts = bn.split("__", 1)
            if len(parts) == 2:
                sd = os.path.join(batch_dir, f"_shared__{parts[1]}")
                if os.path.isdir(sd) and os.path.isdir(td):
                    try:
                        merge_shared_metrics(sd, td)
                    except Exception as _e:
                        print(f"  ⚠️ pre-merge metrics failed for {bn}: {_e}")

        branch_coros = []
        for t in incomplete_branches:
            with open(t["config_path"], "r") as f:
                config = yaml.safe_load(f)
            # 复用源重注入（split_point="none" 的复用任务）
            restore_reuse_source(config, t["task_dir"], batch_dir, batch_meta)
            branch_ref_imgs = None
            if ref_images_map:
                task_basename = os.path.basename(t["task_dir"])
                parts = task_basename.split("__", 1)
                if len(parts) == 2:
                    branch_ref_imgs = ref_images_map.get(parts[1]) or None
            branch_coros.append(
                run_single_task(
                    config=config,
                    config_label=t["task_name"],
                    script=t["script"],
                    style=t["style"],
                    requirement=t["requirement"],
                    working_dir=t["task_dir"],
                    semaphore=semaphore,
                    task_label=f"[续跑] {t['task_name']}",
                    export=do_export,
                    generate_report=do_report,
                    stop_after_stage=stop_after_stage,
                    reference_images=branch_ref_imgs,
                    language=t.get("language", ""),
                    resume=True,
                )
            )
        branch_results = await asyncio.gather(*branch_coros, return_exceptions=True)
        for i, res in enumerate(branch_results):
            if isinstance(res, dict):
                all_results.append(res)
            elif isinstance(res, Exception):
                task_name = incomplete_branches[i]["task_name"] if i < len(incomplete_branches) else "unknown"
                print(f"\n[ERROR] 分支续跑异常 ({task_name}): {res}")
                traceback.print_exception(type(res), res, res.__traceback__)
                all_results.append({
                    "task": task_name,
                    "status": "error",
                    "error": f"分支续跑异常: {res}",
                    "elapsed": 0,
                    "completed_stage": None,
                    "stopped_early": False,
                    "report_path": None,
                    "requested_stop_stage": stop_after_stage,
                })
        # merge shared metrics into resumed branches
        for t in incomplete_branches:
            td = t["task_dir"]
            bn = os.path.basename(td)
            parts = bn.split("__", 1)
            if len(parts) == 2:
                sd = os.path.join(batch_dir, f"_shared__{parts[1]}")
                if os.path.isdir(sd) and os.path.isdir(td):
                    try:
                        merge_shared_metrics(sd, td)
                    except Exception as _e:
                        print(f"  ⚠️ merge_shared_metrics failed for {bn}: {_e}")

    t_total = time.time() - t_start
    _shared_print_summary(all_results, batch_dir, t_total)


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dramachain-agent shared",
        description="DramaChain Agent 共享阶段批量执行：固定前序组件只执行一次，后续可变组件分叉并行",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--config", metavar="FILE",
        help="YAML 配置文件路径（无默认值；不给时 --llm/--image/--video/--task-name/--script-dataset 须在命令行指定，"
             "范式块、选优模式等只能写在配置文件里。示例: examples/shared_batch.yaml）",
    )

    comp_group = parser.add_argument_group("组件配置（单值=固定，多值=可变）")
    comp_group.add_argument("--llm", nargs="+", metavar="FILE")
    comp_group.add_argument("--image", nargs="+", metavar="FILE")
    comp_group.add_argument("--video", nargs="+", metavar="FILE")

    ds_group = parser.add_argument_group("剧本集")
    ds_group.add_argument("--script-dataset", metavar="FILE")
    ds_group.add_argument("--script-ids", nargs="+", metavar="ID")
    ds_group.add_argument("--script-sample", type=int, metavar="N")
    ds_group.add_argument("--script-seed", type=int, metavar="SEED")

    parser.add_argument("--task-name", metavar="NAME", help="任务名称（必填）")
    parser.add_argument("--style", default=None, help="风格描述")
    parser.add_argument("--language", default=None, help="台词语言（默认空=跟随剧本原文；如 'English' 则人物台词翻译为英语）")
    parser.add_argument("--requirement", default=None, help="用户需求")
    parser.add_argument("--output-dir", default=None, help="输出根目录（默认: .working_dir/batch_runs）")
    parser.add_argument("--batch-dir", default=None, help="直接指定批量输出目录（跳过自动生成目录名）")
    parser.add_argument("--parallel", type=int, default=None, help="最大并行任务数")
    parser.add_argument("--export", action="store_true", default=None, help="完成后上传对象存储")
    parser.add_argument("--no-report", action="store_true", default=False, help="禁止自动生成分析报告")
    parser.add_argument(
        "--stop-after-stage", default=None, choices=["llm_text", "characters", "frames", "videos"],
        help="运行到指定阶段即停止",
    )
    parser.add_argument(
        "--keep-shared", action="store_true", default=False,
        help="保留共享中间目录（默认完成后删除）",
    )

    # ── 断点续跑 ──
    parser.add_argument(
        "--resume", metavar="BATCH_DIR",
        help="断点续跑：指定上次的批量输出目录，自动检测失败/不完整的分支任务并重跑",
    )
    return parser


async def main(argv=None):
    args = build_parser().parse_args(argv)
    require_agent_home("shared")
    resolve_cli_paths(args)
    os.chdir(AGENT_HOME)
    setup_process()

    # ── 模式分支 ──
    if args.resume:
        if not os.path.isdir(args.resume):
            exit_usage_error(f"续跑目录不存在: {args.resume}")
        await _run_resume(args)
        return

    # ── 加载 YAML 配置文件 ──
    cfg = {}
    if args.config:
        if not os.path.isfile(args.config):
            exit_usage_error(f"配置文件不存在: {args.config}")
        with open(args.config, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}

    def _r(cli_val, key, default=None):
        """合并参数：命令行 > 配置文件 > 默认值。"""
        if cli_val is not None:
            return cli_val
        return cfg.get(key, default)

    # ── 解析组件列表 ──
    llm_raw = _r(args.llm, "llm")
    image_raw = _r(args.image, "image")
    video_raw = _r(args.video, "video")

    if not all([llm_raw, image_raw, video_raw]):
        exit_usage_error("必须指定 llm, image, video 三个组件（通过命令行或配置文件）")

    try:
        llm_list = _ensure_list(llm_raw)
        image_list = _ensure_list(image_raw)
        video_list = _ensure_list(video_raw)
    except ValueError as e:
        exit_usage_error(str(e))

    _validate_component_files(llm_list, image_list, video_list)

    # ── 解析运行参数 ──
    task_name = _r(args.task_name, "task_name")
    if not task_name:
        exit_usage_error("必须通过 --task-name 或配置文件指定任务名称")

    style = _r(args.style, "style", "动漫风格")
    language = _r(args.language, "language", "")
    requirement = _r(args.requirement, "requirement", "")
    output_dir = _r(args.output_dir, "output_dir", ".working_dir/batch_runs")
    parallel = _r(args.parallel, "parallel", 1)
    do_export = _r(args.export, "export", False)
    do_report = not args.no_report and bool(cfg.get("generate_report", True))
    stop_after_stage = _r(args.stop_after_stage, "stop_after_stage")
    keep_shared = args.keep_shared or cfg.get("keep_shared", False)

    # ── 自适应时长 ──
    adaptive_duration = cfg.get("adaptive_duration", True)
    duration_aware_storyboard = cfg.get("duration_aware_storyboard", False)
    max_shot_duration_override = cfg.get("max_shot_duration_override")
    max_reference_images_override = cfg.get("max_reference_images_override")
    force_ff2v_only = cfg.get("force_ff2v_only", False)

    # ── 高级视频模式（multiref / composite_grid）── 与 web/index.html radio 三选一对齐
    # 这两个字段是 dict（含 ``enabled`` / ``strategy`` 等），从 cfg 读取后整体官方原生协议，
    # 互斥校验放给 Script2VideoPipeline.init_from_config 内部处理。
    composite_grid_cfg = cfg.get("composite_grid") if isinstance(cfg.get("composite_grid"), dict) else None
    multiref_cfg = cfg.get("multiref") if isinstance(cfg.get("multiref"), dict) else None
    smartref_cfg = cfg.get("smartref") if isinstance(cfg.get("smartref"), dict) else None
    ff_lf_mode_cfg = cfg.get("ff_lf_mode") if isinstance(cfg.get("ff_lf_mode"), dict) else None
    if composite_grid_cfg and multiref_cfg \
            and composite_grid_cfg.get("enabled") and multiref_cfg.get("enabled"):
        # 与 web/routes/tasks.py 的兜底校验语义一致：双高级模式同时打开属歧义请求。
        # CLI 入口直接打印警告并保留 multiref 优先（与 init_from_config 行为一致）。
        print(
            "⚠️ composite_grid.enabled=True 与 multiref.enabled=True 互斥，"
            "已自动让 multiref 优先（init_from_config 会强制关闭 composite_grid）"
        )

    # ── AutoJudger 参数 ──
    selection_mode = cfg.get("selection_mode", "manual")
    judger_raw = cfg.get("judger")
    judger_file = None
    judger_dict = None
    if isinstance(judger_raw, str):
        judger_file = judger_raw
    elif isinstance(judger_raw, dict):
        judger_dict = judger_raw
    judger_score_threshold = cfg.get("judger_score_threshold", 7)
    max_judger_iterations = cfg.get("max_judger_iterations", 3)
    judger_retry_candidates = cfg.get("judger_retry_candidates", 3)
    max_portrait_iterations = cfg.get("max_portrait_iterations")
    max_frame_iterations = cfg.get("max_frame_iterations")
    max_video_iterations = cfg.get("max_video_iterations")

    # ── 解析剧本集 ──
    dataset_path = _r(args.script_dataset, "script_dataset")
    if not dataset_path:
        exit_usage_error("必须指定剧本集")
    if not os.path.isfile(dataset_path):
        exit_usage_error(f"剧本集不存在: {dataset_path}")

    scripts = load_script_dataset(
        dataset_path,
        ids=_r(args.script_ids, "script_ids"),
        sample=_r(args.script_sample, "script_sample"),
        seed=_r(args.script_seed, "script_seed"),
    )

    # ── 复用旧任务产物 ──
    reuse_source_dir = cfg.get("reuse_source_dir")
    reuse_stage = cfg.get("reuse_stage")

    # ── 判定共享策略 ──
    split_point = determine_split_point(llm_list, image_list, video_list)
    if reuse_source_dir and reuse_stage:
        # reuse + 多视频同桶（LLM/Image 固定、video 可变）且为高级模式
        # （multiref / grid）→ 保持 split="llm_image" 走共享：上游复用产物落入 _shared__ 一次、
        # 视频提示词预备（按本桶 cap = video_list[0]）只跑一次，再 fan-out 各视频分支 → 桶内各
        # 视频模型拿到字节级一致的提示词。
        #   - multiref：共享阶段做 bundle+选图+锚点（跳过帧图）。
        #   - grid：共享阶段按本桶 cap 生成合成图（帧图阶段，分镜从复用产物加载不重跑 LLM）
        #     + _anchored_visual_descs + 视觉精修（_visual_refined_motion_descs）。
        # 其余情形（单视频 / LLM 可变 / 标准 ff2v）退回 none（逐组合独立复用，原行为）。
        _adv_mode = (
            (isinstance(multiref_cfg, dict) and multiref_cfg.get("enabled"))
            or (isinstance(composite_grid_cfg, dict) and composite_grid_cfg.get("enabled"))
        )
        if not (split_point == "llm_image" and _adv_mode):
            split_point = "none"
    all_combos = list(itertools.product(llm_list, image_list, video_list))
    total_tasks = len(all_combos) * len(scripts)

    # ── 创建批量输出目录 ──
    if args.batch_dir:
        batch_dir = os.path.abspath(args.batch_dir)
    else:
        uuid8 = str(_uuid_mod.uuid4())[:8]
        batch_dir = os.path.join(output_dir, f"{task_name}_{uuid8}")
    os.makedirs(batch_dir, exist_ok=True)

    # ── 复制参考图片到 batch_dir，供各子任务使用 ──
    ds_ref_dir = os.path.join(os.path.dirname(os.path.abspath(dataset_path)), "script_reference_images")
    batch_ref_dir = os.path.join(batch_dir, "script_reference_images")
    if os.path.isdir(ds_ref_dir) and not os.path.exists(batch_ref_dir):
        shutil.copytree(ds_ref_dir, batch_ref_dir)

    # ── 打印执行摘要 ──
    print(f"\n{'='*60}")
    print(f"=== DramaChain Agent 共享阶段批量执行 ===")
    print(f"{'='*60}")
    print(f"  任务名称:   {task_name}")
    print(f"  LLM:        {llm_list}{'  [固定]' if len(llm_list) == 1 else '  [可变]'}")
    print(f"  Image:      {image_list}{'  [固定]' if len(image_list) == 1 else '  [可变]'}")
    print(f"  Video:      {video_list}{'  [固定]' if len(video_list) == 1 else '  [可变]'}")
    print(f"  共享策略:   {SPLIT_DESCRIPTIONS[split_point]}")
    print(f"  剧本集:     {dataset_path} ({len(scripts)} 条)")
    print(f"  组合数:     {len(all_combos)} (LLM×Image×Video)")
    print(f"  总任务:     {total_tasks} (组合×剧本)")
    print(f"  并行度:     {parallel}")
    print(f"  输出目录:   {batch_dir}")
    if do_export:
        print(f"  导出报告:   是")
    if stop_after_stage:
        print(f"  截止阶段:   {stop_after_stage}")
    if keep_shared:
        print(f"  保留共享:   是")
    if selection_mode != "manual":
        print(f"  选优模式:   {selection_mode}")
        if judger_file:
            print(f"  Judger:     {judger_file}")
    if adaptive_duration:
        print(f"  自适应时长: 是")
    if duration_aware_storyboard:
        print(f"  时长感知分镜: 是")
    print()

    if split_point == "none":
        print("提示: LLM 为多值（可变），无法共享前序产物。")
        print("      效果等同常规批量执行（dramachain-agent batch），将直接跑全量笛卡尔积。")
        print()

    # ── 候选数覆盖 ──
    cand_overrides = {k: cfg[k] for k in
                      ("character_candidate_count", "frame_candidate_count", "video_candidate_count")
                      if cfg.get(k)} or None

    # ── 保存批量元信息（供断点续跑使用）──
    batch_meta = {
        "llm_list": llm_list,
        "image_list": image_list,
        "video_list": video_list,
        "split_point": split_point,
        "style": style,
        "language": language,
        "requirement": requirement,
        "keep_shared": keep_shared,
        "scripts": scripts,
        "selection_mode": selection_mode,
        "judger_file": judger_file,
        "judger_dict": judger_dict,
        "judger_score_threshold": judger_score_threshold,
        "max_judger_iterations": max_judger_iterations,
        "judger_retry_candidates": judger_retry_candidates,
        "adaptive_duration": adaptive_duration,
        "duration_aware_storyboard": duration_aware_storyboard,
        "max_shot_duration_override": max_shot_duration_override,
        "max_reference_images_override": max_reference_images_override,
        "force_ff2v_only": force_ff2v_only,
        # 持久化高级视频模式（传递给续跑/重建分支路径），格式与 cfg 一致：
        # dict 含 ``enabled`` / ``strategy`` 等子字段。
        "composite_grid": composite_grid_cfg,
        "multiref": multiref_cfg,
        "smartref": smartref_cfg,
        "ff_lf_mode": ff_lf_mode_cfg,
        # 复用源（split_point="none" 的复用任务）：持久化以便续跑/清空重跑时重新触发
        # copy_reuse_artifacts。run_single_task 首跑会 pop 掉 config 里的 reuse_source_dir
        # 并不写回 .temp_config.yaml，故必须靠 batch_meta 保留这条链接。
        "reuse_source_dir": reuse_source_dir,
        "reuse_stage": reuse_stage,
        "candidate_overrides": cand_overrides,
        "max_portrait_iterations": max_portrait_iterations,
        "max_frame_iterations": max_frame_iterations,
        "max_video_iterations": max_video_iterations,
    }
    os.makedirs(batch_dir, exist_ok=True)
    with open(os.path.join(batch_dir, "_batch_meta.json"), "w", encoding="utf-8") as f:
        json.dump(batch_meta, f, ensure_ascii=False, indent=2)

    # ── 执行 ──
    semaphore = asyncio.Semaphore(parallel)
    t_start = time.time()

    script_coros = [
        _process_single_script(
            script_id=sid,
            script_text=stxt,
            llm_list=llm_list,
            image_list=image_list,
            video_list=video_list,
            split_point=split_point,
            batch_dir=batch_dir,
            semaphore=semaphore,
            style=style,
            language=language,
            requirement=requirement,
            do_export=do_export,
            do_report=do_report,
            stop_after_stage=stop_after_stage,
            keep_shared=keep_shared,
            candidate_overrides=cand_overrides,
            judger_file=judger_file,
            judger_dict=judger_dict,
            selection_mode=selection_mode,
            judger_score_threshold=judger_score_threshold,
            max_judger_iterations=max_judger_iterations,
            judger_retry_candidates=judger_retry_candidates,
            adaptive_duration=adaptive_duration,
            duration_aware_storyboard=duration_aware_storyboard,
            max_shot_duration_override=max_shot_duration_override,
            max_reference_images_override=max_reference_images_override,
            force_ff2v_only=force_ff2v_only,
            composite_grid_cfg=composite_grid_cfg,
            multiref_cfg=multiref_cfg,
            smartref_cfg=smartref_cfg,
            ff_lf_mode_cfg=ff_lf_mode_cfg,
            reuse_source_dir=reuse_source_dir,
            reuse_stage=reuse_stage,
            reference_images=ref_imgs,
            max_portrait_iterations=max_portrait_iterations,
            max_frame_iterations=max_frame_iterations,
            max_video_iterations=max_video_iterations,
        )
        for sid, stxt, ref_imgs in scripts
    ]

    script_results = await asyncio.gather(*script_coros, return_exceptions=True)

    all_combos = list(itertools.product(llm_list, image_list, video_list))
    all_results = []
    for i, res in enumerate(script_results):
        if isinstance(res, list):
            all_results.extend(res)
        elif isinstance(res, Exception):
            sid = scripts[i][0]
            print(f"\n[ERROR] 未处理异常 (script={sid}): {res}")
            traceback.print_exception(type(res), res, res.__traceback__)
            for c in all_combos:
                all_results.append({
                    "task": f"{stem(c[0])} × {stem(c[1])} × {stem(c[2])} × {sid}",
                    "status": "error",
                    "error": f"未处理异常: {res}",
                    "elapsed": 0,
                    "completed_stage": None,
                    "stopped_early": False,
                    "report_path": None,
                    "requested_stop_stage": stop_after_stage,
                })

    t_total = time.time() - t_start
    _shared_print_summary(all_results, batch_dir, t_total)


if __name__ == "__main__":
    asyncio.run(main())
