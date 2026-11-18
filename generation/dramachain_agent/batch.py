#!/usr/bin/env python3
"""
DramaChain Agent 离线批量 CLI

基于 configs/components/ 下的三类组件（LLM / Image / Video）自由组合，
配合 JSON 剧本集运行。task_name 为必填参数。

用法:
  # 推荐：使用 YAML 批量配置文件（task_name 等参数均在文件中配置）
  dramachain-agent batch --batch-config examples/batch.yaml

  # 命令行覆盖 batch_config 中的参数
  dramachain-agent batch --batch-config examples/batch.yaml \
    --task-name "demo_sample" --parallel 4 --script-sample 5

  # 直接指定组件 + 剧本集
  dramachain-agent batch \
    --task-name "gpt_seedance_full" \
    --llm gpt_5_5.yaml \
    --image gpt_image_2.yaml \
    --video seedance_2_5.yaml \
    --script-dataset examples/script_dataset.json

  # 运行到中间阶段即停止，并上传到对象存储（上传需 --export 且已配置对象存储）
  dramachain-agent batch \
    --batch-config examples/batch.yaml \
    --stop-after-stage frames --export

  # 断点续跑：自动检测失败/不完整任务并重跑
  dramachain-agent batch --resume .working_dir/batch_runs/demo_batch_1a2b3c4d
  dramachain-agent batch --resume .working_dir/batch_runs/demo_batch_1a2b3c4d --parallel 4

命令行里的相对路径先按当前目录解析，不存在时再按 AGENT_HOME（默认 generation/）
解析；随后进程切换到 AGENT_HOME，配置文件里的相对路径按 AGENT_HOME 解析。
"""

import argparse
import asyncio
import itertools
import json
import os
import random
import re
import shutil
import sys
import time
import traceback
import uuid as _uuid_mod
from datetime import datetime
from pathlib import Path
from typing import NoReturn, Optional

import logging as _logging
import yaml

from dramachain_agent.paths import AGENT_HOME, COMPONENTS_DIR, DOTENV_PATH, require_agent_home, resolve_user_path
from dramachain_agent.utils.env_file import load_project_dotenv
from dramachain_agent.utils.per_task_log import install_tee, _task_log_file, _same_file

PIPELINE_RUN_STATE_FILENAME = ".pipeline_run_state.json"

COMP_DIR = str(COMPONENTS_DIR)

REUSE_STAGES = ("llm_text", "characters", "frames", "videos")


def setup_process() -> None:
    """Process-wide setup for the batch entry points (``batch`` / ``shared``), never done at import:
    load ``AGENT_HOME/.env``, quiet the HTTP client loggers, and tee stdout/stderr so each
    parallel ``run_single_task`` can also write its own ``working_dir/run.log``. The tee goes in
    before the pipeline modules are imported, so logging handlers created there write through it."""
    load_project_dotenv()
    for noisy in ("openai", "httpx", "httpcore", "urllib3", "aiohttp"):
        _logging.getLogger(noisy).setLevel(_logging.WARNING)
    install_tee()


def exit_usage_error(message: str) -> NoReturn:
    """One-line argument / path error on stderr, exit status 2."""
    print(f"错误: {message}", file=sys.stderr)
    sys.exit(2)


# ---------------------------------------------------------------------------
# 配置加载
# ---------------------------------------------------------------------------

def assemble_config(
    llm_file: str,
    image_file: str,
    video_file: str,
    judger_file: str | None = None,
) -> dict:
    """从组件 YAML 文件名组装完整配置（Web 后端创建子任务也用它）。

    参数可以是：
      - 纯文件名，如 ``gpt_5_5.yaml``（自动在 configs/components/{type}/ 下查找）
      - 完整路径，如 ``configs/components/llm/gpt_5_5.yaml``
    """
    pairs = [("llm", llm_file), ("image", image_file), ("video", video_file)]
    assembled: dict = {}
    key_map = {"llm": "chat_model", "image": "image_generator", "video": "video_generator"}

    for comp_type, filename in pairs:
        if os.path.isfile(filename):
            path = filename
        else:
            path = os.path.join(COMP_DIR, comp_type, filename)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"组件配置不存在: {path}")
        with open(path, "r") as f:
            assembled[key_map[comp_type]] = yaml.safe_load(f)

    if judger_file:
        if os.path.isfile(judger_file):
            jpath = judger_file
        else:
            jpath = os.path.join(COMP_DIR, "judger", judger_file)
        if os.path.isfile(jpath):
            with open(jpath, "r") as f:
                assembled["judger"] = yaml.safe_load(f)

    assembled["_component_sources"] = {
        "llm": os.path.basename(llm_file),
        "image": os.path.basename(image_file),
        "video": os.path.basename(video_file),
    }
    if judger_file:
        assembled["_component_sources"]["judger"] = os.path.basename(judger_file)

    return assembled


def save_config(config: dict, config_path: str):
    with open(config_path, "w") as f:
        yaml.dump(config, f, default_flow_style=False, allow_unicode=True)


def apply_candidate_overrides(config: dict, overrides: dict | None):
    """Apply user-specified candidate count overrides to assembled config."""
    if not overrides:
        return
    ig = config.setdefault("image_generator", {})
    vg = config.setdefault("video_generator", {})
    if "character_candidate_count" in overrides:
        ig["character_candidate_count"] = int(overrides["character_candidate_count"])
    if "frame_candidate_count" in overrides:
        ig["candidate_count"] = int(overrides["frame_candidate_count"])
    if "video_candidate_count" in overrides:
        vg["candidate_count"] = int(overrides["video_candidate_count"])


def stem(path: str) -> str:
    return Path(path).stem


# ---------------------------------------------------------------------------
# 批量配置文件解析
# ---------------------------------------------------------------------------

def parse_batch_config(path: str) -> dict:
    """解析 YAML 格式的批量配置文件。

    返回字典，至少包含 ``llm``、``image``、``video`` 三个列表，
    可选包含 ``script_dataset``、``style``、``requirement`` 等字段。
    """
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if not isinstance(data, dict):
        raise ValueError(f"批量配置文件格式错误: {path}")

    for key in ("llm", "image", "video"):
        items = data.get(key)
        if not items or not isinstance(items, list):
            raise ValueError(f"'{key}' 字段为空或格式错误，至少需要一个组件")

    return data


# ---------------------------------------------------------------------------
# 剧本集加载
# ---------------------------------------------------------------------------

def load_script_dataset(
    dataset_path: str,
    ids: Optional[list[str]] = None,
    sample: Optional[int] = None,
    seed: Optional[int] = None,
) -> list[tuple[str, str, list[dict]]]:
    """从 JSON 剧本集加载剧本，返回 ``[(id, script_text, reference_images), ...]``。

    JSON 格式：每条记录至少包含 ``id`` 和 ``script`` 字段，可选 ``reference_images``。

    Args:
        dataset_path: JSON 文件路径
        ids: 指定 ID 列表（精确筛选）
        sample: 随机采样数目（与 ids 互斥）
        seed: 随机种子（用于采样的可复现性）
    """
    with open(dataset_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    if not isinstance(raw, list):
        raise ValueError(f"剧本集格式错误，应为 JSON 数组: {dataset_path}")

    for i, item in enumerate(raw):
        if not isinstance(item, dict) or "id" not in item or "script" not in item:
            raise ValueError(f"剧本集第 {i} 条记录缺少 'id' 或 'script' 字段")

    if ids is not None and sample is not None:
        raise ValueError("--script-ids 与 --script-sample 不可同时使用")

    if ids is not None:
        id_set = set(ids)
        filtered = [item for item in raw if item["id"] in id_set]
        missing = id_set - {item["id"] for item in filtered}
        if missing:
            print(f"警告: 以下 ID 在剧本集中未找到: {sorted(missing)}")
        entries = filtered
    elif sample is not None:
        if sample >= len(raw):
            print(f"提示: 采样数 {sample} >= 剧本集总数 {len(raw)}，将使用全量数据")
            entries = raw
        else:
            rng = random.Random(seed)
            entries = rng.sample(raw, sample)
    else:
        entries = raw

    if not entries:
        raise ValueError("筛选后无可用剧本，请检查 ID 列表或剧本集内容")

    return [(item["id"], item["script"], item.get("reference_images") or []) for item in entries]


# ---------------------------------------------------------------------------
# 运行状态持久化
# ---------------------------------------------------------------------------

def _safe_read_json(path: str) -> dict:
    try:
        if not path or not os.path.exists(path):
            return {}
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _atomic_write_json(path: str, payload: dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)


def _run_state_path(target_dir: str) -> str:
    return os.path.join(target_dir, PIPELINE_RUN_STATE_FILENAME)


def _write_run_state(target_dir: str, **fields) -> str:
    path = _run_state_path(target_dir)
    state = _safe_read_json(path)
    state.update(fields)
    state["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    _atomic_write_json(path, state)
    return path


def _unwrap_retry_error(exc: BaseException) -> BaseException:
    """Extract the underlying cause from a tenacity RetryError.

    tenacity wraps the real exception in ``RetryError`` whose ``str()``
    is unhelpful (``RetryError[<Future ...>]``).  We dig out the actual
    last-attempt exception so the error message shown in the UI is
    meaningful (e.g. ``BadRequestError: content filtered …``).
    """
    try:
        from tenacity import RetryError
        if isinstance(exc, RetryError) and exc.last_attempt is not None:
            inner = exc.last_attempt.exception()
            if inner is not None:
                return inner
    except Exception:
        pass
    return exc


# Messages raised when a provider's API key variable is empty: tools/llm_providers.py (LLM / judger)
# and the Gemini image / video generators.
_MISSING_KEY_MESSAGES = (re.compile(r"Missing API key\b"), re.compile(r"环境变量 \S+ 未设置"))


def missing_api_key_message(exc: Optional[BaseException]) -> Optional[str]:
    """Message of a missing-API-key error in ``exc`` or its cause chain; None for any other error."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        text = str(exc)
        if any(p.match(text) for p in _MISSING_KEY_MESSAGES):
            return f"{text}（在 shell 中设置，或写入 {DOTENV_PATH}）"
        exc = exc.__cause__ or exc.__context__
    return None


# ---------------------------------------------------------------------------
# 断点续跑：扫描不完整任务
# ---------------------------------------------------------------------------

def _read_file_safe(path: str) -> str:
    """安全读取文本文件，不存在或出错返回空字符串。"""
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read().strip()
    except Exception:
        return ""


def _shot_has_usable_video(shot_path: str) -> bool:
    """该 shot 是否已有可用视频产物（兼容所有生成范式）。

    可用 = 顶层 video.mp4 存在，或 video_candidates/ 下存在任意成功候选
    (video_N.mp4 / candidate_N.mp4，FAILED 标记不算)。
    """
    if os.path.exists(os.path.join(shot_path, "video.mp4")):
        return True
    vc_dir = os.path.join(shot_path, "video_candidates")
    if os.path.isdir(vc_dir):
        for f in os.listdir(vc_dir):
            if f.endswith(".mp4"):
                return True
    return False


def _shot_has_frame_artifact(shot_path: str) -> bool:
    """该 shot 是否已有帧产物（standard / smartref 范式才会生成帧）。

    可用 = first_frame.png / last_frame.png 存在，或 *_frame_candidates/ 下
    存在任意成功候选 (candidate_N.png)。multiref2v 范式跳过帧阶段，
    此处自然返回 False，由视频产物判定接管。
    """
    for name in ("first_frame.png", "last_frame.png"):
        if os.path.exists(os.path.join(shot_path, name)):
            return True
    for cand_dir_name in ("first_frame_candidates", "last_frame_candidates"):
        cand_dir = os.path.join(shot_path, cand_dir_name)
        if os.path.isdir(cand_dir) and any(
            f.endswith(".png") for f in os.listdir(cand_dir)
        ):
            return True
    return False


def _has_shot_failures(task_dir: str) -> list[str]:
    """检查 shots/ 下是否存在未被成功产物覆盖的失败标记，返回失败列表。

    兼容所有生成范式（standard / smartref / multiref2v）：失败标记可能位于
    shot 顶层 (frame_FAILED.txt / video_FAILED.txt) 或 video_candidates/ 子目录
    (video_N_FAILED.txt / candidate_N_FAILED.txt)。早期实现只扫描 shot 顶层，
    导致 multiref2v 的候选级失败标记 (video_N_FAILED.txt) 被遗漏，进而把含失败
    shot 的任务误判为完全成功、续跑时跳过。

    仅当对应产物确实缺失时才计入失败：多候选中部分失败但整体已产出可用视频/帧
    的 shot 不应被判定为失败，否则会触发无意义重跑。
    """
    shots_dir = os.path.join(task_dir, "shots")
    failures = []
    if not os.path.isdir(shots_dir):
        return failures
    for shot_name in sorted(os.listdir(shots_dir)):
        shot_path = os.path.join(shots_dir, shot_name)
        if not os.path.isdir(shot_path):
            continue

        # 收集该 shot 下所有 FAILED 标记（含 video_candidates/ 子目录）
        markers = []
        for fname in os.listdir(shot_path):
            if fname.endswith("_FAILED.txt"):
                markers.append((fname, f"shots/{shot_name}/{fname}"))
        vc_dir = os.path.join(shot_path, "video_candidates")
        if os.path.isdir(vc_dir):
            for fname in os.listdir(vc_dir):
                if fname.endswith("_FAILED.txt"):
                    markers.append(
                        (fname, f"shots/{shot_name}/video_candidates/{fname}")
                    )
        if not markers:
            continue

        has_video = _shot_has_usable_video(shot_path)
        has_frame = _shot_has_frame_artifact(shot_path)
        for fname, rel in markers:
            # frame 类标记：已有帧产物则视为已补救
            if fname.startswith("frame") and has_frame:
                continue
            # video / candidate 类标记：已有可用视频则视为已补救
            if ("video" in fname or "candidate" in fname) and has_video:
                continue
            failures.append(rel)
    return failures


def _has_missing_artifacts(task_dir: str, state_data: dict) -> str | None:
    """Check if a 'success' task has missing downstream artifacts (e.g. due to regen).

    Returns a reason string if artifacts are missing, None otherwise.
    """
    stop_stage = state_data.get("requested_stop_stage")
    if stop_stage in ("characters", "frames"):
        return None

    shots_dir = os.path.join(task_dir, "shots")
    if not os.path.isdir(shots_dir):
        return None

    shot_dirs = [
        d for d in sorted(os.listdir(shots_dir))
        if d.isdigit() and os.path.isdir(os.path.join(shots_dir, d))
    ]
    if not shot_dirs:
        return None

    missing_videos = []
    for sn in shot_dirs:
        sp = os.path.join(shots_dir, sn)
        # 任何 shot 缺少可用视频即视为产物缺失。早期实现要求该 shot 必须先有
        # first_frame.png 才判定，导致 multiref2v 范式（跳过帧阶段、无 first_frame）
        # 的失败 shot 永远检测不到、续跑被跳过。改为直接检测视频产物，覆盖所有范式。
        if not _shot_has_usable_video(sp):
            missing_videos.append(sn)

    if missing_videos:
        return f"{len(missing_videos)} 个 shot 缺少视频 (shot {', '.join(missing_videos[:5])})"

    has_final = os.path.exists(os.path.join(task_dir, "final_video.mp4"))
    all_videos_done = all(
        os.path.exists(os.path.join(shots_dir, sn, "video.mp4"))
        for sn in shot_dirs
    )
    if all_videos_done and not has_final:
        return "重抽后缺少最终拼接视频"

    return None


def scan_incomplete_tasks(batch_dir: str, stop_after_stage: str | None = None) -> list[dict]:
    """扫描批量输出目录，找出需要重跑的任务。

    判定规则（满足任一即需重跑）：
      1. .pipeline_run_state.json 不存在
      2. state 为 "error" 或 "running"
      3. state 为 "success" 但存在 shot 级 FAILED 标记
      4. state 为 "success" 但重抽导致下游产物缺失
      5. stopped_early=True 且 completed_stage 不同于当前 stop_after_stage（HITL 推进）

    Returns:
        列表，每个元素为 dict:
          task_dir, task_name, reason, config_path, script, style, requirement
    """
    incomplete = []

    if not os.path.isdir(batch_dir):
        exit_usage_error(f"批量目录不存在: {batch_dir}")

    for entry in sorted(os.listdir(batch_dir)):
        task_dir = os.path.join(batch_dir, entry)
        if not os.path.isdir(task_dir):
            continue

        config_path = os.path.join(task_dir, ".temp_config.yaml")
        if not os.path.isfile(config_path):
            continue

        state_path = _run_state_path(task_dir)
        state_data = _safe_read_json(state_path)

        reason = None
        state_val = state_data.get("state")

        if not state_data or state_val is None:
            reason = "无运行状态文件"
        elif state_val == "error":
            error_msg = state_data.get("error", "")
            reason = f"执行失败: {error_msg[:80]}" if error_msg else "执行失败"
        elif state_val == "running":
            reason = "执行中断（进程被终止）"
        elif state_val in ("cancelled", "canceled", "interrupted"):
            # 手动取消 / 中断的任务同样视为"未完成"，从断点续跑。早期遗漏此分支
            # 导致 cancelled 任务在续跑扫描中被跳过 → 误判为已完成。
            reason = "已取消/中断，从断点续跑"
        elif state_val == "partial_success":
            shot_failures = state_data.get("shot_failures") or _has_shot_failures(task_dir)
            if shot_failures:
                reason = f"部分 shot 失败 ({len(shot_failures)} 个): {', '.join(shot_failures[:3])}"
                if len(shot_failures) > 3:
                    reason += f" ... 等共 {len(shot_failures)} 个"
            else:
                reason = "部分完成（标记为 partial_success）"
        elif state_val == "success":
            if state_data.get("stopped_early"):
                completed = state_data.get("completed_stage")
                if stop_after_stage != completed:
                    target_label = stop_after_stage or "完整流程"
                    reason = f"阶段推进: {completed} → {target_label}"
            if not reason:
                shot_failures = _has_shot_failures(task_dir)
                if shot_failures:
                    reason = f"部分 shot 失败 ({len(shot_failures)} 个): {', '.join(shot_failures[:3])}"
                    if len(shot_failures) > 3:
                        reason += f" ... 等共 {len(shot_failures)} 个"
                else:
                    reason = _has_missing_artifacts(task_dir, state_data)

        if reason:
            script = _read_file_safe(os.path.join(task_dir, "script.txt"))
            style = _read_file_safe(os.path.join(task_dir, "style.txt"))
            requirement = _read_file_safe(os.path.join(task_dir, "user_requirement.txt"))
            language = _read_file_safe(os.path.join(task_dir, "language.txt"))

            if not script:
                print(f"  [跳过] {entry}: 缺少 script.txt，无法重跑")
                continue

            incomplete.append({
                "task_dir": task_dir,
                "task_name": entry,
                "reason": reason,
                "config_path": config_path,
                "script": script,
                "style": style,
                "requirement": requirement,
                "language": language,
            })

    return incomplete


# ---------------------------------------------------------------------------
# 单任务执行
# ---------------------------------------------------------------------------

async def run_single_task(
    config: dict,
    config_label: str,
    script: str,
    style: str,
    requirement: str,
    working_dir: str,
    semaphore: asyncio.Semaphore,
    task_label: str,
    export: bool = False,
    generate_report: bool = True,
    stop_after_stage: str | None = None,
    reference_images: list[dict] = None,
    language: str = "",
    resume: bool = False,
):
    async with semaphore:
        os.makedirs(working_dir, exist_ok=True)

        # Per-task stdout/stderr tee → working_dir/run.log. Lets the web
        # /api/.../log endpoint serve the per-subtask file directly instead
        # of trying to slice the unified parent log by [START]/working_dir
        # markers — that slicing breaks under --parallel ≥ 2 because every
        # other subtask's [START] shuts off capturing for the target one.
        # Skip if subprocess stdout already targets the same file (single-
        # task launches via launch_subtask_run / launch_custom_subtask).
        _ptlog_f = None
        _ptlog_token = None
        try:
            _ptlog_f = open(os.path.join(working_dir, "run.log"), "a", encoding="utf-8", buffering=1)
            try:
                _base_stream = sys.stdout._base if hasattr(sys.stdout, "_base") else sys.stdout
                if _same_file(_ptlog_f.fileno(), _base_stream.fileno()):
                    _ptlog_f.close()
                    _ptlog_f = None
            except Exception:
                pass
            if _ptlog_f is not None:
                install_tee()
                _ptlog_token = _task_log_file.set(_ptlog_f)
        except OSError:
            _ptlog_f = None

        try:
            print(f"\n{'='*60}")
            print(f"[START] {task_label}")
            print(f"  config:      {config_label}")
            print(f"  working_dir: {working_dir}")
            if stop_after_stage:
                print(f"  stop_stage:  {stop_after_stage}")
            print(f"{'='*60}")

            # ── 复用旧任务产物 ──
            reuse_source_dir = config.pop("reuse_source_dir", None)
            reuse_stage = config.pop("reuse_stage", None)
            if reuse_source_dir and reuse_stage and os.path.isdir(reuse_source_dir):
                from dramachain_agent.reuse import copy_reuse_artifacts
                print(f"  reuse_from: {reuse_source_dir} (stage: {reuse_stage})")
                copy_reuse_artifacts(reuse_source_dir, working_dir, reuse_stage)
                print(f"  reuse copy done.")

            config["working_dir"] = working_dir

            temp_config_path = os.path.join(working_dir, ".temp_config.yaml")
            save_config(config, temp_config_path)

            # force_ff2v_only=True 时（含 video YAML flf2v_supported=false 的自动强制）
            # 给 user_requirement 注入硬约束 hint，让 design_storyboard 阶段 LLM 前置规避
            # "shot 中段引入新角色"。**augmented 版本落盘**到 user_requirement.txt，
            # 后续所有 LLM 调用 / 续跑读取都拿到同一份。
            from dramachain_agent.utils.requirement_hint import compute_effective_user_requirement, resolve_effective_force_ff2v_only
            _effective_force = resolve_effective_force_ff2v_only(config)
            requirement = compute_effective_user_requirement(requirement, force_ff2v_only=_effective_force)

            for fname, content in [("script.txt", script), ("style.txt", style),
                                   ("user_requirement.txt", requirement), ("language.txt", language or "")]:
                with open(os.path.join(working_dir, fname), "w", encoding="utf-8") as f:
                    f.write(content)

            if reference_images:
                ref_img_dir = os.path.join(working_dir, "script_reference_images")
                os.makedirs(ref_img_dir, exist_ok=True)
                parent_ref_dir = os.path.join(os.path.dirname(os.path.abspath(working_dir)), "script_reference_images")
                manifest = []
                for img_entry in reference_images:
                    img_id = img_entry.get("id", "")
                    local_path = None
                    if img_id and os.path.isdir(parent_ref_dir):
                        for fname_candidate in os.listdir(parent_ref_dir):
                            if os.path.splitext(fname_candidate)[0] == img_id:
                                src = os.path.join(parent_ref_dir, fname_candidate)
                                dst = os.path.join(ref_img_dir, fname_candidate)
                                if not os.path.exists(dst):
                                    shutil.copy2(src, dst)
                                local_path = dst
                                break
                    entry = dict(img_entry)
                    entry["local_path"] = local_path
                    manifest.append(entry)
                manifest_path = os.path.join(working_dir, "script_reference_images.json")
                with open(manifest_path, "w", encoding="utf-8") as f:
                    json.dump(manifest, f, ensure_ascii=False, indent=2)

            t0 = time.time()
            completed_stage = None
            stopped_early = False
            result = None
            report_path = None
            should_export = export
            _write_run_state(
                working_dir,
                state="running",
                error=None,
                working_dir=working_dir,
                requested_stop_stage=stop_after_stage,
                completed_stage=None,
                stopped_early=False,
                report_path=None,
                started_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                ended_at=None,
            )
            try:
                from dramachain_agent.pipelines.script2video_pipeline import Script2VideoPipeline
                from dramachain_agent.tools.export_report import assemble_report, upload_report
                from dramachain_agent.utils.object_storage import storage_enabled

                pipeline = Script2VideoPipeline.init_from_config(config_path=temp_config_path)
                # 续跑：保留已成功的视频/帧产物，只补失败或缺失的 shot。
                pipeline._resume_keep_existing = resume
                if stop_after_stage:
                    pipeline_result = await pipeline.run_until_stage(
                        script=script,
                        user_requirement=requirement,
                        style=style,
                        stop_after_stage=stop_after_stage,
                    )
                    result = pipeline_result.result_path
                    completed_stage = pipeline_result.completed_stage
                    stopped_early = pipeline_result.stopped_early
                else:
                    result = await pipeline(script=script, user_requirement=requirement, style=style)
                    completed_stage = "final"
                    stopped_early = False

                elapsed = time.time() - t0
                print(f"\n[DONE] {task_label}  ({elapsed:.0f}s)")
                print(f"  result: {result}")

                shot_failures = _has_shot_failures(working_dir)
                final_state = "success"
                if shot_failures:
                    final_state = "partial_success"
                    print(f"  ⚠️ 部分 shot 失败 ({len(shot_failures)}): {', '.join(shot_failures[:5])}")

                _write_run_state(
                    working_dir,
                    state=final_state,
                    completed_stage=completed_stage,
                    stopped_early=stopped_early,
                    shot_failures=shot_failures if shot_failures else None,
                    ended_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                )

                if generate_report or should_export:
                    try:
                        report_path = assemble_report(working_dir)
                    except Exception as asm_err:
                        print(f"  ⚠️ assemble_report 失败: {asm_err}")

                if should_export and not storage_enabled():
                    print("  ⚠️ 对象存储未配置，报告仅保存在本地")
                    should_export = False

                if should_export:
                    report_path = upload_report(working_dir)
                    report_data = _safe_read_json(report_path)
                    report_errors = report_data.get("errors") if isinstance(report_data, dict) else None
                    if report_errors:
                        raise RuntimeError(f"Export completed with {len(report_errors)} error(s). See {report_path}")
                    _write_run_state(
                        working_dir,
                        state=final_state,
                        completed_stage=completed_stage,
                        stopped_early=stopped_early,
                        shot_failures=shot_failures if shot_failures else None,
                        report_path=report_path,
                        ended_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    )

                return {
                    "task": task_label,
                    "status": "ok",
                    "result": str(result),
                    "elapsed": elapsed,
                    "completed_stage": completed_stage,
                    "stopped_early": stopped_early,
                    "report_path": report_path,
                    "requested_stop_stage": stop_after_stage,
                }

            except Exception as e:
                elapsed = time.time() - t0
                root_exc = _unwrap_retry_error(e)
                missing_key = missing_api_key_message(root_exc)
                print(f"\n[FAIL] {task_label}  ({elapsed:.0f}s)")
                print(f"  error: {missing_key or root_exc}")
                if not missing_key:
                    traceback.print_exc()
                _write_run_state(
                    working_dir,
                    state="error",
                    completed_stage=completed_stage,
                    stopped_early=stopped_early,
                    report_path=report_path,
                    error=f"{type(root_exc).__name__}: {root_exc}",
                    ended_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                )
                return {
                    "task": task_label,
                    "status": "error",
                    "error": str(root_exc),
                    "elapsed": elapsed,
                    "completed_stage": completed_stage,
                    "stopped_early": stopped_early,
                    "report_path": report_path,
                    "requested_stop_stage": stop_after_stage,
                }

        finally:
            if _ptlog_token is not None:
                _task_log_file.reset(_ptlog_token)
            if _ptlog_f is not None:
                try:
                    _ptlog_f.flush()
                    _ptlog_f.close()
                except Exception:
                    pass


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------

# 命令行里表示路径的参数：main() 在切换到 AGENT_HOME 之前先把它们解析成绝对路径。
_PATH_ARGS = ("config", "batch_config", "script_dataset", "output_dir", "batch_dir", "resume")
# 组件参数既可以是路径，也可以是 configs/components/<type>/ 下的文件名；两处都找不到时保持原样。
_COMPONENT_ARGS = ("llm", "image", "video")


def resolve_cli_paths(args: argparse.Namespace, cwd: Optional[str] = None) -> argparse.Namespace:
    """把命令行里的相对路径先按调用时的当前目录、再按 AGENT_HOME 解析成绝对路径（原地修改并返回 args）。"""
    for name in _PATH_ARGS:
        if hasattr(args, name):
            setattr(args, name, resolve_user_path(getattr(args, name), cwd=cwd))
    for name in _COMPONENT_ARGS:
        values = getattr(args, name, None)
        if values:
            setattr(args, name, [resolve_user_path(v, cwd=cwd, keep_missing=True) for v in values])
    return args


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dramachain-agent batch",
        description="DramaChain Agent 离线批量：基于组件配置 + JSON 剧本集，支持 LLM×Image×Video×Script 笛卡尔积并行",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # ── 组件配置（二选一：直接指定 or 批量文件） ──
    comp_group = parser.add_argument_group("组件配置（二选一）")
    comp_group.add_argument(
        "--llm", nargs="+", metavar="FILE",
        help="一个或多个 LLM 组件 YAML（文件名或路径，如 gpt_5_5.yaml）",
    )
    comp_group.add_argument(
        "--image", nargs="+", metavar="FILE",
        help="一个或多个 Image 组件 YAML（文件名或路径，如 gpt_image_2.yaml）",
    )
    comp_group.add_argument(
        "--video", nargs="+", metavar="FILE",
        help="一个或多个 Video 组件 YAML（文件名或路径，如 seedance_2_5.yaml）",
    )
    comp_group.add_argument(
        "--batch-config", metavar="FILE",
        help="从 YAML 批量配置文件读取全部设置（含 llm/image/video/script_dataset 等）",
    )

    # ── 剧本集 ──
    ds_group = parser.add_argument_group("剧本集")
    ds_group.add_argument(
        "--script-dataset", metavar="FILE",
        help="JSON 剧本集路径（每条含 id/script 字段，可选 category1/2/3、tags）",
    )
    ds_group.add_argument(
        "--script-ids", nargs="+", metavar="ID",
        help="指定执行的剧本 ID 列表",
    )
    ds_group.add_argument(
        "--script-sample", type=int, metavar="N",
        help="随机采样 N 条剧本执行",
    )
    ds_group.add_argument(
        "--script-seed", type=int, metavar="SEED",
        help="采样随机种子（用于可复现性）",
    )

    # ── 运行参数 ──
    parser.add_argument("--task-name", metavar="NAME", help="任务名称（必填），输出目录为 {output-dir}/{task_name}_{uuid8}")
    parser.add_argument("--style", default=None, help="风格描述（默认: 动漫风格；真人剧可填 '写实，真人风格'）")
    parser.add_argument("--language", default=None, help="台词语言（默认空=跟随剧本原文；如 'English' 则人物台词翻译为英语）")
    parser.add_argument("--requirement", default=None, help="用户需求")
    parser.add_argument("--output-dir", default=None, help="输出根目录（默认: .working_dir/batch_runs）")
    parser.add_argument("--batch-dir", default=None, help="直接指定批量输出目录（跳过自动生成目录名）")
    parser.add_argument("--parallel", type=int, default=None, help="最大并行任务数（默认: 1）")
    parser.add_argument("--export", action="store_true", default=None, help="完成后自动运行 export_report 上传对象存储")
    parser.add_argument("--no-report", action="store_true", default=False, help="禁止自动生成分析报告（默认会生成）")
    parser.add_argument(
        "--stop-after-stage", default=None,
        choices=["llm_text", "characters", "frames", "videos"],
        help="运行到指定中间阶段即停止；llm_text=剧本分析+分镜+摄像机树（不跑肖像），characters=角色肖像图，frames=分镜首尾帧图，videos=分镜视频；只有同时给 --export（且已配置对象存储）才会上传当前 working_dir",
    )

    # ── 断点续跑 ──
    parser.add_argument(
        "--resume", metavar="BATCH_DIR",
        help="断点续跑：指定上次的批量输出目录，自动检测失败/不完整任务并重跑",
    )
    return parser


async def main(argv=None):
    args = build_parser().parse_args(argv)
    require_agent_home("batch")
    resolve_cli_paths(args)
    os.chdir(AGENT_HOME)
    setup_process()

    # ================================================================
    # 模式分支：--resume 断点续跑 vs 正常新建批量任务
    # ================================================================

    if args.resume:
        if not os.path.isdir(args.resume):
            exit_usage_error(f"续跑目录不存在: {args.resume}")
        await _run_resume(args)
    else:
        await _run_new_batch(args)


_REUSE_PROBE_FILES = {
    "llm_text": "storyboard.json",
    "characters": "characters.json",
    "frames": "storyboard.json",
    "videos": "storyboard.json",
}


def restore_reuse_source(config: dict, task_dir: str, batch_dir: str, batch_meta: Optional[dict]) -> None:
    """续跑时把复用源重新注入运行配置。

    run_single_task 首跑会 pop 掉 reuse_source_dir / reuse_stage，不写回 .temp_config.yaml，故续跑 /
    清空重跑时配置里没有这条链接。被复用阶段的关键产物已不在盘上（清空重跑）时，从 batch_meta（旧批次
    没有时回退批次 config.yaml）重新注入，触发再次拷贝；产物仍在的正常续跑不注入，避免覆盖已有产物。
    """
    if config.get("reuse_source_dir"):
        return
    rsd = (batch_meta or {}).get("reuse_source_dir")
    rst = (batch_meta or {}).get("reuse_stage")
    if not (rsd and rst):
        try:
            with open(os.path.join(batch_dir, "config.yaml"), "r", encoding="utf-8") as f:
                batch_cfg = yaml.safe_load(f) or {}
            rsd, rst = batch_cfg.get("reuse_source_dir"), batch_cfg.get("reuse_stage")
        except Exception:
            pass
    if rsd and rst and os.path.isdir(rsd):
        probe = _REUSE_PROBE_FILES.get(rst, "characters.json")
        if not os.path.exists(os.path.join(task_dir, probe)):
            config["reuse_source_dir"] = rsd
            config["reuse_stage"] = rst
            print(f"  [续跑] 检测到复用产物缺失（{probe}），重新注入复用源 reuse_stage={rst}，将再次从源拷贝")


async def _run_resume(args):
    """断点续跑模式：扫描已有批量目录，重跑失败/不完整的任务。"""

    batch_dir = args.resume
    parallel = args.parallel if args.parallel is not None else 1
    do_export = args.export if args.export is not None else False
    do_report = not args.no_report
    stop_after_stage = args.stop_after_stage

    incomplete = scan_incomplete_tasks(batch_dir, stop_after_stage=stop_after_stage)

    if not incomplete:
        print(f"\n=== 断点续跑 ===")
        print(f"  批量目录: {batch_dir}")
        print(f"  所有任务均已成功完成，无需重跑。")
        return

    print(f"\n=== DramaChain Agent 断点续跑 ===")
    print(f"  批量目录: {batch_dir}")
    print(f"  待重跑:   {len(incomplete)} 个任务")
    print(f"  并行度:   {parallel}")
    if do_export:
        print(f"  导出报告: 是")
    if stop_after_stage:
        print(f"  截止阶段: {stop_after_stage}")
    print()

    for i, t in enumerate(incomplete, 1):
        print(f"  [{i}] {t['task_name']}")
        print(f"      原因: {t['reason']}")
    print()

    semaphore = asyncio.Semaphore(parallel)
    coros = []
    batch_meta = _safe_read_json(os.path.join(batch_dir, "_batch_meta.json"))

    for t in incomplete:
        with open(t["config_path"], "r") as f:
            config = yaml.safe_load(f)
        restore_reuse_source(config, t["task_dir"], batch_dir, batch_meta)

        coros.append(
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
                language=t.get("language", ""),
                resume=True,
            )
        )

    t_start = time.time()
    results = await asyncio.gather(*coros)
    t_total = time.time() - t_start

    _print_summary(results, batch_dir, t_total)


async def _run_new_batch(args):
    """正常新建批量任务模式。"""

    # ── 解析组件列表 ──
    batch_data: dict = {}
    if args.batch_config:
        if args.llm or args.image or args.video:
            exit_usage_error("--batch-config 与 --llm/--image/--video 不可同时使用")
        if not os.path.isfile(args.batch_config):
            exit_usage_error(f"批量配置文件不存在: {args.batch_config}")
        batch_data = parse_batch_config(args.batch_config)
        llm_list = batch_data["llm"]
        image_list = batch_data["image"]
        video_list = batch_data["video"]
    elif args.llm and args.image and args.video:
        llm_list = args.llm
        image_list = args.image
        video_list = args.video
    else:
        exit_usage_error("必须指定 --llm/--image/--video 三个组件参数，或使用 --batch-config 批量配置文件")

    # 验证组件文件存在性
    for comp_type, files in [("llm", llm_list), ("image", image_list), ("video", video_list)]:
        for f in files:
            resolved = f if os.path.isfile(f) else os.path.join(COMP_DIR, comp_type, f)
            if not os.path.isfile(resolved):
                print(f"错误: {comp_type} 组件配置不存在: {f} (尝试路径: {resolved})", file=sys.stderr)
                sys.exit(1)

    # ── 合并参数（命令行 > batch_config YAML > 默认值） ──
    def _resolve(cli_val, yaml_key, default=None):
        if cli_val is not None:
            return cli_val
        if batch_data and yaml_key in batch_data:
            return batch_data[yaml_key]
        return default

    task_name = _resolve(args.task_name, "task_name")
    effective_style = _resolve(args.style, "style", "动漫风格")
    effective_language = _resolve(args.language, "language", "")
    effective_requirement = _resolve(args.requirement, "requirement", "")
    output_dir = _resolve(args.output_dir, "output_dir", ".working_dir/batch_runs")
    parallel = _resolve(args.parallel, "parallel", 1)
    do_export = _resolve(args.export, "export", False)
    do_report = not args.no_report and bool(_resolve(None, "generate_report", True))
    stop_after_stage = _resolve(args.stop_after_stage, "stop_after_stage")

    # task_name 必填校验
    if not task_name:
        exit_usage_error("必须通过 --task-name 或 batch_config YAML 中的 task_name 字段指定任务名称")

    # ── 解析剧本集筛选参数（命令行 > batch_config YAML） ──
    ds_ids = _resolve(args.script_ids, "script_ids")
    ds_sample = _resolve(args.script_sample, "script_sample")
    ds_seed = _resolve(args.script_seed, "script_seed")

    # ── 解析剧本集（优先级：命令行 > batch_config YAML） ──
    dataset_path = _resolve(args.script_dataset, "script_dataset")
    if not dataset_path:
        exit_usage_error("必须通过 --script-dataset 指定剧本集，或在 --batch-config YAML 中配置 script_dataset 字段")
    if not os.path.isfile(dataset_path):
        exit_usage_error(f"剧本集不存在: {dataset_path}")

    # ── 选优模式 / 分镜时长与参考图上限覆盖 / 复用旧任务产物（与 shared 相同的键） ──
    selection_mode = _resolve(None, "selection_mode", "manual")
    max_shot_duration_override = _resolve(None, "max_shot_duration_override")
    max_reference_images_override = _resolve(None, "max_reference_images_override")
    reuse_source_dir = _resolve(None, "reuse_source_dir")
    reuse_stage = _resolve(None, "reuse_stage")
    if reuse_source_dir or reuse_stage:
        if not (reuse_source_dir and reuse_stage):
            exit_usage_error("reuse_source_dir 与 reuse_stage 必须同时设置")
        if reuse_stage not in REUSE_STAGES:
            exit_usage_error(f"reuse_stage 必须是 {' / '.join(REUSE_STAGES)} 之一，得到: {reuse_stage}")
        if not os.path.isdir(reuse_source_dir):
            exit_usage_error(f"复用源目录不存在: {reuse_source_dir}")
        reuse_source_dir = os.path.abspath(reuse_source_dir)

    scripts = load_script_dataset(dataset_path, ids=ds_ids, sample=ds_sample, seed=ds_seed)

    # ── 构建批量输出目录（{task_name}_{uuid8}） ──
    if args.batch_dir:
        batch_dir = os.path.abspath(args.batch_dir)
    else:
        uuid8 = str(_uuid_mod.uuid4())[:8]
        batch_dirname = f"{task_name}_{uuid8}"
        batch_dir = os.path.join(output_dir, batch_dirname)
    os.makedirs(batch_dir, exist_ok=True)

    # ── 复制参考图片到 batch_dir，供各子任务使用 ──
    ds_ref_dir = os.path.join(os.path.dirname(os.path.abspath(dataset_path)), "script_reference_images")
    batch_ref_dir = os.path.join(batch_dir, "script_reference_images")
    if os.path.isdir(ds_ref_dir) and not os.path.exists(batch_ref_dir):
        shutil.copytree(ds_ref_dir, batch_ref_dir)

    # ── 构建任务列表（LLM × Image × Video × Script 笛卡尔积） ──
    combos = list(itertools.product(llm_list, image_list, video_list))
    tasks = list(itertools.product(combos, scripts))
    total = len(tasks)

    print(f"\n=== DramaChain Agent 离线批量 ===")
    print(f"  任务名称: {task_name}")
    print(f"  LLM 组件:   {llm_list}")
    print(f"  Image 组件: {image_list}")
    print(f"  Video 组件: {video_list}")
    print(f"  剧本集:   {dataset_path} ({len(scripts)} 条)")
    print(f"  组合数:   {len(combos)} (LLM×Image×Video)")
    print(f"  总任务:   {total} (组合×脚本)")
    print(f"  并行度:   {parallel}")
    print(f"  输出目录: {batch_dir}")
    if do_export:
        print(f"  导出报告: 是")
    if stop_after_stage:
        print(f"  截止阶段: {stop_after_stage}")
    print()

    semaphore = asyncio.Semaphore(parallel)
    coros = []

    cand_overrides = {k: batch_data[k] for k in
                      ("character_candidate_count", "frame_candidate_count", "video_candidate_count")
                      if batch_data.get(k)} or None

    judger_file = batch_data.get("judger") if batch_data else None
    judger_score_threshold = batch_data.get("judger_score_threshold", 7) if batch_data else 7
    max_judger_iterations = batch_data.get("max_judger_iterations", 3) if batch_data else 3
    max_portrait_iterations = batch_data.get("max_portrait_iterations") if batch_data else None
    max_frame_iterations = batch_data.get("max_frame_iterations") if batch_data else None
    max_video_iterations = batch_data.get("max_video_iterations") if batch_data else None
    judger_retry_candidates = batch_data.get("judger_retry_candidates", 3) if batch_data else 3
    adaptive_duration = batch_data.get("adaptive_duration", True) if batch_data else True
    duration_aware_storyboard = batch_data.get("duration_aware_storyboard", False) if batch_data else False
    force_ff2v_only = batch_data.get("force_ff2v_only", False) if batch_data else False
    # 生成范式块（与 web/index.html 的 advanced-mode radio 对齐）：
    #   composite_grid: 宫格生视频（Route A=合成图 / Route B=N 关键帧）
    #   multiref:       多参考生视频（跳过 frames，直接 refimg2v 用关键元素图）
    # 这两个字段是 dict（含 `enabled` / `strategy` 等），需要原样传递到子任务 config，
    # 否则 init_from_config 取不到，会回落到默认值（composite_grid 默认 enabled=True，
    # multiref 默认 enabled=False），导致勾了"多参考"也照样跑帧图阶段。
    composite_grid_cfg = batch_data.get("composite_grid") if batch_data else None
    multiref_cfg = batch_data.get("multiref") if batch_data else None
    # smartref: multiref 的智能继承帧变体（复用 multiref 基建 + 按继承关系拓扑生成）。
    smartref_cfg = batch_data.get("smartref") if batch_data else None
    # ff_lf_mode: 首尾帧模式（标准流程换机位时不调视频模型转场），与上面三种互斥，它们优先。
    ff_lf_mode_cfg = batch_data.get("ff_lf_mode") if batch_data else None

    # ── 保存批量元信息：字段与 shared 写的 _batch_meta.json 一致，export 靠其中的组件文件名切分分支目录名 ──
    batch_meta = {
        "llm_list": llm_list,
        "image_list": image_list,
        "video_list": video_list,
        # 每个组合独立跑全流程，没有共享阶段
        "split_point": "none",
        "style": effective_style,
        "language": effective_language,
        "requirement": effective_requirement,
        "keep_shared": False,
        "scripts": scripts,
        "selection_mode": selection_mode,
        "judger_file": judger_file if isinstance(judger_file, str) else None,
        "judger_dict": judger_file if isinstance(judger_file, dict) else None,
        "judger_score_threshold": judger_score_threshold,
        "max_judger_iterations": max_judger_iterations,
        "judger_retry_candidates": judger_retry_candidates,
        "adaptive_duration": adaptive_duration,
        "duration_aware_storyboard": duration_aware_storyboard,
        "force_ff2v_only": force_ff2v_only,
        "composite_grid": composite_grid_cfg if isinstance(composite_grid_cfg, dict) else None,
        "multiref": multiref_cfg if isinstance(multiref_cfg, dict) else None,
        "smartref": smartref_cfg if isinstance(smartref_cfg, dict) else None,
        "ff_lf_mode": ff_lf_mode_cfg if isinstance(ff_lf_mode_cfg, dict) else None,
        "candidate_overrides": cand_overrides,
        "max_portrait_iterations": max_portrait_iterations,
        "max_frame_iterations": max_frame_iterations,
        "max_video_iterations": max_video_iterations,
        "max_shot_duration_override": max_shot_duration_override,
        "max_reference_images_override": max_reference_images_override,
        # 续跑 / 清空重跑时靠它重新触发复用拷贝（见 restore_reuse_source）
        "reuse_source_dir": reuse_source_dir,
        "reuse_stage": reuse_stage,
    }
    _atomic_write_json(os.path.join(batch_dir, "_batch_meta.json"), batch_meta)

    for (llm_f, img_f, vid_f), (script_id, script_text, ref_images) in tasks:
        llm_stem = stem(llm_f)
        img_stem = stem(img_f)
        vid_stem = stem(vid_f)
        config_label = f"{llm_stem} × {img_stem} × {vid_stem}"
        task_label = f"{config_label} × {script_id}"

        config = assemble_config(llm_f, img_f, vid_f)
        apply_candidate_overrides(config, cand_overrides)

        if selection_mode != "manual":
            config["selection_mode"] = selection_mode
        if selection_mode in ("auto_fixed", "auto_adaptive"):
            config["judger_score_threshold"] = judger_score_threshold
            config["max_judger_iterations"] = max_judger_iterations
            config["judger_retry_candidates"] = judger_retry_candidates
            for _sf, _sv in (("max_portrait_iterations", max_portrait_iterations),
                             ("max_frame_iterations", max_frame_iterations),
                             ("max_video_iterations", max_video_iterations)):
                if _sv is not None:
                    config[_sf] = _sv
            if isinstance(judger_file, dict):
                config["judger"] = judger_file
            elif isinstance(judger_file, str):
                j_path = judger_file if os.path.isfile(judger_file) else os.path.join(COMP_DIR, "judger", judger_file)
                if os.path.isfile(j_path):
                    with open(j_path, "r") as jf:
                        config["judger"] = yaml.safe_load(jf)

        if adaptive_duration:
            config["adaptive_duration"] = True
        if duration_aware_storyboard:
            config["duration_aware_storyboard"] = True
        if force_ff2v_only:
            config["force_ff2v_only"] = True
        if max_shot_duration_override:
            config["max_shot_duration_override"] = int(max_shot_duration_override)
        if max_reference_images_override:
            config["max_reference_images_override"] = int(max_reference_images_override)
        # 把高级视频模式块原样传递（互斥校验在 init_from_config 内做，这里不重复）。
        if isinstance(composite_grid_cfg, dict):
            config["composite_grid"] = dict(composite_grid_cfg)
        if isinstance(multiref_cfg, dict):
            config["multiref"] = dict(multiref_cfg)
        if isinstance(smartref_cfg, dict):
            config["smartref"] = dict(smartref_cfg)
        if isinstance(ff_lf_mode_cfg, dict):
            config["ff_lf_mode"] = dict(ff_lf_mode_cfg)
        # 每个组合独立从复用源拷贝产物（run_single_task 在建流水线前拷贝，等同 shared 的 split="none"）
        if reuse_source_dir:
            config["reuse_source_dir"] = reuse_source_dir
            config["reuse_stage"] = reuse_stage

        task_dir = os.path.join(batch_dir, f"{llm_stem}-{img_stem}-{vid_stem}__{script_id}")

        coros.append(
            run_single_task(
                config=config,
                config_label=config_label,
                script=script_text,
                style=effective_style,
                requirement=effective_requirement,
                language=effective_language,
                working_dir=task_dir,
                semaphore=semaphore,
                task_label=task_label,
                export=do_export,
                generate_report=do_report,
                stop_after_stage=stop_after_stage,
                reference_images=ref_images,
            )
        )

    t_start = time.time()
    results = await asyncio.gather(*coros)
    t_total = time.time() - t_start

    _print_summary(results, batch_dir, t_total)


def _print_summary(results: list[dict], batch_dir: str, t_total: float):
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
        print(f"    dramachain-agent batch --resume {batch_dir}")


if __name__ == "__main__":
    asyncio.run(main())
