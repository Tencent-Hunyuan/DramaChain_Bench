"""Shared utility functions for the DramaChain Agent web backend."""

import filecmp
import json
import os
import re
from datetime import datetime

import yaml
from fastapi import HTTPException

from .config import (
    COMP_DIR,
    CUSTOM_SCRIPTS_PATH,
    WEB_TASKS_DIR,
    WORK_DIR,
    check_task_id,
    child_path,
)
from dramachain_agent.paths import AGENT_HOME, BUILTIN_SCRIPT_DATASET
from dramachain_agent.utils.exceptions import is_moderation_message


# ── 运行日志：滤除 moviepy/tqdm 进度条噪声 ────────────────────────────────
# moviepy 写最终视频时 proglog/tqdm 会刷出大量进度条行（如
#   ``frame_index:  50%|███…| 829/1653 [00:11<00:12, 68.25it/s, now=None]``）。
# 这些行不仅无信息量，还会在"运行日志"只取末尾 N 行时把真正的报错挤出视窗。
# 服务端返回日志前先滤掉它们（兼顾历史已污染的日志；新任务已在源头 logger=None 抑制）。
_PROGRESS_BAR_RE = re.compile(r"\d{1,3}%\|.*\|\s*\d+/\d+\s*\[\d+:\d+")


def strip_progress_bars(lines):
    """剔除 moviepy/tqdm/proglog 进度条行，返回 ``(filtered_lines, dropped_count)``。

    仅丢弃明确匹配进度条特征（``\\d%|…| a/b [mm:ss``）的行，不影响普通日志/报错。
    """
    out = []
    dropped = 0
    for ln in lines:
        if _PROGRESS_BAR_RE.search(ln):
            dropped += 1
            continue
        out.append(ln)
    return out, dropped


# ── Hidden batch entries (should be excluded from subtask enumeration) ────

_HIDDEN_BATCH_ENTRIES = frozenset({"__pycache__", "_human_evaluations", "script_reference_images"})


def is_hidden_batch_entry(entry_name: str) -> bool:
    """Return True if the entry should be excluded when enumerating subtask
    directories inside a batch_dir (e.g. internal metadata dirs)."""
    return entry_name in _HIDDEN_BATCH_ENTRIES


# ── JSON I/O ──────────────────────────────────────────────────

def read_json(path: str):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def write_json(path: str, data):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp_path = f"{path}.{os.getpid()}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)


# ── Task meta paths ──────────────────────────────────────────

def meta_path(tid: str) -> str:
    return os.path.join(WEB_TASKS_DIR, f"{tid}.json")


def log_path(tid: str) -> str:
    return os.path.join(WEB_TASKS_DIR, f"{tid}.log")


def append_task_log(tid: str, message: str):
    """Append a timestamped message to the task log file."""
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    try:
        with open(log_path(tid), "a", encoding="utf-8") as f:
            f.write(f"[{ts}] {message}\n")
    except Exception:
        pass


def load_meta(tid: str) -> dict:
    data = read_json(meta_path(check_task_id(tid)))
    if not data:
        raise HTTPException(404, f"任务不存在: {tid}")
    return data


def iter_task_metas(include_deleted: bool = False):
    """Yield (tid, meta) for every task meta file in WEB_TASKS_DIR.

    Used by group routes and anywhere that needs to scan all tasks. Silently
    skips unreadable/malformed files. By default excludes soft-deleted tasks
    (status == "deleted"); pass include_deleted=True to include them.
    Also skips files whose basename starts with "_" (underscore-prefixed files
    are reserved for internal storage like _groups.json, not real task metas).
    """
    if not os.path.isdir(WEB_TASKS_DIR):
        return
    for fname in os.listdir(WEB_TASKS_DIR):
        if not fname.endswith(".json") or fname.startswith("_"):
            continue
        tid = fname[:-5]
        meta = read_json(os.path.join(WEB_TASKS_DIR, fname))
        if not isinstance(meta, dict):
            continue
        if not include_deleted and meta.get("status") == "deleted":
            continue
        yield tid, meta


# ── 任务分组元信息存储（_groups.json）────────────────────────
#
# 组本身是"派生概念"（扫所有 task meta 的 group_name 汇总得到），但有些附加
# 信息没有自然归属：描述、颜色、emoji。这些存在 WEB_TASKS_DIR/_groups.json
# 里（单文件 flat dict，key 是组名）。rename/dissolve 时同步维护；
# 孤儿 entry（没有任何任务属于它）定期由 GET /api/groups 暴露但不会自动清理。

_GROUPS_META_PATH = os.path.join(WEB_TASKS_DIR, "_groups.json")


def load_groups_meta() -> dict:
    data = read_json(_GROUPS_META_PATH)
    return data if isinstance(data, dict) else {}


def _save_groups_meta(data: dict) -> None:
    write_json(_GROUPS_META_PATH, data)


def get_group_meta(name: str) -> dict:
    all_meta = load_groups_meta()
    entry = all_meta.get(name)
    return entry if isinstance(entry, dict) else {}


def upsert_group_meta(name: str, patch: dict) -> dict:
    """合并 patch 到 name 组的 meta entry；None 值表示清空某字段。返回最终 entry。"""
    all_meta = load_groups_meta()
    cur = all_meta.get(name)
    if not isinstance(cur, dict):
        cur = {}
    for k, v in patch.items():
        if v is None:
            cur.pop(k, None)
        else:
            cur[k] = v
    cur["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    if cur:
        all_meta[name] = cur
    else:
        all_meta.pop(name, None)
    _save_groups_meta(all_meta)
    return cur


def delete_group_meta(name: str) -> None:
    all_meta = load_groups_meta()
    if name in all_meta:
        all_meta.pop(name, None)
        _save_groups_meta(all_meta)


def rename_group_meta(old_name: str, new_name: str) -> None:
    """重命名组时同步移动 meta entry；若新名已存在则保留新的（用户意图覆盖）。"""
    if old_name == new_name:
        return
    all_meta = load_groups_meta()
    entry = all_meta.pop(old_name, None)
    if entry is not None and new_name not in all_meta:
        entry["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        all_meta[new_name] = entry
    _save_groups_meta(all_meta)


# ── Process helpers ───────────────────────────────────────────

def is_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, PermissionError, OSError):
        return False
    try:
        with open(f"/proc/{pid}/status", "r") as f:
            for line in f:
                if line.startswith("State:"):
                    return "Z" not in line
    except (FileNotFoundError, PermissionError):
        pass
    return True


# ── Batch dir discovery ───────────────────────────────────────

def effective_keep_shared(batch_dir: str, cfg: dict | None) -> bool:
    """Whether this shared batch was run with keep_shared (任务快照或 _batch_meta 为准)。"""
    if cfg and cfg.get("keep_shared"):
        return True
    if not batch_dir or not os.path.isdir(batch_dir):
        return False
    bm_path = os.path.join(batch_dir, "_batch_meta.json")
    if not os.path.isfile(bm_path):
        return False
    bm = read_json(bm_path) or {}
    return bool(bm.get("keep_shared"))


def merge_keep_shared_from_batch_meta(meta: dict) -> bool:
    """若磁盘上 _batch_meta.json 标记 keep_shared=true，则写回 meta.config（修复旧快照缺字段或与磁盘不一致）。"""
    pt = meta.get("pipeline_type") or (meta.get("config") or {}).get("pipeline_type")
    if pt != "shared":
        return False
    batch_dir = meta.get("batch_dir")
    if not batch_dir or not os.path.isdir(batch_dir):
        return False
    bm_path = os.path.join(batch_dir, "_batch_meta.json")
    if not os.path.isfile(bm_path):
        return False
    bm = read_json(bm_path) or {}
    if not bm.get("keep_shared"):
        return False
    cfg = meta.setdefault("config", {})
    if cfg.get("keep_shared"):
        return False
    cfg["keep_shared"] = True
    return True


def find_batch_dir(tid: str, meta: dict) -> str | None:
    cached = meta.get("batch_dir")
    if cached and os.path.isdir(cached):
        return cached

    log_file = log_path(tid)
    if os.path.exists(log_file):
        try:
            with open(log_file, "r", encoding="utf-8") as f:
                for line in f:
                    m = re.search(r"输出目录:\s*(.+)", line)
                    if m:
                        p = m.group(1).strip()
                        full = p if os.path.isabs(p) else os.path.join(AGENT_HOME, p)
                        if os.path.isdir(full):
                            return full
        except Exception:
            pass
    return None


# ── Subtask state helpers ─────────────────────────────────────

def subtask_effective_state(sd: str) -> str:
    """Return the effective state for a subtask directory, accounting for HITL
    subtasks that finished a stage and are waiting for human intervention."""
    st = read_json(os.path.join(sd, ".pipeline_run_state.json")) or {}
    state = st.get("state", "unknown")
    if state == "success" and st.get("stopped_early"):
        sub_cfg = read_json(os.path.join(sd, "_subtask_config.json")) or {}
        if sub_cfg.get("selection_mode") == "hitl":
            return "waiting_human"
    return state


def infer_status_from_subtasks(batch_dir: str) -> str:
    """Infer overall task status by scanning all subtask .pipeline_run_state.json files.
    Used when a subtask-level run finishes (no batch_summary.json produced)."""
    if not batch_dir or not os.path.isdir(batch_dir):
        return "error"
    has_error = False
    has_partial = False
    has_running = False
    has_pending = False
    has_waiting_human = False
    has_cancelled = False
    has_any = False
    for entry in os.listdir(batch_dir):
        sd = os.path.join(batch_dir, entry)
        if not os.path.isdir(sd) or is_hidden_batch_entry(entry):
            continue
        state = subtask_effective_state(sd)
        has_any = True
        if state == "error":
            has_error = True
        elif state == "partial_success":
            has_partial = True
        elif state == "running":
            has_running = True
        elif state == "pending":
            has_pending = True
        elif state == "waiting_human":
            has_waiting_human = True
        elif state in ("cancelled", "canceled", "interrupted"):
            # 手动取消 / 中断的子任务是"未完成、可续跑"的终态。早期未单独处理时
            # 会 fall through 到末尾的 `return "completed"`，把被取消的任务误判为
            # 已完成（续跑也因此被跳过）。显式标记，避免显示成完成。
            has_cancelled = True
    if not has_any:
        return "error"
    if has_running:
        return "running"
    if has_waiting_human:
        return "waiting_human"
    if has_pending and not has_error and not has_partial and not has_cancelled:
        return "idle"
    if has_error or has_partial:
        return "partial_error"
    if has_cancelled:
        # 仅有"已取消/中断"而无 success 之外终态：归为可续跑的 idle，而非 completed。
        return "idle"
    return "completed"


def _refresh_custom_active_pids(meta: dict) -> bool:
    """Clean up dead pids from active_pids for custom tasks. Returns True if any still alive."""
    active_pids: dict = meta.get("active_pids", {})
    if not active_pids:
        return False
    alive_pids = {}
    for sname, pid in active_pids.items():
        if is_alive(pid):
            alive_pids[sname] = pid
    if alive_pids != active_pids:
        meta["active_pids"] = alive_pids
    return len(alive_pids) > 0


# ── 失败归因：全部失败是否均为内容审核（prompt 过审）────────────────────
# 供任务列表给「部分失败且所有失败都源于内容审核/风控拦截」的任务打标签。判定保守：
# 只要发现任一**非**审核类失败即返回 False（避免把普通失败误标为过审）。
#
# 判定逻辑版本：升级判定口径（如新增 multiref 候选级失败识别、阶段包装错误下沉判定、
# run.log 兜底模拟推断、空生成归入审核、输出图内容安全拒绝归入审核）时 +1，
# 触发历史任务的 moderation_only 缓存重算一次。
_MODERATION_TAG_VER = 6

def _marker_is_moderation(path: str) -> bool:
    """读取一个 *_FAILED.txt 标记，判断是否属于内容审核失败。

    命中条件：文本含 ``ContentModerationError``，或命中审核/风控关键词
    （``is_moderation_message``）。读取失败/无匹配 → False（保守，按非审核处理）。
    """
    try:
        with open(path, encoding="utf-8") as f:
            txt = f.read()
    except Exception:
        return False
    if "ContentModerationError" in txt or "SuspectedModerationError" in txt:
        return True
    return is_moderation_message(txt)


def _video_shot_failure_is_moderation(shot_dir: str) -> bool:
    """某 shot 的 ``video_FAILED.txt`` 是否纯审核失败。

    兼容 multiref「所有候选失败」写法（顶层 video_FAILED.txt 不含异常类型）：回退查
    ``video_candidates/index.json`` 的 ``moderation_rewrite.passed`` 与候选级 FAILED 标记。
    任一候选为**非**审核失败即返回 False。
    """
    if _marker_is_moderation(os.path.join(shot_dir, "video_FAILED.txt")):
        return True
    vcd = os.path.join(shot_dir, "video_candidates")
    idx = read_json(os.path.join(vcd, "index.json")) or {}
    mr = idx.get("moderation_rewrite")
    evidence = isinstance(mr, dict) and mr.get("passed") is False
    if os.path.isdir(vcd):
        for fn in os.listdir(vcd):
            if not fn.endswith("_FAILED.txt"):
                continue
            if _marker_is_moderation(os.path.join(vcd, fn)):
                evidence = True
            else:
                return False
    return evidence


def _is_stage_wrapper_error(msg) -> bool:
    """子任务级 error 文案是否为「阶段聚合包装错误」（真因在 shot 级标记里）。

    如帧阶段 ``Frame stage incomplete: shot 0 missing first_frame`` / 视频阶段
    ``Video stage incomplete: ...``：这类错误本身不含真因（模型是限流 / 500 / 审核拦截
    都会汇成同一句「stage incomplete / frames missing」），不能据其文案一票否决，应下沉到
    对应 shot 的 ``frame_FAILED.txt`` / ``video_FAILED.txt`` 标记判定。
    """
    s = str(msg or "").lower()
    return ("stage incomplete" in s) or ("frames missing" in s) or ("frame stage" in s)


# 标记/日志里「非审核真因」的关键词（限流、基础设施 500、超时等）。
_NONMOD_MARKER_HINTS = (
    "resourceexhausted", "rate limited", "请求频繁",
    "response choices is empty", "timeouterror", "connectionerror",
)


def _marker_cause(path: str) -> str:
    """单个 ``*_FAILED.txt`` 标记的失败归因：``'moderation'`` / ``'nonmod'`` / ``'unknown'``。

    ``'unknown'`` = 只有「产物缺失」通用壳（如 ``FileNotFoundError: Required frames
    missing``），真因未落到标记里——留给 run.log 兜底推断。
    """
    try:
        with open(path, encoding="utf-8") as f:
            txt = f.read()
    except Exception:
        return "unknown"
    if "ContentModerationError" in txt or "SuspectedModerationError" in txt or is_moderation_message(txt):
        return "moderation"
    low = txt.lower()
    if "required frames missing" in low:
        return "unknown"
    if any(h in low for h in _NONMOD_MARKER_HINTS):
        return "nonmod"
    return "unknown"


def _video_shot_failure_cause(shot_dir: str) -> str:
    """某 shot 视频失败归因：``'moderation'`` / ``'nonmod'`` / ``'unknown'``。

    先看 ``video_candidates/index.json`` 的 ``moderation_rewrite.passed==False``（多轮改写
    仍未过审）；再综合顶层 / 候选级 ``*_FAILED.txt`` 标记。任一 nonmod 即 nonmod。
    """
    vcd = os.path.join(shot_dir, "video_candidates")
    idx = read_json(os.path.join(vcd, "index.json")) or {}
    mr = idx.get("moderation_rewrite")
    if isinstance(mr, dict) and mr.get("passed") is False:
        return "moderation"
    causes = set()
    top = os.path.join(shot_dir, "video_FAILED.txt")
    if os.path.exists(top):
        causes.add(_marker_cause(top))
    if os.path.isdir(vcd):
        for fn in os.listdir(vcd):
            if fn.endswith("_FAILED.txt"):
                causes.add(_marker_cause(os.path.join(vcd, fn)))
    if "nonmod" in causes:
        return "nonmod"
    if "moderation" in causes:
        return "moderation"
    return "unknown"


# run.log 里的「审核 / 内容静默拒绝」与「非审核基础设施失败」签名（供老任务兜底推断：
# 修复前失败标记只有通用壳，真因只落在 run.log）。
_MOD_LOG_SIGNS = (
    "'code': 1001", '"code": 1001', "code:1001",   # 部分图像模型内容静默拒绝
    "prompt_text_translate_audit_fail",             # 提示词翻译审核未过
    "unclassified fallback",                        # 部分方舟错误码兜底
    "datainspectionfailed",                         # 阿里内容安全
    "image not security",                           # 输出图内容安全拒绝
    "content filter", "blocked by safety",
    "内容审核", "命中敏感", "敏感词", "风控",
)
# 注：``response choices is empty``（空生成）已按内容审核口径处理，
# 故不再计为"非审核"——由 run.log 里的正向审核签名主导判定。
_NONMOD_LOG_SIGNS: tuple = ()


def _log_moderation_kind(sd: str, max_bytes: int = 8 << 20) -> str:
    """扫子任务 ``run.log`` 兜底推断失败真因（供老任务：落盘标记只有通用壳时）。

    返回 ``'moderation'`` / ``'nonmod'`` / ``'unknown'``。审核签名（如 code:1001 /
    提示词审核 / unclassified fallback）出现且无明确非审核基础设施失败签名
    （如 response choices is empty）→ ``'moderation'``；两者都有或只有非审核 → ``'nonmod'``；
    都没有 → ``'unknown'``（保守）。为**模拟推断**，仅在落盘标记无真因时启用。
    """
    p = os.path.join(sd, "run.log")
    if not os.path.exists(p):
        return "unknown"
    mod = non = 0
    try:
        read = 0
        with open(p, encoding="utf-8", errors="replace") as f:
            for line in f:
                read += len(line)
                if read > max_bytes:
                    break
                low = line.lower()
                if any(s in low for s in _MOD_LOG_SIGNS):
                    mod += 1
                if any(s in low for s in _NONMOD_LOG_SIGNS):
                    non += 1
    except Exception:
        return "unknown"
    if mod > 0 and non == 0:
        return "moderation"
    if mod > 0 and non > 0:
        return "nonmod"   # 混合 → 保守判非审核
    if non > 0:
        return "nonmod"
    return "unknown"


def _subtask_failure_kind(sd: str) -> str:
    """判定单个子任务的失败归因：``'none'`` 无失败 / ``'moderation'`` 全部审核 /
    ``'other'`` 含非审核失败或无法确认。

    综合信号（优先级：明确非审核 > 明确审核 > 仅通用壳时扫 run.log 兜底推断）：
    子任务级致命错误（区分「阶段聚合包装错误」与真实错误）、shot 级 ``frame_FAILED.txt``、
    shot 级视频失败（顶层或 multiref 候选级标记）。落盘标记只有「产物缺失」通用壳（老任务）
    时，回退扫 ``run.log`` 里的审核/静默拒绝签名做**模拟推断**。
    """
    st = read_json(os.path.join(sd, ".pipeline_run_state.json")) or {}
    state = st.get("state")
    err = st.get("error") or ""
    failed = False
    saw_mod = saw_non = saw_unknown = False

    if state == "error":
        failed = True
        if _is_stage_wrapper_error(err):
            saw_unknown = True  # 包装错误无真因：下沉到 shot 标记 / run.log
        elif is_moderation_message(err):
            saw_mod = True
        else:
            saw_non = True

    shots_dir = os.path.join(sd, "shots")
    if os.path.isdir(shots_dir):
        for shot_name in os.listdir(shots_dir):
            shot_dir = os.path.join(shots_dir, shot_name)
            if not os.path.isdir(shot_dir):
                continue
            fmark = os.path.join(shot_dir, "frame_FAILED.txt")
            if os.path.exists(fmark):
                failed = True
                c = _marker_cause(fmark)
                saw_mod |= c == "moderation"
                saw_non |= c == "nonmod"
                saw_unknown |= c == "unknown"
            # 视频失败判定：顶层 video_FAILED.txt，或 multiref「候选全失败」只写的
            # 候选级 video_candidates/*_FAILED.txt（此时无顶层标记）。若该 shot 已有可用
            # 视频（video.mp4 或候选 .mp4）则视为成功，忽略遗留失败标记。
            vcd = os.path.join(shot_dir, "video_candidates")
            has_top_fail = os.path.exists(os.path.join(shot_dir, "video_FAILED.txt"))
            has_cand_fail = os.path.isdir(vcd) and any(
                fn.endswith("_FAILED.txt") for fn in os.listdir(vcd)
            )
            if has_top_fail or has_cand_fail:
                has_video = os.path.exists(os.path.join(shot_dir, "video.mp4")) or (
                    os.path.isdir(vcd) and any(fn.endswith(".mp4") for fn in os.listdir(vcd))
                )
                if not has_video:
                    failed = True
                    c = _video_shot_failure_cause(shot_dir)
                    saw_mod |= c == "moderation"
                    saw_non |= c == "nonmod"
                    saw_unknown |= c == "unknown"

    if not failed:
        return "none"
    if saw_non:
        return "other"          # 有明确非审核证据 → 非审核
    if saw_mod:
        return "moderation"     # 有明确审核证据、无非审核 → 审核
    if saw_unknown:
        # 仅通用壳/包装错误无真因 → 扫 run.log 模拟推断
        return "moderation" if _log_moderation_kind(sd) == "moderation" else "other"
    return "other"


def failures_all_moderation(batch_dir: str) -> bool:
    """任务的**全部**失败是否都源于内容审核（prompt 过审 / 风控拦截）。

    逐子任务用 ``_subtask_failure_kind`` 归因：仅当「存在失败且所有失败子任务均为审核类」
    时返回 True；无任何失败、或含任一非审核 / 无法确认的失败，均返回 False。

    注：子任务级错误常是「Frame/Video stage incomplete」这类**不含真因**的阶段包装错误
    （模型限流 / 500 / 审核拦截都汇成同一句），故不据其文案一票否决，而是下沉到 shot 级
    ``*_FAILED.txt`` 标记判定——这些标记在审核识别修复后才会带 ContentModerationError；
    因此历史（修复前）的「无法生成」任务需重跑才能被识别。
    """
    if not batch_dir or not os.path.isdir(batch_dir):
        return False
    any_failure = False
    for entry in os.listdir(batch_dir):
        sd = os.path.join(batch_dir, entry)
        if not os.path.isdir(sd) or is_hidden_batch_entry(entry):
            continue
        kind = _subtask_failure_kind(sd)
        if kind == "none":
            continue
        any_failure = True
        if kind == "other":
            return False
    return any_failure


def apply_moderation_failure_tag(meta: dict) -> bool:
    """为「部分失败」任务打标签 ``moderation_only``（全部失败均为内容审核 → True）。

    仅对 ``partial_error`` 计算并缓存到 meta（一次算好，避免每次刷新重复扫盘）；任务重跑
    离开 partial_error 时清除缓存，下次进入 partial_error 会重新计算。返回 meta 是否变更。

    缓存带版本号 ``moderation_only_ver``：判定逻辑升级（如新增候选级 multiref 失败识别）后
    版本号提升，旧缓存会被重新计算一次，避免历史任务停留在过时的判定结果。
    """
    if meta.get("status") == "partial_error":
        if meta.get("moderation_only_ver") != _MODERATION_TAG_VER:
            bd = meta.get("batch_dir")
            meta["moderation_only"] = failures_all_moderation(bd) if bd else False
            meta["moderation_only_ver"] = _MODERATION_TAG_VER
            return True
        return False
    if "moderation_only" in meta or "moderation_only_ver" in meta:
        meta.pop("moderation_only", None)
        meta.pop("moderation_only_ver", None)
        return True
    return False


def refresh_status(meta: dict) -> dict:
    tid = meta["task_id"]

    # ── Custom task: track via active_pids ──
    if meta.get("pipeline_type") == "custom":
        bd = meta.get("batch_dir")
        old_pids = dict(meta.get("active_pids", {}))
        any_alive = _refresh_custom_active_pids(meta)
        pids_changed = meta.get("active_pids", {}) != old_pids
        if meta.get("status") == "running" and not any_alive:
            inferred = infer_status_from_subtasks(bd) if bd else "idle"
            has_any_subtask = bd and os.path.isdir(bd) and any(
                os.path.isdir(os.path.join(bd, e)) and not is_hidden_batch_entry(e)
                for e in os.listdir(bd)
            ) if bd and os.path.isdir(bd) else False
            if not has_any_subtask:
                meta["status"] = "idle"
            elif inferred == "running":
                meta["status"] = "idle"
            else:
                meta["status"] = inferred
            if meta["status"] not in ("idle", "running", "waiting_human"):
                meta["finished_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            write_json(meta_path(tid), meta)
        elif not any_alive:
            if bd and os.path.isdir(bd):
                inferred = infer_status_from_subtasks(bd)
                if inferred != meta["status"]:
                    meta["status"] = inferred
                    if inferred not in ("idle", "running", "waiting_human"):
                        meta["finished_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    write_json(meta_path(tid), meta)
                elif pids_changed:
                    write_json(meta_path(tid), meta)
            elif pids_changed:
                write_json(meta_path(tid), meta)
        elif pids_changed:
            write_json(meta_path(tid), meta)
        if apply_moderation_failure_tag(meta):
            write_json(meta_path(tid), meta)
        return meta

    batch_dir = find_batch_dir(tid, meta)
    if batch_dir and batch_dir != meta.get("batch_dir"):
        meta["batch_dir"] = batch_dir
        write_json(meta_path(tid), meta)

    if merge_keep_shared_from_batch_meta(meta):
        write_json(meta_path(tid), meta)

    # Clean up stale subtask pids for shared/batch mode
    active_pids: dict = meta.get("active_pids", {})
    if active_pids:
        alive_pids = {sn: p for sn, p in active_pids.items() if is_alive(p)}
        if alive_pids != active_pids:
            meta["active_pids"] = alive_pids
            write_json(meta_path(tid), meta)

    if meta.get("status") == "running" and meta.get("pid"):
        alive = is_alive(meta["pid"])
        bd = meta.get("batch_dir")
        summary = read_json(os.path.join(bd, "batch_summary.json")) if bd else None
        done_by_summary = isinstance(summary, list) and len(summary) > 0

        if not alive or done_by_summary:
            cfg_data = meta.get("config", {})
            is_hitl = cfg_data.get("human_in_loop", False)
            hitl_has_next = is_hitl and cfg_data.get("stop_after_stage") is not None

            if done_by_summary:
                errs = sum(1 for r in summary if r.get("status") == "error")
                if hitl_has_next and errs == 0:
                    meta["status"] = "waiting_human"
                else:
                    meta["status"] = "completed" if errs == 0 else "partial_error"
                if meta["status"] == "completed" and bd and os.path.isdir(bd):
                    inferred = infer_status_from_subtasks(bd)
                    if inferred in ("partial_error", "error"):
                        meta["status"] = "partial_error"
            elif str(meta.get("run_mode", "")).startswith("subtask-"):
                meta["status"] = infer_status_from_subtasks(bd) if bd else "error"
            else:
                meta["status"] = "error"
            if meta["status"] == "running":
                # subtask(s) still running — keep run_mode and don't set finished_at
                write_json(meta_path(tid), meta)
            else:
                if meta["status"] != "waiting_human":
                    meta["finished_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                meta.pop("run_mode", None)
                write_json(meta_path(tid), meta)

    if meta.get("status") in ("error", "partial_error"):
        pid = meta.get("pid")
        if not pid or not is_alive(pid):
            bd = meta.get("batch_dir")
            if bd and os.path.isdir(bd):
                inferred = infer_status_from_subtasks(bd)
                if inferred != meta["status"]:
                    meta["status"] = inferred
                    if inferred not in ("running", "waiting_human"):
                        meta["finished_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    write_json(meta_path(tid), meta)

    if apply_moderation_failure_tag(meta):
        write_json(meta_path(tid), meta)

    return meta


# ── Path helpers ──────────────────────────────────────────────

def rel(abs_path: str) -> str:
    return os.path.relpath(abs_path, WORK_DIR)


_WORKING_DIR_MARKER = "/.working_dir/"

_BATCH_RUNS_CATEGORIES = ("当前任务", "收藏任务", "归档任务", "delete任务")


def resolve_ref_image_path(img_path: str) -> str:
    """Convert an absolute reference-image path to a WORK_DIR-relative path.

    Handles two common relocation scenarios:
    1. Project deployed to a different directory (WORK_DIR prefix changed)
    2. Task moved between batch_runs categories (当前任务 → 收藏任务 etc.)

    The returned path always stays within WORK_DIR so /media/ can serve it.
    """
    if not img_path or img_path.startswith(("http://", "https://")):
        return img_path

    norm_work = os.path.normpath(WORK_DIR)

    if os.path.isabs(img_path):
        norm_img = os.path.normpath(img_path)
        # Fast path: absolute path is already inside current WORK_DIR
        if norm_img.startswith(norm_work + os.sep):
            rel_path = os.path.relpath(norm_img, norm_work)
            if os.path.exists(os.path.join(WORK_DIR, rel_path)):
                return rel_path
            # File missing at expected location — try other batch_runs categories
            found = _try_other_batch_category(rel_path)
            if found:
                return found
            return rel_path

        # Stale absolute path – extract the portion after ".working_dir/"
        idx = img_path.find(_WORKING_DIR_MARKER)
        if idx >= 0:
            relative = img_path[idx + len(_WORKING_DIR_MARKER):]
            if os.path.exists(os.path.join(WORK_DIR, relative)):
                return relative
            found = _try_other_batch_category(relative)
            if found:
                return found

    return img_path


def _try_other_batch_category(rel_path: str) -> str | None:
    """If rel_path is batch_runs/<category>/task/..., try other categories."""
    parts = rel_path.split("/", 3)
    if len(parts) < 4 or parts[0] != "batch_runs":
        return None
    original_cat = parts[1]
    rest = parts[2] + "/" + parts[3]  # task_name/...
    for cat in _BATCH_RUNS_CATEGORIES:
        if cat == original_cat:
            continue
        candidate = f"batch_runs/{cat}/{rest}"
        if os.path.exists(os.path.join(WORK_DIR, candidate)):
            return candidate
    return None


def find_selected_candidate(canonical_path: str, candidate_dir: str, prefix: str = "candidate_") -> int | None:
    """Return the index of the candidate that matches the canonical file, or None."""
    if not os.path.isfile(canonical_path) or not os.path.isdir(candidate_dir):
        return None
    canonical_size = os.path.getsize(canonical_path)
    for fname in sorted(os.listdir(candidate_dir)):
        if not fname.startswith(prefix):
            continue
        cpath = os.path.join(candidate_dir, fname)
        if not os.path.isfile(cpath):
            continue
        if os.path.getsize(cpath) != canonical_size:
            continue
        if filecmp.cmp(canonical_path, cpath, shallow=False):
            m = re.search(r"(\d+)", fname)
            return int(m.group(1)) if m else None
    return None


# ── Path migration on project relocation ──────────────────────

def migrate_paths_if_needed():
    """Detect if the project was relocated and fix all absolute paths in
    .working_dir JSON/YAML/log files.  Runs once at startup; no-op if paths
    are already correct."""
    current_work_dir = WORK_DIR.rstrip("/")
    old_work_dir = _detect_old_work_dir(current_work_dir)
    if not old_work_dir:
        return

    print(f"[路径迁移] 检测到项目搬移: {old_work_dir} → {current_work_dir}")
    count = replace_paths_in_tree(WORK_DIR, old_work_dir, current_work_dir)
    print(f"[路径迁移] 已修复 {count} 个文件中的旧路径")


def _detect_old_work_dir(current_work_dir: str) -> str | None:
    """Scan task meta files to find a stale batch_dir that doesn't match
    current WORK_DIR.  Returns the old .working_dir prefix or None."""
    # Strategy 1: check batch_dir in task meta files
    if os.path.isdir(WEB_TASKS_DIR):
        for fname in os.listdir(WEB_TASKS_DIR):
            if not fname.endswith(".json"):
                continue
            meta = read_json(os.path.join(WEB_TASKS_DIR, fname))
            if not meta or not isinstance(meta, dict):
                continue
            bd = meta.get("batch_dir", "")
            if not bd or not os.path.isabs(bd):
                continue
            if bd.startswith(current_work_dir + "/") or bd.startswith(current_work_dir + os.sep):
                continue
            idx = bd.find(_WORKING_DIR_MARKER)
            if idx >= 0:
                return bd[: idx + len(_WORKING_DIR_MARKER) - 1].rstrip("/")

    # Strategy 2: sample selector/registry JSONs for stale absolute paths
    return _detect_old_work_dir_from_data(current_work_dir)


def _detect_old_work_dir_from_data(current_work_dir: str) -> str | None:
    """Sample a few JSON data files inside .working_dir for stale absolute
    paths that contain /.working_dir/ but point to a different prefix."""
    _stale_re = re.compile(r'(/[^"]+?/.working_dir/)(?=batch_runs/)')
    sample_names = (
        "character_portraits_registry.json",
        "first_frame_selector_output.json",
    )
    sampled = 0
    for dirpath, _dirs, filenames in os.walk(current_work_dir):
        for fname in filenames:
            if fname not in sample_names:
                continue
            fpath = os.path.join(dirpath, fname)
            try:
                with open(fpath, "r", encoding="utf-8") as f:
                    content = f.read(8192)
            except Exception:
                continue
            m = _stale_re.search(content)
            if m:
                candidate = m.group(1).rstrip("/")
                if candidate != current_work_dir:
                    return candidate
            sampled += 1
            if sampled >= 50:
                return None
    return None


def replace_paths_in_tree(root: str, old_prefix: str, new_prefix: str) -> int:
    """Walk *root* and replace old_prefix → new_prefix in .json / .yaml / .log
    files.  Returns count of files modified."""
    count = 0
    for dirpath, _dirs, filenames in os.walk(root):
        for fname in filenames:
            if not fname.endswith((".json", ".yaml", ".yml", ".log")):
                continue
            fpath = os.path.join(dirpath, fname)
            try:
                with open(fpath, "r", encoding="utf-8") as f:
                    content = f.read()
            except Exception:
                continue
            if old_prefix not in content:
                continue
            content = content.replace(old_prefix, new_prefix)
            try:
                with open(fpath, "w", encoding="utf-8") as f:
                    f.write(content)
                count += 1
            except Exception:
                pass
    return count


# ── Task config directory resolution ──────────────────────────

def task_config_dir(tid: str, meta: dict | None = None) -> str:
    """Return the directory that holds config.yaml / script_dataset.json for a task.

    New tasks store these files directly in batch_dir.  Old tasks may still
    have them under WEB_TASKS_DIR/{tid}/.  This helper checks batch_dir first,
    then falls back to the legacy location.
    """
    if meta is None:
        meta = read_json(meta_path(tid)) or {}
    bd = meta.get("batch_dir")
    if bd and os.path.isdir(bd):
        cfg_in_bd = os.path.join(bd, "config.yaml")
        if os.path.isfile(cfg_in_bd):
            return bd
    legacy = os.path.join(WEB_TASKS_DIR, tid)
    if os.path.isdir(legacy):
        return legacy
    if bd and os.path.isdir(bd):
        return bd
    return legacy


# ── Script loading ────────────────────────────────────────────

def load_all_scripts() -> list[dict]:
    """Load built-in scripts from examples/script_dataset.json + user custom scripts, tagged with _source.

    A built-in script that has been edited/archived is copied into the custom store
    (see ``api_update_script`` / 归档 endpoints). To avoid the same ``id`` showing up
    twice (once unedited builtin, once edited custom), the custom entry overrides the
    builtin one in place; remaining custom-only scripts are appended afterwards.
    """
    builtin_path = str(BUILTIN_SCRIPT_DATASET)
    builtin = read_json(builtin_path) or []
    for s in builtin:
        s["_source"] = "builtin"

    custom = read_json(CUSTOM_SCRIPTS_PATH) or []
    for s in custom:
        s["_source"] = "custom"

    custom_by_id = {s["id"]: s for s in custom if "id" in s}
    result: list[dict] = []
    seen: set = set()
    for s in builtin:
        sid = s.get("id")
        if sid in custom_by_id:
            result.append(custom_by_id[sid])  # 用 custom 覆盖（已编辑/归档版本）
        else:
            result.append(s)
        seen.add(sid)
    for s in custom:
        if s.get("id") not in seen:
            result.append(s)
    return result


# ── Subtask working-dir resolution ────────────────────────────

def get_subtask_working_dir(tid: str, sname: str) -> str:
    """Resolve the working directory for a subtask."""
    if not sname or not sname.strip():
        raise HTTPException(400, "子任务名称不能为空")
    meta = load_meta(tid)
    bd = meta.get("batch_dir")
    if not bd:
        raise HTTPException(404, "批量目录未找到")
    sd = child_path(os.path.normpath(bd), sname, "子任务名称")
    if not os.path.isdir(sd):
        raise HTTPException(404, f"子任务不存在: {sname}")
    return sd


def load_subtask_config(sd: str) -> dict:
    """Load the pipeline config for a subtask working directory."""
    cfg_path = os.path.join(sd, ".temp_config.yaml")
    if not os.path.isfile(cfg_path):
        raise HTTPException(404, "子任务配置文件不存在")
    try:
        with open(cfg_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except Exception as e:
        raise HTTPException(500, f"读取配置失败: {e}")


# ── Multiref video prompt builder (mirrors pipeline's _build_multiref_video_prompt) ─

# 实现已下沉到 utils/multiref_video_prompt.py（让 tools/export_report.py 等独立
# CLI 工具能在不引入 FastAPI / web 目录初始化副作用的前提下复用）。此处 re-export
# 保持 `from ..helpers import build_multiref_video_prompt_for_display` 向后兼容。
from dramachain_agent.utils.multiref_video_prompt import build_multiref_video_prompt_for_display  # noqa: E402,F401


def load_visual_refined_motion_descs(shot_dir: str) -> dict | None:
    """读取 ``shots/<idx>/_visual_refined_motion_descs.json``（VLM 视觉精修产物）。

    返回 ``{cut_idx: refined_motion_desc}``（int 键）；文件不存在 / 解析失败时
    返回 ``None`` —— 调用方据此让 helper 走原 motion_desc。

    与 pipeline ``_load_or_build_visual_refined_motion_descs`` 落盘的 schema 对应：
        {
            "fingerprint": {...},
            "refined": {"0": "...", "1": "...", ...},
            "vlm_marker": "...",
            "ts": "..."
        }
    web 三处展示路径（artifacts.py / evaluation.py / edit.py）共用本 helper。
    """
    path = os.path.join(shot_dir, "_visual_refined_motion_descs.json")
    if not os.path.isfile(path):
        return None
    try:
        data = read_json(path) or {}
        refined_raw = data.get("refined") or {}
        refined: dict = {}
        for k, v in refined_raw.items():
            try:
                refined[int(k)] = v
            except (TypeError, ValueError):
                continue
        return refined or None
    except Exception:
        return None

