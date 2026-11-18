"""Pipeline progress scanning — infers stage status from filesystem artifacts."""

import os
import re
from datetime import datetime

import yaml

from .helpers import read_json


def _load_mode_cfg(sd: str) -> dict:
    """读取子任务高级模式配置：优先 ``<sd>/.temp_config.yaml``，缺失时回退批次级
    ``<batch_dir>/config.yaml``。

    背景：共享模式 (split=llm_image) 下，尚未启动的视频分支还没写出自己的
    ``.temp_config.yaml``（只有从共享目录复制来的前置产物）。仅靠子任务文件会把
    这些"排队中"的分支误判为 standard（界面显示"首尾帧"）。批次级 config.yaml 的
    ``multiref / smartref / composite_grid`` 标记对该任务全部分支一致，回退读取后
    待跑分支也能显示正确的目标高级模式。
    """
    cfg_path = os.path.join(sd, ".temp_config.yaml")
    try:
        if os.path.isfile(cfg_path):
            with open(cfg_path, "r", encoding="utf-8") as f:
                return yaml.safe_load(f) or {}
    except Exception:
        pass
    # 回退：批次级 config.yaml（shared_batch / batch 的 batch_dir 顶层；
    # 子任务目录是 batch_dir 的直接子目录）。
    try:
        batch_cfg = os.path.join(os.path.dirname(os.path.normpath(sd)), "config.yaml")
        if os.path.isfile(batch_cfg):
            with open(batch_cfg, "r", encoding="utf-8") as f:
                return yaml.safe_load(f) or {}
    except Exception:
        pass
    return {}


def _is_multiref_mode(sd: str) -> bool:
    """Inspect the subtask's config to determine whether the run uses
    多参考生视频 (multiref2v) mode. In that mode the pipeline skips frame-image
    generation and produces ``key_elements_registry.json`` instead, so the
    progress display should swap the "帧图生成" stage for "关键元素" rather than
    showing a misleading frames stage that will never have artifacts.

    子任务 .temp_config.yaml 缺失时（共享模式下待跑分支）回退批次级 config.yaml，
    避免把排队中的多参考分支误判为 standard。
    """
    try:
        cfg = _load_mode_cfg(sd)
        mr = cfg.get("multiref")
        if isinstance(mr, dict):
            return bool(mr.get("enabled", False))
        return False
    except Exception:
        return False


def _is_smartref_mode(sd: str) -> bool:
    """Inspect config to determine whether the run uses smartref2v
    (multiref2v 的智能继承帧变体). smartref 复用 multiref 的 skip-frames /
    key_elements 阶段布局，仅在视频阶段额外做继承帧选择，故 progress 的阶段列表
    与 multiref 完全一致，只是 advanced_video_mode 标记为 "smartref"。

    子任务 .temp_config.yaml 缺失时（共享模式下待跑分支）回退批次级 config.yaml。
    """
    try:
        cfg = _load_mode_cfg(sd)
        sr = cfg.get("smartref")
        if isinstance(sr, dict):
            return bool(sr.get("enabled", False))
        return False
    except Exception:
        return False


def _is_ff_lf_mode(sd: str) -> bool:
    """Inspect config to determine whether the run uses 首尾帧模式 (ff_lf).

    首尾帧模式属标准家族：保留摄像机树、产 ff/lf 帧（阶段布局与 standard 完全一致），
    仅在帧阶段以父镜帧作图像参考替代视频转场。故 progress 复用 PIPELINE_STAGES（含
    camera_tree chip），只把 advanced_video_mode 标记为 "ff_lf" 供前端区分/标签。

    与高级模式互斥：multiref / smartref / composite_grid 任一启用时返回 False。
    子任务 .temp_config.yaml 缺失时回退批次级 config.yaml。
    """
    try:
        cfg = _load_mode_cfg(sd)
        if isinstance(cfg.get("multiref"), dict) and cfg["multiref"].get("enabled"):
            return False
        if isinstance(cfg.get("smartref"), dict) and cfg["smartref"].get("enabled"):
            return False
        if isinstance(cfg.get("composite_grid"), dict) and cfg["composite_grid"].get("enabled"):
            return False
        fl = cfg.get("ff_lf_mode")
        if isinstance(fl, dict):
            return bool(fl.get("enabled", False))
        return False
    except Exception:
        return False


def _has_grid_artifacts_on_disk(sd: str) -> bool:
    """Disk-fallback: 检查 shots/<idx>/ 下是否真的有 grid 模式产物。

    用途：当 .temp_config.yaml 的 ``composite_grid`` 块完全缺失时（例如早期任务
    或外部 CLI 跑出来的子任务），仅靠 YAML 无法判定 mode。pipeline ``init_from_config``
    把 missing block 当作 ``enabled=True`` 处理（composite_grid 的 ``.get("enabled", True)``），
    所以这种任务实际跑的是 grid 模式 — 此时应该看磁盘上有没有：

        shots/<idx>/composite_grid.png        — 路线 A v1 / v2 都会落盘
        shots/<idx>/grid_panels/panel_*.png   — 路线 A v2 切片 / 路线 B 关键帧

    任一存在即认为该子任务"实际以 grid 模式跑过"，反之回到 standard。
    这样既覆盖了 grid2v-v3 这类 YAML 缺块的旧任务，又不会把"还没跑视频阶段的
    标准任务"误判成 grid。
    """
    shots_dir = os.path.join(sd, "shots")
    if not os.path.isdir(shots_dir):
        return False
    try:
        for sn in os.listdir(shots_dir):
            shot_dir = os.path.join(shots_dir, sn)
            if not os.path.isdir(shot_dir):
                continue
            if os.path.isfile(os.path.join(shot_dir, "composite_grid.png")):
                return True
            gp = os.path.join(shot_dir, "grid_panels")
            if os.path.isdir(gp):
                try:
                    if any(
                        f.startswith("panel_") and f.endswith((".png", ".jpg", ".webp"))
                        for f in os.listdir(gp)
                    ):
                        return True
                except OSError:
                    continue
    except OSError:
        return False
    return False


def _is_composite_grid_mode(sd: str) -> bool:
    """Whether the subtask actually ran in 多宫格生视频 (grid2v / keyframe2v) mode.

    判定优先级（与 pipeline init_from_config 的实际行为对齐）：
      1. multiref 启用 → 强制非 grid（multiref 优先，互斥）。
      2. composite_grid 块存在 → 直接看 ``enabled`` 字段（默认 True）。
      3. composite_grid 块缺失 → pipeline 默认按 enabled=True 跑，但 progress 用途
         是给"复用源选 mode 锁定"服务，对仅完成 LLM/帧图阶段、视频还没跑的标准
         任务直接默认到 grid 会误判 → 回到磁盘产物检测：
            shots/<idx>/composite_grid.png 或 grid_panels/panel_*.png 存在 → grid
            否则 → standard

    grid2v-v3 这类 YAML 没写 composite_grid 块但磁盘有产物的任务靠 step 3 命中。

    子任务 .temp_config.yaml 缺失时（共享模式下待跑分支）回退批次级 config.yaml。
    """
    try:
        cfg = _load_mode_cfg(sd)
        if isinstance(cfg.get("multiref"), dict) and cfg["multiref"].get("enabled"):
            return False
        # smartref（multiref 变体）同样强制非 grid（优先级高于 composite_grid）。
        if isinstance(cfg.get("smartref"), dict) and cfg["smartref"].get("enabled"):
            return False
        cg = cfg.get("composite_grid")
        if isinstance(cg, dict):
            # 显式写了块：以 enabled 字段为准（与 pipeline init_from_config 一致）。
            return bool(cg.get("enabled", True))
        # 块缺失：磁盘 fallback。
        return _has_grid_artifacts_on_disk(sd)
    except Exception:
        return False


def detect_advanced_mode(sd: str) -> str:
    """返回子任务的高级视频模式 canonical 串：smartref / multiref / grid / ff_lf / standard。

    优先级：smartref > multiref > grid > ff_lf > standard（与 pipeline / 配置注入一致）。
    供复用/续集的跨模式兼容性校验使用。
    """
    if _is_smartref_mode(sd):
        return "smartref"
    if _is_multiref_mode(sd):
        return "multiref"
    if _is_composite_grid_mode(sd):
        return "grid"
    if _is_ff_lf_mode(sd):
        return "ff_lf"
    return "standard"


def _get_grid_strategy(sd: str) -> str:
    """Read the subtask's grid sub-strategy: 'grid2v' or 'keyframe2v'.

    grid2v   = 路线 A — 单张大宫格合成图（一次图像生成）
    keyframe2v = 路线 B — N 张独立关键帧（多次图像生成，prompt 注入 Cut N→格子位置）

    判定优先级：
      1. ``.temp_config.yaml`` 里 composite_grid.strategy / multi_panel_strategy
         显式写了 → 以 YAML 为准。
      2. YAML 缺失/未写 strategy → 看磁盘产物（与 ``_has_grid_artifacts_on_disk``
         逻辑配套）：
           shots/<idx>/video_candidates/index.json 的 grid_config._strategy
              是 pipeline 落盘的最权威值（grid2v v2 / keyframe2v 都会写）；
           shots/<idx>/grid_config.json（旧路径）也兼容；
           都没有 → fallback 'grid2v'。

    Caller should only invoke this helper for subtasks already confirmed to be
    composite-grid mode (``_is_composite_grid_mode`` returns True). For non-grid
    subtasks the return value is meaningless and should be ignored.
    """
    try:
        cfg_path = os.path.join(sd, ".temp_config.yaml")
        cfg = {}
        if os.path.isfile(cfg_path):
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
        cg = cfg.get("composite_grid") if isinstance(cfg.get("composite_grid"), dict) else {}
        strat_raw = cg.get("strategy") or cfg.get("multi_panel_strategy")
        if strat_raw:
            strat = str(strat_raw).strip().lower()
            return "keyframe2v" if strat == "keyframe2v" else "grid2v"
        # YAML 没写：从磁盘 video_candidates/index.json 反推。
        shots_dir = os.path.join(sd, "shots")
        if os.path.isdir(shots_dir):
            for sn in os.listdir(shots_dir):
                vci_path = os.path.join(shots_dir, sn, "video_candidates", "index.json")
                if not os.path.isfile(vci_path):
                    continue
                vci = read_json(vci_path) or {}
                gc = vci.get("grid_config")
                if isinstance(gc, dict):
                    s = str(gc.get("_strategy") or "").strip().lower()
                    if s in ("grid2v", "keyframe2v"):
                        return s
        return "grid2v"
    except Exception:
        return "grid2v"

_FAILED_TYPE_LABELS = {"frame": "帧图", "video": "视频"}

_LOG_ERROR_RE = re.compile(
    r"\[\d{4}-\d{2}-\d{2} (\d{2}:\d{2}:\d{2}),\d+\]"
    r"\[\s*ERROR\]"
    r"\[[^\]]*\]\s*(.*)"
)
_LOG_RETRY_RE = re.compile(
    r"\[\d{4}-\d{2}-\d{2} (\d{2}:\d{2}:\d{2}),\d+\]"
    r"\[WARNING\]"
    r"\[[^\]]*\]\s*Retrying\s+(\w+)\s+due to\s+([\w.]+)\(.*?\)\s*\(Attempt\s+(\d+)\)"
)


def _extract_log_errors(log_path: str, tail_lines: int = 120, max_errors: int = 5) -> list[dict]:
    """Parse the tail of a run log for recent ERROR / retry-WARNING lines.

    Returns items compatible with the ``recent_errors`` format so they can
    be merged seamlessly with FAILED-file errors.
    """
    try:
        with open(log_path, "r", encoding="utf-8") as f:
            lines = f.readlines()
    except Exception:
        return []

    tail = lines[-tail_lines:] if len(lines) > tail_lines else lines
    errors: list[dict] = []
    seen: set[str] = set()

    for line in reversed(tail):
        rm = _LOG_RETRY_RE.search(line)
        if rm:
            _time, func, exc_type, attempt = rm.groups()
            exc_label = {
                "ResourceExhaustedError": "资源耗尽/限流",
                "ContentModerationError": "内容审核拦截",
                "NonRetryableRequestError": "请求参数错误",
                "TimeoutError": "⏱️ API超时",
                "asyncio.TimeoutError": "⏱️ API超时",
                "ClientError": "网络连接错误",
                "ConnectionError": "网络连接错误",
            }.get(exc_type, exc_type)
            msg = f"{exc_label} (第{attempt}次重试)"
            key = f"retry:{func}:{exc_type}"
            if key not in seen:
                seen.add(key)
                errors.append({"shot": -1, "type": "重试中", "message": msg})
            continue

        em = _LOG_ERROR_RE.search(line)
        if em:
            _time, raw_msg = em.groups()
            msg = raw_msg.strip()
            brace_idx = msg.find("{")
            if brace_idx > 0:
                msg = msg[:brace_idx].rstrip(": ")
            if len(msg) > 150:
                msg = msg[:150] + "…"
            if msg and msg not in seen:
                seen.add(msg)
                errors.append({"shot": -1, "type": "API错误", "message": msg})

        if len(errors) >= max_errors:
            break

    return errors


def _extract_error_summary(failed_path: str, max_len: int = 200) -> str | None:
    """Read a *_FAILED.txt marker and return a brief, human-readable error line.

    File format produced by ``_write_shot_failed_marker``::

        [timestamp]
        ExceptionType: message …
        <blank>
        traceback …

    We take only the second line (error type + message) and strip any
    embedded JSON blobs to keep the output concise.
    """
    try:
        with open(failed_path, "r", encoding="utf-8") as f:
            lines = f.readlines()
        if len(lines) < 2:
            return None
        error_line = lines[1].strip()
        if not error_line:
            return None
        # Translate well-known exception types to friendly Chinese labels
        _FRIENDLY_LABELS = {
            "TimeoutError": "⏱️ API超时",
            "asyncio.TimeoutError": "⏱️ API超时",
            "ConnectionError": "🔌 网络连接错误",
            "ClientError": "🔌 网络连接错误",
            "RetryError": "🔄 重试耗尽",
        }
        for exc_name, label in _FRIENDLY_LABELS.items():
            if error_line.startswith(f"{exc_name}:"):
                detail = error_line[len(exc_name) + 1:].strip()
                if detail:
                    error_line = f"{label}: {detail}"
                else:
                    error_line = label
                break
        brace_idx = error_line.find("{")
        if brace_idx > 0:
            error_line = error_line[:brace_idx].rstrip(": ")
        if len(error_line) > max_len:
            error_line = error_line[:max_len] + "…"
        return error_line
    except Exception:
        return None

PIPELINE_STAGES = [
    ("characters", "角色提取", "characters.json"),
    ("portraits", "肖像生成", "character_portraits"),
    ("storyboard", "分镜设计", "storyboard.json"),
    ("camera_tree", "摄像机树", "camera_tree.json"),
    ("frames", "帧图生成", "shots"),
    ("videos", "视频生成", "shots"),
    ("final", "视频拼接", "final_video.mp4"),
]

# multiref (多参考生视频) 模式跳过 frames 阶段，改为生成关键元素参考图
# (key_elements_registry.json + key_elements/{scenes,props}/<id>/...)。
# 关键元素生成顺序：肖像之后、分镜设计之前 — 与 grid 路线对齐，让"视觉资产"
# (角色 + 场景/道具) 在同一段连续展示，再进入分镜文本设计阶段。
# multiref2v：不消费摄像机树父子边，pipeline 已跳过该环节（不调 LLM、不标记 stage），
# 故进度列表不含 camera_tree。
# 高级模式：角色提取 + 肖像生成 合并为单一「角色图」chip（keyed portraits，
# 完成态=角色肖像全部生成，隐含角色提取已完成）；关键元素 → 关键元素图。
PIPELINE_STAGES_MULTIREF = [
    ("portraits", "角色图", "character_portraits"),
    ("key_elements", "关键元素图", "key_elements_registry.json"),
    ("storyboard", "分镜设计", "storyboard.json"),
    ("videos", "视频生成", "shots"),
    ("final", "视频拼接", "final_video.mp4"),
]

# smartref2v：摄像机树是镜头继承关系判定的种子（实际运行且有意义），故在进度条
# 作为独立 chip 展示 —— 阶段列表 = multiref + camera_tree。
# （grid2v / keyframe2v / multiref2v 跳过该环节，对应列表不含 camera_tree。）
PIPELINE_STAGES_SMARTREF = [
    ("portraits", "角色图", "character_portraits"),
    ("key_elements", "关键元素图", "key_elements_registry.json"),
    ("storyboard", "分镜设计", "storyboard.json"),
    ("camera_tree", "摄像机树", "camera_tree.json"),
    ("videos", "视频生成", "shots"),
    ("final", "视频拼接", "final_video.mp4"),
]

# 宫格生视频 (composite_grid) 模式：frames 阶段同时产出标准首尾帧 + 宫格合成图
# （或路线 B 的多关键帧）。stage key 仍是 'frames'（pipeline 内部的标记），
# 但 label 改写为「分镜关键帧生成」让用户一眼看出当前模式（grid2v / keyframe2v 共用）。
# grid2v / keyframe2v：不消费摄像机树父子边，pipeline 已跳过该环节，故不含 camera_tree。
PIPELINE_STAGES_GRID = [
    ("portraits", "角色图", "character_portraits"),
    ("key_elements", "场景图", "key_elements_registry.json"),
    ("storyboard", "分镜设计", "storyboard.json"),
    ("frames", "分镜关键帧", "shots"),
    ("videos", "视频生成", "shots"),
    ("final", "视频拼接", "final_video.mp4"),
]


def scan_subtask_progress(sd: str, log_file: str | None = None) -> dict:
    """Scan filesystem artifacts to infer fine-grained pipeline progress."""
    progress: dict = {
        "stages": [],
        "shot_progress": None,
        "portrait_progress": None,
        "elapsed_seconds": None,
    }

    # 高级视频模式：smartref / multiref / grid / standard 四选一，决定使用哪个 stage 列表。
    # smartref 是 multiref 的智能继承帧变体 —— 阶段布局与 multiref 完全一致（跳过
    # frames、产关键元素图），仅在视频阶段额外做继承帧选择，故复用 MULTIREF 阶段列表。
    # 优先级：smartref > multiref > grid > standard。
    smartref_enabled = _is_smartref_mode(sd)
    multiref_enabled = (not smartref_enabled) and _is_multiref_mode(sd)
    grid_enabled = (not smartref_enabled) and (not multiref_enabled) and _is_composite_grid_mode(sd)
    ff_lf_enabled = (
        (not smartref_enabled) and (not multiref_enabled) and (not grid_enabled)
        and _is_ff_lf_mode(sd)
    )
    # multiref 系（multiref / smartref）共用 skip-frames 的阶段语义。
    multiref_family = smartref_enabled or multiref_enabled
    if smartref_enabled:
        # smartref 保留摄像机树（继承种子）→ 专用阶段列表（含 camera_tree）。
        active_stages = PIPELINE_STAGES_SMARTREF
        progress["advanced_video_mode"] = "smartref"
    elif multiref_enabled:
        active_stages = PIPELINE_STAGES_MULTIREF
        progress["advanced_video_mode"] = "multiref"
    elif grid_enabled:
        active_stages = PIPELINE_STAGES_GRID
        progress["advanced_video_mode"] = "grid"
    elif ff_lf_enabled:
        # 首尾帧模式属标准家族：保留摄像机树 + ff/lf 帧，阶段布局与 standard 完全一致，
        # 故复用 PIPELINE_STAGES（含 camera_tree chip），仅标签区分为 "ff_lf"。
        active_stages = PIPELINE_STAGES
        progress["advanced_video_mode"] = "ff_lf"
    else:
        active_stages = PIPELINE_STAGES
        progress["advanced_video_mode"] = "standard"
    progress["multiref"] = multiref_family
    progress["smartref"] = smartref_enabled
    progress["composite_grid"] = grid_enabled
    progress["ff_lf_mode"] = ff_lf_enabled
    # grid 模式下进一步区分 grid2v / keyframe2v 子路线 — 复用时新任务必须沿用同一
    # 路线（产物布局不同：grid2v 落 composite_grid.png 单张，keyframe2v 落
    # grid_panels/panel_<n>.png N 张），前端锁定 advanced-mode + grid-strategy
    # 双 radio 都需要这个值。non-grid 模式下该字段无意义但仍写入便于前端统一访问。
    progress["multi_panel_strategy"] = _get_grid_strategy(sd) if grid_enabled else None

    st = read_json(os.path.join(sd, ".pipeline_run_state.json")) or {}
    started_at = st.get("started_at")
    ended_at = st.get("ended_at")
    state = st.get("state", "unknown")

    if started_at:
        try:
            t0 = datetime.strptime(started_at, "%Y-%m-%d %H:%M:%S")
            if state == "running":
                progress["elapsed_seconds"] = max(0, (datetime.now() - t0).total_seconds())
            elif ended_at:
                t1 = datetime.strptime(ended_at, "%Y-%m-%d %H:%M:%S")
                progress["elapsed_seconds"] = max(0, (t1 - t0).total_seconds())
        except Exception:
            pass

    has_characters = os.path.exists(os.path.join(sd, "characters.json"))
    has_portraits = os.path.isdir(os.path.join(sd, "character_portraits"))
    has_storyboard = os.path.exists(os.path.join(sd, "storyboard.json"))
    has_camera_tree = os.path.exists(os.path.join(sd, "camera_tree.json"))
    has_final = os.path.exists(os.path.join(sd, "final_video.mp4"))
    # multiref / grid 模式专用：key_elements_registry.json 存在 + registry 中
    # 每一条元素的 front 图都已落盘 → 视为关键元素阶段完成。仅 registry 在场不够
    # — 抽取阶段失败时 registry 可能还没写就报错，前端误以为完成会让用户在
    # stage 顺序判断中越过去。
    #
    # 计数包含所有条目，含 _inherited=True（曾从历史 episode 继承 / 通过
    # reuse_stage 整目录拷过来的）：
    #   - reuse_stage 复用整个 registry 后，旧的 _inherited 标记会原样带过来；
    #     用户从 v2 任务的视角看，5 条场景全部应该展示（曾跨集继承的那条不
    #     应该被"隐藏"，否则进度显示 4/5 让用户以为缺一条）。
    #   - inherited 条目其 image_paths 在 materialize 时已 hardlink 到位，
    #     done 计数自然就把它们记为完成态。
    #   - 极端场景下，刚 materialize 完、_extract_key_elements 还没把本集新
    #     抽出的条目 pre-persist 时，会有一个极短的瞬时 N/N → N/(N+M) 窗口；
    #     这种短暂的 "done → 未完成" 跳变属于可接受代价，比"少算一个场景"
    #     更不容易误导用户。
    key_elements_registry_path = os.path.join(sd, "key_elements_registry.json")
    has_key_elements_registry = os.path.exists(key_elements_registry_path)
    key_elements_total = 0
    key_elements_done = 0
    # _ke_all_inherited 用来识别 "registry 当前只装了 inherited 条目" 的状态。
    # 在 state="running" 的瞬时窗口里，这同时可能意味着：
    #   (a) LLM 抽取阶段还没跑（materialize 写完 inherited 就停在那等
    #       _extract_key_elements 开 LLM），此时不能告诉用户"已完成"；
    #   (b) LLM 抽取已结束、本集 0 条新增，结果就这些 inherited 条目，
    #       应该如实显示已完成。
    # 这两种状态用 registry 内容本身分不开（marker 始终保留），靠
    # _metrics.json[stages].key_elements.ended_at 来做权威判定。
    _ke_all_inherited = False
    if has_key_elements_registry:
        try:
            kr = read_json(key_elements_registry_path) or []
            kr_list = kr if isinstance(kr, list) else (kr.get("elements", []) if isinstance(kr, dict) else [])
            for el in kr_list:
                if not isinstance(el, dict):
                    continue
                key_elements_total += 1
                paths_map = el.get("image_paths") or {}
                front_rel = None
                if isinstance(paths_map, dict):
                    front_rel = paths_map.get("front")
                if not front_rel:
                    front_rel = el.get("image_path")  # legacy
                if front_rel and os.path.exists(os.path.join(sd, front_rel)):
                    key_elements_done += 1
            if key_elements_total > 0:
                _ke_all_inherited = all(
                    isinstance(el, dict) and el.get("_inherited")
                    for el in kr_list
                    if isinstance(el, dict)
                )
        except Exception:
            pass

    # 读 _metrics.json 拿到 stage 起止时间（authoritative：pipeline 走到 stage
    # 入口才 mark_stage_start、走出 stage 出口才 record_stage_time，所以
    # ended_at 存在表示该 stage 已经真正落幕）。下面 portraits / key_elements
    # 用来分辨 "inherited 全在盘但 extractor 还没跑" vs "extractor 跑完了恰好
    # 0 新增"。
    _metrics_stages_blob = read_json(os.path.join(sd, "_metrics.json")) or {}
    _metrics_stages = (
        _metrics_stages_blob.get("stages", {})
        if isinstance(_metrics_stages_blob, dict)
        else {}
    )

    def _metrics_stage_finished(stage_key: str) -> bool:
        entry = _metrics_stages.get(stage_key) if isinstance(_metrics_stages, dict) else None
        return bool(isinstance(entry, dict) and entry.get("ended_at"))

    # 阶段完成判定：所有元素的 front 图都已落盘。
    # 额外 gate：state="running" 且 registry 全是 inherited 条目时，要确认
    # key_elements stage 已经在 _metrics.json 里盖戳 ended_at，否则用户看到
    # 的可能只是 materialize 刚把 inherited 拷到位、LLM 抽取阶段还没开跑的
    # 中间状态——这种状态下显示 "✓ 已完成" 会让用户误以为不会再有本集新增的
    # 关键元素。
    has_key_elements = (
        has_key_elements_registry
        and key_elements_total > 0
        and key_elements_done == key_elements_total
    )
    if (
        has_key_elements
        and state == "running"
        and _ke_all_inherited
        and not _metrics_stage_finished("key_elements")
    ):
        has_key_elements = False
    shots_dir = os.path.join(sd, "shots")
    has_shots_dir = os.path.isdir(shots_dir)

    total_shots = 0
    frames_done = 0
    videos_done = 0
    frames_failed = 0
    videos_failed = 0
    recent_errors: list[dict] = []

    if has_shots_dir:
        for sn in os.listdir(shots_dir):
            sdir = os.path.join(shots_dir, sn)
            if not os.path.isdir(sdir) or not sn.isdigit():
                continue
            total_shots += 1
            ff = os.path.join(sdir, "first_frame.png")
            ffc = os.path.join(sdir, "first_frame_candidates")
            if os.path.exists(ff) or (os.path.isdir(ffc) and any(
                f.endswith((".png", ".jpg")) for f in os.listdir(ffc)
            )):
                frames_done += 1

            for kind in ("frame", "video"):
                fp = os.path.join(sdir, f"{kind}_FAILED.txt")
                if os.path.exists(fp):
                    if kind == "frame":
                        frames_failed += 1
                    else:
                        videos_failed += 1
                    msg = _extract_error_summary(fp)
                    if msg:
                        try:
                            mtime = os.path.getmtime(fp)
                        except OSError:
                            mtime = 0.0
                        recent_errors.append({
                            "shot": int(sn),
                            "type": _FAILED_TYPE_LABELS.get(kind, kind),
                            "message": msg,
                            "_mtime": mtime,
                        })

            vc = os.path.join(sdir, "video_candidates")
            lv = os.path.join(sdir, "video.mp4")
            if (os.path.isdir(vc) and any(f.endswith(".mp4") for f in os.listdir(vc))) or os.path.exists(lv):
                videos_done += 1

    recent_errors.sort(key=lambda e: e["_mtime"], reverse=True)
    for e in recent_errors:
        e.pop("_mtime", None)

    if not recent_errors and log_file and state == "running":
        recent_errors = _extract_log_errors(log_file)

    progress["recent_errors"] = recent_errors[:8]

    judge_progress_path = os.path.join(sd, "_judge_progress.json")
    if os.path.isfile(judge_progress_path):
        try:
            jp = read_json(judge_progress_path)
            if jp:
                progress["judge_progress"] = jp
        except Exception:
            pass

    if total_shots > 0:
        progress["shot_progress"] = {
            "total": total_shots,
            "frames_done": frames_done,
            "videos_done": videos_done,
            "frames_failed": frames_failed,
            "videos_failed": videos_failed,
        }

    if multiref_family and key_elements_total > 0:
        progress["key_elements_progress"] = {
            "total": key_elements_total,
            "done": key_elements_done,
        }

    portrait_total = 0
    portrait_done = 0
    portrait_failed = 0
    chars = read_json(os.path.join(sd, "characters.json"))
    # _chars_all_inherited：当前 characters.json 是否还只是 materialize 写下的
    # inherited 快照（character_extractor 还没跑）。character_extractor 完成
    # 后会清掉每条 entry 的 _inherited 标记（见
    # script2video_pipeline.py::extract_characters 末段的 c.pop("_inherited")），
    # 所以 state="running" 时只要看见有 entry 仍带 _inherited=True 且 *所有*
    # entry 都带，就说明 extractor 还没出活。此时 character_portraits/ 里
    # 那 N 个 inherited 角色的肖像 dir 已经硬链接好，简单按文件计数会让
    # 前端 4/4 ✓ 把 stage 标完成——而抽取完才会知道本集是否还有新增角色
    # 需要补图。
    _chars_all_inherited = False
    if isinstance(chars, list):
        # 不可见角色 (is_visible=False) 在 pipeline 阶段被跳过（见
        # Script2VideoPipeline.generate_character_portraits 的过滤），
        # 不会产出三视图，也不会写 character_portraits/<idx>_<name>/。把它们
        # 计入 portrait_total 会让前端永远显示成 4/5 之类的"少一个"——本应
        # 显示 4/4 已完成。仅按 is_visible 真值计入；缺字段时按 True 处理
        # （与 pipeline 默认值一致）。
        portrait_total = sum(
            1 for c in chars
            if not isinstance(c, dict) or c.get("is_visible", True)
        )
        if chars:
            _chars_all_inherited = all(
                isinstance(c, dict) and c.get("_inherited")
                for c in chars
            )
    pp = os.path.join(sd, "character_portraits")
    if os.path.isdir(pp):
        # A character is "done" only when all three views (front / side / back)
        # landed as real image files. Pipeline creates the char_dir + a
        # portrait_errors.txt even on failure, so counting dirs alone lets a
        # failed character be reported as "completed" — misleading the stage
        # badge into showing 4/4 when 1/4 actually failed.
        for d in os.listdir(pp):
            char_dir = os.path.join(pp, d)
            if not os.path.isdir(char_dir):
                continue
            has_all_views = all(
                os.path.exists(os.path.join(char_dir, f"{view}.png"))
                for view in ("front", "side", "back")
            )
            if has_all_views:
                portrait_done += 1
            elif os.path.exists(os.path.join(char_dir, "portrait_errors.txt")):
                portrait_failed += 1
    if portrait_total > 0:
        progress["portrait_progress"] = {
            "total": portrait_total,
            "done": portrait_done,
            "failed": portrait_failed,
        }
    # Stage is "complete" only when every expected character has all 3 views;
    # otherwise downstream `has_portraits`-based stage_status logic incorrectly
    # flags the stage as done on partial failure.
    has_portraits = (
        portrait_total > 0 and portrait_done == portrait_total
    )
    # Additional gate during state="running"：character_extractor 还没跑完时
    # （characters.json 里所有 entry 仍带 _inherited 标记），portrait_total
    # 算出来的只是 inherited 角色那部分。即使每个 inherited 角色目录都已
    # hardlink 到位（portrait_done == portrait_total），也不能因此把"角色肖像
    # 生成"标完成 —— extractor 抽出本集新增角色后，portrait_total 会增长，
    # 之前的 ✓ 会跳回 0/N。提前把 ✓ 收起，等 extractor 落幕（_metrics.json
    # 的 characters stage 写了 ended_at）后再放行。
    if (
        has_portraits
        and state == "running"
        and _chars_all_inherited
        and not _metrics_stage_finished("characters")
    ):
        has_portraits = False

    completed_stage = st.get("completed_stage")
    error = st.get("error")
    # multiref 模式下，pipeline 仍以 "frames" 作为完成标记（跳过=完成的语义保留），
    # 但前端阶段列表已经把 frames 替换为 key_elements。把 completed_stage 同义映射，
    # 否则 stage_order.index(completed_stage) 会 ValueError 走到 fallback。
    if multiref_family and completed_stage == "frames":
        completed_stage = "key_elements"

    def stage_status(stage_key: str) -> str:
        # 对带 N/M 计数的阶段（frames / videos），区分两种"完成"语义：
        #   - any_progress：阶段已开始（≥1 个产物落盘）。用于决定阶段是否
        #     可以从 pending 切到 running 状态。
        #   - fully_complete：所有 N 个 shot 都已产出。仅在这种情况下，当
        #     下游阶段（如 videos）已经开始时，才能把上游阶段（frames）标记
        #     为"已完成 ✓"。否则会出现"分镜关键帧 3/7 已打勾"的误标
        #     ——尽管还有 4 个关键帧没生成，但因为对应的 3 个视频已经跑出来了。
        frames_any = total_shots > 0 and frames_done > 0
        frames_full = total_shots > 0 and frames_done == total_shots
        videos_any = total_shots > 0 and videos_done > 0
        videos_full = total_shots > 0 and videos_done == total_shots

        if state == "cancelled":
            checks_c = {
                "characters": has_characters,
                "portraits": has_portraits,
                "storyboard": has_storyboard,
                "camera_tree": has_camera_tree,
                "frames": frames_any,
                "key_elements": has_key_elements,
                "videos": videos_any,
                "final": has_final,
            }
            return "done" if checks_c.get(stage_key) else "pending"

        if state == "error" and error:
            stage_order = [s[0] for s in active_stages]
            if completed_stage:
                try:
                    ci = stage_order.index(completed_stage)
                    si = stage_order.index(stage_key)
                    if si <= ci:
                        return "done"
                    if si == ci + 1:
                        return "error"
                    return "pending"
                except ValueError:
                    pass
            # Without ``completed_stage``, infer the failing stage from the
            # filesystem state. Otherwise the fall-through to ``checks`` below
            # would mark an incomplete stage as "pending" (no visible error)
            # when it actually aborted the whole subtask.
            if stage_key == "characters" and not has_characters:
                return "error"
            if (
                stage_key == "portraits"
                and has_characters
                and portrait_total > 0
                and portrait_done < portrait_total
            ):
                return "error"

        # checks: 阶段是否已开始/有产物（用于 running 状态判定 + 简单 done 判定）
        checks = {
            "characters": has_characters,
            "portraits": has_portraits,
            "storyboard": has_storyboard,
            "camera_tree": has_camera_tree,
            "frames": frames_any,
            "key_elements": has_key_elements,
            "videos": videos_any,
            "final": has_final,
        }
        # full_checks: 阶段是否完全完成（仅 frames/videos 与 checks 不同）。
        # 用于"下游已开始 ⇒ 上游标记 done"的传递性判定，避免部分完成被误标 done。
        full_checks = dict(checks)
        full_checks["frames"] = frames_full
        full_checks["videos"] = videos_full

        if completed_stage == "final" or (state == "success" and not completed_stage):
            return "done" if checks.get(stage_key) else "pending"

        # stop_after_stage="llm_text": characters + storyboard + camera_tree 视为 done，
        # portraits/frames/videos/final 视为 pending（不是错误，只是提前停止）
        if completed_stage == "llm_text":
            llm_done = {"characters", "storyboard", "camera_tree"}
            if stage_key in llm_done:
                return "done" if checks.get(stage_key) else "pending"
            return "pending"

        stage_order = [s[0] for s in active_stages]
        if completed_stage in stage_order:
            try:
                ci = stage_order.index(completed_stage)
                si = stage_order.index(stage_key)
                if si <= ci:
                    return "done" if checks.get(stage_key) else "pending"
            except ValueError:
                pass

        if checks.get(stage_key):
            later_stages = stage_order[stage_order.index(stage_key) + 1:] if stage_key in stage_order else []
            # "下游已经开始" 用 checks（any_progress）即可触发，但 "把当前阶段标记
            # 为 done" 必须看 full_checks —— frames 阶段必须 N/N 全部产出，才能
            # 因为 videos 已经开始而被打勾。否则就出现了 bug 3：3/7 关键帧 +
            # 3/7 视频 → 关键帧错误显示已完成。
            any_later = any(checks.get(ls) for ls in later_stages)
            if any_later:
                if full_checks.get(stage_key):
                    return "done"
                # 下游已经在跑，但当前阶段还没全产出（典型场景：关键帧/视频
                # 并发流水线，部分 shot 已经走完整条链路而其它 shot 还在跑前段）。
                # 保持 running，让前端继续显示 N/M 进度而不是误打勾。
                return "running" if state == "running" else "pending"
            # 下游还没开始 —— 但本阶段如果"全部 N/N 完成"，仍然应该立刻打勾，
            # 不能等下游产出第一份产物再 done。否则会出现 9/9 场景图全部生成
            # 完毕但 stage 节点持续转圈的现象（pipeline 紧接着进入 storyboard
            # 这种长 LLM 调用阶段，要等几十秒才会写 storyboard.json）。
            # has_portraits / has_key_elements 已经要求 N==M（见上方计算），
            # frames/videos 走 full_checks 区分 any/full —— 三类口径统一。
            if full_checks.get(stage_key):
                return "done"
            if state == "running":
                return "running"
            return "done"

        if state == "running":
            prev_done = True
            for sk, _, _ in active_stages:
                if sk == stage_key:
                    break
                if not checks.get(sk):
                    prev_done = False
                    break
            if prev_done:
                return "running"

        return "pending"

    for stage_key, stage_label, _ in active_stages:
        s = stage_status(stage_key)
        sub = None
        if stage_key == "frames" and total_shots > 0:
            sub = f"{frames_done}/{total_shots}"
        elif stage_key == "videos" and total_shots > 0:
            sub = f"{videos_done}/{total_shots}"
        elif stage_key == "portraits" and portrait_total > 0:
            sub = f"{portrait_done}/{portrait_total}"
        elif stage_key == "key_elements" and key_elements_total > 0:
            sub = f"{key_elements_done}/{key_elements_total}"
        progress["stages"].append({
            "key": stage_key,
            "label": stage_label,
            "status": s,
            "sub": sub,
        })

    # ── Attach metrics summary (time & token) if available ──
    metrics_path = os.path.join(sd, "_metrics.json")
    if os.path.isfile(metrics_path):
        try:
            metrics_data = read_json(metrics_path)
            if metrics_data:
                # Attach per-stage time and token summary
                stage_metrics = metrics_data.get("stages", {})
                for stage_entry in progress["stages"]:
                    sk = stage_entry["key"]
                    sm = stage_metrics.get(sk)
                    if sm:
                        stage_entry["elapsed_seconds"] = sm.get("elapsed_seconds")
                        stage_entry["token_summary"] = sm.get("token_summary")
                # Attach overall token totals
                all_usage = metrics_data.get("token_usage", [])
                if all_usage:
                    # reasoning_tokens 已含在 completion_tokens 内，单列仅为前端
                    # 展示 thinking 占比使用。
                    progress["token_totals"] = {
                        "prompt_tokens": sum(u.get("prompt_tokens", 0) for u in all_usage),
                        "completion_tokens": sum(u.get("completion_tokens", 0) for u in all_usage),
                        "total_tokens": sum(u.get("total_tokens", 0) for u in all_usage),
                        "reasoning_tokens": sum(u.get("reasoning_tokens", 0) for u in all_usage),
                        "call_count": len(all_usage),
                    }
                # Attach auto_judger token breakdown if present
                aj_stage = stage_metrics.get("auto_judger")
                if aj_stage and aj_stage.get("token_summary"):
                    aj_tokens = {"total": aj_stage["token_summary"], "phases": {}}
                    for sub_key, sub_data in (aj_stage.get("sub_stages") or {}).items():
                        sub_ts = sub_data.get("token_summary")
                        if sub_ts and sub_ts.get("total_tokens", 0) > 0:
                            aj_tokens["phases"][sub_key] = sub_ts
                    progress["auto_judger_tokens"] = aj_tokens
        except Exception:
            pass

    return progress
