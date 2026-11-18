"""多集连续生成编排器（series runner）.

一次提交一个「归档」，按 episode 顺序依次生成各集，组成一条 *系列*。

设计要点（见对话记录的方案确认）：
- 批量执行方式由 ``pipeline_type`` 决定：
  - ``regular``（笛卡尔积）：每个 (LLM × Image × Video) 组合各跑一条独立系列。
  - ``shared``（共享阶段，默认）：按 (LLM, Image) 分组，组内视频模型再按能力分桶，
    同桶多视频模型组成一个"共享单元" —— 每集提交一个携带全部视频模型的 shared 任务，
    shared_batch 走 split_point="llm_image"，前置阶段（分镜/参考图/帧图）只跑一遍
    并 fan-out 到各视频模型分支。能力不兼容（高级模式支持/时长）的视频模型自动拆出独立单元。
- 每一集 = 一个独立 task（复用现有 `api_submit_task` + 继承机制），互不污染。
  共享单元的一集 task 内含多个视频模型子任务分支，共享其前置产物。
- 第 1 集独立生成；第 x 集继承第 1..x-1 集已 **完成** 的产物。
  候选 id 形如 ``{tid}::{subtask}``，必须指向磁盘上已完成（有 characters.json）的子任务，
  因此各集必须 **串行**：第 x 集要等第 x-1 集跑完才能拿到它的候选 id + 资产清单。
- 人物/元素复用直接采纳 `AssetReuseRecommender` 的 LLM 推荐（全自动，无人工审核）；
  推荐失败时回退为「沿用上一集全部角色」以保证连贯。
- 任一集失败 → 中断该系列（后续集依赖前面资产），已完成集保留。

编排循环跑在 web 进程的 asyncio 后台任务里（FastAPI/uvicorn）。每条系列串行，
多条系列（多组合）之间也串行，以约束并发的重型 pipeline 数量。
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import uuid
from datetime import datetime

from .config import WEB_TASKS_DIR
from .helpers import is_alive, is_hidden_batch_entry, load_all_scripts, load_meta, read_json, refresh_status, write_json, meta_path

log = logging.getLogger(__name__)

SERIES_DIR = os.path.join(WEB_TASKS_DIR, "_series")
os.makedirs(SERIES_DIR, exist_ok=True)

# 终态：到达即停止轮询
_TERMINAL = {"completed", "finished", "error", "partial_error", "cancelled"}
_SUCCESS = {"completed", "finished"}

# 进行中的系列编排任务句柄（series_id -> asyncio.Task），便于查询/防止 GC
_RUNNING: dict[str, asyncio.Task] = {}


# ─────────────────────────────────────────────────────────────────────
# 审核失败判定（短剧批量任务：提示词敏感导致的失败不阻断后续集）
# ─────────────────────────────────────────────────────────────────────
def _shot_failure_is_moderation(shot_dir: str) -> bool:
    """判断某 shot 的视频失败是否**纯属内容审核**（ContentModerationError）。

    依据（任一成立即视为审核失败）：
      - video_candidates/index.json 的 moderation_rewrite.passed 为 False
        （即多轮改写后仍未过审）；
      - 候选级 *_FAILED.txt 里出现 ContentModerationError。
    只要发现任一候选失败标记的内容**不含** ContentModerationError，即认定为
    非审核失败，返回 False（保守：非审核失败仍按原逻辑中断系列）。
    """
    vcd = os.path.join(shot_dir, "video_candidates")
    idx = read_json(os.path.join(vcd, "index.json")) or {}
    mr = idx.get("moderation_rewrite")
    moderation_evidence = isinstance(mr, dict) and mr.get("passed") is False
    if os.path.isdir(vcd):
        for fn in os.listdir(vcd):
            if not fn.endswith("_FAILED.txt"):
                continue
            try:
                txt = open(os.path.join(vcd, fn), encoding="utf-8").read()
            except Exception:
                return False
            if "ContentModerationError" in txt:
                moderation_evidence = True
            else:
                return False
    return moderation_evidence


def _episode_failures_all_moderation(tid: str) -> bool:
    """本集（task，含各视频模型分支子任务）的视频失败是否**全部**由内容审核导致。

    无任何视频失败 → True（不阻断）。任一非审核失败 → False（保留原中断行为）。
    用于短剧批量任务模式：提示词敏感（审核拦截）导致的失败保留失败状态，但不连累后续集。
    """
    try:
        bd = (load_meta(tid) or {}).get("batch_dir")
    except Exception:
        bd = None
    if not bd or not os.path.isdir(bd):
        return False
    for entry in os.listdir(bd):
        sd = os.path.join(bd, entry)
        if not os.path.isdir(sd) or is_hidden_batch_entry(entry):
            continue
        shots_dir = os.path.join(sd, "shots")
        if not os.path.isdir(shots_dir):
            continue
        for shot_name in os.listdir(shots_dir):
            shot_dir = os.path.join(shots_dir, shot_name)
            if not os.path.exists(os.path.join(shot_dir, "video_FAILED.txt")):
                continue
            if not _shot_failure_is_moderation(shot_dir):
                return False
    return True


# ─────────────────────────────────────────────────────────────────────
# 系列记录持久化（_series/{id}.json）
# ─────────────────────────────────────────────────────────────────────

def _series_path(series_id: str) -> str:
    return os.path.join(SERIES_DIR, f"{series_id}.json")


def load_series(series_id: str) -> dict | None:
    return read_json(_series_path(series_id)) or None


def list_series() -> list[dict]:
    out: list[dict] = []
    if not os.path.isdir(SERIES_DIR):
        return out
    for fn in os.listdir(SERIES_DIR):
        if fn.endswith(".json"):
            d = read_json(os.path.join(SERIES_DIR, fn))
            if isinstance(d, dict):
                out.append(d)
    out.sort(key=lambda s: s.get("created_at") or "", reverse=True)
    return out


def _save_series(rec: dict) -> None:
    write_json(_series_path(rec["series_id"]), rec)


# ─────────────────────────────────────────────────────────────────────
# 工具：归档剧本排序 / 候选解析 / 推荐 → manifest
# ─────────────────────────────────────────────────────────────────────

def episodes_for_archive(archive: str) -> list[dict]:
    """返回某归档下按 episode 升序排列的剧本（未设 episode 的排在最后，按 id）。"""
    archive = (archive or "").strip()
    eps = [s for s in load_all_scripts() if (s.get("archive") or "").strip() == archive]
    eps.sort(key=lambda s: (
        s.get("episode") if isinstance(s.get("episode"), int) else 10**9,
        str(s.get("id")),
    ))
    return eps


def _video_caps(video_file: str) -> dict:
    """读取视频组件 YAML 的能力字段（max_reference_images / supported_durations）。

    用于共享模式下判定同一 (LLM,Image) 组内的视频模型能否共享前置阶段产物。
    读不到时返回空 dict（按"无声明"处理）。
    """
    import yaml
    from .config import COMP_DIR
    fname = video_file if video_file.endswith(".yaml") else f"{video_file}.yaml"
    path = os.path.join(COMP_DIR, "video", fname)
    try:
        with open(path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
    except Exception:
        return {}
    return {
        "max_reference_images": cfg.get("max_reference_images"),
        "supported_durations": cfg.get("supported_durations"),
    }


# ── 短剧批量任务 grid 帧的「占位视频模型」 ──
# grid 帧（宫格 panel）作为受控变量被下游各视频模型复用，而 grid2v 把每格当作一张独立
# refimg2v 参考图下发：若生成帧时的占位模型 cap≥9 出了 3×3（9 张 panel），后续「视频模型对比」
# 里 cap<9 的模型复用同一份 9 张 panel 会超参考图上限被拒。
# 故 grid 模式用占位视频模型规划帧 → 强制 2×2（4 张），任何视频模型都能复用同一份帧。
_GRID_FRAME_PLACEHOLDER_VIDEO = "minimax_h3.yaml"


def _grid_frame_placeholder_video() -> str | None:
    """grid 模式下用于生成「可复用 grid 帧」的占位视频模型（低 cap，强制 4 宫格）。

    文件缺失时返回 None（调用方回退到原「min(cap)」占位逻辑）。
    """
    from .config import COMP_DIR
    path = os.path.join(COMP_DIR, "video", _GRID_FRAME_PLACEHOLDER_VIDEO)
    return _GRID_FRAME_PLACEHOLDER_VIDEO if os.path.exists(path) else None


# ── 短剧批量任务：时长感知分镜默认分桶（configs/short_drama_duration_tiers.yaml 可改）──

def _load_duration_tiers() -> list[dict]:
    """读取短剧批量任务时长分桶配置。读不到 / 解析失败 / enabled=false → 返回 []（不启用）。

    每次调用都重读文件，便于直接改 YAML 即时生效（无需重启 web）。
    """
    import yaml
    from .config import COMP_DIR
    path = os.path.join(os.path.dirname(COMP_DIR), "short_drama_duration_tiers.yaml")
    try:
        with open(path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
    except Exception:
        return []
    if not isinstance(cfg, dict) or not cfg.get("enabled", False):
        return []
    tiers = cfg.get("tiers")
    return tiers if isinstance(tiers, list) else []


def _max_supported_duration(durs) -> int | None:
    """从 supported_durations 取最大可用秒数，兼容 list 与 ``{mode: [...]}`` dict 两种写法。

    dict 写法（如 wan 的 ``{default: [...], flf2v: [...]}``）取所有模式并集的
    最大值，使其也能被 ``max_supported_eq`` 命中（否则会漏判，落不进对应 tier）。
    """
    vals: list = []
    if isinstance(durs, list):
        vals = durs
    elif isinstance(durs, dict):
        for v in durs.values():
            if isinstance(v, list):
                vals.extend(v)
    nums = [d for d in vals if isinstance(d, (int, float)) and not isinstance(d, bool)]
    return int(max(nums)) if nums else None


def _resolve_duration_tier(video_file: str, tiers: list[dict]) -> tuple[str, int] | None:
    """把视频模型映射到 (tier_name, duration)。未命中返回 None（回退按 max 分桶）。

    匹配优先级：先按各 tier 的显式 models 列表，再按 max_supported_eq 等值匹配。
    """
    if not tiers:
        return None
    stem = _stem(video_file)
    for t in tiers:
        models = [_stem(m) for m in (t.get("models") or [])]
        if stem in models:
            try:
                return str(t.get("name") or "tier"), int(t.get("duration"))
            except (TypeError, ValueError):
                return None
    maxd = _max_supported_duration(_video_caps(video_file).get("supported_durations"))
    if maxd is not None:
        for t in tiers:
            eq = t.get("max_supported_eq")
            if eq is not None and maxd == eq:
                try:
                    return str(t.get("name") or "tier"), int(t.get("duration"))
                except (TypeError, ValueError):
                    return None
    return None


def _effective_max_shot_duration(cfg: dict, video_list) -> int | None:
    """该执行单元（combo）的「分镜最长单镜时长」。

    优先级：用户显式全局 override > 短剧批量任务 tier 桶时长 > None（None 时由 pipeline
    的 _compute_max_shot_duration 按各模型 max(supported_durations) 推断）。

    tier 桶里所有视频模型共享同一 duration，故取 video_list 中首个命中 tier 的时长。
    """
    ov = cfg.get("max_shot_duration_override")
    if ov:
        try:
            return int(ov)
        except (TypeError, ValueError):
            pass
    if cfg.get("duration_tiering"):
        tiers = _load_duration_tiers()
        vids = [video_list] if isinstance(video_list, str) else list(video_list or [])
        for v in vids:
            hit = _resolve_duration_tier(v, tiers)
            if hit:
                return hit[1]
    return None


def _video_bucket_key(video_file: str, tiers: list[dict] | None) -> str:
    """该视频模型所属「时长桶」的标识：命中 tier → ``tier:{name}``；否则按
    max(supported_durations) 回退 ``dur:{maxd}``。口径与 _video_share_key 的 dur_bucket
    一致，供跨桶判定（视频模型对比拦截 / 全流程对比分桶）统一使用。"""
    hit = _resolve_duration_tier(video_file, tiers or [])
    if hit:
        return f"tier:{hit[0]}"
    maxd = _max_supported_duration(_video_caps(video_file).get("supported_durations"))
    return f"dur:{maxd}" if maxd is not None else "dur:default"


def _distinct_video_buckets(video_list, tiers: list[dict] | None) -> list[str]:
    """video_list 跨越的时长桶标识（去重，保持首次出现顺序）。"""
    seen: list[str] = []
    for v in (video_list or []):
        k = _video_bucket_key(v, tiers)
        if k not in seen:
            seen.append(k)
    return seen


def _bucket_display(bucket_key: str) -> str:
    """把桶标识转成简短展示名：``tier:dur15`` → ``dur15``；``dur:10`` → ``10s``。"""
    if bucket_key.startswith("tier:"):
        return bucket_key[len("tier:"):]
    if bucket_key.startswith("dur:"):
        return f"{bucket_key[len('dur:'):]}s"
    return bucket_key


# 对比维度 → 阶段标签（单段对比与全流程对比各段共用，保证两条路径命名永不漂移）。
_BENCHMARK_STAGE_LABEL = {"llm": "①LLM对比", "image": "②图像模型对比", "video": "③视频模型对比"}


def _benchmark_name_suffix(benchmark_dim, video_list, tiers, bucket_key=None) -> str:
    """对比系列命名后缀：``阶段标签[·时长桶]``，如 ``③视频模型对比·dur15``。

    - ``benchmark_dim`` 非 llm/image/video → 返回空串（非对比维度，命名不加后缀）。
    - ``bucket_key`` 显式指定（全流程逐桶链已知桶）→ 直接用它；否则从 ``video_list``
      推断：恰好单桶才带 dur，跨桶 / 无桶则省略 dur（仅阶段标签）。
    """
    label = _BENCHMARK_STAGE_LABEL.get((benchmark_dim or "").strip())
    if not label:
        return ""
    bk = bucket_key
    if bk is None:
        bkts = _distinct_video_buckets(video_list, tiers)
        bk = bkts[0] if len(bkts) == 1 else None
    return f"{label}·{_bucket_display(bk)}" if bk else label


def _tier_placeholder_file(bucket_key: str, tiers: list[dict] | None) -> str | None:
    """该时长桶在 YAML 里配置的占位视频模型文件名（``{stem}.yaml``）。

    仅 ``tier:{name}`` 桶（命中显式 tier）支持配置占位；``dur:*`` 自动桶无配置。
    占位 YAML 文件不存在时返回 None（调用方回退原 grid/min-cap 逻辑）。
    """
    if not tiers or not bucket_key.startswith("tier:"):
        return None
    name = bucket_key[len("tier:"):]
    for t in tiers:
        if str(t.get("name") or "") != name:
            continue
        ph = (t.get("placeholder") or "").strip()
        if not ph:
            return None
        from .config import COMP_DIR
        fname = ph if ph.endswith(".yaml") else f"{_stem(ph)}.yaml"
        return fname if os.path.exists(os.path.join(COMP_DIR, "video", fname)) else None
    return None


def _reuse_active(cfg: dict) -> bool:
    """是否启用「逐集复用历史系列产物」（三字段齐全才生效）。"""
    return bool(cfg.get("reuse_from_series") and cfg.get("reuse_from_combo") and cfg.get("reuse_stage"))


def _is_independent(cfg: dict) -> bool:
    """独立集模式：各集独立、不做跨集人物/元素继承。

    - 截止于 llm_text（停在肖像之前，无肖像可继承）→ 独立。
    - 复用激活：
        * reuse_stage ∈ {characters, frames, videos}（视频模型对比等）：肖像/元素图随复用
          整体带入，集间连贯由复用源保证 → 独立、不继承。
        * reuse_stage == "llm_text"（图像模型对比：复用文本、各图像模型重生成肖像/元素）：
          **仍需跨集继承肖像/关键元素图**以保持人物形象与关键元素的集间连贯（含复用重生成）。
          复用只固定文本设计，图像连贯靠继承（继承图像路由叠加在复用文本之上，见
          inherited_assets.materialize 的 reuse-mode）。→ 非独立。
    """
    stop = (cfg.get("stop_after_stage") or "").strip() or None
    if stop == "llm_text":
        return True
    if _reuse_active(cfg):
        rstage = (cfg.get("reuse_stage") or "").strip()
        return rstage != "llm_text"
    return False


def _advanced_mode_of(req_or_cfg) -> str | None:
    """从请求/配置解析当前生成模式：smartref > multiref > grid > ff_lf > None(standard)。

    返回 "ff_lf"（首尾帧模式）属标准家族 —— 与 multiref/grid/smartref 不同，它**不要求**
    视频模型多参考能力（见 _video_share_key），但仍单独分桶（帧由父镜图像参考生成，
    像素与 standard 的视频转场帧不同）。
    """
    def _g(key):
        if isinstance(req_or_cfg, dict):
            return req_or_cfg.get(key)
        return getattr(req_or_cfg, key, None)
    if _g("smartref_enabled"):
        return "smartref"
    if _g("multiref_enabled"):
        return "multiref"
    if _g("composite_grid_enabled"):
        return "grid"
    if _g("ff_lf_mode_enabled"):
        return "ff_lf"
    return None


def _video_share_key(video_file: str, mode: str | None, duration_aware: bool,
                     merge_durations: bool = False,
                     dur_bucket_override: str | None = None,
                     ref_cap_override: int | None = None) -> str:
    """同一 key 的视频模型可共享前置阶段产物；不同 key 必须各自分叉。

    判据：
    - 高级模式（grid/multiref/smartref）：要求视频模型支持多参考图（max_reference_images）。
      grid 需要 ≥4（2×2），multiref/smartref 需要 ≥2。不达标的视频模型不能与他人共享
      高级模式帧图 → 用其文件名生成唯一 key（即各自独立执行）。
    - duration-aware 分镜：分镜时长上限随视频模型时长能力变化，能力不同则不可共享分镜，
      按 max(supported_durations) 分桶。
    - 标准模式且非 duration-aware：所有视频模型共享首/尾帧，key 相同。

    ``dur_bucket_override``：短剧批量任务 tier 分桶用——直接指定时长桶标识（如 ``tier:dur15``），
    替代按 max(supported_durations) 推断的 dur 桶，使同一 tier 的视频模型共享前置阶段。

    ``ref_cap_override``：短剧批量任务·高级范式「统一参考图 cap」——multiref/grid 下把 ref 桶
    标识改用 ``ref:{min(模型 cap, override)}``：能力 ≥ override 的模型一律收敛到 ``ref:{override}``
    → 塌成一个桶（共享同一份按 override 装配的参考图 bundle，批量任务受控变量一致）；能力 < override
    的模型保留 ``ref:{自身 cap}`` 独立分桶（不被强行抬高、生成的 bundle 本就更小）。
    """
    caps = _video_caps(video_file)

    if mode == "ff_lf":
        # 首尾帧模式（标准家族）：帧图由父镜图像参考生成，与视频模型无关 → 任何视频
        # 模型都能共享同一份帧图（这正是其受控变量价值：变视频模型时帧图保持一致）。
        # 不要求多参考能力；但单独分桶（与 standard 的视频转场帧像素不同，不可混用）。
        mode_bucket = "mode:ff_lf"
    elif mode is not None:
        need = 4 if mode == "grid" else 2
        mri = caps.get("max_reference_images")
        if not isinstance(mri, int) or mri < need:
            return f"incompatible::{_stem(video_file)}"
        mode_bucket = f"mode:{mode}"
    else:
        mode_bucket = "mode:standard"

    # merge_durations（用户自选了统一分镜时长）：不再按时长能力分桶，跨桶视频并入同一单元。
    if dur_bucket_override is not None:
        dur_bucket = dur_bucket_override
    elif duration_aware and not merge_durations:
        # 用 _max_supported_duration（兼容 list 与 {mode:[...]} dict 两种写法）取最大秒数，
        # 与 tier 分桶口径一致。否则 dict 写法（``{default:[..]}``）会被 list-only
        # 的 max() 漏判、落到 "dur:default" → 与同时长的模型错分到不同桶。
        maxd = _max_supported_duration(caps.get("supported_durations"))
        dur_bucket = f"dur:{maxd}" if maxd is not None else "dur:default"
    else:
        dur_bucket = "dur:any"

    # multiref / grid：参考图 bundle（及其锚点改写）依赖视频模型的 max_reference_images，
    # 不同上限 → bundle/锚点不同 → 必须分桶（同上限统一一份提示词、不同上限在此分叉）。
    if mode in ("multiref", "grid"):
        _mri = caps.get("max_reference_images")
        if ref_cap_override and isinstance(_mri, int):
            # 统一 cap：min(模型 cap, override)。≥override 的模型同落 ref:{override} → 同桶；
            # <override 的模型落 ref:{自身 cap} → 自成一桶（bundle 更小、不可与他人共享）。
            ref_bucket = f"ref:{min(_mri, int(ref_cap_override))}"
        else:
            ref_bucket = f"ref:{_mri}"
    else:
        ref_bucket = "ref:any"

    return f"{mode_bucket}|{dur_bucket}|{ref_bucket}"


def _build_units(llm_list, image_list, video_list, pipeline_type, mode, duration_aware,
                 merge_durations: bool = False, tiers: list[dict] | None = None,
                 ref_cap_override: int | None = None) -> list[dict]:
    """把模型组件展开为执行单元。

    返回 list[{"llm","image","videos":[...],"shared":bool}]：
    - regular（笛卡尔积）：每个 (LLM,Image,Video) 一个单独单元（videos 长度=1，shared=False）。
    - shared（共享阶段）：按 (LLM,Image) 分组；组内视频模型按 _video_share_key 再分桶，
      同桶且多于一个视频模型 → 一个共享单元（shared=True，前置只跑一遍 fan-out）；
      落单或不兼容的视频模型 → 各自独立单元（shared=False，等同笛卡尔积）。
    """
    units: list[dict] = []
    if pipeline_type != "shared":
        for llm_f in llm_list:
            for img_f in image_list:
                for vid_f in video_list:
                    units.append({"llm": llm_f, "image": img_f, "videos": [vid_f], "shared": False})
        return units

    for llm_f in llm_list:
        for img_f in image_list:
            buckets: dict[str, list[str]] = {}
            for vid_f in video_list:
                # 短剧批量任务 tier 分桶：命中 tier 的模型按 tier 名分桶（同 tier 共享前置 +
                # 统一桶时长）；未命中的回退按 max(supported_durations) 分桶（现状行为）。
                _override = None
                if tiers:
                    _hit = _resolve_duration_tier(vid_f, tiers)
                    if _hit:
                        _override = f"tier:{_hit[0]}"
                key = _video_share_key(vid_f, mode, duration_aware, merge_durations,
                                       dur_bucket_override=_override,
                                       ref_cap_override=ref_cap_override)
                buckets.setdefault(key, []).append(vid_f)
            for vids in buckets.values():
                units.append({
                    "llm": llm_f, "image": img_f,
                    "videos": vids, "shared": len(vids) > 1,
                })
    return units


def _resolve_finished_candidate(tid: str) -> dict | None:
    """任务跑完后，定位它的「已完成子任务」候选 (candidate_id / working_dir / task_name)。

    系列里每集都是单组合单剧本的 shared 任务 → 正常只有一个真实子任务目录。
    """
    try:
        meta = refresh_status(load_meta(tid))
    except Exception:
        return None
    bd = meta.get("batch_dir")
    if not bd or not os.path.isdir(bd):
        return None
    from .helpers import is_hidden_batch_entry, subtask_effective_state
    for entry in sorted(os.listdir(bd)):
        sd = os.path.join(bd, entry)
        if not os.path.isdir(sd) or is_hidden_batch_entry(entry) or entry.startswith("_shared__"):
            continue
        if not os.path.exists(os.path.join(sd, "characters.json")):
            continue
        st = read_json(os.path.join(sd, ".pipeline_run_state.json")) or {}
        state = st.get("state") or subtask_effective_state(sd)
        if state not in ("success", "partial_success", "finished", "completed"):
            continue
        return {
            "candidate_id": f"{tid}::{entry}",
            "working_dir": sd,
            "task_name": (meta.get("task_name") or tid) + "/" + entry,
        }
    return None


# 复用源产物解析的有界轮询兜底（秒）：保护「直接续跑系列/组合」路径——它不经全流程
# 放行闸门，可能在复用源 run-entry 刚成功、产物尚未可解析的时间窗内提交下游。
_REUSE_CANDIDATE_WAIT_SEC = 180.0
_REUSE_CANDIDATE_POLL_SEC = 3.0


async def _await_finished_candidate(
    tid: str,
    timeout: float = _REUSE_CANDIDATE_WAIT_SEC,
    poll: float = _REUSE_CANDIDATE_POLL_SEC,
) -> dict | None:
    """有界轮询等待复用源任务的已完成候选可解析；超时仍不可解析返回 None。

    用于把「复用源产物的偶发可见性延迟」从一次性硬失败（``task_id=None``、不可自愈）
    降级为短暂等待。源若是真正未完成/失败（超时仍无产物），按原语义返回 None 由调用方报错。
    """
    import time
    deadline = time.monotonic() + max(0.0, timeout)
    while True:
        cand = _resolve_finished_candidate(tid)
        if cand is not None:
            return cand
        if time.monotonic() >= deadline:
            return None
        await asyncio.sleep(poll)


def _subtask_needs_video_rerun(working_dir: str) -> bool:
    """该集子任务是否仍有失败/缺失的视频（需续跑补齐）。

    复用 batch 的检测：未被产物覆盖的 *_FAILED.txt 标记，或任一 shot 缺少
    可用视频（覆盖 standard / smartref / multiref2v 各范式）。用于续跑系列/组合时，
    避免把"含失败 shot 但已拼出可用视频(partial_success)"的集误判为完成而跳过。
    """
    if not working_dir or not os.path.isdir(working_dir):
        return False
    try:
        from dramachain_agent.batch import _has_shot_failures, _shot_has_usable_video
    except Exception:
        return False
    if _has_shot_failures(working_dir):
        return True
    shots = os.path.join(working_dir, "shots")
    if os.path.isdir(shots):
        for sn in os.listdir(shots):
            sp = os.path.join(shots, sn)
            if sn.isdigit() and os.path.isdir(sp) and not _shot_has_usable_video(sp):
                return True
    return False


def _task_needs_video_rerun(tid: str) -> bool:
    """共享任务（一个 task 内含多个视频模型分支）是否仍有任一分支缺失/失败视频。

    扫描该 task batch_dir 下全部非 ``_shared__`` 子任务目录，任一需补跑即返回 True。
    用于共享模式下续跑判定：单看某一个分支会漏判其它视频分支的失败。
    """
    try:
        meta = refresh_status(load_meta(tid))
    except Exception:
        return False
    bd = meta.get("batch_dir")
    if not bd or not os.path.isdir(bd):
        return False
    from .helpers import is_hidden_batch_entry
    for entry in os.listdir(bd):
        sd = os.path.join(bd, entry)
        if not os.path.isdir(sd) or is_hidden_batch_entry(entry) or entry.startswith("_shared__"):
            continue
        if not os.path.exists(os.path.join(sd, "characters.json")):
            continue
        if _subtask_needs_video_rerun(sd):
            return True
    return False


def _read_prev_recap(working_dir: str) -> str | None:
    p = os.path.join(working_dir, "episode_recap.txt")
    if os.path.exists(p):
        try:
            with open(p, "r", encoding="utf-8") as f:
                return f.read().strip() or None
        except OSError:
            return None
    return None


async def _recommend(sources: list[dict], current_script: str, prev_recap: str | None,
                     llm: str | None):
    """调用 AssetReuseRecommender。sources = [{candidate_id, working_dir, task_name}, ...]。

    返回 AssetReuseRecommendation 或 None（失败）。
    """
    from .routes.asset_pool import _read_inventory, _build_default_chat_model
    from dramachain_agent.interfaces.inherited_assets import AssetReuseRecommendRequest
    from dramachain_agent.agents.asset_reuse_recommender import AssetReuseRecommender

    invs = [_read_inventory(s["working_dir"], s["candidate_id"], s["task_name"]) for s in sources]
    if not invs:
        return None
    req = AssetReuseRecommendRequest(
        source_tasks_inventory=invs,
        current_episode_script=current_script,
        previous_episode_recap=prev_recap,
    )
    try:
        chat_model = _build_default_chat_model(llm)
        recommender = AssetReuseRecommender(chat_model=chat_model)
        return await recommender.recommend(req)
    except Exception as e:
        log.warning("series recommend failed, will fall back: %s", e)
        return None


# 跨图像模型「继承判定」共享缓存：同一 (series_id, episode_no) 只调一次 AssetReuseRecommender。
# 仅用于图像模型对比（reuse_stage=llm_text，各图像模型角色文本同源、推荐应一致）；保证"哪些角色
# carry / 重生成、关键元素如何继承"对所有图像模型字节级一致，不随图像模型漂移（原则：
# 改写结果与被对比维度无关 → 必须共享）。各组合按"前序集位置"把推荐里的 source_task_id 重映射
# 到自己的前序集候选。
_recommend_share_cache: dict[tuple, "asyncio.Future"] = {}
_recommend_share_lock = asyncio.Lock()


async def _recommend_shared(series_id: str, episode_no: int, sources: list[dict],
                            current_script: str, prev_recap: str | None, llm: str | None):
    """同 (series_id, episode_no) 只跑一次 ``_recommend``，跨组合共享结果。

    返回 ``(recommendation, src_cids)``：``src_cids`` 是首个计算组合的前序集候选顺序，
    供调用方按位置重映射到自己的前序集（见 ``_remap_recommendation_to_prior``）。失败时
    缓存 ``(None, src_cids)`` → 各组合统一走 ``_build_manifest`` 的"carry all"回退（仍一致）。
    """
    key = (series_id, int(episode_no))
    async with _recommend_share_lock:
        fut = _recommend_share_cache.get(key)
        owner = fut is None
        if owner:
            fut = asyncio.get_running_loop().create_future()
            _recommend_share_cache[key] = fut
    if owner:
        try:
            rec = await _recommend(sources, current_script, prev_recap, llm)
        except Exception as e:  # _recommend 内部已兜底 None；这里再防御未预期异常
            log.warning("series recommend (shared) failed: %s", e)
            rec = None
        result = (rec, [s["candidate_id"] for s in sources])
        if not fut.done():
            fut.set_result(result)
        return result
    return await fut


def _remap_recommendation_to_prior(recommendation, src_cids: list[str], dst_cids: list[str]):
    """把（共享缓存的）推荐里的各 ``source_task_id`` 按"前序集位置"重映射到当前组合的前序集
    候选。图像模型对比各组合前序集按集号同序，故 ``src_cids[i] → dst_cids[i]``。映射不到的原样
    保留（``_build_manifest`` 的 by_cid 校验会过滤）。"""
    if recommendation is None or src_cids == dst_cids:
        return recommendation
    pos = {cid: i for i, cid in enumerate(src_cids)}

    def _map(cid):
        i = pos.get(cid)
        if i is None or i >= len(dst_cids):
            return cid
        return dst_cids[i]

    rec = recommendation.model_copy(deep=True)
    for c in getattr(rec, "characters", None) or []:
        c.source_task_id = _map(c.source_task_id)
    for k in getattr(rec, "key_elements", None) or []:
        k.source_task_id = _map(k.source_task_id)
    for r in getattr(rec, "script_reference_images", None) or []:
        r.source_task_id = _map(r.source_task_id)
    _style = getattr(rec, "style", None)
    if _style is not None and getattr(_style, "recommended_source_task_id", None):
        _style.recommended_source_task_id = _map(_style.recommended_source_task_id)
    return rec


def _build_manifest(sources: list[dict], recommendation, style_source_cid: str,
                    previous_episode_cids: list[str], prev_candidate: dict | None) -> dict:
    """把 LLM 推荐转成 InheritedAssetsManifest（dict）。auto-adopt 所有 recommended_carry=true。

    推荐为 None 时回退：沿用上一集全部角色（保证连贯）。
    """
    from dramachain_agent.interfaces.inherited_assets import (
        InheritedAssetsManifest, SourceTaskRef, CharacterInherit,
        KeyElementInherit, RefImageInherit, StyleInherit, PreviousEpisodeRef,
    )

    by_cid = {s["candidate_id"]: s for s in sources}
    source_refs = [SourceTaskRef(task_id=s["candidate_id"], task_name=s.get("task_name", ""),
                                 working_dir=s["working_dir"]) for s in sources]

    characters: list[CharacterInherit] = []
    key_elements: list[KeyElementInherit] = []
    ref_images: list[RefImageInherit] = []

    if recommendation is not None:
        for c in recommendation.characters:
            if not c.recommended_carry or c.source_task_id not in by_cid:
                continue
            characters.append(CharacterInherit(
                source_name=c.source_name,
                rename_to=c.recommended_rename_to,
                portrait_source_task_id=c.source_task_id,
                static_features_source_task_id=c.source_task_id,
                carry_static_features=True,
                carry_portraits=True,
                static_features_override=c.recommended_static_features_override,
                regenerate_portrait=bool(c.recommended_regenerate_portrait),
            ))
        for k in recommendation.key_elements:
            if not k.recommended_carry or k.source_task_id not in by_cid:
                continue
            _ke_override = getattr(k, "recommended_description_override", None)
            key_elements.append(KeyElementInherit(
                source_task_id=k.source_task_id,
                source_name=k.source_name,
                rename_to=k.recommended_rename_to,
                description_override=_ke_override,
                regenerate_scene=bool(getattr(k, "recommended_regenerate_scene", False)) or bool(_ke_override),
            ))
        for r in recommendation.script_reference_images:
            if not r.recommended_carry or r.source_task_id not in by_cid:
                continue
            ref_images.append(RefImageInherit(
                source_task_id=r.source_task_id,
                source_index=r.source_index,
                label_override=r.recommended_label_override,
            ))
        rec_style = getattr(recommendation.style, "recommended_source_task_id", None)
        if rec_style and rec_style in by_cid:
            style_source_cid = rec_style
    else:
        # 回退：沿用上一集全部角色
        if prev_candidate is not None:
            from .routes.asset_pool import _read_inventory
            inv = _read_inventory(prev_candidate["working_dir"], prev_candidate["candidate_id"],
                                  prev_candidate.get("task_name", ""))
            for ch in inv.characters:
                characters.append(CharacterInherit(
                    source_name=ch.name,
                    portrait_source_task_id=prev_candidate["candidate_id"],
                    static_features_source_task_id=prev_candidate["candidate_id"],
                ))

    manifest = InheritedAssetsManifest(
        version=1,
        source_tasks=source_refs,
        characters=characters,
        key_elements=key_elements,
        script_reference_images=ref_images,
        style=StyleInherit(source_task_id=style_source_cid) if style_source_cid in by_cid else None,
        previous_episodes=[
            PreviousEpisodeRef(source_task_id=cid, auto_recap_enabled=True)
            for cid in previous_episode_cids if cid in by_cid
        ],
    )
    return manifest.model_dump()


# ─────────────────────────────────────────────────────────────────────
# 等待单个 task 跑完
# ─────────────────────────────────────────────────────────────────────

async def _wait_terminal(tid: str, poll_s: float = 6.0, timeout_s: float = 6 * 3600,
                         expect_pid: int | None = None) -> str:
    """轮询直到该 task 到达终态，返回最终 status。超时返回 'timeout'。

    expect_pid：本轮（续跑/重跑）刚启动的进程 pid。续跑一个本就处于终态
    (partial_success / completed) 的集时，刚启动瞬间 refresh_status 可能仍读到
    旧终态（或 batch_summary 残留）而提前返回，导致编排器在本集真正跑完前就推进
    到下一集。绑定 pid 后：只要该进程存活就一律视为运行中，进程退出后再判终态，
    彻底消除该竞态。
    """
    waited = 0.0
    while waited < timeout_s:
        # 续跑进程仍存活 → 一律视为运行中，不读 status（避免旧终态误判）
        if expect_pid and is_alive(expect_pid):
            await asyncio.sleep(poll_s)
            waited += poll_s
            continue
        try:
            meta = refresh_status(load_meta(tid))
            status = meta.get("status", "running")
        except Exception:
            status = "error"
        if status in _TERMINAL:
            return status
        await asyncio.sleep(poll_s)
        waited += poll_s
    return "timeout"


def _set_group_and_series(tid: str, group_name: str, series_id: str, episode: int,
                          combo_label: str, full_probe_id: str | None = None):
    """给刚创建的集 task 打上分组名 + 系列元信息，便于任务列表聚合展示。"""
    try:
        meta = load_meta(tid)
    except Exception:
        return
    meta["group_name"] = group_name
    meta["series_id"] = series_id
    meta["series_episode"] = episode
    meta["series_combo"] = combo_label
    # 全流程对比各段集任务标记所属 probe_id —— 任务列表据此显示「续跑全流程」按钮
    if full_probe_id:
        meta["full_probe_id"] = full_probe_id
    write_json(meta_path(tid), meta)


# ─────────────────────────────────────────────────────────────────────
# 编排主流程
# ─────────────────────────────────────────────────────────────────────

def _check_component_names(llm, image, video, selection_mode=None, judger=None) -> None:
    """请求里的组件名只能是 configs/components/<类型>/ 下的文件名（可省略 .yaml），否则 400。"""
    from .config import component_file

    for comp_type, names in (("llm", llm), ("image", image), ("video", video)):
        for name in names or []:
            component_file(comp_type, name if str(name).endswith(".yaml") else f"{name}.yaml")
    if selection_mode in ("auto_fixed", "auto_adaptive") and judger:
        component_file("judger", judger)


def create_series(req) -> dict:
    """校验 + 建系列记录 + 启动后台编排任务。返回系列记录。req: SeriesCreateRequest。"""
    _check_component_names(req.llm, req.image, req.video,
                           getattr(req, "selection_mode", None), getattr(req, "judger", None))
    _reuse_series = getattr(req, "reuse_from_series", None)
    if _reuse_series:
        from fastapi import HTTPException
        from .config import is_task_id
        if not is_task_id(_reuse_series):   # 系列 id 与任务 id 同形（uuid 前缀），会拼进 _series/<id>.json
            raise HTTPException(400, f"非法系列 ID: {_reuse_series!r}")
    eps = episodes_for_archive(req.archive)
    if not eps:
        from fastapi import HTTPException
        raise HTTPException(400, f"归档「{req.archive}」下没有剧本")
    if len(eps) < 1:
        from fastapi import HTTPException
        raise HTTPException(400, f"归档「{req.archive}」至少需要 1 集剧本")

    # 截止阶段对系列内每一集生效。普通多集时第 x 集需继承第 x-1 集的已完成人物肖像，
    # 若停在 "llm_text"（肖像之前）后续集无肖像可继承。但对比/独立集模式（复用激活，
    # 或本就停在 llm_text）下各集独立、不做继承，故允许 llm_text；仅在「会做继承」的
    # 普通多集（停在 llm_text 之前的判定 = 非独立）时仍拦截。
    stop = (getattr(req, "stop_after_stage", None) or "").strip() or None
    _cfg_probe = req.model_dump() if hasattr(req, "model_dump") else dict(req)
    if stop == "llm_text" and len(eps) > 1 and not _is_independent(_cfg_probe):
        from fastapi import HTTPException
        raise HTTPException(
            400,
            "多集连续生成的截止阶段不能选「剧本分析后停止（不跑肖像）」：后续集需继承前面已完成的人物肖像。"
            "请改选「角色肖像后停止」及之后的阶段，或使用完整流程。",
        )

    pipeline_type = (getattr(req, "pipeline_type", "shared") or "shared").strip()
    mode = _advanced_mode_of(req)
    duration_aware = bool(getattr(req, "duration_aware_storyboard", False))
    _msd_override = getattr(req, "max_shot_duration_override", None)
    # 短剧批量任务 tier 分桶：开关开启时按 configs/short_drama_duration_tiers.yaml 分桶；
    # 未命中任何 tier 的模型回退按 max(supported_durations) 分桶。
    _tiers = _load_duration_tiers() if bool(getattr(req, "duration_tiering", False)) else None

    # 视频模型对比阶段（reuse_stage=frames、benchmark_dim=video）复用同一份上游分镜/帧，而
    # 不同时长桶（如 10s / 15s）的分镜从分镜设计阶段就不同，无法共用一份前置 → 禁止
    # 同时选跨桶视频模型。全流程对比(full_probe_id)的视频段已在编排层按桶拆分（各桶单桶
    # 视频列表），不在此拦截。
    if (getattr(req, "benchmark_dim", None) == "video"
            and not getattr(req, "full_probe_id", None)
            and _tiers):
        _vbkts = _distinct_video_buckets(req.video, _tiers)
        if len(_vbkts) > 1:
            from fastapi import HTTPException
            raise HTTPException(
                400,
                "视频模型对比阶段不能同时选择跨时长桶的视频模型（如 10s 桶与 15s 桶）："
                "视频模型对比复用同一份上游分镜/帧，而不同时长桶的分镜从分镜设计阶段就不同。"
                "请按时长桶分别发起视频模型对比，或改用「全流程对比」"
                "（会自动按桶从分镜设计阶段分别生成）。",
            )

    _ref_cap_override = getattr(req, "ref_cap_override", None)
    units = _build_units(req.llm, req.image, req.video, pipeline_type, mode, duration_aware,
                         merge_durations=bool(_msd_override), tiers=_tiers,
                         ref_cap_override=_ref_cap_override)
    series_id = uuid.uuid4().hex[:8]
    base_name = (getattr(req, "series_name", "") or "").strip() or req.archive
    # 单段对比（llm/image/video）：命名补上「阶段标签·时长桶」，与全流程对比各段一致
    # （如 示例剧·③视频模型对比·dur15·多集系列）。全流程对比各段的 series_name 已由 _mk_req 预先
    # 拼好（full_probe_id 非空），此处跳过避免重复叠加。
    if not getattr(req, "full_probe_id", None):
        _bench_suffix = _benchmark_name_suffix(getattr(req, "benchmark_dim", None), req.video, _tiers)
        if _bench_suffix:
            base_name = f"{base_name}·{_bench_suffix}"
    group_name = f"{base_name}·多集系列"

    rec = {
        "series_id": series_id,
        "archive": req.archive,
        "group_name": group_name,
        "pipeline_type": pipeline_type,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "status": "running",
        "episode_ids": [s["id"] for s in eps],
        "episode_names": [s.get("script_name") or s["id"] for s in eps],
        # combo 项：{llm, image, videos:[...], shared, video(展示用,兼容旧读法)}
        "combos": [
            {"llm": u["llm"], "image": u["image"], "videos": u["videos"],
             "shared": u["shared"], "video": "+".join(_stem(v) for v in u["videos"])}
            for u in units
        ],
        # runs[combo_label] = [{episode, script_id, task_id, status}, ...]
        "runs": {},
        "config": req.model_dump(),
    }
    _save_series(rec)

    task = asyncio.create_task(_run_series(series_id))
    _RUNNING[series_id] = task
    task.add_done_callback(lambda _t: _RUNNING.pop(series_id, None))
    return rec


# ─────────────────────────────────────────────────────────────────────
# 全流程对比（full-pipeline probe）：自动串联「LLM → 图像 → 视频」三段批量任务
#
# 用户选定 n 种 LLM / n 种 Image / n 种 Video，并指定 1 种固定 LLM + 1 种固定 Image：
#   阶段① LLM 批量任务   ：n 种 LLM ×（固定 Image）×（占位 Video）→ 截止「分镜设计」(llm_text)，
#                      无复用。各 LLM 产出分镜文本供对比。
#   阶段② 图像模型对比   ：（固定 LLM）× n 种 Image ×（占位 Video）→ 复用阶段①「固定 LLM」组合的
#                      分镜(llm_text)，各图像模型重生成参考图；截止阶段 mode-aware
#                      （标准=frames / 高级=characters，与单段图像模型对比一致）。
#   阶段③ 视频模型对比   ：（固定 LLM）×（固定 Image）× n 种 Video → 复用阶段②「固定 Image」组合的
#                      分镜+参考图(frames)，只重跑视频，完整生成。
#
# 每段都用现成的 create_series + reuse 机制实现；三段 **串行**：后一段只复用前一段「固定组合」
# 的产物，因此**放行闸门 = 所依赖的固定组合跑完即可**，不必等整段全绿——某个对比候选失败
# （如 claude 在①段失败）不会阻断②③（它们本就只用固定 LLM/Image 的结果），失败候选仍以
# error 留在本段系列里可单独续跑。编排是本进程内的 asyncio 任务（与系列编排同构，进程重启不
# 自动续跑，与现状一致）。各段会以独立系列/分组出现在任务列表，可用「对比阶段」筛选区分。
# ─────────────────────────────────────────────────────────────────────

FULL_PROBE_DIR = os.path.join(WEB_TASKS_DIR, "_full_probe")
os.makedirs(FULL_PROBE_DIR, exist_ok=True)

# 进行中的全流程对比编排任务句柄（probe_id -> asyncio.Task）
_RUNNING_PROBES: dict[str, asyncio.Task] = {}

# 各阶段共享的生成设置（不含 reuse / stop / 组件 / benchmark 相关字段）
_FULL_PROBE_SHARED_KEYS = (
    "style", "language", "requirement", "export", "generate_report", "keep_shared",
    "concurrency", "adaptive_duration", "duration_aware_storyboard", "max_shot_duration_override",
    "duration_tiering", "ref_cap_override", "key_element_style_aware",
    "composite_grid_enabled", "multi_panel_strategy", "multiref_enabled", "smartref_enabled",
    "ff_lf_mode_enabled", "selection_mode", "judger", "judger_score_threshold",
    "max_judger_iterations", "max_portrait_iterations", "max_frame_iterations",
    "max_video_iterations", "judger_retry_candidates",
    "character_candidate_count", "frame_candidate_count", "video_candidate_count",
)


def _full_probe_path(probe_id: str) -> str:
    return os.path.join(FULL_PROBE_DIR, f"{probe_id}.json")


def load_full_probe(probe_id: str) -> dict | None:
    return read_json(_full_probe_path(probe_id)) or None


def full_probe_existing_models(rec: dict) -> dict:
    """汇总该 full_probe 各阶段「已纳入/已生成」的模型 stems，按类型去重排序。

    供「增补模型对比」前端据此默认勾选——「按当前默认逻辑应勾选、但本 probe 里尚未
    生成」的模型（即默认集合 - 已存在）。各阶段的实际模型在其 series.config 的
    llm/image/video 里。
    """
    stages = (rec or {}).get("stages") or {}
    found = {"llm": set(), "image": set(), "video": set()}
    for st in stages.values():
        sid = (st or {}).get("series_id")
        srec = load_series(sid) if sid else None
        cfg = (srec or {}).get("config") or {}
        for t in ("llm", "image", "video"):
            for m in (cfg.get(t) or []):
                if m:
                    found[t].add(_stem(m))
    return {t: sorted(v) for t, v in found.items()}


def list_full_probes() -> list[dict]:
    out: list[dict] = []
    if not os.path.isdir(FULL_PROBE_DIR):
        return out
    for fn in os.listdir(FULL_PROBE_DIR):
        if fn.endswith(".json"):
            d = read_json(os.path.join(FULL_PROBE_DIR, fn))
            if isinstance(d, dict):
                out.append(d)
    out.sort(key=lambda s: s.get("created_at") or "", reverse=True)
    return out


def _save_full_probe(rec: dict) -> None:
    write_json(_full_probe_path(rec["probe_id"]), rec)


def find_full_probes(archive: str, mode: str | None, strategy: str | None = None) -> list[dict]:
    """按（归档 + 生成模式[ + 宫格子路线]）匹配已有「全流程对比」，供「增补模型对比」挂靠。

    ``mode`` 取 ``_advanced_mode_of`` 的口径：``smartref/multiref/grid/ff_lf`` 或 None(标准)。
    前端可能传 ``""`` / ``"standard"`` 表示标准范式，这里统一归一为 None 再比较。

    ``strategy``：仅 ``mode=="grid"`` 时生效——宫格路线 ``grid2v`` / ``keyframe2v`` 是两条不同的
    生成路线（合成宫格图 vs N 张独立关键帧），帧产物不同，增补必须挂到同一子路线的 probe。
    据 probe ``config.multi_panel_strategy``（缺省视作 ``grid2v``）过滤；strategy 为空则不区分。
    返回候选概要列表（``list_full_probes`` 已按创建时间倒序）。
    """
    archive = (archive or "").strip()
    want = (mode or "").strip().lower()
    want = None if want in ("", "standard") else want
    want_strategy = (strategy or "").strip().lower() or None
    out: list[dict] = []
    for rec in list_full_probes():
        if (rec.get("archive") or "").strip() != archive:
            continue
        cfg = rec.get("config") or {}
        if _advanced_mode_of(cfg) != want:
            continue
        # 宫格模式下按子路线区分（grid2v / keyframe2v）
        if want == "grid" and want_strategy:
            if (cfg.get("multi_panel_strategy") or "grid2v").strip().lower() != want_strategy:
                continue
        out.append({
            "probe_id": rec.get("probe_id"),
            "series_name": rec.get("series_name"),
            "status": rec.get("status"),
            "created_at": rec.get("created_at"),
            "multi_panel_strategy": cfg.get("multi_panel_strategy") if want == "grid" else None,
            "fixed_llm": _stem(rec.get("fixed_llm") or ""),
            "fixed_image": _stem(rec.get("fixed_image") or ""),
            "llm": [_stem(x) for x in (rec.get("llm") or [])],
            "image": [_stem(x) for x in (rec.get("image") or [])],
            "video": [_stem(x) for x in (rec.get("video") or [])],
            "stages": rec.get("stages", {}),
        })
    return out


def _resolve_component(target: str, pool: list[str]) -> str | None:
    """把 stem 或带 .yaml 的组件名归一到 pool 里的真实文件名；不在 pool 中返回 None。"""
    if not target:
        return None
    ts = _stem(target)
    for f in pool:
        if f == target or _stem(f) == ts:
            return f
    return None


def create_full_pipeline_probe(archive: str, series_name: str, cfg: dict) -> dict:
    """校验 + 建全流程对比记录 + 启动后台串联编排。返回 probe 记录。"""
    from fastapi import HTTPException

    llm_list = list(cfg.get("llm") or [])
    image_list = list(cfg.get("image") or [])
    video_list = list(cfg.get("video") or [])
    if not llm_list or not image_list or not video_list:
        raise HTTPException(400, "全流程对比需选择 LLM / Image / Video 组件各至少一项")
    _check_component_names(llm_list, image_list, video_list, cfg.get("selection_mode"), cfg.get("judger"))

    fixed_llm = _resolve_component(cfg.get("fixed_llm") or (llm_list[0] if llm_list else ""), llm_list)
    fixed_image = _resolve_component(cfg.get("fixed_image") or (image_list[0] if image_list else ""), image_list)
    if not fixed_llm:
        raise HTTPException(400, "全流程对比：请指定 1 种固定 LLM（须在所选 LLM 列表中）")
    if not fixed_image:
        raise HTTPException(400, "全流程对比：请指定 1 种固定 Image（须在所选 Image 列表中）")

    eps = episodes_for_archive(archive)
    if not eps:
        raise HTTPException(400, f"归档「{archive}」下没有剧本")

    probe_id = uuid.uuid4().hex[:8]
    rec = {
        "probe_id": probe_id,
        "kind": "full_pipeline_probe",
        "archive": archive,
        "series_name": (series_name or "").strip() or archive,
        "fixed_llm": fixed_llm,
        "fixed_image": fixed_image,
        "llm": llm_list,
        "image": image_list,
        "video": video_list,
        "config": cfg,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "status": "running",
        "stages": {},  # {"llm"/"image"/"video": {"series_id", "status"}}
    }
    _save_full_probe(rec)

    task = asyncio.create_task(_run_full_pipeline_probe(probe_id))
    _RUNNING_PROBES[probe_id] = task
    task.add_done_callback(lambda _t: _RUNNING_PROBES.pop(probe_id, None))
    return rec


def _finish_full_probe(probe_id: str, status: str) -> None:
    rec = load_full_probe(probe_id)
    if not rec:
        return
    rec["status"] = status
    rec["finished_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    _save_full_probe(rec)


async def _run_full_pipeline_probe(probe_id: str) -> None:
    """串联编排：LLM 批量任务 → 图像模型对比 → 视频模型对比，每段复用前段「固定组合」的产物。"""
    from .models import SeriesCreateRequest

    rec = load_full_probe(probe_id)
    if not rec:
        return
    cfg = rec["config"]
    base = {k: cfg[k] for k in _FULL_PROBE_SHARED_KEYS if k in cfg}
    archive = rec["archive"]
    name = rec["series_name"]
    fixed_llm = rec["fixed_llm"]
    fixed_image = rec["fixed_image"]
    llm_list = rec["llm"]
    image_list = rec["image"]
    video_list = rec["video"]
    # 占位视频（阶段①②用它驱动分镜规划/帧图生成）：选「参考图上限(cap)最小」的那个。
    # 原因：keyframe2v/grid2v 的分镜镜头数(internal_cuts)在分镜规划阶段就被收紧到
    # min(9, cap)，且视频生成阶段**不会**对超额 panel 做运行时截断（见
    # script2video_pipeline 注释"已在 storyboard 阶段被强制 2×2"）。全流程对比里分镜只规划
    # 一次后被各视频模型复用，若按高 cap 规划，低 cap 模型复用时
    # 会拿到超过自身上限的 panel → 调用失败。按**最小 cap** 规划可保证所有视频模型都能接收
    # （高 cap 模型少用几张参考图无妨），同时也让各模型拿到完全一致的 panel（更公平）。
    # standard/ff_lf 不受 cap 影响（单帧），multiref bundle 超 cap 会由 LLM 选取裁剪，故此举无害。
    def _probe_ref_cap(v):
        c = _video_caps(v).get("max_reference_images")
        return c if isinstance(c, int) and c > 0 else 10 ** 9
    # grid 模式：统一用低 cap 占位视频规划「可复用 grid 帧」→ 强制 2×2（4 张），
    # 避免占位模型 cap≥9 出 3×3 后、阶段③里 cap<9 模型复用 9 张 panel 超上限被拒（见
    # _grid_frame_placeholder_video 注释）。其它范式（standard/ff_lf/multiref/smartref）保留
    # min-cap：帧=首尾帧/元素图，与宫格无关，且换占位会影响 flf2v 末帧规划，故不动。
    _probe_mode = _advanced_mode_of(cfg)

    def _pick_placeholder(vlist, bucket_key: str | None = None, tiers: list[dict] | None = None):
        """挑选某桶的占位视频模型。

        优先级：
        1) tier YAML 显式配置的 ``placeholder``（如 dur15→minimax_h3 / dur8→veo_3_1）：
           **强制使用**，即使它未在用户所选列表内（占位只驱动分镜/帧规划，下游真实模型复用）。
           其 tier 时长与本桶一致（同 tier），故分镜时长正确。
        2) grid 范式：用 ``_grid_frame_placeholder_video()``（仅当它在该集内，否则 tier 时长会与本桶不符）。
        3) 兜底：取该集内最小 cap —— 保证桶内所有视频模型都能复用占位规划的帧
           （panel 数 = min(9, 桶内最小 cap)）。
        """
        configured = _tier_placeholder_file(bucket_key, tiers) if bucket_key else None
        if configured:
            return configured
        if _probe_mode == "grid":
            gph = _grid_frame_placeholder_video()
            if gph and gph in vlist:
                return gph
        return min(vlist, key=_probe_ref_cap)

    # 图像模型对比截止阶段 mode-aware：凡是「帧图阶段会产出视频参考图」的范式都须停到 frames，
    # 这样①图像模型对比能在帧层面比较图像模型，②阶段③视频模型对比能复用同一份固定帧（受控变量）。
    #   - standard / ff_lf：帧图=首尾帧（first/last_frame.png，图像模型产出）→ frames
    #   - grid2v / keyframe2v（mode="grid"）：帧图=宫格合成图 composite_grid.png / 关键帧
    #     grid_panels（图像模型产出，是 refimg2v 的参考图本体）→ frames
    #       注：分镜按最小 cap 规划（见上），故各视频模型复用同一份 panel、均不超上限。
    #   - multiref / smartref：帧图阶段被跳过，视频参考图=characters 阶段的关键元素图 → characters
    mode = _probe_mode
    stage2_stop = "characters" if mode in ("multiref", "smartref") else "frames"

    def _mk_req(suffix, llm, image, video, stop, reuse=None, pipeline_type="regular", bdim=None):
        # 阶段①②：regular —— 各模型独立组合，组合标签固定为 llm×image×video，便于被下一段
        #   按固定组合定位复用源。
        # 阶段③：shared —— 让 _build_units 按 _video_share_key 把「同 max_reference_images
        #   (cap) + 同范式 + 同时长能力」的视频模型分到一个共享单元，参考图 bundle / 宫格图
        #   只算一遍再 fan-out → 同 cap 组内各视频模型拿到字节一致的参考图（受控变量）。
        #   阶段③是末段、无下游复用，故组合标签可为 llm×image（无需逐视频固定）。
        kwargs = dict(base)
        kwargs.update(
            archive=archive,
            series_name=f"{name}·{suffix}",
            pipeline_type=pipeline_type,
            llm=list(llm),
            image=list(image),
            video=list(video),
            stop_after_stage=stop,
            full_probe_id=probe_id,  # 各段集任务回标所属 probe（任务列表「续跑全流程」联动）
            benchmark_dim=bdim,      # 对比维度：命名只显示变量组件 + 占位/前序标注
        )
        if reuse:
            kwargs.update(reuse_from_series=reuse[0], reuse_from_combo=reuse[1], reuse_stage=reuse[2])
        return SeriesCreateRequest(**kwargs)

    # 单段执行：可续跑。已成功 → 跳过；已存在但未完成 → 续跑该系列；不存在 → 新建。
    # build_req 延迟到确认需要新建时才调用（其 reuse 源依赖上一段刚解析出的 sid）。
    #
    # ``require_combo``（放行闸门）：下游只复用本段「固定组合」(fixed_llm×fixed_image×占位)
    #   的产物，与其它对比候选（如另一个 LLM/Image）无关。因此放行下游的条件是
    #   「**所依赖的固定组合**跑完即可」，而非「整段系列全绿」。这带来两点优化：
    #     1）某对比候选**失败**（如 claude 一阶段失败）不阻断后续图像/视频段；
    #     2）某对比候选**仍在运行**（如 kimi 慢）也不阻塞 —— 固定组合全集成功即**提前放行**
    #        下游，慢候选转入后台继续跑（lingering），由 chain 末尾统一 drain 收尾对账。
    #   失败/滞留的对比候选仍留在本段系列里（任务列表可见、可单独续跑）。
    #   require_combo=None（末段视频模型对比，无下游）时仍等齐整段、按整段系列成功判定。
    async def _ensure_stage_series(key: str, build_req) -> "tuple[str | None, asyncio.Task | None]":
        """确保本段系列在跑：已成功→(sid, None)；续跑/新建→(sid, 后台系列任务)。"""
        cur = load_full_probe(probe_id) or rec
        existing = (cur.get("stages", {}).get(key) or {}).get("series_id")
        sid = None
        if existing and load_series(existing):
            sid = existing
            srec = load_series(sid)
            if (srec or {}).get("status") in _SUCCESS:
                return sid, None  # 该段已完成，直接复用作为下一段的源
            try:
                resume_series(sid)  # 续跑该段未完成集/组合/后续集（含重试失败的对比候选）
            except Exception:
                log.exception("full-probe %s stage %s: resume_series %s failed", probe_id, key, sid)
        if sid is None:
            try:
                srec = create_series(build_req())
            except Exception:
                log.exception("full-probe %s stage %s: create_series failed", probe_id, key)
                cur.setdefault("stages", {})[key] = {"series_id": None, "status": "error"}
                _save_full_probe(cur)
                return None, None
            sid = srec["series_id"]
            cur.setdefault("stages", {})[key] = {"series_id": sid, "status": "running"}
            _save_full_probe(cur)
        return sid, _RUNNING.get(sid)

    def _record_probe_stage(key: str, sid: str, ok: bool) -> None:
        """落盘 probe 阶段记录：status 取当前 series 状态（可能仍 running），released=ok。"""
        st = (load_series(sid) or {}).get("status", "error")
        cur = load_full_probe(probe_id) or rec
        cur.setdefault("stages", {}).setdefault(key, {})["series_id"] = sid
        cur["stages"][key]["status"] = st
        cur["stages"][key]["released_downstream"] = bool(ok)
        _save_full_probe(cur)

    async def _run_stage(key: str, build_req, require_combo: str | None = None) -> "tuple[str | None, bool, asyncio.Task | None]":
        sid, t = await _ensure_stage_series(key, build_req)
        if sid is None:
            return None, False, None
        ok = await _wait_stage_release(sid, t, require_combo)
        _record_probe_stage(key, sid, ok)
        # 提前放行(ok=True)且整段仍在后台跑 → 作为 lingering 交回 chain 统一 drain。
        lingering = t if (ok and t is not None and not t.done()) else None
        return sid, ok, lingering

    async def _drain(bg: "list") -> None:
        """等待提前放行后仍在后台跑的对比候选系列收尾，并回写其 probe 阶段最终状态。

        确保 probe 不会在还有候选在跑时就被标「已完成」；这些候选只是对比项，
        其成败不改变交付链(末段)的判定，但要等它们终止后再让 probe 收尾。
        """
        if not bg:
            return
        await asyncio.gather(*[t for _, _, t in bg], return_exceptions=True)
        for key, sid, _ in bg:
            _record_probe_stage(key, sid, True)  # 已放行，仅刷新最终 status

    # 单桶一条「①LLM → ②图像 → ③视频」链：用占位模型驱动分镜/帧只规划一遍，③再 fan-out。
    # key_prefix 用于多桶时区分各桶的段记录（resume 按段 key 幂等）；suffix 进系列名，
    # 便于在任务列表里区分不同桶。
    async def _run_chain(key_prefix: str, suffix: str, vlist: list[str], placeholder: str) -> bool:
        fixed_combo = _combo_label(fixed_llm, fixed_image, placeholder)
        bg: list = []  # 提前放行后仍在后台跑的对比候选系列：[(key, sid, task), ...]
        # ── 阶段① LLM 批量任务：n LLM × 固定 Image × 占位 Video，截止分镜设计，无复用 ──
        # 放行②的依赖 = 本段固定组合(fixed_llm×fixed_image×占位)，它一跑完即可进图像段；
        # 其它 LLM 候选失败/仍在跑都不阻断（②本就只复用 fixed_llm 的分镜文本）。
        sid1, ok1, lg1 = await _run_stage(
            f"{key_prefix}llm",
            lambda: _mk_req(f"{_BENCHMARK_STAGE_LABEL['llm']}{suffix}", llm_list, [fixed_image], [placeholder], "llm_text", bdim="llm"),
            require_combo=fixed_combo)
        if lg1 is not None:
            bg.append((f"{key_prefix}llm", sid1, lg1))
        if not ok1:
            await _drain(bg)
            return False
        # ── 阶段② 图像模型对比：固定 LLM × n Image × 占位 Video，复用阶段①固定组合的分镜(llm_text) ──
        # 放行③的依赖 = 本段固定组合(fixed_image)；其它 Image 候选失败/仍在跑都不阻断（③只复用
        # fixed_image 的分镜+参考图）。
        sid2, ok2, lg2 = await _run_stage(
            f"{key_prefix}image",
            lambda: _mk_req(f"{_BENCHMARK_STAGE_LABEL['image']}{suffix}", [fixed_llm], image_list, [placeholder],
                            stage2_stop, reuse=(sid1, fixed_combo, "llm_text"), bdim="image"),
            require_combo=fixed_combo)
        if lg2 is not None:
            bg.append((f"{key_prefix}image", sid2, lg2))
        if not ok2:
            await _drain(bg)
            return False
        # ── 阶段③ 视频模型对比：固定 LLM × 固定 Image × n Video，复用阶段②固定组合的分镜+参考图(frames) ──
        # 末段无下游：所有视频模型都是交付物，等齐整段、按整段系列成功判定（require_combo=None）。
        sid3, ok3, _ = await _run_stage(
            f"{key_prefix}video",
            lambda: _mk_req(f"{_BENCHMARK_STAGE_LABEL['video']}{suffix}", [fixed_llm], [fixed_image], vlist,
                            None, reuse=(sid2, fixed_combo, "frames"), pipeline_type="shared", bdim="video"))
        # 等①②提前放行后滞留的对比候选收尾，确保 probe 不提前判「已完成」。
        await _drain(bg)
        return ok3

    # 时长分桶：开启 duration_tiering 且所选视频模型跨越多个时长桶时，10s 桶与 15s 桶的
    # 分镜从设计阶段就不同，必须各自用「本桶占位模型 + 本桶时长」独立跑①②③，互不复用；
    # 单桶（或未开分桶）走原单链行为，记录 key 不带前缀，完全向后兼容。
    _ft_tiers = _load_duration_tiers() if cfg.get("duration_tiering") else []
    _ft_buckets: dict[str, list[str]] = {}
    for _v in video_list:
        _ft_buckets.setdefault(_video_bucket_key(_v, _ft_tiers), []).append(_v)

    if len(_ft_buckets) <= 1:
        _only_key = next(iter(_ft_buckets), None)
        # 单桶也带上 dur 后缀（如 ·dur15），命名与多桶/单段对比完全一致。
        _suffix = f"·{_bucket_display(_only_key)}" if _only_key else ""
        ok = await _run_chain("", _suffix, video_list,
                              _pick_placeholder(video_list, _only_key, _ft_tiers))
        _finish_full_probe(probe_id, "completed" if ok else "partial_error")
        return

    # 多桶：各桶（如 dur8 / dur15）相互独立、无数据依赖 → **并行**跑各桶整链，
    # dur8 不必等 dur15 的 ③视频整段跑完才开始。各桶占位模型优先用 tier YAML 配置
    # （dur15→minimax_h3 / dur8→veo_3_1），否则取自本桶，使①②段分镜时长
    # 与该桶 tier 时长一致。任一桶失败即整体标记 partial_error（其余桶不受影响，仍会跑完）。
    #
    # 并行安全性：_ensure_stage_series / _record_probe_stage 对 probe 记录的「读-改-写」
    # 中间无 await（create_series/resume_series 均同步返回）→ 在 asyncio 单线程下原子执行，
    # 且各桶只写自己的 stage key（tier:dur15:: / tier:dur8::），并行不会相互覆盖，无需锁。
    #
    # API 压力：每个视频/图像/LLM 生成器自身已有 RateLimiter + 并发信号量约束单模型并发；
    # 多桶并行会把瞬时并发按桶数放大。可用 cfg.max_parallel_tiers 限制「同时并行的桶数」
    # （设 1 即退回逐桶串行）；不配则全部并行。
    _max_par_raw = cfg.get("max_parallel_tiers")
    try:
        _max_par = int(_max_par_raw) if _max_par_raw is not None else 0
    except (TypeError, ValueError):
        _max_par = 0
    _tier_sem = asyncio.Semaphore(_max_par) if _max_par > 0 else None

    async def _run_bucket(bkey: str, bvids: list) -> bool:
        _ph = _pick_placeholder(bvids, bkey, _ft_tiers)
        if _tier_sem is not None:
            async with _tier_sem:
                return await _run_chain(f"{bkey}::", f"·{_bucket_display(bkey)}", bvids, _ph)
        return await _run_chain(f"{bkey}::", f"·{_bucket_display(bkey)}", bvids, _ph)

    _bucket_items = list(_ft_buckets.items())
    _results = await asyncio.gather(
        *[_run_bucket(_bkey, _bvids) for _bkey, _bvids in _bucket_items],
        return_exceptions=True,
    )
    all_ok = True
    for (_bkey, _bvids), _r in zip(_bucket_items, _results):
        if isinstance(_r, Exception):
            log.exception("full-probe %s 桶 %s 整链异常: %r", probe_id, _bkey, _r)
            all_ok = False
        else:
            all_ok = all_ok and bool(_r)
    _finish_full_probe(probe_id, "completed" if all_ok else "partial_error")


def resume_full_pipeline_probe(probe_id: str) -> dict:
    """续跑整条全流程对比：复用已完成的段，续跑未完成的段，补建因中断/失败而从未创建的后续段。

    幂等：``_run_full_pipeline_probe`` 会逐段判断（已成功→跳过并作下一段源 / 已存在未完成→
    续跑该段系列 / 未创建→新建）。适用于某段失败后修好、或进程重启后接力把三段跑完。
    """
    rec = load_full_probe(probe_id)
    if not rec:
        raise KeyError(f"全流程对比不存在: {probe_id}")

    running = _RUNNING_PROBES.get(probe_id)
    if running is not None and not running.done():
        return rec  # 已在编排中，无需重复启动

    rec["status"] = "running"
    rec.pop("finished_at", None)
    _save_full_probe(rec)

    task = asyncio.create_task(_run_full_pipeline_probe(probe_id))
    _RUNNING_PROBES[probe_id] = task
    task.add_done_callback(lambda _t: _RUNNING_PROBES.pop(probe_id, None))
    return rec


# ─────────────────────────────────────────────────────────────────────
# 增补模型对比（augment）：把新模型按类型并入已有 full_probe 的对应阶段
#
# 「完全并列第一批」靠复用同一上游源实现：
#   - 增补 LLM   → 并入阶段① LLM 对比系列（变量=LLM，固定 Image/占位 Video 与第一批一致）。
#   - 增补 Image → 并入阶段② 图像模型对比系列（复用①固定 LLM 的 llm_text，与第一批同源）。
#   - 增补 Video → 并入阶段③ 视频模型对比系列（复用②固定 Image 的 frames，与第一批同源）。
# 阶段系列已存在 → add_series_combo 追加新组合续跑（继承该系列的 reuse 源）；
# 阶段缺失（少见：该桶/阶段第一批未建成）→ 用 probe 固定上游新建该阶段（仅 image/video，
# 其紧邻上游阶段须存在），llm 阶段缺失或上游缺失则跳过并给出原因。
# ─────────────────────────────────────────────────────────────────────

def _probe_bucket_prefixes(stages: dict) -> set[str]:
    """从 probe.stages 的 key 反推「时长桶前缀」集合。

    单桶 probe 的 key 为 ``llm/image/video`` → 前缀 ``""``；多桶 probe 的 key 形如
    ``{bkey}::{stage_type}`` → 前缀 ``{bkey}::``。同一桶的 ①②③ 共用一个前缀。
    """
    pres: set[str] = set()
    for k in (stages or {}).keys():
        for st in ("llm", "image", "video"):
            if k == st:
                pres.add("")
                break
            if k.endswith(f"::{st}"):
                pres.add(k[:-len(st)])
                break
    return pres


def _augment_create_missing(rec: dict, stage_type: str, key: str,
                            models: list[str], tiers: list[dict] | None) -> str | None:
    """阶段缺失时新建该阶段系列并复用 probe 固定上游。仅支持 image/video（其紧邻上游须存在）。

    返回新建系列的 series_id；无法新建（上游缺失 / llm 阶段 / 无占位）时返回 None。
    """
    if stage_type not in ("image", "video"):
        return None
    prefix = key[:-len(stage_type)]  # "" 或 "{bkey}::"
    prior_type = "llm" if stage_type == "image" else "image"
    stages = rec.get("stages") or {}
    prior_sid = (stages.get(f"{prefix}{prior_type}") or {}).get("series_id")
    prior_rec = load_series(prior_sid) if prior_sid else None
    if not prior_rec:
        return None
    placeholder = ((prior_rec.get("config") or {}).get("video") or [None])[0]
    fixed_llm = rec.get("fixed_llm")
    fixed_image = rec.get("fixed_image")
    if not (placeholder and fixed_llm and fixed_image):
        return None

    fixed_combo = _combo_label(fixed_llm, fixed_image, [placeholder])
    cfg = rec.get("config") or {}
    base = {k: cfg[k] for k in _FULL_PROBE_SHARED_KEYS if k in cfg}
    mode = _advanced_mode_of(cfg)

    from .models import SeriesCreateRequest
    kwargs = dict(base)
    kwargs.update(
        archive=rec["archive"],
        full_probe_id=rec["probe_id"],
    )
    if stage_type == "image":
        kwargs.update(
            series_name=f'{rec["series_name"]}·{_BENCHMARK_STAGE_LABEL["image"]}',
            pipeline_type="regular",
            llm=[fixed_llm], image=list(models), video=[placeholder],
            stop_after_stage=("characters" if mode in ("multiref", "smartref") else "frames"),
            benchmark_dim="image",
            reuse_from_series=prior_sid, reuse_from_combo=fixed_combo, reuse_stage="llm_text",
        )
    else:  # video
        kwargs.update(
            series_name=f'{rec["series_name"]}·{_BENCHMARK_STAGE_LABEL["video"]}',
            pipeline_type="shared",
            llm=[fixed_llm], image=[fixed_image], video=list(models),
            stop_after_stage=None,
            benchmark_dim="video",
            reuse_from_series=prior_sid, reuse_from_combo=fixed_combo, reuse_stage="frames",
        )
    srec = create_series(SeriesCreateRequest(**kwargs))
    sid = srec["series_id"]
    stages.setdefault(key, {})
    stages[key]["series_id"] = sid
    stages[key]["status"] = "running"
    return sid


def augment_full_probe(probe_id: str, models: dict) -> dict:
    """把增补模型按类型并入已有 full_probe 的对应阶段。

    ``models = {"llm": [...], "image": [...], "video": [...]}``（组件文件名）。
    返回 ``{"probe_id", "results": [{type, model, action, ...}]}``；
    ``action`` ∈ ``merged``（已并入续跑）/ ``exists``（已存在去重）/ ``created``（新建阶段）/ ``skip``。
    """
    rec = load_full_probe(probe_id)
    if not rec:
        raise KeyError(f"全流程对比不存在: {probe_id}")

    cfg = rec.get("config") or {}
    tiers = _load_duration_tiers() if cfg.get("duration_tiering") else []
    stages = rec.get("stages") or {}
    results: list[dict] = []

    # 路由：把每个增补模型映射到目标阶段 key。各桶（前缀）独立成链 ①→②→③。
    #   - llm/image：进各桶对应阶段（阶段可缺失，留待 create-missing）。
    #   - video：进「与其时长桶一致」的视频阶段；找不到则跳过（新桶无上游可复用）。
    # routes: list[(stage_key, stage_type, model)]
    prefixes = _probe_bucket_prefixes(stages) or {""}
    routes: list[tuple[str, str, str]] = []

    for m in (models.get("llm") or []):
        for pre in prefixes:
            routes.append((f"{pre}llm", "llm", m))

    for m in (models.get("image") or []):
        for pre in prefixes:
            routes.append((f"{pre}image", "image", m))

    for m in (models.get("video") or []):
        bkey = _video_bucket_key(m, tiers)
        matched = None
        for pre in prefixes:
            k = f"{pre}video"
            sid = (stages.get(k) or {}).get("series_id")
            srec = load_series(sid) if sid else None
            svids = (srec.get("config") or {}).get("video") if srec else None
            if svids and _video_bucket_key(svids[0], tiers) == bkey:
                matched = k
                break
        if matched is None:
            results.append({"type": "video", "model": _stem(m), "action": "skip",
                            "reason": f"增补视频模型属新时长桶({_bucket_display(bkey)})，"
                                      "第一批无对应桶的上游产物，请改用「全流程对比」为该桶生成"})
            continue
        routes.append((matched, "video", m))

    # 按目标 key 分组：存在则逐个并入；缺失则用该 key 全部模型一次性新建阶段。
    from collections import defaultdict
    by_key: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for k, st, m in routes:
        by_key[k].append((st, m))

    for k, items in by_key.items():
        stage_type = items[0][0]
        sid = (stages.get(k) or {}).get("series_id")
        if sid and load_series(sid):
            scfg = (load_series(sid) or {}).get("config") or {}
            for st, m in items:
                llm_c = m if st == "llm" else (scfg.get("llm") or [None])[0]
                img_c = m if st == "image" else (scfg.get("image") or [None])[0]
                vid_c = m if st == "video" else (scfg.get("video") or [None])[0]
                if not (llm_c and img_c and vid_c):
                    results.append({"type": st, "model": _stem(m), "action": "skip",
                                    "reason": f"无法解析阶段 {k} 的固定组件"})
                    continue
                r = add_series_combo(sid, llm_c, img_c, vid_c)
                results.append({"type": st, "model": _stem(m),
                                "action": "merged" if r["added"] else "exists",
                                "series_id": sid, "combo_label": r["combo_label"]})
        else:
            new_sid = _augment_create_missing(rec, stage_type, k, [m for _st, m in items], tiers)
            if new_sid:
                for st, m in items:
                    results.append({"type": st, "model": _stem(m), "action": "created",
                                    "series_id": new_sid})
            else:
                for st, m in items:
                    results.append({"type": st, "model": _stem(m), "action": "skip",
                                    "reason": f"阶段 {k} 缺失且无法复用上游新建"})

    rec.setdefault("augments", []).append({
        "at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "models": {t: [_stem(x) for x in (models.get(t) or [])] for t in ("llm", "image", "video")},
        "results": results,
    })
    if any(r["action"] in ("merged", "created") for r in results):
        rec["status"] = "running"
        rec.pop("finished_at", None)
    _save_full_probe(rec)
    return {"probe_id": probe_id, "results": results}


def _series_concurrency(cfg: dict) -> int | None:
    """整体并发数：兼容旧字段 episode_video_parallel。None=不设上限（保持原行为）。"""
    v = cfg.get("concurrency")
    if v is None:
        v = cfg.get("episode_video_parallel")
    try:
        v = int(v)
    except (TypeError, ValueError):
        return None
    return v if v >= 1 else None


async def _run_series(series_id: str) -> None:
    """编排一个系列：各「执行单元」之间 **并行**（受整体并发数上限约束），
    每个单元内部各集 **串行**。

    集与集串行是硬约束（第 x 集继承第 x-1 集的已完成产物）；不同单元是相互独立的
    系列，彼此无依赖，因此并发执行以缩短总时长。整体并发数 ``concurrency`` 限制同时
    在跑的执行单元数（None=不设上限，保持原行为）。
    """
    rec = load_series(series_id)
    if not rec:
        return
    cfg = rec["config"]
    eps = episodes_for_archive(cfg["archive"])
    units = [_combo_from_rec(c) for c in rec["combos"]]
    group_name = rec["group_name"]

    conc = _series_concurrency(cfg)
    sem = asyncio.Semaphore(conc) if conc else None

    async def _run_unit(llm_f, img_f, videos, shared):
        # 整体并发数：限制同时在跑的执行单元数（None=不限）。持有信号量贯穿该单元
        # 全程（其内部各集串行），从而把"不同 LLM/Image/视频组合"的并发卡在上限内。
        if sem is None:
            return await _run_combo(series_id, cfg, eps, llm_f, img_f, videos, group_name, shared)
        async with sem:
            return await _run_combo(series_id, cfg, eps, llm_f, img_f, videos, group_name, shared)

    # 每个执行单元一条并行的协程；单元内部各集串行
    results = await asyncio.gather(*[
        _run_unit(llm_f, img_f, videos, shared)
        for (llm_f, img_f, videos, shared) in units
    ], return_exceptions=True)

    overall_ok = all(r is True for r in results)
    rec = load_series(series_id) or rec
    rec["status"] = "completed" if overall_ok else "partial_error"
    rec["finished_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    _save_series(rec)


def delete_series(series_id: str) -> bool:
    """删除系列记录文件（不影响任务本身）。返回是否删除成功。"""
    _RUNNING.pop(series_id, None)
    p = _series_path(series_id)
    if os.path.exists(p):
        try:
            os.remove(p)
        except OSError:
            return False
    return True


def cleanup_series_if_empty(series_id: str) -> bool:
    """若系列下所有任务都已删除（meta 不存在，或 status == "deleted"），
    则连同删除系列记录。返回是否删除了系列记录。

    在单个任务被软删/永久删之后调用：把"任务全删的系列"一并清掉，避免对比等处
    的「源系列」下拉里残留指向已删任务的空系列。
    """
    rec = load_series(series_id)
    if not rec:
        return False
    # 仍在编排中（可能正在补提交后续集）→ 不清理
    t = _RUNNING.get(series_id)
    if t is not None and not t.done():
        return False
    tids: list[str] = []
    for entries in (rec.get("runs", {}) or {}).values():
        for e in entries:
            tid = e.get("task_id")
            if tid:
                tids.append(tid)
    for tid in tids:
        mp = meta_path(tid)
        if not os.path.exists(mp):
            continue  # 永久删除 → meta 已不存在，视为已删
        meta = read_json(mp) or {}
        if meta.get("status") != "deleted":
            return False  # 仍有存活任务 → 保留系列
    # 全部任务已删/已消失（含 runs 为空的情况）
    return delete_series(series_id)


def resume_series(series_id: str) -> dict:
    """续跑整条系列：复用各组合已完成集，续跑失败/未完成集，并补提交因中断而
    从未创建的后续集。

    复用与 ``create_series`` 相同的 ``_run_series`` 编排：改造后的 ``_run_combo``
    会逐集判断（已完成→跳过纳入继承链 / 有 task 未完成→断点续跑 / 无 task→新建），
    因此续跑天然能在修复失败集后继续生成后续集（修复 Bug2：失败集阻断后续集）。
    """
    rec = load_series(series_id)
    if not rec:
        raise KeyError(f"系列不存在: {series_id}")

    running = _RUNNING.get(series_id)
    if running is not None and not running.done():
        # 已在编排中，无需重复启动
        return rec

    rec["status"] = "running"
    rec.pop("finished_at", None)
    _save_series(rec)

    task = asyncio.create_task(_run_series(series_id))
    _RUNNING[series_id] = task
    task.add_done_callback(lambda _t: _RUNNING.pop(series_id, None))
    return rec


def autoresume_inflight_series() -> list[str]:
    """web 启动时调用：扫描所有 status=="running" 但本进程无对应编排任务的系列，
    自动续跑，返回被恢复的 series_id 列表。

    背景（修复根因）：系列编排是 web 进程内的内存态 asyncio 任务（句柄在 ``_RUNNING``），
    进程一旦重启即永久丢失；而各集 pipeline 是独立子进程会继续跑完。重启后没人推进
    后续集 → 之前需手动调 resume。本函数在启动时自动补上：复用 ``resume_series`` 的
    幂等编排（已完成集跳过、仍存活集绑定 pid 等待、未完成集断点续跑、未创建集补提交）。

    必须在事件循环内调用（``resume_series`` 会 ``asyncio.create_task``）。
    """
    resumed: list[str] = []
    for rec in list_series():
        sid = rec.get("series_id")
        if not sid or rec.get("status") != "running":
            continue
        t = _RUNNING.get(sid)
        if t is not None and not t.done():
            continue  # 本进程已在编排（理论上启动时不会发生，保险起见）
        try:
            resume_series(sid)
            resumed.append(sid)
        except Exception:
            log.exception("autoresume series %s failed", sid)
    return resumed


def resume_series_combo(series_id: str, combo_label: str) -> dict:
    """只续跑系列里某一个模型组合（不影响其它组合）。

    复用改造后的 ``_run_combo``：续跑该组合失败/未完成集、补跑因中断而从未创建的
    后续集，已完成集直接跳过。适用于「只想把当前任务所属组合接着跑完」的场景。
    """
    rec = load_series(series_id)
    if not rec:
        raise KeyError(f"系列不存在: {series_id}")

    match = None
    for c in rec.get("combos", []):
        _l, _i, _v, _s = _combo_from_rec(c)
        if _combo_label(_l, _i, _v) == combo_label:
            match = c
            break
    if match is None:
        raise ValueError(f"系列 {series_id} 不存在组合: {combo_label}")

    key = f"{series_id}::{combo_label}"
    running = _RUNNING.get(key)
    if running is not None and not running.done():
        return rec

    rec["status"] = "running"
    rec.pop("finished_at", None)
    _save_series(rec)

    task = asyncio.create_task(_run_single_combo(series_id, match, combo_label))

    def _on_done(_t):
        _RUNNING.pop(key, None)
        _recompute_series_status(series_id)

    _RUNNING[key] = task
    task.add_done_callback(_on_done)
    return rec


def add_series_combo(series_id: str, llm_f: str, img_f: str, video_f: str) -> dict:
    """给已有系列追加一个新模型组合并立即续跑该组合（其它组合不受影响）。

    「增补模型对比」核心：新组合自动继承该系列 ``config`` 的复用源
    （``reuse_from_series/combo/stage``），在 ``_submit_episode`` 里命中 ``_reuse_active``
    后与第一批模型复用**同一份上游产物** → prompt 字节级一致、与第一批完全并列。

    返回 ``{"added", "combo_label", "series_id"}``；该组合已存在则 ``added=False``（去重）。
    """
    rec = load_series(series_id)
    if not rec:
        raise KeyError(f"系列不存在: {series_id}")

    label = _combo_label(llm_f, img_f, [video_f])
    for c in rec.get("combos", []):
        _l, _i, _v, _s = _combo_from_rec(c)
        if _combo_label(_l, _i, _v) == label:
            return {"added": False, "combo_label": label, "series_id": series_id}

    new_combo = {
        "llm": llm_f, "image": img_f, "videos": [video_f],
        "shared": False, "video": _stem(video_f),
    }
    rec.setdefault("combos", []).append(new_combo)
    rec["status"] = "running"
    rec.pop("finished_at", None)
    _save_series(rec)

    key = f"{series_id}::{label}"
    running = _RUNNING.get(key)
    if running is not None and not running.done():
        return {"added": True, "combo_label": label, "series_id": series_id}

    task = asyncio.create_task(_run_single_combo(series_id, new_combo, label))

    def _on_done(_t):
        _RUNNING.pop(key, None)
        _recompute_series_status(series_id)

    _RUNNING[key] = task
    task.add_done_callback(_on_done)
    return {"added": True, "combo_label": label, "series_id": series_id}


async def _run_single_combo(series_id: str, combo: dict, combo_label: str) -> bool:
    """续跑单个模型组合（供 resume_series_combo 调度）。"""
    rec = load_series(series_id)
    if not rec:
        return False
    cfg = rec["config"]
    eps = episodes_for_archive(cfg["archive"])
    group_name = rec["group_name"]
    _l, _i, _v, _s = _combo_from_rec(combo)
    try:
        return await _run_combo(
            series_id, cfg, eps,
            _l, _i, _v, group_name, _s,
        )
    except Exception:
        log.exception("series %s combo %s resume failed", series_id, combo_label)
        return False


def _recompute_series_status(series_id: str) -> None:
    """按各组合 runs 重新评估系列总状态。

    仅在该系列已无任何编排任务在跑（整系列续跑 / 其它组合续跑）时才落定终态，
    避免并发收尾时互相覆盖状态。
    """
    for k, t in list(_RUNNING.items()):
        if (k == series_id or k.startswith(f"{series_id}::")) and not t.done():
            return
    rec = load_series(series_id)
    if not rec:
        return
    runs = rec.get("runs", {})
    expected = len(rec.get("episode_ids", []))
    all_ok = True
    for c in rec.get("combos", []):
        _l, _i, _v, _s = _combo_from_rec(c)
        label = _combo_label(_l, _i, _v)
        entries = runs.get(label, []) or []
        done = sum(1 for e in entries if e.get("status") in _SUCCESS)
        if done < expected:
            all_ok = False
            break
    rec = load_series(series_id) or rec
    rec["status"] = "completed" if all_ok else "partial_error"
    rec["finished_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    _save_series(rec)


def _find_run_entry(series_id: str, combo_label: str, episode_no: int) -> dict | None:
    """从系列记录里取某组合某集已有的 run_entry（续跑时复用其 task_id）。"""
    rec = load_series(series_id)
    if not rec:
        return None
    for e in rec.get("runs", {}).get(combo_label, []) or []:
        if e.get("episode") == episode_no:
            return e
    return None


def _combo_succeeded(series_id: str, combo_label: str) -> bool:
    """某系列里指定模型组合是否「所有集都已成功」。

    供全流程对比的放行闸门使用：下游只复用本段「固定组合」的产物，故该固定组合各集
    全部成功即可放行下游，不必等整段系列（含其它对比候选）全绿。
    """
    rec = load_series(series_id)
    if not rec:
        return False
    expected = len(rec.get("episode_ids", []) or [])
    if expected <= 0:
        return False
    entries = (rec.get("runs", {}) or {}).get(combo_label, []) or []
    done = sum(1 for e in entries if e.get("status") in _SUCCESS)
    return done >= expected


def _combo_release_ready(series_id: str, combo_label: str) -> bool:
    """下游放行的「产物级」就绪判定：固定组合各集不仅 run-entry 成功，且其复用产物
    （已完成子任务，含 characters.json）现在已能在磁盘上解析出来。

    修复竞态根因：原放行闸门只看 series 记录里的 run-entry 状态（``_combo_succeeded``），
    但「run-entry 标成功」与「产物落盘且可被 ``_resolve_finished_candidate`` 解析」之间存在
    时间窗（甚至跨续跑/重启很久）。下游一旦在此窗口内被放行，``_submit_episode`` 去解析复用
    源会抛 “复用源第 N 集尚未完成（缺产物）” 而硬失败（``task_id=None``，前端无卡片、且因
    其它问题不会自愈）。这里要求每集都能解析出已完成候选后才放行，从源头消除该竞态——
    源若尚未真正就绪，闸门会继续等待而非提前放行。
    """
    if not _combo_succeeded(series_id, combo_label):
        return False
    rec = load_series(series_id)
    if not rec:
        return False
    entries = (rec.get("runs", {}) or {}).get(combo_label, []) or []
    for e in entries:
        if e.get("status") not in _SUCCESS:
            continue
        tid = e.get("task_id")
        if not tid or _resolve_finished_candidate(tid) is None:
            return False
    return True


# 全流程对比放行下游的轮询间隔（秒）：runs 每集完成即落盘，故可增量探测固定组合就绪。
_RELEASE_POLL_SEC = 5.0


async def _wait_stage_release(sid: str, t, require_combo: str | None,
                             poll_sec: float = _RELEASE_POLL_SEC) -> bool:
    """等到可放行下游为止（供全流程对比各段使用）。

    - ``require_combo=None``（末段，无下游）：await 整段系列，按整段成功判定（语义不变）。
    - 否则：**固定组合一旦全集成功即提前放行**（返回 True），不等本段其它仍在运行的
      对比候选（如慢的 kimi）；若整段先结束而固定组合仍未成功，则按
      ``(整段成功 or 固定组合成功)`` 兜底判定。

    ``t`` 为本段系列的后台编排任务（``_RUNNING[sid]``）；为 None 表示该段已完成。
    用 ``asyncio.wait`` 而非 ``await t`` 来等，既能在整段结束时醒来，也能定时
    （``poll_sec``）醒来复查固定组合是否已就绪，且不消费 ``t``（其 done_callback 仍正常触发）。
    """
    if require_combo is None:
        if t is not None:
            try:
                await t
            except Exception:
                log.exception("series %s raised while awaiting", sid)
        return (load_series(sid) or {}).get("status", "error") in _SUCCESS
    while True:
        if _combo_release_ready(sid, require_combo):
            return True  # 提前放行：固定组合已就绪且复用产物可解析，无需等其它候选
        if t is None or t.done():
            # 整段已结束：仅当固定组合产物可解析时才放行（避免放行后下游因缺产物硬失败）。
            return _combo_release_ready(sid, require_combo)
        await asyncio.wait({t}, timeout=poll_sec)


def _alive_running_pid(tid: str) -> int | None:
    """若该集 task 进程仍存活且处于 running，返回其 pid；否则 None。

    用于 web 重启后的自动续跑：上一进程被杀时，正在跑的某集子进程是 detach 的、会
    继续跑完。此时不应重跑该集（launch_resume 会因其 running 而拒绝），而应直接绑定
    其现有 pid 等它跑完，再推进后续集。
    """
    try:
        meta = load_meta(tid)
    except Exception:
        return None
    pid = meta.get("pid")
    if pid and is_alive(pid) and meta.get("status") == "running":
        return pid
    return None


def _resume_single_task(tid: str) -> int | None:
    """触发单集 task 断点续跑（非阻塞）。返回新进程 pid（供 _wait_terminal 绑定
    等待）；失败返回 None。"""
    try:
        from .task_runner import launch_resume
        meta = load_meta(tid)
        updated = launch_resume(meta, clean=False)
        return updated.get("pid")
    except Exception as e:
        log.warning("series: resume single task %s failed: %s", tid, e)
        return None


async def _run_combo(series_id: str, cfg: dict, eps: list[dict],
                     llm_f: str, img_f: str, video_list, group_name: str,
                     shared: bool = False) -> bool:
    """跑一个执行单元的完整系列（各集串行）。返回该系列是否全部成功。

    video_list：该单元包含的视频模型列表。``shared=True`` 且 len>1 时，每集提交一个
    携带全部视频模型的共享任务（前置阶段只跑一遍，再 fan-out 到各视频模型）；否则
    每集是单视频模型的常规任务（笛卡尔积）。

    同时支持首跑与续跑：续跑时按系列记录里已有的 run_entry 复用 task —
    已成功集直接纳入继承链跳过；失败/未完成集断点续跑；从未创建的后续集新建提交。
    """
    if isinstance(video_list, str):
        video_list = [video_list]
    combo_label = _combo_label(llm_f, img_f, video_list)

    # 独立集模式（对比/复用/停在 llm_text）：各集互不继承，无需为后续集解析继承候选。
    independent = _is_independent(cfg)

    # 截止阶段（对每集生效）。停在 videos 之前时，本集不会产出视频，续跑/跳过判定
    # 不应再以"缺视频"为由判为需补跑。
    stop = (cfg.get("stop_after_stage") or "").strip() or None
    expects_video = stop is None or stop == "videos"

    # 已完成各集的候选信息（按集顺序），供后续集继承
    prior: list[dict] = []  # [{candidate_id, working_dir, task_name}, ...]

    # 组合整体是否全集成功。独立集放行后的 partial_error 集不中断后续集，但会把本标志
    # 置 False —— 使系列/全流程对比段最终判为 partial_error（而非 completed），从而仍可被
    # 「续跑系列 / 续跑全流程」再次续跑那些 partial_error 集（completed 段会被跳过、无法重试）。
    combo_ok = True

    last_idx = len(eps) - 1
    for epi, script in enumerate(eps):
        episode_no = epi + 1
        existing = _find_run_entry(series_id, combo_label, episode_no)
        existing_tid = (existing or {}).get("task_id")

        # ── 已完成集：直接复用产物纳入继承链，跳过重跑 ──
        # 注意：状态为 partial_success（含失败 shot 但拼出了可用视频）的集也会被
        # _resolve_finished_candidate 判为"已完成候选"。续跑组合时若直接跳过，失败/
        # 缺失的视频永远补不上，因此这里额外检测该集是否仍有失败/缺失视频 —— 有则
        # 不跳过，落到下方 existing_tid 分支断点续跑补齐。
        if existing_tid:
            cand = _resolve_finished_candidate(existing_tid)
            _needs_rerun = (
                _task_needs_video_rerun(existing_tid) if shared
                else (cand is not None and _subtask_needs_video_rerun(cand["working_dir"]))
            )
            if cand is not None and not (expects_video and _needs_rerun):
                entry = dict(existing or {})
                entry["episode"] = episode_no
                entry["task_id"] = existing_tid
                entry["status"] = existing.get("status") if existing.get("status") in _SUCCESS else "completed"
                _update_run(series_id, combo_label, episode_no, entry)
                prior.append(cand)
                continue

        run_entry = {
            "episode": episode_no,
            "script_id": script["id"],
            "script_name": script.get("script_name") or script["id"],
            "task_id": existing_tid,
            "status": "running",
        }
        _update_run(series_id, combo_label, episode_no, run_entry)

        resumed_pid: int | None = None
        try:
            if existing_tid:
                # 该集可能存在两种「未完成」情形：
                #   (a) 进程仍存活（web 重启后遗留的孤儿子进程）→ 不能重跑（launch_resume
                #       会因其仍 running 而拒绝），直接绑定其 pid 等它自然跑完即可；
                #   (b) 进程已退出但产物未完成 → 断点续跑（沿用首跑写盘的继承 manifest）。
                alive_pid = _alive_running_pid(existing_tid)
                if alive_pid is not None:
                    resumed_pid = alive_pid
                else:
                    resumed_pid = _resume_single_task(existing_tid)
                    if resumed_pid is None:
                        raise RuntimeError("无法启动断点续跑")
                tid = existing_tid
            else:
                # 全新一集 → 提交（此时 prior 已含前面所有成功集，含刚续跑成功的集）
                tid = await _submit_episode(
                    cfg, script, llm_f, img_f, video_list, combo_label,
                    prior, series_id, episode_no, group_name,
                )
        except Exception as e:
            log.exception("series %s combo %s ep%d submit/resume failed", series_id, combo_label, episode_no)
            run_entry["status"] = "error"
            run_entry["error"] = f"{type(e).__name__}: {e}"
            _update_run(series_id, combo_label, episode_no, run_entry)
            return False

        run_entry["task_id"] = tid
        _update_run(series_id, combo_label, episode_no, run_entry)

        # 绑定续跑进程 pid 等待：进程存活期间一律视为运行中，杜绝读到旧终态提前推进
        status = await _wait_terminal(tid, expect_pid=resumed_pid)
        run_entry["status"] = status
        _update_run(series_id, combo_label, episode_no, run_entry)

        if status not in _SUCCESS:
            # 是否放行后续集（保留本集失败状态，但不中断系列）：
            #   1) 独立集（视频模型对比等：reuse_stage∈{characters,frames,videos}）——各集在产物
            #      上互不依赖（EP_x 复用的是源系列对应集、而非前序集），故某集 partial_error
            #      不应连累后续集，直接放行继续提交/续跑后续集。
            #   2) 普通多集（逐集继承肖像）——后续集依赖本集产物，仅当 partial_error 且所有
            #      视频失败都是内容审核（提示词敏感）导致时才放行；其它失败（API 不可用、
            #      共享阶段失败等）仍按原逻辑中断系列。
            _independent_partial = independent and status == "partial_error"
            _moderation_partial = status == "partial_error" and _episode_failures_all_moderation(tid)
            if _independent_partial or _moderation_partial:
                # 纯内容审核失败：保留原"不计入失败"语义（重试无益，段判 completed）。
                # 独立集非审核 partial_error：放行后续集，但把组合标志置 False → 段判
                # partial_error，可被再次续跑修复（completed 段会被 _ensure_stage_series 跳过）。
                if _independent_partial and not _moderation_partial:
                    combo_ok = False
                log.warning(
                    "series %s combo %s ep%d: %s(已保留失败状态)，继续后续集",
                    series_id, combo_label, episode_no,
                    "独立集 partial_error" if _independent_partial and not _moderation_partial else "仅内容审核失败",
                )
            else:
                log.warning("series %s combo %s ep%d ended with %s — stopping this series",
                            series_id, combo_label, episode_no, status)
                return False

        # 独立集：各集互不继承，本集成功即可，无需解析继承候选。
        if independent:
            continue

        cand = _resolve_finished_candidate(tid)
        if cand is None:
            # 末集没有后续集需要继承本集产物：定位不到候选（如停在 llm_text 未落
            # characters.json）也不算失败，本集已成功即可。仅当还有后续集时才报错。
            if epi < last_idx:
                log.warning("series %s combo %s ep%d: no finished candidate, stopping",
                            series_id, combo_label, episode_no)
                run_entry["status"] = "error"
                run_entry["error"] = "未能定位已完成子任务（缺 characters.json）"
                _update_run(series_id, combo_label, episode_no, run_entry)
                return False
            continue
        prior.append(cand)

    return combo_ok


async def _submit_episode(cfg: dict, script: dict, llm_f: str, img_f: str, video_list,
                          combo_label: str, prior: list[dict], series_id: str,
                          episode_no: int, group_name: str) -> str:
    """构造 TaskSubmitRequest 并复用 api_submit_task 创建并启动一集任务，返回 task_id。

    video_list 含多个视频模型时（共享单元），提交 pipeline_type="shared" 且带全部视频
    模型 → shared_batch 走 split_point="llm_image"，前置阶段只跑一遍并 fan-out
    到各视频模型分支。单视频时等价于原行为。
    """
    from .models import TaskSubmitRequest
    from .routes.tasks import api_submit_task

    if isinstance(video_list, str):
        video_list = [video_list]

    # 任务名需全局唯一（api_submit_task 会校验同名）。
    # 命名格式：{系列名}·EP{集号}·{风格+台词语言}·{series_id}，例如「示例剧·EP3·真人英文·1a2b3c4d」。
    #   - 不展示模型组合（gpt_5_5×… 这类信息保存在 meta 的 combo_label 字段，命名里不再冗余）
    #   - 不再拼 script_label（剧本名常含 epN，会与 EP{集号} 重复）
    #   - 改为携带「风格+台词语言」短标签，便于一眼区分真人/动漫、中文/英文
    series_base = (cfg.get("series_name") or "").strip() or cfg["archive"]
    style_lang = _style_lang_label(cfg.get("style", "动漫风格"), cfg.get("language", ""))
    # 同一系列内不同执行单元会落到同集号 → 命名相同会触发 api_submit_task 的同名校验。
    # 仅当系列存在多个执行单元时补一段组合标签去重；单单元（最常见）保持简洁命名。
    rec = load_series(series_id) or {}
    n_units = len(rec.get("combos") or []) or 1
    # 对比系列：命名只显示「变量组件」（固定/占位的组件不进名字，避免误读为在对比它们）。
    #   - llm 批量任务   → 只显示 LLM
    #   - image 批量任务 → 只显示 Image
    #   - video 批量任务 → 只显示 Video（共享单元含多个视频模型时用 + 连接）
    _bdim = (cfg.get("benchmark_dim") or "").strip()
    if _bdim == "llm":
        _combo_part = _stem(llm_f)
    elif _bdim == "image":
        _combo_part = _stem(img_f)
    elif _bdim == "video":
        _combo_part = "+".join(_stem(v) for v in video_list)
    elif n_units > 1:
        _combo_part = combo_label
    else:
        _combo_part = None
    parts = [series_base, f"EP{episode_no}", style_lang]
    if _combo_part:
        parts.append(_combo_part)
    parts.append(series_id)
    task_name = "·".join(p for p in parts if p)

    # ── 对比/独立集：逐集复用历史系列对应集的某组合产物作为固定前置 ──
    reuse_fields: dict = {}
    independent = _is_independent(cfg)
    if _reuse_active(cfg):
        src_series = cfg.get("reuse_from_series")
        src_combo = cfg.get("reuse_from_combo")
        rstage = cfg.get("reuse_stage")
        src_rec = load_series(src_series)
        src_tid = None
        cur_sid = script.get("id")
        if src_rec:
            entries = (src_rec.get("runs", {}) or {}).get(src_combo, []) or []
            # 优先按 script_id 匹配「对应集」——跨归档的源会因 script_id 不一致而匹配失败，
            # 避免按集号静默错配到另一部剧。旧记录无 script_id 时回退按集号。
            for e in entries:
                if e.get("script_id") == cur_sid:
                    src_tid = e.get("task_id")
                    break
            if not src_tid and not any(e.get("script_id") for e in entries):
                for e in entries:
                    if e.get("episode") == episode_no:
                        src_tid = e.get("task_id")
                        break
        if not src_tid:
            raise RuntimeError(
                f"复用源系列 {src_series} / 组合 {src_combo} 未找到与本集（{cur_sid}）对应的集；"
                "请确认复用源与本次是同一归档（剧本一致）。"
            )
        src_cand = _resolve_finished_candidate(src_tid)
        if not src_cand:
            # 复用源 run-entry 已成功但产物可能短暂未落盘/不可见（尤其「直接续跑系列/
            # 组合」不经全流程放行闸门时）。有界轮询兜底，避免把本集硬判失败（task_id=None、
            # 前端无卡片、不会自愈）；真正未就绪则超时后按原语义报错。
            src_cand = await _await_finished_candidate(src_tid)
        if not src_cand:
            raise RuntimeError(f"复用源第{episode_no}集尚未完成（缺产物），无法复用")
        src_subtask = src_cand["candidate_id"].split("::", 1)[1]
        reuse_fields = {
            "reuse_from_task": src_tid,
            "reuse_from_subtask": src_subtask,
            "reuse_stage": rstage,
        }

    # 跨集人物继承：仅普通多集（非独立）启用；独立集（复用激活 / 停在 llm_text）不继承。
    inherited = None
    if prior and not independent:
        prior_cids = [p["candidate_id"] for p in prior]
        prev_cand = prior[-1]
        prev_recap = _read_prev_recap(prev_cand["working_dir"])
        # 图像模型对比（reuse_stage=llm_text，角色文本各图像模型同源）：继承判定共享，同 (series,
        # episode) 只算一次、各图像模型按前序集位置重映射，保证"哪些角色 carry/重生成"一致。
        # 其余（普通多集、不同 LLM 等）按组合各自推荐（文本可能不同，不应共享）。
        _share_reco = _reuse_active(cfg) and (cfg.get("reuse_stage") or "").strip() == "llm_text"
        if _share_reco:
            recommendation, _src_cids = await _recommend_shared(
                series_id, episode_no, prior, script.get("script", ""), prev_recap,
                cfg.get("recommend_llm") or llm_f,
            )
            recommendation = _remap_recommendation_to_prior(recommendation, _src_cids, prior_cids)
        else:
            recommendation = await _recommend(
                prior, script.get("script", ""), prev_recap,
                cfg.get("recommend_llm") or llm_f,
            )
        # 默认 style 源 = 第 1 集，保证整条系列风格一致
        style_source_cid = prior[0]["candidate_id"]
        inherited = _build_manifest(prior, recommendation, style_source_cid, prior_cids, prev_cand)

    # selection_mode：系列要全自动，禁止 hitl
    sel = cfg.get("selection_mode", "manual")
    if sel == "hitl":
        sel = "manual"

    req = TaskSubmitRequest(
        task_name=task_name,
        pipeline_type="shared",
        llm=[llm_f], image=[img_f], video=list(video_list),
        script_ids=[script["id"]],
        style=cfg.get("style", "动漫风格"),
        language=cfg.get("language", ""),
        requirement=cfg.get("requirement", ""),
        # 整体并发数的第②层：单集任务内视频模型分支的并发数。None=1（串行）。
        parallel=(_series_concurrency(cfg) or 1),
        export=cfg.get("export", False),
        generate_report=cfg.get("generate_report", True),
        keep_shared=cfg.get("keep_shared", True),
        human_in_loop=False,
        adaptive_duration=cfg.get("adaptive_duration", False),
        duration_aware_storyboard=cfg.get("duration_aware_storyboard", False),
        # 每个执行单元（combo）按其所属 tier 桶取分镜最长单镜时长；无 tier/无 override 时
        # 为 None，由 pipeline 按各模型 max(supported_durations) 推断（现状行为）。
        max_shot_duration_override=_effective_max_shot_duration(cfg, video_list),
        # 统一参考图 cap：传递到每个执行单元；与分桶口径一致（_build_units 用同值塌桶），
        # 共享帧/bundle + 各视频分支按 min(模型 cap, 此值) 收敛。
        ref_cap_override=cfg.get("ref_cap_override"),
        # 关键元素图按题材切换措辞：逐集传递，只影响本系列 spawn 出的子进程，
        # 并行运行、沿用默认 prompt 的其它对比不受影响。
        key_element_style_aware=bool(cfg.get("key_element_style_aware", False)),
        selection_mode=sel,
        judger=cfg.get("judger", "gemini_3_flash.yaml"),
        judger_score_threshold=cfg.get("judger_score_threshold", 7),
        max_judger_iterations=cfg.get("max_judger_iterations", 3),
        max_portrait_iterations=cfg.get("max_portrait_iterations"),
        max_frame_iterations=cfg.get("max_frame_iterations"),
        max_video_iterations=cfg.get("max_video_iterations"),
        judger_retry_candidates=cfg.get("judger_retry_candidates", 3),
        character_candidate_count=cfg.get("character_candidate_count", 1),
        frame_candidate_count=cfg.get("frame_candidate_count", 1),
        video_candidate_count=cfg.get("video_candidate_count", 1),
        composite_grid_enabled=cfg.get("composite_grid_enabled", False),
        multi_panel_strategy=cfg.get("multi_panel_strategy", "grid2v"),
        multiref_enabled=cfg.get("multiref_enabled", False),
        smartref_enabled=cfg.get("smartref_enabled", False),
        ff_lf_mode_enabled=cfg.get("ff_lf_mode_enabled", False),
        # 截止阶段传递到每一集（llm_text/characters/frames/videos）。独立集模式（复用
        # 激活或停在 llm_text）下各集互不继承；其余多集仍按集继承人物肖像。
        stop_after_stage=(cfg.get("stop_after_stage") or None),
        inherited_assets=inherited,
        **reuse_fields,
    )
    result = await api_submit_task(req)
    tid = result["task_id"]
    _set_group_and_series(tid, group_name, series_id, episode_no, combo_label,
                          full_probe_id=cfg.get("full_probe_id"))
    return tid


def _update_run(series_id: str, combo_label: str, episode_no: int, entry: dict) -> None:
    rec = load_series(series_id)
    if not rec:
        return
    runs = rec.setdefault("runs", {}).setdefault(combo_label, [])
    for i, e in enumerate(runs):
        if e.get("episode") == episode_no:
            runs[i] = entry
            break
    else:
        runs.append(entry)
    _save_series(rec)


def _stem(fname: str) -> str:
    return os.path.splitext(os.path.basename(fname))[0]


def _combo_label(llm_f: str, img_f: str, videos) -> str:
    """模型组合标签（与系列记录 runs 的 key 一致）。

    单视频 → ``llm×image×video``；
    多视频共享组 → ``llm×image×v1+v2+...``（含全部视频，stem 排序后拼接）。

    多视频组必须把视频集合并入标签：同一 ``(LLM, Image)`` 下因「时长/能力分桶」
    会产生多个共享单元（``_build_units`` 把视频列表切成不相交的桶），若标签只用
    ``llm×image`` 则这些桶在 ``runs`` 字典里共用同一个 key → 互相覆盖、只有一个桶
    真正执行。并入排序后的视频集合即可保证各桶 key 唯一且可重现。
    """
    base = f"{_stem(llm_f)}×{_stem(img_f)}"
    if isinstance(videos, str):
        videos = [videos]
    if len(videos) == 1:
        return f"{base}×{_stem(videos[0])}"
    return f"{base}×{'+'.join(sorted(_stem(v) for v in videos))}"


def _combo_from_rec(c: dict):
    """从系列记录的 combo 项解析 (llm, image, videos:list, shared:bool)。兼容旧 schema。"""
    videos = c.get("videos")
    if not videos:
        v = c.get("video")
        videos = [v] if v else []
    return c.get("llm"), c.get("image"), list(videos), bool(c.get("shared", len(videos) > 1))


def _style_lang_label(style: str, language: str) -> str:
    """把「风格 + 台词语言」压成展示用短标签，如 ``真人英文`` / ``动漫中文``。

    - 风格：用 ``style_allows_photoreal`` 判定 —— 允许写实 → ``真人``，否则 → ``动漫``。
    - 台词语言：English/英 → ``英文``；其余（含空=跟随剧本原文）→ ``中文``
      （本平台短剧默认中文原文，空语言即按中文展示，避免命名里漏掉语言）。
    """
    style_text = (style or "").strip()
    try:
        from dramachain_agent.interfaces.style_preset import style_allows_photoreal
        style_label = "真人" if style_allows_photoreal(style_text) else "动漫"
    except Exception:
        style_label = "动漫"

    lang_raw = (language or "").strip().lower()
    if any(k in lang_raw for k in ("english", "英", "en")):
        lang_label = "英文"
    else:
        # 中文/zh/中，以及空（跟随原文，短剧默认中文）统一标中文
        lang_label = "中文"
    return f"{style_label}{lang_label}"
