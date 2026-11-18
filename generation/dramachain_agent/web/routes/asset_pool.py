"""Multi-episode series — asset pool / inheritance / recommendation routes.

Endpoints:

  GET  /api/asset-pool/candidates       — list finished subtasks usable as inheritance sources
  POST /api/asset-pool/preview          — read full asset inventory from chosen sources
  POST /api/asset-pool/recommend        — LLM recommends what to inherit, given current script
  GET  /api/asset-pool/lineage/{tid}    — upstream + downstream blood-line for a task

A "candidate" in this module is a *finished subtask*. Each subtask has its
own working_dir which holds characters.json, character_portraits/, etc.

Candidate identifier format: ``{tid}::{subtask_name}`` — a stable string
that round-trips through manifest source_tasks. The first half is the task
holding the subtask; the second half is the subtask directory name.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any

import yaml
from fastapi import APIRouter, HTTPException

from dramachain_agent.interfaces.inherited_assets import (
    AssetReuseRecommendRequest,
    AssetReuseRecommendation,
    CharacterInventoryItem,
    KeyElementInventoryItem,
    RefImageInventoryItem,
    SourceTaskInventory,
)
from dramachain_agent.pipelines.inherited_assets import detect_broken_inheritance, MANIFEST_FILENAME

from ..config import is_safe_name, is_task_id, is_within
from ..helpers import (
    is_hidden_batch_entry,
    iter_task_metas,
    load_meta,
    read_json,
    refresh_status,
    subtask_effective_state,
)
from ..models import AssetPoolPreviewRequest, AssetPoolRecommendRequest

log = logging.getLogger(__name__)
router = APIRouter()


# ─────────────────────────────────────────────────────────────────────
# Candidate ID parsing
# ─────────────────────────────────────────────────────────────────────


def _split_candidate_id(cid: str) -> tuple[str, str]:
    """Parse ``{tid}::{subtask_name}`` → (tid, subtask_name).

    Raises HTTPException(400) on malformed input — keeps route handlers tidy.
    """
    if "::" not in cid:
        raise HTTPException(400, f"非法资产源 id（缺少 '::' 分隔）：{cid}")
    tid, _, sname = cid.partition("::")
    if not is_task_id(tid) or not is_safe_name(sname):
        raise HTTPException(400, f"非法资产源 id：{cid}")
    return tid, sname


def _resolve_subtask_dir(tid: str, sname: str) -> str | None:
    """Find the on-disk working_dir for a (tid, subtask_name) pair, or None."""
    try:
        meta = load_meta(tid)
    except HTTPException:
        return None
    bd = meta.get("batch_dir")
    if not bd or not os.path.isdir(bd):
        return None
    sd = os.path.join(bd, sname)
    if not is_within(bd, sd) or not os.path.isdir(sd):
        return None
    return sd


# ─────────────────────────────────────────────────────────────────────
# 1. GET /api/asset-pool/candidates
# ─────────────────────────────────────────────────────────────────────


@router.get("/api/asset-pool/candidates")
async def list_candidates() -> list[dict[str, Any]]:
    """List finished subtasks across all tasks, sorted newest-first.

    A candidate is anything whose ``.pipeline_run_state.json`` has a
    completion record (``state in {success, partial_success, finished}``)
    and whose working_dir has at least a ``characters.json`` (so the LLM has
    something to reason about).
    """
    candidates: list[dict[str, Any]] = []
    for tid, meta in iter_task_metas():
        try:
            meta = refresh_status(meta)
        except Exception as e:
            log.debug("candidates: refresh_status failed for %s: %s", tid, e)

        bd = meta.get("batch_dir")
        if not bd or not os.path.isdir(bd):
            continue

        for entry in os.listdir(bd):
            sd = os.path.join(bd, entry)
            if not os.path.isdir(sd) or is_hidden_batch_entry(entry):
                continue
            # Skip _shared__ subtasks — they're internal staging dirs
            if entry.startswith("_shared__"):
                continue

            run_state = read_json(os.path.join(sd, ".pipeline_run_state.json")) or {}
            state = run_state.get("state")
            if state not in {"success", "partial_success", "finished"}:
                # Also accept "completed" as a synonym for legacy tasks
                if subtask_effective_state(sd) not in {"success", "partial_success", "finished"}:
                    continue

            # Must have a characters.json — otherwise nothing to inherit
            if not os.path.exists(os.path.join(sd, "characters.json")):
                continue

            candidates.append({
                "candidate_id": f"{tid}::{entry}",
                "task_id": tid,
                "task_name": meta.get("task_name") or tid,
                "subtask_name": entry,
                "working_dir": sd,
                "ended_at": run_state.get("ended_at"),
                "completed_stage": run_state.get("completed_stage"),
                "has_portraits": os.path.isdir(os.path.join(sd, "character_portraits")),
                "has_key_elements": os.path.exists(os.path.join(sd, "key_elements_registry.json")),
                "has_storyboard": os.path.exists(os.path.join(sd, "storyboard.json")),
                "has_inheritance": os.path.exists(os.path.join(sd, MANIFEST_FILENAME)),
                # 任务级的"收藏"位（task.meta.json 维护）— 继承向导选源任务时可以
                # 用 ★ icon + "仅显示收藏任务" filter 让用户在大量历史任务里
                # 快速过滤到自己手动收藏过的那批做继承源。多个子任务共享同一
                # 个 favorited 状态（收藏是任务级的概念）。
                "favorited": bool(meta.get("favorited")),
                # 任务级分组名（task.meta.json 的 group_name），供选源任务时的
                # "从特定分组中选择" 下拉筛选。null=未分组。同一任务的多个
                # 子任务共享分组（分组是任务级概念）。
                "group_name": meta.get("group_name") or None,
            })

    # Sort newest-first by ended_at (None last)
    candidates.sort(key=lambda c: c.get("ended_at") or "", reverse=True)
    return candidates


# ─────────────────────────────────────────────────────────────────────
# 2. POST /api/asset-pool/preview
# ─────────────────────────────────────────────────────────────────────


def _read_inventory(working_dir: str, candidate_id: str, task_name: str) -> SourceTaskInventory:
    """Build a ``SourceTaskInventory`` from a finished subtask's working_dir.

    Reads characters.json (full static_features text), key_elements_registry,
    script_reference_images directory listing, .temp_config.yaml style block.
    """
    chars: list[CharacterInventoryItem] = []
    chars_path = os.path.join(working_dir, "characters.json")
    if os.path.exists(chars_path):
        try:
            with open(chars_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            for c in raw:
                name = c.get("identifier_in_scene", "")
                if not name:
                    continue
                # Find the on-disk portrait thumbnail (front.png) for VLM grounding
                portrait_path: str | None = None
                portraits_root = os.path.join(working_dir, "character_portraits")
                if os.path.isdir(portraits_root):
                    for entry in os.listdir(portraits_root):
                        if "_" in entry:
                            _, _, ident = entry.partition("_")
                            if ident == name:
                                p = os.path.join(portraits_root, entry, "front.png")
                                if os.path.exists(p):
                                    portrait_path = p
                                    break
                chars.append(CharacterInventoryItem(
                    name=name,
                    static_features=c.get("static_features", ""),
                    portrait_thumbnail_path=portrait_path,
                ))
        except (json.JSONDecodeError, OSError) as e:
            log.warning("preview: cannot read characters.json for %s: %s", candidate_id, e)

    key_elements: list[KeyElementInventoryItem] = []
    ke_reg_path = os.path.join(working_dir, "key_elements_registry.json")
    if os.path.exists(ke_reg_path):
        try:
            with open(ke_reg_path, "r", encoding="utf-8") as f:
                ke_data = json.load(f)
            # Handle both dict (keyed by name) and list formats
            if isinstance(ke_data, dict):
                ke_items = ke_data.items()
            elif isinstance(ke_data, list):
                ke_items = [(entry.get("element_id") or entry.get("name", f"elem_{i}"), entry) for i, entry in enumerate(ke_data) if isinstance(entry, dict)]
            else:
                ke_items = []
            for name, entry in ke_items:
                if not isinstance(entry, dict):
                    continue
                key_elements.append(KeyElementInventoryItem(
                    name=name,
                    type=entry.get("type") or "",
                    description=entry.get("description") or "",
                    slugline=entry.get("slugline") or "",
                ))
        except (json.JSONDecodeError, OSError) as e:
            log.warning("preview: cannot read key_elements_registry.json for %s: %s", candidate_id, e)

    ref_images: list[RefImageInventoryItem] = []
    ref_dir = os.path.join(working_dir, "script_reference_images")
    if os.path.isdir(ref_dir):
        for entry in sorted(os.listdir(ref_dir)):
            stem, _ext = os.path.splitext(entry)
            try:
                idx = int(stem)
            except ValueError:
                continue
            ref_images.append(RefImageInventoryItem(index=idx, label=""))

    # style / language 的权威来源是 working_dir 下的 style.txt / language.txt
    # （由各 runner 与 script.txt 一并落盘）。**不在** .temp_config.yaml 里 —
    # 后者只存模型/高级模式配置。早期把这两个字段当作 .temp_config.yaml 的键来读，
    # 永远读到空串，导致多集继承时新集丢失源集的台词语言（空=跟随剧本原文）。
    from dramachain_agent.utils.task_text_assets import read_task_style, read_task_language

    style_summary = read_task_style(working_dir) or ""
    # language 空串=跟随剧本原文，是有效语义；None=任何来源都没存，按空串处理。
    _lang = read_task_language(working_dir)
    language_summary = _lang if _lang is not None else ""

    return SourceTaskInventory(
        task_id=candidate_id,
        task_name=task_name,
        characters=chars,
        key_elements=key_elements,
        script_reference_images=ref_images,
        style_summary=style_summary,
        language_summary=language_summary,
    )


@router.post("/api/asset-pool/preview")
async def preview_asset_pool(req: AssetPoolPreviewRequest) -> dict[str, Any]:
    """Pull the full asset inventory for the chosen source candidates.

    Returns a flat list of ``SourceTaskInventory`` objects (serialized).
    """
    inventories: list[dict[str, Any]] = []
    broken: list[str] = []
    for cid in req.task_ids:
        tid, sname = _split_candidate_id(cid)
        sd = _resolve_subtask_dir(tid, sname)
        if sd is None:
            broken.append(cid)
            continue
        try:
            meta = load_meta(tid)
            task_name = (meta.get("task_name") or tid) + "/" + sname
        except HTTPException:
            task_name = cid
        inv = _read_inventory(sd, cid, task_name)
        inventories.append(inv.model_dump())

    return {"inventories": inventories, "broken": broken}


# ─────────────────────────────────────────────────────────────────────
# 3. POST /api/asset-pool/recommend
# ─────────────────────────────────────────────────────────────────────


@router.post("/api/asset-pool/recommend")
async def recommend_asset_reuse(req: AssetPoolRecommendRequest) -> dict[str, Any]:
    """LLM recommends which assets to inherit, given the current episode script.

    Failure semantics: if the LLM call fails, return ``{recommendation: null,
    error: "..."}`` so the frontend can drop into "manual mode" without
    blocking the form.
    """
    # Build inventory for each chosen source
    invs: list[SourceTaskInventory] = []
    broken: list[str] = []
    for cid in req.source_task_ids:
        tid, sname = _split_candidate_id(cid)
        sd = _resolve_subtask_dir(tid, sname)
        if sd is None:
            broken.append(cid)
            continue
        try:
            meta = load_meta(tid)
            task_name = (meta.get("task_name") or tid) + "/" + sname
        except HTTPException:
            task_name = cid
        invs.append(_read_inventory(sd, cid, task_name))

    if not invs:
        raise HTTPException(400, "无可用源 task — 全部断链或不存在")

    # Optional previous-episode recap
    prev_recap: str | None = None
    if req.previous_episode_task_id:
        ptid, psname = _split_candidate_id(req.previous_episode_task_id)
        psd = _resolve_subtask_dir(ptid, psname)
        if psd is not None:
            recap_path = os.path.join(psd, "episode_recap.txt")
            if os.path.exists(recap_path):
                try:
                    with open(recap_path, "r", encoding="utf-8") as f:
                        prev_recap = f.read().strip()
                except OSError:
                    pass

    request = AssetReuseRecommendRequest(
        source_tasks_inventory=invs,
        current_episode_script=req.current_episode_script,
        previous_episode_recap=prev_recap,
    )

    # Lazy-instantiate chat_model. Use the LLM the user selected on the task
    # form (req.llm) so the recommender follows the same model as the task;
    # falls back to a safe default (gpt) — never Anthropic — if unset/missing.
    try:
        chat_model = _build_default_chat_model(getattr(req, "llm", None))
    except Exception as e:
        log.exception("recommend: failed to build chat_model")
        return {"recommendation": None, "error": f"LLM 不可用：{e}", "broken_sources": broken}

    from dramachain_agent.agents.asset_reuse_recommender import AssetReuseRecommender
    recommender = AssetReuseRecommender(chat_model=chat_model)
    try:
        recommendation = await recommender.recommend(request)
        return {
            "recommendation": recommendation.model_dump(),
            "error": None,
            "broken_sources": broken,
        }
    except Exception as e:
        log.exception("recommend: LLM call failed")
        return {"recommendation": None, "error": f"{type(e).__name__}: {e}", "broken_sources": broken}


def _build_default_chat_model(preferred_filename: str | None = None):
    """Instantiate a chat model for the recommender.

    Selection priority:
      1. ``preferred_filename`` — the LLM the user selected on the task form
         (passed from the frontend), if it exists.
      2. A default (``gpt_5_5.yaml`` → ``gemini_3_1_pro.yaml`` → ``claude_opus_4_8.yaml``).
      3. Last resort: the first yaml alphabetically.
    Builds an ``LLMVLMGenerator`` from the YAML's ``init_args``. Errors propagate.
    """
    from dramachain_agent.tools.llm_vlm_generator import LLMVLMGenerator, build_llm_kwargs
    from ..config import COMP_DIR

    llm_dir = os.path.join(COMP_DIR, "llm")
    if not os.path.isdir(llm_dir):
        raise RuntimeError(f"LLM component directory missing: {llm_dir}")

    available = [
        f for f in os.listdir(llm_dir)
        if f.endswith(".yaml") and not f.startswith("_")
    ]
    if not available:
        raise RuntimeError("no LLM component yaml found")

    def _choose() -> str:
        if preferred_filename:
            pf = preferred_filename if preferred_filename.endswith(".yaml") else f"{preferred_filename}.yaml"
            if pf in available:
                return pf
        for cand in ("gpt_5_5.yaml", "gemini_3_1_pro.yaml", "claude_opus_4_8.yaml"):
            if cand in available:
                return cand
        return sorted(available)[0]

    chosen = _choose()
    cfg_path = os.path.join(llm_dir, chosen)
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    chat_block = cfg.get("chat_model") or cfg
    init_args = chat_block.get("init_args") or {}
    return LLMVLMGenerator(**build_llm_kwargs(init_args, chat_block))


# ─────────────────────────────────────────────────────────────────────
# 4. GET /api/asset-pool/lineage/{tid}
# ─────────────────────────────────────────────────────────────────────


@router.get("/api/asset-pool/lineage/{tid}")
async def get_lineage(tid: str) -> dict[str, Any]:
    """Return upstream + downstream lineage for a task.

    Upstream comes from the task's own inherited_assets.json (.source_tasks).
    Downstream comes from a reverse scan over all tasks: any task whose
    manifest references this tid is a child.

    Also includes ``transitive_broken_ancestors`` from
    ``detect_broken_inheritance(transitive=True)``.
    """
    meta = load_meta(tid)
    bd = meta.get("batch_dir")
    if not bd:
        return {
            "task_id": tid,
            "upstream": [],
            "downstream": [],
            "transitive_broken_ancestors": [],
        }

    # Upstream — read manifest from any subtask (they all share the same one
    # if multi-subtask tasks ever inherit; in v1 we only support single-subtask
    # tasks via the new-task form).
    upstream: list[dict[str, Any]] = []
    transitive_broken: list[str] = []
    for entry in os.listdir(bd):
        sd = os.path.join(bd, entry)
        if not os.path.isdir(sd) or is_hidden_batch_entry(entry):
            continue
        manifest_path = os.path.join(sd, MANIFEST_FILENAME)
        if not os.path.exists(manifest_path):
            continue
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                manifest = json.load(f)
            for st in manifest.get("source_tasks", []):
                upstream.append({
                    "candidate_id": st.get("task_id"),
                    "task_name": st.get("task_name"),
                    "working_dir": st.get("working_dir"),
                    "alive": os.path.isdir(st.get("working_dir") or ""),
                })
            broken_info = detect_broken_inheritance(sd, transitive=True)
            for ancestor in broken_info.get("transitive_broken", []):
                if ancestor not in transitive_broken:
                    transitive_broken.append(ancestor)
        except (json.JSONDecodeError, OSError) as e:
            log.warning("lineage: cannot read manifest at %s: %s", manifest_path, e)

    # Downstream — reverse scan. Build a candidate_id self-reference set first.
    self_candidate_ids: set[str] = set()
    for entry in os.listdir(bd):
        sd = os.path.join(bd, entry)
        if os.path.isdir(sd) and not is_hidden_batch_entry(entry):
            self_candidate_ids.add(f"{tid}::{entry}")

    downstream: list[dict[str, Any]] = []
    for other_tid, other_meta in iter_task_metas():
        if other_tid == tid:
            continue
        other_bd = other_meta.get("batch_dir")
        if not other_bd or not os.path.isdir(other_bd):
            continue
        for entry in os.listdir(other_bd):
            other_sd = os.path.join(other_bd, entry)
            if not os.path.isdir(other_sd) or is_hidden_batch_entry(entry):
                continue
            mp = os.path.join(other_sd, MANIFEST_FILENAME)
            if not os.path.exists(mp):
                continue
            try:
                with open(mp, "r", encoding="utf-8") as f:
                    other_manifest = json.load(f)
                ref_ids = {st.get("task_id") for st in other_manifest.get("source_tasks", [])}
                if ref_ids & self_candidate_ids:
                    downstream.append({
                        "candidate_id": f"{other_tid}::{entry}",
                        "task_id": other_tid,
                        "task_name": other_meta.get("task_name") or other_tid,
                        "subtask_name": entry,
                    })
            except (json.JSONDecodeError, OSError):
                continue

    return {
        "task_id": tid,
        "upstream": upstream,
        "downstream": downstream,
        "transitive_broken_ancestors": transitive_broken,
    }
