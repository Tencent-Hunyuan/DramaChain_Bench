"""Cross-task asset inheritance — materialization layer.

This is the **core of the multi-episode feature**. Reads
``<working_dir>/inherited_assets.json`` (the manifest), validates source
tasks, and materializes inherited assets into the new task's working_dir
via hardlinks (with copy fallback for cross-fs scenarios).

**Design contract**:

  - **Idempotent**: the ``.inherited_materialized`` marker file means a
    re-run is a no-op. The pipeline's ``run_until_stage`` calls this
    unconditionally; absence of a manifest → ``skipped=True``.

  - **Tampering detection**: the marker stores the manifest's mtime. If the
    manifest was edited after materialization, materialization aborts with a
    clear error so storyboard / shots don't drift out of sync with the
    declared inheritance.

  - **Failure semantics**: missing source task working_dir → record in
    ``broken_sources`` and skip THAT source's assets, but continue with
    other sources. Missing individual file → record in ``broken_assets`` and
    skip. Schema violation → raise immediately (web should have caught this).

  - **Static features merging**: inherited characters' static_features text
    is rewritten into the new task's ``characters.json``. Dynamic features
    are left empty — by design, we never inherit dynamic state.

  - **Portrait regeneration**: if a character has ``regenerate_portrait=true``,
    we DO NOT hardlink the portrait directory. Instead we leave it for the
    pipeline's run_until_stage to invoke ``portrait_regenerator``. The character
    appears in ``regenerated_portrait_characters`` for the caller's awareness.
"""

from __future__ import annotations

import errno
import json
import logging
import os
import time
from dataclasses import asdict
from typing import Any

from dramachain_agent.interfaces.inherited_assets import (
    BrokenAssetRecord,
    CharacterInherit,
    InheritedAssetsManifest,
    InheritedAssetsReport,
    KeyElementInherit,
    MaterializedCharacter,
    PreviousEpisodeRef,
    RecapStatus,
    RefImageInherit,
    SourceTaskRef,
    StyleInherit,
)
from dramachain_agent.utils.inherit_link import link_or_copy, link_or_copy_tree

log = logging.getLogger(__name__)

MANIFEST_FILENAME = "inherited_assets.json"
REPORT_FILENAME = "inherit_report.json"
MARKER_FILENAME = ".inherited_materialized"


# ─────────────────────────────────────────────────────────────────────
# Public entry: materialize_inherited_assets
# ─────────────────────────────────────────────────────────────────────


def materialize_inherited_assets(working_dir: str) -> InheritedAssetsReport:
    """Idempotent inheritance materialization for one task.

    See module docstring for contracts.

    Args:
        working_dir: target task's working directory. Must exist.

    Returns:
        Always returns a populated ``InheritedAssetsReport``. Use
        ``report.skipped`` to detect "no manifest, this is a normal task".

    Raises:
        InheritedAssetsConflict: rename collisions or schema violations the
            web layer should have prevented.
        InheritedAssetsTampering: manifest was edited after a previous
            materialization completed.
    """
    manifest_path = os.path.join(working_dir, MANIFEST_FILENAME)
    if not os.path.exists(manifest_path):
        # Fallback: web layer writes inherited_assets.json into the task's batch_dir
        # (one level up from the subtask working_dir). On first run, copy it down
        # into the subtask working_dir so the rest of this function can proceed
        # with the per-subtask manifest convention. Subsequent runs see the
        # subtask-level file directly.
        parent_manifest = os.path.join(os.path.dirname(working_dir), MANIFEST_FILENAME)
        if os.path.exists(parent_manifest):
            try:
                import shutil as _shutil
                _shutil.copy2(parent_manifest, manifest_path)
            except OSError as e:
                log.warning("materialize: failed to copy parent manifest: %s", e)

    if not os.path.exists(manifest_path):
        return InheritedAssetsReport(skipped=True)

    started = time.time()

    # Load + validate manifest schema
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest_dict = json.load(f)
    manifest = InheritedAssetsManifest.model_validate(manifest_dict)
    manifest_mtime = os.path.getmtime(manifest_path)

    # Tampering check
    marker_path = os.path.join(working_dir, MARKER_FILENAME)
    if os.path.exists(marker_path):
        try:
            with open(marker_path, "r", encoding="utf-8") as f:
                marker = json.load(f)
            recorded_mtime = float(marker.get("manifest_mtime", 0))
            if abs(recorded_mtime - manifest_mtime) > 0.01:
                # Manifest changed after the previous materialization.
                # Refuse silent re-run — web's "重新物化" button must explicitly
                # delete the marker first.
                raise InheritedAssetsTampering(
                    "检测到 inherited_assets.json 在物化后被修改。"
                    "请在 Web 端通过「重新物化」按钮显式触发，或手动删除 "
                    f"{MARKER_FILENAME} 标记文件后重试。"
                )
            # Marker matches — already materialized, return cached report.
            cached = _load_cached_report(working_dir)
            if cached is not None:
                return cached
            # Marker but no report → fall through and re-do (rare, recovery case).
        except (json.JSONDecodeError, OSError) as e:
            log.warning("materialize: failed to read marker, re-doing materialization: %s", e)

    # Build report
    report = InheritedAssetsReport(
        skipped=False,
        materialized_at=time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime()),
        source_tasks=[st.task_id for st in manifest.source_tasks],
    )

    # Index source tasks by id for O(1) lookup
    source_index: dict[str, SourceTaskRef] = {st.task_id: st for st in manifest.source_tasks}

    # 1. Detect broken sources
    for st in manifest.source_tasks:
        if not _source_task_alive(st):
            report.broken_sources.append(st.task_id)
            log.warning("materialize: source task working_dir missing: %s (%s)", st.task_id, st.working_dir)

    # 2. Materialize characters (static_features merge + portrait routing)
    # Skip if characters.json already exists WITHOUT _inherited markers — this means
    # it was populated by copy_reuse_artifacts (reuse_stage flow) and should not be
    # overwritten or duplicated by inheritance.
    _chars_already_reused = _reuse_already_populated(working_dir, "characters.json")
    if _chars_already_reused:
        # 图像模型对比（reuse_stage=llm_text）：复用文本为权威，但仍把继承肖像图按角色名路由
        # 叠加到复用文本之上（保持集间人物形象连贯 + 复用重生成），不覆盖复用文本。
        log.info("materialize: characters.json 已由 reuse 填充 → reuse-mode 路由继承肖像图（保留复用文本）")
        _materialize_characters(
            working_dir, manifest.characters, source_index, report,
            idx_by_name=_load_reused_char_idx_map(working_dir),
            write_characters_json=False,
        )
    else:
        _materialize_characters(working_dir, manifest.characters, source_index, report)

    # 3. Materialize key_elements (hardlinks under key_elements/)
    _ke_already_reused = _reuse_already_populated(working_dir, "key_elements_registry.json")
    if _ke_already_reused:
        # 同上：复用文本为权威，仅把继承关键元素图路由叠加到复用 registry 条目上。
        log.info("materialize: key_elements_registry.json 已由 reuse 填充 → reuse-mode 路由继承元素图（保留复用文本）")
        _route_inherited_key_elements_onto_reused(
            working_dir, manifest.key_elements, source_index, report,
        )
    else:
        _materialize_key_elements(working_dir, manifest.key_elements, source_index, report)

    # 4. Materialize script_reference_images (renumber to 0/1/2...)
    _materialize_ref_images(working_dir, manifest.script_reference_images, source_index, report)

    # 5. Materialize style (inject into .temp_config.yaml)
    if manifest.style is not None:
        _materialize_style(working_dir, manifest.style, source_index, report)

    report.materialize_seconds = round(time.time() - started, 3)

    # Recap status: not yet generated — pipeline hook will fill this in later.
    # Iterate the plural ``previous_episodes`` (the singular legacy field has
    # been mirrored into it by the schema validator). Aggregate rules:
    #   - Any entry has ``user_override_recap`` non-null → status = user_override
    #     (those overrides are concatenated by the pipeline; the rest, if any,
    #     still run through LLM and append to the override text).
    #   - All entries have ``auto_recap_enabled=False`` → status = disabled
    #     (pipeline writes nothing; user is expected to hand-edit in Tab A).
    #   - Otherwise → status = pending (LLM will be invoked).
    prev_eps = list(manifest.previous_episodes or [])
    if prev_eps:
        source_ids = [pe.source_task_id for pe in prev_eps]
        source_task_display = ", ".join(source_ids)
        if all(not pe.auto_recap_enabled for pe in prev_eps):
            report.recap = RecapStatus(
                status="disabled",
                source_task=source_task_display,
                source_tasks=source_ids,
            )
        elif any(pe.user_override_recap for pe in prev_eps):
            report.recap = RecapStatus(
                status="user_override",
                source_task=source_task_display,
                source_tasks=source_ids,
            )
        else:
            report.recap = RecapStatus(
                status="pending",
                source_task=source_task_display,
                source_tasks=source_ids,
            )

    # 6. Persist report + marker
    _write_report(working_dir, report)
    _write_marker(working_dir, manifest_mtime)

    return report


# ─────────────────────────────────────────────────────────────────────
# Step helpers
# ─────────────────────────────────────────────────────────────────────


def _reuse_already_populated(working_dir: str, filename: str) -> bool:
    """Check if a JSON file was populated by copy_reuse_artifacts (not by inheritance).

    When ``copy_reuse_artifacts`` copies e.g. characters.json or
    key_elements_registry.json, those files have NO ``_inherited`` markers.
    If we detect such a file → it came from reuse → inheritance should skip
    that asset type to avoid duplicating what was already copied.

    Returns True if the file exists and has content NOT from inheritance.
    """
    path = os.path.join(working_dir, filename)
    if not os.path.exists(path):
        return False
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError):
        return False

    # Empty file / empty list / empty dict → not populated
    if not data:
        return False

    # If ANY entry lacks _inherited marker → it came from reuse, not from us.
    if isinstance(data, list):
        return any(
            isinstance(item, dict) and not item.get("_inherited")
            for item in data
        )
    if isinstance(data, dict):
        # Dict-format registry (keyed by name) — values are dicts without _inherited
        return any(
            isinstance(v, dict) and not v.get("_inherited")
            for v in data.values()
        )
    return False


def _load_reused_char_idx_map(working_dir: str) -> dict[str, int]:
    """读复用填充的 characters.json，返回 {identifier_in_scene: idx}。供 reuse-mode 把继承
    肖像图路由到「复用文本里该角色的 idx」对应目录，保证与 pipeline 肖像阶段一致。"""
    path = os.path.join(working_dir, "characters.json")
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError):
        return {}
    out: dict[str, int] = {}
    if isinstance(data, list):
        for c in data:
            if isinstance(c, dict) and c.get("identifier_in_scene") is not None:
                try:
                    out[c["identifier_in_scene"]] = int(c.get("idx", 0))
                except (TypeError, ValueError):
                    out[c["identifier_in_scene"]] = 0
    return out


def _route_inherited_key_elements_onto_reused(
    working_dir: str,
    elements: list[KeyElementInherit],
    source_index: dict[str, SourceTaskRef],
    report: InheritedAssetsReport,
) -> None:
    """reuse-mode（图像模型对比）：把继承关键元素的**图像**路由叠加到复用 registry 之上。

    复用源（llm_text 档）只带来元素文本（``image_paths`` 已被剥离），故各图像模型重生成
    元素图时缺少集间锚定。这里把上一集（同图像模型）的元素图 hardlink 进来，并把复用
    registry 中**同 element_id** 的条目的 ``image_paths`` 指向它（保留复用文本，不新增
    /不标记 _inherited），从而保持关键元素集间连贯；带「本集修订」的标 _regen_from_inherited
    交给 pipeline 以继承图为锚重生成。复用 registry 里没有的继承元素（本集不出现）跳过。
    """
    if not elements:
        return
    registry_path = os.path.join(working_dir, "key_elements_registry.json")
    if not os.path.exists(registry_path):
        return
    try:
        with open(registry_path, "r", encoding="utf-8") as f:
            loaded = json.load(f)
    except (json.JSONDecodeError, OSError):
        return
    # 归一为 list（复用 llm_text 档写的是 list）；同时建 element_id → entry 索引。
    entries: list[dict[str, Any]] = loaded if isinstance(loaded, list) else (
        list(loaded.values()) if isinstance(loaded, dict) else []
    )
    by_id: dict[str, dict[str, Any]] = {}
    for e in entries:
        if isinstance(e, dict):
            eid = e.get("element_id") or e.get("name")
            if eid:
                by_id[eid] = e

    changed = False
    for ke in elements:
        final_name = ke.rename_to or ke.source_name
        entry = by_id.get(final_name) or by_id.get(ke.source_name)
        if entry is None:
            # 继承元素不在本集复用文本中 → 跳过（不新增孤儿条目）。
            continue
        src = source_index.get(ke.source_task_id)
        if src is None or not _source_task_alive(src):
            report.broken_assets.append(BrokenAssetRecord(
                type="key_element", name=final_name,
                reason=f"source task {ke.source_task_id} broken",
            ))
            continue
        src_dir = _find_source_key_element_dir(src.working_dir, ke.source_name)
        if src_dir is None:
            report.broken_assets.append(BrokenAssetRecord(
                type="key_element", name=final_name,
                reason=f"key_element directory '{ke.source_name}' not found in {ke.source_task_id}",
            ))
            continue
        rel_under = os.path.relpath(src_dir, os.path.join(src.working_dir, "key_elements"))
        rel_parent = os.path.dirname(rel_under)  # "scenes" / "props"
        dst_dir = os.path.join(working_dir, "key_elements", rel_parent, final_name)
        link_or_copy_tree(src_dir, dst_dir, overwrite=False)

        # 把复用条目的 image_paths 指向 hardlink 进来的继承图（按视图）。
        new_paths: dict[str, str] = {}
        src_reg_path = os.path.join(src.working_dir, "key_elements_registry.json")
        src_views: dict[str, str] = {}
        if os.path.exists(src_reg_path):
            try:
                with open(src_reg_path, "r", encoding="utf-8") as f:
                    src_reg = json.load(f)
                if isinstance(src_reg, list):
                    src_reg = {
                        (e.get("element_id") or e.get("name", "")): e
                        for e in src_reg if isinstance(e, dict)
                    }
                src_entry = src_reg.get(ke.source_name) if isinstance(src_reg, dict) else None
                if isinstance(src_entry, dict):
                    src_views = src_entry.get("image_paths") or {}
            except (json.JSONDecodeError, OSError):
                src_views = {}
        if src_views:
            for view, p in src_views.items():
                new_paths[view] = os.path.join("key_elements", rel_parent, final_name, os.path.basename(p))
        else:
            # 源 registry 缺 image_paths 时，扫 hardlink 目录里的 png 兜底（front 优先）。
            if os.path.isdir(dst_dir):
                for fn in sorted(os.listdir(dst_dir)):
                    if fn.endswith(".png"):
                        view = os.path.splitext(fn)[0]
                        new_paths[view] = os.path.join("key_elements", rel_parent, final_name, fn)
        if not new_paths:
            continue
        entry["image_paths"] = new_paths
        entry["image_path"] = new_paths.get("front") or next(iter(new_paths.values()))
        _ov = (getattr(ke, "description_override", None) or "").strip()
        if _ov or getattr(ke, "regenerate_scene", False):
            _base = (entry.get("description") or "").strip()
            if _ov:
                entry["description"] = (
                    f"{_base}\n\n【本集修订（覆盖以上冲突项）】\n{_ov}" if _base else _ov
                )
            entry["_regen_from_inherited"] = True
        report.materialized_key_elements.append(final_name)
        changed = True

    if changed:
        with open(registry_path, "w", encoding="utf-8") as f:
            json.dump(entries, f, ensure_ascii=False, indent=2)


def _source_task_alive(st: SourceTaskRef) -> bool:
    """A source task is "alive" if its working_dir exists on disk."""
    return os.path.isdir(st.working_dir)


def _materialize_characters(
    working_dir: str,
    characters: list[CharacterInherit],
    source_index: dict[str, SourceTaskRef],
    report: InheritedAssetsReport,
    *,
    idx_by_name: dict[str, int] | None = None,
    write_characters_json: bool = True,
) -> None:
    """Build characters.json from per-source static_features + route portraits.

    reuse-mode（``idx_by_name`` 非 None，``write_characters_json=False``）：用于图像模型对比
    （``reuse_stage="llm_text"``）——此时 characters.json 文本已由 ``copy_reuse_artifacts``
    从复用源填好（作为公平对比的权威文本），不可被覆盖。本函数仅把**继承肖像图**按
    角色名路由到「复用文本里该角色的 idx」对应目录、并据此建肖像 registry（含复用重生成
    标记交给 pipeline hook），从而在不动复用文本的前提下叠加集间人物形象连贯。
    ``idx_by_name`` 里没有的（不在本集复用文本中的）继承角色直接跳过，避免产生孤儿目录。

    Resulting characters.json schema (per existing convention):
        [{idx, identifier_in_scene, is_visible, static_features, dynamic_features}]

    Static features are merged source + override (see merge_static_features).
    Dynamic features are LEFT EMPTY — the pipeline's character_extractor will
    skip extraction because characters.json exists; downstream stages get
    dynamic info from each shot's storyboard description, not from characters.json.

    Portrait routing:
      - regenerate_portrait=False, carry_portraits=True → hardlink directory
        to character_portraits/<idx>_<name>/
      - regenerate_portrait=True → leave directory untouched here; record
        the character in report.regenerated_portrait_characters so the
        pipeline hook can invoke portrait_regenerator
      - carry_portraits=False (and regenerate_portrait=False) → leave empty
        directory; pipeline's portrait stage will generate from scratch
    """
    if not characters:
        return

    # Build new characters.json content
    new_chars: list[dict[str, Any]] = []
    seen_names: set[str] = set()

    # Try to load each source's characters.json once
    source_characters_cache: dict[str, list[dict[str, Any]]] = {}

    for new_idx, ci in enumerate(characters):
        final_name = ci.rename_to or ci.source_name
        if final_name in seen_names:
            raise InheritedAssetsConflict(
                f"Character name conflict in inherited_assets.json: '{final_name}' appears multiple times. "
                f"Web form should have forced a rename — manifest is malformed."
            )
        seen_names.add(final_name)

        # reuse-mode：肖像目录/registry 必须对齐「复用文本里该角色的 idx」。不在复用文本
        # 中的继承角色（本集不出现）直接跳过，不路由肖像、不建目录。
        if idx_by_name is not None:
            if final_name not in idx_by_name:
                continue
            dst_idx = idx_by_name[final_name]
        else:
            dst_idx = new_idx

        # Static features
        sf_source_id = ci.static_features_source_task_id
        sf_source = source_index.get(sf_source_id)
        source_static = ""
        source_visible = True
        source_voice_style = ""
        if sf_source is None or not _source_task_alive(sf_source):
            report.broken_assets.append(BrokenAssetRecord(
                type="static_features",
                name=final_name,
                reason=f"static_features_source_task_id '{sf_source_id}' is broken or missing",
            ))
        else:
            src_chars = _read_source_characters(sf_source.working_dir, source_characters_cache)
            src_match = _find_character(src_chars, ci.source_name)
            if src_match is None:
                report.broken_assets.append(BrokenAssetRecord(
                    type="static_features",
                    name=final_name,
                    reason=f"character '{ci.source_name}' not found in source task {sf_source_id}",
                ))
            else:
                source_static = src_match.get("static_features", "") if ci.carry_static_features else ""
                source_visible = bool(src_match.get("is_visible", True))
                # voice_style 属于角色的稳定身份属性（音色），随角色一并继承。
                source_voice_style = src_match.get("voice_style", "") or ""

        # Merge with override
        from dramachain_agent.pipelines.portrait_regenerator import merge_static_features
        merged_features = merge_static_features(source_static, ci.static_features_override)

        new_chars.append({
            "idx": dst_idx,
            "identifier_in_scene": final_name,
            "is_visible": source_visible,
            "static_features": merged_features,
            # Dynamic features: always empty — recap injects context, not characters.json
            "dynamic_features": "",
            # 继承音色（voice_style），保持跨集说话人音色一致。
            "voice_style": source_voice_style,
        })

        # Portrait routing
        method: str = "skipped"
        regen_seconds = 0.0
        ref_portrait: str | None = None

        # Skip portrait for invisible characters — no reference image needed
        if not source_visible:
            pass
        elif ci.regenerate_portrait:
            # Pipeline hook will run portrait_regenerator. We just need the
            # source portrait path so the hook knows what reference to use.
            portrait_source_id = ci.portrait_source_task_id
            portrait_source = source_index.get(portrait_source_id)
            if portrait_source is not None and _source_task_alive(portrait_source):
                ref_portrait = _find_source_front_portrait(
                    portrait_source.working_dir, ci.source_name
                )
            if ref_portrait is None:
                report.broken_assets.append(BrokenAssetRecord(
                    type="portrait",
                    name=final_name,
                    reason=f"regenerate_portrait=true but reference portrait not found in {portrait_source_id}",
                ))
                method = "skipped"
            else:
                method = "regenerate"
                # Just create the directory; the hook fills it in.
                os.makedirs(
                    os.path.join(working_dir, "character_portraits", f"{dst_idx}_{final_name}"),
                    exist_ok=True,
                )
                report.regenerated_portrait_characters.append(final_name)

        elif ci.carry_portraits:
            portrait_source_id = ci.portrait_source_task_id
            portrait_source = source_index.get(portrait_source_id)
            if portrait_source is None or not _source_task_alive(portrait_source):
                report.broken_assets.append(BrokenAssetRecord(
                    type="portrait",
                    name=final_name,
                    reason=f"portrait_source_task_id '{portrait_source_id}' broken",
                ))
            else:
                src_dir = _find_source_portrait_dir(portrait_source.working_dir, ci.source_name)
                if src_dir is None:
                    report.broken_assets.append(BrokenAssetRecord(
                        type="portrait",
                        name=final_name,
                        reason=f"portrait directory for '{ci.source_name}' not found in {portrait_source_id}",
                    ))
                else:
                    dst_dir = os.path.join(
                        working_dir,
                        "character_portraits",
                        f"{dst_idx}_{final_name}",
                    )
                    counts = link_or_copy_tree(src_dir, dst_dir, overwrite=False)
                    method = "hardlink" if counts.get("hardlink", 0) >= counts.get("copy", 0) else "copy"

        report.materialized_characters.append(MaterializedCharacter(
            name=final_name,
            source=ci.portrait_source_task_id,
            method=method,  # type: ignore[arg-type]
            regenerate_seconds=regen_seconds,
            static_features_override=ci.static_features_override,
            reference_portrait_path=ref_portrait,
        ))

    # Write merged characters.json
    # Mark each inherited character so the pipeline's extract_characters can
    # detect "these are inherited" and still run LLM extraction to discover
    # NEW characters from this episode's script (then merge).
    chars_path = os.path.join(working_dir, "characters.json")
    if not write_characters_json:
        # reuse-mode：复用源已写好 characters.json（权威文本），只路由肖像图，不动文本。
        log.info(
            "materialize(reuse-mode): 保留复用 characters.json，仅路由 %d 个继承角色的肖像图",
            len(new_chars),
        )
    elif not os.path.exists(chars_path):
        for char in new_chars:
            char["_inherited"] = True
        with open(chars_path, "w", encoding="utf-8") as f:
            json.dump(new_chars, f, ensure_ascii=False, indent=2)
        log.info("materialize: wrote characters.json with %d inherited characters", len(new_chars))
    else:
        # If a previous partial run already wrote it, leave alone (idempotent).
        log.debug("materialize: characters.json already exists, leaving alone")

    # Build / update character_portraits_registry.json with path fix-up
    # （reuse-mode 下 new_chars 的 idx 已对齐复用文本，registry 键名一致，pipeline 肖像
    #   阶段据 registry 命中即跳过该角色生成、复用继承肖像。）
    _build_portraits_registry(working_dir, new_chars, report)


def _materialize_key_elements(
    working_dir: str,
    elements: list[KeyElementInherit],
    source_index: dict[str, SourceTaskRef],
    report: InheritedAssetsReport,
) -> None:
    """Hardlink key_elements/* and patch key_elements_registry.json.

    Source layout: ``key_elements/{scenes,props}/<element_name>/<view>.png``
    + ``key_elements_registry.json`` mapping element → views.
    """
    if not elements:
        return

    new_registry: dict[str, dict[str, Any]] = {}
    existing_registry_path = os.path.join(working_dir, "key_elements_registry.json")
    if os.path.exists(existing_registry_path):
        try:
            with open(existing_registry_path, "r", encoding="utf-8") as f:
                _loaded = json.load(f)
            # Normalize list → dict
            if isinstance(_loaded, list):
                new_registry = {
                    (e.get("element_id") or e.get("name", f"elem_{i}")): e
                    for i, e in enumerate(_loaded) if isinstance(e, dict)
                }
            elif isinstance(_loaded, dict):
                new_registry = _loaded
            else:
                new_registry = {}
        except json.JSONDecodeError:
            log.warning("materialize: existing key_elements_registry.json corrupted, starting fresh")
            new_registry = {}

    for ke in elements:
        final_name = ke.rename_to or ke.source_name
        src = source_index.get(ke.source_task_id)
        if src is None or not _source_task_alive(src):
            report.broken_assets.append(BrokenAssetRecord(
                type="key_element",
                name=final_name,
                reason=f"source task {ke.source_task_id} broken",
            ))
            continue

        src_dir = _find_source_key_element_dir(src.working_dir, ke.source_name)
        if src_dir is None:
            report.broken_assets.append(BrokenAssetRecord(
                type="key_element",
                name=final_name,
                reason=f"key_element directory '{ke.source_name}' not found in {ke.source_task_id}",
            ))
            continue

        # Determine target subdir (preserve scenes/ vs props/ classification)
        rel_under_key_elements = os.path.relpath(src_dir, os.path.join(src.working_dir, "key_elements"))
        # rel_under_key_elements like "scenes/Element_TaiheHall_Banquet"
        rel_parent = os.path.dirname(rel_under_key_elements)  # "scenes" or "props"
        dst_dir = os.path.join(working_dir, "key_elements", rel_parent, final_name)
        link_or_copy_tree(src_dir, dst_dir, overwrite=False)

        # Patch registry: read source registry entry, rename, fix paths
        src_registry_path = os.path.join(src.working_dir, "key_elements_registry.json")
        if os.path.exists(src_registry_path):
            try:
                with open(src_registry_path, "r", encoding="utf-8") as f:
                    src_reg = json.load(f)
                # Handle both dict (keyed by name) and list formats
                if isinstance(src_reg, list):
                    src_reg = {
                        (e.get("element_id") or e.get("name", "")): e
                        for e in src_reg if isinstance(e, dict)
                    }
                src_entry = src_reg.get(ke.source_name) if isinstance(src_reg, dict) else None
                if src_entry is not None:
                    new_entry = dict(src_entry)
                    new_entry["element_id"] = final_name
                    # Fix paths: src "key_elements/scenes/SourceName/front.png" → new path
                    new_paths: dict[str, str] = {}
                    for view, p in (new_entry.get("image_paths") or {}).items():
                        new_paths[view] = os.path.join("key_elements", rel_parent, final_name, os.path.basename(p))
                    new_entry["image_paths"] = new_paths
                    if "image_path" in new_entry and new_paths:
                        # Default to "front" view if available
                        new_entry["image_path"] = new_paths.get("front") or next(iter(new_paths.values()))
                    # 本集修订（description_override / regenerate_scene）：合并描述 +
                    # 标记 _regen_from_inherited，pipeline 会以继承图为锚重生成（保几何换状态）。
                    _ov = (getattr(ke, "description_override", None) or "").strip()
                    if _ov or getattr(ke, "regenerate_scene", False):
                        _base_desc = (new_entry.get("description") or "").strip()
                        if _ov:
                            new_entry["description"] = (
                                f"{_base_desc}\n\n【本集修订（覆盖以上冲突项）】\n{_ov}"
                                if _base_desc else _ov
                            )
                        new_entry["_regen_from_inherited"] = True
                    new_registry[final_name] = new_entry
            except (json.JSONDecodeError, OSError) as e:
                log.warning("materialize: failed to read source key_elements_registry.json: %s", e)

        report.materialized_key_elements.append(final_name)

    # Persist (only if we have entries)
    # Mark each entry as inherited so the pipeline's _extract_key_elements knows
    # NOT to treat these as "task complete" — it should still run LLM extraction
    # to discover new elements from this episode's script, then merge.
    if new_registry:
        entries = list(new_registry.values())
        for entry in entries:
            entry["_inherited"] = True
        with open(existing_registry_path, "w", encoding="utf-8") as f:
            json.dump(entries, f, ensure_ascii=False, indent=2)


def _materialize_ref_images(
    working_dir: str,
    refs: list[RefImageInherit],
    source_index: dict[str, SourceTaskRef],
    report: InheritedAssetsReport,
) -> None:
    """Hardlink script_reference_images/, renumbering to 0,1,2,... in target."""
    if not refs:
        return

    target_dir = os.path.join(working_dir, "script_reference_images")
    os.makedirs(target_dir, exist_ok=True)

    materialized = 0
    for new_idx, ref in enumerate(refs):
        src = source_index.get(ref.source_task_id)
        if src is None or not _source_task_alive(src):
            report.broken_assets.append(BrokenAssetRecord(
                type="ref_image",
                name=f"index {ref.source_index}",
                reason=f"source task {ref.source_task_id} broken",
            ))
            continue

        src_path = _find_source_ref_image(src.working_dir, ref.source_index)
        if src_path is None:
            report.broken_assets.append(BrokenAssetRecord(
                type="ref_image",
                name=f"index {ref.source_index}",
                reason=f"ref image #{ref.source_index} not found in {ref.source_task_id}",
            ))
            continue

        ext = os.path.splitext(src_path)[1] or ".png"
        dst_path = os.path.join(target_dir, f"{new_idx}{ext}")
        link_or_copy(src_path, dst_path, overwrite=False)
        materialized += 1

    report.materialized_ref_images = materialized


def _materialize_style(
    working_dir: str,
    style: StyleInherit,
    source_index: dict[str, SourceTaskRef],
    report: InheritedAssetsReport,
) -> None:
    """Inject the source's style block into the target's .temp_config.yaml.

    The pipeline reads style from .temp_config.yaml's ``style`` field. We
    use a permissive YAML round-trip: read existing target config (or empty),
    overlay the source's style field, write back.
    """
    src = source_index.get(style.source_task_id)
    if src is None or not _source_task_alive(src):
        report.broken_assets.append(BrokenAssetRecord(
            type="style",
            name="style",
            reason=f"source task {style.source_task_id} broken",
        ))
        return

    try:
        import yaml
    except ImportError:
        log.warning("materialize: PyYAML not available, skipping style injection")
        return

    # 权威来源是源 working_dir 的 style.txt（与 script.txt 一并落盘）；style **不在**
    # .temp_config.yaml 里（后者只存模型配置）。早期从 .temp_config.yaml 读 style 会
    # 永远拿到 None，于是误报 broken / "nothing to inherit"。
    from dramachain_agent.utils.task_text_assets import read_task_style

    style_value = read_task_style(src.working_dir)
    if style_value is None or style_value == "":
        log.info(
            "materialize: source %s has no persisted style (style.txt empty/absent) "
            "— nothing to inherit", style.source_task_id
        )
        return

    target_cfg_path = os.path.join(working_dir, ".temp_config.yaml")
    if os.path.exists(target_cfg_path):
        with open(target_cfg_path, "r", encoding="utf-8") as f:
            target_cfg = yaml.safe_load(f) or {}
    else:
        target_cfg = {}

    target_cfg["style"] = style_value
    with open(target_cfg_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(target_cfg, f, allow_unicode=True, sort_keys=False)

    report.style_inherited_from = style.source_task_id


def _build_portraits_registry(
    working_dir: str,
    new_chars: list[dict[str, Any]],
    report: InheritedAssetsReport,
) -> None:
    """Build/update character_portraits_registry.json from materialized portraits.

    Registry schema (per existing convention):
        {char_name: {view: {path: "<abs working_dir>/character_portraits/<idx>_<name>/<view>.png",
                            description: "..."}}}

    NOTE: ``path`` MUST be absolute, matching what the main pipeline's
    portrait stage writes (``generate_portraits_for_single_character`` returns
    ``os.path.join(self.working_dir, ...)`` paths). Downstream consumers
    (e.g. ``_build_character_reference_pairs`` → composite-grid / keyframe2v
    reference assembly) guard each path with ``os.path.exists(p)``; if we wrote
    working_dir-relative paths here, that check would FAIL whenever the pipeline
    process cwd ≠ working_dir, silently dropping every inherited character's
    portrait from the reference set (only freshly-generated characters, which
    carry absolute paths, would survive). That manifested as composite grids /
    keyframes using ONLY the scene reference for inherited characters.
    """
    registry_path = os.path.join(working_dir, "character_portraits_registry.json")
    registry: dict[str, dict[str, dict[str, str]]] = {}
    if os.path.exists(registry_path):
        try:
            with open(registry_path, "r", encoding="utf-8") as f:
                registry = json.load(f)
        except json.JSONDecodeError:
            registry = {}

    for char in new_chars:
        name = char["identifier_in_scene"]
        idx = char["idx"]
        char_dir = os.path.join("character_portraits", f"{idx}_{name}")
        char_dir_abs = os.path.join(working_dir, char_dir)

        # Only register views that actually exist on disk.
        views_present: dict[str, dict[str, str]] = {}
        for view in ("front", "side", "back"):
            view_file = f"{view}.png"
            if os.path.exists(os.path.join(char_dir_abs, view_file)):
                views_present[view] = {
                    # Absolute path — see docstring; relative paths break the
                    # downstream os.path.exists() guard when cwd ≠ working_dir.
                    "path": os.path.join(char_dir_abs, view_file),
                    "description": f"A {view} view portrait of {name}.",
                }

        # IMPORTANT: Only add to registry if ALL 3 canonical views exist.
        # Characters with only front.png (from portrait regeneration) must NOT
        # be registered — the pipeline's generate_character_portraits stage
        # checks "character in registry?" to decide whether to skip. If we
        # register a front-only character, side/back will never be generated.
        # Leaving them out means the pipeline will run generate_portraits_for_
        # single_character → skip front (candidate_0 exists) → generate side/back.
        if len(views_present) >= 3:
            registry[name] = views_present

    with open(registry_path, "w", encoding="utf-8") as f:
        json.dump(registry, f, ensure_ascii=False, indent=2)


# ─────────────────────────────────────────────────────────────────────
# Source task lookups
# ─────────────────────────────────────────────────────────────────────


def _read_source_characters(source_dir: str, cache: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Read characters.json from a source task; cache result."""
    if source_dir in cache:
        return cache[source_dir]
    chars_path = os.path.join(source_dir, "characters.json")
    if not os.path.exists(chars_path):
        cache[source_dir] = []
        return []
    try:
        with open(chars_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            cache[source_dir] = data
            return data
    except (json.JSONDecodeError, OSError) as e:
        log.warning("materialize: failed to read source characters.json (%s): %s", source_dir, e)
    cache[source_dir] = []
    return []


def _find_character(chars: list[dict[str, Any]], name: str) -> dict[str, Any] | None:
    for c in chars:
        if c.get("identifier_in_scene") == name:
            return c
    return None


def _find_source_portrait_dir(source_working_dir: str, char_name: str) -> str | None:
    """Find character_portraits/<idx>_<name>/ in the source task."""
    portraits_root = os.path.join(source_working_dir, "character_portraits")
    if not os.path.isdir(portraits_root):
        return None
    for entry in os.listdir(portraits_root):
        # Format: "{idx}_{identifier}"
        if "_" in entry:
            _, _, ident = entry.partition("_")
            if ident == char_name:
                return os.path.join(portraits_root, entry)
    return None


def _find_source_front_portrait(source_working_dir: str, char_name: str) -> str | None:
    """Resolve the source front.png absolute path for portrait regeneration."""
    char_dir = _find_source_portrait_dir(source_working_dir, char_name)
    if char_dir is None:
        return None
    candidate = os.path.join(char_dir, "front.png")
    if os.path.exists(candidate):
        return candidate
    # Fall back: any .png in the directory (legacy portrait layouts)
    for f in os.listdir(char_dir):
        if f.endswith(".png"):
            return os.path.join(char_dir, f)
    return None


def _find_source_key_element_dir(source_working_dir: str, element_name: str) -> str | None:
    """Find key_elements/{scenes,props}/<element_name>/."""
    root = os.path.join(source_working_dir, "key_elements")
    if not os.path.isdir(root):
        return None
    for sub in ("scenes", "props"):
        candidate = os.path.join(root, sub, element_name)
        if os.path.isdir(candidate):
            return candidate
    # Fall back: search one more level
    for sub_entry in os.listdir(root):
        sub_path = os.path.join(root, sub_entry)
        if os.path.isdir(sub_path):
            candidate = os.path.join(sub_path, element_name)
            if os.path.isdir(candidate):
                return candidate
    return None


def _find_source_ref_image(source_working_dir: str, source_index: int) -> str | None:
    """Find script_reference_images/<n>.<ext> in the source task."""
    ref_dir = os.path.join(source_working_dir, "script_reference_images")
    if not os.path.isdir(ref_dir):
        return None
    for ext in (".png", ".jpg", ".jpeg", ".webp"):
        candidate = os.path.join(ref_dir, f"{source_index}{ext}")
        if os.path.exists(candidate):
            return candidate
    return None


# ─────────────────────────────────────────────────────────────────────
# Marker / report I/O
# ─────────────────────────────────────────────────────────────────────


def _write_report(working_dir: str, report: InheritedAssetsReport) -> None:
    path = os.path.join(working_dir, REPORT_FILENAME)
    payload = _report_to_dict(report)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def _load_cached_report(working_dir: str) -> InheritedAssetsReport | None:
    path = os.path.join(working_dir, REPORT_FILENAME)
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        return _report_from_dict(payload)
    except (json.JSONDecodeError, OSError, KeyError, TypeError) as e:
        log.warning("materialize: cached report unreadable, will rebuild: %s", e)
        return None


def _write_marker(working_dir: str, manifest_mtime: float) -> None:
    marker_path = os.path.join(working_dir, MARKER_FILENAME)
    payload = {
        "manifest_mtime": manifest_mtime,
        "materialized_at": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime()),
    }
    with open(marker_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def _report_to_dict(report: InheritedAssetsReport) -> dict[str, Any]:
    """Convert dataclass to JSON-friendly dict (asdict handles nested dataclasses)."""
    return asdict(report)


def _report_from_dict(payload: dict[str, Any]) -> InheritedAssetsReport:
    """Best-effort reconstruction. Used for caching.

    Note: nested dataclass fields (MaterializedCharacter, BrokenAssetRecord,
    RecapStatus) come back as plain dicts after JSON round-trip; we coerce.
    """
    rep = InheritedAssetsReport(skipped=payload.get("skipped", False))
    rep.materialize_seconds = payload.get("materialize_seconds", 0.0)
    rep.portrait_regenerate_seconds = payload.get("portrait_regenerate_seconds", 0.0)
    rep.materialized_at = payload.get("materialized_at", "")
    rep.regenerated_portrait_characters = payload.get("regenerated_portrait_characters", [])
    rep.materialized_key_elements = payload.get("materialized_key_elements", [])
    rep.materialized_ref_images = payload.get("materialized_ref_images", 0)
    rep.style_inherited_from = payload.get("style_inherited_from")
    rep.source_tasks = payload.get("source_tasks", [])
    rep.broken_sources = payload.get("broken_sources", [])

    rep.materialized_characters = [
        MaterializedCharacter(**mc) for mc in payload.get("materialized_characters", [])
    ]
    rep.broken_assets = [
        BrokenAssetRecord(**ba) for ba in payload.get("broken_assets", [])
    ]
    recap_payload = payload.get("recap") or {}
    rep.recap = RecapStatus(**recap_payload) if recap_payload else RecapStatus()
    return rep


# ─────────────────────────────────────────────────────────────────────
# Broken-inheritance detection (for web UI)
# ─────────────────────────────────────────────────────────────────────


def detect_broken_inheritance(working_dir: str, transitive: bool = True) -> dict[str, Any]:
    """Detect broken inheritance for a task.

    Returns:
        {
          "direct_broken": [task_id, ...],     # manifest source whose dir is missing
          "transitive_broken": [task_id, ...], # ancestors of broken intermediates
          "transitive_path": {task_id: [intermediate_id, ...]},
        }

    Useful for the lineage badge on the task list and the warning banner on
    the inherited-assets Tab.
    """
    direct: list[str] = []
    transitive_broken: list[str] = []
    transitive_path: dict[str, list[str]] = {}

    manifest_path = os.path.join(working_dir, MANIFEST_FILENAME)
    if not os.path.exists(manifest_path):
        return {"direct_broken": [], "transitive_broken": [], "transitive_path": {}}

    try:
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest_dict = json.load(f)
        manifest = InheritedAssetsManifest.model_validate(manifest_dict)
    except Exception as e:
        log.warning("detect_broken_inheritance: cannot parse manifest: %s", e)
        return {"direct_broken": [], "transitive_broken": [], "transitive_path": {}}

    for st in manifest.source_tasks:
        if not _source_task_alive(st):
            direct.append(st.task_id)
            continue

        if transitive:
            # Recurse into the source's own manifest
            sub = detect_broken_inheritance(st.working_dir, transitive=True)
            for ancestor in sub.get("direct_broken", []) + sub.get("transitive_broken", []):
                if ancestor not in transitive_broken and ancestor not in direct:
                    transitive_broken.append(ancestor)
                    transitive_path.setdefault(ancestor, []).append(st.task_id)

    return {
        "direct_broken": direct,
        "transitive_broken": transitive_broken,
        "transitive_path": transitive_path,
    }


# ─────────────────────────────────────────────────────────────────────
# Exceptions
# ─────────────────────────────────────────────────────────────────────


class InheritedAssetsConflict(Exception):
    """Raised when the manifest has unresolvable name conflicts.

    The web form is supposed to prevent this — reaching this point means
    a bug in the form's validation or someone hand-edited the manifest.
    """


class InheritedAssetsTampering(Exception):
    """Raised when the manifest's mtime doesn't match the marker.

    The user must explicitly re-materialize via the web button, which deletes
    the marker first.
    """


__all__ = [
    "materialize_inherited_assets",
    "detect_broken_inheritance",
    "InheritedAssetsConflict",
    "InheritedAssetsTampering",
    "MANIFEST_FILENAME",
    "REPORT_FILENAME",
    "MARKER_FILENAME",
]
