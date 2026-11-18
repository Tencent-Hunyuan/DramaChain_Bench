/**
 * inherit_panel.js — 4-step wizard for cross-task asset inheritance.
 *
 * Mounted under #inherit-panel-host in the new-task form. Default collapsed.
 * Steps:
 *   1. Multi-select source tasks (candidates from /api/asset-pool/candidates)
 *   2. Paste current episode script → LLM recommend (/api/asset-pool/recommend)
 *   3. User reviews/edits recommendation draft (renders per-asset rows)
 *   4. Pick previous episode + recap option
 *
 * Final manifest is stored in window._inheritManifest. form.js reads this
 * when submitting POST /api/tasks. If panel is collapsed or no source picked,
 * window._inheritManifest stays null (= independent task = legacy behaviour).
 *
 * Step routing (decided in step 1's "下一步"):
 *   - 复用配置 active                 → skip 2-3, jump to step 4 (recap only)
 *   - state.prefillInheritManifest    → skip step 2 (LLM recommend), jump to
 *     (= 复制配置并编辑 + source       step 3 with userEdits / selectedSources /
 *        task itself had inheritance)  previousEpisodeIds pre-filled from the
 *                                      source task's manifest. Surfaces "📺 沿用上一集"
 *                                      + "🎨 重生成" badges so the user sees which
 *                                      rows are inherited from the previous episode.
 *   - default                         → standard 4-step flow
 */

(function () {
  'use strict';

  // ─── State ─────────────────────────────────────────────────────────
  // Single source of truth for the wizard's in-progress draft. Never read
  // by other modules — they read window._inheritManifest at submit time.
  const ip = {
    step: 1,
    candidates: [],         // from /api/asset-pool/candidates
    selectedSources: [],    // candidate_id[]
    inventories: [],        // SourceTaskInventory[] (compressed for LLM)
    recommendation: null,   // AssetReuseRecommendation or null on failure
    recommendError: null,
    userEdits: null,        // Mutable copy of recommendation, edited by user
    // ── Previous-episode multi-select state ──────────────────────────
    // Ordered list of candidate_ids whose script + recap + storyboard will
    // be fed into THIS episode's recap LLM. Multi-select supported so the
    // new episode can pull recap continuity from several earlier arcs.
    previousEpisodeIds: [],
    autoRecapEnabled: true,
    // Tracks which (source_task_id, source_name) entries came from the cloned
    // task's manifest (vs LLM recommendation or pristine state). Used to
    // surface "📺 沿用上一集" / "🎨 重生成" badges in step 3 so the user can
    // see at a glance which rows are pre-filled from the previous episode.
    _clonedKeys: { characters: new Set(), key_elements: new Set(), refs: new Set() },
    // ── Step 1 filter：仅显示 favorited=true 的候选 ────────────────────
    // 一般工作流是先用 ⭐ 把"想留作模板 / 想跨集复用"的任务收藏起来；做
    // 多集时勾这个开关就能屏蔽大量一次性测试任务。session-level，不持久化
    // 到 localStorage（每次重开面板都从"显示全部"开始，避免历史偏好误导）。
    showOnlyFavorites: false,
    // ── Step 1 filter：按名字搜索 + 从特定分组中选择 ────────────────────
    // searchQuery 对 task_name / subtask_name / group_name 做大小写不敏感子串
    // 匹配；groupFilter='' 表示全部分组，'__none__' 表示未分组，其余为具体组名。
    // 三个 filter（收藏 / 搜索 / 分组）叠加生效。session-level，不持久化。
    searchQuery: '',
    groupFilter: '',
    _searchComposing: false,  // IME 拼音组合期间暂不触发过滤
  };

  // ─── Helpers ───────────────────────────────────────────────────────
  // Resolve a candidate_id (tid::subtask_name) to a human-readable display
  // label. Format: "task_name / subtask_name". Falls back to the raw
  // candidate_id when the candidate isn't in ip.candidates (e.g., a stale
  // reference to a deleted task).
  function _candidateLabel(cid) {
    if (!cid) return '';
    const c = (ip.candidates || []).find(x => x.candidate_id === cid);
    if (!c) return cid;
    return `${c.task_name || c.task_id || ''} / ${c.subtask_name || ''}`.replace(/^ \/ | \/ $/g, '');
  }

  window.toggleInheritPanel = function () {
    const body = document.getElementById('inherit-panel-body');
    const arrow = document.getElementById('inherit-panel-arrow');
    if (!body) return;
    const open = body.style.display === 'none';
    body.style.display = open ? 'block' : 'none';
    arrow.textContent = open ? '▼ 收起' : '▶ 展开';
    if (open && ip.step === 1) renderStep1();
    if (!open) {
      // Collapsing the panel discards the in-progress draft. Use refresh
      // semantics so the next open starts clean. Cloned-manifest prefill is
      // preserved in state.prefillInheritManifest so a subsequent re-open
      // restores it (user can collapse by accident without losing context).
      ip.step = 1;
      ip.selectedSources = [];
      ip.recommendation = null;
      ip.userEdits = null;
      ip.previousEpisodeIds = [];
      ip.autoRecapEnabled = true;
      ip._clonedKeys = { characters: new Set(), key_elements: new Set(), refs: new Set() };
      ip.searchQuery = '';
      ip.groupFilter = '';
      window._inheritManifest = null;
      // 丢弃继承草稿 → 解除多集继承造成的风格 / 台词语言锁定。reuse active 时
      // 锁定来自复用源（非本面板），保持不动。
      if (!_isReuseActive() && typeof window._unlockStyleLanguage === 'function') {
        window._unlockStyleLanguage();
      }
    }
  };

  // 彻底重置继承面板：清空草稿 + 已生成清单 + prefill，折叠面板并解除风格/语言锁定。
  // 供「切换为自定义子任务模式」等场景调用——custom 模式不适用多集继承，需保证
  // 不残留 inherited_assets 被提交。
  window.resetInheritPanel = function () {
    ip.step = 1;
    ip.selectedSources = [];
    ip.recommendation = null;
    ip.userEdits = null;
    ip.previousEpisodeIds = [];
    ip.autoRecapEnabled = true;
    ip._clonedKeys = { characters: new Set(), key_elements: new Set(), refs: new Set() };
    ip.searchQuery = '';
    ip.groupFilter = '';
    window._inheritManifest = null;
    if (typeof state !== 'undefined' && state) state.prefillInheritManifest = null;
    const body = document.getElementById('inherit-panel-body');
    const arrow = document.getElementById('inherit-panel-arrow');
    if (body) { body.style.display = 'none'; body.innerHTML = ''; }
    if (arrow) arrow.textContent = '▶ 展开';
    if (!_isReuseActive() && typeof window._unlockStyleLanguage === 'function') {
      window._unlockStyleLanguage();
    }
  };

  // ─── Cloned-manifest prefill ───────────────────────────────────────
  //
  // When the user clicks "复制配置并编辑" on a task that used the inheritance
  // feature, helpers.js::cloneTaskConfig stashes the source task's manifest
  // into state.prefillInheritManifest.
  //
  // The prefill MUST cover BOTH paths of "where did the previous task's
  // assets come from":
  //   A) Inherited via manifest from an earlier task (e.g. ep2 inherits 3 chars
  //      + 1 scene from ep1's manifest)
  //   B) Generated fresh by the previous task's own LLM stages (e.g. ep2's own
  //      character_extractor added 春桃 + key_elements_extractor added 4 new
  //      scenes that aren't in ep2's manifest)
  //
  // If we only pre-fill from the manifest (path A), the user's new task will
  // re-generate path B assets from scratch because nothing pre-checks them in
  // step 3. This is the root cause of "环境不能正确复制，会重新生成":
  // ep2's manifest declared only 1 scene from ep1; the 4 scenes ep2 generated
  // itself were nowhere in the prefill, so the new task ran key_elements
  // extraction + image gen for them again.
  //
  // The fix: use the cloned task ITSELF as the inheritance source. Its
  // working_dir already contains both A and B assets (path A as hardlinks
  // from the upstream original, path B as fresh files). We pre-check every
  // char / scene / ref image from the cloned task's inventory, and layer the
  // manifest's per-character settings (regenerate_portrait + static_features
  // override + rename) on top by source_name match.
  async function _applyClonedManifestPrefill() {
    const srcTid = (typeof state !== 'undefined' && state.prefillConfig &&
                    state.prefillConfig._source_task_id) || null;
    if (!srcTid) return false;
    const manifest = (typeof state !== 'undefined' && state.prefillInheritManifest) || null;

    // Find the cloned task's primary candidate. iter_task_metas-driven /api/
    // asset-pool/candidates only includes finished single-subtask entries, so
    // there should be at most one candidate per tid. Take the first match.
    const clonedCandidate = ip.candidates.find(c => c.task_id === srcTid);
    if (!clonedCandidate) return false;

    // Fetch the cloned task's full inventory — this is the union of items
    // it ever inherited + items it generated. The /api/asset-pool/preview
    // route reads characters.json + key_elements_registry.json + the script
    // reference images dir, which after the pipeline runs contain BOTH inherited
    // and newly-generated assets in flat form.
    let clonedInv = null;
    try {
      const prev = await api('/api/asset-pool/preview', {
        method: 'POST',
        body: JSON.stringify({ task_ids: [clonedCandidate.candidate_id] }),
      });
      clonedInv = (prev.inventories || [])[0];
    } catch (e) {
      console.warn('inherit prefill: cloned task inventory load failed', e);
      return false;
    }
    if (!clonedInv) return false;

    // CRITICAL — we deliberately do NOT carry manifest's per-character
    // regenerate_portrait / static_features_override / rename_to into the new
    // userEdits, even though we have them available in the cloned manifest:
    //
    //   - static_features_override: the override text was already MERGED into
    //     the cloned task's characters.json during its run (see
    //     merge_static_features → appends a "【本集修订】" marker section).
    //     Re-applying it on the new task would duplicate the marker section,
    //     producing nested 【本集修订】 ... 【本集修订】... fragments.
    //
    //   - regenerate_portrait: the cloned task already DID the portrait
    //     regeneration; its character_portraits/ contains the regen'd front.png.
    //     If we re-set the flag, the new task would regenerate again from
    //     scratch (using the already-regen'd portrait as reference). This is
    //     pure waste — and the random sampling means the result drifts.
    //     The user simply wants to hardlink the already-regenerated portrait.
    //
    //   - rename_to: the cloned task's characters.json already uses the
    //     renamed name as identifier_in_scene. The inventory exposes that
    //     post-rename name directly; re-applying rename_to would rename it again.
    //
    // These manifest fields describe what the PREVIOUS task DID. Once that work
    // is materialized into the cloned task's working_dir, the new task should
    // just hardlink the result — no need to redo the transformations. If the
    // user wants a further evolution (new costume in this episode), they can
    // manually check "形象有演变" + "重生成 portrait" in step 3.
    const userEdits = _emptyEditDraft();
    const clonedKeys = { characters: new Set(), key_elements: new Set(), refs: new Set() };
    const stid = clonedCandidate.candidate_id;

    // All characters → carry=true, source = cloned task. Invisible characters
    // (e.g. 陆文渊 with is_visible=False) are included — their portraits are
    // skipped by the materialize layer anyway, and excluding them would break
    // downstream identifier-by-name lookups.
    for (const c of (clonedInv.characters || [])) {
      userEdits.characters.push({
        source_task_id: stid,
        source_name: c.name,
        recommended_carry: true,
        recommended_rename_to: null,
        recommended_static_features_override: null,
        recommended_regenerate_portrait: false,
        confidence: 1.0,
        reason: '沿用上一集',
      });
      clonedKeys.characters.add(`${stid}__${c.name}`);
    }

    // All key_elements (场景/道具) → carry=true, source = cloned task.
    // This is the critical fix for "环境不能正确复制" — every scene the
    // cloned task ended up with gets pre-checked, including those it
    // generated itself (which the manifest doesn't list).
    for (const ke of (clonedInv.key_elements || [])) {
      userEdits.key_elements.push({
        source_task_id: stid,
        source_name: ke.name,
        recommended_carry: true,
        confidence: 1.0,
        reason: '沿用上一集',
      });
      clonedKeys.key_elements.add(`${stid}__${ke.name}`);
    }

    // All script_reference_images → carry=true, source = cloned task.
    for (const ri of (clonedInv.script_reference_images || [])) {
      userEdits.script_reference_images.push({
        source_task_id: stid,
        source_index: ri.index,
        recommended_carry: true,
        confidence: 1.0,
        reason: '沿用上一集',
      });
      clonedKeys.refs.add(`${stid}__${ri.index}`);
    }

    // Global style: inherit from cloned task (it already contains the style
    // from the original source if it inherited one, or its own if independent).
    userEdits.style.recommended_source_task_id = stid;
    userEdits.style.confidence = 1.0;
    userEdits.style.reason = '沿用上一集';
    userEdits.overall_reasoning = '已从「复制配置并编辑」源任务自动预填全部继承条目（' +
      `${userEdits.characters.length} 角色 / ${userEdits.key_elements.length} 场景 / ` +
      `${userEdits.script_reference_images.length} 参考图），可在下方按需调整。`;

    // selectedSources for step 1: include the cloned task by default. If the
    // cloned manifest pointed at any previous_episodes (e.g. ep1 → recap source),
    // include them too so step 4's previous_episode checklist can preselect them.
    // Backward-compat: manifests written before multi-select shipped only have
    // the singular ``previous_episode`` field — fold that into the plural list.
    const clonedPrevList = _extractPrevEpisodesFromManifest(manifest);
    const selSet = new Set([stid]);
    for (const pe of clonedPrevList) {
      if (pe && pe.source_task_id) selSet.add(pe.source_task_id);
    }
    ip.selectedSources = Array.from(selSet);
    ip.userEdits = userEdits;
    ip.recommendation = null;
    ip.recommendError = null;
    ip._clonedKeys = clonedKeys;
    ip._clonedCandidateId = stid;

    // previous_episodes + auto_recap_enabled — preserve the chain from the
    // cloned task's manifest. User can change in step 4 if making a successor
    // episode (vs. a same-level variant). auto_recap_enabled is OFF only if
    // EVERY entry was disabled (the strictest interpretation — a single
    // auto-enabled entry implies the user wants LLM to do the recap).
    if (clonedPrevList.length) {
      ip.previousEpisodeIds = clonedPrevList
        .map(pe => pe.source_task_id)
        .filter(Boolean);
      ip.autoRecapEnabled = clonedPrevList.some(pe => pe.auto_recap_enabled !== false);
    }

    return true;
  }

  // Pull the previous-episode list out of a manifest in a form-agnostic way.
  // Newer manifests use ``previous_episodes`` (plural list); older ones used
  // ``previous_episode`` (singular object). Returns a flat list of objects
  // matching the singular schema, in declaration order.
  function _extractPrevEpisodesFromManifest(manifest) {
    if (!manifest) return [];
    if (Array.isArray(manifest.previous_episodes) && manifest.previous_episodes.length) {
      return manifest.previous_episodes.filter(Boolean);
    }
    if (manifest.previous_episode && manifest.previous_episode.source_task_id) {
      return [manifest.previous_episode];
    }
    return [];
  }

  // ─── Step 1: candidate picker ──────────────────────────────────────

  // Apply the three step-1 filters (收藏 / 关键字 / 分组) to ip.candidates.
  // Pure read of ip state — never mutates ip.candidates. Returns a new array.
  function _filterCandidates() {
    let list = ip.candidates || [];
    if (ip.showOnlyFavorites) list = list.filter(c => c.favorited);
    if (ip.groupFilter === '__none__') {
      list = list.filter(c => !c.group_name);
    } else if (ip.groupFilter) {
      list = list.filter(c => c.group_name === ip.groupFilter);
    }
    const q = (ip.searchQuery || '').trim().toLowerCase();
    if (q) {
      list = list.filter(c =>
        String(c.task_name || '').toLowerCase().includes(q) ||
        String(c.subtask_name || '').toLowerCase().includes(q) ||
        String(c.group_name || '').toLowerCase().includes(q)
      );
    }
    return list;
  }

  // Count line under the filter bar: 显示 N / 共 M（★ F）· 已选 S
  function _candidateCountText(visibleCount, favTotal) {
    const total = (ip.candidates || []).length;
    const fav = (typeof favTotal === 'number')
      ? favTotal
      : (ip.candidates || []).filter(c => c.favorited).length;
    const sel = (ip.selectedSources || []).length;
    return `显示 ${visibleCount} / 共 ${total} 个（★ ${fav}）· 已选 ${sel}`;
  }

  // Render the candidate rows (innerHTML for #ip-candidate-list). Checked state
  // is driven by ip.selectedSources so it survives filter / search re-renders.
  function _renderCandidateRows(visibleCandidates) {
    if (!visibleCandidates.length) {
      const noFilters = !ip.searchQuery && !ip.groupFilter;
      const reason = (ip.showOnlyFavorites && noFilters)
        ? '没有已收藏的候选任务（任务列表里点 ☆ 把任务收藏，刷新本面板后即可在这里选）'
        : (noFilters ? '无候选任务'
          : '没有符合条件的候选任务（试试清空搜索 / 切换分组 / 取消「仅收藏」）');
      return `<div style="color:var(--text-2);padding:8px;font-size:12px">${reason}</div>`;
    }
    return visibleCandidates.map(c => `
      <label style="display:flex;align-items:center;gap:8px;padding:4px 6px;cursor:pointer">
        <input type="checkbox" data-cid="${escapeHtml(c.candidate_id)}" ${ip.selectedSources.includes(c.candidate_id) ? 'checked' : ''} onchange="window._ipToggleCandidate(this)">
        <span style="flex:1">
          ${c.favorited ? '<span style="color:#f5a623;margin-right:4px" title="已收藏任务">★</span>' : ''}
          <span style="font-weight:500">${escapeHtml(c.task_name)}</span>
          <span style="color:var(--text-2);margin-left:8px;font-size:12px">/${escapeHtml(c.subtask_name)}</span>
          ${c.group_name ? `<span style="margin-left:8px;font-size:11px;color:#1d39c4;background:#f0f5ff;border:1px solid #adc6ff;border-radius:3px;padding:0 5px" title="分组「${escapeHtml(c.group_name)}」">#${escapeHtml(c.group_name)}</span>` : ''}
          <span style="color:var(--text-2);margin-left:8px;font-size:11px">${c.ended_at || ''}</span>
        </span>
        ${c.has_inheritance ? '<span style="font-size:11px;color:#888" title="该任务自身也继承了上游">🔗</span>' : ''}
      </label>
    `).join('');
  }

  // Re-render only the candidate list container + count line (keeps the search
  // box / dropdown DOM intact, so input focus is preserved while typing).
  function _ipRefreshCandidateList() {
    const visible = _filterCandidates();
    const listEl = document.getElementById('ip-candidate-list');
    if (listEl) listEl.innerHTML = _renderCandidateRows(visible);
    _ipUpdateSelectedHint(visible.length);
  }

  function _ipUpdateSelectedHint(visibleCount) {
    const countEl = document.getElementById('ip-candidate-count');
    if (!countEl) return;
    const vc = (typeof visibleCount === 'number') ? visibleCount : _filterCandidates().length;
    countEl.innerHTML = _candidateCountText(vc);
  }

  async function renderStep1() {
    const host = document.getElementById('inherit-panel-body');
    host.innerHTML = `<div style="color:var(--text-2)">正在加载历史任务...</div>`;
    try {
      ip.candidates = await api('/api/asset-pool/candidates');
    } catch (e) {
      host.innerHTML = `<div style="color:#c00">加载失败：${e.message}</div>`;
      return;
    }
    if (!ip.candidates.length) {
      host.innerHTML = `<div style="color:var(--text-2)">尚无 finished 状态的历史任务可作为继承源。</div>`;
      return;
    }

    // Apply cloned-manifest prefill (if any). Idempotent — re-applies on
    // re-open. Sets ip.selectedSources / ip.userEdits / ip.previousEpisodeIds
    // so that the manifest's character / key_element / refs / previous_episode
    // selections survive into steps 3 & 4 without going through LLM recommend.
    // Async because it loads the cloned task's full inventory to capture both
    // inherited assets AND assets the cloned task generated itself.
    const prefillApplied = await _applyClonedManifestPrefill();

    // 候选过滤：收藏 + 关键字搜索 + 分组筛选三者叠加。filter 不修改原数组
    //（用户随时能切回全集）。勾选状态由 ip.selectedSources 驱动，并在每个
    // checkbox 的 onchange 里实时维护（见 _ipToggleCandidate）；因此切换
    // filter / 搜索后即使某些已选项被隐藏，提交时仍会带上——_ipNext 直接读
    // ip.selectedSources，不再从 DOM 现场扫描。
    const favTotal = ip.candidates.filter(c => c.favorited).length;
    const groupNames = Array.from(
      new Set(ip.candidates.map(c => c.group_name).filter(Boolean))
    ).sort((a, b) => String(a).localeCompare(String(b), 'zh'));
    const ungroupedTotal = ip.candidates.filter(c => !c.group_name).length;
    const _groupCount = (g) => ip.candidates.filter(c => c.group_name === g).length;

    const visibleCandidates = _filterCandidates();

    host.innerHTML = `
      <div style="font-weight:500;margin-bottom:6px">步骤 1 — 选择历史源任务（多选）</div>
      <div style="font-size:12px;color:var(--text-2);margin-bottom:8px">
        勾选作为本集资产池的历史 episode（角色/场景/参考图/style 都从这里挑）；支持按名字搜索 + 从特定分组中筛选。
      </div>
      ${prefillApplied ? `<div style="background:#e6fffb;border:1px solid #87e8de;padding:8px;border-radius:4px;font-size:12px;margin-bottom:8px;color:#08979c">
        📺 检测到「复制配置并编辑」— 已自动预填上一集的继承设置（${ip.userEdits.characters.length} 角色 / ${ip.userEdits.key_elements.length} 场景 / ${ip.userEdits.script_reference_images.length} 参考图${(ip.previousEpisodeIds && ip.previousEpisodeIds.length) ? ` + ${ip.previousEpisodeIds.length} 集前情来源` : ''}）。下一步将跳过 LLM 推荐，直接进入审核界面。
      </div>` : ''}
      ${_isReuseActive() ? `<div style="background:#f0f5ff;border:1px solid #adc6ff;padding:8px;border-radius:4px;font-size:12px;margin-bottom:8px;color:#1d39c4">
        💡 检测到已启用「复用配置」— 角色/场景/参考图已由复用源提供，此处仅需选择上一集来源（用于生成前情提要）。步骤 2-3（LLM 推荐 + 审核）将被跳过。
      </div>` : ''}
      <div style="display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin-bottom:6px">
        <input type="search" id="ip-search" value="${escapeHtml(ip.searchQuery || '')}"
               placeholder="🔍 搜索任务名 / 子任务名 / 分组"
               oninput="window._ipApplyFilters()"
               oncompositionstart="window._ipSearchComposition(true)"
               oncompositionend="window._ipSearchComposition(false)"
               style="flex:1;min-width:200px;font-size:12px;padding:4px 10px;background:var(--bg-0);color:var(--text-0);border:1px solid var(--border);border-radius:4px">
        <select id="ip-group-filter" onchange="window._ipApplyFilters()"
                style="font-size:12px;padding:4px 8px;background:var(--bg-0);color:var(--text-0);border:1px solid var(--border);border-radius:4px;max-width:220px">
          <option value=""${ip.groupFilter === '' ? ' selected' : ''}>🗂️ 全部分组</option>
          ${ungroupedTotal ? `<option value="__none__"${ip.groupFilter === '__none__' ? ' selected' : ''}>未分组 (${ungroupedTotal})</option>` : ''}
          ${groupNames.map(g => `<option value="${escapeHtml(g)}"${ip.groupFilter === g ? ' selected' : ''}>#${escapeHtml(g)} (${_groupCount(g)})</option>`).join('')}
        </select>
      </div>
      <div style="display:flex;align-items:center;gap:8px;margin-bottom:6px;font-size:12px">
        <label style="display:flex;align-items:center;gap:6px;cursor:pointer">
          <input type="checkbox" id="ip-fav-only" ${ip.showOnlyFavorites ? 'checked' : ''} onchange="window._ipApplyFilters()">
          <span>仅从收藏任务中选择 <span style="color:#f5a623">★</span></span>
        </label>
        <span id="ip-candidate-count" style="color:var(--text-2);font-size:11px">${_candidateCountText(visibleCandidates.length, favTotal)}</span>
      </div>
      <div id="ip-candidate-list" style="max-height:240px;overflow:auto;border:1px solid var(--border);border-radius:4px;padding:6px">
        ${_renderCandidateRows(visibleCandidates)}
      </div>
      <div style="margin-top:10px;text-align:right">
        <button type="button" class="btn btn-primary btn-sm" onclick="window._ipNext()">下一步 →</button>
      </div>
    `;

    // 三个 filter 控件共用一个处理器：读回 DOM 当前值 → 写入 ip 状态 → 仅重渲
    // 候选列表容器（#ip-candidate-list）+ 计数行。搜索框 / 下拉本身不重建，
    // 故输入焦点不丢失。
    window._ipApplyFilters = () => {
      if (ip._searchComposing) return;  // IME 拼音组合期间不触发
      const s = document.getElementById('ip-search');
      const g = document.getElementById('ip-group-filter');
      const f = document.getElementById('ip-fav-only');
      ip.searchQuery = s ? s.value : '';
      ip.groupFilter = g ? g.value : '';
      ip.showOnlyFavorites = !!(f && f.checked);
      _ipRefreshCandidateList();
    };
    window._ipSearchComposition = (started) => {
      ip._searchComposing = !!started;
      if (!started) window._ipApplyFilters();
    };
    // checkbox onchange → 实时维护 ip.selectedSources（被 filter 隐藏的已选项
    // 也保留，避免"选了几个 → 再搜别的 → 之前的丢了"的反直觉行为）。
    window._ipToggleCandidate = (el) => {
      const cid = el && el.getAttribute('data-cid');
      if (typeof cid !== 'string' || !cid.length) return;
      if (el.checked) {
        if (!ip.selectedSources.includes(cid)) ip.selectedSources.push(cid);
      } else {
        ip.selectedSources = ip.selectedSources.filter(x => x !== cid);
      }
      _ipUpdateSelectedHint();
    };

    window._ipNext = async () => {
      // selectedSources 已由 checkbox onchange 实时维护（含被 filter 隐藏的项），
      // 直接使用；过滤掉空 / 非字符串 id 做兜底，保证只提交真候选 id。
      ip.selectedSources = (ip.selectedSources || [])
        .filter(cid => typeof cid === 'string' && cid.length > 0);
      if (!ip.selectedSources.length) {
        alert('请至少勾选 1 个源任务，或收起本面板（视为独立集）');
        return;
      }
      // If reuse is active (复用配置), characters/key_elements/portraits are
      // already handled by copy_reuse_artifacts. Skip steps 2-3 (LLM recommend
      // + review) and go directly to step 4 (recap options only).
      //
      // If a cloned-manifest prefill is present (no reuse), skip the LLM
      // recommend step (2) since the user has explicit prior settings — go
      // directly to step 3 so they can review & adjust the carry / 重生成
      // checkboxes. They can still cancel and pick new sources without re-
      // running the LLM. Inventories are still needed for step 3 rendering,
      // so we load them here.
      if (_isReuseActive()) {
        ip.step = 4;
        if (!ip.userEdits) ip.userEdits = _emptyEditDraft();
        renderStep4();
      } else if (prefillApplied) {
        // Scope inventory load for step 3:
        //   - Include the cloned task (its assets are what we want to review)
        //   - Include any source the user manually added in step 1
        //   - Exclude previous_episode-only sources (e.g. ep1 when cloning ep2):
        //     ep2 already contains ep1's inherited assets as hardlinks, so showing
        //     ep1's inventory would duplicate every inherited character/scene in
        //     the step 3 review. ep1 stays in selectedSources purely so step 4's
        //     previous_episode checklist can preselect it. Multi-select aware:
        //     every entry of previousEpisodeIds that is NOT the cloned task is
        //     a "recap-only" source.
        const prevOnlySet = new Set(
          (ip.previousEpisodeIds || []).filter(id => id !== ip._clonedCandidateId)
        );
        const finalTargets = ip.selectedSources.filter(s => !prevOnlySet.has(s));
        try {
          const prev = await api('/api/asset-pool/preview', {
            method: 'POST',
            body: JSON.stringify({ task_ids: finalTargets.length ? finalTargets : ip.selectedSources }),
          });
          ip.inventories = prev.inventories || [];
          ip.step = 3;
          renderStep3();
        } catch (e) {
          alert('加载源任务清单失败：' + e.message);
        }
      } else {
        ip.step = 2;
        renderStep2();
      }
    };
  }

  // ─── Step 2: auto-read script from form + trigger LLM recommend ──────

  function _getSelectedScriptText() {
    // Read the script text from the user's selection in the "示例剧本" section.
    // state.scripts holds all loaded script objects; checked checkboxes have value=id.
    const checkedIds = Array.from(document.querySelectorAll('input[name="scripts"]:checked'))
      .map(el => el.value);
    if (!checkedIds.length) return '';
    // `state` is declared with `let` in state.js — accessible in the same global
    // lexical scope but NOT via window.state.
    const scripts = (typeof state !== 'undefined' && state.scripts) || [];
    // Concatenate all selected scripts (multi-script tasks possible, but usually 1)
    const texts = checkedIds.map(id => {
      const s = scripts.find(x => x.id === id);
      return s ? (s.script || '') : '';
    }).filter(Boolean);
    return texts.join('\n\n---\n\n');
  }

  function renderStep2() {
    const host = document.getElementById('inherit-panel-body');
    // Auto-read from the form's selected script(s)
    const formScript = _getSelectedScriptText();

    if (!formScript) {
      // No script selected — prompt user to go select one first
      host.innerHTML = `
        <div style="font-weight:500;margin-bottom:6px">步骤 2 / 4 — 读取本集剧本，让 LLM 推荐复用项</div>
        <div style="background:#fff7e6;border:1px solid #ffd591;padding:12px;border-radius:6px;margin-bottom:10px">
          <div style="font-weight:500;color:#d46b08;margin-bottom:6px">⚠ 请先在上方「示例剧本」栏中选择本集剧本</div>
          <div style="font-size:12px;color:var(--text-1);line-height:1.6">
            LLM 需要读取本集剧本内容才能判断哪些角色和场景应该复用。<br>
            请向上滚动到「示例剧本」区域，勾选本集要使用的剧本后，再回来点击下方按钮。
          </div>
        </div>
        <div style="display:flex;gap:8px;justify-content:space-between">
          <button type="button" class="btn btn-sm" onclick="window._ipBack()">← 上一步</button>
          <button type="button" class="btn btn-primary btn-sm" onclick="window._ipRetryStep2()">已选好剧本，继续</button>
        </div>
      `;
      window._ipBack = () => { ip.step = 1; renderStep1(); };
      window._ipRetryStep2 = () => { renderStep2(); };
      return;
    }

    host.innerHTML = `
      <div style="font-weight:500;margin-bottom:6px">步骤 2 / 4 — 基于本集剧本生成复用推荐</div>
      <div style="font-size:12px;color:var(--text-2);margin-bottom:8px">
        已自动读取你在「示例剧本」栏中选择的剧本内容（${formScript.length} 字）。LLM 会基于剧本判断哪些角色/元素该带过来；你将在下一步审核并修改它的建议。
      </div>
      <details style="border:1px solid var(--border);border-radius:4px;margin-bottom:10px">
        <summary style="cursor:pointer;padding:8px;font-size:12px;color:var(--text-2)">📄 查看剧本内容（${formScript.length} 字）</summary>
        <div style="max-height:200px;overflow-y:auto;padding:8px;font-size:12px;color:var(--text-1);white-space:pre-wrap;line-height:1.6;background:var(--bg-0)">${escapeHtml(formScript)}</div>
      </details>
      <div style="display:flex;gap:8px;justify-content:space-between">
        <button type="button" class="btn btn-sm" onclick="window._ipBack()">← 上一步</button>
        <button type="button" class="btn btn-primary btn-sm" onclick="window._ipRecommend()">生成复用推荐</button>
      </div>
      <div id="ip-recommend-status" style="margin-top:8px;font-size:12px;color:var(--text-2)"></div>
    `;
    window._ipBack = () => { ip.step = 1; renderStep1(); };
    window._ipRecommend = async () => {
      const script = formScript;
      const status = document.getElementById('ip-recommend-status');
      status.textContent = '⏳ 正在分析剧本与资产池...';
      try {
        // 让推荐器跟随任务表单当前选择的 LLM（取第一个勾选项）；为空时后端
        // 用安全默认（gpt）；未勾选 LLM 时不绑定特定厂商。
        let _selLlm = null;
        try {
          const _checked = document.querySelector('input[name="llm"]:checked');
          if (_checked && _checked.value) _selLlm = _checked.value;
        } catch (_e) { _selLlm = null; }
        const resp = await api('/api/asset-pool/recommend', {
          method: 'POST',
          body: JSON.stringify({
            source_task_ids: ip.selectedSources,
            current_episode_script: script,
            previous_episode_task_id: null,
            llm: _selLlm,
          }),
        });
        ip.recommendation = resp.recommendation;
        ip.recommendError = resp.error;
        ip.userEdits = resp.recommendation ? structuredClone(resp.recommendation) : _emptyEditDraft();
        ip._currentScript = script;

        // Pull inventories so we have the static_features text for rendering
        const prev = await api('/api/asset-pool/preview', {
          method: 'POST',
          body: JSON.stringify({ task_ids: ip.selectedSources }),
        });
        ip.inventories = prev.inventories || [];
        ip.step = 3;
        renderStep3();
      } catch (e) {
        // 防御：e 可能是 Error / plain object / string；统一摘出可读的消息。
        // 之前直接 ${escapeHtml(e.message)}，当 e.message 本身已经被错误地
        // 强转过（如 FastAPI 422 → array stringified → "[object Object]"）时
        // 会显示成无用的 "[object Object]"。
        const _msg = (e && (e.message || e.error || e.detail)) || String(e || '未知错误');
        status.innerHTML = `<span style="color:#c00">推荐生成失败：${escapeHtml(_msg)}</span> — 已切换为手动模式 <button type="button" class="btn btn-sm" onclick="window._ipManual()">手动配置</button>`;
      }
    };
    window._ipManual = () => {
      // Manual fallback: build empty edit draft and skip step 3 to step 4.
      ip.recommendation = null;
      ip.recommendError = '推荐 LLM 不可用';
      ip.userEdits = _emptyEditDraft();
      ip.step = 3;
      renderStep3();
    };
  }

  function _emptyEditDraft() {
    return {
      characters: [],
      key_elements: [],
      script_reference_images: [],
      style: { recommended_source_task_id: null, confidence: 0, reason: '' },
      overall_reasoning: '',
    };
  }

  // ─── Step 3: review + edit recommendation ──────────────────────────

  function renderStep3() {
    const host = document.getElementById('inherit-panel-body');
    const rec = ip.recommendation;
    const edit = ip.userEdits;

    // Build a flat list of candidate characters (from inventories) with
    // the recommendation's verdict pre-applied to each.
    const allCharRows = [];
    for (const inv of ip.inventories) {
      for (const c of inv.characters || []) {
        const r = (rec?.characters || []).find(x => x.source_task_id === inv.task_id && x.source_name === c.name);
        const e = (edit.characters || []).find(x => x.source_task_id === inv.task_id && x.source_name === c.name);
        allCharRows.push({
          source_task_id: inv.task_id,
          source_task_name: inv.task_name,
          source_name: c.name,
          static_features: c.static_features,
          rec: r || null,
          edit: e || _defaultCharEdit(inv.task_id, c.name),
        });
      }
    }

    const allKeRows = [];
    for (const inv of ip.inventories) {
      for (const ke of inv.key_elements || []) {
        const r = (rec?.key_elements || []).find(x => x.source_task_id === inv.task_id && x.source_name === ke.name);
        const e = (edit.key_elements || []).find(x => x.source_task_id === inv.task_id && x.source_name === ke.name);
        allKeRows.push({
          source_task_id: inv.task_id,
          source_name: ke.name,
          description: ke.description,
          rec: r || null,
          edit: e || { source_task_id: inv.task_id, source_name: ke.name, recommended_carry: false, recommended_rename_to: null },
        });
      }
    }

    const allRefRows = [];
    for (const inv of ip.inventories) {
      for (const ri of inv.script_reference_images || []) {
        const r = (rec?.script_reference_images || []).find(x => x.source_task_id === inv.task_id && x.source_index === ri.index);
        const e = (edit.script_reference_images || []).find(x => x.source_task_id === inv.task_id && x.source_index === ri.index);
        allRefRows.push({
          source_task_id: inv.task_id,
          source_index: ri.index,
          rec: r || null,
          edit: e || { source_task_id: inv.task_id, source_index: ri.index, recommended_carry: false },
        });
      }
    }

    const styleSources = ip.inventories.map(i => i.task_id);
    // Pre-selected style: prefer cloned-manifest's choice (in userEdits),
    // fall back to LLM recommendation. Without this fallback, the dropdown
    // would lose the prefilled style on first render of step 3.
    const recommendedStyleId = (edit?.style?.recommended_source_task_id) || rec?.style?.recommended_source_task_id || null;

    // Step 3's header / back button text depends on how we got here:
    //   - Came from step 2 (LLM recommend) → "重新粘贴剧本" goes back to step 2
    //   - Came from step 1 directly (cloned-manifest prefill) → "重新选源" → step 1
    // Distinguish via ip.recommendation existing (LLM ran) vs not.
    const cameFromLLMRec = ip.recommendation !== null;
    const overallReason = rec?.overall_reasoning || edit?.overall_reasoning || '';

    host.innerHTML = `
      <div style="font-weight:500;margin-bottom:6px">${cameFromLLMRec ? '步骤 3 / 4 — 审核 LLM 推荐并修改' : '步骤 2 / 3 — 审核并修改继承条目'}</div>
      ${ip.recommendError ? `<div style="background:#fff7e6;border:1px solid #ffd591;padding:8px;border-radius:4px;font-size:12px;margin-bottom:8px">⚠ ${escapeHtml(ip.recommendError)}（手动模式：所有项默认未勾选）</div>` : ''}
      ${overallReason ? `<div style="background:#f0f5ff;border-left:3px solid #2f54eb;padding:8px;font-size:12px;margin-bottom:10px">💬 ${escapeHtml(overallReason)}</div>` : ''}

      <details open style="margin-bottom:10px">
        <summary style="cursor:pointer;font-weight:500">角色 (${allCharRows.length})</summary>
        <div id="ip-char-rows" style="border:1px solid var(--border);border-radius:4px;padding:6px;margin-top:6px">
          ${allCharRows.length ? allCharRows.map((row, i) => _renderCharRow(row, i)).join('') : '<div style="color:var(--text-2);padding:6px">无</div>'}
        </div>
      </details>

      <details ${allKeRows.some(r => r.edit?.recommended_carry) ? 'open' : ''} style="margin-bottom:10px">
        <summary style="cursor:pointer;font-weight:500">${_keLabel()} (${allKeRows.length})</summary>
        <div id="ip-ke-rows" style="border:1px solid var(--border);border-radius:4px;padding:6px;margin-top:6px">
          ${allKeRows.length ? allKeRows.map((row, i) => _renderKeRow(row, i)).join('') : '<div style="color:var(--text-2);padding:6px">无</div>'}
        </div>
      </details>

      <details style="margin-bottom:10px">
        <summary style="cursor:pointer;font-weight:500">脚本参考图 (${allRefRows.length})</summary>
        <div id="ip-ref-rows" style="border:1px solid var(--border);border-radius:4px;padding:6px;margin-top:6px">
          ${allRefRows.length ? allRefRows.map((row, i) => _renderRefRow(row, i)).join('') : '<div style="color:var(--text-2);padding:6px">无</div>'}
        </div>
      </details>

      <div style="border:1px solid var(--border);border-radius:4px;padding:8px;margin-bottom:10px">
        <div style="font-weight:500;margin-bottom:4px">全局 Style</div>
        <div style="font-size:12px;color:var(--text-2);margin-bottom:6px">${(rec?.style?.reason || edit?.style?.reason) ? '💬 ' + escapeHtml(rec?.style?.reason || edit.style.reason) : 'LLM 未推荐 style 来源'}</div>
        <select id="ip-style-source" onchange="window._ipStyleChange()" style="min-width:320px">
          <option value="">不继承 style</option>
          ${styleSources.map(s => `<option value="${s}" ${s === recommendedStyleId ? 'selected' : ''} title="${escapeHtml(s)}">${escapeHtml(_candidateLabel(s))}</option>`).join('')}
        </select>
      </div>

      <div style="margin-top:14px;display:flex;justify-content:space-between">
        <button type="button" class="btn btn-sm" onclick="window._ipBackTo2()">${cameFromLLMRec ? '← 重新粘贴剧本' : '← 重新选源任务'}</button>
        <button type="button" class="btn btn-primary btn-sm" onclick="window._ipToStep4()">下一步 →</button>
      </div>
    `;

    window._ipBackTo2 = () => {
      if (!confirm('返回会丢弃当前的修改，确认？')) return;
      if (cameFromLLMRec) {
        ip.step = 2;
        renderStep2();
      } else {
        // Cloned-manifest path skipped step 2 — go back to step 1 instead.
        ip.step = 1;
        renderStep1();
      }
    };
    window._ipStyleChange = () => {
      const sel = document.getElementById('ip-style-source');
      ip.userEdits.style.recommended_source_task_id = sel.value || null;
    };
    window._ipToStep4 = () => {
      // Sync edits from DOM
      _syncCharEditsFromDom();
      _syncKeEditsFromDom();
      _syncRefEditsFromDom();
      ip.step = 4;
      renderStep4();
    };
    window._ipToggleCharRow = (i) => {
      const row = allCharRows[i];
      // Must write recommended_carry (not .carry): _renderCharRow reads
      // recommended_carry, so the immediate _refreshCharRowDisplay re-render
      // would otherwise revert the checkbox to its old state.
      row.edit.recommended_carry = document.querySelector(`[data-char-row="${i}"] input[name="carry"]`).checked;
      _refreshCharRowDisplay(i, row);
    };
    window._ipToggleEvolve = (i) => {
      const checked = document.querySelector(`[data-char-row="${i}"] input[name="evolve"]`).checked;
      const detail = document.querySelector(`[data-char-row="${i}"] .ip-evolve-detail`);
      if (detail) detail.style.display = checked ? 'block' : 'none';
      const regenBox = document.querySelector(`[data-char-row="${i}"] input[name="regen"]`);
      if (regenBox) regenBox.checked = checked;
    };
  }

  function _defaultCharEdit(stid, name) {
    return {
      source_task_id: stid,
      source_name: name,
      recommended_carry: false,
      recommended_rename_to: null,
      recommended_static_features_override: null,
      recommended_regenerate_portrait: false,
    };
  }

  function _renderCharRow(row, i) {
    const e = row.edit;
    const r = row.rec;
    const carry = e.recommended_carry;
    const evolve = !!(e.recommended_static_features_override || e.recommended_regenerate_portrait);
    const deviating = r && (r.recommended_carry !== e.recommended_carry);
    const sf = (row.static_features || '').slice(0, 200);
    // 📺 沿用上一集 = entry came from cloned-manifest prefill (carry pre-checked).
    // 🎨 重生成    = portrait will be regenerated (image-to-image with revised features).
    const fromCloned = ip._clonedKeys && ip._clonedKeys.characters &&
      ip._clonedKeys.characters.has(`${row.source_task_id}__${row.source_name}`);
    const regenLabel = e.recommended_regenerate_portrait
      ? '<span style="font-size:11px;color:#fff;background:#722ed1;padding:1px 6px;border-radius:3px;margin-left:6px">🎨 重生成</span>'
      : '';
    const carryLabel = fromCloned
      ? '<span style="font-size:11px;color:#fff;background:#08979c;padding:1px 6px;border-radius:3px;margin-left:6px">📺 沿用上一集</span>'
      : (carry && r ? '<span style="font-size:11px;color:#fff;background:#1d39c4;padding:1px 6px;border-radius:3px;margin-left:6px">🤖 LLM 推荐复用</span>' : '');
    return `
      <div data-char-row="${i}" style="border-bottom:1px dashed var(--border);padding:6px 0">
        <label style="display:flex;align-items:center;gap:6px;cursor:pointer">
          <input type="checkbox" name="carry" ${carry ? 'checked' : ''} onchange="_ipToggleCharRow(${i})">
          <span style="font-weight:500">${escapeHtml(row.source_name)}</span>
          <span style="color:var(--text-2);font-size:11px">来自 ${escapeHtml(row.source_task_id)}</span>
          ${carryLabel}
          ${regenLabel}
          ${deviating ? '<span title="你偏离了 LLM 推荐" style="color:#fa8c16">⚠</span>' : ''}
        </label>
        ${r ? `<div style="font-size:12px;color:var(--text-2);margin:2px 0 2px 22px">💬 ${escapeHtml(r.reason || '')}</div>` : ''}
        ${sf ? `<div style="font-size:11px;color:var(--text-2);margin-left:22px;font-style:italic">${escapeHtml(sf)}${row.static_features.length > 200 ? '…' : ''}</div>` : ''}
        <label style="display:flex;align-items:center;gap:6px;margin:4px 0 0 22px;font-size:12px;cursor:pointer">
          <input type="checkbox" name="evolve" ${evolve ? 'checked' : ''} onchange="_ipToggleEvolve(${i})">
          形象有演变（换发型/留胡子等）
        </label>
        <div class="ip-evolve-detail" style="margin-left:42px;display:${evolve ? 'block' : 'none'}">
          <textarea name="override" rows="2" placeholder="本集修订描述（如：留络腮胡，左眉骨多一道疤）"
            style="width:100%;font-size:12px;padding:4px;border:1px solid var(--border);border-radius:4px;margin-top:4px">${escapeHtml(e.recommended_static_features_override || '')}</textarea>
          <label style="display:flex;align-items:center;gap:4px;font-size:12px;margin-top:4px;cursor:pointer">
            <input type="checkbox" name="regen" ${e.recommended_regenerate_portrait ? 'checked' : ''}>
            重生成 portrait（用源 portrait + 上述修订作为 image-to-image 提示）
          </label>
        </div>
        <div style="margin:4px 0 0 22px;font-size:12px">
          重命名: <input type="text" name="rename" value="${escapeHtml(e.recommended_rename_to || '')}" placeholder="（保持原名）"
            style="font-size:12px;padding:2px 6px;border:1px solid var(--border);border-radius:3px;width:200px">
        </div>
      </div>
    `;
  }

  function _renderKeRow(row, i) {
    const e = row.edit;
    const r = row.rec;
    const fromCloned = ip._clonedKeys && ip._clonedKeys.key_elements &&
      ip._clonedKeys.key_elements.has(`${row.source_task_id}__${row.source_name}`);
    const carryLabel = fromCloned
      ? '<span style="font-size:11px;color:#fff;background:#08979c;padding:1px 6px;border-radius:3px;margin-left:6px">📺 沿用上一集</span>'
      : (e.recommended_carry && r ? '<span style="font-size:11px;color:#fff;background:#1d39c4;padding:1px 6px;border-radius:3px;margin-left:6px">🤖 LLM 推荐复用</span>' : '');
    return `
      <div data-ke-row="${i}" style="padding:4px 0;border-bottom:1px dashed var(--border)">
        <label style="display:flex;align-items:center;gap:6px;cursor:pointer">
          <input type="checkbox" name="carry" ${e.recommended_carry ? 'checked' : ''}>
          <span>${escapeHtml(row.source_name)}</span>
          <span style="color:var(--text-2);font-size:11px">来自 ${escapeHtml(row.source_task_id)}</span>
          ${carryLabel}
        </label>
        ${r ? `<div style="font-size:12px;color:var(--text-2);margin-left:22px">💬 ${escapeHtml(r.reason || '')}</div>` : ''}
      </div>
    `;
  }

  function _renderRefRow(row, i) {
    const e = row.edit;
    const r = row.rec;
    const fromCloned = ip._clonedKeys && ip._clonedKeys.refs &&
      ip._clonedKeys.refs.has(`${row.source_task_id}__${row.source_index}`);
    const carryLabel = fromCloned
      ? '<span style="font-size:11px;color:#fff;background:#08979c;padding:1px 6px;border-radius:3px;margin-left:6px">📺 沿用上一集</span>'
      : '';
    return `
      <div data-ref-row="${i}" style="padding:4px 0;border-bottom:1px dashed var(--border)">
        <label style="display:flex;align-items:center;gap:6px;cursor:pointer">
          <input type="checkbox" name="carry" ${e.recommended_carry ? 'checked' : ''}>
          <span>${escapeHtml(row.source_task_id)} #${row.source_index}</span>
          ${carryLabel}
        </label>
        ${r ? `<div style="font-size:12px;color:var(--text-2);margin-left:22px">💬 ${escapeHtml(r.reason || '')}</div>` : ''}
      </div>
    `;
  }

  function _refreshCharRowDisplay(i, row) {
    // Re-render only this row to reflect deviation indicators in real time.
    const root = document.querySelector(`[data-char-row="${i}"]`);
    if (root) root.outerHTML = _renderCharRow(row, i);
  }

  function _syncCharEditsFromDom() {
    const rows = document.querySelectorAll('[data-char-row]');
    const out = [];
    rows.forEach(root => {
      const stid = root.querySelector('input[name="carry"]')?.closest('label')?.querySelector('span:nth-of-type(2)')?.textContent.replace('来自 ', '') || '';
      const name = root.querySelector('input[name="carry"]')?.closest('label')?.querySelector('span').textContent || '';
      const carry = root.querySelector('input[name="carry"]')?.checked || false;
      const evolve = root.querySelector('input[name="evolve"]')?.checked || false;
      const regen = root.querySelector('input[name="regen"]')?.checked || false;
      const override = root.querySelector('textarea[name="override"]')?.value.trim() || '';
      const rename = root.querySelector('input[name="rename"]')?.value.trim() || '';
      out.push({
        source_task_id: stid,
        source_name: name,
        recommended_carry: carry,
        recommended_rename_to: rename || null,
        recommended_static_features_override: evolve ? (override || null) : null,
        recommended_regenerate_portrait: evolve && regen,
      });
    });
    ip.userEdits.characters = out;
  }

  function _syncKeEditsFromDom() {
    const rows = document.querySelectorAll('[data-ke-row]');
    const out = [];
    rows.forEach(root => {
      const txt = root.querySelector('label span').textContent;
      const stidMatch = root.querySelector('label span:nth-of-type(2)')?.textContent.replace('来自 ', '') || '';
      out.push({
        source_task_id: stidMatch,
        source_name: txt,
        recommended_carry: root.querySelector('input[name="carry"]').checked,
        recommended_rename_to: null,
      });
    });
    ip.userEdits.key_elements = out;
  }

  function _syncRefEditsFromDom() {
    const rows = document.querySelectorAll('[data-ref-row]');
    const out = [];
    rows.forEach(root => {
      const text = root.querySelector('label span').textContent;
      const m = text.match(/^(.+?) #(\d+)$/);
      if (!m) return;
      out.push({
        source_task_id: m[1],
        source_index: parseInt(m[2], 10),
        recommended_carry: root.querySelector('input[name="carry"]').checked,
      });
    });
    ip.userEdits.script_reference_images = out;
  }

  // ─── Step 4: previous episode + recap ──────────────────────────────

  function renderStep4() {
    const host = document.getElementById('inherit-panel-body');
    const reuseActive = _isReuseActive();
    const stepLabel = reuseActive ? '步骤 2 / 2' : '步骤 4 / 4';
    // Pre-checked set for fast lookup during render.
    const preSelected = new Set(ip.previousEpisodeIds || []);
    // Hide candidates with no resolvable task_name (defensive — shouldn't
    // normally happen since selectedSources comes from candidates).
    const prevOptions = (ip.selectedSources || [])
      .map(cid => ({ cid, label: _candidateLabel(cid) }))
      .filter(o => !!o.cid);
    host.innerHTML = `
      <div style="font-weight:500;margin-bottom:6px">${stepLabel} — 上一集 + 前情提要选项</div>
      ${reuseActive ? `<div style="background:#f0f5ff;border:1px solid #adc6ff;padding:8px;border-radius:4px;font-size:12px;margin-bottom:8px;color:#1d39c4">
        💡 角色/场景/参考图已由「复用配置」处理。此处仅配置前情提要来源。
      </div>` : ''}
      <div style="margin-bottom:10px;font-size:12px;color:var(--text-2)">
        前情提要由 LLM 自动生成（默认）；如需手动控制，勾选下方选项后任务完成时在「前情提要」Tab 编辑。
      </div>
      <div style="margin-bottom:10px">
        <div style="font-size:13px;margin-bottom:4px">上一集（决定 recap 文本来自哪一集，支持多选）：</div>
        <div style="font-size:11px;color:var(--text-2);margin-bottom:6px">不选 = 第 1 集 / 不写 recap；多选时按勾选顺序拼接每集的剧本+recap+分镜后一并喂给 recap LLM。</div>
        <div id="ip-prev-ep-list" style="max-height:220px;overflow:auto;border:1px solid var(--border);border-radius:4px;padding:6px">
          ${prevOptions.length ? prevOptions.map(o => `
            <label style="display:flex;align-items:center;gap:8px;padding:4px 6px;cursor:pointer;font-size:13px">
              <input type="checkbox" name="ip-prev-ep" value="${escapeHtml(o.cid)}" ${preSelected.has(o.cid) ? 'checked' : ''}>
              <span style="flex:1">
                <span style="font-weight:500">${escapeHtml(o.label)}</span>
                <div style="font-size:11px;color:var(--text-2);font-family:monospace;margin-top:1px">${escapeHtml(o.cid)}</div>
              </span>
            </label>
          `).join('') : '<div style="color:var(--text-2);padding:6px;font-size:12px">（步骤 1 没选任何源任务，可不选直接提交，视为独立首集）</div>'}
        </div>
      </div>
      <label style="display:flex;align-items:center;gap:6px;font-size:13px">
        <input type="checkbox" id="ip-manual-recap" ${!ip.autoRecapEnabled ? 'checked' : ''}>
        我会手动编辑前情提要（不触发 LLM 自动生成）
      </label>
      <div style="margin-top:14px;display:flex;justify-content:space-between">
        <button type="button" class="btn btn-sm" onclick="window._ipBackTo3()">← 上一步</button>
        <button type="button" class="btn btn-primary btn-sm" onclick="window._ipFinalize()">应用配置</button>
      </div>
      <div id="ip-finalize-status" style="margin-top:10px;font-size:12px"></div>
    `;
    window._ipBackTo3 = () => {
      if (reuseActive) { ip.step = 1; renderStep1(); }
      else { ip.step = 3; renderStep3(); }
    };
    window._ipFinalize = () => {
      // Read checkbox state in DOM order to preserve user's click order (the
      // backend concatenates content in the order given, so order matters
      // when multiple recaps interleave).
      const checkedIds = Array.from(
        document.querySelectorAll('#ip-prev-ep-list input[type=checkbox]:checked')
      ).map(el => el.value).filter(Boolean);
      ip.previousEpisodeIds = checkedIds;
      ip.autoRecapEnabled = !document.getElementById('ip-manual-recap').checked;
      const manifest = _buildManifest();
      const errors = _validateManifest(manifest);
      if (errors.length) {
        document.getElementById('ip-finalize-status').innerHTML =
          `<span style="color:#c00">校验失败：<br>${errors.map(e => '• ' + escapeHtml(e)).join('<br>')}</span>`;
        return;
      }
      window._inheritManifest = manifest;
      _applyStyleLanguageLockFromManifest(manifest);
      const prevCount = (manifest.previous_episodes || []).length;
      document.getElementById('ip-finalize-status').innerHTML =
        `<span style="color:#52c41a">✓ 已应用。提交任务时会写入 inherited_assets.json（${manifest.characters.length} 角色 / ${manifest.key_elements.length} ${_keLabel()} / ${manifest.script_reference_images.length} 参考图${prevCount ? ` / 上一集 ×${prevCount}` : ''}）。</span>`;
    };
  }

  // ─── Manifest construction + validation ────────────────────────────

  function _buildManifest() {
    // Build SourceTaskRef list — only sources that ANY checked asset references.
    //
    // Stale-source filter: if the cloned-manifest prefill referenced sources
    // that the user later unchecked in step 1, ip.userEdits may still have
    // entries pointing at those unchecked sources (the DOM-sync step only
    // covers rows we actually rendered in step 3). Drop those entries so the
    // submitted manifest matches the user's final source selection.
    const selectedSet = new Set(ip.selectedSources || []);
    const refIds = new Set();
    const charactersOut = [];
    for (const c of ip.userEdits.characters || []) {
      if (!c.recommended_carry) continue;
      if (selectedSet.size && !selectedSet.has(c.source_task_id)) continue;
      refIds.add(c.source_task_id);
      charactersOut.push({
        source_name: c.source_name,
        rename_to: c.recommended_rename_to || null,
        portrait_source_task_id: c.source_task_id,
        static_features_source_task_id: c.source_task_id,
        carry_static_features: true,
        carry_portraits: true,
        static_features_override: c.recommended_static_features_override || null,
        regenerate_portrait: !!c.recommended_regenerate_portrait,
      });
    }
    const keOut = [];
    for (const ke of ip.userEdits.key_elements || []) {
      if (!ke.recommended_carry) continue;
      if (selectedSet.size && !selectedSet.has(ke.source_task_id)) continue;
      refIds.add(ke.source_task_id);
      keOut.push({
        source_task_id: ke.source_task_id,
        source_name: ke.source_name,
        rename_to: ke.recommended_rename_to || null,
      });
    }
    const refOut = [];
    for (const ri of ip.userEdits.script_reference_images || []) {
      if (!ri.recommended_carry) continue;
      if (selectedSet.size && !selectedSet.has(ri.source_task_id)) continue;
      refIds.add(ri.source_task_id);
      refOut.push({
        source_task_id: ri.source_task_id,
        source_index: ri.source_index,
        label_override: null,
      });
    }
    const rawStyleId = ip.userEdits.style?.recommended_source_task_id || null;
    const styleId = rawStyleId && (!selectedSet.size || selectedSet.has(rawStyleId)) ? rawStyleId : null;
    if (styleId) refIds.add(styleId);
    // previous_episodes: dedupe preserving user click order, then filter to
    // only those still in selectedSources (defensive — user may have
    // unchecked a source in step 1 that they earlier set as previous_episode).
    const prevEpIds = [];
    const seenPrev = new Set();
    for (const id of (ip.previousEpisodeIds || [])) {
      if (!id || seenPrev.has(id)) continue;
      if (selectedSet.size && !selectedSet.has(id)) continue;
      seenPrev.add(id);
      prevEpIds.push(id);
      refIds.add(id);
    }

    const sourceTasks = ip.candidates
      .filter(c => refIds.has(c.candidate_id))
      .map(c => ({
        task_id: c.candidate_id,
        task_name: c.task_name + '/' + c.subtask_name,
        working_dir: c.working_dir,
      }));

    // Plural-form manifest. Backend schema also accepts the legacy singular
    // ``previous_episode`` field and auto-migrates it to the plural list, but
    // new manifests are written only in plural form for clarity.
    return {
      version: 1,
      source_tasks: sourceTasks,
      characters: charactersOut,
      key_elements: keOut,
      script_reference_images: refOut,
      style: styleId ? { source_task_id: styleId } : null,
      previous_episodes: prevEpIds.map(id => ({
        source_task_id: id,
        auto_recap_enabled: ip.autoRecapEnabled,
        user_override_recap: null,
      })),
    };
  }

  function _validateManifest(m) {
    const errs = [];
    // Same-name conflict check (post rename_to)
    const seen = new Map();
    for (const c of m.characters) {
      const key = c.rename_to || c.source_name;
      if (seen.has(key)) errs.push(`角色 "${key}" 同名冲突，请用「重命名」字段区分`);
      seen.set(key, true);
    }
    // Every previous_episodes entry must be in source_tasks.
    const sourceIds = new Set(m.source_tasks.map(s => s.task_id));
    for (const pe of (m.previous_episodes || [])) {
      if (!pe || !pe.source_task_id) continue;
      if (!sourceIds.has(pe.source_task_id)) {
        errs.push(`上一集 ${_candidateLabel(pe.source_task_id)} 不在 source_tasks 中`);
      }
    }
    return errs;
  }

  // ─── Utilities ─────────────────────────────────────────────────────

  // ─── Utilities ─────────────────────────────────────────────────────

  // ── Style / 台词语言锁定（多集继承）────────────────────────────────
  // 多集生成时，新集的风格 + 台词语言必须与「继承的资产」一致。继承的资产
  // 是按某个历史源任务的 style + language 生成的（manifest.style.source_task_id
  // 指向该源），因此把表单的风格预设 / 风格描述 / 台词语言锁定为该源的设置。
  //
  // 与「复用配置」的关系：reuse active 时，风格 / 语言已由 form.js 在加载复用源
  // 时锁定（见 _lockStyleLanguageToSource 调用），此处不重复处理，避免在缺少
  // inventory（reuse 路径跳过 LLM 推荐与审核两步）时把表单 style 清空。
  function _applyStyleLanguageLockFromManifest(manifest) {
    if (_isReuseActive()) return;
    const styleSrc = manifest && manifest.style && manifest.style.source_task_id;
    if (styleSrc && typeof window._lockStyleLanguageToSource === 'function') {
      const inv = (ip.inventories || []).find(i => i.task_id === styleSrc);
      const label = _candidateLabel(styleSrc) || styleSrc;
      const styleText = inv ? (inv.style_summary || '') : '';
      // language_summary 可能为空串（跟随剧本原文），是有效语义；inventory 缺失时
      // 传 undefined 让锁定函数保留当前表单值。
      const language = inv ? (inv.language_summary || '') : undefined;
      window._lockStyleLanguageToSource(label, styleText || undefined, language);
    } else if (typeof window._unlockStyleLanguage === 'function') {
      // 未继承 style（且非 reuse）→ 解除可能存在的旧锁定。
      window._unlockStyleLanguage();
    }
  }

  function _isReuseActive() {
    // Detect if "复用配置" is active — i.e. the user has selected a source task
    // and reuse_stage in the form. When reuse is active, copy_reuse_artifacts will
    // copy characters/key_elements/portraits before the pipeline runs, so the
    // inheritance panel only needs to handle recap (前情提要).
    const reuseStage = document.getElementById('f-reuse-stage');
    return !!(
      typeof state !== 'undefined' &&
      state._reuseSourceTaskId &&
      reuseStage && reuseStage.value
    );
  }

  function _keLabel() {
    // In grid2v/keyframe2v mode, key_elements are called "场景" to match the pipeline terminology.
    // In multiref mode, they're "关键元素" (scenes + props).
    const mode = document.querySelector('input[name="advanced-mode"]:checked');
    if (mode && mode.value === 'grid') return '场景';
    return '关键元素';
  }

  function escapeHtml(s) {
    if (s == null) return '';
    return String(s).replace(/[&<>"']/g, ch => ({
      '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
    }[ch]));
  }

  // Make external API
  window.IPanel = { renderStep1, ip };
  window._inheritManifest = null;
})();
