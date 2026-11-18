// 「二级目录」父级筛选 sentinel：groupFilter 形如 __parent__:剧本名·多集系列 时，
// 走 ?group_parent=（命中父分组本身 + 其全部子对比阶段），而非精确 ?group=。
const _GROUP_PARENT_PREFIX = '__parent__:';

function _tasksEndpoint() {
  // 组筛选时拼上 ?group=；支持 '__none__' 表示未分组；__parent__: 表示父级聚合
  if (state.groupFilter && state.groupFilter.startsWith(_GROUP_PARENT_PREFIX)) {
    const p = state.groupFilter.slice(_GROUP_PARENT_PREFIX.length);
    return `/api/tasks?group_parent=${encodeURIComponent(p)}`;
  }
  return state.groupFilter
    ? `/api/tasks?group=${encodeURIComponent(state.groupFilter)}`
    : '/api/tasks';
}

// 在 DOM 大面积重建前后保留焦点 + 输入元素光标位置（避免轮询打断用户打字）
function _captureFocus() {
  const ae = document.activeElement;
  if (!ae || !ae.id) return null;
  const snap = { id: ae.id, caretStart: null, caretEnd: null };
  if (typeof ae.selectionStart === 'number') {
    snap.caretStart = ae.selectionStart;
    snap.caretEnd = ae.selectionEnd;
  }
  return snap;
}
function _restoreFocus(snap) {
  if (!snap) return;
  const el = document.getElementById(snap.id);
  if (!el) return;
  el.focus();
  if (snap.caretStart !== null && typeof el.setSelectionRange === 'function') {
    try { el.setSelectionRange(snap.caretStart, snap.caretEnd); } catch {}
  }
}

async function loadTasks() {
  // 先清掉可能已存在的轮询定时器，避免重复调用 loadTasks（如 clearGroupFilter /
  // 各操作后的刷新 / setTimeout(loadTasks)）叠加多个 5s 轮询 —— 多个轮询同时重建
  // task-list 并各自 scrollTo，会造成列表频繁抖动/闪烁。与 loadCollectionTasks 一致。
  if (state.refreshTimer) { clearInterval(state.refreshTimer); state.refreshTimer = null; }
  const el = document.getElementById('task-list');
  el.innerHTML = '<div class="loading"><div class="spinner"></div></div>';
  state.selectedTaskIds.clear();
  // 分组切换 / 手动刷新 / 初次加载都回到第 1 页（轮询刷新走的是 renderTasks，不经此处，保留当前页）。
  state.taskPage = 1;
  try {
    // 并行拉分组索引（给下拉筛选用）+ 任务列表。groups 若失败则用旧缓存或空集合兜底。
    const [groupsIdx, tasks] = await Promise.all([
      api('/api/groups').catch(() => state.groupsIndex || { groups: [], ungrouped: { task_count: 0, archived_count: 0 } }),
      api(_tasksEndpoint()),
    ]);
    state.groupsIndex = groupsIdx;
    state.tasks = tasks;
    renderTasksToolbar();
    renderTasks();
    if (state.tasks.some(t => t.status === 'running')) {
      // 轮询只刷新 task-list 卡片区，不动 toolbar —— 保证搜索框 IME 组合不被打断
      state.refreshTimer = setInterval(async () => {
        const focusSnap = _captureFocus();
        const scrollY = window.scrollY;
        state.tasks = await api(_tasksEndpoint());
        renderTasks();
        window.scrollTo(0, scrollY);
        _restoreFocus(focusSnap);
      }, 5000);
    }
  } catch (e) { el.innerHTML = `<div class="empty">加载失败: ${esc(e.message)}</div>`; }
}

// 独立渲染 toolbar（搜索框 + 分组下拉 + 管理入口）。只在首次加载和组/筛选显式变化时重渲。
function renderTasksToolbar() {
  const el = document.getElementById('task-toolbar');
  if (!el) return;
  el.innerHTML = _tasksToolbar();
}

function clearGroupFilter() {
  state.groupFilter = null;
  history.replaceState(null, '', window.location.pathname + window.location.search);
  loadTasks();
}

// 入参来自 HTML onclick 字符串（为安全 onclick 传入的是 encodeURIComponent 后
// 的字符串），这里统一解码一次；state.groupFilter 以原始字符串存储，由
// _tasksEndpoint() / router 统一做一次 encodeURIComponent。
function filterByGroup(encodedName) {
  const name = encodedName === '__none__'
    ? '__none__'
    : decodeURIComponent(String(encodedName));
  state.groupFilter = name;
  // 切到 tasks 视图（#task-list 在 view-tasks section 里），showView 内部会
  // 基于 state.groupFilter 更新 hash 并触发 loadTasks()
  showView('tasks');
}

function _groupBadgeHtml(groupName, taskId, { showClose = true } = {}) {
  if (!groupName) return '';
  const close = (showClose && !state.viewOnly && taskId)
    ? ` <span class="group-tag-close" onclick="event.stopPropagation();event.preventDefault();removeTaskFromGroup('${taskId}')" title="从分组中移除">✕</span>`
    : '';
  // 查找该组的 meta 信息（emoji + color），从 state.groupsIndex 里命中即套色
  const idx = state.groupsIndex;
  let emoji = '';
  let style = '';
  if (idx && idx.groups) {
    const g = idx.groups.find(x => x.name === groupName);
    if (g) {
      if (g.emoji) emoji = g.emoji + ' ';
      if (g.color) {
        const hex = _groupColorHex(g.color);
        style = ` style="color:${hex};border-color:${hex}66;background:${hex}1a"`;
      }
    }
  }
  return `<span class="group-tag"${style} onclick="event.stopPropagation();filterByGroup('${encodeURIComponent(groupName).replace(/'/g, "%27")}')" title="点击筛选到分组「${esc(groupName)}」">${esc(emoji)}#${esc(groupName)}${close}</span>`;
}

// ── 分组「二级目录」命名约定 ──
// 短剧批量任务分组统一命名为「剧本名·阶段标签·时长桶·多集系列」（如 示例剧·③视频模型对比·dur15·多集系列）。
// 据此把扁平分组聚成两级：父 = 剧本名·多集系列；子 = 阶段·时长（如 ③视频模型对比·dur15）。
// 数据模型仍是扁平字符串，仅在展示层（下拉/分组管理页）做树形聚合。
function _groupParentName(name) {
  const segs = String(name || '').split('·');
  // 至少 3 段且以「多集系列」结尾才算子分组（剧本名·…·多集系列）。
  if (segs.length >= 3 && segs[segs.length - 1] === '多集系列') {
    return segs[0] + '·多集系列';
  }
  return null;
}

function _groupChildLabel(name) {
  const segs = String(name || '').split('·');
  return segs.slice(1, -1).join('·');  // 去掉首段（剧本名）与末段（多集系列）
}

// 把分组数组聚成两级树：
//   standalone — 既非子分组、也不是任何子分组父级的普通顶层分组
//   parents    — [{ name, self(真实父分组对象或 null), children:[...],
//                    rolledTask, rolledArchived }]，按名称排序
function _buildGroupTree(groups) {
  const childrenByParent = new Map();
  for (const g of groups) {
    const p = _groupParentName(g.name);
    if (p) {
      if (!childrenByParent.has(p)) childrenByParent.set(p, []);
      childrenByParent.get(p).push(g);
    }
  }
  const selfByName = new Map(groups.map(g => [g.name, g]));
  const standalone = [];
  for (const g of groups) {
    if (childrenByParent.has(g.name)) continue;   // 它是某些子分组的父级 → 进 parents
    if (_groupParentName(g.name)) continue;        // 它是子分组 → 挂到父级下
    standalone.push(g);
  }
  // 父级「开始时间」= 父分组本身与其全部子分组里最早的 first_submitted_at（组内最早任务提交时间）。
  const _firstTs = (g) => (g && g.first_submitted_at) ? g.first_submitted_at : '';
  const _parentStart = (self, children) => {
    const cands = [];
    if (_firstTs(self)) cands.push(_firstTs(self));
    for (const c of children) { const t = _firstTs(c); if (t) cands.push(t); }
    return cands.length ? cands.reduce((a, b) => (b < a ? b : a)) : '';
  };
  const parents = [...childrenByParent.keys()].map(pname => {
    const children = childrenByParent.get(pname);
    const self = selfByName.get(pname) || null;
    const rolledTask = (self ? (self.task_count || 0) : 0)
      + children.reduce((s, c) => s + (c.task_count || 0), 0);
    const rolledArchived = (self ? (self.archived_count || 0) : 0)
      + children.reduce((s, c) => s + (c.archived_count || 0), 0);
    return { name: pname, self, children, rolledTask, rolledArchived, startAt: _parentStart(self, children) };
  });
  // 按开始时间升序（最早的在前）；无时间的沉底，同刻回退按名称，保证稳定顺序。
  parents.sort((a, b) => {
    if (a.startAt && b.startAt) {
      if (a.startAt !== b.startAt) return a.startAt < b.startAt ? -1 : 1;
    } else if (a.startAt) return -1;
    else if (b.startAt) return 1;
    return a.name < b.name ? -1 : (a.name > b.name ? 1 : 0);
  });
  return { standalone, parents };
}

function _groupFilterStrip() {
  if (!state.groupFilter) return '';
  let label;
  if (state.groupFilter === '__none__') label = '未分组';
  else if (state.groupFilter.startsWith(_GROUP_PARENT_PREFIX))
    label = `分组「${esc(state.groupFilter.slice(_GROUP_PARENT_PREFIX.length))}」全部对比阶段`;
  else label = `分组「${esc(state.groupFilter)}」`;
  return `<div class="group-filter-strip">
    <span>当前筛选：${label}</span>
    <button class="btn btn-sm" onclick="clearGroupFilter()">清除筛选</button>
  </div>`;
}

// 任务列表顶部的工具条：搜索框 + 分组下拉筛选 + 进分组管理页的快捷入口
function _tasksToolbar() {
  const idx = state.groupsIndex;
  const hasGroups = idx && ((idx.groups || []).length > 0 || ((idx.ungrouped || {}).task_count || 0) > 0);

  // 分组下拉 / combobox
  let groupUi = '';
  if (hasGroups) {
    const cur = state.groupFilter || '';
    const groups = idx.groups || [];
    const ungroupedCount = (idx.ungrouped || {}).task_count || 0;
    {
      // 自定义可折叠下拉（始终使用，无论分组多少）：父级（剧本名·多集系列）可点 ▸/▾
      // 收起/展开其下各对比阶段子分组，让二级目录「收纳」；菜单顶部带搜索框，分组多时可过滤。
      // 折叠态持久化在 state.groupCollapsed（按父级名），默认收起非当前选中父级；
      // 选中某阶段时其父级自动展开，便于看到当前选中项。
      state.groupCollapsed = state.groupCollapsed || {};
      const { standalone, parents } = _buildGroupTree(groups);
      const totalCount = ungroupedCount + groups.reduce((s, g) => s + (g.task_count || 0), 0);

      // 当前选中项所属父级（默认展开它）
      const _curParent = cur.startsWith(_GROUP_PARENT_PREFIX)
        ? cur.slice(_GROUP_PARENT_PREFIX.length)
        : (cur && cur !== '__none__' ? _groupParentName(cur) : null);
      const _isCollapsed = (name) =>
        Object.prototype.hasOwnProperty.call(state.groupCollapsed, name)
          ? !!state.groupCollapsed[name]
          : (name !== _curParent);

      const _ddOpt = (val, label, count, selected, cls) =>
        `<div class="group-dd-opt${selected ? ' active' : ''}${cls ? ' ' + cls : ''}" data-val="${esc(val)}" onclick="_onGroupSelChange(this.dataset.val)">`
        + `<span class="group-dd-opt-label">${esc(label)}</span><span class="group-dd-opt-count">${count}</span></div>`;

      const ungroupedOpt = ungroupedCount > 0
        ? _ddOpt('__none__', '未分组', ungroupedCount, cur === '__none__') : '';
      const standaloneOpts = standalone
        .map(g => _ddOpt(g.name, (g.emoji ? g.emoji + ' ' : '') + '#' + g.name, g.task_count, cur === g.name)).join('');
      const parentOpts = parents.map(p => {
        const pval = _GROUP_PARENT_PREFIX + p.name;
        const collapsed = _isCollapsed(p.name);
        const prow = `<div class="group-dd-prow">`
          + `<span class="group-dd-toggle" data-parent="${esc(p.name)}" onclick="_toggleGroupCollapse(event, this)">${collapsed ? '▸' : '▾'}</span>`
          + _ddOpt(pval, `📂 ${p.name}（全部阶段）`, p.rolledTask, cur === pval, 'group-dd-parent')
          + `</div>`;
        const kids = p.children
          .map(c => _ddOpt(c.name, '├ ' + (_groupChildLabel(c.name) || c.name), c.task_count, cur === c.name, 'group-dd-child')).join('');
        return prow + `<div class="group-dd-children" data-parent-children="${esc(p.name)}" data-collapsed="${collapsed ? '1' : '0'}"${collapsed ? ' style="display:none"' : ''}>${kids}</div>`;
      }).join('');

      // 触发按钮显示当前选中项的简标签
      let curLabel;
      if (cur === '') curLabel = `全部任务 (${totalCount})`;
      else if (cur === '__none__') curLabel = `未分组 (${ungroupedCount})`;
      else if (cur.startsWith(_GROUP_PARENT_PREFIX)) {
        const _p = parents.find(x => x.name === _curParent);
        curLabel = `📂 ${_curParent}（全部阶段）${_p ? ' (' + _p.rolledTask + ')' : ''}`;
      } else {
        const g = groups.find(x => x.name === cur);
        curLabel = g
          ? (_groupParentName(g.name)
              ? `├ ${_groupChildLabel(g.name) || g.name} (${g.task_count})`
              : `${g.emoji ? g.emoji + ' ' : ''}#${g.name} (${g.task_count})`)
          : cur;
      }

      groupUi = `<span class="tasks-toolbar-label">
        <span style="color:var(--text-2)">🗂️ 按分组筛选：</span>
        <span class="group-dd" id="group-dd">
          <button type="button" class="group-dd-btn" onclick="_toggleGroupDd(event)">
            <span class="group-dd-btn-label">${esc(curLabel)}</span><span class="group-dd-caret">▾</span>
          </button>
          <div class="group-dd-menu" id="group-dd-menu">
            <input type="search" class="group-dd-search" id="group-dd-search" placeholder="🔍 搜索分组…"
                   oninput="_filterGroupDd(this.value)" onclick="event.stopPropagation()">
            ${_ddOpt('', '全部任务', totalCount, cur === '')}
            ${ungroupedOpt}
            ${standaloneOpts}
            ${parentOpts}
          </div>
        </span>
      </span>`;
    }
  }

  const searchUi = `<label class="tasks-toolbar-label" style="flex:1;max-width:520px">
    <input type="search" id="tasks-search-input" value="${esc(state.taskSearch || '')}"
           placeholder="🔍 搜索任务名 / 目录名 / 组件 / 分组..."
           oninput="_onTaskSearchInput(this.value)"
           oncompositionstart="_onTaskSearchComposition(true)"
           oncompositionend="_onTaskSearchComposition(false, this.value)"
           style="width:100%;font-size:13px;padding:4px 10px;background:var(--bg-0);color:var(--text-0);border:1px solid var(--border);border-radius:4px">
  </label>`;

  const manageBtn = hasGroups
    ? `<button class="btn btn-sm" onclick="showView('groups')" title="进入分组管理页">管理分组 →</button>`
    : '';

  const paradigmUi = _paradigmFilterUi();
  const benchUi = _benchFilterUi();
  const statusUi = `<label class="tasks-toolbar-label" style="cursor:pointer" title="仅展示状态为「运行中」、「失败 / 部分失败」或「已取消」的任务">
    <input type="checkbox" id="tasks-status-filter" ${state.onlyFailedRunning ? 'checked' : ''} onchange="_onStatusFilterChange(this.checked)" style="cursor:pointer">
    <span style="color:var(--text-2)">⚠️ 仅看失败 / 运行中 / 已取消</span>
  </label>`;

  const hideModUi = `<label class="tasks-toolbar-label" style="cursor:pointer" title="过滤掉任务级「无法生成」（失败全部为模型无法生成：内容审核 / 风控拦截 / 空生成等）的任务">
    <input type="checkbox" id="tasks-hide-moderation-filter" ${state.hideModeration ? 'checked' : ''} onchange="_onHideModerationChange(this.checked)" style="cursor:pointer">
    <span style="color:var(--text-2)">🛡️ 不看无法生成</span>
  </label>`;

  if (!hasGroups && !searchUi && !paradigmUi && !benchUi) return '';

  // 第一行：搜索 + 管理分组；第二行：各「按…筛选」控件 + 仅看失败/运行中。
  return `<div class="tasks-toolbar">
    <div class="tasks-toolbar-row">
      ${searchUi}
      ${manageBtn}
    </div>
    <div class="tasks-toolbar-row">
      ${groupUi}
      ${paradigmUi}
      ${benchUi}
    </div>
    <div class="tasks-toolbar-row">
      ${statusUi}
      ${hideModUi}
    </div>
  </div>`;
}

// 生成范式筛选下拉：选项 = 当前任务列表里出现过的范式（有任意非自定义任务即显示），括号内为任务数。
function _paradigmFilterUi() {
  const counts = {};
  let total = 0;
  (state.tasks || []).forEach(t => {
    const cfg = t.config || {};
    const isCustom = (t.pipeline_type || cfg.pipeline_type) === 'custom';
    if (isCustom) return;
    const m = (typeof _refModeLabel === 'function') ? _refModeLabel(cfg) : '';
    if (m) { counts[m] = (counts[m] || 0) + 1; total++; }
  });
  const present = Object.keys(counts);
  if (!total) { if (state.paradigmFilter) state.paradigmFilter = ''; return ''; }
  // 切换分组后，上个分组选中的范式可能在新分组里不存在：此时 <select> 会回落显示第一项
  // 「全部范式」，但 state.paradigmFilter 仍保留旧值 → 静默过滤掉全部任务（下拉显示与实际
  // 筛选不一致）。同步清掉已失效的选中值，保证二者一致。
  if (state.paradigmFilter && !present.includes(state.paradigmFilter)) state.paradigmFilter = '';
  const cur = state.paradigmFilter || '';
  const opts = present.sort().map(m =>
    `<option value="${esc(m)}"${cur === m ? ' selected' : ''}>${esc(m)} (${counts[m]})</option>`).join('');
  return `<label class="tasks-toolbar-label">
    <span style="color:var(--text-2)">🎬 按生成范式筛选：</span>
    <select id="tasks-paradigm-sel" onchange="_onParadigmFilterChange(this.value)">
      <option value=""${cur === '' ? ' selected' : ''}>全部范式 (${total})</option>
      ${opts}
    </select>
  </label>`;
}

// 对比阶段筛选下拉：选项 = 当前任务列表里出现过的对比维度（有批量任务时才显示），括号内为任务数。
function _benchFilterUi() {
  const counts = {};
  let total = 0;
  (state.tasks || []).forEach(t => {
    const cfg = t.config || {};
    const isCustom = (t.pipeline_type || cfg.pipeline_type) === 'custom';
    if (isCustom) return;
    const dim = (typeof _benchmarkDim === 'function') ? _benchmarkDim(cfg) : '';
    if (dim) { counts[dim] = (counts[dim] || 0) + 1; total++; }
  });
  if (!total) { if (state.benchFilter) state.benchFilter = ''; return ''; }
  // 同 _paradigmFilterUi：清掉在当前分组已不存在的失效对比维度选中值，避免下拉回落显示
  // 「全部对比」但 state.benchFilter 仍是旧值导致过滤出空列表。
  if (state.benchFilter && !counts[state.benchFilter]) state.benchFilter = '';
  const cur = state.benchFilter || '';
  const order = ['llm', 'image', 'video'];
  const opts = order.filter(d => counts[d]).map(d =>
    `<option value="${d}"${cur === d ? ' selected' : ''}>${esc(_BENCHMARK_DIM_LABEL[d] || d)} (${counts[d]})</option>`).join('');
  return `<label class="tasks-toolbar-label">
    <span style="color:var(--text-2)">🧪 按对比阶段筛选：</span>
    <select id="tasks-bench-sel" onchange="_onBenchFilterChange(this.value)">
      <option value=""${cur === '' ? ' selected' : ''}>全部对比 (${total})</option>
      ${opts}
    </select>
  </label>`;
}

function _onParadigmFilterChange(value) {
  state.paradigmFilter = value || '';
  state.taskPage = 1;
  renderTasks();
}

function _onBenchFilterChange(value) {
  state.benchFilter = value || '';
  state.taskPage = 1;
  renderTasks();
}

function _onStatusFilterChange(checked) {
  state.onlyFailedRunning = !!checked;
  state.taskPage = 1;
  renderTasks();
}

// 「无法生成」任务判定：部分失败且全部失败均为模型无法生成（内容审核 / 风控拦截 / 空生成等）。
// partial_error 且后端判定 moderation_only=true。徽章与「不看无法生成」筛选共用此判定。
function _isModerationFailureTask(t) {
  return !!(t && t.moderation_only && t.status === 'partial_error');
}

function _moderationBadgeHtml(t) {
  if (!_isModerationFailureTask(t)) return '';
  return `<span class="task-tag-moderation" title="该任务的失败全部为模型无法生成（内容审核 / 风控拦截 / 空生成等），并非接口 / 调度故障"
    style="display:inline-flex;align-items:center;gap:3px;margin-top:4px;font-size:11px;padding:1px 7px;border-radius:10px;background:rgba(210,153,34,.15);color:#d29922;border:1px solid rgba(210,153,34,.4)">🛡️ 无法生成</span>`;
}

// 「仅看失败 / 运行中 / 已取消」：status 为 running、已取消（cancelled），或失败类（error / partial_error / failed）。
function _matchStatusFilter(t) {
  if (!state.onlyFailedRunning) return true;
  const s = (t.status || '').toLowerCase();
  return s === 'running' || s === 'failed' || s === 'cancelled' || s === 'canceled' || s.includes('error');
}

// 「不看无法生成」：过滤掉任务级「无法生成」（全部失败均为模型无法生成）的任务。
function _matchHideModeration(t) {
  if (!state.hideModeration) return true;
  return !_isModerationFailureTask(t);
}

function _onHideModerationChange(checked) {
  state.hideModeration = !!checked;
  state.taskPage = 1;
  renderTasks();
}

function _onGroupSelChange(value) {
  document.removeEventListener('click', _closeGroupDdOnOutside);
  if (!value) {
    clearGroupFilter();
  } else {
    // data-val 已经是原始字符串，不需要 decode
    state.groupFilter = value;
    showView('tasks');
  }
}

// 自定义分组下拉：展开/收起整个菜单（外部点击自动关闭）
function _toggleGroupDd(event) {
  if (event) event.stopPropagation();
  const menu = document.getElementById('group-dd-menu');
  if (!menu) return;
  const open = menu.classList.toggle('open');
  if (open) {
    // 延迟到本次点击冒泡结束后再挂载，避免立刻被自身的 click 关掉
    setTimeout(() => document.addEventListener('click', _closeGroupDdOnOutside), 0);
  } else {
    document.removeEventListener('click', _closeGroupDdOnOutside);
  }
}

function _closeGroupDdOnOutside(e) {
  const dd = document.getElementById('group-dd');
  if (dd && dd.contains(e.target)) return;  // 点在下拉内部，忽略
  const menu = document.getElementById('group-dd-menu');
  if (menu) menu.classList.remove('open');
  document.removeEventListener('click', _closeGroupDdOnOutside);
}

// 自定义分组下拉：收起/展开某父级（剧本名·多集系列）下的二级阶段子分组。
// 折叠态持久化到 state.groupCollapsed，工具条重渲后仍保留。
function _toggleGroupCollapse(event, el) {
  if (event) event.stopPropagation();  // 不触发父级选项的选中
  const parent = el.dataset.parent;
  state.groupCollapsed = state.groupCollapsed || {};
  const collapsed = !state.groupCollapsed[parent];
  state.groupCollapsed[parent] = collapsed;
  el.textContent = collapsed ? '▸' : '▾';
  const sel = (window.CSS && CSS.escape) ? CSS.escape(parent) : parent;
  const kids = document.querySelector(`.group-dd-children[data-parent-children="${sel}"]`);
  if (kids) { kids.style.display = collapsed ? 'none' : ''; kids.dataset.collapsed = collapsed ? '1' : '0'; }
}

// 自定义分组下拉：菜单内搜索过滤。空查询 → 还原折叠态；非空 → 展开并仅显示命中项。
function _filterGroupDd(q) {
  const menu = document.getElementById('group-dd-menu');
  if (!menu) return;
  const query = (q || '').trim().toLowerCase();
  const hit = (el) => !!el && el.textContent.toLowerCase().includes(query);

  // 顶层直接选项（全部任务 / 未分组 / 普通分组）
  menu.querySelectorAll(':scope > .group-dd-opt').forEach(opt => {
    opt.style.display = (!query || hit(opt)) ? '' : 'none';
  });

  // 父级 + 其二级阶段
  menu.querySelectorAll('.group-dd-prow').forEach(prow => {
    const kids = prow.nextElementSibling && prow.nextElementSibling.classList.contains('group-dd-children')
      ? prow.nextElementSibling : null;
    const toggle = prow.querySelector('.group-dd-toggle');
    const parentOpt = prow.querySelector('.group-dd-opt');
    const childOpts = kids ? [...kids.querySelectorAll('.group-dd-opt')] : [];
    if (!query) {
      // 还原：父级行可见、子项全可见、容器按持久折叠态显示
      prow.style.display = '';
      childOpts.forEach(c => { c.style.display = ''; });
      if (kids) {
        const collapsed = kids.dataset.collapsed === '1';
        kids.style.display = collapsed ? 'none' : '';
        if (toggle) toggle.textContent = collapsed ? '▸' : '▾';
      }
      return;
    }
    const parentHit = hit(parentOpt);
    let anyChild = false;
    childOpts.forEach(c => { const m = hit(c); c.style.display = m ? '' : 'none'; if (m) anyChild = true; });
    prow.style.display = (parentHit || anyChild) ? '' : 'none';
    if (kids) {
      kids.style.display = anyChild ? '' : 'none';  // 命中子项时强制展开
      if (toggle) toggle.textContent = anyChild ? '▾' : '▸';
    }
  });
}

// Combobox IME 守护：拼音中的 input 不触发切换
let _groupComboComposing = false;

function _onGroupComboComposition(started, finalValue) {
  _groupComboComposing = !!started;
  if (!started) _onGroupComboInput(finalValue);
}

function _onGroupComboInput(value) {
  if (_groupComboComposing) return;
  // datalist 输入：value 是原始字符串；空 = 清除；__none__ = 未分组
  const v = (value || '').trim();
  if (!v) { clearGroupFilter(); return; }
  // 确认该组名确实存在（用户可能在输入过程中敲了一半），仅当匹配已知组时才切换
  const known = new Set((state.groupsIndex && state.groupsIndex.groups || []).map(g => g.name));
  if (v === '__none__' || known.has(v)) {
    state.groupFilter = v;
    showView('tasks');
  }
  // 否则等用户继续输入或失焦
}

// 任务搜索：IME 组合期间暂不触发（避免拼音串被当作搜索词 + 避免 renderTasks
// 重建 DOM 打断组合）。toolbar 已拆出 #task-list 容器，renderTasks 不再重建
// 输入框节点，所以只需在 composing 期间跳过搜索即可。
let _taskSearchTimer = null;
let _taskSearchComposing = false;

function _onTaskSearchComposition(started, finalValue) {
  _taskSearchComposing = !!started;
  if (!started) {
    // 组合刚结束，用最终值立即搜索一次，不等后续 input 事件
    if (_taskSearchTimer) clearTimeout(_taskSearchTimer);
    state.taskSearch = (finalValue || '').trim();
    state.taskPage = 1;
    renderTasks();
  }
}

function _onTaskSearchInput(value) {
  if (_taskSearchComposing) return; // IME 组合中，不处理中间状态
  if (_taskSearchTimer) clearTimeout(_taskSearchTimer);
  _taskSearchTimer = setTimeout(() => {
    state.taskSearch = (value || '').trim();
    state.taskPage = 1;
    renderTasks();
  }, 200);
}

function _placeCaretAtEnd(inp) {
  if (inp && typeof inp.value === 'string') {
    const v = inp.value;
    inp.value = '';
    inp.value = v;
  }
}

// 根据 state.taskSearch 在 state.tasks 上做模糊过滤（纯前端）
function _matchTaskSearch(t, needle) {
  if (!needle) return true;
  const n = needle.toLowerCase();
  const cfg = t.config || {};
  const hay = [
    t.task_name,
    t.batch_dir_name,
    t.group_name,
    ...((cfg.llm || []).map(s => (s || '').replace(/\.yaml$/, ''))),
    ...((cfg.image || []).map(s => (s || '').replace(/\.yaml$/, ''))),
    ...((cfg.video || []).map(s => (s || '').replace(/\.yaml$/, ''))),
  ].filter(Boolean).join(' ').toLowerCase();
  return hay.includes(n);
}

// 生成范式筛选：空 = 不限；自定义子任务无范式概念，被任意非空范式过滤掉。
function _matchParadigm(t, paradigm) {
  if (!paradigm) return true;
  const cfg = t.config || {};
  if ((t.pipeline_type || cfg.pipeline_type) === 'custom') return false;
  return (typeof _refModeLabel === 'function' ? _refModeLabel(cfg) : '') === paradigm;
}

// 对比阶段筛选：空 = 不限；非批量任务被任意非空对比阶段过滤掉。
function _matchBench(t, bench) {
  if (!bench) return true;
  const cfg = t.config || {};
  if ((t.pipeline_type || cfg.pipeline_type) === 'custom') return false;
  return (typeof _benchmarkDim === 'function' ? _benchmarkDim(cfg) : '') === bench;
}

function taskActionButtons(tid, status, opts = {}) {
  const sm = opts.sm !== false ? ' btn-sm' : '';
  const isRunning = status === 'running';
  const isWaiting = status === 'waiting_human';
  const isActive = isRunning || isWaiting;
  const isCustom = !!opts.isCustom;
  const vo = state.viewOnly;
  const favIcon = opts.favorited ? '\u2605' : '\u2606';
  const favStyle = opts.favorited ? 'color:#f5a623;border-color:#f5a623' : '';
  const favTip = opts.favorited ? '取消收藏' : '收藏此任务';
  return [
    !vo && !opts.noFavorite ? `<button class="btn${sm}" style="${favStyle}" data-tip="${favTip}" onclick="toggleFavorite('${tid}')">${favIcon}</button>` : '',
    opts.showDetail ? `<button class="btn${sm}" onclick="showView('detail','${tid}')">查看详情</button>` : '',
    !vo && !isCustom ? `<button class="btn${sm} btn-primary" data-tip="复制此任务配置到新建表单" onclick="cloneTaskConfig('${tid}')">${opts.cloneLabel || '复制配置'}</button>` : '',
    !vo && isCustom ? `<button class="btn${sm} btn-primary" data-tip="为该自定义模式任务新增一个可独立配置模型组合的子任务" onclick="showView('add-subtask','${tid}')">添加子任务</button>` : '',
    !vo && opts.isShared && ['finished','completed','partial_error','cancelled','idle','error'].includes(status) ? `<button class="btn${sm} btn-primary" data-tip="复用本任务已算好的共享阶段（剧本分析/分镜等），为同一剧本新增一个新模型组合的子任务，无需重跑上游分析" onclick="showAddSharedSubtaskDialog('${tid}')">添加子任务</button>` : '',
    !vo && opts.isShared && status !== 'running' && (opts.subtaskCount || 0) > 1 ? `<button class="btn${sm} btn-purple" data-tip="不可逆操作：将此共享模式任务拆分为多个可独立配置/操作的自定义子任务" onclick="convertToCustomMode('${tid}')">切换为自定义模式</button>` : '',
    !vo && isWaiting && !isCustom ? `<button class="btn${sm} btn-warning"${opts.sm === false ? ' style="font-weight:600"' : ''} data-tip="确认当前阶段选择结果，推进到下一阶段" onclick="resumeTask('${tid}')">▶ 继续下一阶段</button>` : '',
    !vo && !isActive && !isCustom ? `<button class="btn${sm} btn-success" data-tip="只续跑当前这一个任务：从断点处补跑失败/缺失的部分，跳过已完成阶段（不影响同系列其它集/组合）" onclick="resumeTask('${tid}')">续跑单集</button>` : '',
    !vo && !isActive && !isCustom && opts.seriesId && opts.seriesCombo ? `<button class="btn${sm} btn-success" data-tip="只续跑当前任务所属的模型组合：续跑该组合失败/未完成集并继续生成后续集，不影响系列里其它组合" onclick="resumeSeriesCombo('${opts.seriesId}', '${opts.seriesCombo}')">续跑组合</button>` : '',
    !vo && !isActive && !isCustom && opts.seriesId ? `<button class="btn${sm} btn-success" data-tip="续跑整个多集系列：复用已完成集、断点续跑失败/未完成集，并继续生成后续未生成的集" onclick="resumeSeriesTask('${opts.seriesId}')">续跑系列</button>` : '',
    !vo && !isActive && opts.fullProbeId ? `<button class="btn${sm} btn-success" data-tip="续跑整条全流程对比：复用已完成段（①LLM/②图像/③视频）、续跑未完成段，并自动接力补建后续段" onclick="resumeFullPipelineProbe('${opts.fullProbeId}')">续跑全流程</button>` : '',
    !vo && isActive ? `<button class="btn${sm} btn-danger" data-tip="终止后台运行进程" onclick="cancelTask('${tid}')">${opts.cancelLabel || '取消'}</button>` : '',
    !vo && !isActive && opts.showDelete ? `<button class="btn${sm} btn-warning" data-tip="归档任务（移出任务列表，可在已归档中恢复）" onclick="deleteTask('${tid}')">归档</button>` : '',
    !vo && !isActive && !isCustom ? `<button class="btn${sm} btn-danger" data-tip="选择从某一阶段重新生成：保留所选阶段之前的产物，重做该阶段及之后（合并原「原地重跑」与「从共享阶段重跑」）" onclick="regenerateTask('${tid}')">重新生成</button>` : '',
    !vo && !isActive ? `<button class="btn${sm} btn-danger" data-tip="删除任务（可恢复，移动到 delete任务 目录）" onclick="softDeleteTask('${tid}')">删除</button>` : '',
    `<button class="btn${sm}" data-tip="复制任务分享链接（包含所有子任务）" onclick="copyTaskShareLink('${tid}')">🔗 分享</button>`,
  ].filter(Boolean).join('\n');
}

function renderTasks() {
  const el = document.getElementById('task-list');
  // 前端过滤：搜索词 + 生成范式 + 对比阶段（叠加生效）
  const needle = state.taskSearch || '';
  const paradigm = state.paradigmFilter || '';
  const bench = state.benchFilter || '';
  const onlyFR = !!state.onlyFailedRunning;
  const hideMod = !!state.hideModeration;
  const hasFilter = !!(needle || paradigm || bench || onlyFR || hideMod);
  const visible = hasFilter
    ? state.tasks.filter(t => _matchTaskSearch(t, needle)
        && _matchParadigm(t, paradigm) && _matchBench(t, bench)
        && _matchStatusFilter(t) && _matchHideModeration(t))
    : state.tasks;

  if (!visible.length) {
    const header = _groupFilterStrip();
    let emptyMsg;
    if (!state.tasks.length) {
      emptyMsg = state.groupFilter
        ? '<div class="empty">该分组下暂无任务</div>'
        : '<div class="empty"><div class="empty-icon">📋</div>暂无任务，点击"新建任务"开始</div>';
    } else {
      emptyMsg = '<div class="empty">当前筛选条件下无匹配任务</div>';
    }
    el.innerHTML = header + emptyMsg;
    return;
  }
  // 分页：每页 20 条，避免一次性渲染上千张卡片把前端卡死。state.taskPage 越界时钳回合法范围
  // （筛选/删除后总数变化、轮询刷新时都可能越界）。
  const totalPages = Math.max(1, Math.ceil(visible.length / _TASKS_PAGE_SIZE));
  if (!Number.isInteger(state.taskPage) || state.taskPage < 1) state.taskPage = 1;
  if (state.taskPage > totalPages) state.taskPage = totalPages;
  const pageStart = (state.taskPage - 1) * _TASKS_PAGE_SIZE;
  const pageItems = visible.slice(pageStart, pageStart + _TASKS_PAGE_SIZE);
  const pager = _tasksPager(visible.length, totalPages);
  const vo = state.viewOnly;
  const selBar = vo ? '' : `<div class="batch-select-bar">
    <label class="batch-select-all"><input type="checkbox" onchange="_batchToggleAll(this.checked)"> 全选本页 (${pageItems.length})</label>
    <span class="batch-select-count" id="batch-sel-count"></span>
    <button class="btn btn-sm btn-primary" id="batch-share-btn" style="display:none" onclick="batchShareTasks()">批量分享</button>
    <button class="btn btn-sm" id="batch-group-btn" style="display:none" onclick="batchAssignGroup()">批量分组</button>
    <button class="btn btn-sm" id="batch-archive-btn" style="display:none" onclick="batchArchiveTasks()">批量归档</button>
    <button class="btn btn-sm btn-danger" id="batch-delete-btn" style="display:none" onclick="batchSoftDeleteTasks()">批量删除</button>
  </div>`;
  el.innerHTML = _groupFilterStrip() + selBar + pager + pageItems.map(t => {
    const cfg = t.config || {};
    const tIsCustom = (t.pipeline_type || cfg.pipeline_type) === 'custom';
    const comps = tIsCustom ? '自定义子任务' : _compsDisplay(cfg);
    const ptLabels = { shared: '共享阶段批量', regular: '常规笛卡尔积', custom: '自定义子任务' };
    const ptLabel = ptLabels[t.pipeline_type || cfg.pipeline_type] || '常规';
    const _modeTag = _taskModeTag(cfg);
    const _groupTag = _groupBadgeHtml(t.group_name, t.task_id);
    const chk = vo ? '' : `<input type="checkbox" class="batch-task-chk" data-tid="${t.task_id}" onchange="_batchSelChange()" ${state.selectedTaskIds.has(t.task_id) ? 'checked' : ''}>`;
    return `<div class="card batch-card">
      ${chk}
      <div class="batch-card-body">
        <div class="card-header">
          <span class="card-title" id="task-title-${t.task_id}"><span class="card-title-text" title="${esc(t.task_name)}">${esc(t.task_name)}</span><button class="btn-icon-inline" onclick="event.stopPropagation();renameTask('${t.task_id}')" title="重命名" style="margin-left:4px">✎</button></span>
          ${t.batch_dir_name ? `<span class="card-dir-name" title="后台任务目录名：${esc(t.batch_dir_name)}">${esc(t.batch_dir_name)}</span>` : ''}
          ${_modeTag}
          ${_groupTag}
          ${badge(t.status, t.run_mode)}
        </div>
        ${_moderationBadgeHtml(t)}
        <div class="card-meta">
          ${esc(ptLabel)}
          &nbsp;|&nbsp; 提交: ${esc(t.submitted_at || '')}
          ${t.finished_at ? ' | 完成: ' + esc(t.finished_at) : ''}
        </div>
        <div class="card-meta" ${!tIsCustom ? `title="${esc(_compApiTip(cfg))}" style="cursor:default"` : ''}>${esc(comps)}${_refModeBadgeHtml(cfg, tIsCustom)}${_benchmarkStageBadgeHtml(cfg, tIsCustom)}</div>
        <div class="card-actions">
          ${taskActionButtons(t.task_id, t.status, { showDetail: true, showDelete: true, isCustom: tIsCustom, favorited: !!t.favorited, seriesId: t.series_id, seriesCombo: t.series_combo, fullProbeId: t.full_probe_id, isShared: (t.pipeline_type || cfg.pipeline_type) === 'shared', subtaskCount: t.subtask_count, isSharedKeep: (t.pipeline_type || cfg.pipeline_type) === 'shared' && (cfg.keep_shared || t.keep_shared_effective) })}
        </div>
      </div>
    </div>`;
  }).join('') + pager;
}

// 每页任务卡片数（分页，防止一次性渲染过多卡片导致卡顿）。
const _TASKS_PAGE_SIZE = 20;

// 分页控件（列表上下各渲染一条）。单页时只显示总数，不显示翻页按钮。
function _tasksPager(total, totalPages) {
  if (totalPages <= 1) {
    return `<div class="tasks-pager" style="text-align:center;color:var(--text-2);font-size:12px;margin:8px 0">共 ${total} 个任务</div>`;
  }
  const p = state.taskPage;
  const from = (p - 1) * _TASKS_PAGE_SIZE + 1;
  const to = Math.min(p * _TASKS_PAGE_SIZE, total);
  const btn = (label, target, disabled) =>
    `<button class="btn btn-sm"${disabled ? ' disabled' : ` onclick="_gotoTaskPage(${target})"`}>${label}</button>`;
  return `<div class="tasks-pager" style="display:flex;align-items:center;gap:8px;justify-content:center;flex-wrap:wrap;margin:10px 0">
    ${btn('« 首页', 1, p <= 1)}
    ${btn('‹ 上一页', p - 1, p <= 1)}
    <span style="color:var(--text-2);font-size:13px">第 ${p} / ${totalPages} 页 · 第 ${from}-${to} 条 / 共 ${total} 条</span>
    ${btn('下一页 ›', p + 1, p >= totalPages)}
    ${btn('末页 »', totalPages, p >= totalPages)}
  </div>`;
}

// 翻页：切页前清空跨页选择（批量选择仅作用于当前页，避免翻页后选择状态混乱/静默丢失），
// 重渲后滚动到列表顶部。
function _gotoTaskPage(p) {
  state.taskPage = p;
  state.selectedTaskIds.clear();
  renderTasks();
  const el = document.getElementById('task-list');
  if (el) el.scrollIntoView({ block: 'start', behavior: 'auto' });
}

function _batchToggleAll(checked) {
  document.querySelectorAll('.batch-task-chk').forEach(cb => { cb.checked = checked; });
  _batchSelChange();
}

function _batchSelChange() {
  state.selectedTaskIds.clear();
  document.querySelectorAll('.batch-task-chk:checked').forEach(cb => {
    state.selectedTaskIds.add(cb.dataset.tid);
  });
  const n = state.selectedTaskIds.size;
  const countEl = document.getElementById('batch-sel-count');
  const ids = ['batch-share-btn', 'batch-group-btn', 'batch-archive-btn', 'batch-delete-btn'];
  if (countEl) countEl.textContent = n > 0 ? `已选 ${n} 个任务` : '';
  ids.forEach(id => {
    const el = document.getElementById(id);
    if (el) el.style.display = n > 0 ? '' : 'none';
  });
}

async function loadCollectionTasks(colId, isRefresh) {
  if (state.refreshTimer) { clearInterval(state.refreshTimer); state.refreshTimer = null; }
  const el = document.getElementById('task-list');
  if (!isRefresh) el.innerHTML = '<div class="loading"><div class="spinner"></div></div>';
  try {
    const data = await api(`/api/share-collections/${colId}`);
    const tasks = data.tasks || [];
    const title = data.title;
    let html = `<div class="collection-header">
      <span class="collection-title">${title ? esc(title) : '批量分享'}</span>
      <span class="collection-meta">${tasks.length} 个任务 · 创建于 ${esc(data.created_at || '')}</span>
    </div>`;
    if (!tasks.length) {
      html += '<div class="empty"><div class="empty-icon">📋</div>集合中的任务已不存在</div>';
    } else {
      html += tasks.map(t => {
        const cfg = t.config || {};
        const tIsCustom = (t.pipeline_type || cfg.pipeline_type) === 'custom';
        const comps = tIsCustom ? '自定义子任务' : _compsDisplay(cfg);
        const ptLabels = { shared: '共享阶段批量', regular: '常规笛卡尔积', custom: '自定义子任务' };
        const ptLabel = ptLabels[t.pipeline_type || cfg.pipeline_type] || '常规';
        const _modeTag = _taskModeTag(cfg);
        return `<div class="card">
          <div class="card-header">
            <span class="card-title"><span class="card-title-text" title="${esc(t.task_name)}">${esc(t.task_name)}</span></span>
            ${t.batch_dir_name ? `<span class="card-dir-name" title="${esc(t.batch_dir_name)}">${esc(t.batch_dir_name)}</span>` : ''}
            ${_modeTag}
            ${badge(t.status, t.run_mode)}
          </div>
          <div class="card-meta">
            ${esc(ptLabel)}
            &nbsp;|&nbsp; 提交: ${esc(t.submitted_at || '')}
            ${t.finished_at ? ' | 完成: ' + esc(t.finished_at) : ''}
          </div>
          <div class="card-meta" ${!tIsCustom ? `title="${esc(_compApiTip(cfg))}" style="cursor:default"` : ''}>${esc(comps)}${_refModeBadgeHtml(cfg, tIsCustom)}${_benchmarkStageBadgeHtml(cfg, tIsCustom)}</div>
          <div class="card-actions">
            <button class="btn btn-sm" onclick="showView('detail','${t.task_id}')">查看详情</button>
            <button class="btn btn-sm" data-tip="复制任务分享链接" onclick="copyTaskShareLink('${t.task_id}')">分享</button>
          </div>
        </div>`;
      }).join('');
    }
    el.innerHTML = html;
    state.tasks = tasks;
    if (tasks.some(t => t.status === 'running')) {
      state.refreshTimer = setInterval(async () => {
        const focusSnap = _captureFocus();
        const scrollY = window.scrollY;
        await loadCollectionTasks(colId, true);
        window.scrollTo(0, scrollY);
        _restoreFocus(focusSnap);
      }, 5000);
    }
  } catch (e) {
    if (!isRefresh) el.innerHTML = `<div class="empty">加载分享集合失败: ${esc(e.message)}</div>`;
  }
}

async function renameTask(tid) {
  if (_guardViewOnly()) return;
  const task = (state.tasks || []).find(x => x.task_id === tid);
  const currentName = task ? task.task_name : '';
  const newName = prompt('请输入新的任务名称：', currentName);
  if (newName === null || newName.trim() === '' || newName.trim() === currentName) return;
  try {
    await api(`/api/tasks/${tid}/rename`, {
      method: 'POST',
      body: JSON.stringify({ task_name: newName.trim() }),
    });
    if (task) task.task_name = newName.trim();
    const titleEl = document.getElementById(`task-title-${tid}`);
    const titleTextEl = titleEl ? titleEl.querySelector('.card-title-text') : null;
    if (titleTextEl) {
      titleTextEl.textContent = newName.trim();
      titleTextEl.title = newName.trim();
    } else if (titleEl) {
      titleEl.textContent = newName.trim();
    }
    if (state.currentTaskId === tid) {
      const detailTitle = document.getElementById('detail-title');
      if (detailTitle && task) {
        detailTitle.innerHTML = `${esc(task.task_name)} <button class="btn-icon-inline" onclick="event.stopPropagation();renameTask('${tid}')" title="重命名">✎</button> ${badge(task.status, task.run_mode)}`;
      }
    }
    toast('任务已重命名', 'success');
  } catch (e) { toast('重命名失败: ' + e.message, 'error'); }
}

async function loadFavoriteTasks() {
  const el = document.getElementById('favorites-list');
  el.innerHTML = '<div class="loading"><div class="spinner"></div></div>';
  try {
    // 并行拉 groups 保证卡片上 #group_name badge 的 emoji/颜色能正确渲染
    // （用户直接进收藏/归档页时 state.groupsIndex 可能还没填充）
    const [groupsIdx, tasks] = await Promise.all([
      api('/api/groups').catch(() => state.groupsIndex),
      api('/api/tasks/favorites'),
    ]);
    if (groupsIdx) state.groupsIndex = groupsIdx;
    renderFavoriteTasks(tasks);
  } catch (e) { el.innerHTML = `<div class="empty">加载失败: ${esc(e.message)}</div>`; }
}

function renderFavoriteTasks(tasks) {
  const el = document.getElementById('favorites-list');
  if (!tasks.length) {
    el.innerHTML = '<div class="empty"><div class="empty-icon">\u2605</div>暂无收藏任务，在任务列表中点击 \u2606 收藏</div>';
    return;
  }
  el.innerHTML = tasks.map(t => {
    const cfg = t.config || {};
    const tIsCustom = (t.pipeline_type || cfg.pipeline_type) === 'custom';
    const comps = tIsCustom ? '自定义子任务' : _compsDisplay(cfg);
    const ptLabels = { shared: '共享阶段批量', regular: '常规笛卡尔积', custom: '自定义子任务' };
    const ptLabel = ptLabels[t.pipeline_type || cfg.pipeline_type] || '常规';
    const _modeTag = _taskModeTag(cfg);
    const _groupTag = _groupBadgeHtml(t.group_name, t.task_id);
    // Multi-episode lineage badge: if this task inherited assets, show ← <source ids>
    const _lineageTag = (Array.isArray(t.inherited_from) && t.inherited_from.length)
      ? `<span class="badge" style="background:#722ed1;color:white;font-size:11px;margin-left:6px" title="继承自：${esc(t.inherited_from.join(', '))}">← ${t.inherited_from.length} 集</span>`
      : '';
    return `<div class="card">
      <div class="card-header">
        <span class="card-title" id="task-title-${t.task_id}"><span class="card-title-text" title="${esc(t.task_name)}">${esc(t.task_name)}</span><button class="btn-icon-inline" onclick="event.stopPropagation();renameTask('${t.task_id}')" title="重命名" style="margin-left:4px">✎</button></span>
        ${t.batch_dir_name ? `<span class="card-dir-name" title="后台任务目录名：${esc(t.batch_dir_name)}">${esc(t.batch_dir_name)}</span>` : ''}
        ${_modeTag}
        ${_groupTag}
        ${_lineageTag}
        ${badge(t.status, t.run_mode)}
      </div>
      <div class="card-meta">
        ${esc(ptLabel)}
        &nbsp;|&nbsp; 提交: ${esc(t.submitted_at || '')}
        ${t.finished_at ? ' | 完成: ' + esc(t.finished_at) : ''}
      </div>
      <div class="card-meta" ${!tIsCustom ? `title="${esc(_compApiTip(cfg))}" style="cursor:default"` : ''}>${esc(comps)}${_refModeBadgeHtml(cfg, tIsCustom)}${_benchmarkStageBadgeHtml(cfg, tIsCustom)}</div>
      <div class="card-actions">
        ${taskActionButtons(t.task_id, t.status, { showDetail: true, showDelete: true, isCustom: tIsCustom, favorited: true, seriesId: t.series_id, seriesCombo: t.series_combo, fullProbeId: t.full_probe_id, isShared: (t.pipeline_type || cfg.pipeline_type) === 'shared', subtaskCount: t.subtask_count, isSharedKeep: (t.pipeline_type || cfg.pipeline_type) === 'shared' && (cfg.keep_shared || t.keep_shared_effective) })}
      </div>
    </div>`;
  }).join('');
}

async function loadArchivedTasks() {
  const el = document.getElementById('archived-list');
  el.innerHTML = '<div class="loading"><div class="spinner"></div></div>';
  try {
    const [groupsIdx, tasks] = await Promise.all([
      api('/api/groups').catch(() => state.groupsIndex),
      api('/api/tasks/archived'),
    ]);
    if (groupsIdx) state.groupsIndex = groupsIdx;
    renderArchivedTasks(tasks);
  } catch (e) { el.innerHTML = `<div class="empty">加载失败: ${esc(e.message)}</div>`; }
}

function renderArchivedTasks(tasks) {
  const el = document.getElementById('archived-list');
  if (!tasks.length) {
    el.innerHTML = '<div class="empty"><div class="empty-icon">📦</div>暂无归档任务</div>';
    return;
  }
  el.innerHTML = tasks.map(t => {
    const cfg = t.config || {};
    const tIsCustom = (t.pipeline_type || cfg.pipeline_type) === 'custom';
    const comps = tIsCustom ? '自定义子任务' : _compsDisplay(cfg);
    const ptLabels = { shared: '共享阶段批量', regular: '常规笛卡尔积', custom: '自定义子任务' };
    const ptLabel = ptLabels[t.pipeline_type || cfg.pipeline_type] || '常规';
    const _groupTag = _groupBadgeHtml(t.group_name, t.task_id, { showClose: false });
    return `<div class="card" style="opacity:0.85">
      <div class="card-header">
        <span class="card-title"><span class="card-title-text" title="${esc(t.task_name)}">${esc(t.task_name)}</span></span>
        ${t.batch_dir_name ? `<span class="card-dir-name" title="${esc(t.batch_dir_name)}">${esc(t.batch_dir_name)}</span>` : ''}
        ${_groupTag}
        <span class="badge" style="background:var(--surface-2);color:var(--text-2)">已归档</span>
      </div>
      <div class="card-meta">
        ${esc(ptLabel)}
        &nbsp;|&nbsp; 提交: ${esc(t.submitted_at || '')}
        ${t.archived_at ? ' | 归档: ' + esc(t.archived_at) : ''}
      </div>
      <div class="card-meta" ${!tIsCustom ? `title="${esc(_compApiTip(cfg))}" style="cursor:default"` : ''}>${esc(comps)}</div>
      <div class="card-actions">
        <button class="btn btn-sm" onclick="showView('detail','${t.task_id}')">查看详情</button>
        <button class="btn btn-sm" style="color:var(--green)" onclick="restoreTask('${t.task_id}')">恢复任务</button>
        <button class="btn btn-sm btn-danger" onclick="permanentDeleteTask('${t.task_id}')">永久删除</button>
      </div>
    </div>`;
  }).join('');
}


// ═══════════════════════════════════════════════
// 分组管理视图
// ═══════════════════════════════════════════════

const GROUP_COLOR_PALETTE = [
  { token: '', label: '默认', hex: '#a371f7' },
  { token: 'purple', label: '紫', hex: '#a371f7' },
  { token: 'blue', label: '蓝', hex: '#58a6ff' },
  { token: 'cyan', label: '青', hex: '#39d0d8' },
  { token: 'green', label: '绿', hex: '#3fb950' },
  { token: 'yellow', label: '黄', hex: '#d29922' },
  { token: 'orange', label: '橙', hex: '#f78166' },
  { token: 'red', label: '红', hex: '#f85149' },
  { token: 'gray', label: '灰', hex: '#8b949e' },
];
const GROUP_EMOJI_PRESETS = ['🧪', '🎯', '📊', '🎨', '🔥', '🚀', '⚡', '🔬', '📦', '🏗️', '💡', '🛠️'];

function _groupColorHex(token) {
  const p = GROUP_COLOR_PALETTE.find(c => c.token === token);
  return (p && p.hex) || '#a371f7';
}

// 安全地把组名编成 HTML id 片段：不可逆但保证同一组名产生同一 id，
// 不同组名必然产生不同 id（避免 "test a" 和 "test-a" 冲突）
function _safeDomId(s) {
  return String(s).replace(/[^a-zA-Z0-9]/g, ch => '_' + ch.codePointAt(0).toString(16) + '_');
}

async function loadGroupsIndex() {
  const el = document.getElementById('groups-index');
  if (!el) return;
  el.innerHTML = '<div class="loading"><div class="spinner"></div></div>';
  try {
    const data = await api('/api/groups');
    state.groupsIndex = data;
    renderGroupsIndex(data);
  } catch (e) { el.innerHTML = `<div class="empty">加载失败: ${esc(e.message)}</div>`; }
}

function renderGroupsIndex(data) {
  const el = document.getElementById('groups-index');
  if (!el) return;
  const groups = (data && data.groups) || [];
  const ungrouped = (data && data.ungrouped) || { task_count: 0, archived_count: 0 };

  if (!groups.length && ungrouped.task_count === 0 && ungrouped.archived_count === 0) {
    el.innerHTML = '<div class="empty"><div class="empty-icon">🗂️</div>暂无分组，在任务列表中勾选任务并点击"批量分组"开始</div>';
    return;
  }

  // 搜索
  const needle = (state.groupsSearch || '').toLowerCase();
  const matched = needle
    ? groups.filter(g => {
        const hay = [g.name, g.description, g.emoji].filter(Boolean).join(' ').toLowerCase();
        return hay.includes(needle);
      })
    : groups;

  const searchUi = groups.length > 3
    ? `<div class="groups-index-search">
        <input type="search" placeholder="🔍 搜索分组名 / 描述..." value="${esc(state.groupsSearch || '')}"
               oninput="_onGroupsSearchInput(this.value)"
               style="width:100%;max-width:360px;padding:6px 10px;font-size:13px;background:var(--bg-0);color:var(--text-0);border:1px solid var(--border);border-radius:4px">
      </div>`
    : '';

  let html = searchUi + '<div class="groups-index-list">';
  // 两级聚合展示：子分组（剧本名·阶段·时长·多集系列）收进父级（剧本名·多集系列）可折叠组。
  const { standalone, parents } = _buildGroupTree(matched);
  for (const g of standalone) {
    html += _renderGroupRow(g, false);
  }
  for (const p of parents) {
    html += _renderGroupParent(p);
  }
  if (needle && !matched.length) {
    html += `<div class="empty">搜索「${esc(needle)}」无匹配分组</div>`;
  }
  if (ungrouped.task_count > 0 || ungrouped.archived_count > 0) {
    html += _renderGroupRow({ name: null, task_count: ungrouped.task_count, archived_count: ungrouped.archived_count }, true);
  }
  html += '</div>';
  el.innerHTML = html;
}

function _renderGroupRow(g, isUngrouped, opts) {
  opts = opts || {};
  const isChild = opts.childLabel != null;
  const vo = state.viewOnly;
  const name = g.name;
  const filterArg = isUngrouped ? '__none__' : encodeURIComponent(name).replace(/'/g, "%27");
  const emoji = g.emoji || '';
  const colorHex = _groupColorHex(g.color || '');
  const badgeStyle = isUngrouped ? '' : `style="color:${colorHex};border-color:${colorHex}66;background:${colorHex}1a"`;
  // 子分组只显示「阶段·时长」短标签（前缀 ├），完整名仍是底层筛选值。
  const label = isUngrouped ? '未分组'
    : isChild ? `${emoji ? emoji + ' ' : ''}├ ${esc(opts.childLabel || name)}`
    : (emoji ? `${emoji} #${esc(name)}` : `#${esc(name)}`);
  const countParts = [`${g.task_count} 个任务`];
  if (g.archived_count > 0) countParts.push(`+${g.archived_count} 归档`);

  const actions = [];
  actions.push(`<button class="btn btn-sm" onclick="filterByGroup('${filterArg}')">查看任务</button>`);
  if (!vo && !isUngrouped) {
    actions.push(`<button class="btn btn-sm" onclick="_toggleGroupPanel('${filterArg}')" title="管理成员和元信息">👥 管理</button>`);
    actions.push(`<button class="btn btn-sm" onclick="renameGroup('${filterArg}')" title="重命名此分组">✏️</button>`);
    actions.push(`<button class="btn btn-sm btn-danger" onclick="dissolveGroup('${filterArg}', ${g.task_count + g.archived_count})" title="解散此分组">🗑️</button>`);
  }

  const expanded = !isUngrouped && state.expandedGroups && state.expandedGroups.has(name);
  const panelHtml = expanded ? _renderGroupInlinePanel(g) : '';

  return `<div class="groups-index-row-wrap${isChild ? ' groups-index-child' : ''}">
    <div class="groups-index-row">
      <span class="group-tag" ${badgeStyle} style="cursor:pointer" onclick="filterByGroup('${filterArg}')" title="${esc(name)}">${label}</span>
      ${g.description ? `<span class="groups-index-desc" title="${esc(g.description)}">${esc(g.description)}</span>` : ''}
      <span class="groups-index-count">${countParts.join(' · ')}</span>
      <span class="groups-index-actions">${actions.join(' ')}</span>
    </div>
    ${panelHtml}
  </div>`;
}

// 父级表头（剧本名·多集系列）：可折叠 + 汇总计数，下挂各子对比行。
function _renderGroupParent(p) {
  const collapsed = state.collapsedGroupParents && state.collapsedGroupParents.has(p.name);
  const arrow = collapsed ? '▸' : '▾';
  const encName = encodeURIComponent(p.name).replace(/'/g, "%27");
  const colorHex = _groupColorHex((p.self && p.self.color) || '');
  const emoji = (p.self && p.self.emoji) || '🗂️';
  const badgeStyle = `style="color:${colorHex};border-color:${colorHex}66;background:${colorHex}1a"`;
  const countParts = [`${p.rolledTask} 个任务`];
  if (p.rolledArchived > 0) countParts.push(`+${p.rolledArchived} 归档`);
  countParts.push(`${p.children.length} 个对比阶段`);
  // 「查看全部任务」= 聚合父级 + 全部子对比阶段（__parent__ sentinel → ?group_parent=）。
  const encParent = encodeURIComponent(_GROUP_PARENT_PREFIX + p.name).replace(/'/g, "%27");
  const allBtn = `<button class="btn btn-sm" onclick="event.stopPropagation();filterByGroup('${encParent}')">查看全部任务</button>`;

  let html = `<div class="groups-index-parent-wrap">
    <div class="groups-index-parent-head" onclick="_toggleGroupParent('${encName}')">
      <span class="groups-index-parent-arrow">${arrow}</span>
      <span class="group-tag" ${badgeStyle}>${emoji} #${esc(p.name)}</span>
      <span class="groups-index-count">${countParts.join(' · ')}</span>
      ${allBtn}
    </div>`;
  if (!collapsed) {
    html += '<div class="groups-index-children">';
    for (const c of p.children) {
      html += _renderGroupRow(c, false, { childLabel: _groupChildLabel(c.name) });
    }
    html += '</div>';
  }
  html += '</div>';
  return html;
}

function _toggleGroupParent(encodedName) {
  const name = decodeURIComponent(String(encodedName));
  state.collapsedGroupParents = state.collapsedGroupParents || new Set();
  if (state.collapsedGroupParents.has(name)) state.collapsedGroupParents.delete(name);
  else state.collapsedGroupParents.add(name);
  renderGroupsIndex(state.groupsIndex);
}

function _onGroupsSearchInput(v) {
  state.groupsSearch = (v || '').trim();
  renderGroupsIndex(state.groupsIndex);
  // 保持焦点
  setTimeout(() => {
    const inp = document.querySelector('.groups-index-search input');
    if (inp) { inp.focus(); _placeCaretAtEnd(inp); }
  }, 0);
}

function _toggleGroupPanel(encodedName) {
  const name = decodeURIComponent(String(encodedName));
  state.expandedGroups = state.expandedGroups || new Set();
  if (state.expandedGroups.has(name)) {
    state.expandedGroups.delete(name);
    renderGroupsIndex(state.groupsIndex);
  } else {
    state.expandedGroups.add(name);
    renderGroupsIndex(state.groupsIndex);
    // 展开后拉组内任务渲染到面板
    _loadGroupMembers(name);
  }
}

async function _loadGroupMembers(name) {
  const panelTid = 'grp-members-' + _safeDomId(name);
  const panelEl = document.getElementById(panelTid);
  if (!panelEl) return;
  panelEl.innerHTML = '<div class="loading"><div class="spinner"></div></div>';
  try {
    const tasks = await api(`/api/tasks?group=${encodeURIComponent(name)}`);
    _renderGroupMembersPanel(name, tasks);
  } catch (e) {
    panelEl.innerHTML = `<div class="empty">加载组员失败: ${esc(e.message)}</div>`;
  }
}

function _renderGroupMembersPanel(name, tasks) {
  const panelTid = 'grp-members-' + _safeDomId(name);
  const panelEl = document.getElementById(panelTid);
  if (!panelEl) return;
  if (!tasks.length) {
    panelEl.innerHTML = '<div class="empty" style="padding:8px">该分组暂无任务</div>';
    return;
  }
  const rows = tasks.map(t => {
    const name_ = esc(t.task_name || '');
    return `<div class="group-member-row">
      <span class="group-member-name">${name_}</span>
      ${badge(t.status, t.run_mode)}
      ${state.viewOnly ? '' : `<button class="btn btn-sm btn-danger" onclick="removeTaskFromGroup('${t.task_id}')" title="从此分组移除">✕</button>`}
      <button class="btn btn-sm" onclick="showView('detail','${t.task_id}')">详情</button>
    </div>`;
  }).join('');
  panelEl.innerHTML = `<div class="group-members-list">${rows}</div>`;
}

function _renderGroupInlinePanel(g) {
  const vo = state.viewOnly;
  const name = g.name;
  const encodedName = encodeURIComponent(name).replace(/'/g, "%27");
  const panelTid = 'grp-members-' + _safeDomId(name);

  // Meta editor (emoji + color + description)
  const emojiBtns = GROUP_EMOJI_PRESETS.map(e =>
    `<button class="btn btn-sm emoji-picker-btn${g.emoji === e ? ' selected' : ''}" onclick="_setGroupMetaEmoji('${encodedName}', '${e}')">${e}</button>`
  ).join('');
  const emojiClear = g.emoji
    ? `<button class="btn btn-sm" onclick="_setGroupMetaEmoji('${encodedName}', '')" title="清除 emoji">✕</button>`
    : '';

  const colorBtns = GROUP_COLOR_PALETTE.map(c => {
    const sel = (g.color || '') === c.token ? ' selected' : '';
    return `<button class="color-picker-btn${sel}" onclick="_setGroupMetaColor('${encodedName}', '${c.token}')"
             title="${c.label}" style="background:${c.hex}"></button>`;
  }).join('');

  const descVal = esc(g.description || '');

  const metaEditor = vo ? '' : `<div class="group-meta-editor">
    <div class="group-meta-row">
      <label class="group-meta-label">Emoji</label>
      <div class="emoji-picker">${emojiBtns}${emojiClear}</div>
    </div>
    <div class="group-meta-row">
      <label class="group-meta-label">颜色</label>
      <div class="color-picker">${colorBtns}</div>
    </div>
    <div class="group-meta-row">
      <label class="group-meta-label">描述</label>
      <textarea id="grp-desc-${encodedName}" class="group-desc-input" maxlength="200"
        placeholder="组的简短说明（最多 200 字符）"
        onblur="_saveGroupMetaDesc('${encodedName}', this.value)">${descVal}</textarea>
    </div>
  </div>`;

  const addBtn = vo ? '' : `<div class="group-members-toolbar">
    <button class="btn btn-sm btn-primary" onclick="_openAddMembersDialog('${encodedName}')">➕ 添加任务到本组</button>
  </div>`;

  return `<div class="group-inline-panel">
    ${metaEditor}
    <div class="group-members-section">
      <div class="group-members-heading">组内任务</div>
      ${addBtn}
      <div id="${panelTid}"><div class="loading"><div class="spinner"></div></div></div>
    </div>
  </div>`;
}

async function _setGroupMetaEmoji(encodedName, emoji) {
  const name = decodeURIComponent(String(encodedName));
  try {
    await api('/api/groups/meta', { method: 'PATCH', body: JSON.stringify({ name, emoji: emoji || '' }) });
    await loadGroupsIndex();
  } catch (e) { toast('保存 emoji 失败: ' + e.message, 'error'); }
}

async function _setGroupMetaColor(encodedName, color) {
  const name = decodeURIComponent(String(encodedName));
  try {
    await api('/api/groups/meta', { method: 'PATCH', body: JSON.stringify({ name, color: color || '' }) });
    await loadGroupsIndex();
  } catch (e) { toast('保存颜色失败: ' + e.message, 'error'); }
}

async function _saveGroupMetaDesc(encodedName, value) {
  const name = decodeURIComponent(String(encodedName));
  try {
    await api('/api/groups/meta', { method: 'PATCH', body: JSON.stringify({ name, description: (value || '').trim() }) });
    // 不全量刷，只 patch 当前 g 的 description 避免失焦后布局跳动
    const g = (state.groupsIndex && state.groupsIndex.groups || []).find(x => x.name === name);
    if (g) g.description = (value || '').trim();
    toast('描述已保存', 'success');
  } catch (e) { toast('保存描述失败: ' + e.message, 'error'); }
}

async function _openAddMembersDialog(encodedName) {
  const name = decodeURIComponent(String(encodedName));
  try {
    const allTasks = await api('/api/tasks');
    // 排除已在该组
    const candidates = allTasks.filter(t => (t.group_name || null) !== name);
    if (!candidates.length) {
      toast('已没有可添加的任务（全部已在此组或暂无任务）', 'info');
      return;
    }
    _showAddMembersModal(name, candidates);
  } catch (e) { toast('加载候选任务失败: ' + e.message, 'error'); }
}

function _showAddMembersModal(groupName, candidates) {
  const overlay = document.createElement('div');
  overlay.style.cssText = 'position:fixed;inset:0;background:rgba(0,0,0,.55);display:flex;align-items:center;justify-content:center;z-index:9999';
  const rows = candidates.map(t => {
    const gb = t.group_name ? ` <span style="color:var(--text-2);font-size:11px">当前：#${esc(t.group_name)}</span>` : '';
    return `<label class="add-member-row">
      <input type="checkbox" value="${t.task_id}">
      <span class="add-member-name">${esc(t.task_name || '')}</span>
      ${badge(t.status, t.run_mode)}
      ${gb}
    </label>`;
  }).join('');

  overlay.innerHTML = `
    <div style="background:var(--bg-1);border:1px solid var(--border);border-radius:12px;padding:20px;min-width:520px;max-width:640px;max-height:80vh;display:flex;flex-direction:column;box-shadow:0 8px 32px rgba(0,0,0,.3)">
      <div style="font-size:16px;font-weight:600;color:var(--text-0);margin-bottom:8px">添加任务到分组「${esc(groupName)}」</div>
      <div style="font-size:12px;color:var(--text-2);margin-bottom:12px">勾选需要加入的任务；若任务当前在其他组，会被迁移到本组</div>
      <div style="margin-bottom:10px">
        <input type="search" id="_add-mem-search" placeholder="🔍 筛选任务" oninput="_filterAddMemberRows(this.value)"
               style="width:100%;padding:6px 10px;font-size:13px;background:var(--bg-0);color:var(--text-0);border:1px solid var(--border);border-radius:4px">
      </div>
      <div id="_add-mem-list" class="add-members-list" style="flex:1;overflow-y:auto;border:1px solid var(--border);border-radius:6px;padding:6px">${rows}</div>
      <div style="display:flex;gap:10px;justify-content:space-between;align-items:center;margin-top:14px">
        <span id="_add-mem-count" style="color:var(--text-2);font-size:12px">已选 0 个</span>
        <div style="display:flex;gap:10px">
          <button class="btn" id="_add-mem-cancel">取消</button>
          <button class="btn btn-primary" id="_add-mem-confirm">确定加入</button>
        </div>
      </div>
    </div>`;
  document.body.appendChild(overlay);

  const listEl = overlay.querySelector('#_add-mem-list');
  const countEl = overlay.querySelector('#_add-mem-count');
  const updateCount = () => {
    const n = listEl.querySelectorAll('input[type=checkbox]:checked').length;
    countEl.textContent = `已选 ${n} 个`;
  };
  listEl.addEventListener('change', updateCount);

  overlay.querySelector('#_add-mem-cancel').onclick = () => overlay.remove();
  overlay.addEventListener('click', e => { if (e.target === overlay) overlay.remove(); });

  overlay.querySelector('#_add-mem-confirm').onclick = async () => {
    const ids = Array.from(listEl.querySelectorAll('input[type=checkbox]:checked')).map(cb => cb.value);
    if (!ids.length) { toast('请至少勾选一个任务', 'error'); return; }
    try {
      const res = await api('/api/tasks/batch-assign-group', {
        method: 'POST',
        body: JSON.stringify({ task_ids: ids, group_name: groupName }),
      });
      overlay.remove();
      toast(res.message || '已加入分组', 'success');
      await loadGroupsIndex();
      // 若该组展开中，刷新成员面板
      if (state.expandedGroups && state.expandedGroups.has(groupName)) {
        _loadGroupMembers(groupName);
      }
    } catch (e) { toast('加入分组失败: ' + e.message, 'error'); }
  };
}

function _filterAddMemberRows(needle) {
  const n = (needle || '').trim().toLowerCase();
  document.querySelectorAll('#_add-mem-list .add-member-row').forEach(row => {
    const txt = row.textContent.toLowerCase();
    row.style.display = (!n || txt.includes(n)) ? '' : 'none';
  });
}
