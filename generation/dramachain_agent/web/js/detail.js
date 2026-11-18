async function loadDetail(taskId) {
  clearInterval(state.refreshTimer);
  state.refreshTimer = null;
  // 清理任何启动 poller（旧 loadDetail 可能触发的 _schedulePostLaunchRefresh）
  if (state._launchPoller) {
    clearInterval(state._launchPoller);
    state._launchPoller = null;
  }
  state.elapsedTimers.forEach(t => clearInterval(t));
  state.elapsedTimers = [];

  state.currentTaskId = taskId;
  state.activeDetailTab = 'tab-subtasks';
  state.expandedSubs = new Set();
  state.subArtifactCache = {};
  state.currentIterationView = null;
  const el = document.getElementById('detail-content');
  el.innerHTML = '<div class="loading"><div class="spinner"></div></div>';

  try {
    const [task, subtasks] = await Promise.all([
      api(`/api/tasks/${taskId}`),
      api(`/api/tasks/${taskId}/subtasks`),
    ]);
    // Ensure scripts are loaded so _resolveScriptDisplayName can resolve names
    if (!state.scripts || !state.scripts.length) {
      try { state.scripts = await api('/api/scripts'); } catch(_) {}
    }
    renderDetail(task, subtasks);

    // 处理分享链接跳转：渲染完成后自动展开并滚动到目标子任务
    if (state.pendingSubNavigation) {
      const targetSub = state.pendingSubNavigation;
      state.pendingSubNavigation = null;
      setTimeout(() => {
        const headers = document.querySelectorAll('.subtask-header');
        for (const h of headers) {
          if (h.getAttribute('onclick')?.includes(`'${targetSub}'`)) {
            toggleSubtask(h, taskId, targetSub);
            setTimeout(() => h.scrollIntoView({ behavior: 'smooth', block: 'start' }), 200);
            break;
          }
        }
      }, 80);
    } else if (subtasks.length === 1) {
      setTimeout(() => {
        const h = document.querySelector('.subtask-header');
        if (h) toggleSubtask(h, taskId, subtasks[0].name);
      }, 80);
    }

    if (task.status === 'running') {
      state.refreshTimer = setInterval(async () => {
        try {
          const t = await api(`/api/tasks/${taskId}`);
          const s = await api(`/api/tasks/${taskId}/subtasks`);
          if (t.status !== 'running') {
            clearInterval(state.refreshTimer);
            state.refreshTimer = null;
            renderDetail(t, s);
          } else {
            refreshDetailPartial(t, s);
          }
          refreshVisibleSubLogs(taskId);
        } catch {}
      }, 4000);
    }
  } catch (e) { el.innerHTML = `<div class="empty">加载失败: ${esc(e.message)}</div>`; }
}

function renderDetail(task, subtasks) {
  state.elapsedTimers.forEach(t => clearInterval(t));
  state.elapsedTimers = [];
  state.currentSubtasks = subtasks;

  const cfg = task.config || {};
  const el = document.getElementById('detail-content');

  // Collect all components from task config + subtask configs for accurate display
  const _collectComponents = (key) => {
    const base = new Set((cfg[key] || []).map(stem));
    subtasks.forEach(s => {
      const cc = s.custom_config;
      if (cc && cc[key]) base.add(stem(cc[key]));
    });
    return [...base];
  };
  const _collectComponentFiles = (key) => {
    const base = new Set(cfg[key] || []);
    subtasks.forEach(s => {
      const cc = s.custom_config;
      if (cc && cc[key]) base.add(cc[key]);
    });
    return [...base];
  };
  const _compSpans = (label, key, type) => {
    const names = _collectComponents(key);
    const files = _collectComponentFiles(key);
    const tips = files.map(f => getApiTooltip(type, f)).filter(Boolean);
    const tip = tips.join(', ');
    return `<span ${tip ? `title="${esc(tip)}"` : ''} style="cursor:default">${label}: ${names.join(', ')}</span>`;
  };
  const comps = [
    _compSpans('LLM', 'llm', 'llm'),
    _compSpans('Image', 'image', 'image'),
    _compSpans('Video', 'video', 'video'),
  ].join('&nbsp;&nbsp;|&nbsp;&nbsp;');

  const completed = subtasks.filter(s => s.state === 'success' || s.state === 'partial_success').length;
  const failed = subtasks.filter(s => s.state === 'error').length;
  const running = subtasks.filter(s => s.state === 'running').length;
  const sharedSubs = subtasks.filter(s => s.is_shared);
  const taskSubs = subtasks.filter(s => !s.is_shared);

    const pipeTypeLabels = { shared: '共享阶段批量', regular: '常规笛卡尔积', custom: '自定义子任务' };
    const pipeType = pipeTypeLabels[task.pipeline_type || cfg.pipeline_type] || '常规';
    const isCustom = (task.pipeline_type || cfg.pipeline_type) === 'custom';
    const isShared = (task.pipeline_type || cfg.pipeline_type) === 'shared';

  const pct = subtasks.length > 0 ? Math.round(completed / subtasks.length * 100) : 0;
  const batchProgressHtml = subtasks.length > 1 ? `<div class="batch-progress">
    <div class="batch-progress-text">
      <span>整体进度: ${completed}/${subtasks.length} 子任务完成${failed ? ` · ${failed} 失败` : ''}${running ? ` · ${running} 运行中` : ''}</span>
      <span>${pct}%</span>
    </div>
    <div class="batch-progress-bar">
      <div class="batch-progress-fill" style="width:${pct}%"></div>
    </div>
  </div>` : '';

  el.innerHTML = `
    <div class="detail-header">
      <div>
        <div class="detail-title" id="detail-title">${esc(task.task_name)} ${!state.viewOnly ? `<button class="btn-icon-inline" onclick="event.stopPropagation();renameTask('${task.task_id}')" title="重命名">✎</button>` : ''} ${badge(task.status, task.run_mode)}</div>
        <div class="detail-info" id="detail-info">
          ${esc(pipeType)}
          &nbsp;|&nbsp; 提交: ${esc(task.submitted_at || '')}
          ${task.finished_at ? '&nbsp;|&nbsp; 完成: ' + esc(task.finished_at) : ''}
          &nbsp;|&nbsp; 子任务: ${completed}/${subtasks.length}
        </div>
        ${task.batch_dir ? `<div class="detail-info" style="font-family:monospace;font-size:12px;color:var(--text-2)" title="${esc(task.batch_dir)}">📂 ${esc(task.batch_dir.replace(/^.*?(\.working_dir\/)/, '.working_dir/'))}</div>` : ''}
        ${!isCustom ? `<div class="detail-info">${comps}${_refModeBadgeHtml(cfg, isCustom)}${_benchmarkStageBadgeHtml(cfg, isCustom)}</div>` : '<div class="detail-info" style="color:var(--text-2)">自定义模式：各子任务独立配置模型组合</div>'}
      </div>
      <div id="detail-btns" style="display:flex;gap:8px">
        ${!state.viewOnly ? `<button class="btn" style="${task.favorited ? 'color:#f5a623;border-color:#f5a623' : ''}" data-tip="${task.favorited ? '取消收藏' : '收藏此任务'}" onclick="toggleFavorite('${task.task_id}')">${task.favorited ? '\u2605' : '\u2606'}</button>` : ''}
        ${taskActionButtons(task.task_id, task.status, { sm: false, noFavorite: true, cloneLabel: '复制配置', cancelLabel: '取消任务', isCustom, showDelete: true, isShared, subtaskCount: subtasks.length, seriesId: task.series_id, seriesCombo: task.series_combo, fullProbeId: task.full_probe_id, isSharedKeep: (task.pipeline_type || cfg.pipeline_type) === 'shared' && (cfg.keep_shared || task.keep_shared_effective) })}
      </div>
    </div>

    ${task.status === 'waiting_human' ? (() => {
      if (isCustom) {
        return `<div style="margin:12px 0;padding:14px;border-radius:var(--radius);background:rgba(210,153,34,.08);border:1px solid rgba(210,153,34,.25)">
          <div style="font-size:14px;font-weight:600;color:var(--yellow);margin-bottom:6px">Human-in-the-Loop: 等待人工操作</div>
          <div style="font-size:13px;color:var(--text-1);line-height:1.6">
            有子任务已完成当前阶段并等待人工确认，请展开对应子任务查看结果，然后点击子任务上的「▶ 继续下一阶段」推进。
          </div>
        </div>`;
      }
      const stageLabels = { characters: '角色生成', frames: '首尾帧生成', videos: '分镜视频生成' };
      const completedLabel = stageLabels[task.hitl_completed_stage] || task.hitl_completed_stage || '?';
      const nextLabel = task.hitl_next_stage_label || '下一阶段';
      const stages = ['角色生成', '首尾帧生成', '分镜视频生成', '最终拼接'];
      const stageFlow = stages.map(s => s === completedLabel ? `<strong style="color:var(--green)">✓ ${s}</strong>` : s === nextLabel ? `<strong style="color:var(--yellow)">▶ ${s}</strong>` : s).join(' → ');
      return `<div style="margin:12px 0;padding:14px;border-radius:var(--radius);background:rgba(210,153,34,.08);border:1px solid rgba(210,153,34,.25)">
      <div style="font-size:14px;font-weight:600;color:var(--yellow);margin-bottom:6px">Human-in-the-Loop: 等待人工操作</div>
      <div style="font-size:13px;color:var(--text-1);line-height:1.6">
        <strong>「${esc(completedLabel)}」</strong>已完成，请展开子任务查看生成结果、选择候选，然后点击上方「▶ 继续下一阶段」推进到<strong>「${esc(nextLabel)}」</strong>。
        <br>阶段流程：${stageFlow}
      </div>
    </div>`;
    })() : ''}
    <div id="detail-progress">${batchProgressHtml}</div>

    <div class="tabs">
      <button class="tab ${state.activeDetailTab === 'tab-subtasks' ? 'active' : ''}" onclick="switchTab(this,'tab-subtasks')">子任务 (<span id="detail-sub-count">${subtasks.length}</span>)</button>
      <button class="tab ${state.activeDetailTab === 'tab-config' ? 'active' : ''}" onclick="switchTab(this,'tab-config')">配置信息</button>
      <button class="tab ${state.activeDetailTab === 'tab-metrics' ? 'active' : ''}" onclick="switchTab(this,'tab-metrics');loadAllSubtaskMetrics('${task.task_id}')">📊 时耗/Token分析</button>
      <button class="tab ${state.activeDetailTab === 'tab-recap' ? 'active' : ''}" id="tab-btn-recap" style="display:none" onclick="switchTab(this,'tab-recap');loadRecapTab('${task.task_id}')">📺 前情提要</button>
      <button class="tab ${state.activeDetailTab === 'tab-inherit' ? 'active' : ''}" id="tab-btn-inherit" style="display:none" onclick="switchTab(this,'tab-inherit');loadInheritTab('${task.task_id}')">🔗 继承资产</button>
    </div>

    <div id="tab-subtasks" class="tab-panel ${state.activeDetailTab === 'tab-subtasks' ? 'active' : ''}">
      ${isCustom ? (() => {
        if (subtasks.length === 0) return '<div class="empty" style="padding:30px">尚未添加子任务，点击右上角「+ 添加子任务」开始配置</div>';
        return subtasks.map(s => renderCustomSubtaskItem(task.task_id, s)).join('');
      })() : (() => {
        let html = '';
        if (sharedSubs.length) html += '<div style="margin-bottom:10px;font-size:13px;color:var(--text-2);font-weight:500">共享阶段</div>' + sharedSubs.map(s => renderSubtaskItem(task.task_id, s)).join('');
        if (taskSubs.length) html += (sharedSubs.length ? '<div style="margin:16px 0 10px;font-size:13px;color:var(--text-2);font-weight:500">独立任务</div>' : '') + taskSubs.map(s => renderSubtaskItem(task.task_id, s)).join('');
        if (subtasks.length === 0) html += '<div class="empty" style="padding:30px">任务初始化中，请稍候...</div>';
        return html;
      })()}
    </div>

    <div id="tab-config" class="tab-panel ${state.activeDetailTab === 'tab-config' ? 'active' : ''}">
      ${renderConfigPanel(cfg, task)}
    </div>

    <div id="tab-metrics" class="tab-panel ${state.activeDetailTab === 'tab-metrics' ? 'active' : ''}">
      <div id="metrics-dashboard-container" style="padding:10px">
        <div style="text-align:center;color:var(--text-2);padding:30px">点击上方「📊 时耗/Token分析」标签加载数据</div>
      </div>
    </div>

    <div id="tab-recap" class="tab-panel ${state.activeDetailTab === 'tab-recap' ? 'active' : ''}">
      <div style="text-align:center;color:var(--text-2);padding:30px">加载中...</div>
    </div>

    <div id="tab-inherit" class="tab-panel ${state.activeDetailTab === 'tab-inherit' ? 'active' : ''}">
      <div style="text-align:center;color:var(--text-2);padding:30px">加载中...</div>
    </div>

  `;

  startElapsedTimers();

  // ── Multi-episode：probe and conditionally show the recap + inherit Tabs ──
  _probeMultiEpisodeTabs(task.task_id);

  for (const subName of state.expandedSubs) {
    const headers = document.querySelectorAll('.subtask-header');
    for (const h of headers) {
      if (h.getAttribute('onclick')?.includes(subName)) {
        const body = h.nextElementSibling;
        const arrow = h.querySelector('.arrow');
        if (body && arrow) {
          body.classList.add('open');
          arrow.classList.add('open');
          arrow.innerHTML = '▼ 收起';
          if (state.subArtifactCache[subName]) {
            body.innerHTML = renderArtifacts(state.subArtifactCache[subName], task.task_id, subName);
            body.dataset.loaded = 'true';
            _resumeEditPolls(state.subArtifactCache[subName], task.task_id, subName);
          }
        }
        break;
      }
    }
  }
}

function refreshDetailPartial(task, subtasks) {
  state.elapsedTimers.forEach(t => clearInterval(t));
  state.elapsedTimers = [];
  state.currentSubtasks = subtasks;

  const cfg = task.config || {};
  const completed = subtasks.filter(s => s.state === 'success' || s.state === 'partial_success').length;
  const failed = subtasks.filter(s => s.state === 'error').length;
  const running = subtasks.filter(s => s.state === 'running').length;

  const titleEl = document.getElementById('detail-title');
  if (titleEl) titleEl.innerHTML = `${esc(task.task_name)} ${badge(task.status, task.run_mode)}`;

  const infoEl = document.getElementById('detail-info');
  if (infoEl) {
    const _ptLabels = { shared: '共享阶段批量', regular: '常规笛卡尔积', custom: '自定义子任务' };
    const pipeType = _ptLabels[task.pipeline_type || cfg.pipeline_type] || '常规';
    infoEl.innerHTML = `${esc(pipeType)}
      &nbsp;|&nbsp; 提交: ${esc(task.submitted_at || '')}
      ${task.finished_at ? '&nbsp;|&nbsp; 完成: ' + esc(task.finished_at) : ''}
      &nbsp;|&nbsp; 子任务: ${completed}/${subtasks.length}`;
  }

  const btnsEl = document.getElementById('detail-btns');
  if (btnsEl) {
    const _isSharedRefresh = (task.pipeline_type || cfg.pipeline_type) === 'shared';
    const _isCustomRefresh = (task.pipeline_type || cfg.pipeline_type) === 'custom';
    const _favBtn = !state.viewOnly
      ? `<button class="btn" style="${task.favorited ? 'color:#f5a623;border-color:#f5a623' : ''}" data-tip="${task.favorited ? '取消收藏' : '收藏此任务'}" onclick="toggleFavorite('${task.task_id}')">${task.favorited ? '\u2605' : '\u2606'}</button>` : '';
    btnsEl.innerHTML = _favBtn + taskActionButtons(task.task_id, task.status, { sm: false, noFavorite: true, cloneLabel: '复制配置', cancelLabel: '取消任务', isCustom: _isCustomRefresh, showDelete: true, isShared: _isSharedRefresh, subtaskCount: subtasks.length, seriesId: task.series_id, seriesCombo: task.series_combo, fullProbeId: task.full_probe_id, isSharedKeep: _isSharedRefresh && (cfg.keep_shared || task.keep_shared_effective) });
  }

  const pct = subtasks.length > 0 ? Math.round(completed / subtasks.length * 100) : 0;
  const progressEl = document.getElementById('detail-progress');
  if (progressEl && subtasks.length > 1) {
    progressEl.innerHTML = `<div class="batch-progress">
      <div class="batch-progress-text">
        <span>整体进度: ${completed}/${subtasks.length} 子任务完成${failed ? ` · ${failed} 失败` : ''}${running ? ` · ${running} 运行中` : ''}</span>
        <span>${pct}%</span>
      </div>
      <div class="batch-progress-bar"><div class="batch-progress-fill" style="width:${pct}%"></div></div>
    </div>`;
  }

  const countEl = document.getElementById('detail-sub-count');
  if (countEl) countEl.textContent = subtasks.length;

  const existingNames = new Set();
  document.querySelectorAll('[data-sub-name]').forEach(el => existingNames.add(el.dataset.subName));

  for (const sub of subtasks) {
    const sid = _subSafeId(sub.name);
    const progress = sub.progress || {};

    if (!existingNames.has(sub.name)) {
      const container = document.getElementById('tab-subtasks');
      if (container) {
        const emptyEl = container.querySelector('.empty');
        if (emptyEl) emptyEl.remove();
        container.insertAdjacentHTML('beforeend', renderSubtaskItem(task.task_id, sub));
      }
      continue;
    }

    const treeEl = document.getElementById(`sub-tree-${sid}`);
    if (treeEl) treeEl.innerHTML = pipelineTree(progress);

    const apiErrEl = document.getElementById(`sub-api-errors-${sid}`);
    if (apiErrEl) apiErrEl.innerHTML = renderApiErrors(progress, task.task_id, sub.name);

    const jpEl = document.getElementById(`sub-judge-${sid}`);
    if (jpEl) {
      const _jpDone = jpEl.querySelector('.jp-done');
      if (!_jpDone) {
        jpEl.innerHTML = progress.judge_progress ? renderJudgeProgress(progress.judge_progress, sid, task.task_id, sub.name) : '';
      }
    }

    const elapsedEl = document.getElementById(`sub-elapsed-${sid}`);
    if (elapsedEl) elapsedEl.innerHTML = elapsedBadge(progress, sub);

    const tokensEl = document.getElementById(`sub-tokens-${sid}`);
    if (tokensEl && typeof tokenTotalsBadge === 'function') tokensEl.innerHTML = tokenTotalsBadge(progress) + (typeof judgerTokensBadge === 'function' ? judgerTokensBadge(progress) : '');

    const badgeEl = document.getElementById(`sub-badge-${sid}`);
    if (badgeEl) badgeEl.innerHTML = badge(sub.state);

    // Update mode-based border class dynamically
    const subtaskEl = document.querySelector(`.subtask[data-sub-name="${CSS.escape(sub.name)}"]`);
    if (subtaskEl) {
      subtaskEl.classList.remove('subtask-mode-auto', 'subtask-mode-hitl', 'subtask-mode-batch');
      if (sub.state === 'running') {
        const _cc = sub.custom_config || {};
        const _sm = _cc.selection_mode || (task.config || {}).selection_mode || '';
        const _isAuto = _sm === 'auto_fixed' || _sm === 'auto_adaptive';
        subtaskEl.classList.add(
          _isAuto ? 'subtask-mode-auto' :
          _sm === 'hitl' ? 'subtask-mode-hitl' :
          'subtask-mode-batch'
        );
      }
    }
  }

  startElapsedTimers();

  // Auto-refresh expanded subtask artifacts every ~8s (every 2nd poll) while task is running
  state._artifactPollCount = (state._artifactPollCount || 0) + 1;
  if (state._artifactPollCount % 2 === 0 && state.expandedSubs.size > 0 && task.status === 'running') {
    const runningSubs = new Set(subtasks.filter(s => s.state === 'running').map(s => s.name));
    for (const subName of state.expandedSubs) {
      if (runningSubs.has(subName)) {
        reloadSubtaskArtifacts(task.task_id, subName).catch(() => {});
      }
    }
  }
}

function startElapsedTimers() {
  document.querySelectorAll('.elapsed-badge[data-running="true"]').forEach(el => {
    let secs = parseFloat(el.dataset.start) || 0;
    const tid = setInterval(() => {
      secs += 1;
      el.textContent = `已运行: ${formatElapsed(secs)}...`;
    }, 1000);
    state.elapsedTimers.push(tid);
  });
}

// ── API 错误实时提示 ──────────────────────────────────────────
function renderApiErrors(progress, taskId, subName) {
  const errs = (progress && progress.recent_errors) || [];
  if (!errs.length) return '';
  const clearBtn = taskId && subName && !state.viewOnly
    ? `<button class="api-error-clear-btn" onclick="event.stopPropagation();event.preventDefault();clearSubtaskErrors('${taskId}','${subName}')" title="清除错误标记">✕ 清除</button>`
    : '';
  const copyBtn = `<button class="api-error-copy-btn" onclick="event.stopPropagation();event.preventDefault();copyApiErrors(this)" title="复制错误信息">📋 复制</button>`;
  return `<div class="api-errors"><div class="api-errors-header">${copyBtn}${clearBtn}</div>${errs.map(e => {
    const prefix = e.shot >= 0 ? `Shot ${e.shot} ` : '';
    return `<div class="api-error-item">${prefix}${esc(e.type)}: ${esc(e.message)}</div>`;
  }).join('')}</div>`;
}

function copyApiErrors(btn) {
  const container = btn.closest('.api-errors');
  if (!container) return;
  const items = container.querySelectorAll('.api-error-item');
  const text = Array.from(items).map(el => el.textContent).join('\n');
  navigator.clipboard.writeText(text).then(() => toast('已复制错误信息', 'success')).catch(() => toast('复制失败', 'error'));
}

function copySubtaskError(btn) {
  const container = btn.closest('.subtask-error');
  if (!container) return;
  const textEl = container.querySelector('.subtask-error-text');
  const text = textEl ? textEl.textContent.replace(/^⚠\s*/, '') : '';
  navigator.clipboard.writeText(text).then(() => toast('已复制错误信息', 'success')).catch(() => toast('复制失败', 'error'));
}

async function clearSubtaskErrorBlock(btn, taskId, subName) {
  const container = btn.closest('.subtask-error');
  if (container) container.style.opacity = '0.4';
  try {
    await api(`/api/tasks/${taskId}/subtasks/${encodeURIComponent(subName)}/clear-errors`, { method: 'POST' });
    toast('错误已清除', 'success');
    if (container) container.remove();
  } catch (e) {
    toast('清除错误失败: ' + e.message, 'error');
    if (container) container.style.opacity = '1';
  }
}

// ── Pipeline 轨迹树 ────────────────────────────────────────────
function pipelineTree(progress) {
  if (!progress || !progress.stages) return '';
  const icons = { done: '✓', running: '⟳', error: '✗', pending: '○' };
  return `<div class="pipeline-tree" style="margin-bottom:20px">
    ${progress.stages.map((s, i) => {
      const connector = i > 0
        ? `<div class="pipeline-connector ${['done','running'].includes(progress.stages[i-1].status) ? 'done' : ''}"></div>` : '';
      return `${connector}<div class="pipeline-node">
        <div class="pipeline-node-dot ${s.status}" title="${s.label}: ${s.status}">
          ${icons[s.status] || '○'}
          <span class="pipeline-node-label">${s.label}</span>
          ${s.sub ? `<span class="pipeline-node-sub">${s.sub}</span>` : ''}
          ${typeof stageMetricsBadge === 'function' ? stageMetricsBadge(s) : ''}
        </div>
      </div>`;
    }).join('')}
  </div>`;
}

function formatElapsed(seconds) {
  if (seconds == null) return '';
  const s = Math.round(seconds);
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  const rs = s % 60;
  if (m < 60) return `${m}m ${rs}s`;
  const h = Math.floor(m / 60);
  return `${h}h ${m % 60}m`;
}

function elapsedBadge(progress, sub) {
  if (!progress) return '';
  const secs = progress.elapsed_seconds;
  if (secs == null) return '';
  const isRunning = sub.state === 'running';
  const timerId = `timer_${sub.name.replace(/[^a-zA-Z0-9]/g, '_')}`;
  const label = isRunning ? '已运行' : '耗时';
  return `<span class="elapsed-badge ${isRunning ? 'running' : ''}" id="${timerId}" data-start="${secs}" data-running="${isRunning}">
    ${label}: ${formatElapsed(secs)}${isRunning ? '...' : ''}
  </span>`;
}

function _subSafeId(name) { return name.replace(/[^a-zA-Z0-9_-]/g, '_'); }

// Track expanded detail IDs to preserve state across poll refreshes
const _jpExpandedDetails = new Set();
// Track user toggle state for AutoJudger panels: panelId → true(open)/false(closed), undefined = default
const _jpPanelUserState = new Map();

function renderJudgeProgress(jp, panelKey, taskId, subName) {
  if (!jp || (!jp.active && jp.status !== 'done')) return '';
  const isDone = jp.status === 'done' || !jp.active;
  const _pk = 'jp-body-' + (panelKey || 'main');
  if (isDone) _jpPanelUserState.delete(_pk);
  const phaseIcons = { portrait: '🎨', frame: '🖼️', pair_check: '🔗', coherence: '🔍', video: '🎬', video_transition: '🔗', report: '📋', done: '✅' };
  const icon = phaseIcons[jp.phase] || '⚙️';

  const statusColors = {
    scoring: 'var(--blue)', retrying: 'var(--yellow)', modifying: 'var(--purple, #a371f7)',
    passed: 'var(--green)', stagnation: 'var(--yellow)', max_iter_reached: 'var(--yellow)', done: 'var(--green)',
    optimizing: 'var(--yellow)', started: 'var(--blue)',
    pair_check: 'var(--blue)', pair_check_scored: 'var(--green)', pair_check_issues: 'var(--yellow)', pair_check_fixing: 'var(--yellow)',
    pair_check_verified: 'var(--green)', pair_check_verify_failed: 'var(--red, #e55)',
    coherence_check: 'var(--blue)', coherence_scored: 'var(--green)', coherence_issues: 'var(--yellow)', coherence_fixing: 'var(--yellow)',
    coherence_verified: 'var(--green)', coherence_verify_failed: 'var(--red, #e55)',
    video_transition_check: 'var(--blue)', video_transition_fixing: 'var(--yellow)',
    report: 'var(--blue)',
  };
  const statusColor = statusColors[jp.status] || 'var(--text-2)';

  const phaseNames = ['Portrait', 'Frame', 'Video', '完成'];
  let phaseBar = '';
  if ((jp.total_phases || 4) > 1) {
    phaseBar = `<div class="jp-phase-bar">${phaseNames.map((name, i) => {
      const idx = i + 1;
      const cls = idx < jp.phase_idx ? 'jp-phase-done' : idx === jp.phase_idx ? 'jp-phase-active' : 'jp-phase-pending';
      return `<span class="${cls}">${name}</span>`;
    }).join('<span class="jp-phase-sep">→</span>')}</div>`;
  }

  const judgingKeys = jp.judging_keys || [];
  const isScoring = jp.status === 'scoring' && judgingKeys.length > 0;
  const detailScores = jp.detail_scores || {};

  let preScoreHtml = '';
  const preAct = jp.pre_action_scores;
  if (preAct && typeof preAct === 'object' && Object.keys(preAct).length) {
    const preEntries = Object.entries(preAct).sort((a, b) => a[0].localeCompare(b[0]));
    preScoreHtml = `<div class="jp-pre-scores" style="margin-bottom:6px;padding:6px 10px;border-radius:6px;background:rgba(88,166,255,.06);border:1px solid rgba(88,166,255,.15)">
      <div style="font-size:11px;color:var(--blue);margin-bottom:4px">📋 初始评分（动作前）</div>
      <div style="display:flex;flex-wrap:wrap;gap:6px">${preEntries.map(([k, v]) => {
        const c = v >= jp.threshold ? 'var(--green)' : v >= 5 ? 'var(--yellow)' : 'var(--red,#e55)';
        return `<span style="font-size:11px;padding:2px 8px;border-radius:4px;background:var(--bg-2)">${_jpKeyLabel(k, detailScores[k])}: <b style="color:${c}">${v}</b></span>`;
      }).join('')}</div>
    </div>`;
  }

  let scoreHtml = '';
  if (jp.scores && Object.keys(jp.scores).length > 0) {
    const entries = Object.entries(jp.scores).sort((a, b) => a[0].localeCompare(b[0]));
    scoreHtml = `${preScoreHtml}<div class="jp-scores">
      <div class="jp-scores-header">
        <span>评分详情 (${jp.passed_count || 0}/${jp.total_count || entries.length} 达标, 阈值≥${jp.threshold})</span>
        ${jp.strategy_used ? `<span class="jp-strategy-tag">${esc(jp.strategy_used)}</span>` : ''}
      </div>
      <div class="jp-scores-grid jp-scores-scrollable">${entries.map(([k, score]) => {
        const passed = score >= jp.threshold;
        const pct = Math.min(100, score / 10 * 100);
        const color = passed ? 'var(--green)' : score >= 5 ? 'var(--yellow)' : 'var(--red, #e55)';
        const isJudging = judgingKeys.includes(k);
        const ds = detailScores[k];
        const keyLabel = _jpKeyLabel(k, ds);
        const detailId = 'jpd-' + _subSafeId(k);
        const isExpanded = _jpExpandedDetails.has(detailId);
        let detailBlock = '';
        if (ds && (ds.reasoning || (ds.strengths && ds.strengths.length) || (ds.weaknesses && ds.weaknesses.length))) {
          let dimHtml = '';
          if (ds.dimensions) {
            const dimLabels = {
              character_consistency: '角色一致性',
              first_frame_match: '首帧匹配',
              background_stability: '背景稳定性',
              motion_accuracy: '运动准确性',
              dialogue_sync: '台词一致性',
              visual_smoothness: '画面流畅度',
            };
            const dimEntries = Object.entries(ds.dimensions).filter(([, v]) => v != null);
            if (dimEntries.length) {
              dimHtml = `<div class="jp-dim-grid">${dimEntries.map(([dk, dv]) => {
                const dpct = Math.min(100, dv / 10 * 100);
                const dcolor = dv >= 7 ? 'var(--green)' : dv >= 5 ? 'var(--yellow)' : 'var(--red,#e55)';
                return `<div class="jp-dim-item"><span class="jp-dim-label">${dimLabels[dk] || dk}</span><div class="jp-dim-bar-bg"><div class="jp-dim-bar-fill" style="width:${dpct}%;background:${dcolor}"></div></div><span class="jp-dim-val" style="color:${dcolor}">${dv}</span></div>`;
              }).join('')}</div>`;
            }
          }
          let allCandsHtml = '';
          if (ds.all_candidates && ds.all_candidates.length > 1) {
            const candsId = detailId + '-cands';
            const candsExpanded = _jpExpandedDetails.has(candsId);
            const _actualBestIdx = ds.all_candidates.reduce((best, c) => c.score > best.score ? c : best, ds.all_candidates[0]).candidate_index;
            const _candUnit = ds.frame_type === 'frame_pair' ? '候选对' : '候选';
            allCandsHtml = `<div class="jp-cands-section">
              <div class="jp-cands-toggle" onclick="event.stopPropagation();toggleJpDetail('${candsId}')">
                <span class="jp-cands-toggle-icon">${candsExpanded ? '▾' : '▸'}</span>
                全部${_candUnit}评分 (${ds.all_candidates.length} 个${_candUnit}，最优=#${_actualBestIdx})
              </div>
              <div class="jp-cands-list" id="${candsId}" style="display:${candsExpanded ? '' : 'none'}">
                ${ds.all_candidates.map(c => {
                  const cScore = c.score;
                  const cPct = Math.min(100, cScore / 10 * 100);
                  const cColor = cScore >= jp.threshold ? 'var(--green)' : cScore >= 5 ? 'var(--yellow)' : 'var(--red,#e55)';
                  const isBest = c.candidate_index === _actualBestIdx;
                  let cDimHtml = '';
                  if (c.dimensions) {
                    const cDimLabels = { character_consistency:'角色一致性', first_frame_match:'首帧匹配', background_stability:'背景稳定性', motion_accuracy:'运动准确性', dialogue_sync:'台词一致性', visual_smoothness:'画面流畅度' };
                    const cDimEntries = Object.entries(c.dimensions).filter(([,v]) => v != null);
                    if (cDimEntries.length) {
                      cDimHtml = `<div class="jp-dim-grid jp-dim-grid-compact">${cDimEntries.map(([dk, dv]) => {
                        const dp = Math.min(100, dv / 10 * 100);
                        const dc = dv >= 7 ? 'var(--green)' : dv >= 5 ? 'var(--yellow)' : 'var(--red,#e55)';
                        return `<div class="jp-dim-item"><span class="jp-dim-label">${cDimLabels[dk]||dk}</span><div class="jp-dim-bar-bg"><div class="jp-dim-bar-fill" style="width:${dp}%;background:${dc}"></div></div><span class="jp-dim-val" style="color:${dc}">${dv}</span></div>`;
                      }).join('')}</div>`;
                    }
                  }
                  return `<div class="jp-cand-card${isBest ? ' jp-cand-best' : ''}">
                    <div class="jp-cand-header">
                      <span class="jp-cand-idx">${_candUnit} #${c.candidate_index}</span>
                      ${isBest ? '<span class="jp-cand-best-badge">★ 最优</span>' : ''}
                      <div class="jp-score-bar-bg" style="flex:1;max-width:120px"><div class="jp-score-bar-fill" style="width:${cPct}%;background:${cColor}"></div></div>
                      <span class="jp-score-val" style="color:${cColor};min-width:36px">${cScore}/10</span>
                    </div>
                    ${cDimHtml}
                    ${c.reasoning ? `<div class="jp-detail-row jp-cand-reasoning"><span class="jp-detail-icon">📝</span> ${esc(c.reasoning)}</div>` : ''}
                    ${c.strengths && c.strengths.length ? `<div class="jp-detail-row jp-detail-good"><span class="jp-detail-icon">✓</span> ${c.strengths.map(s => esc(s)).join(' · ')}</div>` : ''}
                    ${c.weaknesses && c.weaknesses.length ? `<div class="jp-detail-row jp-detail-bad"><span class="jp-detail-icon">✗</span> ${c.weaknesses.map(s => esc(s)).join(' · ')}</div>` : ''}
                  </div>`;
                }).join('')}
              </div>
            </div>`;
          }
          detailBlock = `<div class="jp-score-detail" id="${detailId}" style="display:${isExpanded ? '' : 'none'}">
            ${dimHtml}
            ${ds.reasoning ? `<div class="jp-detail-row"><span class="jp-detail-icon">📝</span> ${esc(ds.reasoning)}</div>` : ''}
            ${ds.strengths && ds.strengths.length ? `<div class="jp-detail-row jp-detail-good"><span class="jp-detail-icon">✓</span> ${ds.strengths.map(s => esc(s)).join(' · ')}</div>` : ''}
            ${ds.weaknesses && ds.weaknesses.length ? `<div class="jp-detail-row jp-detail-bad"><span class="jp-detail-icon">✗</span> ${ds.weaknesses.map(s => esc(s)).join(' · ')}</div>` : ''}
            ${ds.overall_analysis ? `<div class="jp-detail-row" style="color:var(--text-2)"><span class="jp-detail-icon">💡</span> ${esc(ds.overall_analysis)}</div>` : ''}
            ${allCandsHtml}
          </div>`;
        }
        return `<div class="jp-score-row${isJudging ? ' jp-judging' : ''}${ds ? ' jp-has-detail' : ''}" ${ds ? `onclick="toggleJpDetail('${detailId}')"` : ''}>
          <span class="jp-score-key" title="${esc(k)}">${keyLabel}</span>
          <div class="jp-score-bar-bg"><div class="jp-score-bar-fill" style="width:${pct}%;background:${color}"></div></div>
          <span class="jp-score-val" style="color:${color}">${score}/10</span>
          <span class="jp-score-icon">${passed ? '✓' : '✗'}</span>
          ${ds ? `<span class="jp-detail-toggle">${isExpanded ? '▾' : '⋯'}</span>` : ''}
        </div>${detailBlock}`;
      }).join('')}</div>
    </div>`;
  } else if (isScoring) {
    scoreHtml = `<div class="jp-scores">
      <div class="jp-scores-header"><span>正在评分 (${judgingKeys.length} 项)</span></div>
      <div class="jp-scores-grid jp-scores-scrollable">${judgingKeys.map(k => {
        return `<div class="jp-score-row jp-judging">
          <span class="jp-score-key" title="${esc(k)}">${_jpKeyLabel(k, detailScores[k])}</span>
          <div class="jp-score-bar-bg"><div class="jp-score-bar-fill jp-judging-bar"></div></div>
          <span class="jp-score-val" style="color:var(--blue)">评分中</span>
          <span class="jp-score-icon jp-judging-icon">⟳</span>
        </div>`;
      }).join('')}</div>
    </div>`;
  } else if (['pair_check', 'pair_check_scored', 'pair_check_issues', 'pair_check_fixing', 'pair_check_verified', 'pair_check_verify_failed'].includes(jp.status)) {
    scoreHtml = `<div class="jp-scores"><div class="jp-scores-header" style="color:var(--text-2)">🔗 当前阶段为首尾帧配对检查，详见下方配对检查结果</div></div>`;
  } else if (['coherence_check', 'coherence_scored', 'coherence_issues', 'coherence_fixing', 'coherence_verified', 'coherence_verify_failed'].includes(jp.status)) {
    scoreHtml = `<div class="jp-scores"><div class="jp-scores-header" style="color:var(--text-2)">🔍 当前阶段为跨Shot连贯性检查，详见下方连贯性结果</div></div>`;
  }

  // Pair check results
  let pairCheckHtml = '';
  if (jp.pair_check_results) {
    const pc = jp.pair_check_results;
    const items = pc.items || [];
    if (items.length) {
      pairCheckHtml = `<div class="jp-section">
        <div class="jp-section-title">🔗 首尾帧配对检查 <span class="jp-section-badge ${pc.all_consistent ? 'jp-badge-ok' : 'jp-badge-warn'}">${pc.all_consistent ? '✓ 全部一致' : `⚠ ${items.filter(i => !i.is_consistent).length} 项不一致`}</span></div>
        <div class="jp-pair-grid">${items.map(item => {
          const ok = item.is_consistent;
          const scoreColor = ok ? 'var(--green)' : item.consistency_score >= 5 ? 'var(--yellow)' : 'var(--red,#e55)';
          return `<div class="jp-pair-item ${ok ? '' : 'jp-pair-issue'}">
            <div class="jp-pair-header">
              <span>Shot ${item.shot_idx}</span>
              <span style="color:${scoreColor};font-weight:600">${item.consistency_score}/10</span>
            </div>
            ${!ok ? `<div class="jp-pair-detail">
              <div class="jp-pair-cause"><span class="jp-pair-cause-label">${esc(_pairRootCauseLabel(item.root_cause))}</span></div>
              <div class="jp-pair-desc">${esc(item.issue_description || '')}</div>
              ${item.suggested_fix ? `<div class="jp-pair-fix">建议: ${esc(item.suggested_fix)}</div>` : ''}
            </div>` : ''}
          </div>`;
        }).join('')}</div>
      </div>`;
    }
  }

  // Coherence results
  let coherenceHtml = '';
  if (jp.coherence_results) {
    const cr = jp.coherence_results;
    const windows = cr.windows || [];
    coherenceHtml = `<div class="jp-section">
      <div class="jp-section-title">🔍 跨Shot连贯性 <span class="jp-section-badge ${cr.all_coherent ? 'jp-badge-ok' : 'jp-badge-warn'}">${cr.all_coherent ? '✓ 连贯' : `⚠ ${(cr.problematic_shots || []).length} 个问题shot`}</span></div>
      <div class="jp-coherence-grid">${windows.map(w => {
        const hasIssues = w.issues && w.issues.length > 0;
        const scoreColor = w.coherence_score >= 7 ? 'var(--green)' : w.coherence_score >= 5 ? 'var(--yellow)' : 'var(--red,#e55)';
        return `<div class="jp-coherence-window ${hasIssues ? 'jp-coherence-issue' : ''}">
          <div class="jp-coherence-header">
            <span>窗口 [${(Array.isArray(w.window_shots) ? w.window_shots : []).join(', ')}]</span>
            <span style="color:${scoreColor};font-weight:600">${w.coherence_score}/10</span>
          </div>
          ${hasIssues ? w.issues.map(iss => `<div class="jp-coherence-iss">
            <div class="jp-coherence-iss-header">
              <span class="jp-dim-tag jp-dim-${iss.dimension}">${esc(_coherenceDimLabel(iss.dimension))}</span>
              <span>Shot ${iss.shot_idx}</span>
              <span class="jp-severity-tag jp-severity-${iss.severity >= 7 ? 'high' : iss.severity >= 5 ? 'med' : 'low'}">严重度 ${iss.severity}</span>
            </div>
            <div class="jp-coherence-desc">${esc(iss.description)}</div>
            ${iss.suggested_fix ? `<div class="jp-coherence-fix">建议: ${esc(iss.suggested_fix)}</div>` : ''}
          </div>`).join('') : `<div class="jp-coherence-ok">✓ 窗口连贯性良好</div>`}
          ${w.analysis ? `<div class="jp-coherence-analysis">${esc(w.analysis)}</div>` : ''}
        </div>`;
      }).join('')}</div>
    </div>`;
  }

  // Repair actions
  let repairHtml = '';
  const repairActions = jp.repair_actions || [];
  if (repairActions.length > 0) {
    repairHtml = `<div class="jp-section">
      <div class="jp-section-title">🔧 修复动作 (${repairActions.length})</div>
      <div class="jp-repair-list">${repairActions.map(a => {
        return `<div class="jp-repair-item">
          <div class="jp-repair-header">
            <span class="jp-repair-shot">Shot ${a.shot_idx}</span>
            ${a.root_cause ? `<span class="jp-repair-cause">${esc(_pairRootCauseLabel(a.root_cause))}</span>` : ''}
            ${a.dimension ? `<span class="jp-dim-tag jp-dim-${a.dimension}">${esc(_coherenceDimLabel(a.dimension))}</span>` : ''}
            ${a.severity ? `<span class="jp-severity-tag jp-severity-${a.severity >= 7 ? 'high' : a.severity >= 5 ? 'med' : 'low'}">严重度 ${a.severity}</span>` : ''}
            ${a.score !== undefined ? `<span style="color:var(--text-2);font-size:10px">${a.score}/10</span>` : ''}
          </div>
          <div class="jp-repair-action">${esc(a.action || '')}</div>
          ${a.issue ? `<div class="jp-repair-issue">${esc(a.issue)}</div>` : ''}
        </div>`;
      }).join('')}</div>
    </div>`;
  }

  // Events log with error count indicator
  let eventsHtml = '';
  if (jp.events && jp.events.length > 0) {
    const defaultShow = isDone ? 8 : jp.events.length;
    const displayEvents = jp.events.slice(-defaultShow);
    const omitted = jp.events.length - defaultShow;
    const errBadge = jp.error_count ? ` · <span style="color:var(--red,#e55)">⚠ ${jp.error_count} 错误</span>` : '';
    eventsHtml = `<details class="jp-events"${isDone ? '' : ' open'}>
      <summary>事件日志 (最近 ${displayEvents.length} 条 / 共 ${jp.events.length} 条${errBadge})</summary>
      <div class="jp-events-list">${omitted > 0 ? `<div class="jp-event" style="color:var(--text-2);text-align:center;cursor:pointer" onclick="this.parentElement.dataset.showAll='1';this.closest('.jp-events').querySelector('summary').click();this.closest('.jp-events').querySelector('summary').click()">... 更早的 ${omitted} 条已省略，点击无效请查看历史日志</div>` : ''}${displayEvents.map(e =>
        `<div class="jp-event"><span class="jp-event-ts">${esc(e.ts)}</span> ${esc(e.msg)}</div>`
      ).join('')}</div>
    </details>`;
  }

  // Stage summaries (per-stage results shown as each stage completes)
  // Also used for final_summary when done.
  const _summaryData = isDone ? jp.final_summary : jp.stage_summaries;
  let finalSummaryHtml = '';
  if (_summaryData && typeof _summaryData === 'object') {
    const stageIcons = { portrait: '🎨', frame: '🖼️', video: '🎬' };
    const strategyLabels = {
      all_passed: '全部达标', stagnation_exit: '停滞终止',
      max_iter_reached: '迭代次数用尽',
      mixed: '混合策略', fatal_scoring_failed: '评分失败',
      fatal_missing_files: '产物缺失', fatal_too_many_errors: '错误过多',
      fatal_regen_failed: '重生成失败',
    };
    const stageEntries = Object.entries(_summaryData);
    const summaryTitle = isDone ? '📊 各阶段最终评分结果' : '📊 已完成阶段评分结果';
    if (stageEntries.length) {
      finalSummaryHtml = `<div class="jp-final-summary${isDone ? '' : ' jp-stage-partial'}">
        <div class="jp-final-summary-title">${summaryTitle}</div>
        ${stageEntries.map(([stage, info]) => {
          const sIcon = stageIcons[stage] || '📋';
          const allPassed = info.passed_count === info.total_count;
          const stratLabel = strategyLabels[info.strategy] || info.strategy || '';
          const stratCls = info.strategy === 'all_passed' ? 'jp-strat-passed' : 'jp-strat-other';
          return `<div class="jp-final-stage">
            <div class="jp-final-stage-header">
              <span>${sIcon} ${esc(info.label)}</span>
              <span class="jp-final-stage-stat${allPassed ? ' all-passed' : ''}">
                ${info.passed_count}/${info.total_count} 达标
                · 均分 ${info.avg_score}
              </span>
              ${stratLabel ? `<span class="jp-final-strat ${stratCls}">${esc(stratLabel)}</span>` : ''}
            </div>
            <div class="jp-final-items">${info.items.map(item => {
              const pct = Math.min(100, item.score / 10 * 100);
              const color = item.passed ? 'var(--green)' : item.score >= 5 ? 'var(--yellow)' : 'var(--red,#e55)';
              const shortKey = _jpFinalItemLabel(stage, item);
              return `<div class="jp-final-item">
                <span class="jp-final-item-key" title="${esc(item.key)}">${shortKey}</span>
                <div class="jp-score-bar-bg"><div class="jp-score-bar-fill" style="width:${pct}%;background:${color}"></div></div>
                <span class="jp-score-val" style="color:${color}">${item.score}/10</span>
                <span class="jp-score-icon">${item.passed ? '✓' : '✗'}</span>
              </div>`;
            }).join('')}</div>
          </div>`;
        }).join('')}
      </div>`;
    }
  }

  const iterLabel = jp.iteration > 0 ? ` · 迭代 ${jp.iteration}/${jp.max_iterations}` : '';
  const actionLabel = jp.current_action ? ` · ${esc(jp.current_action)}` : '';

  const panelId = 'jp-body-' + (panelKey || 'main');
  const userState = _jpPanelUserState.get(panelId);
  const isOpen = userState !== undefined ? userState : !isDone;

  return `<div class="jp-panel${isDone ? ' jp-done' : ''}" onclick="event.stopPropagation()">
    <div class="jp-header jp-header-toggle" onclick="toggleJpPanel(this)" title="点击收起/展开">
      <div class="jp-title">${icon} AutoJudger${isDone ? ' 已完成' : ''}</div>
      <div class="jp-status" style="color:${statusColor}">${esc(jp.status_label || jp.status)}${iterLabel}${actionLabel}</div>
      ${jp.updated_at ? `<span class="jp-time">${esc(jp.updated_at)}</span>` : ''}
      <span class="jp-collapse-btn">${isOpen ? '▼' : '▶'}</span>
    </div>
    <div class="jp-body" id="${panelId}" style="${isOpen ? '' : 'display:none'}">
      ${phaseBar}
      ${finalSummaryHtml}
      ${scoreHtml}
      ${pairCheckHtml}
      ${coherenceHtml}
      ${repairHtml}
      ${eventsHtml}
    </div>
  </div>`;
}

function _jpFinalItemLabel(stage, item) {
  const id = item.key.replace(/^(portrait|frame|video)_/, '');
  if (stage === 'portrait') return esc(id);
  if (stage === 'frame') {
    const ft = item.frame_type;
    const tag = ft === 'frame_pair' ? ' 首尾帧' : ' 首帧';
    return `Shot ${esc(id)}${tag}`;
  }
  if (stage === 'video') return `Shot ${esc(id)}`;
  return esc(id);
}

/* _jpRenderIterLog / _jpLoadIterLog removed — timelines are now
   rendered directly in the "AutoJudger 迭代" artifacts tab
   via _buildAdaptiveTimelines() in artifacts.js. */

function _jpStripMediaPrefix(path, prefix) {
  if (!path || typeof path !== 'string' || !prefix) return path;
  const pfx = prefix.endsWith('/') ? prefix : prefix + '/';
  if (path.startsWith(pfx)) return path.slice(pfx.length);
  return path;
}

function _jpStripJudgeSuffix(jr) {
  if (!jr || typeof jr !== 'object') return jr;
  const out = {};
  for (const [k, v] of Object.entries(jr)) {
    out[k.replace(/_judge$/, '')] = v;
  }
  return out;
}

function _jpConvertSnapshots(snapsDict, mediaPrefix) {
  if (!snapsDict || typeof snapsDict !== 'object') return [];
  const sp = (p) => _jpStripMediaPrefix(p, mediaPrefix);
  return Object.entries(snapsDict)
    .sort(([a], [b]) => Number(a) - Number(b))
    .map(([, snap]) => {
      const portraits = {};
      for (const [cn, pd] of Object.entries(snap.portraits || {})) {
        portraits[cn] = {
          views: { front: sp(pd.front), side: sp(pd.side), back: sp(pd.back) },
          judge_results: pd.judge_results,
        };
      }
      const shots = {};
      for (const [sn, sd] of Object.entries(snap.shots || {})) {
        const jr = _jpStripJudgeSuffix(sd.judge_results);
        shots[sn] = {
          frames: { first_frame: sp(sd.first_frame), last_frame: sp(sd.last_frame) },
          video: sp(sd.video),
          judge_results: jr,
          // ── 多宫格合成图字段传递 ──
          composite_grid: sp(sd.composite_grid),
          composite_grid_mode: !!sd.composite_grid_mode,
          grid_panels: Array.isArray(sd.grid_panels) ? sd.grid_panels.map(sp) : [],
          internal_cuts: sd.internal_cuts,
          composite_grid_meta: sd.composite_grid_meta,
          // ── grid2v 字段传递 ──
          grid_config_mode: !!sd.grid_config_mode,
          grid2v_strategy: sd.grid2v_strategy,
          grid2v_meta: sd.grid2v_meta,
          grid2v_panels: Array.isArray(sd.grid2v_panels)
            ? sd.grid2v_panels.map(p => ({
                ...p,
                frame_path: p && p.frame_path ? sp(p.frame_path) : null,
              }))
            : [],
        };
      }
      return { manifest: snap.manifest || {}, portraits, shots };
    });
}

function _jpConvertCurrentShots(data) {
  if (!data.shots) return [];
  const mp = data._media_prefix || '';
  const sp = (p) => _jpStripMediaPrefix(p, mp);
  return Object.entries(data.shots)
    .sort(([a], [b]) => a.localeCompare(b, undefined, { numeric: true }))
    .map(([key, sd]) => ({
      idx: key,
      first_frame: sp(sd.first_frame),
      last_frame: sp(sd.last_frame),
      video: sp(sd.video),
      judge_results: _jpStripJudgeSuffix(sd.judge_results),
      shot_description: sd.description,
      // ── 多宫格合成图字段传递 ──
      composite_grid: sp(sd.composite_grid),
      composite_grid_mode: !!sd.composite_grid_mode,
      grid_panels: Array.isArray(sd.grid_panels) ? sd.grid_panels.map(sp) : [],
      internal_cuts: sd.internal_cuts,
      composite_grid_meta: sd.composite_grid_meta,
      // ── grid2v 字段传递 ──
      grid_config_mode: !!sd.grid_config_mode,
      grid2v_strategy: sd.grid2v_strategy,
      grid2v_meta: sd.grid2v_meta,
      grid2v_panels: Array.isArray(sd.grid2v_panels)
        ? sd.grid2v_panels.map(p => ({
            ...p,
            frame_path: p && p.frame_path ? sp(p.frame_path) : null,
          }))
        : [],
    }));
}

function _jpConvertCurrentChars(data) {
  const portraits = data.portraits || {};
  const mp = data._media_prefix || '';
  const sp = (p) => _jpStripMediaPrefix(p, mp);
  return Object.entries(portraits).map(([dirName, pData]) => {
    const parts = dirName.match(/^(\d+)_(.+)$/);
    return {
      idx: parts ? Number(parts[1]) : dirName,
      name: parts ? parts[2] : dirName,
      portraits: { front: sp(pData.front), side: sp(pData.side), back: sp(pData.back) },
      judge_results: pData.judge_results || {},
    };
  });
}

function _jpKeyLabel(key, ds) {
  const m = key.match(/^(portrait|frame|video)_(.+)$/);
  if (!m) return esc(key);
  const [, stage, id] = m;
  if (stage === 'portrait') return `🎨 肖像: ${esc(id)}`;
  if (stage === 'frame') {
    const ft = ds && ds.frame_type;
    const tag = ft === 'frame_pair' ? '首尾帧' : '首帧';
    return `🖼️ Shot ${esc(id)} ${tag}`;
  }
  if (stage === 'video') return `🎬 Shot ${esc(id)} 视频`;
  return esc(key);
}

function _pairRootCauseLabel(rc) {
  const m = {
    first_frame_deviation: '首帧偏差',
    last_frame_deviation: '尾帧偏差',
    both_deviation: '双帧偏差',
    description_conflict: '描述冲突',
  };
  return m[rc] || rc || '';
}

function _coherenceDimLabel(dim) {
  const m = {
    narrative_flow: '叙事衔接',
    scene_continuity: '场景连续',
    character_consistency: '角色一致',
    physical_plausibility: '物理合理',
  };
  return m[dim] || dim || '';
}

function toggleJpDetail(id) {
  const el = document.getElementById(id);
  if (!el) return;
  const wasHidden = el.style.display === 'none';
  el.style.display = wasHidden ? '' : 'none';
  if (wasHidden) {
    _jpExpandedDetails.add(id);
  } else {
    _jpExpandedDetails.delete(id);
  }
}

function _resolveScriptDisplayName(scriptId) {
  if (!scriptId) return '';
  const s = (state.scripts || []).find(s => s.id === scriptId);
  return (s && s.script_name) ? s.script_name : scriptId;
}

// Toggle AutoJudger panel collapse/expand
function toggleJpPanel(headerEl) {
  const panel = headerEl.closest('.jp-panel');
  if (!panel) return;
  const body = panel.querySelector('.jp-body');
  const btn = headerEl.querySelector('.jp-collapse-btn');
  if (!body) return;
  const isOpen = body.style.display !== 'none';
  body.style.display = isOpen ? 'none' : '';
  if (btn) btn.textContent = isOpen ? '▶' : '▼';
  const panelId = body.id;
  if (panelId) _jpPanelUserState.set(panelId, !isOpen);
}

function renderSubtaskItem(taskId, sub) {
  let displayName;
  if (sub.is_shared) {
    const scriptId = sub.name.replace(/^_shared__/, '');
    const scriptLabel = _resolveScriptDisplayName(scriptId);
    displayName = `<span style="color:var(--purple)">共享</span> — <strong>${esc(scriptLabel)}</strong>`;
  } else {
    const parts = sub.name.split('__');
    const comboStr = parts[0] || sub.name;
    const scriptId = parts[1] || '';
    const combo = comboStr.split('-').map(s => s.replace(/_/g,' ')).join(' × ');
    const scriptLabel = _resolveScriptDisplayName(scriptId);
    displayName = `${esc(combo)}${scriptLabel ? ' — <strong>' + esc(scriptLabel) + '</strong>' : ''}`;
  }

  const errorBlock = sub.error
    ? `<div class="subtask-error"><span class="subtask-error-text">⚠ ${esc(sub.error)}</span><span class="subtask-error-btns" onclick="event.stopPropagation()"><button class="api-error-copy-btn" onclick="event.preventDefault();copySubtaskError(this)" title="复制错误信息">📋 复制</button>${!state.viewOnly ? `<button class="api-error-clear-btn" onclick="event.preventDefault();clearSubtaskErrorBlock(this,'${taskId}','${sub.name}')" title="清除错误">✕ 清除</button>` : ''}</span></div>` : '';

  // Reuse info tag
  const _cc = sub.custom_config || {};
  // 高级视频模式（standard / grid / multiref）下，frames 阶段对应的产物名不同：
  //   - multiref：frames 阶段被跳过 → 实际产物是「关键元素」
  //   - grid：    含 internal_cuts 的 shot 走宫格合成图，所有 shot 仍有「帧图/宫格图」
  //   - standard：「首尾帧」
  // smartref 是 multiref 家族（产物同为关键元素，跳过帧图），标签共用 multiref 分支。
  const _ccMultiref = !!(_cc && (_cc.multiref_enabled || _cc.smartref_enabled));
  const _ccGrid = !!(_cc && _cc.composite_grid_enabled) && !_ccMultiref;
  const _frameLabel = _ccMultiref ? '关键元素图' : (_ccGrid ? '宫格图/分镜素材' : '首尾帧');
  // multiref 启用时，characters 阶段同时持久化角色 portrait 和 key_elements
  // 元素图（与 character_portraits/ 是同一图像生成调用产出的两类参考图），
  // 标签合并展示；其它模式下 characters 阶段仅有角色 portrait。
  const _charLabel = _ccMultiref ? '角色图+元素图' : '角色图';
  const _reuseStageLbl = {
    llm_text: '剧本分析',
    characters: _charLabel,
    frames: _frameLabel,
  };
  const reuseTag = _cc.reuse_from
    ? `<span class="reuse-tag" title="复用自: ${esc(_cc.reuse_from)}&#10;截止阶段: ${esc(_reuseStageLbl[_cc.reuse_stage] || _cc.reuse_stage || '?')}">🔗 复用自 ${esc(_cc.reuse_from)} (截止${esc(_reuseStageLbl[_cc.reuse_stage] || _cc.reuse_stage || '?')})</span>`
    : '';

  const progress = sub.progress || {};
  const sid = _subSafeId(sub.name);

  const subState = sub.state || 'unknown';
  const canOperate = subState !== 'running';
  const vo = state.viewOnly;
  const _taskObj = state.tasks.find(t => t.task_id === taskId) || {};
  const _taskCfg = _taskObj.config || {};
  const _selMode = _taskCfg.selection_mode || (_taskCfg.human_in_loop ? 'hitl' : 'manual');
  const _isAutoJ = _selMode === 'auto_fixed' || _selMode === 'auto_adaptive';
  const showJudge = !vo && !_isAutoJ && !sub.is_shared && canOperate && subState !== 'pending';
  const judgeBtn = showJudge ? `<button class="btn btn-sm" style="font-size:11px;padding:2px 8px;color:var(--blue)" data-tip="手动触发 Judge 对产物进行评分" onclick="showManualJudgeDialog('${taskId}','${sub.name}')">触发Judge</button>` : '';
  const isPendingSub = subState === 'pending';
  const canDelete = !vo && canOperate && !sub.is_shared;
  const deleteBtn = canDelete ? `<button class="btn btn-sm" style="font-size:11px;padding:2px 8px;color:var(--red)" data-tip="删除此子任务及其所有产物" onclick="deleteSharedSubtask('${taskId}','${sub.name}')">删除</button>` : '';
  const subBtns = canOperate && !vo ? `<span style="display:flex;gap:4px;margin-left:8px" onclick="event.stopPropagation()">
    ${isPendingSub ? `<button class="btn btn-sm" style="font-size:11px;padding:2px 10px;color:var(--green);font-weight:600" data-tip="单独执行此子任务" onclick="subtaskResume('${taskId}','${sub.name}')">▶ 执行</button>` : `<button class="btn btn-sm" style="font-size:11px;padding:2px 8px;color:var(--green)" data-tip="从断点处续跑此子任务" onclick="subtaskResume('${taskId}','${sub.name}')">续跑</button>`}
    ${!isPendingSub ? `<button class="btn btn-sm" style="font-size:11px;padding:2px 8px" data-tip="清空此子任务产物并重新执行" onclick="subtaskRerun('${taskId}','${sub.name}')">重跑</button>` : ''}
    ${judgeBtn}
    ${deleteBtn}
    <button class="btn btn-sm" style="font-size:11px;padding:2px 8px" data-tip="复制分享链接" onclick="copyShareLink('${taskId}','${sub.name}')">🔗</button>
  </span>` : !vo && subState === 'running' ? `<span style="display:flex;gap:4px;margin-left:8px" onclick="event.stopPropagation()">
    <button class="btn btn-sm" style="font-size:11px;padding:2px 8px;color:var(--red);font-weight:600" data-tip="取消此子任务的执行" onclick="cancelSubtask('${taskId}','${sub.name}')">⏹ 取消</button>
    <button class="btn btn-sm" style="font-size:11px;padding:2px 8px" data-tip="复制分享链接" onclick="copyShareLink('${taskId}','${sub.name}')">🔗</button>
  </span>` : `<span style="display:flex;gap:4px;margin-left:8px" onclick="event.stopPropagation()">
    ${judgeBtn}
    <button class="btn btn-sm" style="font-size:11px;padding:2px 8px" data-tip="复制分享链接" onclick="copyShareLink('${taskId}','${sub.name}')">🔗</button>
  </span>`;

  const jpHtml = progress.judge_progress ? renderJudgeProgress(progress.judge_progress, sid, taskId, sub.name) : '';

  // Determine mode-based border class for running subtasks
  const _modeClass = subState === 'running' ? (
    _isAutoJ ? 'subtask-mode-auto' :
    _selMode === 'hitl' ? 'subtask-mode-hitl' :
    'subtask-mode-batch'
  ) : '';

  return `<div class="subtask ${_modeClass}" data-sub-name="${esc(sub.name)}">
    <div class="subtask-header" onclick="toggleSubtask(this, '${taskId}', '${sub.name}')">
      <div class="subtask-name">
        <span class="arrow subtask-toggle-btn">▶ 展开</span>
        <div>
          <div>${displayName} ${reuseTag}</div>
          <div id="sub-tree-${sid}">${pipelineTree(progress)}</div>
          ${errorBlock}
          <div id="sub-api-errors-${sid}">${renderApiErrors(progress, taskId, sub.name)}</div>
          <div id="sub-judge-${sid}">${jpHtml}</div>
        </div>
      </div>
      <div style="display:flex;align-items:center;gap:8px;flex-shrink:0">
        ${subBtns}
        <span id="sub-tokens-${sid}">${typeof tokenTotalsBadge === 'function' ? tokenTotalsBadge(progress) : ''}${typeof judgerTokensBadge === 'function' ? judgerTokensBadge(progress) : ''}</span>
        <span id="sub-elapsed-${sid}">${elapsedBadge(progress, sub)}</span>
        <span id="sub-badge-${sid}">${badge(sub.state)}</span>
      </div>
    </div>
    <div class="subtask-body" data-loaded="false"></div>
  </div>`;
}

function renderCustomSubtaskItem(taskId, sub) {
  const cc = sub.custom_config || {};
  const sid = _subSafeId(sub.name);
  const configSummary = [
    cc.llm ? `<span title="${esc(getApiTooltip('llm', cc.llm))}">LLM: ${stem(cc.llm)}</span>` : '',
    cc.image ? `<span title="${esc(getApiTooltip('image', cc.image))}">Image: ${stem(cc.image)}</span>` : '',
    cc.video ? `<span title="${esc(getApiTooltip('video', cc.video))}">Video: ${stem(cc.video)}</span>` : '',
  ].filter(Boolean).join(' · ');
  const modeLabels = { manual: 'candidate_0', random: '随机', hitl: 'HITL', auto_fixed: 'AutoJudger固定', auto_adaptive: 'AutoJudger自适应' };
  const modeLabel = modeLabels[cc.selection_mode] || cc.selection_mode || 'candidate_0';
  const _stageLbl = { characters: '角色图', frames: '角色图+帧图', videos: '角色图+帧图+视频' };
  const shareTag = cc.share_from ? `<span style="font-size:11px;color:var(--purple)">共享自: ${esc(cc.share_from)}${cc.share_stage ? ' (' + (_stageLbl[cc.share_stage] || cc.share_stage) + ')' : ''}</span>` : '';
  const _cMultiref = !!(cc && (cc.multiref_enabled || cc.smartref_enabled));
  const _cGrid = !!(cc && cc.composite_grid_enabled) && !_cMultiref;
  const _cFrameLabel = _cMultiref ? '关键元素' : (_cGrid ? '宫格图' : '首尾帧');
  const _cReuseStageLbl = {
    llm_text: '剧本分析',
    characters: '角色图',
    frames: _cFrameLabel,
    videos: '完全克隆',
  };
  const cReuseTag = cc.reuse_from
    ? `<span class="reuse-tag">🔗 复用自 ${esc(cc.reuse_from)} (截止${esc(_cReuseStageLbl[cc.reuse_stage] || cc.reuse_stage || '?')})</span>`
    : '';
  const errorBlock = sub.error ? `<div class="subtask-error">⚠ ${esc(sub.error)}</div>` : '';
  const progress = sub.progress || {};
  const subState = sub.state || 'unknown';
  const isPending = subState === 'pending';
  const isRunning = subState === 'running';
  const isWaitingHuman = subState === 'waiting_human';

  // 高级视频模式（standard / grid / multiref）下，frames 阶段实际产物含义：
  //   - multiref：frames 跳过 → 「关键元素生成」
  //   - grid：    「分镜关键帧」（grid2v 走宫格合成图 / keyframe2v 走多关键帧，共用此标签）
  //   - standard：「首尾帧生成」
  const stageLabels = {
    characters: '角色生成',
    frames: _cMultiref ? '关键元素生成' : (_cGrid ? '分镜关键帧' : '首尾帧生成'),
    videos: '分镜视频生成',
  };
  let hitlHint = '';
  if (isWaitingHuman) {
    const completedLabel = stageLabels[sub.completed_stage] || sub.completed_stage || '?';
    const completedIdx = ['characters', 'frames', 'videos'].indexOf(sub.completed_stage);
    const nextStages = ['characters', 'frames', 'videos', null];
    const nextStage = completedIdx >= 0 && completedIdx + 1 < nextStages.length ? nextStages[completedIdx + 1] : null;
    const nextLabel = nextStage ? stageLabels[nextStage] : '最终视频拼接';
    hitlHint = `<div style="margin-top:4px;font-size:12px;color:var(--yellow);line-height:1.5">
      「${esc(completedLabel)}」已完成，请查看结果后点击「▶ 继续下一阶段」推进到「${esc(nextLabel)}」
    </div>`;
  }

  const _vo = state.viewOnly;
  const _cSelMode = cc.selection_mode || 'manual';
  const _cIsAutoJ = _cSelMode === 'auto_fixed' || _cSelMode === 'auto_adaptive';
  const _showJudge = !_vo && !_cIsAutoJ && !isRunning && !isPending;
  let btns = '<span style="display:flex;gap:4px;margin-left:8px" onclick="event.stopPropagation()">';
  if (!_vo && isPending) {
    btns += `<button class="btn btn-sm" style="font-size:11px;padding:2px 10px;color:var(--green);font-weight:600" data-tip="启动此子任务" onclick="startCustomSubtask('${taskId}','${sub.name}')">▶ 运行</button>`;
  }
  if (!_vo && isWaitingHuman) {
    btns += `<button class="btn btn-sm" style="font-size:11px;padding:2px 10px;color:var(--yellow);font-weight:600;border-color:var(--yellow)" data-tip="确认当前阶段选择结果，推进到下一阶段" onclick="hitlAdvanceSubtask('${taskId}','${sub.name}')">▶ 继续下一阶段</button>`;
    btns += `<button class="btn btn-sm" style="font-size:11px;padding:2px 8px" data-tip="清空此子任务产物并重新执行" onclick="rerunCustomSubtask('${taskId}','${sub.name}')">重跑</button>`;
  }
  if (!_vo && !isRunning && !isPending && !isWaitingHuman) {
    btns += `<button class="btn btn-sm" style="font-size:11px;padding:2px 8px;color:var(--green)" data-tip="从断点处续跑此子任务" onclick="startCustomSubtask('${taskId}','${sub.name}')">续跑</button>`;
    btns += `<button class="btn btn-sm" style="font-size:11px;padding:2px 8px" data-tip="清空此子任务产物并重新执行" onclick="rerunCustomSubtask('${taskId}','${sub.name}')">重跑</button>`;
  }
  if (!_vo && !isRunning) {
    btns += `<button class="btn btn-sm" style="font-size:11px;padding:2px 8px;color:var(--red)" data-tip="删除此子任务及其所有产物" onclick="deleteCustomSubtask('${taskId}','${sub.name}')">删除</button>`;
  }
  if (!_vo && isRunning) {
    btns += `<button class="btn btn-sm" style="font-size:11px;padding:2px 8px;color:var(--red);font-weight:600" data-tip="取消此子任务的执行" onclick="cancelSubtask('${taskId}','${sub.name}')">⏹ 取消</button>`;
  }
  if (_showJudge) {
    btns += `<button class="btn btn-sm" style="font-size:11px;padding:2px 8px;color:var(--blue)" data-tip="手动触发 Judge 对产物进行评分" onclick="showManualJudgeDialog('${taskId}','${sub.name}')">触发Judge</button>`;
  }
  btns += `<button class="btn btn-sm" style="font-size:11px;padding:2px 8px" data-tip="复制分享链接" onclick="copyShareLink('${taskId}','${sub.name}')">🔗</button>`;
  btns += '</span>';

  const cJpHtml = progress.judge_progress ? renderJudgeProgress(progress.judge_progress, sid, taskId, sub.name) : '';

  // Determine mode-based border class for running subtasks
  const _cModeClass = isRunning ? (
    _cIsAutoJ ? 'subtask-mode-auto' :
    _cSelMode === 'hitl' ? 'subtask-mode-hitl' :
    'subtask-mode-batch'
  ) : '';

  return `<div class="subtask ${_cModeClass}" data-sub-name="${esc(sub.name)}">
    <div class="subtask-header" onclick="toggleSubtask(this, '${taskId}', '${sub.name}')">
      <div class="subtask-name">
        <span class="arrow subtask-toggle-btn">▶ 展开</span>
        <div>
          <div><strong>${esc(sub.name)}</strong> <span style="font-size:12px;color:var(--text-2)">${esc(modeLabel)}</span></div>
          <div style="font-size:12px;color:var(--text-2)">${configSummary} ${shareTag} ${cReuseTag}</div>
          <div id="sub-tree-${sid}">${pipelineTree(progress)}</div>
          ${hitlHint}
          ${errorBlock}
          <div id="sub-api-errors-${sid}">${renderApiErrors(progress, taskId, sub.name)}</div>
          <div id="sub-judge-${sid}">${cJpHtml}</div>
        </div>
      </div>
      <div style="display:flex;align-items:center;gap:8px;flex-shrink:0">
        ${btns}
        <span id="sub-tokens-${sid}">${typeof tokenTotalsBadge === 'function' ? tokenTotalsBadge(progress) : ''}${typeof judgerTokensBadge === 'function' ? judgerTokensBadge(progress) : ''}</span>
        <span id="sub-elapsed-${sid}">${elapsedBadge(progress, sub)}</span>
        <span id="sub-badge-${sid}">${badge(sub.state)}</span>
      </div>
    </div>
    <div class="subtask-body" data-loaded="false"></div>
  </div>`;
}

async function loadAddSubtaskView(taskId) {
  document.getElementById('asm-task-id').value = taskId;
  document.getElementById('asm-name').value = '';

  const backLink = document.getElementById('asm-back-link');
  backLink.onclick = () => showView('detail', taskId);
  document.getElementById('asm-cancel-btn').onclick = () => showView('detail', taskId);

  const _loadCompsAndScripts = async () => {
    if (!state.components || !state.components.llm) {
      try {
        const compData = await api('/api/components');
        if (compData.api_info) { state.compApiInfo = compData.api_info; delete compData.api_info; }
        state.components = compData;
      } catch(e) { toast('加载组件列表失败', 'error'); }
    }
    if (!state.scripts || !state.scripts.length) {
      try { state.scripts = await api('/api/scripts'); } catch(e) { toast('加载剧本列表失败', 'error'); }
    }
    const comps = state.components || {};
    const populateSelect = (id, items, type) => {
      const sel = document.getElementById(id);
      const ordered = (typeof _orderComponents === 'function') ? _orderComponents(items || [], type) : (items || []);
      sel.innerHTML = ordered.map(f => {
        const tip = getApiTooltip(type, f);
        return `<option value="${f}" ${tip ? `title="${esc(tip)}"` : ''}>${stem(f)}</option>`;
      }).join('');
    };
    populateSelect('asm-llm', comps.llm, 'llm');
    populateSelect('asm-image', comps.image, 'image');
    populateSelect('asm-video', comps.video, 'video');
    populateSelect('asm-judger', comps.judger, 'judger');
    const _asmJSel = document.getElementById('asm-judger');
    const _asmJudgerDefault = [..._asmJSel.options].find(o => o.value.includes('gemini_3_flash'));
    const _asmGeminiFallback = [..._asmJSel.options].find(o => o.value.includes('gemini'));
    if (_asmJudgerDefault) _asmJSel.value = _asmJudgerDefault.value;
    else if (_asmGeminiFallback) _asmJSel.value = _asmGeminiFallback.value;
    renderAsmScriptList();
  };

  const _loadShareFrom = async () => {
    try {
      const subs = await api(`/api/tasks/${taskId}/subtasks`);
      const shareFromSel = document.getElementById('asm-share-from');
      const completedSubs = subs.filter(s => s.state === 'success' || s.state === 'partial_success');
      const stageLabels = { characters: '角色图', frames: '首尾帧', videos: '视频', final: '完整' };
      shareFromSel.innerHTML = '<option value="">不共享（完整 pipeline）</option>' +
        completedSubs.map(s => {
          const stageTag = s.completed_stage ? ` [${stageLabels[s.completed_stage] || s.completed_stage}]` : '';
          return `<option value="${esc(s.name)}" data-stage="${s.completed_stage || ''}">${esc(s.name)}${stageTag}</option>`;
        }).join('');
      window._asmCompletedSubs = completedSubs;
    } catch(e) { toast('加载子任务列表失败', 'error'); }
  };

  await Promise.all([_loadCompsAndScripts(), _loadShareFrom()]);

  document.getElementById('asm-share-stage-group').style.display = 'none';
  document.getElementById('asm-style').value = '动漫风格';
  { const _al = document.getElementById('asm-language'); if (_al) _al.value = ''; }
  document.getElementById('asm-req').value = '';
  document.getElementById('asm-stop').value = '';
  document.querySelectorAll('input[name="asm-selection-mode"]').forEach(r => { r.checked = r.value === 'manual'; });
  ['asm-char-cand', 'asm-frame-cand', 'asm-video-cand'].forEach(id => { const el = document.getElementById(id); el.value = 1; el.disabled = false; });
  document.getElementById('asm-adaptive-duration').checked = true;
  document.getElementById('asm-duration-aware-storyboard').checked = true;
  document.getElementById('asm-export').checked = false;
  onAsmModeChange();
}

function _unlockAllAsmFields() {
  ['asm-llm', 'asm-image', 'asm-video'].forEach(id => { document.getElementById(id).disabled = false; });
  ['asm-style', 'asm-language', 'asm-req'].forEach(id => { const el = document.getElementById(id); if (el) el.disabled = false; });
  ['asm-char-cand', 'asm-frame-cand', 'asm-video-cand'].forEach(id => {
    const el = document.getElementById(id);
    if (el.dataset.lockDisabled) { el.disabled = false; delete el.dataset.lockDisabled; }
  });
  document.querySelectorAll('input[name="asm-script"]').forEach(r => { r.disabled = false; });
  const scriptActions = document.querySelector('#view-add-subtask .script-actions');
  if (scriptActions) scriptActions.style.display = '';
  const lockHint = document.getElementById('asm-script-lock-hint');
  if (lockHint) lockHint.style.display = 'none';
  const stopSel = document.getElementById('asm-stop');
  for (const o of stopSel.options) o.disabled = false;
  window._asmSourceConfig = null;
}

function _setAsmField(id, val, lock) {
  const el = document.getElementById(id);
  if (!el) return;
  if (val !== undefined && val !== null) el.value = val;
  if (el.tagName === 'INPUT' && el.type === 'number') {
    if (lock) { el.disabled = true; el.dataset.lockDisabled = '1'; }
    else if (el.dataset.lockDisabled) { el.disabled = false; delete el.dataset.lockDisabled; }
  } else {
    el.disabled = !!lock;
  }
}

function onAsmShareFromChange() {
  const sel = document.getElementById('asm-share-from');
  const stageGroup = document.getElementById('asm-share-stage-group');
  const stageSel = document.getElementById('asm-share-stage');
  if (!sel.value) {
    stageGroup.style.display = 'none';
    _unlockAllAsmFields();
    return;
  }
  const subs = window._asmCompletedSubs || [];
  const srcSub = subs.find(s => s.name === sel.value);
  window._asmSourceConfig = srcSub && srcSub.custom_config ? srcSub.custom_config : null;

  stageGroup.style.display = '';
  const opt = sel.options[sel.selectedIndex];
  const completedStage = opt.dataset.stage || '';
  const stageOrder = ['characters', 'frames', 'videos'];
  const maxIdx = completedStage === 'final' ? stageOrder.length - 1 : stageOrder.indexOf(completedStage);
  for (const o of stageSel.options) {
    const idx = stageOrder.indexOf(o.value);
    o.disabled = maxIdx >= 0 && idx > maxIdx;
  }
  if (maxIdx >= 0 && stageOrder.indexOf(stageSel.value) > maxIdx) {
    stageSel.value = stageOrder[maxIdx];
  }
  if (!stageSel.value) stageSel.value = maxIdx >= 1 ? 'frames' : 'characters';
  onAsmShareStageChange();
}

function onAsmShareStageChange() {
  const stage = document.getElementById('asm-share-stage').value;
  const hint = document.getElementById('asm-share-stage-hint');
  // 源子任务的高级模式 + 子路线决定 share_stage 文案：
  //   - multiref：       characters 同时含 character_portraits + key_elements/；frames 阶段无新增（跳过）
  //   - grid · grid2v：  frames=composite_grid.png（视频参考图本体）+ grid_panels/（HITL 切片）
  //   - grid · keyframe2v：frames=grid_panels/panel_<n>.png（N 张独立关键帧，**没有** composite_grid）
  //   - standard：       frames=first_frame.png + last_frame.png 首尾帧
  const _src = window._asmSourceConfig || {};
  const _srcMultiref = !!(_src.multiref_enabled || _src.smartref_enabled);
  const _srcGrid = !!_src.composite_grid_enabled && !_srcMultiref;
  const _srcGridStrategy = (() => {
    if (!_srcGrid) return null;
    const _s = String(_src.multi_panel_strategy || 'grid2v').trim().toLowerCase();
    return _s === 'keyframe2v' ? 'keyframe2v' : 'grid2v';
  })();
  const _charsStageLabel = _srcMultiref ? '角色图 + 关键元素图' : '角色图';
  let _framesStageLabel;
  if (_srcMultiref) {
    _framesStageLabel = '角色图 + 关键元素图（multiref 跳过帧图阶段，无 shot 级帧图）';
  } else if (_srcGrid) {
    _framesStageLabel = (_srcGridStrategy === 'keyframe2v')
      ? '角色图 + 分镜关键帧（grid_panels/panel_<n>.png，N 张独立关键帧）'
      : '角色图 + 分镜宫格合成图（composite_grid.png + grid_panels/ 切片）';
  } else {
    _framesStageLabel = '角色图 + 首尾帧（first_frame.png + last_frame.png）';
  }
  const msgs = {
    llm_text: '仅复用剧本分析文本（角色描述+分镜+摄像机树' + (_srcMultiref ? '+关键元素文本' : '') + '），新子任务从图像生成阶段开始执行；可自由更换 Image/Video 模型',
    characters: `将复用 ${_charsStageLabel} 数据（含 judge 结果），新子任务从分镜设计阶段开始执行`,
    frames: `将复用 ${_framesStageLabel} 数据，新子任务从视频生成阶段开始执行`,
    videos: `将复用 ${_framesStageLabel} + 视频数据，新子任务仅执行最终拼接`,
  };
  hint.textContent = msgs[stage] || '';

  const cfg = window._asmSourceConfig;
  if (!cfg) return;

  // llm_text 不在 ['characters','frames','videos'] 中 → indexOf=-1
  //   lockFrames/lockVideos 都为 false，LLM/Image/Video 不锁（llm_text 允许全部自由更换）
  const lvl = ['characters', 'frames', 'videos'].indexOf(stage);

  _setAsmField('asm-style', cfg.style, true);
  _setAsmField('asm-language', cfg.language || '', true);
  _setAsmField('asm-req', cfg.requirement, true);
  _setAsmField('asm-char-cand', cfg.character_candidate_count, true);

  const lockFrames = lvl >= 1;
  _setAsmField('asm-llm', cfg.llm, lockFrames);
  _setAsmField('asm-image', cfg.image, lockFrames);
  _setAsmField('asm-frame-cand', cfg.frame_candidate_count, lockFrames);

  const lockVideos = lvl >= 2;
  _setAsmField('asm-video', cfg.video, lockVideos);
  _setAsmField('asm-video-cand', cfg.video_candidate_count, lockVideos);

  _applyAsmScriptLock(cfg.script_id);

  _applyAsmStopStageConstraint(stage);
}

function _applyAsmScriptLock(scriptId) {
  const radios = document.querySelectorAll('input[name="asm-script"]');
  const scriptActions = document.querySelector('#view-add-subtask .script-actions');
  let lockHint = document.getElementById('asm-script-lock-hint');

  if (scriptId) {
    radios.forEach(r => {
      r.checked = r.value === scriptId;
      r.disabled = true;
    });
    if (scriptActions) scriptActions.style.display = 'none';
    if (!lockHint) {
      lockHint = document.createElement('div');
      lockHint.id = 'asm-script-lock-hint';
      lockHint.style.cssText = 'padding:8px 12px;margin-bottom:8px;border-radius:6px;background:rgba(139,148,158,.08);border:1px solid var(--border);font-size:12px;color:var(--text-2)';
      const scriptList = document.getElementById('asm-script-list');
      if (scriptList) scriptList.parentNode.insertBefore(lockHint, scriptList);
    }
    lockHint.textContent = '剧本已由共享源子任务决定，不可更改';
    lockHint.style.display = '';
  } else {
    radios.forEach(r => { r.disabled = false; });
    if (scriptActions) scriptActions.style.display = '';
    if (lockHint) lockHint.style.display = 'none';
  }
}

function _applyAsmStopStageConstraint(shareStage) {
  const stopSel = document.getElementById('asm-stop');
  const stageOrder = ['characters', 'frames', 'videos'];
  const shareIdx = stageOrder.indexOf(shareStage);
  for (const o of stopSel.options) {
    if (!o.value) { o.disabled = false; continue; }
    const idx = stageOrder.indexOf(o.value);
    o.disabled = idx >= 0 && idx <= shareIdx;
  }
  if (stopSel.selectedOptions[0] && stopSel.selectedOptions[0].disabled) {
    stopSel.value = '';
  }
}

function renderAsmScriptList() {
  const el = document.getElementById('asm-script-list');
  if (!el) return;
  const builtinN = state.scripts.filter(s => s._source !== 'custom').length;
  const customN = state.scripts.filter(s => s._source === 'custom').length;
  const countEl = document.getElementById('asm-script-count');
  if (countEl) countEl.textContent = `共 ${state.scripts.length} 个（内置 ${builtinN}，自定义 ${customN}）`;

  el.innerHTML = state.scripts.map(s => {
    const isCustom = s._source === 'custom';
    const srcBadge = isCustom
      ? '<span class="script-src script-src-custom">自定义</span>'
      : '<span class="script-src script-src-builtin">内置</span>';
    const deleteBtn = isCustom
      ? `<button type="button" class="script-delete" onclick="event.stopPropagation();deleteAsmScript('${esc(s.id)}')" title="删除此剧本" style="flex-shrink:0">&times;</button>`
      : '';
    const tags = s.tags && s.tags.length ? s.tags.map(t => '#' + esc(t)).join(' ') : '';
    const cats = [s.category1, s.category2, s.category3].filter(Boolean).join(' / ');
    const previewId = `asm_sp_${s.id.replace(/[^a-zA-Z0-9]/g, '_')}`;

    return `<div class="script-item">
      <div class="script-item-header">
        <label class="script-item-label" onclick="event.stopPropagation()">
          <input type="radio" name="asm-script" value="${esc(s.id)}" style="flex-shrink:0">
          <span class="script-item-id">${esc(s.id)}</span>
          ${s.script_name ? `<span class="script-item-name">${esc(s.script_name)}</span>` : ''}
          ${srcBadge}
          ${tags ? `<span class="script-item-tags">${tags}</span>` : ''}
        </label>
        <button type="button" class="script-expand-btn" id="btn-${previewId}"
          onclick="toggleScriptPreview('${previewId}')">查看 ▾</button>
        <button type="button" class="script-expand-btn" onclick="event.stopPropagation();openScriptEditor('${esc(s.id)}')">编辑</button>
        ${deleteBtn}
      </div>
      <div id="${previewId}" class="script-preview" style="display:none">
        ${cats || (s.tags && s.tags.length)
          ? `<div class="script-preview-meta">${cats ? esc(cats) + '　' : ''}${tags}</div>`
          : ''}${esc(s.script || '（暂无剧本内容）')}
      </div>
    </div>`;
  }).join('');
}

function toggleAsmAddForm() {
  const form = document.getElementById('asm-add-script-form');
  form.style.display = form.style.display === 'none' ? '' : 'none';
}

async function addAsmScript() {
  let id = document.getElementById('asm-as-id').value.trim();
  const script = document.getElementById('asm-as-script').value.trim();
  if (!id) id = _generateScriptId();
  if (!script) { toast('请填写剧本内容', 'error'); return; }

  const tagsRaw = document.getElementById('asm-as-tags').value.trim();
  const body = {
    id,
    script,
    script_name: document.getElementById('asm-as-name').value.trim(),
    category: document.getElementById('asm-as-category').value.trim(),
    tags: tagsRaw ? tagsRaw.split(/[,，]/).map(t => t.trim()).filter(Boolean) : [],
  };

  try {
    await api('/api/scripts', { method: 'POST', body: JSON.stringify(body) });
    toast('剧本已添加', 'success');
    toggleAsmAddForm();
    ['asm-as-id', 'asm-as-name', 'asm-as-category', 'asm-as-tags', 'asm-as-script'].forEach(fid => document.getElementById(fid).value = '');
    await refreshScripts();
  } catch (e) { toast(e.message, 'error'); }
}

async function handleAsmImport(e) {
  const file = e.target.files[0];
  if (!file) return;
  try {
    const text = await file.text();
    const data = JSON.parse(text);
    if (!Array.isArray(data)) throw new Error('文件内容应为 JSON 数组');
    const res = await api('/api/scripts/import', { method: 'POST', body: JSON.stringify(data) });
    toast(`导入完成：新增 ${res.added} 条，跳过 ${res.skipped} 条（ID 重复）`, 'success');
    await refreshScripts();
  } catch (e) { toast('导入失败: ' + e.message, 'error'); }
  e.target.value = '';
}

async function deleteAsmScript(id) {
  if (!confirm(`确定删除自定义剧本 "${id}"？`)) return;
  try {
    await api(`/api/scripts/${id}`, { method: 'DELETE' });
    toast('剧本已删除', 'success');
    await refreshScripts();
  } catch (e) { toast(e.message, 'error'); }
}

function _getAsmMode() {
  const el = document.querySelector('input[name="asm-selection-mode"]:checked');
  return el ? el.value : 'manual';
}

function onAsmModeChange() {
  const mode = _getAsmMode();
  const isAuto = mode === 'auto_fixed' || mode === 'auto_adaptive';
  document.getElementById('asm-judger-config').style.display = isAuto ? '' : 'none';
  document.getElementById('asm-hitl-hint').style.display = mode === 'hitl' ? '' : 'none';
  document.getElementById('asm-lbl-threshold').style.display = mode === 'auto_adaptive' ? '' : 'none';
  document.getElementById('asm-lbl-iterations').style.display = mode === 'auto_adaptive' ? '' : 'none';
  document.getElementById('asm-lbl-retry').style.display = mode === 'auto_adaptive' ? '' : 'none';
  const asmStageIter = document.getElementById('asm-lbl-stage-iterations');
  if (asmStageIter) asmStageIter.style.display = mode === 'auto_adaptive' ? '' : 'none';

  const candInputs = ['asm-char-cand', 'asm-frame-cand', 'asm-video-cand'];
  const adaptiveHint = document.getElementById('asm-adaptive-cand-hint');
  if (mode === 'auto_adaptive') {
    candInputs.forEach(id => { const el = document.getElementById(id); if (!el.dataset.lockDisabled) { el.dataset.prevVal = el.value; } el.value = 1; el.disabled = true; });
    adaptiveHint.style.display = '';
  } else {
    candInputs.forEach(id => { const el = document.getElementById(id); if (el.dataset.lockDisabled) return; if (el.disabled) { el.value = el.dataset.prevVal || 1; el.disabled = false; } });
    adaptiveHint.style.display = 'none';
  }
}

async function submitAddSubtask() {
  const taskId = document.getElementById('asm-task-id').value;
  const name = document.getElementById('asm-name').value.trim();
  if (!name) { toast('请输入子任务名称', 'error'); return; }
  const selectedScript = document.querySelector('input[name="asm-script"]:checked');
  if (!selectedScript) { toast('请选择一个示例剧本', 'error'); return; }
  const mode = _getAsmMode();
  const body = {
    subtask_name: name,
    script_id: selectedScript.value,
    llm: document.getElementById('asm-llm').value,
    image: document.getElementById('asm-image').value,
    video: document.getElementById('asm-video').value,
    style: document.getElementById('asm-style').value,
    language: (document.getElementById('asm-language') || {}).value || '',
    requirement: document.getElementById('asm-req').value,
    selection_mode: mode,
    character_candidate_count: parseInt(document.getElementById('asm-char-cand').value) || 1,
    frame_candidate_count: parseInt(document.getElementById('asm-frame-cand').value) || 1,
    video_candidate_count: parseInt(document.getElementById('asm-video-cand').value) || 1,
    adaptive_duration: document.getElementById('asm-adaptive-duration').checked,
    duration_aware_storyboard: document.getElementById('asm-duration-aware-storyboard').checked,
    export: document.getElementById('asm-export').checked,
    stop_after_stage: document.getElementById('asm-stop').value || null,
  };
  const shareFrom = document.getElementById('asm-share-from').value;
  if (shareFrom) {
    body.share_from = shareFrom;
    body.share_stage = document.getElementById('asm-share-stage').value || 'frames';
  }
  if (mode === 'auto_fixed' || mode === 'auto_adaptive') {
    body.judger = document.getElementById('asm-judger').value || 'gemini_3_flash.yaml';
    if (mode === 'auto_adaptive') {
      body.judger_score_threshold = parseInt(document.getElementById('asm-threshold').value) || 7;
      body.max_judger_iterations = parseInt(document.getElementById('asm-iterations').value) || 3;
      body.judger_retry_candidates = parseInt(document.getElementById('asm-retry').value) || 3;
      const api_ = document.getElementById('asm-portrait-iterations')?.value;
      const afi = document.getElementById('asm-frame-iterations')?.value;
      const avi = document.getElementById('asm-video-iterations')?.value;
      if (api_) body.max_portrait_iterations = parseInt(api_);
      if (afi) body.max_frame_iterations = parseInt(afi);
      if (avi) body.max_video_iterations = parseInt(avi);
    }
  }
  try {
    await api(`/api/tasks/${taskId}/add-subtask`, { method: 'POST', body: JSON.stringify(body) });
    toast(`子任务「${name}」已添加`, 'success');
    showView('detail', taskId);
  } catch (e) { toast('添加失败: ' + e.message, 'error'); }
}

async function startCustomSubtask(taskId, subName) {
  if (_guardViewOnly()) return;
  if (!confirm(`确认启动子任务「${subName}」？`)) return;
  try {
    await api(`/api/tasks/${taskId}/subtasks/${subName}/start`, { method: 'POST' });
    toast('子任务已启动', 'success');
    if (state.currentTaskId === taskId) _schedulePostLaunchRefresh(taskId);
    else showView('detail', taskId);
  } catch (e) { toast('启动失败: ' + e.message, 'error'); }
}

async function rerunCustomSubtask(taskId, subName) {
  if (_guardViewOnly()) return;
  if (!confirm(`确认重跑子任务「${subName}」？将清空所有中间产物。`)) return;
  try {
    await api(`/api/tasks/${taskId}/subtasks/${subName}/custom-rerun`, { method: 'POST' });
    toast('子任务已重跑', 'success');
    if (state.currentTaskId === taskId) _schedulePostLaunchRefresh(taskId);
    else showView('detail', taskId);
  } catch (e) { toast('重跑失败: ' + e.message, 'error'); }
}

async function hitlAdvanceSubtask(taskId, subName) {
  if (_guardViewOnly()) return;
  if (!confirm(`确认推进子任务「${subName}」到下一阶段？`)) return;
  try {
    const res = await api(`/api/tasks/${taskId}/subtasks/${subName}/hitl-advance`, { method: 'POST' });
    toast(`子任务已推进到「${res.next_stage_label || '下一阶段'}」`, 'success');
    if (state.currentTaskId === taskId) _schedulePostLaunchRefresh(taskId);
    else showView('detail', taskId);
  } catch (e) { toast('推进失败: ' + e.message, 'error'); }
}

async function deleteCustomSubtask(taskId, subName) {
  if (_guardViewOnly()) return;
  if (!confirm(`确认删除子任务「${subName}」？此操作不可撤销。`)) return;
  try {
    await api(`/api/tasks/${taskId}/subtasks/${encodeURIComponent(subName)}`, { method: 'DELETE' });
    toast('子任务已删除', 'success');
    showView('detail', taskId);
  } catch (e) { toast('删除失败: ' + e.message, 'error'); }
}

async function convertToCustomMode(taskId) {
  if (_guardViewOnly()) return;
  const msg = '⚠️ 此操作不可撤销！\n\n'
    + '切换为自定义子任务模式后：\n'
    + '✅ 已有子任务和产物将全部保留\n'
    + '✅ 可以手动添加新的自定义子任务（支持复用已有子任务的上游产物）\n'
    + '✅ 每个子任务可独立重跑、续跑\n\n'
    + '❌ 将无法再使用共享模式的「原地重跑」和「从共享阶段重跑」功能\n'
    + '❌ 将无法再使用共享模式的「添加子任务变体」功能\n\n'
    + '确认切换吗？';
  if (!confirm(msg)) return;
  try {
    await api(`/api/tasks/${taskId}/convert-to-custom`, { method: 'POST' });
    toast('已切换为自定义子任务模式', 'success');
    loadDetail(taskId);
  } catch (e) { toast('切换失败: ' + e.message, 'error'); }
}

async function deleteSharedSubtask(taskId, subName) {
  if (_guardViewOnly()) return;
  if (!confirm(`确认删除子任务「${subName}」？\n此操作将删除该子任务的所有产物，不可撤销。`)) return;
  try {
    await api(`/api/tasks/${taskId}/subtasks/${encodeURIComponent(subName)}`, { method: 'DELETE' });
    toast('子任务已删除', 'success');
    loadDetail(taskId);
  } catch (e) { toast('删除失败: ' + e.message, 'error'); }
}

async function toggleSubtask(header, taskId, subName) {
  const body = header.nextElementSibling;
  const arrow = header.querySelector('.arrow');
  const isOpen = body.classList.contains('open');

  if (isOpen) {
    body.classList.remove('open');
    arrow.classList.remove('open');
    arrow.innerHTML = '▶ 展开';
    state.expandedSubs.delete(subName);
    return;
  }

  body.classList.add('open');
  arrow.classList.add('open');
  arrow.innerHTML = '▼ 收起';
  state.expandedSubs.add(subName);

  if (body.dataset.loaded === 'true') return;

  body.innerHTML = '<div class="loading" style="padding:20px"><div class="spinner"></div></div>';
  try {
    const data = await api(`/api/tasks/${taskId}/subtasks/${encodeURIComponent(subName)}/artifacts`);
    state.subArtifactCache[subName] = data;
    body.innerHTML = renderArtifacts(data, taskId, subName);
    body.dataset.loaded = 'true';
    applyActiveRegenState(taskId, subName);
    _resumeEditPolls(data, taskId, subName);
  } catch (e) {
    body.innerHTML = `<div style="padding:16px;color:var(--red)">加载失败: ${esc(e.message)}</div>`;
  }
}

// ═══════════════════════════════════════════════
// Shared 模式 — 添加子任务弹窗
// ═══════════════════════════════════════════════

async function showAddSharedSubtaskDialog(taskId) {
  if (_guardViewOnly()) return;

  // 1. 查询 shared-dirs 和组件列表
  let sharedDirsData, components;
  try {
    [sharedDirsData, components] = await Promise.all([
      api(`/api/tasks/${taskId}/shared-dirs`),
      state.components && state.components.llm ? Promise.resolve(state.components) : api('/api/components'),
    ]);
    if (components.api_info) { state.compApiInfo = components.api_info; delete components.api_info; }
    state.components = components;
  } catch (e) {
    toast('加载共享目录信息失败: ' + e.message, 'error');
    return;
  }

  if (!sharedDirsData.has_shared) {
    toast('共享阶段产物不存在或已被清理，无法添加子任务', 'error');
    return;
  }

  const splitPoint = sharedDirsData.split_point || 'llm';
  const sharedDirs = sharedDirsData.shared_dirs || [];
  const existingScriptIds = sharedDirs.filter(d => d.exists).map(d => d.script_id);
  const isLlmOnly = splitPoint === 'llm';

  // 2. 获取任务配置（用于展示锁定字段）
  let task;
  try { task = await api(`/api/tasks/${taskId}`); } catch { task = {}; }
  const cfg = task.config || {};

  // 3. 构建弹窗 HTML
  const splitLabel = splitPoint === 'all' ? 'LLM + Image（全部已共享，从已完成分支复用）'
    : splitPoint === 'llm_image' ? 'LLM + Image（帧图已共享）'
    : 'LLM（仅分镜共享）';

  // 剧本选择：多剧本时展示下拉，单剧本时自动填充
  const scriptSelectHtml = existingScriptIds.length > 1
    ? `<div class="form-group">
        <label>剧本选择 <span style="color:var(--red)">*</span></label>
        <select id="sasm-script-id">
          <option value="">请选择剧本</option>
          ${existingScriptIds.map(sid => `<option value="${esc(sid)}">${esc(sid)}</option>`).join('')}
        </select>
        <div style="font-size:11px;color:var(--text-2);margin-top:3px">选择要为哪个剧本添加新的子任务变体</div>
      </div>`
    : `<input type="hidden" id="sasm-script-id" value="${esc(existingScriptIds[0] || '')}">
       <div style="font-size:12px;color:var(--text-2);padding:6px 10px;background:var(--bg-0);border-radius:6px;border:1px solid var(--border)">
         剧本: <strong>${esc(existingScriptIds[0] || '—')}</strong>（自动填充）
       </div>`;

  // 锁定字段展示
  const lockedLlm = (cfg.llm || []).map(f => stem(f)).join(', ') || '—';
  const lockedImage = (cfg.image || []).map(f => stem(f)).join(', ') || '—';
  const lockedImageHtml = !isLlmOnly
    ? `<div class="form-group">
        <label>Image 组件 <span style="font-size:11px;color:var(--text-2)">（继承自共享阶段）</span></label>
        <div style="padding:7px 10px;background:var(--bg-0);border:1px solid var(--border);border-radius:6px;font-size:13px;color:var(--text-2)">${esc(lockedImage)}</div>
      </div>` : '';

  // 可编辑的 Image 组件（仅 split_point=llm 时）
  const editableImageHtml = isLlmOnly
    ? `<div class="form-group">
        <label>Image 组件</label>
        <select id="sasm-image">
          ${(components.image || []).map(f => { const tip = getApiTooltip('image', f); return `<option value="${f}" ${tip ? `title="${esc(tip)}"` : ''}>${stem(f)}</option>`; }).join('')}
        </select>
      </div>` : '<input type="hidden" id="sasm-image" value="">';

  const videoOptions = (components.video || []).map(f => { const tip = getApiTooltip('video', f); return `<option value="${f}" ${tip ? `title="${esc(tip)}"` : ''}>${stem(f)}</option>`; }).join('');

  // Hidden fields to store locked LLM/Image stems for auto-naming
  const lockedLlmStem = (cfg.llm || []).map(f => stem(f)).join('-') || '';
  const lockedImageStem = (cfg.image || []).map(f => stem(f)).join('-') || '';

  const overlay = document.createElement('div');
  overlay.id = '_sasm-overlay';
  overlay.style.cssText = 'position:fixed;inset:0;background:rgba(0,0,0,.6);display:flex;align-items:flex-start;justify-content:center;z-index:9999;overflow-y:auto;padding:40px 16px';
  overlay.innerHTML = `
    <div style="background:var(--bg-1);border:1px solid var(--border);border-radius:12px;padding:28px;width:100%;max-width:640px;box-shadow:0 8px 40px rgba(0,0,0,.4);position:relative">
      <button onclick="document.getElementById('_sasm-overlay').remove()" style="position:absolute;top:14px;right:16px;background:none;border:none;font-size:20px;color:var(--text-2);cursor:pointer;line-height:1">&times;</button>
      <div style="font-size:18px;font-weight:600;color:var(--text-0);margin-bottom:4px">添加子任务变体</div>
      <div style="font-size:12px;color:var(--text-2);margin-bottom:20px">共享策略: <strong>${esc(splitLabel)}</strong> — 共享产物将自动复制，无需重新执行共享阶段</div>

      <!-- 基本信息 -->
      <div style="margin-bottom:16px">
        <div style="font-size:13px;font-weight:600;color:var(--text-0);margin-bottom:10px;padding-bottom:6px;border-bottom:1px solid var(--border)">基本信息</div>
        <div style="display:flex;gap:12px;flex-wrap:wrap">
          <div class="form-group" style="flex:1;min-width:200px">
            <label>子任务名称 <span style="color:var(--red)">*</span> <span style="font-size:11px;color:var(--text-2);font-weight:400">（自动生成，可修改）</span></label>
            <input type="text" id="sasm-name" placeholder="自动生成中..." style="width:100%">
            <input type="hidden" id="sasm-locked-llm" value="${esc(lockedLlmStem)}">
            <input type="hidden" id="sasm-locked-image" value="${esc(lockedImageStem)}">
            <input type="hidden" id="sasm-split-point" value="${esc(splitPoint)}">
          </div>
          <div class="form-group" style="flex:1;min-width:200px">
            ${scriptSelectHtml}
          </div>
        </div>
      </div>

      <!-- 复用已有子任务产物（可选） -->
      <div id="sasm-reuse-section" style="margin-bottom:16px;padding:12px 14px;border-radius:8px;background:rgba(88,166,255,.04);border:1px solid rgba(88,166,255,.18);display:none">
        <div style="font-size:13px;font-weight:600;color:var(--text-0);margin-bottom:10px;padding-bottom:6px;border-bottom:1px solid var(--border)">🔄 复用已有子任务产物（可选）</div>
        <div style="font-size:11px;color:var(--text-2);margin-bottom:10px">选择一个已完成的子任务，复用其产物到指定环节，新子任务将从该环节之后开始独立执行</div>
        <div style="display:flex;gap:12px;flex-wrap:wrap">
          <div class="form-group" style="flex:1;min-width:200px">
            <label style="font-size:12px">源子任务</label>
            <select id="sasm-reuse-from" onchange="onSasmReuseChange()">
              <option value="">不复用（使用共享目录）</option>
            </select>
          </div>
          <div class="form-group" style="flex:1;min-width:200px">
            <label style="font-size:12px">复用截止环节</label>
            <select id="sasm-reuse-stage" onchange="onSasmReuseStageChange()" disabled>
              <option value="llm_text">仅复用剧本分析文本（角色+分镜+摄像机）</option>
              <option value="characters">截止角色图环节</option>
              <option value="frames">截止首尾帧环节</option>
            </select>
          </div>
        </div>
      </div>

      <!-- 锁定字段 -->
      <div style="margin-bottom:16px;padding:12px 14px;border-radius:8px;background:rgba(139,148,158,.06);border:1px solid var(--border)">
        <div style="font-size:12px;font-weight:500;color:var(--text-2);margin-bottom:8px">🔒 继承自共享阶段（不可修改）</div>
        <div style="display:flex;gap:12px;flex-wrap:wrap">
          <div style="flex:1;min-width:160px">
            <div style="font-size:11px;color:var(--text-2);margin-bottom:2px">LLM 组件</div>
            <div style="font-size:13px;color:var(--text-1)">${esc(lockedLlm)}</div>
          </div>
          ${!isLlmOnly ? `<div style="flex:1;min-width:160px">
            <div style="font-size:11px;color:var(--text-2);margin-bottom:2px">Image 组件</div>
            <div style="font-size:13px;color:var(--text-1)">${esc(lockedImage)}</div>
          </div>` : ''}
          ${cfg.style ? `<div style="flex:1;min-width:160px">
            <div style="font-size:11px;color:var(--text-2);margin-bottom:2px">风格描述</div>
            <div style="font-size:13px;color:var(--text-1)">${esc(cfg.style)}</div>
          </div>` : ''}
        </div>
      </div>

      <!-- 可配置组件 -->
      <div style="margin-bottom:16px">
        <div style="font-size:13px;font-weight:600;color:var(--text-0);margin-bottom:10px;padding-bottom:6px;border-bottom:1px solid var(--border)">模型组件</div>
        <div style="display:flex;gap:12px;flex-wrap:wrap">
          ${editableImageHtml}
          <div class="form-group" style="flex:1;min-width:200px">
            <label>Video 组件 <span style="color:var(--red)">*</span></label>
            <select id="sasm-video" style="width:100%">${videoOptions}</select>
          </div>
        </div>
      </div>

      <!-- 候选数量 -->
      <div style="margin-bottom:16px">
        <div style="font-size:13px;font-weight:600;color:var(--text-0);margin-bottom:10px;padding-bottom:6px;border-bottom:1px solid var(--border)">候选数量</div>
        <div style="display:flex;gap:16px;flex-wrap:wrap">
          ${isLlmOnly ? `<div class="form-group" style="flex:1;min-width:120px">
            <label style="font-size:12px">首尾帧</label>
            <input type="number" id="sasm-frame-cand" min="1" max="10" value="1">
          </div>` : '<input type="hidden" id="sasm-frame-cand" value="1">'}
          <div class="form-group" style="flex:1;min-width:120px">
            <label style="font-size:12px">分镜视频</label>
            <input type="number" id="sasm-video-cand" min="1" max="10" value="1">
          </div>
        </div>
      </div>

      <!-- 选择模式 -->
      <div style="margin-bottom:16px">
        <div style="font-size:13px;font-weight:600;color:var(--text-0);margin-bottom:10px;padding-bottom:6px;border-bottom:1px solid var(--border)">候选选择模式</div>
        <div style="display:flex;flex-direction:column;gap:6px">
          <label class="checkbox-item" style="padding:0"><input type="radio" name="sasm-sel-mode" value="manual" checked onchange="onSasmModeChange()"> <span>自动选择 candidate_0</span></label>
          <label class="checkbox-item" style="padding:0"><input type="radio" name="sasm-sel-mode" value="random" onchange="onSasmModeChange()"> <span>随机选择</span></label>
          <label class="checkbox-item" style="padding:0"><input type="radio" name="sasm-sel-mode" value="auto_fixed" onchange="onSasmModeChange()"> <span>AutoJudger 固定选优</span></label>
          <label class="checkbox-item" style="padding:0"><input type="radio" name="sasm-sel-mode" value="auto_adaptive" onchange="onSasmModeChange()"> <span>AutoJudger 自适应迭代</span></label>
        </div>
        <div style="font-size:11px;color:var(--orange,#e8a44a);margin-top:6px;padding:6px 10px;background:rgba(232,164,74,.08);border-radius:6px;border:1px solid rgba(232,164,74,.2)">
          ⚠ HITL 模式不支持共享子任务（需要从角色生成阶段开始）
        </div>
        <div id="sasm-judger-config" style="display:none;margin-top:10px;padding:10px 12px;border-radius:6px;background:rgba(88,166,255,.06);border:1px solid rgba(88,166,255,.18)">
          <div style="font-size:12px;font-weight:500;color:var(--text-0);margin-bottom:8px">AutoJudger 配置</div>
          <div style="display:flex;gap:12px;flex-wrap:wrap;align-items:center">
            <label style="font-size:12px;color:var(--text-1)">Judger VLM:
              <select id="sasm-judger" style="margin-left:4px;padding:3px 6px;font-size:12px;background:var(--bg-1);color:var(--text-0);border:1px solid var(--border);border-radius:4px">
                ${(components.judger || []).map(f => { const tip = getApiTooltip('judger', f); const sel = f.includes('gemini_3_flash') ? ' selected' : ''; return `<option value="${f}"${sel} ${tip ? `title="${esc(tip)}"` : ''}>${stem(f)}</option>`; }).join('')}
              </select>
            </label>
            <label id="sasm-lbl-threshold" style="font-size:12px;color:var(--text-1);display:none">分数阈值:
              <input type="number" id="sasm-threshold" value="7" min="1" max="10" style="width:50px;padding:3px 6px;font-size:12px;background:var(--bg-1);color:var(--text-0);border:1px solid var(--border);border-radius:4px">
            </label>
<label id="sasm-lbl-iterations" style="font-size:12px;color:var(--text-1);display:none">全局最大迭代数:
              <input type="number" id="sasm-iterations" value="3" min="1" max="10" style="width:50px;padding:3px 6px;font-size:12px;background:var(--bg-1);color:var(--text-0);border:1px solid var(--border);border-radius:4px">
            </label>
          </div>
          <div id="sasm-lbl-stage-iterations" style="display:none;margin-top:8px;padding:8px 10px;border-radius:4px;background:rgba(163,113,247,.06);border:1px solid rgba(163,113,247,.15)">
            <div style="font-size:11px;font-weight:500;color:var(--text-1);margin-bottom:6px">各环节迭代上限（留空则使用全局值）</div>
            <div style="display:flex;gap:12px;flex-wrap:wrap;align-items:center">
              <label style="font-size:12px;color:var(--text-1)">肖像:
                <input type="number" id="sasm-portrait-iterations" placeholder="全局" min="1" max="10" style="width:50px;padding:3px 6px;font-size:12px;background:var(--bg-1);color:var(--text-0);border:1px solid var(--border);border-radius:4px">
              </label>
              <label style="font-size:12px;color:var(--text-1)">帧图:
                <input type="number" id="sasm-frame-iterations" placeholder="全局" min="1" max="10" style="width:50px;padding:3px 6px;font-size:12px;background:var(--bg-1);color:var(--text-0);border:1px solid var(--border);border-radius:4px">
              </label>
              <label style="font-size:12px;color:var(--text-1)">视频:
                <input type="number" id="sasm-video-iterations" placeholder="全局" min="1" max="10" style="width:50px;padding:3px 6px;font-size:12px;background:var(--bg-1);color:var(--text-0);border:1px solid var(--border);border-radius:4px">
              </label>
            </div>
          </div>
        </div>
      </div>

      <!-- 其他选项 -->
      <div style="margin-bottom:20px">
        <div style="font-size:13px;font-weight:600;color:var(--text-0);margin-bottom:10px;padding-bottom:6px;border-bottom:1px solid var(--border)">其他选项</div>
        <div style="display:flex;flex-direction:column;gap:8px">
          <label class="checkbox-item" style="padding:0"><input type="checkbox" id="sasm-adaptive-duration" checked> <span>自适应时长</span></label>
          <label class="checkbox-item" style="padding:0"><input type="checkbox" id="sasm-duration-aware-storyboard" checked> <span>视频时长感知分镜</span></label>
          <label class="checkbox-item" style="padding:0"><input type="checkbox" id="sasm-export"> <span>上传到对象存储（生成 final_report.json）</span></label>
          <div class="form-group" style="margin:0">
            <label style="font-size:12px">截止阶段（可选）</label>
            <select id="sasm-stop" style="max-width:280px">
              <option value="">完整流程</option>
              <option value="llm_text">剧本分析后停止（不跑肖像）</option>
              <option value="characters">角色肖像后停止</option>
              <option value="frames">分镜帧图后停止</option>
              <option value="videos">分镜视频后停止</option>
            </select>
          </div>
        </div>
      </div>

      <div style="display:flex;gap:10px;justify-content:flex-end">
        <button class="btn" onclick="document.getElementById('_sasm-overlay').remove()">取消</button>
        <button class="btn btn-primary" id="sasm-submit-btn" onclick="submitSharedSubtask('${taskId}')">提交子任务</button>
      </div>
    </div>`;

  document.body.appendChild(overlay);
  overlay.addEventListener('click', e => { if (e.target === overlay) overlay.remove(); });

  // Populate reuse source subtask dropdown
  const completedSubs = (state.currentSubtasks || []).filter(s => !s.is_shared && (s.state === 'success' || s.state === 'partial_success'));
  const reuseSection = document.getElementById('sasm-reuse-section');
  const reuseFromEl = document.getElementById('sasm-reuse-from');
  if (completedSubs.length > 0 && reuseSection && reuseFromEl) {
    reuseSection.style.display = '';
    completedSubs.forEach(s => {
      const opt = document.createElement('option');
      opt.value = s.name;
      opt.textContent = s.name;
      // Store completed_stage and image config as data attributes
      opt.dataset.completedStage = s.completed_stage || '';
      const cc = s.custom_config || {};
      opt.dataset.image = cc.image || '';
      reuseFromEl.appendChild(opt);
    });
  }

  // Store full image options HTML for reuse-mode unlock (hidden data attribute on overlay)
  const _allImageOptions = (components.image || []).map(f => { const tip = getApiTooltip('image', f); return `<option value="${f}" ${tip ? 'title="' + esc(tip) + '"' : ''}>${stem(f)}</option>`; }).join('');
  overlay.dataset.imageOptions = _allImageOptions;

  // Auto-generate subtask name based on selected components
  _sasmUpdateAutoName();
  const _sasmVideoEl = document.getElementById('sasm-video');
  const _sasmImageEl = document.getElementById('sasm-image');
  const _sasmScriptEl = document.getElementById('sasm-script-id');
  if (_sasmVideoEl) _sasmVideoEl.addEventListener('change', _sasmUpdateAutoName);
  if (_sasmImageEl) _sasmImageEl.addEventListener('change', _sasmUpdateAutoName);
  if (_sasmScriptEl) _sasmScriptEl.addEventListener('change', _sasmUpdateAutoName);
}

function _sasmUpdateAutoName() {
  const nameEl = document.getElementById('sasm-name');
  if (!nameEl) return;
  // Only auto-fill if user hasn't manually edited the name
  if (nameEl.dataset.userEdited === '1') return;

  const splitPoint = document.getElementById('sasm-split-point')?.value || 'llm';
  const lockedLlm = document.getElementById('sasm-locked-llm')?.value || '';
  const lockedImage = document.getElementById('sasm-locked-image')?.value || '';
  const imageVal = document.getElementById('sasm-image')?.value || '';
  const videoVal = document.getElementById('sasm-video')?.value || '';
  const scriptId = document.getElementById('sasm-script-id')?.value || '';

  // Determine image stem: use editable select if available, otherwise locked value
  const imageStem = imageVal ? stem(imageVal) : lockedImage;
  const videoStem = videoVal ? stem(videoVal) : '';
  const llmStem = lockedLlm;

  // Build name following the convention: {llm}-{image}-{video}__{script_id}
  let parts = [llmStem, imageStem, videoStem].filter(Boolean).join('-');
  let autoName = parts && scriptId ? `${parts}__${scriptId}` : parts || '';

  // Check for duplicates among existing subtasks and append suffix
  const existingSubs = (state.currentSubtasks || []).map(s => s.name);
  if (autoName && existingSubs.includes(autoName)) {
    let suffix = 2;
    while (existingSubs.includes(`${autoName}_v${suffix}`)) suffix++;
    autoName = `${autoName}_v${suffix}`;
  }

  nameEl.value = autoName;
}

// Track manual edits to the name field
document.addEventListener('input', e => {
  if (e.target && e.target.id === 'sasm-name') {
    e.target.dataset.userEdited = '1';
    // Reset if user clears the field
    if (!e.target.value.trim()) e.target.dataset.userEdited = '';
  }
});

// ── Reuse source subtask selection change handler ──
function onSasmReuseChange() {
  const reuseFromEl = document.getElementById('sasm-reuse-from');
  const reuseStageEl = document.getElementById('sasm-reuse-stage');
  if (!reuseFromEl || !reuseStageEl) return;

  const selectedVal = reuseFromEl.value;
  if (!selectedVal) {
    // User chose "no reuse" — disable stage selector and restore defaults
    reuseStageEl.disabled = true;
    reuseStageEl.value = 'characters';
    _sasmRestoreDefaultImageBehavior();
    _sasmUpdateAutoName();
    return;
  }

  // Enable stage selector
  reuseStageEl.disabled = false;

  // Determine available stages based on source subtask's completed_stage
  const selectedOpt = reuseFromEl.options[reuseFromEl.selectedIndex];
  const completedStage = selectedOpt?.dataset.completedStage || '';
  const stageOrder = ['characters', 'frames', 'videos', 'final'];
  // For success subtasks with empty completed_stage (legacy), assume all stages completed
  const completedIdx = completedStage ? stageOrder.indexOf(completedStage) : stageOrder.length - 1;

  // Enable/disable stage options based on what the source has completed
  const framesOpt = reuseStageEl.querySelector('option[value="frames"]');
  if (framesOpt) {
    // frames requires at least frames stage completed
    if (completedIdx >= 1) {
      framesOpt.disabled = false;
    } else {
      framesOpt.disabled = true;
      // If currently selected, fall back to characters
      if (reuseStageEl.value === 'frames') reuseStageEl.value = 'characters';
    }
  }

  // Apply stage-dependent component locking
  onSasmReuseStageChange();
}

// ── Reuse stage selection change handler ──
function onSasmReuseStageChange() {
  const reuseFromEl = document.getElementById('sasm-reuse-from');
  const reuseStageEl = document.getElementById('sasm-reuse-stage');
  if (!reuseFromEl || !reuseStageEl) return;

  const selectedVal = reuseFromEl.value;
  if (!selectedVal) return;

  const reuseStage = reuseStageEl.value;
  const selectedOpt = reuseFromEl.options[reuseFromEl.selectedIndex];
  const sourceImage = selectedOpt?.dataset.image || '';
  const splitPoint = document.getElementById('sasm-split-point')?.value || 'llm';
  const overlay = document.getElementById('_sasm-overlay');
  const allImageOptions = overlay?.dataset.imageOptions || '';

  if (reuseStage === 'llm_text') {
    // Reuse only LLM text artifacts: unlock Image component fully
    // (portraits + frames will both be regenerated by the new subtask)
    _sasmUnlockImageSelect(allImageOptions);
  } else if (reuseStage === 'characters') {
    // Reuse up to characters: unlock Image component for all split_points
    // because frames will be generated independently by the new subtask
    _sasmUnlockImageSelect(allImageOptions);
  } else if (reuseStage === 'frames') {
    // Reuse up to frames: lock Image to source subtask's value
    _sasmLockImageToValue(sourceImage);
  }

  _sasmUpdateAutoName();
}

// ── Helper: restore default Image behavior based on split_point ──
function _sasmRestoreDefaultImageBehavior() {
  const splitPoint = document.getElementById('sasm-split-point')?.value || 'llm';
  const isLlmOnly = splitPoint === 'llm';
  const overlay = document.getElementById('_sasm-overlay');
  const allImageOptions = overlay?.dataset.imageOptions || '';

  if (isLlmOnly) {
    // split_point=llm: Image should be an editable select
    _sasmUnlockImageSelect(allImageOptions);
  } else {
    // split_point=llm_image or all: Image should be locked (hidden input)
    const imageEl = document.getElementById('sasm-image');
    if (imageEl && imageEl.tagName === 'SELECT') {
      // Replace select with hidden input (restore to initial state)
      const wrapper = imageEl.closest('.form-group') || imageEl.parentElement;
      const hiddenInput = document.createElement('input');
      hiddenInput.type = 'hidden';
      hiddenInput.id = 'sasm-image';
      hiddenInput.value = '';
      if (wrapper && wrapper.querySelector('label')) {
        // Remove the entire form-group if it was dynamically created
        wrapper.replaceWith(hiddenInput);
      } else {
        imageEl.replaceWith(hiddenInput);
      }
    } else if (imageEl) {
      imageEl.value = '';
    }
  }
}

// ── Helper: unlock Image as editable select with all options ──
function _sasmUnlockImageSelect(allImageOptions) {
  const imageEl = document.getElementById('sasm-image');
  if (!imageEl) return;

  if (imageEl.tagName === 'SELECT') {
    // Already a select, just make sure it's enabled
    imageEl.disabled = false;
    return;
  }

  // Replace hidden input with a visible select
  const formGroup = document.createElement('div');
  formGroup.className = 'form-group';
  formGroup.style.cssText = 'flex:1;min-width:200px';
  formGroup.innerHTML = `<label>Image 组件</label><select id="sasm-image">${allImageOptions}</select>`;
  imageEl.replaceWith(formGroup);

  // Bind change event for auto-naming
  const newSelect = document.getElementById('sasm-image');
  if (newSelect) newSelect.addEventListener('change', _sasmUpdateAutoName);
}

// ── Helper: lock Image to a specific value (read-only display) ──
function _sasmLockImageToValue(imageFile) {
  const imageEl = document.getElementById('sasm-image');
  if (!imageEl) return;

  const imageStemVal = imageFile ? stem(imageFile) : '—';

  if (imageEl.tagName === 'SELECT') {
    // Replace select with locked display + hidden input
    const wrapper = imageEl.closest('.form-group') || imageEl.parentElement;
    const lockedHtml = document.createElement('div');
    lockedHtml.className = 'form-group';
    lockedHtml.style.cssText = 'flex:1;min-width:200px';
    lockedHtml.innerHTML = `<label>Image 组件 <span style="font-size:11px;color:var(--purple)">（继承自源子任务）</span></label>
      <div style="padding:7px 10px;background:var(--bg-0);border:1px solid var(--border);border-radius:6px;font-size:13px;color:var(--text-2)">${esc(imageStemVal)}</div>
      <input type="hidden" id="sasm-image" value="${esc(imageFile)}">`;
    if (wrapper && wrapper.className === 'form-group') {
      wrapper.replaceWith(lockedHtml);
    } else {
      imageEl.replaceWith(lockedHtml);
    }
  } else {
    // Already a hidden input — add locked display before it
    imageEl.value = imageFile;
    const parent = imageEl.parentElement;
    if (parent && !parent.querySelector('.form-group label')) {
      const lockedHtml = document.createElement('div');
      lockedHtml.className = 'form-group';
      lockedHtml.style.cssText = 'flex:1;min-width:200px';
      lockedHtml.innerHTML = `<label>Image 组件 <span style="font-size:11px;color:var(--purple)">（继承自源子任务）</span></label>
        <div style="padding:7px 10px;background:var(--bg-0);border:1px solid var(--border);border-radius:6px;font-size:13px;color:var(--text-2)">${esc(imageStemVal)}</div>
        <input type="hidden" id="sasm-image" value="${esc(imageFile)}">`;
      imageEl.replaceWith(lockedHtml);
    }
  }
}

function onSasmModeChange() {
  const mode = document.querySelector('input[name="sasm-sel-mode"]:checked')?.value || 'manual';
  const isAuto = mode === 'auto_fixed' || mode === 'auto_adaptive';
  const judgerCfg = document.getElementById('sasm-judger-config');
  if (judgerCfg) judgerCfg.style.display = isAuto ? '' : 'none';
  const lblThreshold = document.getElementById('sasm-lbl-threshold');
  const lblIterations = document.getElementById('sasm-lbl-iterations');
  if (lblThreshold) lblThreshold.style.display = mode === 'auto_adaptive' ? '' : 'none';
  if (lblIterations) lblIterations.style.display = mode === 'auto_adaptive' ? '' : 'none';
  const sasmStageIter = document.getElementById('sasm-lbl-stage-iterations');
  if (sasmStageIter) sasmStageIter.style.display = mode === 'auto_adaptive' ? '' : 'none';
}

async function submitSharedSubtask(taskId) {
  const name = document.getElementById('sasm-name')?.value.trim();
  if (!name) { toast('请输入子任务名称', 'error'); return; }

  const scriptId = document.getElementById('sasm-script-id')?.value;
  if (!scriptId) { toast('请选择剧本', 'error'); return; }

  const video = document.getElementById('sasm-video')?.value;
  if (!video) { toast('请选择 Video 组件', 'error'); return; }

  const mode = document.querySelector('input[name="sasm-sel-mode"]:checked')?.value || 'manual';
  const body = {
    subtask_name: name,
    script_id: scriptId,
    video,
    image: document.getElementById('sasm-image')?.value || null,
    frame_candidate_count: parseInt(document.getElementById('sasm-frame-cand')?.value) || 1,
    video_candidate_count: parseInt(document.getElementById('sasm-video-cand')?.value) || 1,
    selection_mode: mode,
    adaptive_duration: document.getElementById('sasm-adaptive-duration')?.checked || false,
    duration_aware_storyboard: document.getElementById('sasm-duration-aware-storyboard')?.checked || false,
    export: document.getElementById('sasm-export')?.checked || false,
    stop_after_stage: document.getElementById('sasm-stop')?.value || null,
  };

  // Add reuse parameters if user selected a source subtask
  const reuseFrom = document.getElementById('sasm-reuse-from')?.value || '';
  const reuseStage = document.getElementById('sasm-reuse-stage')?.value || '';
  if (reuseFrom) {
    // Validate: stop_after_stage must not be earlier than or equal to reuse_stage
    const stageOrder = ['characters', 'frames', 'videos'];
    const reuseIdx = stageOrder.indexOf(reuseStage);
    const stopStage = body.stop_after_stage;
    if (stopStage) {
      const stopIdx = stageOrder.indexOf(stopStage);
      if (stopIdx >= 0 && reuseIdx >= 0 && stopIdx <= reuseIdx) {
        toast(`截止阶段「${stopStage}」不能早于或等于复用截止环节「${reuseStage}」`, 'error');
        return;
      }
    }
    body.reuse_from = reuseFrom;
    body.reuse_stage = reuseStage;
  }

  if (mode === 'auto_fixed' || mode === 'auto_adaptive') {
    body.judger = document.getElementById('sasm-judger')?.value || null;
    if (mode === 'auto_adaptive') {
      body.judger_score_threshold = parseInt(document.getElementById('sasm-threshold')?.value) || 7;
      body.max_judger_iterations = parseInt(document.getElementById('sasm-iterations')?.value) || 3;
      const spi = document.getElementById('sasm-portrait-iterations')?.value;
      const sfi = document.getElementById('sasm-frame-iterations')?.value;
      const svi = document.getElementById('sasm-video-iterations')?.value;
      if (spi) body.max_portrait_iterations = parseInt(spi);
      if (sfi) body.max_frame_iterations = parseInt(sfi);
      if (svi) body.max_video_iterations = parseInt(svi);
    }
  }

  const btn = document.getElementById('sasm-submit-btn');
  if (btn) { btn.disabled = true; btn.textContent = '提交中...'; }

  try {
    await api(`/api/tasks/${taskId}/add-subtask`, { method: 'POST', body: JSON.stringify(body) });
    toast(`子任务「${name}」已添加`, 'success');
    document.getElementById('_sasm-overlay')?.remove();
    loadDetail(taskId);
  } catch (e) {
    toast('添加失败: ' + e.message, 'error');
    if (btn) { btn.disabled = false; btn.textContent = '提交子任务'; }
  }
}

// ── Metrics dashboard loader ──

async function loadAllSubtaskMetrics(taskId) {
  const container = document.getElementById('metrics-dashboard-container');
  if (!container) return;
  const subtasks = state.currentSubtasks || [];
  if (subtasks.length === 0) {
    container.innerHTML = '<div style="padding:30px;text-align:center;color:var(--text-2)">暂无子任务</div>';
    return;
  }
  container.innerHTML = '<div style="padding:20px;text-align:center;color:var(--text-2)">加载中...</div>';

  // When there is only one subtask, expand it by default
  const autoExpand = subtasks.length === 1;

  let html = '';
  let hasAny = false;
  for (const sub of subtasks) {
    try {
      const data = await api(`/api/tasks/${taskId}/subtasks/${encodeURIComponent(sub.name)}/metrics`);
      const metrics = data.metrics;
      if (metrics) {
        hasAny = true;
        const panelId = `metrics-panel-${CSS.escape(sub.name)}`;
        // Compute quick summary for the collapsed header
        const stages = metrics.stages || {};
        const tokenUsage = metrics.token_usage || [];
        let stageSum = 0, totalTokens = 0;
        for (const [, sd] of Object.entries(stages)) stageSum += sd.elapsed_seconds || 0;
        const totalTime = metrics.pipeline_elapsed_seconds || stageSum;
        for (const u of tokenUsage) totalTokens += u.total_tokens || 0;
        const summaryText = `${formatElapsedLong(totalTime)} · ${formatTokenCount(totalTokens)} tokens · ${tokenUsage.length} calls`;

        html += `<div class="metrics-collapsible-section" style="margin-bottom:12px;border:1px solid var(--border);border-radius:8px;overflow:hidden">
          <div class="metrics-collapsible-header" style="display:flex;align-items:center;justify-content:space-between;padding:10px 14px;cursor:pointer;background:var(--bg-2);user-select:none"
               onclick="toggleMetricsPanel('${panelId}', this)">
            <div style="display:flex;align-items:center;gap:8px">
              <span class="metrics-collapse-arrow" style="transition:transform .2s;display:inline-block;${autoExpand ? 'transform:rotate(90deg)' : ''}">▶</span>
              <span style="font-size:14px;font-weight:600;color:var(--text-1)">📊 ${esc(sub.name)}</span>
            </div>
            <span style="font-size:12px;color:var(--text-3)">${summaryText}</span>
          </div>
          <div id="${panelId}" style="display:${autoExpand ? 'block' : 'none'};padding:8px 12px">
            ${renderMetricsDashboard(metrics, sub.name)}
          </div>
        </div>`;
      }
    } catch (e) {
      // skip subtasks without metrics
    }
  }
  container.innerHTML = hasAny ? html : '<div style="padding:30px;text-align:center;color:var(--text-2)">暂无指标数据（任务尚未运行或未产生LLM调用）</div>';
}

/** Toggle a collapsible metrics panel */
function toggleMetricsPanel(panelId, headerEl) {
  const panel = document.getElementById(panelId);
  if (!panel) return;
  const arrow = headerEl.querySelector('.metrics-collapse-arrow');
  if (panel.style.display === 'none') {
    panel.style.display = 'block';
    if (arrow) arrow.style.transform = 'rotate(90deg)';
  } else {
    panel.style.display = 'none';
    if (arrow) arrow.style.transform = '';
  }
}



// ─── Multi-episode series — Tab probing & loading ─────────────────────

/** Probe the recap and inherit endpoints; reveal Tabs only if non-404. */
async function _probeMultiEpisodeTabs(taskId) {
  try {
    const recapData = await window.recapTab.probe(taskId);
    if (recapData) {
      const btn = document.getElementById("tab-btn-recap");
      if (btn) btn.style.display = "";
      // If recap Tab is the currently-active tab (e.g. user navigated back), load it.
      if (state.activeDetailTab === "tab-recap") loadRecapTab(taskId);
    }
  } catch (_) {}
  try {
    const inheritData = await window.inheritedAssetsTab.probe(taskId);
    if (inheritData) {
      const btn = document.getElementById("tab-btn-inherit");
      if (btn) btn.style.display = "";
      if (state.activeDetailTab === "tab-inherit") loadInheritTab(taskId);
    }
  } catch (_) {}
}

async function loadRecapTab(taskId) {
  const panel = document.getElementById("tab-recap");
  if (!panel) return;
  const data = await window.recapTab.probe(taskId);
  panel.innerHTML = window.recapTab.render(taskId, data);
}

async function loadInheritTab(taskId) {
  const panel = document.getElementById("tab-inherit");
  if (!panel) return;
  const data = await window.inheritedAssetsTab.probe(taskId);
  panel.innerHTML = window.inheritedAssetsTab.render(taskId, data);
}

// Public hooks used by recap_tab.js / inherited_assets_tab.js after mutations
window.refreshDetailRecapTab = loadRecapTab;
window.refreshDetailInheritTab = loadInheritTab;

