function _rerenderWithScroll(renderFn) {
  const scrollY = window.scrollY;
  renderFn();
  window.scrollTo(0, scrollY);
}

async function _refreshTaskList() {
  // 必须复用 _tasksEndpoint()（含 ?group= / ?group_parent=），否则会丢失当前分组筛选，
  // 续跑/重跑后列表会变成「全部任务」，混进其它分组正在运行的任务（见 #任务列表筛选丢失）。
  const endpoint = typeof _tasksEndpoint === 'function' ? _tasksEndpoint() : '/api/tasks';
  const scrollY = window.scrollY;
  state.tasks = await api(endpoint);
  renderTasks();
  if (state.tasks.some(t => t.status === 'running')) {
    clearInterval(state.refreshTimer);
    state.refreshTimer = setInterval(async () => {
      const sy = window.scrollY;
      state.tasks = await api(endpoint);
      renderTasks();
      window.scrollTo(0, sy);
    }, 5000);
  }
  window.scrollTo(0, scrollY);
}

async function refreshSubLog(taskId, subName, containerId) {
  try {
    const data = await api(`/api/tasks/${taskId}/subtasks/${encodeURIComponent(subName)}/log?tail=300`);
    const el = document.getElementById(containerId);
    if (!el) return;
    const newText = data.log || '(暂无日志)';
    if (el.textContent === newText) return;
    const wasAtBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 40;
    const prevScroll = el.scrollTop;
    el.textContent = newText;
    if (wasAtBottom) {
      el.scrollTop = el.scrollHeight;
    } else {
      el.scrollTop = prevScroll;
    }
  } catch (e) { /* silent */ }
}

async function refreshApiCalls(taskId, subName, containerId) {
  try {
    const data = await api(`/api/tasks/${taskId}/subtasks/${encodeURIComponent(subName)}/api-calls?tail=500`);
    const el = document.getElementById(containerId);
    if (!el) return;
    el.innerHTML = _renderApiCallsView(data, taskId, subName, containerId);
  } catch (e) {
    const el = document.getElementById(containerId);
    if (el) el.innerHTML = `<div class="empty" style="padding:20px;color:var(--red)">加载 api_call.log 失败: ${esc(e.message || String(e))}</div>`;
  }
}

function _apiTypeBadge(t) {
  const map = { llm: '#3b82f6', image: '#a78bfa', video: '#f59e0b' };
  const color = map[t] || '#6b7280';
  return `<span style="display:inline-block;padding:1px 8px;border-radius:10px;background:${color};color:#fff;font-size:11px;font-weight:600">${esc(t || '?')}</span>`;
}

function _statusBadge(s) {
  if (s === 'success') return '<span style="color:#16a34a;font-weight:600">✓ success</span>';
  if (s === 'failed') return '<span style="color:#dc2626;font-weight:600">✗ failed</span>';
  return `<span style="color:var(--text-2)">${esc(s || '?')}</span>`;
}

function _apiCallInputSummary(r) {
  const inp = r.input || {};
  if (r.api_type === 'llm') {
    const q = inp.question || '';
    return esc((q + '').slice(0, 100) + ((q + '').length > 100 ? '…' : ''));
  }
  const p = inp.prompt_arg0 || inp.prompt || '';
  return esc((p + '').slice(0, 100) + ((p + '').length > 100 ? '…' : ''));
}

function _apiCallOutputSummary(r) {
  if (r.error) {
    const e = r.error + '';
    return `<span style="color:#dc2626">${esc(e.slice(0, 120) + (e.length > 120 ? '…' : ''))}</span>`;
  }
  const o = r.output || {};
  if (r.api_type === 'llm') {
    const resp = (o.response || '') + '';
    return esc(resp.slice(0, 100) + (resp.length > 100 ? '…' : ''));
  }
  if (o.url) return `<a href="${esc(o.url)}" target="_blank" style="font-size:11px">${esc(o.url.slice(0, 80))}${o.url.length > 80 ? '…' : ''}</a>`;
  if (o.b64_len != null) return `<span style="color:var(--text-2)">b64 ${o.b64_len} chars</span>`;
  return '<span style="color:var(--text-3)">—</span>';
}

function _renderApiCallsView(data, taskId, subName, containerId) {
  const stats = data.stats || {};
  const records = data.records || [];
  const byType = stats.by_type || {};
  const byStatus = stats.by_status || {};

  const header = `<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;gap:10px;flex-wrap:wrap">
    <div style="display:flex;gap:12px;flex-wrap:wrap;font-size:12px">
      <span><strong>总计</strong> ${stats.total || 0}</span>
      ${Object.entries(byType).map(([k, v]) => `<span>${_apiTypeBadge(k)} ${v}</span>`).join('')}
      <span style="color:#16a34a">✓ ${byStatus.success || 0}</span>
      <span style="color:#dc2626">✗ ${byStatus.failed || 0}</span>
      ${(stats.total || 0) > records.length ? `<span style="color:var(--text-3);font-size:11px">(仅展示最近 ${records.length})</span>` : ''}
    </div>
    <button class="btn btn-sm" onclick="refreshApiCalls('${taskId}','${esc(subName)}','${containerId}')">刷新</button>
  </div>`;

  if (!records.length) {
    return header + '<div class="empty" style="padding:20px">暂无 API 调用记录（子任务未启动或尚未产生任何 API 调用）</div>';
  }

  const rows = records.map((r, idx) => {
    const detailId = `${containerId}-detail-${idx}`;
    const fullJson = esc(JSON.stringify(r, null, 2));
    return `<tr class="api-call-row" style="cursor:pointer;border-bottom:1px solid var(--border)" onclick="(function(el){const d=document.getElementById('${detailId}');d.style.display=d.style.display==='none'?'table-row':'none';})(this)">
      <td style="padding:4px 8px;font-size:11px;color:var(--text-2);white-space:nowrap">${esc((r.ts || '').slice(11))}</td>
      <td style="padding:4px 8px">${_apiTypeBadge(r.api_type)}</td>
      <td style="padding:4px 8px;font-size:11px;max-width:220px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="${esc(r.model || '')}">${esc(r.model || '—')}</td>
      <td style="padding:4px 8px;font-size:11px;color:var(--text-2)">${esc(r.stage || '—')}${r.sub_key ? `<br><span style="font-size:10px;color:var(--text-3)">${esc(r.sub_key)}</span>` : ''}</td>
      <td style="padding:4px 8px;font-size:11px">${_statusBadge(r.status)}</td>
      <td style="padding:4px 8px;font-size:11px;color:var(--text-2);white-space:nowrap">${r.duration_ms != null ? Math.round(r.duration_ms) + 'ms' : '—'}</td>
      <td style="padding:4px 8px;font-size:11px;max-width:280px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${_apiCallInputSummary(r)}</td>
      <td style="padding:4px 8px;font-size:11px;max-width:320px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${_apiCallOutputSummary(r)}</td>
    </tr>
    <tr id="${detailId}" style="display:none;background:var(--bg-1)">
      <td colspan="8" style="padding:8px 14px">
        <pre style="margin:0;font-size:11px;max-height:400px;overflow:auto;white-space:pre-wrap;word-break:break-word">${fullJson}</pre>
      </td>
    </tr>`;
  }).join('');

  return header + `<div style="max-height:600px;overflow:auto;border:1px solid var(--border);border-radius:4px">
    <table style="width:100%;border-collapse:collapse;font-size:12px">
      <thead style="position:sticky;top:0;background:var(--bg-0);z-index:1">
        <tr style="border-bottom:2px solid var(--border)">
          <th style="padding:6px 8px;text-align:left;font-size:11px;color:var(--text-2)">时间</th>
          <th style="padding:6px 8px;text-align:left;font-size:11px;color:var(--text-2)">类型</th>
          <th style="padding:6px 8px;text-align:left;font-size:11px;color:var(--text-2)">模型</th>
          <th style="padding:6px 8px;text-align:left;font-size:11px;color:var(--text-2)">阶段</th>
          <th style="padding:6px 8px;text-align:left;font-size:11px;color:var(--text-2)">状态</th>
          <th style="padding:6px 8px;text-align:left;font-size:11px;color:var(--text-2)">耗时</th>
          <th style="padding:6px 8px;text-align:left;font-size:11px;color:var(--text-2)">输入</th>
          <th style="padding:6px 8px;text-align:left;font-size:11px;color:var(--text-2)">输出/错误</th>
        </tr>
      </thead>
      <tbody>${rows}</tbody>
    </table>
  </div>
  <div style="font-size:11px;color:var(--text-3);margin-top:6px">点击任一行展开完整 JSON 记录（input / output / usage / error 全量）</div>`;
}

function refreshVisibleSubLogs(taskId) {
  document.querySelectorAll('.artifact-tab-panel.active[data-tab-key="sub_log"]').forEach(panel => {
    const logBox = panel.querySelector('.log-box');
    if (!logBox || !logBox.id) return;
    const containerId = logBox.id;
    const btn = panel.querySelector('.btn');
    if (!btn) return;
    const onclick = btn.getAttribute('onclick') || '';
    const m = onclick.match(/refreshSubLog\('([^']+)','([^']+)'/);
    if (m) refreshSubLog(m[1], m[2], containerId);
  });
}

// ═══════════════════════════════════════════════
// Actions
// ═══════════════════════════════════════════════
async function cancelTask(tid) {
  if (_guardViewOnly()) return;
  if (!confirm('确定要取消此任务？')) return;
  try {
    await api(`/api/tasks/${tid}/cancel`, { method: 'POST' });
    toast('任务已取消', 'info');
    if (state.currentTaskId === tid) loadDetail(tid);
    else await _refreshTaskList();
  } catch (e) { toast(e.message, 'error'); }
}

async function deleteTask(tid) {
  if (_guardViewOnly()) return;
  if (!confirm('确定要归档此任务？任务目录将移动到归档文件夹。')) return;
  try {
    await api(`/api/tasks/${tid}/archive`, { method: 'POST' });
    toast('任务已归档', 'success');
    state.tasks = state.tasks.filter(t => t.task_id !== tid);
    _rerenderWithScroll(() => renderTasks());
  } catch (e) { toast(e.message, 'error'); }
}

async function restoreTask(tid) {
  if (_guardViewOnly()) return;
  if (!confirm('确定要恢复此任务？')) return;
  try {
    await api(`/api/tasks/${tid}/restore`, { method: 'POST' });
    toast('任务已恢复', 'success');
    const scrollY = window.scrollY;
    const tasks = await api('/api/tasks/archived');
    renderArchivedTasks(tasks);
    window.scrollTo(0, scrollY);
  } catch (e) { toast(e.message, 'error'); }
}

async function softDeleteTask(tid) {
  if (_guardViewOnly()) return;
if (!confirm('确定要删除此任务？任务目录将移动到 delete任务 文件夹（可恢复）。')) return;
  try {
    await api(`/api/tasks/${tid}/soft-delete`, { method: 'POST' });
    toast('任务已删除', 'success');
    const currentView = document.querySelector('.nav-btn.active');
    const viewName = currentView ? currentView.dataset.view : 'tasks';
    if (state.currentTaskId === tid) {
      showView('tasks');
    } else if (viewName === 'favorites') {
      const scrollY = window.scrollY;
      const tasks = await api('/api/tasks/favorites');
      renderFavoriteTasks(tasks);
      window.scrollTo(0, scrollY);
    } else {
      state.tasks = state.tasks.filter(t => t.task_id !== tid);
      _rerenderWithScroll(() => renderTasks());
    }
  } catch (e) { toast(e.message, 'error'); }
}

async function permanentDeleteTask(tid) {
  if (_guardViewOnly()) return;
  if (!confirm('确定要永久删除此任务？此操作不可恢复，将删除所有任务数据和输出文件！')) return;
  try {
    await api(`/api/tasks/${tid}`, { method: 'DELETE' });
    toast('任务已永久删除', 'success');
    const scrollY = window.scrollY;
    const tasks = await api('/api/tasks/archived');
    renderArchivedTasks(tasks);
    window.scrollTo(0, scrollY);
  } catch (e) { toast(e.message, 'error'); }
}

async function toggleFavorite(tid) {
  if (_guardViewOnly()) return;
  try {
    const res = await api(`/api/tasks/${tid}/favorite`, { method: 'POST' });
    toast(res.favorited ? '已收藏' : '已取消收藏', 'info');
    const currentView = document.querySelector('.nav-btn.active');
    const viewName = currentView ? currentView.dataset.view : 'tasks';
    if (viewName === 'favorites') {
      const scrollY = window.scrollY;
      const tasks = await api('/api/tasks/favorites');
      renderFavoriteTasks(tasks);
      window.scrollTo(0, scrollY);
    } else {
      if (state.tasks) {
        const t = state.tasks.find(x => x.task_id === tid);
        if (t) t.favorited = res.favorited;
      }
      _updateFavoriteButton(tid, res.favorited);
    }
  } catch (e) { toast(e.message, 'error'); }
}

function _updateFavoriteButton(tid, favorited) {
  const btns = document.querySelectorAll(`button[onclick="toggleFavorite('${tid}')"]`);
  btns.forEach(btn => {
    btn.textContent = favorited ? '\u2605' : '\u2606';
    btn.style.color = favorited ? '#f5a623' : '';
    btn.style.borderColor = favorited ? '#f5a623' : '';
    btn.setAttribute('data-tip', favorited ? '取消收藏' : '收藏此任务');
  });
}

async function rerunTask(tid) {
  if (_guardViewOnly()) return;
  if (!confirm('确定要原地重跑此任务？将清空所有中间产物后重新执行。')) return;
  try {
    await api(`/api/tasks/${tid}/rerun`, { method: 'POST' });
    toast('任务已开始重跑', 'success');
    if (state.currentTaskId === tid) _schedulePostLaunchRefresh(tid);
    else await _refreshTaskList();
  } catch (e) { toast('重跑失败: ' + e.message, 'error'); }
}

async function rerunFromShared(tid) {
  if (_guardViewOnly()) return;
  if (!confirm('确定从共享阶段重跑？将保留共享阶段产物（角色、分镜、帧图等），仅删除分支目录并重新执行后续流程。')) return;
  try {
    await api(`/api/tasks/${tid}/rerun-from-shared`, { method: 'POST' });
    toast('已从共享阶段开始重跑', 'success');
    if (state.currentTaskId === tid) _schedulePostLaunchRefresh(tid);
    else await _refreshTaskList();
  } catch (e) { toast('从共享阶段重跑失败: ' + e.message, 'error'); }
}

async function resumeTask(tid) {
  if (_guardViewOnly()) return;
  let task;
  try { task = await api(`/api/tasks/${tid}`); } catch { task = {}; }
  const cfg = task.config || {};
  const sm = cfg.selection_mode || '';
  const isAutoJudger = sm === 'auto_fixed' || sm === 'auto_adaptive';
  const isError = task.status === 'error' || task.status === 'partial_error';

  if (cfg.human_in_loop && task.status === 'waiting_human' && task.hitl_next_stage_label) {
    if (!confirm(`当前 HITL 阶段已完成。确定推进到下一阶段「${task.hitl_next_stage_label}」？`)) return;
    try {
      await api(`/api/tasks/${tid}/resume`, { method: 'POST' });
      toast('任务已继续执行', 'success');
      if (state.currentTaskId === tid) _schedulePostLaunchRefresh(tid); else await _refreshTaskList();
    } catch (e) { toast('继续执行失败: ' + e.message, 'error'); }
    return;
  }

  if (isAutoJudger && isError) {
    _showJudgerResumeDialog(tid, cfg);
    return;
  }

  if (!confirm('确定要续跑当前这一个任务？将从上次断点处补跑失败/未完成的子任务，跳过已完成阶段（不影响同系列其它集/组合）。')) return;
  try {
    await api(`/api/tasks/${tid}/resume`, { method: 'POST' });
    toast('任务已继续执行', 'success');
    if (state.currentTaskId === tid) _schedulePostLaunchRefresh(tid); else await _refreshTaskList();
  } catch (e) { toast('继续执行失败: ' + e.message, 'error'); }
}

// 多集系列续跑：复用各组合已完成集、断点续跑失败/未完成集，并继续生成后续未生成的集。
async function resumeSeriesTask(seriesId) {
  if (!seriesId) return;
  if (!confirm('确定要续跑这个多集系列？\n\n将复用各模型组合已完成的集、断点续跑失败/未完成的集，并继续生成后续尚未生成的集。')) return;
  try {
    await api(`/api/series/${seriesId}/resume`, { method: 'POST' });
    toast('多集系列续跑已启动', 'success');
    await _refreshTaskList();
  } catch (e) { toast('系列续跑失败: ' + e.message, 'error'); }
}

async function resumeSeriesCombo(seriesId, combo) {
  if (!seriesId || !combo) return;
  if (!confirm('确定只续跑当前任务所属的模型组合？\n\n将断点续跑该组合失败/未完成的集，并继续生成后续尚未生成的集，不影响系列里其它组合。')) return;
  try {
    await api(`/api/series/${seriesId}/resume-combo`, { method: 'POST', body: JSON.stringify({ combo }) });
    toast('该模型组合续跑已启动', 'success');
    await _refreshTaskList();
  } catch (e) { toast('组合续跑失败: ' + e.message, 'error'); }
}

// 续跑整条全流程对比：复用已完成段、续跑未完成段、补建后续段（①LLM→②图像→③视频 自动接力）。
async function resumeFullPipelineProbe(probeId) {
  if (!probeId) return;
  if (!confirm('确定要续跑整条全流程对比？\n\n将复用已完成的段（①LLM / ②图像 / ③视频），断点续跑未完成的段，并自动接力补建尚未创建的后续段。')) return;
  try {
    await api(`/api/full-probes/${probeId}/resume`, { method: 'POST' });
    toast('全流程对比续跑已启动', 'success');
    await _refreshTaskList();
  } catch (e) { toast('全流程续跑失败: ' + e.message, 'error'); }
}

// 重新生成：合并「原地重跑」与「从共享阶段重跑」。弹窗选择从哪个阶段起重做
// （保留该阶段之前的产物）。阶段档位按生成范式区分——multiref2v / smartref2v
// 无分镜帧阶段，故不展示「分镜帧」档。
async function regenerateTask(tid) {
  if (_guardViewOnly && _guardViewOnly()) return;
  let cfg = {};
  try { const t = await api(`/api/tasks/${tid}`); cfg = t.config || {}; } catch { /* 用默认档位 */ }

  const skipFrames = !!(cfg.multiref_enabled || cfg.smartref_enabled);
  const stages = [
    { id: 'videos', label: '仅重做视频', desc: '保留角色图' + (skipFrames ? '与元素参考图' : '与分镜帧') + '，仅重新生成视频（最快）' },
  ];
  if (!skipFrames) {
    stages.unshift({ id: 'frames', label: '重做分镜帧及之后', desc: '保留角色图，重做首尾帧 / 宫格图，再重做视频' });
  }
  stages.unshift({ id: 'characters', label: skipFrames ? '重做角色 + 元素参考图及之后' : '重做角色图及之后', desc: '保留剧本分析文本，重做' + (skipFrames ? '角色立绘 / 元素参考图' : '角色立绘') + '及后续阶段' });
  stages.unshift({ id: 'llm_text', label: '全部重做（含剧本分析）', desc: '清空所有产物，从剧本分析从头重跑（最彻底、最耗时）' });

  const optionsHtml = stages.map((s, i) =>
    `<option value="${s.id}" ${i === stages.length - 1 ? 'selected' : ''}>${s.label}</option>`
  ).join('');
  const descMap = JSON.stringify(Object.fromEntries(stages.map(s => [s.id, s.desc])));

  const overlay = document.createElement('div');
  overlay.id = '_regen-overlay';
  overlay.style.cssText = 'position:fixed;inset:0;background:rgba(0,0,0,.55);display:flex;align-items:center;justify-content:center;z-index:9999';
  overlay.innerHTML = `
    <div style="background:var(--bg-1);border:1px solid var(--border);border-radius:12px;padding:24px;min-width:420px;max-width:500px;box-shadow:0 8px 32px rgba(0,0,0,.3)">
      <div style="font-size:16px;font-weight:600;color:var(--text-0);margin-bottom:14px">重新生成 — 选择起始阶段</div>
      <div style="font-size:13px;color:var(--text-2);margin-bottom:14px;line-height:1.6">
        将<strong style="color:var(--text-1)">保留所选阶段之前</strong>已生成的产物，<strong style="color:var(--text-1)">删除该阶段及之后</strong>的产物并重跑。
      </div>
      <div style="margin-bottom:12px">
        <select id="_regen-stage-sel" style="width:100%;padding:8px 10px;font-size:13px;background:var(--bg-0);color:var(--text-0);border:1px solid var(--border);border-radius:6px">
          ${optionsHtml}
        </select>
        <div id="_regen-desc" style="font-size:12px;color:var(--text-2);margin-top:8px;line-height:1.5"></div>
      </div>
      <div style="display:flex;gap:10px;justify-content:flex-end">
        <button class="btn" id="_regen-cancel-btn" style="padding:8px 18px">取消</button>
        <button class="btn btn-danger" id="_regen-confirm-btn" style="padding:8px 18px">开始重新生成</button>
      </div>
    </div>`;
  document.body.appendChild(overlay);

  const _descs = JSON.parse(descMap);
  const selEl = overlay.querySelector('#_regen-stage-sel');
  const descEl = overlay.querySelector('#_regen-desc');
  const _syncDesc = () => { descEl.textContent = _descs[selEl.value] || ''; };
  selEl.onchange = _syncDesc; _syncDesc();

  overlay.querySelector('#_regen-cancel-btn').onclick = () => overlay.remove();
  overlay.addEventListener('click', e => { if (e.target === overlay) overlay.remove(); });
  overlay.querySelector('#_regen-confirm-btn').onclick = async () => {
    const fromStage = selEl.value;
    overlay.remove();
    try {
      await api(`/api/tasks/${tid}/regenerate`, { method: 'POST', body: JSON.stringify({ from_stage: fromStage }) });
      toast('重新生成已启动', 'success');
      if (state.currentTaskId === tid) _schedulePostLaunchRefresh(tid); else await _refreshTaskList();
    } catch (e) { toast('重新生成失败: ' + e.message, 'error'); }
  };
}

async function _showJudgerResumeDialog(tid, cfg) {
  let judgerOptions = [];
  try {
    const comp = await api('/api/components');
    if (comp.api_info) { state.compApiInfo = comp.api_info; delete comp.api_info; }
    judgerOptions = comp.judger || [];
  } catch { judgerOptions = ['gemini_3_flash.yaml', 'gemini_3_1_pro.yaml', 'gpt_5_5.yaml', 'claude_opus_4_8.yaml']; }

  const currentJudger = cfg.judger || 'gemini_3_flash.yaml';
  const optionsHtml = judgerOptions.map(j => {
    const sel = j === currentJudger ? 'selected' : '';
    const label = j.replace(/\.yaml$/, '').replace(/_/g, ' ');
    return `<option value="${j}" ${sel}>${label}${j === currentJudger ? ' (当前)' : ''}</option>`;
  }).join('');

  const overlay = document.createElement('div');
  overlay.id = '_judger-resume-overlay';
  overlay.style.cssText = 'position:fixed;inset:0;background:rgba(0,0,0,.55);display:flex;align-items:center;justify-content:center;z-index:9999';
  overlay.innerHTML = `
    <div style="background:var(--bg-1);border:1px solid var(--border);border-radius:12px;padding:24px;min-width:380px;max-width:460px;box-shadow:0 8px 32px rgba(0,0,0,.3)">
      <div style="font-size:16px;font-weight:600;color:var(--text-0);margin-bottom:16px">续跑任务 — 选择 Judger 模型</div>
      <div style="font-size:13px;color:var(--text-2);margin-bottom:12px;line-height:1.6">
        任务执行失败，续跑前可更换 Judger 模型。<br>新模型将用于后续未完成环节的评判。
      </div>
      <div style="margin-bottom:16px">
        <label style="font-size:13px;color:var(--text-1);display:block;margin-bottom:6px">Judger VLM 模型:</label>
        <select id="_resume-judger-sel" style="width:100%;padding:8px 10px;font-size:13px;background:var(--bg-0);color:var(--text-0);border:1px solid var(--border);border-radius:6px">
          ${optionsHtml}
        </select>
      </div>
      <div style="display:flex;gap:10px;justify-content:flex-end">
        <button class="btn" id="_resume-cancel-btn" style="padding:8px 18px">取消</button>
        <button class="btn btn-primary" id="_resume-confirm-btn" style="padding:8px 18px">继续执行</button>
      </div>
    </div>`;
  document.body.appendChild(overlay);

  overlay.querySelector('#_resume-cancel-btn').onclick = () => overlay.remove();
  overlay.addEventListener('click', e => { if (e.target === overlay) overlay.remove(); });

  overlay.querySelector('#_resume-confirm-btn').onclick = async () => {
    const newJudger = document.getElementById('_resume-judger-sel').value;
    const body = {};
    if (newJudger !== currentJudger) {
      body.judger = newJudger;
    }
    overlay.remove();
    try {
      await api(`/api/tasks/${tid}/resume`, { method: 'POST', body: JSON.stringify(body) });
      const changedMsg = body.judger ? ` (Judger 已切换为 ${newJudger.replace(/\.yaml$/, '')})` : '';
      toast('任务已继续执行' + changedMsg, 'success');
      if (state.currentTaskId === tid) _schedulePostLaunchRefresh(tid); else await _refreshTaskList();
    } catch (e) { toast('继续执行失败: ' + e.message, 'error'); }
  };
}

// 批量分组弹窗 —— overlay 模式照抄 _showJudgerResumeDialog
async function _showGroupAssignDialog(taskIds, { onSuccess } = {}) {
  let groupsData = { groups: [] };
  try {
    groupsData = await api('/api/groups');
  } catch { /* 继续使用空列表 */ }
  const existing = (groupsData.groups || []).map(g => g.name);

  const datalistId = '_group-assign-dl';
  const datalistHtml = existing.map(n => `<option value="${esc(n)}">`).join('');
  const chipsHtml = existing.length
    ? existing.map(n => `<span class="group-tag" style="cursor:pointer" data-name="${esc(n)}">#${esc(n)}</span>`).join(' ')
    : '<span style="color:var(--text-2);font-size:12px">暂无已有分组</span>';

  const n = taskIds.length;
  const overlay = document.createElement('div');
  overlay.id = '_group-assign-overlay';
  overlay.style.cssText = 'position:fixed;inset:0;background:rgba(0,0,0,.55);display:flex;align-items:center;justify-content:center;z-index:9999';
  overlay.innerHTML = `
    <div style="background:var(--bg-1);border:1px solid var(--border);border-radius:12px;padding:24px;min-width:420px;max-width:520px;box-shadow:0 8px 32px rgba(0,0,0,.3)">
      <div style="font-size:16px;font-weight:600;color:var(--text-0);margin-bottom:14px">批量分组 · ${n} 个任务</div>
      <div style="font-size:13px;color:var(--text-2);margin-bottom:10px;line-height:1.5">
        输入分组名，被选中的任务将加入该分组；已在其他分组的任务会被迁移。
      </div>
      <div style="margin-bottom:12px">
        <label style="font-size:13px;color:var(--text-1);display:block;margin-bottom:6px">分组名称（1–100 字符，禁止 / \\）</label>
        <input id="_group-assign-input" list="${datalistId}" autocomplete="off" maxlength="100"
               style="width:100%;padding:8px 10px;font-size:13px;background:var(--bg-0);color:var(--text-0);border:1px solid var(--border);border-radius:6px"
               placeholder="例如：project-alpha">
        <datalist id="${datalistId}">${datalistHtml}</datalist>
      </div>
      <div style="margin-bottom:14px">
        <div style="font-size:12px;color:var(--text-2);margin-bottom:6px">已有分组（点击填入）：</div>
        <div id="_group-assign-chips" style="display:flex;flex-wrap:wrap;gap:6px">${chipsHtml}</div>
      </div>
      <div id="_group-assign-err" style="min-height:16px;font-size:12px;color:var(--red);margin-bottom:10px"></div>
      <div style="display:flex;gap:10px;justify-content:space-between;align-items:center">
        <button class="btn btn-danger" id="_group-assign-remove-btn" style="padding:8px 14px" title="把选中的任务从所在分组移除">从分组中移除</button>
        <div style="display:flex;gap:10px">
          <button class="btn" id="_group-assign-cancel-btn" style="padding:8px 18px">取消</button>
          <button class="btn btn-primary" id="_group-assign-confirm-btn" style="padding:8px 18px">确定</button>
        </div>
      </div>
    </div>`;
  document.body.appendChild(overlay);
  const inputEl = overlay.querySelector('#_group-assign-input');
  const errEl = overlay.querySelector('#_group-assign-err');
  setTimeout(() => inputEl.focus(), 50);

  // 点击 chip 填入输入框
  overlay.querySelectorAll('#_group-assign-chips .group-tag').forEach(chip => {
    chip.onclick = () => { inputEl.value = chip.dataset.name; inputEl.focus(); };
  });

  const close = () => overlay.remove();
  overlay.querySelector('#_group-assign-cancel-btn').onclick = close;
  overlay.addEventListener('click', e => { if (e.target === overlay) close(); });

  const validateName = (raw) => {
    const s = (raw || '').trim();
    if (!s) return { err: '分组名不能为空' };
    if (s.length > 100) return { err: '分组名不能超过 100 字符' };
    if (/[\x00-\x1f/\\]/.test(s)) return { err: '分组名含非法字符（禁止 / \\ 或控制字符）' };
    if (s === '__none__' || s === '__all__') return { err: `「${s}」是保留名称，不可用作分组名` };
    return { name: s };
  };

  const submit = async (groupName) => {
    errEl.textContent = '';
    try {
      const res = await api('/api/tasks/batch-assign-group', {
        method: 'POST',
        body: JSON.stringify({ task_ids: taskIds, group_name: groupName }),
      });
      close();
      toast(res.message || '已更新分组', 'success');
      if (typeof onSuccess === 'function') onSuccess(res);
    } catch (e) {
      errEl.textContent = '请求失败: ' + e.message;
    }
  };

  overlay.querySelector('#_group-assign-confirm-btn').onclick = () => {
    const v = validateName(inputEl.value);
    if (v.err) { errEl.textContent = v.err; return; }
    submit(v.name);
  };
  overlay.querySelector('#_group-assign-remove-btn').onclick = () => {
    submit(null);
  };
  inputEl.addEventListener('keydown', e => {
    if (e.key === 'Enter') {
      e.preventDefault();
      overlay.querySelector('#_group-assign-confirm-btn').click();
    } else if (e.key === 'Escape') {
      close();
    }
  });
}

// 启动子任务/续跑后主动等待后端状态切换为 running，然后触发详情刷新接管。
// 后端进程启动有 race 窗口（pipeline 进程还没写 state=running 时前端可能
// 读到 idle/pending），直接 loadDetail 只会看到旧状态，不自动开启定时刷新。
// 此函数在调用方完成 POST 后立刻调用，尽快把 UI 接到正常轮询轨道上。
function _schedulePostLaunchRefresh(tid) {
  if (!tid || state.currentTaskId !== tid) return;
  // 清理任何旧的 poller，防止多次点击累积
  if (state._launchPoller) {
    clearInterval(state._launchPoller);
    state._launchPoller = null;
  }
  // 先触发一次 loadDetail 渲染 UI（此时可能还是旧状态）
  loadDetail(tid);
  // 接着后台轮询，直到观察到 running 或超过 10 次尝试（~20 秒）
  const started = Date.now();
  const maxWaitMs = 20000;
  const pollInterval = 2000;
  const isDetailActive = () => {
    // 只有详情页激活时才触发 loadDetail，避免把用户从列表拉回详情页
    const view = document.getElementById('view-detail');
    return state.currentTaskId === tid && view && view.classList.contains('active');
  };
  state._launchPoller = setInterval(async () => {
    if (!isDetailActive()) {
      clearInterval(state._launchPoller);
      state._launchPoller = null;
      return;
    }
    try {
      const t = await api(`/api/tasks/${tid}`);
      const hasRunningSubTask = t && (t.status === 'running');
      // 已经由 loadDetail 的常规定时器接管，不需要继续
      if (state.refreshTimer && hasRunningSubTask) {
        clearInterval(state._launchPoller);
        state._launchPoller = null;
        return;
      }
      if (hasRunningSubTask) {
        // 状态已切换到 running，重建详情让主定时器接管
        clearInterval(state._launchPoller);
        state._launchPoller = null;
        if (isDetailActive()) loadDetail(tid);
        return;
      }
    } catch {}
    if (Date.now() - started > maxWaitMs) {
      clearInterval(state._launchPoller);
      state._launchPoller = null;
      // 超时仍未 running，再兜底刷一次 — 可能后端已完成（极短任务）或启动失败
      if (isDetailActive()) loadDetail(tid);
    }
  }, pollInterval);
}


async function subtaskResume(tid, sname) {
  if (_guardViewOnly()) return;
  if (!confirm(`确定要续跑子任务「${sname}」？将从断点处继续执行。`)) return;
  try {
    await api(`/api/tasks/${tid}/subtasks/${encodeURIComponent(sname)}/resume`, { method: 'POST' });
    toast('子任务续跑已启动', 'success');
    if (state.currentTaskId === tid) _schedulePostLaunchRefresh(tid);
    else await _refreshTaskList();
  } catch (e) { toast('子任务续跑失败: ' + e.message, 'error'); }
}

async function subtaskRerun(tid, sname) {
  if (_guardViewOnly()) return;
  if (!confirm(`确定要重跑子任务「${sname}」？\n将清空该子任务所有中间产物并从头执行。`)) return;
  try {
    await api(`/api/tasks/${tid}/subtasks/${encodeURIComponent(sname)}/rerun`, { method: 'POST' });
    toast('子任务重跑已启动', 'success');
    if (state.currentTaskId === tid) _schedulePostLaunchRefresh(tid);
    else await _refreshTaskList();
  } catch (e) { toast('子任务重跑失败: ' + e.message, 'error'); }
}

async function cancelSubtask(tid, sname) {
  if (_guardViewOnly()) return;
  if (!confirm(`确定要取消子任务「${sname}」的执行？\n该子任务将被停止，其他子任务不受影响。`)) return;
  try {
    await api(`/api/tasks/${tid}/subtasks/${encodeURIComponent(sname)}/cancel`, { method: 'POST' });
    toast('子任务已取消', 'info');
    if (state.currentTaskId === tid) loadDetail(tid);
    else await _refreshTaskList();
  } catch (e) { toast('取消子任务失败: ' + e.message, 'error'); }
}

async function clearSubtaskErrors(tid, sname) {
  try {
    const res = await api(`/api/tasks/${tid}/subtasks/${encodeURIComponent(sname)}/clear-errors`, { method: 'POST' });
    toast(res.message || '错误已清除', 'success');
    // Clear the error display immediately in the DOM
    const sid = sname.replace(/[^a-zA-Z0-9_-]/g, '_');
    const errEl = document.getElementById(`sub-api-errors-${sid}`);
    if (errEl) errEl.innerHTML = '';
  } catch (e) { toast('清除错误失败: ' + e.message, 'error'); }
}

async function cloneTaskConfig(tid) {
  if (_guardViewOnly()) return;
  try {
    const task = await api(`/api/tasks/${tid}`);
    state.prefillConfig = task.config;
    state.prefillConfig._source_task_id = tid;
    state.prefillConfig._source_task_name = task.task_name;

    // 同步把源任务的 inherited_assets.json (manifest) 带过来 — 这样新表单的
    // 「📺 继承历史任务资产」面板能预填上一集的继承设置：
    //   - 已勾选的源任务（source_tasks）
    //   - 角色的 carry / rename / static_features_override / regenerate_portrait 状态
    //   - 关键元素 / 参考图 / 全局 style 的继承选择
    //   - 上一集 (previous_episode) + auto_recap_enabled
    // 不带的话用户每次「复制配置并编辑」都要重新过一遍 LLM 推荐 + 手动勾选，
    // 「复用 / 重生成」标签也会丢失，「环境」(key_elements) 默认未勾选还会被
    // 当成新元素重新生图。404（源任务未配置继承）静默忽略即可。
    state.prefillInheritManifest = null;
    try {
      const inh = await api(`/api/tasks/${tid}/inherited-assets`);
      if (inh && inh.manifest) {
        state.prefillInheritManifest = inh.manifest;
      }
    } catch (_e) {
      // 404 means source task has no inheritance — that's the normal case, no toast.
    }

    showView('new');
  } catch (e) { toast('获取配置失败: ' + e.message, 'error'); }
}

function fillFormFromConfig(cfg) {
  document.getElementById('f-name').value = (cfg.task_name || '').replace(/\s*\((重跑|副本).*?\)\s*$/, '');
  document.getElementById('f-pipeline').value = cfg.pipeline_type || 'shared';
  onPipelineTypeChange();
  document.getElementById('f-style').value = cfg.style || '动漫风格';
  { const _le = document.getElementById('f-language'); if (_le) _le.value = cfg.language || ''; }
  // 风格预设跟随 style 文本回填（预设主导）：命中预设 → 选中该预设且风格描述
  // 只读；未命中 → 落「自定义…」并放开编辑。复用场景随后会被 _lockStyleLanguageToSource
  // 覆盖（锁定优先）。
  {
    const _pe = document.getElementById('f-style-preset');
    if (_pe && typeof _matchPresetIdForStyle === 'function') {
      _pe.value = _matchPresetIdForStyle(cfg.style || '');
    }
    if (typeof _applyStylePresetBinding === 'function') _applyStylePresetBinding();
  }
  document.getElementById('f-req').value = cfg.requirement || '';
  document.getElementById('f-parallel').value = cfg.parallel || 2;
  const sm = cfg.selection_mode || (cfg.human_in_loop ? 'hitl' : 'manual');
  document.querySelectorAll('input[name="selection-mode"]').forEach(r => { r.checked = r.value === sm; });
  onSelectionModeChange();
  if ((sm === 'auto_fixed' || sm === 'auto_adaptive') && cfg.judger) {
    setTimeout(() => {
      const jSel = document.getElementById('f-judger');
      for (const o of jSel.options) { if (o.value === cfg.judger) { o.selected = true; break; } }
    }, 500);
  }
  if (sm === 'auto_adaptive') {
    document.getElementById('f-judger-threshold').value = cfg.judger_score_threshold || 7;
    document.getElementById('f-judger-iterations').value = cfg.max_judger_iterations || 3;
    document.getElementById('f-judger-retry-candidates').value = cfg.judger_retry_candidates || 3;
    if (cfg.max_portrait_iterations) document.getElementById('f-portrait-iterations').value = cfg.max_portrait_iterations;
    if (cfg.max_frame_iterations) document.getElementById('f-frame-iterations').value = cfg.max_frame_iterations;
    if (cfg.max_video_iterations) document.getElementById('f-video-iterations').value = cfg.max_video_iterations;
  }
  document.getElementById('f-stop').value = cfg.stop_after_stage || '';
  onStopStageChange();
  document.getElementById('f-export').checked = !!cfg.export;
  document.getElementById('f-generate-report').checked = cfg.generate_report !== false;
  document.getElementById('f-keep-shared').checked = !!cfg.keep_shared;
  document.getElementById('f-adaptive-duration').checked = !!cfg.adaptive_duration;
  document.getElementById('f-char-cand').value = cfg.character_candidate_count || 1;
  document.getElementById('f-frame-cand').value = cfg.frame_candidate_count || 1;
  document.getElementById('f-video-cand').value = cfg.video_candidate_count || 1;

  ['llm', 'image', 'video'].forEach(group => {
    const selected = cfg[group] || [];
    document.querySelectorAll(`input[name="${group}"]`).forEach(cb => {
      cb.checked = selected.includes(cb.value);
    });
  });
  // 直接 .checked 赋值不会触发 change 事件，需要手动同步依赖视频勾选状态的 UI：
  //   - _updateVideoModelWarn()   →  视频模型告警 + duration-aware 同步
  //   - _updateGridVisibility()   →  「高级视频生成模式」block 的显隐
  // 这一步必须在还原 advanced-mode / grid-strategy radio **之前**执行，因为
  // _updateGridVisibility 内的兜底逻辑会在不支持的视频模型下把 advanced-mode 强制
  // 改回 standard，否则后续还原会被它覆盖。
  //
  // ⚠️ 在调用 _updateVideoModelWarn 之前必须先把 duration-aware 复选框上的
  // ff2vOnlyModel / dasAutoModel dataset 标记清空 — 这两个标记记录的是「上次
  // 同步时的模型类型」，用于判定是否需要触发「首次进入此类模型时的默认勾选/取消」。
  // 复用配置场景下，表单是被新 cfg 重置的，必须让这些"首次默认"规则按当前 cfg 的
  // 视频模型重新生效，否则上一次表单状态的 dataset 会让 _syncDurationAwareStoryboard
  // 误以为"已经在该模型下，用户已做过选择"而跳过自动勾选 → 复制带 seedance_2_5 /
  // wan_3_0 等长时长模型的配置时，hint 显示"已自动勾选"但复选框实际未勾选。
  const _daCbPre = document.getElementById('f-duration-aware-storyboard');
  if (_daCbPre) {
    _daCbPre.dataset.ff2vOnlyModel = '';
    _daCbPre.dataset.dasAutoModel = '';
  }
  if (typeof _updateVideoModelWarn === 'function') _updateVideoModelWarn();

  // 还原「高级视频生成模式」三选一 radio（standard / grid / multiref）。
  // payload 字段：composite_grid_enabled (bool) + multiref_enabled (bool) +
  // multi_panel_strategy ('grid2v' | 'keyframe2v')。两个 _enabled 互斥，都为 false 即 standard。
  const _advRadios = document.querySelectorAll('input[name="advanced-mode"]');
  if (_advRadios.length) {
    let advMode = 'standard';
    if (cfg.multiref_enabled) advMode = 'multiref';
    else if (cfg.composite_grid_enabled) advMode = 'grid';
    else if (cfg.smartref_enabled) advMode = 'smartref';
    else if (cfg.ff_lf_mode_enabled) advMode = 'ff_lf';
    let _advHit = false;
    _advRadios.forEach(r => {
      const _match = r.value === advMode;
      r.checked = _match;
      if (_match) _advHit = true;
    });
    // 兜底：若该 radio 不存在（HTML 还没渲染好），保留当前选中
    if (!_advHit) {
      const _std = document.querySelector('input[name="advanced-mode"][value="standard"]');
      if (_std) _std.checked = true;
    }
  }

  // 还原宫格路线 radio（grid 模式下生效）
  const _stratRadios = document.querySelectorAll('input[name="grid-strategy"]');
  if (_stratRadios.length) {
    const strat = (cfg.multi_panel_strategy || 'grid2v').toString().toLowerCase();
    _stratRadios.forEach(r => { r.checked = (r.value === strat); });
  }

  // 最后再触发一次 _updateGridVisibility()，让子区（grid-route-row / multiref-info-row /
  // 频候选输入组）按当前 advanced-mode 正确显示，并把 stop / reuse 下拉的标签按模式改写。
  if (typeof _updateGridVisibility === 'function') _updateGridVisibility();

  // 先应用 cfg 中的 duration_aware_storyboard 作为初值，再让 _updateVideoModelWarn 按
  // 当前视频模型类型强制重新覆盖：
  //   - 多视频模型 → 禁用并强制 OFF
  //   - ff2v_only 模型 → 强制 OFF（适合多 shot 切分）
  //   - DAS-auto 模型（seedance_2_5 / wan_3_0 / minimax_h3）→ 强制 ON（默认开启时长感知）
  //   - 普通模型 → 保持 cfg 初值
  // 关键：在调用 _updateVideoModelWarn 之前必须清空 ff2vOnlyModel + dasAutoModel
  // dataset 标记 — 这两个标记是"是否已经处于此类模型态"的迟滞位，复用场景下表单
  // 是被新 cfg 重置的（用户没真正"切换"模型），如果不清空，_syncDurationAwareStoryboard
  // 会误以为"已经在该模型下，用户已做过选择"而跳过自动勾选。
  const daCb = document.getElementById('f-duration-aware-storyboard');
  if (daCb) {
    daCb.checked = !!cfg.duration_aware_storyboard;
    daCb.dataset.ff2vOnlyModel = '';
    daCb.dataset.dasAutoModel = '';
  }
  if (typeof _updateVideoModelWarn === 'function') _updateVideoModelWarn();

  if (cfg.script_ids && cfg.script_ids.length) {
    document.querySelector('input[name="script-mode"][value="select"]').checked = true;
    toggleScriptMode();
    document.querySelectorAll('input[name="scripts"]').forEach(cb => {
      cb.checked = cfg.script_ids.includes(cb.value);
    });
  } else if (cfg.script_sample) {
    document.querySelector('input[name="script-mode"][value="sample"]').checked = true;
    toggleScriptMode();
    document.getElementById('f-sample').value = cfg.script_sample;
    if (cfg.script_seed != null) document.getElementById('f-seed').value = cfg.script_seed;
  } else {
    document.querySelector('input[name="script-mode"][value="all"]').checked = true;
    toggleScriptMode();
  }
}

async function selectCandidate(taskId, subName, shotIdx, selectType, frameType, candidateIndex) {
  if (_guardViewOnly()) return;
  if (!taskId || !subName) { toast('缺少上下文信息', 'error'); return; }
  const _t = state.tasks.find(t => t.task_id === taskId);
  const _sm = _t && _t.config && (_t.config.selection_mode || '');
  if (_sm === 'auto_fixed' || _sm === 'auto_adaptive') {
    const _taskStatus = _t && _t.status;
    if (_taskStatus === 'running') { toast('AutoJudger 任务运行中，不允许手动选择候选', 'error'); return; }
  }
  const body = { select_type: selectType, candidate_index: candidateIndex };
  if (frameType) body.frame_type = frameType;
  try {
    const res = await api(`/api/tasks/${taskId}/subtasks/${encodeURIComponent(subName)}/shots/${shotIdx}/select`, {
      method: 'POST', body: JSON.stringify(body),
    });
    toast(res.message || '选择成功', 'success');
    delete state.subArtifactCache[subName];
    await reloadSubtaskArtifacts(taskId, subName);
    refreshSubtaskProgress(taskId);
  } catch (e) { toast('选择失败: ' + e.message, 'error'); }
}

// ═══════════════════════════════════════════════
// Regeneration
// ═══════════════════════════════════════════════
async function regenShot(taskId, subName, shotIdx, regenType, frameType) {
  if (_guardViewOnly()) return;
  if (!taskId || !subName) { toast('缺少上下文信息', 'error'); return; }

  const lockKey = `${subName}__shot${shotIdx}__${regenType}`;
  if (state.activeRegens.has(lockKey)) {
    toast('该项重抽正在进行中，请等待完成', 'info');
    return;
  }

  const countStr = prompt(`重抽候选数量（1-10）:`, '3');
  if (!countStr) return;
  const count = parseInt(countStr);
  if (isNaN(count) || count < 1 || count > 10) { toast('数量须在 1-10 之间', 'error'); return; }

  state.activeRegens.add(lockKey);
  const btn = document.querySelector(`button[data-regen-key="${lockKey}"]`);
  if (btn) { btn.disabled = true; btn.classList.add('loading'); btn.textContent = '重抽中...'; }

  try {
    const body = { regen_type: regenType, count, overwrite: true };
    if (frameType) body.frame_type = frameType;
    const res = await api(`/api/tasks/${taskId}/subtasks/${encodeURIComponent(subName)}/shots/${shotIdx}/regenerate`, {
      method: 'POST', body: JSON.stringify(body),
    });
    if (res.ok) {
      toast(res.message || '重抽完成', 'success');
    } else {
      toast('重抽失败: ' + (res.error || '未知错误'), 'error');
    }
    delete state.subArtifactCache[subName];
    await reloadSubtaskArtifacts(taskId, subName);
    refreshSubtaskProgress(taskId);
  } catch (e) {
    toast('重抽失败: ' + e.message, 'error');
  } finally {
    state.activeRegens.delete(lockKey);
  }
}

async function regenCharPortrait(taskId, subName, charName) {
  if (_guardViewOnly()) return;
  if (!taskId || !subName) { toast('缺少上下文信息', 'error'); return; }

  const lockKey = `${subName}__char__${charName}`;
  if (state.activeRegens.has(lockKey)) {
    toast('该角色重抽正在进行中，请等待完成', 'info');
    return;
  }

  const countStr = prompt('重抽候选数量（1-10）:', '3');
  if (!countStr) return;
  const count = parseInt(countStr);
  if (isNaN(count) || count < 1 || count > 10) { toast('数量须在 1-10 之间', 'error'); return; }

  state.activeRegens.add(lockKey);
  const btn = document.querySelector(`button[data-regen-key="${lockKey}"]`);
  if (btn) { btn.disabled = true; btn.classList.add('loading'); btn.textContent = '重抽中...'; }
  try {
    const res = await api(`/api/tasks/${taskId}/subtasks/${encodeURIComponent(subName)}/characters/${encodeURIComponent(charName)}/regenerate`, {
      method: 'POST', body: JSON.stringify({ count, overwrite: true }),
    });
    if (res.ok) {
      toast(res.message || '角色重抽完成', 'success');
    } else {
      toast('角色重抽失败: ' + (res.error || '未知错误'), 'error');
    }
    delete state.subArtifactCache[subName];
    await reloadSubtaskArtifacts(taskId, subName);
    refreshSubtaskProgress(taskId);
  } catch (e) {
    toast('角色重抽失败: ' + e.message, 'error');
  } finally {
    state.activeRegens.delete(lockKey);
  }
}

async function selectCharPortrait(taskId, subName, charName, groupIndex) {
  if (_guardViewOnly()) return;
  if (!taskId || !subName) { toast('缺少上下文信息', 'error'); return; }
  const _t = state.tasks.find(t => t.task_id === taskId);
  const _sm = _t && _t.config && (_t.config.selection_mode || '');
  if (_sm === 'auto_fixed' || _sm === 'auto_adaptive') {
    const _taskStatus = _t && _t.status;
    if (_taskStatus === 'running') { toast('AutoJudger 任务运行中，不允许手动选择候选', 'error'); return; }
  }
  try {
    const res = await api(`/api/tasks/${taskId}/subtasks/${encodeURIComponent(subName)}/characters/${encodeURIComponent(charName)}/select`, {
      method: 'POST', body: JSON.stringify({ candidate_index: groupIndex }),
    });
    toast(res.message || '选择成功', 'success');
    delete state.subArtifactCache[subName];
    await reloadSubtaskArtifacts(taskId, subName);
    refreshSubtaskProgress(taskId);
  } catch (e) { toast('选择失败: ' + e.message, 'error'); }
}

async function regenFinalVideo(taskId, subName) {
  if (_guardViewOnly()) return;
  if (!confirm('确定要根据当前各 Shot 的视频重新拼接最终视频？')) return;
  const lockKey = `${subName}__final_video`;
  if (state.activeRegens.has(lockKey)) {
    toast('最终视频拼接正在进行中，请等待完成', 'info');
    return;
  }
  state.activeRegens.add(lockKey);
  const fvBtn = document.querySelector(`button[data-regen-key="${lockKey}"]`);
  if (fvBtn) { fvBtn.disabled = true; fvBtn.classList.add('loading'); fvBtn.textContent = '拼接中...'; }
  try {
    await api(`/api/tasks/${taskId}/subtasks/${encodeURIComponent(subName)}/regenerate-final-video`, { method: 'POST' });
    toast('最终视频重拼完成', 'success');
    delete state.subArtifactCache[subName];
    await reloadSubtaskArtifacts(taskId, subName);
    refreshSubtaskProgress(taskId);
  } catch (e) { toast('重拼失败: ' + e.message, 'error'); }
  finally { state.activeRegens.delete(lockKey); }
}

async function assembleReport(taskId, subName, btn) {
  if (_guardViewOnly()) return;
  const origText = btn.textContent;
  btn.disabled = true; btn.textContent = '生成中...'; btn.classList.add('loading');
  try {
    await api(`/api/tasks/${taskId}/subtasks/${encodeURIComponent(subName)}/assemble-report`, { method: 'POST' });
    toast('报告生成完成', 'success');
    delete state.subArtifactCache[subName];
    await reloadSubtaskArtifacts(taskId, subName);
  } catch (e) { toast('报告生成失败: ' + e.message, 'error'); }
  finally { btn.disabled = false; btn.textContent = origText; btn.classList.remove('loading'); }
}

async function uploadReportCos(taskId, subName, btn) {
  if (_guardViewOnly()) return;
  if (!confirm('确定要上传产物到对象存储？')) return;
  const origText = btn.textContent;
  btn.disabled = true; btn.textContent = '上传中...'; btn.classList.add('loading');
  try {
    await api(`/api/tasks/${taskId}/subtasks/${encodeURIComponent(subName)}/export`, { method: 'POST' });
    toast('对象存储上传完成', 'success');
    delete state.subArtifactCache[subName];
    await reloadSubtaskArtifacts(taskId, subName);
  } catch (e) { toast('对象存储上传失败: ' + e.message, 'error'); }
  finally { btn.disabled = false; btn.textContent = origText; btn.classList.remove('loading'); }
}

async function exportSubtask(taskId, subName, btn) {
  if (_guardViewOnly()) return;
  if (!confirm('确定要生成导出报告并上传产物到对象存储？')) return;
  const origText = btn.textContent;
  btn.disabled = true; btn.textContent = '导出中...'; btn.classList.add('loading');
  try {
    await api(`/api/tasks/${taskId}/subtasks/${encodeURIComponent(subName)}/export`, { method: 'POST' });
    toast('导出完成，已上传到对象存储', 'success');
    delete state.subArtifactCache[subName];
    await reloadSubtaskArtifacts(taskId, subName);
  } catch (e) { toast('导出失败: ' + e.message, 'error'); }
  finally { btn.disabled = false; btn.textContent = origText; btn.classList.remove('loading'); }
}

async function reloadSubtaskArtifacts(taskId, subName) {
  try {
    const data = await api(`/api/tasks/${taskId}/subtasks/${encodeURIComponent(subName)}/artifacts`);
    const oldCache = state.subArtifactCache[subName];
    if (oldCache && JSON.stringify(oldCache) === JSON.stringify(data)) return;
    state.subArtifactCache[subName] = data;
    const gid = 'atab-' + (subName || 'q').replace(/[^a-zA-Z0-9_]/g, '_');
    const wrapper = document.getElementById(gid);
    const activeTabKey = wrapper?.querySelector('.artifact-tab.active')?.dataset.tabKey || null;

    const headers = document.querySelectorAll('.subtask-header');
    for (const h of headers) {
      if (h.getAttribute('onclick')?.includes(subName)) {
        const body = h.nextElementSibling;
        if (body && body.classList.contains('open')) {
          body.innerHTML = renderArtifacts(data, taskId, subName);
          body.dataset.loaded = 'true';
          if (activeTabKey) {
            switchArtifactTab(gid, activeTabKey);
          }
          applyActiveRegenState(taskId, subName);
          _resumeEditPolls(data, taskId, subName);
          setTimeout(() => {
            const latest = body.querySelector('.eh-entry-latest');
            if (latest) latest.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
          }, 80);
        }
        break;
      }
    }
  } catch (e) { /* silent */ }
}

function _resumeEditPolls(data, taskId, subName) {
  if (data.shots && typeof _startEditPoll === 'function') {
    for (const [k, s] of Object.entries(data.shots)) {
      for (const e of (s.edit_history || [])) {
        if (e.status !== 'generating') continue;
        const pollKey = `${subName}_shot${k}_${e.edit_target}`;
        if (window._editPolls && window._editPolls[pollKey]) continue;
        _startEditPoll(taskId, subName, parseInt(k), e.edit_target, e.version);
      }
    }
  }
  if (data.portraits && typeof _startCharEditPoll === 'function') {
    for (const [cname, imgs] of Object.entries(data.portraits)) {
      for (const e of (imgs.edit_history || [])) {
        if (e.status !== 'generating') continue;
        const charDirName = imgs._char_dir_name || cname;
        const pollKey = `${subName}_char_${charDirName}`;
        if (window._editPolls && window._editPolls[pollKey]) continue;
        _startCharEditPoll(taskId, subName, charDirName, e.version);
      }
    }
  }
}

async function applyActiveRegenState(taskId, subName) {
  try {
    const regens = await api(`/api/tasks/${taskId}/subtasks/${encodeURIComponent(subName)}/active-regens`);
    if (!regens || !regens.length) return;
    for (const r of regens) {
      let key;
      if (r.type === 'shot') key = `${subName}__shot${r.shot_idx}__${r.regen_type}`;
      else if (r.type === 'character') key = `${subName}__char__${r.char_name}`;
      else if (r.type === 'final_video') key = `${subName}__final_video`;
      else continue;
      const btn = document.querySelector(`button[data-regen-key="${key}"]`);
      if (btn) {
        btn.disabled = true;
        btn.classList.add('loading');
        btn.textContent = '重抽中...';
      }
      state.activeRegens.add(key);
    }
  } catch (e) { /* silent */ }
}

async function refreshSubtaskProgress(taskId) {
  try {
    const [task, subtasks] = await Promise.all([
      api(`/api/tasks/${taskId}`),
      api(`/api/tasks/${taskId}/subtasks`),
    ]);
    refreshDetailPartial(task, subtasks);
  } catch (e) { /* silent */ }
}

// ═══════════════════════════════════════════════
// Auto-generate unique script ID
// ═══════════════════════════════════════════════
function _generateScriptId() {
  const ts = Date.now().toString(36);
  const rand = Math.random().toString(36).substring(2, 6);
  return `custom_${ts}_${rand}`;
}

