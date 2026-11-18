// ═══════════════════════════════════════════════
// Concat Module — 拼接多集（多任务最终视频拼接 + 黑底白字标题卡）
// ═══════════════════════════════════════════════

// Selected sequence: array of { task_id, subtask_name, label, title, titleEdited }
let _concatSelected = [];
let _concatLibrary = [];   // tasks returned from /api/concat/videos
let _concatOutputs = [];   // saved stitched videos from /api/concat/outputs
let _concatRunning = false;
let _concatFavOnly = false; // 仅显示收藏任务
let _concatSearch = '';      // 可选最终视频按名字检索
let _concatExpandedOutput = null; // 当前展开查看的已保存拼接视频 id

const _CN_NUM = ['零', '一', '二', '三', '四', '五', '六', '七', '八', '九', '十'];

function _cnNumber(n) {
  if (n <= 10) return _CN_NUM[n] || String(n);
  if (n < 20) return '十' + _CN_NUM[n - 10];
  if (n < 100) {
    const tens = Math.floor(n / 10);
    const ones = n % 10;
    return _CN_NUM[tens] + '十' + (ones ? _CN_NUM[ones] : '');
  }
  return String(n);
}

function _concatDefaultTitle(idx /* 0-based */) {
  return `第${_cnNumber(idx + 1)}集`;
}

function _concatEsc(s) {
  const d = document.createElement('div');
  d.textContent = s == null ? '' : s;
  return d.innerHTML;
}

function _concatEscAttr(s) {
  return String(s == null ? '' : s)
    .replace(/&/g, '&amp;').replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}

// ── Page entry ──────────────────────────────────────────────

async function loadConcatView() {
  const container = document.getElementById('concat-content');
  if (!container) return;
  container.innerHTML = '<div style="padding:40px;text-align:center;color:var(--text-2)">加载可用视频中…</div>';

  let data;
  try {
    const resp = await fetch('/api/concat/videos?favorites_only=' + (_concatFavOnly ? '1' : '0'));
    if (!resp.ok) throw new Error('HTTP ' + resp.status);
    data = await resp.json();
  } catch (e) {
    container.innerHTML = `<div style="padding:40px;text-align:center;color:var(--red)">加载失败: ${_concatEsc(e.message)}</div>`;
    return;
  }

  _concatLibrary = data.tasks || [];
  // Drop stale selections whose source clip no longer exists.
  const valid = new Set();
  _concatLibrary.forEach(t => (t.clips || []).forEach(c => valid.add(t.task_id + '::' + c.subtask_name)));
  _concatSelected = _concatSelected.filter(s => valid.has(s.task_id + '::' + s.subtask_name));

  await _loadConcatOutputs();
  _renderConcatPage();
}

async function _loadConcatOutputs() {
  try {
    const resp = await fetch('/api/concat/outputs');
    if (resp.ok) {
      const d = await resp.json();
      _concatOutputs = d.outputs || [];
    }
  } catch (e) { /* non-fatal */ }
}

function _renderConcatPage() {
  const container = document.getElementById('concat-content');
  if (!container) return;

  let html = '';
  // Header
  html += '<div style="margin-bottom:18px">';
  html += '<h2 style="font-size:20px;color:var(--text-0);margin:0 0 4px">🎞️ 拼接多集</h2>';
  html += '<div style="font-size:13px;color:var(--text-2)">选择多个任务的最终视频，按顺序拼接为一个完整视频；可在每集前自动加「黑底白字」标题卡片（如「第一集」）。</div>';
  html += '</div>';

  html += '<div style="display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:16px;align-items:start">';

  // ── Left: library ──
  html += '<div style="border:1px solid var(--border);border-radius:8px;background:var(--bg-1);padding:14px;min-height:200px">';
  html += '<div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:10px;gap:8px">';
  html += '<div style="font-weight:600;color:var(--text-0)">可选最终视频</div>';
  html += '<div style="display:flex;align-items:center;gap:10px">';
  html += '<label class="checkbox-item" style="padding:0;font-size:12px;color:var(--text-1)">'
        + `<input type="checkbox" ${_concatFavOnly ? 'checked' : ''} onchange="_concatToggleFavOnly(this.checked)">`
        + '<span>⭐ 仅收藏任务</span></label>';
  html += '<button class="btn btn-sm" onclick="loadConcatView()">↻ 刷新</button>';
  html += '</div>';
  html += '</div>';
  html += `<input type="text" id="concat-lib-search" value="${_concatEscAttr(_concatSearch)}" placeholder="🔍 按任务名称检索…" oninput="_concatOnSearch(this.value)" `
        + 'style="width:100%;box-sizing:border-box;padding:7px 10px;margin-bottom:10px;font-size:13px;background:var(--bg-0);color:var(--text-0);border:1px solid var(--border);border-radius:6px">';
  html += '<div id="concat-lib-list">' + _renderConcatLibrary() + '</div>';
  html += '</div>';

  // ── Right: selected sequence ──
  html += '<div style="border:1px solid var(--border);border-radius:8px;background:var(--bg-1);padding:14px;min-height:200px">';
  html += `<div style="font-weight:600;color:var(--text-0);margin-bottom:10px">拼接顺序 <span style="color:var(--text-2);font-weight:400;font-size:13px">（${_concatSelected.length} 个片段，从上到下播放）</span></div>`;
  html += _renderConcatSequence();
  html += '</div>';

  html += '</div>'; // grid

  // ── Options + run ──
  html += '<div style="margin-top:16px;border:1px solid var(--border);border-radius:8px;background:var(--bg-1);padding:14px">';
  html += '<div style="display:flex;flex-wrap:wrap;gap:20px;align-items:center">';
  html += '<label class="checkbox-item" style="padding:0">'
        + `<input type="checkbox" id="concat-title-cards" ${_concatAddCards ? 'checked' : ''} onchange="_concatOnToggleCards()">`
        + '<span>在每集视频前添加黑底白字标题卡片</span></label>';
  html += '<label style="font-size:13px;color:var(--text-1);display:flex;align-items:center;gap:6px">标题卡时长(秒)'
        + `<input type="number" id="concat-title-dur" value="${_concatTitleDur}" min="0.5" max="10" step="0.5" `
        + 'style="width:64px;padding:4px 6px;background:var(--bg-0);color:var(--text-0);border:1px solid var(--border);border-radius:4px"></label>';
  html += '<button class="btn btn-sm" onclick="_concatRenumber()">重新编号标题</button>';
  html += '</div>';
  html += '<div style="display:flex;flex-wrap:wrap;gap:12px;align-items:center;margin-top:10px">';
  html += '<label style="font-size:13px;color:var(--text-1);display:flex;align-items:center;gap:6px;flex:1;min-width:200px">输出名称'
        + `<input type="text" id="concat-output-name" value="${_concatEscAttr(_concatOutputName)}" placeholder="留空自动命名（多集拼接 + 时间）" `
        + 'oninput="_concatOutputName=this.value" '
        + 'style="flex:1;padding:6px 8px;background:var(--bg-0);color:var(--text-0);border:1px solid var(--border);border-radius:4px"></label>';
  html += '<button class="btn btn-primary" id="concat-run-btn" onclick="runConcat()" style="padding:9px 26px">▶ 开始拼接并保存</button>';
  html += '</div>';
  html += '<div id="concat-result" style="margin-top:14px"></div>';
  html += '</div>';

  // ── Saved outputs ──
  html += '<div style="margin-top:16px;border:1px solid var(--border);border-radius:8px;background:var(--bg-1);padding:14px">';
  html += `<div style="font-weight:600;color:var(--text-0);margin-bottom:10px">已保存的拼接视频 <span style="color:var(--text-2);font-weight:400;font-size:13px">（${_concatOutputs.length}）</span></div>`;
  html += _renderConcatOutputs();
  html += '</div>';

  container.innerHTML = html;
}

let _concatOutputName = '';

// Module-level option state (persist across re-renders)
let _concatAddCards = true;
let _concatTitleDur = 2.5;

function _concatOnToggleCards() {
  const el = document.getElementById('concat-title-cards');
  if (el) _concatAddCards = el.checked;
}

function _concatToggleFavOnly(checked) {
  _concatFavOnly = !!checked;
  loadConcatView();
}

function _concatOnSearch(v) {
  _concatSearch = v;
  const el = document.getElementById('concat-lib-list');
  if (el) el.innerHTML = _renderConcatLibrary();
}

function _renderConcatLibrary() {
  if (!_concatLibrary.length) {
    const hint = _concatFavOnly
      ? '暂无「已收藏」且包含 final_video.mp4 的任务。可取消勾选「仅收藏任务」查看全部。'
      : '暂无可用的最终视频。请先完成任务并生成 final_video.mp4。';
    return `<div style="padding:24px;text-align:center;color:var(--text-2);font-size:13px">${hint}</div>`;
  }
  const q = (_concatSearch || '').trim().toLowerCase();
  const tasks = q
    ? _concatLibrary.filter(t => (t.task_name || '').toLowerCase().includes(q))
    : _concatLibrary;
  if (!tasks.length) {
    return `<div style="padding:24px;text-align:center;color:var(--text-2);font-size:13px">未找到匹配「${_concatEsc(_concatSearch)}」的任务</div>`;
  }
  let html = '<div style="display:flex;flex-direction:column;gap:8px;max-height:540px;overflow-y:auto">';
  for (const t of tasks) {
    const multi = (t.clips || []).length > 1;
    html += '<div style="border:1px solid var(--border);border-radius:6px;padding:8px 10px;background:var(--bg-0)">';
    html += `<div style="font-size:13px;color:var(--text-0);font-weight:500;margin-bottom:2px">${t.favorited ? '⭐ ' : ''}${_concatEsc(t.task_name)}</div>`;
    html += `<div style="font-size:11px;color:var(--text-2);margin-bottom:6px">${_concatEsc(t.submitted_at || '')} · ${_concatEsc(t.status || '')}</div>`;
    for (const c of (t.clips || [])) {
      const key = t.task_id + '::' + c.subtask_name;
      const count = _concatSelected.filter(s => (s.task_id + '::' + s.subtask_name) === key).length;
      const label = multi ? c.subtask_name : '最终视频';
      html += '<div style="display:flex;align-items:center;gap:8px;padding:4px 0">';
      html += `<button class="btn btn-sm" style="padding:2px 10px" onclick="_concatAdd('${_concatEscAttr(t.task_id)}','${_concatEscAttr(c.subtask_name)}','${_concatEscAttr(t.task_name)}')">+ 添加</button>`;
      html += `<span style="font-size:12px;color:var(--text-1);flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${_concatEsc(label)} <span style="color:var(--text-3)">· ${c.size_mb}MB</span></span>`;
      if (count > 0) html += `<span style="font-size:11px;color:var(--green)">已加入 ×${count}</span>`;
      html += '</div>';
    }
    html += '</div>';
  }
  html += '</div>';
  return html;
}

function _renderConcatSequence() {
  if (!_concatSelected.length) {
    return '<div style="padding:24px;text-align:center;color:var(--text-2);font-size:13px">从左侧点击「+ 添加」选择要拼接的视频。</div>';
  }
  // Auto-renumber titles that the user has not manually edited.
  _concatSelected.forEach((s, i) => { if (!s.titleEdited) s.title = _concatDefaultTitle(i); });

  let html = '<div style="display:flex;flex-direction:column;gap:8px;max-height:540px;overflow-y:auto">';
  _concatSelected.forEach((s, i) => {
    html += '<div style="border:1px solid var(--border);border-radius:6px;padding:8px 10px;background:var(--bg-0)">';
    html += '<div style="display:flex;align-items:center;gap:8px;margin-bottom:6px">';
    html += `<span style="font-size:12px;color:var(--text-3);width:20px;text-align:center">${i + 1}</span>`;
    html += `<span style="font-size:12px;color:var(--text-1);flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${_concatEsc(s.label)} <span style="color:var(--text-3)">· ${_concatEsc(s.subtask_name)}</span></span>`;
    html += `<button class="btn btn-sm" style="padding:2px 8px" title="上移" onclick="_concatMove(${i},-1)" ${i === 0 ? 'disabled' : ''}>↑</button>`;
    html += `<button class="btn btn-sm" style="padding:2px 8px" title="下移" onclick="_concatMove(${i},1)" ${i === _concatSelected.length - 1 ? 'disabled' : ''}>↓</button>`;
    html += `<button class="btn btn-sm" style="padding:2px 8px" title="移除" onclick="_concatRemove(${i})">✕</button>`;
    html += '</div>';
    html += '<div style="display:flex;align-items:center;gap:6px">';
    html += '<span style="font-size:11px;color:var(--text-2);white-space:nowrap">标题卡文字</span>';
    html += `<input type="text" value="${_concatEscAttr(s.title)}" placeholder="留空则该集不加标题卡" `
          + `oninput="_concatSetTitle(${i}, this.value)" `
          + 'style="flex:1;padding:4px 8px;font-size:12px;background:var(--bg-1);color:var(--text-0);border:1px solid var(--border);border-radius:4px">';
    html += '</div>';
    html += '</div>';
  });
  html += '</div>';
  return html;
}

function _renderConcatOutputs() {
  if (!_concatOutputs.length) {
    return '<div style="padding:18px;text-align:center;color:var(--text-2);font-size:13px">暂无已保存的拼接视频。拼接完成后会自动保存在这里。</div>';
  }
  let html = '<div style="display:flex;flex-direction:column;gap:10px">';
  for (const o of _concatOutputs) {
    const url = '/media/' + o.video_url;
    const eid = _concatEscAttr(o.id);
    const expanded = (_concatExpandedOutput === o.id);
    html += '<div style="border:1px solid var(--border);border-radius:6px;padding:10px;background:var(--bg-0)">';
    html += '<div style="display:flex;align-items:center;gap:8px;margin-bottom:8px">';
    html += `<button class="btn btn-sm" id="concat-out-toggle-${eid}" onclick="_concatToggleOutput('${eid}')" style="padding:2px 10px;white-space:nowrap">${expanded ? '▼ 收起' : '▶ 查看'}</button>`;
    html += `<input type="text" value="${_concatEscAttr(o.name)}" id="concat-out-name-${eid}" `
          + 'style="flex:1;min-width:0;padding:5px 8px;font-size:13px;background:var(--bg-1);color:var(--text-0);border:1px solid var(--border);border-radius:4px">';
    html += `<button class="btn btn-sm" onclick="_concatRenameOutput('${eid}')">保存名称</button>`;
    html += `<a href="${_concatEscAttr(url)}" download class="btn btn-sm">⬇ 下载</a>`;
    html += `<button class="btn btn-sm" onclick="_concatDeleteOutput('${eid}')" style="color:var(--red)">✕ 删除</button>`;
    html += '</div>';
    const meta = [];
    if (o.created_at) meta.push(o.created_at);
    meta.push(`${o.clip_count} 个片段`);
    if (o.width && o.height) meta.push(`${o.width}×${o.height}`);
    if (o.duration) meta.push(`${o.duration}s`);
    if (o.size_mb) meta.push(`${o.size_mb}MB`);
    html += `<div style="font-size:11px;color:var(--text-2)">${_concatEsc(meta.join(' · '))}</div>`;
    html += `<div data-concat-out-body="${eid}" style="display:${expanded ? 'block' : 'none'};margin-top:8px">`;
    html += `<video src="${_concatEscAttr(url)}" controls preload="none" style="width:100%;max-height:420px;border-radius:6px;background:#000"></video>`;
    html += '</div>';
    html += '</div>';
  }
  html += '</div>';
  return html;
}

function _concatToggleOutput(id) {
  const bodies = document.querySelectorAll('[data-concat-out-body]');
  let nowExpanded = null;
  bodies.forEach(b => {
    const bid = b.getAttribute('data-concat-out-body');
    const tog = document.getElementById('concat-out-toggle-' + bid);
    if (bid === id) {
      const isOpen = b.style.display !== 'none';
      if (isOpen) {
        b.style.display = 'none';
        const v = b.querySelector('video'); if (v) v.pause();
        if (tog) tog.textContent = '▶ 查看';
      } else {
        b.style.display = 'block';
        if (tog) tog.textContent = '▼ 收起';
        nowExpanded = bid;
      }
    } else if (b.style.display !== 'none') {
      // accordion: collapse any other open item
      b.style.display = 'none';
      const v = b.querySelector('video'); if (v) v.pause();
      if (tog) tog.textContent = '▶ 查看';
    }
  });
  _concatExpandedOutput = nowExpanded;
}

async function _concatRenameOutput(id) {
  const el = document.getElementById('concat-out-name-' + id);
  if (!el) return;
  const name = el.value.trim();
  if (!name) { alert('名称不能为空'); return; }
  try {
    const resp = await fetch('/api/concat/outputs/' + encodeURIComponent(id) + '/rename', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name }),
    });
    if (!resp.ok) {
      let d = 'HTTP ' + resp.status;
      try { d = (await resp.json()).detail || d; } catch (e) {}
      throw new Error(d);
    }
    const o = _concatOutputs.find(x => x.id === id);
    if (o) o.name = name;
    el.style.borderColor = 'var(--green)';
    setTimeout(() => { if (el) el.style.borderColor = ''; }, 1200);
  } catch (e) {
    alert('重命名失败: ' + e.message);
  }
}

async function _concatDeleteOutput(id) {
  if (!confirm('确定删除这个拼接视频？此操作不可恢复。')) return;
  try {
    const resp = await fetch('/api/concat/outputs/' + encodeURIComponent(id), { method: 'DELETE' });
    if (!resp.ok) {
      let d = 'HTTP ' + resp.status;
      try { d = (await resp.json()).detail || d; } catch (e) {}
      throw new Error(d);
    }
    _concatOutputs = _concatOutputs.filter(x => x.id !== id);
    _renderConcatPage();
  } catch (e) {
    alert('删除失败: ' + e.message);
  }
}

// ── Mutations ───────────────────────────────────────────────

function _concatAdd(taskId, subtaskName, taskName) {
  _concatSelected.push({
    task_id: taskId,
    subtask_name: subtaskName,
    label: taskName,
    title: '',
    titleEdited: false,
  });
  _renderConcatPage();
}

function _concatRemove(i) {
  _concatSelected.splice(i, 1);
  _renderConcatPage();
}

function _concatMove(i, dir) {
  const j = i + dir;
  if (j < 0 || j >= _concatSelected.length) return;
  const tmp = _concatSelected[i];
  _concatSelected[i] = _concatSelected[j];
  _concatSelected[j] = tmp;
  _renderConcatPage();
}

function _concatSetTitle(i, val) {
  if (!_concatSelected[i]) return;
  _concatSelected[i].title = val;
  _concatSelected[i].titleEdited = true;
}

function _concatRenumber() {
  _concatSelected.forEach((s, i) => { s.title = _concatDefaultTitle(i); s.titleEdited = false; });
  _renderConcatPage();
}

// ── Run ─────────────────────────────────────────────────────

async function runConcat() {
  if (_concatRunning) return;
  if (!_concatSelected.length) {
    alert('请至少选择一个视频片段');
    return;
  }
  const durEl = document.getElementById('concat-title-dur');
  const titleDur = durEl ? parseFloat(durEl.value) || 2.5 : 2.5;
  const cardsEl = document.getElementById('concat-title-cards');
  const addCards = cardsEl ? cardsEl.checked : _concatAddCards;

  const nameEl = document.getElementById('concat-output-name');
  const outputName = nameEl ? nameEl.value.trim() : (_concatOutputName || '');

  const body = {
    items: _concatSelected.map(s => ({
      task_id: s.task_id,
      subtask_name: s.subtask_name,
      title: s.title || '',
    })),
    add_title_cards: addCards,
    title_duration: titleDur,
    output_name: outputName,
  };

  const btn = document.getElementById('concat-run-btn');
  const resultEl = document.getElementById('concat-result');
  _concatRunning = true;
  if (btn) { btn.disabled = true; btn.textContent = '⏳ 拼接中…'; }
  if (resultEl) resultEl.innerHTML = '<div style="color:var(--text-2);font-size:13px">正在拼接，请勿离开此页面…</div>';

  // Generous timeout: stitching is CPU-bound and scales with total length.
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 20 * 60 * 1000);

  try {
    const resp = await fetch('/api/concat/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
      signal: controller.signal,
    });
    clearTimeout(timer);
    if (!resp.ok) {
      let detail = 'HTTP ' + resp.status;
      try { const j = await resp.json(); detail = j.detail || detail; } catch (e) {}
      throw new Error(detail);
    }
    const data = await resp.json();
    // Persisted record returned by backend → prepend to saved list and re-render.
    _concatRunning = false;
    if (btn) { btn.disabled = false; btn.textContent = '▶ 开始拼接并保存'; }
    _concatOutputName = '';
    if (data && data.id) {
      _concatOutputs.unshift({
        id: data.id, name: data.name, video_url: data.video_url,
        created_at: data.created_at, clip_count: data.clip_count,
        width: data.width, height: data.height, duration: data.duration,
        size_mb: data.size_mb,
      });
      _concatExpandedOutput = data.id;  // 自动展开刚生成的这条
    } else {
      await _loadConcatOutputs();
    }
    _renderConcatPage();
    const savedRes = document.getElementById('concat-result');
    if (savedRes) {
      savedRes.innerHTML = `<div style="color:var(--green);font-size:13px">✅ 拼接完成并已保存为「${_concatEsc(data.name || '')}」，见下方「已保存的拼接视频」。</div>`;
    }
    return;
  } catch (e) {
    clearTimeout(timer);
    const msg = e.name === 'AbortError' ? '请求超时（20 分钟）' : e.message;
    if (resultEl) resultEl.innerHTML = `<div style="color:var(--red);font-size:13px">❌ 拼接失败: ${_concatEsc(msg)}</div>`;
  } finally {
    _concatRunning = false;
    if (btn) { btn.disabled = false; btn.textContent = '▶ 开始拼接并保存'; }
  }
}
