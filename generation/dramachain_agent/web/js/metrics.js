/**
 * Metrics Dashboard — Time & Token usage visualization for subtasks.
 */

function _exportMetricsJson(data, filename) {
  const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = filename;
  a.click();
  URL.revokeObjectURL(a.href);
}

// ── Format helpers ──

function formatTokenCount(n) {
  if (n == null || n === 0) return '0';
  if (n >= 1000000) return (n / 1000000).toFixed(1) + 'M';
  if (n >= 1000) return (n / 1000).toFixed(1) + 'K';
  return String(n);
}

function formatElapsedLong(seconds) {
  if (seconds == null) return '-';
  const s = Math.round(seconds);
  if (s < 60) return `${s} sec`;
  const m = Math.floor(s / 60);
  const rs = s % 60;
  if (m < 60) return `${m}m ${rs}s`;
  const h = Math.floor(m / 60);
  return `${h}h ${m % 60}m ${rs}s`;
}

// ── Stage time & token badge for pipeline tree ──

function stageMetricsBadge(stageEntry) {
  if (!stageEntry) return '';
  const parts = [];
  if (stageEntry.elapsed_seconds != null && stageEntry.elapsed_seconds > 0) {
    parts.push(`<span class="stage-time-badge" title="Stage elapsed time">⏱ ${formatElapsed(stageEntry.elapsed_seconds)}</span>`);
  }
  const ts = stageEntry.token_summary;
  if (ts && ts.total_tokens > 0) {
    const r = ts.reasoning_tokens || 0;
    const tipLines = [
      `Total tokens: ${ts.total_tokens}`,
      `Prompt: ${ts.prompt_tokens}`,
      `Completion: ${ts.completion_tokens}`,
    ];
    if (r > 0) tipLines.push(`  ↳ Thinking: ${r} (含在 completion 里)`);
    // 若有 thinking，badge 同时展示 thinking 小标签
    const thinkTag = r > 0 ? ` <span class="stage-thinking-inline" title="Thinking tokens">🧠${formatTokenCount(r)}</span>` : '';
    parts.push(`<span class="stage-token-badge" title="${tipLines.join('\n')}">🔤 ${formatTokenCount(ts.total_tokens)}${thinkTag}</span>`);
  }
  return parts.length ? `<span class="stage-metrics">${parts.join('')}</span>` : '';
}

// ── Token totals badge (shown in subtask header) ──

function tokenTotalsBadge(progress) {
  if (!progress || !progress.token_totals) return '';
  const tt = progress.token_totals;
  if (!tt.total_tokens) return '';
  const r = tt.reasoning_tokens || 0;
  const tipLines = [
    `LLM Calls: ${tt.call_count}`,
    `Prompt tokens: ${formatTokenCount(tt.prompt_tokens)}`,
    `Completion tokens: ${formatTokenCount(tt.completion_tokens)}`,
    `Total tokens: ${formatTokenCount(tt.total_tokens)}`,
  ];
  if (r > 0) tipLines.push(`  ↳ Thinking: ${formatTokenCount(r)} (占 completion ${((r/tt.completion_tokens)*100).toFixed(0)}%)`);
  const thinkTag = r > 0
    ? ` <span class="totals-thinking-inline" title="Thinking 部分">🧠 ${formatTokenCount(r)}</span>`
    : '';
  return `<span class="token-totals-badge" title="${tipLines.join('\n')}">🔤 ${formatTokenCount(tt.total_tokens)} tokens${thinkTag}</span>`;
}

// ── Auto-Judger token badge (shown alongside tokenTotalsBadge) ──

function judgerTokensBadge(progress) {
  if (!progress || !progress.auto_judger_tokens) return '';
  const aj = progress.auto_judger_tokens;
  const total = aj.total;
  if (!total || !total.total_tokens) return '';
  const phaseLabels = {
    portrait_scoring: '肖像评分', frame_scoring: '帧图评分',
    video_scoring: '视频评分', final_report: '报告',
  };
  const lines = [`Judge 总计: ${formatTokenCount(total.total_tokens)} tokens`];
  for (const [k, ts] of Object.entries(aj.phases || {})) {
    lines.push(`  ${phaseLabels[k] || k}: ${formatTokenCount(ts.total_tokens)}`);
  }
  return `<span class="judger-token-badge" title="${lines.join('\n')}">🔍 ${formatTokenCount(total.total_tokens)}</span>`;
}

// ── Metrics Dashboard Tab Content ──

async function loadMetricsDashboard(taskId, subName, container) {
  container.innerHTML = '<div style="padding:20px;text-align:center;color:var(--text-2)">Loading metrics...</div>';
  try {
    const data = await api(`/api/tasks/${taskId}/subtasks/${encodeURIComponent(subName)}/metrics`);
    const metrics = data.metrics;
    if (!metrics) {
      container.innerHTML = '<div style="padding:30px;text-align:center;color:var(--text-2)">暂无指标数据（任务尚未运行或未产生LLM调用）</div>';
      return;
    }
    container.innerHTML = renderMetricsDashboard(metrics, subName, data.advanced_video_mode, data.multi_panel_strategy);
    const _sfx = (subName || '').replace(/\W/g, '_');
    const llmBtn = document.getElementById('llm-export-' + _sfx);
    if (llmBtn) llmBtn.onclick = () => _exportMetricsJson(metrics.token_usage || [], `llm_calls_${_sfx}.json`);
    const apiBtn = document.getElementById('api-export-' + _sfx);
    if (apiBtn) apiBtn.onclick = () => _exportMetricsJson(metrics.api_calls || [], `api_calls_${_sfx}.json`);
  } catch (e) {
    container.innerHTML = `<div style="padding:20px;color:var(--red)">Failed to load metrics: ${esc(e.message)}</div>`;
  }
}

function renderMetricsDashboard(metrics, subName, advancedVideoMode, multiPanelStrategy) {
  const stages = metrics.stages || {};
  const tokenUsage = metrics.token_usage || [];
  const apiCalls = metrics.api_calls || [];

  // ── Summary cards ──
  let stageTimeSum = 0;
  let totalTokens = 0;
  let totalPrompt = 0;
  let totalCompletion = 0;
  let totalReasoning = 0;  // thinking tokens（已含在 completion 内，单列供展示）
  for (const [, sd] of Object.entries(stages)) {
    stageTimeSum += sd.elapsed_seconds || 0;
  }
  const totalTime = metrics.pipeline_elapsed_seconds || stageTimeSum;
  for (const u of tokenUsage) {
    totalTokens += u.total_tokens || 0;
    totalPrompt += u.prompt_tokens || 0;
    totalCompletion += u.completion_tokens || 0;
    totalReasoning += u.reasoning_tokens || 0;
  }

  const imgCalls = apiCalls.filter(c => c.api_type === 'image');
  const vidCalls = apiCalls.filter(c => c.api_type === 'video');
  const imgOk = imgCalls.filter(c => c.status === 'success').length;
  const vidOk = vidCalls.filter(c => c.status === 'success').length;
  const imgFail = imgCalls.length - imgOk;
  const vidFail = vidCalls.length - vidOk;

  let html = `<div class="metrics-dashboard">`;

  // Summary cards row
  html += `<div class="metrics-summary-row">
    <div class="metrics-card">
      <div class="metrics-card-value">${formatElapsedLong(totalTime)}</div>
      <div class="metrics-card-label">总耗时</div>
    </div>
    <div class="metrics-card">
      <div class="metrics-card-value">${formatTokenCount(totalTokens)}</div>
      <div class="metrics-card-label">总 Tokens${totalReasoning > 0 ? ` <span class="metrics-card-sub">🧠 ${formatTokenCount(totalReasoning)}</span>` : ''}</div>
    </div>
    <div class="metrics-card">
      <div class="metrics-card-value">${tokenUsage.length}</div>
      <div class="metrics-card-label">LLM 调用次数</div>
    </div>
    <div class="metrics-card">
      <div class="metrics-card-value">${imgOk}${imgFail ? ' <span style="color:var(--red);font-size:12px">+' + imgFail + '❌</span>' : ''}</div>
      <div class="metrics-card-label">🎨 生图 API 调用</div>
    </div>
    <div class="metrics-card">
      <div class="metrics-card-value">${vidOk}${vidFail ? ' <span style="color:var(--red);font-size:12px">+' + vidFail + '❌</span>' : ''}</div>
      <div class="metrics-card-label">🎬 视频 API 调用</div>
    </div>
  </div>`;

  // ── Stage breakdown table ──
  // frames 阶段标签随生成范式变化：标准=帧图生成；grid2v=宫格合成图生成；
  // keyframe2v=关键帧生成（multiref/smartref 跳过 frames，不会出现该阶段）。
  let _framesLabel = '帧图生成';
  let _fvLabel = '帧图+视频(并行)';
  if (advancedVideoMode === 'grid') {
    if (multiPanelStrategy === 'keyframe2v') { _framesLabel = '关键帧生成'; _fvLabel = '关键帧+视频(并行)'; }
    else { _framesLabel = '宫格合成图生成'; _fvLabel = '宫格图+视频(并行)'; }
  }
  const stageLabels = {
    characters: '角色提取', portraits: '肖像生成', storyboard: '分镜设计',
    camera_tree: '摄像机树', key_elements: '关键元素生成', duration_estimation: '时长估算',
    frames: _framesLabel, videos: '视频生成',
    init: '初始化', frames_and_videos: _fvLabel,
    auto_judger: 'Auto-Judger',
  };
  const judgerSubLabels = {
    portrait_scoring: '肖像评分', frame_scoring: '帧图评分',
    video_scoring: '视频评分', final_report: '最终报告',
  };
  // 子阶段键 → 可读标签（机位组 / Shot）；char_* 已是可读名称。
  const _subStageLabel = (stageKey, subKey) => {
    if (stageKey === 'auto_judger' && judgerSubLabels[subKey]) return judgerSubLabels[subKey];
    if (typeof subKey !== 'string') return String(subKey);
    if (subKey.startsWith('camera_shots_')) return `机位组 ${subKey.slice('camera_shots_'.length)}`;
    if (subKey.startsWith('shot_')) return `Shot ${subKey.slice('shot_'.length)}`;
    return subKey;
  };
  // ⚠️ 必须定义在函数顶层（而不是某个 if 块里）—— const 是块作用域，
  // 如果定义在 "if (stageEntries.length > 0)" 里，后面 "if (tokenUsage.length > 0)"
  // 块引用它会抛 ReferenceError，整个 dashboard 渲染失败，被 loadAllSubtaskMetrics
  // 的 try/catch 吞掉后显示"暂无指标数据"。
  const _renderTh = (v) => v > 0
    ? `<span class="metrics-thinking-cell" title="Thinking tokens (已含在 Completion 内)">${formatTokenCount(v)}</span>`
    : '<span style="color:var(--text-3)">—</span>';

  const stageEntries = Object.entries(stages);
  if (stageEntries.length > 0) {
    html += `<div class="metrics-section">
      <div class="metrics-section-title">📊 各阶段耗时与Token</div>
      <table class="metrics-table">
        <thead><tr><th>阶段</th><th>耗时</th><th>Prompt</th><th>Completion</th><th>🧠 Thinking</th><th>Total</th></tr></thead>
        <tbody>`;
    for (const [key, sd] of stageEntries) {
      const label = stageLabels[key] || key;
      const ts = sd.token_summary || {};
      const isJudger = key === 'auto_judger';
      const sharedTag = sd.from_shared ? ' <span style="font-size:10px;color:var(--text-3);font-weight:400">(共享阶段)</span>' : '';
      html += `<tr${isJudger ? ' class="metrics-judger-row"' : ''}>
        <td><strong>${isJudger ? '🔍 ' : ''}${esc(label)}</strong>${sharedTag}</td>
        <td>${formatElapsedLong(sd.elapsed_seconds)}</td>
        <td>${formatTokenCount(ts.prompt_tokens || 0)}</td>
        <td>${formatTokenCount(ts.completion_tokens || 0)}</td>
        <td>${_renderTh(ts.reasoning_tokens || 0)}</td>
        <td>${formatTokenCount(ts.total_tokens || 0)}</td>
      </tr>`;

      const subs = sd.sub_stages || {};
      for (const [subKey, subData] of Object.entries(subs)) {
        const subTs = subData.token_summary || {};
        const subLabel = _subStageLabel(key, subKey);
        html += `<tr class="metrics-sub-row">
          <td style="padding-left:24px;color:var(--text-2)">↳ ${esc(subLabel)}</td>
          <td>${formatElapsedLong(subData.elapsed_seconds)}</td>
          <td>${formatTokenCount(subTs.prompt_tokens || 0)}</td>
          <td>${formatTokenCount(subTs.completion_tokens || 0)}</td>
          <td>${_renderTh(subTs.reasoning_tokens || 0)}</td>
          <td>${formatTokenCount(subTs.total_tokens || 0)}</td>
        </tr>`;
      }
    }
    html += `</tbody></table></div>`;
  }

  // ── Time distribution bar chart (CSS-based) ──
  const _barColors = { characters: '#3b82f6', portraits: '#6366f1', storyboard: '#ec4899', camera_tree: '#14b8a6', key_elements: '#0ea5e9', duration_estimation: '#06b6d4', frames: '#f59e0b', videos: '#10b981', init: '#94a3b8', frames_and_videos: '#8b5cf6', auto_judger: '#e11d48' };
  if (stageEntries.length > 0 && stageTimeSum > 0) {
    html += `<div class="metrics-section">
      <div class="metrics-section-title">⏱ 耗时分布</div>
      <div class="metrics-bar-chart">`;
    for (const [key, sd] of stageEntries) {
      const pct = stageTimeSum > 0 ? ((sd.elapsed_seconds || 0) / stageTimeSum * 100) : 0;
      if (pct < 0.5) continue;
      const label = (stageLabels[key] || key) + (sd.from_shared ? ' (共享)' : '');
      const color = _barColors[key] || '#64748b';
      html += `<div class="metrics-bar-row">
        <div class="metrics-bar-label">${esc(label)}</div>
        <div class="metrics-bar-track">
          <div class="metrics-bar-fill" style="width:${pct.toFixed(1)}%;background:${color}${sd.from_shared ? ';opacity:.65' : ''}"></div>
        </div>
        <div class="metrics-bar-value">${formatElapsedLong(sd.elapsed_seconds)} (${pct.toFixed(0)}%)</div>
      </div>`;
    }
    html += `</div></div>`;
  }

  // ── Token distribution bar chart ──
  if (stageEntries.length > 0 && totalTokens > 0) {
    html += `<div class="metrics-section">
      <div class="metrics-section-title">🔤 Token 分布</div>
      <div class="metrics-bar-chart">`;
    for (const [key, sd] of stageEntries) {
      const ts = sd.token_summary || {};
      const stageTokens = ts.total_tokens || 0;
      const pct = totalTokens > 0 ? (stageTokens / totalTokens * 100) : 0;
      if (pct < 0.5) continue;
      const label = (stageLabels[key] || key) + (sd.from_shared ? ' (共享)' : '');
      const color = _barColors[key] || '#64748b';
      html += `<div class="metrics-bar-row">
        <div class="metrics-bar-label">${esc(label)}</div>
        <div class="metrics-bar-track">
          <div class="metrics-bar-fill" style="width:${pct.toFixed(1)}%;background:${color}${sd.from_shared ? ';opacity:.65' : ''}"></div>
        </div>
        <div class="metrics-bar-value">${formatTokenCount(stageTokens)} (${pct.toFixed(0)}%)</div>
      </div>`;
    }
    html += `</div></div>`;
  }

  // ── LLM call detail table ──
  if (tokenUsage.length > 0) {
    // Group by model
    const byModel = {};
    for (const u of tokenUsage) {
      const m = u.model || 'unknown';
      if (!byModel[m]) byModel[m] = { calls: 0, prompt: 0, completion: 0, total: 0, reasoning: 0 };
      byModel[m].calls++;
      byModel[m].prompt += u.prompt_tokens || 0;
      byModel[m].completion += u.completion_tokens || 0;
      byModel[m].total += u.total_tokens || 0;
      byModel[m].reasoning += u.reasoning_tokens || 0;
    }

    html += `<div class="metrics-section">
      <div class="metrics-section-title">🤖 模型调用统计</div>
      <table class="metrics-table">
        <thead><tr><th>模型</th><th>调用次数</th><th>Prompt</th><th>Completion</th><th>🧠 Thinking</th><th>Total</th></tr></thead>
        <tbody>`;
    for (const [model, info] of Object.entries(byModel)) {
      html += `<tr>
        <td><code>${esc(model)}</code></td>
        <td>${info.calls}</td>
        <td>${formatTokenCount(info.prompt)}</td>
        <td>${formatTokenCount(info.completion)}</td>
        <td>${_renderTh(info.reasoning)}</td>
        <td>${formatTokenCount(info.total)}</td>
      </tr>`;
    }
    html += `</tbody></table></div>`;

    // Recent calls (last 20)
    const recentCalls = tokenUsage.slice(-20).reverse();
    const _llmExportId = 'llm-export-' + (subName || '').replace(/\W/g, '_');
    html += `<div class="metrics-section">
      <div class="metrics-section-title" style="display:flex;align-items:center;gap:8px">📋 最近 LLM 调用记录 (最新 ${Math.min(20, tokenUsage.length)} 条)
        <button class="metrics-export-btn" id="${_llmExportId}" title="导出全部 LLM 调用记录为 JSON">导出 JSON</button>
      </div>
      <table class="metrics-table metrics-table-sm">
        <thead><tr><th>时间</th><th>阶段</th><th>子阶段</th><th>模型</th><th>Prompt</th><th>Completion</th><th>🧠 Thinking</th><th>Total</th></tr></thead>
        <tbody>`;
    for (const u of recentCalls) {
      const stageLabel = stageLabels[u.stage] || u.stage || '-';
      const subLabel = (u.stage === 'auto_judger' && judgerSubLabels[u.sub_key]) ? judgerSubLabels[u.sub_key] : (u.sub_key || '-');
      html += `<tr>
        <td style="white-space:nowrap">${esc(u.timestamp || '-')}</td>
        <td>${esc(stageLabel)}</td>
        <td>${esc(subLabel)}</td>
        <td><code style="font-size:11px">${esc(u.model || '-')}</code></td>
        <td>${formatTokenCount(u.prompt_tokens)}</td>
        <td>${formatTokenCount(u.completion_tokens)}</td>
        <td>${_renderTh(u.reasoning_tokens || 0)}</td>
        <td>${formatTokenCount(u.total_tokens)}</td>
      </tr>`;
    }
    html += `</tbody></table></div>`;
  }

  // ── Image / Video API call statistics ──
  if (apiCalls.length > 0) {
    const byApiModel = {};
    for (const c of apiCalls) {
      const key = `${c.api_type}||${c.model || 'unknown'}`;
      if (!byApiModel[key]) byApiModel[key] = { api_type: c.api_type, model: c.model || 'unknown', success: 0, failed: 0 };
      if (c.status === 'success') byApiModel[key].success++;
      else byApiModel[key].failed++;
    }

    html += `<div class="metrics-section">
      <div class="metrics-section-title">🎨🎬 生图 / 视频 API 调用统计</div>
      <table class="metrics-table">
        <thead><tr><th>类型</th><th>模型</th><th>成功</th><th>失败</th><th>合计</th></tr></thead>
        <tbody>`;
    const typeLabels = { image: '🎨 生图', video: '🎬 视频' };
    for (const info of Object.values(byApiModel)) {
      const total = info.success + info.failed;
      html += `<tr>
        <td>${typeLabels[info.api_type] || info.api_type}</td>
        <td><code>${esc(info.model)}</code></td>
        <td>${info.success}</td>
        <td>${info.failed ? '<span style="color:var(--red)">' + info.failed + '</span>' : '0'}</td>
        <td>${total}</td>
      </tr>`;
    }
    html += `</tbody></table></div>`;

    const recentApiCalls = apiCalls.slice(-30).reverse();
    const _apiExportId = 'api-export-' + (subName || '').replace(/\W/g, '_');
    html += `<div class="metrics-section">
      <div class="metrics-section-title" style="display:flex;align-items:center;gap:8px">📋 生图 / 视频 API 调用记录 (最新 ${Math.min(30, apiCalls.length)} 条)
        <button class="metrics-export-btn" id="${_apiExportId}" title="导出全部 API 调用记录为 JSON">导出 JSON</button>
      </div>
      <table class="metrics-table metrics-table-sm">
        <thead><tr><th>时间</th><th>类型</th><th>模型</th><th>阶段</th><th>子阶段</th><th>状态</th></tr></thead>
        <tbody>`;
    for (const c of recentApiCalls) {
      const apiLabel = typeLabels[c.api_type] || c.api_type || '-';
      const cStageLabel = stageLabels[c.stage] || c.stage || '-';
      const cSubLabel = c.sub_key || '-';
      const statusHtml = c.status === 'success'
        ? '<span style="color:var(--green,#22c55e)">✓ 成功</span>'
        : '<span style="color:var(--red,#ef4444)">✗ 失败</span>';
      html += `<tr>
        <td style="white-space:nowrap">${esc(c.timestamp || '-')}</td>
        <td>${apiLabel}</td>
        <td><code style="font-size:11px">${esc(c.model || '-')}</code></td>
        <td>${esc(cStageLabel)}</td>
        <td>${esc(cSubLabel)}</td>
        <td>${statusHtml}</td>
      </tr>`;
    }
    html += `</tbody></table></div>`;
  }

  html += `</div>`;
  return html;
}
