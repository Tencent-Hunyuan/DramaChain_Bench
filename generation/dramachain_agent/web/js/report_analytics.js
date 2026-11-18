/**
 * Report Analytics — Visual dashboard for final_report.json
 * Pure CSS/SVG charts, no external dependencies.
 */

/* ── media URL helper ──────────────────────────────────────── */
let _raMediaPrefix = '';
function _raUrl(item, field) {
  if (!item) return '';
  if (typeof item === 'string') {
    if (item.startsWith('http')) return item;
    return _raMediaPrefix ? `/media/${_raMediaPrefix}/${item}` : '';
  }
  if (item.cos_url) return item.cos_url;
  const lp = field ? item[field] : item.local_path;
  if (lp) {
    if (lp.startsWith('http')) return lp;
    return _raMediaPrefix ? `/media/${_raMediaPrefix}/${lp}` : '';
  }
  return '';
}

/* media ref resolver that also understands {url} objects (advanced-mode refs) */
function _raMediaUrl(m) {
  if (!m) return '';
  if (typeof m === 'string') return _raUrl(m);
  if (m.cos_url) return m.cos_url;
  if (m.url) return m.url.startsWith('http') ? m.url : _raUrl(m.url);
  if (m.local_path) return _raUrl(m);
  return '';
}

/* ── public entry ─────────────────────────────────────────── */
function renderReportAnalytics(report, mediaPrefix) {
  if (!report) return '';
  _raMediaPrefix = mediaPrefix || '';
  const meta       = report.meta || {};
  const chars      = report.characters || [];
  const shots      = report.shots || [];
  const sb         = report.storyboard || [];
  const camTree    = report.camera_tree || [];
  const fv         = report.final_video || {};
  const errors     = report.errors || [];
  const metrics    = report.metrics || null;
  const judgeLog   = report.adaptive_judge_log || null;
  const snapshots  = report.adaptive_snapshots || null;
  const subCfg     = report.subtask_config || null;
  const scriptRefImgs = report.script_reference_images || null;
  const keyElements = report.key_elements || null;

  return `
  <div class="ra-dashboard">
    ${_raHeader(meta)}
    ${_raScriptRefImages(scriptRefImgs)}
    ${_raSubtaskConfig(subCfg)}
    ${_raOverviewCards(meta, chars, shots, camTree, errors)}
    ${_raMetricsSummary(metrics, meta)}
    ${_raAdvancedMode(meta, shots, keyElements)}
    ${_raJudgeResultsOverview(chars, shots, judgeLog, subCfg)}
    ${_raSnapshotTimeline(snapshots, shots, chars, judgeLog, subCfg)}
    ${_raEditHistoryTimeline(chars, shots)}
    ${_raAdaptiveJudgeLog(judgeLog)}
    ${_raPipelineTimeline(meta)}
    ${_raShotAnalysis(shots)}
    ${_raVariationDonut(shots)}
    ${_raPromptLengthChart(shots)}
    ${_raCharacterSummary(chars)}
    ${_raCameraTreeMini(camTree, shots)}
    ${_raAssetInventory(shots, fv, keyElements)}
    ${_raErrorPanel(errors)}
  </div>`;
}

/* ── header ───────────────────────────────────────────────── */
function _raHeader(meta) {
  const taskId = meta.task_id || '—';
  const genAt  = meta.generated_at || '';
  const stage  = meta.completed_stage || '—';
  const early  = meta.stopped_early ? `<span class="ra-badge ra-badge-warn">提前停止 @ ${meta.requested_stop_stage || stage}</span>` : '';
  const scriptId = meta.script_id || '';
  const scriptName = meta.script_name || '';
  const cats = [meta.category1, meta.category2, meta.category3].filter(Boolean);
  const tags = Array.isArray(meta.tags) ? meta.tags : [];
  const scriptMeta = (scriptId || scriptName)
    ? `<div class="ra-header-script">
        ${scriptId ? `<span class="ra-badge ra-badge-neutral">📜 ${esc(scriptId)}</span>` : ''}
        ${scriptName ? `<span style="font-weight:600;color:var(--text-0)">${esc(scriptName)}</span>` : ''}
        ${cats.length ? `<span style="font-size:12px;color:var(--text-2)">${cats.map(c => esc(c)).join(' / ')}</span>` : ''}
        ${tags.length ? tags.map(t => `<span class="ra-badge ra-badge-info" style="font-size:10px">${esc(t)}</span>`).join('') : ''}
      </div>` : '';
  return `<div class="ra-header">
    <div class="ra-header-left">
      <div class="ra-header-title">📊 报告可视化分析</div>
      <div class="ra-header-sub">${esc(taskId)}</div>
      ${scriptMeta}
    </div>
    <div class="ra-header-right">
      ${early}
      <span class="ra-badge ra-badge-info">${esc(stage)}</span>
      ${genAt ? `<span class="ra-header-time">${esc(genAt)}</span>` : ''}
    </div>
  </div>`;
}

/* ── script reference images ──────────────────────────────── */
function _raScriptRefImages(imgs) {
  if (!imgs || !Array.isArray(imgs) || !imgs.length) return '';
  return `<div class="ra-section">
    <div class="ra-section-title">🖼️ 剧本参考图片 <span style="font-size:12px;color:var(--text-2);font-weight:400;margin-left:8px">${imgs.length} 张</span></div>
    <div class="ra-sri-grid">
      ${imgs.map(img => {
        const url = img.cos_url || img.preview_url || _raUrl(img) || '';
        const desc = img.description || img.filename || img.id || '';
        if (!url) return '';
        return `<div class="ra-sri-item">
          <img src="${esc(url)}" class="ra-sri-img" onclick="openImg(this.src)" loading="lazy">
          ${desc ? `<div class="ra-sri-desc">${esc(desc)}</div>` : ''}
        </div>`;
      }).join('')}
    </div>
  </div>`;
}

/* ── overview cards ───────────────────────────────────────── */
function _raOverviewCards(meta, chars, shots, camTree, errors) {
  const totalFrameCands = shots.reduce((s, sh) => {
    return s + (sh.first_frame?.candidates?.length || 0) + (sh.last_frame?.candidates?.length || 0);
  }, 0);
  const totalVideoCands = shots.reduce((s, sh) => s + (sh.video?.candidates?.length || 0), 0);
  const hasVideo = shots.some(sh => sh.video?.cos_url || sh.video?.local_path);
  const cards = [
    { icon: '🎬', label: '分镜数', value: shots.length, color: 'var(--blue)' },
    { icon: '👤', label: '角色数', value: chars.length, color: 'var(--purple)' },
    { icon: '📷', label: '摄像机', value: camTree.length, color: 'var(--green)' },
    { icon: '🖼️', label: '帧候选', value: totalFrameCands, color: 'var(--yellow)' },
    { icon: '🎞️', label: '视频候选', value: totalVideoCands, color: '#e06c75' },
    { icon: errors.length ? '⚠️' : '✅', label: errors.length ? '错误' : '无错误', value: errors.length || '—', color: errors.length ? 'var(--red)' : 'var(--green)' },
  ];
  return `<div class="ra-cards">${cards.map((c, i) => `
    <div class="ra-card" style="--ra-accent:${c.color};animation-delay:${i * 60}ms">
      <div class="ra-card-icon">${c.icon}</div>
      <div class="ra-card-value">${c.value}</div>
      <div class="ra-card-label">${c.label}</div>
    </div>`).join('')}
  </div>`;
}

/* ── pipeline timeline ────────────────────────────────────── */
function _raPipelineTimeline(meta) {
  const stages = [
    { key: 'characters', label: '角色肖像', icon: '🎨' },
    { key: 'frames',     label: '首尾帧',   icon: '🖼️' },
    { key: 'videos',     label: '分镜视频', icon: '🎬' },
    { key: 'final',      label: '最终视频', icon: '🎞️' },
    { key: 'export',     label: '导出报告', icon: '📋' },
  ];
  const completed = meta.completed_stage || '';
  const stoppedEarly = meta.stopped_early;
  const stageOrder = ['characters', 'frames', 'videos', 'final', 'export'];
  const completedIdx = stageOrder.indexOf(completed);

  return `<div class="ra-section">
    <div class="ra-section-title">🔄 Pipeline 执行阶段</div>
    <div class="ra-timeline">
      ${stages.map((s, i) => {
        const done = i <= completedIdx;
        const isCurrent = i === completedIdx;
        const stopped = isCurrent && stoppedEarly;
        const cls = done ? (stopped ? 'ra-tl-node done stopped' : 'ra-tl-node done') : 'ra-tl-node';
        return `<div class="${cls}" style="animation-delay:${i * 120}ms">
          <div class="ra-tl-dot">${done ? '✓' : s.icon}</div>
          <div class="ra-tl-label">${s.label}</div>
          ${stopped ? '<div class="ra-tl-stop">⏹ 停止</div>' : ''}
        </div>`;
      }).join('<div class="ra-tl-line"></div>')}
    </div>
  </div>`;
}

/* ── shot analysis table ──────────────────────────────────── */
function _raShotAnalysis(shots) {
  if (!shots.length) return '';
  const rows = shots.map(sh => {
    const sd = sh.shot_description || {};
    const vd = sd.visual_desc || '';
    const md = sd.motion_desc || '';
    const ad = sd.audio_desc || '';
    const vp = sh.video?.actual_prompt || '';
    const ffCands = sh.first_frame?.candidates?.length || 0;
    const lfCands = sh.last_frame?.candidates?.length || 0;
    const vidCands = sh.video?.candidates?.length || 0;
    const hasVid = !!(sh.video?.cos_url || sh.video?.local_path);
    const varType = sd.variation_type || '—';
    return { idx: sh.idx, cam: sd.cam_idx, varType, vdLen: vd.length, mdLen: md.length, adLen: ad.length, vpLen: vp.length, ffCands, lfCands, vidCands, hasVid, isLast: sd.is_last };
  });

  return `<div class="ra-section">
    <div class="ra-section-title">🎬 分镜详细分析</div>
    <div class="ra-table-wrap">
      <table class="ra-table">
        <thead><tr>
          <th>Shot</th><th>CAM</th><th>类型</th>
          <th>visual_desc</th><th>motion_desc</th><th>audio_desc</th><th>video_prompt</th>
          <th>首帧候选</th><th>尾帧候选</th><th>视频候选</th><th>视频</th>
        </tr></thead>
        <tbody>${rows.map(r => `<tr>
          <td><span class="ra-shot-idx">${r.idx}</span>${r.isLast ? ' <span class="ra-badge ra-badge-red" style="font-size:9px">末</span>' : ''}</td>
          <td>${r.cam ?? '—'}</td>
          <td><span class="ra-var-badge ra-var-${r.varType}">${r.varType}</span></td>
          <td>${r.vdLen}<span class="ra-unit">字</span></td>
          <td>${r.mdLen}<span class="ra-unit">字</span></td>
          <td>${r.adLen}<span class="ra-unit">字</span></td>
          <td>${r.vpLen}<span class="ra-unit">字</span></td>
          <td>${r.ffCands}</td>
          <td>${r.lfCands}</td>
          <td>${r.vidCands}</td>
          <td>${r.hasVid ? '<span style="color:var(--green)">✓</span>' : '<span style="color:var(--text-3)">—</span>'}</td>
        </tr>`).join('')}</tbody>
      </table>
    </div>
  </div>`;
}

/* ── variation type donut ─────────────────────────────────── */
function _raVariationDonut(shots) {
  if (!shots.length) return '';
  const counts = {};
  shots.forEach(sh => {
    const vt = (sh.shot_description || {}).variation_type || 'unknown';
    counts[vt] = (counts[vt] || 0) + 1;
  });
  const total = shots.length;
  const colors = { small: '#58a6ff', medium: '#d29922', large: '#f85149', unknown: '#8b949e' };
  const labels = { small: '小幅变化', medium: '中等变化', large: '大幅变化', unknown: '未知' };

  // Build SVG donut
  const R = 60, CX = 70, CY = 70, STROKE = 18;
  const C = 2 * Math.PI * R;
  let offset = 0;
  const arcs = Object.entries(counts).map(([k, v]) => {
    const pct = v / total;
    const dash = pct * C;
    const gap = C - dash;
    const arc = `<circle cx="${CX}" cy="${CY}" r="${R}" fill="none" stroke="${colors[k] || '#8b949e'}"
      stroke-width="${STROKE}" stroke-dasharray="${dash} ${gap}" stroke-dashoffset="${-offset}"
      class="ra-donut-arc" style="animation-delay:${offset / C * 600}ms" />`;
    offset += dash;
    return arc;
  });

  const legend = Object.entries(counts).map(([k, v]) =>
    `<div class="ra-legend-item">
      <span class="ra-legend-dot" style="background:${colors[k] || '#8b949e'}"></span>
      <span class="ra-legend-label">${labels[k] || k}</span>
      <span class="ra-legend-val">${v} <span class="ra-unit">(${(v / total * 100).toFixed(0)}%)</span></span>
    </div>`
  ).join('');

  return `<div class="ra-section ra-section-row">
    <div class="ra-section-half">
      <div class="ra-section-title">📊 分镜类型分布</div>
      <div class="ra-donut-wrap">
        <svg viewBox="0 0 140 140" class="ra-donut-svg">
          ${arcs.join('')}
          <text x="${CX}" y="${CY - 6}" text-anchor="middle" class="ra-donut-center-num">${total}</text>
          <text x="${CX}" y="${CY + 12}" text-anchor="middle" class="ra-donut-center-label">分镜</text>
        </svg>
        <div class="ra-legend">${legend}</div>
      </div>
    </div>
    <div class="ra-section-half">
      ${_raCandidateBar(shots)}
    </div>
  </div>`;
}

/* ── candidate bar chart ──────────────────────────────────── */
function _raCandidateBar(shots) {
  if (!shots.length) return '';
  const data = shots.map(sh => ({
    idx: sh.idx,
    ff: sh.first_frame?.candidates?.length || 0,
    lf: sh.last_frame?.candidates?.length || 0,
    vid: sh.video?.candidates?.length || 0,
  }));
  const maxVal = Math.max(1, ...data.map(d => Math.max(d.ff, d.lf, d.vid)));

  return `<div>
    <div class="ra-section-title">🎰 各 Shot 候选数量</div>
    <div class="ra-bar-chart">
      ${data.map((d, i) => `<div class="ra-bar-group" style="animation-delay:${i * 80}ms">
        <div class="ra-bar-label">Shot ${d.idx}</div>
        <div class="ra-bars">
          <div class="ra-bar ra-bar-ff" style="--bar-pct:${d.ff / maxVal * 100}%" title="首帧 ${d.ff}"><span>${d.ff}</span></div>
          <div class="ra-bar ra-bar-lf" style="--bar-pct:${d.lf / maxVal * 100}%" title="尾帧 ${d.lf}"><span>${d.lf}</span></div>
          <div class="ra-bar ra-bar-vid" style="--bar-pct:${d.vid / maxVal * 100}%" title="视频 ${d.vid}"><span>${d.vid}</span></div>
        </div>
      </div>`).join('')}
      <div class="ra-bar-legend">
        <span><span class="ra-legend-dot" style="background:var(--blue)"></span>首帧</span>
        <span><span class="ra-legend-dot" style="background:var(--purple)"></span>尾帧</span>
        <span><span class="ra-legend-dot" style="background:var(--green)"></span>视频</span>
      </div>
    </div>
  </div>`;
}

/* ── prompt length chart ──────────────────────────────────── */
function _raPromptLengthChart(shots) {
  if (!shots.length) return '';
  const data = shots.map(sh => {
    const sd = sh.shot_description || {};
    return {
      idx: sh.idx,
      visual: (sd.visual_desc || '').length,
      motion: (sd.motion_desc || '').length,
      audio: (sd.audio_desc || '').length,
      prompt: (sh.video?.actual_prompt || '').length,
    };
  });
  const maxLen = Math.max(1, ...data.flatMap(d => [d.visual, d.motion, d.audio, d.prompt]));

  return `<div class="ra-section">
    <div class="ra-section-title">📝 各 Shot 描述长度对比</div>
    <div class="ra-hbar-chart">
      ${data.map((d, i) => `<div class="ra-hbar-row" style="animation-delay:${i * 100}ms">
        <div class="ra-hbar-label">Shot ${d.idx}</div>
        <div class="ra-hbar-stack">
          <div class="ra-hbar" style="width:${d.visual / maxLen * 100}%;background:var(--blue)" title="visual_desc: ${d.visual}字"></div>
          <div class="ra-hbar" style="width:${d.motion / maxLen * 100}%;background:var(--green)" title="motion_desc: ${d.motion}字"></div>
          <div class="ra-hbar" style="width:${d.audio / maxLen * 100}%;background:var(--yellow)" title="audio_desc: ${d.audio}字"></div>
          <div class="ra-hbar" style="width:${d.prompt / maxLen * 100}%;background:var(--purple)" title="video_prompt: ${d.prompt}字"></div>
        </div>
        <div class="ra-hbar-vals">${d.visual + d.motion + d.audio}<span class="ra-unit">字</span></div>
      </div>`).join('')}
      <div class="ra-bar-legend" style="margin-top:10px">
        <span><span class="ra-legend-dot" style="background:var(--blue)"></span>visual_desc</span>
        <span><span class="ra-legend-dot" style="background:var(--green)"></span>motion_desc</span>
        <span><span class="ra-legend-dot" style="background:var(--yellow)"></span>audio_desc</span>
        <span><span class="ra-legend-dot" style="background:var(--purple)"></span>video_prompt</span>
      </div>
    </div>
  </div>`;
}

/* ── character summary ────────────────────────────────────── */
function _raCharacterSummary(chars) {
  if (!chars.length) return '';
  return `<div class="ra-section">
    <div class="ra-section-title">👤 角色概览</div>
    <div class="ra-char-grid">
      ${chars.map((c, i) => {
        const p = c.portraits || {};
        const frontUrl = _raUrl(p.front);
        const views = ['front', 'side', 'back'].filter(v => _raUrl(p[v]));
        const candsTotal = views.reduce((s, v) => s + (p[v]?.candidates?.length || 0), 0);
        return `<div class="ra-char-card" style="animation-delay:${i * 100}ms">
          <div class="ra-char-avatar">
            ${frontUrl ? `<img src="${esc(frontUrl)}" alt="${esc(c.name)}" onerror="this.style.display='none';this.nextElementSibling.style.display='flex'">` : ''}
            <div class="ra-char-avatar-placeholder" ${frontUrl ? 'style="display:none"' : ''}>👤</div>
          </div>
          <div class="ra-char-info">
            <div class="ra-char-name">${esc(c.name)}</div>
            <div class="ra-char-meta">
              <span>${views.length}/3 视图</span>
              ${candsTotal ? `<span>${candsTotal} 候选</span>` : ''}
            </div>
            ${c.static_features ? `<div class="ra-char-feat" title="${esc(c.static_features)}">${esc(c.static_features.slice(0, 60))}${c.static_features.length > 60 ? '…' : ''}</div>` : ''}
          </div>
        </div>`;
      }).join('')}
    </div>
  </div>`;
}

/* ── camera tree — SVG interactive node graph ────────────── */
function _raCameraTreeMini(camTree, shots) {
  if (!camTree.length) return '';
  _cgNodes = camTree;

  const map = {};
  camTree.forEach(n => { map[n.idx] = { ...n, children: [] }; });
  const roots = [];
  camTree.forEach(n => {
    if (n.parent_cam_idx == null) roots.push(map[n.idx]);
    else if (map[n.parent_cam_idx]) map[n.parent_cam_idx].children.push(map[n.idx]);
    else roots.push(map[n.idx]);
  });

  const layers = [];
  let queue = [...roots];
  while (queue.length) {
    layers.push([...queue]);
    const next = [];
    queue.forEach(n => next.push(...n.children));
    queue = next;
  }

  const NODE_W = 120, NODE_H = 48, GAP_X = 32, GAP_Y = 80;
  const maxPerLayer = Math.max(1, ...layers.map(l => l.length));
  const totalW = Math.max(400, maxPerLayer * (NODE_W + GAP_X) - GAP_X + 60);
  const totalH = layers.length * (NODE_H + GAP_Y) - GAP_Y + 60;

  const pos = {};
  layers.forEach((layer, li) => {
    const rowW = layer.length * (NODE_W + GAP_X) - GAP_X;
    const startX = (totalW - rowW) / 2;
    layer.forEach((n, ni) => {
      pos[n.idx] = {
        x: startX + ni * (NODE_W + GAP_X),
        y: 30 + li * (NODE_H + GAP_Y),
      };
    });
  });

  let edgesSvg = '';
  camTree.forEach(n => {
    if (n.parent_cam_idx == null || !pos[n.parent_cam_idx]) return;
    const p = pos[n.parent_cam_idx], c = pos[n.idx];
    const px = p.x + NODE_W / 2, py = p.y + NODE_H;
    const cx = c.x + NODE_W / 2, cy = c.y;
    const my = (py + cy) / 2;
    const full = n.is_parent_fully_covers_child;
    edgesSvg += `<path data-cg-edge="${n.parent_cam_idx}-${n.idx}"
      d="M${px},${py} C${px},${my} ${cx},${my} ${cx},${cy}"
      fill="none" stroke="${full ? 'var(--green)' : 'var(--orange)'}"
      stroke-width="${full ? 2 : 1.5}" ${full ? '' : 'stroke-dasharray="6 3"'}
      opacity="0.6" class="ra-cg-edge"/>`;
  });

  let nodesSvg = '';
  camTree.forEach(n => {
    const p = pos[n.idx]; if (!p) return;
    const shotBadges = (n.active_shot_idxs || []).slice(0, 4).map(si => `S${si}`).join(' ');
    const extra = (n.active_shot_idxs || []).length > 4 ? ` +${n.active_shot_idxs.length - 4}` : '';
    nodesSvg += `<g data-cg-node="${n.idx}" class="ra-cg-node-g" style="cursor:default"
      onmouseenter="_cgHover(${n.idx},true)" onmouseleave="_cgHover(${n.idx},false)">
      <rect x="${p.x}" y="${p.y}" width="${NODE_W}" height="${NODE_H}" rx="8"
        fill="var(--bg-1)" stroke="var(--border)" stroke-width="1.5" class="ra-cg-rect"/>
      <text x="${p.x + NODE_W / 2}" y="${p.y + 18}" text-anchor="middle"
        fill="var(--text-0)" font-size="13" font-weight="700">CAM ${n.idx}</text>
      <text x="${p.x + NODE_W / 2}" y="${p.y + 34}" text-anchor="middle"
        fill="var(--blue)" font-size="10">${esc(shotBadges + extra)}</text>
    </g>`;
  });

  const legendHtml = `<div class="ra-cg-legend">
    <span><span style="display:inline-block;width:18px;height:2px;background:var(--green);vertical-align:middle;margin-right:4px"></span>完全覆盖</span>
    <span><span style="display:inline-block;width:18px;height:2px;background:var(--orange);vertical-align:middle;margin-right:4px;border-top:1.5px dashed var(--orange);height:0"></span>部分覆盖</span>
  </div>`;

  return `<div class="ra-section">
    <div class="ra-section-title">📷 摄像机树结构 <span style="font-size:12px;color:var(--text-2);font-weight:400;margin-left:8px">${camTree.length} 个节点 · ${layers.length} 层</span></div>
    ${legendHtml}
    <div class="ra-cg-wrap" style="overflow-x:auto;position:relative">
      <svg viewBox="0 0 ${totalW} ${totalH}" class="ra-cg-svg"
        style="width:${totalW}px;min-width:100%;height:${totalH}px">
        ${edgesSvg}${nodesSvg}
      </svg>
      <div id="ra-cg-tooltip" class="ra-cg-tooltip" style="display:none"></div>
    </div>
  </div>`;
}

var _cgNodes = [];

function _cgHover(idx, on) {
  document.querySelectorAll('[data-cg-edge]').forEach(el => {
    const parts = el.dataset.cgEdge.split('-');
    if (Number(parts[0]) === idx || Number(parts[1]) === idx) {
      el.style.opacity = on ? '1' : '0.6';
      el.style.strokeWidth = on ? '3' : '';
    }
  });
  const g = document.querySelector(`[data-cg-node="${idx}"]`);
  const rect = g ? g.querySelector('.ra-cg-rect') : null;
  if (rect) rect.style.stroke = on ? 'var(--blue)' : '';

  const tip = document.getElementById('ra-cg-tooltip');
  if (!tip) return;

  if (!on) { tip.style.display = 'none'; return; }

  if (!g || !rect) return;
  const wrap = tip.parentElement;
  if (!wrap) return;

  const svgEl = wrap.querySelector('svg');
  const svgRect = svgEl.getBoundingClientRect();
  const wrapRect = wrap.getBoundingClientRect();
  const nr = rect.getBBox();
  const scaleX = svgRect.width / (svgEl.viewBox.baseVal.width || 1);
  const scaleY = svgRect.height / (svgEl.viewBox.baseVal.height || 1);
  const left = (nr.x + nr.width) * scaleX + svgRect.left - wrapRect.left + wrap.scrollLeft + 8;
  const top = (nr.y + nr.height / 2) * scaleY + svgRect.top - wrapRect.top + wrap.scrollTop;

  const node = _cgFindNode(idx);
  if (!node) { tip.style.display = 'none'; return; }

  const shotList = (node.active_shot_idxs || []).map(s => `<span class="ra-mini-shot">S${s}</span>`).join(' ') || '无';
  const cover = node.is_parent_fully_covers_child;
  tip.innerHTML = `<div class="ra-cg-tip-title">CAM ${node.idx}</div>
    <div class="ra-cg-tip-row"><span>关联 Shots:</span>${shotList}</div>
    ${node.parent_cam_idx != null ? `<div class="ra-cg-tip-row"><span>父节点:</span>CAM ${node.parent_cam_idx} (Shot ${node.parent_shot_idx ?? '?'})</div>` : '<div class="ra-cg-tip-row"><span>根节点</span></div>'}
    ${cover != null ? `<div class="ra-cg-tip-row"><span>覆盖:</span>${cover ? '✅ 完全覆盖' : '⚠️ 部分覆盖'}</div>` : ''}
    ${node.reason ? `<div class="ra-cg-tip-reason">${esc(node.reason)}</div>` : ''}
    ${node.missing_info ? `<div class="ra-cg-tip-missing">缺失: ${esc(node.missing_info)}</div>` : ''}`;
  tip.style.left = left + 'px';
  tip.style.top = top + 'px';
  tip.style.display = '';
  tip.style.transform = 'translateY(-50%)';
}

function _cgFindNode(idx) {
  return _cgNodes.find(n => n.idx === idx) || null;
}

/* ── asset inventory ──────────────────────────────────────── */
function _raAssetInventory(shots, fv, keyElements) {
  let totalImages = 0, totalVideos = 0, cosUrls = 0, advImages = 0;
  const _cnt = (m) => { if (_raMediaUrl(m)) { advImages++; totalImages++; if (m && m.cos_url) cosUrls++; } };
  shots.forEach(sh => {
    if (_raUrl(sh.first_frame)) { totalImages++; cosUrls++; }
    if (_raUrl(sh.last_frame)) { totalImages++; cosUrls++; }
    totalImages += (sh.first_frame?.candidates?.length || 0);
    totalImages += (sh.last_frame?.candidates?.length || 0);
    if (_raUrl(sh.video)) { totalVideos++; cosUrls++; }
    totalVideos += (sh.video?.candidates?.length || 0);
    if (sh.transition_video_cos_url || sh.transition_video_local_path) { totalVideos++; cosUrls++; }
    if (sh.new_camera_image_cos_url || sh.new_camera_image_local_path) { totalImages++; cosUrls++; }
    // 高级模式媒体（合成图 / 切片 / 参考图集 / 继承候选）
    if (sh.composite_grid) _cnt(sh.composite_grid);
    (sh.grid_panels || []).forEach(_cnt);
    (sh.multiref_references || []).forEach(_cnt);
    (sh.grid_video_references || []).forEach(_cnt);
    (sh.inherit_candidates || []).forEach(_cnt);
  });
  // 关键元素（场景/道具）参考图
  (keyElements || []).forEach(el => {
    Object.values(el.image_views || {}).forEach(_cnt);
  });
  if (_raUrl(fv)) { totalVideos++; cosUrls++; }

  const items = [
    { icon: '🖼️', label: '图片资产', value: totalImages, sub: '首尾帧 + 候选 + 高级模式' },
    { icon: '🎬', label: '视频资产', value: totalVideos, sub: '分镜视频 + 候选 + 过渡' },
    { icon: '☁️', label: '对象存储链接', value: cosUrls, sub: '已上传到对象存储' },
  ];
  if (advImages > 0) {
    items.splice(1, 0, { icon: '🧩', label: '高级模式图', value: advImages, sub: '合成图/切片/关键元素' });
  }

  return `<div class="ra-section">
    <div class="ra-section-title">📦 资产清单</div>
    <div class="ra-asset-grid">
      ${items.map((it, i) => `<div class="ra-asset-card" style="animation-delay:${i * 80}ms">
        <div class="ra-asset-icon">${it.icon}</div>
        <div class="ra-asset-val">${it.value}</div>
        <div class="ra-asset-label">${it.label}</div>
        <div class="ra-asset-sub">${it.sub}</div>
      </div>`).join('')}
    </div>
  </div>`;
}

/* ── advanced generation modes (grid2v / keyframe2v / multiref / smartref) ─ */
const _RA_MODE_LABELS = {
  standard: '标准首尾帧',
  grid: '宫格合成图 grid2v',
  multiref: '多参考生视频 multiref2v',
  smartref: '智能继承参考 smartref2v',
};

function _raModeLabel(meta) {
  const mode = meta.advanced_video_mode || 'standard';
  if (mode === 'grid' && meta.multi_panel_strategy === 'keyframe2v') {
    return '分镜关键帧 keyframe2v';
  }
  return _RA_MODE_LABELS[mode] || mode;
}

function _raShotHasAdvanced(sh) {
  return !!(
    sh.composite_grid ||
    (sh.grid_panels && sh.grid_panels.length) ||
    (sh.grid_video_references && sh.grid_video_references.length) ||
    (sh.multiref_references && sh.multiref_references.length) ||
    (sh.inherit_candidates && sh.inherit_candidates.length) ||
    (sh.internal_cuts && sh.internal_cuts.length)
  );
}

function _raRefThumb(m, label) {
  const url = _raMediaUrl(m);
  if (!url) return '';
  const cap = label ? `<div style="font-size:10px;color:var(--text-2);margin-top:3px;text-align:center;max-width:120px;word-break:break-word">${esc(label)}</div>` : '';
  return `<div style="display:flex;flex-direction:column;align-items:center">
    <img src="${esc(url)}" onclick="openImg(this.src)" loading="lazy"
      style="height:78px;border-radius:6px;border:1px solid var(--border);object-fit:cover;cursor:pointer">
    ${cap}
  </div>`;
}

function _raKeyElementsBlock(keyElements) {
  if (!keyElements || !keyElements.length) return '';
  const renderEl = (el) => {
    const views = el.views || Object.keys(el.image_views || {});
    const imgs = views.map(v => {
      const m = (el.image_views || {})[v];
      return _raRefThumb(m, v);
    }).filter(Boolean).join('');
    const isScene = el.type === 'scene';
    return `<div style="border:1px solid var(--border);border-radius:10px;padding:12px;background:var(--bg-1)">
      <div style="display:flex;align-items:center;gap:8px;margin-bottom:6px">
        <span class="ra-badge ${isScene ? 'ra-badge-info' : 'ra-badge-neutral'}">${isScene ? '🏞️ 场景' : '📦 道具'}</span>
        <span style="font-weight:600;color:var(--text-0)">${esc(el.name || el.element_id || '')}</span>
        ${el._inherited ? '<span class="ra-badge ra-badge-warn">复用</span>' : ''}
      </div>
      ${el.slugline ? `<div style="font-size:11px;color:var(--text-2);margin-bottom:4px">${esc(el.slugline)}</div>` : ''}
      ${el.description ? `<div style="font-size:12px;color:var(--text-1);margin-bottom:8px;line-height:1.4">${esc(el.description)}</div>` : ''}
      <div style="display:flex;gap:10px;flex-wrap:wrap">${imgs || '<span style="font-size:12px;color:var(--text-3)">（无参考图）</span>'}</div>
    </div>`;
  };
  return `<div style="margin-bottom:16px">
    <div class="ra-section-title" style="font-size:14px">🧩 关键元素参考图 <span style="font-size:12px;color:var(--text-2);font-weight:400">${keyElements.length} 个</span></div>
    <div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(280px,1fr));gap:12px">
      ${keyElements.map(renderEl).join('')}
    </div>
  </div>`;
}

function _raAdvancedShotCard(sh) {
  const idx = sh.idx;
  const blocks = [];

  // grid2v 合成图
  if (sh.composite_grid) {
    const u = _raMediaUrl(sh.composite_grid);
    if (u) {
      const meta = sh.composite_grid_meta || {};
      const dim = (meta.grid_rows && meta.grid_cols) ? ` ${meta.grid_rows}×${meta.grid_cols}` : '';
      blocks.push(`<div>
        <div style="font-size:11px;color:var(--text-2);margin-bottom:4px">宫格合成图${dim}</div>
        <img src="${esc(u)}" onclick="openImg(this.src)" loading="lazy"
          style="max-height:150px;border-radius:8px;border:1px solid var(--border);cursor:pointer">
      </div>`);
    }
  }

  // multiref / grid 视频参考图集合
  const vrefs = sh.multiref_references || sh.grid_video_references || [];
  if (vrefs.length) {
    const title = sh.multiref_references
      ? 'multiref 参考图集'
      : (sh.grid_video_route === 'keyframe2v' ? 'keyframe2v 关键帧' : 'grid2v 切片');
    blocks.push(`<div>
      <div style="font-size:11px;color:var(--text-2);margin-bottom:4px">${esc(title)} (${vrefs.length})</div>
      <div style="display:flex;gap:8px;flex-wrap:wrap">${vrefs.map(r => _raRefThumb(r, r.label)).filter(Boolean).join('')}</div>
    </div>`);
  } else if (sh.grid_panels && sh.grid_panels.length) {
    // 无 video 参考记录时回退展示切片图
    blocks.push(`<div>
      <div style="font-size:11px;color:var(--text-2);margin-bottom:4px">宫格切片 (${sh.grid_panels.length})</div>
      <div style="display:flex;gap:8px;flex-wrap:wrap">${sh.grid_panels.map((p, i) => _raRefThumb(p, `#${i + 1}`)).filter(Boolean).join('')}</div>
    </div>`);
  }

  // smartref 继承候选帧
  if (sh.inherit_candidates && sh.inherit_candidates.length) {
    const cc = sh.continuation_choice || {};
    const chosen = (typeof cc.chosen_index === 'number') ? cc.chosen_index : null;
    const inh = cc.should_inherit ? '✓ 继承' : '✗ 不继承';
    blocks.push(`<div>
      <div style="font-size:11px;color:var(--text-2);margin-bottom:4px">smartref 继承候选 (${sh.inherit_candidates.length}) · ${esc(inh)}${chosen !== null ? ` · 选中 #${chosen}` : ''}</div>
      <div style="display:flex;gap:8px;flex-wrap:wrap">${sh.inherit_candidates.map((p, i) => _raRefThumb(p, chosen === i ? `#${i} ✓` : `#${i}`)).filter(Boolean).join('')}</div>
    </div>`);
  }

  // 生成视频
  const vurl = _raMediaUrl(sh.video);
  const videoBlock = vurl
    ? `<div><div style="font-size:11px;color:var(--text-2);margin-bottom:4px">生成视频</div>
        <video src="${esc(vurl)}" controls preload="metadata" style="max-height:150px;border-radius:8px;border:1px solid var(--border)"></video></div>`
    : '<div style="font-size:12px;color:var(--text-3);align-self:center">（无视频）</div>';

  if (!blocks.length && !vurl) return '';

  return `<div style="border:1px solid var(--border);border-radius:10px;padding:12px;background:var(--bg-1)">
    <div style="display:flex;align-items:center;gap:8px;margin-bottom:8px">
      <span class="ra-shot-idx">${idx}</span>
      ${sh.video_mode ? `<span class="ra-badge ra-badge-neutral" style="font-size:9px">${esc(sh.video_mode)}</span>` : ''}
      ${sh.video_prompt_moderation_rewrite ? '<span class="ra-badge ra-badge-warn" style="font-size:9px">审核改写</span>' : ''}
    </div>
    <div style="display:flex;gap:16px;flex-wrap:wrap;align-items:flex-start">${blocks.join('')}${videoBlock}</div>
  </div>`;
}

function _raAdvancedMode(meta, shots, keyElements) {
  const mode = meta.advanced_video_mode || 'standard';
  const advShots = (shots || []).filter(_raShotHasAdvanced);
  const hasKE = keyElements && keyElements.length;
  // 标准 / 默认 grid（无任何高级产物）任务不渲染本节，避免噪音。
  if (!advShots.length && !hasKE) return '';

  return `<div class="ra-section">
    <div class="ra-section-title">🎛️ 高级生成模式产物
      <span class="ra-badge ra-badge-info" style="margin-left:8px">${esc(_raModeLabel(meta))}</span>
    </div>
    ${_raKeyElementsBlock(keyElements)}
    ${advShots.length ? `<div style="display:flex;flex-direction:column;gap:12px">
      ${advShots.map(_raAdvancedShotCard).filter(Boolean).join('')}
    </div>` : ''}
  </div>`;
}

/* paradigm-aware stage label/color maps (shared shape with metrics.js) */
function _raStageLabels(mode, strategy) {
  // frames 阶段在不同生成范式下产出物不同：标准=首尾帧；grid2v=宫格合成图；
  // keyframe2v=分镜关键帧；multiref/smartref 跳过 frames（不会出现该阶段）。
  let framesLabel = '帧图生成';
  let fvLabel = '帧图+视频';
  if (mode === 'grid') {
    if (strategy === 'keyframe2v') { framesLabel = '关键帧生成'; fvLabel = '关键帧+视频'; }
    else { framesLabel = '宫格合成图生成'; fvLabel = '宫格图+视频'; }
  }
  return {
    init: '初始化', characters: '角色提取', portraits: '肖像生成',
    storyboard: '分镜设计', camera_tree: '摄像机树',
    key_elements: '关键元素生成', duration_estimation: '时长估算',
    frames: framesLabel, videos: '视频生成',
    frames_and_videos: fvLabel, auto_judger: 'Auto-Judger',
  };
}

function _raSubStageLabel(stageKey, subKey, judgerSubLabels) {
  if (stageKey === 'auto_judger' && judgerSubLabels[subKey]) return judgerSubLabels[subKey];
  if (typeof subKey !== 'string') return String(subKey);
  if (subKey.startsWith('camera_shots_')) return `机位组 ${subKey.slice('camera_shots_'.length)}`;
  if (subKey.startsWith('shot_')) return `Shot ${subKey.slice('shot_'.length)}`;
  return subKey;  // char_* 等已是可读名称
}

/* ── metrics summary ──────────────────────────────────────── */
function _raMetricsSummary(metrics, meta) {
  if (!metrics) return '';
  const _mode = (meta && meta.advanced_video_mode) || 'standard';
  const _strategy = (meta && meta.multi_panel_strategy) || '';
  const fmtTime = (s) => {
    if (s >= 3600) return `${(s / 3600).toFixed(1)}h`;
    if (s >= 60) return `${(s / 60).toFixed(1)}m`;
    return `${s.toFixed(1)}s`;
  };
  const fmtTokens = (n) => {
    if (n >= 1000000) return `${(n / 1000000).toFixed(1)}M`;
    if (n >= 1000) return `${(n / 1000).toFixed(1)}K`;
    return String(n);
  };

  const cards = [
    { icon: '⏱️', label: '总耗时', value: fmtTime(metrics.total_elapsed_seconds || 0), color: 'var(--blue)' },
    { icon: '🔤', label: '总 Token', value: fmtTokens(metrics.total_tokens || 0), color: 'var(--purple)' },
    { icon: '📥', label: 'Prompt Token', value: fmtTokens(metrics.total_prompt_tokens || 0), color: 'var(--green)' },
    { icon: '📤', label: 'Completion Token', value: fmtTokens(metrics.total_completion_tokens || 0), color: 'var(--yellow)' },
  ];
  // thinking 卡片仅在确实有思考消耗时显示（非 thinking 模型不塞无效卡片）
  if ((metrics.total_reasoning_tokens || 0) > 0) {
    cards.push({
      icon: '🧠', label: 'Thinking Token',
      value: fmtTokens(metrics.total_reasoning_tokens),
      color: 'var(--purple, #a371f7)',
    });
  }
  cards.push({ icon: '📡', label: 'LLM 调用次数', value: metrics.total_llm_calls || 0, color: '#e06c75' });

  const stageLabels = _raStageLabels(_mode, _strategy);
  const stageColors = {
    characters: '#3b82f6', portraits: '#6366f1', storyboard: '#ec4899',
    camera_tree: '#14b8a6', key_elements: '#0ea5e9', duration_estimation: '#06b6d4',
    frames: '#f59e0b', videos: '#10b981',
    frames_and_videos: '#8b5cf6', auto_judger: '#e11d48', init: '#94a3b8',
  };
  const stages = metrics.stages || {};
  const stageEntries = Object.entries(stages).filter(([, v]) => v.elapsed_seconds > 0 || (v.total_tokens || 0) > 0);
  const maxElapsed = Math.max(1, ...stageEntries.map(([, v]) => v.elapsed_seconds || 0));

  let stageRows = '';
  if (stageEntries.length) {
    stageRows = stageEntries.map(([k, v], i) => {
      const label = stageLabels[k] || k;
      const color = stageColors[k] || 'var(--text-2)';
      const pct = ((v.elapsed_seconds || 0) / maxElapsed * 100).toFixed(1);
      const subs = v.sub_stages || {};
      const subEntries = Object.entries(subs).filter(([, s]) => (s.total_tokens || 0) > 0 || (s.elapsed_seconds || 0) > 0);
      let subHtml = '';
      if (subEntries.length) {
        subHtml = subEntries.map(([sk, sv]) => {
          const judgerSubLabels = { portrait_scoring: '肖像评分', frame_scoring: '帧图评分', video_scoring: '视频评分', final_report: '报告' };
          const sLabel = _raSubStageLabel(k, sk, judgerSubLabels);
          const sr = sv.reasoning_tokens || 0;
          const sThink = sr > 0 ? ` <span class="ra-metrics-sub-thinking" title="Thinking tokens (含在 total 内)">🧠 ${fmtTokens(sr)}</span>` : '';
          return `<div class="ra-metrics-sub-row">
            <span class="ra-metrics-sub-label">↳ ${esc(sLabel)}</span>
            <span class="ra-metrics-sub-time">${fmtTime(sv.elapsed_seconds || 0)}</span>
            <span class="ra-metrics-sub-tokens">${fmtTokens(sv.total_tokens || 0)}${sThink}</span>
          </div>`;
        }).join('');
      }
      const r = v.reasoning_tokens || 0;
      const thinkBadge = r > 0
        ? ` <span class="ra-metrics-stage-thinking" title="Thinking tokens (含在 total 内)">🧠 ${fmtTokens(r)}</span>`
        : '';
      return `<div class="ra-metrics-stage" style="animation-delay:${i * 80}ms">
        <div class="ra-metrics-stage-header">
          <span class="ra-metrics-stage-name" style="color:${color}">${esc(label)}</span>
          <span class="ra-metrics-stage-time">${fmtTime(v.elapsed_seconds || 0)}</span>
          <span class="ra-metrics-stage-tokens">${fmtTokens(v.total_tokens || 0)} tokens${thinkBadge}</span>
        </div>
        <div class="ra-metrics-bar-bg"><div class="ra-metrics-bar-fill" style="width:${pct}%;background:${color}"></div></div>
        ${subHtml}
      </div>`;
    }).join('');
  }

  return `<div class="ra-section">
    <div class="ra-section-title">📊 耗时与 Token 统计</div>
    <div class="ra-cards">${cards.map((c, i) => `
      <div class="ra-card" style="--ra-accent:${c.color};animation-delay:${i * 60}ms">
        <div class="ra-card-icon">${c.icon}</div>
        <div class="ra-card-value">${c.value}</div>
        <div class="ra-card-label">${c.label}</div>
      </div>`).join('')}
    </div>
    ${stageRows ? `<div class="ra-metrics-stages" style="margin-top:16px">${stageRows}</div>` : ''}
  </div>`;
}

/* ── subtask config ───────────────────────────────────────── */
function _raSubtaskConfig(cfg) {
  if (!cfg) return '';
  const items = [
    cfg.llm && { label: 'LLM', value: cfg.llm.replace('.yaml', '') },
    cfg.image && { label: '图片模型', value: cfg.image.replace('.yaml', '') },
    cfg.video && { label: '视频模型', value: cfg.video.replace('.yaml', '') },
    cfg.judger && { label: 'Judger', value: cfg.judger.replace('.yaml', '') },
    cfg.selection_mode && { label: '选择模式', value: cfg.selection_mode },
  ].filter(Boolean);
  if (!items.length) return '';
  return `<div class="ra-section">
    <div class="ra-section-title">⚙️ 模型配置</div>
    <div style="display:flex;flex-wrap:wrap;gap:8px">
      ${items.map(it => `<div style="display:inline-flex;align-items:center;gap:6px;padding:6px 12px;background:var(--bg-1);border:1px solid var(--border);border-radius:6px;font-size:13px">
        <span style="color:var(--text-2);font-weight:500">${esc(it.label)}:</span>
        <span style="color:var(--text-0);font-weight:600">${esc(it.value)}</span>
      </div>`).join('')}
    </div>
  </div>`;
}

/* ── judge results overview — score evolution timeline ──── */
function _raJudgeResultsOverview(chars, shots, judgeLog, subCfg) {
  if (!judgeLog || !Array.isArray(judgeLog) || !judgeLog.length) {
    return _raJudgeResultsFallback(chars, shots);
  }

  const stageGroups = { portrait: '肖像', frame: '帧图', video: '视频' };
  const keyLabels = {};
  const keyStage = {};

  const timelines = {};
  let globalSteps = [];

  for (let li = 0; li < judgeLog.length; li++) {
    const rec = judgeLog[li];
    const stage = rec.stage || '';
    if (!stageGroups[stage]) continue;

    const preScores = rec.pre_action_scores || null;
    if (preScores && Object.keys(preScores).length) {
      const preStepId = `${rec.iteration}-${stage}-pre`;
      if (!globalSteps.length || globalSteps[globalSteps.length - 1].id !== preStepId) {
        globalSteps.push({
          id: preStepId, idx: globalSteps.length, iteration: rec.iteration,
          stage, subIter: 0, strategy: 'initial_scoring', improved: false, hasMods: false,
        });
      }
      const preStepIdx = globalSteps.length - 1;
      for (const [key, score] of Object.entries(preScores)) {
        if (!timelines[key]) timelines[key] = [];
        keyStage[key] = stage;
        if (!keyLabels[key]) keyLabels[key] = _jtKeyLabel(key);
        timelines[key].push({ stepIdx: preStepIdx, score, reasoning: '(初始评分)' });
      }
    }

    const stepId = `${rec.iteration}-${stage}-${rec.sub_iteration || 0}`;
    if (!globalSteps.length || globalSteps[globalSteps.length - 1].id !== stepId) {
      globalSteps.push({
        id: stepId, idx: globalSteps.length, iteration: rec.iteration,
        stage, subIter: rec.sub_iteration || 0,
        strategy: rec.strategy_used || '', improved: rec.improved,
        hasMods: !!(rec.file_modifications_applied && rec.file_modifications_applied.length),
      });
    }
    const stepIdx = globalSteps.length - 1;
    const scores = rec.stage_scores || {};
    for (const [key, jr] of Object.entries(scores)) {
      if (!jr || !jr.scores) continue;
      const best = jr.scores.reduce((a, b) => (b.score > a.score ? b : a), jr.scores[0]);
      if (!best) continue;
      if (!timelines[key]) timelines[key] = [];
      keyStage[key] = jr.stage || stage;
      if (!keyLabels[key]) keyLabels[key] = _jtKeyLabel(key);
      timelines[key].push({ stepIdx, score: best.score, reasoning: best.reasoning || '' });
    }
  }

  const keys = Object.keys(timelines);
  if (!keys.length) return _raJudgeResultsFallback(chars, shots);

  const threshold = (subCfg && subCfg.judger_score_threshold) ? subCfg.judger_score_threshold : 7;
  const stepsCount = globalSteps.length;

  const _fillGaps = (pts) => {
    const filled = [];
    let last = null;
    for (let i = 0; i < stepsCount; i++) {
      const found = pts.find(p => p.stepIdx === i);
      if (found) { filled.push({ ...found }); last = found.score; }
      else if (last != null) { filled.push({ stepIdx: i, score: last, reasoning: '(沿用前值)', carried: true }); }
    }
    return filled;
  };

  const sortedKeys = keys.sort((a, b) => {
    const so = ['portrait', 'frame', 'video'];
    return (so.indexOf(keyStage[a]) - so.indexOf(keyStage[b])) || a.localeCompare(b);
  });

  const SVG_W = 600, SVG_H = 260, PAD_L = 40, PAD_R = 20, PAD_T = 20, PAD_B = 30;
  const plotW = SVG_W - PAD_L - PAD_R, plotH = SVG_H - PAD_T - PAD_B;
  const _x = (i) => PAD_L + (stepsCount <= 1 ? plotW / 2 : i / (stepsCount - 1) * plotW);
  const _y = (s) => PAD_T + plotH - (Math.min(10, Math.max(0, s)) / 10 * plotH);

  const lineColors = [
    '#58a6ff', '#3fb950', '#f0883e', '#bc8cff', '#f85149', '#d29922',
    '#58a6ff', '#39d353', '#db6d28', '#a371f7',
  ];

  /* ── detect overlapping dots for jitter ── */
  const dotPositions = {};
  sortedKeys.forEach((key, ki) => {
    const filled = _fillGaps(timelines[key]);
    filled.forEach(p => {
      const posKey = `${p.stepIdx}-${p.score}`;
      if (!dotPositions[posKey]) dotPositions[posKey] = [];
      dotPositions[posKey].push(ki);
    });
  });
  const jitterMap = {};
  for (const [posKey, kis] of Object.entries(dotPositions)) {
    if (kis.length <= 1) continue;
    const spread = Math.min(8, kis.length * 3);
    kis.forEach((ki, i) => {
      jitterMap[`${ki}-${posKey}`] = (i - (kis.length - 1) / 2) * (spread / Math.max(kis.length - 1, 1));
    });
  }
  const _getJitter = (ki, stepIdx, score) => jitterMap[`${ki}-${stepIdx}-${score}`] || 0;

  /* ── stage tabs ── */
  const activeStages = [...new Set(sortedKeys.map(k => keyStage[k]))];
  const stageTabsHtml = activeStages.length > 1 ? `<div class="ra-jt-tabs">
    <button class="ra-jt-tab active" data-jt-stage="all" onclick="_jtFilterStage('all')">全部</button>
    ${activeStages.map(s => `<button class="ra-jt-tab" data-jt-stage="${s}" onclick="_jtFilterStage('${s}')">${stageGroups[s] || s}</button>`).join('')}
    <button class="ra-jt-show-all" onclick="_jtShowAll()" style="display:none">✕ 取消隔离</button>
  </div>` : `<div class="ra-jt-tabs"><button class="ra-jt-show-all" onclick="_jtShowAll()" style="display:none">✕ 取消隔离</button></div>`;

  let listHtml = '';
  let svgPaths = '';
  let svgDots = '';

  sortedKeys.forEach((key, ki) => {
    const color = lineColors[ki % lineColors.length];
    const stage = keyStage[key] || '';
    const filled = _fillGaps(timelines[key]);
    const lastPt = filled.length ? filled[filled.length - 1] : null;
    const lastScore = lastPt ? lastPt.score : null;
    const pass = lastScore != null && lastScore >= threshold;

    listHtml += `<div class="ra-jt-key ${pass ? 'pass' : 'fail'}" data-jt-key="${ki}" data-jt-stage="${stage}"
      onmouseenter="_jtHighlight(${ki})" onmouseleave="_jtHighlight(-1)"
      onclick="_jtSolo(${ki})" title="点击隔离查看此项" style="animation-delay:${ki * 40}ms">
      <span class="ra-jt-color" style="background:${color}"></span>
      <span class="ra-jt-key-label">${esc(keyLabels[key])}</span>
      <span class="ra-jt-key-score ${pass ? 'pass' : 'fail'}">${lastScore != null ? lastScore : '—'}</span>
    </div>`;

    if (filled.length > 1) {
      const pts = filled.map(p => {
        const jy = _getJitter(ki, p.stepIdx, p.score);
        return `${_x(p.stepIdx).toFixed(1)},${(_y(p.score) + jy).toFixed(1)}`;
      }).join(' ');
      svgPaths += `<polyline data-jt-line="${ki}" data-jt-stage="${stage}" points="${pts}" fill="none"
        stroke="${color}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round" class="ra-jt-line"/>`;
    }

    filled.forEach(p => {
      const jy = _getJitter(ki, p.stepIdx, p.score);
      const cx = _x(p.stepIdx).toFixed(1), cy = (_y(p.score) + jy).toFixed(1);
      const step = globalSteps[p.stepIdx] || {};
      const stratLabel = { initial_scoring: '初始评分', retry: '重试', modify: '修改', mixed: '混合', all_passed: '全部达标',
        stagnation_exit: '停滞终止', fatal_scoring_failed: '评分失败',
        fatal_too_many_errors: '错误过多', fatal_regen_failed: '重生成失败',
        fatal_missing_files: '产物缺失' }[step.strategy] || step.strategy || '';
      const tip = `${esc(keyLabels[key])}&#10;迭代 ${step.iteration || '?'}.${step.subIter || 0} (${esc(stageGroups[step.stage] || step.stage)})&#10;分数: ${p.score}&#10;策略: ${stratLabel}${p.carried ? '&#10;(沿用前值)' : ''}`;
      svgDots += `<circle data-jt-line="${ki}" data-jt-stage="${stage}" cx="${cx}" cy="${cy}" r="${p.carried ? 3 : 4.5}"
        fill="${p.carried ? 'var(--bg-2)' : color}" stroke="${color}" stroke-width="${p.carried ? 1.5 : 0}"
        class="ra-jt-dot"><title>${tip}</title></circle>`;
    });
  });

  let gridLines = '';
  for (let v = 0; v <= 10; v += 2) {
    const y = _y(v).toFixed(1);
    gridLines += `<line x1="${PAD_L}" x2="${SVG_W - PAD_R}" y1="${y}" y2="${y}" stroke="var(--bg-3)" stroke-width="0.5"/>`;
    gridLines += `<text x="${PAD_L - 6}" y="${y}" text-anchor="end" fill="var(--text-2)" font-size="10" dominant-baseline="middle">${v}</text>`;
  }
  const thY = _y(threshold).toFixed(1);
  gridLines += `<line x1="${PAD_L}" x2="${SVG_W - PAD_R}" y1="${thY}" y2="${thY}" stroke="var(--green)" stroke-width="1" stroke-dasharray="4 3" opacity="0.5"/>`;
  gridLines += `<text x="${SVG_W - PAD_R + 2}" y="${thY}" fill="var(--green)" font-size="9" dominant-baseline="middle" opacity="0.7">阈值 ${threshold}</text>`;

  let stepLabels = '';
  const maxLabels = 12;
  const skipEvery = stepsCount > maxLabels ? Math.ceil(stepsCount / maxLabels) : 1;
  globalSteps.forEach((s, i) => {
    if (i % skipEvery !== 0 && i !== stepsCount - 1) return;
    const x = _x(i).toFixed(1);
    const stepText = s.strategy === 'initial_scoring' ? `${s.iteration}·初` : `${s.iteration}.${s.subIter}`;
    stepLabels += `<text x="${x}" y="${SVG_H - 4}" text-anchor="middle" fill="var(--text-2)" font-size="9">${stepText}</text>`;
    const stratIcons = { initial_scoring: '📋', retry: '🔄', modify: '✏️', all_passed: '✅', stagnation_exit: '⏸️',
      fatal_scoring_failed: '❌', fatal_too_many_errors: '❌', fatal_regen_failed: '❌',
      fatal_missing_files: '❌' };
    const icon = stratIcons[s.strategy];
    if (icon) stepLabels += `<text x="${x}" y="${SVG_H - 14}" text-anchor="middle" font-size="10">${icon}</text>`;
  });

  const passCount = sortedKeys.filter(k => {
    const f = _fillGaps(timelines[k]);
    return f.length && f[f.length - 1].score >= threshold;
  }).length;

  return `<div class="ra-section">
    <div class="ra-section-title">🏆 Judge 评分演变时间轴 <span style="font-size:12px;color:var(--text-2);font-weight:400;margin-left:8px">
      ${sortedKeys.length} 个评分项 · 通过 ${passCount} / 不通过 ${sortedKeys.length - passCount} · ${stepsCount} 步迭代</span></div>
    ${stageTabsHtml}
    <div class="ra-jt-container">
      <div class="ra-jt-sidebar">${listHtml}</div>
      <div class="ra-jt-chart">
        <svg viewBox="0 0 ${SVG_W} ${SVG_H}" class="ra-jt-svg" preserveAspectRatio="xMidYMid meet">
          ${gridLines}${svgPaths}${svgDots}${stepLabels}
        </svg>
      </div>
    </div>
  </div>`;
}

function _jtKeyLabel(key) {
  const m = key.match(/^(portrait|frame|video)_(.+)$/);
  if (!m) return key;
  const prefix = { portrait: '肖像', frame: '帧图', video: '视频' }[m[1]] || m[1];
  return `${prefix} ${m[2]}`;
}

var _jtSoloKey = -1;
var _jtStageFilter = 'all';

function _jtHighlight(ki) {
  if (_jtSoloKey >= 0) return;
  document.querySelectorAll('.ra-jt-key').forEach(el => {
    if (el.style.display === 'none') return;
    el.classList.toggle('ra-jt-dim', ki >= 0 && Number(el.dataset.jtKey) !== ki);
  });
  document.querySelectorAll('[data-jt-line]').forEach(el => {
    if (el.style.display === 'none') return;
    const mine = Number(el.dataset.jtLine) === ki;
    el.classList.toggle('ra-jt-dim', ki >= 0 && !mine);
    el.classList.toggle('ra-jt-bright', ki >= 0 && mine);
  });
}

function _jtSolo(ki) {
  _jtSoloKey = (_jtSoloKey === ki) ? -1 : ki;
  _jtApplyVisibility();
}

function _jtShowAll() {
  _jtSoloKey = -1;
  _jtStageFilter = 'all';
  document.querySelectorAll('.ra-jt-tab').forEach(el => el.classList.toggle('active', el.dataset.jtStage === 'all'));
  _jtApplyVisibility();
}

function _jtFilterStage(stage) {
  _jtStageFilter = stage;
  _jtSoloKey = -1;
  document.querySelectorAll('.ra-jt-tab').forEach(el => el.classList.toggle('active', el.dataset.jtStage === stage));
  _jtApplyVisibility();
}

function _jtApplyVisibility() {
  const solo = _jtSoloKey;
  const sf = _jtStageFilter;
  const showAllBtn = document.querySelector('.ra-jt-show-all');
  if (showAllBtn) showAllBtn.style.display = solo >= 0 ? '' : 'none';

  document.querySelectorAll('.ra-jt-key').forEach(el => {
    const k = Number(el.dataset.jtKey);
    const s = el.dataset.jtStage || '';
    const stageMatch = sf === 'all' || s === sf;
    const soloMatch = solo < 0 || k === solo;
    el.style.display = stageMatch ? '' : 'none';
    el.classList.remove('ra-jt-dim', 'ra-jt-bright');
    el.classList.toggle('ra-jt-solo-active', solo >= 0 && k === solo);
    el.classList.toggle('ra-jt-solo-dim', solo >= 0 && k !== solo && stageMatch);
  });
  document.querySelectorAll('[data-jt-line]').forEach(el => {
    const k = Number(el.dataset.jtLine);
    const s = el.dataset.jtStage || '';
    const stageMatch = sf === 'all' || s === sf;
    const soloMatch = solo < 0 || k === solo;
    el.style.display = (stageMatch && soloMatch) ? '' : 'none';
    el.classList.remove('ra-jt-dim', 'ra-jt-bright');
  });
}

function _raJudgeResultsFallback(chars, shots) {
  const cards = [];
  for (const ch of chars) {
    const jr = ch.judge_results;
    if (!jr) continue;
    if (jr.group) {
      const g = jr.group;
      cards.push({ label: `角色 ${esc(ch.name)} 组合`, score: g.total_score ?? g.score ?? null, pass: (g.total_score ?? g.score ?? 0) >= (g.threshold ?? 70) });
    }
  }
  for (const sh of shots) {
    const jr = sh.judge_results; if (!jr) continue;
    for (const [key, data] of Object.entries(jr)) {
      const keyLabel = { frame_pair: '首尾帧', first_frame: '首帧', last_frame: '尾帧', video: '视频' }[key] || esc(key);
      const score = data.total_score ?? data.score ?? null;
      cards.push({ label: `Shot ${sh.idx} ${keyLabel}`, score, pass: score != null && score >= (data.threshold ?? 70) });
    }
  }
  if (!cards.length) return '';
  return `<div class="ra-section">
    <div class="ra-section-title">🏆 Judge 评分总览</div>
    <div class="ra-judge-grid">${cards.map((c, i) => {
      const scoreStr = c.score != null ? c.score.toFixed(1) : '—';
      return `<div class="ra-judge-card" style="animation-delay:${i * 50}ms">
        <div class="ra-judge-card-header">
          <span class="ra-judge-card-title">${c.label}</span>
          <span class="ra-judge-score ${c.pass ? 'pass' : 'fail'}">${scoreStr}</span>
        </div></div>`;
    }).join('')}</div>
  </div>`;
}

/* ── edit history timeline ────────────────────────────────── */
function _raEditHistoryTimeline(chars, shots) {
  const groups = [];
  const _tgtLabel = t => ({ first_frame:'首帧', last_frame:'尾帧', video:'视频', portrait_group:'肖像组' })[t] || t;
  const _typeIcon = t => t === 'original' ? '📌' : '✏️';
  const _ts = s => s ? s.replace('T',' ').slice(0,16) : '';

  for (const ch of (chars || [])) {
    const eh = ch.edit_history;
    if (!eh || !eh.entries || !eh.entries.length) continue;
    groups.push({ label: `角色 ${esc(ch.name || ch.idx)}`, entries: eh.entries, applied: eh.applied_versions || {}, kind: 'char' });
  }
  for (const sh of (shots || [])) {
    const eh = sh.edit_history;
    if (!eh || !eh.entries || !eh.entries.length) continue;
    groups.push({ label: `Shot ${sh.idx}`, entries: eh.entries, applied: eh.applied_versions || {}, kind: 'shot' });
  }
  if (!groups.length) return '';

  const totalEdits = groups.reduce((s, g) => s + g.entries.filter(e => e.type !== 'original').length, 0);

  let html = `<div class="ra-section">
    <div class="ra-section-title">📝 编辑历史时间轴 <span style="font-size:12px;color:var(--text-2);font-weight:400;margin-left:8px">${groups.length} 项 · ${totalEdits} 次编辑</span></div>`;

  for (const g of groups) {
    const targets = [...new Set(g.entries.map(e => e.edit_target))];
    html += `<div class="ra-eh-group">
      <div class="ra-eh-group-header">
        <span class="ra-eh-group-label">${g.label}</span>
        <span class="ra-eh-group-tags">${targets.map(t => `<span class="ra-eh-tag ra-eh-tag-${t}">${_tgtLabel(t)}</span>`).join('')}</span>
        <span class="ra-eh-group-ver">当前版本: ${Object.entries(g.applied).map(([k,v]) => `${_tgtLabel(k)} v${v}`).join(', ') || '-'}</span>
      </div>
      <div class="ra-eh-entries">`;

    for (const e of g.entries) {
      const isCurrent = g.applied[e.edit_target] === e.version;
      const isFailed = e.status === 'failed';
      const nodeClass = isFailed ? 'ra-eh-node failed' : isCurrent ? 'ra-eh-node current' : 'ra-eh-node';

      html += `<div class="${nodeClass}">
        <div class="ra-eh-node-dot"></div>
        <div class="ra-eh-node-body">
          <div class="ra-eh-node-head">
            <span class="ra-eh-ver">v${e.version}</span>
            <span class="ra-eh-tag ra-eh-tag-${e.edit_target}">${_tgtLabel(e.edit_target)}</span>
            <span class="ra-eh-type">${_typeIcon(e.type)} ${e.type === 'original' ? '原始' : '编辑'}</span>
            ${isCurrent ? '<span class="ra-eh-badge-current">✅ 当前</span>' : ''}
            ${isFailed ? '<span class="ra-eh-badge-fail">❌ 失败</span>' : ''}
            <span class="ra-eh-time">${_ts(e.timestamp)}</span>
          </div>`;

      if (e.edit_note) {
        html += `<div class="ra-eh-note">💬 ${esc(e.edit_note)}</div>`;
      }

      if (e.text_prompt) {
        const short = e.text_prompt.length > 120 ? e.text_prompt.slice(0, 120) + '…' : e.text_prompt;
        html += `<div class="ra-eh-prompt">${esc(short)}</div>`;
      }

      if (e.error) {
        html += `<div class="ra-eh-error">⚠️ ${esc(e.error)}</div>`;
      }

      const media = (e.result_paths || []).filter(p => p);
      if (media.length) {
        html += '<div class="ra-eh-media">';
        for (const p of media) {
          const url = _raUrl(p);
          if (!url) continue;
          if (p.endsWith('.mp4')) {
            html += `<video src="${esc(url)}" class="ra-eh-thumb-vid" onclick="openVideo(this.src)" muted preload="metadata"></video>`;
          } else {
            html += `<img src="${esc(url)}" class="ra-eh-thumb" onclick="openImg(this.src)" loading="lazy">`;
          }
        }
        html += '</div>';
      }

      html += '</div></div>';
    }

    html += '</div></div>';
  }
  html += '</div>';
  return html;
}


/* ── adaptive judge iteration log ────────────────────────── */
function _raAdaptiveJudgeLog(log) {
  if (!log || !Array.isArray(log) || !log.length) return '';

  const stageLabels = {
    portrait: '肖像', frame: '帧图', video: '视频',
    pair_fix: '配对修复', coherence_fix: '连贯修复',
    video_transition_fix: '转场修复', portrait_cascade: '肖像级联',
    frame_cascade: '帧图级联',
  };
  const stratLabels = {
    retry: '🔄 重试', modify: '✏️ 修改', mixed: '🔀 混合',
    all_passed: '✅ 全部达标', stagnation_exit: '⏸️ 停滞终止',
    fatal_scoring_failed: '❌ 评分失败', fatal_too_many_errors: '❌ 错误过多',
    fatal_regen_failed: '❌ 重生成失败', fatal_missing_files: '❌ 产物缺失',
  };
  const maxShow = 50;
  const displayed = log.slice(0, maxShow);

  const _bestScore = (stageScores) => {
    if (!stageScores || typeof stageScores !== 'object') return null;
    let sum = 0, cnt = 0;
    for (const jr of Object.values(stageScores)) {
      if (!jr || !jr.scores || !jr.scores.length) continue;
      const best = jr.scores.reduce((a, b) => (b.score > a.score ? b : a), jr.scores[0]);
      if (best) { sum += best.score; cnt++; }
    }
    return cnt ? (sum / cnt) : null;
  };

  const _scoreKeys = (stageScores) => {
    if (!stageScores || typeof stageScores !== 'object') return '';
    const parts = [];
    for (const [key, jr] of Object.entries(stageScores)) {
      if (!jr || !jr.scores || !jr.scores.length) continue;
      const best = jr.scores.reduce((a, b) => (b.score > a.score ? b : a), jr.scores[0]);
      if (best) parts.push(`${key}:${best.score}`);
    }
    return parts.join('  ');
  };

  return `<div class="ra-section">
    <div class="ra-section-title">🔄 自适应 Judge 迭代日志 <span style="font-size:12px;color:var(--text-2);font-weight:400;margin-left:8px">${log.length} 条记录${log.length > maxShow ? `（显示前 ${maxShow} 条）` : ''}</span></div>
    <div class="ra-iter-timeline">
      ${displayed.map((rec, i) => {
        const stage = stageLabels[rec.stage] || rec.stage || '?';
        const strat = stratLabels[rec.strategy_used] || rec.strategy_used || '';
        const avgScore = _bestScore(rec.stage_scores);
        const scoreColor = avgScore != null ? (avgScore >= 7 ? 'var(--green)' : avgScore >= 5 ? 'var(--yellow)' : 'var(--red)') : 'var(--text-2)';
        const improved = rec.improved;
        const modsCount = (rec.file_modifications_applied || []).length;
        const scoreDetail = _scoreKeys(rec.stage_scores);
        const iterLabel = `${rec.iteration || '?'}.${rec.sub_iteration || 0}`;
        const preScores = rec.pre_action_scores || null;
        let preHtml = '';
        if (preScores && Object.keys(preScores).length) {
          const preDetail = Object.entries(preScores).map(([k, v]) => `${k}:${v}`).join('  ');
          preHtml = `<div class="ra-iter-row ra-iter-row-pre" style="animation-delay:${i * 30}ms">
            <span class="ra-iter-idx" style="background:rgba(88,166,255,.15);color:var(--blue)">${esc(iterLabel)}</span>
            <span class="ra-iter-stage">${esc(stage)}</span>
            <span style="font-size:11px;padding:2px 6px;border-radius:4px;background:rgba(88,166,255,.1);color:var(--blue);white-space:nowrap">📋 初始评分</span>
            <span class="ra-iter-action" title="${esc(preDetail)}">${esc(preDetail)}</span>
            <span class="ra-iter-score" style="color:var(--text-2)">${(Object.values(preScores).reduce((a, b) => a + b, 0) / Object.values(preScores).length).toFixed(1)}</span>
          </div>`;
        }
        return `${preHtml}<div class="ra-iter-row" style="animation-delay:${i * 30}ms">
          <span class="ra-iter-idx">${esc(iterLabel)}</span>
          <span class="ra-iter-stage">${esc(stage)}</span>
          <span style="font-size:11px;padding:2px 6px;border-radius:4px;background:var(--bg-2);color:var(--text-1);white-space:nowrap">${strat || '—'}</span>
          <span class="ra-iter-action" title="${esc(scoreDetail)}">
            ${scoreDetail ? esc(scoreDetail) : '<span style="color:var(--text-2)">无评分数据</span>'}
            ${modsCount ? `<span style="margin-left:6px;font-size:10px;color:var(--orange)">📝${modsCount}处修改</span>` : ''}
            ${improved === true ? '<span style="margin-left:4px;color:var(--green);font-size:10px">↑ 改善</span>' : improved === false ? '<span style="margin-left:4px;color:var(--text-2);font-size:10px">— 无改善</span>' : ''}
          </span>
          <span class="ra-iter-score" style="color:${scoreColor}">${avgScore != null ? avgScore.toFixed(1) : '—'}</span>
        </div>`;
      }).join('')}
    </div>
  </div>`;
}

/* ── snapshot version timeline ────────────────────────────── */
function _raSnapshotTimeline(snapshots, currentShots, currentChars, judgeLog, subCfg) {
  if (!snapshots || !snapshots.length) return '';

  const stageLabels = {
    portrait: '肖像', portrait_cascade: '肖像级联', frame: '帧图',
    frame_cascade: '帧图级联', video: '视频', pair_fix: '配对修复',
    coherence_fix: '连贯性修复', video_transition_fix: '转场修复',
  };
  const stageColors = {
    portrait: '#6366f1', portrait_cascade: '#818cf8', frame: '#f59e0b',
    frame_cascade: '#fbbf24', video: '#10b981', pair_fix: '#ec4899',
    coherence_fix: '#14b8a6', video_transition_fix: '#8b5cf6',
  };
  const stratLabels = {
    retry: '🔄 重试生成', modify: '✏️ 提示词修改', mixed: '🔀 混合策略',
    all_passed: '✅ 全部达标', stagnation_exit: '⏸️ 停滞终止',
    fatal_scoring_failed: '❌ 评分失败', fatal_too_many_errors: '❌ 错误过多',
    fatal_regen_failed: '❌ 重生成失败', fatal_missing_files: '❌ 产物缺失',
  };

  const threshold = (subCfg && subCfg.judger_score_threshold) ? subCfg.judger_score_threshold : 7;

  const _resolveSnapUrl = (v) => typeof v === 'string' ? (v.startsWith('http') ? v : (_raMediaPrefix ? `/media/${_raMediaPrefix}/${v}` : '')) : _raUrl(v);
  const _placeholder = (cls) => `<div class="ra-snap-placeholder ${cls}" title="文件不存在或未生成">无图片</div>`;
  const _imgTag = (url, cls) => { const u = _resolveSnapUrl(url); return u ? `<img src="${esc(u)}" class="${cls}" onclick="openImg(this.src)" loading="lazy">` : _placeholder(cls); };
  const _vidTag = (url, cls) => { const u = _resolveSnapUrl(url); return u ? `<video src="${esc(u)}" class="${cls}" onclick="openVideo(this.src)" muted preload="metadata"></video>` : _placeholder(cls); };
  const _scoreColor = (s) => { const n = s > 10 ? s / 10 : s; return n >= 7 ? 'var(--green)' : n >= 5 ? 'var(--yellow)' : 'var(--red)'; };

  const _extractScore = (jr) => {
    if (!jr) return null;
    if (jr.total_score != null) return jr.total_score;
    if (typeof jr.score === 'number') return jr.score;
    if (Array.isArray(jr.scores) && jr.scores.length) {
      return jr.scores.reduce((a, b) => (b.score > a.score ? b : a), jr.scores[0]).score;
    }
    return null;
  };

  /* ── build item history for before/after tracking ── */
  const itemHistory = {};
  const _track = (key, snapIdx, url, score, isVideo) => {
    if (!itemHistory[key]) itemHistory[key] = [];
    itemHistory[key].push({ snapIdx, url, score, isVideo });
  };

  for (let si = 0; si < snapshots.length; si++) {
    const snap = snapshots[si];
    if (snap.portraits) {
      for (const [cname, pdata] of Object.entries(snap.portraits)) {
        for (const view of ['front', 'side', 'back']) {
          if (!pdata.views?.[view]) continue;
          const jr = pdata.judge_results?.[view] || pdata.judge_results?.group;
          _track(`portrait/${cname}/${view}`, si, pdata.views[view], _extractScore(jr), false);
        }
      }
    }
    if (snap.shots) {
      for (const [sname, sdata] of Object.entries(snap.shots)) {
        for (const ft of ['first_frame', 'last_frame']) {
          if (!sdata.frames?.[ft]) continue;
          const jr = sdata.judge_results?.[ft] || sdata.judge_results?.frame_pair;
          _track(`shot/${sname}/${ft}`, si, sdata.frames[ft], _extractScore(jr), false);
        }
        if (sdata.video) {
          const jr = sdata.judge_results?.video;
          _track(`shot/${sname}/video`, si, sdata.video, _extractScore(jr), true);
        }
      }
    }
  }

  const _rawPath = (obj) => {
    if (!obj) return '';
    if (typeof obj === 'string') return obj;
    if (obj.cos_url) return obj.cos_url;
    return obj.local_path || '';
  };

  const _lastSnapshotScore = (key) => {
    const h = itemHistory[key];
    return h && h.length ? h[h.length - 1].score : null;
  };

  const _getAfterState = (key, snapIdx) => {
    const history = itemHistory[key] || [];
    const nextEntry = history.find(e => e.snapIdx > snapIdx);
    if (nextEntry) {
      const nextIter = snapshots[nextEntry.snapIdx]?.manifest?.iteration;
      return { url: nextEntry.url, score: nextEntry.score, isVideo: nextEntry.isVideo, isFinal: false, nextIterNum: nextIter };
    }
    const parts = key.split('/');
    if (parts[0] === 'portrait') {
      const cname = parts[1], view = parts[2];
      const cur = currentChars.find(c => `${c.idx}_${c.name}` === cname || cname.startsWith(`${c.idx}_`));
      const url = _rawPath(cur?.portraits?.[view]);
      const jr = cur?.judge_results;
      const score = _extractScore(jr?.[view] || jr?.group) ?? _lastSnapshotScore(key);
      return { url, score, isFinal: true };
    }
    if (parts[0] === 'shot') {
      const sname = parts[1], ft = parts[2];
      const cur = currentShots.find(s => String(s.idx) === sname);
      if (ft === 'video') {
        const score = _extractScore(cur?.judge_results?.video) ?? _lastSnapshotScore(key);
        return { url: _rawPath(cur?.video), score, isVideo: true, isFinal: true };
      }
      const score = _extractScore(cur?.judge_results?.[ft] || cur?.judge_results?.frame_pair) ?? _lastSnapshotScore(key);
      return { url: _rawPath(cur?.[ft]), score, isFinal: true };
    }
    return { url: null, score: null, isFinal: true };
  };

  const _hasSubsequentIter = (key, snapIdx) => (itemHistory[key] || []).some(e => e.snapIdx > snapIdx);

  const _findJudgeEntry = (iteration, stage, subIter) => {
    if (!judgeLog || !Array.isArray(judgeLog)) return null;
    return judgeLog.find(r => r.iteration === iteration && r.stage === stage && (r.sub_iteration || 0) === subIter);
  };

  const _scoreFmt = (s) => s != null ? (s > 10 ? (s / 10).toFixed(1) : Number(s).toFixed(1)) : '—';
  const _scoreDelta = (before, after) => {
    if (before == null || after == null) return '';
    const nb = before > 10 ? before / 10 : before;
    const na = after > 10 ? after / 10 : after;
    const d = na - nb;
    if (Math.abs(d) < 0.05) return `<span class="ra-snap-delta" style="color:var(--text-3)">±0</span>`;
    const sign = d > 0 ? '+' : '';
    const color = d > 0 ? 'var(--green)' : 'var(--red)';
    return `<span class="ra-snap-delta" style="color:${color}">${sign}${d.toFixed(1)}</span>`;
  };

  const viewLabel = { front: '正面', side: '侧面', back: '背面' };

  /* ── render each snapshot node ── */
  let timelineHtml = '';
  for (let si = 0; si < snapshots.length; si++) {
    const snap = snapshots[si];
    const m = snap.manifest || {};
    const iterNum = m.iteration ?? si;
    const stage = m.stage || '';
    const stageLabel = stageLabels[stage] || stage;
    const stageColor = stageColors[stage] || 'var(--text-2)';
    const ts = m.timestamp || '';
    const subIter = m.sub_iteration || 0;

    const judgeEntry = _findJudgeEntry(iterNum, stage, subIter);
    const strategy = judgeEntry?.strategy_used || '';
    const stratLabel = stratLabels[strategy] || '';
    const improved = judgeEntry?.improved;

    const portraitTargets = m.portrait_targets || [];
    const frameTargets = m.frame_targets || [];
    const videoTargets = m.video_targets || [];

    const triggerItems = [];
    if (snap.portraits) {
      for (const [cname, pdata] of Object.entries(snap.portraits)) {
        const jr = pdata.judge_results?.group || pdata.judge_results?.front;
        const score = _extractScore(jr);
        if (score != null) {
          const ns = score > 10 ? score / 10 : score;
          if (ns < threshold) triggerItems.push(`${cname.replace(/^\d+_/, '')} 肖像 ${ns.toFixed(1)}分`);
        }
      }
    }
    if (snap.shots) {
      for (const [sname, sdata] of Object.entries(snap.shots)) {
        const jr = sdata.judge_results;
        if (!jr) continue;
        for (const [k, v] of Object.entries(jr)) {
          const score = _extractScore(v);
          if (score != null) {
            const ns = score > 10 ? score / 10 : score;
            if (ns < threshold) {
              const kl = { first_frame: '首帧', last_frame: '尾帧', frame_pair: '帧对', video: '视频' }[k] || k;
              triggerItems.push(`Shot ${sname} ${kl} ${ns.toFixed(1)}分`);
            }
          }
        }
      }
    }

    let contentHtml = '';

    /* ── portraits comparison ── */
    if (snap.portraits && Object.keys(snap.portraits).length) {
      contentHtml += '<div class="ra-snap-group-title">角色肖像</div><div class="ra-snap-compare-grid">';
      for (const [cname, pdata] of Object.entries(snap.portraits)) {
        for (const view of ['front', 'side', 'back']) {
          const snapUrl = pdata.views?.[view];
          if (!snapUrl) continue;
          const key = `portrait/${cname}/${view}`;
          const snapJr = pdata.judge_results?.[view] || pdata.judge_results?.group;
          const beforeScore = _extractScore(snapJr);
          const after = _getAfterState(key, si);
          const hasNext = _hasSubsequentIter(key, si);
          const displayName = cname.replace(/^\d+_/, '');

          contentHtml += `<div class="ra-snap-compare-item">
            <div class="ra-snap-compare-head">
              <span class="ra-snap-item-label">${esc(displayName)} ${viewLabel[view] || view}</span>
              ${hasNext ? `<span class="ra-snap-badge-next">🔄 后续迭代 #${after.nextIterNum} 继续优化</span>` : `<span class="ra-snap-badge-done">✅ 此迭代为最终结果</span>`}
            </div>
            <div class="ra-snap-compare-row">
              <div class="ra-snap-compare-before">
                <div class="ra-snap-compare-label">迭代前</div>
                ${_imgTag(snapUrl, 'ra-snap-img')}
                <div class="ra-snap-score" style="color:${beforeScore != null ? _scoreColor(beforeScore) : 'var(--text-3)'}">${_scoreFmt(beforeScore)}</div>
              </div>
              <div class="ra-snap-compare-arrow">
                <span class="ra-snap-arrow-icon">→</span>
                ${_scoreDelta(beforeScore, after.score)}
              </div>
              <div class="ra-snap-compare-after">
                <div class="ra-snap-compare-label">${after.isFinal ? '最终版本' : `迭代 #${after.nextIterNum} 前`}</div>
                ${_imgTag(after.url, 'ra-snap-img')}
                <div class="ra-snap-score" style="color:${after.score != null ? _scoreColor(after.score) : 'var(--text-3)'}">${_scoreFmt(after.score)}</div>
              </div>
            </div>
          </div>`;
        }
        const snapCands = pdata.candidates || {};
        for (const [cv, urls] of Object.entries(snapCands)) {
          if (!Array.isArray(urls) || !urls.length) continue;
          contentHtml += `<div class="ra-snap-cands"><span class="ra-snap-cands-label">${esc(cname)} ${esc(cv)} 候选:</span>
            <div class="ra-snap-cands-row">${urls.map(u => _imgTag(u, 'ra-snap-thumb')).join('')}</div>
          </div>`;
        }
      }
      contentHtml += '</div>';
    }

    /* ── shots comparison ── */
    if (snap.shots && Object.keys(snap.shots).length) {
      contentHtml += '<div class="ra-snap-group-title">镜头帧图 / 视频</div><div class="ra-snap-compare-grid">';
      for (const [sname, sdata] of Object.entries(snap.shots)) {
        for (const ft of ['first_frame', 'last_frame']) {
          const snapUrl = sdata.frames?.[ft];
          if (!snapUrl) continue;
          const key = `shot/${sname}/${ft}`;
          const snapJr = sdata.judge_results?.[ft] || sdata.judge_results?.frame_pair;
          const beforeScore = _extractScore(snapJr);
          const after = _getAfterState(key, si);
          const hasNext = _hasSubsequentIter(key, si);
          const ftLabel = ft === 'first_frame' ? '首帧' : '尾帧';

          contentHtml += `<div class="ra-snap-compare-item">
            <div class="ra-snap-compare-head">
              <span class="ra-snap-item-label">Shot ${esc(sname)} ${ftLabel}</span>
              ${hasNext ? `<span class="ra-snap-badge-next">🔄 后续迭代 #${after.nextIterNum} 继续优化</span>` : `<span class="ra-snap-badge-done">✅ 此迭代为最终结果</span>`}
            </div>
            <div class="ra-snap-compare-row">
              <div class="ra-snap-compare-before">
                <div class="ra-snap-compare-label">迭代前</div>
                ${_imgTag(snapUrl, 'ra-snap-img')}
                <div class="ra-snap-score" style="color:${beforeScore != null ? _scoreColor(beforeScore) : 'var(--text-3)'}">${_scoreFmt(beforeScore)}</div>
              </div>
              <div class="ra-snap-compare-arrow">
                <span class="ra-snap-arrow-icon">→</span>
                ${_scoreDelta(beforeScore, after.score)}
              </div>
              <div class="ra-snap-compare-after">
                <div class="ra-snap-compare-label">${after.isFinal ? '最终版本' : `迭代 #${after.nextIterNum} 前`}</div>
                ${_imgTag(after.url, 'ra-snap-img')}
                <div class="ra-snap-score" style="color:${after.score != null ? _scoreColor(after.score) : 'var(--text-3)'}">${_scoreFmt(after.score)}</div>
              </div>
            </div>
          </div>`;
        }

        if (sdata.video) {
          const key = `shot/${sname}/video`;
          const snapVidJr = sdata.judge_results?.video;
          const beforeScore = _extractScore(snapVidJr);
          const after = _getAfterState(key, si);
          const hasNext = _hasSubsequentIter(key, si);

          contentHtml += `<div class="ra-snap-compare-item">
            <div class="ra-snap-compare-head">
              <span class="ra-snap-item-label">Shot ${esc(sname)} 视频</span>
              ${hasNext ? `<span class="ra-snap-badge-next">🔄 后续迭代 #${after.nextIterNum} 继续优化</span>` : `<span class="ra-snap-badge-done">✅ 此迭代为最终结果</span>`}
            </div>
            <div class="ra-snap-compare-row">
              <div class="ra-snap-compare-before">
                <div class="ra-snap-compare-label">迭代前</div>
                ${_vidTag(sdata.video, 'ra-snap-vid')}
                <div class="ra-snap-score" style="color:${beforeScore != null ? _scoreColor(beforeScore) : 'var(--text-3)'}">${_scoreFmt(beforeScore)}</div>
              </div>
              <div class="ra-snap-compare-arrow">
                <span class="ra-snap-arrow-icon">→</span>
                ${_scoreDelta(beforeScore, after.score)}
              </div>
              <div class="ra-snap-compare-after">
                <div class="ra-snap-compare-label">${after.isFinal ? '最终版本' : `迭代 #${after.nextIterNum} 前`}</div>
                ${after.isVideo ? _vidTag(after.url, 'ra-snap-vid') : _imgTag(after.url, 'ra-snap-vid')}
                <div class="ra-snap-score" style="color:${after.score != null ? _scoreColor(after.score) : 'var(--text-3)'}">${_scoreFmt(after.score)}</div>
              </div>
            </div>
          </div>`;
        }

        const shotCands = sdata.candidates || {};
        for (const [ck, urls] of Object.entries(shotCands)) {
          if (!Array.isArray(urls) || !urls.length) continue;
          const isVid = ck === 'video';
          contentHtml += `<div class="ra-snap-cands"><span class="ra-snap-cands-label">Shot ${esc(sname)} ${esc(ck)} 候选:</span>
            <div class="ra-snap-cands-row">${urls.map(u => isVid ? _vidTag(u, 'ra-snap-thumb-vid') : _imgTag(u, 'ra-snap-thumb')).join('')}</div>
          </div>`;
        }
      }
      contentHtml += '</div>';
    }

    if (!contentHtml) continue;

    const targetSummary = [
      portraitTargets.length ? `${portraitTargets.length} 肖像` : '',
      frameTargets.length ? `${frameTargets.length} 帧图` : '',
      videoTargets.length ? `${videoTargets.length} 视频` : '',
    ].filter(Boolean).join(' · ');

    timelineHtml += `<div class="ra-snap-node" style="animation-delay:${si * 100}ms">
      <div class="ra-snap-node-dot" style="background:${stageColor}"></div>
      <div class="ra-snap-node-card">
        <div class="ra-snap-node-header">
          <span class="ra-snap-node-iter">#${iterNum}</span>
          <span class="ra-snap-node-stage" style="background:${stageColor}">${esc(stageLabel)}</span>
          ${subIter ? `<span class="ra-snap-node-sub">子轮 ${subIter}</span>` : ''}
          ${stratLabel ? `<span class="ra-snap-node-strat">${stratLabel}</span>` : ''}
          ${improved === true ? '<span class="ra-snap-improved">↑ 有改善</span>' : improved === false ? '<span class="ra-snap-no-improve">— 无改善</span>' : ''}
          <span class="ra-snap-node-targets">${targetSummary}</span>
          ${ts ? `<span class="ra-snap-node-time">${esc(ts)}</span>` : ''}
        </div>
        ${triggerItems.length ? `<div class="ra-snap-trigger">💡 触发原因: ${triggerItems.map(t => `<span class="ra-snap-trigger-item">${esc(t)}</span>`).join('')} <span class="ra-snap-trigger-th">低于阈值 ${threshold}</span></div>` : ''}
        <div class="ra-snap-node-body">${contentHtml}</div>
      </div>
    </div>`;
  }

  if (!timelineHtml) return '';

  return `<div class="ra-section">
    <div class="ra-section-title">📸 版本历史时间轴 <span style="font-size:12px;color:var(--text-2);font-weight:400;margin-left:8px">${snapshots.length} 次迭代快照 · 通过阈值 ${threshold}</span></div>
    <div class="ra-snap-timeline">${timelineHtml}</div>
  </div>`;
}

/* ── error panel ──────────────────────────────────────────── */
function _raErrorPanel(errors) {
  if (!errors || !errors.length) return '';
  return `<div class="ra-section ra-section-error">
    <div class="ra-section-title">⚠️ 错误 / 警告 (${errors.length})</div>
    <div class="ra-error-list">
      ${errors.map((e, i) => `<div class="ra-error-item" style="animation-delay:${i * 60}ms">
        <span class="ra-error-idx">${i + 1}</span>
        <span class="ra-error-text">${esc(e)}</span>
      </div>`).join('')}
    </div>
  </div>`;
}
