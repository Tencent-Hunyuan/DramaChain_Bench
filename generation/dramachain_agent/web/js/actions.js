function switchTab(btn, panelId) {
  btn.closest('.tabs').querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  btn.classList.add('active');
  const panels = btn.closest('.tabs').parentElement.querySelectorAll('.tab-panel');
  panels.forEach(p => p.classList.toggle('active', p.id === panelId));
  state.activeDetailTab = panelId;
}

function badge(status, runMode) {
  const labels = { running:'运行中', completed:'已完成', error:'失败', partial_error:'部分失败',
    partial_success:'部分完成', cancelled:'已取消', success:'成功', waiting_human:'等待人工操作', idle:'等待配置', pending:'待执行', unknown:'未知' };
  let label = labels[status] || status || '未知';
  if (status === 'running' && runMode === 'resume') label = '运行中: 继续执行';
  else if (status === 'running' && runMode === 'rerun') label = '运行中: 重跑';
  return `<span class="badge badge-${status || 'unknown'}">${label}</span>`;
}

function stem(f) { return f ? f.replace(/\.yaml$/, '') : ''; }

// Task mode tag for task list cards
function _taskModeTag(cfg) {
  const sm = cfg.selection_mode || (cfg.human_in_loop ? 'hitl' : 'manual');
  const tags = {
    auto_adaptive: { label: '🤖 自适应Judge', cls: 'task-mode-auto-adaptive' },
    auto_fixed:    { label: '🤖 固定Judge',   cls: 'task-mode-auto-fixed' },
    hitl:          { label: '👤 HITL',         cls: 'task-mode-hitl' },
    manual:        { label: '⚡ 全自动',       cls: 'task-mode-batch' },
    random:        { label: '🎲 随机选择',     cls: 'task-mode-batch' },
  };
  const t = tags[sm] || tags.manual;
  return `<span class="task-mode-tag ${t.cls}">${t.label}</span>`;
}
// 生成范式标签：从 config 推断 grid2v / keyframe2v / multiref2v / smartref2v /
// standard，追加显示在模型组合之后，让任务一眼能看出所用生成范式。
function _refModeLabel(cfg) {
  if (!cfg) return '';
  if (cfg.multiref_enabled) return 'multiref2v';
  if (cfg.smartref_enabled) return 'smartref2v';
  if (cfg.composite_grid_enabled) {
    return (cfg.multi_panel_strategy === 'keyframe2v') ? 'keyframe2v' : 'grid2v';
  }
  if (cfg.ff_lf_mode_enabled) return 'fflf2v';
  return 'standard';
}
function _refModeBadgeHtml(cfg, isCustom) {
  if (isCustom) return '';
  const m = _refModeLabel(cfg);
  if (!m) return '';
  return ` <span class="ref-mode-badge" style="display:inline-block;margin-left:6px;padding:1px 7px;border-radius:4px;font-size:11px;background:rgba(88,166,255,.12);color:var(--blue)">生成范式: ${m}</span>`;
}
// 对比阶段：识别短剧「受控变量对比」任务并判定其对比维度。
//   - 显式 cfg.benchmark_dim 优先（llm / image / video）；
//   - 否则从 reuse_stage / stop_after_stage 推断（兼容历史任务，与 _SD_BENCH 档位一致）：
//       video 批量任务 → 复用 frames（固定 LLM+Image，只重跑视频）
//       image 批量任务 → 复用 llm_text（固定 LLM，重生成参考图）
//       llm   批量任务 → 截止 llm_text 且无复用（多 LLM 比分镜设计）
function _benchmarkDim(cfg) {
  if (!cfg) return '';
  const explicit = (cfg.benchmark_dim || '').trim();
  if (explicit === 'llm' || explicit === 'image' || explicit === 'video') return explicit;
  const reuse = (cfg.reuse_stage || '').trim();
  const stop = (cfg.stop_after_stage || '').trim();
  if (reuse === 'frames') return 'video';
  if (reuse === 'llm_text') return 'image';
  if (!reuse && stop === 'llm_text') return 'llm';
  return '';
}
const _BENCHMARK_DIM_LABEL = { llm: 'LLM对比', image: '图像模型对比', video: '视频模型对比' };
// 任务卡片的「LLM × Image × Video」组件串。批量任务对非变量组件标注：
//   (前序)=对比维度之前已固定的上游组件；(占位)=对比维度之后、本段不实际生成的占位组件。
//   - LLM 批量任务 ：LLM | Image(占位) | Video(占位)
//   - 图像模型对比：LLM(前序) | Image | Video(占位)
//   - 视频模型对比：LLM(前序) | Image(前序) | Video
function _compsDisplay(cfg) {
  cfg = cfg || {};
  const llm = (cfg.llm || []).map(f => stem(f)).join(', ');
  const img = (cfg.image || []).map(f => stem(f)).join(', ');
  const vid = (cfg.video || []).map(f => stem(f)).join(', ');
  const dim = (typeof _benchmarkDim === 'function') ? _benchmarkDim(cfg) : '';
  const tag = (s, t) => (s ? s + t : '');
  let parts;
  if (dim === 'llm')        parts = [llm, tag(img, '(占位)'), tag(vid, '(占位)')];
  else if (dim === 'image') parts = [tag(llm, '(前序)'), img, tag(vid, '(占位)')];
  else if (dim === 'video') parts = [tag(llm, '(前序)'), tag(img, '(前序)'), vid];
  else                      parts = [llm, img, vid];
  return parts.filter(Boolean).join(' × ');
}
function _benchmarkStageBadgeHtml(cfg, isCustom) {
  if (isCustom) return '';
  const dim = _benchmarkDim(cfg);
  if (!dim) return '';
  const label = _BENCHMARK_DIM_LABEL[dim] || dim;
  return ` <span class="bench-stage-badge" style="display:inline-block;margin-left:6px;padding:1px 7px;border-radius:4px;font-size:11px;background:rgba(210,153,34,.14);color:var(--yellow)">对比阶段: ${label}</span>`;
}
function _compApiTip(cfg) {
  return [
    ...(cfg.llm || []).map(f => getApiTooltip('llm', f)),
    ...(cfg.image || []).map(f => getApiTooltip('image', f)),
    ...(cfg.video || []).map(f => getApiTooltip('video', f)),
  ].filter(Boolean).join('\n');
}

// ── 内联 Judger 评分结果渲染 ──
function _judgeScoreColor(s) { return s >= 7 ? 'var(--green)' : s >= 5 ? 'var(--yellow)' : 'var(--red,#e55)'; }
function _judgeScoreBg(s) { return s >= 7 ? 'rgba(63,185,80,.1)' : s >= 5 ? 'rgba(210,153,34,.1)' : 'rgba(229,83,75,.1)'; }
function _judgeScoreBorder(s) { return s >= 7 ? 'rgba(63,185,80,.3)' : s >= 5 ? 'rgba(210,153,34,.3)' : 'rgba(229,83,75,.3)'; }

function _getCandidateScore(judgeResults, stageType, candidateIdx) {
  if (!judgeResults) return null;
  let jr = null;
  if (stageType === 'portrait') {
    jr = judgeResults['group'] || judgeResults['front'];
  } else if (stageType === 'frame') {
    jr = judgeResults['frame_pair_judge'] || judgeResults['first_frame_judge'];
  } else if (stageType === 'video') {
    jr = judgeResults['video_judge'];
  }
  if (!jr || !jr.scores) return null;
  return jr.scores.find(s => s.candidate_index === candidateIdx) || null;
}

function _renderCandScoreBadge(scoreObj) {
  if (!scoreObj) return '';
  const s = scoreObj.score;
  const c = _judgeScoreColor(s);
  const tip = (scoreObj.reasoning || '').replace(/"/g, '&quot;').slice(0, 200);
  return `<span style="display:inline-flex;align-items:center;gap:3px;font-size:11px;color:${c};font-weight:600;background:${_judgeScoreBg(s)};border:1px solid ${_judgeScoreBorder(s)};padding:1px 6px;border-radius:4px;margin-left:6px" title="${tip}">${s}/10</span>`;
}

function _getJudgerBestIdx(judgeResults, stageType) {
  if (!judgeResults) return -1;
  if (stageType === 'portrait') {
    const gr = judgeResults['group'];
    if (gr && gr.best_candidate_index !== undefined) return gr.best_candidate_index;
    for (const key of ['front', 'side', 'back']) {
      const r = judgeResults[key];
      if (r && r.best_candidate_index !== undefined) return r.best_candidate_index;
    }
  } else if (stageType === 'frame') {
    const pr = judgeResults['frame_pair_judge'];
    if (pr && pr.best_candidate_index !== undefined) return pr.best_candidate_index;
    for (const key of ['first_frame_judge', 'last_frame_judge']) {
      const r = judgeResults[key];
      if (r && r.best_candidate_index !== undefined) return r.best_candidate_index;
    }
  } else if (stageType === 'video') {
    const r = judgeResults.video_judge;
    if (r && r.best_candidate_index !== undefined) return r.best_candidate_index;
  }
  return -1;
}

function _renderMiniScoreBar(score) {
  const pct = Math.min(100, Math.max(0, score / 10 * 100));
  return `<div style="display:inline-flex;align-items:center;gap:4px;min-width:90px">
    <div style="flex:1;height:5px;background:var(--border);border-radius:3px;overflow:hidden">
      <div style="width:${pct}%;height:100%;background:${_judgeScoreColor(score)};border-radius:3px"></div>
    </div>
    <span style="color:${_judgeScoreColor(score)};font-weight:bold;font-size:12px">${score}/10</span>
  </div>`;
}

function _renderJudgeCard(label, result, useGroupLabel) {
  if (!result || !result.scores) return '';
  const bestIdx = result.best_candidate_index;
  const isSingle = result.scores.length === 1;
  const headerScore = isSingle ? result.scores[0].score : Math.max(...result.scores.map(s => s.score));
  const bestLabel = useGroupLabel ? `最优: 组 #${bestIdx}` : `best: #${bestIdx}`;
  let html = `<div style="padding:8px 10px;background:${_judgeScoreBg(headerScore)};border-radius:6px;border:1px solid ${_judgeScoreBorder(headerScore)};margin-bottom:6px">
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px">
      <span style="font-size:12px;font-weight:600;color:var(--text-0)">${esc(label)}${!isSingle ? ` <span style="font-size:10px;color:var(--text-2);font-weight:400">${bestLabel}</span>` : ''}</span>
      ${_renderMiniScoreBar(headerScore)}
    </div>`;
  result.scores.forEach(s => {
    const isBest = s.candidate_index === bestIdx;
    const candLabel = useGroupLabel ? '组 #' + s.candidate_index : (isSingle ? 'Score' : '#' + s.candidate_index);
    html += `<div style="padding:4px 6px;margin-bottom:3px;background:var(--bg-0);border-radius:4px;border:1px solid ${isBest ? 'var(--green)' : 'var(--border)'}">
      <div style="display:flex;align-items:center;gap:6px;font-size:11px;${isBest ? 'font-weight:600' : ''}">
        <span style="min-width:60px;color:var(--text-1)">${candLabel}</span>
        <span style="color:${_judgeScoreColor(s.score)};font-weight:bold">${s.score}/10</span>
        ${isBest && !isSingle ? '<span style="color:var(--green);font-size:9px">BEST</span>' : ''}
      </div>
      ${s.reasoning ? `<div style="margin-top:2px;font-size:10px;color:var(--text-1);line-height:1.4">${esc(s.reasoning)}</div>` : ''}
      ${s.strengths && s.strengths.length ? `<div style="margin-top:2px;font-size:10px"><span style="color:var(--green)">+</span> ${s.strengths.map(x => esc(x)).join(' | ')}</div>` : ''}
      ${s.weaknesses && s.weaknesses.length ? `<div style="margin-top:1px;font-size:10px"><span style="color:var(--red,#e55)">-</span> ${s.weaknesses.map(x => esc(x)).join(' | ')}</div>` : ''}
    </div>`;
  });
  if (result.overall_analysis) {
    html += `<div style="margin-top:4px;font-size:10px;color:var(--text-2);border-top:1px solid var(--border);padding-top:4px;line-height:1.4">${esc(result.overall_analysis)}</div>`;
  }
  html += '</div>';
  return html;
}

function renderInlineJudgeSection(judgeMap, stageType) {
  if (!judgeMap || !Object.keys(judgeMap).length) return '';
  const viewLabels = { group: '三视图组整体评判', front: '正面', side: '侧面', back: '背面', first_frame: '首帧', last_frame: '尾帧', video: '视频' };
  const sid = 'ijs-' + Math.random().toString(36).slice(2, 8);
  let cards = '';
  for (const [key, result] of Object.entries(judgeMap)) {
    const label = viewLabels[key] || key;
    const isGroup = key === 'group';
    cards += _renderJudgeCard(label, result, isGroup);
  }
  return `<div style="margin-top:10px;padding-top:10px;border-top:1px solid var(--border)">
    <div style="cursor:pointer;font-size:12px;font-weight:600;color:var(--green);user-select:none;display:flex;align-items:center;gap:6px" onclick="togglePanel('${sid}',this)">
      <span style="display:inline-block;width:3px;height:14px;background:var(--green);border-radius:2px"></span>
      AutoJudger 评分
      <span id="${sid}-caret" style="font-size:10px;color:var(--text-2)">▴</span>
    </div>
    <div id="${sid}" style="margin-top:6px">${cards}</div>
  </div>`;
}

function _renderIterScoreDetails(sv, artifact) {
  if (!sv || !sv.scores || !sv.scores.length) return '';
  let h = '';
  const bestScore = sv.scores.length === 1 ? sv.scores[0] : sv.scores.reduce((a, b) => a.score >= b.score ? a : b, sv.scores[0]);
  const hasDetail = bestScore.reasoning || (bestScore.strengths && bestScore.strengths.length) || (bestScore.weaknesses && bestScore.weaknesses.length) || sv.overall_analysis;
  const hasDims = bestScore.character_consistency != null;
  if (!hasDetail && !hasDims) return '';
  h += '<details style="margin:2px 0 6px 168px"><summary style="font-size:10px;color:var(--text-2);cursor:pointer">评分理由与分析</summary>';
  h += '<div style="margin-top:4px;padding:6px 8px;background:var(--bg-0);border-radius:6px;border:1px solid var(--border);font-size:11px;line-height:1.5">';
  if (hasDims) {
    const dimLabels = { character_consistency: '角色一致性', first_frame_match: '首帧匹配', background_stability: '背景稳定性', motion_accuracy: '运动准确性', dialogue_sync: '台词一致性', visual_smoothness: '画面流畅度' };
    h += '<div class="jp-dim-grid" style="margin-bottom:6px">';
    for (const [dk, dl] of Object.entries(dimLabels)) {
      const dv = bestScore[dk];
      if (dv == null) continue;
      const dpct = Math.min(100, dv / 10 * 100);
      const dcolor = dv >= 7 ? 'var(--green)' : dv >= 5 ? 'var(--yellow)' : 'var(--red,#e55)';
      h += `<div class="jp-dim-item"><span class="jp-dim-label">${dl}</span><div class="jp-dim-bar-bg"><div class="jp-dim-bar-fill" style="width:${dpct}%;background:${dcolor}"></div></div><span class="jp-dim-val" style="color:${dcolor}">${dv}</span></div>`;
    }
    h += '</div>';
  }
  if (bestScore.reasoning) {
    h += `<div style="color:var(--text-1);margin-bottom:4px"><span style="font-weight:500">📝 评分理由:</span> ${esc(bestScore.reasoning)}</div>`;
  }
  if (bestScore.strengths && bestScore.strengths.length) {
    h += `<div style="color:var(--green);margin-bottom:2px"><span style="font-weight:500">✓ 优点:</span> ${bestScore.strengths.map(x => esc(x)).join(' · ')}</div>`;
  }
  if (bestScore.weaknesses && bestScore.weaknesses.length) {
    h += `<div style="color:var(--red,#e55);margin-bottom:2px"><span style="font-weight:500">✗ 不足:</span> ${bestScore.weaknesses.map(x => esc(x)).join(' · ')}</div>`;
  }
  if (sv.overall_analysis) {
    h += `<div style="color:var(--text-2);margin-top:4px;border-top:1px solid var(--border);padding-top:4px"><span style="font-weight:500">💡 总体分析:</span> ${esc(sv.overall_analysis)}</div>`;
  }
  if (sv.scores.length > 1) {
    const bestIdx = sv.best_candidate_index ?? 0;
    h += `<details style="margin-top:6px;border-top:1px solid var(--border);padding-top:6px"><summary style="font-size:11px;color:var(--text-2);cursor:pointer;font-weight:500">📊 全部候选评分 (${sv.scores.length} 个候选，最优=#${bestIdx})</summary>`;
    h += '<div style="margin-top:4px;display:flex;flex-direction:column;gap:6px">';
    sv.scores.forEach(cs => {
      const isBest = cs.candidate_index === bestIdx;
      const cScore = cs.score;
      const cPct = Math.min(100, cScore / 10 * 100);
      const cColor = cScore >= 7 ? 'var(--green)' : cScore >= 5 ? 'var(--yellow)' : 'var(--red,#e55)';
      h += `<div class="al-cand-card${isBest ? ' al-cand-best' : ''}">`;
      h += `<div class="al-cand-header"><span class="al-cand-idx">候选 #${cs.candidate_index}</span>${isBest ? '<span class="al-cand-best-badge">★ 最优</span>' : ''}<div class="jp-score-bar-bg" style="flex:1;max-width:100px"><div class="jp-score-bar-fill" style="width:${cPct}%;background:${cColor}"></div></div><span style="color:${cColor};font-weight:600;min-width:32px;text-align:right">${cScore}/10</span></div>`;

      h += _alCandidateThumb(artifact, cs.candidate_index);

      if (cs.character_consistency != null) {
        const dl = { character_consistency:'角色一致性', first_frame_match:'首帧匹配', background_stability:'背景稳定性', motion_accuracy:'运动准确性', dialogue_sync:'台词一致性', visual_smoothness:'画面流畅度' };
        h += '<div class="jp-dim-grid jp-dim-grid-compact" style="margin:4px 0">';
        for (const [dk, label] of Object.entries(dl)) {
          const dv = cs[dk]; if (dv == null) continue;
          const dp = Math.min(100, dv / 10 * 100);
          const dc = dv >= 7 ? 'var(--green)' : dv >= 5 ? 'var(--yellow)' : 'var(--red,#e55)';
          h += `<div class="jp-dim-item"><span class="jp-dim-label">${label}</span><div class="jp-dim-bar-bg"><div class="jp-dim-bar-fill" style="width:${dp}%;background:${dc}"></div></div><span class="jp-dim-val" style="color:${dc}">${dv}</span></div>`;
        }
        h += '</div>';
      }
      if (cs.reasoning) h += `<div style="font-size:10px;color:var(--text-1);margin-top:2px">📝 ${esc(cs.reasoning)}</div>`;
      if (cs.strengths && cs.strengths.length) h += `<div style="font-size:10px;color:var(--green)">✓ ${cs.strengths.map(x => esc(x)).join(' · ')}</div>`;
      if (cs.weaknesses && cs.weaknesses.length) h += `<div style="font-size:10px;color:var(--red,#e55)">✗ ${cs.weaknesses.map(x => esc(x)).join(' · ')}</div>`;
      h += '</div>';
    });
    h += '</div></details>';
  }
  h += '</div></details>';
  return h;
}

function _alCandidateThumb(artifact, candidateIdx) {
  if (!artifact) return '';
  if (artifact.kind === 'portrait') {
    const groups = (artifact.data && artifact.data.portrait_groups) || [];
    const g = groups.find(gr => gr.idx === candidateIdx);
    if (g) {
      let th = '<div style="display:flex;gap:3px;margin:4px 0">';
      ['front', 'side', 'back'].forEach(v => {
        if (g[v]) th += `<img src="/media/${g[v]}" alt="${v}" style="height:48px;border-radius:3px;border:1px solid var(--border);cursor:pointer" loading="lazy" onclick="openImg(this.src)">`;
      });
      th += '</div>';
      return th;
    }
  }
  if (artifact.kind === 'frame') {
    const ffPath = artifact.candidates ? artifact.candidates[candidateIdx] : null;
    const lfPath = artifact.lastFrameCandidates ? artifact.lastFrameCandidates[candidateIdx] : null;
    if (ffPath || lfPath) {
      let th = '<div style="display:flex;gap:4px;margin:4px 0">';
      if (ffPath) th += `<div style="text-align:center"><img src="/media/${ffPath}" style="height:48px;border-radius:3px;border:1px solid var(--border);cursor:pointer" loading="lazy" onclick="openImg(this.src)"><div style="font-size:8px;color:var(--text-2)">首帧</div></div>`;
      if (lfPath) th += `<div style="text-align:center"><img src="/media/${lfPath}" style="height:48px;border-radius:3px;border:1px solid var(--border);cursor:pointer" loading="lazy" onclick="openImg(this.src)"><div style="font-size:8px;color:var(--text-2)">尾帧</div></div>`;
      th += '</div>';
      return th;
    }
  }
  if (artifact.kind === 'video') {
    const vPath = artifact.candidates ? artifact.candidates[candidateIdx] : null;
    if (vPath) {
      return `<div style="margin:4px 0"><video src="/media/${vPath}" style="height:56px;border-radius:3px;border:1px solid var(--border)" muted playsinline preload="metadata" onmouseenter="this.play()" onmouseleave="this.pause();this.currentTime=0"></video></div>`;
    }
  }
  return '';
}

function _alParseScoreKey(stage, key) {
  if (stage === 'portrait') {
    return { type: 'portrait', identifier: key.replace('portrait_', '') };
  }
  if (stage === 'frame') {
    // New paired format: frame_{idx}
    const m2 = key.match(/^frame_(\d+)$/);
    if (m2) return { type: 'frame', shotIdx: m2[1], frameType: 'frame_pair' };
    // Legacy format: frame_{idx}_{type}
    const m = key.match(/^frame_(\d+)_(.+)$/);
    if (m) return { type: 'frame', shotIdx: m[1], frameType: m[2] };
  }
  if (stage === 'video') {
    const m = key.match(/^video_(\d+)$/);
    if (m) return { type: 'video', shotIdx: m[1] };
  }
  return null;
}

function _alGetArtifact(artifacts, parsed, snapshotData, iterNum) {
  if (!artifacts || !parsed) return null;

  const _snapItem = (category, itemKey) => {
    if (!snapshotData || iterNum == null) return null;
    const snap = snapshotData[String(iterNum)];
    if (!snap) return null;
    return category === 'portraits'
      ? (snap.portraits && snap.portraits[itemKey])
      : (snap.shots && snap.shots[itemKey]);
  };

  if (parsed.type === 'portrait') {
    const portraits = artifacts.portraits || {};
    let dirName = '', info = null;
    for (const [dn, inf] of Object.entries(portraits)) {
      if (dn.endsWith('_' + parsed.identifier) || dn.includes('_' + parsed.identifier)) {
        dirName = dn; info = inf; break;
      }
    }
    if (!info) return null;
    const snapP = _snapItem('portraits', dirName);
    const merged = Object.assign({}, info);
    if (snapP) {
      if (snapP.portrait_groups) merged.portrait_groups = snapP.portrait_groups;
      if (snapP.judge_results) merged.judge_results = snapP.judge_results;
      for (const v of ['front', 'side', 'back']) {
        if (snapP[v]) merged[v] = snapP[v];
        if (snapP[v + '_candidates']) merged[v + '_candidates'] = snapP[v + '_candidates'];
      }
    }
    return { kind: 'portrait', data: merged, dirName };
  }
  if (parsed.type === 'frame') {
    const shot = (artifacts.shots || {})[parsed.shotIdx];
    if (!shot) return null;
    const desc = shot.description || {};
    const snapS = _snapItem('shots', parsed.shotIdx);
    if (parsed.frameType === 'frame_pair') {
      return {
        kind: 'frame', shotIdx: parsed.shotIdx, frameType: 'frame_pair',
        image: (snapS && snapS.first_frame) || shot.first_frame,
        lastFrame: (snapS && snapS.last_frame) || shot.last_frame || null,
        candidates: (snapS && snapS.first_frame_candidates) || shot.first_frame_candidates || [],
        lastFrameCandidates: (snapS && snapS.last_frame_candidates) || shot.last_frame_candidates || [],
        selectedIdx: shot.first_frame_selected_idx,
        promptText: desc.ff_desc || '',
        lastPromptText: desc.lf_desc || '',
      };
    }
    const promptText = parsed.frameType === 'first_frame' ? (desc.ff_desc || '') : (desc.lf_desc || '');
    const candKey = parsed.frameType + '_candidates';
    return {
      kind: 'frame', shotIdx: parsed.shotIdx, frameType: parsed.frameType,
      image: (snapS && snapS[parsed.frameType]) || shot[parsed.frameType],
      candidates: (snapS && snapS[candKey]) || shot[candKey] || [],
      selectedIdx: shot[parsed.frameType + '_selected_idx'],
      promptText,
    };
  }
  if (parsed.type === 'video') {
    const shot = (artifacts.shots || {})[parsed.shotIdx];
    if (!shot) return null;
    const desc = shot.description || {};
    const snapS = _snapItem('shots', parsed.shotIdx);
    return {
      kind: 'video', shotIdx: parsed.shotIdx,
      video: (snapS && snapS.video) || shot.video,
      candidates: (snapS && snapS.video_candidates) || shot.video_candidates || [],
      selectedIdx: shot.video_selected_idx,
      promptText: desc.motion_desc || '',
    };
  }
  return null;
}

function _alRenderArtifactPreview(artifact, sv) {
  if (!artifact) return '';
  let h = '';
  const isRetry = (sv && sv.scores && sv.scores.length > 1);

  if (artifact.kind === 'portrait') {
    const info = artifact.data;
    const groups = info.portrait_groups || [];
    if (groups.length) {
      h += '<div class="al-artifact-grid">';
      groups.forEach((g, gi) => {
        const bestIdx = sv && sv.best_candidate_index != null ? sv.best_candidate_index : -1;
        const isSelected = bestIdx === g.idx || (info.group_selected_idx != null && g.idx === info.group_selected_idx);
        h += `<div class="al-artifact-portrait-group${isSelected ? ' al-artifact-selected' : ''}">`;
        if (isSelected) h += '<span class="al-artifact-sel-badge">✓ 选中</span>';
        h += `<div class="al-portrait-triple">`;
        ['front', 'side', 'back'].forEach(v => {
          if (g[v]) h += `<img src="/media/${g[v]}" alt="${v}" class="al-artifact-thumb" loading="lazy" onclick="openImg(this.src)">`;
        });
        h += '</div>';
        const matchScore = sv && sv.scores ? sv.scores.find(s => s.candidate_index === g.idx) : null;
        if (matchScore) h += `<div class="al-artifact-score">${matchScore.score}/10</div>`;
        h += '</div>';
      });
      h += '</div>';
    } else {
      const views = ['front', 'side', 'back'].filter(v => info[v]);
      if (views.length) {
        h += '<div class="al-artifact-grid">';
        h += '<div class="al-artifact-portrait-group">';
        h += '<div class="al-portrait-triple">';
        views.forEach(v => {
          h += `<img src="/media/${info[v]}" alt="${v}" class="al-artifact-thumb" loading="lazy" onclick="openImg(this.src)">`;
        });
        h += '</div></div></div>';
      }
    }
    return h;
  }

  if (artifact.kind === 'frame') {
    if (artifact.promptText) {
      h += `<div class="al-artifact-prompt"><span class="al-artifact-prompt-label">首帧 Prompt:</span> ${esc(artifact.promptText.slice(0, 200))}${artifact.promptText.length > 200 ? '…' : ''}</div>`;
    }
    if (artifact.lastFrame && artifact.lastPromptText) {
      h += `<div class="al-artifact-prompt"><span class="al-artifact-prompt-label">尾帧 Prompt:</span> ${esc(artifact.lastPromptText.slice(0, 200))}${artifact.lastPromptText.length > 200 ? '…' : ''}</div>`;
    }
    const isPaired = artifact.frameType === 'frame_pair';
    const hasLastCands = isPaired && artifact.lastFrameCandidates && artifact.lastFrameCandidates.length > 1;

    if (isRetry && (artifact.candidates.length > 1 || hasLastCands)) {
      const numCands = Math.max(artifact.candidates.length, hasLastCands ? artifact.lastFrameCandidates.length : 0);
      h += '<div class="al-artifact-grid">';
      for (let ci = 0; ci < numCands; ci++) {
        const matchScore = sv.scores.find(s => s.candidate_index === ci);
        const isBest = sv.best_candidate_index === ci;
        h += `<div class="al-artifact-card${isBest ? ' al-artifact-selected' : ''}" style="min-width:0">`;
        if (isBest) h += '<span class="al-artifact-sel-badge">✓ Best</span>';
        const ffPath = artifact.candidates[ci];
        const lfPath = hasLastCands ? artifact.lastFrameCandidates[ci] : null;
        if (ffPath && lfPath) {
          h += `<div style="display:flex;gap:4px">
            <div style="text-align:center;flex:1"><img src="/media/${ffPath}" alt="首帧 ${ci}" class="al-artifact-thumb-lg" loading="lazy" onclick="openImg(this.src)"><div style="font-size:9px;color:var(--text-2)">首帧</div></div>
            <div style="text-align:center;flex:1"><img src="/media/${lfPath}" alt="尾帧 ${ci}" class="al-artifact-thumb-lg" loading="lazy" onclick="openImg(this.src)"><div style="font-size:9px;color:var(--text-2)">尾帧</div></div>
          </div>`;
        } else if (ffPath) {
          h += `<img src="/media/${ffPath}" alt="候选 ${ci}" class="al-artifact-thumb-lg" loading="lazy" onclick="openImg(this.src)">`;
        }
        if (matchScore) h += `<div class="al-artifact-score">${matchScore.score}/10</div>`;
        h += '</div>';
      }
      h += '</div>';
    } else {
      h += '<div class="al-artifact-grid">';
      if (artifact.image) {
        h += `<div class="al-artifact-card"><span class="al-artifact-sel-badge">首帧</span><img src="/media/${artifact.image}" alt="首帧" class="al-artifact-thumb-lg" loading="lazy" onclick="openImg(this.src)"></div>`;
      }
      if (artifact.lastFrame) {
        h += `<div class="al-artifact-card"><span class="al-artifact-sel-badge">尾帧</span><img src="/media/${artifact.lastFrame}" alt="尾帧" class="al-artifact-thumb-lg" loading="lazy" onclick="openImg(this.src)"></div>`;
      }
      h += '</div>';
    }
    return h;
  }

  if (artifact.kind === 'video') {
    if (artifact.promptText) {
      h += `<div class="al-artifact-prompt"><span class="al-artifact-prompt-label">Motion:</span> ${esc(artifact.promptText.slice(0, 200))}${artifact.promptText.length > 200 ? '…' : ''}</div>`;
    }
    if (isRetry && artifact.candidates.length > 1) {
      h += '<div class="al-artifact-grid">';
      artifact.candidates.forEach((cPath, ci) => {
        const matchScore = sv.scores.find(s => s.candidate_index === ci);
        const isBest = sv.best_candidate_index === ci;
        h += `<div class="al-artifact-card${isBest ? ' al-artifact-selected' : ''}">`;
        if (isBest) h += '<span class="al-artifact-sel-badge">✓ Best</span>';
        h += `<video src="/media/${cPath}" class="al-artifact-video" muted playsinline preload="metadata" onmouseenter="this.play()" onmouseleave="this.pause();this.currentTime=0"></video>`;
        if (matchScore) h += `<div class="al-artifact-score">${matchScore.score}/10</div>`;
        h += '</div>';
      });
      h += '</div>';
    } else if (artifact.video) {
      h += `<div class="al-artifact-single"><video src="/media/${artifact.video}" class="al-artifact-video" controls muted playsinline preload="metadata"></video></div>`;
    }
    return h;
  }

  return '';
}

function renderAdaptiveLog(adaptiveLog, artifactsData, adaptiveSnapshots) {
  if (!adaptiveLog || !adaptiveLog.length) return '';
  let html = '<div class="artifact-section"><div class="artifact-title">AutoJudger 自适应迭代历史</div>';
  adaptiveLog.forEach((rec, i) => {
    const statusColor = rec.improved ? 'var(--green)' : 'var(--text-2)';
    const statusIcon = rec.improved ? '✓ 有改善' : '— 无改善';
    const _stageLabels = {
      portrait: '肖像', frame: '帧图', video: '视频',
      pair_fix: '首尾帧配对修复', coherence_fix: '跨Shot连贯性修复',
      consistency_fix: '一致性修复',
      video_transition_fix: '视频衔接修复',
    };
    const _stageIcons = {
      portrait: '🎨', frame: '🖼️', video: '🎬',
      pair_fix: '🔗', coherence_fix: '🔍', consistency_fix: '🔍',
      video_transition_fix: '🔗',
    };
    const _iterLabel = rec.stage && rec.sub_iteration
      ? `${_stageIcons[rec.stage] || '⚙️'} ${_stageLabels[rec.stage] || rec.stage} #${rec.sub_iteration}`
      : `迭代 #${rec.iteration}`;
    const strategyTag = rec.strategy_used
      ? `<span class="al-strategy-tag al-strategy-${rec.strategy_used}">${esc(rec.strategy_used)}</span>` : '';
    const isPairFix = rec.stage === 'pair_fix';
    const isCoherenceFix = rec.stage === 'coherence_fix';
    const borderColor = isPairFix ? 'rgba(88,166,255,.3)' : isCoherenceFix ? 'rgba(163,113,247,.3)' : 'var(--border)';

    html += `<div class="al-record" style="border-color:${borderColor}">
      <div class="al-record-header">
        <div class="al-record-title">${_iterLabel} ${strategyTag}</div>
        <span style="color:${statusColor};font-size:12px;font-weight:500">${statusIcon}</span>
      </div>`;

    const _snapForIter = adaptiveSnapshots || {};

    // Pre-action scores (initial generation scores before retry/modify)
    if (rec.pre_action_scores && Object.keys(rec.pre_action_scores).length) {
      const isRetryOrModify = rec.strategy_used === 'retry' || rec.strategy_used === 'modify' || rec.strategy_used === 'mixed';
      if (isRetryOrModify) {
        html += '<div class="al-pre-scores">';
        html += '<div style="font-size:11px;font-weight:600;color:var(--text-2);margin-bottom:6px;display:flex;align-items:center;gap:4px"><span style="display:inline-block;width:3px;height:12px;background:var(--text-2);border-radius:2px;opacity:.5"></span>优化前评分</div>';
        for (const [pk, pv] of Object.entries(rec.pre_action_scores)) {
          const preScore = typeof pv === 'number' ? pv : 0;
          const parsed = _alParseScoreKey(rec.stage, pk);
          const _pkLabel = parsed
            ? (parsed.type === 'portrait' ? `肖像: ${parsed.identifier}`
              : parsed.type === 'frame' ? `Shot ${parsed.shotIdx} ${parsed.frameType === 'frame_pair' ? '首尾帧' : parsed.frameType === 'first_frame' ? '首帧' : '尾帧'}`
              : `Shot ${parsed.shotIdx} 视频`)
            : pk;

          const prevSnapArtifact = _alGetArtifact(artifactsData, parsed, _snapForIter, rec.iteration);
          let prevThumb = '';
          if (prevSnapArtifact) {
            if (prevSnapArtifact.kind === 'portrait') {
              const info = prevSnapArtifact.data;
              const views = ['front', 'side', 'back'].filter(v => info[v]);
              if (views.length) {
                prevThumb = '<div style="display:flex;gap:3px;margin:4px 0">';
                views.forEach(v => { prevThumb += `<img src="/media/${info[v]}" style="height:40px;border-radius:3px;border:1px solid var(--border);cursor:pointer" loading="lazy" onclick="openImg(this.src)">`; });
                prevThumb += '</div>';
              }
            } else if (prevSnapArtifact.kind === 'frame') {
              prevThumb = '<div style="display:flex;gap:3px;margin:4px 0">';
              if (prevSnapArtifact.image) prevThumb += `<div style="text-align:center"><img src="/media/${prevSnapArtifact.image}" style="height:40px;border-radius:3px;border:1px solid var(--border);cursor:pointer" loading="lazy" onclick="openImg(this.src)"><div style="font-size:8px;color:var(--text-2)">首帧</div></div>`;
              if (prevSnapArtifact.lastFrame) prevThumb += `<div style="text-align:center"><img src="/media/${prevSnapArtifact.lastFrame}" style="height:40px;border-radius:3px;border:1px solid var(--border);cursor:pointer" loading="lazy" onclick="openImg(this.src)"><div style="font-size:8px;color:var(--text-2)">尾帧</div></div>`;
              prevThumb += '</div>';
            } else if (prevSnapArtifact.kind === 'video' && prevSnapArtifact.video) {
              prevThumb = `<div style="margin:4px 0"><video src="/media/${prevSnapArtifact.video}" style="height:48px;border-radius:3px;border:1px solid var(--border)" muted playsinline preload="metadata" onmouseenter="this.play()" onmouseleave="this.pause();this.currentTime=0"></video></div>`;
            }
          }

          html += `<div class="al-score-item" style="opacity:.7">
            <div class="al-score-header">
              <span class="al-score-key" style="color:var(--text-2)">${esc(_pkLabel)}</span>
              ${_renderMiniScoreBar(preScore)}
            </div>
            ${prevThumb}
          </div>`;
        }
        html += '</div>';
        html += `<div style="text-align:center;color:var(--text-2);font-size:11px;margin:4px 0">↓ <span style="font-weight:500">${esc(rec.strategy_used)}</span> 优化后 ↓</div>`;
      }
    }

    // Stage scores with artifact previews and VLM reasoning
    // Use next snapshot (iter+1) for post-action artifacts: snapshot iter_N is PRE-action,
    // so the post-action state lives in iter_{N+1} or falls back to current working dir.
    if (rec.stage_scores && Object.keys(rec.stage_scores).length) {
      html += '<div class="al-scores">';
      for (const [sk, sv] of Object.entries(rec.stage_scores)) {
        const score = sv && sv.scores && sv.scores.length ? Math.max(...sv.scores.map(x => x.score)) : (Array.isArray(sv) && sv.length ? Math.max(...sv.map(x => x.score || 0)) : 0);
        const parsed = _alParseScoreKey(rec.stage, sk);
        const artifact = _alGetArtifact(artifactsData, parsed, _snapForIter, rec.iteration + 1);
        const _keyLabel = parsed
          ? (parsed.type === 'portrait' ? `肖像: ${parsed.identifier}`
            : parsed.type === 'frame' ? `Shot ${parsed.shotIdx} ${parsed.frameType === 'frame_pair' ? '首尾帧' : parsed.frameType === 'first_frame' ? '首帧' : '尾帧'}`
            : `Shot ${parsed.shotIdx} 视频`)
          : sk;

        html += `<div class="al-score-item">
          <div class="al-score-header">
            <span class="al-score-key">${esc(_keyLabel)}</span>
            ${_renderMiniScoreBar(score)}
          </div>`;

        // Artifact preview (images, videos, candidates)
        html += _alRenderArtifactPreview(artifact, sv);

        // Score details (reasoning, strengths, weaknesses)
        html += _renderIterScoreDetails(sv, artifact);
        html += '</div>';
      }
      html += '</div>';
    }

    // Pair check results (for pair_fix records)
    if (isPairFix && rec.pair_check_results) {
      html += _renderAlPairCheckResults(rec.pair_check_results);
    }

    // Coherence results (for coherence_fix records)
    if (isCoherenceFix && rec.coherence_results) {
      html += _renderAlCoherenceResults(rec.coherence_results);
    }

    // Repair actions
    if (rec.repair_actions && rec.repair_actions.length) {
      html += `<div class="al-repair-section">
        <div class="al-repair-title">🔧 修复动作 (${rec.repair_actions.length})</div>
        ${rec.repair_actions.map(a => `<div class="al-repair-item">
          <span class="al-repair-shot">Shot ${a.shot_idx}</span>
          ${a.root_cause ? `<span class="al-repair-cause">${esc(_alRootCauseLabel(a.root_cause))}</span>` : ''}
          ${a.dimension ? `<span class="al-dim-tag">${esc(_alDimLabel(a.dimension))}</span>` : ''}
          ${a.severity ? `<span class="al-severity">${a.severity >= 7 ? '🔴' : '🟡'} ${a.severity}</span>` : ''}
          ${a.action ? `<span class="al-repair-action-text">${esc(a.action)}</span>` : ''}
          ${a.issue ? `<div class="al-repair-issue">${esc(a.issue)}</div>` : ''}
        </div>`).join('')}
      </div>`;
    }

    // Actions taken
    if (rec.actions_taken && rec.actions_taken.length) {
      html += `<div style="font-size:12px;color:var(--text-1);margin-bottom:4px">
        <span style="font-weight:500">执行动作:</span> ${rec.actions_taken.map(a => `<code style="font-size:11px;padding:1px 4px;background:var(--bg-2);border-radius:3px">${esc(a)}</code>`).join(' ')}
      </div>`;
    }

    // File modifications with before/after diff
    if (rec.file_modifications_applied && rec.file_modifications_applied.length) {
      html += '<div class="al-file-mods">';
      html += '<div class="al-file-mods-title">📝 文件修改</div>';
      rec.file_modifications_applied.forEach(m => {
        html += `<div class="al-file-mod">
          <code class="al-file-path">${esc(m.file_path)}</code>
          ${m.field_path ? `<span class="al-field-path">${esc(m.field_path)}</span>` : ''}
          ${m.action ? `<span class="al-mod-action">${esc(m.action)}</span>` : ''}
          ${m.reason ? `<div class="al-mod-reason">${esc(m.reason)}</div>` : ''}
          ${m.old_value && m.new_value ? `<details class="al-mod-diff"><summary>查看变更</summary>
            <div class="al-diff-old">旧: ${esc(m.old_value.slice(0, 300))}${m.old_value.length > 300 ? '...' : ''}</div>
            <div class="al-diff-new">新: ${esc(m.new_value.slice(0, 300))}${m.new_value.length > 300 ? '...' : ''}</div>
          </details>` : ''}
        </div>`;
      });
      html += '</div>';
    }

    // Suggestions
    if (rec.suggestions && rec.suggestions.length) {
      html += '<details class="al-suggestions"><summary>改进建议 (' + rec.suggestions.length + ')</summary>';
      html += '<div class="al-suggestions-list">';
      rec.suggestions.forEach(s => {
        html += `<div class="al-suggestion">
          <span class="al-suggestion-priority">P${s.priority || 3}</span>
          ${s.action_type ? `<span class="al-suggestion-type">${esc(s.action_type)}</span>` : ''}
          <strong>${esc(s.target_stage)}/${esc(s.target_identifier)}</strong>: ${esc(s.issue_description || '')}
          ${s.suggested_prompt_modification ? `<div class="al-suggestion-prompt">${esc(s.suggested_prompt_modification.slice(0, 200))}</div>` : ''}
        </div>`;
      });
      html += '</div></details>';
    }
    html += '</div>';
  });
  html += '</div>';
  return html;
}

function _renderAlPairCheckResults(pc) {
  const items = pc.items || [];
  if (!items.length) return '';
  const inconsistent = items.filter(i => !i.is_consistent);
  let h = `<div class="al-check-section">
    <div class="al-check-title">🔗 配对检查结果 <span class="${pc.all_consistent ? 'al-check-ok' : 'al-check-warn'}">${pc.all_consistent ? '✓ 全部一致' : `${inconsistent.length}/${items.length} 不一致`}</span></div>
    <div class="al-check-items">`;
  items.forEach(item => {
    const ok = item.is_consistent !== false;
    const sc = item.consistency_score || 10;
    const color = ok ? 'var(--green)' : sc >= 5 ? 'var(--yellow)' : 'var(--red,#e55)';
    h += `<div class="al-check-item ${ok ? '' : 'al-check-item-issue'}">
      <span>Shot ${item.shot_idx}</span>
      <span style="color:${color};font-weight:600">${sc}/10</span>
      ${!ok ? `<span class="al-check-cause">${esc(_alRootCauseLabel(item.root_cause))}</span>` : ''}
    </div>`;
    if (!ok && item.issue_description) {
      h += `<div class="al-check-detail">${esc(item.issue_description)}</div>`;
    }
  });
  h += '</div></div>';
  return h;
}

function _renderAlCoherenceResults(cr) {
  const windows = cr.windows || [];
  if (!windows.length) return '';
  let h = `<div class="al-check-section" style="border-color:rgba(163,113,247,.2)">
    <div class="al-check-title">🔍 连贯性检查结果 <span class="${cr.all_coherent ? 'al-check-ok' : 'al-check-warn'}">${cr.all_coherent ? '✓ 连贯' : `${(cr.problematic_shots || []).length} 个问题shot`}</span></div>`;
  windows.forEach(w => {
    const hasIss = w.issues && w.issues.length > 0;
    const sc = w.coherence_score || 10;
    const color = sc >= 7 ? 'var(--green)' : sc >= 5 ? 'var(--yellow)' : 'var(--red,#e55)';
    h += `<div class="al-coherence-window">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px">
        <span style="font-size:11px;font-weight:500">窗口 [${(Array.isArray(w.window_shots) ? w.window_shots : []).join(', ')}]</span>
        <span style="color:${color};font-weight:600;font-size:11px">${sc}/10</span>
      </div>`;
    if (hasIss) {
      w.issues.forEach(iss => {
        const sColor = iss.severity >= 7 ? 'var(--red,#e55)' : iss.severity >= 5 ? 'var(--yellow)' : 'var(--text-2)';
        h += `<div class="al-coherence-iss">
          <span class="al-dim-tag">${esc(_alDimLabel(iss.dimension))}</span>
          Shot ${iss.shot_idx}
          <span style="color:${sColor};font-size:10px;font-weight:600">严重度${iss.severity}</span>
          <div style="font-size:10px;color:var(--text-1);margin-top:2px">${esc(iss.description)}</div>
        </div>`;
      });
    }
    if (w.analysis) {
      h += `<div style="font-size:10px;color:var(--text-2);margin-top:4px">${esc(w.analysis)}</div>`;
    }
    h += '</div>';
  });
  h += '</div>';
  return h;
}

function _alRootCauseLabel(rc) {
  return { first_frame_deviation: '首帧偏差', last_frame_deviation: '尾帧偏差', both_deviation: '双帧偏差', description_conflict: '描述冲突' }[rc] || rc || '';
}
function _alDimLabel(d) {
  return { narrative_flow: '叙事', scene_continuity: '场景', character_consistency: '角色', physical_plausibility: '物理' }[d] || d || '';
}

function renderPairCheckHistory(rounds) {
  if (!rounds || !rounds.length) return '';
  let html = '<div class="artifact-section" style="margin-top:20px"><div class="artifact-title">🔗 首尾帧配对检查记录</div>';
  rounds.forEach((pc, i) => {
    const items = pc.items || [];
    const inconsistent = items.filter(it => !it.is_consistent);
    const borderColor = pc.all_consistent ? 'rgba(63,185,80,.3)' : 'rgba(210,153,34,.3)';
    html += `<div style="margin-bottom:12px;padding:12px;background:var(--bg-1);border-radius:8px;border:1px solid ${borderColor}">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px">
        <div style="font-size:13px;font-weight:600">第 ${i + 1} 轮配对检查</div>
        <span style="color:${pc.all_consistent ? 'var(--green)' : 'var(--yellow)'};font-size:12px;font-weight:500">
          ${pc.all_consistent ? '✓ 全部一致' : `⚠ ${inconsistent.length}/${items.length} 不一致`}
        </span>
      </div>
      <div style="display:flex;flex-wrap:wrap;gap:6px">`;
    items.forEach(item => {
      const ok = item.is_consistent !== false;
      const sc = item.consistency_score || 10;
      const color = ok ? 'var(--green)' : sc >= 5 ? 'var(--yellow)' : 'var(--red,#e55)';
      const bg = ok ? 'rgba(63,185,80,.08)' : sc >= 5 ? 'rgba(210,153,34,.08)' : 'rgba(229,83,75,.08)';
      const detId = 'pch-' + i + '-' + item.shot_idx;
      html += `<div style="padding:6px 10px;border-radius:6px;background:${bg};border:1px solid ${color.replace(')', ',.3)')};cursor:${ok ? 'default' : 'pointer'};min-width:80px"
        ${!ok ? `onclick="togglePanel('${detId}',this)"` : ''}>
        <div style="display:flex;justify-content:space-between;gap:8px;font-size:11px">
          <span>Shot ${item.shot_idx}</span>
          <span style="color:${color};font-weight:600">${sc}/10</span>
        </div>
        ${!ok ? `<div style="font-size:10px;color:var(--text-2);margin-top:2px">${esc(_alRootCauseLabel(item.root_cause))}</div>` : ''}
      </div>`;
      if (!ok) {
        html += `<div id="${detId}" style="display:none;width:100%;padding:8px 10px;margin-top:-2px;background:var(--bg-0);border-radius:0 0 6px 6px;border:1px solid var(--border);border-top:none;font-size:11px;color:var(--text-1)">
          ${item.issue_description ? `<div style="margin-bottom:4px">${esc(item.issue_description)}</div>` : ''}
          ${item.suggested_fix ? `<div style="color:var(--blue)">建议: ${esc(item.suggested_fix)}</div>` : ''}
        </div>`;
      }
    });
    html += '</div></div>';
  });
  html += '</div>';
  return html;
}

function renderCoherenceHistory(rounds) {
  if (!rounds || !rounds.length) return '';
  let html = '<div class="artifact-section" style="margin-top:20px"><div class="artifact-title">🔍 跨Shot连贯性检查记录</div>';
  rounds.forEach((entry, i) => {
    const cr = entry.data || entry;
    const fname = entry.file || `第 ${i + 1} 轮`;
    const isFinal = fname.includes('final');
    const windows = cr.windows || [];
    const borderColor = cr.all_coherent ? 'rgba(63,185,80,.3)' : 'rgba(163,113,247,.3)';
    html += `<div style="margin-bottom:12px;padding:12px;background:var(--bg-1);border-radius:8px;border:1px solid ${borderColor}">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px">
        <div style="font-size:13px;font-weight:600">${isFinal ? '📋 最终连贯性报告' : `第 ${i + 1} 轮连贯性检查`}</div>
        <span style="color:${cr.all_coherent ? 'var(--green)' : 'var(--yellow)'};font-size:12px;font-weight:500">
          ${cr.all_coherent ? '✓ 连贯' : `⚠ ${(cr.problematic_shots || []).length} 个问题shot`}
        </span>
      </div>`;
    windows.forEach(w => {
      const hasIss = w.issues && w.issues.length > 0;
      const sc = w.coherence_score || 10;
      const color = sc >= 7 ? 'var(--green)' : sc >= 5 ? 'var(--yellow)' : 'var(--red,#e55)';
      html += `<div style="margin-bottom:8px;padding:8px 10px;border-radius:6px;background:var(--bg-0);border:1px solid var(--border)">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:${hasIss ? '6px' : '0'}">
          <span style="font-size:12px;font-weight:500">窗口 [${(Array.isArray(w.window_shots) ? w.window_shots : []).join(', ')}]</span>
          <span style="color:${color};font-weight:600;font-size:12px">${sc}/10</span>
        </div>`;
      if (hasIss) {
        w.issues.forEach(iss => {
          const dimColors = { narrative_flow: 'var(--blue)', scene_continuity: 'var(--green)', character_consistency: 'var(--purple,#a371f7)', physical_plausibility: 'var(--yellow)' };
          const dColor = dimColors[iss.dimension] || 'var(--text-2)';
          html += `<div style="padding:4px 0;border-top:1px solid var(--border);font-size:11px">
            <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap">
              <span style="padding:1px 6px;border-radius:3px;background:${dColor.replace(')', ',.12)')};color:${dColor};font-size:10px;font-weight:500">${esc(_alDimLabel(iss.dimension))}</span>
              <span>Shot ${iss.shot_idx}</span>
              <span style="color:${iss.severity >= 7 ? 'var(--red,#e55)' : 'var(--yellow)'};font-size:10px;font-weight:600">${iss.severity >= 7 ? '🔴' : '🟡'} ${iss.severity}</span>
            </div>
            <div style="margin-top:2px;color:var(--text-1)">${esc(iss.description)}</div>
            ${iss.suggested_fix ? `<div style="margin-top:2px;color:var(--blue);font-size:10px">建议: ${esc(iss.suggested_fix)}</div>` : ''}
          </div>`;
        });
      } else {
        html += '<div style="font-size:11px;color:var(--green)">✓ 连贯性良好</div>';
      }
      if (w.analysis) {
        html += `<div style="font-size:10px;color:var(--text-2);margin-top:4px;padding-top:4px;border-top:1px solid var(--border)">${esc(w.analysis)}</div>`;
      }
      html += '</div>';
    });
    html += '</div>';
  });
  html += '</div>';
  return html;
}

async function loadJudgeResults(taskId, subName, containerId) {
  const el = document.getElementById(containerId);
  if (!el) return;
  try {
    const data = await api(`/api/tasks/${taskId}/subtasks/${encodeURIComponent(subName)}/judge-results`);
    el.innerHTML = renderJudgeResults(data);
  } catch (e) {
    el.innerHTML = `<div style="color:var(--text-2);font-size:13px">加载评分结果失败: ${esc(e.message)}</div>`;
  }
}

function renderJudgeResults(data) {
  let html = '';
  const scoreColor = (s) => s >= 7 ? 'var(--green)' : s >= 5 ? 'var(--yellow)' : 'var(--red,#e55)';
  const scoreBg = (s) => s >= 7 ? 'rgba(63,185,80,.1)' : s >= 5 ? 'rgba(210,153,34,.1)' : 'rgba(229,83,75,.1)';
  const scoreBorder = (s) => s >= 7 ? 'rgba(63,185,80,.3)' : s >= 5 ? 'rgba(210,153,34,.3)' : 'rgba(229,83,75,.3)';

  const renderScoreBar = (score) => {
    const pct = Math.min(100, Math.max(0, score / 10 * 100));
    return `<div style="display:flex;align-items:center;gap:6px;min-width:120px">
      <div style="flex:1;height:6px;background:var(--border);border-radius:3px;overflow:hidden">
        <div style="width:${pct}%;height:100%;background:${scoreColor(score)};border-radius:3px;transition:width .3s"></div>
      </div>
      <span style="color:${scoreColor(score)};font-weight:bold;font-size:13px;min-width:28px">${score}/10</span>
    </div>`;
  };

  const renderScoreCard = (label, result) => {
    if (!result || !result.scores) return '';
    const bestIdx = result.best_candidate_index;
    const isSingle = result.scores.length === 1;
    const headerScore = isSingle ? result.scores[0].score : Math.max(...result.scores.map(s=>s.score));
    return `<div style="margin-bottom:12px;padding:12px;background:${scoreBg(headerScore)};border-radius:8px;border:1px solid ${scoreBorder(headerScore)}">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px">
        <div style="font-size:13px;font-weight:600;color:var(--text-0)">${esc(label)}${!isSingle ? ` <span style="font-size:11px;color:var(--text-2);font-weight:400">best: #${bestIdx}</span>` : ''}</div>
        ${renderScoreBar(headerScore)}
      </div>
      ${result.scores.map(s => {
        const isBest = s.candidate_index === bestIdx;
        return `<div style="padding:6px 8px;margin-bottom:4px;background:var(--bg-0);border-radius:6px;border:1px solid ${isBest ? 'var(--green)' : 'var(--border)'}">
          <div style="display:flex;align-items:center;gap:8px;font-size:12px;${isBest?'font-weight:600':''}">
            <span style="min-width:80px;color:var(--text-1)">${isSingle ? '当前结果' : 'Candidate '+s.candidate_index}</span>
            <span style="color:${scoreColor(s.score)};font-weight:bold">${s.score}/10</span>
            ${isBest && !isSingle ? '<span style="color:var(--green);font-size:10px">★ BEST</span>' : ''}
          </div>
          ${s.reasoning ? `<div style="margin-top:4px;font-size:11px;color:var(--text-1);line-height:1.5">${esc(s.reasoning)}</div>` : ''}
          ${s.strengths && s.strengths.length ? `<div style="margin-top:4px;font-size:11px"><span style="color:var(--green)">✓</span> ${s.strengths.map(x=>esc(x)).join(' · ')}</div>` : ''}
          ${s.weaknesses && s.weaknesses.length ? `<div style="margin-top:2px;font-size:11px"><span style="color:var(--red,#e55)">✗</span> ${s.weaknesses.map(x=>esc(x)).join(' · ')}</div>` : ''}
        </div>`;
      }).join('')}
      ${result.overall_analysis ? `<div style="margin-top:6px;font-size:11px;color:var(--text-2);border-top:1px solid var(--border);padding-top:6px;line-height:1.5">${esc(result.overall_analysis)}</div>` : ''}
    </div>`;
  };

  const sectionStyle = 'margin-top:20px;margin-bottom:10px;font-size:14px;font-weight:600;color:var(--text-0);display:flex;align-items:center;gap:6px';

  if (data.portraits && Object.keys(data.portraits).length) {
    html += `<div style="${sectionStyle}"><span>🎭</span> 角色肖像评分</div>`;
    for (const [charName, views] of Object.entries(data.portraits)) {
      for (const [view, result] of Object.entries(views)) {
        html += renderScoreCard(`${charName} / ${view}`, result);
      }
    }
  }
  if (data.frames && Object.keys(data.frames).length) {
    html += `<div style="${sectionStyle}"><span>🖼</span> 帧图评分</div>`;
    for (const [key, result] of Object.entries(data.frames)) {
      html += renderScoreCard(key.replace(/_/g, ' / '), result);
    }
  }
  if (data.videos && Object.keys(data.videos).length) {
    html += `<div style="${sectionStyle}"><span>🎬</span> 视频评分</div>`;
    for (const [key, result] of Object.entries(data.videos)) {
      html += renderScoreCard(`Shot ${key}`, result);
    }
  }
  if (data.adaptive_log && data.adaptive_log.length) {
    html += `<div style="${sectionStyle}"><span>🔄</span> 自适应迭代历史</div>`;
    data.adaptive_log.forEach((rec, i) => {
      const statusColor = rec.improved ? 'var(--green)' : 'var(--text-2)';
      const statusIcon = rec.improved ? '✓' : '—';
      const _stageLabels2 = { portrait: '肖像', frame: '帧图', video: '视频', pair_fix: '配对修复', coherence_fix: '连贯性修复', consistency_fix: '一致性修复', video_transition_fix: '视频衔接修复' };
      const _iterLabel2 = rec.stage && rec.sub_iteration
        ? `${_stageLabels2[rec.stage] || rec.stage} #${rec.sub_iteration}`
        : `迭代 #${rec.iteration}`;
      html += `<div style="margin-bottom:12px;padding:12px;background:var(--bg-1);border-radius:8px;border:1px solid var(--border)">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px">
          <div style="font-size:13px;font-weight:600">${_iterLabel2}</div>
          <span style="color:${statusColor};font-size:12px;font-weight:500">${statusIcon} ${rec.improved ? '有改善' : '无改善'}</span>
        </div>`;

      if (rec.stage_scores && Object.keys(rec.stage_scores).length) {
        html += '<div style="margin-bottom:8px">';
        for (const [sk, sv] of Object.entries(rec.stage_scores)) {
          const score = sv && sv.scores && sv.scores.length ? Math.max(...sv.scores.map(x=>x.score)) : (Array.isArray(sv) && sv.length ? Math.max(...sv.map(x=>x.score||0)) : 0);
          html += `<div style="display:flex;align-items:center;gap:8px;padding:2px 0;font-size:11px">
            <span style="min-width:160px;color:var(--text-1)">${esc(sk)}</span>
            ${renderScoreBar(score)}
          </div>`;
          html += _renderIterScoreDetails(sv);
        }
        html += '</div>';
      }

      if (rec.actions_taken && rec.actions_taken.length) {
        html += `<div style="font-size:12px;color:var(--text-1);margin-bottom:4px">
          <span style="font-weight:500">执行动作:</span> ${rec.actions_taken.map(a => `<code style="font-size:11px;padding:1px 4px;background:var(--bg-2);border-radius:3px">${esc(a)}</code>`).join(' ')}
        </div>`;
      }

      if (rec.file_modifications_applied && rec.file_modifications_applied.length) {
        html += '<div style="margin-top:6px;padding:8px;background:rgba(88,166,255,.06);border-radius:6px;border:1px solid rgba(88,166,255,.15)">';
        html += '<div style="font-size:11px;font-weight:500;color:var(--blue);margin-bottom:4px">📝 文件修改</div>';
        rec.file_modifications_applied.forEach(m => {
          html += `<div style="font-size:11px;color:var(--text-1);padding:2px 0;line-height:1.4">
            <code style="font-size:10px;background:var(--bg-2);padding:1px 3px;border-radius:2px">${esc(m.file_path)}</code>
            → <span style="color:var(--blue)">${esc(m.field_path)}</span>
            ${m.reason ? `<div style="color:var(--text-2);font-size:10px;margin-left:12px">${esc(m.reason)}</div>` : ''}
          </div>`;
        });
        html += '</div>';
      }

      if (rec.suggestions && rec.suggestions.length) {
        html += '<details style="margin-top:6px"><summary style="font-size:11px;color:var(--text-2);cursor:pointer">改进建议 (' + rec.suggestions.length + ')</summary>';
        html += '<div style="margin-top:4px;padding-left:8px">';
        rec.suggestions.forEach(s => {
          html += `<div style="font-size:11px;color:var(--text-1);padding:3px 0;border-bottom:1px solid var(--border)">
            <span style="color:var(--yellow);font-size:10px">P${s.priority||3}</span>
            <strong>${esc(s.target_stage)}/${esc(s.target_identifier)}</strong>: ${esc(s.issue_description||'')}
            ${s.suggested_prompt_modification ? `<div style="color:var(--text-2);font-size:10px;margin-top:2px">建议修改: ${esc(s.suggested_prompt_modification.slice(0,200))}</div>` : ''}
          </div>`;
        });
        html += '</div></details>';
      }

      html += '</div>';
    });
  }
  if (!html) html = '<div style="color:var(--text-2);font-size:13px;padding:20px;text-align:center">暂无评分结果。任务完成后将在此展示 Judger 的评分分析。</div>';
  return html;
}

function esc(s) { if (!s) return ''; const d = document.createElement('div'); d.textContent = s; return d.innerHTML; }

// ═══════════════════════════════════════════════
// Share Link
// ═══════════════════════════════════════════════
function _guardViewOnly() {
  if (state.viewOnly) {
    toast('当前为只读预览模式，无法执行此操作', 'error');
    return true;
  }
  return false;
}

function copyShareLink(taskId, subName) {
  const url = window.location.origin + window.location.pathname +
    '?view=1#task/' + encodeURIComponent(taskId) + '/sub/' + encodeURIComponent(subName);
  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(url).then(() => {
      toast('分享链接已复制到剪贴板', 'success');
    }).catch(() => { _fallbackCopyText(url); });
  } else {
    _fallbackCopyText(url);
  }
}

function copyTaskShareLink(taskId) {
  const url = window.location.origin + window.location.pathname +
    '?view=1#task/' + encodeURIComponent(taskId);
  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(url).then(() => {
      toast('任务分享链接已复制到剪贴板', 'success');
    }).catch(() => { _fallbackCopyText(url); });
  } else {
    _fallbackCopyText(url);
  }
}

// ── 任务分组 ─────────────────────────────────────────────────
async function batchAssignGroup() {
  if (_guardViewOnly()) return;
  const ids = Array.from(state.selectedTaskIds);
  if (!ids.length) { toast('请先勾选要分组的任务', 'error'); return; }
  await _showGroupAssignDialog(ids, {
    onSuccess: async () => {
      state.selectedTaskIds.clear();
      if (state.currentTaskId === null) {
        // 分组列表和任务列表都可能需要刷新
        await loadTasks();
      }
    },
  });
}

async function removeTaskFromGroup(tid) {
  if (_guardViewOnly()) return;
  // 任务名和组名可能来自两处：任务列表的 state.tasks，或分组管理页面板展开后的局部渲染
  const task = (state.tasks || []).find(t => t.task_id === tid);
  const groupNameFromTask = task && task.group_name ? task.group_name : '';
  const prompt = groupNameFromTask ? `确定要把此任务从分组「${groupNameFromTask}」移除吗？` : '确定要把此任务从当前分组移除吗？';
  if (!confirm(prompt)) return;
  try {
    await api('/api/tasks/batch-assign-group', {
      method: 'POST',
      body: JSON.stringify({ task_ids: [tid], group_name: null }),
    });
    toast('已从分组中移除', 'success');
    // 根据当前激活视图决定刷新哪里
    const groupsViewActive = document.getElementById('view-groups') && document.getElementById('view-groups').classList.contains('active');
    if (groupsViewActive) {
      await loadGroupsIndex();
      // 展开过的组面板也同步刷新成员列表
      if (state.expandedGroups) {
        state.expandedGroups.forEach(n => _loadGroupMembers(n));
      }
    } else {
      await loadTasks();
    }
  } catch (e) { toast('移除失败: ' + e.message, 'error'); }
}

async function renameGroup(oldNameEncoded) {
  if (_guardViewOnly()) return;
  const oldName = decodeURIComponent(String(oldNameEncoded));
  const newName = prompt(`请输入分组「${oldName}」的新名称：`, oldName);
  if (newName === null) return;
  const trimmed = (newName || '').trim();
  if (!trimmed || trimmed === oldName) return;
  if (trimmed.length > 100) { toast('分组名不能超过 100 字符', 'error'); return; }
  if (/[\x00-\x1f/\\]/.test(trimmed)) { toast('分组名含非法字符', 'error'); return; }
  if (trimmed === '__none__' || trimmed === '__all__') { toast(`「${trimmed}」是保留名称`, 'error'); return; }
  try {
    const res = await api('/api/groups/rename', {
      method: 'POST',
      body: JSON.stringify({ old_name: oldName, new_name: trimmed }),
    });
    toast(res.message || '重命名成功', 'success');
    if (state.groupFilter === oldName) state.groupFilter = trimmed;
    await loadGroupsIndex();
  } catch (e) { toast('重命名失败: ' + e.message, 'error'); }
}

async function dissolveGroup(nameEncoded, totalCount) {
  if (_guardViewOnly()) return;
  const name = decodeURIComponent(String(nameEncoded));
  if (!confirm(`确定要解散分组「${name}」吗？组内 ${totalCount} 个任务将变为未分组状态。`)) return;
  try {
    const res = await api('/api/groups/dissolve', {
      method: 'POST',
      body: JSON.stringify({ name }),
    });
    toast(res.message || '已解散分组', 'success');
    if (state.groupFilter === name) state.groupFilter = null;
    await loadGroupsIndex();
  } catch (e) { toast('解散分组失败: ' + e.message, 'error'); }
}

async function batchArchiveTasks() {
  if (_guardViewOnly()) return;
  const ids = Array.from(state.selectedTaskIds);
  if (!ids.length) { toast('请先勾选任务', 'error'); return; }
  if (!confirm(`确定要归档 ${ids.length} 个任务吗？运行中的任务会被跳过。`)) return;
  try {
    const res = await api('/api/tasks/batch-archive', {
      method: 'POST',
      body: JSON.stringify({ task_ids: ids }),
    });
    toast(res.message || '已批量归档', 'success');
    state.selectedTaskIds.clear();
    await loadTasks();
  } catch (e) { toast('批量归档失败: ' + e.message, 'error'); }
}

async function batchSoftDeleteTasks() {
  if (_guardViewOnly()) return;
  const ids = Array.from(state.selectedTaskIds);
  if (!ids.length) { toast('请先勾选任务', 'error'); return; }
  if (!confirm(`确定要删除 ${ids.length} 个任务吗？删除的任务可从"归档任务"目录下找回（运行中的会被跳过）。`)) return;
  try {
    const res = await api('/api/tasks/batch-soft-delete', {
      method: 'POST',
      body: JSON.stringify({ task_ids: ids }),
    });
    toast(res.message || '已批量删除', 'success');
    state.selectedTaskIds.clear();
    await loadTasks();
  } catch (e) { toast('批量删除失败: ' + e.message, 'error'); }
}

async function batchShareTasks() {
  if (_guardViewOnly()) return;
  const ids = Array.from(state.selectedTaskIds);
  if (!ids.length) { toast('请先勾选要分享的任务', 'error'); return; }
  const title = prompt(`即将分享 ${ids.length} 个任务，可输入标题（留空跳过）：`);
  if (title === null) return;
  try {
    const body = { task_ids: ids };
    if (title.trim()) body.title = title.trim();
    const res = await api('/api/share-collections', {
      method: 'POST',
      body: JSON.stringify(body),
    });
    const url = window.location.origin + window.location.pathname +
      '?view=1&col=' + res.collection_id;
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(url).then(() => {
        toast(`批量分享链接已复制（${res.task_count} 个任务）`, 'success');
      }).catch(() => { _fallbackCopyText(url); });
    } else {
      _fallbackCopyText(url);
    }
  } catch (e) { toast('创建分享集合失败: ' + e.message, 'error'); }
}

function _fallbackCopyText(text) {
  const ta = document.createElement('textarea');
  ta.value = text;
  ta.style.cssText = 'position:fixed;top:-9999px;left:-9999px;opacity:0';
  document.body.appendChild(ta);
  ta.focus();
  ta.select();
  try {
    document.execCommand('copy');
    toast('分享链接已复制到剪贴板', 'success');
  } catch (e) {
    toast('自动复制失败，链接：' + text, 'error');
  }
  document.body.removeChild(ta);
}

function _selectionModeLabel(mode) {
  const map = {manual:'自动选择 candidate_0', random:'随机选择 candidate', hitl:'Human-in-the-Loop', auto_fixed:'AutoJudger 固定选优', auto_adaptive:'AutoJudger 自适应迭代'};
  return `<span style="color:var(--${mode.startsWith('auto')?'green':mode==='hitl'?'yellow':'text-1'})">${map[mode]||mode}</span>`;
}

function openImg(src) {
  const modal = document.getElementById('modal');
  const img = document.getElementById('modal-img');
  const vid = document.getElementById('modal-video');
  img.src = src; img.style.display = ''; vid.style.display = 'none'; vid.pause();
  modal.classList.add('open');
}

function openVideo(src) {
  const modal = document.getElementById('modal');
  const img = document.getElementById('modal-img');
  const vid = document.getElementById('modal-video');
  img.style.display = 'none'; vid.src = src; vid.style.display = ''; vid.currentTime = 0;
  modal.classList.add('open');
}

function closeModal(e) {
  if (e && e.target.closest('.modal-body') && !e.target.classList.contains('modal-close')) return;
  const modal = document.getElementById('modal');
  modal.classList.remove('open');
  document.getElementById('modal-video').pause();
}

function toast(msg, type = 'info') {
  if (type === 'error') {
    showErrorBanner(msg);
    return;
  }
  const el = document.getElementById('toast');
  el.textContent = msg;
  el.className = `toast toast-${type}`;
  setTimeout(() => el.classList.add('hidden'), 3000);
}

function showErrorBanner(msg) {
  const el = document.getElementById('error-banner');
  const bid = 'eb-' + Date.now();
  el.style.display = '';
  el.innerHTML = `<div class="error-banner">
    <div class="error-banner-header">
      <span class="error-banner-title">操作失败</span>
      <div class="error-banner-actions">
        <button class="error-banner-btn" onclick="copyErrorMsg('${bid}',this)">复制</button>
        <button class="error-banner-btn" onclick="closeErrorBanner()">关闭</button>
      </div>
    </div>
    <div class="error-banner-body" id="${bid}">${esc(msg)}</div>
  </div>`;
}

function copyErrorMsg(id, btn) {
  const el = document.getElementById(id);
  if (!el) return;
  navigator.clipboard.writeText(el.textContent).then(() => {
    btn.textContent = '已复制';
    btn.classList.add('copied');
    setTimeout(() => { btn.textContent = '复制'; btn.classList.remove('copied'); }, 2000);
  });
}

function closeErrorBanner() {
  document.getElementById('error-banner').style.display = 'none';
}

document.addEventListener('keydown', e => {
  if (e.key === 'Escape') {
    closeModal();
    if (typeof closeTutorial === 'function') closeTutorial();
    _closeManualJudgeDialog();
  }
});

// ═══════════════════════════════════════════════
// Manual Judge — dialog & history
// ═══════════════════════════════════════════════

let _mjDialog = null;

function _closeManualJudgeDialog() {
  if (_mjDialog && _mjDialog.parentNode) _mjDialog.parentNode.removeChild(_mjDialog);
  _mjDialog = null;
}

async function showManualJudgeDialog(taskId, subName) {
  if (_guardViewOnly()) return;
  _closeManualJudgeDialog();
  let judgerList = [];
  try {
    const comps = await api('/api/components');
    if (comps.api_info) { state.compApiInfo = comps.api_info; delete comps.api_info; }
    judgerList = (comps.judger || []);
  } catch (e) { /* ignore */ }

  if (!judgerList.length) {
    toast('无可用的 Judger 模型配置', 'error');
    return;
  }

  const overlay = document.createElement('div');
  overlay.className = 'mj-dialog-overlay';
  overlay.onclick = (e) => { if (e.target === overlay) _closeManualJudgeDialog(); };

  const judgerOptions = judgerList.map(j =>
    `<option value="${esc(j)}">${esc(j.replace(/\.yaml$/, ''))}</option>`
  ).join('');

  const stageItems = [
    { key: 'portraits', label: '角色肖像 (Portraits)' },
    { key: 'frames', label: '首尾帧 (Frames)' },
    { key: 'videos', label: '视频 (Videos)' },
  ];
  const stageCheckboxes = stageItems.map(s =>
    `<label style="display:flex;align-items:center;gap:6px;cursor:pointer;font-size:13px;color:var(--text-1)">
      <input type="checkbox" class="mj-stage-cb" value="${s.key}" checked> ${s.label}
    </label>`
  ).join('');

  overlay.innerHTML = `<div class="mj-dialog">
    <div class="mj-dialog-header">
      <span style="font-size:15px;font-weight:600">手动触发 Judge 评分</span>
      <span style="cursor:pointer;font-size:18px;color:var(--text-2)" onclick="_closeManualJudgeDialog()">&times;</span>
    </div>
    <div class="mj-dialog-body">
      <div style="margin-bottom:14px">
        <div style="font-size:12px;font-weight:500;color:var(--text-2);margin-bottom:6px">选择 Judger 模型</div>
        <select id="mj-judger-select" style="width:100%;padding:8px;border-radius:6px;border:1px solid var(--border);background:var(--bg-0);color:var(--text-0);font-size:13px">
          ${judgerOptions}
        </select>
      </div>
      <div style="margin-bottom:14px">
        <div style="font-size:12px;font-weight:500;color:var(--text-2);margin-bottom:6px">选择评判阶段</div>
        <div style="display:flex;flex-direction:column;gap:8px">${stageCheckboxes}</div>
      </div>
      <div id="mj-dialog-msg" style="font-size:12px;min-height:18px;margin-bottom:6px"></div>
    </div>
    <div class="mj-dialog-footer">
      <button class="btn" onclick="_closeManualJudgeDialog()">取消</button>
      <button class="btn btn-primary" id="mj-submit-btn" onclick="_submitManualJudge('${esc(taskId)}','${esc(subName)}')">开始评分</button>
    </div>
  </div>`;

  document.body.appendChild(overlay);
  _mjDialog = overlay;
}

async function _submitManualJudge(taskId, subName) {
  const msgEl = document.getElementById('mj-dialog-msg');
  const submitBtn = document.getElementById('mj-submit-btn');
  const judger = document.getElementById('mj-judger-select').value;
  const stages = Array.from(document.querySelectorAll('.mj-stage-cb:checked')).map(cb => cb.value);

  if (!stages.length) {
    msgEl.innerHTML = '<span style="color:var(--red,#e55)">请至少选择一个评判阶段</span>';
    return;
  }

  submitBtn.disabled = true;
  submitBtn.textContent = '提交中…';
  msgEl.innerHTML = '';

  try {
    const res = await api(
      `/api/tasks/${taskId}/subtasks/${encodeURIComponent(subName)}/manual-judge`,
      { method: 'POST', body: JSON.stringify({ judger, stages }) }
    );
    msgEl.innerHTML = `<span style="color:var(--green)">已触发评分 (run: ${esc(res.run_id)})，可关闭弹窗查看进度</span>`;
    submitBtn.textContent = '已提交';

    setTimeout(() => _closeManualJudgeDialog(), 1500);

    const historyContainerId = 'mj-' + (subName || 'q').replace(/[^a-zA-Z0-9_]/g, '_') + '-history';
    _pollManualJudgeRun(taskId, subName, res.run_id, historyContainerId);
  } catch (e) {
    msgEl.innerHTML = `<span style="color:var(--red,#e55)">${esc(e.message)}</span>`;
    submitBtn.disabled = false;
    submitBtn.textContent = '开始评分';
  }
}

async function _pollManualJudgeRun(taskId, subName, runId, historyContainerId) {
  const maxPolls = 300;
  let interval = 3000;
  for (let i = 0; i < maxPolls; i++) {
    await new Promise(r => setTimeout(r, interval));
    try {
      const s = await api(`/api/tasks/${taskId}/subtasks/${encodeURIComponent(subName)}/manual-judge-status/${runId}`);
      if (s.status === 'completed' || s.status === 'failed') {
        loadManualJudgeHistory(taskId, subName, historyContainerId);
        if (s.status === 'completed') toast('Judge 评分完成', 'success');
        else toast('Judge 评分失败: ' + (s.error || '未知错误'), 'error');
        return;
      }
      loadManualJudgeHistory(taskId, subName, historyContainerId);
    } catch (e) { /* ignore polling errors */ }
    if (interval < 10000) interval += 1000;
  }
}

async function loadManualJudgeHistory(taskId, subName, containerId) {
  const el = document.getElementById(containerId);
  if (!el) return;
  try {
    const data = await api(`/api/tasks/${taskId}/subtasks/${encodeURIComponent(subName)}/manual-judge-history`);
    el.innerHTML = renderManualJudgeHistory(data.runs || [], taskId, subName);
  } catch (e) {
    el.innerHTML = `<div style="color:var(--text-2);font-size:13px">加载历史失败: ${esc(e.message)}</div>`;
  }
}

function renderManualJudgeHistory(runs, taskId, subName) {
  if (!runs || !runs.length) {
    return '<div style="color:var(--text-2);font-size:13px">暂无手动触发 Judge 评分记录。可在子任务操作栏点击「触发Judge」按钮发起评分。</div>';
  }

  const stageLabels = { portraits: '肖像', frames: '帧图', videos: '视频' };
  const statusMap = {
    running: '<span style="color:var(--yellow);font-weight:500">运行中…</span>',
    completed: '<span style="color:var(--green);font-weight:500">已完成</span>',
    failed: '<span style="color:var(--red,#e55);font-weight:500">失败</span>',
  };

  let html = '';
  runs.forEach((run, idx) => {
    const stagesStr = (run.stages || []).map(s => stageLabels[s] || s).join('、');
    const detailId = 'mjd-' + (run.run_id || idx);
    const isRunning = run.status === 'running';

    let summaryHtml = '';
    if (run.score_summary && Object.keys(run.score_summary).length) {
      summaryHtml = '<div style="display:flex;gap:12px;flex-wrap:wrap;margin-top:6px">';
      for (const [sk, sv] of Object.entries(run.score_summary)) {
        summaryHtml += `<div style="font-size:11px;color:var(--text-1);background:var(--bg-0);padding:3px 8px;border-radius:4px;border:1px solid var(--border)">
          ${stageLabels[sk] || sk}:
          <span style="color:${_judgeScoreColor(sv.avg)};font-weight:600">${sv.avg}</span>
          <span style="color:var(--text-2);font-size:10px">(${sv.min}~${sv.max}, n=${sv.count})</span>
        </div>`;
      }
      summaryHtml += '</div>';
    }

    html += `<div style="margin-bottom:10px;padding:12px;background:var(--bg-1);border-radius:8px;border:1px solid var(--border)${isRunning ? ';border-left:3px solid var(--yellow)' : ''}">
      <div style="display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:6px">
        <div>
          <div style="font-size:13px;font-weight:600;color:var(--text-0)">
            ${esc(run.judger ? run.judger.replace(/\.yaml$/, '') : '')}
            <span style="font-size:11px;font-weight:400;color:var(--text-2);margin-left:6px">${stagesStr}</span>
          </div>
          <div style="font-size:11px;color:var(--text-2);margin-top:2px">
            ${esc(run.created_at || '')}
            ${run.finished_at && run.status !== 'running' ? ' → ' + esc(run.finished_at) : ''}
          </div>
        </div>
        <div style="display:flex;align-items:center;gap:6px">
          ${statusMap[run.status] || esc(run.status)}
          ${isRunning ? '<div class="spinner-sm"></div>' : ''}
        </div>
      </div>
      ${summaryHtml}
      ${run.error ? `<div style="font-size:11px;color:var(--red,#e55);margin-top:6px">${esc(run.error)}</div>` : ''}
      ${run.status === 'completed' ? `<div style="margin-top:8px">
        <button class="btn btn-sm" onclick="_toggleManualJudgeDetail('${esc(taskId)}','${esc(subName)}','${esc(run.run_id)}','${detailId}',this)">查看详情</button>
      </div>
      <div id="${detailId}" style="display:none;margin-top:8px"></div>` : ''}
    </div>`;
  });

  return html;
}

async function _toggleManualJudgeDetail(taskId, subName, runId, detailElId, btn) {
  const el = document.getElementById(detailElId);
  if (!el) return;
  if (el.style.display !== 'none') {
    el.style.display = 'none';
    btn.textContent = '查看详情';
    return;
  }
  el.style.display = '';
  btn.textContent = '收起';

  if (el.dataset.loaded) return;
  el.innerHTML = '<div style="color:var(--text-2);font-size:12px">加载中…</div>';
  try {
    const data = await api(`/api/tasks/${taskId}/subtasks/${encodeURIComponent(subName)}/manual-judge-history/${runId}`);
    el.dataset.loaded = '1';
    el.innerHTML = _renderManualJudgeDetail(data.results || {});
  } catch (e) {
    el.innerHTML = `<div style="color:var(--red,#e55);font-size:12px">加载失败: ${esc(e.message)}</div>`;
  }
}

function _renderManualJudgeDetail(results) {
  const sectionStyle = 'margin-top:10px;margin-bottom:6px;font-size:13px;font-weight:600;color:var(--text-0);display:flex;align-items:center;gap:6px';
  let html = '';

  if (results.portraits && Object.keys(results.portraits).length) {
    html += `<div style="${sectionStyle}">角色肖像评分</div>`;
    for (const [charName, views] of Object.entries(results.portraits)) {
      for (const [view, result] of Object.entries(views)) {
        html += _renderJudgeCard(`${charName} / ${view}`, result, view === 'group');
      }
    }
  }
  if (results.frames && Object.keys(results.frames).length) {
    html += `<div style="${sectionStyle}">帧图评分</div>`;
    for (const [key, result] of Object.entries(results.frames)) {
      html += _renderJudgeCard(key.replace(/_/g, ' / '), result, false);
    }
  }
  if (results.videos && Object.keys(results.videos).length) {
    html += `<div style="${sectionStyle}">视频评分</div>`;
    for (const [key, result] of Object.entries(results.videos)) {
      html += _renderJudgeCard(`Shot ${key}`, result, false);
    }
  }
  if (!html) html = '<div style="color:var(--text-2);font-size:12px">暂无评分详情</div>';
  return html;
}

