
function renderIterationSwitcher(data, tabKey, gid, ctx) {
  const snapshots = data.adaptive_snapshots;
  const log = data.adaptive_log;
  if (!snapshots || !log || !log.length) return '';

  const iterNums = Object.keys(snapshots).map(Number).sort((a, b) => a - b);
  if (!iterNums.length) return '';

  const currentIter = state.currentIterationView;

  function avgScore(rec, prefix) {
    if (!rec.stage_scores) return null;
    const entries = Object.entries(rec.stage_scores).filter(([k]) => k.startsWith(prefix));
    if (!entries.length) return null;
    const scores = entries.map(([, v]) => {
      if (v && v.scores && v.scores.length) return Math.max(...v.scores.map(x => x.score));
      return 0;
    });
    return (scores.reduce((a, b) => a + b, 0) / scores.length).toFixed(1);
  }

  const scorePrefix = tabKey === 'chars' ? 'portrait_' : tabKey === 'frames' ? 'frame_' : 'video_';

  let pills = `<span class="iter-pill iter-final${currentIter === null ? ' active' : ''}"
    onclick="switchIterationView(null,'${gid}')">&#10003; 最终结果</span>`;

  const total = iterNums.length;
  const stageLabels = { portrait: '肖像', frame: '帧图', video: '视频' };
  for (let i = 0; i < total; i++) {
    const n = iterNums[i];
    const rec = log.find(r => r.iteration === n);
    const manifest = (snapshots[String(n)] || {}).manifest || {};
    const sc = rec ? avgScore(rec, scorePrefix) : null;
    const scoreHtml = sc !== null ? `<span class="iter-score">(${sc})</span>` : '';
    let pillLabel;
    const mStage = manifest.stage || (rec && rec.stage) || '';
    const mSub = manifest.sub_iteration || (rec && rec.sub_iteration) || 0;
    if (mStage && mSub) {
      const sl = stageLabels[mStage] || mStage;
      pillLabel = `${sl} #${mSub}`;
    } else if (mStage) {
      const sl = stageLabels[mStage] || mStage;
      pillLabel = `${sl} #${n}`;
    } else {
      pillLabel = `#${n}`;
    }
    const ts = manifest.timestamp ? manifest.timestamp.split(' ')[1] || '' : '';
    const tsHtml = ts ? `<span class="iter-ts">${ts}</span>` : '';
    const ratio = total === 1 ? 0.5 : i / (total - 1);
    const hue = 220 + Math.round(ratio * 40);
    const alpha = 0.10 + ratio * 0.15;
    const borderAlpha = 0.30 + ratio * 0.35;
    const textAlpha = 0.55 + ratio * 0.35;
    const bg = `hsla(${hue},60%,65%,${alpha.toFixed(2)})`;
    const border = `hsla(${hue},55%,60%,${borderAlpha.toFixed(2)})`;
    const color = `hsla(${hue},70%,72%,${textAlpha.toFixed(2)})`;
    const activeBg = `hsla(${hue},60%,65%,${(alpha + 0.12).toFixed(2)})`;
    const activeShadow = `0 0 0 2px hsla(${hue},60%,65%,0.3)`;
    const isActive = currentIter === n;
    const style = isActive
      ? `background:${activeBg};border-color:${border};color:${color};box-shadow:${activeShadow}`
      : `background:${bg};border-color:${border};color:${color}`;
    pills += `<span class="iter-pill${isActive ? ' active' : ''}" style="${style}"
      onclick="switchIterationView(${n},'${gid}')">${pillLabel}${scoreHtml}${tsHtml}</span>`;
  }

  let restoreBtn = '';
  if (currentIter !== null && ctx && ctx.taskId && ctx.subName && !state.viewOnly) {
    restoreBtn = `<button class="iter-restore-btn" onclick="event.stopPropagation();restoreAdaptiveSnapshot('${esc(ctx.taskId)}','${esc(ctx.subName)}',${currentIter},'${gid}')">&#8634; 恢复到此版本</button>`;
  }

  return `<div class="iter-switcher" data-tab-key="${tabKey}">
    <span class="iter-switcher-label">迭代回溯</span>${pills}${restoreBtn}
  </div>`;
}

async function restoreAdaptiveSnapshot(taskId, subName, iteration, gid) {
  if (_guardViewOnly()) return;
  if (!confirm(`确定将工作区恢复到迭代 #${iteration} 的快照版本？\n当前产物将被快照版本覆盖。`)) return;
  try {
    const res = await api(`/api/tasks/${taskId}/subtasks/${encodeURIComponent(subName)}/restore-adaptive-snapshot`, {
      method: 'POST',
      body: JSON.stringify({ iteration }),
    });
    toast(res.message || '恢复成功', 'success');
    state.currentIterationView = null;
    delete state.subArtifactCache[subName];
    await reloadSubtaskArtifacts(taskId, subName);
    refreshSubtaskProgress(taskId);
  } catch (e) { toast('恢复失败: ' + e.message, 'error'); }
}

function resolveSnapshotPath(category, itemKey, field, iterNum, snapshots, currentPath) {
  const iters = Object.keys(snapshots).map(Number).sort((a, b) => a - b);
  for (const k of iters) {
    if (k < iterNum) continue;
    const snap = snapshots[k];
    const item = (category === 'portraits')
      ? (snap.portraits && snap.portraits[itemKey])
      : (snap.shots && snap.shots[itemKey]);
    if (item && item[field] !== undefined) return item[field];
  }
  return currentPath;
}

function resolveSnapshotJudge(category, itemKey, judgeKey, iterNum, snapshots, currentJudge) {
  const iters = Object.keys(snapshots).map(Number).sort((a, b) => a - b);
  for (const k of iters) {
    if (k < iterNum) continue;
    const snap = snapshots[k];
    const item = (category === 'portraits')
      ? (snap.portraits && snap.portraits[itemKey])
      : (snap.shots && snap.shots[itemKey]);
    if (item && item.judge_results && item.judge_results[judgeKey] !== undefined)
      return item.judge_results[judgeKey];
  }
  return currentJudge;
}

function isItemInManifest(iterNum, category, itemKey, snapshots) {
  const snap = snapshots[String(iterNum)];
  if (!snap || !snap.manifest) return false;
  if (category === 'portraits') {
    const targets = snap.manifest.portrait_targets || [];
    return targets.some(t => itemKey.includes(t));
  }
  const targets = category === 'frames'
    ? (snap.manifest.frame_targets || [])
    : (snap.manifest.video_targets || []);
  return targets.includes(itemKey);
}

function _resolveSnapshotField(category, itemKey, field, iterNum, snapshots) {
  const iters = Object.keys(snapshots).map(Number).sort((a, b) => a - b);
  for (const k of iters) {
    if (k < iterNum) continue;
    const snap = snapshots[k];
    const item = (category === 'portraits')
      ? (snap.portraits && snap.portraits[itemKey])
      : (snap.shots && snap.shots[itemKey]);
    if (item && item[field] !== undefined) return item[field];
  }
  return undefined;
}

function _matchPortraitKey(portraitDirKey, scoreKey) {
  const identifier = scoreKey.startsWith('portrait_') ? scoreKey.slice('portrait_'.length) : '';
  return identifier && portraitDirKey.includes(identifier);
}

function _matchShotKey(shotDirKey, scoreKey, stagePrefix) {
  const identifier = scoreKey.startsWith(stagePrefix) ? scoreKey.slice(stagePrefix.length) : '';
  return identifier && shotDirKey === identifier;
}

function resolveIterationData(data, iterNum) {
  const snapshots = data.adaptive_snapshots;
  if (!snapshots || iterNum === null) return data;

  const resolved = JSON.parse(JSON.stringify(data));
  const logRec = (data.adaptive_log || []).find(r => r.iteration === iterNum);
  const logScores = (logRec && logRec.stage_scores) || {};
  const logStage = logRec ? logRec.stage : '';

  if (resolved.portraits) {
    for (const key of Object.keys(resolved.portraits)) {
      const p = resolved.portraits[key];
      for (const view of ['front', 'side', 'back']) {
        if (p[view]) {
          p[view] = resolveSnapshotPath('portraits', key, view, iterNum, snapshots, p[view]);
        }
      }

      // For portrait_groups, prefer post-action state (iterNum+1) so that retry
      // results are shown; fall back to iterNum then current data.
      let snapGroups = _resolveSnapshotField('portraits', key, 'portrait_groups', iterNum + 1, snapshots);
      if (snapGroups === undefined) {
        snapGroups = _resolveSnapshotField('portraits', key, 'portrait_groups', iterNum, snapshots);
      }
      if (snapGroups !== undefined) {
        p.portrait_groups = snapGroups;
      }
      let snapSelIdx = _resolveSnapshotField('portraits', key, 'group_selected_idx', iterNum + 1, snapshots);
      if (snapSelIdx === undefined) {
        snapSelIdx = _resolveSnapshotField('portraits', key, 'group_selected_idx', iterNum, snapshots);
      }
      if (snapSelIdx !== undefined) {
        p.group_selected_idx = snapSelIdx;
      } else if (snapGroups !== undefined) {
        delete p.group_selected_idx;
      }

      // Use adaptive_log stage_scores as authoritative judge_results source
      // when available — snapshot judge files can be inconsistent with snapshot
      // candidate dirs after _clear_stale_judge_caches rewrites them.
      const logScoreKey = Object.keys(logScores).find(sk => _matchPortraitKey(key, sk));
      if (logScoreKey && logScores[logScoreKey] && logScores[logScoreKey].scores) {
        p.judge_results = { group: logScores[logScoreKey] };
      } else if (p.judge_results) {
        if (p.judge_results.group) {
          p.judge_results.group = resolveSnapshotJudge('portraits', key, 'group', iterNum, snapshots, p.judge_results.group);
        }
        for (const view of ['front', 'side', 'back']) {
          if (p.judge_results[view]) {
            p.judge_results[view] = resolveSnapshotJudge('portraits', key, view, iterNum, snapshots, p.judge_results[view]);
          }
        }
      }
    }
  }

  if (resolved.shots) {
    for (const key of Object.keys(resolved.shots)) {
      const s = resolved.shots[key];
      for (const ft of ['first_frame', 'last_frame']) {
        if (s[ft]) {
          s[ft] = resolveSnapshotPath('shots', key, ft, iterNum, snapshots, s[ft]);
        }
      }

      for (const candKey of ['first_frame_candidates', 'last_frame_candidates', 'video_candidates']) {
        let snapCands = _resolveSnapshotField('shots', key, candKey, iterNum + 1, snapshots);
        if (snapCands === undefined) {
          snapCands = _resolveSnapshotField('shots', key, candKey, iterNum, snapshots);
        }
        if (snapCands !== undefined) {
          s[candKey] = snapCands;
        }
      }

      if (s.video) {
        s.video = resolveSnapshotPath('shots', key, 'video', iterNum, snapshots, s.video);
      }

      // Use adaptive_log for frame/video judge_results when available
      const frameScoreKey = Object.keys(logScores).find(sk => _matchShotKey(key, sk, 'frame_'));
      const videoScoreKey = Object.keys(logScores).find(sk => _matchShotKey(key, sk, 'video_'));
      const _logOverlaidKeys = new Set();
      if (logStage === 'frame' && frameScoreKey && logScores[frameScoreKey] && logScores[frameScoreKey].scores) {
        const sv = logScores[frameScoreKey];
        const existingJK = s.judge_results ? Object.keys(s.judge_results) : [];
        const jk = existingJK.includes('frame_pair_judge') ? 'frame_pair_judge'
          : existingJK.includes('first_frame_judge') ? 'first_frame_judge'
          : s.last_frame ? 'frame_pair_judge' : 'first_frame_judge';
        if (!s.judge_results) s.judge_results = {};
        s.judge_results[jk] = sv;
        _logOverlaidKeys.add(jk);
      } else if (logStage === 'video' && videoScoreKey && logScores[videoScoreKey] && logScores[videoScoreKey].scores) {
        if (!s.judge_results) s.judge_results = {};
        s.judge_results.video_judge = logScores[videoScoreKey];
        _logOverlaidKeys.add('video_judge');
      }

      if (s.judge_results) {
        for (const jk of ['first_frame_judge', 'last_frame_judge', 'frame_pair_judge', 'video_judge']) {
          if (s.judge_results[jk] && !_logOverlaidKeys.has(jk)) {
            s.judge_results[jk] = resolveSnapshotJudge('shots', key, jk, iterNum, snapshots, s.judge_results[jk]);
          }
        }
      }
    }
  }

  return resolved;
}

function switchIterationView(iterNum, gid) {
  state.currentIterationView = iterNum;
  const wrapper = document.getElementById(gid);
  if (!wrapper) return;

  const activeTab = wrapper.querySelector('.artifact-tab.active');
  const tabKey = activeTab ? activeTab.dataset.tabKey : null;

  const subName = Object.keys(state.subArtifactCache).find(sn => {
    const testGid = 'atab-' + (sn || 'q').replace(/[^a-zA-Z0-9_]/g, '_');
    return testGid === gid;
  });
  const data = subName ? state.subArtifactCache[subName] : null;
  if (!data) return;

  const taskObj = state.tasks.find(t => t.task_id === state.currentTaskId) || {};
  const taskCfg = taskObj.config || {};
  const selMode = taskCfg.selection_mode || (taskCfg.human_in_loop ? 'hitl' : 'manual');
  const isAutoJudger = selMode === 'auto_fixed' || selMode === 'auto_adaptive';
  const ctx = { taskId: state.currentTaskId || '', subName: subName || '', selMode, isAutoJudger };

  const resolved = resolveIterationData(data, iterNum);
  const isHistorical = iterNum !== null;
  const snapshots = data.adaptive_snapshots || {};

  const tabsToRefresh = ['chars', 'frames', 'videos'];
  for (const tk of tabsToRefresh) {
    const panel = wrapper.querySelector(`.artifact-tab-panel[data-tab-key="${tk}"]`);
    if (!panel) continue;

    const switcherHtml = renderIterationSwitcher(data, tk, gid, ctx);
    let contentHtml = '';

    if (tk === 'chars' && resolved.characters) {
      contentHtml = `<div class="artifact-section">
        ${switcherHtml}
        <div class="artifact-title">角色 (${resolved.characters.length})</div>
        ${resolved.characters.map(c => {
          const card = renderCharCard(c, resolved.portraits || {}, isHistorical ? { ...ctx, taskId: '' } : ctx);
          if (!isHistorical) return card;
          const pKey = Object.keys(resolved.portraits || {}).find(k => k.includes(c.identifier_in_scene)) || '';
          const replaced = isItemInManifest(iterNum, 'portraits', pKey, snapshots);
          return replaced
            ? `<div style="position:relative" class="iter-replaced-badge">${card}<span class="iter-replaced-tag">本轮被替换</span></div>`
            : card;
        }).join('')}
      </div>`;
    } else if (tk === 'frames' && resolved.shots) {
      contentHtml = renderFramesTabWithIteration(resolved.shots, isHistorical ? { ...ctx, taskId: '' } : ctx, switcherHtml, isHistorical ? iterNum : null, snapshots);
    } else if (tk === 'videos' && resolved.shots) {
      contentHtml = renderVideosTabWithIteration(resolved.shots, isHistorical ? { ...ctx, taskId: '' } : ctx, switcherHtml, isHistorical ? iterNum : null, snapshots);
    }

    if (contentHtml) panel.innerHTML = contentHtml;
  }
}

function _injectSwitcherIntoSection(html, switcherHtml) {
  return html.replace(
    /(<div class="artifact-section">)\s*(<div class="artifact-title">)/,
    `$1${switcherHtml}$2`
  );
}

function _injectReplacedBadge(html, shotKey) {
  return html.replace(
    `<span class="sb-idx">Shot ${shotKey}</span>`,
    `<span class="sb-idx">Shot ${shotKey}</span><span class="iter-replaced-tag" style="position:static;display:inline-block;margin-left:8px">本轮被替换</span>`
  );
}

function renderFramesTabWithIteration(shots, ctx, switcherHtml, iterNum, snapshots) {
  let html = renderFramesTab(shots, ctx);
  if (switcherHtml) html = _injectSwitcherIntoSection(html, switcherHtml);
  if (iterNum !== null && snapshots) {
    for (const k of Object.keys(shots)) {
      if (isItemInManifest(iterNum, 'frames', k, snapshots)) {
        html = _injectReplacedBadge(html, k);
      }
    }
  }
  return html;
}

function renderVideosTabWithIteration(shots, ctx, switcherHtml, iterNum, snapshots) {
  let html = renderVideosTab(shots, ctx);
  if (switcherHtml) html = _injectSwitcherIntoSection(html, switcherHtml);
  if (iterNum !== null && snapshots) {
    for (const k of Object.keys(shots)) {
      if (isItemInManifest(iterNum, 'videos', k, snapshots)) {
        html = _injectReplacedBadge(html, k);
      }
    }
  }
  return html;
}
