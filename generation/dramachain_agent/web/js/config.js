// 图像组件参考图上限注记：部分图像编辑模型服务端
// 只接受前 N 张参考图，生成器会预截断。后端 /api/components 按 class_path 推断并下发
// state.components.image_ref_caps（{filename: cap}）。这里据此在组件名旁用 () 注明。
function _imageRefCapNote(filename) {
  const caps = (state.components && state.components.image_ref_caps) || {};
  const cap = caps[filename];
  if (!cap) return '';
  return `<span style="color:var(--yellow);font-weight:400;font-size:11px;margin-left:4px">（参考图≤${cap}）</span>`;
}

// 渲染"需求描述"行：force_ff2v_only=True 时（含视频模型自动强制）显示 hint + 原始
// 拼接后的完整文本，并加 ⚠ 标识；否则只显示原始 requirement。
// 后端通过 /api/tasks/{tid} 在 task.config 注入 effective_user_requirement 字段。
function _renderRequirementRow(cfg) {
  const original = (cfg && cfg.requirement) || '';
  const eff = (cfg && cfg.effective_user_requirement);
  const finalText = (eff !== undefined && eff !== null && eff !== '') ? eff : original;
  if (!finalText) {
    return '<tr><td class="cfg-label">需求描述</td><td style="padding:7px 0;color:var(--text-2);font-size:14px">（未填写）</td></tr>';
  }
  const augmented = (eff !== undefined && eff !== null && String(eff).trim() !== String(original).trim());
  if (augmented) {
    return '<tr><td class="cfg-label">需求描述</td><td style="padding:7px 0;font-size:13px;color:var(--text-1)">'
      + '<div style="margin-bottom:6px;color:var(--yellow);font-size:12px">⚠ 含 ff2v_only 系统级约束（自动注入，不污染落盘的原始 requirement）</div>'
      + '<pre style="white-space:pre-wrap;background:var(--bg-1);border:1px solid var(--border);border-radius:4px;padding:8px;max-height:300px;overflow:auto;font-size:12px;line-height:1.6;margin:0">'
      + esc(finalText)
      + '</pre>'
      + '</td></tr>';
  }
  return '<tr><td class="cfg-label">需求描述</td><td style="padding:7px 0;color:var(--text-1);font-size:14px">' + esc(finalText) + '</td></tr>';
}

// 判定某个视频组件是否锁定 ff2v（不支持 flf2v）
// —— 真正 ff2v-only（不支持 flf2v 且无 refimg2v 能力 → 自动强制 force_ff2v_only、
// 丢弃尾帧）的模型由 YAML / class_path 子串判定。命中后 pipeline 自动强制
// force_ff2v_only=true，用户配置无效。与后端 utils/requirement_hint.py
// `_VIDEO_FF2V_ONLY_SUBSTRINGS` 同步。
const _VIDEO_FF2V_ONLY_MODELS = [];

// —— flf2v→refimg2v 降级模型：不支持 flf2v 但有 refimg2v 能力。
// 标准模式下需要尾帧的镜头会用 refimg2v(首帧+尾帧) 近似首尾帧，保留尾帧信息，
// **不**强制 ff2v。与后端 pipeline init_from_config 的降级分支同步。
const _VIDEO_FLF2V_REFIMG2V_FALLBACK_MODELS = [];

function _videoForcesFf2vOnly(videoFile) {
  if (!videoFile) return false;
  const stem = String(videoFile).toLowerCase().replace(/\.ya?ml$/, '');
  return _VIDEO_FF2V_ONLY_MODELS.some(m => stem === m || stem.includes(m));
}

function _videoFlf2vToRefimg2v(videoFile) {
  if (!videoFile) return false;
  const stem = String(videoFile).toLowerCase().replace(/\.ya?ml$/, '');
  return _VIDEO_FLF2V_REFIMG2V_FALLBACK_MODELS.some(m => stem === m || stem.includes(m));
}

// 渲染"强制 ff2v"配置行：返回 <tr>...</tr>。
// effective = cfg.force_ff2v_only OR 视频模型自身锁定（YAML 声明 flf2v_supported=false）
//
// **mode-aware 例外**（与 pipelines/script2video_pipeline.py:init_from_config 同步）：
// 当任务启用了任一高级模式（grid2v / keyframe2v / multiref2v）时，
// flf2v_supported 闸门会被 pipeline 跳过，force_ff2v_only 不会被自动开启 ——
// 因为这三种范式统一走 refimg2v，根本不依赖 flf2v 路径。
// 此处展示需要反映这一行为，否则 UI 与实际跑的 pipeline 状态不一致。
function _renderForceFf2vRow(cfg, videoFile) {
  const userSet = !!(cfg && cfg.force_ff2v_only);
  const autoLocked = _videoForcesFf2vOnly(videoFile);
  // 与后端 init_from_config 同步：高级模式启用时 autoLocked 不再生效
  const _gridEnabled = !!(cfg && cfg.composite_grid && cfg.composite_grid.enabled);
  const _multirefEnabled = !!(cfg && cfg.multiref && cfg.multiref.enabled);
  const _smartrefEnabled = !!(cfg && cfg.smartref && cfg.smartref.enabled);
  const _advancedMode = _gridEnabled || _multirefEnabled || _smartrefEnabled;
  const _autoLockedActive = autoLocked && !_advancedMode;
  const effective = userSet || _autoLockedActive;
  if (!effective && !autoLocked) {
    // flf2v→refimg2v 降级模型：不强制 ff2v，但提示走 refimg2v(首+尾帧) 降级。
    if (_videoFlf2vToRefimg2v(videoFile) && !_advancedMode) {
      return '<tr><td class="cfg-label">强制 ff2v</td><td style="padding:7px 0;color:var(--text-0);font-size:14px">'
        + '<span style="color:var(--text-2);font-weight:600">否</span>'
        + ' <span style="color:var(--text-2);font-size:12px;margin-left:6px">ⓘ 视频模型不支持 flf2v 但有 refimg2v 能力 → 需尾帧的镜头用 refimg2v(首帧+尾帧) 降级，保留尾帧信息</span>'
        + '</td></tr>';
    }
    // 默认 false，又无锁定 —— 只在 cfg 里显式设了才展示。这里照旧展示一行
    return '<tr><td class="cfg-label">强制 ff2v</td><td style="padding:7px 0;color:var(--text-2);font-size:14px">否</td></tr>';
  }
  let valueHtml;
  if (autoLocked && _advancedMode) {
    // 视频模型本来不支持 flf2v，但当前任务启用了高级模式，pipeline 自动跳过该限制
    valueHtml = '<span style="color:var(--text-2);font-weight:600">否</span>'
      + ' <span style="color:var(--text-2);font-size:12px;margin-left:6px">ⓘ 视频模型不支持 flf2v，但当前任务启用了高级模式（统一走 refimg2v），自动跳过 force_ff2v_only</span>';
  } else if (_autoLockedActive) {
    valueHtml = '<span style="color:var(--yellow);font-weight:600">是</span>'
      + ' <span style="color:var(--text-2);font-size:12px;margin-left:6px">🔒 视频模型不支持 flf2v，自动启用且不可关闭</span>';
  } else {
    valueHtml = '<span style="color:var(--green);font-weight:600">是</span>'
      + ' <span style="color:var(--text-2);font-size:12px;margin-left:6px">所有 shot 仅用首帧生视频，跳过尾帧生成</span>';
  }
  return '<tr><td class="cfg-label">强制 ff2v</td><td style="padding:7px 0;color:var(--text-0);font-size:14px">' + valueHtml + '</td></tr>';
}

function _renderStageIterationsReadonly(cfg) {
  if (!cfg.max_portrait_iterations && !cfg.max_frame_iterations && !cfg.max_video_iterations) return '';
  const parts = [];
  if (cfg.max_portrait_iterations) parts.push('肖像 ' + cfg.max_portrait_iterations);
  if (cfg.max_frame_iterations) parts.push('帧图 ' + cfg.max_frame_iterations);
  if (cfg.max_video_iterations) parts.push('视频 ' + cfg.max_video_iterations);
  return `<tr><td class="cfg-label">环节迭代上限</td><td style="padding:7px 0;color:var(--text-0);font-size:14px">${parts.join(' · ')}</td></tr>`;
}

function _renderStageIterationsEditable(tid, cfg) {
  const _stageFields = [
    { key: 'max_portrait_iterations', label: '肖像' },
    { key: 'max_frame_iterations', label: '帧图' },
    { key: 'max_video_iterations', label: '视频' },
  ];
  let html = '<tr><td class="cfg-label">环节迭代上限</td><td style="padding:7px 0;color:var(--text-0);font-size:14px">'
    + '<div style="font-size:11px;color:var(--text-2);margin-bottom:4px">留空则使用全局最大迭代次数</div>'
    + '<div style="display:flex;gap:10px;flex-wrap:wrap;align-items:center">';
  _stageFields.forEach(sf => {
    const inputId = '_cfg-' + sf.key.replace(/_/g, '-') + '-' + tid;
    const val = cfg[sf.key] || '';
    html += '<label style="font-size:12px;color:var(--text-1)">' + sf.label + ': '
      + '<input id="' + inputId + '" type="number" min="1" max="10" placeholder="全局" value="' + val + '" style="width:50px;padding:3px 6px;font-size:12px;background:var(--bg-1);color:var(--text-0);border:1px solid var(--border);border-radius:4px;text-align:center" onchange="_onCfgStageIterChange(\'' + tid + '\',\'' + sf.key + '\',this)">'
      + '<span id="' + inputId + '-status" style="margin-left:4px;font-size:11px"></span>'
      + '</label>';
  });
  html += '</div></td></tr>';
  return html;
}

async function _onCfgStageIterChange(tid, field, inputEl) {
  const statusEl = document.getElementById(inputEl.id + '-status');
  const val = inputEl.value ? parseInt(inputEl.value) : null;
  const labelMap = { max_portrait_iterations: '肖像', max_frame_iterations: '帧图', max_video_iterations: '视频' };
  const label = labelMap[field] || field;
  if (val !== null && (val < 1 || val > 10)) {
    if (statusEl) { statusEl.textContent = '1-10'; statusEl.style.color = 'var(--red, #e55)'; }
    return;
  }
  if (statusEl) { statusEl.textContent = '...'; statusEl.style.color = 'var(--yellow)'; }
  try {
    await api(`/api/tasks/${tid}/update-config`, {
      method: 'POST', body: JSON.stringify({ [field]: val }),
    });
    if (statusEl) { statusEl.textContent = '✓'; statusEl.style.color = 'var(--green)'; }
    const t = state.tasks.find(t => t.task_id === tid);
    if (t && t.config) { t.config[field] = val; }
    setTimeout(() => { if (statusEl) statusEl.textContent = ''; }, 3000);
    toast(`${label}环节迭代上限已${val ? '更新为 ' + val : '重置为全局值'}`, 'success');
  } catch (e) {
    if (statusEl) { statusEl.textContent = '✗'; statusEl.style.color = 'var(--red, #e55)'; }
    toast(`更新${label}迭代上限失败: ` + e.message, 'error');
  }
}

function renderConfigPanel(cfg, task) {
  const tag = (text) => `<span style="display:inline-block;background:var(--bg-2);border:1px solid var(--border);border-radius:4px;padding:2px 8px;margin:2px 4px 2px 0;font-size:13px">${esc(text)}</span>`;

  const row = (label, val) => val != null && val !== ''
    ? `<tr><td class="cfg-label">${label}</td><td style="padding:7px 0;color:var(--text-0);font-size:14px">${val}</td></tr>` : '';

  // Custom 任务：没有全局 LLM/Image/Video 列表，走精简渲染（共享字段 + fork 区）
  if ((cfg && cfg.pipeline_type) === 'custom') {
    return _renderCustomTaskConfigPanel(cfg, task, row, tag);
  }

  const compRow = (label, comps, type) => {
    if (!comps || !comps.length) return '';
    const chips = comps.map(f => {
      const sid = `cc-${type}-${stem(f).replace(/[^a-zA-Z0-9]/g, '_')}`;
      const tip = getApiTooltip(type, f);
      const capNote = (type === 'image') ? _imageRefCapNote(f) : '';
      return `<span class="comp-chip" ${tip ? `title="${esc(tip)}"` : ''} onclick="toggleCompCfg(this,'${type}','${f}')">${esc(stem(f))}${capNote}<span class="comp-chip-caret">▾</span></span><div class="comp-cfg-panel" id="${sid}"></div>`;
    }).join('');
    return `<tr><td class="cfg-label">${label}</td><td style="padding:7px 0">${chips}</td></tr>`;
  };

  const _pipeLabelMap = { shared: '共享阶段批量', regular: '常规笛卡尔积', custom: '自定义子任务' };
  const pipeLabel = _pipeLabelMap[cfg.pipeline_type] || '常规笛卡尔积';
  const scriptMode = cfg.script_ids ? '手动选择' : (cfg.script_sample ? '随机采样' : '全部');

  let scriptBlock = '';
  if (cfg.script_ids && cfg.script_ids.length) {
    const scriptTags = cfg.script_ids.map(tag).join('');
    const previewBtnId = 'cfg-script-preview-' + Math.random().toString(36).slice(2,6);
    scriptBlock = row('选中剧本', `
      ${scriptTags}
      <button class="regen-btn" style="margin-left:8px;font-size:11px" onclick="toggleCfgScriptPreview('${previewBtnId}')">查看内容 ▾</button>
      <div id="${previewBtnId}" style="display:none;margin-top:8px"></div>
    `);
  }

  return `<div style="padding:4px 0">
    <div style="font-size:13px;color:var(--text-2);margin-bottom:12px">
      点击组件名称可查看详细 API 配置（敏感字段已脱敏）
    </div>
    <table style="border-collapse:collapse;font-size:14px;width:100%;max-width:860px">
      ${row('Pipeline 类型', pipeLabel)}
      ${compRow('LLM 组件', cfg.llm, 'llm')}
      ${compRow('Image 组件', cfg.image, 'image')}
      ${compRow('Video 组件', cfg.video, 'video')}
      ${row('风格描述', `<span style="color:var(--text-1)">${esc(cfg.style || '')}</span>`)}
      ${row('台词语言', `<span style="color:var(--text-1)">${esc(cfg.language || '跟随剧本原文')}</span>`)}
      ${_renderRequirementRow(cfg)}
      ${(() => {
        const tid = task && task.task_id;
        const notRunning = task && task.status !== 'running';
        if (notRunning && tid) {
          const inputId = '_cfg-parallel-' + tid;
          return '<tr><td class="cfg-label">子任务并行数</td><td style="padding:7px 0;color:var(--text-0);font-size:14px">'
            + '<input id="' + inputId + '" type="number" min="1" max="32" value="' + (cfg.parallel || 2) + '" style="width:60px;padding:4px 8px;font-size:13px;background:var(--bg-1);color:var(--text-0);border:1px solid var(--border);border-radius:4px;text-align:center" onchange="_onCfgParallelChange(\'' + tid + '\',\'' + inputId + '\')">'
            + '<span id="' + inputId + '-status" style="margin-left:8px;font-size:12px"></span>'
            + '</td></tr>';
        }
        return row('子任务并行数', cfg.parallel);
      })()}
      ${row('剧本模式', scriptMode)}
      ${scriptBlock}
      ${cfg.script_sample ? row('采样数量', cfg.script_sample) : ''}
      ${cfg.script_seed != null ? row('随机种子', cfg.script_seed) : ''}
      ${(cfg.character_candidate_count > 1 || cfg.frame_candidate_count > 1 || cfg.video_candidate_count > 1)
        ? row('候选数量', `角色 ${cfg.character_candidate_count || 1} · 帧图 ${cfg.frame_candidate_count || 1} · 视频 ${cfg.video_candidate_count || 1}`)
        : ''}
      ${row('选择模式', _selectionModeLabel(cfg.selection_mode || (cfg.human_in_loop ? 'hitl' : 'manual')))}
      ${(() => {
        if (!(cfg.selection_mode||'').startsWith('auto')) return '';
        const tid = task && task.task_id;
        const notRunning = task && task.status !== 'running';
        if (notRunning && tid) {
          const selId = '_cfg-judger-sel-' + tid;
          setTimeout(() => _loadCfgJudgerOptions(selId, cfg.judger || 'gemini_3_flash.yaml'), 0);
          return '<tr><td class="cfg-label">Judger</td><td style="padding:7px 0;color:var(--text-0);font-size:14px">'
            + '<select id="' + selId + '" style="padding:4px 8px;font-size:13px;background:var(--bg-1);color:var(--text-0);border:1px solid var(--border);border-radius:4px;min-width:180px" onchange="_onCfgJudgerChange(\'' + tid + '\',\'' + selId + '\')">'
            + '<option value="">加载中...</option>'
            + '</select>'
            + '<span id="' + selId + '-status" style="margin-left:8px;font-size:12px"></span>'
            + '</td></tr>';
        }
        return row('Judger', esc(cfg.judger || 'gemini_3_flash.yaml'));
      })()}
      ${(() => {
        if (cfg.selection_mode !== 'auto_adaptive') return '';
        const tid = task && task.task_id;
        const notRunning = task && task.status !== 'running';
        if (notRunning && tid) {
          const threshId = '_cfg-threshold-' + tid;
          const iterationsId = '_cfg-iterations-' + tid;
          return '<tr><td class="cfg-label">分数阈值</td><td style="padding:7px 0;color:var(--text-0);font-size:14px">'
            + '<input id="' + threshId + '" type="number" min="1" max="10" value="' + (cfg.judger_score_threshold || 7) + '" style="width:60px;padding:4px 8px;font-size:13px;background:var(--bg-1);color:var(--text-0);border:1px solid var(--border);border-radius:4px;text-align:center" onchange="_onCfgJudgerParamChange(\'' + tid + '\',\'judger_score_threshold\',this)">'
            + '<span id="' + threshId + '-status" style="margin-left:8px;font-size:12px"></span>'
            + '</td></tr>'
+ '<tr><td class="cfg-label">全局最大迭代数</td><td style="padding:7px 0;color:var(--text-0);font-size:14px">'
            + '<input id="' + iterationsId + '" type="number" min="1" max="10" value="' + (cfg.max_judger_iterations || 3) + '" style="width:60px;padding:4px 8px;font-size:13px;background:var(--bg-1);color:var(--text-0);border:1px solid var(--border);border-radius:4px;text-align:center" onchange="_onCfgJudgerParamChange(\'' + tid + '\',\'max_judger_iterations\',this)">'
            + '<span id="' + iterationsId + '-status" style="margin-left:8px;font-size:12px"></span>'
            + '</td></tr>'
            + _renderStageIterationsEditable(tid, cfg);
        }
return row('分数阈值', cfg.judger_score_threshold || 7) + row('全局最大迭代数', cfg.max_judger_iterations || 3)
          + _renderStageIterationsReadonly(cfg);
      })()}
      ${(() => {
        if (cfg.selection_mode === 'hitl') return '';
        const tid = task && task.task_id;
        const notRunning = task && task.status !== 'running';
        if (notRunning && tid) {
          const selId = '_cfg-stop-stage-' + tid;
          const cur = cfg.stop_after_stage || '';
          const opts = [
            { value: '', label: '完整流程' },
            { value: 'llm_text', label: '剧本分析后停止（不跑肖像）' },
            { value: 'characters', label: '角色肖像后停止' },
            { value: 'frames', label: '分镜帧图后停止' },
            { value: 'videos', label: '分镜视频后停止' },
          ];
          const optHtml = opts.map(o => '<option value="' + o.value + '"' + (cur === o.value ? ' selected' : '') + '>' + o.label + '</option>').join('');
          return '<tr><td class="cfg-label">截止阶段</td><td style="padding:7px 0;color:var(--text-0);font-size:14px">'
            + '<select id="' + selId + '" style="padding:4px 8px;font-size:13px;background:var(--bg-1);color:var(--text-0);border:1px solid var(--border);border-radius:4px;min-width:160px" onchange="_onCfgStopStageChange(\'' + tid + '\',\'' + selId + '\')">'
            + optHtml
            + '</select>'
            + '<span id="' + selId + '-status" style="margin-left:8px;font-size:12px"></span>'
            + '</td></tr>';
        }
        const stageLabels = { llm_text: '剧本分析后停止', characters: '角色肖像后停止', frames: '分镜帧图后停止', videos: '分镜视频后停止' };
        return row('截止阶段', stageLabels[cfg.stop_after_stage] || '完整流程');
      })()}
      ${(() => {
        const tid = task && task.task_id;
        const notRunning = task && task.status !== 'running';
        if (notRunning && tid) {
          const cbId = '_cfg-export-' + tid;
          return '<tr><td class="cfg-label">上传对象存储</td><td style="padding:7px 0;color:var(--text-0);font-size:14px">'
            + '<label style="display:inline-flex;align-items:center;gap:6px;cursor:pointer;font-size:13px">'
            + '<input id="' + cbId + '" type="checkbox" ' + (cfg.export ? 'checked' : '') + ' onchange="_onCfgToggleChange(\'' + tid + '\',\'export\',this.checked)">'
            + '<span id="' + cbId + '-label">' + (cfg.export ? '是' : '否') + '</span>'
            + '</label>'
            + '<span id="' + cbId + '-status" style="margin-left:8px;font-size:12px"></span>'
            + '</td></tr>';
        }
        return row('上传对象存储', cfg.export ? '是' : '否');
      })()}
      ${(() => {
        const tid = task && task.task_id;
        const notRunning = task && task.status !== 'running';
        if (notRunning && tid) {
          const cbId = '_cfg-keep-shared-' + tid;
          return '<tr><td class="cfg-label">保留共享目录</td><td style="padding:7px 0;color:var(--text-0);font-size:14px">'
            + '<label style="display:inline-flex;align-items:center;gap:6px;cursor:pointer;font-size:13px">'
            + '<input id="' + cbId + '" type="checkbox" ' + (cfg.keep_shared ? 'checked' : '') + ' onchange="_onCfgToggleChange(\'' + tid + '\',\'keep_shared\',this.checked)">'
            + '<span id="' + cbId + '-label">' + (cfg.keep_shared ? '是' : '否') + '</span>'
            + '</label>'
            + '<span id="' + cbId + '-status" style="margin-left:8px;font-size:12px"></span>'
            + '</td></tr>';
        }
        return row('保留共享目录', cfg.keep_shared ? '是' : '否');
      })()}
      ${(() => {
        const tid = task && task.task_id;
        const notRunning = task && task.status !== 'running';
        if (notRunning && tid) {
          const cbId = '_cfg-adaptive-' + tid;
          const cbId2 = '_cfg-das-' + tid;
          return '<tr><td class="cfg-label">自适应时长</td><td style="padding:7px 0;color:var(--text-0);font-size:14px">'
            + '<label style="display:inline-flex;align-items:center;gap:6px;cursor:pointer;font-size:13px">'
            + '<input id="' + cbId + '" type="checkbox" ' + (cfg.adaptive_duration ? 'checked' : '') + ' onchange="_onCfgToggleChange(\'' + tid + '\',\'adaptive_duration\',this.checked)">'
            + '<span id="' + cbId + '-label">' + (cfg.adaptive_duration ? '是' : '否') + '</span>'
            + '</label>'
            + '<span id="' + cbId + '-status" style="margin-left:8px;font-size:12px"></span>'
            + '</td></tr>'
            + '<tr><td class="cfg-label">时长感知分镜</td><td style="padding:7px 0;color:var(--text-0);font-size:14px">'
            + '<label style="display:inline-flex;align-items:center;gap:6px;cursor:pointer;font-size:13px">'
            + '<input id="' + cbId2 + '" type="checkbox" ' + (cfg.duration_aware_storyboard ? 'checked' : '') + ' onchange="_onCfgToggleChange(\'' + tid + '\',\'duration_aware_storyboard\',this.checked)">'
            + '<span id="' + cbId2 + '-label">' + (cfg.duration_aware_storyboard ? '是' : '否') + '</span>'
            + '</label>'
            + '<span id="' + cbId2 + '-status" style="margin-left:8px;font-size:12px"></span>'
            + '</td></tr>';
        }
        return row('自适应时长', cfg.adaptive_duration ? '是' : '否')
          + row('时长感知分镜', cfg.duration_aware_storyboard ? '是' : '否');
      })()}
      ${_renderForceFf2vRow(cfg, ((cfg && cfg.video) || [])[0])}
    </table>
    ${_renderTaskForkSection(cfg, task)}
  </div>`;
}

function _renderSubtaskConfigTab(cc, taskId, subName, opts) {
  const modeLabels = { manual: '自动选择 candidate_0', random: '随机选择 candidate', hitl: 'Human-in-the-Loop', auto_fixed: 'AutoJudger 固定选优', auto_adaptive: 'AutoJudger 自适应迭代' };
  const row = (label, val) => val != null && val !== ''
    ? `<tr><td class="cfg-label">${label}</td><td style="padding:7px 0;color:var(--text-0);font-size:14px">${val}</td></tr>` : '';
  const compRow = (label, file, type) => {
    if (!file) return '';
    const tip = getApiTooltip(type, file);
    return `<tr><td class="cfg-label">${label}</td><td style="padding:7px 0"><span class="comp-chip" ${tip ? `title="${esc(tip)}"` : ''} onclick="toggleCompCfg(this,'${type}','${file}')">${esc(stem(file))}<span class="comp-chip-caret">▾</span></span><div class="comp-cfg-panel"></div></td></tr>`;
  };
  const sm = cc.selection_mode || 'manual';
  const modeColor = sm.startsWith('auto') ? 'var(--green)' : sm === 'hitl' ? 'var(--yellow)' : 'var(--text-1)';
  const candStr = `角色 ${cc.character_candidate_count || 1} · 帧图 ${cc.frame_candidate_count || 1} · 视频 ${cc.video_candidate_count || 1}`;
  const showCand = (cc.character_candidate_count > 1 || cc.frame_candidate_count > 1 || cc.video_candidate_count > 1);
  let judgerRows = '';
  if (sm.startsWith('auto') && cc.judger) judgerRows += row('Judger', esc(stem(cc.judger)));
  if (sm === 'auto_adaptive') {
    if (cc.judger_score_threshold) judgerRows += row('分数阈值', cc.judger_score_threshold);
if (cc.max_judger_iterations) judgerRows += row('全局最大迭代数', cc.max_judger_iterations);
    if (cc.max_portrait_iterations || cc.max_frame_iterations || cc.max_video_iterations) {
      const parts = [];
      if (cc.max_portrait_iterations) parts.push('肖像 ' + cc.max_portrait_iterations);
      if (cc.max_frame_iterations) parts.push('帧图 ' + cc.max_frame_iterations);
      if (cc.max_video_iterations) parts.push('视频 ' + cc.max_video_iterations);
      judgerRows += row('环节迭代上限', parts.join(' · '));
    }
    if (cc.judger_retry_candidates) judgerRows += row('Retry候选数', cc.judger_retry_candidates);
  }
  const forkSection = _renderSubtaskForkSection(cc, taskId, subName, opts || {});
  return `<div class="artifact-section" style="padding:8px 0">
    <table style="border-collapse:collapse;font-size:14px;width:100%;max-width:800px">
      ${row('剧本', esc(cc.script_id || ''))}
      ${compRow('LLM 组件', cc.llm, 'llm')}
      ${compRow('Image 组件', cc.image, 'image')}
      ${compRow('Video 组件', cc.video, 'video')}
      ${row('风格描述', `<span style="color:var(--text-1)">${esc(cc.style || '')}</span>`)}
      ${row('台词语言', `<span style="color:var(--text-1)">${esc(cc.language || '跟随剧本原文')}</span>`)}
      ${_renderRequirementRow(cc)}
      ${row('选择模式', `<span style="color:${modeColor}">${modeLabels[sm] || sm}</span>`)}
      ${showCand ? row('候选数量', candStr) : ''}
      ${judgerRows}
      ${row('截止阶段', cc.stop_after_stage ? esc(cc.stop_after_stage) : '完整流程')}
      ${row('自适应时长', cc.adaptive_duration ? '是' : '否')}
      ${row('时长感知分镜', cc.duration_aware_storyboard ? '是' : '否')}
      ${_renderForceFf2vRow(cc, cc.video)}
      ${row('上传对象存储', cc.export ? '是' : '否')}
      ${cc.share_from ? row('共享来源', `<span style="color:var(--purple)">${esc(cc.share_from)}</span>`) : ''}
    </table>
    ${forkSection}
  </div>`;
}


async function _loadCfgJudgerOptions(selId, currentJudger) {
  const sel = document.getElementById(selId);
  if (!sel) return;
  try {
    const comp = await api('/api/components');
    if (comp.api_info) { state.compApiInfo = comp.api_info; delete comp.api_info; }
    const options = comp.judger || [];
    sel.innerHTML = options.map(j => {
      const label = j.replace(/\.yaml$/, '').replace(/_/g, ' ');
      const isCurrent = j === currentJudger;
      return `<option value="${j}" ${isCurrent ? 'selected' : ''}>${label}${isCurrent ? ' (当前)' : ''}</option>`;
    }).join('');
  } catch {
    sel.innerHTML = `<option value="${currentJudger}">${currentJudger.replace(/\.yaml$/, '')}</option>`;
  }
}

async function _onCfgJudgerChange(tid, selId) {
  const sel = document.getElementById(selId);
  const statusEl = document.getElementById(selId + '-status');
  if (!sel) return;
  const newJudger = sel.value;
  if (!newJudger) return;
  statusEl.textContent = '保存中...';
  statusEl.style.color = 'var(--yellow)';
  try {
    await api(`/api/tasks/${tid}/update-judger`, {
      method: 'POST', body: JSON.stringify({ judger: newJudger }),
    });
    statusEl.textContent = '已保存';
    statusEl.style.color = 'var(--green)';
    const t = state.tasks.find(t => t.task_id === tid);
    if (t && t.config) { t.config.judger = newJudger; }
    setTimeout(() => { if (statusEl) statusEl.textContent = ''; }, 3000);
    toast(`Judger 已切换为 ${newJudger.replace(/\.yaml$/, '')}`, 'success');
  } catch (e) {
    statusEl.textContent = '保存失败';
    statusEl.style.color = 'var(--red, #e55)';
    toast('更新 Judger 失败: ' + e.message, 'error');
  }
}

async function _onCfgJudgerParamChange(tid, field, inputEl) {
  const input = typeof inputEl === 'string' ? document.getElementById(inputEl) : inputEl;
  const statusEl = document.getElementById(input.id + '-status');
  if (!input) return;
  const val = parseInt(input.value);
const labelMap = { judger_score_threshold: '分数阈值', max_judger_iterations: '全局最大迭代数' };
  const label = labelMap[field] || field;
  if (!val || val < 1 || val > 10) {
    if (statusEl) { statusEl.textContent = '请输入 1-10'; statusEl.style.color = 'var(--red, #e55)'; }
    return;
  }
  if (statusEl) { statusEl.textContent = '保存中...'; statusEl.style.color = 'var(--yellow)'; }
  try {
    await api(`/api/tasks/${tid}/update-config`, {
      method: 'POST', body: JSON.stringify({ [field]: val }),
    });
    if (statusEl) { statusEl.textContent = '已保存'; statusEl.style.color = 'var(--green)'; }
    const t = state.tasks.find(t => t.task_id === tid);
    if (t && t.config) { t.config[field] = val; }
    setTimeout(() => { if (statusEl) statusEl.textContent = ''; }, 3000);
    toast(`${label}已更新为 ${val}`, 'success');
  } catch (e) {
    if (statusEl) { statusEl.textContent = '保存失败'; statusEl.style.color = 'var(--red, #e55)'; }
    toast(`更新${label}失败: ` + e.message, 'error');
  }
}

async function _onCfgParallelChange(tid, inputId) {
  const input = document.getElementById(inputId);
  const statusEl = document.getElementById(inputId + '-status');
  if (!input) return;
  const val = parseInt(input.value);
  if (!val || val < 1 || val > 32) {
    statusEl.textContent = '请输入 1-32';
    statusEl.style.color = 'var(--red, #e55)';
    return;
  }
  statusEl.textContent = '保存中...';
  statusEl.style.color = 'var(--yellow)';
  try {
    await api(`/api/tasks/${tid}/update-config`, {
      method: 'POST', body: JSON.stringify({ parallel: val }),
    });
    statusEl.textContent = '已保存';
    statusEl.style.color = 'var(--green)';
    const t = state.tasks.find(t => t.task_id === tid);
    if (t && t.config) { t.config.parallel = val; }
    setTimeout(() => { if (statusEl) statusEl.textContent = ''; }, 3000);
    toast(`并行度已更新为 ${val}`, 'success');
  } catch (e) {
    statusEl.textContent = '保存失败';
    statusEl.style.color = 'var(--red, #e55)';
    toast('更新并行度失败: ' + e.message, 'error');
  }
}

async function _onCfgToggleChange(tid, field, checked) {
const labelMap = { export: '上传对象存储', keep_shared: '保留共享目录', adaptive_duration: '自适应时长', duration_aware_storyboard: '时长感知分镜' };
  const cbIdPrefixMap = { export: '_cfg-export-', keep_shared: '_cfg-keep-shared-', adaptive_duration: '_cfg-adaptive-', duration_aware_storyboard: '_cfg-das-' };
  const cbIdPrefix = cbIdPrefixMap[field] || '_cfg-adaptive-';
  const statusEl = document.getElementById(cbIdPrefix + tid + '-status');
  const labelEl = document.getElementById(cbIdPrefix + tid + '-label');
  if (statusEl) { statusEl.textContent = '保存中...'; statusEl.style.color = 'var(--yellow)'; }
  try {
    await api(`/api/tasks/${tid}/update-config`, {
      method: 'POST', body: JSON.stringify({ [field]: checked }),
    });
    if (labelEl) labelEl.textContent = checked ? '是' : '否';
    if (statusEl) { statusEl.textContent = '已保存'; statusEl.style.color = 'var(--green)'; }
    const t = state.tasks.find(t => t.task_id === tid);
    if (t && t.config) { t.config[field] = checked; }
    setTimeout(() => { if (statusEl) statusEl.textContent = ''; }, 3000);
    toast(`${labelMap[field] || field} 已${checked ? '开启' : '关闭'}`, 'success');
  } catch (e) {
    if (statusEl) { statusEl.textContent = '保存失败'; statusEl.style.color = 'var(--red, #e55)'; }
    toast(`更新${labelMap[field] || field}失败: ` + e.message, 'error');
  }
}

async function _onCfgStopStageChange(tid, selId) {
  const sel = document.getElementById(selId);
  const statusEl = document.getElementById(selId + '-status');
  if (!sel) return;
  const val = sel.value || null;
  if (statusEl) { statusEl.textContent = '保存中...'; statusEl.style.color = 'var(--yellow)'; }
  try {
    await api(`/api/tasks/${tid}/update-config`, {
      method: 'POST', body: JSON.stringify({ stop_after_stage: val }),
    });
    if (statusEl) { statusEl.textContent = '已保存'; statusEl.style.color = 'var(--green)'; }
    const t = state.tasks.find(t => t.task_id === tid);
    if (t && t.config) { t.config.stop_after_stage = val; }
    setTimeout(() => { if (statusEl) statusEl.textContent = ''; }, 3000);
    const labels = { llm_text: '剧本分析后停止', characters: '角色肖像后停止', frames: '分镜帧图后停止', videos: '分镜视频后停止' };
    toast(`截止阶段已更新为「${labels[val] || '完整流程'}」`, 'success');
  } catch (e) {
    if (statusEl) { statusEl.textContent = '保存失败'; statusEl.style.color = 'var(--red, #e55)'; }
    toast('更新截止阶段失败: ' + e.message, 'error');
  }
}

// 配置面板中查看选中剧本的完整内容
async function toggleCfgScriptPreview(panelId) {
  const panel = document.getElementById(panelId);
  if (!panel) return;
  if (panel.style.display !== 'none') { panel.style.display = 'none'; return; }
  panel.style.display = '';
  if (panel.dataset.loaded) return;
  panel.innerHTML = '<div class="loading" style="padding:10px"><div class="spinner"></div></div>';
  try {
    if (!state.scripts.length) state.scripts = await api('/api/scripts');
    const task = state.currentTaskId ? await api(`/api/tasks/${state.currentTaskId}`) : null;
    const ids = (task && task.config && task.config.script_ids) || [];
    const matched = state.scripts.filter(s => ids.includes(s.id));
    if (!matched.length) { panel.innerHTML = '<div style="color:var(--text-2);font-size:13px;padding:8px">未找到匹配的剧本</div>'; return; }
    panel.innerHTML = matched.map(s => `
      <div style="background:var(--bg-0);border:1px solid var(--border);border-radius:6px;padding:12px;margin-bottom:8px">
        <div style="font-size:13px;font-weight:600;color:var(--text-0);margin-bottom:6px">${esc(s.id)}${s.script_name ? ' — ' + esc(s.script_name) : ''}</div>
        <div style="font-size:12px;color:var(--text-1);line-height:1.7;white-space:pre-wrap;word-break:break-all;max-height:200px;overflow-y:auto">${esc(s.script || '（无内容）')}</div>
      </div>
    `).join('');
    panel.dataset.loaded = 'true';
  } catch (e) { panel.innerHTML = `<div style="color:var(--red);font-size:13px;padding:8px">加载失败: ${esc(e.message)}</div>`; }
}

// 懒加载组件配置
async function toggleCompCfg(chipEl, type, filename) {
  const panel = chipEl.nextElementSibling;
  if (!panel || !panel.classList.contains('comp-cfg-panel')) return;

  const isOpen = panel.classList.contains('open');
  if (isOpen) {
    panel.classList.remove('open');
    chipEl.classList.remove('open');
    return;
  }

  panel.classList.add('open');
  chipEl.classList.add('open');

  const cacheKey = `${type}/${filename}`;
  if (_compCfgCache[cacheKey]) {
    panel.innerHTML = _compCfgCache[cacheKey];
    return;
  }

  panel.innerHTML = '<div style="padding:10px 14px;color:var(--text-2);font-size:12px">加载中...</div>';
  try {
    const data = await api(`/api/components/${type}/${encodeURIComponent(filename)}`);
    const html = renderCompCfgData(data);
    _compCfgCache[cacheKey] = html;
    panel.innerHTML = html;
  } catch (e) {
    panel.innerHTML = `<div style="padding:10px 14px;color:var(--red);font-size:12px">加载失败: ${esc(e.message)}</div>`;
  }
}

function renderCompCfgData(data) {
  function valHtml(v, depth) {
    if (v === null || v === undefined) return `<span class="cc-null">null</span>`;
    if (typeof v === 'boolean') return `<span class="cc-bool">${v}</span>`;
    if (typeof v === 'number') return `<span class="cc-num">${v}</span>`;
    if (typeof v === 'string') return `<span class="cc-str">${esc(v)}</span>`;
    if (Array.isArray(v)) return v.length
      ? v.map(item => `<span class="cc-str">${esc(String(item))}</span>`).join(', ')
      : `<span class="cc-null">[]</span>`;
    if (typeof v === 'object') {
      const inner = Object.entries(v).map(([k2, v2]) =>
        `<div class="cc-row"><span class="cc-key">${esc(k2)}:</span> ${valHtml(v2, depth + 1)}</div>`
      ).join('');
      return `<div class="cc-obj">${inner}</div>`;
    }
    return esc(String(v));
  }

  const rows = Object.entries(data).map(([k, v]) => {
    const isNested = v !== null && typeof v === 'object' && !Array.isArray(v);
    return `<div class="cc-row">
      <span class="cc-key">${esc(k)}:</span>
      ${isNested ? `<div style="margin-left:4px;width:100%">${valHtml(v, 1)}</div>` : valHtml(v, 0)}
    </div>`;
  }).join('');

  return `<div class="comp-cfg-content">${rows}</div>`;
}


// Custom 任务的配置信息 Tab：共享字段 + 子任务表格 + 任务级 fork 区
function _renderCustomTaskConfigPanel(cfg, task, row, tag) {
  const subs = state.currentSubtasks || [];
  const scriptBlock = cfg.script_ids && cfg.script_ids.length
    ? row('选中剧本', cfg.script_ids.map(tag).join(''))
    : '';

  // 子任务概览表格
  const subsTable = subs.length ? `
    <div style="margin-top:18px">
      <div style="font-size:13px;color:var(--text-2);margin-bottom:8px">子任务列表（${subs.length}）</div>
      <table style="width:100%;max-width:860px;border-collapse:collapse;font-size:12px">
        <thead>
          <tr style="color:var(--text-2);text-align:left">
            <th style="padding:6px 10px;border-bottom:1px solid var(--border)">名称</th>
            <th style="padding:6px 10px;border-bottom:1px solid var(--border)">剧本</th>
            <th style="padding:6px 10px;border-bottom:1px solid var(--border)">LLM</th>
            <th style="padding:6px 10px;border-bottom:1px solid var(--border)">Image</th>
            <th style="padding:6px 10px;border-bottom:1px solid var(--border)">Video</th>
            <th style="padding:6px 10px;border-bottom:1px solid var(--border)">状态</th>
          </tr>
        </thead>
        <tbody>
          ${subs.map(s => {
            const cc = s.custom_config || {};
            return `<tr style="border-bottom:1px solid var(--border)">
              <td style="padding:6px 10px;color:var(--text-0)" title="${esc(s.name)}">${esc(s.name.length > 32 ? s.name.slice(0, 32) + '…' : s.name)}</td>
              <td style="padding:6px 10px;color:var(--text-1)">${esc(cc.script_id || '-')}</td>
              <td style="padding:6px 10px;color:var(--text-1)">${esc(stem(cc.llm || '') || '-')}</td>
              <td style="padding:6px 10px;color:var(--text-1)">${esc(stem(cc.image || '') || '-')}</td>
              <td style="padding:6px 10px;color:var(--text-1)">${esc(stem(cc.video || '') || '-')}</td>
              <td style="padding:6px 10px"><span class="badge badge-${esc(s.state)}">${esc(s.state || '-')}</span></td>
            </tr>`;
          }).join('')}
        </tbody>
      </table>
    </div>
  ` : '<div style="margin-top:14px;padding:14px;color:var(--text-2);font-size:13px;background:var(--bg-2);border-radius:6px">尚未添加任何子任务</div>';

  return `<div style="padding:4px 0">
    <div style="font-size:13px;color:var(--text-2);margin-bottom:12px">
      自定义模式任务：全局共享字段 + 各子任务独立配置（展开子任务查看详细配置）
    </div>
    <table style="border-collapse:collapse;font-size:14px;width:100%;max-width:860px">
      ${row('Pipeline 类型', '自定义子任务')}
      ${row('风格描述', `<span style="color:var(--text-1)">${esc(cfg.style || '')}</span>`)}
      ${row('台词语言', `<span style="color:var(--text-1)">${esc(cfg.language || '跟随剧本原文')}</span>`)}
      ${_renderRequirementRow(cfg)}
      ${scriptBlock}
    </table>
    ${subsTable}
    ${_renderTaskForkSection(cfg, task)}
  </div>`;
}



// 全局 fork 上下文注册表：key = forkKey, value = { sourceCtx, userEditedName }
window._forkCtxRegistry = window._forkCtxRegistry || {};

function _forkKey(scope, taskId, subName) {
  return `${scope}::${taskId}::${subName || ''}`;
}

function _pickShareStageOptions(pipelineType) {
  // 通用项（从浅到深）— 文案做成模式无关，覆盖 standard / grid / multiref
  // 三种模式（multiref 多了元素图；grid 是宫格图；standard 是首尾帧）。
  const llmTextOpt = { value: 'llm_text', label: '仅复用剧本分析文本（角色+分镜+摄像机）' };
  const charOpt    = { value: 'characters', label: '复用角色图 + 关键元素图（重跑帧/视频）' };
  const framesOpt  = { value: 'frames', label: '复用角色图 + 元素图 + 帧/分镜素材（只重跑视频）' };
  const videosOpt  = { value: 'videos', label: '复用全部产物（完全克隆，不重跑）' };
  if (pipelineType === 'shared') {
    // shared 模式：SharedSubtaskRequest 支持 llm_text / characters / frames
    return [llmTextOpt, charOpt, framesOpt];
  }
  // custom 模式：全部支持
  return [llmTextOpt, charOpt, framesOpt, videosOpt];
}

// 根据 source 子任务的 available 字段判定每个 share_stage 是否可用
// 返回 { llm_text: true/false, characters: ..., frames: ..., videos: ... } + reason 映射
//
// "characters" 档语义随路线变化：
//   - standard 路线：复用角色肖像即可
//   - grid2v / keyframe2v：复用角色肖像 + 场景图（key_elements/scenes/）
//   - multiref2v：复用角色肖像 + 场景 + 道具（key_elements/）
// 三条路线都看 av.key_elements；source 没生成 key_elements 但用户选了 grid/multiref
// 模式时，characters 档仍可用但需要重抽场景/道具 — UI 给出温和提示。
function _computeStageAvailability(sub) {
  const av = (sub && sub.available) || {};
  const hasLlmText = !!(av.characters && av.storyboard && av.camera_tree);
  const hasPortraits = !!av.portraits;
  const hasKeyElements = !!av.key_elements;  // multiref 全套 / grid 场景图已就绪
  const hasShots = !!av.shots;  // 近似表示 frames-stage 产物已就绪（首尾帧 / 宫格图 / 元素图任一）
  const hasFinalVideo = !!av.final_video;
  return {
    llm_text: {
      enabled: hasLlmText,
      reason: hasLlmText ? '' : '源子任务尚未产出完整的剧本分析文本（characters/storyboard/camera_tree）',
    },
    characters: {
      // 角色 portraits 是 characters 档的核心；key_elements 是 multiref / grid 路线
      // 的同阶段产物，缺它仅仅意味着新子任务会在 _extract_key_elements 阶段重抽 +
      // 重生场景/道具图（不影响功能）。所以 enabled 判定保持以 portraits 为主，
      // 但在 reason 里提示 key_elements 状态供用户决策。
      enabled: hasLlmText && hasPortraits,
      reason: (
        !hasLlmText ? '源子任务尚未产出剧本分析文本'
        : !hasPortraits ? '源子任务尚未生成角色肖像'
        : !hasKeyElements ? '（提示：源子任务未生成场景/道具图，新子任务将在 grid/multiref 模式下重抽）'
        : ''
      ),
    },
    frames: {
      enabled: hasShots,
      reason: hasShots ? '' : '源子任务尚未生成帧图/分镜素材',
    },
    videos: {
      enabled: hasShots && hasFinalVideo,
      reason: !hasShots ? '源子任务尚未生成帧图/分镜素材' : (!hasFinalVideo ? '源子任务尚未完成视频生成' : ''),
    },
  };
}

function _stemList(type) {
  const comps = (state.components && state.components[type]) || [];
  return comps.map(f => stem(f));
}

// 根据 sub.name 中的 combo 部分（如 'gpt_5_5-gpt_image_2-veo_3_1'）
// 反推出各组件的 stem。借助 state.components 做最长匹配。
function _parseComboStems(combo, components) {
  if (!combo || !components) return { llm: null, image: null, video: null };
  const llms = (components.llm || []).map(f => stem(f)).sort((a, b) => b.length - a.length);
  const images = (components.image || []).map(f => stem(f)).sort((a, b) => b.length - a.length);
  const videos = (components.video || []).map(f => stem(f)).sort((a, b) => b.length - a.length);
  // 从左开始贪心匹配 LLM，再 Image，再 Video
  let rest = combo;
  const pickPrefix = (pool) => {
    for (const s of pool) {
      if (rest === s) return { picked: s, next: '' };
      if (rest.startsWith(s + '-')) return { picked: s, next: rest.slice(s.length + 1) };
    }
    return null;
  };
  const m1 = pickPrefix(llms); if (!m1) return { llm: null, image: null, video: null };
  rest = m1.next;
  const m2 = pickPrefix(images); if (!m2) return { llm: m1.picked, image: null, video: null };
  rest = m2.next;
  const m3 = pickPrefix(videos); if (!m3) return { llm: m1.picked, image: m2.picked, video: null };
  // 后缀的都算 video（容错）
  return { llm: m1.picked, image: m2.picked, video: m3.picked };
}

// 为 shared 模式子任务（没有 _subtask_config.json）派生配置，用于配置信息 Tab 渲染与 fork 区初始化
function _deriveSharedSubtaskConfig(taskCfg, sub) {
  taskCfg = taskCfg || {};
  sub = sub || {};
  const name = sub.name || '';
  const isSharedAgg = name.startsWith('_shared__');
  const comps = state.components || {};
  const hasComps = !!(comps.llm && comps.image && comps.video);
  if (isSharedAgg) {
    const scriptId = name.replace(/^_shared__/, '');
    return {
      _derived: true,
      _is_shared_agg: true,
      script_id: scriptId,
      llm: (taskCfg.llm || [])[0] || null,
      image: (taskCfg.image || [])[0] || null,
      video: null,
      style: taskCfg.style || '',
      requirement: taskCfg.requirement || '',
      selection_mode: taskCfg.selection_mode || 'manual',
      character_candidate_count: taskCfg.character_candidate_count || 1,
      frame_candidate_count: taskCfg.frame_candidate_count || 1,
      video_candidate_count: taskCfg.video_candidate_count || 1,
      adaptive_duration: !!taskCfg.adaptive_duration,
      duration_aware_storyboard: !!taskCfg.duration_aware_storyboard,
      composite_grid_enabled: !!taskCfg.composite_grid_enabled,
      multiref_enabled: !!taskCfg.multiref_enabled,
      smartref_enabled: !!taskCfg.smartref_enabled,
      ff_lf_mode_enabled: !!taskCfg.ff_lf_mode_enabled,
      multi_panel_strategy: taskCfg.multi_panel_strategy || 'grid2v',
      export: !!taskCfg.export,
      stop_after_stage: taskCfg.stop_after_stage || null,
      judger: taskCfg.judger || null,
    };
  }
  // 普通 shared 分支：combo__scriptId
  const idx = name.indexOf('__');
  const combo = idx > 0 ? name.slice(0, idx) : name;
  const scriptId = idx > 0 ? name.slice(idx + 2) : '';
  let llmStem = null, imageStem = null, videoStem = null;
  if (hasComps) {
    const parsed = _parseComboStems(combo, comps);
    llmStem = parsed.llm;
    imageStem = parsed.image;
    videoStem = parsed.video;
  }
  const toFile = (stemVal, type) => {
    if (!stemVal) return null;
    const arr = (comps[type] || []);
    return arr.find(f => stem(f) === stemVal) || (stemVal + '.yaml');
  };
  return {
    _derived: true,
    _parse_ok: !!llmStem,
    script_id: scriptId,
    llm: toFile(llmStem, 'llm'),
    image: toFile(imageStem, 'image'),
    video: toFile(videoStem, 'video'),
    style: taskCfg.style || '',
    requirement: taskCfg.requirement || '',
    selection_mode: taskCfg.selection_mode || 'manual',
    character_candidate_count: taskCfg.character_candidate_count || 1,
    frame_candidate_count: taskCfg.frame_candidate_count || 1,
    video_candidate_count: taskCfg.video_candidate_count || 1,
    adaptive_duration: !!taskCfg.adaptive_duration,
    duration_aware_storyboard: !!taskCfg.duration_aware_storyboard,
    // 高级视频模式（standard / grid / multiref / smartref 四选一）从顶层 taskCfg 派生 —
    // 每个 shared 分支共享同一个高级模式，前端 detail.js 据此在弹窗里改文案。
    composite_grid_enabled: !!taskCfg.composite_grid_enabled,
    multiref_enabled: !!taskCfg.multiref_enabled,
    smartref_enabled: !!taskCfg.smartref_enabled,
    ff_lf_mode_enabled: !!taskCfg.ff_lf_mode_enabled,
    multi_panel_strategy: taskCfg.multi_panel_strategy || 'grid2v',
    export: !!taskCfg.export,
    stop_after_stage: taskCfg.stop_after_stage || null,
    judger: taskCfg.judger || null,
  };
}

// 根据当前 fork 状态自动生成子任务名
function _autoForkName(forkKey) {
  const ctx = window._forkCtxRegistry[forkKey];
  if (!ctx) return '';
  const scriptId = ctx.sourceCtx.scriptId || '';
  const llmS = stem(ctx.overrides.llm || ctx.sourceCtx.initialLlm || '');
  const imgS = stem(ctx.overrides.image || ctx.sourceCtx.initialImage || '');
  const vidS = stem(ctx.overrides.video || ctx.sourceCtx.initialVideo || '');
  const parts = [llmS, imgS, vidS].filter(Boolean).join('-');
  let auto = parts && scriptId ? `${parts}__${scriptId}` : (parts || '');
  const existing = (state.currentSubtasks || []).map(s => s.name);
  if (auto && existing.includes(auto)) {
    let n = 2;
    while (existing.includes(`${auto}_v${n}`)) n++;
    auto = `${auto}_v${n}`;
  }
  return auto;
}

// 渲染任务级 fork 区（A 入口）
// - shared 单剧本：Image chip 锁（frames 档）或解锁（llm_text/characters 档）；LLM 始终锁
// - custom：所有组件可改
function _renderTaskForkSection(cfg, task) {
  const pt = (cfg && cfg.pipeline_type) || (task && task.pipeline_type) || 'regular';
  const tid = task && task.task_id;
  const status = task && task.status;
  const notRunning = status && status !== 'running';
  if (!tid || !notRunning) return '';
  if (pt !== 'shared' && pt !== 'custom') {
    // regular 任务不支持任务级 fork
    return '';
  }
  const subs = state.currentSubtasks || [];
  const completedSubs = subs.filter(s => !s.is_shared && (s.state === 'success' || s.state === 'partial_success'));
  if (!completedSubs.length) return '';
  // 判断单剧本
  const scriptIds = Array.from(new Set(completedSubs.map(s => {
    const idx = s.name.indexOf('__');
    return idx > 0 ? s.name.slice(idx + 2) : '';
  }).filter(Boolean)));
  const isMultiScript = scriptIds.length > 1;
  if (isMultiScript) {
    return `<div class="fork-banner">
      🔱 本任务含多个剧本，请在各子任务的「配置信息」Tab 分别分叉
    </div>`;
  }
  // 单剧本：渲染 fork 表单，默认 source = 第一个完成的子任务
  const defaultSrc = completedSubs[0];
  // Custom 任务：source 子任务的 custom_config 是权威配置；Shared 任务：派生
  let derived;
  if (pt === 'custom') {
    const srcCc = defaultSrc.custom_config || {};
    derived = {
      _derived: false,
      script_id: srcCc.script_id || scriptIds[0] || '',
      llm: srcCc.llm || null,
      image: srcCc.image || null,
      video: srcCc.video || null,
      style: srcCc.style || cfg.style || '',
      requirement: srcCc.requirement || cfg.requirement || '',
      selection_mode: srcCc.selection_mode || 'manual',
      character_candidate_count: srcCc.character_candidate_count || 1,
      frame_candidate_count: srcCc.frame_candidate_count || 1,
      video_candidate_count: srcCc.video_candidate_count || 1,
      adaptive_duration: !!srcCc.adaptive_duration,
      duration_aware_storyboard: !!srcCc.duration_aware_storyboard,
      export: !!srcCc.export,
      generate_report: srcCc.generate_report !== false,
      stop_after_stage: srcCc.stop_after_stage || null,
      judger: srcCc.judger || null,
      judger_score_threshold: srcCc.judger_score_threshold,
      max_judger_iterations: srcCc.max_judger_iterations,
      max_portrait_iterations: srcCc.max_portrait_iterations,
      max_frame_iterations: srcCc.max_frame_iterations,
      max_video_iterations: srcCc.max_video_iterations,
      judger_retry_candidates: srcCc.judger_retry_candidates,
    };
  } else {
    derived = _deriveSharedSubtaskConfig(cfg, defaultSrc);
  }
  const forkKey = _forkKey('task', tid, '');
  window._forkCtxRegistry[forkKey] = {
    sourceCtx: {
      taskId: tid,
      sourceSubtask: defaultSrc.name,
      pipelineType: pt,
      splitPoint: null,
      scriptId: derived.script_id,
      lockedLlm: (pt === 'shared'),
      initialLlm: derived.llm,
      initialImage: derived.image,
      initialVideo: derived.video,
      sourceCc: derived,
    },
    overrides: {
      llm: null,
      image: null,
      video: null,
      share_stage: 'frames',
      subtask_name: null,
    },
    userEditedName: false,
  };
  return _buildForkSectionHtml(forkKey, 'task', tid, '', {
    pipelineType: pt,
    sourceSubs: completedSubs,
    srcDefault: defaultSrc.name,
    lockLlm: (pt === 'shared'),
    initialLlm: derived.llm,
    initialImage: derived.image,
    initialVideo: derived.video,
    scriptId: derived.script_id,
  });
}

// 渲染子任务级 fork 区（B/C 入口）
function _renderSubtaskForkSection(cc, taskId, subName, opts) {
  if (!taskId || !subName || !cc) return '';
  opts = opts || {};
  if (opts.readonlyFork) return '';  // shared 聚合目录：仅只读
  // 禁用条件：当前子任务 running，或子任务在派生模式下解析失败
  const sub = (state.currentSubtasks || []).find(s => s.name === subName);
  if (sub && sub.state === 'running') return '';
  if (cc._derived && cc._parse_ok === false) {
    return `<div class="fork-banner">
      🔱 组件信息解析中（请稍后再次打开此 Tab，或先等组件列表加载完成）
    </div>`;
  }
  // pipelineType 优先由调用方传入（= 任务的 pipeline_type）；
  // 兜底：从 state.tasks 查任务本身的 pipeline_type；再兜底用 cc._derived 启发式判定。
  let pt = opts.pipelineType;
  if (!pt) {
    const taskObj = state.tasks.find(t => t.task_id === taskId);
    pt = (taskObj && (taskObj.pipeline_type || (taskObj.config && taskObj.config.pipeline_type)))
      || (cc._derived ? 'shared' : 'custom');
  }
  const subs = state.currentSubtasks || [];
  // source 候选：同任务下已完成（或 partial_success）、非共享聚合目录
  const sameScriptId = cc.script_id;
  const sourceSubs = subs.filter(s => {
    if (s.is_shared) return false;
    if (!['success', 'partial_success'].includes(s.state)) return false;
    const idx = s.name.indexOf('__');
    const sid = idx > 0 ? s.name.slice(idx + 2) : '';
    if (sameScriptId && sid && sid !== sameScriptId) return false;
    return true;
  });
  if (!sourceSubs.length) return '';
  const srcDefault = sourceSubs.find(s => s.name === subName) ? subName : sourceSubs[0].name;
  const forkKey = _forkKey(pt === 'shared' ? 'shared-sub' : 'custom-sub', taskId, subName);
  window._forkCtxRegistry[forkKey] = {
    sourceCtx: {
      taskId,
      sourceSubtask: srcDefault,
      pipelineType: pt,
      splitPoint: null,
      scriptId: cc.script_id,
      lockedLlm: (pt === 'shared'),
      initialLlm: cc.llm,
      initialImage: cc.image,
      initialVideo: cc.video,
      sourceCc: cc,
    },
    overrides: {
      llm: null,
      image: null,
      video: null,
      share_stage: 'frames',
      subtask_name: null,
    },
    userEditedName: false,
  };
  return _buildForkSectionHtml(forkKey, pt === 'shared' ? 'shared-sub' : 'custom-sub', taskId, subName, {
    pipelineType: pt,
    sourceSubs,
    srcDefault,
    lockLlm: (pt === 'shared'),
    initialLlm: cc.llm,
    initialImage: cc.image,
    initialVideo: cc.video,
    scriptId: cc.script_id,
  });
}

// 真正生成 HTML 结构
function _buildForkSectionHtml(forkKey, scope, taskId, subName, opts) {
  const {
    pipelineType, sourceSubs, srcDefault,
    lockLlm, initialLlm, initialImage, initialVideo, scriptId,
  } = opts;
  const idBase = `fork-${scope}-${taskId}-${(subName || '').replace(/[^a-zA-Z0-9_.-]/g, '_')}`;
  const compsReady = !!(state.components && state.components.llm);
  const srcSelHtml = sourceSubs.map(s => {
    const sel = s.name === srcDefault ? ' selected' : '';
    const stateTag = s.state === 'partial_success' ? ' ⚠' : '';
    return `<option value="${esc(s.name)}"${sel}>${esc(s.name)}${stateTag}</option>`;
  }).join('');
  // 根据默认 source 子任务计算每档可用性
  const defaultSrcSub = (state.currentSubtasks || []).find(s => s.name === srcDefault);
  const stageAvail = _computeStageAvailability(defaultSrcSub);
  // 默认 share_stage：优先 frames，若不可用依次降级
  const pickDefaultStage = () => {
    for (const pref of ['frames', 'characters', 'llm_text', 'videos']) {
      if (stageAvail[pref] && stageAvail[pref].enabled && _pickShareStageOptions(pipelineType).some(o => o.value === pref)) {
        return pref;
      }
    }
    return 'frames';
  };
  const defaultStageVal = pickDefaultStage();
  // 同步到 registry overrides
  const ctxInit = window._forkCtxRegistry[forkKey];
  if (ctxInit) ctxInit.overrides.share_stage = defaultStageVal;
  const stageOpts = _pickShareStageOptions(pipelineType).map(o => {
    const av = stageAvail[o.value] || { enabled: true, reason: '' };
    const disabled = !av.enabled;
    const selected = (o.value === defaultStageVal && !disabled) ? ' selected' : '';
    const title = disabled ? ` title="${esc(av.reason)}"` : '';
    const suffix = disabled ? '（不可用）' : '';
    return `<option value="${o.value}"${selected}${disabled ? ' disabled' : ''}${title}>${esc(o.label)}${suffix}</option>`;
  }).join('');

  const chipRow = (label, type, initialFile, locked, lockHint) => {
    const stemVal = initialFile ? stem(initialFile) : '(未设置)';
    const chipClass = locked ? 'fork-chip fork-chip-locked' : 'fork-chip';
    const caret = locked ? '🔒' : '▾';
    const onclick = locked
      ? ''
      : ` onclick="_onForkChipClick(this,'${forkKey}','${type}')"`;
    const hint = locked && lockHint
      ? `<span class="fork-lock-hint">🔒 ${esc(lockHint)}</span>`
      : '';
    return `<div class="fork-row">
      <span class="fork-row-label">${label}:</span>
      <span class="${chipClass}" data-file="${esc(initialFile || '')}" data-initial="${esc(initialFile || '')}"${onclick}>
        <span class="fork-chip-stem">${esc(stemVal)}</span>
        <span class="fork-chip-caret">${caret}</span>
      </span>
      <div class="fork-popover" id="${idBase}-pop-${type}" style="display:none"></div>
      ${hint}
    </div>`;
  };

  const isShared = pipelineType === 'shared';
  // Image 初始锁定：shared 模式下，按实际选中的 share_stage 锁定；
  // frames 档 Image 锁（后端强制用 source image），llm_text/characters 档解锁
  const initialImageLocked = isShared && !(defaultStageVal === 'llm_text' || defaultStageVal === 'characters');
  const llmHint = '共享阶段模式下 LLM 不可更换（需切换为自定义模式）';
  const imageHint = '当 share_stage=frames 时，Image 由源子任务决定，不可更换';

  const compsHint = compsReady ? '' :
    '<div class="fork-banner" style="margin-bottom:10px">⚠ 组件列表尚未加载，chip 下拉将在首次点击时加载</div>';

  const tipText = pipelineType === 'shared'
    ? '在此替换 Image / Video 组件并创建新子任务（pending），可复用源子任务已产出的共享产物。创建后请到子任务列表点击「▶ 执行」启动。'
    : '在此替换 LLM / Image / Video 组件并创建新子任务（pending），可复用源子任务已产出的共享产物。创建后请到子任务列表点击「▶ 执行」启动。';

  return `<div class="fork-section" id="${idBase}">
    <div class="fork-title">🔱 分叉为新子任务</div>
    <div class="fork-desc">${tipText}</div>
    ${compsHint}
    <div class="fork-row">
      <span class="fork-row-label">Source 子任务:</span>
      <select id="${idBase}-src" class="fork-select" onchange="_onForkSrcChange('${forkKey}','${idBase}')">
        ${srcSelHtml}
      </select>
    </div>
    ${chipRow('LLM', 'llm', initialLlm, lockLlm, llmHint)}
    ${chipRow('Image', 'image', initialImage, initialImageLocked, initialImageLocked ? imageHint : '')}
    ${chipRow('Video', 'video', initialVideo, false, '')}
    <div class="fork-row">
      <span class="fork-row-label">复用到阶段:</span>
      <select id="${idBase}-stage" class="fork-select" onchange="_onForkStageChange('${forkKey}',this.value)">
        ${stageOpts}
      </select>
    </div>
    <div class="fork-row">
      <span class="fork-row-label">新子任务名称:</span>
      <input id="${idBase}-name" class="fork-input" placeholder="自动生成（修改组件后自动刷新）" oninput="_onForkNameInput('${forkKey}',this)">
    </div>
    <div class="fork-actions">
      <button id="${idBase}-submit" class="btn btn-primary" onclick="submitForkSubtask('${forkKey}','${idBase}')">提交分叉</button>
    </div>
  </div>`;
}

// 刷新 UI 上某个 chip 的显示（根据 registry 里的 override 或 initial）
function _refreshForkChipDisplay(forkKey, idBase, type) {
  const ctx = window._forkCtxRegistry[forkKey];
  if (!ctx) return;
  const host = document.getElementById(idBase);
  if (!host) return;
  const chip = host.querySelector(`.fork-chip[data-file]:nth-of-type(0), .fork-chip`);
  // 更稳妥：按 type 找
  const allChips = host.querySelectorAll('.fork-chip');
  let target = null;
  allChips.forEach(c => {
    const popSib = c.nextElementSibling;
    if (popSib && popSib.id === `${idBase}-pop-${type}`) target = c;
  });
  if (!target) return;
  const file = ctx.overrides[type] || ctx.sourceCtx[`initial${type.charAt(0).toUpperCase() + type.slice(1)}`];
  const stemEl = target.querySelector('.fork-chip-stem');
  if (stemEl) stemEl.textContent = file ? stem(file) : '(未设置)';
  target.setAttribute('data-file', file || '');
  // 标记是否被修改
  const initial = target.getAttribute('data-initial') || '';
  if (file && file !== initial) {
    target.classList.add('fork-chip-modified');
  } else {
    target.classList.remove('fork-chip-modified');
  }
}

// 刷新自动名称（除非用户手动编辑过）
function _refreshForkAutoName(forkKey, idBase) {
  const ctx = window._forkCtxRegistry[forkKey];
  if (!ctx || ctx.userEditedName) return;
  const nameEl = document.getElementById(`${idBase}-name`);
  if (!nameEl) return;
  nameEl.value = _autoForkName(forkKey);
}

async function _onForkChipClick(chipEl, forkKey, type) {
  const ctx = window._forkCtxRegistry[forkKey];
  if (!ctx) return;
  // lazy-load components
  if (!state.components || !state.components[type]) {
    try {
      const data = await api('/api/components');
      if (data.api_info) { state.compApiInfo = data.api_info; delete data.api_info; }
      state.components = data;
    } catch (e) {
      toast('加载组件列表失败: ' + e.message, 'error');
      return;
    }
  }
  const pop = chipEl.nextElementSibling;
  if (!pop || !pop.classList.contains('fork-popover')) return;
  if (pop.style.display === 'block') {
    pop.style.display = 'none';
    chipEl.classList.remove('open');
    return;
  }
  const options = (state.components[type] || []);
  const currentFile = chipEl.getAttribute('data-file') || '';
  pop.innerHTML = options.map(f => {
    const selected = f === currentFile ? ' fork-popover-item-selected' : '';
    const capNote = (type === 'image') ? _imageRefCapNote(f) : '';
    return `<div class="fork-popover-item${selected}" onclick="_onForkChipSelect('${forkKey}','${type}','${esc(f)}',this)">${esc(stem(f))}${capNote}${f === currentFile ? ' ✓' : ''}</div>`;
  }).join('');
  pop.style.display = 'block';
  chipEl.classList.add('open');
  // 点击外部关闭
  setTimeout(() => {
    const onDocClick = (ev) => {
      if (!pop.contains(ev.target) && ev.target !== chipEl && !chipEl.contains(ev.target)) {
        pop.style.display = 'none';
        chipEl.classList.remove('open');
        document.removeEventListener('click', onDocClick);
      }
    };
    document.addEventListener('click', onDocClick);
  }, 0);
}

function _onForkChipSelect(forkKey, type, filename, itemEl) {
  const ctx = window._forkCtxRegistry[forkKey];
  if (!ctx) return;
  ctx.overrides[type] = filename;
  // 关闭 popover
  const pop = itemEl.closest('.fork-popover');
  if (pop) pop.style.display = 'none';
  const chip = pop ? pop.previousElementSibling : null;
  if (chip) chip.classList.remove('open');
  // 找到 idBase
  const section = pop ? pop.closest('.fork-section') : null;
  const idBase = section ? section.id : '';
  _refreshForkChipDisplay(forkKey, idBase, type);
  _refreshForkAutoName(forkKey, idBase);
}

function _onForkSrcChange(forkKey, idBase) {
  const ctx = window._forkCtxRegistry[forkKey];
  if (!ctx) return;
  const sel = document.getElementById(`${idBase}-src`);
  if (!sel) return;
  const newSrc = sel.value;
  ctx.sourceCtx.sourceSubtask = newSrc;
  // 基于新 source 重新推导初始组件
  const sub = (state.currentSubtasks || []).find(s => s.name === newSrc);
  if (sub) {
    let cc = sub.custom_config;
    if (!cc) {
      // shared 模式：派生
      const taskObj = state.tasks.find(t => t.task_id === ctx.sourceCtx.taskId) || {};
      cc = _deriveSharedSubtaskConfig(taskObj.config || {}, sub);
    }
    ctx.sourceCtx.initialLlm = cc.llm;
    ctx.sourceCtx.initialImage = cc.image;
    ctx.sourceCtx.initialVideo = cc.video;
    ctx.sourceCtx.sourceCc = cc;
    // 清空 override，让 chip 重新取 initial
    ctx.overrides.llm = null;
    ctx.overrides.image = null;
    ctx.overrides.video = null;
    // 更新 chip data-initial + 显示
    const host = document.getElementById(idBase);
    if (host) {
      ['llm', 'image', 'video'].forEach(type => {
        const allChips = host.querySelectorAll('.fork-chip');
        allChips.forEach(c => {
          const popSib = c.nextElementSibling;
          if (popSib && popSib.id === `${idBase}-pop-${type}`) {
            const init = cc[type] || '';
            c.setAttribute('data-initial', init);
            c.setAttribute('data-file', init);
            const stemEl = c.querySelector('.fork-chip-stem');
            if (stemEl) stemEl.textContent = init ? stem(init) : '(未设置)';
            c.classList.remove('fork-chip-modified');
          }
        });
      });
    }
    // 更新 share_stage 下拉的可用性（按新 source 的 available 字段）
    _refreshForkStageOptions(forkKey, idBase);
  }
  _refreshForkAutoName(forkKey, idBase);
}

// 刷新 share_stage 下拉的 disabled 状态（根据当前 source 子任务的 available）
function _refreshForkStageOptions(forkKey, idBase) {
  const ctx = window._forkCtxRegistry[forkKey];
  if (!ctx) return;
  const sel = document.getElementById(`${idBase}-stage`);
  if (!sel) return;
  const sub = (state.currentSubtasks || []).find(s => s.name === ctx.sourceCtx.sourceSubtask);
  const stageAvail = _computeStageAvailability(sub);
  const pt = ctx.sourceCtx.pipelineType;
  const options = _pickShareStageOptions(pt);
  const currentVal = sel.value;
  // 找出新的默认：保持当前选择（如可用）；否则 frames > characters > llm_text > videos
  let newVal = currentVal;
  const isAvail = (v) => stageAvail[v] && stageAvail[v].enabled && options.some(o => o.value === v);
  if (!isAvail(currentVal)) {
    for (const pref of ['frames', 'characters', 'llm_text', 'videos']) {
      if (isAvail(pref)) { newVal = pref; break; }
    }
  }
  sel.innerHTML = options.map(o => {
    const av = stageAvail[o.value] || { enabled: true, reason: '' };
    const disabled = !av.enabled;
    const selected = (o.value === newVal && !disabled) ? ' selected' : '';
    const title = disabled ? ` title="${esc(av.reason)}"` : '';
    const suffix = disabled ? '（不可用）' : '';
    return `<option value="${o.value}"${selected}${disabled ? ' disabled' : ''}${title}>${esc(o.label)}${suffix}</option>`;
  }).join('');
  ctx.overrides.share_stage = newVal;
  // 若 shared 模式，image chip 锁定状态也随 share_stage 变化
  if (pt === 'shared' && typeof _setForkChipEditable === 'function') {
    const imageEditable = (newVal === 'llm_text' || newVal === 'characters');
    _setForkChipEditable(forkKey, 'image', imageEditable,
      imageEditable ? '' : '当 share_stage=frames 时，Image 由源子任务决定，不可更换');
  }
}

function _onForkStageChange(forkKey, val) {
  const ctx = window._forkCtxRegistry[forkKey];
  if (!ctx) return;
  ctx.overrides.share_stage = val;
  // shared 模式下，Image chip 的可编辑性取决于 share_stage：
  //   llm_text / characters → 允许改 Image
  //   frames → 锁定（后端会采用 source 的 image）
  if (ctx.sourceCtx.pipelineType === 'shared') {
    const imageEditable = (val === 'llm_text' || val === 'characters');
    _setForkChipEditable(forkKey, 'image', imageEditable,
      imageEditable ? '' : '当 share_stage=frames 时，Image 由源子任务决定，不可更换');
  }
}

// 动态切换某个 chip 的可编辑状态（更新 class / caret / onclick）
function _setForkChipEditable(forkKey, type, editable, lockHint) {
  // 通过 registry 找到对应的 idBase —— 从 forkKey 解析 scope / taskId / subName
  const parts = forkKey.split('::');
  const scope = parts[0];
  const taskId = parts[1];
  const subName = parts[2] || '';
  const idBase = `fork-${scope}-${taskId}-${subName.replace(/[^a-zA-Z0-9_.-]/g, '_')}`;
  const host = document.getElementById(idBase);
  if (!host) return;
  const allChips = host.querySelectorAll('.fork-chip');
  allChips.forEach(c => {
    const popSib = c.nextElementSibling;
    if (popSib && popSib.id === `${idBase}-pop-${type}`) {
      if (editable) {
        c.classList.remove('fork-chip-locked');
        c.setAttribute('onclick', `_onForkChipClick(this,'${forkKey}','${type}')`);
        const caretEl = c.querySelector('.fork-chip-caret');
        if (caretEl) caretEl.textContent = '▾';
      } else {
        c.classList.add('fork-chip-locked');
        c.removeAttribute('onclick');
        const caretEl = c.querySelector('.fork-chip-caret');
        if (caretEl) caretEl.textContent = '🔒';
        // 清除 override（防止被提交时意外使用）
        const ctx = window._forkCtxRegistry[forkKey];
        if (ctx) ctx.overrides[type] = null;
        // 恢复显示为 initial
        const init = c.getAttribute('data-initial') || '';
        c.setAttribute('data-file', init);
        const stemEl = c.querySelector('.fork-chip-stem');
        if (stemEl) stemEl.textContent = init ? stem(init) : '(未设置)';
        c.classList.remove('fork-chip-modified');
      }
      // 更新同行的 hint 文本
      const row = c.closest('.fork-row');
      if (row) {
        const existingHint = row.querySelector('.fork-lock-hint');
        if (!editable && lockHint) {
          if (existingHint) {
            existingHint.textContent = '🔒 ' + lockHint;
          } else {
            const span = document.createElement('span');
            span.className = 'fork-lock-hint';
            span.textContent = '🔒 ' + lockHint;
            row.appendChild(span);
          }
        } else if (existingHint) {
          existingHint.remove();
        }
      }
    }
  });
}

function _onForkNameInput(forkKey, inputEl) {
  const ctx = window._forkCtxRegistry[forkKey];
  if (!ctx) return;
  if (inputEl.value.trim() === '') {
    ctx.userEditedName = false;
    ctx.overrides.subtask_name = null;
  } else {
    ctx.userEditedName = true;
    ctx.overrides.subtask_name = inputEl.value.trim();
  }
}

async function submitForkSubtask(forkKey, idBase) {
  const ctx = window._forkCtxRegistry[forkKey];
  if (!ctx) { toast('分叉上下文丢失，请刷新页面重试', 'error'); return; }
  // 取名
  let name = ctx.overrides.subtask_name;
  if (!name) {
    name = _autoForkName(forkKey);
    if (!name) { toast('无法生成子任务名，请手动填写', 'error'); return; }
  }
  // 重名校验
  const existing = (state.currentSubtasks || []).map(s => s.name);
  if (existing.includes(name)) { toast(`子任务名「${name}」已存在，请修改`, 'error'); return; }
  // shared 禁止改 LLM
  if (ctx.sourceCtx.pipelineType === 'shared' && ctx.overrides.llm && ctx.overrides.llm !== ctx.sourceCtx.initialLlm) {
    toast('shared 模式下不允许更改 LLM 组件', 'error'); return;
  }
  const shareStage = ctx.overrides.share_stage || 'frames';
  const src = ctx.sourceCtx.sourceCc || {};
  const pt = ctx.sourceCtx.pipelineType;
  const btn = document.getElementById(`${idBase}-submit`);
  if (btn) { btn.disabled = true; btn.textContent = '提交中...'; }

  let body;
  if (pt === 'custom') {
    body = {
      subtask_name: name,
      script_id: src.script_id,
      llm: ctx.overrides.llm || ctx.sourceCtx.initialLlm,
      image: ctx.overrides.image || ctx.sourceCtx.initialImage,
      video: ctx.overrides.video || ctx.sourceCtx.initialVideo,
      style: src.style || '',
      requirement: src.requirement || '',
      selection_mode: src.selection_mode || 'manual',
      character_candidate_count: src.character_candidate_count || 1,
      frame_candidate_count: src.frame_candidate_count || 1,
      video_candidate_count: src.video_candidate_count || 1,
      judger: src.judger || 'gemini_3_flash.yaml',
      judger_score_threshold: src.judger_score_threshold || 7,
      max_judger_iterations: src.max_judger_iterations || 3,
      max_portrait_iterations: src.max_portrait_iterations || null,
      max_frame_iterations: src.max_frame_iterations || null,
      max_video_iterations: src.max_video_iterations || null,
      judger_retry_candidates: src.judger_retry_candidates || 3,
      adaptive_duration: !!src.adaptive_duration,
      duration_aware_storyboard: !!src.duration_aware_storyboard,
      export: !!src.export,
      generate_report: src.generate_report !== false,
      stop_after_stage: src.stop_after_stage || null,
      share_from: ctx.sourceCtx.sourceSubtask,
      share_stage: shareStage,
    };
  } else if (pt === 'shared') {
    const videoFile = ctx.overrides.video || ctx.sourceCtx.initialVideo;
    const imageFile = ctx.overrides.image || null;
    body = {
      subtask_name: name,
      script_id: ctx.sourceCtx.scriptId,
      video: videoFile,
      image: imageFile,
      video_candidate_count: src.video_candidate_count || 1,
      frame_candidate_count: src.frame_candidate_count || 1,
      adaptive_duration: !!src.adaptive_duration,
      duration_aware_storyboard: !!src.duration_aware_storyboard,
      selection_mode: 'manual',
      judger: src.judger || 'gemini_3_flash.yaml',
      judger_score_threshold: src.judger_score_threshold || 7,
      max_judger_iterations: src.max_judger_iterations || 3,
      judger_retry_candidates: src.judger_retry_candidates || 3,
      stop_after_stage: null,
      export: !!src.export,
      generate_report: src.generate_report !== false,
      reuse_from: ctx.sourceCtx.sourceSubtask,
      reuse_stage: shareStage,
    };
  } else {
    toast(`pipeline_type=${pt} 暂不支持分叉`, 'error');
    if (btn) { btn.disabled = false; btn.textContent = '提交分叉'; }
    return;
  }

  try {
    await api(`/api/tasks/${ctx.sourceCtx.taskId}/add-subtask`, {
      method: 'POST', body: JSON.stringify(body),
    });
    toast(`已创建子任务「${name}」（pending 状态），请到子任务列表手动启动`, 'success');
    // 刷新详情
    if (typeof loadDetail === 'function') loadDetail(ctx.sourceCtx.taskId);
  } catch (e) {
    toast('创建子任务失败: ' + e.message, 'error');
    if (btn) { btn.disabled = false; btn.textContent = '提交分叉'; }
  }
}

