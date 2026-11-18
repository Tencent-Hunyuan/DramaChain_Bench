// 统一的 prompt 血缘术语（短剧批量任务模式 + 通用）。图/视频两侧、对比/组件各阶段
// 复用同一套表述，避免「refine 前 / 锚点前 / 改写前 / Text Prompt」措辞分裂。
//   PROMPT_LABELS.priorImage  —— 从前序对比获取的生图 prompt（对比阶段产出、模型无关）
//   PROMPT_LABELS.priorVideo  —— 从前序对比获取的生视频 prompt（motion_desc 基底）
//   PROMPT_LABELS.finalImage  —— 改写后最终下发图像模型的 prompt
//   PROMPT_LABELS.finalVideo  —— 改写后最终下发视频模型的 prompt
//   PROMPT_LABELS.moderation  —— 过审改写 prompt
const PROMPT_LABELS = {
  priorImage: '前序对比 Prompt（生图基底）',
  priorVideo: '前序对比 Prompt（生视频基底）',
  finalImage: '改写后最终 Prompt（实际下发图像模型）',
  finalVideo: '改写后最终 Prompt（实际下发视频模型）',
  // 标准 ff/lf2v：最终 = 前序字段确定性拼装（无 LLM 改写），用「拼装后」区别于「改写后」。
  finalVideoAssembled: '拼装后最终 Prompt（实际下发视频模型）',
  moderation: '过审改写 Prompt',
};

// 把 pipeline 写入 video_candidates/index.json 的英文 reference label 简化为
// 适合在缩略图下方展示的中文标注。仅用于 UI 展示，**不**影响 video prompt
// 中的 <<<image_n>>>: ... 行（那些必须保留原始英文，因为视频模型按英文标识匹配）。
//
// 三种已知模式：
//   "front portrait of character <名字>"            → "名字 (front)"
//   "side portrait of character <名字>"             → "名字 (side)"
//   "back portrait of character <名字>"             → "名字 (back)"
//   "scene reference [Element_X] 中文名 / view xx"  → "中文名 (view)"
//   "prop reference [Element_Y] 中文名 / view xx"   → "中文名 (view)"
// 其它格式原样返回。
function _prettifyMultirefLabel(raw) {
  if (!raw || typeof raw !== 'string') return raw || '';
  let m;
  // character: "<view> portrait of character <Name>"
  m = raw.match(/^(front|side|back|left|right|top|bottom)\s+portrait of character\s+<?([^>]+?)>?\s*$/i);
  if (m) return `${m[2].trim()} (${m[1].toLowerCase()})`;
  // scene/prop: "scene reference [...] <Name> / <view> view"
  // also handles "/ <view>" without trailing " view"
  m = raw.match(/^(?:scene|prop)\s+reference\s+\[[^\]]+\]\s+(.+?)\s*\/\s*(\w+)(?:\s+view)?\s*$/i);
  if (m) return `${m[1].trim()} (${m[2].toLowerCase()})`;
  return raw;
}

function renderArtifacts(data, taskId, subName) {
  const taskObj = state.tasks.find(t => t.task_id === taskId) || {};
  const taskCfg = taskObj.config || {};
  const pipelineType = taskObj.pipeline_type || taskCfg.pipeline_type || 'regular';
  const isCustomTask = pipelineType === 'custom';
  const isSharedTask = pipelineType === 'shared';
  const subObj = (state.currentSubtasks || []).find(s => s.name === subName) || null;
  // 数据源选择：有 _subtask_config.json 就优先用（无论 pipeline_type），否则 shared 任务派生
  const hasSubCfg = !!(subObj && subObj.custom_config);
  const customCfg = hasSubCfg ? subObj.custom_config : null;
  const selMode = customCfg ? (customCfg.selection_mode || 'manual') : (taskCfg.selection_mode || (taskCfg.human_in_loop ? 'hitl' : 'manual'));
  const isAutoJudger = selMode === 'auto_fixed' || selMode === 'auto_adaptive';
  const taskStatus = taskObj.status || '';
  const isAutoFinished = isAutoJudger && taskStatus !== 'running';
  const ctx = {
    taskId: taskId || '',
    subName: subName || '',
    selMode,
    isAutoJudger,
    isAutoFinished,
    viewOnly: state.viewOnly,
    // 高级视频模式（standard / grid / multiref）由后端 /artifacts 端点注入到 data 中。
    // 传递给 renderVideosTab / renderFramesTab 等子函数，让它们隐藏不相关的 tag。
    _advanced_video_mode: data._advanced_video_mode || 'standard',
    _multiref_enabled: !!data._multiref_enabled,
    _smartref_enabled: !!data._smartref_enabled,
    _composite_grid_enabled: !!data._composite_grid_enabled,
    // 任务级宫格策略：'grid2v' (路线 A 合成图) / 'keyframe2v' (路线 B 多关键帧)。
    // 在生成中 shot 的 grid_config 还没写到 shot_description.json，前端无法靠
    // 单 shot 状态判断路线 — 必须用任务级 config 提前决定要不要走 keyframe2v 卡片。
    _multi_panel_strategy: data._multi_panel_strategy || null,
    _force_ff2v_only: !!data._force_ff2v_only,
    // 图像编辑参考图上限（部分图像编辑模型只接受前 3 张），后端按图像
    // 生成器 class_path 推断。超额时在参考图标题用 () 注明"仅前 N 张生效"。
    _image_ref_cap: (typeof data._image_ref_cap === 'number') ? data._image_ref_cap : null,
    // 短剧批量任务模式：开启时前端统一展示「前序对比 Prompt ↔ 改写后最终 Prompt」血缘
    // （对比阶段 + 图像/视频组件阶段）。由后端 /artifacts 端点按 config 注入。
    _short_drama_mode: !!data._short_drama_mode,
    // 给 renderVideosTab 用：把 key_elements 列表官方原生协议，便于把 element_id
    // 映射回中文 name 在「引用元素」徽章里展示。
    _key_elements: Array.isArray(data.key_elements) ? data.key_elements : [],
  };
  const gid = 'atab-' + (subName || 'q').replace(/[^a-zA-Z0-9_]/g, '_');

  const tabs = [];

  // 统一：任何 pipeline_type + 非聚合目录都可以渲染配置 Tab（含 fork 区）
  // fork 区的 pipelineType 必须由任务决定，不能由 custom_config 是否存在决定
  if (hasSubCfg) {
    // Custom 任务 或 shared 任务中由 add-subtask 追加的子任务
    tabs.push({
      key: 'cfg',
      label: '配置信息',
      content: _renderSubtaskConfigTab(customCfg, taskId, subName, { pipelineType }),
    });
  } else if (isSharedTask && subObj) {
    // shared 原生分支子任务，无 _subtask_config.json，前端派生配置
    const derived = (typeof _deriveSharedSubtaskConfig === 'function')
      ? _deriveSharedSubtaskConfig(taskCfg, subObj) : null;
    if (derived) {
      const readonlyFork = !!derived._is_shared_agg;
      tabs.push({
        key: 'cfg',
        label: '配置信息',
        content: _renderSubtaskConfigTab(derived, taskId, subName, { pipelineType, readonlyFork }),
      });
    }
  }

  if (data.script) {
    const _scriptId = `script-text-${Date.now()}`;
    const _sriList = data.script_reference_images;
    const _hasSri = Array.isArray(_sriList) && _sriList.length > 0;
    let _sriHtml = '';
    if (_hasSri) {
      _sriHtml = `<div style="margin-bottom:14px">
        <div style="font-size:12px;font-weight:600;color:var(--text-0);margin-bottom:8px;display:flex;align-items:center;gap:6px">
          <span style="display:inline-block;width:3px;height:14px;background:var(--purple,#a371f7);border-radius:2px"></span>
          剧本参考图 (${_sriList.length})
        </div>
        <div style="display:flex;gap:10px;overflow-x:auto;padding-bottom:6px">
          ${_sriList.map((img, i) => {
            const src = img.preview_url || img.cos_url || '';
            if (!src) return '';
            const label = img.filename || img.id || ('参考图 ' + i);
            return `<div style="flex-shrink:0;text-align:center;max-width:140px">
              <img src="${src.startsWith('/') ? src : src}" onclick="openImg(this.src)" style="height:100px;max-width:140px;object-fit:contain;border-radius:6px;border:1px solid var(--border);cursor:pointer;background:var(--bg-0)" title="${esc(label)}">
              <div style="font-size:10px;color:var(--text-2);margin-top:3px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="script_reference_image_${i}">script_reference_image_${i}</div>
              <div style="font-size:9px;color:var(--text-3,#666);overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="${esc(label)}">${esc(label)}</div>
            </div>`;
          }).join('')}
        </div>
      </div>`;
    }
    tabs.push({ key: 'script', label: '剧本', content: `<div class="artifact-section">
      <div class="artifact-title" style="display:flex;align-items:center;gap:8px">剧本${_hasSri ? ` <span style="font-size:11px;font-weight:400;color:var(--purple,#a371f7)">含 ${_sriList.length} 张参考图</span>` : ''}
        <button class="btn btn-sm copy-btn" style="font-size:11px;padding:1px 8px" onclick="copyScriptText('${_scriptId}',this)">复制</button>
      </div>
      ${_sriHtml}
      <div id="${_scriptId}" class="json-block" style="max-height:400px;color:var(--text-1);white-space:pre-wrap">${esc(data.script)}</div>
    </div>` });
  }

  // 分镜设计 Tab：有 storyboard 时正常展示；即使 storyboard 缺失（如分镜阶段被审核
  // 拦截而失败），只要有 LLM 审核改写记录也展示该 Tab，让用户看到「原始↔过审」对比。
  const _hasLlmModRw = Array.isArray(data.llm_moderation_rewrites) && data.llm_moderation_rewrites.length;
  if (data.storyboard || _hasLlmModRw) {
    tabs.push({ key: 'sb', label: '分镜设计', count: (data.storyboard || []).length, content: renderStoryboard(data.storyboard || [], ctx, data.llm_moderation_rewrites) });
  }

  // 摄像机树 Tab 只在真正推断了父子树的模式下展示（standard / smartref）。
  // grid2v / keyframe2v / multiref2v 跳过了摄像机树环节，camera_tree.json 仅含
  // cam_idx 机位分组（无父子边），不作为「摄像机树」展示。
  {
    const _advMode = data._advanced_video_mode || 'standard';
    const _camTreeMeaningful = (_advMode === 'standard' || _advMode === 'smartref');
    if (data.camera_tree && _camTreeMeaningful) {
      tabs.push({ key: 'cam', label: '摄像机树', content: renderCameraTree(data.camera_tree) });
    }
  }

  const hasSnapshots = data.adaptive_snapshots && data.adaptive_log && data.adaptive_log.length;
  if (data.characters) {
    const iterSwitcher = hasSnapshots ? renderIterationSwitcher(data, 'chars', gid, ctx) : '';
    tabs.push({ key: 'chars', label: '角色', count: data.characters.length, content: `<div class="artifact-section">
      ${iterSwitcher}
      <div class="artifact-title">角色 (${data.characters.length})</div>
      ${data.characters.map(c => renderCharCard(c, data.portraits || {}, ctx)).join('')}
    </div>` });
  }

  // ── 场景图 / 关键元素 Tab ─────────────────────────────────────────
  // 场景/关键元素 是 frames 阶段之前的产物（grid/multiref 模式下，pipeline
  // 在生成完角色肖像后立刻抽取并生成场景图，再进入分镜设计），所以这里
  // 必须**独立于 data.shots 渲染** —— 否则用户要等到 shots/ 目录创建（即
  // 关键帧阶段开始）才能看到场景图，但实际上场景图的生成阶段比 shots/
  // 早得多，期间应该让用户实时查看进度。bug 修复前这块逻辑被嵌在
  // `if (data.shots) { ... }` 内，导致场景图全部生成完毕（紧接着才进入
  // shots 阶段）才显示场景 Tab。
  {
    // smartref 是 multiref 家族（同样产出 key_elements 并跳过帧图阶段），
    // 关键元素 Tab 与 frames Tab 抑制逻辑共用 multiref 分支。
    const isMultiref = !!data._multiref_enabled || !!data._smartref_enabled;
    const isGrid = !!data._composite_grid_enabled && !isMultiref;
    const hasKeyElements = Array.isArray(data.key_elements) && data.key_elements.length > 0;
    if (isMultiref && hasKeyElements) {
      tabs.push({
        key: 'key_elements',
        label: '关键元素',
        count: data.key_elements.length,
        content: renderKeyElementsTab(data.key_elements, data, ctx),
      });
    } else if (isGrid && hasKeyElements) {
      // grid 模式：场景锚定图（registry 经 scenes_only 过滤后只含 type='scene'）。
      const sceneCount = data.key_elements.filter(e => e && e.type === 'scene').length;
      tabs.push({
        key: 'scenes',
        label: '场景',
        count: sceneCount,
        content: renderKeyElementsTab(data.key_elements, data, ctx),
      });
    } else if (!isGrid && !isMultiref && hasKeyElements && data._inheritance) {
      // Multi-episode inheritance: show inherited key_elements even in standard mode
      const inheritedKe = data.key_elements.filter(e => e && e._inherited);
      if (inheritedKe.length) {
        tabs.push({
          key: 'key_elements',
          label: '关键元素（复用）',
          count: inheritedKe.length,
          content: renderKeyElementsTab(data.key_elements, data, ctx),
        });
      }
    }
  }

  if (data.shots) {
    const shotCount = Object.keys(data.shots).length;
    const isMultiref = !!data._multiref_enabled || !!data._smartref_enabled;
    const isGrid = !!data._composite_grid_enabled && !isMultiref;
    const frameSwitcher = hasSnapshots ? renderIterationSwitcher(data, 'frames', gid, ctx) : '';
    const videoSwitcher = hasSnapshots ? renderIterationSwitcher(data, 'videos', gid, ctx) : '';
    // multiref 模式：跳过帧图阶段，前端用「关键元素」Tab（在上方独立渲染）
    // 取代「首尾帧」，所以这里不再插入 frames Tab。
    // grid 模式：frames Tab 显示「分镜关键帧」（grid2v / keyframe2v 共用）。
    if (!isMultiref) {
      const _framesTabLabel = isGrid ? '分镜关键帧' : '首尾帧';
      tabs.push({ key: 'frames', label: _framesTabLabel, count: shotCount,
        content: renderFramesTabWithIteration(data.shots, ctx, frameSwitcher, null, data.adaptive_snapshots || {}) });
    }
    tabs.push({ key: 'videos', label: '分镜视频', count: shotCount,
      content: renderVideosTabWithIteration(data.shots, ctx, videoSwitcher, null, data.adaptive_snapshots || {}) });
  }

  const hasShotVideos = data.shots && Object.values(data.shots).some(s => s.video || (s.video_candidates && s.video_candidates.length));
  const hasVideo = data.final_video || data.final_video_report || hasShotVideos;
  if (hasVideo) {
    let vc = '';
    if (data.script) {
      vc += _renderFinalTabScriptBlock(data);
    }
    if (data.final_video) {
      vc += `<div class="artifact-section">
        <div class="artifact-title">最终视频</div>
        <div class="video-box">
          <video controls src="/media/${data.final_video}" style="width:100%;max-height:500px"></video>
        </div>
        ${ctx.taskId && !ctx.viewOnly ? `<div style="margin-top:8px">
          <button class="regen-btn" data-regen-key="${ctx.subName}__final_video" onclick="regenFinalVideo('${ctx.taskId}','${ctx.subName}')">重新拼接最终视频</button>
        </div>` : ''}
      </div>`;
    } else if (hasShotVideos && ctx.taskId) {
      vc += `<div class="artifact-section">
        <div class="artifact-title">最终视频</div>
        <div style="color:var(--text-2);font-size:13px;margin-bottom:10px">最终视频尚未生成或已失效${!ctx.viewOnly ? '，可根据当前各 Shot 视频重新拼接' : ''}。</div>
        ${!ctx.viewOnly ? `<button class="regen-btn" data-regen-key="${ctx.subName}__final_video" onclick="regenFinalVideo('${ctx.taskId}','${ctx.subName}')">拼接最终视频</button>` : ''}
      </div>`;
    }
    if (data.final_video_report) vc += renderFinalVideoReport(data.final_video_report);
    tabs.push({ key: 'final', label: '最终视频', content: vc });
  }

  if (data.final_report) {
    const analyticsHtml = (typeof renderReportAnalytics === 'function') ? renderReportAnalytics(data.final_report, data._media_prefix || '') : '';
    const reportToggleId = 'ra-toggle-' + (subName || 'q').replace(/[^a-zA-Z0-9_]/g, '_');
    const reportContent = `
      ${analyticsHtml}
      <div style="margin-top:20px;border-top:1px solid var(--border);padding-top:16px">
        <div style="cursor:pointer;font-size:14px;font-weight:600;color:var(--text-1);user-select:none;display:flex;align-items:center;gap:6px" onclick="togglePanel('${reportToggleId}',this)">
          <span style="display:inline-block;width:3px;height:14px;background:var(--blue);border-radius:2px"></span>
          原始 JSON 数据
          <span id="${reportToggleId}-caret" style="font-size:10px;color:var(--text-2)">▾</span>
        </div>
        <div id="${reportToggleId}" style="margin-top:10px">${renderJsonTree(data.final_report)}</div>
      </div>`;
    tabs.push({ key: 'report', label: '📊 报告分析', content: reportContent });
  }
  if (data.adaptive_log && data.adaptive_log.length) {
    let adaptiveContent = renderAdaptiveLog(data.adaptive_log, data, data.adaptive_snapshots);
    if (data.pair_check_results && data.pair_check_results.length) {
      adaptiveContent += renderPairCheckHistory(data.pair_check_results);
    }
    if (data.coherence_results && data.coherence_results.length) {
      adaptiveContent += renderCoherenceHistory(data.coherence_results);
    }
    adaptiveContent += _buildAdaptiveTimelines(data, customCfg || taskCfg);
    tabs.push({ key: 'adaptive', label: 'AutoJudger 迭代', content: adaptiveContent });
  }

  if (ctx.taskId && !ctx.isAutoJudger) {
    const mjTabId = 'mj-' + (subName || 'q').replace(/[^a-zA-Z0-9_]/g, '_');
    const mjContent = `<div class="artifact-section" id="${mjTabId}">
      <div class="artifact-title">手动触发 Judge 评分记录</div>
      <div id="${mjTabId}-history" style="margin-top:12px">
        <div style="color:var(--text-2);font-size:13px">加载中…</div>
      </div>
    </div>`;
    tabs.push({ key: 'manual_judge', label: '手动触发Judge记录', content: mjContent });
    setTimeout(() => loadManualJudgeHistory(ctx.taskId, ctx.subName, mjTabId + '-history'), 0);
  }

  if (ctx.taskId && !ctx.viewOnly) {
    const hasReport = !!data.final_report;
    const cosUploaded = hasReport && data.final_report.cos_uploaded;
    const cosLabel = cosUploaded ? '重新上传对象存储' : '上传对象存储';
    const exportContent = `<div class="artifact-section">
      <div class="artifact-title">报告管理</div>
      <div style="color:var(--text-2);font-size:13px;margin-bottom:10px">
        ${hasReport ? '已存在报告。可重新生成或上传到对象存储。' : '点击「生成报告」扫描本地产物组装 final_report.json。'}
      </div>
      <div style="display:flex;gap:8px;flex-wrap:wrap">
        <button class="regen-btn" onclick="assembleReport('${ctx.taskId}','${ctx.subName}',this)">${hasReport ? '重新生成报告' : '生成报告'}</button>
        <button class="regen-btn" onclick="uploadReportCos('${ctx.taskId}','${ctx.subName}',this)" style="background:var(--blue)">${cosLabel}</button>
      </div>
    </div>`;
    tabs.push({ key: 'export', label: '报告管理', content: exportContent });
  }

  if (ctx.taskId) {
    const logTabId = 'sublog-' + (subName || 'q').replace(/[^a-zA-Z0-9_]/g, '_');
    const logContent = `<div class="artifact-section" id="${logTabId}">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px">
        <div class="artifact-title" style="margin-bottom:0">运行日志</div>
        <button class="btn btn-sm" onclick="refreshSubLog('${ctx.taskId}','${esc(ctx.subName)}','${logTabId}-content')">刷新日志</button>
      </div>
      <div id="${logTabId}-content" class="log-box" style="max-height:500px;overflow-y:auto">加载中...</div>
    </div>`;
    tabs.push({ key: 'sub_log', label: '运行日志', content: logContent });
    setTimeout(() => refreshSubLog(ctx.taskId, ctx.subName, logTabId + '-content'), 0);

    // API 调用历史：解析 {subtask}/api_call.log，按 LLM / 生图 / 生视频 分类展示
    const apiTabId = 'apicalls-' + (subName || 'q').replace(/[^a-zA-Z0-9_]/g, '_');
    const apiContent = `<div class="artifact-section" id="${apiTabId}">
      <div id="${apiTabId}-content">加载中...</div>
    </div>`;
    tabs.push({ key: 'api_calls', label: 'API 调用', content: apiContent });
    setTimeout(() => refreshApiCalls(ctx.taskId, ctx.subName, apiTabId + '-content'), 0);
  }

  if (!tabs.length) return '<div class="empty" style="padding:20px">暂无可用产物</div>';

  // ── 按实际 pipeline 阶段顺序排列 Tab，与进度条一致 ──
  // 产物 Tab 的 push 顺序历史上是 storyboard→camera_tree→characters→key_elements，
  // 与真实流程（角色→关键元素→分镜设计→摄像机树→帧→视频）不符。这里统一按阶段
  // 顺序稳定排序；工具类 Tab（配置 / Judge / 报告 / 日志 / API）排到末尾、保持原相对顺序。
  // 适用于所有生成模式（standard / grid / keyframe / multiref / smartref）。
  const _TAB_PIPELINE_ORDER = {
    script: 0,        // 剧本（输入）
    chars: 1,         // 角色提取
    key_elements: 2,  // 关键元素（multiref / smartref）
    scenes: 2,        // 场景（grid）
    sb: 3,            // 分镜设计
    cam: 4,           // 摄像机树（standard / smartref）
    frames: 5,        // 首尾帧 / 分镜关键帧
    videos: 6,        // 分镜视频
    final: 7,         // 最终视频
  };
  const _tabOrderOf = (k) => (k in _TAB_PIPELINE_ORDER ? _TAB_PIPELINE_ORDER[k] : 100);
  // Array.prototype.sort 在现代浏览器（ES2019+）是稳定排序：同序号的工具类 Tab 保持原顺序。
  tabs.sort((a, b) => _tabOrderOf(a.key) - _tabOrderOf(b.key));

  const preferredKey = (ctx.viewOnly && tabs.find(t => t.key === 'final')) ? 'final'
    : tabs.find(t => t.key === 'script') ? 'script'
    : tabs[0].key;

  // Tab zone classification for color-coded grouping
  const _tabZone = (key) => {
    if (['cfg', 'script', 'sb', 'cam'].includes(key)) return 'tab-zone-design';    // purple — creative design
    if (['chars', 'frames', 'key_elements', 'videos', 'final'].includes(key)) return 'tab-zone-gen'; // orange — generation
    return 'tab-zone-tool'; // light green — tools & analysis
  };

  const tabBar = tabs.map(t =>
    `<button class="artifact-tab ${_tabZone(t.key)}${t.key === preferredKey ? ' active' : ''}" data-tab-key="${t.key}" onclick="switchArtifactTab('${gid}','${t.key}')">${t.label}${t.count ? `<span class="artifact-tab-count">${t.count}</span>` : ''}</button>`
  ).join('');

  const panels = tabs.map(t =>
    `<div class="artifact-tab-panel${t.key === preferredKey ? ' active' : ''}" data-tab-key="${t.key}">${t.content}</div>`
  ).join('');

  return `<div class="artifact-tabs-wrapper" id="${gid}">
    <div class="artifact-tabs">${tabBar}</div>
    ${panels}
  </div>`;
}

function switchArtifactTab(groupId, tabKey) {
  const wrapper = document.getElementById(groupId);
  if (!wrapper) return;
  const targetTab = wrapper.querySelector(`.artifact-tab[data-tab-key="${tabKey}"]`);
  if (!targetTab) return;
  wrapper.querySelectorAll('.artifact-tab').forEach(b => b.classList.toggle('active', b.dataset.tabKey === tabKey));
  wrapper.querySelectorAll('.artifact-tab-panel').forEach(p => p.classList.toggle('active', p.dataset.tabKey === tabKey));
}

function renderRawJson(obj) {
  const jsonStr = JSON.stringify(obj, null, 2);
  const id = 'rawjson-' + Math.random().toString(36).slice(2, 8);
  return `<div class="raw-json-container">
    <button class="copy-btn" onclick="copyRawJson('${id}',this)">复制</button>
    <pre id="${id}">${esc(jsonStr)}</pre>
  </div>`;
}

function copyRawJson(preId, btn) {
  const el = document.getElementById(preId);
  if (!el) return;
  navigator.clipboard.writeText(el.textContent).then(() => {
    btn.textContent = '已复制';
    btn.classList.add('copied');
    setTimeout(() => { btn.textContent = '复制'; btn.classList.remove('copied'); }, 2000);
  });
}

function copyScriptText(elId, btn) {
  const el = document.getElementById(elId);
  if (!el) return;
  navigator.clipboard.writeText(el.textContent).then(() => {
    btn.textContent = '已复制';
    btn.classList.add('copied');
    setTimeout(() => { btn.textContent = '复制'; btn.classList.remove('copied'); }, 2000);
  });
}

function _renderFinalTabScriptBlock(data) {
  const sid = 'fv-script-' + Math.random().toString(36).slice(2, 8);
  const sriList = data.script_reference_images;
  const hasSri = Array.isArray(sriList) && sriList.length > 0;
  let sriHtml = '';
  if (hasSri) {
    sriHtml = `<div style="margin-top:10px">
      <div style="font-size:12px;font-weight:600;color:var(--text-0);margin-bottom:6px;display:flex;align-items:center;gap:6px">
        <span style="display:inline-block;width:3px;height:14px;background:var(--purple,#a371f7);border-radius:2px"></span>
        剧本参考图 (${sriList.length})
      </div>
      <div style="display:flex;gap:8px;overflow-x:auto;padding-bottom:4px">
        ${sriList.map((img, i) => {
          const src = img.preview_url || img.cos_url || '';
          if (!src) return '';
          const label = img.filename || img.id || ('参考图 ' + i);
          return `<div style="flex-shrink:0;text-align:center;max-width:120px">
            <img src="${src}" onclick="openImg(this.src)" style="height:80px;max-width:120px;object-fit:contain;border-radius:5px;border:1px solid var(--border);cursor:pointer;background:var(--bg-0)" title="${esc(label)}">
            <div style="font-size:9px;color:var(--text-2);margin-top:2px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="${esc(label)}">${esc(label)}</div>
          </div>`;
        }).join('')}
      </div>
    </div>`;
  }
  const textId = sid + '-text';
  return `<details class="fv-script-block" style="margin-bottom:14px;border:1px solid var(--border);border-radius:10px;padding:0;background:var(--bg-1)">
    <summary style="cursor:pointer;padding:10px 14px;font-size:13px;font-weight:600;color:var(--text-0);user-select:none;display:flex;align-items:center;gap:8px;list-style:none">
      <span style="font-size:15px">📜</span> 剧本内容
      ${hasSri ? `<span style="font-size:11px;font-weight:400;color:var(--purple,#a371f7)">含 ${sriList.length} 张参考图</span>` : ''}
      <button class="btn btn-sm copy-btn" style="font-size:10px;padding:1px 8px;margin-left:auto" onclick="event.preventDefault();event.stopPropagation();copyScriptText('${textId}',this)">复制剧本</button>
      <span style="font-size:10px;color:var(--text-2)">▾</span>
    </summary>
    <div style="padding:0 14px 12px 14px">
      ${sriHtml}
      <div id="${textId}" style="margin-top:${hasSri ? '10' : '0'}px;max-height:300px;overflow-y:auto;padding:10px 12px;background:var(--bg-0);border:1px solid var(--border);border-radius:6px;font-size:12px;line-height:1.7;color:var(--text-1);white-space:pre-wrap;word-break:break-word">${esc(data.script)}</div>
    </div>
  </details>`;
}

function renderCharCard(c, portraits, ctx) {
  const key = Object.keys(portraits).find(k => k.includes(c.identifier_in_scene)) || '';
  const imgs = portraits[key] || {};
  const viewLabels = { front: '正面', side: '侧面', back: '背面' };
  const tid = (ctx && ctx.taskId) || '';
  const sname = (ctx && ctx.subName) || '';
  const charName = c.identifier_in_scene;

  let portraitsHtml = '';
  if (Object.keys(imgs).length) {
    const groups = imgs.portrait_groups || [];
    const hasMultiGroups = groups.length > 1;

    if (!hasMultiGroups) {
      // 视图条与场景/关键元素的 viewsHtml 对齐：横向滚动 + 视图标签，缺失视图占位。
      portraitsHtml += `<div class="char-portraits">
        ${['front','side','back'].map(v => imgs[v]
          ? `<div class="portrait-item">
          <img src="/media/${imgs[v]}" title="${esc(charName)} — ${viewLabels[v]}" onclick="openImg(this.src)">
          <div class="p-label">${viewLabels[v]}</div>
        </div>`
          : `<div class="portrait-item">
          <div style="width:120px;height:120px;background:var(--bg-1);border:1px dashed var(--border);border-radius:4px;display:flex;align-items:center;justify-content:center;color:var(--text-3);font-size:11px">未生成</div>
          <div class="p-label" style="color:var(--text-3)">${viewLabels[v]}</div>
        </div>`).join('')}
      </div>`;
    }

    if (hasMultiGroups) {
      const isAuto = ctx && ctx.isAutoJudger;
      const selIdx = imgs.group_selected_idx;
      const judgerBestIdx = _getJudgerBestIdx(imgs.judge_results, 'portrait');
      const judgerPending = isAuto && judgerBestIdx < 0;
const _charNoSelect = (isAuto && !(ctx && ctx.isAutoFinished)) || (ctx && ctx.viewOnly);
      portraitsHtml += `<div class="shot-cands" style="margin-top:12px">
        <div class="shot-cands-title">三视图候选组（${groups.length} 组）${judgerPending ? '— <span style="color:var(--yellow);font-size:12px">⏳ Judger 自动选择中...</span>' : isAuto ? '— <span style="color:var(--green)">Judger 自动选择</span>' : _charNoSelect ? '' : '— 点击选择整组'}</div>
        <div style="display:flex;flex-direction:column;gap:10px">
          ${groups.map(g => {
            const isSel = selIdx === g.idx;
            const isJudgerPick = isAuto && judgerBestIdx === g.idx;
            const border = isJudgerPick
              ? 'border:2px solid var(--green);box-shadow:0 0 0 3px rgba(63,185,80,.35)'
              : isSel
                ? 'border:2px solid var(--green);box-shadow:0 0 0 2px rgba(63,185,80,.25)'
                : 'border:2px solid var(--border)';
            const cursor = _charNoSelect ? 'cursor:default' : 'cursor:pointer';
            const onclick = _charNoSelect ? '' : `onclick="selectCharPortrait('${tid}','${sname}','${esc(charName)}',${g.idx})"`;
            return `<div style="${cursor};border-radius:10px;${border};padding:8px;position:relative;background:var(--bg-2);transition:border .15s"
                        ${onclick} title="${isAuto ? 'Judger 自动选择' : _charNoSelect ? '' : '选择整组 #' + g.idx}">
              ${isJudgerPick ? '<div style="position:absolute;top:8px;right:8px;display:flex;align-items:center;gap:4px;z-index:1"><span style="width:24px;height:24px;border-radius:50%;background:var(--green);color:#fff;font-size:13px;display:flex;align-items:center;justify-content:center">✓</span><span style="font-size:10px;font-weight:600;color:var(--green);background:rgba(63,185,80,.12);padding:2px 6px;border-radius:4px">Judger 选中</span></div>' : isSel && !isAuto ? '<div style="position:absolute;top:8px;right:8px;width:24px;height:24px;border-radius:50%;background:var(--green);color:#fff;font-size:13px;display:flex;align-items:center;justify-content:center;z-index:1">✓</div>' : ''}
              <div style="font-size:12px;color:var(--text-2);margin-bottom:6px;font-weight:600">组 #${g.idx}${_renderCandScoreBadge(_getCandidateScore(imgs.judge_results, 'portrait', g.idx))}${isJudgerPick ? ' <span style="color:var(--green)">(Judger 选中)</span>' : judgerPending ? ' <span style="color:var(--yellow);font-weight:400;font-size:11px">⏳ Judger 自动选择中...</span>' : isSel ? ' <span style="color:var(--green)">(已选)</span>' : ''}</div>
              <div style="display:flex;gap:8px;flex-wrap:wrap">
                ${['front','side','back'].map(v => g[v] ? `<div style="text-align:center">
                  <img src="/media/${g[v]}" style="max-height:120px;max-width:160px;border-radius:6px;background:#111" onclick="event.stopPropagation();openImg('/media/${g[v]}')">
                  <div style="font-size:11px;color:var(--text-2);margin-top:2px">${viewLabels[v]}</div>
                </div>` : '').join('')}
              </div>
            </div>`;
          }).join('')}
        </div>
      </div>`;
    }
  }

  let judgeHtml = '';
  if (imgs.judge_results) {
    judgeHtml = renderInlineJudgeSection(imgs.judge_results, 'portrait');
  }

  const charDirName = imgs._char_dir_name || key;
  const charEditHistory = imgs.edit_history || [];
  const charAppliedVersions = imgs.edit_applied_versions || {};

  let genBannerHtml = '';
  const _cGenTargets = charEditHistory.filter(e => e.status === 'generating');
  if (_cGenTargets.length) {
    genBannerHtml = `<div class="edit-gen-banner"><div class="spinner-sm"></div> 肖像版本更新中…</div>`;
  }

  const _ppPrompt = (imgs.portrait_prompt && imgs.portrait_prompt.text_prompt) || '';
  const charDataForDialog = {
    static_features: c.static_features || '',
    dynamic_features: c.dynamic_features || '',
    _portraits: imgs,
    current_text_prompt: imgs.current_text_prompt || _ppPrompt,
    current_style: imgs.current_style || '',
  };
  let editBtnHtml = '';
  if (tid && !ctx?.isAutoJudger && !ctx?.viewOnly) {
    editBtnHtml = `<button class="regen-btn" style="border-color:var(--purple);color:var(--purple)" onclick="openCharacterEditDialog('${tid}','${sname}','${esc(charDirName)}',JSON.parse(decodeURIComponent('${encodeURIComponent(JSON.stringify(charDataForDialog))}')))">✏️ 自由编辑</button>`;
  }

  const editHistoryHtml = (typeof renderCharEditHistoryPanel === 'function')
    ? renderCharEditHistoryPanel(charEditHistory, charDirName, tid, sname, ctx, charAppliedVersions)
    : '';

  // 头部徽章 + 标题：与场景/关键元素卡片 (_renderOne) 的徽章行对齐。
  // 角色用蓝色 type 徽章区别于场景(紫)/道具(橙)。
  const typeBadge = `<span style="font-size:10px;background:var(--blue,#58a6ff);color:#fff;padding:1px 6px;border-radius:3px">角色</span>`;
  const invisBadge = c.is_visible === false
    ? `<span style="font-size:10px;background:var(--bg-3,#30363d);color:var(--text-2);padding:1px 6px;border-radius:3px">不可见</span>`
    : '';
  const inheritBadge = c._inherited
    ? `<span style="font-size:10px;background:#13c2c2;color:#fff;padding:1px 6px;border-radius:3px">复用${c._inherit_method === 'regenerate' ? '·重生成' : ''}</span>`
    : '';

  return `<div class="char-card">
    <div style="display:flex;align-items:center;gap:8px;margin-bottom:8px;flex-wrap:wrap">
      ${typeBadge}
      ${invisBadge}
      ${inheritBadge}
      <span class="char-name">${c.idx}. ${esc(charName)}</span>
      ${editBtnHtml ? `<span style="margin-left:auto;display:flex;gap:6px;flex-wrap:wrap">${editBtnHtml}</span>` : ''}
    </div>
    ${c.static_features ? `<div class="char-desc"><strong>外貌/服饰：</strong>${esc(c.static_features)}</div>` : ''}
    ${c.dynamic_features ? `<div class="char-desc"><strong>动作/道具：</strong>${esc(c.dynamic_features)}</div>` : ''}
    ${c.speaker_alias ? `<div class="char-desc"><strong>🪪 代称 (speaker alias)：</strong><span style="font-family:monospace;font-size:11px">${esc(c.speaker_alias)}</span></div>` : ''}
    ${c.voice_style ? `<div class="char-desc" style="margin-bottom:10px"><strong>🎙️ 音色 (voice style)：</strong><span style="font-family:monospace;font-size:11px">${esc(c.voice_style)}</span></div>` : ''}
    ${genBannerHtml}
    ${portraitsHtml}
    ${_renderPortraitRevisionNotice(c, imgs)}
    ${_renderPortraitPromptBlock(imgs)}
    ${judgeHtml}
    ${editHistoryHtml}
  </div>`;
}

// 从 static_features 里抽出「本集修订 / Episode revision」标记之后的正文。
// 返回 '' 表示没有本集修订段。
function _extractEpisodeRevision(staticFeatures) {
  const sf = (staticFeatures || '').toString();
  const m = sf.match(/本集修订|Episode revision/i);
  if (!m) return '';
  // 从标记处起，去掉「标记那一行/括号」(到第一个换行或 】 为止)，留下修订正文
  let rev = sf.slice(m.index).replace(/^[^\n】]*[】\n]?/, '').trim();
  return rev;
}

// 角色「本集修订未进入生图 prompt」的提示。
// 触发条件：static_features 含「本集修订」段，但当前展示的正面生图 prompt
// 文本里**找不到**该修订内容 —— 说明该肖像是复用源集资产（hardlink，未按
// 本集修订重新生图），修订只合并进了描述文本、未进图。
// 内容比对（而非看 _inherit_method）能自动区分：
//   - 沈知意「换月白常服」属持久外貌变化 → 已重生图、prompt 含修订 → 不提示
//   - 陆文渊「天牢闪回血污/临时状态」属不重生类 → prompt 不含修订 → 提示
function _renderPortraitRevisionNotice(c, imgs) {
  const rev = _extractEpisodeRevision(c && c.static_features);
  if (!rev) return '';
  // 取一段有辨识度的子串（去空白后前 12 字）做包含检测
  const probe = rev.replace(/\s+/g, '').slice(0, 12);
  if (!probe) return '';
  const vp = imgs && imgs.portrait_view_prompts && imgs.portrait_view_prompts.front;
  const frontText = (vp && vp.text_prompt)
    || (imgs && imgs.portrait_prompt && imgs.portrait_prompt.text_prompt)
    || '';
  // 没有任何 front prompt 可比对时不强行提示（信息不足）
  if (!frontText) return '';
  if (frontText.replace(/\s+/g, '').includes(probe)) return '';  // 已反映，无需提示

  return `<div style="margin-top:10px;padding:8px 10px;background:rgba(210,153,34,.08);border:1px solid rgba(210,153,34,.35);border-left:3px solid var(--yellow,#d29922);border-radius:4px;font-size:11px;color:var(--text-1);line-height:1.6">
    <div style="font-weight:600;color:var(--yellow,#d29922);margin-bottom:3px">⚠️ 本集修订未进入下方生图 Prompt</div>
    该角色肖像为<b>复用上一集资产</b>（hardlink，未按本集修订重新生图）：本集修订已合并进上方「外貌/服饰」描述，但生图 Prompt 仍是源集那份。
    这是资产继承的预期行为 —— 资产复用推荐器对「脏污/血迹/伤痕/情绪等临时状态、不改变人设外形」的修订默认<b>不重生肖像</b>，相应内容会在分镜/帧阶段按镜头叠加；只有「换装/换发型」等持久外貌变化才会触发重生图。
    <div style="margin-top:4px;color:var(--text-2)">未进图的本集修订：<span style="color:var(--text-1)">${esc(rev.slice(0, 80))}${rev.length > 80 ? '…' : ''}</span></div>
  </div>`;
}

// 角色肖像「生图模型输入 Prompt」折叠块：与 renderKeyElementPromptBlock
// 完全对齐（顶部彩条 + togglePanel + 默认折叠 + 每个视图一个 <details>）。
// 优先用后端给的 portrait_view_prompts（front/side/back 各自的 prompt+参考图），
// 缺失时回退到单一 portrait_prompt（仅正面）。
function _renderPortraitPromptBlock(imgs) {
  const viewLabels = { front: '正面', side: '侧面', back: '背面' };
  const order = ['front', 'side', 'back'];
  let prompts = imgs && imgs.portrait_view_prompts;
  // 回退：老数据只有单一 portrait_prompt（正面）。
  if ((!prompts || typeof prompts !== 'object') && imgs && imgs.portrait_prompt) {
    prompts = { front: imgs.portrait_prompt };
  }
  if (!prompts || typeof prompts !== 'object') return '';

  const views = order.filter(v => prompts[v] && ((prompts[v].text_prompt || '').length || (prompts[v].reference_images || []).length));
  if (!views.length) return '';

  const headId = `pp-${Math.random().toString(36).slice(2, 8)}`;
  let html = `<div style="margin-top:10px;padding-top:10px;border-top:1px solid var(--border)">
    <div style="cursor:pointer;font-size:12px;font-weight:600;color:var(--text-0);user-select:none;display:flex;align-items:center;gap:6px" onclick="togglePanel('${headId}',this)">
      <span style="display:inline-block;width:3px;height:14px;background:#6366f1;border-radius:2px"></span>
      🎨 生图模型输入 Prompt（${views.length} 视图）
      <span id="${headId}-caret" style="font-size:10px;color:var(--text-2)">▾</span>
    </div>
    <div id="${headId}" style="margin-top:8px;display:none">`;
  views.forEach(v => {
    const pp = prompts[v] || {};
    const refs = Array.isArray(pp.reference_images) ? pp.reference_images : [];
    const text = (pp.text_prompt || '').toString();
    html += `<details style="margin-bottom:6px;border:1px solid var(--border);border-radius:6px;overflow:hidden">
      <summary style="cursor:pointer;padding:6px 10px;background:rgba(99,102,241,.06);font-size:12px;font-weight:500;color:var(--text-0);user-select:none;display:flex;align-items:center;gap:6px;flex-wrap:wrap">
        <span style="font-size:10px;font-weight:600;background:#6366f1;color:#fff;padding:1px 6px;border-radius:3px">${esc(viewLabels[v] || v)}</span>
        <span style="font-size:11px;color:var(--text-2);font-weight:400">参考图 ${refs.length} · prompt ${text.length} 字</span>
      </summary>
      <div style="padding:10px">
        ${refs.length ? `
        <div style="margin-bottom:8px">
          <div style="font-size:11px;color:var(--text-2);margin-bottom:4px">参考图片</div>
          <div style="display:flex;flex-wrap:wrap;gap:5px">
            ${refs.map((r, j) => {
              const path = (Array.isArray(r) ? r[0] : r) || '';
              const desc = (Array.isArray(r) && r[1]) ? r[1] : '';
              const imgSrc = path.startsWith('http') ? path : `/media/${path}`;
              return `<div style="position:relative;max-width:64px">
                <img src="${imgSrc}" onclick="openImg(this.src)" style="width:100%;border-radius:3px;border:1px solid var(--border);cursor:pointer" title="${esc(desc.toString())}">
                <div style="position:absolute;top:1px;left:1px;background:rgba(0,0,0,.7);color:#fff;font-size:8px;font-weight:600;padding:1px 3px;border-radius:2px">#${j + 1}</div>
              </div>`;
            }).join('')}
          </div>
        </div>` : ''}
        <div style="font-size:12px;color:var(--text-1);line-height:1.6;white-space:pre-wrap;background:var(--bg-0);border:1px solid var(--border);border-radius:4px;padding:8px;max-height:200px;overflow-y:auto">${esc(text || '(空)')}</div>
      </div>
    </details>`;
  });
  html += `</div></div>`;
  return html;
}

// ── LLM 阶段内容审核自动改写面板（run 级，展示「原始↔过审」对比）──────────
// 与图像/视频审核改写同样式（🛡️ 徽章 + 折叠对比）。LLM 阶段非 per-shot，故作为
// 「分镜设计」区域顶部的 run 级面板，按 LLM 子阶段（角色提取/分镜设计/关键元素抽取）
// 逐条列出。records 来自后端 data.llm_moderation_rewrites。
function renderLlmModerationRewrites(records) {
  if (!Array.isArray(records) || !records.length) return '';
  const items = records.map((r, i) => {
    const passed = !(r && r.passed === false);
    const rounds = r.rounds || 1;
    const stage = (r && r.stage) || 'LLM 阶段';
    const models = Array.isArray(r.rewrite_models) ? r.rewrite_models.filter(Boolean) : [];
    const modelsNote = models.length
      ? ` · 改写模型：${models.map((m, k) => `第${k + 1}轮 ${esc(m)}`).join(' / ')}`
      : '';
    const badge = ` <span title="该阶段输入连续触发内容审核失败，已调用更宽松的模型对其做最小范围改写${passed ? '并过审' : '（仍未过审）'}（共 ${rounds} 轮改写）" style="font-size:10px;color:${passed ? '#f59e0b' : 'var(--red)'};background:${passed ? 'rgba(245,158,11,.12)' : 'rgba(248,81,73,.12)'};padding:1px 5px;border-radius:3px">🛡️ ${passed ? '已改写过审' : '改写后仍未过审'}</span>`;
    const pid = `llm-modrw-${i}`;
    return `<div style="margin-top:8px;padding:8px 10px;background:var(--bg-1);border:1px solid var(--border);border-radius:6px">
      <div style="cursor:pointer;font-size:12px;color:#f59e0b;user-select:none;display:flex;align-items:center;gap:6px;flex-wrap:wrap" onclick="togglePanel('${pid}',this)">
        <span style="font-weight:600;color:var(--text-1)">${esc(stage)}</span>${badge}
        <span style="font-size:10px;color:var(--text-2);font-weight:400">审核改写对比（原始 ↔ ${passed ? '过审' : '最终'}，共 ${rounds} 轮${modelsNote}）</span>
        <span id="${pid}-caret" style="font-size:10px;color:var(--text-2)">▸</span>
      </div>
      <div id="${pid}" style="display:none;margin-top:4px">
        <div style="font-size:11px;color:var(--red);margin-bottom:2px">原始输入（触发内容审核失败）</div>
        <div style="font-size:12px;color:var(--text-2);line-height:1.6;white-space:pre-wrap;word-break:break-word;background:var(--bg-0);border:1px dashed var(--red);border-radius:4px;padding:8px 10px;max-height:240px;overflow-y:auto">${esc(r.original_prompt || '')}</div>
        <div style="font-size:11px;color:${passed ? '#22c55e' : 'var(--text-2)'};margin:6px 0 2px">${passed ? '过审输入（最小改写后，实际下发给模型）' : '最终输入（最小改写后，仍未过审）'}</div>
        <div style="font-size:12px;color:var(--text-1);line-height:1.6;white-space:pre-wrap;word-break:break-word;background:var(--bg-0);border:1px solid ${passed ? '#22c55e' : 'var(--border)'};border-radius:4px;padding:8px 10px;max-height:240px;overflow-y:auto">${esc(r.final_prompt || '')}</div>
      </div>
    </div>`;
  }).join('');
  return `<div class="artifact-section" style="margin-bottom:10px">
    <div class="artifact-title" style="display:flex;align-items:center;gap:6px">🛡️ LLM 阶段审核改写 (${records.length} 次)</div>
    <div style="font-size:11px;color:var(--text-2);margin:2px 0 4px">输入因敏感词触发内容审核失败后，已由更宽松的模型最小改写过审（脚本结构/台词尽量保留）。</div>
    ${items}
  </div>`;
}

// ── 分镜设计（结构化卡片）────────────────────────────────────
function renderStoryboard(storyboard, ctx, llmModerationRewrites) {
  const _modRewritePanel = renderLlmModerationRewrites(llmModerationRewrites);
  // storyboard 缺失（如分镜阶段被审核拦截失败）但有改写记录时，仅展示改写面板。
  if (!storyboard || !storyboard.length) return _modRewritePanel || '';
  const isShortDrama = !!(ctx && ctx._short_drama_mode);
  // 对比阶段产出的首/尾帧 prompt（标准 ff/lf2v 模式才有；grid2v / keyframe2v /
  // multiref2v 这些进阶模式不产首尾帧，ff_desc/lf_desc 为空，自然省略）。
  const _promptBlock = (label, text, dashed) => {
    const t = (text || '').toString().trim();
    if (!t) return '';
    const border = dashed ? '1px dashed var(--border)' : '1px solid var(--border)';
    return `<div style="margin-top:6px">
      <div style="font-size:11px;font-weight:600;color:var(--text-2);margin-bottom:2px">${label}</div>
      <div style="font-size:12px;color:var(--text-1);line-height:1.6;white-space:pre-wrap;background:var(--bg-0);border:${border};border-radius:4px;padding:8px">${esc(t)}</div>
    </div>`;
  };
  return `${_modRewritePanel}<div class="artifact-section">
    <div class="artifact-title">分镜设计 (${storyboard.length} 个镜头)</div>
    <div class="sb-list">${storyboard.map(shot => {
      // 生图基底：标准模式首/尾帧；grid2v/keyframe2v 为各 cut 的 visual_desc。
      let imageBase = _promptBlock('首帧 Prompt', shot.ff_desc) + _promptBlock('尾帧 Prompt', shot.lf_desc);
      if (isShortDrama && Array.isArray(shot.internal_cuts) && shot.internal_cuts.length) {
        imageBase += shot.internal_cuts.map((c, i) => {
          const ci = (c && c.cut_idx != null) ? c.cut_idx : i;
          return _promptBlock(`分镜关键帧 Prompt · Cut ${ci + 1}（生图基底）`, c && c.visual_desc, true);
        }).join('');
      }
      // 生视频基底：motion_desc（仅短剧批量任务模式展示，避免影响存量普通任务）。
      const videoBase = isShortDrama ? _promptBlock(PROMPT_LABELS.priorVideo, shot.motion_desc, true) : '';
      return `
      <div class="sb-card">
        <div class="sb-meta">
          <span class="sb-idx">Shot ${shot.idx}</span>
          <span class="cam-badge">CAM ${shot.cam_idx}</span>
          ${shot.variation_type ? `<span class="var-badge var-${shot.variation_type}">${VAR_LABEL[shot.variation_type] || shot.variation_type}</span>` : ''}
          ${shot.is_last ? `<span class="var-badge" style="background:rgba(248,81,73,.1);color:var(--red)">最后镜头</span>` : ''}
        </div>
        <div class="sb-visual">${esc(shot.visual_desc || '')}</div>
        ${shot.audio_desc ? `<div class="sb-audio">${esc(shot.audio_desc)}</div>` : ''}
        ${imageBase}
        ${videoBase}
      </div>`;
    }).join('')}
    </div>
  </div>`;
}

// ── 摄像机树（可视化树形）────────────────────────────────────
function buildCameraTree(list) {
  const map = {};
  list.forEach(n => { map[n.idx] = { ...n, children: [] }; });
  const roots = [];
  list.forEach(n => {
    if (n.parent_cam_idx == null) roots.push(map[n.idx]);
    else if (map[n.parent_cam_idx]) map[n.parent_cam_idx].children.push(map[n.idx]);
  });
  return roots;
}

function renderCameraNode(node) {
  const shots = (node.active_shot_idxs || []).map(i => `<span class="shot-badge">Shot ${i}</span>`).join(' ');
  const coversNote = node.is_parent_fully_covers_child === false && node.missing_info
    ? `<div class="ct-missing"><span class="ct-label-missing">补充信息</span>${esc(node.missing_info)}</div>` : '';
  return `<div class="ct-node">
    <div class="ct-node-card">
      <div class="ct-node-header">
        <span class="cam-badge">CAM ${node.idx}</span>
        ${shots}
        ${node.parent_cam_idx == null
          ? `<span class="ct-root-label">根节点</span>`
          : `<span style="font-size:11px;color:var(--text-2)">父: CAM ${node.parent_cam_idx} / Shot ${node.parent_shot_idx}</span>`}
      </div>
      ${node.reason ? `<div class="ct-reason">${esc(node.reason)}</div>` : ''}
      ${coversNote}
    </div>
    ${node.children && node.children.length
      ? `<div class="ct-children">${node.children.map(renderCameraNode).join('')}</div>` : ''}
  </div>`;
}

function renderCameraTree(cameraTree) {
  if (!cameraTree || !cameraTree.length) return '';
  const roots = buildCameraTree(cameraTree);
  return `<div class="artifact-section">
    <div class="artifact-title">摄像机树 (${cameraTree.length} 个摄像机)</div>
    <div class="camera-tree">${roots.map(renderCameraNode).join('')}</div>
  </div>`;
}

// ── 关键元素 Tab（multiref2v 模式专用：scenes / props 多视图参考图）──────────
function renderKeyElementsTab(elements, data, ctx) {
  ctx = ctx || {};
  const list = Array.isArray(elements) ? elements : [];
  if (!list.length) {
    return `<div class="artifact-section">
      <div class="artifact-title">关键元素</div>
      <div style="color:var(--text-2);font-size:13px">
        多参考生视频模式（multiref2v）：尚未抽取关键元素，或当前任务正在进行中。<br>
        关键元素由 <code>key_elements_extractor</code> 从剧本+角色清单中提取，
        分为<b>场景（scenes）</b>和<b>关键道具（key_props）</b>两类，每条元素会预生成
        若干视角（front 必含；back/left/right/top/bottom 视剧本需要追加）的参考图，
        作为 refimg2v 的视觉锚点。
      </div>
    </div>`;
  }
  const scenes = list.filter(e => e.type === 'scene');
  const props = list.filter(e => e.type === 'prop');

  const _renderOne = (el) => {
    const views = el.views && el.views.length ? el.views : ['front'];
    const urls = el.image_urls || {};
    const viewsHtml = views.map(v => {
      const u = urls[v];
      if (!u) {
        return `<div style="text-align:center;flex:0 0 auto">
          <div style="width:160px;height:90px;background:var(--bg-1);border:1px dashed var(--border);border-radius:4px;display:flex;align-items:center;justify-content:center;color:var(--text-3);font-size:11px">未生成</div>
          <div style="font-size:10px;color:var(--text-3);margin-top:3px">${esc(v)}</div>
        </div>`;
      }
      // urls[v] 是 working_dir 相对路径（带 ?_v= mtime 防缓存），需要前置 /media/
      // 才能走 web 静态文件路由（参见 character portraits / first_frame 同样的处理）。
      const fullUrl = `/media/${u}`;
      return `<div style="text-align:center;flex:0 0 auto">
        <img src="${fullUrl}" onclick="openImg(this.src)"
             style="width:160px;height:90px;object-fit:cover;border-radius:4px;border:1px solid var(--border);cursor:pointer;background:var(--bg-0)"
             title="${esc(el.name || el.element_id)} — ${esc(v)}">
        <div style="font-size:10px;color:var(--text-2);margin-top:3px">${esc(v)}</div>
      </div>`;
    }).join('');

    const slug = el.slugline ? `<span style="font-family:monospace;font-size:11px;color:var(--text-2);background:var(--bg-1);padding:1px 6px;border-radius:3px;margin-left:6px">${esc(el.slugline)}</span>` : '';
    const typeBadge = el.type === 'scene'
      ? `<span style="font-size:10px;background:var(--purple,#a371f7);color:#fff;padding:1px 6px;border-radius:3px">场景</span>`
      : `<span style="font-size:10px;background:var(--orange,#fb8c00);color:#fff;padding:1px 6px;border-radius:3px">道具</span>`;
    const inheritBadge = el._inherited
      ? `<span style="font-size:10px;background:#13c2c2;color:#fff;padding:1px 6px;border-radius:3px;margin-left:4px">复用</span>`
      : '';
    const desc = el.description ? esc(el.description) : '<span style="color:var(--text-3)">(无描述)</span>';

    return `<div style="border:1px solid var(--border);border-radius:6px;padding:12px;margin-bottom:12px;background:var(--bg-0)">
      <div style="display:flex;align-items:center;gap:8px;margin-bottom:8px;flex-wrap:wrap">
        ${typeBadge}
        ${inheritBadge}
        <span style="font-weight:600;color:var(--text-0)">${esc(el.name || el.element_id || '?')}</span>
        <code style="font-size:11px;color:var(--text-2);background:var(--bg-1);padding:1px 6px;border-radius:3px">${esc(el.element_id || '')}</code>
        ${slug}
      </div>
      <div style="font-size:12px;color:var(--text-1);margin-bottom:10px;white-space:pre-wrap;line-height:1.6">${desc}</div>
      <div style="display:flex;gap:10px;overflow-x:auto;padding-bottom:6px">
        ${viewsHtml}
      </div>
      ${renderKeyElementPromptBlock(el)}
    </div>`;
  };

  // 标题文案按模式自适应：
  //   - multiref：场景 + 道具，称作"关键元素"
  //   - grid（仅场景）：直接称作"场景图"
  const _gridOnly = (data && data._composite_grid_enabled && !data._multiref_enabled);
  const _title = _gridOnly ? `场景图 (${list.length})` : `关键元素 (${list.length})`;
  const _subtitle = _gridOnly
    ? `grid2v / keyframe2v 关键帧的场景锚点：${scenes.length} 个场景`
    : `多参考生视频（multiref2v）的视觉锚点：${scenes.length} 个场景，${props.length} 个道具`;
  let html = `<div class="artifact-section">
    <div class="artifact-title">${_title}
      <span style="font-size:11px;font-weight:400;color:var(--text-2);margin-left:6px">
        ${_subtitle}
      </span>
    </div>`;
  if (scenes.length) {
    html += `<div style="margin-bottom:10px;font-weight:600;color:var(--text-0);display:flex;align-items:center;gap:6px">
      <span style="display:inline-block;width:3px;height:14px;background:var(--purple,#a371f7);border-radius:2px"></span>
      场景（${scenes.length}）
    </div>`;
    html += scenes.map(_renderOne).join('');
  }
  if (props.length) {
    html += `<div style="margin-top:14px;margin-bottom:10px;font-weight:600;color:var(--text-0);display:flex;align-items:center;gap:6px">
      <span style="display:inline-block;width:3px;height:14px;background:var(--orange,#fb8c00);border-radius:2px"></span>
      关键道具（${props.length}）
    </div>`;
    html += props.map(_renderOne).join('');
  }
  html += `</div>`;
  return html;
}

// ── 关键元素 / 场景 的「生图模型输入 Prompt」折叠块 ──────────────────────────
// 数据来自 key_elements_registry.json 里每条元素的 image_prompts 字段：
//   { <view>: { text_prompt: str, reference_images: [relpath, ...] }, ... }
// 由 pipeline._extract_key_elements 在生成每张视图参考图时落盘（front 视图通常
// 无参考图；非 front 视图以 front.png 作为一致性参考；variant 元素的 front
// 会带上锚点继承图）。grid2v / keyframe2v（仅场景）与 multiref2v（场景+道具）
// 共用此块。已存在但本次未重新生成的视图不会有 prompt 记录，相应条目省略。
function renderKeyElementPromptBlock(el) {
  const prompts = (el && el.image_prompts) || null;
  if (!prompts || typeof prompts !== 'object') return '';
  const order = ['front', 'back', 'left', 'right', 'top', 'bottom'];
  const views = Object.keys(prompts)
    .filter(v => prompts[v] && ((prompts[v].text_prompt || '').length || (prompts[v].reference_images || []).length))
    .sort((a, b) => {
      const ia = order.indexOf(a), ib = order.indexOf(b);
      return (ia < 0 ? 99 : ia) - (ib < 0 ? 99 : ib);
    });
  if (!views.length) return '';
  const headId = `kep-${Math.random().toString(36).slice(2, 8)}`;
  let html = `<div style="margin-top:10px;padding-top:10px;border-top:1px solid var(--border)">
    <div style="cursor:pointer;font-size:12px;font-weight:600;color:var(--text-0);user-select:none;display:flex;align-items:center;gap:6px" onclick="togglePanel('${headId}',this)">
      <span style="display:inline-block;width:3px;height:14px;background:#6366f1;border-radius:2px"></span>
      🎨 生图模型输入 Prompt（${views.length} 视图）
      <span id="${headId}-caret" style="font-size:10px;color:var(--text-2)">▾</span>
    </div>
    <div id="${headId}" style="margin-top:8px;display:none">`;
  views.forEach(v => {
    const pp = prompts[v] || {};
    const refs = Array.isArray(pp.reference_images) ? pp.reference_images : [];
    const text = (pp.text_prompt || '').toString();
    html += `<details style="margin-bottom:6px;border:1px solid var(--border);border-radius:6px;overflow:hidden">
      <summary style="cursor:pointer;padding:6px 10px;background:rgba(99,102,241,.06);font-size:12px;font-weight:500;color:var(--text-0);user-select:none;display:flex;align-items:center;gap:6px;flex-wrap:wrap">
        <span style="font-size:10px;font-weight:600;background:#6366f1;color:#fff;padding:1px 6px;border-radius:3px">${esc(v)}</span>
        <span style="font-size:11px;color:var(--text-2);font-weight:400">参考图 ${refs.length} · prompt ${text.length} 字</span>
      </summary>
      <div style="padding:10px">
        ${refs.length ? `
        <div style="margin-bottom:8px">
          <div style="font-size:11px;color:var(--text-2);margin-bottom:4px">参考图片</div>
          <div style="display:flex;flex-wrap:wrap;gap:5px">
            ${refs.map((r, j) => {
              const path = (Array.isArray(r) ? r[0] : r) || '';
              const imgSrc = path.startsWith('http') ? path : `/media/${path}`;
              return `<div style="position:relative;max-width:64px">
                <img src="${imgSrc}" onclick="openImg(this.src)" style="width:100%;border-radius:3px;border:1px solid var(--border);cursor:pointer">
                <div style="position:absolute;top:1px;left:1px;background:rgba(0,0,0,.7);color:#fff;font-size:8px;font-weight:600;padding:1px 3px;border-radius:2px">#${j + 1}</div>
              </div>`;
            }).join('')}
          </div>
        </div>` : ''}
        <div style="font-size:12px;color:var(--text-1);line-height:1.6;white-space:pre-wrap;background:var(--bg-0);border:1px solid var(--border);border-radius:4px;padding:8px;max-height:200px;overflow-y:auto">${esc(text || '(空)')}</div>
      </div>
    </details>`;
  });
  html += `</div></div>`;
  return html;
}

// ── 首尾帧 / 分镜关键帧 Tab（帧图 + prompt + 参考图 + 候选选择 + 重抽）──
function renderFramesTab(shots, ctx) {
  if (!shots) return '';
  ctx = ctx || {};
  const keys = Object.keys(shots).sort((a, b) => parseInt(a) - parseInt(b));
  const tid = ctx.taskId || '';
  const sname = ctx.subName || '';
  // grid 模式下把标题从「首尾帧」改为「分镜关键帧」，让模式语义更清晰
  // （grid2v / keyframe2v 共用此标签）。
  const isGrid = !!ctx._composite_grid_enabled && !ctx._multiref_enabled;
  const _title = isGrid ? '分镜关键帧' : '首尾帧';

  let html = `<div class="artifact-section">
    <div class="artifact-title">${_title} (${keys.length} 个镜头)</div>`;

  for (const k of keys) {
    const s = shots[k];
    const d = s.description || {};
    const requiresLf = d.variation_type === 'large' || d.variation_type === 'medium';
    const shotBodyId = `shot-frame-body-${k}`;

    html += `<div class="shot-card">
      <div class="shot-header shot-header-toggle" onclick="toggleShotBody('${shotBodyId}',this)">
        <div class="sb-meta" style="flex-wrap:wrap;gap:6px;flex:1">
          <span class="shot-toggle-btn" id="${shotBodyId}-caret">▾ 收起</span>
          <span class="sb-idx">Shot ${k}</span>
          ${d.cam_idx !== undefined ? `<span class="cam-badge">CAM ${d.cam_idx}</span>` : ''}
          ${d.variation_type ? `<span class="var-badge var-${d.variation_type}">${VAR_LABEL[d.variation_type] || d.variation_type}</span>` : ''}
          ${s.frame_FAILED ? `<span class="badge badge-error">帧生成失败</span>` : ''}
          ${(s.warnings && s.warnings.length) ? s.warnings.map(w => `<span class="badge" style="background:rgba(227,179,65,.12);color:var(--yellow);font-size:10px;padding:1px 6px;border-radius:3px" title="${esc(w)}">⚠ 跨镜头依赖变更</span>`).join('') : ''}
        </div>
      </div>
      <div class="shot-body" id="${shotBodyId}">`;

    const _fGenTargets = (s.edit_history || []).filter(e => e.status === 'generating' && (e.edit_target === 'first_frame' || e.edit_target === 'last_frame'));
    if (_fGenTargets.length) {
      const _fLabels = _fGenTargets.map(e => e.edit_target === 'first_frame' ? '首帧' : '尾帧').join('、');
      html += `<div class="edit-gen-banner"><div class="spinner-sm"></div> ${_fLabels}版本更新中…</div>`;
    }

    // ── 多宫格合成图（路线 A grid2v / refimg2v 模式）──
    // 路线 B (keyframe2v) 没有合成图（composite_grid.png 不存在），不应展示
    // "宫格合成图" 卡片 —— 只展示下面的 renderGrid2vBlock 关键帧块即可。
    // 注意：keyframe2v 在 panel 生成过程中，shot 的 grid_config 尚未写入
    // shot_description.json，因此 `s.grid2v_strategy === 'auto'` 在生成期会
    // 误为 false。必须同时参考任务级 ctx._multi_panel_strategy 才能在生成期
    // 也正确避免渲染 grid2v 合成图卡片。
    const _shotIsKeyframe2v = s.grid2v_strategy === 'auto' && s.grid2v_meta && s.grid2v_meta.is_keyframe2v;
    const _taskIsKeyframe2v = (ctx && ctx._multi_panel_strategy === 'keyframe2v');
    const _isKeyframe2v = _shotIsKeyframe2v || _taskIsKeyframe2v;
    if (!_isKeyframe2v
        && (s.composite_grid_mode || s.composite_grid || (s.internal_cuts && s.internal_cuts.length >= 2))) {
      html += renderCompositeGridBlock(s, k, ctx);
    }

    // ── grid2v（API 级宫格，多张独立面板）──
    if (s.grid_config_mode || (s.grid2v_panels && s.grid2v_panels.length)) {
      html += renderGrid2vBlock(s, k, ctx);
    } else if (_taskIsKeyframe2v && s.internal_cuts && s.internal_cuts.length >= 2) {
      // keyframe2v 的 N 张关键帧在后续「视频模型对比」阶段才生成（image 阶段不产出
      // panel）。因此关键帧尚未落盘时不再显示"关键帧生成中…"的 spinner（它会一直
      // 转、误导用户以为正在生成），而是与 grid2v 一致——仅展示各 cut 的前序对比
      // Prompt（生图基底）+ 内部节拍详情，供用户审阅。等关键帧真正生成后，会走上面
      // renderGrid2vBlock 分支展示关键帧本体。
      const _cuts = s.internal_cuts;
      const _N = _cuts.length;
      const _isSD = !!(ctx && ctx._short_drama_mode);
      html += `<div style="margin-top:8px;padding:12px;background:rgba(245,158,11,.06);border:1px solid rgba(245,158,11,.3);border-radius:8px">
        <div style="font-size:13px;font-weight:600;color:var(--text-0);margin-bottom:8px;display:flex;align-items:center;gap:8px;flex-wrap:wrap">
          <span style="display:inline-block;width:3px;height:14px;background:#f59e0b;border-radius:2px"></span>
          多关键帧
          <span style="font-size:11px;font-weight:400;color:var(--text-2);background:rgba(245,158,11,.14);padding:2px 6px;border-radius:4px">${_N} 关键帧 · 按时间顺序</span>
          <span style="font-size:10px;font-weight:500;color:#f59e0b;background:rgba(245,158,11,.18);padding:2px 6px;border-radius:4px">keyframe2v · N 张独立关键帧</span>
        </div>`;
      // 前序对比 Prompt（各关键帧生图基底）= 各 cut 的原始 visual_desc（模型无关），
      // 与 renderCompositeGridBlock 的短剧批量任务展示保持一致。
      if (_isSD) {
        const _pid = `kf2v-prior-${k}`;
        const _inner = _cuts.map((c, i) => {
          const ci = (c && c.cut_idx != null) ? c.cut_idx : i;
          const t = (c && c.visual_desc || '').toString().trim();
          if (!t) return '';
          return `<div style="margin-bottom:6px">
            <div style="font-size:11px;color:var(--text-2);margin-bottom:2px">Cut ${ci + 1}</div>
            <div style="font-size:12px;color:var(--text-1);line-height:1.6;white-space:pre-wrap;background:var(--bg-0);border:1px dashed var(--border);border-radius:4px;padding:8px">${esc(t)}</div>
          </div>`;
        }).join('');
        if (_inner) {
          html += `<div style="margin-top:4px">
            <div style="cursor:pointer;font-size:13px;font-weight:600;color:var(--text-0);user-select:none;display:flex;align-items:center;gap:6px" onclick="togglePanel('${_pid}',this)">
              <span style="display:inline-block;width:3px;height:14px;background:var(--blue);border-radius:2px"></span>
              ${PROMPT_LABELS.priorImage}
              <span id="${_pid}-caret" style="font-size:10px;color:var(--text-2)">▾</span>
            </div>
            <div id="${_pid}" style="margin-top:8px;display:none">${_inner}</div>
          </div>`;
        }
      }
      // 内部节拍详情（N cuts）：各关键帧的 visual_desc / 动态 / 音频。
      html += `<details style="margin-top:6px"><summary style="cursor:pointer;font-size:12px;color:var(--text-2);user-select:none">内部节拍详情（${_N} cuts）</summary>
        <div style="margin-top:6px;padding-left:8px;font-size:12px;color:var(--text-1);line-height:1.6">`;
      _cuts.forEach((c, i) => {
        const num = (c.cut_idx != null ? c.cut_idx : i) + 1;
        const v = (c.visual_desc || '').toString();
        const m = (c.motion_desc || '').toString();
        const a = (c.audio_desc || '').toString();
        html += `<div style="margin-bottom:6px;padding:4px 6px;background:rgba(255,255,255,.02);border-left:2px solid #f59e0b;border-radius:2px">
          <div><b>Cut ${num}</b>${v ? ' · ' + _escHtml(v) : ''}</div>
          ${m ? `<div style="color:var(--text-2);font-size:11px;margin-top:2px">动态: ${_escHtml(m)}</div>` : ''}
          ${a ? `<div style="color:var(--text-2);font-size:11px">音频: ${_escHtml(a)}</div>` : ''}
        </div>`;
      });
      html += `</div></details>`;

      // keyframe2v 尚未成功生成关键帧时：若能拿到（含失败态兜底重建的）各 panel
      // 生图 prompt，则渲染逐 panel「编辑并重生成」入口 + 版本历史，使失败也能改
      // prompt 重跑（与成功态 renderGrid2vBlock 内的入口一致）。
      const _phPanelPrompts = Array.isArray(s.panel_prompts) ? s.panel_prompts : [];
      if (_phPanelPrompts.length) {
        html += renderPanelPromptsBlock(_phPanelPrompts, k, _cuts, ctx);
      }
      if (s.edit_history && s.edit_history.length) {
        const _phAv = s.edit_applied_versions || {};
        const _phTid = (ctx && ctx.taskId) || '';
        const _phSname = (ctx && ctx.subName) || '';
        const _phGen = s.edit_history
          .filter(e => e.status === 'generating' && (e.edit_target || '').startsWith('panel_'))
          .map(e => e.edit_target.split('_')[1]);
        if (_phGen.length) {
          html += `<div class="edit-gen-banner"><div class="spinner-sm"></div> 关键帧 #${_phGen.join('、#')} 版本更新中…</div>`;
        }
        const _phTargets = [...new Set(
          s.edit_history.filter(e => (e.edit_target || '').startsWith('panel_')).map(e => e.edit_target)
        )].sort((a, b) => (parseInt(a.split('_')[1]) || 0) - (parseInt(b.split('_')[1]) || 0));
        _phTargets.forEach(pt => {
          html += renderEditHistoryPanel(s.edit_history, pt, _phTid, _phSname, parseInt(k), ctx, _phAv);
        });
      }

      html += `</div>`;
    }

    if (!s.composite_grid_mode && !_isKeyframe2v) {
      html += renderFramePromptBlock(s, 'first_frame', '首帧', ctx, k);
      if (requiresLf) {
        html += renderFramePromptBlock(s, 'last_frame', '尾帧', ctx, k);
      }
    }

    const ffCands = s.first_frame_candidates || [];
    const lfCands = (requiresLf && s.last_frame_candidates) ? s.last_frame_candidates : [];
    const hasMultiCands = ffCands.length > 1 || lfCands.length > 1;

    // keyframe2v 模式下：first_frame.png 只是 panel_0 的兼容拷贝（pipeline 内部
    // 用作下游"first_frame"路径检查），它**不是**用户语义上的"首帧"，应不展示。
    if (!hasMultiCands && (s.first_frame || (requiresLf && s.last_frame)) && !s.composite_grid_mode && !_isKeyframe2v) {
      html += `<div style="margin-top:12px;padding-top:12px;border-top:1px solid var(--border)">
        <div style="font-size:13px;font-weight:600;color:var(--text-0);margin-bottom:8px;display:flex;align-items:center;gap:6px">
          <span style="display:inline-block;width:3px;height:14px;background:var(--green);border-radius:2px"></span>
          生成结果
        </div>
        <div class="shot-frames">`;
      if (s.first_frame) {
        html += `<div class="frame-box">
          <img src="/media/${s.first_frame}" onclick="openImg(this.src)" title="点击放大">
          <div class="frame-label">首帧</div>
        </div>`;
      }
      if (requiresLf && s.last_frame) {
        html += `<div class="frame-box">
          <img src="/media/${s.last_frame}" onclick="openImg(this.src)" title="点击放大">
          <div class="frame-label">尾帧</div>
        </div>`;
      }
      html += `</div></div>`;
    }

    const isAuto = ctx && ctx.isAutoJudger;
    const frameJudgerBestIdx = _getJudgerBestIdx(s.judge_results, 'frame');
    // keyframe2v 没有"首帧候选"概念；first_frame_candidates/last_frame_candidates
    // 都不应在 keyframe2v 模式下展示。
    const frameCandidateSections = (s.composite_grid_mode || _isKeyframe2v)
      ? []
      : [['首帧候选', 'first_frame_candidates', 'first_frame']];
    if (requiresLf && !s.composite_grid_mode && !_isKeyframe2v) frameCandidateSections.push(['尾帧候选', 'last_frame_candidates', 'last_frame']);
    for (const [cLabel, cKey, frameType] of frameCandidateSections) {
      if (s[cKey] && s[cKey].length > 1) {
        const ftJudge = s.judge_results && (s.judge_results[frameType + '_judge'] || s.judge_results['frame_pair_judge']);
        const ftBestIdx = ftJudge ? ftJudge.best_candidate_index : -1;
        const ftPending = isAuto && ftBestIdx < 0;
const _fNoSelect = (isAuto && !(ctx && ctx.isAutoFinished)) || (ctx && ctx.viewOnly);
        html += `<div class="shot-cands">
          <div class="shot-cands-title">${cLabel}（${s[cKey].length} 张）${ftPending ? '— <span style="color:var(--yellow);font-size:12px">⏳ Judger 自动选择中...</span>' : isAuto ? '— <span style="color:var(--green)">Judger 自动选择</span>' : _fNoSelect ? '' : '— 点击选择'}</div>
          <div class="cands-grid">${s[cKey].map((img, i) => {
            const isJudgerPick = isAuto && ftBestIdx === i;
            const sel = isJudgerPick ? ' selected judger-pick' : (s[frameType + '_selected_idx'] === i ? ' selected' : '');
            const onclick = _fNoSelect ? '' : `onclick="selectCandidate('${tid}','${sname}',${k},'frame','${frameType}',${i})"`;
            const _ftScoreObj = ftJudge && ftJudge.scores ? ftJudge.scores.find(sc => sc.candidate_index === i) : null;
            const _ftScoreHtml = _ftScoreObj ? _renderCandScoreBadge(_ftScoreObj) : '';
            return `<div class="cand-box${sel}" ${onclick} title="${isAuto ? (isJudgerPick ? 'Judger 选中' : ftPending ? 'Judger 自动选择中...' : '') : _fNoSelect ? '' : '单击选择'}" style="${_fNoSelect ? 'cursor:default' : ''}${isJudgerPick ? ';box-shadow:0 0 0 3px rgba(63,185,80,.35)' : ''}">
              <div class="cand-select">${isJudgerPick ? '✓' : '✓'}</div>
              ${isJudgerPick ? '<div style="position:absolute;top:2px;left:2px;font-size:9px;font-weight:600;color:var(--green);background:rgba(63,185,80,.15);padding:1px 4px;border-radius:3px;z-index:1">Judger</div>' : ftPending ? '<div style="position:absolute;top:2px;left:2px;font-size:9px;font-weight:500;color:var(--yellow);background:rgba(210,153,34,.12);padding:1px 4px;border-radius:3px;z-index:1">⏳ 选择中...</div>' : ''}
              <div class="cand-zoom" onclick="event.stopPropagation();openImg('/media/${img}')" title="放大查看">🔍</div>
              <img src="/media/${img}">
              <div class="cand-label">#${i}${_ftScoreHtml}</div>
            </div>`;
          }).join('')}
          </div>
        </div>`;
      }
    }

    if (s.judge_results) {
      const frameJudges = {};
      for (const ft of ['first_frame', 'last_frame']) {
        if (s.judge_results[ft + '_judge']) frameJudges[ft] = s.judge_results[ft + '_judge'];
      }
      if (Object.keys(frameJudges).length) {
        html += renderInlineJudgeSection(frameJudges, 'frame');
      }
    }

    if (s.edit_history && s.edit_history.length && !_isKeyframe2v) {
      const av = s.edit_applied_versions || {};
      html += renderEditHistoryPanel(s.edit_history, 'first_frame', tid, sname, parseInt(k), ctx, av);
      if (requiresLf) {
        html += renderEditHistoryPanel(s.edit_history, 'last_frame', tid, sname, parseInt(k), ctx, av);
      }
    }

    html += `</div></div>`;
  }

  html += `</div>`;
  return html;
}

function renderCompositeGridBlock(shotData, shotIdx, ctx) {
  const isShortDrama = !!(ctx && ctx._short_drama_mode);
  const cuts = Array.isArray(shotData.internal_cuts) ? shotData.internal_cuts : [];
  const meta = shotData.composite_grid_meta || {};
  const composite = shotData.composite_grid;
  const panels = Array.isArray(shotData.grid_panels) ? shotData.grid_panels : [];

  const rows = meta.grid_rows || '';
  const cols = meta.grid_cols || '';
  const ratio = meta.cell_aspect_ratio || '';
  const dimsLabel = (rows && cols)
    ? `${rows}×${cols}${ratio ? ` · 单元格 ${ratio}` : ''}`
    : '';

  let html = `<div style="margin-top:8px;padding:12px;background:rgba(99,102,241,.06);border:1px solid rgba(99,102,241,.25);border-radius:8px">
    <div style="font-size:13px;font-weight:600;color:var(--text-0);margin-bottom:8px;display:flex;align-items:center;gap:8px;flex-wrap:wrap">
      <span style="display:inline-block;width:3px;height:14px;background:#6366f1;border-radius:2px"></span>
      宫格合成图
      <span style="font-size:11px;font-weight:400;color:var(--text-2);background:rgba(99,102,241,.12);padding:2px 6px;border-radius:4px">${cuts.length || panels.length} cuts${dimsLabel ? ' · ' + dimsLabel : ''}</span>
      <span style="font-size:10px;font-weight:500;color:#6366f1;background:rgba(99,102,241,.18);padding:2px 6px;border-radius:4px">grid2v · 单张合成图</span>
    </div>`;

  if (composite) {
    html += `<div style="margin-bottom:10px">
      <img src="/media/${composite}" onclick="openImg(this.src)"
           style="max-width:100%;border-radius:6px;border:1px solid var(--border);cursor:zoom-in;display:block"
           title="点击放大合成图">
    </div>`;
  }

  // grid2v 不展示切片小图：合成图本身已经把所有 cut 排在一张大图里，
  // 单独再列一遍切片是冗余信息，且容易误导用户以为切片是独立资产。
  // 切片文件 (grid_panels/panel_*.png) 仍然存在于磁盘并供下游视频生成使用，
  // 仅是前端不展示。

  // 短剧批量任务模式：展示「前序对比 Prompt（各 cut 生图基底）」，与下方改写后合成图
  // prompt 形成血缘对比。前序对比 = 各 cut 的原始 visual_desc（模型无关）。
  if (isShortDrama && cuts.length) {
    const pid = `cgp-prior-${shotIdx}`;
    const inner = cuts.map((c, i) => {
      const ci = (c && c.cut_idx != null) ? c.cut_idx : i;
      const t = (c && c.visual_desc || '').toString().trim();
      if (!t) return '';
      return `<div style="margin-bottom:6px">
        <div style="font-size:11px;color:var(--text-2);margin-bottom:2px">Cut ${ci + 1}</div>
        <div style="font-size:12px;color:var(--text-1);line-height:1.6;white-space:pre-wrap;background:var(--bg-0);border:1px dashed var(--border);border-radius:4px;padding:8px">${esc(t)}</div>
      </div>`;
    }).join('');
    if (inner) {
      html += `<div style="margin-top:10px;padding-top:10px;border-top:1px solid var(--border)">
        <div style="cursor:pointer;font-size:13px;font-weight:600;color:var(--text-0);user-select:none;display:flex;align-items:center;gap:6px" onclick="togglePanel('${pid}',this)">
          <span style="display:inline-block;width:3px;height:14px;background:var(--blue);border-radius:2px"></span>
          ${PROMPT_LABELS.priorImage}
          <span id="${pid}-caret" style="font-size:10px;color:var(--text-2)">▾</span>
        </div>
        <div id="${pid}" style="margin-top:8px;display:none">${inner}</div>
      </div>`;
    }
  }

  // 合成图生成 prompt（image-gen 阶段实际下发的文本 + 参考图集合）
  // grid2v：允许编辑最终 prompt 并直接重生成整张合成图（对齐 ff/lf2v）。
  const _cgNoEdit = (ctx && ctx.isAutoJudger) || (ctx && ctx.viewOnly);
  const _cgEditCtx = (ctx && ctx.taskId && !_cgNoEdit)
    ? { tid: ctx.taskId, sname: ctx.subName || '', shotIdx: shotIdx }
    : null;
  html += renderImageGenPromptBlock(
    shotData.composite_grid_prompt,
    isShortDrama ? PROMPT_LABELS.finalImage : '合成图生成 Prompt',
    `cgp-${shotIdx}`,
    _cgEditCtx);

  // grid2v 生成中横幅 + 编辑历史（版本/恢复）
  const _cgGen = (shotData.edit_history || []).some(e => e.status === 'generating' && e.edit_target === 'composite_grid');
  if (_cgGen) {
    html += `<div class="edit-gen-banner"><div class="spinner-sm"></div> 合成图版本更新中…</div>`;
  }
  if (shotData.edit_history && shotData.edit_history.length) {
    const _cgAv = shotData.edit_applied_versions || {};
    html += renderEditHistoryPanel(
      shotData.edit_history, 'composite_grid',
      (ctx && ctx.taskId) || '', (ctx && ctx.subName) || '',
      shotIdx, ctx, _cgAv);
  }

  if (cuts.length) {
    html += `<details style="margin-top:6px"><summary style="cursor:pointer;font-size:12px;color:var(--text-2);user-select:none">内部节拍详情（${cuts.length} cuts）</summary>
      <div style="margin-top:6px;padding-left:8px;font-size:12px;color:var(--text-1);line-height:1.6">`;
    cuts.forEach((c, i) => {
      const num = (c.cut_idx != null ? c.cut_idx : i) + 1;
      const v = (c.visual_desc || '').toString();
      const m = (c.motion_desc || '').toString();
      const a = (c.audio_desc || '').toString();
      html += `<div style="margin-bottom:6px;padding:4px 6px;background:rgba(255,255,255,.02);border-left:2px solid #6366f1;border-radius:2px">
        <div><b>Cut ${num}</b>${v ? ' · ' + _escHtml(v) : ''}</div>
        ${m ? `<div style="color:var(--text-2);font-size:11px;margin-top:2px">动态: ${_escHtml(m)}</div>` : ''}
        ${a ? `<div style="color:var(--text-2);font-size:11px">音频: ${_escHtml(a)}</div>` : ''}
      </div>`;
    });
    html += `</div></details>`;
  }

  html += `</div>`;
  return html;
}

function renderGrid2vBlock(shotData, shotIdx, ctx) {
  const meta = shotData.grid2v_meta || {};
  const panels = Array.isArray(shotData.grid2v_panels) ? shotData.grid2v_panels : [];
  const cuts = Array.isArray(shotData.internal_cuts) ? shotData.internal_cuts : [];
  const strategy = shotData.grid2v_strategy || 'legacy';
  // 路线 B (keyframe2v) 没有 grid 概念：grid_rows / grid_cols 都是 null，
  // 前端按"时间顺序"列示 N 张关键帧，不渲染网格坐标也不强制 grid 排版。
  const isKeyframe2v = !!meta.is_keyframe2v;
  const rows = meta.grid_rows || 0;
  const cols = meta.grid_cols || 0;
  const layoutPrompt = meta.layout_prompt || '';
  const transition = meta.transition_type || '';
  const dimsLabel = isKeyframe2v
    ? `${panels.length} 关键帧 · 按时间顺序`
    : (rows && cols)
      ? `${rows}×${cols}${transition ? ' · ' + _escHtml(transition) : ''}`
      : '';
  const stratLabel = isKeyframe2v
    ? 'keyframe2v · N 张独立关键帧'
    : (strategy === 'auto' ? 'grid2v · 自动 (internal_cuts)' : 'grid2v · 旧路径');
  const sectionTitle = isKeyframe2v ? '多关键帧' : '宫格合成图';

  let html = `<div style="margin-top:8px;padding:12px;background:rgba(245,158,11,.06);border:1px solid rgba(245,158,11,.3);border-radius:8px">
    <div style="font-size:13px;font-weight:600;color:var(--text-0);margin-bottom:8px;display:flex;align-items:center;gap:8px;flex-wrap:wrap">
      <span style="display:inline-block;width:3px;height:14px;background:#f59e0b;border-radius:2px"></span>
      ${sectionTitle}
      ${isKeyframe2v
        ? `<span style="font-size:11px;font-weight:400;color:var(--text-2);background:rgba(245,158,11,.14);padding:2px 6px;border-radius:4px">${panels.length} 关键帧 · 按时间顺序</span>`
        : `<span style="font-size:11px;font-weight:400;color:var(--text-2);background:rgba(245,158,11,.14);padding:2px 6px;border-radius:4px">${panels.length} panels${dimsLabel ? ' · ' + dimsLabel : ''}</span>`}
      <span style="font-size:10px;font-weight:500;color:#f59e0b;background:rgba(245,158,11,.18);padding:2px 6px;border-radius:4px">${stratLabel}</span>
    </div>`;

  if (layoutPrompt && !isKeyframe2v) {
    html += `<div style="margin-bottom:8px;padding:6px 8px;background:rgba(0,0,0,.18);border-radius:4px;font-size:12px;color:var(--text-1);line-height:1.5">
      <b style="color:var(--text-0)">布局描述：</b>${_escHtml(layoutPrompt)}
    </div>`;
  }

  // 排版：route A 仍按 [r,c] 网格排，route B 按时间顺序排成 1 行可滚动
  if (panels.length) {
    if (isKeyframe2v) {
      html += `<div style="display:flex;gap:6px;overflow-x:auto;padding-bottom:4px">`;
    } else {
      const gridCols = cols && cols >= 1 && cols <= 6 ? cols : Math.min(panels.length, 4);
      html += `<div style="display:grid;grid-template-columns:repeat(${gridCols}, 1fr);gap:6px">`;
    }
    panels.forEach((panel, i) => {
      const sIdx = panel.shot_idx != null ? panel.shot_idx : '?';
      const ft = panel.frame_type === 'last' ? '尾帧' : '首帧';
      const fp = panel.frame_path;
      // 路线 A 自动模式：从 internal_cuts 取 visual_desc 作为 hover 提示
      const matchingCut = cuts.find(cut => (cut.cut_idx != null ? cut.cut_idx : -1) === i) || cuts[i];
      const cutVisual = matchingCut && matchingCut.visual_desc ? String(matchingCut.visual_desc).slice(0, 80) : '';
      const titleAttr = (cutVisual || `Shot ${sIdx} ${ft}`).replace(/"/g, '&quot;');
      const cutNum = matchingCut && matchingCut.cut_idx != null ? (matchingCut.cut_idx + 1) : (i + 1);
      let badgeText;
      let coordLabel = '';
      if (isKeyframe2v) {
        badgeText = `Cut ${cutNum}`;
        coordLabel = `Cut ${cutNum}`;
      } else if (strategy === 'auto') {
        const r = panel.grid_row != null ? panel.grid_row : (i / (cols || 1) | 0);
        const c = panel.grid_col != null ? panel.grid_col : (i % (cols || 1));
        badgeText = `#${cutNum} · [${r},${c}]`;
        coordLabel = `${r},${c}`;
      } else {
        const r = panel.grid_row != null ? panel.grid_row : (i / (cols || 1) | 0);
        const c = panel.grid_col != null ? panel.grid_col : (i % (cols || 1));
        badgeText = `[${r},${c}] · S${sIdx}/${panel.frame_type === 'last' ? 'L' : 'F'}`;
        coordLabel = `${r},${c}`;
      }
      html += `<div style="position:relative;border:1px solid var(--border);border-radius:4px;overflow:hidden;background:#000;aspect-ratio:16/9${isKeyframe2v ? ';flex:0 0 200px' : ''}">
        ${fp
          ? `<img src="/media/${fp}" onclick="openImg(this.src)"
                  style="width:100%;height:100%;display:block;cursor:zoom-in;object-fit:cover"
                  title="${titleAttr}">`
          : `<div style="width:100%;height:100%;display:flex;align-items:center;justify-content:center;color:var(--text-2);font-size:11px">缺帧 (${coordLabel})</div>`}
        <div style="position:absolute;top:2px;left:2px;background:rgba(0,0,0,.7);color:#fff;font-size:10px;font-weight:600;padding:1px 5px;border-radius:3px;line-height:1.4">${badgeText}</div>
      </div>`;
    });
    html += `</div>`;
  }

  // keyframe2v 路径：每张 panel 独立的生成 prompt（按 cut_idx 排序展示）
  // 路线 A grid2v 也可能落 panel_*_prompt.json（仅在 panels 是直接生成时；当前
  // pipeline 路径是先生成 composite 再裁剪，所以 panel_prompts 通常为空，那里
  // 走 composite_grid_prompt 展示，详情看 renderCompositeGridBlock）。
  const panelPrompts = Array.isArray(shotData.panel_prompts) ? shotData.panel_prompts : [];
  if (isKeyframe2v && panelPrompts.length) {
    html += renderPanelPromptsBlock(panelPrompts, shotIdx, cuts, ctx);
  }

  // keyframe2v：逐 panel 编辑历史（版本/恢复）+ 生成中横幅
  if (isKeyframe2v && shotData.edit_history && shotData.edit_history.length) {
    const _pAv = shotData.edit_applied_versions || {};
    const _pTid = (ctx && ctx.taskId) || '';
    const _pSname = (ctx && ctx.subName) || '';
    const _genPanels = shotData.edit_history
      .filter(e => e.status === 'generating' && (e.edit_target || '').startsWith('panel_'))
      .map(e => e.edit_target.split('_')[1]);
    if (_genPanels.length) {
      html += `<div class="edit-gen-banner"><div class="spinner-sm"></div> 关键帧 #${_genPanels.join('、#')} 版本更新中…</div>`;
    }
    // 每个有历史的 panel_ target 各渲染一个历史面板
    const _panelTargets = [...new Set(
      shotData.edit_history
        .filter(e => (e.edit_target || '').startsWith('panel_'))
        .map(e => e.edit_target)
    )].sort((a, b) => (parseInt(a.split('_')[1]) || 0) - (parseInt(b.split('_')[1]) || 0));
    _panelTargets.forEach(pt => {
      html += renderEditHistoryPanel(shotData.edit_history, pt, _pTid, _pSname, shotIdx, ctx, _pAv);
    });
  }

  // 路线 A 自动模式：折叠展示 internal_cuts 详情
  if (strategy === 'auto' && cuts.length) {
    html += `<details style="margin-top:8px"><summary style="cursor:pointer;font-size:12px;color:var(--text-2);user-select:none">内部节拍详情（${cuts.length} cuts）</summary>
      <div style="margin-top:6px;padding-left:8px;font-size:12px;color:var(--text-1);line-height:1.6">`;
    cuts.forEach((c, i) => {
      const num = (c.cut_idx != null ? c.cut_idx : i) + 1;
      const v = (c.visual_desc || '').toString();
      const m = (c.motion_desc || '').toString();
      const a = (c.audio_desc || '').toString();
      html += `<div style="margin-bottom:6px;padding:4px 6px;background:rgba(255,255,255,.02);border-left:2px solid #f59e0b;border-radius:2px">
        <div><b>Cut ${num}</b>${v ? ' · ' + _escHtml(v) : ''}</div>
        ${m ? `<div style="color:var(--text-2);font-size:11px;margin-top:2px">动态: ${_escHtml(m)}</div>` : ''}
        ${a ? `<div style="color:var(--text-2);font-size:11px">音频: ${_escHtml(a)}</div>` : ''}
      </div>`;
    });
    html += `</div></details>`;
  }

  html += `</div>`;
  return html;
}

function _escHtml(s) {
  return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}


// ── Image-gen prompt 折叠块（grid2v 合成图 + keyframe2v panels 共用）─────────
// 风格与 renderFramePromptBlock / 视频 prompt 折叠区一致：标题可点击折叠，
// 展开后展示参考图缩略图横排 + Text Prompt 文本（pre-wrap，支持滚动）。
//
// data 形如：
//   { text_prompt: str, reference_images: [path|[path,desc]],
//     scene_anchor_used?: bool, scene_image_path?: str,
//     grid_rows?, grid_cols?, n_cuts? }
function renderImageGenPromptBlock(data, label, idSuffix, editCtx) {
  if (!data) return '';
  const text = (data.text_prompt || '').toString();
  const refs = Array.isArray(data.reference_images) ? data.reference_images : [];
  if (!text && !refs.length) return '';

  const pid = `igp-${idSuffix}-${Math.random().toString(36).slice(2, 6)}`;
  // grid2v：编辑并重生成按钮（对齐 ff/lf2v 自由编辑）。editCtx = {tid, sname, shotIdx}
  let editBtnHtml = '';
  if (editCtx && editCtx.tid && text) {
    const _cgKey = `_cgEditPrompt_${editCtx.shotIdx}`;
    window[_cgKey] = data;
    editBtnHtml = `<button class="btn btn-sm fe-edit-btn" style="margin-left:auto" onclick="event.stopPropagation();openCompositeGridEditDialog('${esc(editCtx.tid)}','${esc(editCtx.sname)}',${editCtx.shotIdx},window['${_cgKey}'])">✏️ 编辑并重生成</button>`;
  }
  const sceneBadge = data.scene_anchor_used
    ? ' <span style="font-size:10px;color:#22c55e;background:rgba(34,197,94,.1);padding:1px 5px;border-radius:3px" title="prompt 顶部已注入 SCENE_ANCHOR_PROMPT_PREFIX，第 1 张参考图 = 场景图">🎬 scene anchored</span>'
    : '';

  let inner = '';
  if (refs.length) {
    const sceneAbs = data.scene_image_path || '';
    inner += `<div style="margin-bottom:10px">
      <div style="font-size:12px;font-weight:500;color:var(--text-2);margin-bottom:6px">参考图片 (${refs.length})</div>
      <div style="display:flex;flex-wrap:wrap;gap:6px">
        ${refs.map((r, i) => {
          const path = (Array.isArray(r) ? r[0] : r) || '';
          const desc = (Array.isArray(r) && r[1]) ? r[1] : '';
          const isScene = sceneAbs && path === sceneAbs;
          const imgSrc = path.startsWith('http') ? path : `/media/${path}`;
          const tagBadge = isScene
            ? '<div style="position:absolute;top:1px;left:1px;background:rgba(34,197,94,.85);color:#fff;font-size:9px;font-weight:600;padding:1px 4px;border-radius:2px">scene</div>'
            : `<div style="position:absolute;top:1px;left:1px;background:rgba(0,0,0,.7);color:#fff;font-size:9px;font-weight:600;padding:1px 4px;border-radius:2px">#${i + 1}</div>`;
          return `<div style="position:relative;max-width:80px">
          <img src="${imgSrc}" onclick="openImg(this.src)" style="width:100%;border-radius:3px;border:1px solid var(--border);cursor:pointer" title="${esc((desc || ('Image ' + (i + 1))).toString())}">
          ${tagBadge}
          <div style="font-size:9px;color:var(--text-2);margin-top:1px;line-height:1.2;overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="${esc((desc || '').toString())}">Image ${i + 1}${isScene ? ' (scene)' : ''}</div>
        </div>`;
        }).join('')}
      </div>
    </div>`;
  }
  if (text) {
    inner += `<div>
      <div style="font-size:12px;font-weight:500;color:var(--text-2);margin-bottom:4px">Text Prompt</div>
      <div style="background:var(--bg-0);border:1px solid var(--border);border-radius:6px;padding:10px;font-size:12px;color:var(--text-1);line-height:1.6;white-space:pre-wrap;max-height:240px;overflow-y:auto">${esc(text)}</div>
    </div>`;
  }

  return `<div style="margin-top:10px;padding-top:10px;border-top:1px solid var(--border)">
    <div style="cursor:pointer;font-size:13px;font-weight:600;color:var(--text-0);user-select:none;display:flex;align-items:center;gap:6px;flex-wrap:wrap" onclick="togglePanel('${pid}',this)">
      <span style="display:inline-block;width:3px;height:14px;background:#6366f1;border-radius:2px"></span>
      ${esc(label)}${sceneBadge}
      <span id="${pid}-caret" style="font-size:10px;color:var(--text-2)">▾</span>
      ${editBtnHtml}
    </div>
    <div id="${pid}" style="margin-top:8px;display:none">${inner}</div>
  </div>`;
}


// ── keyframe2v panel-level prompts（每张 panel 一个折叠块）────────
function renderPanelPromptsBlock(panelPrompts, shotIdx, cuts, ctx) {
  if (!Array.isArray(panelPrompts) || !panelPrompts.length) return '';
  const isShortDrama = !!(ctx && ctx._short_drama_mode);
  // keyframe2v：逐 panel「编辑并重生成」（对齐 ff/lf2v 自由编辑）
  const _ppTid = (ctx && ctx.taskId) || '';
  const _ppSname = (ctx && ctx.subName) || '';
  const _ppNoEdit = (ctx && ctx.isAutoJudger) || (ctx && ctx.viewOnly);
  const cutList = Array.isArray(cuts) ? cuts : [];
  // cut_idx → 原始 visual_desc（前序对比生图基底）
  const priorByCut = {};
  cutList.forEach((c, i) => {
    const ci = (c && c.cut_idx != null) ? c.cut_idx : i;
    priorByCut[ci] = (c && c.visual_desc || '').toString();
  });
  const headId = `pps-${shotIdx}-${Math.random().toString(36).slice(2, 6)}`;
  let html = `<div style="margin-top:10px;padding-top:10px;border-top:1px solid var(--border)">
    <div style="cursor:pointer;font-size:13px;font-weight:600;color:var(--text-0);user-select:none;display:flex;align-items:center;gap:6px" onclick="togglePanel('${headId}',this)">
      <span style="display:inline-block;width:3px;height:14px;background:#6366f1;border-radius:2px"></span>
      关键帧生成 Prompt（${panelPrompts.length}）
      <span id="${headId}-caret" style="font-size:10px;color:var(--text-2)">▾</span>
    </div>
    <div id="${headId}" style="margin-top:8px;display:none">`;
  panelPrompts.forEach((pp, i) => {
    const cutIdx = (pp.cut_idx != null ? pp.cut_idx : i);
    const cutNum = cutIdx + 1;
    let ppEditBtn = '';
    if (_ppTid && !_ppNoEdit && (pp.text_prompt || '')) {
      const _ppKey = `_panelEditPrompt_${shotIdx}_${cutIdx}`;
      window[_ppKey] = pp;
      ppEditBtn = `<button class="btn btn-sm fe-edit-btn" style="margin-left:auto" onclick="event.stopPropagation();event.preventDefault();openPanelEditDialog('${esc(_ppTid)}','${esc(_ppSname)}',${shotIdx},${cutIdx},window['${_ppKey}'])">✏️ 编辑并重生成</button>`;
    }
    html += `<details style="margin-bottom:6px;border:1px solid var(--border);border-radius:6px;overflow:hidden">
      <summary style="cursor:pointer;padding:6px 10px;background:rgba(99,102,241,.06);font-size:12px;font-weight:500;color:var(--text-0);user-select:none;display:flex;align-items:center;gap:6px;flex-wrap:wrap">
        <span style="font-size:10px;font-weight:600;background:#6366f1;color:#fff;padding:1px 6px;border-radius:3px">Cut ${cutNum}</span>
        ${pp.scene_anchor_used ? '<span style="font-size:10px;color:#22c55e;background:rgba(34,197,94,.1);padding:1px 5px;border-radius:3px">🎬 scene anchored</span>' : ''}
        <span style="font-size:11px;color:var(--text-2);font-weight:400">参考图 ${(pp.reference_images || []).length} · prompt ${(pp.text_prompt || '').length} 字</span>
        ${ppEditBtn}
      </summary>
      <div style="padding:10px">
        ${(pp.reference_images || []).length ? `
        <div style="margin-bottom:8px">
          <div style="font-size:11px;color:var(--text-2);margin-bottom:4px">参考图片</div>
          <div style="display:flex;flex-wrap:wrap;gap:5px">
            ${(pp.reference_images || []).map((r, j) => {
              const path = (Array.isArray(r) ? r[0] : r) || '';
              const isScene = pp.scene_image_path && path === pp.scene_image_path;
              const imgSrc = path.startsWith('http') ? path : `/media/${path}`;
              return `<div style="position:relative;max-width:64px">
                <img src="${imgSrc}" onclick="openImg(this.src)" style="width:100%;border-radius:3px;border:1px solid var(--border);cursor:pointer">
                ${isScene
                  ? '<div style="position:absolute;top:1px;left:1px;background:rgba(34,197,94,.85);color:#fff;font-size:8px;font-weight:600;padding:1px 3px;border-radius:2px">scene</div>'
                  : `<div style="position:absolute;top:1px;left:1px;background:rgba(0,0,0,.7);color:#fff;font-size:8px;font-weight:600;padding:1px 3px;border-radius:2px">#${j + 1}</div>`}
              </div>`;
            }).join('')}
          </div>
        </div>` : ''}
        ${(isShortDrama && (priorByCut[cutIdx] || '').trim()) ? `
        <div style="margin-bottom:8px">
          <div style="font-size:11px;font-weight:600;color:var(--text-2);margin-bottom:2px">${PROMPT_LABELS.priorImage}</div>
          <div style="font-size:12px;color:var(--text-2);line-height:1.6;white-space:pre-wrap;background:var(--bg-0);border:1px dashed var(--border);border-radius:4px;padding:8px;max-height:180px;overflow-y:auto">${esc(priorByCut[cutIdx])}</div>
        </div>
        <div style="font-size:11px;font-weight:600;color:var(--text-2);margin-bottom:2px">${PROMPT_LABELS.finalImage}</div>` : ''}
        <div style="font-size:12px;color:var(--text-1);line-height:1.6;white-space:pre-wrap;background:var(--bg-0);border:1px solid var(--border);border-radius:4px;padding:8px;max-height:180px;overflow-y:auto">${esc(pp.text_prompt || '(空)')}</div>
      </div>
    </details>`;
  });
  html += `</div></div>`;
  return html;
}

function renderFramePromptBlock(shotData, frameType, label, ctx, shotIdx) {
  const prompt = shotData[frameType + '_prompt'] || {};
  const refs = prompt.reference_images || [];
  const text = prompt.text_prompt || '';
  // 改写前 = shot_description 的 ff_desc/lf_desc（LLM 对比阶段产出、模型无关的原始
  // 帧描述）；改写后 = reference_image_selector 重写并实际下发给图像模型的 text_prompt。
  const origDesc = ((shotData.description || {})[frameType === 'first_frame' ? 'ff_desc' : 'lf_desc'] || '').toString();
  if (!text && !refs.length && !origDesc) return '';
  const promptChanged = !!(origDesc && text && origDesc.trim() !== text.trim());

  const tid = (ctx && ctx.taskId) || '';
  const sname = (ctx && ctx.subName) || '';
  const isAuto = ctx && ctx.isAutoJudger;

  const pid = `fp-${frameType}-${Math.random().toString(36).slice(2, 8)}`;
  const refCap = (ctx && typeof ctx._image_ref_cap === 'number') ? ctx._image_ref_cap : null;
  const capExceeded = refCap !== null && refs.length > refCap;
  let inner = '';
  if (refs.length) {
    const capNote = capExceeded
      ? `<span style="color:var(--yellow);font-weight:400">（模型上限 ${refCap} 张，仅前 ${refCap} 张生效）</span>`
      : '';
    inner += `<div style="margin-bottom:10px">
      <div style="font-size:12px;font-weight:500;color:var(--text-2);margin-bottom:6px">参考图片 (${refs.length})${capNote}</div>
      <div style="display:flex;flex-wrap:wrap;gap:6px">
        ${refs.map((r, i) => {
          const imgSrc = r[0].startsWith('http') ? r[0] : `/media/${r[0]}`;
          const dropped = capExceeded && i >= refCap;
          const imgStyle = dropped ? 'width:100%;border-radius:3px;border:1px solid var(--border);cursor:pointer;opacity:.35;filter:grayscale(1)' : 'width:100%;border-radius:3px;border:1px solid var(--border);cursor:pointer';
          const labelText = dropped ? `Image ${i} · 未生效` : `Image ${i}`;
          const labelColor = dropped ? 'var(--yellow)' : 'var(--text-2)';
          return `<div style="max-width:72px">
          <img src="${imgSrc}" onclick="openImg(this.src)" style="${imgStyle}" title="点击放大">
          <div style="font-size:9px;color:${labelColor};margin-top:1px;line-height:1.2;overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="Image ${i}: ${esc(r[1])}">${labelText}</div>
        </div>`;
        }).join('')}
      </div>
    </div>`;
  }
  // 改写前 Prompt（原始帧描述）。当与改写后一致时给出提示，避免误以为重复。
  if (origDesc) {
    const sameNote = (text && !promptChanged)
      ? ' <span style="font-size:10px;color:var(--text-2);font-weight:400">（与改写后一致）</span>'
      : '';
    inner += `<div style="margin-bottom:8px">
      <div style="font-size:12px;font-weight:500;color:var(--text-2);margin-bottom:4px">${PROMPT_LABELS.priorImage} · ${esc(label)}${sameNote}</div>
      <div style="background:var(--bg-0);border:1px dashed var(--border);border-radius:6px;padding:10px;font-size:12px;color:var(--text-2);line-height:1.6;white-space:pre-wrap;max-height:200px;overflow-y:auto">${esc(origDesc)}</div>
    </div>`;
  }
  if (text) {
    const afterLabel = PROMPT_LABELS.finalImage;
    inner += `<div>
      <div style="font-size:12px;font-weight:500;color:var(--text-2);margin-bottom:4px">${afterLabel}</div>
      <div style="background:var(--bg-0);border:1px solid var(--border);border-radius:6px;padding:10px;font-size:12px;color:var(--text-1);line-height:1.6;white-space:pre-wrap;max-height:200px;overflow-y:auto">${esc(text)}</div>
    </div>`;
  }

  const promptKey = `_fePrompt_${frameType}_${shotIdx}`;
  if (tid && !isAuto) { window[promptKey] = prompt; }
  const _noEdit = isAuto || (ctx && ctx.viewOnly);
  const editBtnHtml = (tid && !_noEdit && (text || refs.length)) ? `<button class="btn btn-sm fe-edit-btn" style="margin-left:auto" onclick="event.stopPropagation();openFrameEditDialog('${esc(tid)}','${esc(sname)}',${shotIdx},'${frameType}',window['${promptKey}'])">✏️ 自由编辑</button>` : '';
  const rewriteBadge = promptChanged
    ? ' <span style="font-size:10px;color:#22c55e;background:rgba(34,197,94,.1);padding:1px 5px;border-radius:3px" title="原始帧描述经 reference_image_selector 重写后再下发图像模型">✍️ 已重写</span>'
    : '';

  return `<div style="margin-top:10px;padding-top:10px;border-top:1px solid var(--border)">
    <div style="cursor:pointer;font-size:13px;font-weight:600;color:var(--text-0);user-select:none;display:flex;align-items:center;gap:6px;flex-wrap:wrap" onclick="togglePanel('${pid}',this)">
      <span style="display:inline-block;width:3px;height:14px;background:var(--blue);border-radius:2px"></span>
      ${label} Prompt${rewriteBadge}
      <span id="${pid}-caret" style="font-size:10px;color:var(--text-2)">▴</span>
      ${editBtnHtml}
    </div>
    <div id="${pid}" style="margin-top:8px">${inner}</div>
  </div>`;
}

// ── 分镜视频 Tab（视频 + 参考帧 + 候选选择 + 重抽）─────────────
function renderVideosTab(shots, ctx) {
  if (!shots) return '';
  ctx = ctx || {};
  const isShortDramaV = !!ctx._short_drama_mode;
  const keys = Object.keys(shots).sort((a, b) => parseInt(a) - parseInt(b));
  const tid = ctx.taskId || '';
  const sname = ctx.subName || '';
  // 高级视频模式（standard / grid / multiref）— 由 ctx._advanced_video_mode 注入
  // multiref 模式跳过帧图阶段，所以 flf2v / ff2v / 大幅变化 / 首尾帧参考块都不展示。
  const advMode = ctx._advanced_video_mode || 'standard';
  // smartref 是 multiref 家族（同样跳过帧图、refimg2v 驱动），视频 Tab 渲染逻辑共用。
  const isSmartref = advMode === 'smartref';
  const isMultiref = (advMode === 'multiref') || isSmartref;
  const isGrid = advMode === 'grid';

  const headerHint = isSmartref
    ? '智能继承生视频（smartref2v）：在多参考基础上按镜头继承关系拓扑生成，并用父片段末帧作为继承参考图'
    : (isMultiref
        ? '多参考生视频（multiref2v）：每个分镜直接 refimg2v，参考集合 = 角色肖像 + 场景图 + 道具图'
        : (isGrid
            ? '多宫格生视频：含 internal_cuts (≥2) 的分镜走宫格合成图 + refimg2v；其它分镜按标准 ff2v / flf2v 流程'
            : 'small 分镜使用首帧 ff2v · medium/large 分镜使用首尾帧 flf2v'));

  let html = `<div class="artifact-section">
    <div class="artifact-title">分镜视频 (${keys.length} 个镜头)</div>
    <div style="font-size:12px;color:var(--text-2);margin-bottom:12px">
      ${headerHint}
    </div>`;

  for (const k of keys) {
    const s = shots[k];
    const d = s.description || {};
    const requiresLf = !isMultiref && (d.variation_type === 'large' || d.variation_type === 'medium');
    const shotBodyId = `shot-video-body-${k}`;

    // multiref 模式下隐藏：variation_type 大幅变化/中等变化标签 + ff2v/flf2v/t2v 标签
    // —— 这些都对应"帧图驱动视频"的旧路径，multiref 走 refimg2v 用关键元素图，
    // 不需要这些 tag 来表达模式分支。
    // grid 模式下：含 internal_cuts 的 shot（s.composite_grid_mode）走 refimg2v，
    // 标准 shot 仍走 ff2v/flf2v；按 shot 单独切换标签。
    const _shotIsGrid = !!(s.composite_grid_mode || s.composite_grid || (s.internal_cuts && s.internal_cuts.length >= 2));
    const _showVarBadge = !isMultiref && !_shotIsGrid && d.variation_type;
    const _showFf2vBadge = !isMultiref && !_shotIsGrid;
    const _showGridBadge = !isMultiref && _shotIsGrid;
    // refimg2v badge 的 tooltip 文案按路线区分：
    //   keyframe2v → "N 张独立关键帧"；grid2v → "宫格合成图切片"。
    //   route 来源：s.grid_video_route（由 video_candidates/index.json 推断）。
    const _gridRoute = s.grid_video_route || 'grid2v';
    const _gridBadgeTitle = _gridRoute === 'keyframe2v'
      ? '多关键帧生视频：refimg2v + N 张独立分镜关键帧（按 image #N 时间顺序）'
      : '多宫格生视频：refimg2v + 宫格合成图切片（每个 cut 一张子图）';

    html += `<div class="shot-card">
      <div class="shot-header shot-header-toggle" onclick="toggleShotBody('${shotBodyId}',this)">
        <div class="sb-meta" style="flex-wrap:wrap;gap:6px;flex:1">
          <span class="shot-toggle-btn" id="${shotBodyId}-caret">▾ 收起</span>
          <span class="sb-idx">Shot ${k}</span>
          ${d.cam_idx !== undefined ? `<span class="cam-badge">CAM ${d.cam_idx}</span>` : ''}
          ${_showVarBadge ? `<span class="var-badge var-${d.variation_type}">${VAR_LABEL[d.variation_type] || d.variation_type}</span>` : ''}
          ${_showFf2vBadge ? `<span class="var-badge" style="background:rgba(88,166,255,.1);color:var(--blue)">${requiresLf ? 'flf2v' : (d.variation_type === 't2v' ? 't2v' : 'ff2v')}</span>` : ''}
          ${_showGridBadge ? `<span class="var-badge" style="background:rgba(163,113,247,.12);color:var(--purple,#a371f7)" title="${esc(_gridBadgeTitle)}">refimg2v</span>` : ''}
          ${isMultiref ? `<span class="var-badge" style="background:rgba(163,113,247,.12);color:var(--purple,#a371f7)" title="多参考生视频：refimg2v + 关键元素参考图集">refimg2v</span>` : ''}
          ${s.adaptive_duration ? `<span class="var-badge" style="background:rgba(210,153,34,.1);color:var(--yellow)" title="LLM 估算 ${s.adaptive_duration.estimated}s → 实际 ${s.adaptive_duration.actual ?? '?'}s">⏱ ${s.adaptive_duration.actual ?? s.adaptive_duration.estimated}s</span>` : ''}
          ${s.video_FAILED ? `<span class="badge badge-error">视频生成失败</span>` : ''}
          ${(s.warnings && s.warnings.length) ? s.warnings.map(w => `<span class="badge" style="background:rgba(227,179,65,.12);color:var(--yellow);font-size:10px;padding:1px 6px;border-radius:3px" title="${esc(w)}">⚠ 跨镜头依赖变更</span>`).join('') : ''}
        </div>
      </div>
      <div class="shot-body" id="${shotBodyId}">`;

    const _vGenEntry = (s.edit_history || []).find(e => e.status === 'generating' && e.edit_target === 'video');
    if (_vGenEntry) {
      html += `<div class="edit-gen-banner"><div class="spinner-sm"></div> 视频版本更新中…</div>`;
    }

    if (!isMultiref && !_shotIsGrid && (s.first_frame || (requiresLf && s.last_frame))) {
      html += `<div style="margin-bottom:10px">
        <div style="font-size:12px;font-weight:500;color:var(--text-2);margin-bottom:6px">参考帧</div>
        <div style="display:flex;gap:12px;flex-wrap:wrap">
          ${s.first_frame ? `<div style="max-width:180px;text-align:center">
            <img src="/media/${s.first_frame}" onclick="openImg(this.src)" style="width:100%;border-radius:6px;border:1px solid var(--border);cursor:pointer">
            <div class="frame-label">首帧</div>
          </div>` : ''}
          ${requiresLf && s.last_frame ? `<div style="max-width:180px;text-align:center">
            <img src="/media/${s.last_frame}" onclick="openImg(this.src)" style="width:100%;border-radius:6px;border:1px solid var(--border);cursor:pointer">
            <div class="frame-label">尾帧</div>
          </div>` : ''}
        </div>
      </div>`;
    }

    // multiref 模式：展示该 shot 实际送给 refimg2v 的参考图集合
    // (角色肖像 + 场景元素图 + 道具元素图)，与 video prompt 顶部的
    // <<<image_n>>> 标记一一对应。
    if (isMultiref && Array.isArray(s.multiref_references) && s.multiref_references.length) {
      const refs = s.multiref_references;
      const kids = Array.isArray(s.key_element_ids) ? s.key_element_ids : [];
      // 把 element_id（如 'Element_Convenience_Store'）映射成 key_elements
      // 列表里对应的中文 name（如 '便利店'），让"引用元素"标签更可读。
      // ctx._key_elements 由 renderArtifacts 在 ctx 中注入（见上方 ctx 构造）。
      const _keMap = {};
      const _keList = (ctx && ctx._key_elements) || [];
      for (const el of _keList) {
        if (el && el.element_id) _keMap[el.element_id] = el.name || el.element_id;
      }
      const kidsLabels = kids.map(id => _keMap[id] || id);
      html += `<div style="margin-bottom:10px">
        <div style="font-size:12px;font-weight:500;color:var(--text-2);margin-bottom:6px;display:flex;align-items:center;gap:8px">
          多参考图（${refs.length} 张，按 <code>&lt;&lt;&lt;image_n&gt;&gt;&gt;</code> 顺序）
          ${kids.length ? `<span style="font-size:10px;color:var(--purple,#a371f7)">引用元素：${kidsLabels.map(esc).join(' · ')}</span>` : ''}
        </div>
        <div style="display:flex;gap:10px;overflow-x:auto;padding-bottom:6px">
          ${refs.map((r, i) => {
            const tag = `<<<image_${i + 1}>>>`;
            const rawLbl = r.label || r.rel || '';
            // 展示用简化文案（仅前端展示，不影响 video prompt 中的英文 label）：
            //   "front portrait of character <林夏>"          → "林夏 (front)"
            //   "scene reference [Element_X] 便利店 / front view" → "便利店 (front)"
            //   "prop reference [Element_Y] 雨伞 / top view"      → "雨伞 (top)"
            const displayLbl = _prettifyMultirefLabel(rawLbl);
            // r.url 来自后端 rel(abs_p) — 是 working_dir 相对路径，需要 /media/ 前缀
            const fullUrl = `/media/${r.url}`;
            return `<div style="flex-shrink:0;text-align:center;max-width:160px">
              <img src="${fullUrl}" onclick="openImg(this.src)"
                   style="width:160px;height:90px;object-fit:cover;border-radius:4px;border:1px solid var(--border);cursor:pointer;background:var(--bg-0)"
                   title="${esc(tag)} — ${esc(rawLbl)}">
              <div style="font-size:10px;color:var(--purple,#a371f7);font-family:monospace;margin-top:3px">${esc(tag)}</div>
              <div style="font-size:10px;color:var(--text-2);overflow:hidden;text-overflow:ellipsis;white-space:nowrap;max-width:160px" title="${esc(rawLbl)}">${esc(displayLbl)}</div>
            </div>`;
          }).join('')}
        </div>
      </div>`;
    }

    // 宫格生视频（grid2v / keyframe2v）：与 multiref 类似展示参考图集
    // - keyframe2v：N 张独立关键帧（panel_<n>.png），按 image #1 → image #N 时间顺序送入 refimg2v
    // - grid2v：    composite_grid 切成 N 张子图后送入 refimg2v，与 keyframe2v 形态一致
    // - 历史单图任务：单张 composite_grid.png 直接送入 refimg2v（仅旧数据兼容）
    // 由 refs.length === 1 + 'grid2v' 路由 判断历史单图形态；其他都按 N 张 image #N 缩略图阵列展示。
    if (!isMultiref && Array.isArray(s.grid_video_references) && s.grid_video_references.length) {
      const refs = s.grid_video_references;
      const route = s.grid_video_route || 'grid2v';
      const isKf = route === 'keyframe2v';
      const isLegacyComposite = !isKf && refs.length === 1;  // 兼容旧任务：单张大宫格图
      const headerLine = isKf
        ? `多关键帧参考（${refs.length} 张，按 <code>image #N</code> 时间顺序送入 refimg2v）`
        : isLegacyComposite
          ? `宫格合成图参考（contact sheet · 单张大图，旧路径）`
          : `宫格切片参考（${refs.length} 张子图，由 composite_grid 切片，按 <code>image #N</code> 时间顺序送入 refimg2v）`;
      // 单张大图给宽一点；N 张缩略图用与 multiref/keyframe2v 一致的 160×90
      const cardW = isLegacyComposite ? 320 : 160;
      const cardH = isLegacyComposite ? 180 : 90;
      html += `<div style="margin-bottom:10px">
        <div style="font-size:12px;font-weight:500;color:var(--text-2);margin-bottom:6px;display:flex;align-items:center;gap:8px">
          ${headerLine}
        </div>
        <div style="display:flex;gap:10px;overflow-x:auto;padding-bottom:6px">
          ${refs.map((r, i) => {
            // tag 优先用后端 label（"Cut N 关键帧" / "Cut N 切片" / "宫格合成图（contact sheet）"），
            // 落空时再回退到 image #N（多帧）/ 宫格合成图（单图）。
            const tag = isLegacyComposite
              ? '宫格合成图'
              : `image #${i + 1}`;
            const lbl = r.label || r.rel || '';
            const fullUrl = `/media/${r.url}`;
            return `<div style="flex-shrink:0;text-align:center;max-width:${cardW + 10}px">
              <img src="${fullUrl}" onclick="openImg(this.src)"
                   style="width:${cardW}px;height:${cardH}px;object-fit:cover;border-radius:4px;border:1px solid var(--border);cursor:pointer;background:var(--bg-0)"
                   title="${esc(tag)} — ${esc(lbl)}">
              <div style="font-size:10px;color:#f59e0b;font-family:monospace;margin-top:3px">${esc(tag)}</div>
              <div style="font-size:10px;color:var(--text-2);overflow:hidden;text-overflow:ellipsis;white-space:nowrap;max-width:${cardW}px" title="${esc(lbl)}">${esc(lbl)}</div>
            </div>`;
          }).join('')}
        </div>
      </div>`;
    }

    const _hasOverride = !!s.video_prompt_override;
    const _finalVP = _hasOverride ? s.video_prompt_override : (s.computed_video_prompt || s.video_prompt || '');
    const _defVP = s.computed_video_prompt || '';
    const _isEdited = _hasOverride && _defVP && s.video_prompt_override !== _defVP;
    const _staleObj = s.motion_desc_stale || null;
    const _motionStale = !!_staleObj;
    const _staleFailed = _staleObj && _staleObj.status === 'failed';

    {
      const isAutoV = ctx && ctx.isAutoJudger;
      const _vNoEdit = isAutoV || (ctx && ctx.viewOnly);
      const videoPromptKey = `_feVidPrompt_${k}`;
      if (tid && !isAutoV) { window[videoPromptKey] = _finalVP; window[videoPromptKey + '_data'] = s; }
      const vidEditBtn = (tid && !_vNoEdit) ? `<button class="btn btn-sm fe-edit-btn" style="flex-shrink:0" onclick="openVideoEditDialog('${esc(tid)}','${esc(sname)}',${k},window['${videoPromptKey}'],window['${videoPromptKey}_data'])">✏️ 编辑视频 Prompt</button>` : '';

      let infoRows = '';
      if (s.adaptive_duration) {
        infoRows += `<div class="shot-desc-row"><span class="shot-desc-label">自适应时长</span><span class="shot-desc-text">LLM 估算 ${s.adaptive_duration.estimated}s → 模型约束后 ${s.adaptive_duration.actual ?? '待生成'}s</span></div>`;
      }

      const vpId = `vp-${k}-${Math.random().toString(36).slice(2,6)}`;
      let staleBadge = '';
      if (_staleFailed) {
        const retryFn = tid ? ` <a href="#" style="color:var(--red);text-decoration:underline" onclick="event.preventDefault();retryMotionCascade('${esc(tid)}','${esc(sname)}',${k})">重试</a>` : '';
        staleBadge = ` <span style="font-size:10px;color:var(--red);background:rgba(248,81,73,.12);padding:1px 5px;border-radius:3px">运动描述更新失败${retryFn}</span>`;
      } else if (_motionStale) {
        staleBadge = ' <span style="font-size:10px;color:var(--yellow);background:rgba(227,179,65,.12);padding:1px 5px;border-radius:3px">运动描述更新中…</span>';
      }
      const editedBadge = _isEdited ? ' <span style="font-size:10px;color:var(--blue);background:rgba(88,166,255,.1);padding:1px 5px;border-radius:3px">已编辑</span>' : '';
      // grid2v / keyframe2v 的 VLM 视觉精修徽章：当 _visual_refined_motion_descs.json
      // 存在且 prompt 未被 HITL 手编覆盖时显示。它做的是"VLM 看分镜关键帧重写
      // motion_desc、强化 cut N 末段如何衔接 cut N+1 开局"，故标签直述其实际作用，
      // 而非笼统的「visually refined」（避免与 multiref 的 image 锚点徽章语义混淆）。
      const visualRefinedBadge = (s.visual_refined && !_isEdited)
        ? ' <span style="font-size:10px;color:#22c55e;background:rgba(34,197,94,.1);padding:1px 5px;border-radius:3px" title="VLM 看分镜关键帧重写 motion_desc，强化 cut N 末段如何衔接 cut N+1 开局画面">🎬 跨镜头衔接精修</span>'
        : '';
      // multiref / smartref：motion_desc 内联 <<<image_n>>> 参考图锚点后即实际下发的
      // prompt。这是 image 锚点注入（非 grid 的 VLM 视觉精修），单列徽章表示；提供
      // 折叠的 refine 前（原始 motion_desc，无 image 锚点）版本供对比。
      const anchoredBadge = (s.image_anchored && !s.visual_refined && !_isEdited)
        ? ' <span style="font-size:10px;color:#22c55e;background:rgba(34,197,94,.1);padding:1px 5px;border-radius:3px" title="motion_desc 已内联 <<<image_n>>> 参考图锚点，把"图N=哪个角色/场景/道具"嵌进各句，即实际下发给视频模型的 prompt">🎯 参考图锚点</span>'
        : '';
      const _vpRawId = vpId + '-raw';
      const _unanchoredBlock = (s.image_anchored && s.video_prompt_unanchored) ? `
        <div style="cursor:pointer;font-size:11px;color:var(--text-2);user-select:none;display:flex;align-items:center;gap:4px;margin-top:6px" onclick="togglePanel('${_vpRawId}',this)">
          ${PROMPT_LABELS.priorVideo}（无 image 锚点）
          <span id="${_vpRawId}-caret" style="font-size:10px;color:var(--text-2)">▸</span>
        </div>
        <div id="${_vpRawId}" style="display:none;margin-top:4px;font-size:12px;color:var(--text-2);line-height:1.6;white-space:pre-wrap;word-break:break-word;background:var(--bg-0);border:1px dashed var(--border);border-radius:4px;padding:8px 10px;max-height:200px;overflow-y:auto">${esc(s.video_prompt_unanchored)}</div>
      ` : '';
      // 短剧批量任务模式：「前序对比 Prompt（生视频基底）」= 关闭锚点/视觉精修的完整
      // 拼装（motion_desc + 台词/音效 + Voice Style + 风格），由后端 video_prompt_prior
      // 提供。multiref 已用更精确的「无锚点」版本（_unanchoredBlock），此处不重复。
      const _priorVP = (s.video_prompt_prior || '').toString();
      const _isVideoRewrite = !!((s.image_anchored && s.video_prompt_unanchored) || s.visual_refined);
      // 「与最终一致：标准范式无 LLM 改写」这句仅对真正的标准 ff/lf2v 范式成立。
      // grid2v / keyframe2v / multiref / smartref 等高级范式的最终 Prompt 会在「视频
      // 批量任务」阶段经跨镜头 VLM 精修 / 参考图锚点改写后才产出——即便此刻 prior 文本恰好
      // == final（多见于任务停在 LLM 对比阶段、视频阶段尚未跑），也不能宣称"与最终一致"。
      const _isAdvancedParadigm = _shotIsGrid || isMultiref;
      // 视频模型对比阶段是否已产出改写血缘：精修/锚点信号，或视频参考图集合已落盘。
      const _videoLineageReady = !!(
        s.visual_refined || s.image_anchored ||
        (Array.isArray(s.grid_video_references) && s.grid_video_references.length) ||
        (Array.isArray(s.multiref_references) && s.multiref_references.length)
      );
      let _priorSameNote = '';
      if (_priorVP && _defVP && _priorVP === _defVP) {
        if (!_isAdvancedParadigm) {
          _priorSameNote = ' <span style="font-size:10px;color:var(--text-2)">（与最终一致：标准范式无 LLM 改写，仅确定性拼装）</span>';
        } else if (!_videoLineageReady) {
          // 高级范式但视频阶段尚未跑：只是对比基底，最终 Prompt 待届时精修/锚点后生成。
          _priorSameNote = ' <span style="font-size:10px;color:var(--yellow)">（当前仅为对比基底，最终 Prompt 将在「视频模型对比」阶段经精修/锚点改写后产出）</span>';
        }
        // 高级范式且视频阶段已跑、但文本恰好一致（如未启用跨镜头精修）：不再标注，
        // 避免误称"与最终一致 / 标准范式"。
      }
      const _priorVidId = vpId + '-prior';
      const _priorVideoBlock = (isShortDramaV && _priorVP && !(s.image_anchored && s.video_prompt_unanchored)) ? `
        <div style="cursor:pointer;font-size:11px;color:var(--text-2);user-select:none;display:flex;align-items:center;gap:4px;margin-top:6px;flex-wrap:wrap" onclick="togglePanel('${_priorVidId}',this)">
          ${PROMPT_LABELS.priorVideo}${_priorSameNote}
          <span id="${_priorVidId}-caret" style="font-size:10px;color:var(--text-2)">▸</span>
        </div>
        <div id="${_priorVidId}" style="display:none;margin-top:4px;font-size:12px;color:var(--text-2);line-height:1.6;white-space:pre-wrap;word-break:break-word;background:var(--bg-0);border:1px dashed var(--border);border-radius:4px;padding:8px 10px;max-height:200px;overflow-y:auto">${esc(_priorVP)}</div>
      ` : '';
      // 文本审核自动改写：prompt 连续触发审核失败后由大模型最小改写过审。
      // 打标签 + 折叠对比「原始（被拦）」与「过审（最小改写后，实际下发）」提示词。
      const _modRw = s.video_prompt_moderation_rewrite || null;
      const _modPassed = !(_modRw && _modRw.passed === false);
      const moderationBadge = _modRw
        ? ` <span title="提示词连续触发文本审核失败，已调用大模型对其做最小范围改写${_modPassed ? '并过审' : '（仍未过审）'}（共 ${_modRw.rounds || 1} 轮改写）" style="font-size:10px;color:${_modPassed ? '#f59e0b' : 'var(--red)'};background:${_modPassed ? 'rgba(245,158,11,.12)' : 'rgba(248,81,73,.12)'};padding:1px 5px;border-radius:3px">🛡️ ${_modPassed ? '提示词已改写过审' : '改写后仍未过审'}</span>`
        : '';
      const _modRwId = vpId + '-modrw';
      const _modRewriteBlock = _modRw ? `
        <div style="cursor:pointer;font-size:11px;color:#f59e0b;user-select:none;display:flex;align-items:center;gap:4px;margin-top:6px" onclick="togglePanel('${_modRwId}',this)">
          审核改写对比（原始提示词 ↔ ${_modPassed ? '过审' : '最终'}提示词，共 ${_modRw.rounds || 1} 轮）
          <span id="${_modRwId}-caret" style="font-size:10px;color:var(--text-2)">▸</span>
        </div>
        <div id="${_modRwId}" style="display:none;margin-top:4px">
          <div style="font-size:11px;color:var(--red);margin-bottom:2px">原始提示词（触发文本审核失败）</div>
          <div style="font-size:12px;color:var(--text-2);line-height:1.6;white-space:pre-wrap;word-break:break-word;background:var(--bg-0);border:1px dashed var(--red);border-radius:4px;padding:8px 10px;max-height:200px;overflow-y:auto">${esc(_modRw.original_prompt || '')}</div>
          <div style="font-size:11px;color:${_modPassed ? '#22c55e' : 'var(--text-2)'};margin:6px 0 2px">${_modPassed ? '过审提示词（最小改写后，实际下发给视频模型）' : '最终提示词（最小改写后，仍未过审）'}</div>
          <div style="font-size:12px;color:var(--text-1);line-height:1.6;white-space:pre-wrap;word-break:break-word;background:var(--bg-0);border:1px solid ${_modPassed ? '#22c55e' : 'var(--border)'};border-radius:4px;padding:8px 10px;max-height:200px;overflow-y:auto">${esc(_modRw.final_prompt || '')}</div>
        </div>
      ` : '';
      const _vpHeader = isShortDramaV
        ? (_isVideoRewrite ? PROMPT_LABELS.finalVideo : PROMPT_LABELS.finalVideoAssembled)
        : '视频 Prompt';
      const promptBlock = _finalVP ? `<div style="margin-top:6px">
        <div style="cursor:pointer;font-size:12px;font-weight:500;color:${_isEdited ? 'var(--blue)' : 'var(--text-2)'};user-select:none;display:flex;align-items:center;gap:4px;flex-wrap:wrap" onclick="togglePanel('${vpId}',this)">
          ${_vpHeader}${editedBadge}${visualRefinedBadge}${anchoredBadge}${moderationBadge}${staleBadge}
          <span id="${vpId}-caret" style="font-size:10px;color:var(--text-2)">▾</span>
        </div>
        <div id="${vpId}" style="margin-top:4px;font-size:12px;color:var(--text-1);line-height:1.6;white-space:pre-wrap;word-break:break-word;background:var(--bg-0);border:1px solid var(--border);border-radius:4px;padding:8px 10px;max-height:200px;overflow-y:auto">${esc(_finalVP)}</div>
        ${_priorVideoBlock}
        ${_unanchoredBlock}
        ${_modRewriteBlock}
      </div>` : '';

      html += `<div class="shot-desc-block" style="display:flex;align-items:flex-start;gap:8px">
        <div style="flex:1;min-width:0">${infoRows}${promptBlock}</div>
        ${vidEditBtn}
      </div>`;
    }

    const hasMultiVidCands = s.video_candidates && s.video_candidates.length > 1;

    if (s.video && !hasMultiVidCands) {
      html += `<div class="video-box">
        <video controls src="/media/${s.video}" style="max-height:360px"></video>
        <div class="frame-label" style="margin-top:4px">当前视频</div>
      </div>`;
    }

    if (hasMultiVidCands) {
      const isAuto = ctx && ctx.isAutoJudger;
      const vidJudge = s.judge_results && s.judge_results.video_judge;
      const vidBestIdx = vidJudge ? vidJudge.best_candidate_index : -1;
      const vidPending = isAuto && vidBestIdx < 0;
const _vNoSelect = (isAuto && !(ctx && ctx.isAutoFinished)) || (ctx && ctx.viewOnly);
      html += `<div class="shot-cands">
        <div class="shot-cands-title">视频候选（${s.video_candidates.length} 个）${vidPending ? '— <span style="color:var(--yellow);font-size:12px">⏳ Judger 自动选择中...</span>' : isAuto ? '— <span style="color:var(--green)">Judger 自动选择</span>' : _vNoSelect ? '' : '— 点击选择'}</div>
        <div style="display:flex;flex-wrap:wrap;gap:10px">
          ${s.video_candidates.map((v, i) => {
            const isJudgerPick = isAuto && vidBestIdx === i;
            const isSel = s.video_selected_idx === i;
            const border = isJudgerPick
              ? 'border:2px solid var(--green);box-shadow:0 0 0 3px rgba(63,185,80,.35)'
              : isSel ? 'border:2px solid var(--green);box-shadow:0 0 0 2px rgba(63,185,80,.25)' : 'border:2px solid transparent';
            const cursor = _vNoSelect ? 'cursor:default' : 'cursor:pointer';
            const onclick = _vNoSelect ? '' : `onclick="selectCandidate('${tid}','${sname}',${k},'video',null,${i})"`;
            return `<div style="${cursor};border-radius:8px;${border};padding:4px;position:relative" ${onclick} title="${isAuto ? (isJudgerPick ? 'Judger 选中' : vidPending ? 'Judger 自动选择中...' : '') : _vNoSelect ? '' : '选择候选 #' + i}">
              ${isJudgerPick ? '<div style="position:absolute;top:8px;right:8px;display:flex;align-items:center;gap:4px;z-index:1"><span style="width:22px;height:22px;border-radius:50%;background:var(--green);color:#fff;font-size:12px;display:flex;align-items:center;justify-content:center">✓</span><span style="font-size:9px;font-weight:600;color:var(--green);background:rgba(63,185,80,.12);padding:2px 5px;border-radius:3px">Judger</span></div>' : vidPending ? '<div style="position:absolute;top:8px;right:8px;font-size:9px;font-weight:500;color:var(--yellow);background:rgba(210,153,34,.12);padding:2px 5px;border-radius:3px;z-index:1">⏳ 选择中...</div>' : isSel && !isAuto ? '<div style="position:absolute;top:8px;right:8px;width:22px;height:22px;border-radius:50%;background:var(--green);color:#fff;font-size:12px;display:flex;align-items:center;justify-content:center;z-index:1">✓</div>' : ''}
              <video controls src="/media/${v}" style="max-height:180px;max-width:280px;border-radius:6px;background:#000" onclick="event.stopPropagation()"></video>
              <div style="font-size:11px;color:${isJudgerPick ? 'var(--green)' : vidPending ? 'var(--yellow)' : isSel ? 'var(--green)' : 'var(--text-2)'};text-align:center;margin-top:3px;font-weight:${isJudgerPick || isSel ? '600' : '400'}">
                ${isJudgerPick ? '✓ Judger 选中 ' : vidPending ? '⏳ ' : isSel ? '✓ ' : ''}#${i}${_renderCandScoreBadge(vidJudge && vidJudge.scores ? vidJudge.scores.find(sc => sc.candidate_index === i) : null)}
                <button class="regen-btn" style="margin-left:4px;font-size:10px;padding:2px 6px" onclick="event.stopPropagation();openVideo('/media/${v}')" title="放大播放">🔍</button>
                ${!_vNoSelect ? `<button class="regen-btn" style="margin-left:4px;font-size:10px;padding:2px 6px"
                  onclick="event.stopPropagation();selectCandidate('${tid}','${sname}',${k},'video',null,${i})">选择</button>` : ''}
              </div>
            </div>`;
          }).join('')}
        </div>
      </div>`;
    }

    if (s.judge_results && s.judge_results.video_judge) {
      html += renderInlineJudgeSection({ video: s.judge_results.video_judge }, 'video');
    }

    if (s.edit_history && s.edit_history.length) {
      const avV = s.edit_applied_versions || {};
      html += renderEditHistoryPanel(s.edit_history, 'video', tid, sname, parseInt(k), ctx, avV);
    }

    html += `</div></div>`;
  }

  html += `</div>`;
  return html;
}

// ── 视频拼接报告 ─────────────────────────────────────────────
function renderFinalVideoReport(report) {
  if (!report) return '';
  const used = report.used || [];
  const missing = report.missing || [];
  const failed = report.open_failed || [];

  const usedBadges = used.map(u =>
    `<span class="shot-badge" title="${esc(u.path)}">Shot ${u.shot_idx}</span>`
  ).join(' ');
  const missingBadges = missing.map(i =>
    `<span class="var-badge var-large">Shot ${i}</span>`
  ).join(' ');
  const failedBadges = failed.map(i =>
    `<span class="var-badge" style="background:rgba(248,81,73,.1);color:var(--red)">Shot ${i}</span>`
  ).join(' ');

  return `<div class="artifact-section">
    <div class="artifact-title">视频拼接报告</div>
    <div style="background:var(--bg-2);border-radius:var(--radius);padding:14px;font-size:13px">
      <div style="display:grid;grid-template-columns:80px 1fr;gap:8px;align-items:baseline">
        <span style="color:var(--text-2)">纳入镜头</span>
        <span>${usedBadges || '<span style="color:var(--text-2)">—</span>'}</span>
        ${missing.length ? `<span style="color:var(--text-2)">缺失镜头</span><span>${missingBadges}</span>` : ''}
        ${failed.length ? `<span style="color:var(--text-2)">加载失败</span><span>${failedBadges}</span>` : ''}
        ${report.generated_at ? `<span style="color:var(--text-2)">生成时间</span><span style="color:var(--text-2);font-size:12px">${esc(report.generated_at)}</span>` : ''}
      </div>
    </div>
  </div>`;
}

// ── 可折叠 JSON 树渲染器 ───────────────────────────────────────
function renderJsonTree(obj) {
  const treeId = 'jtree-' + Math.random().toString(36).slice(2, 8);
  const jsonStr = JSON.stringify(obj, null, 2);
  return `<div class="artifact-section">
    <div class="artifact-title" style="display:flex;align-items:center;gap:10px;flex-wrap:wrap">
      导出报告（JSON）
      <button class="btn btn-sm" onclick="jtreeToggleAll('${treeId}',true)" style="font-size:11px">全部展开</button>
      <button class="btn btn-sm" onclick="jtreeToggleAll('${treeId}',false)" style="font-size:11px">全部折叠</button>
      <button class="copy-btn" onclick="jtreeCopy(this,'${treeId}')" style="position:relative;font-size:11px">复制 JSON</button>
    </div>
    <div id="${treeId}" class="json-tree" style="background:var(--bg-0);border:1px solid var(--border);border-radius:var(--radius);padding:12px 14px;overflow-x:auto;font-size:13px;line-height:1.7;font-family:'SFMono-Regular',Consolas,'Liberation Mono',Menlo,monospace">
      ${jtreeRender(obj, 0, true)}
    </div>
    <textarea id="${treeId}-raw" style="position:absolute;left:-9999px">${esc(jsonStr)}</textarea>
  </div>`;
}

function jtreeRender(val, depth, open) {
  if (val === null) return '<span class="jt-null">null</span>';
  if (typeof val === 'boolean') return `<span class="jt-bool">${val}</span>`;
  if (typeof val === 'number') return `<span class="jt-num">${val}</span>`;
  if (typeof val === 'string') {
    if (/^https?:\/\//.test(val))
      return `<span class="jt-str">"<a href="${esc(val)}" target="_blank" style="color:inherit;text-decoration:underline">${esc(val)}</a>"</span>`;
    return `<span class="jt-str">"${esc(val)}"</span>`;
  }
  const isArr = Array.isArray(val);
  const entries = isArr ? val.map((v, i) => [i, v]) : Object.entries(val);
  if (!entries.length) return isArr ? '<span class="jt-brace">[]</span>' : '<span class="jt-brace">{}</span>';
  const openChar = isArr ? '[' : '{';
  const closeChar = isArr ? ']' : '}';
  const defaultOpen = depth < 1;
  const id = 'jn-' + Math.random().toString(36).slice(2, 8);
  const display = defaultOpen ? '' : 'display:none';
  const caret = defaultOpen ? '▾' : '▸';
  const previewText = isArr ? `${entries.length} items` : Object.keys(val).slice(0, 4).join(', ') + (Object.keys(val).length > 4 ? ', …' : '');
  return `<span class="jt-toggle" onclick="jtreeToggle('${id}',this)" title="点击折叠/展开">${caret}</span><span class="jt-brace">${openChar}</span><span class="jt-preview" id="${id}-pv" style="${defaultOpen ? 'display:none' : ''}">${esc(previewText)}</span><span class="jt-brace jt-preview" id="${id}-pvc" style="${defaultOpen ? 'display:none' : ''}">${closeChar}</span><div id="${id}" class="jt-children" style="${display}">`
    + entries.map(([k, v], i) => {
      const comma = i < entries.length - 1 ? '<span class="jt-comma">,</span>' : '';
      const keyHtml = isArr ? '' : `<span class="jt-key">"${esc(String(k))}"</span><span class="jt-colon">: </span>`;
      return `<div class="jt-row">${keyHtml}${jtreeRender(v, depth + 1)}${comma}</div>`;
    }).join('')
    + `</div><span class="jt-brace jt-close" id="${id}-cl" style="${defaultOpen ? '' : 'display:none'}">${closeChar}</span>`;
}

function jtreeToggle(id, el) {
  const children = document.getElementById(id);
  const preview = document.getElementById(id + '-pv');
  const previewClose = document.getElementById(id + '-pvc');
  const closeBrace = document.getElementById(id + '-cl');
  if (!children) return;
  const open = children.style.display !== 'none';
  children.style.display = open ? 'none' : '';
  if (preview) preview.style.display = open ? '' : 'none';
  if (previewClose) previewClose.style.display = open ? '' : 'none';
  if (closeBrace) closeBrace.style.display = open ? 'none' : '';
  el.textContent = open ? '▸' : '▾';
}

function jtreeToggleAll(treeId, open) {
  const tree = document.getElementById(treeId);
  if (!tree) return;
  tree.querySelectorAll('.jt-children').forEach(el => { el.style.display = open ? '' : 'none'; });
  tree.querySelectorAll('.jt-preview').forEach(el => { el.style.display = open ? 'none' : ''; });
  tree.querySelectorAll('.jt-close').forEach(el => { el.style.display = open ? '' : 'none'; });
  tree.querySelectorAll('.jt-toggle').forEach(el => { el.textContent = open ? '▾' : '▸'; });
}

function jtreeCopy(btn, treeId) {
  const el = document.getElementById(treeId + '-raw');
  if (!el) return;
  navigator.clipboard.writeText(el.value).then(() => {
    btn.textContent = '已复制';
    setTimeout(() => { btn.textContent = '复制 JSON'; }, 2000);
  });
}

function togglePanel(id, titleEl) {
  const panel = document.getElementById(id);
  const caret = document.getElementById(id + '-caret');
  if (!panel) return;
  const open = panel.style.display !== 'none';
  panel.style.display = open ? 'none' : '';
  if (caret) caret.textContent = open ? '▾' : '▴';
}

function toggleShotBody(id, headerEl) {
  const body = document.getElementById(id);
  const btn = document.getElementById(id + '-caret');
  if (!body) return;
  const isOpen = !body.classList.contains('collapsed');
  body.classList.toggle('collapsed', isOpen);
  if (btn) btn.textContent = isOpen ? '▸ 展开' : '▾ 收起';
}

function togglePrompt(id) {
  const el = document.getElementById(id);
  if (!el) return;
  const open = el.style.display !== 'none';
  el.style.display = open ? 'none' : '';
  const btn = el.previousElementSibling;
  if (btn) btn.textContent = open ? '实际提示词 ▾' : '实际提示词 ▴';
}

function _buildAdaptiveTimelines(data, subCfg) {
  const log = data.adaptive_log;
  if (!log || !log.length) return '';
  let html = '';
  const mp = data._media_prefix || '';

  if (typeof _raJudgeResultsOverview === 'function') {
    _raMediaPrefix = mp;
    html += _raJudgeResultsOverview([], [], log, subCfg || null);
  }

  if (typeof _raSnapshotTimeline === 'function' && data.adaptive_snapshots) {
    _raMediaPrefix = mp;
    const snapsArray = _jpConvertSnapshots(data.adaptive_snapshots, mp);
    if (snapsArray.length) {
      const curShots = _jpConvertCurrentShots(data);
      const curChars = _jpConvertCurrentChars(data);
      html += _raSnapshotTimeline(snapsArray, curShots, curChars, log, subCfg || null);
    }
  }

  return html;
}

