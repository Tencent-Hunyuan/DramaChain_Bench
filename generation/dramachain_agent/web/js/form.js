async function loadNewForm() {
  try {
    if (!state.components.llm) {
      const compData = await api('/api/components');
      state.compApiInfo = compData.api_info || {};
      state.compParams = compData.comp_params || {};
      delete compData.api_info;
      delete compData.comp_params;
      state.components = compData;
    }
    state.scripts = await api('/api/scripts');
    await _loadStylePresets();
    // 「新建任务」默认勾选的组件 — 与 _resetNewFormToDefaults 保持同步：
    //   - LLM:   gpt_5_5
    //   - Image: gpt_image_2
    //   - Video: seedance_2_5（高级视频模型，单段 4~30s，自动启用 duration-aware storyboard）
    renderCheckboxes('ck-llm', state.components.llm, 'llm', ['gpt_5_5.yaml']);
    renderCheckboxes('ck-image', state.components.image, 'image', ['gpt_image_2.yaml']);
    renderCheckboxes('ck-video', state.components.video, 'video', ['seedance_2_5.yaml']);
    renderScriptCheckboxes();
    _bindGridEnabledToggle();
    _updateGridVisibility();

    // Reset reuse section
    const reuseSection = document.getElementById('section-reuse');
    reuseSection.style.display = 'none';
    state._reuseSourceTaskId = null;

    // ⚠️ 进入「新建任务」视图前，先把整个表单恢复成"全新"状态，避免上一次
    // 「复用配置新建」/「模板预填」/「修改后取消」等场景遗留的字段值 + 锁定状态
    // 让用户以为新任务被强制沿用上次配置。覆盖的脏状态包括（不限于）：
    //   - advanced-mode + grid-strategy lock hint「🔒 已锁定为「多参考生视频」…」
    //   - advanced-mode radio 仍 checked 在上一次的 multiref/grid 上
    //   - 任务名 / 风格 / 需求描述 / 截止阶段等 input 还残留上次值
    //   - LLM/Image/Video 多选框还停留在上次勾选状态
    //   - 已勾选的剧本列表
    //   - 继承 manifest 缓存（多集系列）
    // 下面 if (state.prefillConfig) 分支会再调用 fillFormFromConfig + _lockAdvancedMode
    // 把字段重新填充并锁住，所以这里无条件先做完整 reset 是安全且必要的。
    _resetNewFormToDefaults();

    // 没有 prefillConfig 时，也清掉残留的继承 manifest 预填，防止跨次进入
    // 「新建任务」表单时 inherit panel 误读上一次「复制配置并编辑」留下的快照。
    if (!state.prefillConfig) {
      state.prefillInheritManifest = null;
    }

    if (state.prefillConfig) {
      const isTemplate = !!state.prefillConfig._isTemplate;
      const srcTid = state.prefillConfig._source_task_id;
      const srcName = state.prefillConfig._source_task_name;
      // 把源任务的 advanced-mode（standard / grid / multiref）从 prefillConfig 里
      // 提前抽出来，等 fillFormFromConfig 把 radio 还原后立刻锁住 — 避免：
      //   1. 用户在还没挑子任务前就误以为 advanced-mode 可以随便切；
      //   2. fillFormFromConfig 把 radio 设到正确模式后，被后续的视频模型联动
      //      / 浏览器渲染时序意外回退到 standard / multiref。
      // grid 模式下还需要进一步锁定 multi_panel_strategy（grid2v / keyframe2v）。
      // 等 loadReuseSubtasks 拉到子任务列表、用户挑了某个子任务后，
      // onReuseSubtaskChange 会再次锁定一次（mode + strategy 取自该子任务的
      // progress 字段），与本次结果一致。
      const _srcCfg = state.prefillConfig;
      const _srcAdvMode = _srcCfg && _srcCfg.smartref_enabled ? 'smartref'
                       : (_srcCfg && _srcCfg.multiref_enabled ? 'multiref'
                       : (_srcCfg && _srcCfg.composite_grid_enabled ? 'grid'
                       : (_srcCfg && _srcCfg.ff_lf_mode_enabled ? 'ff_lf' : 'standard')));
      const _srcGridStrat = (_srcCfg && _srcCfg.multi_panel_strategy) || 'grid2v';
      fillFormFromConfig(state.prefillConfig);
      state.prefillConfig = null;

      if (srcTid) {
        state._reuseSourceTaskId = srcTid;
        reuseSection.style.display = '';
        document.getElementById('reuse-source-label').textContent =
          `来源任务: ${srcName || srcTid}`;
        document.getElementById('f-reuse-stage').value = '';
        document.getElementById('reuse-hint').style.display = 'none';
        // 即刻锁定 advanced-mode + grid-strategy 到源任务模式（用户还没挑子任务前就可见锁状态）
        if (typeof _lockAdvancedMode === 'function') {
          _lockAdvancedMode(_srcAdvMode, srcName || srcTid, _srcGridStrat);
        }
        // 风格 / 台词语言锁定为复用源的设置（fillFormFromConfig 已把源 config 的
        // style/language 填进表单，这里只需禁用并加锁定提示）。
        if (typeof _lockStyleLanguageToSource === 'function') {
          _lockStyleLanguageToSource(srcName || srcTid);
        }
        loadReuseSubtasks(srcTid);
        toast('已从旧任务加载配置，可选择复用数据后提交', 'info');
      } else if (!isTemplate) {
        toast('已从旧任务加载配置，可修改后提交', 'info');
      }
    }
  } catch (e) { toast(e.message, 'error'); }
}

// ─────────────────────────────────────────────────────────────────────
// 风格预设（configs/styles/*.yaml）：填充下拉框并绑定 onchange。
// 选中预设后回填「风格描述」「需求描述」；真人剧等写实预设会在后端自动
// 关闭"禁止写实/3D"约束（见 utils/grid_video_prompt.py），前端无需特殊处理。
// 选「自定义…」则不动用户已填内容。预设只在首次加载时拉取并缓存。
// ─────────────────────────────────────────────────────────────────────
// 切换预设取消 discouraged 后，若已没有任何「高级视频模型」被勾选，「生成范式」
// （grid2v / keyframe2v / multiref2v）选择框会整块消失。此时从预设的 recommended_video
// 里自动补选**第一个高级模型**（如真人剧 → veo_3_1 / minimax_h3，既支持真人写实又属高级），
// 保留高级范式可用性。已有高级模型被选中则不动。返回补选的 stem 列表。
function _ensureAdvancedVideoSelected(recommended) {
  if (!recommended || !recommended.length) return [];
  const checked = [...document.querySelectorAll('input[name="video"]:checked')].map(i => i.value);
  const _isAdv = v => _GRID_SUPPORTED_VIDEO_PATTERNS.some(p => v.includes(p));
  if (checked.some(_isAdv)) return [];  // 仍有高级模型 → 范式框不会消失，无需补选
  const norm = recommended.map(v => stem(v));
  const boxes = [...document.querySelectorAll('input[name="video"]')];
  for (const want of norm) {  // 按 recommended 顺序取第一个「推荐且高级」的模型
    const box = boxes.find(b => stem(b.value) === want && _isAdv(b.value));
    if (box) {
      box.checked = true;
      if (typeof onModelCheckboxChange === 'function') onModelCheckboxChange('video');
      return [stem(box.value)];
    }
  }
  return [];
}

// ─────────────────────────────────────────────────────────────────────
// 「持续」排除当前风格不建议的视频模型（由风格预设的 discouraged_video 决定）。
// 不同于早期一次性取消勾选：只要当前风格仍是该预设，被排除的模型就保持「取消勾选 +
// 禁用 + 置灰」，无法被「按模式批量勾选默认组件」或用户手动重新选中；切走该风格后自动
// 解锁。需在预设切换 / 组件渲染 / 批量默认勾选 / 视频勾选变化后调用，做到不是一次性。
// ─────────────────────────────────────────────────────────────────────
// 当前风格「不建议的视频模型」stem 集合。优先按选中的预设，其次按风格文本命中关键词。
function _currentDiscouragedVideoStems() {
  const presets = state.stylePresets || [];
  let p = null;
  const sel = document.getElementById('f-style-preset');
  if (sel && sel.value) p = presets.find(x => x.id === sel.value);
  if (!p) {
    // 「自定义…」或预设未加载：退回按风格描述文本匹配（与后端 style_allows_photoreal 同口径）。
    const styleText = ((document.getElementById('f-style') || {}).value) || '';
    const pid = (typeof _matchPresetIdForStyle === 'function') ? _matchPresetIdForStyle(styleText) : '';
    if (pid) p = presets.find(x => x.id === pid);
  }
  const list = (p && p.discouraged_video) || [];
  return new Set(list.map(v => stem(v)));
}

// 依据当前风格「持续」锁定 / 解锁不建议的视频模型。返回本次仍被锁定的 stem 列表。
// 关键点：禁用的复选框仍可被程序置 checked 且 :checked 选择器仍命中（会被提交），故这里
// 每次都强制取消勾选，保证批量默认勾选把 discouraged 模型勾回后能被再次剔除。
function _applyDiscouragedVideoLock() {
  const disc = _currentDiscouragedVideoStems();
  const locked = [];
  let changed = false;
  document.querySelectorAll('input[name="video"]').forEach(b => {
    const s = stem(b.value);
    const lbl = b.closest('.checkbox-item');
    if (disc.has(s)) {
      if (b.checked) { b.checked = false; changed = true; }
      b.disabled = true;
      b.dataset._discLocked = '1';
      if (lbl) {
        if (lbl.dataset._discOrigTitle == null) lbl.dataset._discOrigTitle = lbl.title || '';
        lbl.style.opacity = '0.5';
        lbl.title = '当前为真人写实风格：该视频模型不支持真人写实图生视频，已自动排除并锁定';
      }
      locked.push(s);
    } else if (b.dataset._discLocked === '1') {
      // 曾被本机制锁定，现风格已切走 → 解锁（仍被时长桶锁占用时保持禁用，交由桶锁管理）。
      b.dataset._discLocked = '';
      if (b.dataset._bucketLocked !== '1') {
        b.disabled = false;
        if (lbl) { lbl.style.opacity = ''; lbl.title = lbl.dataset._discOrigTitle || ''; }
      }
      if (lbl) lbl.dataset._discOrigTitle = '';
    }
  });
  // 取消勾选会影响「生成范式」框可见性 / 模型警告 / 并发数，直接刷新（不走 onModelCheckboxChange，
  // 避免与视频桶锁互相递归调用）。
  if (changed) {
    if (typeof _updateVideoModelWarn === 'function') _updateVideoModelWarn();
    if (typeof _updateGridVisibility === 'function') _updateGridVisibility();
    if (typeof _syncParallelDefault === 'function') _syncParallelDefault();
  }
  return locked;
}

async function _loadStylePresets() {
  const sel = document.getElementById('f-style-preset');
  if (!sel) return;
  try {
    if (!state.stylePresets) {
      const data = await api('/api/style-presets');
      state.stylePresets = (data && data.presets) || [];
    }
    // 重建 options（保留首项「自定义…」）
    sel.innerHTML = '<option value="">自定义…</option>';
    for (const p of state.stylePresets) {
      const opt = document.createElement('option');
      opt.value = p.id;
      opt.textContent = p.name || p.id;
      sel.appendChild(opt);
    }
    // 默认预设改为「漫剧」(manju)：与表单默认 style「动漫风格」/ requirement 完全一致，
    // 仅当存在该预设且当前未显式选过其它预设时回填，避免覆盖复用/模板预填的选择。
    if (!sel.value && state.stylePresets.some(p => p.id === 'manju')) {
      sel.value = 'manju';
    }
    if (!sel._presetBound) {
      sel.addEventListener('change', () => {
        const p = (state.stylePresets || []).find(x => x.id === sel.value);
        if (p) {
          // 选了具体预设：回填风格描述 + 需求模板（随后会被置为只读）。
          const styleEl = document.getElementById('f-style');
          const reqEl = document.getElementById('f-req');
          if (styleEl && p.style_text) styleEl.value = p.style_text;
          if (reqEl && p.requirement) reqEl.value = p.requirement;
        }
        // 「持续」锁定当前风格不建议的视频模型：切到该风格即
        // 取消勾选 + 禁用 + 置灰，直到切走才解锁 —— 不是一次性取消勾选。切「自定义…」或
        // 非写实预设时 _applyDiscouragedVideoLock 会自动解锁。
        const _locked = _applyDiscouragedVideoLock();
        if (_locked.length) {
          // 若锁定后没有高级视频模型，「生成范式」框会消失 → 从推荐里补选一个高级模型
          // （如真人剧 → veo_3_1 / minimax_h3），保留高级范式可用性。
          const _added = _ensureAdvancedVideoSelected((p && p.recommended_video) || []);
          let _msg = `「${(p && p.name) || '当前风格'}」已自动排除并锁定不支持真人写实的视频模型：${_locked.join('、')}`;
          if (_added.length) {
            _msg += `；已自动改选支持真人写实的高级模型：${_added.join('、')}（保留生成范式）`;
          }
          toast(_msg, 'info');
        }
        // 「自定义…」(p 为空) 时不覆盖用户已填内容，仅放开编辑。
        _applyStylePresetBinding();
      });
      sel._presetBound = true;
    }
    // 初始（或重建后）按当前选中预设决定风格描述是否只读。
    _applyStylePresetBinding();
    // 预设加载完成后按当前风格立即锁定不建议的视频模型（覆盖预填 / 恢复为真人剧的场景）。
    _applyDiscouragedVideoLock();
  } catch (e) {
    // 预设加载失败不应阻塞建表单；保留「自定义…」单项即可。
  }
}

// ─────────────────────────────────────────────────────────────────────
// 复用 / 多集继承：风格 + 台词语言必须与「被复用 / 继承的资产」一致。
// 复用产物（角色图/帧图/分镜/视频）已按来源任务的 style + language 生成，新任务
// 若改用别的风格 / 台词语言会与复用 / 继承资产割裂，因此锁定下列三个输入：
//   - f-style-preset（风格预设）
//   - f-style       （风格描述）
//   - f-language    （台词语言）
// styleText / language 可显式传入（多集继承场景从源 inventory 取）；不传则保留
// 当前已由 fillFormFromConfig 从复用源 config 预填的值。被禁用的 input 仍可由
// submitTask 通过 .value 读取（提交逻辑读 DOM value，不走原生 FormData），所以
// 锁定不影响最终提交的风格 / 语言。
// ─────────────────────────────────────────────────────────────────────
// 按 style 文本匹配对应风格预设的 id（命中任一 match_keywords 即算）；
// 无命中返回 ''（即「自定义…」）。供锁定、模板预填、预设绑定多处复用。
function _matchPresetIdForStyle(styleText) {
  const _st = (styleText || '').toLowerCase();
  if (!_st) return '';
  for (const p of (state.stylePresets || [])) {
    const kws = p.match_keywords || [];
    if (kws.some(kw => kw && _st.includes(String(kw).toLowerCase()))) return p.id;
  }
  return '';
}

function _lockStyleLanguageToSource(sourceLabel, styleText, language) {
  const presetEl = document.getElementById('f-style-preset');
  const styleEl = document.getElementById('f-style');
  const langEl = document.getElementById('f-language');
  if (styleText != null && styleEl) styleEl.value = styleText;
  if (language != null && langEl) langEl.value = language;
  // 预设下拉：按来源 style 文本匹配对应预设关键词；匹配不到则落到「自定义…」。
  if (presetEl) {
    presetEl.value = _matchPresetIdForStyle((styleEl && styleEl.value) || '');
    presetEl.disabled = true;
  }
  if (styleEl) styleEl.disabled = true;
  if (langEl) langEl.disabled = true;
  // 复用 / 继承锁定提示已覆盖说明，隐藏「预设主导」提示，避免双重提示。
  const _bindHint = document.getElementById('style-preset-bind-hint');
  if (_bindHint) _bindHint.style.display = 'none';
  _renderStyleLockHint(sourceLabel);
  // 复用 / 继承锁定的来源风格可能是真人剧 → 按其风格持续锁定不建议的视频模型。
  _applyDiscouragedVideoLock();
}

function _renderStyleLockHint(sourceLabel) {
  let hint = document.getElementById('style-lang-lock-hint');
  if (!hint) {
    const presetEl = document.getElementById('f-style-preset');
    const row = presetEl && presetEl.closest('.form-row');
    if (row && row.parentNode) {
      hint = document.createElement('div');
      hint.id = 'style-lang-lock-hint';
      hint.style.cssText = 'margin:-4px 0 10px;padding:6px 10px;border-radius:6px;background:rgba(88,166,255,.08);border:1px solid rgba(88,166,255,.25);font-size:12px;color:var(--blue);line-height:1.5';
      row.parentNode.insertBefore(hint, row.nextSibling);
    }
  }
  if (hint) {
    hint.textContent = `🔒 风格与台词语言已锁定为复用 / 继承来源（${sourceLabel || ''}）的设置 — 复用 / 继承的资产已按该风格、台词语言生成，必须保持一致；如需更改请清除复用 / 继承设置。`;
    hint.style.display = '';
  }
}

function _unlockStyleLanguage() {
  ['f-style-preset', 'f-style', 'f-language'].forEach(id => {
    const el = document.getElementById(id);
    if (el) el.disabled = false;
  });
  const hint = document.getElementById('style-lang-lock-hint');
  if (hint) hint.style.display = 'none';
  // 解锁后按「预设主导」重新决定风格描述是否只读（选了具体预设 → 只读）。
  _applyStylePresetBinding();
  // 解锁后当前风格可能不再是真人剧 → 重新评估视频模型锁定（会解锁此前被锁的模型）。
  _applyDiscouragedVideoLock();
}

// ─────────────────────────────────────────────────────────────────────
// 风格描述「预设主导」绑定：
//   - 选了具体预设（漫剧 / 真人剧 / …）→ 风格描述由预设决定，置为只读（disabled），
//     用户只需选预设即可，无需也不能手改文本；
//   - 选「自定义…」→ 放开风格描述，允许任意输入（覆盖预设外的风格，如水墨/3D/赛博朋克，
//     这些文本会原样进下游 prompt 并参与 photoreal 关键词判定）。
// 复用 / 继承锁定优先：当预设下拉被锁（disabled）时，状态由 _lockStyleLanguageToSource
// 统一管理，这里不插手，避免双重提示 / 状态打架。
// ─────────────────────────────────────────────────────────────────────
function _applyStylePresetBinding() {
  const presetEl = document.getElementById('f-style-preset');
  const styleEl = document.getElementById('f-style');
  if (!presetEl || !styleEl) return;
  if (presetEl.disabled) return;  // 复用 / 继承锁定中，交给锁定逻辑
  const concrete = !!presetEl.value;  // 非空 = 选了具体预设（非「自定义…」）
  styleEl.disabled = concrete;
  _renderStylePresetBindHint(concrete);
}

function _renderStylePresetBindHint(show) {
  let hint = document.getElementById('style-preset-bind-hint');
  if (!hint) {
    const presetEl = document.getElementById('f-style-preset');
    const row = presetEl && presetEl.closest('.form-row');
    if (row && row.parentNode) {
      hint = document.createElement('div');
      hint.id = 'style-preset-bind-hint';
      hint.style.cssText = 'margin:-4px 0 10px;padding:6px 10px;border-radius:6px;background:var(--bg-0);border:1px solid var(--border);font-size:12px;color:var(--text-2);line-height:1.5';
      row.parentNode.insertBefore(hint, row.nextSibling);
    }
  }
  if (hint) {
    hint.textContent = '风格描述已由所选「风格预设」决定；如需自定义文本（如水墨 / 3D / 赛博朋克等预设外风格），请把风格预设切到「自定义…」。';
    hint.style.display = show ? '' : 'none';
  }
}

// 供 inherit_panel.js（多集继承）跨模块调用。
window._lockStyleLanguageToSource = _lockStyleLanguageToSource;
window._unlockStyleLanguage = _unlockStyleLanguage;
window._matchPresetIdForStyle = _matchPresetIdForStyle;
window._applyStylePresetBinding = _applyStylePresetBinding;

// ─────────────────────────────────────────────────────────────────────
// 把「新建任务」表单恢复到与 index.html 初始值一致的"全新"状态。
// 调用时机：每次进入 #view-new（loadNewForm 顶部）；保证用户单独点击
// 「新建任务」时不会被上一次「复用配置新建」/ 「模板预填」/ 「修改后跳走」
// 残留的字段值或锁定状态污染。下游若需要 prefillConfig，会在本函数之后
// 由 fillFormFromConfig 覆盖一遍。
// ─────────────────────────────────────────────────────────────────────
function _resetNewFormToDefaults() {
  // ── 基本信息 ──
  const _setVal = (id, v) => { const el = document.getElementById(id); if (el) el.value = v; };
  const _setChk = (id, v) => { const el = document.getElementById(id); if (el) el.checked = !!v; };
  _setVal('f-name', '');
  _setVal('f-pipeline', 'shared');
  // 风格预设默认「漫剧」(manju)；其 style_text/requirement 与下方默认值一致。
  _setVal('f-style-preset', 'manju');
  _setVal('f-style', '动漫风格');
  _setVal('f-language', '');
  _setVal('f-req', '整体要有网剧的快节奏感和爽感，每个shot视频内可以多个短镜头/视角去进行快节奏呈现，尽量不要出现长镜头与全景镜头');
  _setVal('f-parallel', 2);
  _setVal('f-stop', '');
  _setVal('f-char-cand', 1);
  _setVal('f-frame-cand', 1);
  _setVal('f-video-cand', 1);
  _setVal('f-sample', 3);
  _setVal('f-seed', '');

  // ── 「其他选项」复选框（按 index.html 中的初始 checked 状态） ──
  _setChk('f-export', false);
  _setChk('f-generate-report', true);
  _setChk('f-keep-shared', true);
  _setChk('f-adaptive-duration', true);
  _setChk('f-duration-aware-storyboard', false);
  // 同步清除 DAS 跟踪标记，让模型默认规则按当前视频选择重新生效
  const _daCb = document.getElementById('f-duration-aware-storyboard');
  if (_daCb) {
    _daCb.dataset.ff2vOnlyModel = '';
    _daCb.dataset.dasAutoModel = '';
  }

  // ── 选择模式 radio: manual ──
  document.querySelectorAll('input[name="selection-mode"]').forEach(r => {
    r.checked = r.value === 'manual';
  });

  // ── AutoJudger 子配置（与 onSelectionModeChange 默认对齐） ──
  _setVal('f-judger-threshold', 7);
  _setVal('f-judger-iterations', 3);
  _setVal('f-judger-retry-candidates', 3);
  _setVal('f-portrait-iterations', '');
  _setVal('f-frame-iterations', '');
  _setVal('f-video-iterations', '');

  // ── 风格 / 台词语言锁定解除（复用 / 继承场景遗留） ──
  if (typeof _unlockStyleLanguage === 'function') _unlockStyleLanguage();

  // ── 高级模式 radio: standard + grid2v（解锁 + 复位 checked 值） ──
  if (typeof _unlockAdvancedMode === 'function') _unlockAdvancedMode();
  document.querySelectorAll('input[name="advanced-mode"]').forEach(r => {
    r.checked = r.value === 'standard';
  });
  document.querySelectorAll('input[name="grid-strategy"]').forEach(r => {
    r.checked = r.value === 'grid2v';
  });

  // ── 模型组件勾选恢复默认（HTML 里 renderCheckboxes 只跑一次，不会自动重置） ──
  const _resetGroup = (group, defaults) => {
    document.querySelectorAll(`input[name="${group}"]`).forEach(cb => {
      cb.checked = defaults.includes(cb.value);
    });
  };
  // 默认勾选组件 — 与 loadNewForm 中 renderCheckboxes 的 defaults 参数保持同步
  _resetGroup('llm', ['gpt_5_5.yaml']);
  _resetGroup('image', ['gpt_image_2.yaml']);
  _resetGroup('video', ['seedance_2_5.yaml']);

  // ── 剧本选择恢复默认：mode=select，所有剧本未勾选 ──
  document.querySelectorAll('input[name="script-mode"]').forEach(r => {
    r.checked = r.value === 'select';
  });
  document.querySelectorAll('input[name="scripts"]').forEach(cb => { cb.checked = false; });
  if (typeof toggleScriptMode === 'function') toggleScriptMode();

  // ── 继承 manifest 清理（多集系列复用功能） ──
  if (typeof window !== 'undefined') window._inheritManifest = null;

  // ── 依赖联动：触发一次让所有派生状态（提示条、可见性、disabled）对齐 ──
  if (typeof onPipelineTypeChange === 'function') onPipelineTypeChange();
  if (typeof onSelectionModeChange === 'function') onSelectionModeChange();
  if (typeof onStopStageChange === 'function') onStopStageChange();
  if (typeof _updateVideoModelWarn === 'function') _updateVideoModelWarn();
  if (typeof _updateGridVisibility === 'function') _updateGridVisibility();
}

// 前端隐藏的组件（保留 YAML 与历史任务，仅不在新建表单的勾选列表里显示）
const _HIDDEN_COMPONENTS = {
  llm: [],
  video: [],
};

const _SUPERSEDED_MODELS = [];
function _isSuperseded(file) {
  return _SUPERSEDED_MODELS.includes(stem(file));
}

// 视频组件展示顺序（同桶内）：15s 组按此序，其余各桶单独
const _VIDEO_ORDER = [
  'seedance_2_5', 'wan_3_0', 'minimax_h3', 'veo_3_1',
];

// LLM / Image 组件展示顺序：大致按公开榜单上的能力从强到弱，只影响表单里的显示顺序。
// 表外的组件（含将来新增的）排在末尾，按字母序兜底，保证新组件不会因为漏配顺序而消失。
//
// LLM 顺序参考 Artificial Analysis Intelligence Index：
// https://artificialanalysis.ai/evaluations/artificial-analysis-intelligence-index
// 榜单未收录的组件按"同族新版排在旧版之前"就位。
const _LLM_ORDER = [
  'claude_opus_4_8', 'gpt_5_5', 'gemini_3_1_pro',
  'qwen3_8_max', 'kimi_k2_6', 'deepseek_v4_1_flash', 'glm_5_1', 'doubao_seed_2_0_pro',
];
// Image 顺序参考 Artificial Analysis 文生图榜单（Image Arena）：
// https://artificialanalysis.ai/image/leaderboard/text-to-image
const _IMAGE_ORDER = [
  'gpt_image_2_5_sunburst', 'gpt_image_2', 'nano_banana_2', 'nano_banana_pro', 'seedream_5_pro',
];
const _COMPONENT_ORDER = { llm: _LLM_ORDER, image: _IMAGE_ORDER };

// 按 _COMPONENT_ORDER 给 items 排序（能力强→弱）；表外排末尾，字母序兜底。
function _orderComponents(items, group) {
  const ord = _COMPONENT_ORDER[group];
  if (!ord) return items;
  const rank = f => { const i = ord.indexOf(stem(f)); return i < 0 ? 9999 : i; };
  return items.slice().sort((a, b) => rank(a) - rank(b) || stem(a).localeCompare(stem(b)));
}

// 视频组件按「最长单镜时长」分桶渲染（桶按时长降序；桶内按 _VIDEO_ORDER）
function _renderVideoCheckboxesGrouped(el, items, defaults) {
  const groups = {};
  items.forEach(f => {
    const d = _videoMaxDuration(f);
    const key = (d == null) ? 'unknown' : String(d);
    (groups[key] = groups[key] || []).push(f);
  });
  const ord = f => { const i = _VIDEO_ORDER.indexOf(stem(f)); return i < 0 ? 999 : i; };
  const keys = Object.keys(groups).sort((a, b) => {
    if (a === 'unknown') return 1;
    if (b === 'unknown') return -1;
    return Number(b) - Number(a);
  });
  el.innerHTML = keys.map(k => {
    const arr = groups[k].slice().sort((a, b) => ord(a) - ord(b));
    const title = (k === 'unknown') ? '其他（未声明时长）' : `最长 ${k}s`;
    // 桶内有参考图上限的模型与无上限的模型分行展示：无 cap 的模型（如部分 Wan / Veo）
    // 另起一行（仅当本桶同时含 cap 模型时插入一次 flex 换行占位）。
    const _hasCapModel = arr.some(x => _videoRefCap(x) != null);
    let _brokeForNoCap = false;
    const chk = arr.map(f => {
      const tip = getApiTooltip('video', f);
      const cap = _videoRefCap(f);
      const capTag = (cap != null)
        ? ` <span style="opacity:.6;font-size:11px" title="输入参考图上限（max_reference_images）">(${cap})</span>`
        : '';
      let brk = '';
      if (cap == null && _hasCapModel && !_brokeForNoCap) {
        brk = '<div style="flex-basis:100%;height:0"></div>';
        _brokeForNoCap = true;
      }
      return brk + `<label class="checkbox-item" ${tip ? `title="${esc(tip)}"` : ''}><input type="checkbox" name="video" value="${esc(f)}" ${defaults.includes(f) ? 'checked' : ''} onchange="onModelCheckboxChange('video')"> ${esc(stem(f))}${capTag}</label>`;
    }).join('');
    return `<div style="width:100%;margin-bottom:4px"><div style="font-size:11px;color:var(--text-2);font-weight:600;margin:2px 0">${title}</div><div style="display:flex;flex-wrap:wrap">${chk}</div><div class="vid-bucket-warn" id="vidwarn-${k}" style="display:none;font-size:12px;color:var(--yellow);line-height:1.6;margin:2px 0 0 4px"></div></div>`;
  }).join('');
}

// 某视频组件命中的警告文案列表（msg 可含 HTML，调用方勿 esc）
function _videoWarningsFor(file) {
  return _VIDEO_WARNINGS.filter(w => file.includes(w.match)).map(w => w.msg);
}

function renderCheckboxes(containerId, items, group, defaults) {
  const el = document.getElementById(containerId);
  if (el.children.length) return;
  const _hidden = _HIDDEN_COMPONENTS[group] || [];
  items = items.filter(f => !_hidden.includes(f));
  if (group === 'video') {
    _renderVideoCheckboxesGrouped(el, items, defaults);
    _updateVideoModelWarn();
    _updateGridVisibility();
    // 渲染后按当前风格立即锁定不建议的视频模型（discouraged_video → 剔除）。
    if (typeof _applyDiscouragedVideoLock === 'function') _applyDiscouragedVideoLock();
    return;
  }
  items = _orderComponents(items, group);
  el.innerHTML = items.map(f => {
    const tip = getApiTooltip(group, f);
    const capNote = (group === 'image' && typeof _imageRefCapNote === 'function') ? _imageRefCapNote(f) : '';
    return `<label class="checkbox-item" ${tip ? `title="${esc(tip)}"` : ''}>
    <input type="checkbox" name="${group}" value="${f}" ${defaults.includes(f) ? 'checked' : ''} onchange="onModelCheckboxChange('${group}')">
    ${esc(stem(f))}${capNote}
  </label>`;
  }).join('');
  if (group === 'video') { _updateVideoModelWarn(); _updateGridVisibility(); _updateVideoBucketLock(); }
}

// 视频模型对比阶段（dim=video）：复用同一份上游分镜/帧，不同时长桶的分镜从设计阶段就不同 →
// 一次视频模型对比只能选同一个时长桶的视频模型。一旦勾选了某桶模型，实时把「其它桶」的视频
// 复选框置灰禁用（title 说明）；切走视频模型对比维度 / 未开分桶 / 取消全部勾选 → 解除锁定。
// 仅作用于 dim=video：全流程对比(dim=full)允许跨桶（按桶自动拆分），不锁。
function _updateVideoBucketLock() {
  const boxes = [...document.querySelectorAll('input[name="video"]')];
  const unlock = (b) => {
    if (b.dataset._bucketLocked === '1') {
      b.disabled = false;
      b.dataset._bucketLocked = '';
      const lbl = b.closest('.checkbox-item');
      if (lbl) { lbl.style.opacity = ''; lbl.title = lbl.dataset._origTitle || ''; }
    }
  };
  const isVideoDim = (typeof _sdBenchmarkDim === 'function') && _sdBenchmarkDim() === 'video';
  const tieringOn = (typeof _durationTieringActive === 'function') && _durationTieringActive();
  if (!isVideoDim) { boxes.forEach(unlock); return; }
  // 分桶配置未就绪：懒加载后重入（避免误判为"未分桶"而不锁）。
  if (!tieringOn) {
    if (typeof _isShortDramaMode === 'function' && _isShortDramaMode()
        && !Array.isArray(state._durationTiers) && typeof _ensureDurationTiers === 'function') {
      _ensureDurationTiers(_updateVideoBucketLock);
    }
    boxes.forEach(unlock);
    return;
  }
  const tiers = state._durationTiers;
  const bucketOf = (v) => {
    const hit = _resolveDurationTier(v, tiers);
    if (hit) return `tier:${hit.name}`;
    const mx = _videoMaxSupportedAll(v);
    return `dur:${mx != null ? mx : 'default'}`;
  };
  const selected = boxes.filter(b => b.checked).map(b => b.value);
  if (!selected.length) { boxes.forEach(unlock); return; }
  const activeBucket = bucketOf(selected[0]);
  boxes.forEach(b => {
    const lbl = b.closest('.checkbox-item');
    if (!b.checked && bucketOf(b.value) !== activeBucket) {
      b.disabled = true;
      b.dataset._bucketLocked = '1';
      if (lbl) {
        if (lbl.dataset._origTitle == null) lbl.dataset._origTitle = lbl.title || '';
        lbl.style.opacity = '0.5';
        lbl.title = '视频模型对比阶段只能选同一时长桶的视频模型：已选了其它时长桶（如 10s/15s）的模型，本模型属于不同桶，暂不可选。请单独发起该桶的视频模型对比，或改用「全流程对比」。';
      }
    } else {
      unlock(b);
    }
  });
}

function onModelCheckboxChange(group) {
  if (group === 'video') {
    _updateVideoModelWarn();
    _updateGridVisibility();
    _updateVideoBucketLock();
    // 视频勾选一有变化就重新评估风格锁定 —— 用户手动勾回 / 批量默认勾回 discouraged 模型都会被再次剔除。
    if (typeof _applyDiscouragedVideoLock === 'function') _applyDiscouragedVideoLock();
  }
  // 全流程对比：勾选 LLM / Image 变化时同步刷新「指定固定 LLM/Image」下拉
  if ((group === 'llm' || group === 'image')
      && typeof _sdBenchmarkDim === 'function' && _sdBenchmarkDim() === 'full'
      && typeof _refreshSdFullFixedOptions === 'function') {
    _refreshSdFullFixedOptions();
  }
  // 并发数默认 = 勾选的组合数量（随模型勾选变化同步）
  if (typeof _syncParallelDefault === 'function') _syncParallelDefault();
}

const _VIDEO_WARNINGS = [
  { match: 'veo', msg: '该模型安全策略严格，容易失败' },
];

// 与后端 utils/requirement_hint.py::_VIDEO_FF2V_ONLY_SUBSTRINGS 同步维护
const _FF2V_ONLY_VIDEO_PATTERNS = [];

function _hasFf2vOnlyVideo(checkedValues) {
  return (checkedValues || []).some(v => _FF2V_ONLY_VIDEO_PATTERNS.some(p => v.includes(p)));
}

// 「视频时长感知分镜」与"高级视频模型"强绑定 — 即与下方 _GRID_SUPPORTED_VIDEO_PATTERNS
// 列表一致（当前: seedance_2_5 / wan_3_0 / minimax_h3）。
// 这些模型共同特点：
//   - 单段最大时长远超 5s（seedance_2_5=4~30s、wan_3_0=2~30s、minimax_h3=4~15s）；
//     不开「视频时长感知分镜」时 LLM 会按 5s 默认 pacing 拆 shot，单 shot 内容密度与
//     模型能力严重不匹配。
//   - 都是 refimg2v 多张参考图能力较强的模型，是当前
//     grid2v / keyframe2v / multiref2v 高级路线的承载体。
// UI 行为：
//   - 切换到 ↑ 列表中的任一模型 → 自动勾选 DAS（默认开启）。
//   - 切走 ↑ 列表（变成纯标准模型 / 多模型） → 自动取消勾选 DAS（与默认 OFF 一致）。
//   - 用户随时可手动 toggle，状态在不发生模型类别切换前保留。
//
// 与后端 pipelines/script2video_pipeline.py::_VIDEO_GEN_CLASSES_REQUIRING_DAS 同步维护
// （后端按 class_path 识别；前端按 yaml 文件名 substring 识别，对应关系：
//   seedance_2_5      → dramachain_agent.tools.VideoGeneratorSeedanceArkAPI
//   wan_3_0           → dramachain_agent.tools.VideoGeneratorWanDashScopeAPI
//   minimax_h3        → dramachain_agent.tools.VideoGeneratorMinimaxAPI）
// 注：直接复用 _GRID_SUPPORTED_VIDEO_PATTERNS 是 *设计上的强绑定*，不是巧合复用 —
// 避免两份名单各自漂移；若未来 DAS / 高级路线名单需要分离，再拆开。
function _hasDasAutoEnabledVideo(checkedValues) {
  return (checkedValues || []).some(v => _GRID_SUPPORTED_VIDEO_PATTERNS.some(p => v.includes(p)));
}

function _updateVideoModelWarn() {
  const checked = [...document.querySelectorAll('input[name="video"]:checked')].map(i => i.value);
  // 清空所有桶下警告区
  document.querySelectorAll('.vid-bucket-warn').forEach(d => { d.innerHTML = ''; d.style.display = 'none'; });
  // 按桶聚合「选中模型」的警告（带模型名），展示在各桶下方
  const byBucket = {};
  checked.forEach(f => {
    const ws = _videoWarningsFor(f);
    if (!ws.length) return;
    const d = _videoMaxDuration(f);
    const key = (d == null) ? 'unknown' : String(d);
    (byBucket[key] = byBucket[key] || []).push({ name: stem(f), ws });
  });
  let anyBucketEl = false;
  for (const [key, models] of Object.entries(byBucket)) {
    const el = document.getElementById('vidwarn-' + key);
    if (!el) continue;
    anyBucketEl = true;
    el.innerHTML = models
      .map(m => m.ws.map(w => `⚠ <b>${esc(m.name)}</b>：${w}`).join('<br>'))
      .join('<br>');
    el.style.display = '';
  }
  // 兼容兜底：若分桶警告区不存在（旧 DOM），回退到原全局警告区
  const warnEl = document.getElementById('video-model-warn');
  if (warnEl) {
    if (!anyBucketEl && document.querySelectorAll('.vid-bucket-warn').length === 0) {
      const msgs = [];
      for (const w of _VIDEO_WARNINGS) {
        if (checked.some(v => v.includes(w.match))) msgs.push(w.msg);
      }
      warnEl.innerHTML = msgs.map(m => '⚠ ' + m).join('<br>');
      warnEl.style.display = msgs.length ? '' : 'none';
    } else {
      warnEl.style.display = 'none';
    }
  }
  _syncDurationAwareStoryboard(checked);
  _updateGridVisibility(checked);
}

// ── 高级视频模式（standard / grid / multiref）三选一 radio
//    grid_block 仅当至少有一个支持 refimg2v 多张图输入的视频模型被勾选时显示；
//    选 grid 时显示路线 A/B 子选项；选 multiref 时显示说明文案；选 standard 隐藏所有子区。
//
// 当前支持高级模式（refimg2v 接受多张参考图）的视频模型：
//   - seedance_2_5    (max_reference_images=30，方舟官方原生协议，单段 4~30s)
//   - minimax_h3      (max_reference_images=9，官方原生协议，单段 4~15s)
//   - wan_3_0         (max_reference_images=10，百炼官方原生协议，单段 2~30s)
// 与 configs/components/video/<model>.yaml 顶层的 max_reference_images 字段对应。
//
// 这是"显示高级模式整块（grid / multiref）"的兜底白名单——任意一种高级模式
// 可用即显示 grid-feature-block。grid2v / keyframe2v / multiref2v 各自子白名单
// 见下方常量。
const _GRID_SUPPORTED_VIDEO_PATTERNS = ['seedance_2_5', 'wan_3_0', 'minimax_h3'];

// 支持 grid2v（路线 A：多宫格合成图切片喂入 → refimg2v）的视频模型。
// 判据 = 各模型 YAML 声明的 refimg2v 参考图上限 max_reference_images：
//   - seedance_2_5 = 30 → 可 2×2 或 3×3（余量最大）；
//   - minimax_h3 = 9 → 可 2×2 或 3×3；
//   - wan_3_0 = 10 → 可 2×2 或 3×3（余 1 张）。
// 参考图上限 < 9 的模型由 pipeline 强制 2×2。
const _GRID2V_SUPPORTED_VIDEO_PATTERNS = ['seedance_2_5', 'wan_3_0', 'minimax_h3'];

// grid2v 下「只能 2×2」的视频模型：refimg2v 参考图上限 < 9，无法容纳 3×3 的 9 张
// 切片，pipeline 会强制按 2×2（4 格）规划/生成。这里不禁用 grid2v，只在 UI 提醒。
const _GRID2V_2X2_ONLY_VIDEO_PATTERNS = [];

function _getAdvancedMode() {
  const r = document.querySelector('input[name="advanced-mode"]:checked');
  return (r && r.value) || 'standard';
}

function _updateGridVisibility(checkedValues) {
  const block = document.getElementById('grid-feature-block');
  if (!block) return;
  const checked = Array.isArray(checkedValues)
    ? checkedValues
    : [...document.querySelectorAll('input[name="video"]:checked')].map(i => i.value);
  const supported = checked.some(v =>
    _GRID_SUPPORTED_VIDEO_PATTERNS.some(p => v.includes(p))
  );
  block.style.display = supported ? '' : 'none';

  // 视频模型不支持时，强制把高级模式重置为 standard
  if (!supported) {
    const std = document.querySelector('input[name="advanced-mode"][value="standard"]');
    if (std) std.checked = true;
  }

  // grid2v 子路线特殊白名单：选中的视频模型至少有一个能跑 grid2v 才允许；否则
  // 禁用 grid2v radio + 自动切到 keyframe2v（保持 grid 模式可用）。
  //
  // ⚠️ 复用锁定优先：当 advanced-mode 被复用源锁定时（任一 advanced-mode radio
  // disabled），grid-strategy radio 已由 _lockAdvancedMode 全部锁定到源任务路线，
  // 这里就不要按视频模型白名单去重置 disabled / 切换 checked，否则会把锁解开 +
  // 偷偷换路线（例如锁定 keyframe2v 时本函数把 grid2v radio re-enable 又重新可选）。
  const _isReuseLocked = !!document.querySelector('input[name="advanced-mode"]:disabled');
  const _grid2vAllowed = checked.some(v =>
    _GRID2V_SUPPORTED_VIDEO_PATTERNS.some(p => v.includes(p))
  );
  const _grid2vRadio = document.querySelector('input[name="grid-strategy"][value="grid2v"]');
  const _kf2vRadio   = document.querySelector('input[name="grid-strategy"][value="keyframe2v"]');
  if (_grid2vRadio && !_isReuseLocked) {
    _grid2vRadio.disabled = !_grid2vAllowed;
    const _label = _grid2vRadio.closest('label');
    if (_label) {
      _label.title = _grid2vAllowed
        ? ''
        : '所选视频模型不支持 grid2v。请改用 keyframe2v 路线，或更换为 seedance_2_5 / wan_3_0 / minimax_h3。';
      _label.style.opacity = _grid2vAllowed ? '' : '0.5';
    }
    // 如当前已选 grid2v 但不再允许，自动切到 keyframe2v。
    if (!_grid2vAllowed && _grid2vRadio.checked && _kf2vRadio) {
      _kf2vRadio.checked = true;
    }
  }

  // grid2v「只能 2×2」提醒：选中参考图上限 < 9 的模型时提示（不禁用）。
  const _grid2v2x2Only = checked.some(v =>
    _GRID2V_2X2_ONLY_VIDEO_PATTERNS.some(p => v.includes(p))
  );
  const _note2x2 = document.getElementById('grid2v-2x2-note');
  if (_note2x2) {
    _note2x2.style.display = (_grid2v2x2Only && _grid2vAllowed) ? '' : 'none';
  }

  const mode = _getAdvancedMode();
  // smartref 是 multiref 家族（跳过帧图、用关键元素参考图），UI 行为与 multiref 一致。
  const _isMultirefFamily = (mode === 'multiref' || mode === 'smartref');
  const gridRouteRow = document.getElementById('grid-route-row');
  const multirefInfoRow = document.getElementById('multiref-info-row');
  const smartrefInfoRow = document.getElementById('smartref-info-row');
  if (gridRouteRow) gridRouteRow.style.display = (mode === 'grid') ? '' : 'none';
  if (multirefInfoRow) multirefInfoRow.style.display = (mode === 'multiref') ? '' : 'none';
  if (smartrefInfoRow) smartrefInfoRow.style.display = (mode === 'smartref') ? '' : 'none';

  // 多参考家族（multiref / smartref）：隐藏 frame-only 控件
  const frameCandGroup = document.getElementById('f-frame-cand-group');
  if (frameCandGroup) frameCandGroup.style.display = _isMultirefFamily ? 'none' : '';

  // multiref 模式：把"分镜帧图后停止" / "复用角色图+首尾帧"等帧图相关 option
  // 改写为对应 multiref 语义；切回其它模式时还原。
  _updateAdvancedModeLabels(mode);
}

// 在「截止阶段」「reuse 选项」「share 选项」等下拉里把"首尾帧 / 分镜帧图"
// 文案按当前高级模式改写：
//   - standard：保持原始「首尾帧 / 分镜帧图」
//   - grid：    改为「分镜宫格合成图」（grid2v / keyframe2v 两条路都最终
//                生成宫格合成图作为 refimg2v 的视觉锚点；上层进度/Tab
//                统一展示为「分镜关键帧」，但下拉里仍保留产物名以便复用判断）
//   - multiref：改为「关键元素图 / 关键元素阶段」；characters 阶段也额外
//                合并展示"+ 元素图"（pipeline 在该阶段同时生成 character_portraits/
//                与 key_elements/，复用时一同携带）
function _frameStageNouns(mode, gridStrategy) {
  // smartref 复用 multiref 的产物语义（关键元素图 + 跳过帧图），文案共用；
  // 视频复用文案额外标注"仅 smartref 源"约束。
  // multiref/smartref 没有 shot 级帧图（角色图/元素图都在任务顶层、characters
  // 档已整目录拷走）。所以 characters→frames 这一步只多复用「分镜设计 + 摄像机树」
  // 这类纯文本/JSON（storyboard.json + camera_tree.json + shot_description.json），
  // 不是像素帧素材。文案据此明确：characters 档会重跑分镜文本，frames 档复用分镜设计。
  if (mode === 'smartref') return {
    short: '关键元素图',
    stop: '关键元素图后停止',
    reuseCharacters: '复用角色图 + 元素图（重跑分镜设计 + 视频）',
    reuseFrames: '复用角色图 + 元素图 + 分镜设计(摄像机树)（只重跑视频）',
    reuseVideos: '复用角色图 + 元素图 + 分镜设计 + 视频数据',
  };
  if (mode === 'multiref') return {
    short: '关键元素图',
    stop: '关键元素图后停止',
    reuseCharacters: '复用角色图 + 元素图（重跑分镜设计 + 视频）',
    reuseFrames: '复用角色图 + 元素图 + 分镜设计(摄像机树)（只重跑视频）',
    reuseVideos: '复用角色图 + 元素图 + 分镜设计 + 视频数据',
  };
  if (mode === 'grid') {
    // grid 模式下两条子路线产物完全不同 — 落到下拉 label 也要区分：
    //   grid2v   = 路线 A：单张 composite_grid.png（视频参考图本体）
    //   keyframe2v = 路线 B：N 张独立 grid_panels/panel_<n>.png（视频参考图本体），无 composite
    const _strat = String(gridStrategy || 'grid2v').trim().toLowerCase();
    if (_strat === 'keyframe2v') {
      return {
        short: '分镜关键帧',
        stop: '分镜关键帧后停止',
        reuseCharacters: '复用角色图 + 场景图（重跑关键帧+视频）',
        reuseFrames: '复用角色图 + 场景图 + 分镜关键帧（只重跑视频）',
        reuseVideos: '复用角色图 + 场景图 + 分镜关键帧 + 视频数据',
      };
    }
    return {
      short: '分镜宫格合成图',
      stop: '分镜宫格合成图后停止',
      reuseCharacters: '复用角色图 + 场景图（重跑宫格合成图+视频）',
      reuseFrames: '复用角色图 + 场景图 + 分镜宫格合成图（只重跑视频）',
      reuseVideos: '复用角色图 + 场景图 + 分镜宫格合成图 + 视频数据',
    };
  }
  return {
    short: '首尾帧',
    stop: '分镜帧图后停止',
    reuseCharacters: '复用角色图（重跑帧图+视频）',
    reuseFrames: '复用角色图 + 首尾帧数据',
    reuseVideos: '复用角色图 + 首尾帧 + 视频数据',
  };
}

function _updateAdvancedModeLabels(mode, gridStrategy) {
  const eff = mode || _getAdvancedMode();
  // grid 模式下若未显式传 strategy，从 radio 当前选中态读出
  let _strat = gridStrategy;
  if (eff === 'grid' && !_strat) {
    const _r = document.querySelector('input[name="grid-strategy"]:checked');
    _strat = (_r && _r.value) || 'grid2v';
  }
  const nouns = _frameStageNouns(eff, _strat);
  const _replaceLabel = (selectId, valueToLabel) => {
    const sel = document.getElementById(selectId);
    if (!sel) return;
    Array.from(sel.options).forEach(opt => {
      const newLabel = valueToLabel[opt.value];
      if (newLabel) opt.textContent = newLabel;
    });
  };
  // 截止阶段下拉（自定义 + shared 都共用）
  const stopMap = { 'frames': nouns.stop, 'videos': '分镜视频后停止' };
  _replaceLabel('f-stop', stopMap);
  _replaceLabel('f-stop-shared', stopMap);
  // 复用旧任务产物 / share_stage 下拉
  const reuseMap = {
    'characters': nouns.reuseCharacters,
    'frames': nouns.reuseFrames,
    'videos': nouns.reuseVideos,
  };
  _replaceLabel('f-reuse-stage', reuseMap);
  _replaceLabel('f-reuse-stage-shared', reuseMap);
  _replaceLabel('asm-share-stage', reuseMap);
}

// 给 advanced-mode 三个 radio 绑定一次 change 监听（懒绑定，幂等）
function _bindGridEnabledToggle() {
  const radios = document.querySelectorAll('input[name="advanced-mode"]');
  radios.forEach(r => {
    if (r.dataset._bound === '1') return;
    r.dataset._bound = '1';
    r.addEventListener('change', () => {
      _updateGridVisibility();
      // 范式切换影响「统一参考图 cap」选项可见性（仅高级范式 grid/multiref/smartref 显示）。
      if (typeof _updateCrossBucketWarn === 'function') _updateCrossBucketWarn();
      // 家族内（multiref ↔ smartref）切换时，按"视频复用仅同模式"动态置灰 videos 档
      if (typeof _refreshReuseStageOptions === 'function') _refreshReuseStageOptions();
      // 短剧生成 + 全流程对比：按所选生成模式批量预填组件 + 固定 LLM/Image + 对象存储。
      if (typeof _isSdFullProbe === 'function' && _isSdFullProbe()) _sdFullApplyDefaults();
      // 增补模型对比：挂靠的 full_probe 按「剧本 + 生成模式」匹配，切换生成模式后需刷新候选。
      if (typeof _sdBenchmarkDim === 'function' && _sdBenchmarkDim() === 'augment'
          && typeof _refreshAugmentProbes === 'function') {
        _refreshAugmentProbes();
      }
    });
  });
  // 宫格路线 radio（grid2v / keyframe2v）：增补对比维度下切换也要刷新候选（子路线区分匹配）。
  document.querySelectorAll('input[name="grid-strategy"]').forEach(r => {
    if (r.dataset._augBound === '1') return;
    r.dataset._augBound = '1';
    r.addEventListener('change', () => {
      if (typeof _sdBenchmarkDim === 'function' && _sdBenchmarkDim() === 'augment'
          && typeof _refreshAugmentProbes === 'function') {
        _refreshAugmentProbes();
      }
    });
  });
}

// 「视频时长感知分镜」(DAS) 复选框 — 与"高级视频模型"双向强绑定：
//   - 进入高级模型态（任一选中视频 ∈ _GRID_SUPPORTED_VIDEO_PATTERNS） → 自动勾选；
//   - 离开高级模型态（切到纯标准模型 / 全部取消） → 自动取消勾选；
//   - 上述自动行为只在 *边沿切换* 那一次触发（用 dataset.dasAutoModel 记上次状态），
//     之后用户随时可手动 toggle，不会被覆盖；
//   - 多视频模型 *且含非高级模型* → 强制 disabled+OFF（共享分镜阶段无法兼顾不同
//     时长能力）；若多个均为高级模型，则全部具备长时长能力，DAS 可统一启用，按
//     单一高级模型同样的"自动勾选 + 用户可改"规则处理；
//   - ff2v_only 但非高级模型 → 仍走"非高级模型"分支自动 OFF，且
//     hint 文案额外标注"不适合开启"，change 时弹 toast。
function _syncDurationAwareStoryboard(checkedValues) {
  const cb = document.getElementById('f-duration-aware-storyboard');
  const hint = document.getElementById('duration-aware-storyboard-hint');
  if (!cb) return;
  _bindDurationAwareStoryboardWarning();
  const checked = Array.isArray(checkedValues) ? checkedValues : [];
  const videoCount = checked.length;
  // 所有选中的视频是否全部属于高级模型 — 用于判定"多模型且全部高级"的放行场景。
  // 空数组也算 false，避免空选时被误判为"全部高级"。
  const _isAdvancedVal = v => _GRID_SUPPORTED_VIDEO_PATTERNS.some(p => v.includes(p));
  const allAdvanced = videoCount > 0 && checked.every(_isAdvancedVal);
  // 跨桶（多视频时长能力不一致）不再禁用 DAS —— 改为「允许 + 提醒 + 自选最长时长」
  // （见 _updateCrossBucketWarn / max_shot_duration_override）。故此处恒为 false。
  const disabledByMixedMulti = false;
  const isAdvanced = _hasDasAutoEnabledVideo(checked);  // 含 ≥1 高级模型
  const isFf2vOnly = _hasFf2vOnlyVideo(checked);
  // 「非高级 & ff2v_only」= 不在高级名单中、且 YAML 声明仅支持首帧生视频的模型。
  const isFf2vOnlyNonAdvanced = isFf2vOnly && !isAdvanced;
  const wasAdvanced = cb.dataset.dasAutoModel === '1';
  cb.disabled = disabledByMixedMulti;
  // 复用既有 dataset 字段名（dasAutoModel）跟踪"上次是否处于高级模型态"，便于和
  // fillFormFromConfig / _resetNewFormToDefaults 已有的复位逻辑无缝衔接。
  // 注：mixed-multi（disabled+强制 OFF）期间不算"处于高级模型态"，否则用户把非高级
  // 那个视频再取消、回到单一高级模型时，wasAdvanced='1' 会让边沿规则不触发，DAS
  // 维持上次被强制的 OFF 状态，而非自动回弹到默认 ON。
  cb.dataset.dasAutoModel = (isAdvanced && !disabledByMixedMulti) ? '1' : '';
  cb.dataset.ff2vOnlyModel = isFf2vOnlyNonAdvanced ? '1' : '';
  const _label = cb.closest('label');
  let hintMsg = '';
  if (disabledByMixedMulti) {
    cb.checked = false;
    if (_label) {
      _label.style.opacity = '0.45';
      _label.style.cursor = 'not-allowed';
      _label.title = '多视频模型且含非高级模型时不支持：分镜设计在共享阶段执行，无法兼顾不同时长能力（多个均为高级模型时可启用）';
    }
    hintMsg = '⚠ 多视频模型且含非高级模型时无法开启「视频时长感知分镜」：分镜设计在共享阶段执行，无法统一优化。若选中的多个视频模型全部为高级模型（seedance_2_5 / wan_3_0 / minimax_h3），则可统一启用。';
  } else {
    if (_label) {
      _label.style.opacity = '';
      _label.style.cursor = '';
    }
    if (isAdvanced) {
      // 进入高级模型态：上次不是 → 这次是，就自动勾选；用户已手动取消则不强覆盖。
      // 此分支也覆盖"多个均为高级模型"的情况（allAdvanced && videoCount>1）。
      if (!wasAdvanced) cb.checked = true;
      if (_label) _label.title = videoCount > 1
        ? '所选多个视频模型均为高级视频模型（长时长 + 多参考图能力强），分镜阶段可按统一长时长能力优化'
        : '该视频模型属于高级视频模型（单段时长能力较强 + 多参考图能力强），强烈建议开启以便 LLM 按模型时长能力优化分镜';
      hintMsg = videoCount > 1
        ? '✓ 所选多个视频模型全部为高级视频模型，已自动勾选「视频时长感知分镜」（可手动取消）'
        : '✓ 已选择高级视频模型，已自动勾选「视频时长感知分镜」（可手动取消）';
    } else {
      // 离开高级模型态：上次是 → 这次不是，就自动取消勾选（与默认 OFF 一致）；
      // 平时（一直非高级）不主动改 cb.checked，保留用户的手动选择。
      if (wasAdvanced) cb.checked = false;
      if (isFf2vOnlyNonAdvanced) {
        if (_label) _label.title = '该视频模型仅支持首帧生视频，建议关闭以便 LLM 拆分更多 shot 分镜文本';
        hintMsg = '⚠ 该视频模型不适合开启时长感知分镜功能';
      } else {
        if (_label) _label.title = '';
      }
    }
  }
  if (hint) {
    hint.style.display = hintMsg ? '' : 'none';
    if (hintMsg) hint.textContent = hintMsg;
  }
  _updateCrossBucketWarn();
}

function _bindDurationAwareStoryboardWarning() {
  const cb = document.getElementById('f-duration-aware-storyboard');
  if (!cb || cb.dataset.ff2vWarnBound === '1') return;
  cb.dataset.ff2vWarnBound = '1';
  cb.addEventListener('change', () => {
    // 仅对"非高级 & ff2v_only"模型在用户主动勾选时给出反向提示。
    if (cb.checked && cb.dataset.ff2vOnlyModel === '1' && cb.dataset.dasAutoModel !== '1') {
      toast('该模型不支持首尾帧生视频，只能基于首帧生视频形成短剧，更适合关闭【视频时长感知分镜】开关来生成更多分镜描述文本提高效果', 'info');
    }
    _updateCrossBucketWarn();
  });
}

// 视频模型 DAS 生效的「单镜最长时长」（与 pipeline._compute_max_shot_duration 同逻辑：
// 字典优先 flf2v 的 max，否则取各模式 max 的最小值；列表取 max）。读不到返回 null。
// 视频模型的输入参考图上限（refimg2v 的 max_reference_images）。未声明返回 null。
function _videoRefCap(file) {
  const p = (((state.compParams || {}).video) || {})[file] || {};
  const c = p.max_reference_images;
  return (typeof c === 'number' && c > 0) ? c : null;
}

function _videoMaxDuration(file) {
  const p = (((state.compParams || {}).video) || {})[file] || {};
  const sd = p.supported_durations;
  if (sd == null) return null;
  if (Array.isArray(sd)) return sd.length ? Math.max(...sd) : null;
  if (typeof sd === 'object') {
    if (Array.isArray(sd.flf2v) && sd.flf2v.length) return Math.max(...sd.flf2v);
    const maxes = Object.values(sd).filter(v => Array.isArray(v) && v.length).map(v => Math.max(...v));
    return maxes.length ? Math.min(...maxes) : null;
  }
  return null;
}

// ── 短剧批量任务：时长分桶配置（configs/short_drama_duration_tiers.yaml，经 API 暴露）──
// 懒加载缓存到 state._durationTiers（数组；空数组=未启用，回退按 max 自动分桶）。
function _ensureDurationTiers(cb) {
  if (Array.isArray(state._durationTiers)) { if (cb) cb(); return; }
  if (state._durationTiersLoading) return;
  state._durationTiersLoading = true;
  api('/api/short-drama/duration-tiers')
    .then(r => { state._durationTiers = (r && r.tiers) || []; })
    .catch(() => { state._durationTiers = []; })
    .finally(() => { state._durationTiersLoading = false; if (cb) cb(); });
}

// 当前是否「短剧批量任务」模式（script-mode = short_drama）。
function _isShortDramaMode() {
  return ((document.querySelector('input[name="script-mode"]:checked') || {}).value) === 'short_drama';
}

// 视频模型「最大可用秒数」（取所有档位/模式的最大值），与后端 _max_supported_duration 一致；
// 用于 tier 的 max_supported_eq 匹配——区别于 _videoMaxDuration 的 flf2v 优先/取 min 语义。
function _videoMaxSupportedAll(file) {
  const p = (((state.compParams || {}).video) || {})[file] || {};
  const sd = p.supported_durations;
  let vals = [];
  if (Array.isArray(sd)) vals = sd;
  else if (sd && typeof sd === 'object') Object.values(sd).forEach(v => { if (Array.isArray(v)) vals = vals.concat(v); });
  vals = vals.filter(x => typeof x === 'number');
  return vals.length ? Math.max(...vals) : null;
}

// 把视频模型映射到 tier（与后端 _resolve_duration_tier 一致：先 models 列表，再 max_supported_eq）。
function _resolveDurationTier(file, tiers) {
  if (!tiers || !tiers.length) return null;
  const s = stem(file);
  for (const t of tiers) {
    if ((t.models || []).map(stem).includes(s)) return { name: t.name, duration: t.duration };
  }
  const md = _videoMaxSupportedAll(file);
  if (md != null) for (const t of tiers) {
    if (t.max_supported_eq != null && md === t.max_supported_eq) return { name: t.name, duration: t.duration };
  }
  return null;
}

// 短剧批量任务 + 已配置 tier 时为 true：分镜时长由各桶决定，不再用单一 override。
function _durationTieringActive() {
  return _isShortDramaMode() && Array.isArray(state._durationTiers) && state._durationTiers.length > 0;
}

// DAS 开启时：短剧批量任务按时长分桶展示；其它模式跨桶（最长时长不一致）时让用户自选统一最长单镜时长。
function _updateCrossBucketWarn() {
  const wrap = document.getElementById('das-crossbucket');
  if (!wrap) return;
  const selBox = document.getElementById('das-crossbucket-select');
  const tierBox = document.getElementById('das-crossbucket-tiers');
  const note = document.getElementById('das-crossbucket-note');
  const das = document.getElementById('f-duration-aware-storyboard');
  const dasOn = das && das.checked && !das.disabled;
  const vids = [...document.querySelectorAll('input[name="video"]:checked')].map(i => i.value);
  // 统一参考图 cap 选项：默认隐藏，仅在「短剧批量任务 tier 分桶 + 高级范式」分支显式开启。
  const capBox = document.getElementById('das-unified-cap');
  if (capBox) capBox.style.display = 'none';

  // 短剧批量任务：按 tier 桶展示（配置未就绪时懒加载后重入本函数）。
  if (dasOn && vids.length && _isShortDramaMode()) {
    if (!Array.isArray(state._durationTiers)) _ensureDurationTiers(_updateCrossBucketWarn);
    if (_durationTieringActive()) {
      const tiers = state._durationTiers;
      const groups = new Map();  // key -> {label, duration, items:[{name,max}]}
      let anyCapped = false;
      vids.forEach(v => {
        const hit = _resolveDurationTier(v, tiers);
        const mx = _videoMaxSupportedAll(v);
        let key, g;
        if (hit) {
          key = `tier:${hit.name}`;
          g = groups.get(key) || { label: `${hit.duration}s 桶`, duration: hit.duration, items: [] };
          if (mx != null && mx < hit.duration) anyCapped = true;
        } else {
          key = `auto:${mx}`;
          g = groups.get(key) || { label: `自动桶（最长 ${mx ?? '?'}s）`, duration: mx, items: [] };
        }
        g.items.push({ name: stem(v), max: mx });
        groups.set(key, g);
      });
      const ordered = [...groups.values()].sort((a, b) => (b.duration || 0) - (a.duration || 0));
      const rows = ordered.map(g => {
        const models = g.items.map(it => `${it.name}(${it.max ?? '?'}s)`).join('、');
        return `<div style="margin-top:3px">• <b>${g.label}</b>：${models}</div>`;
      }).join('');
      if (note) note.textContent = '短剧批量任务已按时长分桶：同桶模型共享 LLM 与图像（首尾帧），仅视频阶段分叉；开启「时长感知分镜」时各桶按其桶时长设计分镜。';
      if (selBox) selBox.style.display = 'none';
      if (tierBox) {
        tierBox.style.display = '';
        tierBox.innerHTML = rows + (anyCapped
          ? '<div style="margin-top:5px;color:var(--text-2)">ⓘ 桶内模型实际单镜时长受各自能力上限约束（如 veo_3_1 封顶 8s），视频阶段会自动收敛到该模型支持的最近档位。</div>'
          : '');
      }
      // 高级范式（宫格 / 多参考图）下额外提供「统一参考图 cap」：把同桶视频模型的参考图上限
      // 统一收敛（默认 7），使能力不同的高级模型合并到一个桶、共享同一份参考图 bundle。
      if (capBox) {
        const _m = (typeof _getAdvancedMode === 'function') ? _getAdvancedMode() : null;
        capBox.style.display = (_m === 'grid' || _m === 'multiref' || _m === 'smartref') ? '' : 'none';
      }
      wrap.style.display = '';
      return;
    }
  }

  // 其它模式：保留原「跨桶 → 自选统一最长单镜时长」行为。
  if (selBox) selBox.style.display = '';
  if (tierBox) { tierBox.style.display = 'none'; tierBox.innerHTML = ''; }
  const maxes = vids.map(_videoMaxDuration).filter(v => v != null);
  const distinct = [...new Set(maxes)].sort((a, b) => a - b);
  if (dasOn && distinct.length > 1) {
    wrap.style.display = '';
    const sel = document.getElementById('f-max-shot-duration');
    const sig = distinct.join(',');
    if (sel && sel.dataset.sig !== sig) {
      sel.dataset.sig = sig;
      sel.innerHTML = distinct.map((d, i) => `<option value="${d}"${i === 0 ? ' selected' : ''}>${d}s</option>`).join('');
    }
    if (note) {
      const names = vids.map(v => `${stem(v)}(${_videoMaxDuration(v) ?? '?'}s)`).join('、');
      note.textContent = `所选视频模型最长时长不一致：${names}。分镜将按你选择的最长单镜时长设计：`;
    }
  } else {
    wrap.style.display = 'none';
  }
}

// 跨桶时用户选定的分镜最长时长（仅在提醒可见时有效）；短剧批量任务 tier 分桶下返回 null
// （时长由后端按各桶 tier 时长决定，不能用单一 override 覆盖，否则会把所有模型并回一桶）。
function _maxShotDurationOverride() {
  if (_durationTieringActive()) return null;
  const wrap = document.getElementById('das-crossbucket');
  if (!wrap || wrap.style.display === 'none') return null;
  const selBox = document.getElementById('das-crossbucket-select');
  if (selBox && selBox.style.display === 'none') return null;
  const v = parseInt((document.getElementById('f-max-shot-duration') || {}).value);
  return v > 0 ? v : null;
}

// 短剧批量任务·高级范式「统一参考图 cap」：仅在 tier 分桶 + 高级范式（grid/multiref/smartref）下
// 生效（与 _updateCrossBucketWarn 里 das-unified-cap 的可见性一致）。返回 null = 不统一
// （按各模型 max_reference_images 能力分桶，现状行为）。后端按 min(模型 cap, 此值) 收敛。
function _refCapOverride() {
  if (!_durationTieringActive()) return null;
  const m = (typeof _getAdvancedMode === 'function') ? _getAdvancedMode() : null;
  if (m !== 'grid' && m !== 'multiref' && m !== 'smartref') return null;
  const sel = document.getElementById('f-unified-ref-cap');
  const v = sel ? sel.value : '7';
  if (!v || v === 'none') return null;
  const n = parseInt(v);
  return n > 0 ? n : null;
}

const _UNARCHIVED_KEY = '__unarchived__';
const _UNARCHIVED_LABEL = '未分组';

// Render one script row (shared by archive groups). episode 显示为「第N集」徽标。
function _renderScriptItem(s) {
  const isCustom = s._source === 'custom';
  const srcBadge = isCustom
    ? '<span class="script-src script-src-custom">自定义</span>'
    : '<span class="script-src script-src-builtin">内置</span>';
  const deleteBtn = isCustom
    ? `<button type="button" class="script-delete" onclick="event.stopPropagation();deleteScript('${esc(s.id)}')" title="删除此剧本" style="flex-shrink:0">&times;</button>`
    : '';
  const tags = s.tags && s.tags.length
    ? s.tags.map(t => '#' + esc(t)).join(' ')
    : '';
  const cats = [s.category1, s.category2, s.category3].filter(Boolean).join(' / ');
  const previewId = `sp_${s.id.replace(/[^a-zA-Z0-9]/g, '_')}`;
  const epBadge = (s.episode != null && s.episode !== '')
    ? `<span class="script-ep-badge">第${esc(String(s.episode))}集</span>` : '';

  const refN = (s.reference_images || []).length;
  const refBadge = refN ? `<span class="script-ref-badge">${refN}张参考图</span>` : '';

  return `<div class="script-item">
    <div class="script-item-header">
      <label class="script-item-label" onclick="event.stopPropagation()">
        <input type="checkbox" name="scripts" value="${esc(s.id)}" style="flex-shrink:0">
        ${epBadge}
        <span class="script-item-id">${esc(s.id)}</span>
        ${s.script_name ? `<span class="script-item-name">${esc(s.script_name)}</span>` : ''}
        ${srcBadge}${refBadge}
        ${tags ? `<span class="script-item-tags">${tags}</span>` : ''}
      </label>
      <button type="button" class="script-expand-btn" id="btn-${previewId}"
        onclick="toggleScriptPreview('${previewId}')">查看 ▾</button>
      <button type="button" class="script-expand-btn" onclick="event.stopPropagation();openMoveScript('${esc(s.id)}')" title="移入/移出分组">移组</button>
      <button type="button" class="script-expand-btn" onclick="event.stopPropagation();openScriptEditor('${esc(s.id)}')">编辑</button>
      ${deleteBtn}
    </div>
    <div id="${previewId}" class="script-preview" style="display:none">
      ${cats || s.tags && s.tags.length
        ? `<div class="script-preview-meta">${cats ? esc(cats) + '　' : ''}${tags}</div>`
        : ''}${refN ? `<div class="script-ref-images-grid" style="margin-bottom:8px">${(s.reference_images||[]).map((img,i) => `<div class="script-ref-img-item"><img src="${esc(img.preview_url||img.cos_url)}" alt="${esc(img.filename)}"><div class="script-ref-img-idx">#${i}</div><div class="script-ref-img-label">${esc(img.filename)}</div></div>`).join('')}</div>` : ''}${esc(s.script || '（暂无剧本内容）')}
    </div>
  </div>`;
}

// 收集所有已存在的归档名（去重、按字典序），供筛选下拉与添加表单 datalist 使用。
function _collectArchives() {
  const set = new Set();
  for (const s of (state.scripts || [])) {
    const a = (s.archive || '').trim();
    if (a) set.add(a);
  }
  return Array.from(set).sort((a, b) => a.localeCompare(b, 'zh'));
}

// 同步归档筛选下拉 + 添加表单的 datalist，保留当前选择。
function _syncArchiveControls() {
  const archives = _collectArchives();
  const filter = document.getElementById('archive-filter');
  if (filter) {
    const cur = filter.value;
    filter.innerHTML = '<option value="">全部</option>'
      + `<option value="${_UNARCHIVED_KEY}">${_UNARCHIVED_LABEL}</option>`
      + archives.map(a => `<option value="${esc(a)}">${esc(a)}</option>`).join('');
    // 当前选中的归档若已不存在则回落到「全部归档」
    filter.value = Array.from(filter.options).some(o => o.value === cur) ? cur : '';
  }
  const dl = document.getElementById('archive-options');
  if (dl) dl.innerHTML = archives.map(a => `<option value="${esc(a)}">`).join('');
}

// 下拉精确选归档时清空名称搜索框，避免两个筛选条件互相干扰。
function onArchiveFilterChange() {
  const filter = document.getElementById('archive-filter');
  const search = document.getElementById('archive-search');
  if (filter && filter.value && search) search.value = '';
  renderScriptCheckboxes();
}

function renderScriptCheckboxes() {
  const el = document.getElementById('ck-scripts');
  const countEl = document.getElementById('script-count');
  const builtinN = state.scripts.filter(s => s._source !== 'custom').length;
  const customN = state.scripts.filter(s => s._source === 'custom').length;
  if (countEl) countEl.textContent = `共 ${state.scripts.length} 个（内置 ${builtinN}，自定义 ${customN}）`;

  _syncArchiveControls();

  // 重渲染前记录已勾选 ID，渲染后恢复，避免切换筛选/刷新时丢失选择。
  const checkedIds = new Set(
    Array.from(el.querySelectorAll('input[name="scripts"]:checked')).map(cb => cb.value)
  );

  const filterVal = document.getElementById('archive-filter')?.value || '';

  // 按归档分组：未归档归到 _UNARCHIVED_KEY。
  const groups = new Map();
  for (const s of (state.scripts || [])) {
    const a = (s.archive || '').trim();
    const key = a || _UNARCHIVED_KEY;
    if (filterVal && filterVal !== key) continue;
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(s);
  }

  // 组内排序：有 episode 的在前并按集数升序，未设集数的按 id 排在后面。
  const epOf = s => (s.episode != null && s.episode !== '') ? Number(s.episode) : Infinity;
  for (const arr of groups.values()) {
    arr.sort((x, y) => (epOf(x) - epOf(y)) || String(x.id).localeCompare(String(y.id)));
  }

  // 组顺序：未归档置底，其余按归档名字典序。
  let orderedKeys = Array.from(groups.keys()).sort((a, b) => {
    if (a === _UNARCHIVED_KEY) return 1;
    if (b === _UNARCHIVED_KEY) return -1;
    return a.localeCompare(b, 'zh');
  });

  // 归档名搜索（子串、忽略大小写）：只保留名字匹配的归档组。
  const searchQuery = (document.getElementById('archive-search')?.value || '').trim().toLowerCase();
  if (searchQuery) {
    orderedKeys = orderedKeys.filter(k => {
      const name = k === _UNARCHIVED_KEY ? _UNARCHIVED_LABEL : k;
      return name.toLowerCase().includes(searchQuery);
    });
  }

  if (!orderedKeys.length) {
    el.innerHTML = `<div class="script-empty-hint">${searchQuery ? `没有名称包含「${esc(searchQuery)}」的分组` : '没有符合筛选条件的剧本'}</div>`;
    return;
  }

  // 归档默认折叠；仅当有搜索词或精确筛选时自动展开，方便定位结果。
  const groupsOpen = !!(searchQuery || filterVal);
  el.innerHTML = orderedKeys.map(key => {
    const arr = groups.get(key);
    const isReal = key !== _UNARCHIVED_KEY;
    const label = isReal ? esc(key) : _UNARCHIVED_LABEL;
    const items = arr.map(_renderScriptItem).join('');
    // 只有真实归档才提供重命名/解散；未归档组不提供。
    const actions = isReal
      ? `<span class="script-archive-actions" onclick="event.stopPropagation()">
           <button type="button" class="script-archive-act-btn" onclick="renameArchive('${esc(key)}')">重命名</button>
           <button type="button" class="script-archive-act-btn danger" onclick="dissolveArchive('${esc(key)}')">解散</button>
         </span>`
      : '';
    return `<details class="script-archive-group"${groupsOpen ? ' open' : ''}>
      <summary class="script-archive-summary">
        <span class="script-archive-name">${label}</span>
        <span class="script-archive-count">${arr.length}</span>
        ${actions}
      </summary>
      <div class="script-archive-items">${items}</div>
    </details>`;
  }).join('');

  // 恢复勾选状态
  el.querySelectorAll('input[name="scripts"]').forEach(cb => {
    if (checkedIds.has(cb.value)) cb.checked = true;
  });
}

function toggleScriptPreview(previewId) {
  const panel = document.getElementById(previewId);
  const btn = document.getElementById('btn-' + previewId);
  if (!panel) return;
  const open = panel.style.display !== 'none';
  panel.style.display = open ? 'none' : '';
  if (btn) {
    btn.textContent = open ? '查看 ▾' : '收起 ▴';
    btn.classList.toggle('open', !open);
  }
}

// 清空脚本列表的全部勾选（DOM 层）。renderScriptCheckboxes 在重渲染时会从
// 当前 DOM 读取已勾选项以便恢复，因此必须在 refreshScripts 之前清空，否则会被恢复回来。
function _clearScriptSelection() {
  document.querySelectorAll('#ck-scripts input[name="scripts"]').forEach(cb => { cb.checked = false; });
}

// ── 归档整理：把勾选剧本批量移入归档 ──────────────────────────
function openArchiveOrganizer() {
  // 解耦：分组整理在对话框内自带剧本选择器，不再依赖主列表「单集模式=手动选择」的勾选。
  // 若主列表恰好已勾选了一些，则作为预选项带入（手动选择模式下的连贯体验）。
  const preChecked = new Set(
    Array.from(document.querySelectorAll('#ck-scripts input[name="scripts"]:checked')).map(cb => cb.value)
  );
  const archives = _collectArchives();
  const overlay = document.createElement('div');
  overlay.className = 'fe-overlay';
  overlay.id = '_ao-overlay';
  overlay.innerHTML = `
    <div class="fe-dialog" style="max-width:520px" onclick="event.stopPropagation()">
      <div class="fe-header">
        <span>分组整理 — <span id="_ao-count">已选 ${preChecked.size}</span> 个剧本</span>
        <button class="fe-close-btn" onclick="document.getElementById('_ao-overlay')?.remove()">✕</button>
      </div>
      <div class="fe-body">
        <label class="fe-label">目标分组名称 <span style="font-size:11px;color:var(--text-2);font-weight:400">（留空 = 移出分组）</span></label>
        <input id="_ao-archive" class="fe-input" type="text" list="archive-options" placeholder="如：都市修仙系列"
          value="${archives.length === 1 ? esc(archives[0]) : ''}">
        <label class="fe-label" style="display:flex;align-items:center;gap:8px;margin-top:12px">
          <input id="_ao-autonum" type="checkbox" style="width:auto" onchange="document.getElementById('_ao-start').disabled=!this.checked">
          按勾选顺序自动编号集数
        </label>
        <input id="_ao-start" class="fe-input" type="number" min="1" step="1" value="1" disabled
          placeholder="起始集数" style="margin-top:6px">
        <div style="font-size:11px;color:var(--text-2);margin-top:6px">
          不勾选则只改分组、保留各剧本原有集数。自动编号按下方列表中勾选项的先后顺序。
        </div>

        <div style="display:flex;align-items:center;gap:8px;margin-top:14px">
          <label class="fe-label" style="margin:0">选择要整理的剧本</label>
          <input id="_ao-search" class="fe-input" type="text" placeholder="搜索剧本名 / 分组…" oninput="_aoFilterList()"
            style="flex:1;height:28px;padding:2px 8px">
          <button type="button" class="btn btn-sm" onclick="_aoSelectAll(true)">全选</button>
          <button type="button" class="btn btn-sm" onclick="_aoSelectAll(false)">全不选</button>
        </div>
        <div id="_ao-script-list" style="margin-top:6px;max-height:300px;overflow-y:auto;border:1px solid var(--border);border-radius:6px">
          ${_aoRenderList(preChecked)}
        </div>
      </div>
      <div class="fe-footer">
        <button class="btn" onclick="document.getElementById('_ao-overlay')?.remove()">取消</button>
        <button class="btn btn-primary" id="_ao-save-btn" onclick="submitArchiveOrganizer()">确认</button>
      </div>
    </div>`;
  overlay.addEventListener('click', e => { if (e.target === overlay) overlay.remove(); });
  document.body.appendChild(overlay);
}

// 渲染对话框内的剧本选择列表（全部剧本，带分组/集数徽标）。preChecked 为预选 id 集合。
function _aoRenderList(preChecked) {
  const list = state.scripts || [];
  if (!list.length) return `<div style="padding:12px;color:var(--text-2);font-size:13px">剧本库为空，请先「手动添加脚本」或「导入 JSON」。</div>`;
  return list.map(s => {
    const a = (s.archive || '').trim();
    const ep = (s.episode != null && s.episode !== '') ? `第${esc(String(s.episode))}集` : '';
    const tags = [a ? esc(a) : '', ep].filter(Boolean).join(' · ');
    const badge = tags ? `<span style="font-size:11px;color:var(--text-2);flex-shrink:0">${tags}</span>` : '';
    const checked = preChecked && preChecked.has(s.id) ? ' checked' : '';
    return `<label class="_ao-item" data-name="${esc((s.script_name || s.id) + ' ' + a)}"
        style="display:flex;align-items:center;gap:8px;padding:5px 8px;border-bottom:1px solid var(--border);cursor:pointer">
      <input type="checkbox" name="_ao-script" value="${esc(s.id)}"${checked} onchange="_aoUpdateCount()" style="width:auto;flex-shrink:0">
      <span style="flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${esc(s.script_name || s.id)}</span>
      ${badge}
    </label>`;
  }).join('');
}

function _aoUpdateCount() {
  const n = document.querySelectorAll('#_ao-script-list input[name="_ao-script"]:checked').length;
  const el = document.getElementById('_ao-count');
  if (el) el.textContent = `已选 ${n}`;
}

function _aoSelectAll(checked) {
  // 仅对当前可见（未被搜索过滤）的项操作。
  document.querySelectorAll('#_ao-script-list ._ao-item').forEach(item => {
    if (item.style.display === 'none') return;
    const cb = item.querySelector('input[name="_ao-script"]');
    if (cb) cb.checked = checked;
  });
  _aoUpdateCount();
}

function _aoFilterList() {
  const q = (document.getElementById('_ao-search')?.value || '').trim().toLowerCase();
  document.querySelectorAll('#_ao-script-list ._ao-item').forEach(item => {
    const name = (item.getAttribute('data-name') || '').toLowerCase();
    item.style.display = (!q || name.includes(q)) ? '' : 'none';
  });
}

async function submitArchiveOrganizer() {
  const ids = Array.from(document.querySelectorAll('#_ao-script-list input[name="_ao-script"]:checked')).map(cb => cb.value);
  if (!ids.length) { toast('请在列表中勾选要整理的剧本', 'info'); return; }
  const archive = document.getElementById('_ao-archive')?.value?.trim() || '';
  const autonum = document.getElementById('_ao-autonum')?.checked;
  const startRaw = document.getElementById('_ao-start')?.value?.trim() || '';
  const start = autonum && startRaw ? parseInt(startRaw, 10) : null;
  const btn = document.getElementById('_ao-save-btn');
  if (btn) { btn.disabled = true; btn.textContent = '处理中...'; }
  try {
    const res = await api('/api/scripts/archive/assign', {
      method: 'POST',
      body: JSON.stringify({ script_ids: ids, archive, start_episode: start }),
    });
    toast(`已整理 ${res.updated} 个剧本${res.missing && res.missing.length ? `（${res.missing.length} 个未找到）` : ''}`, 'success');
    document.getElementById('_ao-overlay')?.remove();
    _clearScriptSelection();
    await refreshScripts();
  } catch (e) {
    toast('整理失败: ' + e.message, 'error');
    if (btn) { btn.disabled = false; btn.textContent = '确认'; }
  }
}

// 单条剧本：移入/移出某个归档（含集数）。复用 archive/assign 接口（单 id）。
function openMoveScript(scriptId) {
  const s = (state.scripts || []).find(x => x.id === scriptId);
  if (!s) { toast('剧本未找到', 'error'); return; }
  const archives = _collectArchives();
  const curArchive = (s.archive || '').trim();
  const curEp = (s.episode != null && s.episode !== '') ? s.episode : '';
  // 已有归档做成快捷选项；当前所属归档预选。
  const opts = ['<option value="">（未分组 / 移出）</option>']
    .concat(archives.map(a => `<option value="${esc(a)}"${a === curArchive ? ' selected' : ''}>${esc(a)}</option>`))
    .concat(['<option value="__new__">+ 新建分组…</option>'])
    .join('');
  const overlay = document.createElement('div');
  overlay.className = 'fe-overlay';
  overlay.id = '_ms-overlay';
  overlay.innerHTML = `
    <div class="fe-dialog" style="max-width:440px" onclick="event.stopPropagation()">
      <div class="fe-header">
        <span>移动分组 — ${esc(s.script_name || scriptId)}</span>
        <button class="fe-close-btn" onclick="document.getElementById('_ms-overlay')?.remove()">✕</button>
      </div>
      <div class="fe-body">
        <label class="fe-label">目标分组</label>
        <select id="_ms-archive-sel" class="fe-input" onchange="_msToggleNew(this.value)">${opts}</select>
        <input id="_ms-archive-new" class="fe-input" type="text" list="archive-options" placeholder="输入新分组名"
          style="margin-top:6px;display:none">
        <label class="fe-label" style="margin-top:12px">集数 <span style="font-size:11px;color:var(--text-2);font-weight:400">（移出分组时自动清空）</span></label>
        <input id="_ms-episode" class="fe-input" type="number" min="1" step="1" value="${esc(String(curEp))}" placeholder="如：1">
      </div>
      <div class="fe-footer">
        <button class="btn" onclick="document.getElementById('_ms-overlay')?.remove()">取消</button>
        <button class="btn btn-primary" id="_ms-save-btn" onclick="submitMoveScript('${esc(scriptId)}')">确定</button>
      </div>
    </div>`;
  overlay.addEventListener('click', e => { if (e.target === overlay) overlay.remove(); });
  document.body.appendChild(overlay);
}

function _msToggleNew(val) {
  const inp = document.getElementById('_ms-archive-new');
  if (inp) { inp.style.display = val === '__new__' ? '' : 'none'; if (val === '__new__') inp.focus(); }
}

async function submitMoveScript(scriptId) {
  const sel = document.getElementById('_ms-archive-sel');
  let archive = sel ? sel.value : '';
  if (archive === '__new__') archive = document.getElementById('_ms-archive-new')?.value?.trim() || '';
  const epRaw = document.getElementById('_ms-episode')?.value?.trim() || '';
  const epNum = epRaw ? parseInt(epRaw, 10) : null;
  const btn = document.getElementById('_ms-save-btn');
  if (btn) { btn.disabled = true; btn.textContent = '处理中...'; }
  try {
    // archive 为空时后端会自动清空集数；非空时用 start_episode 传单条集数（若填了）。
    const body = { script_ids: [scriptId], archive };
    if (archive && epNum != null && !isNaN(epNum)) body.start_episode = epNum;
    await api('/api/scripts/archive/assign', { method: 'POST', body: JSON.stringify(body) });
    toast(archive ? `已移入分组「${archive}」` : '已移出分组', 'success');
    document.getElementById('_ms-overlay')?.remove();
    await refreshScripts();
  } catch (e) {
    toast('移动失败: ' + e.message, 'error');
    if (btn) { btn.disabled = false; btn.textContent = '确定'; }
  }
}

async function renameArchive(oldName) {
  const newName = prompt(`重命名分组「${oldName}」为：`, oldName);
  if (newName == null) return;
  const trimmed = newName.trim();
  if (!trimmed) { toast('分组名不能为空', 'error'); return; }
  if (trimmed === oldName) return;
  try {
    const res = await api('/api/scripts/archive/rename', {
      method: 'POST',
      body: JSON.stringify({ old: oldName, new: trimmed }),
    });
    toast(`已重命名分组（更新 ${res.updated} 个剧本）`, 'success');
    await refreshScripts();
  } catch (e) { toast('重命名失败: ' + e.message, 'error'); }
}

async function dissolveArchive(archive) {
  if (!confirm(`确定解散分组「${archive}」？组内剧本会变为「未分组」，剧本本身不会被删除。`)) return;
  try {
    const res = await api('/api/scripts/archive/dissolve', {
      method: 'POST',
      body: JSON.stringify({ archive }),
    });
    toast(`已解散分组（${res.updated} 个剧本移出）`, 'success');
    await refreshScripts();
  } catch (e) { toast('解散失败: ' + e.message, 'error'); }
}

function openScriptEditor(scriptId) {
  const s = (state.scripts || []).find(x => x.id === scriptId);
  if (!s) { toast('剧本未找到', 'error'); return; }
  const cats = [s.category1, s.category2, s.category3].filter(Boolean).join(' / ');
  _scriptRefImages.se = (s.reference_images || []).map(img => ({ ...img }));
  const overlay = document.createElement('div');
  overlay.className = 'fe-overlay';
  overlay.id = '_se-overlay';
  overlay.innerHTML = `
    <div class="fe-dialog" style="max-width:640px" onclick="event.stopPropagation()">
      <div class="fe-header">
        <span>编辑剧本 — ${esc(scriptId)}</span>
        <button class="fe-close-btn" onclick="document.getElementById('_se-overlay')?.remove()">✕</button>
      </div>
      <div class="fe-body">
        <label class="fe-label">剧本名称</label>
        <input id="_se-name" class="fe-input" type="text" value="${esc(s.script_name || '')}">
        <div style="display:flex;gap:10px">
          <div style="flex:2">
            <label class="fe-label">分组名称 <span style="font-size:11px;color:var(--text-2);font-weight:400">（同系列多集放同一分组）</span></label>
            <input id="_se-archive" class="fe-input" type="text" list="archive-options" value="${esc(s.archive || '')}" placeholder="如：都市修仙系列">
          </div>
          <div style="flex:1">
            <label class="fe-label">集数</label>
            <input id="_se-episode" class="fe-input" type="number" min="1" step="1" value="${s.episode != null ? esc(String(s.episode)) : ''}" placeholder="如：1">
          </div>
        </div>
        <label class="fe-label">分类（用 / 分隔）</label>
        <input id="_se-category" class="fe-input" type="text" value="${esc(cats)}" placeholder="分类1 / 分类2 / 分类3">
        <label class="fe-label">标签（逗号分隔）</label>
        <input id="_se-tags" class="fe-input" type="text" value="${esc((s.tags || []).join(', '))}">
        <label class="fe-label">剧本内容</label>
        <textarea id="_se-script" class="fe-textarea" rows="12">${esc(s.script || '')}</textarea>
        <label class="fe-label">参考图片 <span style="font-size:11px;color:var(--text-2);font-weight:400">（可选）在剧本中自然引用</span></label>
        <div class="script-ref-images-area">
          <div class="script-ref-images-grid" id="se-ref-images-grid"></div>
          <label class="script-ref-upload-btn">
            <input type="file" accept="image/*" multiple style="display:none" onchange="handleRefImageUpload(event, 'se')">
            + 上传参考图
          </label>
        </div>
      </div>
      <div class="fe-footer">
        <button class="btn" onclick="document.getElementById('_se-overlay')?.remove()">取消</button>
        <button class="btn btn-primary" id="_se-save-btn" onclick="saveScriptEdit('${esc(scriptId)}')">保存</button>
      </div>
    </div>`;
  overlay.addEventListener('click', e => { if (e.target === overlay) overlay.remove(); });
  document.body.appendChild(overlay);
  _renderRefImageGrid('se');
}

async function saveScriptEdit(scriptId) {
  const script = document.getElementById('_se-script')?.value?.trim();
  if (!script) { toast('剧本内容不能为空', 'error'); return; }
  const btn = document.getElementById('_se-save-btn');
  if (btn) { btn.disabled = true; btn.textContent = '保存中...'; }
  try {
    const tagsRaw = document.getElementById('_se-tags')?.value?.trim() || '';
    const epRaw = document.getElementById('_se-episode')?.value?.trim() || '';
    const epNum = epRaw ? parseInt(epRaw, 10) : null;
    await api(`/api/scripts/${encodeURIComponent(scriptId)}`, {
      method: 'PUT',
      body: JSON.stringify({
        script,
        script_name: document.getElementById('_se-name')?.value?.trim() || '',
        category: document.getElementById('_se-category')?.value?.trim() || '',
        tags: tagsRaw ? tagsRaw.split(/[,，]/).map(t => t.trim()).filter(Boolean) : [],
        archive: document.getElementById('_se-archive')?.value?.trim() || '',
        episode: (epNum != null && !isNaN(epNum)) ? epNum : null,
        clear_episode: !epRaw,
        reference_images: _getRefImagesForSave('se'),
      }),
    });
    toast('剧本已保存', 'success');
    _flushPendingRefImageDeletes('se');
    document.getElementById('_se-overlay')?.remove();
    await refreshScripts();
  } catch (e) {
    toast('保存失败: ' + e.message, 'error');
    if (btn) { btn.disabled = false; btn.textContent = '保存'; }
  }
}

function toggleAddForm() {
  const ov = document.getElementById('add-script-overlay');
  if (!ov) return;
  ov.style.display = (ov.style.display === 'none' || !ov.style.display) ? 'flex' : 'none';
}

/* ── Script Reference Images ── */

const _scriptRefImages = { as: [], asm: [], se: [] };

async function handleRefImageUpload(event, prefix) {
  const files = event.target.files;
  if (!files || !files.length) return;
  for (const file of files) {
    const formData = new FormData();
    formData.append('file', file);
    try {
      const res = await fetch('/api/script-reference-images/upload', { method: 'POST', body: formData });
      if (!res.ok) { const e = await res.json(); throw new Error(e.detail || 'Upload failed'); }
      const img = await res.json();
      _scriptRefImages[prefix].push(img);
    } catch (e) { toast('图片上传失败: ' + e.message, 'error'); }
  }
  event.target.value = '';
  _renderRefImageGrid(prefix);
}

function _renderRefImageGrid(prefix) {
  const grid = document.getElementById(`${prefix}-ref-images-grid`);
  if (!grid) return;
  const imgs = _scriptRefImages[prefix] || [];
  grid.innerHTML = imgs.map((img, i) => `
    <div class="script-ref-img-item">
      <img src="${esc(img.preview_url || img.cos_url)}" alt="${esc(img.filename)}" title="${esc(img.filename)}">
      <button class="script-ref-img-del" onclick="_removeRefImage('${prefix}', ${i})" title="删除">&times;</button>
      <div class="script-ref-img-idx">#${i}</div>
      <div class="script-ref-img-label">${esc(img.filename)}</div>
    </div>
  `).join('');
}

const _pendingRefImageDeletes = { as: [], asm: [], se: [] };

function _removeRefImage(prefix, idx) {
  const imgs = _scriptRefImages[prefix];
  if (!imgs || idx < 0 || idx >= imgs.length) return;
  const img = imgs[idx];
  imgs.splice(idx, 1);
  _renderRefImageGrid(prefix);
  if (img.id) {
    _pendingRefImageDeletes[prefix].push(img.id);
  }
}

function _flushPendingRefImageDeletes(prefix) {
  const ids = _pendingRefImageDeletes[prefix] || [];
  _pendingRefImageDeletes[prefix] = [];
  for (const id of ids) {
    fetch(`/api/script-reference-images/${id}`, { method: 'DELETE' }).catch(() => {});
  }
}

function _getRefImagesForSave(prefix) {
  return (_scriptRefImages[prefix] || []).map(img => ({
    id: img.id, filename: img.filename, cos_url: img.cos_url, preview_url: img.preview_url,
  }));
}

async function addScript() {
  let id = document.getElementById('as-id').value.trim();
  const script = document.getElementById('as-script').value.trim();
  if (!id) id = _generateScriptId();
  if (!script) { toast('请填写剧本内容', 'error'); return; }

  const tagsRaw = document.getElementById('as-tags').value.trim();
  const epRaw = document.getElementById('as-episode')?.value?.trim() || '';
  const epNum = epRaw ? parseInt(epRaw, 10) : null;
  const catRaw = document.getElementById('as-category').value.trim();
  const [c1 = '', c2 = '', c3 = ''] = catRaw.split('/').map(p => p.trim());
  const body = {
    id,
    script,
    script_name: document.getElementById('as-name').value.trim(),
    category1: c1, category2: c2, category3: c3,
    tags: tagsRaw ? tagsRaw.split(/[,，]/).map(t => t.trim()).filter(Boolean) : [],
    archive: document.getElementById('as-archive')?.value?.trim() || '',
    episode: (epNum != null && !isNaN(epNum)) ? epNum : null,
    reference_images: _getRefImagesForSave('as'),
  };

  try {
    await api('/api/scripts', { method: 'POST', body: JSON.stringify(body) });
    toast('剧本已添加', 'success');
    toggleAddForm();
    ['as-id', 'as-name', 'as-category', 'as-tags', 'as-archive', 'as-episode', 'as-script'].forEach(fid => { const e = document.getElementById(fid); if (e) e.value = ''; });
    _flushPendingRefImageDeletes('as');
    _scriptRefImages.as = [];
    _renderRefImageGrid('as');
    await refreshScripts();
  } catch (e) { toast(e.message, 'error'); }
}

function triggerImport() { document.getElementById('import-file').click(); }

async function handleImport(e) {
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

async function deleteScript(id) {
  if (!confirm(`确定删除自定义剧本 "${id}"？`)) return;
  try {
    await api(`/api/scripts/${id}`, { method: 'DELETE' });
    toast('剧本已删除', 'success');
    await refreshScripts();
  } catch (e) { toast(e.message, 'error'); }
}

async function refreshScripts() {
  state.scripts = await api('/api/scripts');
  renderScriptCheckboxes();
  if (typeof renderAsmScriptList === 'function') {
    try { renderAsmScriptList(); } catch {}
  }
}

function toggleScriptMode() {
  const mode = document.querySelector('input[name="script-mode"]:checked').value;
  const isSeries = mode === 'series';
  const isShortDrama = mode === 'short_drama';
  document.getElementById('script-select-area').style.display = mode === 'select' ? '' : 'none';
  document.getElementById('script-sample-area').style.display = mode === 'sample' ? '' : 'none';
  // 全选 / 取消全选 + 分组筛选 仅对“手动选择”的勾选列表有意义；全部选择 / 随机选择 时隐藏。
  const selAllActions = document.getElementById('select-all-actions');
  if (selAllActions) selAllActions.style.display = (mode === 'select') ? '' : 'none';
  const archiveFilterWrap = document.getElementById('archive-filter-wrap');
  if (archiveFilterWrap) archiveFilterWrap.style.display = (mode === 'select') ? '' : 'none';

  // ── 三种生成方式各自的卡片：单集 / 多集 / 短剧 三选一显示 ──
  const singleArea = document.getElementById('single-gen-area');
  const seriesArea = document.getElementById('series-archive-area');
  const shortDramaArea = document.getElementById('short-drama-area');
  const libActions = document.getElementById('script-lib-actions');
  if (singleArea) singleArea.style.display = (isSeries || isShortDrama) ? 'none' : '';
  if (seriesArea) seriesArea.style.display = isSeries ? '' : 'none';
  if (shortDramaArea) shortDramaArea.style.display = isShortDrama ? '' : 'none';
  // 切换生成方式后刷新时长分桶提示（短剧批量任务按 tier 桶展示，其它模式按跨桶自选）。
  if (typeof _updateCrossBucketWarn === 'function') _updateCrossBucketWarn();
  // 短剧模式下隐藏「任务名称」：短剧用「剧名」作为系列/归档名，f-name 不生效，避免误导。
  // 同时去掉其 required，否则隐藏的必填项会让原生表单校验静默拦截「提交任务」。
  const nameGroup = document.getElementById('f-name-group');
  if (nameGroup) nameGroup.style.display = isShortDrama ? 'none' : '';
  const _nameInp = document.getElementById('f-name');
  if (_nameInp) _nameInp.required = !isShortDrama;
  // 并发数旋钮（合并为单一字段 f-parallel）：
  //   单集生成 = 子任务并行数；短剧 = 整体并发数；多集连续生成不使用 → 置灰。
  const fpar = document.getElementById('f-parallel');
  const fparLabel = document.getElementById('f-parallel-label');
  const fparHint = document.getElementById('f-parallel-hint');
  if (fpar) {
    if (isSeries) {
      fpar.disabled = true;
      if (fparLabel) fparLabel.textContent = '并发数（多集连续生成不适用）';
      if (fparHint) fparHint.textContent = '多集连续生成各模型组合自动并行、各集串行，无需设置此项。';
    } else if (isShortDrama) {
      fpar.disabled = false;
      if (fparLabel) fparLabel.textContent = '整体并发数';
      if (fparHint) fparHint.textContent = '同时并行的执行单元数（不同 LLM/图像/视频组合）＋单集内视频模型并发数。批量任务模式下会自动设为所选对比维度的模型数量。';
    } else {
      fpar.disabled = false;
      if (fparLabel) fparLabel.textContent = '子任务并行数';
      if (fparHint) fparHint.textContent = '同时执行的子任务数量（子任务 = 模型组合「LLM×Image×Video」×剧本 的每种组合）。越大整体越快，但对厂商 API 并发/配额压力越大。';
    }
    if (typeof _syncParallelDefault === 'function') _syncParallelDefault();
  }
  // 剧本库管理（手动添加 / 导入 JSON / 分组整理）：单集与多集都需要（多集要先建好分组）；
  // 仅短剧生成（上传 docx 自动建库）时隐藏。
  if (libActions) libActions.style.display = isShortDrama ? 'none' : '';
  // 全选/筛选与继承面板都在单集卡片内，随卡片整体显隐，无需单独控制。

  // 多集模式下「任务名称」即系列名称：作为分组名 + 各集任务名前缀
  const nameHint = document.getElementById('f-name-hint');
  const nameInput = document.getElementById('f-name');
  if (nameHint) {
    nameHint.textContent = isSeries
      ? '作为系列名称：各集自动命名为「系列名·EPx·剧本名·模型组合」，并归到「系列名·多集系列」分组'
      : '请修改为你自己的任务名称';
  }
  if (nameInput) {
    nameInput.placeholder = isSeries ? '如：示例剧系列' : '如：demo_batch';
  }

  // ── 多集连续生成 ↔ Pipeline 类型 联动 ──
  // 系列也支持「共享阶段 / 笛卡尔积」二选一（不支持「自定义子任务」），由系列编排器
  // 按所选方式逐集展开：shared=按 (LLM,Image) 分组共享前置；regular=每个组合独立。
  const pipeSel = document.getElementById('f-pipeline');
  const pipeHint = document.getElementById('pipeline-hint');
  if (pipeSel) {
    const customOpt = pipeSel.querySelector('option[value="custom"]');
    if (isSeries) {
      if (customOpt) customOpt.disabled = true;
      if (pipeSel.value === 'custom') {
        state._prePipelineType = state._prePipelineType || 'custom';
        pipeSel.value = 'shared';
      }
      pipeSel.disabled = false;
      if (pipeHint) pipeHint.textContent = _seriesPipelineHint(pipeSel.value);
    } else {
      if (customOpt) customOpt.disabled = false;
      if (state._prePipelineType) {
        pipeSel.value = state._prePipelineType;
        state._prePipelineType = null;
      }
      pipeSel.disabled = false;
      if (pipeHint) pipeHint.textContent = (typeof _pipelineHints !== 'undefined' && _pipelineHints[pipeSel.value]) || '';
    }
  }

  if (isSeries) loadSeriesArchives();
  if (isShortDrama) { toggleSdRunMode(); toggleSdSource(); }

  // 反向同步顶层「生成方式」单选 + 单集子模式行的显隐（保证克隆预填等任何设置
  // script-mode 的路径都能让顶层 UI 保持一致）。
  _syncGenCategoryUI(mode);
}

// 顶层「生成方式」联动：single → 显示单集子模式（手动/全部/采样）；series / short_drama
// → 隐藏子模式行，并把内部 script-mode 切到对应值后复用 toggleScriptMode 的全部显隐逻辑。
function onGenCategoryChange() {
  const cat = (document.querySelector('input[name="gen-category"]:checked') || {}).value || 'single';
  let target;
  if (cat === 'single') {
    const cur = (document.querySelector('input[name="script-mode"]:checked') || {}).value;
    target = (cur === 'select' || cur === 'all' || cur === 'sample') ? cur : 'select';
  } else {
    target = cat; // 'series' | 'short_drama'
  }
  const r = document.querySelector(`input[name="script-mode"][value="${target}"]`);
  if (r) r.checked = true;
  toggleScriptMode();
}

// 由当前 script-mode 反推顶层「生成方式」并显隐单集子模式行（直接设 .checked，不触发事件）。
function _syncGenCategoryUI(mode) {
  const m = mode || ((document.querySelector('input[name="script-mode"]:checked') || {}).value) || 'select';
  const cat = (m === 'series' || m === 'short_drama') ? m : 'single';
  const catRadio = document.querySelector(`input[name="gen-category"][value="${cat}"]`);
  if (catRadio) catRadio.checked = true;
  const sub = document.getElementById('single-submode-row');
  if (sub) sub.style.display = (cat === 'single') ? '' : 'none';
}

// 短剧运行方式联动：全自动 → 隐藏「拆解短剧」按钮（改用页面底部「提交任务」直接提交）；
// 先入库审阅 → 显示「拆解短剧」按钮。
function toggleSdRunMode() {
  const mode = (document.querySelector('input[name="sd-run-mode"]:checked') || {}).value || 'review';
  const row = document.getElementById('sd-submit-row');
  const btn = document.getElementById('sd-submit-btn');
  const src = (document.querySelector('input[name="sd-source"]:checked') || {}).value || 'upload';
  // 上传新文档：全自动用底部「提交任务」；先入库审阅用「拆解短剧」按钮。
  // 选择已拆解：审阅模式直接「使用此拆解」，全自动同样走底部提交。
  if (row) row.style.display = (mode === 'auto') ? 'none' : '';
  if (btn) btn.textContent = (src === 'existing') ? '使用此拆解' : '拆解短剧';
}

// 短剧文档来源切换：上传新文档 / 选择已拆解的文档。
function toggleSdSource() {
  const src = (document.querySelector('input[name="sd-source"]:checked') || {}).value || 'upload';
  const up = document.getElementById('sd-upload-area');
  const ex = document.getElementById('sd-existing-area');
  if (up) up.style.display = (src === 'upload') ? '' : 'none';
  if (ex) ex.style.display = (src === 'existing') ? '' : 'none';
  if (src === 'existing') loadSdExisting();
  toggleSdRunMode();  // 按钮文案随来源刷新
}

async function loadSdExisting() {
  const sel = document.getElementById('sd-existing');
  if (!sel) return;
  try {
    const list = await api('/api/short-drama');
    if (!Array.isArray(list) || !list.length) {
      sel.innerHTML = '<option value="">（暂无已拆解的短剧，请先上传拆解）</option>';
      return;
    }
    sel.innerHTML = list.map(d => {
      const _tagStr = [d.style_tag, d.language_tag].filter(Boolean).join('/');
      const _tagLabel = _tagStr ? ` · ${_tagStr}` : '';
      return `<option value="${esc(d.drama_id)}" data-archive="${esc(d.archive || '')}" data-style-tag="${esc(d.style_tag || '')}" data-language-tag="${esc(d.language_tag || '')}">${esc(d.title || d.drama_id)} · ${d.episode_count || 0}集${esc(_tagLabel)} · ${esc(d.created_at || '')}</option>`;
    }).join('');
    // 增补模型对比：已拆解列表刷新后，若当前在 augment 维度则同步刷新候选 probe。
    if (typeof _sdBenchmarkDim === 'function' && _sdBenchmarkDim() === 'augment'
        && typeof _refreshAugmentProbes === 'function') {
      _refreshAugmentProbes();
    }
    // 首次填充后，按当前选中项的入库 tag 默认匹配风格预设 / 台词语言。
    if (typeof onSdExistingChange === 'function') onSdExistingChange();
  } catch (e) {
    sel.innerHTML = '<option value="">（加载失败）</option>';
  }
}

// 删除选中的已拆解短剧记录（同时移除其分集剧本）。
async function deleteSdExisting() {
  const sel = document.getElementById('sd-existing');
  const dramaId = sel && sel.value;
  if (!dramaId) { toast('请先选择要删除的已拆解短剧', 'info'); return; }
  const label = (sel.options[sel.selectedIndex] || {}).textContent || dramaId;
  if (!confirm(`确定删除已拆解短剧「${label}」？\n\n将一并移除它拆解入库的分集剧本（已开跑的任务不受影响）。此操作不可恢复。`)) return;
  try {
    const res = await api(`/api/short-drama/${dramaId}`, { method: 'DELETE' });
    toast(`已删除（移除 ${res.removed_scripts || 0} 个分集剧本）`, 'success');
    await loadSdExisting();
  } catch (e) {
    toast('删除失败: ' + e.message, 'error');
  }
}

function toggleAllScripts(checked) {
  document.querySelectorAll('#ck-scripts input[name="scripts"]').forEach(cb => { cb.checked = checked; });
  // 全选时展开所有折叠的分组，让被勾选的剧本可见。
  if (checked) {
    document.querySelectorAll('#ck-scripts details.script-archive-group').forEach(d => { d.open = true; });
  }
}

const _pipelineHints = {
  shared: '共享模式：单选组件=固定（只执行一次），多选=可变（分叉执行）',
  regular: '笛卡尔积模式：选中的 LLM × Image × Video 组合全排列，每种组合独立执行完整 pipeline',
  custom: '自定义模式：先创建任务，再逐个添加子任务并独立配置模型组合、选择模式等参数，适合 A/B 实验对比',
};
// 多集系列的 pipeline 类型提示（与单集语义不同：影响"前置阶段是否跨视频模型共享"）
const _seriesPipelineHints = {
  shared: '共享阶段：按 (LLM,Image) 分组，组内多个视频模型共享前置（分镜/参考图/帧图）只跑一遍，再 fan-out 到各视频模型；对高级模式支持/时长能力不一致的视频模型会自动拆出独立执行。',
  regular: '笛卡尔积：每个 (LLM × Image × Video) 组合各跑一条独立系列，前置流程按视频模型数重复执行。',
};
function _seriesPipelineHint(pt) {
  return _seriesPipelineHints[pt] || _seriesPipelineHints.shared;
}
function onPipelineTypeChange() {
  const pt = document.getElementById('f-pipeline').value;
  document.getElementById('pipeline-hint').textContent = _pipelineHints[pt] || '';
  const isCustom = pt === 'custom';
  for (const id of ['section-models', 'section-scripts', 'section-run-params']) {
    document.getElementById(id).style.display = isCustom ? 'none' : '';
  }
  const ipHost = document.getElementById('inherit-panel-host');
  if (isCustom) {
    document.getElementById('section-reuse').style.display = 'none';
    // 自定义子任务模式不适用「多集短剧资产继承」（各子任务独立配置，任务级继承
    // 会让所有子任务继承同一份历史资产，几乎非预期）。隐藏面板并清空已填的继承
    // 清单，避免隐藏状态下残留 inherited_assets 被一并提交。
    if (ipHost) ipHost.style.display = 'none';
    if (typeof window.resetInheritPanel === 'function') window.resetInheritPanel();
    else if (typeof window !== 'undefined') window._inheritManifest = null;
  } else {
    if (ipHost) ipHost.style.display = '';
    if (state._reuseSourceTaskId) {
      document.getElementById('section-reuse').style.display = '';
    }
  }
  if (!isCustom && typeof toggleScriptMode === 'function') toggleScriptMode();
}

let _seriesArchives = [];

async function loadSeriesArchives() {
  const sel = document.getElementById('f-series-archive');
  if (!sel) return;
  try {
    _seriesArchives = await api('/api/series/archives');
  } catch (e) {
    _seriesArchives = [];
  }
  if (!_seriesArchives.length) {
    sel.innerHTML = '<option value="">（暂无归档，请先在剧本库中归档并打集数标签）</option>';
    onSeriesArchiveChange();
    return;
  }
  const prev = sel.value;
  sel.innerHTML = _seriesArchives
    .map(a => `<option value="${esc(a.archive)}">${esc(a.archive)}（${a.count} 集）</option>`)
    .join('');
  if (prev && _seriesArchives.some(a => a.archive === prev)) sel.value = prev;
  onSeriesArchiveChange();
}

function onSeriesArchiveChange() {
  const sel = document.getElementById('f-series-archive');
  const prev = document.getElementById('series-episode-preview');
  if (!sel || !prev) return;
  const arc = _seriesArchives.find(a => a.archive === sel.value);
  if (!arc || !arc.episodes.length) { prev.innerHTML = ''; return; }
  const rows = arc.episodes.map((e, i) => {
    const ep = (e.episode != null) ? `第${e.episode}集` : `第${i + 1}集（未标集数，按顺序）`;
    return `<div>· ${ep}：${esc(e.script_name)}</div>`;
  }).join('');
  prev.innerHTML = `<div style="font-weight:600;margin-bottom:4px">将依次生成 ${arc.episodes.length} 集：</div>${rows}`;
}

function onStopStageChange() {
  const stop = document.getElementById('f-stop').value;
  const hint = document.getElementById('stop-export-hint');
  if (stop) {
    hint.style.display = '';
  } else {
    hint.style.display = 'none';
  }
}

async function loadReuseSubtasks(tid) {
  const sel = document.getElementById('f-reuse-subtask');
  sel.innerHTML = '<option value="">加载中...</option>';
  try {
    const subs = await api(`/api/tasks/${tid}/subtasks`);
    const completed = subs.filter(s => s.state === 'success' && !s.is_shared);
    if (!completed.length) {
      sel.innerHTML = '<option value="">无已完成的子任务</option>';
      return;
    }
    const stageLabels = { characters: '角色图', frames: '帧/分镜素材', videos: '视频', final: '完整' };
    sel.innerHTML = '<option value="">请选择子任务</option>' +
      completed.map(s => {
        const stage = s.completed_stage ? ` [${stageLabels[s.completed_stage] || s.completed_stage}]` : '';
        // 把源子任务的 advanced_video_mode 传递到 option dataset，给
        // onReuseSubtaskChange 自动锁定本表单的 advanced-mode radio 用 —
        // 复用源是 multiref 的话，新任务也必须是 multiref（产物 schema 不兼容）。
        // grid 模式还要官方原生协议 multi_panel_strategy（grid2v / keyframe2v）— 两条
        // 子路线产物布局不同，跨路线复用同样炸（grid2v=单张 composite_grid；
        // keyframe2v=N 张 grid_panels）。
        const advMode = (s.progress && s.progress.advanced_video_mode) || 'standard';
        const gridStrategy = (s.progress && s.progress.multi_panel_strategy) || '';
        return `<option value="${esc(s.name)}" data-stage="${s.completed_stage || ''}" data-advanced-mode="${esc(advMode)}" data-grid-strategy="${esc(gridStrategy)}">${esc(s.name)}${stage}</option>`;
      }).join('');
  } catch (e) {
    sel.innerHTML = '<option value="">加载失败</option>';
  }
}

// ── advanced-mode 锁定（复用模式专用） ─────────────────────────────────
// 当用户选了一个复用源，新任务必须沿用源任务的 advanced-mode；否则产物
// schema 不兼容（multiref 的 key_elements / grid 的 composite_grid 不能塞进
// standard 的 ff/lf 流程）。锁定时：
//   1. 把对应 advanced-mode radio 设为 checked
//   2. grid 模式下还要把 grid-strategy radio (grid2v / keyframe2v) 锁到与源
//      相同的子路线 — 两条路线产物布局不同（grid2v 落单张 composite_grid.png；
//      keyframe2v 落 N 张 grid_panels/panel_<n>.png），跨路线复用必然炸
//   3. 把全部 advanced-mode + grid-strategy radio 都 disabled
//   4. 显示一行小字提示用户为什么不能改
//   5. 触发 _updateGridVisibility / _updateAdvancedModeLabels 让其它联动更新
// 解锁就是反过来：放开 disabled，移除提示。
function _lockAdvancedMode(mode, sourceLabel, gridStrategy) {
  const radios = document.querySelectorAll('input[name="advanced-mode"]');
  if (!radios.length) return;
  // 规范化输入：mode 可能是 'multiref' / 'grid' / 'standard'，也可能是空串 /
  // undefined（数据缺失走兜底）。强制小写 trim，防御 dataset / API 大小写漂移。
  const _mode = String(mode || 'standard').trim().toLowerCase();
  const _strategy = String(gridStrategy || 'grid2v').trim().toLowerCase();
  const _validStrategy = (_strategy === 'keyframe2v') ? 'keyframe2v' : 'grid2v';
  // 顺序很关键：先全部 enabled + unchecked → 再设置目标 radio checked → 最后
  // 全部 disabled。如果先 disabled 再 checked，部分浏览器对"已 disabled 的 radio
  // 重新赋 checked"行为不一致（Chrome 上有过 checked 设置失败的报告），导致 radio
  // 看似没切到目标模式，实际仍停留在原 checked 上 —— 这正是用户看到"所有复用都
  // 停留在 multiref"的成因。
  radios.forEach(r => {
    r.disabled = false;
    r.checked = false;
  });
  let matched = false;
  radios.forEach(r => {
    if (r.value === _mode) {
      r.checked = true;
      matched = true;
    }
  });
  // 没匹配到 → 兜底：默认 standard，避免 radio 全空
  if (!matched) {
    const _std = document.querySelector('input[name="advanced-mode"][value="standard"]');
    if (_std) _std.checked = true;
    console.warn(`[reuse] advanced-mode "${_mode}" 不在 radio 列表中（standard/ff_lf/grid/multiref/smartref），已 fallback 到 standard`);
  }
  // 最后才禁用，避免影响 checked 赋值。
  // 同家族 radio 保持可选、其余禁用：
  //   - multiref / smartref：非视频产物 schema 一致（视频复用"仅 smartref→smartref"由后端兜底）。
  //   - standard / ff_lf（标准家族）：摄像机树 + ff/lf 帧 schema 一致，characters 档可互通
  //     （帧/视频复用仅同模式，由后端兜底校验）。
  let _familyModes = null;
  if (_mode === 'multiref' || _mode === 'smartref') _familyModes = ['multiref', 'smartref'];
  else if (_mode === 'standard' || _mode === 'ff_lf') _familyModes = ['standard', 'ff_lf'];
  radios.forEach(r => {
    r.disabled = _familyModes ? !_familyModes.includes(r.value) : true;
  });

  // ── grid-strategy radio 锁定（仅 grid 模式生效）──
  // 与 advanced-mode 同一三遍法：unchecked → 目标 checked → 全部 disabled。
  // 非 grid 模式下，grid-strategy radio 在 UI 上由 _updateGridVisibility 隐藏，
  // 这里仍然把它复位 + disabled 是安全的（隐藏时也无害）。
  const stratRadios = document.querySelectorAll('input[name="grid-strategy"]');
  if (stratRadios.length) {
    stratRadios.forEach(r => { r.disabled = false; r.checked = false; });
    if (_mode === 'grid') {
      let _stratMatched = false;
      stratRadios.forEach(r => {
        if (r.value === _validStrategy) {
          r.checked = true;
          _stratMatched = true;
        }
      });
      if (!_stratMatched) {
        const _g2v = document.querySelector('input[name="grid-strategy"][value="grid2v"]');
        if (_g2v) _g2v.checked = true;
      }
      stratRadios.forEach(r => { r.disabled = true; });
    } else {
      // 非 grid 模式：grid-strategy 整体 disabled，避免提交时混进 stale 选择
      stratRadios.forEach(r => { r.disabled = true; });
    }
  }

  // 在父容器上画一个软提示，避免每次切换都重画 DOM。
  let hint = document.getElementById('advanced-mode-lock-hint');
  if (!hint) {
    const block = document.getElementById('grid-feature-block');
    if (block) {
      hint = document.createElement('div');
      hint.id = 'advanced-mode-lock-hint';
      hint.style.cssText = 'margin-top:8px;padding:6px 10px;border-radius:6px;background:rgba(88,166,255,.08);border:1px solid rgba(88,166,255,.25);font-size:12px;color:var(--blue);line-height:1.5';
      block.insertBefore(hint, block.firstChild);
    }
  }
  if (hint) {
    const _displayMode = matched ? _mode : 'standard';
    let _modeLabel;
    if (_displayMode === 'smartref') {
      _modeLabel = '智能继承生视频';
    } else if (_displayMode === 'multiref') {
      _modeLabel = '多参考生视频';
    } else if (_displayMode === 'grid') {
      // grid 模式下进一步在 hint 里显示具体路线（grid2v 路线 A / keyframe2v 路线 B）
      const _routeLabel = _validStrategy === 'keyframe2v'
        ? '路线 B：keyframe2v（N 张独立关键帧）'
        : '路线 A：grid2v（单张大宫格合成图）';
      _modeLabel = `宫格生视频 · ${_routeLabel}`;
    } else if (_displayMode === 'ff_lf') {
      _modeLabel = '首尾帧模式';
    } else {
      _modeLabel = '标准模式';
    }
    if (_displayMode === 'multiref' || _displayMode === 'smartref') {
      hint.textContent = `🔒 已锁定为「多参考 / 智能继承」家族（复用源 ${sourceLabel || ''} 是 ${_modeLabel}）— 两者可互选；注意：视频片段复用仅支持 smartref→smartref，非视频产物两端互通。如需切到标准/宫格请清除复用设置。`;
    } else if (_displayMode === 'standard' || _displayMode === 'ff_lf') {
      hint.textContent = `🔒 已锁定为「标准 / 首尾帧」家族（复用源 ${sourceLabel || ''} 是 ${_modeLabel}）— 两者可互选（摄像机树 + 首尾帧 schema 一致）；注意：帧图/视频复用仅支持同模式，「角色图」档两端互通。如需切到宫格/多参考请清除复用设置。`;
    } else {
      hint.textContent = `🔒 已锁定为「${_modeLabel}」— 复用源 ${sourceLabel || ''} 是该模式，新任务必须沿用以保证产物兼容；如需切模式请清除复用设置。`;
    }
    hint.style.display = '';
  }
  // 联动：grid 路线行 / multiref 信息行 / dropdown label 都按当前模式更新
  if (typeof _updateGridVisibility === 'function') _updateGridVisibility();
  if (typeof _updateAdvancedModeLabels === 'function') {
    // grid 模式下把 strategy 也传过去，让 dropdown label 区分 grid2v / keyframe2v
    _updateAdvancedModeLabels(matched ? _mode : 'standard', _validStrategy);
  }
}

function _unlockAdvancedMode() {
  document.querySelectorAll('input[name="advanced-mode"]').forEach(r => { r.disabled = false; });
  // grid-strategy radio 也一并解锁；非 grid 模式下虽然隐藏，但解禁是无害的
  document.querySelectorAll('input[name="grid-strategy"]').forEach(r => { r.disabled = false; });
  const hint = document.getElementById('advanced-mode-lock-hint');
  if (hint) hint.style.display = 'none';
  // 解锁后让 _updateGridVisibility 按视频模型白名单重新应用 grid2v 可用性 —
  // 锁定期间这部分逻辑被跳过，解锁后必须刷一次否则白名单状态会停留在锁定前。
  if (typeof _updateGridVisibility === 'function') _updateGridVisibility();
}

// 根据 (源完成阶段 + 跨家族分镜/视频复用约束) 重算复用阶段下拉的禁用态。
// 触发时机：① 选定复用源（onReuseSubtaskChange）；② 在 smartref/multiref 家族内
// 切换 advanced-mode radio（_bindGridEnabledToggle 的 change 监听）。
// 跨家族约束：新任务与源都属 {multiref, smartref} 但模式不同 → frames(分镜设计+摄像
// 机树) 与 videos 两档都置灰（multiref2v 走 infer_tree=False，camera_tree 是无父子边
// 的退化树、且无 shot_inheritance.json，与 smartref2v 的真实继承拓扑不互通；仅
// characters「角色图+元素图」可跨家族复用）。与后端 tasks.py / subtasks.py 硬校验一致。
function _refreshReuseStageOptions() {
  const stageSel = document.getElementById('f-reuse-stage');
  if (!stageSel) return;
  const completedStage = state._reuseSourceStage || '';
  const srcMode = state._reuseSourceMode || '';
  if (!srcMode) return;  // 未选复用源，保持默认（不复用）
  const stageOrder = ['characters', 'frames', 'videos', 'final'];
  const maxIdx = stageOrder.indexOf(completedStage);
  const newMode = (typeof _getAdvancedMode === 'function') ? _getAdvancedMode() : 'standard';
  const _isFam = (m) => (m === 'multiref' || m === 'smartref');
  const crossFamilyDesignBlocked = _isFam(srcMode) && _isFam(newMode) && srcMode !== newMode;
  const _modeCn = (m) => (m === 'smartref' ? '智能继承' : (m === 'multiref' ? '多参考' : m));
  for (const o of stageSel.options) {
    if (!o.value) { o.disabled = false; o.title = ''; continue; }
    const idx = stageOrder.indexOf(o.value);
    let disabled = (maxIdx >= 0 && idx > maxIdx);
    let title = disabled ? '复用源未跑到该阶段，无法复用' : '';
    if ((o.value === 'frames' || o.value === 'videos') && crossFamilyDesignBlocked) {
      disabled = true;
      title = `「分镜设计(摄像机树)/视频」复用仅支持同模式（${_modeCn(newMode)}→${_modeCn(newMode)}）；`
            + `当前复用源是「${_modeCn(srcMode)}」，multiref2v 无真实摄像机树/继承拓扑，`
            + `其分镜设计与视频产物无法跨模式复用。请改用「角色图 + 元素图」复用，`
            + `或改选「${_modeCn(newMode)}」源任务。`;
    }
    o.disabled = disabled;
    o.title = title;
  }
  // 当前选中项被禁用 → 回退到一个可用阶段（videos→frames→characters→不复用）
  const curOpt = Array.from(stageSel.options).find(o => o.value === stageSel.value);
  if (curOpt && curOpt.disabled) {
    let picked = '';
    for (const fv of ['frames', 'characters', '']) {
      const fo = Array.from(stageSel.options).find(o => o.value === fv);
      if (fo && !fo.disabled) { picked = fv; break; }
    }
    stageSel.value = picked;
  }
}

function onReuseSubtaskChange() {
  const sel = document.getElementById('f-reuse-subtask');
  const stageSel = document.getElementById('f-reuse-stage');
  const opt = sel.options[sel.selectedIndex];
  if (!opt || !opt.value) {
    stageSel.value = '';
    state._reuseSourceMode = '';
    state._reuseSourceStage = '';
    // 解除复用 → 解锁 advanced-mode radio，恢复用户自由选择
    if (typeof _unlockAdvancedMode === 'function') _unlockAdvancedMode();
    onReuseStageChange();
    return;
  }
  // 复用源选定 → 把本表单 advanced-mode 锁到与源一致（产物 schema 兼容性硬约束）
  // grid 模式还要官方原生协议 grid-strategy（grid2v / keyframe2v）— 两子路线产物不同
  const advMode = opt.dataset.advancedMode || 'standard';
  const gridStrategy = opt.dataset.gridStrategy || 'grid2v';
  // 记录源模式 + 完成阶段，供 _refreshReuseStageOptions 在家族内切模式时复算。
  state._reuseSourceMode = advMode;
  state._reuseSourceStage = opt.dataset.stage || '';
  if (typeof _lockAdvancedMode === 'function') {
    _lockAdvancedMode(advMode, opt.value, gridStrategy);
  }
  _refreshReuseStageOptions();
  onReuseStageChange();
}

function onReuseStageChange() {
  const stage = document.getElementById('f-reuse-stage').value;
  const hint = document.getElementById('reuse-hint');
  if (!stage) {
    hint.style.display = 'none';
    return;
  }
  // hint 文案严格按当前 advanced mode + grid sub-strategy 切换 — 让用户能直观
  // 看到自己实际复用的产物。各模式产物：
  //   - standard：       shots/<idx>/first_frame.png + last_frame.png
  //   - grid · grid2v：  shots/<idx>/composite_grid.png（视频参考图本体）+ grid_panels/（HITL 编辑切片）
  //   - grid · keyframe2v：shots/<idx>/grid_panels/panel_<n>.png（N 张独立关键帧，**没有** composite_grid.png）
  //   - multiref：       task 顶层 key_elements/scenes,props/<id>/<view>.png（跳过 shot 级帧图阶段）
  // characters 阶段 multiref 多一份"关键元素图"；其它模式 characters 阶段只有角色图。
  const _mode = (typeof _getAdvancedMode === 'function') ? _getAdvancedMode() : 'standard';
  // grid 模式还要看子路线（grid2v / keyframe2v），因为它们的产物完全不同
  let _gridStrategy = 'grid2v';
  if (_mode === 'grid') {
    const _stratRadio = document.querySelector('input[name="grid-strategy"]:checked');
    if (_stratRadio && _stratRadio.value === 'keyframe2v') _gridStrategy = 'keyframe2v';
  }
  // characters 阶段产物（按模式）。smartref 与 multiref 产物一致。
  const _isMrFamily = (_mode === 'multiref' || _mode === 'smartref');
  const _charNoun = _isMrFamily ? '角色图 + 关键元素图' : '角色图';
  // frames 阶段产物（按模式 + 子路线）
  let _frameNoun;
  if (_isMrFamily) {
    _frameNoun = '角色图 + 关键元素图（multiref/smartref 跳过帧图阶段，无 shot 级帧图）';
  } else if (_mode === 'grid') {
    _frameNoun = (_gridStrategy === 'keyframe2v')
      ? '角色图 + 分镜关键帧（grid_panels/panel_<n>.png，N 张独立关键帧）'
      : '角色图 + 分镜宫格合成图（composite_grid.png 单张大图 + grid_panels/ 切片）';
  } else {
    _frameNoun = '角色图 + 首尾帧（first_frame.png + last_frame.png）';
  }
  const msgs = {
    characters: `将复用 ${_charNoun} 数据（含 judge 结果），新任务从分镜设计阶段开始执行`,
    frames: `将复用 ${_frameNoun} 数据（含 judge 结果），新任务从视频生成阶段开始执行`,
    videos: `将复用 ${_frameNoun} + 视频数据（含 judge 结果），新任务仅执行最终拼接`,
  };
  hint.textContent = msgs[stage] || '';
  hint.style.display = '';
}

function onHitlChange() {
  // backward compat stub
  const selMode = getSelectionMode();
  if (selMode === 'hitl') {
    document.getElementById('f-hitl').value = 'true';
  } else {
    document.getElementById('f-hitl').value = '';
  }
  onSelectionModeChange();
}

function getSelectionMode() {
  const el = document.querySelector('input[name="selection-mode"]:checked');
  return el ? el.value : 'manual';
}

function onSelectionModeChange() {
  const mode = getSelectionMode();
  const hitlHint = document.getElementById('hitl-stop-hint');
  const stopEl = document.getElementById('f-stop');
  const ajConfig = document.getElementById('autojudger-config');
  const thresholdLabel = document.getElementById('lbl-score-threshold');
  const iterLabel = document.getElementById('lbl-max-iterations');
  const retryLabel = document.getElementById('lbl-retry-candidates');
  const stageIterLabel = document.getElementById('lbl-stage-iterations');

  hitlHint.style.display = mode === 'hitl' ? '' : 'none';
  ajConfig.style.display = (mode === 'auto_fixed' || mode === 'auto_adaptive') ? '' : 'none';
  thresholdLabel.style.display = mode === 'auto_adaptive' ? '' : 'none';
  iterLabel.style.display = mode === 'auto_adaptive' ? '' : 'none';
  retryLabel.style.display = mode === 'auto_adaptive' ? '' : 'none';
  stageIterLabel.style.display = mode === 'auto_adaptive' ? '' : 'none';

  if (mode === 'hitl') {
    stopEl.value = '';
    stopEl.disabled = true;
    onStopStageChange();
    document.getElementById('f-hitl').value = 'true';
  } else {
    stopEl.disabled = false;
    document.getElementById('f-hitl').value = '';
  }

  const candInputs = ['f-char-cand', 'f-frame-cand', 'f-video-cand'];
  const adaptiveHint = document.getElementById('adaptive-cand-hint');
  if (mode === 'auto_adaptive') {
    candInputs.forEach(id => {
      const el = document.getElementById(id);
      el.value = 1;
      el.disabled = true;
    });
    if (adaptiveHint) adaptiveHint.style.display = '';
  } else if (mode === 'auto_fixed') {
    const presets = { 'f-char-cand': 2, 'f-frame-cand': 3, 'f-video-cand': 2 };
    candInputs.forEach(id => {
      const el = document.getElementById(id);
      el.value = presets[id];
      el.disabled = false;
    });
    if (adaptiveHint) adaptiveHint.style.display = 'none';
  } else {
    candInputs.forEach(id => {
      const el = document.getElementById(id);
      el.value = 1;
      el.disabled = false;
    });
    if (adaptiveHint) adaptiveHint.style.display = 'none';
  }

  if ((mode === 'auto_fixed' || mode === 'auto_adaptive') && !document.getElementById('f-judger').options.length) {
    loadJudgerComponents(mode);
  }
}

// 各选择模式下的 judger 默认偏好：auto_adaptive 多轮迭代 → 用更强的 3.1 Pro；
// auto_fixed 单轮打分 → 便宜的 3 Flash 即可。
// 字段名是对 YAML 文件名的子串匹配，顺序即优先级。
const JUDGER_DEFAULT_BY_MODE = {
  auto_adaptive: ['gemini_3_1_pro', 'gemini_3_flash'],
  auto_fixed:    ['gemini_3_flash',      'gemini_3_1_pro'],
};

function _pickJudgerDefault(sel, mode) {
  const prefs = JUDGER_DEFAULT_BY_MODE[mode] || ['gemini_3_flash'];
  for (const p of prefs) {
    const opt = [...sel.options].find(o => o.value.includes(p));
    if (opt) { opt.selected = true; return; }
  }
  // 最后兜底：任意 gemini
  const fallback = [...sel.options].find(o => o.value.includes('gemini'));
  if (fallback) fallback.selected = true;
}

async function loadJudgerComponents(mode) {
  try {
    const res = await fetch('/api/components');
    const data = await res.json();
    if (data.api_info) state.compApiInfo = data.api_info;
    const sel = document.getElementById('f-judger');
    sel.innerHTML = '';
    (data.judger || []).forEach(f => {
      const opt = document.createElement('option');
      opt.value = f; opt.textContent = f;
      const tip = getApiTooltip('judger', f);
      if (tip) opt.title = tip;
      sel.appendChild(opt);
    });
    _pickJudgerDefault(sel, mode);
  } catch(e) { console.error('Failed to load judger components', e); }
}

async function submitTask(e) {
  e.preventDefault();
  const pipelineType = document.getElementById('f-pipeline').value;
  const getChecked = (name) => [...document.querySelectorAll(`input[name="${name}"]:checked`)].map(i => i.value);

  // ── 多集连续生成：剧本选择模式为 series 时走 /api/series ──
  const scriptMode = (document.querySelector('input[name="script-mode"]:checked') || {}).value;
  if (pipelineType !== 'custom' && scriptMode === 'series') {
    await submitSeries(getChecked);
    return;
  }
  // ── 短剧生成：用区块内「拆解短剧」按钮提交，主提交按钮在此模式下不走普通流程 ──
  if (scriptMode === 'short_drama') {
    await submitShortDrama();
    return;
  }

  const isCustom = pipelineType === 'custom';
  const llm = isCustom ? ['placeholder'] : getChecked('llm');
  const image = isCustom ? ['placeholder'] : getChecked('image');
  const video = isCustom ? ['placeholder'] : getChecked('video');
  if (!isCustom && (!llm.length || !image.length || !video.length)) {
    toast('请至少选择一个 LLM、Image 和 Video 组件', 'error'); return;
  }

  const mode = document.querySelector('input[name="script-mode"]:checked').value;
  const selMode = isCustom ? 'manual' : getSelectionMode();
  const charCand = selMode === 'auto_adaptive' ? 1 : (parseInt(document.getElementById('f-char-cand').value) || 1);
  const frameCand = selMode === 'auto_adaptive' ? 1 : (parseInt(document.getElementById('f-frame-cand').value) || 1);
  const videoCand = selMode === 'auto_adaptive' ? 1 : (parseInt(document.getElementById('f-video-cand').value) || 1);
  const body = {
    task_name: document.getElementById('f-name').value,
    pipeline_type: pipelineType,
    llm, image, video,
    style: document.getElementById('f-style').value,
    language: (document.getElementById('f-language') || {}).value || '',
    requirement: document.getElementById('f-req').value,
    parallel: parseInt(document.getElementById('f-parallel').value) || 2,
    export: document.getElementById('f-export').checked,
    generate_report: document.getElementById('f-generate-report').checked,
    keep_shared: document.getElementById('f-keep-shared').checked,
    adaptive_duration: document.getElementById('f-adaptive-duration').checked,
    duration_aware_storyboard: document.getElementById('f-duration-aware-storyboard').checked,
    max_shot_duration_override: _maxShotDurationOverride(),
    ref_cap_override: _refCapOverride(),
    composite_grid_enabled: (_getAdvancedMode() === 'grid'),
    multi_panel_strategy:
      ((document.querySelector('input[name="grid-strategy"]:checked') || {}).value) || 'grid2v',
    multiref_enabled: (_getAdvancedMode() === 'multiref'),
    smartref_enabled: (_getAdvancedMode() === 'smartref'),
    ff_lf_mode_enabled: (_getAdvancedMode() === 'ff_lf'),
    human_in_loop: selMode === 'hitl',
    selection_mode: selMode,
    stop_after_stage: document.getElementById('f-stop').value || null,
    character_candidate_count: charCand,
    frame_candidate_count: frameCand,
    video_candidate_count: videoCand,
  };
  if (!isCustom && (selMode === 'auto_fixed' || selMode === 'auto_adaptive')) {
    const _judgerFallback = selMode === 'auto_adaptive'
      ? 'gemini_3_1_pro.yaml'
      : 'gemini_3_flash.yaml';
    body.judger = document.getElementById('f-judger').value || _judgerFallback;
    if (selMode === 'auto_adaptive') {
      body.judger_score_threshold = parseInt(document.getElementById('f-judger-threshold').value) || 7;
      body.max_judger_iterations = parseInt(document.getElementById('f-judger-iterations').value) || 3;
      body.judger_retry_candidates = parseInt(document.getElementById('f-judger-retry-candidates').value) || 3;
      const pi = document.getElementById('f-portrait-iterations').value;
      const fi = document.getElementById('f-frame-iterations').value;
      const vi = document.getElementById('f-video-iterations').value;
      if (pi) body.max_portrait_iterations = parseInt(pi);
      if (fi) body.max_frame_iterations = parseInt(fi);
      if (vi) body.max_video_iterations = parseInt(vi);
    }
  }
  if (mode === 'select') {
    const ids = getChecked('scripts');
    if (!isCustom && !ids.length) { toast('请至少选择一个剧本', 'error'); return; }
    if (ids.length) body.script_ids = ids;
  } else if (mode === 'sample') {
    body.script_sample = parseInt(document.getElementById('f-sample').value) || 3;
    const seed = document.getElementById('f-seed').value;
    if (seed) body.script_seed = parseInt(seed);
  }

  // Reuse data from old task
  const reuseSubtask = document.getElementById('f-reuse-subtask').value;
  const reuseStage = document.getElementById('f-reuse-stage').value;
  if (state._reuseSourceTaskId && reuseSubtask && reuseStage) {
    body.reuse_from_task = state._reuseSourceTaskId;
    body.reuse_from_subtask = reuseSubtask;
    body.reuse_stage = reuseStage;
  }

  // ── Multi-episode series：附加 inherited_assets manifest（若 inherit_panel 已应用）──
  if (window._inheritManifest) {
    body.inherited_assets = window._inheritManifest;
  }

  try {
    const res = await api('/api/tasks', { method: 'POST', body: JSON.stringify(body) });
    toast(isCustom ? '自定义任务已创建，请在详情页添加子任务' : '任务已提交', 'success');
    showView('detail', res.task_id);
  } catch (e) { toast('提交失败: ' + e.message, 'error'); }
}

async function submitSeries(getChecked) {
  const archive = (document.getElementById('f-series-archive') || {}).value || '';
  if (!archive) { toast('请选择要整组生成的归档', 'error'); return; }
  const llm = getChecked('llm');
  const image = getChecked('image');
  const video = getChecked('video');
  if (!llm.length || !image.length || !video.length) {
    toast('请至少选择一个 LLM、Image 和 Video 组件', 'error'); return;
  }
  const arc = _seriesArchives.find(a => a.archive === archive);
  const epCount = arc ? arc.count : 0;
  if (!epCount) { toast('该归档下没有剧本', 'error'); return; }

  const stopStage = document.getElementById('f-stop').value || '';
  if (stopStage === 'llm_text' && epCount > 1) {
    toast('多集连续生成的截止阶段不能选「剧本分析后停止（不跑肖像）」：后续集需继承前面已完成的人物肖像。请改选「角色肖像后停止」及之后的阶段，或完整流程。', 'error');
    return;
  }

  const selMode = getSelectionMode();
  const charCand = selMode === 'auto_adaptive' ? 1 : (parseInt(document.getElementById('f-char-cand').value) || 1);
  const frameCand = selMode === 'auto_adaptive' ? 1 : (parseInt(document.getElementById('f-frame-cand').value) || 1);
  const videoCand = selMode === 'auto_adaptive' ? 1 : (parseInt(document.getElementById('f-video-cand').value) || 1);
  const comboCount = llm.length * image.length * video.length;

  const pipelineType = (document.getElementById('f-pipeline').value === 'regular') ? 'regular' : 'shared';
  const body = {
    archive,
    series_name: (document.getElementById('f-name').value || '').trim(),
    pipeline_type: pipelineType,
    llm, image, video,
    style: document.getElementById('f-style').value,
    language: (document.getElementById('f-language') || {}).value || '',
    requirement: document.getElementById('f-req').value,
    export: document.getElementById('f-export').checked,
    generate_report: document.getElementById('f-generate-report').checked,
    keep_shared: document.getElementById('f-keep-shared').checked,
    adaptive_duration: document.getElementById('f-adaptive-duration').checked,
    duration_aware_storyboard: document.getElementById('f-duration-aware-storyboard').checked,
    max_shot_duration_override: _maxShotDurationOverride(),
    ref_cap_override: _refCapOverride(),
    composite_grid_enabled: (_getAdvancedMode() === 'grid'),
    multi_panel_strategy:
      ((document.querySelector('input[name="grid-strategy"]:checked') || {}).value) || 'grid2v',
    multiref_enabled: (_getAdvancedMode() === 'multiref'),
    smartref_enabled: (_getAdvancedMode() === 'smartref'),
    ff_lf_mode_enabled: (_getAdvancedMode() === 'ff_lf'),
    selection_mode: selMode === 'hitl' ? 'manual' : selMode,
    stop_after_stage: document.getElementById('f-stop').value || null,
    character_candidate_count: charCand,
    frame_candidate_count: frameCand,
    video_candidate_count: videoCand,
  };
  if (selMode === 'auto_fixed' || selMode === 'auto_adaptive') {
    const _judgerFallback = selMode === 'auto_adaptive' ? 'gemini_3_1_pro.yaml' : 'gemini_3_flash.yaml';
    body.judger = document.getElementById('f-judger').value || _judgerFallback;
    if (selMode === 'auto_adaptive') {
      body.judger_score_threshold = parseInt(document.getElementById('f-judger-threshold').value) || 7;
      body.max_judger_iterations = parseInt(document.getElementById('f-judger-iterations').value) || 3;
      body.judger_retry_candidates = parseInt(document.getElementById('f-judger-retry-candidates').value) || 3;
      const pi = document.getElementById('f-portrait-iterations').value;
      const fi = document.getElementById('f-frame-iterations').value;
      const vi = document.getElementById('f-video-iterations').value;
      if (pi) body.max_portrait_iterations = parseInt(pi);
      if (fi) body.max_frame_iterations = parseInt(fi);
      if (vi) body.max_video_iterations = parseInt(vi);
    }
  }

  if (selMode === 'hitl') {
    toast('多集连续生成需全自动，已自动改用 manual 选择模式', 'info');
  }

  const _modeLabel = pipelineType === 'shared' ? '共享阶段' : '笛卡尔积';
  const _modeNote = pipelineType === 'shared'
    ? `· 共享阶段：按 (LLM,Image) 分组（${llm.length * image.length} 组），组内 ${video.length} 个视频模型共享前置只跑一遍再 fan-out；前置流程总次数约 ${epCount * llm.length * image.length} 遍\n`
      + `  （高级模式支持/时长能力不一致的视频模型会自动拆出独立执行，实际任务数可能更多）\n`
    : `· 笛卡尔积：${comboCount} 个 (LLM×Image×Video) 组合各跑一条独立系列，前置流程总次数约 ${epCount * comboCount} 遍\n`;
  const confirmMsg = `将提交「${archive}」整组连续生成（${_modeLabel}模式）：\n` +
    `· ${epCount} 集 × ${comboCount} 个模型组合\n` +
    _modeNote +
    `· 各执行单元并行；单元内各集串行，第 x 集自动继承前 x-1 集资产\n确认提交？`;
  if (!confirm(confirmMsg)) return;

  try {
    const res = await api('/api/series', { method: 'POST', body: JSON.stringify(body) });
    toast(`系列已提交（${_modeLabel}模式），正在后台依次生成`, 'success');
    if (typeof showView === 'function') showView('tasks');
    if (typeof loadTasks === 'function') loadTasks();
  } catch (e) {
    toast('提交失败: ' + e.message, 'error');
  }
}

// 短剧 auto 模式：把 AutoJudger（固定/自适应）配置并入 run_config，与多集 submitSeries 对齐。
// selMode 传入实际选优模式（hitl 已被降级为 manual 前的原值）。
function _sdAutoJudgeConfig(selMode) {
  const out = {};
  if (selMode === 'auto_fixed' || selMode === 'auto_adaptive') {
    const _judgerFallback = selMode === 'auto_adaptive' ? 'gemini_3_1_pro.yaml' : 'gemini_3_flash.yaml';
    out.judger = document.getElementById('f-judger').value || _judgerFallback;
    if (selMode === 'auto_adaptive') {
      out.judger_score_threshold = parseInt(document.getElementById('f-judger-threshold').value) || 7;
      out.max_judger_iterations = parseInt(document.getElementById('f-judger-iterations').value) || 3;
      out.judger_retry_candidates = parseInt(document.getElementById('f-judger-retry-candidates').value) || 3;
      const pi = document.getElementById('f-portrait-iterations').value;
      const fi = document.getElementById('f-frame-iterations').value;
      const vi = document.getElementById('f-video-iterations').value;
      if (pi) out.max_portrait_iterations = parseInt(pi);
      if (fi) out.max_frame_iterations = parseInt(fi);
      if (vi) out.max_video_iterations = parseInt(vi);
    }
  }
  return out;
}

// ── 短剧生成：上传 docx + 集数 → 拆解（人物小传/场景设计/分集剧本）→ 入库 / 全自动开跑 ──
function _sdBuildRunConfig() {
  const getChecked = (name) => [...document.querySelectorAll(`input[name="${name}"]:checked`)].map(i => i.value);
  const _selRaw = (typeof getSelectionMode === 'function') ? getSelectionMode() : 'manual';
  const _bench = _sdBenchmarkConfig();
  const _reuse = _bench.reuse_from_series
    ? { reuse_from_series: _bench.reuse_from_series, reuse_from_combo: _bench.reuse_from_combo, reuse_stage: _bench.reuse_stage }
    : {};
  return {
    llm: getChecked('llm'), image: getChecked('image'), video: getChecked('video'),
    style: document.getElementById('f-style').value,
    language: (document.getElementById('f-language') || {}).value || '',
    requirement: document.getElementById('f-req').value,
    export: document.getElementById('f-export').checked,
    generate_report: document.getElementById('f-generate-report').checked,
    keep_shared: document.getElementById('f-keep-shared').checked,
    concurrency: parseInt((document.getElementById('f-parallel') || {}).value) || 1,
    adaptive_duration: document.getElementById('f-adaptive-duration').checked,
    duration_aware_storyboard: document.getElementById('f-duration-aware-storyboard').checked,
    max_shot_duration_override: _maxShotDurationOverride(),
    ref_cap_override: _refCapOverride(),
    composite_grid_enabled: (_getAdvancedMode() === 'grid'),
    multi_panel_strategy: ((document.querySelector('input[name="grid-strategy"]:checked') || {}).value) || 'grid2v',
    multiref_enabled: (_getAdvancedMode() === 'multiref'),
    smartref_enabled: (_getAdvancedMode() === 'smartref'),
    ff_lf_mode_enabled: (_getAdvancedMode() === 'ff_lf'),
    stop_after_stage: ('stop_after_stage' in _bench) ? _bench.stop_after_stage : (document.getElementById('f-stop').value || null),
    ...(_bench.benchmark_dim ? { benchmark_dim: _bench.benchmark_dim } : {}),
    ..._sdAutoJudgeConfig(_selRaw),
    ..._reuse,
    ..._sdFullProbeConfig(),
    selection_mode: (_selRaw === 'hitl') ? 'manual' : _selRaw,
  };
}

// 全流程对比：把 benchmark_dim + 指定固定 LLM/Image 写进 run_config（后端据此走串联编排）。
function _sdFullProbeConfig() {
  if (_sdBenchmarkDim() !== 'full') return {};
  return {
    benchmark_dim: 'full',
    fixed_llm: (document.getElementById('sd-full-fixed-llm') || {}).value || '',
    fixed_image: (document.getElementById('sd-full-fixed-image') || {}).value || '',
  };
}

// 用当前勾选的 LLM / Image 组件填充「指定固定 LLM / Image」下拉（保留仍有效的已选项）。
function _refreshSdFullFixedOptions() {
  const fill = (selId, group) => {
    const sel = document.getElementById(selId);
    if (!sel) return;
    const checked = [...document.querySelectorAll(`input[name="${group}"]:checked`)].map(i => i.value);
    const prev = sel.value;
    const placeholder = group === 'llm' ? '从所选 LLM 中选择…' : '从所选 Image 中选择…';
    const opts = checked.map(v => `<option value="${esc(v)}">${esc(stem(v))}</option>`).join('');
    sel.innerHTML = `<option value="">${placeholder}</option>${opts}`;
    if (checked.includes(prev)) sel.value = prev;
    else if (checked.length === 1) sel.value = checked[0]; // 只勾了一个时默认选它
  };
  fill('sd-full-fixed-llm', 'llm');
  fill('sd-full-fixed-image', 'image');
}

// 是否处于「短剧生成 + 全流程对比」状态。
function _isSdFullProbe() {
  const cat = (document.querySelector('input[name="gen-category"]:checked') || {}).value || '';
  return cat === 'short_drama'
    && typeof _sdBenchmarkDim === 'function' && _sdBenchmarkDim() === 'full';
}

// 在组件清单里按 stem 找到某个 checkbox（值形如 "gpt_5_5.yaml"）。
function _sdFindComponentBox(group, stemName) {
  return [...document.querySelectorAll(`input[name="${group}"]`)]
    .find(b => stem(b.value) === stemName || b.value === stemName || b.value === stemName + '.yaml');
}

// 批量设置某组组件的勾选状态（predicate(box, index) → 是否勾选）。
function _sdSetGroupChecked(group, predicate) {
  [...document.querySelectorAll(`input[name="${group}"]`)].forEach((b, i) => { b.checked = !!predicate(b, i); });
}

// 把固定下拉设为某 stem（仅当该项已在下拉里，即对应组件已勾选）。
function _sdSelectFixedIfAvailable(selId, stemName) {
  const sel = document.getElementById(selId);
  if (!sel) return;
  const opt = [...sel.options].find(o => o.value && (stem(o.value) === stemName || o.value === stemName));
  if (opt) sel.value = opt.value;
}

// 「短剧生成 + 全流程对比」默认模式不需要二次确认的生成模式：首尾帧 / 宫格 / 多参考。
const _SD_FULL_PRESET_MODES = ['ff_lf', 'grid', 'multiref'];

// 「短剧生成 + 全流程对比」默认预填：按当前生成模式批量勾选组件 + 固定 LLM/Image 默认值 + 勾选上传对象存储。
//   - 首尾帧模式：默认勾选所有 LLM / Image / Video 组件；
//   - 宫格生视频 / 多参考生视频：默认勾选所有 LLM 与 Image，Video 取前 5 个（5 个高级模型）；
//   - 其它模式（标准 / 智能继承）：不批量勾选（提交时另有二次确认）。
// 无论何种模式，都默认固定 LLM=gpt_5_5、固定 Image=gpt_image_2，并勾选上传对象存储。
function _sdFullApplyDefaults() {
  if (!_isSdFullProbe()) return;
  const mode = (typeof _getAdvancedMode === 'function') ? _getAdvancedMode() : 'standard';
  // 默认勾选一律跳过被新版替代的旧模型（_SUPERSEDED_MODELS）；
  // 它们仍可手动勾选，只是不进入批量预填的默认集合，由最新版顶替。
  const _notOld = (b) => !_isSuperseded(b.value);
  if (mode === 'ff_lf') {
    _sdSetGroupChecked('llm', _notOld);
    _sdSetGroupChecked('image', () => true);
    _sdSetGroupChecked('video', _notOld);
  } else if (mode === 'grid' || mode === 'multiref') {
    _sdSetGroupChecked('llm', _notOld);
    _sdSetGroupChecked('image', () => true);
    // 高级视频模型（_GRID_SUPPORTED_VIDEO_PATTERNS：seedance_2_5 / wan_3_0 / minimax_h3）。
    _sdSetGroupChecked('video', (b) =>
      _GRID_SUPPORTED_VIDEO_PATTERNS.some(p => b.value.includes(p)) && _notOld(b));
  }
  // 固定 LLM / Image 默认值：先确保对应组件被勾选，再设为固定。
  const _fl = _sdFindComponentBox('llm', 'gpt_5_5');
  if (_fl && !_fl.checked) _fl.checked = true;
  const _fi = _sdFindComponentBox('image', 'gpt_image_2');
  if (_fi && !_fi.checked) _fi.checked = true;
  // 组件勾选变化后的联动（一次性，避免逐个 dispatch change）。
  if (typeof _updateVideoModelWarn === 'function') _updateVideoModelWarn();
  if (typeof _updateGridVisibility === 'function') _updateGridVisibility();
  if (typeof _updateVideoBucketLock === 'function') _updateVideoBucketLock();
  if (typeof _refreshSdFullFixedOptions === 'function') _refreshSdFullFixedOptions();
  _sdSelectFixedIfAvailable('sd-full-fixed-llm', 'gpt_5_5');
  _sdSelectFixedIfAvailable('sd-full-fixed-image', 'gpt_image_2');
  // 上传对象存储 默认勾选。
  const exp = document.getElementById('f-export'); if (exp) exp.checked = true;
  if (typeof _syncParallelDefault === 'function') _syncParallelDefault();
  // 批量默认勾选可能把 discouraged 模型勾回 → 风格锁定须放在批量勾选之后。
  if (typeof _applyDiscouragedVideoLock === 'function') _applyDiscouragedVideoLock();
}

// ── 批量任务模式：对某一类组件做受控变量对比，自动决定截止阶段 / 复用阶段 / 是否需要源系列 ──
//   对 LLM ：多 LLM → 截止「分镜设计」(llm_text)，不复用
//   对 图像：固定 LLM·多图像 → 截止「参考图」(characters)，复用①的分镜(llm_text)
//   对 视频：固定 LLM+图像·多视频 → 完整生成，复用②的分镜设计 + 参考图(frames)
//            注：必须用 frames 档而非 characters 档 —— characters 档只复用角色图/
//            元素图，会「重跑分镜设计」（见 _REUSE_CHARACTERS_TOP_FILES 不含
//            storyboard.json）。视频模型对比应固定 LLM+Image 的全部产出（含分镜），只让
//            视频模型变化，否则各视频模型各自重跑分镜→分镜不一致→视频对比不公平。
const _SD_BENCH = {
  llm:   { stop: 'llm_text',   reuse: null,        needSource: false,
           hint: '阶段①：勾选多个 LLM，自动截止到「分镜设计」，无需复用。外部评测后选出最佳 LLM。' },
  image: { stop: 'characters', reuse: 'llm_text',  needSource: true,
           hint: '阶段②：固定 LLM（由源组合决定）、勾选多个图像模型，自动截止到「所有参考图」，逐集复用源系列的分镜设计。' },
  video: { stop: '',           reuse: 'frames',     needSource: true,
           hint: '阶段③：固定 LLM+图像（由源组合决定）、勾选多个视频模型，完整生成，逐集复用源系列的分镜设计 + 所有参考图（只重跑视频，确保各视频模型拿到同一份分镜）。' },
};

// 对比档位随生成模式调整（图像模型对比的截止阶段 mode-aware）：
//   - 凡帧图阶段会产出「视频参考图」的范式，图像模型对比都须 stop=frames，才能①在帧层面比较
//     图像模型，②让后续视频模型对比（reuse=frames）复用同一份固定帧 → 各视频模型公平：
//       · standard / ff_lf：帧图 = 首尾帧（first/last_frame.png，图像模型产出）
//       · grid2v / keyframe2v（mode="grid"）：帧图 = 宫格合成图 / 关键帧 grid_panels
//         （图像模型产出，是 refimg2v 的参考图本体）。宫格布局受视频模型 max_reference_images
//         影响——用固定 video 的 cap 生成；视频模型对比中 cap 一致者复用、不一致者 reuse 兜底重算。
//   - multiref / smartref：帧图阶段被跳过，视频参考图 = characters 阶段的关键元素图，
//     故保持 stop=characters。
function _sdBenchSpec(dim) {
  const spec = _SD_BENCH[dim];
  if (!spec) return spec;
  if (dim === 'image') {
    const mode = (typeof _getAdvancedMode === 'function') ? (_getAdvancedMode() || 'standard') : 'standard';
    if (mode !== 'multiref' && mode !== 'smartref') {
      const _modeLabel = mode === 'grid' ? '宫格/关键帧' : (mode === 'ff_lf' ? '首尾帧' : '标准');
      return Object.assign({}, spec, {
        stop: 'frames',
        hint: `阶段②（${_modeLabel}模式）：固定 LLM（由源组合决定）、勾选多个图像模型，自动截止到「分镜帧图」（角色图 + 帧图，完整比较图像模型），逐集复用源系列分镜；后续视频模型对比复用同一份固定帧。`,
      });
    }
  }
  return spec;
}

function _sdBenchmarkDim() {
  return (document.getElementById('sd-benchmark-dim') || {}).value || '';
}

// 并发数默认 = 勾选的组合数量：
//   - 批量任务模式：当前对比维度勾选的模型数（其它维度固定/占位）
//   - 其它（启用且非置灰）：LLM × Image × Video 勾选数之积
// 字段被置灰（多集连续生成）时不动。上限 32。
function _syncParallelDefault() {
  const inp = document.getElementById('f-parallel');
  if (!inp || inp.disabled) return;
  const cnt = (g) => document.querySelectorAll(`input[name="${g}"]:checked`).length;
  const dim = (typeof _sdBenchmarkDim === 'function') ? _sdBenchmarkDim() : '';
  let n;
  if (dim === 'full') {
    // 全流程对比：各段并发数 = 该段对比维度的模型数，取三段最大值作为统一并发默认
    n = Math.max(cnt('llm'), cnt('image'), cnt('video'));
  } else if (dim && typeof _SD_BENCH !== 'undefined' && _SD_BENCH[dim]) {
    n = cnt(dim);
  } else {
    n = cnt('llm') * cnt('image') * cnt('video');
  }
  if (n >= 1) inp.value = String(Math.min(n, 32));
}

// 返回 {stop_after_stage, [reuse_from_series, reuse_from_combo, reuse_stage]}；未启用返回 {}
function _sdBenchmarkConfig() {
  const dim = _sdBenchmarkDim();
  if (!dim || !_SD_BENCH[dim]) return {};
  const spec = _sdBenchSpec(dim);
  // 官方原生协议对比维度：后端 create_series 据此把分组命名补成「剧本名·阶段标签·时长桶·多集系列」，
  // 与全流程对比各段命名一致。
  const out = { benchmark_dim: dim, stop_after_stage: spec.stop || null };
  if (spec.needSource) {
    const series = _sdResolveReuseSeriesId();
    const combo = (document.getElementById('sd-reuse-combo') || {}).value || '';
    if (series && combo) {
      out.reuse_from_series = series;
      out.reuse_from_combo = combo;
      out.reuse_stage = spec.reuse;
    }
  }
  return out;
}

// 提交前校验：图像/视频模型对比必须选定源系列+组合；全流程对比须指定固定 LLM/Image。
function _sdBenchmarkValidate() {
  const dim = _sdBenchmarkDim();
  if (dim === 'augment') {
    const probeId = (document.getElementById('sd-augment-probe') || {}).value || '';
    if (!probeId) return '增补模型对比：请选择要挂靠的全流程对比（按归档+生成模式匹配；多个时请选其一）';
    const cnt = (g) => document.querySelectorAll(`input[name="${g}"]:checked`).length;
    if (!cnt('llm') && !cnt('image') && !cnt('video')) return '增补模型对比：请至少勾选一个要增补的模型（LLM / 图像 / 视频）';
    return null;
  }
  if (dim === 'full') {
    const fl = (document.getElementById('sd-full-fixed-llm') || {}).value || '';
    const fi = (document.getElementById('sd-full-fixed-image') || {}).value || '';
    const cnt = (g) => document.querySelectorAll(`input[name="${g}"]:checked`).length;
    if (!cnt('llm') || !cnt('image') || !cnt('video')) return '全流程对比：请在上方选好 LLM / Image / Video 组件各至少一项';
    if (!fl) return '全流程对比：请指定 1 种固定 LLM（贯穿②③阶段）';
    if (!fi) return '全流程对比：请指定 1 种固定 Image（贯穿③阶段）';
    return null;
  }
  if (!dim || !_SD_BENCH[dim] || !_SD_BENCH[dim].needSource) return null;
  const series = _sdResolveReuseSeriesId();
  const combo = (document.getElementById('sd-reuse-combo') || {}).value || '';
  if (!series || !combo) return '对比（图像/视频）需选定「源系列」和「源组合」作为固定前置';
  // 视频模型对比阶段复用同一份上游分镜/帧，而不同时长桶（如 10s / 15s）的分镜从分镜设计阶段
  // 就不同，无法共用一份前置 → 禁止同时选跨桶视频模型（与后端 create_series 硬校验一致）。
  if (dim === 'video' && _durationTieringActive()) {
    const tiers = state._durationTiers;
    const vids = [...document.querySelectorAll('input[name="video"]:checked')].map(i => i.value);
    const buckets = new Set(vids.map(v => {
      const hit = _resolveDurationTier(v, tiers);
      if (hit) return `tier:${hit.name}`;
      const mx = _videoMaxSupportedAll(v);
      return `dur:${mx != null ? mx : 'default'}`;
    }));
    if (buckets.size > 1) {
      return '视频模型对比阶段不能同时选择跨时长桶的视频模型（如 10s 桶与 15s 桶）：视频模型对比复用同一份上游分镜/帧，而不同时长桶的分镜从分镜设计阶段就不同。请按时长桶分别发起视频模型对比，或改用「全流程对比」（会自动按桶从分镜设计阶段分别生成）。';
    }
  }
  return null;
}

let _sdSeriesCache = null;

// 源系列下拉项的展示文本（按任务名搜索），尾部编码 series_id 以便回解析。
// 不拼归档（系列名通常已含剧名，再拼归档会出现两次剧名）；#id 已可唯一区分同名系列。
function _sdSeriesOptionLabel(s) {
  return `${s.group_name || s.series_id} #${s.series_id}`;
}

// 从输入框当前值解析出 series_id：优先取尾部 #id；否则按任务名精确/前缀匹配
function _sdResolveReuseSeriesId() {
  const raw = ((document.getElementById('sd-reuse-series') || {}).value || '').trim();
  if (!raw) return '';
  const m = raw.match(/#([0-9a-zA-Z]+)\s*$/);
  if (m) {
    const id = m[1];
    if ((_sdSeriesCache || []).some(s => s.series_id === id)) return id;
  }
  const cache = _sdSeriesCache || [];
  let hit = cache.find(s => (s.group_name || '') === raw || _sdSeriesOptionLabel(s) === raw);
  if (!hit) hit = cache.find(s => (s.group_name || '').includes(raw));
  return hit ? hit.series_id : '';
}

// 批量任务模式切换：自动设截止阶段 + 显隐源系列选择器 + 提示文案。
async function onSdBenchmarkDimChange() {
  const dim = _sdBenchmarkDim();
  // 切换对比维度时刷新视频桶锁定：进入 video 维度则按已选桶锁定其它桶，离开则解锁。
  if (typeof _updateVideoBucketLock === 'function') _updateVideoBucketLock();
  const fullFields = document.getElementById('sd-full-fields');

  // ── 全流程对比：单独处理（自动串联三段，不用单段的 stop/reuse 档位）──
  if (dim === 'full') {
    const fields = document.getElementById('sd-reuse-fields');
    const hint = document.getElementById('sd-benchmark-hint');
    const fstop = document.getElementById('f-stop');
    if (fields) fields.style.display = 'none';
    const augF = document.getElementById('sd-augment-fields');
    if (augF) augF.style.display = 'none';
    if (fullFields) fullFields.style.display = 'grid';
    _refreshSdFullFixedOptions();
    if (hint) hint.textContent = '全流程对比：① 对所选多个 LLM 做批量对比（截止分镜设计）→ ② 用「指定 LLM」结果作源、对所选多个图像模型做批量对比 → ③ 用「指定 LLM+Image」结果作源、对所选多个视频模型做批量对比。三段自动串联，各段为独立系列，可在任务列表用「对比阶段」筛选区分。';
    if (fstop) { fstop.disabled = false; }  // 截止阶段由各段内部决定，这里不锁定
    _syncParallelDefault();
    const autoRadio = document.querySelector('input[name="sd-run-mode"][value="auto"]');
    if (autoRadio && !autoRadio.checked) { autoRadio.checked = true; if (typeof toggleSdRunMode === 'function') toggleSdRunMode(); }
    // 默认预填：固定 LLM=gpt_5_5、固定 Image=gpt_image_2、上传对象存储，并按生成模式批量勾选组件。
    _sdFullApplyDefaults();
    return;
  }
  if (fullFields) fullFields.style.display = 'none';

  // ── 增补模型对比：挂靠已有 full_probe，按类型把新模型并入对应阶段 ──
  if (dim === 'augment') {
    const fields = document.getElementById('sd-reuse-fields');
    const aug = document.getElementById('sd-augment-fields');
    const hint = document.getElementById('sd-benchmark-hint');
    const fstop = document.getElementById('f-stop');
    if (fields) fields.style.display = 'none';
    if (aug) aug.style.display = 'grid';
    if (hint) hint.textContent = '增补模型对比：在上方 LLM / 图像 / 视频 组件里勾选要新增的模型，系统按「已拆解剧本 + 生成模式」匹配已有「全流程对比」，把新模型按类型并入对应阶段（复用同一上游产物，与第一批完全并列）。请先在上方「来源」选择该剧本对应的已拆解短剧、并选好生成模式。';
    if (fstop) fstop.disabled = false;  // 截止/复用按增补类型自动路由，不锁定
    const autoRadio = document.querySelector('input[name="sd-run-mode"][value="auto"]');
    if (autoRadio && !autoRadio.checked) { autoRadio.checked = true; if (typeof toggleSdRunMode === 'function') toggleSdRunMode(); }
    await _refreshAugmentProbes();
    return;
  }
  const augFields = document.getElementById('sd-augment-fields');
  if (augFields) augFields.style.display = 'none';

  const spec = _sdBenchSpec(dim);
  const fields = document.getElementById('sd-reuse-fields');
  const hint = document.getElementById('sd-benchmark-hint');
  const fstop = document.getElementById('f-stop');
  if (hint) hint.textContent = spec ? spec.hint : '';
  if (fields) fields.style.display = (spec && spec.needSource) ? 'grid' : 'none';
  // 自动设置并锁定「截止阶段」（对比维度决定）
  if (fstop) {
    if (spec) {
      fstop.value = spec.stop;
      fstop.disabled = true;
      if (typeof onStopStageChange === 'function') onStopStageChange();
    } else {
      fstop.disabled = false;
    }
  }
  // 并发数默认 = 勾选的组合数量（对比维度模型数）
  if (spec) _syncParallelDefault();
  // 启用批量任务模式：默认「全自动」运行 + 「上传对象存储」
  if (spec) {
    const autoRadio = document.querySelector('input[name="sd-run-mode"][value="auto"]');
    if (autoRadio && !autoRadio.checked) {
      autoRadio.checked = true;
      if (typeof toggleSdRunMode === 'function') toggleSdRunMode();
    }
    const exp = document.getElementById('f-export');
    if (exp) exp.checked = true;
  }
  if (spec && spec.needSource) {
    try {
      _sdSeriesCache = await api('/api/series');
      const dl = document.getElementById('sd-reuse-series-list');
      if (dl) dl.innerHTML = (_sdSeriesCache || [])
        .map(s => `<option value="${esc(_sdSeriesOptionLabel(s))}"></option>`).join('');
      const comboSel = document.getElementById('sd-reuse-combo');
      if (comboSel) comboSel.innerHTML = '<option value="">选择源组合…</option>';
    } catch (e) { toast('加载历史系列失败: ' + e.message, 'error'); }
  }
}

// ── 增补模型对比：候选 probe 加载 / 提交 ──

// 当前选中的「已拆解短剧」归档（来源=existing 才有）；供 full_probe 匹配。
function _sdAugmentArchive() {
  const src = (document.querySelector('input[name="sd-source"]:checked') || {}).value || 'upload';
  if (src !== 'existing') return '';
  const sel = document.getElementById('sd-existing');
  const opt = sel && sel.options[sel.selectedIndex];
  return (opt && opt.getAttribute('data-archive')) || '';
}

// 按（归档 + 当前生成模式）拉取可增补的 full_probe 候选，填入下拉。
async function _refreshAugmentProbes() {
  const sel = document.getElementById('sd-augment-probe');
  if (!sel) return;
  const mode = (typeof _getAdvancedMode === 'function') ? (_getAdvancedMode() || 'standard') : 'standard';
  // 宫格模式下区分子路线（grid2v / keyframe2v）：两条路线帧产物不同，须挂到同一路线的 probe。
  const strategy = (mode === 'grid')
    ? (((document.querySelector('input[name="grid-strategy"]:checked') || {}).value) || 'grid2v')
    : '';
  const archive = _sdAugmentArchive();
  if (!archive) {
    sel.innerHTML = '<option value="">（请先在「来源」选择已拆解的短剧）</option>';
    return;
  }
  try {
    const list = await api(`/api/full-probes/match?archive=${encodeURIComponent(archive)}&mode=${encodeURIComponent(mode)}&strategy=${encodeURIComponent(strategy)}`);
    if (!Array.isArray(list) || !list.length) {
      sel.innerHTML = `<option value="">（该剧本在当前生成模式下暂无可增补的全流程对比）</option>`;
      return;
    }
    sel.innerHTML = list.map(p => {
      const strat = p.multi_panel_strategy ? ` · ${esc(p.multi_panel_strategy)}` : '';
      return `<option value="${esc(p.probe_id)}">${esc(p.series_name || p.probe_id)} · ${esc(p.status || '')}${strat} · #${esc(p.probe_id)}</option>`;
    }).join('');
    sel.onchange = onSdAugmentProbeChange;
    // 自动选中的首个 probe 也应用默认勾选（只勾未生成的新模型）。
    await onSdAugmentProbeChange();
  } catch (e) {
    sel.innerHTML = '<option value="">（加载失败）</option>';
  }
}

// 增补模型对比：选中挂靠的 full_probe 后，**默认只勾选**「按当前默认逻辑应勾选、但该
// probe 里尚未生成」的新模型（默认集合 − 已存在）。这样一键即可补齐新接入的最新模型
// （新接入但本 probe 尚未生成的模型），不会重复勾选已生成的。
async function onSdAugmentProbeChange() {
  if (typeof _sdBenchmarkDim === 'function' && _sdBenchmarkDim() !== 'augment') return;
  const probeId = (document.getElementById('sd-augment-probe') || {}).value || '';
  let existing = { llm: [], image: [], video: [] };
  if (probeId) {
    try {
      const rec = await api(`/api/full-probes/${probeId}`);
      if (rec && rec.existing_models) existing = rec.existing_models;
    } catch (e) { /* 拿不到已生成清单则退化为「不排除」，仍按默认集合勾选 */ }
  }
  _sdApplyAugmentDefaults(existing);
}

// 应用增补默认勾选：默认集合（与 _sdFullApplyDefaults 同口径、去旧版）− 已生成模型。
function _sdApplyAugmentDefaults(existing) {
  existing = existing || { llm: [], image: [], video: [] };
  const mode = (typeof _getAdvancedMode === 'function') ? _getAdvancedMode() : 'standard';
  const _notOld = (b) => !_isSuperseded(b.value);
  const _have = (group, b) => (existing[group] || []).includes(stem(b.value));
  // LLM / Image：默认全选（LLM 去旧版），减去已生成
  _sdSetGroupChecked('llm', (b) => _notOld(b) && !_have('llm', b));
  _sdSetGroupChecked('image', (b) => !_have('image', b));
  // Video：grid/multiref 仅高级模型；其它模式全选非旧版；统一去旧版 + 减去已生成
  const _isAdv = (b) => _GRID_SUPPORTED_VIDEO_PATTERNS.some(p => b.value.includes(p));
  _sdSetGroupChecked('video', (b) => {
    if (_have('video', b) || !_notOld(b)) return false;
    if (mode === 'grid' || mode === 'multiref') return _isAdv(b);
    return true;
  });
  if (typeof _updateVideoModelWarn === 'function') _updateVideoModelWarn();
  if (typeof _updateGridVisibility === 'function') _updateGridVisibility();
  if (typeof _updateVideoBucketLock === 'function') _updateVideoBucketLock();
  if (typeof _syncParallelDefault === 'function') _syncParallelDefault();
  // 批量默认勾选可能把 discouraged 模型勾回 → 风格锁定须放在批量勾选之后。
  if (typeof _applyDiscouragedVideoLock === 'function') _applyDiscouragedVideoLock();
}

// 已拆解短剧选择变化：augment 维度下同步刷新候选 probe。
function onSdExistingChange() {
  if (typeof _sdBenchmarkDim === 'function' && _sdBenchmarkDim() === 'augment') {
    _refreshAugmentProbes();
  }
  // 批量默认匹配入库 tag：把选中已拆解短剧记录的「剧集类型 / 台词语言」tag
  // 映射到运行参数的「风格预设 / 台词语言」。
  const sel = document.getElementById('sd-existing');
  const opt = sel && sel.options[sel.selectedIndex];
  if (opt) {
    _applySdTagsToRunParams(opt.getAttribute('data-style-tag') || '',
                            opt.getAttribute('data-language-tag') || '');
  }
}

// 短剧上传区的 tag 下拉变化：即时把 tag 应用到运行参数（新入库 + 全自动批量时也默认匹配）。
function onSdTagChange() {
  _applySdTagsToRunParams((document.getElementById('sd-style-tag') || {}).value || '',
                          (document.getElementById('sd-language-tag') || {}).value || '');
}

// 入库 tag → 运行参数默认：
//   剧集类型：漫剧→风格预设 manju，真人→风格预设 live_action（触发预设 change 回填风格/需求、处理不支持的视频模型）。
//   台词语言：中文→「中文」，英文→「English」。
// 复用 / 继承锁定时（预设 / 语言下拉被 disabled）不覆盖，尊重锁定来源。
function _applySdTagsToRunParams(styleTag, languageTag) {
  const presetEl = document.getElementById('f-style-preset');
  const langEl = document.getElementById('f-language');
  if (presetEl && !presetEl.disabled && styleTag) {
    const pid = (styleTag === '真人') ? 'live_action'
              : (styleTag === '漫剧') ? 'manju' : '';
    if (pid && [...presetEl.options].some(o => o.value === pid) && presetEl.value !== pid) {
      presetEl.value = pid;
      presetEl.dispatchEvent(new Event('change'));
    }
  }
  if (langEl && !langEl.disabled && languageTag) {
    const lang = (languageTag === '英文' || /english/i.test(languageTag)) ? 'English'
               : (languageTag === '中文') ? '中文' : '';
    if (lang && [...langEl.options].some(o => o.value === lang)) langEl.value = lang;
  }
}

// 提交增补模型对比：把勾选的 LLM/图像/视频模型并入选中的 full_probe 对应阶段。
async function _submitAugment() {
  if (window._sdSubmitting) { toast('处理中，请勿重复提交', 'info'); return; }
  const probeId = (document.getElementById('sd-augment-probe') || {}).value || '';
  if (!probeId) { toast('请选择要挂靠的全流程对比（按归档+生成模式匹配）', 'error'); return; }
  const getChecked = (name) => [...document.querySelectorAll(`input[name="${name}"]:checked`)].map(i => i.value);
  const body = { llm: getChecked('llm'), image: getChecked('image'), video: getChecked('video') };
  if (!body.llm.length && !body.image.length && !body.video.length) {
    toast('请至少勾选一个要增补的模型（LLM / 图像 / 视频）', 'error'); return;
  }
  const btn = document.getElementById('sd-submit-btn');
  window._sdSubmitting = true;
  if (btn) btn.disabled = true;
  try {
    const data = await api(`/api/full-probes/${probeId}/augment`, { method: 'POST', body: JSON.stringify(body) });
    const results = data.results || [];
    const added = results.filter(r => r.action === 'merged' || r.action === 'created').length;
    const exists = results.filter(r => r.action === 'exists').length;
    const skipped = results.filter(r => r.action === 'skip');
    let msg = `增补完成：${added} 个已并入对应阶段并开跑`;
    if (exists) msg += `，${exists} 个已存在（跳过）`;
    if (skipped.length) {
      msg += `，${skipped.length} 个未能并入`;
      skipped.forEach(s => console.warn('[augment skip]', s.type, s.model, s.reason));
    }
    toast(msg, skipped.length ? 'warning' : 'success');
    if (added && typeof showView === 'function') { showView('tasks'); if (typeof loadTasks === 'function') loadTasks(); }
  } catch (e) {
    toast('增补失败: ' + e.message, 'error');
  } finally {
    window._sdSubmitting = false;
    if (btn) btn.disabled = false;
  }
}

function onSdReuseSeriesChange() {
  const sid = _sdResolveReuseSeriesId();
  const comboSel = document.getElementById('sd-reuse-combo');
  const rec = (_sdSeriesCache || []).find(s => s.series_id === sid);
  const combos = (rec && rec.combos) ? rec.combos : [];
  comboSel.innerHTML = '<option value="">选择源组合…</option>' +
    combos.map(c => {
      const label = c.shared
        ? `${stem(c.llm)}×${stem(c.image)}`
        : `${stem(c.llm)}×${stem(c.image)}×${stem((c.videos && c.videos[0]) || c.video || '')}`;
      return `<option value="${esc(label)}">${esc(label)}</option>`;
    }).join('');
}

// 短剧批量任务：选定源组合后，自动固定「对比维度之前的组件」+ 生成模式 + 需固定的设置。
//   - 图像模型对比（dim=image，对比维度=Image）：固定 LLM（之前的组件）。
//   - 视频模型对比（dim=video，对比维度=Video）：固定 LLM + Image。
//   - 生成模式（标准/宫格/多参考/智能参考）+ grid 子路线 + 时长感知/自适应时长/候选数/
//     风格/语言，从源系列 config 一并固定，保证与源一致、各对比分支前置统一。
// 对比维度本身（image / video）不动，留给用户勾选对比候选。
async function onSdReuseComboChange() {
  const dim = (typeof _sdBenchmarkDim === 'function') ? _sdBenchmarkDim() : '';
  if (dim !== 'image' && dim !== 'video') return;
  const sid = _sdResolveReuseSeriesId();
  const rec = (_sdSeriesCache || []).find(s => s.series_id === sid);
  if (!rec) return;
  const comboVal = ((document.getElementById('sd-reuse-combo') || {}).value || '').trim();
  if (!comboVal) return;
  const combo = (rec.combos || []).find(c => {
    const label = c.shared
      ? `${stem(c.llm)}×${stem(c.image)}`
      : `${stem(c.llm)}×${stem(c.image)}×${stem((c.videos && c.videos[0]) || c.video || '')}`;
    return label === comboVal;
  });
  if (!combo) return;
  const cfg = rec.config || {};

  // 固定组件 = 单选（命中勾上、其余取消）；value 兼容 stem 与带 .yaml 文件名。
  const setComp = (group, value) => {
    if (!value) return true;
    const sv = stem(value);
    let matched = false;
    document.querySelectorAll(`input[name="${group}"]`).forEach(cb => {
      const hit = cb.value === value || stem(cb.value) === sv;
      cb.checked = hit;
      if (hit) matched = true;
    });
    return matched;
  };
  const setVal = (id, v) => { const el = document.getElementById(id); if (el && v != null && v !== '') el.value = v; };
  const setChk = (id, v) => { const el = document.getElementById(id); if (el && v != null) el.checked = !!v; };

  // 1) 固定批量任务之前的组件
  const missing = [];
  if (!setComp('llm', combo.llm)) missing.push(`LLM(${stem(combo.llm)})`);
  if (dim === 'video' && !setComp('image', combo.image)) missing.push(`Image(${stem(combo.image)})`);

  // 2) 生成模式（高级视频模式）+ grid 子路线
  const mode = cfg.smartref_enabled ? 'smartref'
    : cfg.composite_grid_enabled ? 'grid'
    : cfg.multiref_enabled ? 'multiref'
    : cfg.ff_lf_mode_enabled ? 'ff_lf' : 'standard';
  const modeRadio = document.querySelector(`input[name="advanced-mode"][value="${mode}"]`);
  if (modeRadio && !modeRadio.disabled) modeRadio.checked = true;
  if (mode === 'grid' && cfg.multi_panel_strategy) {
    const gs = document.querySelector(`input[name="grid-strategy"][value="${cfg.multi_panel_strategy}"]`);
    if (gs && !gs.disabled) gs.checked = true;
  }

  // 3) 其它需固定的设置（与源系列一致）
  setChk('f-adaptive-duration', cfg.adaptive_duration);
  setChk('f-duration-aware-storyboard', cfg.duration_aware_storyboard);
  // 统一参考图 cap（高级范式）：还原下拉值（null/未设 → 不统一）。可见性由 _updateCrossBucketWarn 决定。
  const _capSel = document.getElementById('f-unified-ref-cap');
  if (_capSel) _capSel.value = (cfg.ref_cap_override != null ? String(cfg.ref_cap_override) : 'none');
  setVal('f-style', cfg.style);
  setVal('f-language', cfg.language);
  setVal('f-char-cand', cfg.character_candidate_count);
  setVal('f-frame-cand', cfg.frame_candidate_count);
  setVal('f-video-cand', cfg.video_candidate_count);

  // 4) 触发联动（高级模式可见性 / 视频警告 / reuse 档位 / 并发默认）
  if (typeof _bindGridEnabledToggle === 'function') _bindGridEnabledToggle();
  if (typeof _updateGridVisibility === 'function') _updateGridVisibility();
  if (typeof _updateVideoModelWarn === 'function') _updateVideoModelWarn();
  if (typeof _updateCrossBucketWarn === 'function') _updateCrossBucketWarn();
  if (typeof _refreshReuseStageOptions === 'function') _refreshReuseStageOptions();
  if (typeof _syncParallelDefault === 'function') _syncParallelDefault();

  // 4b) 生成模式刚由源组合改变 → 批量任务截止阶段是 mode-aware 的（标准模式图像模型对比=frames），
  //     重设并锁定 f-stop，使其与最终生成模式一致（onSdBenchmarkDimChange 设值时模式还是默认值）。
  const _specNow = _sdBenchSpec(dim);
  const _fstop = document.getElementById('f-stop');
  if (_specNow && _fstop) {
    _fstop.value = _specNow.stop;
    _fstop.disabled = true;
    if (typeof onStopStageChange === 'function') onStopStageChange();
    const _hintEl = document.getElementById('sd-benchmark-hint');
    if (_hintEl) _hintEl.textContent = _specNow.hint;
  }

  // 5) 固定故事文档（.docx）：对比必须用源系列同一份已拆解短剧（reuse 按 script_id 逐集
  //    对齐，换文档会导致复用找不到对应集而失败）。切到「选择已拆解的文档」并选中源分组对应
  //    的短剧。
  let docMsg = '';
  let docWarn = false;
  const archive = (rec.archive || cfg.archive || '').trim();
  if (archive) {
    try {
      const list = await api('/api/short-drama');
      const drama = (list || []).find(d => (d.archive || '').trim() === archive);
      const exRadio = document.querySelector('input[name="sd-source"][value="existing"]');
      if (exRadio) exRadio.checked = true;
      const up = document.getElementById('sd-upload-area');
      const ex = document.getElementById('sd-existing-area');
      if (up) up.style.display = 'none';
      if (ex) ex.style.display = '';
      const sel = document.getElementById('sd-existing');
      if (sel) {
        sel.innerHTML = (list && list.length)
          ? list.map(d => {
              const _tagStr = [d.style_tag, d.language_tag].filter(Boolean).join('/');
              const _tagLabel = _tagStr ? ` · ${_tagStr}` : '';
              return `<option value="${esc(d.drama_id)}" data-archive="${esc(d.archive || '')}" data-style-tag="${esc(d.style_tag || '')}" data-language-tag="${esc(d.language_tag || '')}">${esc(d.title || d.drama_id)} · ${d.episode_count || 0}集${esc(_tagLabel)} · ${esc(d.created_at || '')}</option>`;
            }).join('')
          : '<option value="">（暂无已拆解的短剧，请先上传拆解）</option>';
        if (drama) { sel.value = drama.drama_id; docMsg = ` + 故事文档「${drama.title || drama.drama_id}」`; }
      }
      if (typeof toggleSdRunMode === 'function') toggleSdRunMode();
      if (!drama) { docMsg = `；⚠ 未找到源分组「${archive}」对应的已拆解短剧（请确认该短剧仍在库）`; docWarn = true; }
    } catch (e) { /* best-effort：文档固定失败不阻断组件/模式固定 */ }
  }

  const fixedLabel = dim === 'video' ? 'LLM + Image' : 'LLM';
  let msg = `已按源组合固定 ${fixedLabel} 与生成模式（${mode}）${docMsg}`;
  if (missing.length) msg += `；未匹配到组件：${missing.join('、')}（请确认其在勾选列表中）`;
  if (typeof toast === 'function') toast(msg, (missing.length || docWarn) ? 'warning' : 'info');
}

// 来源=选择已拆解：复用已有拆解记录（review=已在库 / auto=开跑 series），不重拆。
async function submitShortDramaExisting() {
  if (window._sdSubmitting) { toast('处理中，请勿重复提交', 'info'); return; }
  // 增补模型对比：不重跑剧本，直接把新模型并入已选 full_probe 对应阶段。
  if (typeof _sdBenchmarkDim === 'function' && _sdBenchmarkDim() === 'augment') {
    await _submitAugment();
    return;
  }
  const dramaId = (document.getElementById('sd-existing') || {}).value || '';
  if (!dramaId) { toast('请选择一个已拆解的短剧', 'error'); return; }
  const runMode = (document.querySelector('input[name="sd-run-mode"]:checked') || {}).value || 'review';
  const getChecked = (name) => [...document.querySelectorAll(`input[name="${name}"]:checked`)].map(i => i.value);
  const llmSel = getChecked('llm');
  const body = { run_mode: runMode, llm_model: llmSel[0] || '' };
  if (runMode === 'auto') {
    const _bmErr = _sdBenchmarkValidate();
    if (_bmErr) { toast(_bmErr, 'error'); return; }
    // 短剧生成 + 全流程对比：用「其它」生成模式（非 首尾帧 / 宫格 / 多参考）提交需二次确认。
    if (typeof _isSdFullProbe === 'function' && _isSdFullProbe()) {
      const _mode = (typeof _getAdvancedMode === 'function') ? _getAdvancedMode() : 'standard';
      if (_SD_FULL_PRESET_MODES.indexOf(_mode) === -1) {
        const _modeName = { standard: '标准模式', smartref: '智能继承生视频' }[_mode] || _mode;
        if (!confirm(`当前生成模式为「${_modeName}」，不是常用的 首尾帧 / 宫格生视频 / 多参考生视频 模式。\n确定要用此模式提交「短剧生成 + 全流程对比」吗？`)) {
          return;
        }
      }
    }
    const cfg = _sdBuildRunConfig();
    if (!cfg.llm.length || !cfg.image.length || !cfg.video.length) {
      toast('全自动模式：请先在上方选好 LLM / Image / Video 组件', 'error'); return;
    }
    body.run_config = cfg;
  }
  const btn = document.getElementById('sd-submit-btn');
  window._sdSubmitting = true;
  if (btn) btn.disabled = true;
  try {
    const data = await api(`/api/short-drama/${dramaId}/run`, { method: 'POST', body: JSON.stringify(body) });
    if (data.series_id) {
      toast('已复用拆解结果并开始生成', 'success');
      if (typeof showView === 'function') { showView('tasks'); if (typeof loadTasks === 'function') loadTasks(); }
    } else {
      toast(`已复用「${data.title || dramaId}」（分组「${data.archive}」已在剧本库，可用「多集连续生成」开跑）`, 'success');
    }
  } catch (e) {
    toast('使用拆解失败: ' + e.message, 'error');
  } finally {
    window._sdSubmitting = false;
    if (btn) btn.disabled = false;
  }
}

async function submitShortDrama() {
  // 增补模型对比：挂靠已有 full_probe，不依赖上传/拆解，直接走增补流程。
  if (typeof _sdBenchmarkDim === 'function' && _sdBenchmarkDim() === 'augment') {
    await _submitAugment();
    return;
  }
  // 来源=选择已拆解 → 复用已有记录，不走上传拆解。
  const _src = (document.querySelector('input[name="sd-source"]:checked') || {}).value || 'upload';
  if (_src === 'existing') { await submitShortDramaExisting(); return; }

  // 重入保护：拆解进行中（LLM 较慢）时忽略再次触发，避免重复提交相同配置。
  if (window._sdSubmitting) { toast('短剧拆解进行中，请勿重复提交', 'info'); return; }

  const fileEl = document.getElementById('sd-file');
  const file = fileEl && fileEl.files && fileEl.files[0];
  if (!file) { toast('请先选择一个 .docx 故事文档', 'error'); return; }
  if (!file.name.toLowerCase().endsWith('.docx')) { toast('仅支持 .docx 文件', 'error'); return; }

  const n = parseInt(document.getElementById('sd-episodes').value) || 0;
  if (n < 1 || n > 100) { toast('集数需在 1~100 之间', 'error'); return; }

  const runMode = (document.querySelector('input[name="sd-run-mode"]:checked') || {}).value || 'review';
  if (runMode === 'auto' && n > 1 && (document.getElementById('f-stop').value || '') === 'llm_text') {
    toast('多集短剧的截止阶段不能选「剧本分析后停止（不跑肖像）」：后续集需继承前面已完成的人物肖像。请改选「角色肖像后停止」及之后的阶段，或完整流程。', 'error');
    return;
  }
  const getChecked = (name) => [...document.querySelectorAll(`input[name="${name}"]:checked`)].map(i => i.value);
  const llmSel = getChecked('llm');

  const fd = new FormData();
  fd.append('file', file);
  fd.append('episode_count', String(n));
  fd.append('title', (document.getElementById('sd-title').value || '').trim());
  fd.append('llm_model', llmSel[0] || '');
  fd.append('run_mode', runMode);
  // 入库 tag：剧集类型（真人/漫剧）+ 台词语言（中文/英文）。写入分集剧本 tags 与短剧记录，
  // 供后续批量默认匹配风格预设 / 台词语言。
  fd.append('style_tag', (document.getElementById('sd-style-tag') || {}).value || '');
  fd.append('language_tag', (document.getElementById('sd-language-tag') || {}).value || '');

  if (runMode === 'auto') {
    const _bmErr = _sdBenchmarkValidate();
    if (_bmErr) { toast(_bmErr, 'error'); return; }
    // 短剧生成 + 全流程对比：用「其它」生成模式（非 首尾帧 / 宫格 / 多参考）提交需二次确认。
    if (typeof _isSdFullProbe === 'function' && _isSdFullProbe()) {
      const _mode = (typeof _getAdvancedMode === 'function') ? _getAdvancedMode() : 'standard';
      if (_SD_FULL_PRESET_MODES.indexOf(_mode) === -1) {
        const _modeName = { standard: '标准模式', smartref: '智能继承生视频' }[_mode] || _mode;
        if (!confirm(`当前生成模式为「${_modeName}」，不是常用的 首尾帧 / 宫格生视频 / 多参考生视频 模式。\n确定要用此模式提交「短剧生成 + 全流程对比」吗？`)) {
          return;
        }
      }
    }
    const cfg = _sdBuildRunConfig();
    if (!cfg.llm.length || !cfg.image.length || !cfg.video.length) {
      toast('全自动模式：请先在上方选好 LLM / Image / Video 组件', 'error'); return;
    }
    fd.append('run_config', JSON.stringify(cfg));
  }

  const btn = document.getElementById('sd-submit-btn');
  const resEl = document.getElementById('sd-result');
  window._sdSubmitting = true;
  if (btn) { btn.disabled = true; btn.textContent = '拆解中…'; }

  // ── 拆解过程在页面实时展示：进行中状态 + 计时（LLM 单次调用无中间进度，用计时器体现「正在处理」）──
  let _sdTimer = null;
  const _t0 = Date.now();
  if (resEl) {
    resEl.style.display = '';
    const _stage = runMode === 'auto'
      ? '正在用 LLM 拆解短剧（人物小传 / 场景设计 / 分集剧本），完成后将自动开始生成并跳转任务页…'
      : '正在用 LLM 拆解短剧（人物小传 / 场景设计 / 分集剧本），请稍候…';
    const _render = () => {
      const sec = Math.floor((Date.now() - _t0) / 1000);
      resEl.innerHTML = `<div style="background:var(--bg-2);border:1px solid var(--border);border-radius:6px;padding:10px 12px;font-size:13px;line-height:1.7">
        <div style="font-weight:600;color:var(--blue)"><span class="sd-spin">⏳</span> 拆解中…（已用时 ${sec}s）</div>
        <div style="color:var(--text-2);margin-top:4px">${_stage}</div>
        <div style="color:var(--text-2);margin-top:2px;font-size:12px">长篇文档拆解通常需要 1~3 分钟，请勿关闭或重复提交本页面。</div>
      </div>`;
    };
    _render();
    _sdTimer = setInterval(_render, 1000);
    // 从底部「提交任务」触发时，自动滚动到「示例剧本」模块，让「拆解中」状态可见。
    try {
      const _sec = document.getElementById('section-scripts');
      (_sec || resEl).scrollIntoView({ behavior: 'smooth', block: 'center' });
    } catch (_e) {}
  }

  const _stopTimer = () => { if (_sdTimer) { clearInterval(_sdTimer); _sdTimer = null; } };

  try {
    const res = await fetch('/api/short-drama', { method: 'POST', body: fd });
    const data = await res.json();
    _stopTimer();
    if (res.status === 409) {
      toast(data.detail || '相同配置的短剧拆解正在进行中，请勿重复提交', 'error');
      if (resEl) resEl.innerHTML = `<div style="color:var(--yellow);font-size:13px">⚠️ ${esc(data.detail || '相同配置的短剧拆解正在进行中')}</div>`;
      return;
    }
    if (!res.ok) throw new Error(data.detail || JSON.stringify(data));

    const generating = !!data.series_id;
    if (resEl) {
      resEl.style.display = '';
      const eps = (data.episodes || []).map(e => `第${e.index}集${e.title ? '·' + esc(e.title) : ''}`).join('、');
      const head = data.reused
        ? `♻️ 该剧本已拆分过，直接复用：${esc(data.title)}`
        : `✅ 拆解完成：${esc(data.title)}`;
      resEl.innerHTML = `<div style="background:var(--bg-2);border:1px solid var(--border);border-radius:6px;padding:10px 12px;font-size:13px;line-height:1.7">
        <div style="font-weight:600;color:var(--green)">${head}</div>
        <div>分组（归档）：<b>${esc(data.archive)}</b> ｜ 人物 ${(data.characters||[]).length} ｜ 场景 ${(data.scenes||[]).length} ｜ 集数 ${data.episode_count}</div>
        <div style="color:var(--text-2);margin-top:4px">${esc(eps)}</div>
        ${generating ? `<div style="margin-top:6px;color:var(--green)">已开始生成（series_id: ${esc(data.series_id)}），正在跳转任务页…</div>` : `<div style="margin-top:6px;color:var(--text-2)">已入库到分组「${esc(data.archive)}」。切到「多集连续生成」选该分组即可开跑。</div>`}
      </div>`;
    }
    toast(data.reused ? '已复用此前的拆分结果（未重复拆分）' : (generating ? '短剧已拆解，开始生成' : '短剧已拆解入库'), 'success');

    // 拆解结束、开始生成 → 自动跳转任务生成页
    if (generating && typeof showView === 'function') {
      setTimeout(() => { showView('tasks'); if (typeof loadTasks === 'function') loadTasks(); }, 600);
    }
  } catch (e) {
    _stopTimer();
    if (resEl) resEl.innerHTML = `<div style="color:var(--red);font-size:13px">❌ 短剧拆解失败：${esc(e.message)}</div>`;
    toast('短剧拆解失败: ' + e.message, 'error');
  } finally {
    _stopTimer();
    window._sdSubmitting = false;
    if (btn) { btn.disabled = false; btn.textContent = '拆解短剧'; }
  }
}

/* ========== Tutorial ========== */

/* ═══════════════════════════════════════════════
   Interactive Configuration Tutorial
   ═══════════════════════════════════════════════ */

let _tutActiveMode = 'hitl';

function openTutorial() {
  const el = document.getElementById('tutorial-overlay');
  document.getElementById('tutorial-content').innerHTML = _buildTutorialHTML();
  el.style.display = '';
  // Trigger entrance animation for default mode
  requestAnimationFrame(() => _switchTutMode(_tutActiveMode));
}

function closeTutorial() {
  document.getElementById('tutorial-overlay').style.display = 'none';
}

/* ── Build the full tutorial HTML ── */
function _buildTutorialHTML() {
  let h = '';

  /* ── Section 0: Pipeline overview (brief) ── */
  h += `<div class="tut-section tut-overview">
    <h2>🎬 DramaChain Agent 工作流程</h2>
    <p class="tut-desc">一段剧本 → AI 自动完成以下五步 → 输出成片视频</p>
    <div class="tut-pipeline-strip">
      ${_tutStep('📝', '剧本输入')}${_tutArrow()}${_tutStep('🤖', 'LLM 分析')}${_tutArrow()}${_tutStep('👤', '角色肖像')}${_tutArrow()}${_tutStep('🖼️', '首尾帧图')}${_tutArrow()}${_tutStep('🎬', '视频生成')}${_tutArrow()}${_tutStep('🎞️', '成片拼接')}
    </div>
    <p class="tut-hint">不同运行模式决定了<strong>如何执行</strong>这些步骤、<strong>谁来选择</strong>候选结果</p>
  </div>`;

  /* ── Section 1: Mode tabs ── */
  h += `<div class="tut-section tut-modes">
    <h2>⚙️ 四种运行模式 × 配置组合</h2>
    <p class="tut-desc">点击切换模式，查看推荐配置和执行流程动画</p>
    <div class="tut-mode-tabs">
      <button class="tut-mode-tab active" data-tmode="hitl" onclick="_switchTutMode('hitl')">
        <span class="tut-tab-icon">🎨</span><span class="tut-tab-name">HITL 精细创作</span><span class="tut-tab-badge tut-badge-blue">推荐</span>
      </button>
      <button class="tut-mode-tab" data-tmode="batch" onclick="_switchTutMode('batch')">
        <span class="tut-tab-icon">⚡</span><span class="tut-tab-name">全自动跑批</span><span class="tut-tab-badge tut-badge-green">高效</span>
      </button>
      <button class="tut-mode-tab" data-tmode="fixed" onclick="_switchTutMode('fixed')">
        <span class="tut-tab-icon">🏅</span><span class="tut-tab-name">AutoJudge 固定评分</span><span class="tut-tab-badge tut-badge-yellow">实验</span>
      </button>
      <button class="tut-mode-tab" data-tmode="adaptive" onclick="_switchTutMode('adaptive')">
        <span class="tut-tab-icon">🧠</span><span class="tut-tab-name">AutoJudge 自适应</span><span class="tut-tab-badge tut-badge-purple">实验</span>
      </button>
    </div>`;

  /* ── Mode panels ── */
  h += _buildTutHITL();
  h += _buildTutBatch();
  h += _buildTutFixed();
  h += _buildTutAdaptive();

  h += `</div>`; // tut-modes

  /* ── Section 2: Pipeline type brief ── */
  h += `<div class="tut-section tut-pipeline-types">
    <h2>📦 Pipeline 类型说明</h2>
    <div class="tut-cards-row">
      <div class="tut-mini-card">
        <div class="tut-mc-head"><span class="tut-mc-icon">🔗</span> 共享模式 <span class="tut-tab-badge tut-badge-green">推荐</span></div>
        <p>相同步骤只跑一次，不同步骤才分叉。<strong>日常首选</strong>。</p>
      </div>
      <div class="tut-mini-card">
        <div class="tut-mc-head"><span class="tut-mc-icon">✖️</span> 笛卡尔积模式</div>
        <p>LLM × Image × Video 所有组合全跑一遍。适合<strong>全面模型对比</strong>。</p>
      </div>
      <div class="tut-mini-card">
        <div class="tut-mc-head"><span class="tut-mc-icon">🧩</span> 自定义子任务</div>
        <p>先建空任务，再手动添加子任务，每个独立配置。适合<strong>A/B 实验</strong>。</p>
      </div>
    </div>
  </div>`;

  /* ── Section 3: Quick tips ── */
  h += `<div class="tut-section tut-tips">
    <h2>💡 快速上手</h2>
    <div class="tut-cards-row">
      <div class="tut-tip-card">
        <div class="tut-tip-icon">🚀</div>
        <div class="tut-tip-text"><strong>新手快速模板</strong><br>点击导航栏「新手快速模板」按钮，一键加载推荐配置</div>
      </div>
      <div class="tut-tip-card">
        <div class="tut-tip-icon">🔄</div>
        <div class="tut-tip-text"><strong>复用配置新建</strong><br>在任务列表中选择已有任务，点击「复用配置新建」快速创建</div>
      </div>
      <div class="tut-tip-card">
        <div class="tut-tip-icon">📤</div>
        <div class="tut-tip-text"><strong>共享上游产物</strong><br>自定义子任务模式下，新子任务可复用已有角色图/帧图，只重跑后续阶段</div>
      </div>
    </div>
  </div>`;

  return h;
}

/* ── Helper: pipeline step chip ── */
function _tutStep(icon, label) {
  return `<div class="tut-step"><span class="tut-step-icon">${icon}</span><span class="tut-step-label">${label}</span></div>`;
}
function _tutArrow() {
  return `<div class="tut-arrow"><svg width="20" height="12" viewBox="0 0 20 12"><path d="M0 6h16M12 1l5 5-5 5" stroke="var(--text-3)" stroke-width="1.5" fill="none" stroke-linecap="round" stroke-linejoin="round"/></svg></div>`;
}

/* ── Helper: config row for mode panels ── */
function _tutCfgRow(icon, label, value, note) {
  return `<div class="tut-cfg-row">
    <span class="tut-cfg-icon">${icon}</span>
    <span class="tut-cfg-label">${label}</span>
    <span class="tut-cfg-value">${value}</span>
    ${note ? `<span class="tut-cfg-note">${note}</span>` : ''}
  </div>`;
}

/* ── Helper: animated flow node (reuses mflow-* classes) ── */
function _tn(icon, label, type, sub) {
  return `<div class="mflow-node mflow-t-${type}"><span class="mflow-n-icon">${icon}</span><span class="mflow-n-label">${label}</span>${sub ? `<span class="mflow-n-sub">${sub}</span>` : ''}</div>`;
}
function _te() {
  return `<div class="mflow-edge mflow-edge-v"><svg width="2" height="16"><line x1="1" y1="0" x2="1" y2="16" stroke="var(--border)" stroke-width="1.5" opacity="0.5"/></svg></div>`;
}
function _teC(color) {
  return `<div class="mflow-edge mflow-edge-v"><svg width="2" height="14"><line x1="1" y1="0" x2="1" y2="14" stroke="${color}" stroke-width="1.5" opacity="0.4"/></svg></div>`;
}

/* ══════════════════════════════════════════════════
   Mode Panel: HITL
   ══════════════════════════════════════════════════ */
function _buildTutHITL() {
  let h = `<div class="tut-mode-panel active" data-tmode="hitl">`;

  // Left: config summary
  h += `<div class="tut-panel-body">`;
  h += `<div class="tut-panel-left">`;
  h += `<div class="tut-panel-title">🎨 HITL 精细创作</div>`;
  h += `<p class="tut-panel-desc">每阶段暂停等待人工审核，支持自由编辑 Prompt 和重新生成，精准控制每一步。</p>`;
  h += `<div class="tut-cfg-box">
    <div class="tut-cfg-header">推荐配置</div>
    ${_tutCfgRow('📦', 'Pipeline', '共享模式', '')}
    ${_tutCfgRow('🤖', 'LLM', '单选 1 个', '如 gpt_5_5')}
    ${_tutCfgRow('🖼️', 'Image', '单选 1 个', '如 gpt_image_2')}
    ${_tutCfgRow('🎬', 'Video', '单选 1 个', '如 seedance_2_5')}
    ${_tutCfgRow('🎯', '候选数', '全部设为 1', '编辑比碰运气更高效')}
    ${_tutCfgRow('👤', '选择模式', '<strong>Human-in-the-Loop</strong>', '')}
  </div>`;
  h += `<div class="tut-key-points">
    <div class="tut-kp"><span class="tut-kp-dot" style="background:var(--blue)"></span>每阶段暂停 → 审核 → 自由编辑 → 继续</div>
    <div class="tut-kp"><span class="tut-kp-dot" style="background:var(--green)"></span>候选数设 1，通过编辑精准调整</div>
    <div class="tut-kp"><span class="tut-kp-dot" style="background:var(--purple)"></span>每次编辑自动保存版本，可随时回退</div>
  </div>`;
  h += `</div>`; // left

  // Right: animated flow
  h += `<div class="tut-panel-right">`;
  h += `<div class="tut-flow-container">`;
  const stages = [
    { icon: '📝', label: '剧本输入', type: 'input' },
    { icon: '🤖', label: 'LLM 分析', type: 'process', review: true },
    { icon: '👤', label: '角色肖像', type: 'process', review: true },
    { icon: '🖼️', label: '首尾帧图', type: 'process', review: true },
    { icon: '🎬', label: '视频生成', type: 'process', review: true },
    { icon: '🎞️', label: '成片拼接', type: 'output' },
  ];
  stages.forEach((s, i) => {
    if (i > 0) h += _te();
    h += _tn(s.icon, s.label, s.type);
    if (s.review) {
      h += `<div class="mflow-label tut-review-tag">⏸ 暂停审核 · ✏️ 自由编辑</div>`;
      // Loop arc
      h += `<div class="mflow-loop-arc tut-loop-arc">
        <svg width="80" height="36" viewBox="0 0 80 36">
          <path d="M10 0 C-15 18, -15 36, 10 36" stroke="var(--blue)" stroke-width="1.2" fill="none" stroke-dasharray="3,2" opacity="0.5"/>
          <text x="0" y="20" font-size="7" fill="var(--blue)" opacity="0.7" text-anchor="middle" transform="translate(-12,0)">重生成</text>
        </svg>
      </div>`;
    }
  });
  h += `<div class="mflow-pulse"><span class="mflow-pulse-dot" style="background:var(--blue)"></span></div>`;
  h += `</div>`; // flow-container
  h += `</div>`; // right
  h += `</div>`; // panel-body

  h += `</div>`; // panel
  return h;
}

/* ══════════════════════════════════════════════════
   Mode Panel: Auto Batch
   ══════════════════════════════════════════════════ */
function _buildTutBatch() {
  let h = `<div class="tut-mode-panel" data-tmode="batch">`;
  h += `<div class="tut-panel-body">`;

  // Left: config
  h += `<div class="tut-panel-left">`;
  h += `<div class="tut-panel-title">⚡ 全自动跑批</div>`;
  h += `<p class="tut-panel-desc">共享阶段只执行一次，在需要对比的环节分叉，全程无需人工干预。</p>`;
  h += `<div class="tut-cfg-box">
    <div class="tut-cfg-header">推荐配置</div>
    ${_tutCfgRow('📦', 'Pipeline', '共享模式', '')}
    ${_tutCfgRow('🤖', 'LLM', '单选 1 个', '共享环节')}
    ${_tutCfgRow('🖼️', 'Image', '单选 / 多选', '单选=共享，多选=帧图分叉')}
    ${_tutCfgRow('🎬', 'Video', '<strong>多选 2~3 个</strong>', '视频阶段分叉对比')}
    ${_tutCfgRow('🎯', '候选数', '全部设为 1', '快速出结果')}
    ${_tutCfgRow('👤', '选择模式', '自动选择 candidate_0', '')}
  </div>`;
  h += `<div class="tut-key-points">
    <div class="tut-kp"><span class="tut-kp-dot" style="background:var(--purple)"></span>单选组件 = 共享环节（只跑一次）</div>
    <div class="tut-kp"><span class="tut-kp-dot" style="background:var(--green)"></span>多选组件 = 分叉环节（并行对比）</div>
    <div class="tut-kp"><span class="tut-kp-dot" style="background:var(--blue)"></span>想对比哪个环节，就在那个环节多选模型</div>
  </div>`;
  h += `</div>`; // left

  // Right: animated flow with scenario tabs
  h += `<div class="tut-panel-right">`;
  h += `<div class="tut-flow-container">`;

  // Sub-scenario tabs
  h += `<div class="tut-sub-tabs">
    <button class="tut-sub-tab active" data-bscene="a" onclick="_switchBatchTutScene('a')">Image 单选 · 仅视频分叉</button>
    <button class="tut-sub-tab" data-bscene="b" onclick="_switchBatchTutScene('b')">Image 多选 · 帧图+视频分叉</button>
  </div>`;

  // Scene A: only video forks
  h += `<div class="tut-batch-scene active" data-bscene="a">`;
  h += `<div class="mflow-batch-zone mflow-zone-shared" style="padding:12px 20px 8px">
    <div class="mflow-label mflow-zone-label mflow-zone-label-shared" style="font-size:9px">🔗 共享 · 只执行一次</div>
    ${_tn('🤖', 'LLM 分析', 'shared')}${_teC('var(--purple)')}${_tn('👤', '角色肖像', 'shared')}${_teC('var(--purple)')}${_tn('🖼️', '首尾帧图', 'shared')}
  </div>`;
  h += _teC('var(--green)');
  h += _tn('🔀', '视频分叉', 'fork');
  // Split
  h += `<div class="mflow-batch-split" style="max-width:280px">
    <svg class="mflow-edge mflow-split-svg" width="100%" height="24" viewBox="0 0 280 24" preserveAspectRatio="none">
      <path d="M140 0 L40 24" stroke="var(--blue)" stroke-width="1.2" fill="none" opacity="0.4" stroke-dasharray="3,2"/>
      <path d="M140 0 L140 24" stroke="var(--green)" stroke-width="1.2" fill="none" opacity="0.4" stroke-dasharray="3,2"/>
      <path d="M140 0 L240 24" stroke="var(--yellow)" stroke-width="1.2" fill="none" opacity="0.4" stroke-dasharray="3,2"/>
    </svg>
  </div>`;
  h += `<div class="mflow-batch-branches" style="gap:8px">`;
  [{m:'视频模型 A',c:'var(--blue)',t:'branch-a'},{m:'视频模型 B',c:'var(--green)',t:'branch-b'},{m:'视频模型 C',c:'var(--yellow)',t:'branch-c'}].forEach(b => {
    h += `<div class="mflow-batch-branch mflow-branch-deep" style="--branch-color:${b.c};padding:8px 6px 6px">
      <div class="mflow-node mflow-t-${b.t} mflow-node-sm"><span class="mflow-n-icon">🎬</span><span class="mflow-n-label">${b.m}</span></div>
      ${_teC(b.c)}
      <div class="mflow-node mflow-t-output mflow-node-sm"><span class="mflow-n-icon">🎞️</span><span class="mflow-n-label">成片</span></div>
    </div>`;
  });
  h += `</div>`;
  h += `</div>`; // scene a

  // Scene B: image + video forks
  h += `<div class="tut-batch-scene" data-bscene="b">`;
  h += `<div class="mflow-batch-zone mflow-zone-shared" style="padding:12px 20px 8px">
    <div class="mflow-label mflow-zone-label mflow-zone-label-shared" style="font-size:9px">🔗 共享 · 只执行一次</div>
    ${_tn('🤖', 'LLM 分析', 'shared')}${_teC('var(--purple)')}${_tn('👤', '角色肖像', 'shared')}
  </div>`;
  h += _teC('var(--blue)');
  h += _tn('🔀', '帧图分叉', 'fork');
  h += `<div class="mflow-batch-split" style="max-width:320px">
    <svg class="mflow-edge mflow-split-svg" width="100%" height="22" viewBox="0 0 320 22" preserveAspectRatio="none">
      <path d="M160 0 L50 22" stroke="var(--blue)" stroke-width="1.2" fill="none" opacity="0.4" stroke-dasharray="3,2"/>
      <path d="M160 0 L270 22" stroke="var(--green)" stroke-width="1.2" fill="none" opacity="0.4" stroke-dasharray="3,2"/>
    </svg>
  </div>`;
  h += `<div class="mflow-batch-branches" style="gap:10px">`;
  [{m:'生图模型 A',c:'var(--blue)',t:'branch-a'},{m:'生图模型 B',c:'var(--green)',t:'branch-b'}].forEach(b => {
    h += `<div class="mflow-batch-branch mflow-branch-deep" style="--branch-color:${b.c};padding:10px 6px 6px">
      <div class="mflow-node mflow-t-${b.t}"><span class="mflow-n-icon">🖼️</span><span class="mflow-n-label">${b.m}</span><span class="mflow-n-sub">首尾帧生成</span></div>
      ${_teC(b.c)}
      <div class="mflow-node mflow-t-fork mflow-fork-sm"><span class="mflow-n-icon">⚡</span><span class="mflow-n-label">视频分叉</span></div>
      <div class="mflow-batch-subsplit"><svg class="mflow-edge mflow-subsplit-svg" width="100%" height="16" viewBox="0 0 100 16" preserveAspectRatio="none">
        <path d="M50 0 L15 16" stroke="${b.c}" stroke-width="1" fill="none" opacity="0.3"/>
        <path d="M50 0 L85 16" stroke="${b.c}" stroke-width="1" fill="none" opacity="0.3"/>
      </svg></div>
      <div class="mflow-branch-subs">
        <div class="mflow-branch-sub">
          <div class="mflow-node mflow-t-${b.t} mflow-node-sm"><span class="mflow-n-icon">🎬</span><span class="mflow-n-label">视频 X</span></div>
          <div class="mflow-edge mflow-edge-v"><svg width="2" height="8"><line x1="1" y1="0" x2="1" y2="8" stroke="${b.c}" stroke-width="1" opacity="0.3"/></svg></div>
          <div class="mflow-node mflow-t-output mflow-node-sm"><span class="mflow-n-icon">🎞️</span><span class="mflow-n-label">成片</span></div>
        </div>
        <div class="mflow-branch-sub">
          <div class="mflow-node mflow-t-${b.t} mflow-node-sm"><span class="mflow-n-icon">🎬</span><span class="mflow-n-label">视频 Y</span></div>
          <div class="mflow-edge mflow-edge-v"><svg width="2" height="8"><line x1="1" y1="0" x2="1" y2="8" stroke="${b.c}" stroke-width="1" opacity="0.3"/></svg></div>
          <div class="mflow-node mflow-t-output mflow-node-sm"><span class="mflow-n-icon">🎞️</span><span class="mflow-n-label">成片</span></div>
        </div>
      </div>
    </div>`;
  });
  h += `</div>`;
  h += `</div>`; // scene b

  h += `</div>`; // flow-container
  h += `</div>`; // right
  h += `</div>`; // panel-body
  h += `</div>`; // panel
  return h;
}

/* ══════════════════════════════════════════════════
   Mode Panel: AutoJudge Fixed
   ══════════════════════════════════════════════════ */
function _buildTutFixed() {
  let h = `<div class="tut-mode-panel" data-tmode="fixed">`;
  h += `<div class="tut-panel-body">`;

  h += `<div class="tut-panel-left">`;
  h += `<div class="tut-panel-title">🏅 AutoJudge 固定评分</div>`;
  h += `<p class="tut-panel-desc">每个环节生成多个候选，AI 评审（VLM）自动打分并选择最佳结果。</p>`;
  h += `<div class="tut-cfg-box">
    <div class="tut-cfg-header">推荐配置</div>
    ${_tutCfgRow('📦', 'Pipeline', '共享模式', '')}
    ${_tutCfgRow('🤖', 'LLM', '单选 1 个', '')}
    ${_tutCfgRow('🖼️', 'Image', '单选 1 个', '')}
    ${_tutCfgRow('🎬', 'Video', '单选 1 个', '')}
    ${_tutCfgRow('🎯', '候选数', '<strong>角色 3 / 帧图 3 / 视频 2</strong>', '多候选供评审')}
    ${_tutCfgRow('👤', '选择模式', '<strong>AutoJudger 固定择优</strong>', '')}
    ${_tutCfgRow('🧑‍⚖️', '评审模型', 'gemini_3_flash', 'VLM 打分')}
  </div>`;
  h += `<div class="tut-key-points">
    <div class="tut-kp"><span class="tut-kp-dot" style="background:var(--yellow)"></span>每环节生成 N 个候选</div>
    <div class="tut-kp"><span class="tut-kp-dot" style="background:var(--green)"></span>VLM 评审自动打分择优</div>
    <div class="tut-kp"><span class="tut-kp-dot" style="background:var(--blue)"></span>无需人工干预，质量优于随机</div>
  </div>`;
  h += `</div>`; // left

  // Right: funnel animation
  h += `<div class="tut-panel-right">`;
  h += `<div class="tut-flow-container">`;
  h += _tn('📝', '剧本输入', 'input');
  h += _te();
  h += _tn('🤖', 'LLM 分析', 'process');

  const funnelStages = [
    { icon: '👤', label: '角色肖像', n: 3 },
    { icon: '🖼️', label: '首尾帧图', n: 3 },
    { icon: '🎬', label: '视频生成', n: 2 },
  ];
  funnelStages.forEach(s => {
    h += _te();
    h += `<div class="tut-funnel-row">
      <div class="tut-funnel-gen">
        ${_tn(s.icon, s.label, 'multi')}
        <div class="mflow-label tut-gen-tag">生成 ×${s.n} 候选</div>
      </div>
      <div class="tut-funnel-arrow"><svg width="32" height="12" viewBox="0 0 32 12"><path d="M0 6h28M24 1l5 5-5 5" stroke="var(--yellow)" stroke-width="1.2" fill="none" stroke-linecap="round"/></svg></div>
      <div class="tut-funnel-judge">
        <div class="mflow-node mflow-t-judge"><span class="mflow-n-icon">🧑‍⚖️</span><span class="mflow-n-label">VLM 评分</span></div>
        <div class="mflow-label tut-score-tag">选最高分</div>
      </div>
    </div>`;
  });
  h += _te();
  h += _tn('🎞️', '成片拼接', 'output');
  h += `<div class="mflow-pulse"><span class="mflow-pulse-dot" style="background:var(--yellow)"></span></div>`;
  h += `</div></div>`; // flow-container, right
  h += `</div></div>`; // panel-body, panel
  return h;
}

/* ══════════════════════════════════════════════════
   Mode Panel: AutoJudge Adaptive
   ══════════════════════════════════════════════════ */
function _buildTutAdaptive() {
  let h = `<div class="tut-mode-panel" data-tmode="adaptive">`;
  h += `<div class="tut-panel-body">`;

  h += `<div class="tut-panel-left">`;
  h += `<div class="tut-panel-title">🧠 AutoJudge 自适应优化</div>`;
  h += `<p class="tut-panel-desc">AI 评审打分后，不达标自动修改 Prompt 并重新生成，迭代优化直到满意。</p>`;
  h += `<div class="tut-cfg-box">
    <div class="tut-cfg-header">推荐配置</div>
    ${_tutCfgRow('📦', 'Pipeline', '共享模式', '')}
    ${_tutCfgRow('🤖', 'LLM', '单选 1 个', '')}
    ${_tutCfgRow('🖼️', 'Image', '单选 1 个', '')}
    ${_tutCfgRow('🎬', 'Video', '单选 1 个', '')}
    ${_tutCfgRow('🎯', '候选数', '全部设为 1', '每轮生成 1 个')}
    ${_tutCfgRow('👤', '选择模式', '<strong>AutoJudger 自适应迭代</strong>', '')}
    ${_tutCfgRow('🧑‍⚖️', '评审模型', 'gemini_3_1_pro', '多轮迭代需更强的打分模型')}
    ${_tutCfgRow('📊', '分数阈值', '≥ 9 分', '低于此分自动重试')}
${_tutCfgRow('🔄', '全局最大迭代数', '3 次', '防止无限循环')}
  </div>`;
  h += `<div class="tut-key-points">
    <div class="tut-kp"><span class="tut-kp-dot" style="background:var(--purple)"></span>评分不达标 → 自动修改 Prompt → 重新生成</div>
    <div class="tut-kp"><span class="tut-kp-dot" style="background:var(--green)"></span>可设置分数阈值和全局/各环节最大迭代数</div>
    <div class="tut-kp"><span class="tut-kp-dot" style="background:var(--yellow)"></span>全自动追求极致质量</div>
  </div>`;
  h += `</div>`; // left

  // Right: iteration loop animation
  h += `<div class="tut-panel-right">`;
  h += `<div class="tut-flow-container">`;
  h += _tn('📝', '剧本输入', 'input');
  h += _te();
  h += _tn('🤖', 'LLM 分析', 'process');

  const iterStages = [
    { icon: '👤', label: '角色肖像' },
    { icon: '🖼️', label: '首尾帧图' },
    { icon: '🎬', label: '视频生成' },
  ];
  iterStages.forEach(s => {
    h += _te();
    h += `<div class="tut-iter-block">
      <div class="tut-iter-main">
        ${_tn(s.icon, s.label, 'process')}
        <div class="tut-iter-arrow"><svg width="28" height="10" viewBox="0 0 28 10"><path d="M0 5h24M20 0l5 5-5 5" stroke="var(--purple)" stroke-width="1.2" fill="none" stroke-linecap="round"/></svg></div>
        <div class="mflow-node mflow-t-judge"><span class="mflow-n-icon">🧑‍⚖️</span><span class="mflow-n-label">评分</span></div>
      </div>
      <div class="tut-iter-loop">
        <svg width="100%" height="28" viewBox="0 0 200 28">
          <path d="M160 4 C180 4, 190 14, 180 22 L40 22 C20 22, 10 14, 30 4 L50 4" stroke="var(--purple)" stroke-width="1.2" fill="none" stroke-dasharray="3,2" opacity="0.5"/>
          <text x="100" y="18" font-size="8" fill="var(--purple)" opacity="0.7" text-anchor="middle">不达标 → 修改 Prompt → 重试</text>
        </svg>
      </div>
      <div class="mflow-label tut-pass-tag">✅ 达标 → 继续</div>
    </div>`;
  });
  h += _te();
  h += _tn('🎞️', '成片拼接', 'output');
  h += `<div class="mflow-pulse"><span class="mflow-pulse-dot" style="background:var(--purple)"></span></div>`;
  h += `</div></div>`; // flow-container, right
  h += `</div></div>`; // panel-body, panel
  return h;
}

/* ── Tutorial mode tab switching ── */
function _switchTutMode(mode) {
  _tutActiveMode = mode;
  document.querySelectorAll('.tut-mode-tab').forEach(t => t.classList.toggle('active', t.dataset.tmode === mode));
  document.querySelectorAll('.tut-mode-panel').forEach(p => p.classList.toggle('active', p.dataset.tmode === mode));

  // Re-trigger animations
  const panel = document.querySelector(`.tut-mode-panel.active`);
  if (!panel) return;
  _animateTutPanel(panel);
}

/* ── Batch sub-scene switching ── */
function _switchBatchTutScene(scene) {
  document.querySelectorAll('.tut-sub-tab').forEach(t => t.classList.toggle('active', t.dataset.bscene === scene));
  document.querySelectorAll('.tut-batch-scene').forEach(s => s.classList.toggle('active', s.dataset.bscene === scene));
  const activeScene = document.querySelector('.tut-batch-scene.active');
  if (activeScene) _animateTutPanel(activeScene);
}

/* ── Animate all mflow-* elements inside a container ── */
function _animateTutPanel(container) {
  container.querySelectorAll('.mflow-node').forEach(n => { n.classList.remove('mflow-node-in'); void n.offsetWidth; });
  container.querySelectorAll('.mflow-edge').forEach(e => { e.classList.remove('mflow-edge-in'); void e.offsetWidth; });
  container.querySelectorAll('.mflow-label').forEach(l => { l.classList.remove('mflow-label-in'); void l.offsetWidth; });
  container.querySelectorAll('.mflow-loop-arc').forEach(a => { a.classList.remove('mflow-arc-in'); void a.offsetWidth; });
  container.querySelectorAll('.mflow-pulse').forEach(p => { p.classList.remove('mflow-pulse-go'); void p.offsetWidth; });
  requestAnimationFrame(() => {
    const d = 80;
    container.querySelectorAll('.mflow-node').forEach((n, i) => { setTimeout(() => n.classList.add('mflow-node-in'), i * d); });
    container.querySelectorAll('.mflow-edge').forEach((e, i) => { setTimeout(() => e.classList.add('mflow-edge-in'), i * d + 40); });
    container.querySelectorAll('.mflow-label').forEach((l, i) => { setTimeout(() => l.classList.add('mflow-label-in'), i * d + 80); });
    container.querySelectorAll('.mflow-loop-arc').forEach((a, i) => { setTimeout(() => a.classList.add('mflow-arc-in'), i * d + 120); });
    const totalNodes = container.querySelectorAll('.mflow-node').length;
    container.querySelectorAll('.mflow-pulse').forEach((p, i) => { setTimeout(() => p.classList.add('mflow-pulse-go'), totalNodes * d + 300 + i * 200); });
  });
}

/* ========== Quick Templates ========== */

function openTemplateDialog() {
  document.getElementById('template-overlay').style.display = '';
}

function closeTemplateDialog() {
  document.getElementById('template-overlay').style.display = 'none';
}

const _TEMPLATES = {
  hitl: {
    task_name: 'HITL精细创作',
    pipeline_type: 'shared',
    llm: ['gpt_5_5.yaml'],
    image: ['gpt_image_2.yaml'],
    video: ['seedance_2_5.yaml'],
    script_ids: ['scene_004'],
    selection_mode: 'hitl',
    human_in_loop: true,
    keep_shared: true,
    character_candidate_count: 1,
    frame_candidate_count: 1,
    video_candidate_count: 1,
    generate_report: true,
    adaptive_duration: true,
    duration_aware_storyboard: true,
    style: '动漫风格',
    requirement: '整体要有网剧的快节奏感和爽感，每个shot视频内可以多个短镜头/视角去进行快节奏呈现，尽量不要出现长镜头与全景镜头',
    parallel: 2,
  },
  auto_gen: {
    task_name: '全自动生成',
    pipeline_type: 'shared',
    llm: ['gpt_5_5.yaml'],
    image: ['gpt_image_2.yaml'],
    video: ['seedance_2_5.yaml'],
    script_ids: ['scene_004'],
    selection_mode: 'manual',
    keep_shared: true,
    character_candidate_count: 1,
    frame_candidate_count: 1,
    video_candidate_count: 1,
    generate_report: true,
    adaptive_duration: true,
    duration_aware_storyboard: true,
    style: '动漫风格',
    requirement: '整体要有网剧的快节奏感和爽感，每个shot视频内可以多个短镜头/视角去进行快节奏呈现，尽量不要出现长镜头与全景镜头',
    parallel: 2,
  },
  auto_batch: {    task_name: '视频模型对比_自动跑批',
    pipeline_type: 'shared',
    llm: ['gpt_5_5.yaml'],
    image: ['gpt_image_2.yaml'],
    video: ['seedance_2_5.yaml', 'wan_3_0.yaml'],
    script_ids: ['scene_004'],
    selection_mode: 'manual',
    keep_shared: true,
    character_candidate_count: 1,
    frame_candidate_count: 1,
    video_candidate_count: 1,
    generate_report: true,
    adaptive_duration: true,
    duration_aware_storyboard: false,
    style: '动漫风格',
    requirement: '整体要有网剧的快节奏感和爽感，每个shot视频内可以多个短镜头/视角去进行快节奏呈现，尽量不要出现长镜头与全景镜头',
    parallel: 2,
  },
  auto_fixed: {    task_name: 'AutoJudge固定选优_自动跑批',    pipeline_type: 'shared',
    llm: ['gpt_5_5.yaml'],
    image: ['gpt_image_2.yaml'],
    video: ['seedance_2_5.yaml'],
    script_ids: ['scene_004'],
    selection_mode: 'auto_fixed',
    judger: 'gemini_3_flash.yaml',
    keep_shared: true,
    character_candidate_count: 2,
    frame_candidate_count: 3,
    video_candidate_count: 2,
    generate_report: true,
    adaptive_duration: true,
    duration_aware_storyboard: true,
    style: '动漫风格',
    requirement: '整体要有网剧的快节奏感和爽感，每个shot视频内可以多个短镜头/视角去进行快节奏呈现，尽量不要出现长镜头与全景镜头',
    parallel: 2,
  },
  auto_adaptive: {    task_name: 'AutoJudge自适应优化',
    pipeline_type: 'shared',
    llm: ['gpt_5_5.yaml'],
    image: ['gpt_image_2.yaml'],
    video: ['seedance_2_5.yaml'],
    script_ids: ['scene_004'],
    selection_mode: 'auto_adaptive',
    judger: 'gemini_3_1_pro.yaml',
    keep_shared: true,
    judger_score_threshold: 8,
    max_judger_iterations: 9,
    max_portrait_iterations: 3,
    max_frame_iterations: 3,
    max_video_iterations: 3,
    judger_retry_candidates: 3,
    character_candidate_count: 1,
    frame_candidate_count: 1,
    video_candidate_count: 1,
    generate_report: true,
    adaptive_duration: true,
    duration_aware_storyboard: true,
    style: '动漫风格',
    requirement: '整体要有网剧的快节奏感和爽感，每个shot视频内可以多个短镜头/视角去进行快节奏呈现，尽量不要出现长镜头与全景镜头',
    parallel: 2,
  },
};

function applyTemplate(key) {  closeTemplateDialog();
  const tpl = _TEMPLATES[key];
  if (!tpl) return;
  state.prefillConfig = { ...tpl, _isTemplate: true };
  showView('new');
  const msgs = {
    hitl: '已加载 HITL 精细创作模板，选择剧本后提交即可',
    auto_gen: '已加载全自动生成模板（与 HITL 同配置，全自动无需审核），选择剧本后提交即可',
    auto_batch: '已加载全自动跑批模板，选择剧本后提交即可',
    auto_fixed: '已加载 AutoJudge 固定选优模板（角色×2 帧×3 视频×2），选择剧本后提交即可',
    auto_adaptive: '已加载 AutoJudge 自适应优化模板（实验功能），选择剧本后提交即可',
  };
  toast(msgs[key] || '模板已加载，选择剧本后提交即可', 'info');
}

