// ═══════════════════════════════════════════════
// DramaChain Agent Introduction Page
// ═══════════════════════════════════════════════

function loadIntroView() {
  const el = document.getElementById('view-intro');
  if (!el) return;
  el.innerHTML = _buildIntroHTML();
  // Trigger entrance animations after DOM paint
  requestAnimationFrame(() => {
    requestAnimationFrame(() => {
      el.querySelectorAll('.intro-card').forEach((card, i) => {
        card.style.transitionDelay = `${i * 0.08}s`;
        card.classList.add('intro-card-visible');
      });
      // Auto-trigger flow animation for the default active mode tab
      switchIntroMode(_introActiveMode);
      // Also trigger the default ref-mode flow
      switchIntroRefMode(_introActiveRefMode);
      // 多集系列「合并步骤卡」靠通用的 .intro-card → .intro-card-visible
      // 淡入（上面那个 forEach 已经处理），不需要 mflow 那套 -in class，
      // 因此这里不再单独调 _animateStaticFlow。
    });
  });
}

/* ── Active mode tab tracking ── */
let _introActiveMode = 'hitl';

function switchIntroMode(mode) {
  _introActiveMode = mode;
  // Update tab buttons
  document.querySelectorAll('.intro-mode-tab').forEach(btn => {
    btn.classList.toggle('active', btn.dataset.mode === mode);
  });
  // Update panels
  document.querySelectorAll('.intro-mode-panel').forEach(p => {
    p.classList.toggle('active', p.dataset.mode === mode);
  });
  // Re-trigger flow animation
  const activePanel = document.querySelector(`.intro-mode-panel.active`);
  if (activePanel) {
    // Reset all animatable elements
    activePanel.querySelectorAll('.mflow-node').forEach(n => { n.classList.remove('mflow-node-in'); void n.offsetWidth; });
    activePanel.querySelectorAll('.mflow-edge').forEach(e => { e.classList.remove('mflow-edge-in'); void e.offsetWidth; });
    activePanel.querySelectorAll('.mflow-label').forEach(l => { l.classList.remove('mflow-label-in'); void l.offsetWidth; });
    activePanel.querySelectorAll('.mflow-loop-arc').forEach(a => { a.classList.remove('mflow-arc-in'); void a.offsetWidth; });
    activePanel.querySelectorAll('.mflow-pulse').forEach(p => { p.classList.remove('mflow-pulse-go'); void p.offsetWidth; });
    requestAnimationFrame(() => {
      const baseDelay = 100;
      activePanel.querySelectorAll('.mflow-node').forEach((n, i) => {
        setTimeout(() => n.classList.add('mflow-node-in'), i * baseDelay);
      });
      activePanel.querySelectorAll('.mflow-edge').forEach((e, i) => {
        setTimeout(() => e.classList.add('mflow-edge-in'), i * baseDelay + 60);
      });
      activePanel.querySelectorAll('.mflow-label').forEach((l, i) => {
        setTimeout(() => l.classList.add('mflow-label-in'), i * baseDelay + 120);
      });
      activePanel.querySelectorAll('.mflow-loop-arc').forEach((a, i) => {
        setTimeout(() => a.classList.add('mflow-arc-in'), 600 + i * 200);
      });
      // Pulse dots start after edges
      const totalEdges = activePanel.querySelectorAll('.mflow-edge').length;
      activePanel.querySelectorAll('.mflow-pulse').forEach((p, i) => {
        setTimeout(() => p.classList.add('mflow-pulse-go'), totalEdges * baseDelay + 400 + i * 300);
      });
    });
  }
}

/* ── Build the full intro HTML ── */
function _buildIntroHTML() {
  return `
<div class="intro-page">
  <!-- Hero Section -->
  <div class="intro-hero">
    <div class="intro-hero-bg"></div>
    <div class="intro-hero-content">
      <div class="intro-hero-icon">
        <svg width="48" height="48" viewBox="0 0 48 48" fill="none">
          <rect x="4" y="8" width="40" height="28" rx="4" stroke="var(--blue)" stroke-width="2.5" fill="rgba(88,166,255,.08)"/>
          <polygon points="20,16 20,30 32,23" fill="var(--blue)" opacity="0.9"/>
          <rect x="14" y="38" width="20" height="3" rx="1.5" fill="var(--text-2)" opacity="0.5"/>
        </svg>
      </div>
      <h1 class="intro-hero-title">DramaChain Agent</h1>
      <p class="intro-hero-subtitle">剧本 → 角色 → 分镜 → 参考图 → 视频 → 成片，全链路 AI 视频生产</p>
    </div>
  </div>

  <!-- Core Pipeline Overview -->
  <div class="intro-section">
    <div class="intro-section-label">基础生成范式核心流程</div>
    <div class="intro-pipeline-overview">
      ${_buildOverviewFlow()}
    </div>
  </div>

  <!-- Four Modes -->
  <div class="intro-section">
    <div class="intro-section-label">四种运行模式</div>
    <div class="intro-mode-tabs">
      <button class="intro-mode-tab active" data-mode="hitl" onclick="switchIntroMode('hitl')">
        <span class="intro-tab-icon">🎨</span> HITL 精细创作
      </button>
      <button class="intro-mode-tab" data-mode="auto_batch" onclick="switchIntroMode('auto_batch')">
        <span class="intro-tab-icon">⚡</span> 全自动跑批
      </button>
      <button class="intro-mode-tab" data-mode="auto_fixed" onclick="switchIntroMode('auto_fixed')">
        <span class="intro-tab-icon">🏅</span> AutoJudge 固定评分
      </button>
      <button class="intro-mode-tab" data-mode="auto_adaptive" onclick="switchIntroMode('auto_adaptive')">
        <span class="intro-tab-icon">🧠</span> AutoJudge 自适应
      </button>
    </div>
    <div class="intro-mode-panels">
      ${_buildModePanel('hitl')}
      ${_buildModePanel('auto_batch')}
      ${_buildModePanel('auto_fixed')}
      ${_buildModePanel('auto_adaptive')}
    </div>
  </div>

  <!-- Three Reference Generation Modes -->
  <div class="intro-section">
    <div class="intro-section-label">三种全能参考生成范式</div>
    <div class="intro-mode-tabs intro-refmode-tabs">
      <button class="intro-mode-tab active" data-refmode="grid2v" onclick="switchIntroRefMode('grid2v')">
        <span class="intro-tab-icon">🧷</span> grid2v
      </button>
      <button class="intro-mode-tab" data-refmode="keyframe2v" onclick="switchIntroRefMode('keyframe2v')">
        <span class="intro-tab-icon">🗂️</span> keyframe2v
      </button>
      <button class="intro-mode-tab" data-refmode="multiref2v" onclick="switchIntroRefMode('multiref2v')">
        <span class="intro-tab-icon">🧩</span> multiref2v
      </button>
    </div>
    <div class="intro-mode-panels">
      ${_buildRefModePanel('grid2v')}
      ${_buildRefModePanel('keyframe2v')}
      ${_buildRefModePanel('multiref2v')}
    </div>
  </div>

  <!-- Multi-episode Series Generation (高级能力之一，单独成章)
       把原来的「简化流程图」+「6 张亮点卡」合并为一组 5 张"流程步骤卡"：
       每张卡 = 一个流程步骤，自带描述吸收原 6 张亮点卡的核心要点；卡片之间
       用横向箭头连接（小屏自动 wrap，箭头隐藏）。这样不会再有"两块独立内容
       彼此重复"的视觉冗余。 -->
  <div class="intro-section">
    <div class="intro-section-label">多集系列生成</div>
    ${_buildSeriesCombined()}
  </div>

  <!-- 基础能力 —— 大多数任务都能用到的核心机制；3 列 × 2 行布局
       第一行：Prompt 编辑 / 候选抽卡 / 断点续跑（用户交互最频繁的三项）
       第二行：共享阶段 / 时长感知 / 导出报告（运行 / 输出层面的机制） -->
  <div class="intro-section">
    <div class="intro-section-label">基础能力</div>
    <div class="intro-features intro-features-basic">
      <div class="intro-card intro-feature-card">
        <div class="intro-feature-icon">✏️</div>
        <div class="intro-feature-title">Prompt 编辑</div>
        <div class="intro-feature-desc">每个阶段的 Prompt 均可自由编辑和重新生成，精准调整到满意为止</div>
      </div>
      <div class="intro-card intro-feature-card">
        <div class="intro-feature-icon">🎰</div>
        <div class="intro-feature-title">候选抽卡</div>
        <div class="intro-feature-desc">每个环节可生成多个候选，人工或 AI 择优，支持随时追加重抽</div>
      </div>
      <div class="intro-card intro-feature-card">
        <div class="intro-feature-icon">🔄</div>
        <div class="intro-feature-title">断点续跑</div>
        <div class="intro-feature-desc">任务中断后可从断点恢复，已完成的阶段不会重复执行</div>
      </div>
      <div class="intro-card intro-feature-card">
        <div class="intro-feature-icon">🔀</div>
        <div class="intro-feature-title">共享阶段</div>
        <div class="intro-feature-desc">LLM 分析 + 角色图 + 分镜帧图只跑一次，多个视频模型共享复用，不重复生成</div>
      </div>
      <div class="intro-card intro-feature-card">
        <div class="intro-feature-icon">⏱️</div>
        <div class="intro-feature-title">时长感知</div>
        <div class="intro-feature-desc">根据视频模型的生成时长能力自动优化分镜数量和内容密度，匹配最佳效果</div>
      </div>
      <div class="intro-card intro-feature-card">
        <div class="intro-feature-icon">📊</div>
        <div class="intro-feature-title">导出报告</div>
        <div class="intro-feature-desc">一键上传产物到对象存储，生成结构化报告，支持分享和在线预览</div>
      </div>
    </div>
  </div>

  <!-- 高级能力 —— 进阶玩法 / 跨任务工作流；与基础能力同用 3 列网格（intro-features-basic）
       让 3 张卡片宽度与基础能力一致，不会因为 4 列布局显得过窄。 -->
  <div class="intro-section">
    <div class="intro-section-label">高级能力</div>
    <div class="intro-features intro-features-basic">
      <div class="intro-card intro-feature-card">
        <div class="intro-feature-icon">🧭</div>
        <div class="intro-feature-title">多种生成范式</div>
        <div class="intro-feature-desc">支持基础首尾帧、宫格、多关键帧、多参考等生成范式，按创作目标灵活选择</div>
      </div>
      <div class="intro-card intro-feature-card">
        <div class="intro-feature-icon">♻️</div>
        <div class="intro-feature-title">任务复用机制</div>
        <div class="intro-feature-desc">可复用历史任务的角色、参考图、视频数据等中间产物，快速接续创作并保持资产一致</div>
      </div>
      <div class="intro-card intro-feature-card">
        <div class="intro-feature-icon">📺</div>
        <div class="intro-feature-title">多集系列生成</div>
        <div class="intro-feature-desc">跨集复用角色 / 场景 / 道具 / 参考图 / 风格设定，自动生成「前情提要」承接历史一集或多集的叙事</div>
      </div>
    </div>
  </div>
</div>`;
}

/* ── Overview pipeline flow (horizontal animated nodes) ── */
function _buildOverviewFlow() {
  const steps = [
    { icon: '📝', label: '剧本输入', color: 'var(--text-2)' },
    { icon: '🤖', label: 'LLM 分析', sub: '角色 · 分镜 · 台词', color: 'var(--purple)' },
    { icon: '👤', label: '角色肖像', sub: '三视图生成', color: 'var(--blue)' },
    { icon: '🖼️', label: '首尾帧图', sub: '分镜关键帧', color: 'var(--green)' },
    { icon: '🎬', label: '分镜视频', sub: '逐镜头生成', color: 'var(--yellow)' },
    { icon: '🎞️', label: '成片拼接', sub: '最终输出', color: 'var(--red)' },
  ];
  let html = '<div class="intro-flow-line">';
  steps.forEach((s, i) => {
    if (i > 0) html += '<div class="flow-arrow flow-arrow-h"><svg width="32" height="16" viewBox="0 0 32 16"><path d="M0 8 L24 8 M20 3 L26 8 L20 13" stroke="var(--text-2)" stroke-width="1.5" fill="none" opacity="0.5"/></svg></div>';
    html += `<div class="flow-node flow-node-overview" style="--node-color:${s.color}">
      <div class="flow-node-icon">${s.icon}</div>
      <div class="flow-node-label">${s.label}</div>
      ${s.sub ? `<div class="flow-node-sub">${s.sub}</div>` : ''}
    </div>`;
  });
  html += '</div>';
  return html;
}

/* ── Mode-specific panel builder ── */
function _buildModePanel(mode) {
  const isActive = mode === 'hitl' ? 'active' : '';
  const cfg = _MODE_CONFIGS[mode];
  return `<div class="intro-mode-panel ${isActive}" data-mode="${mode}">
    <div class="intro-mode-header">
      <div class="intro-mode-badge" style="background:${cfg.badgeBg};color:${cfg.badgeColor}">${cfg.badge}</div>
      <div class="intro-mode-info">
        <div class="intro-mode-name">${cfg.name}</div>
        <div class="intro-mode-desc">${cfg.desc}</div>
      </div>
    </div>
    <div class="intro-mode-flow">
      ${_buildModeFlow(mode)}
    </div>
    <div class="intro-mode-highlights">
      ${cfg.highlights.map(h => `<div class="intro-highlight"><span class="intro-highlight-dot" style="background:${cfg.badgeColor}"></span>${h}</div>`).join('')}
    </div>
  </div>`;
}

const _MODE_CONFIGS = {
  hitl: {
    name: 'HITL 精细创作',
    badge: '推荐',
    badgeBg: 'rgba(88,166,255,.15)',
    badgeColor: 'var(--blue)',
    desc: '每个阶段完成后暂停，等待人工审核、编辑 Prompt、选择候选，精准控制每一步产出质量。',
    highlights: [
      '每阶段暂停等待人工审核',
      '支持自由编辑 Prompt 后重新生成',
      '可追加重抽候选数量',
      '适合追求极致质量的单个作品',
    ],
  },
  auto_batch: {
    name: '全自动跑批',
    badge: '高效',
    badgeBg: 'rgba(63,185,80,.15)',
    badgeColor: 'var(--green)',
    desc: '共享阶段只执行一次，视频阶段分叉对比多个模型，全程无需人工干预。',
    highlights: [
      '前置阶段只生成一次，各视频模型共享复用',
      '视频阶段多模型并行对比',
      '自动选择 candidate_0 或随机选择',
      '适合大规模模型评测和批量生产',
    ],
  },
  auto_fixed: {
    name: 'AutoJudge 固定评分',
    badge: '实验',
    badgeBg: 'rgba(210,153,34,.15)',
    badgeColor: 'var(--yellow)',
    desc: '生成多个候选后，由 AI 评审（VLM）自动打分并选择最佳结果。',
    highlights: [
      '每个环节生成多个候选',
      'VLM 评审自动打分择优',
      '无需人工干预，质量优于随机选择',
      '适合希望自动获得较优质量的批量任务',
    ],
  },
  auto_adaptive: {
    name: 'AutoJudge 自适应优化',
    badge: '实验',
    badgeBg: 'rgba(163,113,247,.15)',
    badgeColor: '#a371f7',
    desc: 'AI 评审打分后，对不达标产物自动修改 Prompt 并重新生成，迭代优化直到达标。',
    highlights: [
      '评分不达标自动触发重生成',
      'AI 智能修改 Prompt 后重试',
'可设置分数阈值和全局/各环节最大迭代数',
      '适合追求自动化极致质量的场景',
    ],
  },
};

/* ── Mode-specific flow diagrams (complex layouts) ── */
function _buildModeFlow(mode) {
  switch (mode) {
    case 'hitl':       return _buildHITLFlow();
    case 'auto_batch': return _buildBatchFlow();
    case 'auto_fixed': return _buildFixedFlow();
    case 'auto_adaptive': return _buildAdaptiveFlow();
    default: return '';
  }
}

/* Helper: create a flow node HTML */
function _n(icon, label, type, extra) {
  const cls = `mflow-node mflow-t-${type}` + (extra ? ' ' + extra : '');
  return `<div class="${cls}"><span class="mflow-n-icon">${icon}</span><span class="mflow-n-label">${label}</span></div>`;
}

/* ── HITL: Vertical pipeline with review loop arcs ── */
function _buildHITLFlow() {
  const stages = [
    { icon: '📝', label: '剧本输入', type: 'input', review: false },
    { icon: '🤖', label: 'LLM 分析', type: 'process', review: true, reviewLabel: '审核 Prompt & 结果' },
    { icon: '👤', label: '角色肖像生成', type: 'process', review: true, reviewLabel: '选优 / 重抽 / 编辑' },
    { icon: '🖼️', label: '首尾帧图生成', type: 'process', review: true, reviewLabel: '选优 / 重抽 / 编辑' },
    { icon: '🎬', label: '分镜视频生成', type: 'process', review: true, reviewLabel: '选优 / 重抽' },
    { icon: '🎞️', label: '成片输出', type: 'output', review: false },
  ];
  let html = '<div class="mflow-hitl">';
  stages.forEach((s, i) => {
    if (i > 0) {
      html += `<div class="mflow-edge mflow-edge-v"><svg width="2" height="28"><line x1="1" y1="0" x2="1" y2="28" stroke="var(--border)" stroke-width="1.5" stroke-dasharray="4,3"/></svg></div>`;
    }
    html += `<div class="mflow-hitl-row">`;
    html += _n(s.icon, s.label, s.type);
    if (s.review) {
      html += `<div class="mflow-loop-arc">
        <svg width="60" height="48" viewBox="0 0 60 48">
          <path d="M0 24 Q30 -8 60 24" stroke="var(--yellow)" stroke-width="1.5" fill="none" stroke-dasharray="4,3" opacity="0.7"/>
          <polygon points="56,20 62,24 56,28" fill="var(--yellow)" opacity="0.7"/>
        </svg>
      </div>`;
      html += `<div class="mflow-node mflow-t-pause"><span class="mflow-n-icon">⏸️</span><span class="mflow-n-label">人工审核</span></div>`;
      html += `<div class="mflow-label mflow-review-tag">${s.reviewLabel}</div>`;
    }
    html += `</div>`;
  });
  html += '</div>';
  return html;
}

/* ── Auto Batch: Two scenarios side by side ── */
function _buildBatchFlow() {
  let html = '<div class="mflow-batch">';

  /* ══════ Scenario selector tabs ══════ */
  html += `<div class="mflow-scenario-tabs">
    <button class="mflow-scenario-tab active" data-scenario="a" onclick="_switchBatchScenario('a')">
      <span class="mflow-scenario-icon">🅰️</span> 首尾帧共享 · 仅视频分叉
    </button>
    <button class="mflow-scenario-tab" data-scenario="b" onclick="_switchBatchScenario('b')">
      <span class="mflow-scenario-icon">🅱️</span> 首尾帧分叉 · 视频分叉
    </button>
  </div>`;

  /* ══════ Scenario A: Frame shared, only video forks ══════ */
  html += '<div class="mflow-scenario active" data-scenario="a">';
  html += `<div class="mflow-scenario-title mflow-label">场景 A：首尾帧共享，仅在视频生成阶段分叉</div>`;

  // Shared zone: LLM + Character + Frames
  html += `<div class="mflow-batch-zone mflow-zone-shared">
    <div class="mflow-label mflow-zone-label mflow-zone-label-shared">🔗 共享阶段 · 只执行一次</div>
    ${_n('📝', '剧本输入', 'input')}
    <div class="mflow-edge mflow-edge-v"><svg width="2" height="16"><line x1="1" y1="0" x2="1" y2="16" stroke="var(--purple)" stroke-width="1.5" opacity="0.5"/></svg></div>
    ${_n('🤖', 'LLM 分析', 'shared')}
    <div class="mflow-edge mflow-edge-v"><svg width="2" height="16"><line x1="1" y1="0" x2="1" y2="16" stroke="var(--purple)" stroke-width="1.5" opacity="0.5"/></svg></div>
    ${_n('👤', '角色肖像', 'shared')}
    <div class="mflow-edge mflow-edge-v"><svg width="2" height="16"><line x1="1" y1="0" x2="1" y2="16" stroke="var(--purple)" stroke-width="1.5" opacity="0.5"/></svg></div>
    ${_n('🖼️', '首尾帧图', 'shared')}
  </div>`;

  // Fork: video models
  html += `<div class="mflow-edge mflow-edge-v"><svg width="2" height="16"><line x1="1" y1="0" x2="1" y2="16" stroke="var(--green)" stroke-width="1.5" opacity="0.5"/></svg></div>`;
  html += `<div class="mflow-node mflow-t-fork"><span class="mflow-n-icon">🔀</span><span class="mflow-n-label">视频分叉</span></div>`;

  // Split lines
  html += `<div class="mflow-batch-split mflow-split-wide">
    <svg class="mflow-edge mflow-split-svg" width="100%" height="32" viewBox="0 0 420 32" preserveAspectRatio="none">
      <path d="M210 0 L60 32" stroke="var(--blue)" stroke-width="1.5" fill="none" opacity="0.45" stroke-dasharray="4,3"/>
      <path d="M210 0 L210 32" stroke="var(--green)" stroke-width="1.5" fill="none" opacity="0.45" stroke-dasharray="4,3"/>
      <path d="M210 0 L360 32" stroke="var(--yellow)" stroke-width="1.5" fill="none" opacity="0.45" stroke-dasharray="4,3"/>
    </svg>
  </div>`;

  // Video branches
  html += '<div class="mflow-batch-branches mflow-branches-wide">';
  const videoBranches = [
    { model: '视频模型 A', color: 'var(--blue)', type: 'branch-a' },
    { model: '视频模型 B', color: 'var(--green)', type: 'branch-b' },
    { model: '视频模型 C', color: 'var(--yellow)', type: 'branch-c' },
  ];
  videoBranches.forEach(b => {
    html += `<div class="mflow-batch-branch mflow-branch-deep" style="--branch-color:${b.color}">
      <div class="mflow-node mflow-t-${b.type}"><span class="mflow-n-icon">🎬</span><span class="mflow-n-label">${b.model}</span><span class="mflow-n-sub">视频生成</span></div>
      <div class="mflow-edge mflow-edge-v"><svg width="2" height="16"><line x1="1" y1="0" x2="1" y2="16" stroke="${b.color}" stroke-width="1.5" opacity="0.35"/></svg></div>
      <div class="mflow-node mflow-t-output"><span class="mflow-n-icon">🎞️</span><span class="mflow-n-label">成片</span></div>
      <div class="mflow-pulse"><span class="mflow-pulse-dot" style="background:${b.color}"></span></div>
    </div>`;
  });
  html += '</div>'; // branches

  // Legend A
  html += `<div class="mflow-batch-legend">
    <div class="mflow-legend-item"><span class="mflow-legend-dot" style="background:var(--purple)"></span><span class="mflow-label mflow-label-in">共享 — LLM + 角色 + 首尾帧 只跑一次</span></div>
    <div class="mflow-legend-item"><span class="mflow-legend-dot" style="background:var(--green)"></span><span class="mflow-label mflow-label-in">分叉 — 多个视频模型并行生成</span></div>
  </div>`;
  html += '</div>'; // scenario a

  /* ══════ Scenario B: Frame also forks, then video forks ══════ */
  html += '<div class="mflow-scenario" data-scenario="b">';
  html += `<div class="mflow-scenario-title mflow-label">场景 B：首尾帧按生图模型分叉，视频再分叉</div>`;

  // Shared zone: LLM + Character only
  html += `<div class="mflow-batch-zone mflow-zone-shared">
    <div class="mflow-label mflow-zone-label mflow-zone-label-shared">🔗 共享阶段 · 只执行一次</div>
    ${_n('📝', '剧本输入', 'input')}
    <div class="mflow-edge mflow-edge-v"><svg width="2" height="16"><line x1="1" y1="0" x2="1" y2="16" stroke="var(--purple)" stroke-width="1.5" opacity="0.5"/></svg></div>
    ${_n('🤖', 'LLM 分析', 'shared')}
    <div class="mflow-edge mflow-edge-v"><svg width="2" height="16"><line x1="1" y1="0" x2="1" y2="16" stroke="var(--purple)" stroke-width="1.5" opacity="0.5"/></svg></div>
    ${_n('👤', '角色肖像', 'shared')}
  </div>`;

  // Fork 1: image models
  html += `<div class="mflow-edge mflow-edge-v"><svg width="2" height="16"><line x1="1" y1="0" x2="1" y2="16" stroke="var(--blue)" stroke-width="1.5" opacity="0.5"/></svg></div>`;
  html += `<div class="mflow-node mflow-t-fork"><span class="mflow-n-icon">🔀</span><span class="mflow-n-label">帧图分叉</span></div>`;

  // Split lines for image models
  html += `<div class="mflow-batch-split mflow-split-wide">
    <svg class="mflow-edge mflow-split-svg" width="100%" height="28" viewBox="0 0 420 28" preserveAspectRatio="none">
      <path d="M210 0 L60 28" stroke="var(--blue)" stroke-width="1.5" fill="none" opacity="0.45" stroke-dasharray="4,3"/>
      <path d="M210 0 L210 28" stroke="var(--green)" stroke-width="1.5" fill="none" opacity="0.45" stroke-dasharray="4,3"/>
      <path d="M210 0 L360 28" stroke="var(--yellow)" stroke-width="1.5" fill="none" opacity="0.45" stroke-dasharray="4,3"/>
    </svg>
  </div>`;

  // Image model branches, each with sub-fork for video models
  html += '<div class="mflow-batch-branches mflow-branches-wide">';
  const imgBranches = [
    { imgModel: '生图模型 A', color: 'var(--blue)', type: 'branch-a' },
    { imgModel: '生图模型 B', color: 'var(--green)', type: 'branch-b' },
    { imgModel: '生图模型 C', color: 'var(--yellow)', type: 'branch-c' },
  ];
  imgBranches.forEach(b => {
    html += `<div class="mflow-batch-branch mflow-branch-deep" style="--branch-color:${b.color}">`;
    // Image model node
    html += `<div class="mflow-node mflow-t-${b.type}"><span class="mflow-n-icon">🖼️</span><span class="mflow-n-label">${b.imgModel}</span><span class="mflow-n-sub">首尾帧生成</span></div>`;
    // Edge down
    html += `<div class="mflow-edge mflow-edge-v"><svg width="2" height="14"><line x1="1" y1="0" x2="1" y2="14" stroke="${b.color}" stroke-width="1.5" opacity="0.35"/></svg></div>`;
    // Fork 2: video models (small)
    html += `<div class="mflow-node mflow-t-fork mflow-fork-sm"><span class="mflow-n-icon">⚡</span><span class="mflow-n-label">视频分叉</span></div>`;
    // Mini split into 2 video sub-branches
    html += `<div class="mflow-batch-subsplit">
      <svg class="mflow-edge mflow-subsplit-svg" width="100%" height="18" viewBox="0 0 120 18" preserveAspectRatio="none">
        <path d="M60 0 L20 18" stroke="${b.color}" stroke-width="1" fill="none" opacity="0.35"/>
        <path d="M60 0 L100 18" stroke="${b.color}" stroke-width="1" fill="none" opacity="0.35"/>
      </svg>
    </div>`;
    html += `<div class="mflow-branch-subs">
      <div class="mflow-branch-sub">
        <div class="mflow-node mflow-t-${b.type} mflow-node-sm"><span class="mflow-n-icon">🎬</span><span class="mflow-n-label">视频模型 X</span><span class="mflow-n-sub">视频生成</span></div>
        <div class="mflow-edge mflow-edge-v"><svg width="2" height="10"><line x1="1" y1="0" x2="1" y2="10" stroke="${b.color}" stroke-width="1" opacity="0.3"/></svg></div>
        <div class="mflow-node mflow-t-output mflow-node-sm"><span class="mflow-n-icon">🎞️</span><span class="mflow-n-label">成片</span></div>
      </div>
      <div class="mflow-branch-sub">
        <div class="mflow-node mflow-t-${b.type} mflow-node-sm"><span class="mflow-n-icon">🎬</span><span class="mflow-n-label">视频模型 Y</span><span class="mflow-n-sub">视频生成</span></div>
        <div class="mflow-edge mflow-edge-v"><svg width="2" height="10"><line x1="1" y1="0" x2="1" y2="10" stroke="${b.color}" stroke-width="1" opacity="0.3"/></svg></div>
        <div class="mflow-node mflow-t-output mflow-node-sm"><span class="mflow-n-icon">🎞️</span><span class="mflow-n-label">成片</span></div>
      </div>
    </div>`;
    // Pulse
    html += `<div class="mflow-pulse"><span class="mflow-pulse-dot" style="background:${b.color}"></span></div>`;
    html += `</div>`; // branch
  });
  html += '</div>'; // branches

  // Legend B
  html += `<div class="mflow-batch-legend">
    <div class="mflow-legend-item"><span class="mflow-legend-dot" style="background:var(--purple)"></span><span class="mflow-label mflow-label-in">共享 — LLM + 角色 只跑一次</span></div>
    <div class="mflow-legend-item"><span class="mflow-legend-dot" style="background:var(--blue)"></span><span class="mflow-label mflow-label-in">分叉 1 — 多个生图模型生成首尾帧</span></div>
    <div class="mflow-legend-item"><span class="mflow-legend-dot" style="background:var(--green)"></span><span class="mflow-label mflow-label-in">分叉 2 — 每组帧图再分叉多个视频模型</span></div>
  </div>`;
  html += '</div>'; // scenario b

  html += '</div>'; // batch
  return html;
}

/* ── Batch scenario tab switching ── */
function _switchBatchScenario(scenario) {
  document.querySelectorAll('.mflow-scenario-tab').forEach(t => {
    t.classList.toggle('active', t.dataset.scenario === scenario);
  });
  document.querySelectorAll('.mflow-scenario').forEach(s => {
    s.classList.toggle('active', s.dataset.scenario === scenario);
  });
  // Re-trigger animations for the newly active scenario
  const activeScenario = document.querySelector(`.mflow-scenario.active`);
  if (activeScenario) {
    activeScenario.querySelectorAll('.mflow-node').forEach(n => { n.classList.remove('mflow-node-in'); void n.offsetWidth; });
    activeScenario.querySelectorAll('.mflow-edge').forEach(e => { e.classList.remove('mflow-edge-in'); void e.offsetWidth; });
    activeScenario.querySelectorAll('.mflow-label').forEach(l => { l.classList.remove('mflow-label-in'); void l.offsetWidth; });
    activeScenario.querySelectorAll('.mflow-pulse').forEach(p => { p.classList.remove('mflow-pulse-go'); void p.offsetWidth; });
    requestAnimationFrame(() => {
      const d = 100;
      activeScenario.querySelectorAll('.mflow-node').forEach((n, i) => { setTimeout(() => n.classList.add('mflow-node-in'), i * d); });
      activeScenario.querySelectorAll('.mflow-edge').forEach((e, i) => { setTimeout(() => e.classList.add('mflow-edge-in'), i * d + 60); });
      activeScenario.querySelectorAll('.mflow-label').forEach((l, i) => { setTimeout(() => l.classList.add('mflow-label-in'), i * d + 120); });
      const totalEdges = activeScenario.querySelectorAll('.mflow-edge').length;
      activeScenario.querySelectorAll('.mflow-pulse').forEach((p, i) => { setTimeout(() => p.classList.add('mflow-pulse-go'), totalEdges * d + 400 + i * 300); });
    });
  }
}

/* ── AutoJudge Fixed: Funnel / tournament bracket per stage ── */
function _buildFixedFlow() {
  let html = '<div class="mflow-fixed">';
  html += _n('📝', '剧本输入', 'input');
  html += `<div class="mflow-edge mflow-edge-v"><svg width="2" height="20"><line x1="1" y1="0" x2="1" y2="20" stroke="var(--border)" stroke-width="1.5" stroke-dasharray="4,3"/></svg></div>`;
  html += _n('🤖', 'LLM 分析', 'process');

  const funnelStages = [
    { icon: '👤', label: '角色肖像', genLabel: '生成 ×N 候选' },
    { icon: '🖼️', label: '首尾帧图', genLabel: '生成 ×N 候选' },
    { icon: '🎬', label: '分镜视频', genLabel: '生成 ×N 候选' },
  ];
  funnelStages.forEach(s => {
    html += `<div class="mflow-edge mflow-edge-v"><svg width="2" height="16"><line x1="1" y1="0" x2="1" y2="16" stroke="var(--border)" stroke-width="1.5" stroke-dasharray="4,3"/></svg></div>`;
    html += `<div class="mflow-funnel-stage">
      <div class="mflow-funnel-gen">
        <div class="mflow-node mflow-t-multi"><span class="mflow-n-icon">${s.icon}</span><span class="mflow-n-label">${s.label}</span></div>
        <div class="mflow-label mflow-gen-tag">${s.genLabel}</div>
      </div>
      <div class="mflow-funnel-candidates">
        <div class="mflow-cand mflow-node">C1</div>
        <div class="mflow-cand mflow-node">C2</div>
        <div class="mflow-cand mflow-node">C3</div>
      </div>
      <div class="mflow-funnel-arrow">
        <svg class="mflow-edge" width="120" height="36" viewBox="0 0 120 36">
          <path d="M10 4 L60 30" stroke="var(--yellow)" stroke-width="1" fill="none" opacity="0.4"/>
          <path d="M60 4 L60 30" stroke="var(--yellow)" stroke-width="1.5" fill="none" opacity="0.6"/>
          <path d="M110 4 L60 30" stroke="var(--yellow)" stroke-width="1" fill="none" opacity="0.4"/>
        </svg>
      </div>
      <div class="mflow-funnel-judge">
        <div class="mflow-node mflow-t-judge"><span class="mflow-n-icon">🏅</span><span class="mflow-n-label">VLM 评分</span></div>
        <div class="mflow-label mflow-judge-tag">择优 → Best</div>
      </div>
    </div>`;
  });

  html += `<div class="mflow-edge mflow-edge-v"><svg width="2" height="16"><line x1="1" y1="0" x2="1" y2="16" stroke="var(--border)" stroke-width="1.5" stroke-dasharray="4,3"/></svg></div>`;
  html += _n('🎞️', '成片输出', 'output');
  html += '</div>';
  return html;
}

/* ── AutoJudge Adaptive: Stages with loop-back arcs ── */
function _buildAdaptiveFlow() {
  let html = '<div class="mflow-adaptive">';
  html += _n('📝', '剧本输入', 'input');
  html += `<div class="mflow-edge mflow-edge-v"><svg width="2" height="20"><line x1="1" y1="0" x2="1" y2="20" stroke="var(--border)" stroke-width="1.5" stroke-dasharray="4,3"/></svg></div>`;
  html += _n('🤖', 'LLM 分析', 'process');

  // 三个环节共用同一个达标阈值 judger_score_threshold（1–10 分，默认 7）
  const passLabel = '≥ 阈值（默认 7/10）';
  const iterStages = [
    { icon: '👤', label: '生成角色', threshold: passLabel },
    { icon: '🖼️', label: '生成帧图', threshold: passLabel },
    { icon: '🎬', label: '生成视频', threshold: passLabel },
  ];
  iterStages.forEach((s, idx) => {
    html += `<div class="mflow-edge mflow-edge-v"><svg width="2" height="16"><line x1="1" y1="0" x2="1" y2="16" stroke="var(--border)" stroke-width="1.5" stroke-dasharray="4,3"/></svg></div>`;
    html += `<div class="mflow-iter-stage">
      <div class="mflow-iter-main">
        ${_n(s.icon, s.label, 'process')}
        <div class="mflow-edge mflow-edge-h"><svg width="40" height="2"><line x1="0" y1="1" x2="40" y2="1" stroke="var(--border)" stroke-width="1.5"/></svg></div>
        <div class="mflow-node mflow-t-judge"><span class="mflow-n-icon">🧠</span><span class="mflow-n-label">VLM 评分</span></div>
        <div class="mflow-iter-result">
          <div class="mflow-label mflow-pass-tag">✅ 达标 ${s.threshold}</div>
          <div class="mflow-label mflow-fail-tag">❌ 不达标</div>
        </div>
      </div>
      <div class="mflow-loop-arc mflow-iter-loop">
        <svg width="100%" height="48" viewBox="0 0 280 48" preserveAspectRatio="xMidYMid meet">
          <path d="M240 4 C260 4 270 20 270 28 C270 40 250 44 230 44 L50 44 C30 44 20 36 20 28 L20 20" stroke="#a371f7" stroke-width="1.5" fill="none" stroke-dasharray="5,4" opacity="0.6"/>
          <polygon points="16,24 20,14 24,24" fill="#a371f7" opacity="0.7"/>
        </svg>
        <div class="mflow-label mflow-loop-tag">修改 Prompt → 重试 (max N 次)</div>
      </div>
    </div>`;
  });

  html += `<div class="mflow-edge mflow-edge-v"><svg width="2" height="16"><line x1="1" y1="0" x2="1" y2="16" stroke="var(--border)" stroke-width="1.5" stroke-dasharray="4,3"/></svg></div>`;
  html += _n('🎞️', '成片输出', 'output');
  html += '</div>';
  return html;
}

/* ═══════════════════════════════════════════════
   Three Reference-Generation Modes (refmode)
   grid2v / keyframe2v / multiref2v
   ═══════════════════════════════════════════════ */

let _introActiveRefMode = 'grid2v';

function switchIntroRefMode(mode) {
  _introActiveRefMode = mode;
  document.querySelectorAll('.intro-refmode-tabs .intro-mode-tab').forEach(btn => {
    btn.classList.toggle('active', btn.dataset.refmode === mode);
  });
  document.querySelectorAll('.intro-mode-panel[data-refmode]').forEach(p => {
    p.classList.toggle('active', p.dataset.refmode === mode);
  });
  const activePanel = document.querySelector(`.intro-mode-panel[data-refmode].active`);
  if (activePanel) {
    activePanel.querySelectorAll('.mflow-node').forEach(n => { n.classList.remove('mflow-node-in'); void n.offsetWidth; });
    activePanel.querySelectorAll('.mflow-edge').forEach(e => { e.classList.remove('mflow-edge-in'); void e.offsetWidth; });
    activePanel.querySelectorAll('.mflow-label').forEach(l => { l.classList.remove('mflow-label-in'); void l.offsetWidth; });
    requestAnimationFrame(() => {
      const d = 90;
      activePanel.querySelectorAll('.mflow-node').forEach((n, i) => { setTimeout(() => n.classList.add('mflow-node-in'), i * d); });
      activePanel.querySelectorAll('.mflow-edge').forEach((e, i) => { setTimeout(() => e.classList.add('mflow-edge-in'), i * d + 60); });
      activePanel.querySelectorAll('.mflow-label').forEach((l, i) => { setTimeout(() => l.classList.add('mflow-label-in'), i * d + 120); });
    });
  }
}

const _REFMODE_CONFIGS = {
  grid2v: {
    name: 'grid2v · 单张宫格合成图',
    badgeColor: '#a371f7',
    desc: '一次性生成 N 帧（4 / 9 宫格）合成图，再切分成子图喂入视频模型。',
    highlights: [
      '单画布统一扩散，画面风格、色调及人物造型统一',
      '画面转场流畅自然，过渡效果可精准调控',
      '相较多关键帧生成方案，大幅降低参考素材的制作成本',
    ],
  },
  keyframe2v: {
    name: 'keyframe2v · N 张独立关键帧',
    badgeColor: 'var(--blue)',
    desc: '生成 N 张独立关键帧，按多图引用方式喂入视频模型。',
    highlights: [
      '密集时序锚点，运镜与动作过渡更精准',
      '每张关键帧可独立替换、重抽、编辑',
      '关键帧数量可按镜头复杂度灵活增减',
    ],
  },
  multiref2v: {
    name: 'multiref2v · 关键元素分类参考',
    badgeColor: 'var(--green)',
    desc: '跳过帧图阶段，从剧本抽取「角色 + 配件 + 环境」等关键元素并各自独立生图，按语义分类传入视频模型。',
    highlights: [
      '主体 / 配件 / 环境 三通道分类参考，语义清晰',
      '元素自动从剧本抽取，可单独复用、跨分镜灵活组合',
      '相比帧图路线，给视频模型留出更大的运动自由度',
    ],
  },
};

function _buildRefModePanel(mode) {
  const isActive = mode === 'grid2v' ? 'active' : '';
  const cfg = _REFMODE_CONFIGS[mode];
  return `<div class="intro-mode-panel ${isActive}" data-refmode="${mode}">
    <div class="intro-mode-header">
      <div class="intro-mode-info">
        <div class="intro-mode-name">${cfg.name}</div>
        <div class="intro-mode-desc">${cfg.desc}</div>
      </div>
    </div>
    <div class="intro-mode-flow">
      ${_buildRefModeFlow(mode)}
    </div>
    <div class="intro-mode-highlights">
      ${cfg.highlights.map(h => `<div class="intro-highlight"><span class="intro-highlight-dot" style="background:${cfg.badgeColor}"></span>${h}</div>`).join('')}
    </div>
  </div>`;
}

function _buildRefModeFlow(mode) {
  switch (mode) {
    case 'grid2v':     return _buildGrid2vFlow();
    case 'keyframe2v': return _buildKeyframe2vFlow();
    case 'multiref2v': return _buildMultiref2vFlow();
    default: return '';
  }
}

/* Helper: short horizontal edge with given color */
function _eh(color) {
  return `<div class="mflow-edge mflow-edge-h"><svg width="20" height="2"><line x1="0" y1="1" x2="20" y2="1" stroke="${color}" stroke-width="1.5" opacity="0.5"/></svg></div>`;
}

/* ── grid2v: 剧本 → 大模型分镜 → 角色 → 单张宫格合成图 → 切分子图 → 分镜视频 → 成片输出 ── */
function _buildGrid2vFlow() {
  const c = 'var(--blue)';
  let html = '<div class="mflow-refmode mflow-refmode-h mflow-refmode-grid2v">';
  html += _n('📝', '剧本', 'input');
  html += _eh('var(--purple)');
  html += _n('🤖', '大模型分镜', 'llm');
  html += _eh('var(--blue)');
  html += _n('👤', '角色肖像', 'image');
  html += _eh('var(--blue)');
  html += `<div class="mflow-grid2v-refpack mflow-refmode-image">
    <div class="mflow-refmode-grid mflow-refmode-image">
      <div class="mflow-grid-panels">
        <div class="mflow-grid-cell">1</div>
        <div class="mflow-grid-cell">2</div>
        <div class="mflow-grid-cell">3</div>
        <div class="mflow-grid-cell">4</div>
      </div>
      <div class="mflow-label mflow-refmode-pair-tag">单张宫格合成图</div>
    </div>
    <div class="mflow-edge mflow-edge-v"><svg width="2" height="12"><line x1="1" y1="0" x2="1" y2="12" stroke="var(--blue)" stroke-width="1.5" opacity="0.45"/></svg></div>
    <div class="mflow-refmode-grid mflow-refmode-subimgs mflow-refmode-image">
      <div class="mflow-kf-row">
        ${_n('🖼️', '子图 1', 'image')}
        ${_n('🖼️', '子图 2', 'image')}
        ${_n('🖼️', '子图 N', 'image')}
      </div>
      <div class="mflow-label mflow-refmode-pair-tag">切分子图</div>
    </div>
  </div>`;
  html += _eh('var(--green)');
  html += `<div class="mflow-refmode-tail">
    ${_n('🎬', '分镜视频', 'output')}
    ${_eh('var(--green)')}
    ${_n('🎞️', '成片输出', 'output')}
  </div>`;
  html += '</div>';
  return html;
}

/* ── keyframe2v: 剧本 → 大模型分镜 → 角色 → N 张独立关键帧 → 分镜视频 → 成片输出 ── */
function _buildKeyframe2vFlow() {
  const c = 'var(--green)';
  let html = '<div class="mflow-refmode mflow-refmode-h">';
  html += _n('📝', '剧本', 'input');
  html += _eh('var(--purple)');
  html += _n('🤖', '大模型分镜', 'llm');
  html += _eh('var(--blue)');
  html += _n('👤', '角色肖像', 'image');
  html += _eh('var(--blue)');
  html += `<div class="mflow-refmode-panels-stack mflow-refmode-image">
    <div class="mflow-kf-row">
      ${_n('🖼️', '关键帧 1', 'image')}
      ${_n('🖼️', '关键帧 2', 'image')}
      ${_n('🖼️', '关键帧 N', 'image')}
    </div>
    <div class="mflow-label mflow-refmode-pair-tag">N 张独立关键帧</div>
  </div>`;
  html += _eh('var(--green)');
  html += _n('🎬', '分镜视频', 'output');
  html += _eh('var(--green)');
  html += _n('🎞️', '成片输出', 'output');
  html += '</div>';
  return html;
}

/* ── multiref2v: 剧本 → 大模型分镜 → 关键元素抽取 → 三类参考图 → 分镜视频 → 成片输出 ── */
function _buildMultiref2vFlow() {
  const c = '#a371f7';
  let html = '<div class="mflow-refmode mflow-refmode-h">';
  html += _n('📝', '剧本', 'input');
  html += _eh('var(--purple)');
  html += _n('🤖', '大模型分镜', 'llm');
  html += _eh(c);
  html += `<div class="mflow-node mflow-t-judge mflow-t-bigcircle"><span class="mflow-n-icon">🧠</span><span class="mflow-n-label">关键元素抽取</span></div>`;
  html += _eh('var(--blue)');
  html += `<div class="mflow-refmode-cats mflow-refmode-image">
    ${_n('👤', '角色 / 主体', 'image')}
    ${_n('🎒', '配件 / 道具', 'image')}
    ${_n('🏞️', '环境 / 场景', 'image')}
    <div class="mflow-label mflow-refmode-pair-tag">分类参考图（独立生图）</div>
  </div>`;
  html += _eh('var(--green)');
  html += _n('🎬', '分镜视频', 'output');
  html += _eh('var(--green)');
  html += _n('🎞️', '成片输出', 'output');
  html += '</div>';
  return html;
}

/* ═══════════════════════════════════════════════════════════════════
   Multi-episode Series Generation —— 合并后的 5 步流程步骤卡
   ═══════════════════════════════════════════════════════════════════
   把原先的「简化横向 mflow 流程」+「6 张 3×2 亮点卡」融为一组 5 张步骤卡：
   每张 = 一个流程步骤 (① ~ ⑤) + 该步骤对应的关键亮点。卡片之间用淡色
   箭头连接，小屏自动 wrap 时箭头隐藏。这样：
     - 没有"流程图归流程图、亮点归亮点"的两块独立内容互相重复；
     - 节点本身就承载详细描述，不再需要旁边再放一组卡片解释；
     - 步骤序号 ① ~ ⑤ 维持阅读顺序，与 inherit_panel.js 的 4 步向导 + 第 5 步
       「提交触发自动落地」一一对应。
   ═══════════════════════════════════════════════════════════════════ */
function _buildSeriesCombined() {
  const steps = [
    {
      step: '①',
      icon: '⭐',
      title: '选源任务',
      desc: '从收藏的历史任务多选一个或多个作为继承源 —— 同名角色 / 场景 / 道具直接复用，长相 / 服装 / 画面跨集稳定不漂移。',
      color: 'var(--blue)',
    },
    {
      step: '②',
      icon: '🤖',
      title: 'AI 推荐复用',
      desc: '粘贴新集剧本，AI 自动推荐可继承的角色 / 场景 / 参考图 / 风格设定，智能匹配相似命名。',
      color: 'var(--purple)',
    },
    {
      step: '③',
      icon: '✏️',
      title: '审核 & 编辑',
      desc: '逐行勾选 / 重命名 / 改写设定 / 标记重生肖像 —— 换发色 / 留胡子等小变化可基于原图保脸型 + 改特征。',
      color: 'var(--yellow)',
    },
    {
      step: '④',
      icon: '📜',
      title: '自动前情提要',
      desc: 'AI 写 200~400 字前情提要注入本集分镜上下文，支持多源链式累积，第 N 集自动包含 N-1 全部要点。',
      color: 'var(--green)',
    },
    {
      step: '⑤',
      icon: '🚀',
      title: '启动新集',
      desc: '提交后流水线自动复用产物并注入前情提要，本集跳过已继承阶段、直接从分镜环节开跑。',
      color: 'var(--red)',
    },
  ];
  let html = '<div class="intro-series-cardflow">';
  steps.forEach((s, i) => {
    if (i > 0) {
      html += `<div class="intro-series-cardflow-arrow" aria-hidden="true">
        <svg width="20" height="16" viewBox="0 0 20 16">
          <path d="M0 8 L14 8 M10 3 L16 8 L10 13" stroke="var(--text-2)" stroke-width="1.5" fill="none" stroke-linecap="round" stroke-linejoin="round" opacity="0.55"/>
        </svg>
      </div>`;
    }
    html += `<div class="intro-card intro-series-stepcard" style="--step-color:${s.color}">
      <div class="intro-series-stepcard-num">${s.step}</div>
      <div class="intro-series-stepcard-icon">${s.icon}</div>
      <div class="intro-series-stepcard-title">${s.title}</div>
      <div class="intro-series-stepcard-desc">${s.desc}</div>
    </div>`;
  });
  html += '</div>';
  return html;
}
