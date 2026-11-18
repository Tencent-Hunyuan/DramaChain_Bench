// 各视图对应的图标（与顶部导航栏 emoji 保持一致），用于动态切换浏览器标签页 favicon
const VIEW_ICONS = {
  tasks: '📋',
  favorites: '⭐',
  archived: '🗄️',
  groups: '🗂️',
  new: '➕',
  'add-subtask': '➕',
  detail: '📋',
  concat: '🎞️',
  intro: '💡',
};

function setFavicon(emoji) {
  const svg = "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'><text y='.9em' font-size='90'>" + emoji + "</text></svg>";
  let link = document.querySelector("link[rel='icon']");
  if (!link) {
    link = document.createElement('link');
    link.rel = 'icon';
    document.head.appendChild(link);
  }
  link.href = 'data:image/svg+xml,' + encodeURIComponent(svg);
}

function showView(name, arg) {
  document.querySelectorAll('.view').forEach(v => v.classList.remove('active'));
  document.querySelectorAll('.nav-btn').forEach(b => b.classList.toggle('active', b.dataset.view === name));
  const viewId = name === 'detail' ? 'detail' : name;
  const viewEl = document.getElementById('view-' + viewId);
  if (viewEl) viewEl.classList.add('active');

  setFavicon(VIEW_ICONS[name] || '📋');

  clearInterval(state.refreshTimer);
  state.refreshTimer = null;
  state.elapsedTimers.forEach(t => clearInterval(t));
  state.elapsedTimers = [];

  if (name === 'tasks') {
    // 保持当前 groupFilter 的 hash（若已设置），否则清空 hash
    const hash = state.groupFilter
      ? '#tasks?group=' + encodeURIComponent(state.groupFilter)
      : '';
    history.replaceState(null, '', window.location.pathname + window.location.search + hash);
    if (state.collectionId) { loadCollectionTasks(state.collectionId); } else { loadTasks(); }
  } else if (name === 'favorites') {
    history.replaceState(null, '', window.location.pathname + window.location.search + '#favorites');
    loadFavoriteTasks();
  } else if (name === 'archived') {
    history.replaceState(null, '', window.location.pathname + window.location.search + '#archived');
    loadArchivedTasks();
  } else if (name === 'groups') {
    history.replaceState(null, '', window.location.pathname + window.location.search + '#groups');
    loadGroupsIndex();
  } else if (name === 'new') {
    history.replaceState(null, '', window.location.pathname + window.location.search + '#new');
    loadNewForm();
  } else if (name === 'detail') {
    history.replaceState(null, '', '#task/' + encodeURIComponent(arg));
    loadDetail(arg);
  } else if (name === 'add-subtask') {
    loadAddSubtaskView(arg);
  } else if (name === 'concat') {
    history.replaceState(null, '', window.location.pathname + window.location.search + '#concat');
    loadConcatView();
  } else if (name === 'intro') {
    history.replaceState(null, '', window.location.pathname + window.location.search + '#intro');
    loadIntroView();
  }
}

// ═══════════════════════════════════════════════
// Hash Navigation (分享链接路由)
// ═══════════════════════════════════════════════
function handleHashNavigation() {
  const params = new URLSearchParams(window.location.search);
  if (params.get('view') === '1') {
    state.viewOnly = true;
    document.body.classList.add('view-only');
    const voBanner = document.getElementById('view-only-banner');
    if (voBanner) voBanner.style.display = '';
    document.querySelectorAll('.nav-btn[data-view="new"]').forEach(b => b.style.display = 'none');
    document.querySelectorAll('.nav-btn-template').forEach(b => b.style.display = 'none');
  }
  const colId = params.get('col');
  if (colId) {
    state.viewOnly = true;
    state.collectionId = colId;
    document.body.classList.add('view-only');
    const voBanner = document.getElementById('view-only-banner');
    if (voBanner) voBanner.style.display = '';
    document.querySelectorAll('.nav-btn[data-view="new"]').forEach(b => b.style.display = 'none');
    document.querySelectorAll('.nav-btn-template').forEach(b => b.style.display = 'none');
    document.querySelectorAll('.nav-btn[data-view="favorites"]').forEach(b => b.style.display = 'none');
    document.querySelectorAll('.nav-btn[data-view="archived"]').forEach(b => b.style.display = 'none');
  }
  const hash = window.location.hash;
  // 匹配 #task/{taskId}/sub/{subName}
  const mSub = hash.match(/^#task\/([^\/]+)\/sub\/(.+)$/);
  if (mSub) {
    const taskId = decodeURIComponent(mSub[1]);
    const subName = decodeURIComponent(mSub[2]);
    state.pendingSubNavigation = subName;
    showView('detail', taskId);
    return;
  }
  // 匹配 #task/{taskId}
  const mTask = hash.match(/^#task\/([^\/]+)$/);
  if (mTask) {
    showView('detail', decodeURIComponent(mTask[1]));
    return;
  }
  // 匹配 #groups (分组管理)
  if (hash === '#groups') {
    showView('groups');
    return;
  }
  // 刷新后恢复其他一级页面
  if (hash === '#favorites') { showView('favorites'); return; }
  if (hash === '#archived') { showView('archived'); return; }
  if (hash === '#new') { showView('new'); return; }
  if (hash === '#concat') { showView('concat'); return; }
  if (hash === '#intro') { showView('intro'); return; }
  // 匹配 #tasks?group={name}（刷新时恢复分组筛选）
  const mGroupFilter = hash.match(/^#tasks\?group=(.+)$/);
  if (mGroupFilter) {
    state.groupFilter = decodeURIComponent(mGroupFilter[1]);
    showView('tasks');
    return;
  }
  showView('tasks');
}
