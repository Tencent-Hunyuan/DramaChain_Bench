const API = '';
let state = { tasks: [], components: {}, scripts: [], currentTaskId: null, refreshTimer: null,
  activeDetailTab: 'tab-subtasks', expandedSubs: new Set(), subArtifactCache: {}, prefillConfig: null,
  prefillInheritManifest: null,
  elapsedTimers: [], activeRegens: new Set(), pendingSubNavigation: null,
  currentIterationView: null, currentSubtasks: [], viewOnly: false, compApiInfo: {},
  selectedTaskIds: new Set(), collectionId: null,
  groupFilter: null, groupsIndex: null,
  paradigmFilter: '', benchFilter: '',
  taskPage: 1,
  taskSearch: '', groupsSearch: '', expandedGroups: new Set(),
  collapsedGroupParents: new Set() };
const _compCfgCache = {};
const VAR_LABEL = { small: '小幅变化', medium: '中等变化', large: '大幅变化', t2v: '纯文生视频' };

/** Get tooltip text showing api_ IDs for a component file. */
function getApiTooltip(type, filename) {
  const info = (state.compApiInfo || {})[type];
  if (!info) return '';
  const apis = info[filename];
  if (!apis || !apis.length) return '';
  return apis.join('\n');
}

