/**
 * inherited_assets_tab.js — Detail page Tab B: 「🔗 继承资产」.
 *
 * Read-only audit view. Manifest is immutable; the only
 * action available here is "重新物化" which deletes the .inherited_materialized
 * marker so the next pipeline run rebuilds the inheritance.
 *
 * Conditional render: 404 from /api/tasks/{tid}/inherited-assets means the
 * task has no manifest → Tab is hidden entirely.
 */

window.inheritedAssetsTab = {

  async probe(tid) {
    try {
      return await api(`/api/tasks/${tid}/inherited-assets`);
    } catch (e) {
      return null;
    }
  },

  render(tid, data) {
    if (!data) return '';
    const m = data.manifest || {};
    const r = data.report || {};
    const broken = data.broken || {};
    const e = this._esc.bind(this);

    const directBroken = broken.direct_broken || [];
    const transBroken = broken.transitive_broken || [];

    // Backward-compat: legacy manifests carry `previous_episode` (singular).
    // The schema validator mirrors it into `previous_episodes`, but the API
    // may return the raw manifest as-is. Normalize here so the UI always
    // renders the plural list.
    let prevEps = Array.isArray(m.previous_episodes) ? m.previous_episodes.slice() : [];
    if (!prevEps.length && m.previous_episode && m.previous_episode.source_task_id) {
      prevEps = [m.previous_episode];
    }
    // task_id → friendly task name lookup (from source_tasks list, since they
    // share the same candidate_id format).
    const taskNameMap = {};
    for (const s of (m.source_tasks || [])) {
      if (s && s.task_id) taskNameMap[s.task_id] = s.task_name || s.task_id;
    }
    const labelFor = (cid) => taskNameMap[cid] || cid;

    return `
      <div style="padding:14px">
        ${(directBroken.length || transBroken.length) ? `
          <div style="background:#fff1f0;border:1px solid #ffa39e;padding:10px;border-radius:4px;margin-bottom:12px;font-size:12px">
            ${directBroken.length ? `<div>⚠ 直接断链源：${directBroken.map(e).join(', ')}（已物化的硬链接仍可用，但无法重新物化）</div>` : ''}
            ${transBroken.length ? `<div style="margin-top:4px">⚠ 传递断链：${transBroken.map(e).join(', ')}（通过中间 task 间接受影响）</div>` : ''}
          </div>
        ` : ''}

        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px">
          <div style="font-weight:500">继承资产审计</div>
          <button class="btn btn-sm" onclick="inheritedAssetsTab.rematerialize('${tid}')">🔄 重新物化</button>
        </div>

        <details open style="margin-bottom:12px">
          <summary style="cursor:pointer;font-weight:500">源任务（${(m.source_tasks || []).length}）</summary>
          <div style="margin:6px 0 0 14px">
            ${(m.source_tasks || []).map(s => `
              <div style="padding:4px 0;font-size:13px">
                <span style="font-weight:500">${e(s.task_name || s.task_id || '')}</span>
                ${directBroken.includes(s.task_id) ? '<span style="color:#cf1322;margin-left:8px">⚠ 不可达</span>' : ''}
                <div style="font-size:11px;color:var(--text-2);font-family:monospace;margin-top:1px">${e(s.task_id)}</div>
              </div>
            `).join('')}
          </div>
        </details>

        <details ${prevEps.length ? 'open' : ''} style="margin-bottom:12px">
          <summary style="cursor:pointer;font-weight:500">上一集（recap 来源，${prevEps.length}）</summary>
          <div style="margin:6px 0 0 14px">
            ${prevEps.length ? prevEps.map((pe, idx) => `
              <div style="padding:4px 0;font-size:13px;border-bottom:1px dashed var(--border)">
                <span style="font-weight:500">#${idx + 1} · ${e(labelFor(pe.source_task_id))}</span>
                ${pe.auto_recap_enabled === false ? '<span style="font-size:11px;color:#fa8c16;margin-left:8px">手动 recap（未触发 LLM）</span>' : '<span style="font-size:11px;color:#52c41a;margin-left:8px">自动 recap</span>'}
                ${pe.user_override_recap ? '<span style="font-size:11px;color:#1d39c4;margin-left:8px">user_override 已写入</span>' : ''}
                <div style="font-size:11px;color:var(--text-2);font-family:monospace;margin-top:1px">${e(pe.source_task_id)}</div>
              </div>
            `).join('') : '<div style="color:var(--text-2);font-size:13px">无（独立首集 / 不生成 recap）</div>'}
          </div>
        </details>

        <details ${(m.characters || []).length ? 'open' : ''} style="margin-bottom:12px">
          <summary style="cursor:pointer;font-weight:500">角色（${(m.characters || []).length}）</summary>
          <div style="margin-top:6px">
            ${(m.characters || []).map(c => {
              const mat = (r.materialized_characters || []).find(mc => mc.name === (c.rename_to || c.source_name));
              return `
                <div style="border-bottom:1px dashed var(--border);padding:6px 0;font-size:13px">
                  <strong>${e(c.rename_to || c.source_name)}</strong>
                  ${c.rename_to ? `<span style="color:var(--text-2);font-size:11px">（原名 ${e(c.source_name)}）</span>` : ''}
                  <span style="color:var(--text-2);font-size:11px;margin-left:8px">portrait: ${e(c.portrait_source_task_id)}</span>
                  ${mat ? `<span style="color:#52c41a;font-size:11px;margin-left:8px">✓ ${mat.method}${mat.regenerate_seconds ? ` (${mat.regenerate_seconds.toFixed(1)}s)` : ''}</span>` : ''}
                  ${c.regenerate_portrait ? '<span style="color:#722ed1;font-size:11px;margin-left:8px">🎨 重生成</span>' : ''}
                  ${c.static_features_override ? `<div style="margin-top:2px;font-size:11px;color:var(--text-2);font-style:italic">修订：${e(c.static_features_override)}</div>` : ''}
                </div>
              `;
            }).join('')}
          </div>
        </details>

        <details style="margin-bottom:12px">
          <summary style="cursor:pointer;font-weight:500">关键元素（${(m.key_elements || []).length}）</summary>
          <div style="margin-top:6px;font-size:13px">
            ${(m.key_elements || []).map(ke => `
              <div style="padding:3px 0">
                <strong>${e(ke.rename_to || ke.source_name)}</strong>
                ${ke.rename_to ? `<span style="color:var(--text-2);font-size:11px">（原名 ${e(ke.source_name)}）</span>` : ''}
                <span style="color:var(--text-2);font-size:11px;margin-left:8px">来自 ${e(ke.source_task_id)}</span>
              </div>
            `).join('') || '<div style="color:var(--text-2)">无</div>'}
          </div>
        </details>

        <details style="margin-bottom:12px">
          <summary style="cursor:pointer;font-weight:500">脚本参考图（${(m.script_reference_images || []).length}）</summary>
          <div style="margin-top:6px;font-size:13px">
            ${(m.script_reference_images || []).map((ri, i) => `
              <div style="padding:3px 0">#${i} ← <code>${e(ri.source_task_id)}</code> 的 #${ri.source_index}</div>
            `).join('') || '<div style="color:var(--text-2)">无</div>'}
          </div>
        </details>

        <details style="margin-bottom:12px">
          <summary style="cursor:pointer;font-weight:500">全局 Style</summary>
          <div style="margin-top:6px;font-size:13px">
            ${m.style ? `继承自 <code>${e(m.style.source_task_id)}</code>` : '<span style="color:var(--text-2)">未继承（使用本任务表单中的 style 字段）</span>'}
          </div>
        </details>

        <div style="margin-top:14px;padding:10px;background:var(--bg-1);border-radius:4px;font-size:12px;color:var(--text-2)">
          物化时间：${r.materialized_at || '—'}　|　耗时：${(r.materialize_seconds || 0).toFixed(2)}s
          ${r.portrait_regenerate_seconds ? ` + portrait 重生成 ${r.portrait_regenerate_seconds.toFixed(1)}s` : ''}
        </div>
      </div>
    `;
  },

  async rematerialize(tid) {
    if (!confirm('重新物化会清除标记并在下次 pipeline 启动时重建继承资产。\n注意：本操作不会自动重跑 storyboard——若需要让分镜跟着变，请用「续跑」选择从 storyboard 之前重跑。\n\n继续？')) return;
    try {
      const res = await api(`/api/tasks/${tid}/inherit/rematerialize`, { method: 'POST' });
      toast(res.message || '已清除标记', 'success');
      if (window.refreshDetailInheritTab) window.refreshDetailInheritTab(tid);
    } catch (e) {
      toast('操作失败: ' + e.message, 'error');
    }
  },

  _esc(s) {
    if (s == null) return '';
    return String(s).replace(/[&<>"']/g, ch => ({
      '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
    }[ch]));
  },
};
