/**
 * recap_tab.js — Detail page Tab A: 「📺 前情提要」.
 *
 * Conditional render: only mounts when GET /api/tasks/{tid}/recap returns 200.
 * (404 means the task has no inherited_assets.json → tab is hidden entirely.)
 *
 * Operations:
 *   - View / edit recap text (textarea, 2000-char hard cap)
 *   - Save → POST /api/tasks/{tid}/recap (sets user_override_recap)
 *   - Regenerate → POST /api/tasks/{tid}/recap/regenerate (clears override + files)
 */

window.recapTab = {

  /** Probe whether this task has inheritance (drives whether to render the Tab). */
  async probe(tid) {
    try {
      const data = await api(`/api/tasks/${tid}/recap`);
      return data;
    } catch (e) {
      return null;
    }
  },

  /** Render Tab content into a container. Returns HTML string. */
  render(tid, data) {
    if (!data) return '';
    const status = data.status;
    const text = data.text || '';
    const charCount = data.char_count || 0;
    const error = data.error;
    const isOverride = data.is_user_override;
    const auto = data.auto_recap_enabled;

    const statusBadge = ({
      success: '<span style="color:#52c41a">✓ 已生成（自动）</span>',
      user_override: '<span style="color:#722ed1">✏ 用户已改写</span>',
      failed: '<span style="color:#fa541c">⚠ 自动生成失败</span>',
      disabled: '<span style="color:#8c8c8c">○ 待手动编辑</span>',
      pending: '<span style="color:#1890ff">⏳ 等待生成</span>',
    })[status] || status;

    return `
      <div style="padding:14px">
        <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:10px">
          <div style="font-weight:500;font-size:14px">前情提要 ${statusBadge}</div>
          <div>
            <button class="btn btn-sm" onclick="recapTab.regenerate('${tid}')">重新生成</button>
          </div>
        </div>
        ${error ? `<div style="background:#fff2e8;border:1px solid #ffbb96;padding:8px;border-radius:4px;margin-bottom:8px;font-size:12px;color:#a8071a">${this._esc(error)}</div>` : ''}
        <textarea id="recap-text-${tid}" rows="10" maxlength="2000"
          style="width:100%;padding:8px;border:1px solid var(--border);border-radius:4px;font-family:inherit"
          oninput="recapTab._updateCount('${tid}')">${this._esc(text)}</textarea>
        <div style="display:flex;justify-content:space-between;align-items:center;margin-top:6px;font-size:12px">
          <span style="color:var(--text-2)">
            <span id="recap-count-${tid}">${charCount}</span> / 2000 字
            ${isOverride ? '（用户改写）' : ''}
          </span>
          <button class="btn btn-primary btn-sm" onclick="recapTab.save('${tid}')">保存</button>
        </div>
        <div style="margin-top:10px;font-size:11px;color:var(--text-2);font-style:italic">
          💡 改动 recap 后如需让分镜跟着改，请在「续跑」对话框选择从 storyboard 之前重跑。
        </div>
      </div>
    `;
  },

  _updateCount(tid) {
    const el = document.getElementById(`recap-text-${tid}`);
    const counter = document.getElementById(`recap-count-${tid}`);
    if (el && counter) counter.textContent = el.value.length;
  },

  async save(tid) {
    const el = document.getElementById(`recap-text-${tid}`);
    if (!el) return;
    const text = el.value;
    try {
      await api(`/api/tasks/${tid}/recap`, {
        method: 'POST',
        body: JSON.stringify({ text }),
      });
      toast('前情提要已保存', 'success');
    } catch (e) {
      toast('保存失败: ' + e.message, 'error');
    }
  },

  async regenerate(tid) {
    if (!confirm('重新生成会清除当前的 recap（含用户改写）。是否继续？\n\n注意：仅清除 recap 文件，不会触发 storyboard 重跑——续跑时才会真正重新生成 recap。')) return;
    try {
      await api(`/api/tasks/${tid}/recap/regenerate`, { method: 'POST' });
      toast('已清除 recap，下次续跑时会重新生成', 'success');
      // Re-render
      if (window.refreshDetailRecapTab) window.refreshDetailRecapTab(tid);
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
