// ═══════════════════════════════════════════════
// Free-Edit Mode — dialogs, ref-image editing, history panel
// ═══════════════════════════════════════════════

async function retryMotionCascade(taskId, subName, shotIdx) {
  try {
    const url = `/api/tasks/${encodeURIComponent(taskId)}/subtasks/${encodeURIComponent(subName)}/shots/${shotIdx}/retry-motion-cascade`;
    const r = await fetch(url, { method: 'POST' });
    if (!r.ok) {
      const txt = await r.text();
      try { const j = JSON.parse(txt); toast(j.detail || '重试失败', 'error'); } catch (_) { toast('重试失败: ' + r.status, 'error'); }
      return;
    }
    const d = await r.json();
    toast(d.message || '已重新触发级联更新', 'success');
    if (typeof reloadSubtaskArtifacts === 'function') setTimeout(() => reloadSubtaskArtifacts(taskId, subName), 3000);
  } catch (e) { toast('重试请求失败: ' + e.message, 'error'); }
}

// ── Frame Edit Dialog ────────────────────────────────────────

function openFrameEditDialog(taskId, subName, shotIdx, frameType, promptData) {
  if (_guardViewOnly()) return;
  const label = frameType === 'first_frame' ? '首帧' : '尾帧';
  const refs = (promptData && promptData.reference_images) || [];
  const textPrompt = (promptData && promptData.text_prompt) || '';

  const refImgsHtml = refs.map((r, i) => {
    const imgPath = r[0] || '';
    const caption = r[1] || `Ref ${i}`;
    return `<div class="fe-ref-item" data-idx="${i}">
      <img src="/media/${esc(imgPath)}" onclick="event.stopPropagation();openImg(this.src)" title="${esc(caption)}">
      <div class="fe-ref-caption">${esc(caption)}</div>
      <div class="fe-ref-actions">
        <button class="btn btn-sm" onclick="event.stopPropagation();openRefImageEditDialog('${esc(taskId)}','${esc(subName)}',${shotIdx},'${frameType}','${esc(imgPath)}',${i})">AI 编辑</button>
        <button class="btn btn-sm fe-ref-remove" onclick="event.stopPropagation();feRemoveRef(${i})">移除</button>
      </div>
    </div>`;
  }).join('');

  const overlay = document.createElement('div');
  overlay.className = 'fe-overlay';
  overlay.id = '_fe-overlay';
  overlay.innerHTML = `
    <div class="fe-dialog" onclick="event.stopPropagation()">
      <div class="fe-header">
        <span class="fe-title">自由编辑 — Shot ${shotIdx} ${label}</span>
        <button class="fe-close" onclick="feClose()">&times;</button>
      </div>
      <div class="fe-body">
        <div class="fe-section">
          <div class="fe-section-label">
            <span id="_fe-ref-count">参考图片 (${refs.length})</span>
            <button class="btn btn-sm" style="margin-left:8px" onclick="feUploadRef('${esc(taskId)}','${esc(subName)}',${shotIdx},'${frameType}')">+ 上传新参考图</button>
          </div>
          <div class="fe-ref-grid" id="_fe-ref-grid">${refImgsHtml || '<span style="color:var(--text-2);font-size:12px">无参考图</span>'}</div>
        </div>
        <div class="fe-section">
          <div class="fe-section-label">Text Prompt</div>
          <textarea class="fe-textarea" id="_fe-prompt" rows="8">${esc(textPrompt)}</textarea>
        </div>
        <div class="fe-section">
          <div class="fe-section-label">备注下你这次修改点方便记忆回溯（可选）</div>
          <input class="fe-input" id="_fe-note" type="text" placeholder="简要描述本次修改...">
        </div>
        <div class="fe-section" style="display:flex;align-items:center;gap:12px">
          <label style="font-size:13px;color:var(--text-1)">生成数量:</label>
          <select class="fe-select" id="_fe-count">
            <option value="1" selected>1</option>
            <option value="2">2</option>
            <option value="3">3</option>
          </select>
        </div>
      </div>
      <div class="fe-footer">
        <button class="btn" onclick="feClose()">取消</button>
        <button class="btn btn-primary" id="_fe-submit" onclick="feSubmitFrame('${esc(taskId)}','${esc(subName)}',${shotIdx},'${frameType}')">生成新帧</button>
      </div>
    </div>`;
  overlay.addEventListener('click', (e) => { if (e.target === overlay) feClose(); });
  document.body.appendChild(overlay);

  window._feCurrentRefs = refs.map(r => [...r]);
  window._feDialogCtx = { taskId, subName, shotIdx, frameType };
}

function feClose() {
  const ov = document.getElementById('_fe-overlay');
  if (ov) ov.remove();
  window._feCurrentRefs = null;
  window._feDialogCtx = null;
}

function feRemoveRef(idx) {
  if (!window._feCurrentRefs) return;
  window._feCurrentRefs.splice(idx, 1);
  _feRefreshRefGrid();
}

function _feRefreshRefGrid() {
  const grid = document.getElementById('_fe-ref-grid');
  if (!grid || !window._feCurrentRefs) return;
  const refs = window._feCurrentRefs;
  const ctx = window._feDialogCtx || {};
  const countEl = document.getElementById('_fe-ref-count');
  if (countEl) countEl.textContent = `参考图片 (${refs.length})`;
  if (!refs.length) {
    grid.innerHTML = '<span style="color:var(--text-2);font-size:12px">无参考图</span>';
    return;
  }
  grid.innerHTML = refs.map((r, i) => {
    const imgPath = r[0] || '';
    const caption = r[1] || `Ref ${i}`;
    const aiBtn = ctx.taskId
      ? `<button class="btn btn-sm" onclick="event.stopPropagation();openRefImageEditDialog('${esc(ctx.taskId)}','${esc(ctx.subName)}',${ctx.shotIdx},'${ctx.frameType}','${esc(imgPath)}',${i})">AI 编辑</button>`
      : '';
    return `<div class="fe-ref-item" data-idx="${i}">
      <img src="/media/${esc(imgPath)}" onclick="event.stopPropagation();openImg(this.src)">
      <div class="fe-ref-caption">${esc(caption)}</div>
      <div class="fe-ref-actions">
        ${aiBtn}
        <button class="btn btn-sm fe-ref-remove" onclick="event.stopPropagation();feRemoveRef(${i})">移除</button>
      </div>
    </div>`;
  }).join('');
}

function feUploadRef(taskId, subName, shotIdx, frameType) {
  const input = document.createElement('input');
  input.type = 'file';
  input.accept = 'image/*';
  input.onchange = async () => {
    if (!input.files || !input.files[0]) return;
    const fd = new FormData();
    fd.append('file', input.files[0]);
    try {
      const res = await fetch(`/api/tasks/${taskId}/subtasks/${encodeURIComponent(subName)}/shots/${shotIdx}/upload-reference-image?frame_type=${frameType}`, {
        method: 'POST', body: fd,
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || '上传失败');
      if (!window._feCurrentRefs) window._feCurrentRefs = [];
      window._feCurrentRefs.push([data.path, '用户上传']);
      _feRefreshRefGrid();
      toast('参考图上传成功', 'success');
    } catch (e) { toast('上传失败: ' + e.message, 'error'); }
  };
  input.click();
}

async function feSubmitFrame(taskId, subName, shotIdx, frameType) {
  const prompt = document.getElementById('_fe-prompt').value.trim();
  if (!prompt) { toast('Prompt 不能为空', 'error'); return; }
  const note = document.getElementById('_fe-note').value.trim();
  const count = parseInt(document.getElementById('_fe-count').value) || 1;
  const refPaths = (window._feCurrentRefs || []).map(r => r[0]);

  const btn = document.getElementById('_fe-submit');
  btn.disabled = true; btn.textContent = '提交中...';

  try {
    const res = await api(`/api/tasks/${taskId}/subtasks/${encodeURIComponent(subName)}/shots/${shotIdx}/edit-frame`, {
      method: 'POST',
      body: JSON.stringify({
        frame_type: frameType,
        text_prompt: prompt,
        reference_image_paths: refPaths,
        edit_note: note,
        count: count,
      }),
    });
    toast(res.message || '编辑已提交，生成中…', 'info');
    feClose();
    delete state.subArtifactCache[subName];
    await reloadSubtaskArtifacts(taskId, subName);
    _startEditPoll(taskId, subName, shotIdx, frameType, res.version);
  } catch (e) {
    toast('提交失败: ' + e.message, 'error');
    btn.disabled = false; btn.textContent = '生成新帧';
  }
}


// ── Composite-Grid Edit Dialog (grid2v：编辑最终合成图 prompt 直接重生成) ──
// 参考图沿用现有集合（只读展示，不支持增删/AI 编辑）。

function _feReadonlyRefsHtml(refs) {
  if (!refs || !refs.length) {
    return '<span style="color:var(--text-2);font-size:12px">无参考图（沿用现有）</span>';
  }
  return refs.map((r, i) => {
    const imgPath = (Array.isArray(r) ? r[0] : r) || '';
    const caption = (Array.isArray(r) && r[1]) ? r[1] : `Image ${i + 1}`;
    return `<div class="fe-ref-item" data-idx="${i}">
      <img src="/media/${esc(imgPath)}" onclick="event.stopPropagation();openImg(this.src)" title="${esc(caption)}">
      <div class="fe-ref-caption">${esc(caption)}</div>
    </div>`;
  }).join('');
}

function openCompositeGridEditDialog(taskId, subName, shotIdx, promptData) {
  if (_guardViewOnly()) return;
  const refs = (promptData && promptData.reference_images) || [];
  const textPrompt = (promptData && promptData.text_prompt) || '';

  const overlay = document.createElement('div');
  overlay.className = 'fe-overlay';
  overlay.id = '_fe-overlay';
  overlay.innerHTML = `
    <div class="fe-dialog" onclick="event.stopPropagation()">
      <div class="fe-header">
        <span class="fe-title">编辑并重生成 — Shot ${shotIdx} 宫格合成图</span>
        <button class="fe-close" onclick="feClose()">&times;</button>
      </div>
      <div class="fe-body">
        <div class="fe-section">
          <div class="fe-section-label">参考图片（${refs.length} · 沿用现有，不可修改）</div>
          <div class="fe-ref-grid" id="_fe-ref-grid">${_feReadonlyRefsHtml(refs)}</div>
        </div>
        <div class="fe-section">
          <div class="fe-section-label">最终合成图 Prompt（实际下发图像模型）</div>
          <textarea class="fe-textarea" id="_fe-prompt" rows="12">${esc(textPrompt)}</textarea>
          <div style="font-size:11px;color:var(--text-2);margin-top:4px">直接用此 prompt 重生成整张合成图（不再经 LLM 重锚定）；成图后自动重新切分为各 cut 面板，并使该分镜已生成的视频失效。</div>
        </div>
        <div class="fe-section">
          <div class="fe-section-label">备注下你这次修改点方便记忆回溯（可选）</div>
          <input class="fe-input" id="_fe-note" type="text" placeholder="简要描述本次修改...">
        </div>
        <div class="fe-section" style="display:flex;align-items:center;gap:12px">
          <label style="font-size:13px;color:var(--text-1)">生成数量:</label>
          <select class="fe-select" id="_fe-count">
            <option value="1" selected>1</option>
            <option value="2">2</option>
            <option value="3">3</option>
          </select>
        </div>
      </div>
      <div class="fe-footer">
        <button class="btn" onclick="feClose()">取消</button>
        <button class="btn btn-primary" id="_fe-submit" onclick="feSubmitCompositeGrid('${esc(taskId)}','${esc(subName)}',${shotIdx})">重新生成合成图</button>
      </div>
    </div>`;
  overlay.addEventListener('click', (e) => { if (e.target === overlay) feClose(); });
  document.body.appendChild(overlay);
  window._feDialogCtx = { taskId, subName, shotIdx, editTarget: 'composite_grid' };
}

async function feSubmitCompositeGrid(taskId, subName, shotIdx) {
  const prompt = document.getElementById('_fe-prompt').value.trim();
  if (!prompt) { toast('Prompt 不能为空', 'error'); return; }
  const note = document.getElementById('_fe-note').value.trim();
  const count = parseInt(document.getElementById('_fe-count').value) || 1;

  const btn = document.getElementById('_fe-submit');
  btn.disabled = true; btn.textContent = '提交中...';
  try {
    const res = await api(`/api/tasks/${taskId}/subtasks/${encodeURIComponent(subName)}/shots/${shotIdx}/edit-composite-grid`, {
      method: 'POST',
      body: JSON.stringify({ text_prompt: prompt, edit_note: note, count: count }),
    });
    toast(res.message || '编辑已提交，生成中…', 'info');
    feClose();
    delete state.subArtifactCache[subName];
    await reloadSubtaskArtifacts(taskId, subName);
    _startEditPoll(taskId, subName, shotIdx, 'composite_grid', res.version);
  } catch (e) {
    toast('提交失败: ' + e.message, 'error');
    btn.disabled = false; btn.textContent = '重新生成合成图';
  }
}


// ── Panel-Frame Edit Dialog (keyframe2v：逐 panel 编辑 prompt 重生成关键帧) ──

function openPanelEditDialog(taskId, subName, shotIdx, panelIdx, promptData) {
  if (_guardViewOnly()) return;
  const refs = (promptData && promptData.reference_images) || [];
  const textPrompt = (promptData && promptData.text_prompt) || '';

  const overlay = document.createElement('div');
  overlay.className = 'fe-overlay';
  overlay.id = '_fe-overlay';
  overlay.innerHTML = `
    <div class="fe-dialog" onclick="event.stopPropagation()">
      <div class="fe-header">
        <span class="fe-title">编辑并重生成 — Shot ${shotIdx} 关键帧 Cut ${panelIdx + 1}</span>
        <button class="fe-close" onclick="feClose()">&times;</button>
      </div>
      <div class="fe-body">
        <div class="fe-section">
          <div class="fe-section-label">参考图片（${refs.length} · 沿用现有，不可修改）</div>
          <div class="fe-ref-grid" id="_fe-ref-grid">${_feReadonlyRefsHtml(refs)}</div>
        </div>
        <div class="fe-section">
          <div class="fe-section-label">该关键帧生图 Prompt（实际下发图像模型）</div>
          <textarea class="fe-textarea" id="_fe-prompt" rows="10">${esc(textPrompt)}</textarea>
          <div style="font-size:11px;color:var(--text-2);margin-top:4px">仅重生成这一张关键帧（Cut ${panelIdx + 1}）；${panelIdx === 0 ? '作为首帧会同步更新 first_frame；' : ''}并使该分镜已生成的视频失效。</div>
        </div>
        <div class="fe-section">
          <div class="fe-section-label">备注下你这次修改点方便记忆回溯（可选）</div>
          <input class="fe-input" id="_fe-note" type="text" placeholder="简要描述本次修改...">
        </div>
        <div class="fe-section" style="display:flex;align-items:center;gap:12px">
          <label style="font-size:13px;color:var(--text-1)">生成数量:</label>
          <select class="fe-select" id="_fe-count">
            <option value="1" selected>1</option>
            <option value="2">2</option>
            <option value="3">3</option>
          </select>
        </div>
      </div>
      <div class="fe-footer">
        <button class="btn" onclick="feClose()">取消</button>
        <button class="btn btn-primary" id="_fe-submit" onclick="feSubmitPanel('${esc(taskId)}','${esc(subName)}',${shotIdx},${panelIdx})">重新生成关键帧</button>
      </div>
    </div>`;
  overlay.addEventListener('click', (e) => { if (e.target === overlay) feClose(); });
  document.body.appendChild(overlay);
  window._feDialogCtx = { taskId, subName, shotIdx, panelIdx, editTarget: `panel_${panelIdx}` };
}

async function feSubmitPanel(taskId, subName, shotIdx, panelIdx) {
  const prompt = document.getElementById('_fe-prompt').value.trim();
  if (!prompt) { toast('Prompt 不能为空', 'error'); return; }
  const note = document.getElementById('_fe-note').value.trim();
  const count = parseInt(document.getElementById('_fe-count').value) || 1;

  const btn = document.getElementById('_fe-submit');
  btn.disabled = true; btn.textContent = '提交中...';
  try {
    const res = await api(`/api/tasks/${taskId}/subtasks/${encodeURIComponent(subName)}/shots/${shotIdx}/edit-panel-frame`, {
      method: 'POST',
      body: JSON.stringify({ panel_idx: panelIdx, text_prompt: prompt, edit_note: note, count: count }),
    });
    toast(res.message || '编辑已提交，生成中…', 'info');
    feClose();
    delete state.subArtifactCache[subName];
    await reloadSubtaskArtifacts(taskId, subName);
    _startEditPoll(taskId, subName, shotIdx, `panel_${panelIdx}`, res.version);
  } catch (e) {
    toast('提交失败: ' + e.message, 'error');
    btn.disabled = false; btn.textContent = '重新生成关键帧';
  }
}


// ── Video Edit Dialog ────────────────────────────────────────

function openVideoEditDialog(taskId, subName, shotIdx, videoPrompt, shotData) {
  if (_guardViewOnly()) return;
  const d = shotData.description || {};
  const ffSrc = shotData.first_frame ? `/media/${esc(shotData.first_frame)}` : '';
  const lfSrc = shotData.last_frame ? `/media/${esc(shotData.last_frame)}` : '';
  const requiresLf = d.variation_type === 'large' || d.variation_type === 'medium';

  const computedPrompt = shotData.computed_video_prompt || '';
  const hasComputedDiff = computedPrompt && computedPrompt !== (videoPrompt || '');
  const staleObj = shotData.motion_desc_stale || null;
  const motionStale = !!staleObj;
  const staleFailed = staleObj && staleObj.status === 'failed';

  let refFramesHtml = '';
  if (ffSrc) refFramesHtml += `<div style="text-align:center"><img src="${ffSrc}" style="max-height:120px;border-radius:6px;border:1px solid var(--border);cursor:pointer" onclick="openImg(this.src)"><div style="font-size:11px;color:var(--text-2);margin-top:2px">首帧</div></div>`;
  if (requiresLf && lfSrc) refFramesHtml += `<div style="text-align:center"><img src="${lfSrc}" style="max-height:120px;border-radius:6px;border:1px solid var(--border);cursor:pointer" onclick="openImg(this.src)"><div style="font-size:11px;color:var(--text-2);margin-top:2px">尾帧</div></div>`;

  window._feComputedPrompt = computedPrompt;

  let syncNotice = '';
  if (staleFailed) {
    const errMsg = staleObj.error ? ` (${esc(String(staleObj.error).substring(0, 80))})` : '';
    syncNotice = `<div style="background:rgba(248,81,73,.08);border:1px solid rgba(248,81,73,.25);border-radius:6px;padding:8px 12px;margin-bottom:8px;font-size:12px;color:var(--red)">运动描述自动更新失败${errMsg}。<a href="#" style="color:var(--red);text-decoration:underline" onclick="event.preventDefault();retryMotionCascade('${esc(taskId)}','${esc(subName)}',${shotIdx});feClose()">点击重试</a>，或直接手动编辑 Prompt。</div>`;
  } else if (motionStale) {
    syncNotice = `<div style="background:rgba(227,179,65,.1);border:1px solid rgba(227,179,65,.3);border-radius:6px;padding:8px 12px;margin-bottom:8px;font-size:12px;color:var(--yellow)">帧描述已更新，运动描述正在由 LLM 重新生成中，稍后刷新可获取最新 Prompt…</div>`;
  } else if (hasComputedDiff) {
    syncNotice = `<div style="background:rgba(88,166,255,.08);border:1px solid rgba(88,166,255,.25);border-radius:6px;padding:8px 12px;margin-bottom:8px;font-size:12px;color:var(--blue)">帧描述已变更，系统已自动更新运动描述。点击「↺ 重置为默认」可使用最新生成的 Prompt。</div>`;
  }

  const overlay = document.createElement('div');
  overlay.className = 'fe-overlay';
  overlay.id = '_fe-overlay';
  overlay.innerHTML = `
    <div class="fe-dialog" onclick="event.stopPropagation()">
      <div class="fe-header">
        <span class="fe-title">编辑视频 Prompt — Shot ${shotIdx}</span>
        <button class="fe-close" onclick="feClose()">&times;</button>
      </div>
      <div class="fe-body">
        ${syncNotice}
        ${refFramesHtml ? `<div class="fe-section">
          <div class="fe-section-label">当前参考帧（只读）</div>
          <div style="display:flex;gap:12px;flex-wrap:wrap">${refFramesHtml}</div>
        </div>` : ''}
        <div class="fe-section">
          <div style="display:flex;align-items:center;gap:8px">
            <div class="fe-section-label" style="margin-bottom:0">视频 Prompt</div>
            ${hasComputedDiff ? `<button class="btn btn-sm" style="margin-left:auto;font-size:11px;padding:2px 8px" onclick="document.getElementById('_fe-prompt').value=window._feComputedPrompt||''" title="重置为系统生成的默认 Prompt">↺ 重置为默认</button>` : ''}
          </div>
          <textarea class="fe-textarea" id="_fe-prompt" rows="8">${esc(videoPrompt || '')}</textarea>
        </div>
        <div class="fe-section">
          <div class="fe-section-label">备注下你这次修改点方便记忆回溯（可选）</div>
          <input class="fe-input" id="_fe-note" type="text" placeholder="简要描述本次修改...">
        </div>
        <div class="fe-section" style="display:flex;align-items:center;gap:12px">
          <label style="font-size:13px;color:var(--text-1)">生成数量:</label>
          <select class="fe-select" id="_fe-count">
            <option value="1" selected>1</option>
            <option value="2">2</option>
            <option value="3">3</option>
          </select>
        </div>
      </div>
      <div class="fe-footer">
        <button class="btn" onclick="feClose()">取消</button>
        <button class="btn btn-primary" id="_fe-submit" onclick="feSubmitVideo('${esc(taskId)}','${esc(subName)}',${shotIdx})">生成新视频</button>
      </div>
    </div>`;
  overlay.addEventListener('click', (e) => { if (e.target === overlay) feClose(); });
  document.body.appendChild(overlay);
}

async function feSubmitVideo(taskId, subName, shotIdx) {
  const prompt = document.getElementById('_fe-prompt').value.trim();
  if (!prompt) { toast('Prompt 不能为空', 'error'); return; }
  const note = document.getElementById('_fe-note').value.trim();
  const count = parseInt(document.getElementById('_fe-count').value) || 1;

  const btn = document.getElementById('_fe-submit');
  btn.disabled = true; btn.textContent = '提交中...';

  try {
    const res = await api(`/api/tasks/${taskId}/subtasks/${encodeURIComponent(subName)}/shots/${shotIdx}/edit-video`, {
      method: 'POST',
      body: JSON.stringify({
        text_prompt: prompt,
        edit_note: note,
        count: count,
      }),
    });
    toast(res.message || '编辑已提交，生成中…', 'info');
    feClose();
    delete state.subArtifactCache[subName];
    await reloadSubtaskArtifacts(taskId, subName);
    _startEditPoll(taskId, subName, shotIdx, 'video', res.version);
  } catch (e) {
    toast('提交失败: ' + e.message, 'error');
    btn.disabled = false; btn.textContent = '生成新视频';
  }
}


// ── Reference Image AI Edit Sub-dialog ───────────────────────

function openRefImageEditDialog(taskId, subName, shotIdx, frameType, imagePath, refIdx) {
  const sub = document.createElement('div');
  sub.className = 'fe-overlay fe-sub-overlay';
  sub.id = '_fe-sub-overlay';
  sub.innerHTML = `
    <div class="fe-dialog fe-sub-dialog" onclick="event.stopPropagation()">
      <div class="fe-header">
        <span class="fe-title">编辑参考图</span>
        <button class="fe-close" onclick="feCloseSub()">&times;</button>
      </div>
      <div class="fe-body">
        <div class="fe-section" style="text-align:center">
          <img src="/media/${esc(imagePath)}" style="max-height:200px;border-radius:8px;border:1px solid var(--border)">
          <div style="font-size:11px;color:var(--text-2);margin-top:4px">当前参考图</div>
        </div>
        <div class="fe-section">
          <div class="fe-section-label">上传替换图片</div>
          <button class="btn btn-sm" onclick="feSubUploadReplace('${esc(taskId)}','${esc(subName)}',${shotIdx},'${frameType}',${refIdx})">选择文件...</button>
        </div>
        <div class="fe-section">
          <div class="fe-section-label">AI 编辑</div>
          <input class="fe-input" id="_fe-sub-instruction" type="text" placeholder="如: 将角色头发改为黑色">
          <button class="btn btn-primary" style="margin-top:8px" id="_fe-sub-gen" onclick="feSubGenerate('${esc(taskId)}','${esc(subName)}',${shotIdx},'${frameType}','${esc(imagePath)}',${refIdx})">生成</button>
        </div>
        <div class="fe-section" id="_fe-sub-preview" style="display:none">
          <div class="fe-section-label">编辑结果预览</div>
          <img id="_fe-sub-result-img" style="max-height:200px;border-radius:8px;border:1px solid var(--border)">
          <div style="margin-top:8px">
            <button class="btn btn-primary" id="_fe-sub-accept" onclick="feSubAccept(${refIdx})">使用此图</button>
          </div>
        </div>
      </div>
      <div class="fe-footer">
        <button class="btn" onclick="feCloseSub()">关闭</button>
      </div>
    </div>`;
  sub.addEventListener('click', (e) => { if (e.target === sub) feCloseSub(); });
  document.body.appendChild(sub);
  window._feSubResultPath = null;
}

function feCloseSub() {
  const ov = document.getElementById('_fe-sub-overlay');
  if (ov) ov.remove();
  window._feSubResultPath = null;
}

function feSubUploadReplace(taskId, subName, shotIdx, frameType, refIdx) {
  const input = document.createElement('input');
  input.type = 'file';
  input.accept = 'image/*';
  input.onchange = async () => {
    if (!input.files || !input.files[0]) return;
    const fd = new FormData();
    fd.append('file', input.files[0]);
    try {
      const res = await fetch(`/api/tasks/${taskId}/subtasks/${encodeURIComponent(subName)}/shots/${shotIdx}/upload-reference-image?frame_type=${frameType}`, {
        method: 'POST', body: fd,
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || '上传失败');
      if (window._feCurrentRefs && window._feCurrentRefs[refIdx]) {
        window._feCurrentRefs[refIdx] = [data.path, '用户上传'];
        _feRefreshRefGrid();
      }
      toast('替换成功', 'success');
      feCloseSub();
    } catch (e) { toast('上传失败: ' + e.message, 'error'); }
  };
  input.click();
}

async function feSubGenerate(taskId, subName, shotIdx, frameType, imagePath, refIdx) {
  const instruction = document.getElementById('_fe-sub-instruction').value.trim();
  if (!instruction) { toast('请输入编辑指令', 'error'); return; }

  const btn = document.getElementById('_fe-sub-gen');
  btn.disabled = true; btn.textContent = '生成中...'; btn.classList.add('loading');

  try {
    const res = await api(`/api/tasks/${taskId}/subtasks/${encodeURIComponent(subName)}/shots/${shotIdx}/edit-reference-image`, {
      method: 'POST',
      body: JSON.stringify({
        frame_type: frameType,
        source_image_path: imagePath,
        edit_instruction: instruction,
      }),
    });
    window._feSubResultPath = res.result_path;
    const preview = document.getElementById('_fe-sub-preview');
    const img = document.getElementById('_fe-sub-result-img');
    if (preview && img) {
      img.src = '/media/' + res.result_path;
      preview.style.display = '';
    }
    toast('参考图编辑完成', 'success');
  } catch (e) {
    toast('参考图编辑失败: ' + e.message, 'error');
  } finally {
    btn.disabled = false; btn.textContent = '生成'; btn.classList.remove('loading');
  }
}

function feSubAccept(refIdx) {
  if (!window._feSubResultPath) return;
  if (window._feCurrentRefs && window._feCurrentRefs[refIdx]) {
    window._feCurrentRefs[refIdx] = [window._feSubResultPath, 'AI 编辑'];
    _feRefreshRefGrid();
    toast('已替换参考图', 'success');
  } else {
    toast('参考图索引已失效，请重试', 'error');
  }
  feCloseSub();
}


// ── Edit History Panel ───────────────────────────────────────

function toggleEhDetail(id, headerEl) {
  const el = document.getElementById(id);
  if (!el) return;
  const open = el.classList.toggle('open');
  const toggle = headerEl && headerEl.querySelector('.eh-detail-toggle');
  if (toggle) toggle.textContent = open ? '📋 收起' : '📋 详情';
}

function toggleEhEntry(id) {
  const body = document.getElementById(id);
  const btn = document.getElementById(id + '-caret');
  if (!body) return;
  const isOpen = !body.classList.contains('eh-entry-collapsed');
  body.classList.toggle('eh-entry-collapsed', isOpen);
  if (btn) btn.textContent = isOpen ? '▸ 展开' : '▾ 收起';
}

function renderEditHistoryPanel(editHistory, editTarget, taskId, subName, shotIdx, ctx, appliedVersions) {
  if (!editHistory || !editHistory.length) return '';
  const entries = editHistory.filter(e => e.edit_target === editTarget);
  if (!entries.length) return '';

  const isAuto = ctx && ctx.isAutoJudger;
  if (isAuto) return '';

  const currentVersion = (appliedVersions && appliedVersions[editTarget] !== undefined)
    ? appliedVersions[editTarget] : null;

  const panelId = `eh-${editTarget}-${shotIdx}-${Math.random().toString(36).slice(2, 6)}`;
  let label;
  if (editTarget === 'video') label = '视频编辑历史';
  else if (editTarget === 'first_frame') label = '首帧编辑历史';
  else if (editTarget === 'last_frame') label = '尾帧编辑历史';
  else if (editTarget === 'composite_grid') label = '合成图编辑历史';
  else if (editTarget.startsWith('panel_')) label = `关键帧 #${editTarget.split('_')[1]} 编辑历史`;
  else label = editTarget + ' 编辑历史';

  let html = `<div class="eh-panel">
    <div class="eh-header" onclick="togglePanel('${panelId}',this)">
      <span style="display:inline-block;width:3px;height:14px;background:var(--purple);border-radius:2px"></span>
      ${label} (${entries.length} 个版本)
      <span id="${panelId}-caret" style="font-size:10px;color:var(--text-2);margin-left:4px">▾</span>
    </div>
    <div id="${panelId}" class="eh-entries">`;

  for (let _ei = 0; _ei < entries.length; _ei++) {
    const entry = entries[_ei];
    const isLatest = _ei === entries.length - 1;
    const isOriginal = entry.type === 'original';
    const isGenerating = entry.status === 'generating';
    const isFailed = entry.status === 'failed';
    const typeLabel = isGenerating ? '⏳ 生成中' : isFailed ? '❌ 失败' : isOriginal ? '原始' : '编辑';
    const ts = entry.timestamp ? entry.timestamp.replace('T', ' ') : '';
    const results = entry.result_paths || [];
    const note = entry.edit_note || '';
    const isApplied = currentVersion !== null && entry.version === currentVersion;

    let statusHtml = '';
    if (isGenerating) {
      statusHtml = `<div class="eh-generating-hint"><div class="spinner-sm"></div> 版本更新中…</div>`;
    } else if (isFailed) {
      statusHtml = `<div class="eh-failed-hint">生成失败${entry.error ? ': ' + esc(entry.error).slice(0, 100) : ''}</div>`;
    }

    let actionHtml = '';
    if (isGenerating) {
      actionHtml = '<span class="eh-applied" style="color:var(--yellow)">⏳ 生成中…</span>';
    } else if (isFailed) {
      actionHtml = '<span class="eh-applied" style="color:var(--red)">已失败</span>';
    } else if (isApplied) {
      actionHtml = '<span class="eh-applied">当前 ✓</span>';
    } else if (!state.viewOnly) {
      actionHtml = `<button class="btn btn-sm" onclick="event.stopPropagation();feRestore('${esc(taskId)}','${esc(subName)}',${shotIdx},'${editTarget}',${entry.version})">恢复此版本</button>`;
    }

    const entryBodyId = `${panelId}-ebody-v${entry.version}`;
    const detailId = `${panelId}-detail-v${entry.version}`;
    const autoExpand = isApplied || (currentVersion === null && isLatest);
    const collapsed = !autoExpand;

    // ── compact summary (always visible in header) ──
    let thumbsHtml = '';
    if (collapsed && !isGenerating && !isFailed && results.length) {
      if (editTarget === 'video') {
        thumbsHtml = results.slice(0, 2).map(p =>
          `<video src="/media/${esc(p)}" style="max-height:36px;max-width:60px;border-radius:3px;background:#000" onclick="event.stopPropagation();openVideo('/media/${esc(p)}')"></video>`
        ).join(' ');
      } else {
        thumbsHtml = results.slice(0, 3).map(p =>
          `<img src="/media/${esc(p)}" style="max-height:36px;border-radius:3px;border:1px solid var(--border);cursor:pointer" onclick="event.stopPropagation();openImg('/media/${esc(p)}')">`
        ).join(' ');
      }
    }

    // ── full body (collapsible) ──
    let bodyInner = '';

    if (entry.text_prompt) {
      bodyInner += `<div class="ehd-section">
        <div class="ehd-label">Prompt</div>
        <div class="ehd-text">${esc(entry.text_prompt)}</div>
      </div>`;
    }

    const refImgs = entry.reference_images || [];
    if (refImgs.length) {
      bodyInner += `<div class="ehd-section">
        <div class="ehd-label">参考图片 (${refImgs.length})</div>
        <div class="ehd-gallery">${refImgs.map((r, i) => {
          const p = r[0] || ''; const c = r[1] || 'Ref ' + i;
          return `<div class="ehd-thumb"><img src="/media/${esc(p)}" onclick="event.stopPropagation();openImg(this.src)"><div class="ehd-cap">${esc(c)}</div></div>`;
        }).join('')}</div>
      </div>`;
    }

    const refFrames = entry.reference_frames || [];
    if (refFrames.length) {
      bodyInner += `<div class="ehd-section">
        <div class="ehd-label">参考帧 (${refFrames.length})</div>
        <div class="ehd-gallery">${refFrames.map((p, i) =>
          `<div class="ehd-thumb"><img src="/media/${esc(p)}" onclick="event.stopPropagation();openImg(this.src)"><div class="ehd-cap">${i === 0 ? '首帧' : '尾帧'}</div></div>`
        ).join('')}</div>
      </div>`;
    }

    if (results.length && !isGenerating && !isFailed) {
      bodyInner += `<div class="ehd-section">
        <div class="ehd-label">生成结果 (${results.length})</div>
        <div class="ehd-gallery">${editTarget === 'video'
          ? results.map((p, i) =>
            `<div class="ehd-result ehd-result-video">
              <video controls src="/media/${esc(p)}" onclick="event.stopPropagation()"></video>
              <div class="ehd-cap">#${i}</div>
            </div>`
          ).join('')
          : results.map((p, i) =>
            `<div class="ehd-result">
              <img src="/media/${esc(p)}" onclick="event.stopPropagation();openImg('/media/${esc(p)}')">
              <div class="ehd-cap">#${i}</div>
            </div>`
          ).join('')
        }</div>
      </div>`;
    }

    if (note) {
      bodyInner += `<div class="ehd-section">
        <div class="ehd-label">编辑说明</div>
        <div class="ehd-text" style="font-style:italic">${esc(note)}</div>
      </div>`;
    }

    html += `<div class="eh-entry${isApplied ? ' eh-active' : ''}${isGenerating ? ' eh-generating' : ''}${isFailed ? ' eh-failed' : ''}">
      <div class="eh-entry-header" onclick="toggleEhEntry('${entryBodyId}')" style="cursor:pointer" title="点击展开/收起此版本">
        <span class="eh-toggle-btn" id="${entryBodyId}-caret">${collapsed ? '▸ 展开' : '▾ 收起'}</span>
        <span class="eh-version">v${entry.version}</span>
        <span class="eh-type">${typeLabel}</span>
        <span class="eh-ts">${esc(ts)}</span>
        ${actionHtml}
        ${thumbsHtml ? `<span class="eh-inline-thumbs">${thumbsHtml}</span>` : ''}
      </div>
      <div class="eh-entry-body${collapsed ? ' eh-entry-collapsed' : ''}" id="${entryBodyId}">
        ${statusHtml}
        ${bodyInner}
      </div>
    </div>`;
  }

  html += `</div></div>`;
  return html;
}

async function feRestore(taskId, subName, shotIdx, editTarget, version) {
  if (_guardViewOnly()) return;
  if (!confirm(`确定恢复 Shot ${shotIdx} ${editTarget} 到 v${version}？`)) return;
  try {
    const res = await api(`/api/tasks/${taskId}/subtasks/${encodeURIComponent(subName)}/shots/${shotIdx}/restore-edit`, {
      method: 'POST',
      body: JSON.stringify({ edit_target: editTarget, version: version, candidate_index: 0 }),
    });
    toast(res.message || '恢复成功', 'success');
    delete state.subArtifactCache[subName];
    await reloadSubtaskArtifacts(taskId, subName);
    refreshSubtaskProgress(taskId);
  } catch (e) { toast('恢复失败: ' + e.message, 'error'); }
}

async function feRestoreCandidate(taskId, subName, shotIdx, editTarget, version, candidateIndex) {
  if (_guardViewOnly()) return;
  try {
    const res = await api(`/api/tasks/${taskId}/subtasks/${encodeURIComponent(subName)}/shots/${shotIdx}/restore-edit`, {
      method: 'POST',
      body: JSON.stringify({ edit_target: editTarget, version: version, candidate_index: candidateIndex }),
    });
    toast(res.message || '已选择', 'success');
    delete state.subArtifactCache[subName];
    await reloadSubtaskArtifacts(taskId, subName);
    refreshSubtaskProgress(taskId);
  } catch (e) { toast('选择失败: ' + e.message, 'error'); }
}


// ── Edit Polling (async background generation) ───────────────

function _startEditPoll(taskId, subName, shotIdx, editTarget, version) {
  if (!window._editPolls) window._editPolls = {};
  const key = `${subName}_shot${shotIdx}_${editTarget}`;
  if (window._editPolls[key]) clearInterval(window._editPolls[key]);

  const pollFn = async () => {
    try {
      const res = await api(`/api/tasks/${taskId}/subtasks/${encodeURIComponent(subName)}/shots/${shotIdx}/edit-status?edit_target=${editTarget}`);
      const mine = (res.active || []).find(j => j.version === version);
      if (mine && mine.status === 'generating') return;

      clearInterval(window._editPolls[key]);
      delete window._editPolls[key];

      if (mine && mine.status === 'failed') {
        toast(`Shot ${shotIdx} ${editTarget} 编辑失败: ${mine.error || '未知错误'}`, 'error');
      } else {
        let label;
        if (editTarget === 'video') label = '视频';
        else if (editTarget === 'first_frame') label = '首帧';
        else if (editTarget === 'last_frame') label = '尾帧';
        else if (editTarget === 'composite_grid') label = '合成图';
        else if (editTarget.startsWith('panel_')) label = `关键帧 #${editTarget.split('_')[1]}`;
        else label = editTarget;
        toast(`Shot ${shotIdx} ${label}编辑完成 ✓`, 'success');
      }
      delete state.subArtifactCache[subName];
      await reloadSubtaskArtifacts(taskId, subName);
      refreshSubtaskProgress(taskId);
    } catch (_) { /* ignore transient errors */ }
  };

  window._editPolls[key] = setInterval(pollFn, 3000);
}


// ═══════════════════════════════════════════════
// Character Portrait Free Edit
// ═══════════════════════════════════════════════

function openCharacterEditDialog(taskId, subName, charDirName, charData) {
  if (_guardViewOnly()) return;
  const identifier = charDirName.includes('_') ? charDirName.split('_').slice(1).join('_') : charDirName;
  const staticF = (charData && charData.static_features) || '';
  const fallbackPrompt = staticF || '';
  const basePrompt = (charData && charData.current_text_prompt) || fallbackPrompt;
  const curStyle = (charData && charData.current_style) || '';
  const portraitInstructions = 'Generate a full-body, front-view portrait with a pure white background. The character should be centered in the image, occupying most of the frame. Gazing straight ahead. Standing with arms relaxed at sides. Natural expression.';
  const promptWithInstructions = basePrompt ? `${portraitInstructions}\n${basePrompt}` : portraitInstructions;
  const defaultPrompt = curStyle ? `${promptWithInstructions}\nStyle: ${curStyle}` : promptWithInstructions;

  const imgs = (charData && charData._portraits) || {};
  const refs = [];
  const ppRefs = (imgs.portrait_prompt && imgs.portrait_prompt.reference_images) || [];
  for (const pr of ppRefs) {
    if (Array.isArray(pr) && pr[0]) refs.push([pr[0], pr[1] || 'script_reference_image']);
  }
  if (imgs.front) refs.push([imgs.front, '当前正面肖像']);

  window._ceCurrentRefs = JSON.parse(JSON.stringify(refs));
  window._ceDialogCtx = { taskId, subName, charDirName };

  const _ceImgSrc = (p) => (typeof p === 'string' && p.startsWith('http')) ? p : `/media/${esc(p)}`;
  const refImgsHtml = refs.map((r, i) => {
    const imgPath = r[0] || '';
    const caption = r[1] || `Ref ${i}`;
    return `<div class="fe-ref-item" data-idx="${i}">
      <img src="${_ceImgSrc(imgPath)}" onclick="event.stopPropagation();openImg(this.src)" title="${esc(caption)}">
      <div class="fe-ref-caption">${esc(caption)}</div>
      <div class="fe-ref-actions">
        <button class="btn btn-sm fe-ref-remove" onclick="event.stopPropagation();ceRemoveRef(${i})">移除</button>
      </div>
    </div>`;
  }).join('');

  const overlay = document.createElement('div');
  overlay.className = 'fe-overlay';
  overlay.id = '_ce-overlay';
  overlay.innerHTML = `
    <div class="fe-dialog" onclick="event.stopPropagation()">
      <div class="fe-header">
        <span>自由编辑角色肖像 — ${esc(identifier)}</span>
        <button class="fe-close-btn" onclick="ceClose()">✕</button>
      </div>
      <div class="fe-body">
        <label class="fe-label">正面肖像 Prompt（含风格描述）</label>
        <textarea id="_ce-prompt" class="fe-textarea" rows="6">${esc(defaultPrompt)}</textarea>
        <label class="fe-label">正面肖像参考图 (<span id="_ce-ref-count">${refs.length}</span>)</label>
        <div style="font-size:11px;color:var(--text-2);margin-bottom:6px">上传或保留参考图将用于指导正面肖像生成；侧面和背面将自动基于新正面生成</div>
        <div id="_ce-ref-grid" class="fe-ref-grid">${refImgsHtml}</div>
        <button class="btn btn-sm" style="margin-top:6px" onclick="ceUploadRef('${esc(taskId)}','${esc(subName)}','${esc(charDirName)}')">+ 上传参考图</button>
        <label class="fe-label" style="margin-top:10px">备注下你这次修改点方便记忆回溯（可选）</label>
        <input id="_ce-note" class="fe-input" type="text" placeholder="简要记录本次修改点…">
      </div>
      <div class="fe-footer">
        <button class="btn" onclick="ceClose()">取消</button>
        <button class="btn btn-primary" id="_ce-submit-btn" onclick="ceSubmit('${esc(taskId)}','${esc(subName)}','${esc(charDirName)}')">生成新肖像</button>
      </div>
    </div>`;
  overlay.addEventListener('click', e => { if (e.target === overlay) ceClose(); });
  document.body.appendChild(overlay);
}

function ceClose() {
  const el = document.getElementById('_ce-overlay');
  if (el) el.remove();
  window._ceCurrentRefs = null;
  window._ceDialogCtx = null;
}

function ceRemoveRef(idx) {
  if (!window._ceCurrentRefs) return;
  window._ceCurrentRefs.splice(idx, 1);
  _ceRefreshRefGrid();
}

function _ceRefreshRefGrid() {
  const grid = document.getElementById('_ce-ref-grid');
  const countEl = document.getElementById('_ce-ref-count');
  if (!grid || !window._ceCurrentRefs) return;
  if (countEl) countEl.textContent = window._ceCurrentRefs.length;
  const _refSrc = (p) => (typeof p === 'string' && p.startsWith('http')) ? p : `/media/${esc(p)}`;
  grid.innerHTML = window._ceCurrentRefs.map((r, i) => {
    const imgPath = r[0] || '';
    const caption = r[1] || `Ref ${i}`;
    return `<div class="fe-ref-item" data-idx="${i}">
      <img src="${_refSrc(imgPath)}" onclick="event.stopPropagation();openImg(this.src)" title="${esc(caption)}">
      <div class="fe-ref-caption">${esc(caption)}</div>
      <div class="fe-ref-actions">
        <button class="btn btn-sm fe-ref-remove" onclick="event.stopPropagation();ceRemoveRef(${i})">移除</button>
      </div>
    </div>`;
  }).join('');
}

function ceUploadRef(taskId, subName, charDirName) {
  const inp = document.createElement('input');
  inp.type = 'file'; inp.accept = 'image/*';
  inp.onchange = async () => {
    if (!inp.files.length) return;
    const fd = new FormData();
    fd.append('file', inp.files[0]);
    try {
      const res = await fetch(`/api/tasks/${taskId}/subtasks/${encodeURIComponent(subName)}/upload-character-reference?char_dir_name=${encodeURIComponent(charDirName)}`, {
        method: 'POST', body: fd,
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || '上传失败');
      if (data.path) {
        if (!window._ceCurrentRefs) window._ceCurrentRefs = [];
        window._ceCurrentRefs.push([data.path, '用户上传']);
        _ceRefreshRefGrid();
        toast('参考图上传成功', 'success');
      }
    } catch (e) { toast('上传失败: ' + e.message, 'error'); }
  };
  inp.click();
}

async function ceSubmit(taskId, subName, charDirName) {
  const prompt = document.getElementById('_ce-prompt')?.value?.trim();
  if (!prompt) { toast('请填写 prompt', 'error'); return; }
  const note = document.getElementById('_ce-note')?.value?.trim() || '';
  const refs = (window._ceCurrentRefs || []).map(r => r[0].replace(/\?_v=\d+$/, ''));

  const btn = document.getElementById('_ce-submit-btn');
  if (btn) { btn.disabled = true; btn.textContent = '提交中...'; }

  try {
    const res = await api(`/api/tasks/${taskId}/subtasks/${encodeURIComponent(subName)}/edit-character-portrait`, {
      method: 'POST',
      body: JSON.stringify({
        char_dir_name: charDirName,
        text_prompt: prompt,
        reference_image_paths: refs,
        style: '',
        edit_note: note,
      }),
    });
    if (res.status === 'generating') {
      toast('角色肖像编辑已提交', 'success');
      ceClose();
      delete state.subArtifactCache[subName];
      await reloadSubtaskArtifacts(taskId, subName);
      _startCharEditPoll(taskId, subName, charDirName, res.version);
    } else {
      toast(res.message || '提交成功', 'success');
      ceClose();
      delete state.subArtifactCache[subName];
      await reloadSubtaskArtifacts(taskId, subName);
    }
  } catch (e) {
    toast('编辑提交失败: ' + e.message, 'error');
    if (btn) { btn.disabled = false; btn.textContent = '生成新肖像'; }
  }
}

// ── Character Edit History Panel ──

function renderCharEditHistoryPanel(editHistory, charDirName, taskId, subName, ctx, appliedVersions) {
  if (!editHistory || !editHistory.length) return '';
  const entries = editHistory.filter(e => e.edit_target === 'portrait_group');
  if (!entries.length) return '';

  const isAuto = ctx && ctx.isAutoJudger;
  if (isAuto) return '';

  const currentVersion = (appliedVersions && appliedVersions['portrait_group'] !== undefined)
    ? appliedVersions['portrait_group'] : null;

  const panelId = `ceh-${charDirName.replace(/[^a-zA-Z0-9_]/g, '_')}-${Math.random().toString(36).slice(2, 6)}`;
  const viewLabels = { front: '正面', side: '侧面', back: '背面' };

  let html = `<div class="eh-panel" style="margin-top:10px">
    <div class="eh-header" onclick="togglePanel('${panelId}',this)">
      <span style="display:inline-block;width:3px;height:14px;background:var(--purple);border-radius:2px"></span>
      肖像编辑历史 (${entries.length} 个版本)
      <span id="${panelId}-caret" style="font-size:10px;color:var(--text-2);margin-left:4px">▾</span>
    </div>
    <div id="${panelId}" class="eh-entries">`;

  for (let _ci = 0; _ci < entries.length; _ci++) {
    const entry = entries[_ci];
    const isLatest = _ci === entries.length - 1;
    const isOriginal = entry.type === 'original';
    const isGenerating = entry.status === 'generating';
    const isFailed = entry.status === 'failed';
    const typeLabel = isGenerating ? '⏳ 生成中' : isFailed ? '❌ 失败' : isOriginal ? '原始' : '编辑';
    const ts = entry.timestamp ? entry.timestamp.replace('T', ' ') : '';
    const results = entry.result_paths || [];
    const note = entry.edit_note || '';
    const isApplied = currentVersion !== null && entry.version === currentVersion;

    let statusHtml = '';
    if (isGenerating) {
      statusHtml = `<div class="eh-generating-hint"><div class="spinner-sm"></div> 版本更新中…</div>`;
    } else if (isFailed) {
      statusHtml = `<div class="eh-failed-hint">生成失败${entry.error ? ': ' + esc(entry.error).slice(0, 100) : ''}</div>`;
    }

    let actionHtml = '';
    if (isGenerating) {
      actionHtml = '<span class="eh-applied" style="color:var(--yellow)">⏳ 生成中…</span>';
    } else if (isFailed) {
      actionHtml = '<span class="eh-applied" style="color:var(--red)">已失败</span>';
    } else if (isApplied) {
      actionHtml = '<span class="eh-applied">当前 ✓</span>';
    } else if (!state.viewOnly) {
      actionHtml = `<button class="btn btn-sm" onclick="event.stopPropagation();ceRestore('${esc(taskId)}','${esc(subName)}','${esc(charDirName)}',${entry.version})">恢复此版本</button>`;
    }

    const detailId = `${panelId}-detail-v${entry.version}`;
    const autoExpand = isLatest && !isOriginal;

    let thumbsHtml = '';
    if (!isGenerating && !isFailed && results.length) {
      thumbsHtml = results.filter(Boolean).map((p, i) =>
        `<img src="/media/${esc(p)}" style="max-height:48px;border-radius:3px;border:1px solid var(--border);cursor:pointer" onclick="event.stopPropagation();openImg('/media/${esc(p)}')" title="${['正面','侧面','背面'][i] || ''}">`
      ).join(' ');
    }

    let detailInner = '';
    if (entry.text_prompt) {
      detailInner += `<div class="ehd-section">
        <div class="ehd-label">正面 Prompt</div>
        <div class="ehd-text">${esc(entry.text_prompt)}</div>
      </div>`;
    }
    if (entry.style) {
      detailInner += `<div class="ehd-section">
        <div class="ehd-label">风格</div>
        <div class="ehd-text">${esc(entry.style)}</div>
      </div>`;
    }

    const refImgs = entry.reference_images || [];
    if (refImgs.length) {
      detailInner += `<div class="ehd-section">
        <div class="ehd-label">参考图片 (${refImgs.length})</div>
        <div class="ehd-gallery">${refImgs.map((r, i) => {
          const p = r[0] || ''; const c = r[1] || 'Ref ' + i;
          return `<div class="ehd-thumb"><img src="/media/${esc(p)}" onclick="event.stopPropagation();openImg(this.src)"><div class="ehd-cap">${esc(c)}</div></div>`;
        }).join('')}</div>
      </div>`;
    }

    if (results.length && !isGenerating && !isFailed) {
      detailInner += `<div class="ehd-section">
        <div class="ehd-label">生成结果</div>
        <div class="ehd-gallery">${results.map((p, i) => {
          if (!p) return '';
          const vl = viewLabels[['front','side','back'][i]] || '';
          return `<div class="ehd-result"><img src="/media/${esc(p)}" onclick="event.stopPropagation();openImg('/media/${esc(p)}')"><div class="ehd-cap">${vl}</div></div>`;
        }).join('')}</div>
      </div>`;
    }

    if (note) {
      detailInner += `<div class="ehd-section">
        <div class="ehd-label">编辑说明</div>
        <div class="ehd-text" style="font-style:italic">${esc(note)}</div>
      </div>`;
    }

    html += `<div class="eh-entry${isApplied ? ' eh-active' : ''}${isGenerating ? ' eh-generating' : ''}${isFailed ? ' eh-failed' : ''}${autoExpand ? ' eh-entry-latest' : ''}">
      <div class="eh-entry-header" onclick="toggleEhDetail('${detailId}',this)" style="cursor:pointer" title="点击查看完整输入输出">
        <span class="eh-version">v${entry.version}</span>
        <span class="eh-type">${typeLabel}</span>
        <span class="eh-ts">${esc(ts)}</span>
        ${!isGenerating && detailInner ? `<span class="eh-detail-toggle" data-detail-id="${detailId}">${autoExpand ? '📋 收起' : '📋 详情'}</span>` : ''}
        ${actionHtml}
      </div>
      ${statusHtml}
      ${thumbsHtml ? `<div class="eh-results">${thumbsHtml}</div>` : ''}
      ${detailInner ? `<div class="eh-detail${autoExpand ? ' open' : ''}" id="${detailId}">${detailInner}</div>` : ''}
    </div>`;
  }

  html += `</div></div>`;
  return html;
}

async function ceRestore(taskId, subName, charDirName, version) {
  if (_guardViewOnly()) return;
  if (!confirm(`确定恢复角色肖像到 v${version}？`)) return;
  try {
    const res = await api(`/api/tasks/${taskId}/subtasks/${encodeURIComponent(subName)}/restore-character-portrait`, {
      method: 'POST',
      body: JSON.stringify({ char_dir_name: charDirName, version }),
    });
    toast(res.message || '已恢复', 'success');
    delete state.subArtifactCache[subName];
    await reloadSubtaskArtifacts(taskId, subName);
    refreshSubtaskProgress(taskId);
  } catch (e) { toast('恢复失败: ' + e.message, 'error'); }
}

function _startCharEditPoll(taskId, subName, charDirName, version) {
  if (!window._editPolls) window._editPolls = {};
  const key = `${subName}_char_${charDirName}`;
  if (window._editPolls[key]) clearInterval(window._editPolls[key]);

  const pollFn = async () => {
    try {
      const res = await api(`/api/tasks/${taskId}/subtasks/${encodeURIComponent(subName)}/character-portrait-edit-status?char_dir_name=${encodeURIComponent(charDirName)}`);
      const mine = (res.active || []).find(j => j.version === version);
      if (mine && mine.status === 'generating') return;

      clearInterval(window._editPolls[key]);
      delete window._editPolls[key];

      if (mine && mine.status === 'failed') {
        toast(`角色肖像编辑失败: ${mine.error || '未知错误'}`, 'error');
      } else {
        toast('角色肖像编辑完成 ✓', 'success');
      }
      delete state.subArtifactCache[subName];
      await reloadSubtaskArtifacts(taskId, subName);
      refreshSubtaskProgress(taskId);
    } catch (_) {}
  };

  window._editPolls[key] = setInterval(pollFn, 3000);
}
