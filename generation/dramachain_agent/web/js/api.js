async function api(path, opts = {}) {
  const res = await fetch(API + path, {
    headers: { 'Content-Type': 'application/json' },
    ...opts,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    // FastAPI 用三种形态返回错误，我们要把每种都收敛成一个可读字符串：
    //   1) detail: "字符串"                          ← HTTPException(status, "..."); 最常见
    //   2) detail: [{loc, msg, type, input?, url?}, ...]  ← 422 RequestValidationError
    //   3) detail: { ... } 或 detail 缺失              ← 自定义 handler / 上游中间件
    // 旧实现是 `throw new Error(err.detail || '请求失败')`，遇到形态 2 时 JS
    // 把 array 强转字符串 → `[object Object],[object Object]`，所有下游
    // `e.message` 都成了那个无用的占位，前端展示成"[object Object]"。
    let msg;
    const detail = err && Object.prototype.hasOwnProperty.call(err, 'detail') ? err.detail : err;
    if (typeof detail === 'string') {
      msg = detail;
    } else if (Array.isArray(detail)) {
      msg = detail.map(d => {
        if (!d || typeof d !== 'object') return String(d);
        const loc = Array.isArray(d.loc) ? d.loc.filter(x => x !== 'body').join('.') : '';
        const m = d.msg || d.message || '';
        return loc ? `${loc}: ${m}` : (m || JSON.stringify(d));
      }).join('; ') || '请求失败';
    } else if (detail && typeof detail === 'object') {
      // 单 object — 尝试摘出常用字段，否则 stringify 一下
      msg = detail.msg || detail.message || detail.error || JSON.stringify(detail);
    } else {
      msg = res.statusText || '请求失败';
    }
    msg = `${msg} (HTTP ${res.status})`;
    throw new Error(msg);
  }
  return res.json();
}
