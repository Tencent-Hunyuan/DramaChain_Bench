"""Access control for the DramaChain Agent web UI: Host allowlist and password gate.

Host 白名单：默认只接受 Host 为 localhost / 127.0.0.1 / ::1 的请求（防 DNS rebinding）；
DRAMACHAIN_AGENT_ALLOWED_HOSTS（逗号分隔）追加允许的主机名，值为 * 时不检查。
设置 DRAMACHAIN_AGENT_WEB_PASSWORD 后启用单密码登录；未设置时不启用（仅建议在本机使用）。
登录态通过一个 HMAC 签名的 cookie 维持，有效期 12 小时。
"""

import hashlib
import hmac
import json
import os
import re
import time
from typing import Iterable
from urllib.parse import urlsplit

from starlette.datastructures import Headers
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse

# ── 配置 ────────────────────────────────────────────────────────────
PASSWORD = os.environ.get("DRAMACHAIN_AGENT_WEB_PASSWORD", "")
AUTH_ENABLED = bool(PASSWORD)
COOKIE_NAME = "dramachain_agent_auth"
SESSION_TTL = 12 * 60 * 60  # 12 小时（秒）

# 签名密钥：由密码派生 + 固定盐，保证密码变更后旧 cookie 立即失效。
_SECRET = hashlib.sha256(("dramachain-agent::" + PASSWORD).encode("utf-8")).digest()

# 无需登录即可访问的路径（登录页 + 登录/登出接口）。
_PUBLIC_PATHS = {"/login", "/api/login", "/api/logout", "/favicon.ico"}

DEFAULT_ALLOWED_HOSTS = ("localhost", "127.0.0.1", "::1")


# ── Host 白名单 ─────────────────────────────────────────────────────

def _normalize_host(name: str) -> str:
    name = name.strip().lower()
    if name.startswith("[") and name.endswith("]"):
        name = name[1:-1]
    return name.rstrip(".")


def _request_host(header: str) -> str | None:
    """Host header → host name (lower case, without port / IPv6 brackets); None if malformed."""
    header = (header or "").strip()
    if header.startswith("["):
        end = header.find("]")
        port = header[end + 1:] if end > 0 else ""
        if end < 0 or (port and not (port.startswith(":") and port[1:].isdigit())):
            return None
        return _normalize_host(header[1:end]) or None
    name, sep, port = header.rpartition(":")
    if sep:
        if ":" in name or not port.isdigit():
            return None
        header = name
    return _normalize_host(header) or None


def allowed_hosts(extra: Iterable[str] = ()) -> list[str] | None:
    """Host names the app answers to: the loopback names, ``DRAMACHAIN_AGENT_ALLOWED_HOSTS`` and
    ``extra``. ``None`` means any host (``*`` in the variable or in ``extra``)."""
    configured = os.environ.get("DRAMACHAIN_AGENT_ALLOWED_HOSTS", "").split(",")
    names = [_normalize_host(h) for h in (*DEFAULT_ALLOWED_HOSTS, *configured, *extra) if h.strip()]
    return None if "*" in names else list(dict.fromkeys(names))


class HostAllowlistMiddleware:
    """Rejects requests whose Host header is not an allowed host name (``*.example.com`` matches subdomains)."""

    def __init__(self, app, hosts: list[str] | None):
        self.app = app
        self.hosts = hosts

    def _allowed(self, host: str | None) -> bool:
        if host is None:
            return False
        return any(host == p or (p.startswith("*.") and host.endswith(p[1:])) for p in self.hosts)

    async def __call__(self, scope, receive, send):
        if self.hosts is None or scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        if self._allowed(_request_host(Headers(scope=scope).get("host", ""))):
            await self.app(scope, receive, send)
        elif scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
        else:
            response = PlainTextResponse(
                "Invalid host header. Set DRAMACHAIN_AGENT_ALLOWED_HOSTS to accept this host name.",
                status_code=400,
            )
            await response(scope, receive, send)


# ── 密码 ────────────────────────────────────────────────────────────

def check_password(candidate) -> bool:
    """Constant-time comparison with the configured password."""
    if not isinstance(candidate, str):
        return False
    return hmac.compare_digest(candidate.encode("utf-8"), PASSWORD.encode("utf-8"))


def _sign(payload: str) -> str:
    return hmac.new(_SECRET, payload.encode("utf-8"), hashlib.sha256).hexdigest()


def make_token() -> str:
    """生成一个含过期时间戳的签名 token。"""
    expiry = int(time.time()) + SESSION_TTL
    payload = str(expiry)
    return f"{payload}.{_sign(payload)}"


def verify_token(token: str) -> bool:
    if not token or "." not in token:
        return False
    payload, _, sig = token.rpartition(".")
    if not hmac.compare_digest(sig, _sign(payload)):
        return False
    try:
        expiry = int(payload)
    except ValueError:
        return False
    return time.time() < expiry


# ── 登录页 HTML（自包含，无外部依赖，避免静态资源被拦截） ─────────────
_LOGIN_PAGE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>登录 · DramaChain Agent</title>
<link rel="icon" href="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'><text y='.9em' font-size='90'>🔒</text></svg>">
<style>
  * { box-sizing: border-box; }
  body { margin:0; min-height:100vh; display:flex; align-items:center; justify-content:center;
         font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,'PingFang SC','Microsoft YaHei',sans-serif;
         background:linear-gradient(135deg,#1a1a2e 0%,#16213e 60%,#0f3460 100%); color:#e8e8f0; }
  .card { width:min(92vw,380px); background:rgba(255,255,255,.06); border:1px solid rgba(255,255,255,.12);
          border-radius:16px; padding:36px 32px; backdrop-filter:blur(12px);
          box-shadow:0 20px 60px rgba(0,0,0,.4); }
  .logo { font-size:26px; font-weight:700; text-align:center; margin-bottom:6px; color:#fff; }
  .sub { text-align:center; font-size:13px; color:rgba(255,255,255,.5); margin-bottom:28px; }
  label { display:block; font-size:13px; color:rgba(255,255,255,.7); margin-bottom:8px; }
  input { width:100%; padding:12px 14px; border-radius:10px; border:1px solid rgba(255,255,255,.15);
          background:rgba(0,0,0,.25); color:#fff; font-size:15px; outline:none; transition:border .2s; }
  input:focus { border-color:#4f8cff; }
  button { width:100%; margin-top:20px; padding:12px; border:none; border-radius:10px; cursor:pointer;
           background:linear-gradient(135deg,#4f8cff,#3a6fd8); color:#fff; font-size:15px; font-weight:600;
           transition:opacity .2s; }
  button:hover { opacity:.9; }
  button:disabled { opacity:.5; cursor:not-allowed; }
  .err { margin-top:14px; min-height:18px; font-size:13px; color:#ff6b6b; text-align:center; }
</style>
</head>
<body>
  <form class="card" id="f" onsubmit="return doLogin(event)">
    <div class="logo">🎬 DramaChain Agent</div>
    <div class="sub">请输入访问密码</div>
    <label for="pw">密码</label>
    <input type="password" id="pw" autocomplete="current-password" autofocus>
    <button type="submit" id="btn">登 录</button>
    <div class="err" id="err"></div>
  </form>
<script>
async function doLogin(e){
  e.preventDefault();
  var pw=document.getElementById('pw').value;
  var btn=document.getElementById('btn'), err=document.getElementById('err');
  err.textContent=''; btn.disabled=true; btn.textContent='登录中…';
  try{
    var r=await fetch('/api/login',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({password:pw})});
    if(r.ok){
      var next=__NEXT_PATH__;
      if(typeof next!=='string'||next.charAt(0)!=='/'||next.charAt(1)==='/'||next.charAt(1)==='\\\\')next='/';
      location.href=next;
    }else{
      err.textContent='密码错误，请重试';
      btn.disabled=false; btn.textContent='登 录';
    }
  }catch(_){
    err.textContent='网络错误，请重试';
    btn.disabled=false; btn.textContent='登 录';
  }
  return false;
}
</script>
</body>
</html>
"""


_UNSAFE_NEXT_CHARS = re.compile(r"[\x00-\x1f\x7f\\]")


def safe_next_path(raw) -> str:
    """Post-login redirect target: a same-origin path starting with a single ``/``; anything
    else (``//host``, ``/\\host``, a scheme, control characters) becomes ``/``."""
    if (not isinstance(raw, str) or not raw.startswith("/") or raw.startswith("//")
            or _UNSAFE_NEXT_CHARS.search(raw)):
        return "/"
    parts = urlsplit(raw)
    if parts.scheme or parts.netloc:
        return "/"
    return raw


def login_page(next_path: str | None = None) -> HTMLResponse:
    target = json.dumps(safe_next_path(next_path))
    target = target.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    return HTMLResponse(_LOGIN_PAGE.replace("__NEXT_PATH__", target), headers={"Cache-Control": "no-store"})


class AuthMiddleware(BaseHTTPMiddleware):
    """拦截所有请求，未登录则跳转登录页（页面）或返回 401（接口）。"""

    async def dispatch(self, request: Request, call_next):
        if not AUTH_ENABLED:
            return await call_next(request)

        path = request.url.path

        if path in _PUBLIC_PATHS:
            return await call_next(request)

        token = request.cookies.get(COOKIE_NAME, "")
        if verify_token(token):
            return await call_next(request)

        # 未登录：区分「页面导航」与「接口/资源」两类响应。
        accept = request.headers.get("accept", "")
        is_page = request.method == "GET" and "text/html" in accept
        if is_page:
            nxt = request.url.path
            if request.url.query:
                nxt += "?" + request.url.query
            from urllib.parse import quote
            return RedirectResponse(url=f"/login?next={quote(nxt, safe='')}", status_code=302)
        return JSONResponse({"detail": "未登录或登录已过期"}, status_code=401)
