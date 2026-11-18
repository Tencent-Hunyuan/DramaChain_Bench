"""Media file serving and frontend entry point."""

import os

from fastapi import APIRouter, Body, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

from ..config import WEB_DIR, WORK_DIR, is_within
from .. import auth

router = APIRouter()


@router.get("/login")
async def login_page(request: Request):
    return auth.login_page(request.query_params.get("next"))


@router.post("/api/login")
async def do_login(payload: dict = Body(...)):
    password = (payload or {}).get("password", "")
    if not auth.check_password(password):
        raise HTTPException(401, "密码错误")
    resp = JSONResponse({"ok": True})
    resp.set_cookie(
        key=auth.COOKIE_NAME,
        value=auth.make_token(),
        max_age=auth.SESSION_TTL,
        httponly=True,
        samesite="lax",
        path="/",
    )
    return resp


@router.post("/api/logout")
async def do_logout():
    resp = JSONResponse({"ok": True})
    resp.delete_cookie(key=auth.COOKIE_NAME, path="/")
    return resp


@router.get("/media/{file_path:path}")
async def serve_media(file_path: str):
    full = os.path.join(WORK_DIR, file_path)
    if not is_within(WORK_DIR, full) or not os.path.isfile(full):
        raise HTTPException(404, "文件不存在")
    return FileResponse(full)


@router.get("/")
async def serve_index():
    html_path = os.path.join(WEB_DIR, "index.html")
    if not os.path.exists(html_path):
        raise HTTPException(500, "前端文件不存在，请确认 web/index.html 已创建")
    with open(html_path, "r", encoding="utf-8") as f:
        return HTMLResponse(f.read(), headers={"Cache-Control": "no-store"})
