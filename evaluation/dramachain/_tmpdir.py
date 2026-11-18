"""项目临时目录与缓存目录。

临时目录放转码视频、放大裁剪等一次性文件；缓存目录放下载的媒体与 data URI 缓存。
DRAMACHAIN_TMPDIR / DRAMACHAIN_CACHE_DIR 可覆盖默认位置。
"""
from __future__ import annotations

import os
import tempfile


def base_dir() -> str:
    return os.environ.get("DRAMACHAIN_TMPDIR") or os.path.join(tempfile.gettempdir(), "dramachain")


def cache_dir() -> str:
    return os.environ.get("DRAMACHAIN_CACHE_DIR") or os.path.join(
        os.path.expanduser("~"), ".cache", "dramachain")


def init() -> str:
    """显式设置了 DRAMACHAIN_TMPDIR 时，把 tempfile 与子进程的临时目录都指过去；否则保持系统默认。"""
    base = os.environ.get("DRAMACHAIN_TMPDIR")
    if not base:
        return tempfile.gettempdir()
    os.makedirs(base, exist_ok=True)
    for k in ("TMPDIR", "TEMP", "TMP"):
        os.environ[k] = base
    tempfile.tempdir = base
    return base
