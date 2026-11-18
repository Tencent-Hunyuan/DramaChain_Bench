"""ffmpeg / ffprobe 可执行文件定位（全项目共用一处）。

环境变量 DRAMACHAIN_FFMPEG / DRAMACHAIN_FFPROBE 优先，其次 PATH。
"""
from __future__ import annotations

import os
import shutil
from typing import Optional


def find(name: str, env_key: str) -> Optional[str]:
    """可执行文件路径：环境变量 env_key 优先，其次 PATH；都没有返回 None。"""
    for cand in (os.environ.get(env_key), shutil.which(name)):
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


def require(name: str, env_key: str) -> str:
    """同 find，找不到直接抛错并给安装提示。"""
    path = find(name, env_key)
    if path is None:
        raise RuntimeError(f"{name} not found: install ffmpeg or set {env_key}=/path/to/{name}")
    return path


def ffmpeg_bin() -> str:
    return require("ffmpeg", "DRAMACHAIN_FFMPEG")


def ffprobe_bin() -> str:
    return require("ffprobe", "DRAMACHAIN_FFPROBE")
