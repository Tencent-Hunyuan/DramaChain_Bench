"""Authoritative readers for a task/subtask's ``style`` and ``language``.

Background
----------
Across the pipeline these two values are persisted as **plain-text sidecar
files** in the (sub)task working directory:

    <working_dir>/style.txt
    <working_dir>/language.txt

They are written by every runner (``batch.py``,
``shared_batch.py``, ``web/routes/subtasks.py``) right next to
``script.txt`` / ``user_requirement.txt``. They are **NOT** stored inside
``.temp_config.yaml`` — that file only carries model / advanced-mode config.

Historically several inheritance / reuse / inventory code paths tried to read
``style`` / ``language`` from ``.temp_config.yaml`` (``cfg.get("language")``),
which is always absent, so the value silently came back empty. For multi-episode
inheritance this meant the new episode lost the source episode's dialogue
language (empty ⇒ "follow the original script language"), e.g. an English ep1
producing a Chinese ep2.

These helpers centralize the correct resolution: read the ``.txt`` sidecar
first (authoritative), and only fall back to ``.temp_config.yaml`` for ancient
tasks that might have stashed the value there.
"""

from __future__ import annotations

import os
from typing import Optional


def _read_text_file(path: str) -> Optional[str]:
    try:
        if os.path.isfile(path):
            with open(path, "r", encoding="utf-8") as f:
                return f.read().strip()
    except OSError:
        return None
    return None


def _read_from_temp_config(working_dir: str, *keys: str) -> Optional[str]:
    """Best-effort fallback: pull the first present key from ``.temp_config.yaml``.

    Returns ``None`` when the file/keys are absent or unreadable.
    """
    cfg_path = os.path.join(working_dir, ".temp_config.yaml")
    if not os.path.isfile(cfg_path):
        return None
    try:
        import yaml

        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
    except Exception:
        return None
    if not isinstance(cfg, dict):
        return None
    for key in keys:
        if key in cfg:
            val = cfg.get(key)
            return "" if val is None else str(val)
    return None


def read_task_style(working_dir: str) -> Optional[str]:
    """Resolve a (sub)task's visual style.

    Order: ``style.txt`` → ``.temp_config.yaml`` (``style`` / ``visual_style``).
    Returns ``None`` only when no source carries the value at all (caller should
    then keep its own default / request value).
    """
    txt = _read_text_file(os.path.join(working_dir, "style.txt"))
    if txt is not None:
        return txt
    return _read_from_temp_config(working_dir, "style", "visual_style")


def read_task_language(working_dir: str) -> Optional[str]:
    """Resolve a (sub)task's target dialogue language.

    Order: ``language.txt`` → ``.temp_config.yaml`` (``language``).

    An empty string is a **meaningful** value ("follow the original script
    language") and is returned as ``""``. ``None`` means the value was not
    persisted anywhere (caller keeps its own default / request value).
    """
    txt = _read_text_file(os.path.join(working_dir, "language.txt"))
    if txt is not None:
        return txt
    return _read_from_temp_config(working_dir, "language")
