"""Load ``AGENT_HOME/.env`` without overriding existing environment variables."""

from __future__ import annotations

import os
import re

from dramachain_agent.paths import DOTENV_PATH

_ASSIGNMENT = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_.-]*)\s*=\s*(.*)$")


def load_project_dotenv(path: str | None = None, *, override: bool = False) -> None:
    """Load ``KEY=VALUE`` pairs from ``path`` (default: ``AGENT_HOME/.env``).

    Existing ``os.environ`` keys are left unchanged unless ``override=True``.
    Missing files are a no-op. In an unquoted value, ``#`` at the start or after
    whitespace begins a comment: ``KEY=value # comment`` stores ``value`` and
    ``KEY= # comment`` stores an empty string; quoted values are kept as written.
    python-dotenv is used when it is installed, otherwise a small built-in parser;
    both follow these rules.
    """
    env_path = path if path is not None else str(DOTENV_PATH)
    if not os.path.isfile(env_path):
        return
    try:
        from dotenv import load_dotenv
    except ImportError:
        _load_env_fallback(env_path, override=override)
        return
    preexisting = set(os.environ)
    load_dotenv(env_path, override=override)
    # python-dotenv keeps "# comment" as the value when nothing precedes the "#".
    for key in _keys_with_comment_value(env_path):
        if override or key not in preexisting:
            os.environ[key] = ""


def _keys_with_comment_value(path: str) -> set[str]:
    """Keys whose last assignment in ``path`` has an unquoted value starting with ``#``."""
    last: dict[str, bool] = {}
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            m = _ASSIGNMENT.match(line)
            if m:
                last[m.group(1)] = m.group(2).startswith("#")
    return {key for key, is_comment in last.items() if is_comment}


def _read_env_fallback(path: str) -> dict[str, str]:
    values: dict[str, str] = {}
    with open(path, "r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            if key.startswith("export "):
                key = key[len("export "):].strip()
            if key:
                values[key] = _unquote_env_value(value.strip())
    return values


def _load_env_fallback(path: str, *, override: bool = False) -> None:
    for key, value in _read_env_fallback(path).items():
        if override or key not in os.environ:
            os.environ[key] = value


def _unquote_env_value(value: str) -> str:
    if value[:1] in ("'", '"'):
        end = value.find(value[0], 1)
        if end > 0:
            return value[1:end]
    if value.startswith("#"):
        return ""
    return re.sub(r"\s+#.*", "", value).rstrip()
