"""Filesystem anchors.

``AGENT_HOME`` holds ``configs/``, ``examples/``, ``.env`` and the default
``.working_dir/``. It defaults to the directory that contains the
``dramachain_agent`` package (``generation/`` in a source checkout) and can be
overridden with the ``DRAMACHAIN_AGENT_HOME`` environment variable.

Package resources (web static files and the like) are located relative to their
own package, not via these anchors.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

PACKAGE_DIR = Path(os.path.abspath(__file__)).parent
# Directory that has to be on ``sys.path`` for ``import dramachain_agent`` to work
# without installing the package (used by the web subprocess runners).
SOURCE_ROOT = PACKAGE_DIR.parent

_home_override = os.environ.get("DRAMACHAIN_AGENT_HOME", "").strip()
AGENT_HOME = Path(os.path.abspath(os.path.expanduser(_home_override))) if _home_override else SOURCE_ROOT

CONFIGS_DIR = AGENT_HOME / "configs"
COMPONENTS_DIR = CONFIGS_DIR / "components"
STYLES_DIR = CONFIGS_DIR / "styles"
GLOBAL_CONFIG_PATH = CONFIGS_DIR / "global.yaml"
EXAMPLES_DIR = AGENT_HOME / "examples"
BUILTIN_SCRIPT_DATASET = EXAMPLES_DIR / "script_dataset.json"
DOTENV_PATH = AGENT_HOME / ".env"
DEFAULT_WORK_DIR = AGENT_HOME / ".working_dir"


def require_agent_home(command: str) -> None:
    """Exit with status 2 when ``AGENT_HOME`` has no ``configs/`` (typical of a wheel install)."""
    if not CONFIGS_DIR.is_dir():
        print(f"dramachain-agent {command}: no configs/ directory in {AGENT_HOME}; set DRAMACHAIN_AGENT_HOME "
              "to the repository's generation/ directory (configs/, examples/ and .env are read from there), "
              "or install from the source tree in editable mode (pip install -e .)", file=sys.stderr)
        raise SystemExit(2)


def work_dir() -> str:
    """Working directory of the web backend.

    Defaults to ``AGENT_HOME/.working_dir``; the ``DRAMACHAIN_AGENT_WORK_DIR`` env var
    overrides it so multiple web instances can run from the same checkout with
    fully isolated working directories. Relative values are resolved against
    ``AGENT_HOME``. Read at call time, i.e. after ``.env`` has been loaded.
    """
    override = os.environ.get("DRAMACHAIN_AGENT_WORK_DIR", "").strip()
    if override:
        return override if os.path.isabs(override) else os.path.join(str(AGENT_HOME), override)
    return str(DEFAULT_WORK_DIR)


def add_source_root_to_pythonpath(env: dict) -> dict:
    """Prepend ``SOURCE_ROOT`` to ``env["PYTHONPATH"]`` so a child
    ``python -m dramachain_agent ...`` works without installing the package."""
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(SOURCE_ROOT), env.get("PYTHONPATH", "")) if p)
    return env


def resolve_user_path(value: str | None, *, cwd: str | None = None, keep_missing: bool = False) -> str | None:
    """Resolve a relative path given on the command line.

    Tried against the caller's working directory first, then against
    ``AGENT_HOME`` (so ``examples/batch.yaml`` works from anywhere). If neither
    exists, the caller-relative absolute path is returned, or ``value``
    unchanged when ``keep_missing`` is set (for arguments that may also be bare
    names looked up elsewhere, e.g. component YAML file names).
    """
    if not value or os.path.isabs(value):
        return value
    here = os.path.abspath(os.path.join(cwd or os.getcwd(), value))
    if os.path.exists(here):
        return here
    home = os.path.abspath(os.path.join(str(AGENT_HOME), value))
    if os.path.exists(home):
        return home
    return value if keep_missing else here
