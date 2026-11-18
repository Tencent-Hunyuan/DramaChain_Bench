"""
Global configuration loader for DramaChain Agent.

Reads ``configs/global.yaml`` once and exposes its contents via
:func:`get_global_config` (full dict) and :func:`get_storage_config`
(the ``storage`` section, consumed by :mod:`dramachain_agent.utils.object_storage`).
"""

import os
from functools import lru_cache
from typing import Any

import yaml

from dramachain_agent.paths import GLOBAL_CONFIG_PATH

_GLOBAL_CONFIG_PATH = str(GLOBAL_CONFIG_PATH)


@lru_cache(maxsize=1)
def get_global_config() -> dict[str, Any]:
    """Load and cache the global configuration from ``configs/global.yaml``."""
    if not os.path.isfile(_GLOBAL_CONFIG_PATH):
        raise FileNotFoundError(
            f"Global config not found: {_GLOBAL_CONFIG_PATH}. "
            "Please create configs/global.yaml."
        )
    with open(_GLOBAL_CONFIG_PATH, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid global config format in {_GLOBAL_CONFIG_PATH}")
    return data


def get_storage_config() -> dict[str, Any]:
    """Return the ``storage`` section of ``configs/global.yaml`` (empty dict if absent)."""
    storage = get_global_config().get("storage") or {}
    if not isinstance(storage, dict):
        raise ValueError("Invalid 'storage' section in configs/global.yaml")
    return storage
