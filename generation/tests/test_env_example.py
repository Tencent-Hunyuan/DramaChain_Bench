""".env.example 与代码实际读取的环境变量一一对应，复制成 .env 后读到的值都是空值或默认值。"""
import os
import re
from pathlib import Path

import pytest

from dramachain_agent.paths import COMPONENTS_DIR, PACKAGE_DIR
from dramachain_agent.utils import env_file

ENV_EXAMPLE = Path(__file__).resolve().parent.parent / ".env.example"
# 在 .env 加载之前就读取（决定去哪里找 .env），只能在 shell 里设置
SHELL_ONLY = {"DRAMACHAIN_AGENT_HOME"}
# 由 boto3 读取
READ_BY_BOTO3 = {"AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"}
DEFAULTS = {"DRAMACHAIN_AGENT_KEY_ELEMENT_STYLE_AWARE": "0"}

_READ = re.compile(r"""(?:os\.environ\.get|os\.getenv)\(\s*["']([A-Z][A-Z0-9_]*)["']""")
# 变量名常量，如 _STYLE_AWARE_ENV = "..."、default_api_key_env = "..."、api_key_env: str = "..."
_NAME_CONST = re.compile(r"""\b\w*_env\b\s*(?::\s*\w+\s*)?=\s*["']([A-Z][A-Z0-9_]*)["']""", re.IGNORECASE)
_YAML_KEY_ENV = re.compile(r"^\s*api_key_env:\s*([A-Z][A-Z0-9_]*)\s*$", re.MULTILINE)
_SUBPROCESS_ENV = re.compile(r"""\benv\[\s*["']([A-Z][A-Z0-9_]*)["']\s*\]\s*=""")
_DOCUMENTED = re.compile(r"^#?\s*([A-Z][A-Z0-9_]*)=", re.MULTILINE)


def _package_sources():
    return [p.read_text(encoding="utf-8") for p in Path(PACKAGE_DIR).rglob("*.py")]


def _read_by_code():
    names = set()
    for src in _package_sources():
        names |= set(_READ.findall(src)) | set(_NAME_CONST.findall(src))
    for path in Path(COMPONENTS_DIR).rglob("*.yaml"):
        names |= set(_YAML_KEY_ENV.findall(path.read_text(encoding="utf-8")))
    return names


def test_env_example_lists_exactly_the_variables_the_code_reads():
    documented = set(_DOCUMENTED.findall(ENV_EXAMPLE.read_text(encoding="utf-8")))
    read = _read_by_code()
    assert read - SHELL_ONLY <= documented, sorted(read - SHELL_ONLY - documented)
    assert documented - READ_BY_BOTO3 <= read, sorted(documented - READ_BY_BOTO3 - read)
    assert {"S3_KEY_PREFIX", "DRAMACHAIN_AGENT_KEY_ELEMENT_STYLE_AWARE"} <= documented
    assert "OPENROUTER_API_KEY" not in documented


def _loaded_with_fallback(path, names, monkeypatch):
    for name in names:
        monkeypatch.delenv(name, raising=False)
    env_file._load_env_fallback(str(path))
    return {name: os.environ[name] for name in names if name in os.environ}


def test_copied_env_example_loads_blank_values(monkeypatch):
    names = re.findall(r"^([A-Z][A-Z0-9_]*)=", ENV_EXAMPLE.read_text(encoding="utf-8"), re.MULTILINE)
    expected = {name: DEFAULTS.get(name, "") for name in names}
    assert _loaded_with_fallback(ENV_EXAMPLE, names, monkeypatch) == expected
    dotenv = pytest.importorskip("dotenv")
    assert dict(dotenv.dotenv_values(ENV_EXAMPLE)) == expected


def test_env_vars_set_for_subprocesses_are_read():
    read = _read_by_code() | {"PYTHONUNBUFFERED", "PYTHONPATH"}
    written = set()
    for src in _package_sources():
        written |= set(_SUBPROCESS_ENV.findall(src))
    assert written <= read, sorted(written - read)
