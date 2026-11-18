"""load_project_dotenv：python-dotenv 与内置解析对注释、引号、重复键的处理一致（空值后跟注释视为空）。"""
import os
import sys

import pytest

from dramachain_agent.utils import env_file

CONTENT = (
    "EMPTY_WITH_COMMENT= # comment\n"
    "EMPTY_HASH=#comment\n"
    "VALUE_WITH_COMMENT=value # comment\n"
    "HASH_INSIDE=abc#123\n"
    'QUOTED_HASH="# kept"\n'
    "QUOTED_THEN_COMMENT='v' # c\n"
    "export EXPORTED=1\n"
    "# COMMENTED_OUT=1\n"
    "DUP= # first\n"
    "DUP=second\n"
    "DUP2=first\n"
    "DUP2= # empty again\n"
)
EXPECTED = {
    "EMPTY_WITH_COMMENT": "",
    "EMPTY_HASH": "",
    "VALUE_WITH_COMMENT": "value",
    "HASH_INSIDE": "abc#123",
    "QUOTED_HASH": "# kept",
    "QUOTED_THEN_COMMENT": "v",
    "EXPORTED": "1",
    "DUP": "second",
    "DUP2": "",
}


def _fallback(monkeypatch):
    monkeypatch.setitem(sys.modules, "dotenv", None)   # `from dotenv import ...` raises ImportError


def _python_dotenv(monkeypatch):
    pytest.importorskip("dotenv")


@pytest.fixture(params=[_python_dotenv, _fallback], ids=["python-dotenv", "fallback"])
def parser(request, monkeypatch):
    request.param(monkeypatch)
    for key in (*EXPECTED, "COMMENTED_OUT"):
        monkeypatch.delenv(key, raising=False)


def _loaded():
    return {key: os.environ.get(key) for key in EXPECTED}


def test_both_parsers_agree(tmp_path, parser):
    path = tmp_path / ".env"
    path.write_text(CONTENT, encoding="utf-8")
    env_file.load_project_dotenv(str(path))
    assert _loaded() == EXPECTED
    assert "COMMENTED_OUT" not in os.environ


def test_existing_values_win_unless_override(tmp_path, parser, monkeypatch):
    path = tmp_path / ".env"
    path.write_text(CONTENT, encoding="utf-8")
    monkeypatch.setenv("EMPTY_WITH_COMMENT", "preset")
    monkeypatch.setenv("VALUE_WITH_COMMENT", "preset")
    env_file.load_project_dotenv(str(path))
    assert os.environ["EMPTY_WITH_COMMENT"] == "preset" and os.environ["VALUE_WITH_COMMENT"] == "preset"
    env_file.load_project_dotenv(str(path), override=True)
    assert _loaded() == EXPECTED


def test_fallback_loader_matches_expected(tmp_path, monkeypatch):
    for key in EXPECTED:
        monkeypatch.delenv(key, raising=False)
    path = tmp_path / ".env"
    path.write_text(CONTENT, encoding="utf-8")
    env_file._load_env_fallback(str(path))
    assert _loaded() == EXPECTED
