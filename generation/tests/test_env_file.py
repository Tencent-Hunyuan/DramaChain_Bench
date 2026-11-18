"""load_project_dotenv: override=False, inline-comment strip, missing file is a no-op."""

import os

from dramachain_agent.utils.env_file import _load_env_fallback, load_project_dotenv


def test_loads_when_unset(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    env_path = tmp_path / ".env"
    env_path.write_text("OPENAI_API_KEY=sk-test\n", encoding="utf-8")
    load_project_dotenv(str(env_path))
    assert os.environ["OPENAI_API_KEY"] == "sk-test"


def test_does_not_override_existing(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "already-set")
    env_path = tmp_path / ".env"
    env_path.write_text("OPENAI_API_KEY=from-file\n", encoding="utf-8")
    load_project_dotenv(str(env_path))
    assert os.environ["OPENAI_API_KEY"] == "already-set"


def test_strips_inline_comment(tmp_path, monkeypatch):
    monkeypatch.delenv("DEMO_KEY", raising=False)
    env_path = tmp_path / ".env"
    env_path.write_text("DEMO_KEY=value # comment\n", encoding="utf-8")
    load_project_dotenv(str(env_path))
    assert os.environ["DEMO_KEY"] == "value"

    monkeypatch.delenv("DEMO_KEY", raising=False)
    _load_env_fallback(str(env_path), override=False)
    assert os.environ["DEMO_KEY"] == "value"


def test_missing_file_is_noop(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    load_project_dotenv(str(tmp_path / "no-such.env"))
    assert "OPENAI_API_KEY" not in os.environ
