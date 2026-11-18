"""命令行入口：安装提示、AGENT_HOME 检查、缺文件 / 缺 API key 的报错、import 无副作用。不调用任何模型 API。"""
import asyncio
import importlib.util
import os
import shutil
import subprocess
import sys

import pytest

from dramachain_agent import batch, cli, shared_batch
from dramachain_agent.paths import add_source_root_to_pythonpath
from dramachain_agent.utils.exceptions import NonRetryableRequestError

GENERATION_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEB_HINT = ('dramachain-agent web needs the optional web dependencies; from the generation/ directory run: '
            'uv sync --extra web  (or: pip install -e ".[web]")')


def _run(args, env, cwd):
    # the timeout turns "web started serving instead of exiting" into a failure rather than a hang
    return subprocess.run([sys.executable, "-m", "dramachain_agent", *args], cwd=cwd, env=env,
                          capture_output=True, text=True, timeout=120)


def _env(**overrides):
    env = add_source_root_to_pythonpath(dict(os.environ))
    env.update(overrides)
    return env


def test_web_without_extra_prints_the_install_hint(monkeypatch, capsys):
    monkeypatch.setattr(cli, "_missing", lambda modules: list(modules))
    assert cli.main(["web", "--port", "9000"]) == 1
    assert capsys.readouterr().err.strip().splitlines() == [WEB_HINT]


# ───────────────────────── AGENT_HOME without configs/ ─────────────────────────

@pytest.mark.parametrize("args", [
    ["batch", "--llm", "gpt_5_5.yaml", "--image", "gpt_image_2.yaml", "--video", "veo_3_1.yaml"],
    ["shared", "--config", "cfg.yaml"],
    ["web"],
], ids=["batch", "shared", "web"])
def test_commands_exit_2_when_agent_home_has_no_configs(tmp_path, args):
    if args[0] == "web" and any(importlib.util.find_spec(m) is None for m in ("fastapi", "uvicorn")):
        pytest.skip("web extra not installed")
    proc = _run(args, _env(DRAMACHAIN_AGENT_HOME=str(tmp_path)), tmp_path)
    err = proc.stderr.strip().splitlines()
    assert proc.returncode == 2, proc.stdout + proc.stderr
    assert len(err) == 1 and "configs/" in err[0] and "DRAMACHAIN_AGENT_HOME" in err[0]
    assert not (tmp_path / ".working_dir").exists()


def test_help_and_export_work_without_configs(tmp_path):
    env = _env(DRAMACHAIN_AGENT_HOME=str(tmp_path))
    for args in (["batch", "--help"], ["shared", "--help"], ["export", "--help"]):
        assert _run(args, env, tmp_path).returncode == 0, args
    (tmp_path / "runs").mkdir()
    proc = _run(["export", "--runs", "runs", "--out", "out.jsonl"], env, tmp_path)
    assert proc.returncode == 1 and "configs/" not in proc.stderr


# ───────────────────────── missing files → one line, exit 2 ─────────────────────────

def _main_exit(module, argv, capsys):
    with pytest.raises(SystemExit) as exc:
        asyncio.run(module.main(argv))
    err = [line for line in capsys.readouterr().err.splitlines() if line.strip()]
    return exc.value.code, err


@pytest.mark.parametrize("module, argv, message", [
    (batch, ["--batch-config", "missing.yaml"], "批量配置文件不存在"),
    (batch, ["--llm", "gpt_5_5.yaml", "--image", "gpt_image_2.yaml", "--video", "veo_3_1.yaml",
             "--task-name", "t", "--script-dataset", "missing.json"], "剧本集不存在"),
    (batch, ["--batch-config", "no_dataset.yaml"], "剧本集不存在"),
    (batch, ["--resume", "missing_dir"], "续跑目录不存在"),
    (shared_batch, ["--config", "missing.yaml"], "配置文件不存在"),
    (shared_batch, ["--config", "no_dataset.yaml"], "剧本集不存在"),
    (shared_batch, ["--resume", "missing_dir"], "续跑目录不存在"),
], ids=["batch-config", "batch-dataset", "batch-config-dataset", "batch-resume",
        "shared-config", "shared-config-dataset", "shared-resume"])
def test_missing_inputs_exit_2_with_one_line(tmp_path, monkeypatch, capsys, module, argv, message):
    (tmp_path / "no_dataset.yaml").write_text(
        "task_name: t\nllm: [gpt_5_5.yaml]\nimage: [gpt_image_2.yaml]\nvideo: [veo_3_1.yaml]\n"
        "script_dataset: nowhere/missing.json\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    code, err = _main_exit(module, argv, capsys)
    assert code == 2 and len(err) == 1 and message in err[0], err


# ───────────────────────── missing API key ─────────────────────────

def test_missing_api_key_message():
    assert batch.missing_api_key_message(ValueError("boom")) is None
    msg = batch.missing_api_key_message(
        RuntimeError("Missing API key for provider 'openai': set environment variable OPENAI_API_KEY"))
    assert msg.startswith("Missing API key") and ".env" in msg
    wrapped = RuntimeError("init failed")
    wrapped.__cause__ = NonRetryableRequestError("环境变量 GEMINI_API_KEY 未设置，无法调用 Gemini API")
    assert "GEMINI_API_KEY" in batch.missing_api_key_message(wrapped)


def _one_combo_args(tmp_path, *videos):
    return ["--llm", "gpt_5_5.yaml", "--image", "gpt_image_2.yaml", "--video", *videos, "--task-name", "t",
            "--script-dataset", "examples/script_dataset.json", "--script-ids", "sample_001",
            "--batch-dir", str(tmp_path / "b"), "--no-report"]


@pytest.mark.parametrize("module, videos", [
    (batch, ("veo_3_1.yaml",)),
    (shared_batch, ("veo_3_1.yaml", "seedance_2_5.yaml")),   # LLM + image fixed: fails in the shared stage
], ids=["batch", "shared"])
def test_missing_api_key_is_one_line_without_traceback(tmp_path, monkeypatch, capsys, module, videos):
    from dramachain_agent.utils import env_file

    monkeypatch.setattr(env_file, "load_project_dotenv", lambda *a, **k: None)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    asyncio.run(module.main(_one_combo_args(tmp_path, *videos)))
    out = capsys.readouterr()
    text = out.out + out.err
    lines = [line for line in text.splitlines() if "Missing API key" in line]
    assert lines and all("OPENAI_API_KEY" in line and ".env" in line for line in lines)
    assert "Traceback" not in text


# ───────────────────────── import has no side effects ─────────────────────────

def test_importing_the_batch_runners_changes_no_global_state(tmp_path):
    home = tmp_path / "home"
    shutil.copytree(os.path.join(GENERATION_DIR, "configs"), home / "configs")
    (home / ".env").write_text("DCB_IMPORT_SENTINEL=1\n", encoding="utf-8")
    code = (
        "import logging, os, sys\n"
        "noisy = ('openai', 'httpx', 'httpcore', 'urllib3', 'aiohttp')\n"
        "def snap():\n"
        "    return (dict(os.environ), sys.stdout, sys.stderr, os.getcwd(),\n"
        "            [logging.getLogger(n).level for n in noisy], list(logging.getLogger().handlers))\n"
        "before = snap()\n"
        "import dramachain_agent.batch, dramachain_agent.shared_batch\n"
        "assert snap() == before, 'import changed global state'\n"
        "dramachain_agent.batch.setup_process()\n"
        "assert os.environ.get('DCB_IMPORT_SENTINEL') == '1'\n"
        "assert type(sys.stdout).__name__ == '_TeeStream' and logging.getLogger('httpx').level == logging.WARNING\n"
        "print('ok')\n"
    )
    env = _env(DRAMACHAIN_AGENT_HOME=str(home))
    env.pop("DCB_IMPORT_SENTINEL", None)
    proc = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env, capture_output=True, text=True,
                          timeout=120)
    assert proc.returncode == 0 and proc.stdout.strip() == "ok", proc.stdout + proc.stderr


def test_docstrings_show_neutral_batch_paths():
    assert ".working_dir/batch_runs/demo_batch_1a2b3c4d" in batch.__doc__
    assert ".working_dir/batch_runs/demo_shared_1a2b3c4d" in shared_batch.__doc__
    assert "Streamlit" not in batch.assemble_config.__doc__
