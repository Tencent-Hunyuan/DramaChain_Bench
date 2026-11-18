"""Package layout: import paths, path anchors, CLI dispatch and the optional web extra.

Pure local checks; nothing here talks to a model provider.
"""

import asyncio
import importlib
import importlib.util
import json
import os
import pathlib
import subprocess
import sys

import pytest
import yaml

from dramachain_agent import batch, cli, reuse, shared_batch
from dramachain_agent.paths import AGENT_HOME, COMPONENTS_DIR, add_source_root_to_pythonpath
from dramachain_agent.pipelines.script2video_pipeline import _video_generator_requires_das

GENERATION_DIR = pathlib.Path(__file__).resolve().parent.parent


def _resolve_class(class_path):
    module, name = class_path.rsplit(".", 1)
    return getattr(importlib.import_module(module), name)


def _video_class(yaml_name):
    cfg = yaml.safe_load((COMPONENTS_DIR / "video" / yaml_name).read_text(encoding="utf-8"))
    return _resolve_class(cfg["class_path"])


def _run_python(code, cwd):
    env = add_source_root_to_pythonpath(dict(os.environ))
    proc = subprocess.run([sys.executable, "-c", code], cwd=cwd, env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return proc.stdout.strip().splitlines()


# ───────────────────────── anchors & class paths ─────────────────────────

@pytest.mark.skipif(bool(os.environ.get("DRAMACHAIN_AGENT_HOME")), reason="AGENT_HOME overridden")
def test_agent_home_defaults_to_generation_dir():
    assert AGENT_HOME == GENERATION_DIR
    assert (AGENT_HOME / "configs" / "global.yaml").is_file()
    assert (AGENT_HOME / "examples" / "script_dataset.json").is_file()


def test_component_class_paths_resolve():
    for kind in ("llm", "image", "video"):
        paths = sorted((COMPONENTS_DIR / kind).glob("*.yaml"))
        assert paths, kind
        for path in paths:
            class_path = yaml.safe_load(path.read_text(encoding="utf-8"))["class_path"]
            assert class_path.startswith("dramachain_agent.tools."), path
            assert isinstance(_resolve_class(class_path), type), path


def test_duration_aware_storyboard_whitelist_follows_class_paths():
    for name in ("seedance_2_5.yaml", "wan_3_0.yaml", "minimax_h3.yaml"):
        assert _video_generator_requires_das(_video_class(name)), name
    assert not _video_generator_requires_das(_video_class("veo_3_1.yaml"))


# ───────────────────────── CLI path resolution ─────────────────────────

def test_batch_cli_paths_resolve_against_caller_cwd_then_agent_home(tmp_path, monkeypatch):
    """Existing caller-relative paths win, then AGENT_HOME; new paths stay under the caller's CWD;
    bare component names are left for the configs/components lookup."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "mine.yaml").write_text("{}", encoding="utf-8")
    args = batch.build_parser().parse_args([
        "--batch-config", "mine.yaml",
        "--script-dataset", "examples/script_dataset.json",
        "--output-dir", "out",
        "--llm", "gpt_5_5.yaml",
        "--image", "configs/components/image/gpt_image_2.yaml",
        "--video", "seedance_2_5.yaml",
    ])
    batch.resolve_cli_paths(args)
    assert args.batch_config == str(tmp_path / "mine.yaml")
    assert args.script_dataset == str(AGENT_HOME / "examples" / "script_dataset.json")
    assert args.output_dir == str(tmp_path / "out")
    assert args.llm == ["gpt_5_5.yaml"]
    assert args.image == [str(COMPONENTS_DIR / "image" / "gpt_image_2.yaml")]
    assert args.video == ["seedance_2_5.yaml"]


def test_shared_cli_paths_resolve_from_any_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "runs" / "b1").mkdir(parents=True)
    args = shared_batch.build_parser().parse_args([
        "--config", "examples/shared_batch.yaml", "--resume", "runs/b1", "--batch-dir", "new_batch",
    ])
    batch.resolve_cli_paths(args)
    assert args.config == str(AGENT_HOME / "examples" / "shared_batch.yaml")
    assert args.resume == str(tmp_path / "runs" / "b1")
    assert args.batch_dir == str(tmp_path / "new_batch")


@pytest.mark.parametrize("module, flag, error", [
    (batch, "--batch-config", ValueError),     # parse_batch_config: no llm/image/video lists
    (shared_batch, "--config", SystemExit),    # main(): llm/image/video missing -> exit 2
], ids=["batch", "shared"])
def test_main_resolves_paths_then_switches_to_agent_home(tmp_path, monkeypatch, module, flag, error):
    (tmp_path / "cfg.yaml").write_text("task_name: t\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    with pytest.raises(error):
        asyncio.run(module.main([flag, "cfg.yaml"]))
    assert os.getcwd() == str(AGENT_HOME)


def test_core_imports_leave_cwd_and_skip_web(tmp_path):
    lines = _run_python(
        "import os, sys\n"
        "import dramachain_agent.batch, dramachain_agent.shared_batch, dramachain_agent.reuse\n"
        "import dramachain_agent.pipelines.script2video_pipeline\n"
        "print(os.getcwd())\n"
        "print(sorted(m for m in sys.modules if m.startswith('dramachain_agent.web')"
        " or m.split('.')[0] in ('fastapi', 'uvicorn', 'starlette', 'multipart', 'python_multipart')))\n",
        cwd=tmp_path,
    )
    assert os.path.realpath(lines[-2]) == os.path.realpath(tmp_path)
    assert lines[-1] == "[]"


# ───────────────────────── logging & reuse ─────────────────────────

def test_logging_config_targets_package_loggers(tmp_path):
    new = ["dramachain_agent.utils.retry", "dramachain_agent.utils.rate_limiter",
           "dramachain_agent.tools", "dramachain_agent.agents", "dramachain_agent.pipelines"]
    old = ["utils.retry", "utils.rate_limiter", "tools", "agents", "pipelines"]
    lines = _run_python(
        "import json, logging\n"
        "from dramachain_agent.utils.logging_config import setup_logging\n"
        "setup_logging(verbose=True)\n"
        f"print(json.dumps({{n: logging.getLogger(n).level for n in {new + old!r}}}))\n",
        cwd=tmp_path,
    )
    levels = json.loads(lines[-1])
    for name in new:
        assert importlib.util.find_spec(name) is not None, name
        assert levels[name] == 10, name
    for name in old:
        assert levels[name] == 0, name


def test_copy_reuse_artifacts_without_web(tmp_path, monkeypatch):
    monkeypatch.setenv("DRAMACHAIN_AGENT_WORK_DIR", str(tmp_path))
    src = tmp_path / "src"
    shot = src / "shots" / "0"
    shot.mkdir(parents=True)
    (src / "character_portraits").mkdir()
    (src / "character_portraits" / "a.png").write_bytes(b"png")
    (src / "characters.json").write_text(
        json.dumps([{"portrait": str(src / "character_portraits" / "a.png")}]), encoding="utf-8")
    (src / "storyboard.json").write_text("[]", encoding="utf-8")
    (shot / "shot_description.json").write_text(
        json.dumps({"idx": 0, "frame": "src/shots/0/first_frame.png"}), encoding="utf-8")
    (shot / "first_frame.png").write_bytes(b"png")
    (shot / "video.mp4").write_bytes(b"mp4")

    dst = tmp_path / "dst"
    reuse.copy_reuse_artifacts(str(src), str(dst), "frames")
    assert (dst / "character_portraits" / "a.png").is_file()
    assert (dst / "shots" / "0" / "first_frame.png").is_file()
    assert not (dst / "shots" / "0" / "video.mp4").exists()
    assert str(dst / "character_portraits" / "a.png") in (dst / "characters.json").read_text(encoding="utf-8")
    desc = json.loads((dst / "shots" / "0" / "shot_description.json").read_text(encoding="utf-8"))
    assert desc["frame"] == "dst/shots/0/first_frame.png"

    text_only = tmp_path / "text_only"
    reuse.copy_reuse_artifacts(str(src), str(text_only), "llm_text")
    assert (text_only / "storyboard.json").is_file()
    assert (text_only / "shots" / "0" / "shot_description.json").is_file()
    assert not (text_only / "character_portraits").exists()


# ───────────────────────── CLI dispatch ─────────────────────────

def test_cli_help_lists_commands(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    for name in cli.COMMANDS:
        assert name in out


def test_cli_forwards_remaining_arguments_verbatim(monkeypatch):
    seen = {}

    async def fake_main(argv=None):
        seen["argv"] = argv

    monkeypatch.setattr(batch, "main", fake_main)
    argv = ["--llm", "a.yaml", "b.yaml", "--task-name", "-x-", "--parallel", "2"]
    assert cli.main(["batch", *argv]) == 0
    assert seen["argv"] == argv


def test_cli_web_without_extra_prints_one_line_hint(monkeypatch, capsys):
    monkeypatch.setattr(cli, "_missing", lambda modules: list(modules))
    assert cli.main(["web", "--port", "9000"]) == 1
    err = capsys.readouterr().err.strip().splitlines()
    assert len(err) == 1 and "uv sync --extra web" in err[0] and 'pip install -e ".[web]"' in err[0]


def test_cli_web_help(capsys):
    pytest.importorskip("fastapi")
    pytest.importorskip("uvicorn")
    with pytest.raises(SystemExit) as exc:
        cli.main(["web", "--help"])
    assert exc.value.code == 0
    assert "--port" in capsys.readouterr().out


def test_web_index_and_static_files_served_from_package(monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    monkeypatch.setenv("DRAMACHAIN_AGENT_WEB_PASSWORD", "")
    import dramachain_agent.web.auth
    importlib.reload(dramachain_agent.web.auth)
    from dramachain_agent.web import create_app

    client = TestClient(create_app())
    index = client.get("/")
    assert index.status_code == 200 and "<html" in index.text.lower()
    assert client.get("/web/js/app.js").status_code == 200
