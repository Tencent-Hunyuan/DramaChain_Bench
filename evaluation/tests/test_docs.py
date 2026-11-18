import os
import re
import shlex
import shutil
import subprocess

import pytest

from dramachain import cli

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
READMES = ("README.md", "README_zh.md")
QUICK_START = [
    "python -m dramachain run --input examples/samples.jsonl --mode mock --out runs/mock",
    "bash examples/make_demo_media.sh",
    "python -m dramachain run --input examples/samples_local.jsonl --mode agentic --out runs/agentic",
    "python -m dramachain run --input examples/samples_local.jsonl --mode agentic --stage storyboard "
    "--model gpt-5.6-sol,claude-fable-5 --out runs/storyboard",
    "python -m dramachain prompt --stage image --dim I-A1",
]


def _read(rel):
    with open(os.path.join(ROOT, rel), encoding="utf-8") as f:
        return f.read()


def _bash_lines(readme):
    return [line.strip() for block in re.findall(r"```bash\n(.*?)```", _read(readme), re.S)
            for line in block.splitlines()]


def _commands(readme):
    return [line for line in _bash_lines(readme) if line.startswith("python -m dramachain ")]


def _requirements(rel):
    return [line.strip() for line in _read(rel).splitlines() if line.strip() and not line.startswith("#")]


@pytest.mark.parametrize("readme", READMES)
def test_readme_commands_parse(readme, monkeypatch):
    cmds = _commands(readme)
    assert cmds, "README should show python -m dramachain commands"
    parser = cli.build_parser()
    for c in cmds:
        argv = shlex.split(c.split("#", 1)[0])[3:]
        parser.parse_args(argv)          # 解析失败会 SystemExit


@pytest.mark.parametrize("readme", READMES)
def test_readme_quick_start_is_verbatim(readme):
    lines = set(_bash_lines(readme))
    for c in QUICK_START:
        assert c in lines, c


def test_env_example_lists_all_keys():
    text = open(os.path.join(ROOT, ".env.example"), encoding="utf-8").read()
    for k in ["GEMINI_API_KEY", "OPENAI_API_KEY", "OPENAI_BASE_URL", "ANTHROPIC_API_KEY", "ARK_API_KEY",
              "ARK_BASE_URL"]:
        assert re.search(rf"^{k}=\s*$", text, re.M), k


def test_readmes_have_no_scores():
    for readme in ("README.md", "README_zh.md"):
        text = open(os.path.join(ROOT, readme), encoding="utf-8").read()
        # 写成字符类，本文件里就不出现这些词本身
        assert not re.search(r"PL[C]C|SR[C]C|[S]pearman|[P]earson|0\.9\d\d", text), readme


def test_documented_env_vars_exist():
    # 文档里提到的每个 DRAMACHAIN_* 变量都得在代码（或下载脚本）里真有人读
    corpus = [_read("dramachain/agents/models/download.sh")]
    for d, _, files in os.walk(os.path.join(ROOT, "dramachain")):
        corpus += [open(os.path.join(d, f), encoding="utf-8").read() for f in files if f.endswith(".py")]
    code = "\n".join(corpus)
    docs = ["README.md", "README_zh.md", "docs/prompt_assembly.md", "dramachain/agents/models/MANIFEST.md"]
    for rel in docs:
        for name in set(re.findall(r"DRAMACHAIN_[A-Z0-9_]*[A-Z0-9]", _read(rel))):
            assert name in code, f"{rel}: {name}"


def test_packaging_files_agree():
    tomllib = pytest.importorskip("tomllib")
    with open(os.path.join(ROOT, "pyproject.toml"), "rb") as f:
        project = tomllib.load(f)["project"]
    core = _requirements("requirements.txt")
    assert core == project["dependencies"]
    assert "requests" in core            # judges/agentic.py 读本地图片要用
    assert _requirements("requirements-perception.txt") == \
        ["-r requirements.txt"] + project["optional-dependencies"]["perception"]
    assert project["license"] == {"text": "Apache-2.0"}
    assert _read("LICENSE").lstrip().startswith("Apache License")


def test_install_hints_match_packaging():
    text = _read("dramachain/agents/tools/video_tools.py")
    assert "uv sync" not in text and "video-infer" not in text
    assert 'pip install -e ".[perception]"' in text


def test_download_script():
    text = _read("dramachain/agents/models/download.sh")
    assert "DRAMACHAIN_MODELS_DIR" in text
    if shutil.which("bash"):
        path = os.path.join(ROOT, "dramachain", "agents", "models", "download.sh")
        assert subprocess.run(["bash", "-n", path]).returncode == 0
