"""conftest 为会话创建的临时 DRAMACHAIN_AGENT_WORK_DIR 在会话结束后被删除。"""
import os
import pathlib
import subprocess
import sys

GENERATION_DIR = pathlib.Path(__file__).resolve().parent.parent


def test_session_work_dir_exists_during_the_session():
    work = pathlib.Path(os.environ["DRAMACHAIN_AGENT_WORK_DIR"])
    if os.environ.get("DCB_CONFTEST_PROBE"):
        assert work.parent == pathlib.Path(os.environ["TMPDIR"]) and work.name.startswith("dramachain-agent-test-")
        (work / "probe.txt").write_text("x", encoding="utf-8")
    assert os.environ["DRAMACHAIN_AGENT_ALLOWED_HOSTS"] == "testserver"


def test_session_work_dir_is_removed_afterwards(tmp_path):
    env = dict(os.environ, TMPDIR=str(tmp_path), DCB_CONFTEST_PROBE="1")
    env.pop("DRAMACHAIN_AGENT_WORK_DIR", None)
    node = f"{pathlib.Path(__file__).name}::test_session_work_dir_exists_during_the_session"
    proc = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"tests/{node}"],
                          cwd=GENERATION_DIR, env=env, capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert list(tmp_path.glob("dramachain-agent-test-*")) == []
