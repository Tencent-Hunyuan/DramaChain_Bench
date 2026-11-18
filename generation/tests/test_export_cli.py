"""导出命令行：``main(argv)`` 与 ``python -m dramachain_agent.export``。"""
import json
import os
import stat
import subprocess
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import export_synth as synth  # noqa: E402

import dramachain_agent  # noqa: E402
from dramachain_agent.export import main  # noqa: E402


def _lines(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def test_cli_writes_jsonl_and_prints_summary(tmp_path, capsys):
    batch = synth.make_batch(str(tmp_path / "runs"), paradigm="grid2v")
    out = tmp_path / "exports" / "nested" / "samples.jsonl"
    assert main(["--runs", batch, "--out", str(out)]) == 0
    rows = _lines(out)
    assert len(rows) == 10 and len({r["prompt_id"] for r in rows}) == 10
    assert {(r["stage"], r["shot_scope"]) for r in rows} == {("video", "single"), ("video", "cross"),
                                                             ("episode", "single")}
    err = capsys.readouterr().err
    assert "video/single: 6" in err and "video/cross: 2" in err and "episode/single: 2" in err
    assert "shared_stage_dir: 1" in err and "stages video,episode" in err
    assert err.rstrip().endswith(f"wrote 10 sample(s) to {out}")
    assert not [n for n in os.listdir(out.parent) if n.startswith(".export-")]


def test_cli_output_file_permissions_follow_umask(tmp_path):
    run = synth.make_run(str(tmp_path / "a-b-c__s"))
    out = tmp_path / "samples.jsonl"
    old = os.umask(0o022)
    try:
        assert main(["--runs", run, "--out", str(out), "--stage", "storyboard"]) == 0
    finally:
        os.umask(old)
    assert stat.S_IMODE(os.stat(out).st_mode) == 0o644


def test_cli_options(tmp_path):
    run = synth.make_run(str(tmp_path / "runs" / "a-b-c__drama_ep2"), paradigm="multiref2v")
    out = tmp_path / "out" / "samples.jsonl"
    code = main(["--runs", run, "--out", str(out), "--stage", "image", "--paradigm", "grid2v",
                 "--content-type", "live_action", "--drama-id", "d1", "--episode", "5", "--relative",
                 "--limit", "2"])
    assert code == 0
    rows = _lines(out)
    assert len(rows) == 2
    for r in rows:
        assert r["stage"] == "image" and r["paradigm"] == "grid2v"
        assert r["prompt_id"].startswith("d1__image__ep5__")
        assert r["meta_info"]["content_type"] == "live_action"
        assert all(not os.path.isabs(p) and os.path.isfile(os.path.normpath(os.path.join(out.parent, p)))
                   for p in r["reference_urls"])


def test_cli_reports_unresolved_references(tmp_path, capsys):
    run = synth.make_run(str(tmp_path / "a-b-c__s"), paradigm="fflf2v")
    os.remove(os.path.join(run, "character_portraits", "0_林夏", "side.png"))
    assert main(["--runs", run, "--out", str(tmp_path / "o.jsonl"), "--stage", "image"]) == 0
    assert "ref_unresolved: 1" in capsys.readouterr().err


def test_cli_refuses_to_overwrite(tmp_path, capsys):
    run = synth.make_run(str(tmp_path / "a-b-c__s"))
    out = tmp_path / "samples.jsonl"
    out.write_text("keep\n", encoding="utf-8")
    assert main(["--runs", run, "--out", str(out)]) == 2
    assert out.read_text(encoding="utf-8") == "keep\n" and "--overwrite" in capsys.readouterr().err
    assert main(["--runs", run, "--out", str(out), "--overwrite"]) == 0
    assert _lines(out)


def test_cli_nothing_to_export_leaves_existing_file(tmp_path, capsys):
    empty = tmp_path / "empty"
    empty.mkdir()
    out = tmp_path / "o.jsonl"
    assert main(["--runs", str(empty), "--out", str(out)]) == 1
    assert not out.exists() and "nothing written" in capsys.readouterr().err
    out.write_text('{"old": 1}\n', encoding="utf-8")
    assert main(["--runs", str(empty), "--out", str(out), "--overwrite"]) == 1
    err = capsys.readouterr().err
    assert "left unchanged" in err and "wrote" not in err
    assert out.read_text(encoding="utf-8") == '{"old": 1}\n'


def test_cli_errors_are_one_line(tmp_path, capsys):
    run = synth.make_run(str(tmp_path / "a-b-c__s"))
    out = tmp_path / "o.jsonl"
    assert main(["--runs", str(tmp_path / "missing"), "--out", str(out)]) == 2
    assert main(["--runs", run, "--out", str(tmp_path)]) == 2
    blocker = tmp_path / "file"
    blocker.write_text("x", encoding="utf-8")
    assert main(["--runs", run, "--out", str(blocker / "sub" / "o.jsonl")]) == 2
    err = capsys.readouterr().err
    assert "Traceback" not in err and all(line.startswith("error: ") for line in err.strip().splitlines())


@pytest.mark.skipif(os.geteuid() == 0, reason="root can write anywhere")
def test_cli_unwritable_output_directory(tmp_path, capsys):
    run = synth.make_run(str(tmp_path / "a-b-c__s"))
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0o500)
    try:
        assert main(["--runs", run, "--out", str(locked / "o.jsonl"), "--stage", "storyboard"]) == 2
    finally:
        locked.chmod(0o700)
    err = capsys.readouterr().err.strip()
    assert err.startswith("error: cannot write to") and "\n" not in err


def test_cli_refuses_overrides_across_scripts(tmp_path, capsys):
    batch = synth.make_batch(str(tmp_path), paradigm="fflf2v", video=("v.yaml",), scripts=("s1", "s2"))
    out = tmp_path / "o.jsonl"
    assert main(["--runs", batch, "--out", str(out), "--drama-id", "d1"]) == 2
    assert "export each script separately" in capsys.readouterr().err and not out.exists()


def test_module_entry_point(tmp_path):
    batch = synth.make_batch(str(tmp_path), paradigm="fflf2v", video=("v.yaml",))
    out = tmp_path / "samples.jsonl"
    env = dict(os.environ)
    root = os.path.dirname(os.path.dirname(os.path.abspath(dramachain_agent.__file__)))
    env["PYTHONPATH"] = os.pathsep.join(p for p in (root, env.get("PYTHONPATH")) if p)
    proc = subprocess.run([sys.executable, "-m", "dramachain_agent.export", "--runs", batch, "--out", str(out)],
                          capture_output=True, text=True, env=env, cwd=str(tmp_path))
    assert proc.returncode == 0, proc.stderr
    rows = _lines(out)
    assert {r["stage"] for r in rows} == {"storyboard", "image", "video", "episode"}
    assert "wrote" in proc.stderr
    help_proc = subprocess.run([sys.executable, "-m", "dramachain_agent.export", "--help"],
                               capture_output=True, text=True, env=env, cwd=str(tmp_path))
    assert help_proc.returncode == 0 and "--relative" in help_proc.stdout and "--relative-to" not in help_proc.stdout
