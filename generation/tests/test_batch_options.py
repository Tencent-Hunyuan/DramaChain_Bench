"""batch 读取 Web 普通任务写进配置的选项：selection_mode（random）、max_shot_duration_override、
max_reference_images_override、reuse_source_dir / reuse_stage、generate_report，与 shared 同样生效。

流水线构建换成抛错的替身（run_single_task 在构建流水线之前完成复用拷贝并写出 .temp_config.yaml），
不调用任何模型 API。
"""
import asyncio
import json
import os

import pytest
import yaml

from dramachain_agent import batch

OPTIONS = {
    "selection_mode": "random",
    "max_shot_duration_override": 6,
    "max_reference_images_override": 2,
}


def _reuse_source(root):
    src = root / "src_run"
    (src / "shots" / "0").mkdir(parents=True)
    (src / "storyboard.json").write_text(json.dumps([{"idx": 0, "desc": "from source"}]), encoding="utf-8")
    (src / "characters.json").write_text("[]", encoding="utf-8")
    (src / "shots" / "0" / "shot_description.json").write_text(json.dumps({"idx": 0}), encoding="utf-8")
    return src


def _write_config(path, **extra):
    cfg = {
        "task_name": "opts",
        "llm": ["gpt_5_5.yaml"], "image": ["gpt_image_2.yaml"], "video": ["veo_3_1.yaml", "seedance_2_5.yaml"],
        "script_dataset": "examples/script_dataset.json", "script_ids": ["sample_001"],
        **extra,
    }
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    return str(path)


@pytest.fixture
def no_pipeline(monkeypatch):
    from dramachain_agent.pipelines.script2video_pipeline import Script2VideoPipeline

    def refuse(config_path):
        raise RuntimeError("pipeline is not built in this test")

    monkeypatch.setattr(Script2VideoPipeline, "init_from_config", staticmethod(refuse))


def test_web_task_options_reach_every_run(tmp_path, monkeypatch, no_pipeline):
    src = _reuse_source(tmp_path)
    cfg = _write_config(tmp_path / "cfg.yaml", **OPTIONS, reuse_source_dir=str(src), reuse_stage="llm_text")
    monkeypatch.chdir(tmp_path)
    asyncio.run(batch.main(["--batch-config", cfg, "--batch-dir", str(tmp_path / "b")]))

    runs = sorted(p for p in (tmp_path / "b").iterdir() if p.is_dir() and "__" in p.name)
    assert [p.name for p in runs] == ["gpt_5_5-gpt_image_2-seedance_2_5__sample_001",
                                      "gpt_5_5-gpt_image_2-veo_3_1__sample_001"]
    for run in runs:
        saved = yaml.safe_load((run / ".temp_config.yaml").read_text(encoding="utf-8"))
        for key, value in OPTIONS.items():
            assert saved[key] == value, (run.name, key)
        assert "reuse_source_dir" not in saved
        # the reuse copy ran before the (stubbed) pipeline build
        assert json.loads((run / "storyboard.json").read_text(encoding="utf-8"))[0]["desc"] == "from source"

    meta = json.loads((tmp_path / "b" / "_batch_meta.json").read_text(encoding="utf-8"))
    assert meta["selection_mode"] == "random" and meta["max_shot_duration_override"] == 6
    assert meta["max_reference_images_override"] == 2
    assert meta["reuse_source_dir"] == str(src) and meta["reuse_stage"] == "llm_text"


@pytest.fixture
def captured(monkeypatch):
    calls = []

    async def fake_run_single_task(*, config, task_label, stop_after_stage=None, **kwargs):
        calls.append({"config": config, **kwargs})
        return {"task": task_label, "status": "ok", "elapsed": 0, "completed_stage": "final",
                "stopped_early": False, "report_path": None, "requested_stop_stage": stop_after_stage}

    monkeypatch.setattr(batch, "run_single_task", fake_run_single_task)
    return calls


@pytest.mark.parametrize("generate_report, no_report_flag, expected", [
    (None, False, True), (False, False, False), (True, True, False),
])
def test_generate_report_from_config(tmp_path, monkeypatch, captured, generate_report, no_report_flag, expected):
    extra = {} if generate_report is None else {"generate_report": generate_report}
    cfg = _write_config(tmp_path / "cfg.yaml", **extra)
    monkeypatch.chdir(tmp_path)
    argv = ["--batch-config", cfg, "--batch-dir", str(tmp_path / "b")] + (["--no-report"] if no_report_flag else [])
    asyncio.run(batch.main(argv))
    assert captured and all(call["generate_report"] is expected for call in captured)


def test_manual_mode_leaves_selection_mode_unset(tmp_path, monkeypatch, captured):
    cfg = _write_config(tmp_path / "cfg.yaml")
    monkeypatch.chdir(tmp_path)
    asyncio.run(batch.main(["--batch-config", cfg, "--batch-dir", str(tmp_path / "b")]))
    for call in captured:
        cfg_ = call["config"]
        assert "selection_mode" not in cfg_ and "max_shot_duration_override" not in cfg_
        assert "reuse_source_dir" not in cfg_


@pytest.mark.parametrize("extra, message", [
    ({"reuse_stage": "characters"}, "reuse_source_dir 与 reuse_stage"),
    ({"reuse_source_dir": "nowhere", "reuse_stage": "characters"}, "复用源目录不存在"),
    ({"reuse_source_dir": ".", "reuse_stage": "everything"}, "reuse_stage"),
])
def test_unusable_options_are_rejected(tmp_path, monkeypatch, capsys, captured, extra, message):
    cfg = _write_config(tmp_path / "cfg.yaml", **extra)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as exc:
        asyncio.run(batch.main(["--batch-config", cfg, "--batch-dir", str(tmp_path / "b")]))
    assert exc.value.code == 2 and message in capsys.readouterr().err
    assert captured == [] and not (tmp_path / "b").exists()


def test_resume_reinjects_the_reuse_source_where_its_artifacts_are_gone(tmp_path, monkeypatch, captured):
    src = _reuse_source(tmp_path)
    bd = tmp_path / "b"
    bd.mkdir()
    (bd / "_batch_meta.json").write_text(json.dumps({"reuse_source_dir": str(src), "reuse_stage": "frames"}),
                                         encoding="utf-8")
    for name, has_artifacts in (("a-b-c__s1", False), ("a-b-d__s1", True)):
        run = bd / name
        run.mkdir()
        batch.save_config(batch.assemble_config("gpt_5_5.yaml", "gpt_image_2.yaml", "veo_3_1.yaml"),
                          str(run / ".temp_config.yaml"))
        (run / "script.txt").write_text("剧本", encoding="utf-8")
        (run / ".pipeline_run_state.json").write_text(json.dumps({"state": "error"}), encoding="utf-8")
        if has_artifacts:
            (run / "storyboard.json").write_text("[]", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    asyncio.run(batch.main(["--resume", str(bd)]))

    by_run = {os.path.basename(call["working_dir"]): call["config"] for call in captured}
    assert by_run["a-b-c__s1"]["reuse_source_dir"] == str(src) and by_run["a-b-c__s1"]["reuse_stage"] == "frames"
    assert "reuse_source_dir" not in by_run["a-b-d__s1"]


def test_web_regular_task_options_reach_the_batch_runs(tmp_path, monkeypatch, captured):
    """Web 普通任务写出的 config.yaml 交给真实的 batch 入口（子进程启动换成替身）。"""
    pytest.importorskip("fastapi")
    import importlib
    import subprocess
    import types

    from fastapi.testclient import TestClient

    monkeypatch.setenv("DRAMACHAIN_AGENT_WEB_PASSWORD", "")
    import dramachain_agent.web.auth
    importlib.reload(dramachain_agent.web.auth)
    from dramachain_agent.web import create_app
    from dramachain_agent.web.routes import tasks

    commands = []

    def fake_popen(cmd, stdout=None, **kwargs):
        commands.append(cmd)
        if stdout is not None:
            stdout.close()
        return types.SimpleNamespace(pid=os.getpid())

    monkeypatch.setattr(tasks, "subprocess", types.SimpleNamespace(Popen=fake_popen, STDOUT=subprocess.STDOUT))
    r = TestClient(create_app()).post("/api/tasks", json={
        "task_name": f"opts_{os.getpid()}_{tmp_path.name}", "pipeline_type": "regular",
        "llm": ["gpt_5_5.yaml"], "image": ["gpt_image_2.yaml"], "video": ["veo_3_1.yaml"],
        "script_ids": ["sample_001"], "selection_mode": "random", "generate_report": False,
        "max_shot_duration_override": 6, "ref_cap_override": 2,
    })
    assert r.status_code == 200, r.text
    cmd = commands[-1]
    assert cmd[-4] == "--batch-config"
    monkeypatch.chdir(tmp_path)
    asyncio.run(batch.main(["--batch-config", cmd[-3], "--batch-dir", str(tmp_path / "b")]))

    assert len(captured) == 1
    config = captured[0]["config"]
    for key, value in OPTIONS.items():
        assert config[key] == value, key
    assert captured[0]["generate_report"] is False
