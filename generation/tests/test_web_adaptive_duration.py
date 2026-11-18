"""Web 端的「自适应时长」开关要在批量 CLI 里生效，关闭也一样。

Web 表单默认关闭，而 batch / shared 在配置缺 ``adaptive_duration`` 时按开启处理，所以 Web 写出的
config.yaml 必须显式带上这个键。子进程启动换成替身，再把写出的 config.yaml 交给真实的 CLI 入口，
检查各运行最终拿到的配置（单任务执行同样换成替身，不调用任何 API）。
"""
import asyncio
import importlib
import os
import subprocess
import types

import pytest
import yaml

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from dramachain_agent import batch, shared_batch  # noqa: E402

CLI = {"regular": (batch, "--batch-config"), "shared": (shared_batch, "--config")}


@pytest.fixture
def launched(monkeypatch):
    """提交任务并返回 Web 写出的 config.yaml 路径（不真正启动子进程）。"""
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
    client = TestClient(create_app())

    def submit(pipeline_type, enabled):
        r = client.post("/api/tasks", json={
            "task_name": f"adaptive_{pipeline_type}_{enabled}", "pipeline_type": pipeline_type,
            "llm": ["gpt_5_5.yaml"], "image": ["nano_banana_2.yaml"], "video": ["veo_3_1.yaml"],
            "script_ids": ["sample_001"], "adaptive_duration": enabled,
        })
        assert r.status_code == 200, r.text
        cmd = commands[-1]
        flag = CLI[pipeline_type][1]
        assert cmd[-4:] == [flag, cmd[-3], "--batch-dir", cmd[-1]]
        return cmd[-3]

    return submit


@pytest.mark.parametrize("pipeline_type", sorted(CLI))
@pytest.mark.parametrize("enabled", [False, True])
def test_web_adaptive_duration_reaches_the_run_config(tmp_path, monkeypatch, launched, pipeline_type, enabled):
    cfg_path = launched(pipeline_type, enabled)
    with open(cfg_path, encoding="utf-8") as f:
        assert yaml.safe_load(f)["adaptive_duration"] is enabled

    module, flag = CLI[pipeline_type]
    run_configs = []

    async def fake_run_single_task(*, config, task_label, stop_after_stage=None, **kwargs):
        run_configs.append(config)
        return {"task": task_label, "status": "ok", "elapsed": 0, "completed_stage": "final",
                "stopped_early": False, "report_path": None, "requested_stop_stage": stop_after_stage}

    monkeypatch.setattr(module, "run_single_task", fake_run_single_task)
    monkeypatch.chdir(tmp_path)
    asyncio.run(module.main([flag, cfg_path, "--batch-dir", str(tmp_path / "batch"), "--no-report"]))

    assert len(run_configs) == 1
    # 运行配置缺这个键时流水线按关闭处理（Script2VideoPipeline.init_from_config）
    assert bool(run_configs[0].get("adaptive_duration", False)) is enabled
