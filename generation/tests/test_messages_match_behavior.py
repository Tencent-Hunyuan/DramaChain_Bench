"""命令行帮助、docstring 与报错提示与代码的实际行为一致（不调用任何 API）。"""
import asyncio

import pytest

from dramachain_agent import batch, shared_batch
from dramachain_agent.auto_judger import vlm_client
from dramachain_agent.utils import requirement_hint


def _help(parser, dest):
    return next(action.help for action in parser._actions if action.dest == dest)


def test_batch_stop_after_stage_uploads_only_with_export():
    text = _help(batch.build_parser(), "stop_after_stage")
    assert "--export" in text and "自动上传" not in text


def test_shared_config_has_no_default_file():
    text = _help(shared_batch.build_parser(), "config")
    assert "无默认值" in text and "默认:" not in text
    assert shared_batch.build_parser().parse_args([]).config is None


def test_saved_user_requirement_carries_the_first_frame_hint(tmp_path, monkeypatch):
    """requirement_hint 的说明：batch 落盘的 user_requirement.txt 是加了首帧约束提示的版本。"""
    from dramachain_agent.pipelines.script2video_pipeline import Script2VideoPipeline

    def no_pipeline(config_path):
        raise RuntimeError("pipeline is not built in this test")

    monkeypatch.setattr(Script2VideoPipeline, "init_from_config", staticmethod(no_pipeline))
    config = batch.assemble_config("gpt_5_5.yaml", "nano_banana_2.yaml", "veo_3_1.yaml")
    config["force_ff2v_only"] = True
    work = tmp_path / "run"

    async def run():
        return await batch.run_single_task(
            config=config, config_label="t", script="剧本", style="", requirement="用户原始需求",
            working_dir=str(work), semaphore=asyncio.Semaphore(1), task_label="t", generate_report=False,
        )

    assert asyncio.run(run())["status"] == "error"
    saved = (work / "user_requirement.txt").read_text(encoding="utf-8")
    assert saved.startswith(requirement_hint.FF2V_ONLY_REQUIREMENT_HINT) and saved.endswith("用户原始需求")


class _UnusedGenerator:
    def __init__(self, **kwargs):
        self.marker = "fake/model"
        self.temperature = None
        self._history = []


def test_judger_frame_extraction_error_names_opencv(tmp_path, monkeypatch):
    monkeypatch.setattr(vlm_client, "LLMVLMGenerator", _UnusedGenerator)
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"not a video")
    client = vlm_client.JudgerVLMClient(video_frame_fallback=True)
    with pytest.raises(RuntimeError, match="OpenCV"):
        asyncio.run(client._chat_once("score", None, [str(broken)], None, False, 1))
