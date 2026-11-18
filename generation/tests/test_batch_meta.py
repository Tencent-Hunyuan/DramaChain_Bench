"""batch 子命令写出的 _batch_meta.json：export 靠其中的组件文件名切分含连字符的组件名、推断导出阶段。

没有元信息时，``gpt-5.5`` × {``veo_3_1``, ``wan-3.0``} 这样的分支目录名有多种切法，export 推断不了阶段。
这里走真实的 ``dramachain-agent batch`` 入口，只把单任务执行换成写合成运行目录（不调用任何 API）。
"""
import asyncio
import json
import os
import shutil
import sys

import pytest
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import export_synth as synth  # noqa: E402

from dramachain_agent import batch  # noqa: E402
from dramachain_agent.export import ExportOptions, export_samples  # noqa: E402
from dramachain_agent.paths import COMPONENTS_DIR  # noqa: E402

SCRIPT_ID = "sample_001"
STANDARD = {"composite_grid": {"enabled": False}, "multiref": {"enabled": False},
            "smartref": {"enabled": False}, "ff_lf_mode": {"enabled": False}}


def _component(tmp_path, kind, shipped, name):
    """把随仓库的组件 YAML 复制成另一个文件名（带连字符），返回路径。"""
    dst = tmp_path / "components" / kind / name
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(COMPONENTS_DIR / kind / shipped, dst)
    return str(dst)


@pytest.fixture
def run_batch(tmp_path, monkeypatch):
    async def fake_run_single_task(*, config, working_dir, task_label, stop_after_stage=None, **kwargs):
        synth.make_run(working_dir, paradigm="fflf2v", config=False)
        batch.save_config({**config, "working_dir": working_dir}, os.path.join(working_dir, ".temp_config.yaml"))
        return {"task": task_label, "status": "ok", "elapsed": 0, "completed_stage": "final",
                "stopped_early": False, "report_path": None, "requested_stop_stage": stop_after_stage}

    monkeypatch.setattr(batch, "run_single_task", fake_run_single_task)
    monkeypatch.chdir(tmp_path)
    dataset = tmp_path / "dataset.json"
    dataset.write_text(json.dumps([{"id": SCRIPT_ID, "script": synth.SCRIPT_ZH}], ensure_ascii=False),
                       encoding="utf-8")

    def run(llm, image, video):
        cfg = {"task_name": "meta_demo", "llm": llm, "image": image, "video": video,
               "script_dataset": str(dataset), "style": "动漫风格", **STANDARD}
        cfg_path = tmp_path / "batch.yaml"
        cfg_path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
        batch_dir = tmp_path / "batch"
        asyncio.run(batch.main(["--batch-config", str(cfg_path), "--batch-dir", str(batch_dir), "--no-report"]))
        return batch_dir

    return run


def test_batch_meta_matches_shared_format(tmp_path, run_batch):
    llm = _component(tmp_path, "llm", "gpt_5_5.yaml", "gpt-5.5.yaml")
    wan = _component(tmp_path, "video", "wan_3_0.yaml", "wan-3.0.yaml")
    batch_dir = run_batch([llm], ["nano_banana_2.yaml"], ["veo_3_1.yaml", wan])

    meta = json.loads((batch_dir / "_batch_meta.json").read_text(encoding="utf-8"))
    assert meta["llm_list"] == [llm]
    assert meta["image_list"] == ["nano_banana_2.yaml"]
    assert meta["video_list"] == ["veo_3_1.yaml", wan]
    assert meta["split_point"] == "none" and meta["keep_shared"] is False
    assert [entry[:2] for entry in meta["scripts"]] == [[SCRIPT_ID, synth.SCRIPT_ZH]]
    assert meta["style"] == "动漫风格"
    assert {k: meta[k] for k in STANDARD} == STANDARD
    runs = sorted(batch_dir.glob(f"*__{SCRIPT_ID}"))
    assert len(runs) == 2
    for run_dir in runs:
        run_cfg = yaml.safe_load((run_dir / ".temp_config.yaml").read_text(encoding="utf-8"))
        assert {k: run_cfg[k] for k in STANDARD} == STANDARD


def test_export_splits_hyphenated_component_names_with_batch_meta(tmp_path, run_batch):
    llm = _component(tmp_path, "llm", "gpt_5_5.yaml", "gpt-5.5.yaml")
    wan = _component(tmp_path, "video", "wan_3_0.yaml", "wan-3.0.yaml")
    batch_dir = run_batch([llm], ["nano_banana_2.yaml"], ["veo_3_1.yaml", wan])

    res = export_samples([str(batch_dir)], ExportOptions())
    (report,) = res.batches
    assert report.stages == ("video", "episode")
    assert "_batch_meta.json" in report.reason
    assert sorted({s["video_model"] for s in res.samples}) == ["veo_3_1", "wan-3.0"]
    assert {s["paradigm"] for s in res.samples} == {"fflf2v"}
    assert not res.warnings and not res.notes["model_names_from_config"]

    os.remove(batch_dir / "_batch_meta.json")
    res = export_samples([str(batch_dir)], ExportOptions())
    assert res.batches[0].stages == () and res.skips["stage_not_inferred"] == 2


def test_export_infers_image_stage_with_hyphenated_llm(tmp_path, run_batch):
    llm = _component(tmp_path, "llm", "gpt_5_5.yaml", "g-5.yaml")
    batch_dir = run_batch([llm], ["nano_banana_2.yaml", "seedream_5_pro.yaml"], ["veo_3_1.yaml"])

    res = export_samples([str(batch_dir)], ExportOptions())
    (report,) = res.batches
    assert report.stages == ("image",)
    assert "_batch_meta.json" in report.reason
    assert sorted({s["video_model"] for s in res.samples}) == ["nano_banana_2", "seedream_5_pro"]
