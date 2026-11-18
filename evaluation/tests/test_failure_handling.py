import asyncio
import json
import logging
import os
import re

import pytest

import dramachain.agents.tools as tools
from dramachain import pipeline
from dramachain.agents import master, subagent
from dramachain.agents.master import review_sample
from dramachain.agents.subagent import SubAgent
from dramachain.agents.tools import media
from dramachain.contract import Sample
from dramachain.judges import get_judge
from dramachain.judges.base import Judge, JudgeResponse
from dramachain.schema import select_active_dims

CJK = re.compile(r"[\u4e00-\u9fff]")


@pytest.fixture(autouse=True)
def _no_gpu_probe(monkeypatch):
    # 分卡与预热都会 import torch：这里用不上，在慢盘上却要几分钟
    monkeypatch.setattr(subagent, "pick_device", lambda: None)
    monkeypatch.setattr(tools, "warmup_perception", lambda need=None: {"warmed": False})


def _video_sample():
    return Sample(prompt_id="v", stage="video", paradigm="fflf2v", shot_scope="single",
                  prompt="中景，程默抬头望向门口", meta_info={"drama_id": "d", "has_dialogue": False})


def _storyboard_sample():
    return Sample(prompt_id="s", stage="storyboard", paradigm="fflf2v", shot_scope="single",
                  prompt="【镜头 1】全景，雨夜老街。", meta_info={"drama_id": "d"})


def _dim(sample, key):
    return next(d for d in select_active_dims(sample) if d["k"] == key)


def _tool_records(res):
    return {c["name"]: c for c in res.api_calls if c.get("type") == "tool"}


def _ok_output(name, *args, **kwargs):
    return {"tool": name, "desc": name, "output": {"available": True, "source": "stub", "value": 1}}


def _no_media(monkeypatch):
    # master 在 review() 里从 dramachain.agents.tools 按名导入；media 模块里的原函数也一并换掉
    for mod in (tools, media):
        monkeypatch.setattr(mod, "prepare_sample_media", lambda s: None)


def test_tool_error_is_recorded_and_the_dimension_is_still_judged(monkeypatch, caplog):
    def run_tool(name, sample, dim, media=None, marker=None):
        if name == "quality_metric":
            raise FileNotFoundError("weights not found")
        return _ok_output(name)

    monkeypatch.setattr(subagent, "run_tool", run_tool)
    monkeypatch.setattr(subagent, "_WARNED_TOOLS", set())
    s = _video_sample()
    dim = _dim(s, "V-A2")                      # 路由到 quality_metric / aesthetic_metric / style_csd
    with caplog.at_level(logging.WARNING, logger=subagent.__name__):
        for _ in range(2):
            res = asyncio.run(SubAgent(get_judge("mock")).evaluate(s, dim, media=None))
    assert res.score is not None
    rec = _tool_records(res)["quality_metric"]
    assert rec["ok"] is False and rec["skipped"] is True
    assert rec["reason"] == "tool error: FileNotFoundError: weights not found"
    evidence_tools = [c["tool"] for c in res.tool_calls]
    assert "quality_metric" not in evidence_tools and "aesthetic_metric" in evidence_tools
    warned = [r for r in caplog.records if "quality_metric" in r.getMessage()]
    assert len(warned) == 1 and warned[0].levelno == logging.WARNING


def test_tool_errors_leave_failed_dims_empty(monkeypatch):
    def run_tool(name, *args, **kwargs):
        raise ImportError(f"No module named {name}")

    monkeypatch.setattr(subagent, "run_tool", run_tool)
    _no_media(monkeypatch)
    rv = asyncio.run(review_sample(_video_sample(), get_judge("mock")))["review"]
    assert rv["failed_dims"] == [] and rv["error"] is None and not rv["execution_failed"]
    records = [c for g in rv["verdict"]["dims"].values() for d in g["L2"].values()
               for c in (d.get("api_calls") or []) if c.get("type") == "tool"]
    assert records and all(c["skipped"] and c["reason"].startswith("tool error: ImportError") for c in records)


def test_tool_visual_error_keeps_the_evidence(monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("draw failed")

    monkeypatch.setattr(subagent, "run_tool", _ok_output)
    monkeypatch.setattr(subagent, "build_tool_visual", boom)
    s = _video_sample()
    res = asyncio.run(SubAgent(get_judge("mock")).evaluate(s, _dim(s, "V-A1"), media=None))
    assert res.score is not None and [c["tool"] for c in res.tool_calls] == ["quality_metric"]
    rec = _tool_records(res)["quality_metric"]
    assert rec["ok"] is True and "visual" not in rec


class _FailingJudge(Judge):
    """每次判分都优雅失败（score=None），模拟模型服务连不上。"""
    marker = "failing"

    async def judge(self, req):
        return JudgeResponse(score=None, reason="模型没有给分",
                             metrics={"error": "ConnectError: connection refused"})


class _PartialJudge(_FailingJudge):
    async def judge(self, req):
        if req.dim["k"] == "S-A1":
            return JudgeResponse(score=4, reason="ok")
        return await super().judge(req)


class _RaisingJudge(Judge):
    marker = "raising"

    async def judge(self, req):
        raise RuntimeError("boom")


def _run_storyboard(tmp_path, monkeypatch, judge):
    monkeypatch.setattr(subagent, "route_tools", lambda dim: ["vlm_judge"])     # 不跑取证工具
    _no_media(monkeypatch)
    monkeypatch.setattr(pipeline, "get_judge", lambda name, marker=None: judge)
    p = tmp_path / "in.jsonl"
    p.write_text(json.dumps({"prompt_id": "s", "stage": "storyboard", "prompt": "【镜头 1】全景，雨夜老街。",
                             "meta_info": {"drama_id": "d"}}) + "\n", encoding="utf-8")
    index = asyncio.run(pipeline.run_pipeline(str(p), out_dir=str(tmp_path / "out"), models=[judge.marker]))
    sub = index["dramas"][0]["subtasks"][0]
    with open(os.path.join(sub["dir"], "result.jsonl"), encoding="utf-8") as f:
        return json.loads(f.readline())["review"], sub


def test_sample_whose_every_dimension_failed_counts_as_failed(tmp_path, monkeypatch):
    rv, sub = _run_storyboard(tmp_path, monkeypatch, _FailingJudge())
    assert rv["execution_failed"] is True and sub["n_failed"] == 1
    assert rv["verdict"]["dims"]                                   # 保留 verdict 供排查
    n = len(rv["failed_dims"])
    assert n == len(select_active_dims(_storyboard_sample()))
    assert all(f["error"] == "judge call failed: ConnectError: connection refused" for f in rv["failed_dims"])
    assert rv["error"] == f"{n} dimension(s) failed: " + ", ".join(f["k"] for f in rv["failed_dims"])


def test_sample_with_some_scored_dimensions_is_not_failed(tmp_path, monkeypatch):
    rv, sub = _run_storyboard(tmp_path, monkeypatch, _PartialJudge())
    assert rv["execution_failed"] is False and sub["n_failed"] == 0
    assert "S-A1" not in [f["k"] for f in rv["failed_dims"]] and rv["failed_dims"]


def test_sample_whose_every_subagent_raised_has_an_english_error(tmp_path, monkeypatch):
    rv, sub = _run_storyboard(tmp_path, monkeypatch, _RaisingJudge())
    assert rv["execution_failed"] is True and sub["n_failed"] == 1
    assert rv["error"].startswith("S-A1: RuntimeError: boom; ") and not CJK.search(rv["error"])


def test_master_releases_sample_media_when_the_review_ends(monkeypatch):
    released = []
    monkeypatch.setattr(tools, "release_sample_media", lambda s: released.append(s.prompt_id), raising=False)
    monkeypatch.setattr(subagent, "route_tools", lambda dim: ["vlm_judge"])
    _no_media(monkeypatch)
    asyncio.run(review_sample(_storyboard_sample(), get_judge("mock")))
    assert released == ["s"]

    def boom(*args, **kwargs):
        raise RuntimeError("aggregation failed")

    monkeypatch.setattr(master.scoring, "parse_verdict", boom)
    with pytest.raises(RuntimeError, match="aggregation failed"):
        asyncio.run(review_sample(_storyboard_sample(), get_judge("mock")))
    assert released == ["s", "s"]                 # 中途抛异常也要释放


def test_review_errors_are_english():
    assert master.failed_dims_error([{"k": "V-A1"}, {"k": "V-B1"}]) == "2 dimension(s) failed: V-A1, V-B1"
    s = Sample(prompt_id="x", stage="episode", shot_scope="cross")          # 成片没有跨镜维度
    rv = asyncio.run(review_sample(s, get_judge("mock"), use_tools=False))["review"]
    assert rv["execution_failed"] is True and rv["error"] == "no active dimensions (stage=episode, scope=cross)"
