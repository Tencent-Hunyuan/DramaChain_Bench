import asyncio
import hashlib
import json
import os

import pytest

from dramachain import contract, pipeline
from dramachain.agents import master
from dramachain.contract import Review, Sample
from dramachain.judges.base import Judge, JudgeResponse
from dramachain.schema import select_active_dims

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLES = os.path.join(ROOT, "examples", "samples.jsonl")


def test_load_samples_resolves_relative_media(tmp_path):
    (tmp_path / "media").mkdir()
    (tmp_path / "media" / "v.mp4").write_bytes(b"x")
    p = tmp_path / "in.jsonl"
    p.write_text(json.dumps({"prompt_id": "a", "stage": "video", "video_res_url": "media/v.mp4",
                             "meta_info": {"cross_shot_videos": [{"shot_id": "0", "url": "media/v.mp4"}]}}) + "\n")
    s = pipeline.load_samples(str(p))[0]
    assert s.video_res_url == str(tmp_path / "media" / "v.mp4")
    assert s.meta_info["cross_shot_videos"][0]["url"] == str(tmp_path / "media" / "v.mp4")


def test_models_for_uses_stage_defaults():
    s = Sample(prompt_id="a", stage="storyboard")
    assert pipeline.models_for(s, None) == ["gpt-5.6-sol"]
    assert pipeline.models_for(s, ["m1", "m2"]) == ["m1", "m2"]


def _result(score_a1, score_a2):
    dims = {"V-A": {"l1_name": "画质", "axis": "Q", "L1_score": None, "L2": {
        "V-A1": {"k": "V-A1", "name": "技术质量", "axis": "Q", "tier": "T2", "score": score_a1, "loss_mask": False},
        "V-A2": {"k": "V-A2", "name": "美学", "axis": "Q", "tier": "T2", "score": score_a2, "loss_mask": False}}}}
    return {"prompt_id": "a", "stage": "video", "review": {"execution_failed": False, "error": None,
            "verdict": {"dims": dims, "overall": {}},
            "usage_main_agent": {"prompt_tokens": 1, "completion_tokens": 1},
            "usage_subagents": {"prompt_tokens": 2, "completion_tokens": 2}}}


def test_merge_reviews_averages_l2_and_reaggregates():
    s = Sample(prompt_id="a", stage="video")
    merged = pipeline.merge_reviews(s, [_result(4, 2), _result(2, 4)], ["m1", "m2"])
    l2 = merged["review"]["verdict"]["dims"]["V-A"]["L2"]
    assert l2["V-A1"]["score"] == 3 and l2["V-A2"]["score"] == 3
    assert l2["V-A1"]["metrics"]["ensemble"] == {"m1": 4, "m2": 2}
    assert merged["review"]["verdict"]["overall"]["score"] == 3
    assert [r["model"] for r in merged["review"]["ensemble"]] == ["m1", "m2"]


def test_run_pipeline_mock_on_examples(tmp_path):
    index = asyncio.run(pipeline.run_pipeline(EXAMPLES, out_dir=str(tmp_path), mode="mock"))
    n = sum(1 for line in open(EXAMPLES, encoding="utf-8") if line.strip())
    assert index["mode"] == "mock" and index["total_samples"] == n
    rows = [json.loads(line) for d, _, fs in os.walk(tmp_path) for f in fs if f == "result.jsonl"
            for line in open(os.path.join(d, f), encoding="utf-8")]
    assert len(rows) == n and all(r["mode"] == "mock" for r in rows)
    summary = json.load(open(next(os.path.join(d, f) for d, _, fs in os.walk(tmp_path)
                                  for f in fs if f == "summary.json"), encoding="utf-8"))
    assert set(summary) == {"n", "n_failed", "avg_overall", "prompt_tokens", "completion_tokens"}


def _rows(out_dir):
    return [json.loads(line) for d, _, fs in sorted(os.walk(out_dir)) for f in fs if f == "result.jsonl"
            for line in open(os.path.join(d, f), encoding="utf-8")]


def test_load_samples_leaves_urls_absolute_and_missing_paths(tmp_path):
    (tmp_path / "a.png").write_bytes(b"x")
    refs = ["https://example.com/a.png", "file:///videos/a.png", "data:image/png;base64,AAAA",
            "missing/b.png", str(tmp_path / "a.png")]
    p = tmp_path / "in.jsonl"
    p.write_text(json.dumps({"prompt_id": "a", "stage": "image", "reference_urls": refs}) + "\n")
    assert pipeline.load_samples(str(p))[0].reference_urls == refs


def test_merge_reviews_skips_failed_models_and_keeps_dims_any_model_scored():
    s = Sample(prompt_id="a", stage="video")
    crashed = {"prompt_id": "a", "stage": "video", "review": {
        "execution_failed": True, "error": "boom", "verdict": {"dims": {}, "overall": {}},
        "usage_main_agent": {"prompt_tokens": 5, "completion_tokens": 5}, "usage_subagents": {}}}
    partial = _result(4, 2)                         # V-A2 在这个模型里判分失败，verdict 里没有它
    del partial["review"]["verdict"]["dims"]["V-A"]["L2"]["V-A2"]
    partial["review"]["failed_dims"] = [{"k": "V-A2", "name": "美学", "error": "timeout"}]
    partial["review"]["error"] = master.failed_dims_error(partial["review"]["failed_dims"])
    merged = pipeline.merge_reviews(s, [crashed, partial, _result(2, 4)], ["m0", "m1", "m2"])
    review = merged["review"]
    l2 = review["verdict"]["dims"]["V-A"]["L2"]
    assert l2["V-A1"]["metrics"]["ensemble"] == {"m1": 4, "m2": 2}
    assert l2["V-A2"]["score"] == 4 and l2["V-A2"]["metrics"]["ensemble"] == {"m2": 4}
    assert review["failed_dims"] == [] and review["error"] is None and not review["execution_failed"]
    assert [e["model"] for e in review["ensemble"]] == ["m0", "m1", "m2"]
    assert review["usage_main_agent"]["prompt_tokens"] == 5 + 1 + 1
    assert review["model_marker"] == "m0,m1,m2"

    all_failed = pipeline.merge_reviews(s, [crashed, crashed], ["m0", "m1"])["review"]
    assert all_failed["execution_failed"] and len(all_failed["ensemble"]) == 2


def test_merge_reviews_sums_usage_fields_and_uses_master_error_format():
    s = Sample(prompt_id="a", stage="video")
    first, second = _result(4, 2), _result(2, 4)
    del first["review"]["verdict"]["dims"]["V-A"]["L2"]["V-A2"]     # 第二个模型补上了 V-A2，V-B1 谁都没评出
    first["review"]["failed_dims"] = [{"k": "V-A2", "name": "美学", "error": "timeout"},
                                      {"k": "V-B1", "name": "主体", "error": "timeout"}]
    first["review"]["error"] = master.failed_dims_error(first["review"]["failed_dims"])
    for r, m in ((first, "m1"), (second, "m2")):
        r["review"]["usage_main_agent"]["model"] = m
        r["review"]["usage_subagents"]["calls"] = 3
        r["review"]["n_subagent_calls"] = 3
    review = pipeline.merge_reviews(s, [first, second], ["m1", "m2"])["review"]
    assert review["failed_dims"] == [{"k": "V-B1", "name": "主体", "error": "timeout"}]
    assert review["error"] == "1 dimension(s) failed: V-B1" == master.failed_dims_error(review["failed_dims"])
    assert review["usage_main_agent"] == {"prompt_tokens": 2, "completion_tokens": 2, "model": "m1,m2"}
    assert review["usage_subagents"] == {"prompt_tokens": 4, "completion_tokens": 4, "calls": 6}
    assert review["n_subagent_calls"] == 6


def test_run_pipeline_agentic_builds_each_judge_once_and_averages(tmp_path, monkeypatch):
    built, calls = [], []

    class FakeJudge:
        def __init__(self, marker):
            self.marker, self.closed = marker, False
            built.append(self)

        async def aclose(self):
            self.closed = True

    async def fake_review(s, judge, **kw):
        calls.append((judge.marker, kw))
        out = _result(4, 2) if judge.marker == "m1" else _result(2, 4)
        return {**out, "prompt_id": s.prompt_id, "stage": s.stage}

    monkeypatch.setattr(pipeline, "get_judge", lambda name, marker=None: FakeJudge(marker))
    monkeypatch.setattr(pipeline, "review_sample", fake_review)
    asyncio.run(pipeline.run_pipeline(EXAMPLES, out_dir=str(tmp_path), models=["m1", "m2"], stage="video",
                                      tool_concurrency=2))
    assert [j.marker for j in built] == ["m1", "m2"] and all(j.closed for j in built)
    assert len(calls) == 6
    assert all(kw == {"parallel_tool_concurrency": 2, "model_marker": m} for m, kw in calls)
    rows = _rows(tmp_path)
    assert len(rows) == 3 and all(r["mode"] == "agentic" and r["models"] == ["m1", "m2"] for r in rows)
    assert list(rows[0]) == ["prompt_id", "stage", "mode", "models", "review"]
    assert rows[0]["review"]["verdict"]["dims"]["V-A"]["L2"]["V-A1"]["score"] == 3
    assert [e["model"] for e in rows[0]["review"]["ensemble"]] == ["m1", "m2"]


def _sha8(text):
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:8]


def test_output_dirs_ignore_path_separators_in_ids(tmp_path):
    p = tmp_path / "in.jsonl"
    p.write_text(json.dumps({"prompt_id": "a", "stage": "storyboard", "prompt": "x", "video_model": "org/model",
                             "meta_info": {"drama_id": "../escape"}}) + "\n", encoding="utf-8")
    index = asyncio.run(pipeline.run_pipeline(str(p), out_dir=str(tmp_path / "out"), mode="mock"))
    sub = index["dramas"][0]["subtasks"][0]
    assert index["dramas"][0]["drama_id"] == "../escape" and sub["subtask_id"] == "storyboard__single__org/model"
    assert sub["dir"] == os.path.join(str(tmp_path / "out"), ".._escape-" + _sha8("../escape"), "subtasks",
                                      "storyboard__single__org_model-" + _sha8("storyboard__single__org/model"))
    assert os.path.isfile(os.path.join(sub["dir"], "result.jsonl")) and not (tmp_path / "escape").exists()


def test_sanitized_dir_names_do_not_collide(tmp_path):
    p = tmp_path / "in.jsonl"
    rows = [{"prompt_id": f"p{i}", "stage": "storyboard", "prompt": "x", "video_model": vm,
             "meta_info": {"drama_id": "d"}} for i, vm in enumerate(("a/b", "a_b"))]
    p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    index = asyncio.run(pipeline.run_pipeline(str(p), out_dir=str(tmp_path / "out"), mode="mock"))
    dirs = {st["subtask_id"]: st["dir"] for st in index["dramas"][0]["subtasks"]}
    assert os.path.basename(dirs["storyboard__single__a_b"]) == "storyboard__single__a_b"     # 原名可用时不改
    assert dirs["storyboard__single__a/b"] != dirs["storyboard__single__a_b"]
    for d in dirs.values():
        with open(os.path.join(d, "result.jsonl"), encoding="utf-8") as f:
            assert len(f.readlines()) == 1


def test_run_pipeline_records_a_crashing_sample_as_failed(tmp_path, monkeypatch):
    real = pipeline.review_sample

    async def flaky(s, judge, **kw):
        if s.stage == "episode":
            raise RuntimeError("boom")
        return await real(s, judge, **kw)

    monkeypatch.setattr(pipeline, "review_sample", flaky)
    asyncio.run(pipeline.run_pipeline(EXAMPLES, out_dir=str(tmp_path), mode="mock"))
    rows = _rows(tmp_path)
    episode = [r for r in rows if r["stage"] == "episode"]
    others = [r for r in rows if r["stage"] != "episode"]
    assert len(episode) == 1 and episode[0]["models"] == ["mock"]
    assert episode[0]["review"]["execution_failed"] and episode[0]["review"]["error"] == "RuntimeError: boom"
    assert len(rows) == 9 and not any(r["review"]["execution_failed"] for r in others)
    assert list(episode[0]) == list(others[0])          # 失败记录与正常记录同一套字段


def test_result_record_is_the_single_record_head():
    s = Sample(prompt_id="p", stage="image", paradigm="fflf2v", video_model="m", meta_info={"drama_id": "d"})
    rec = contract.result_record(s, Review(error="x"))
    assert list(rec) == ["prompt_id", "stage", "paradigm", "shot_scope", "video_model", "drama_id", "review"]
    assert rec["drama_id"] == "d" and rec["review"]["error"] == "x"


def test_mock_run_reports_zero_tokens(tmp_path):
    index = asyncio.run(pipeline.run_pipeline(EXAMPLES, out_dir=str(tmp_path), mode="mock"))
    subtasks = [st for d in index["dramas"] for st in d["subtasks"]]
    assert subtasks
    for st in subtasks:
        with open(os.path.join(st["dir"], "summary.json"), encoding="utf-8") as f:
            summary = json.load(f)
        assert summary["prompt_tokens"] == 0 and summary["completion_tokens"] == 0


def test_agentic_token_totals_count_only_real_calls(tmp_path, monkeypatch):
    class CountingJudge(Judge):
        def __init__(self, marker):
            self.marker = marker

        async def plan(self, sample, dims, media=None):
            return {}, [{"type": "vlm", "ok": True, "usage": {"prompt_tokens": 7, "completion_tokens": 1}}]

        async def judge(self, req):
            return JudgeResponse(score=4, tags=["x"], reason="ok",
                                 usage={"prompt_tokens": 10, "completion_tokens": 3})

    real = pipeline.review_sample

    async def without_tools(s, judge, **kw):             # 不跑媒体预处理与取证工具
        return await real(s, judge, **{**kw, "use_tools": False})

    monkeypatch.setenv("DRAMACHAIN_MASTER_PLAN", "1")
    monkeypatch.setattr(pipeline, "get_judge", lambda name, marker=None: CountingJudge(marker))
    monkeypatch.setattr(pipeline, "review_sample", without_tools)
    index = asyncio.run(pipeline.run_pipeline(EXAMPLES, out_dir=str(tmp_path), models=["m1"], stage="video"))
    samples = [s for s in pipeline.load_samples(EXAMPLES) if s.stage == "video"]
    n_dims = sum(len(select_active_dims(s)) for s in samples)
    subtasks = [st for d in index["dramas"] for st in d["subtasks"]]
    assert n_dims > 0
    assert sum(st["prompt_tokens"] for st in subtasks) == 7 * len(samples) + 10 * n_dims
    assert sum(st["completion_tokens"] for st in subtasks) == 1 * len(samples) + 3 * n_dims


def test_run_pipeline_closes_built_judges_when_a_later_one_fails(tmp_path, monkeypatch):
    built = []

    class FakeJudge:
        def __init__(self, marker):
            self.marker, self.closed = marker, False

        async def aclose(self):
            self.closed = True

    def fake_get_judge(name, marker=None):
        if marker == "m2":
            raise ValueError("model m2: unsupported adapter 'x'")
        built.append(FakeJudge(marker))
        return built[-1]

    monkeypatch.setattr(pipeline, "get_judge", fake_get_judge)
    with pytest.raises(ValueError, match="m2"):
        asyncio.run(pipeline.run_pipeline(EXAMPLES, out_dir=str(tmp_path), models=["m1", "m2"], stage="video"))
    assert [j.marker for j in built] == ["m1"] and built[0].closed
    assert not (tmp_path / "index.json").exists()


def test_run_pipeline_uses_given_samples(tmp_path):
    samples = pipeline.load_samples(EXAMPLES)
    index = asyncio.run(pipeline.run_pipeline(str(tmp_path / "missing.jsonl"), out_dir=str(tmp_path / "out"),
                                              mode="mock", stage="video", samples=samples))
    assert index["total_samples"] == 3 and len(samples) == 9
