"""契约：导出文件能被评测侧读取，且字段语义与评测侧的解析一致。

装了评测包 ``dramachain`` 时运行，否则跳过。
"""
import asyncio
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import export_synth as synth  # noqa: E402

from dramachain_agent.export import main  # noqa: E402

pipeline = pytest.importorskip("dramachain.pipeline")
schema = pytest.importorskip("dramachain.schema")
axes = pytest.importorskip("dramachain.schema.axes")
registry = pytest.importorskip("dramachain.schema.registry")
agentic = pytest.importorskip("dramachain.judges.agentic")
media = pytest.importorskip("dramachain.agents.tools.media")

PARADIGM_CASES = ["fflf2v", "grid2v", "keyframe2v", "multiref2v", "smartref"]


def _export(tmp_path, *extra, **batch_kw):
    batch_kw.setdefault("paradigm", "fflf2v")
    batch = synth.make_batch(str(tmp_path / "runs"), **batch_kw)
    out = tmp_path / "out" / "samples.jsonl"
    assert main(["--runs", batch, "--out", str(out), *extra]) == 0
    return batch, pipeline.load_samples(str(out))


def _dedup(urls, cap=8):
    out = []
    for u in urls:
        if u and u not in out:
            out.append(u)
    return out[:cap]


def _media_refs(sample):
    mi = sample.meta_info
    refs = list(sample.reference_urls) + ([sample.video_res_url] if sample.video_res_url else [])
    for key in ("output_frames", "cross_frames", "ref_inputs_ordered"):
        refs += list(mi.get(key) or [])
    for group in (mi.get("kf_inputs") or {}).values():
        refs += list(group)
    refs += [v["url"] for v in mi.get("cross_shot_videos") or []]
    return refs


def _has_video(sample):
    return bool(media._shot_specs(sample)) or bool(media._pick_video_url(sample))


@pytest.mark.parametrize("paradigm", PARADIGM_CASES)
@pytest.mark.parametrize("relative", [False, True])
def test_load_samples_accepts_export(tmp_path, paradigm, relative):
    extra = ["--stage", "all"] + (["--relative"] if relative else [])
    _, samples = _export(tmp_path, *extra, paradigm=paradigm)
    assert samples and len({s.prompt_id for s in samples}) == len(samples)
    stages = {st["key"] for st in axes.STAGES}
    for s in samples:
        assert s.stage in stages and s.shot_scope in ("single", "cross") and s.paradigm in axes.PARADIGMS
        assert s.drama_id == "sample_001" and s.meta_info["episode"] == 1
        assert s.video_model == s.meta_info["gen_model"]
        assert all(os.path.isabs(r) and os.path.isfile(r) for r in _media_refs(s)), s.prompt_id
        assert schema.select_active_dims(s), s.prompt_id
        if s.stage in ("video", "episode"):
            assert s.video_res_url
        if s.stage in ("storyboard", "episode"):
            assert "【人物小传】" in s.meta_info["script"]


@pytest.mark.parametrize("paradigm", PARADIGM_CASES)
def test_still_image_roles_match_the_evaluation_side(tmp_path, paradigm):
    """每类样本里哪些图是被评生成图、哪些是参考图，按评测侧自己的解析核对。"""
    _, samples = _export(tmp_path, "--stage", "all", paradigm=paradigm)
    seen = set()
    for s in samples:
        mi = s.meta_info
        gen, refs = media._split_still_urls(s, has_video=_has_video(s))
        kind = (s.stage, s.shot_scope, mi.get("elem_kind", ""))
        seen.add(kind)
        if kind[:2] == ("image", "single") and kind[2] in ("char", "scene", "element"):
            assert gen == _dedup(s.reference_urls) and refs == []
        elif kind == ("image", "single", "frame"):
            assert gen == _dedup(mi["output_frames"])
            assert refs == [u for u in _dedup(mi["ref_inputs_ordered"]) if u not in gen] and refs
            urls, labels = agentic._ref_input_urls(s)
            assert urls == _dedup(mi["ref_inputs_ordered"], cap=99) and len(labels) == len(urls)
        elif kind[:2] == ("image", "cross"):
            assert gen == _dedup(mi["cross_frames"]) and refs == []
        elif kind[:2] == ("video", "single"):
            assert gen == [] and refs == _dedup(s.reference_urls)
            assert mi.get("ref_inputs_ordered", []) == s.reference_urls
        elif kind[:2] == ("video", "cross"):
            assert gen == [] and refs == []
            assert agentic._video_urls(s) == [v["url"] for v in mi["cross_shot_videos"]]
        else:
            assert kind[:2] in (("storyboard", "single"), ("episode", "single")) and gen == [] and refs == []
    assert ("image", "single", "char") in seen and ("video", "single", "") in seen
    if paradigm not in ("multiref2v", "smartref"):
        assert ("image", "single", "frame") in seen and ("image", "cross", "cross_frames") in seen


@pytest.mark.parametrize("style", ["cwd", "windows"])
def test_keyframe_reference_inputs_resolve_for_recorded_path_styles(tmp_path, monkeypatch, style):
    proj = tmp_path / "proj"
    runs = proj / ".working_dir" / "batch_runs"
    outs = []
    for paradigm in ("fflf2v", "grid2v", "keyframe2v"):
        batch = synth.make_batch(str(runs), name=f"b_{paradigm}", paradigm=paradigm, video=("v.yaml",),
                                 path_style=style, path_root=str(proj))
        out = tmp_path / "out" / f"{paradigm}.jsonl"
        monkeypatch.chdir("/")
        assert main(["--runs", batch, "--out", str(out), "--stage", "image"]) == 0
        outs.append(out)
    frames = [s for out in outs for s in pipeline.load_samples(str(out)) if s.meta_info.get("elem_kind") == "frame"]
    assert len(frames) == 4 + 3 + 3
    for s in frames:
        urls, labels = agentic._ref_input_urls(s)
        assert urls and all(os.path.isfile(u) for u in urls) and all(labels), s.prompt_id


@pytest.mark.parametrize("batch_kw, stages", [
    ({"image": ("nano_banana_2.yaml", "seedream_5_pro.yaml"), "video": ("v.yaml",), "paradigm": "grid2v"}, {"image"}),
    ({"paradigm": "multiref2v"}, {"video", "episode"}),
])
def test_character_bios_available_with_default_stages(tmp_path, batch_kw, stages):
    _, samples = _export(tmp_path, **batch_kw)
    assert {s.stage for s in samples} == stages
    checked = [s for s in samples if s.stage in ("image", "video")]
    assert checked and all(agentic._character_bios(s) == synth.BIOS_ZH for s in checked)


@pytest.mark.parametrize("script", [
    synth.SCRIPT_ZH, synth.SCRIPT_EN, "", "【人物小传】\nA：甲\n【一个超过十二个字的很长很长的小节名】\nB",
    "前言\n【人物小传】A：甲；B：乙", "【人物小传】\n\n【正文】\n只有正文",
])
def test_bios_extraction_matches_the_evaluation_side(script):
    from dramachain_agent.export.rules import character_bios
    assert character_bios(script) == agentic.character_bios_from_script(script)


def test_relative_export_to_another_directory(tmp_path):
    batch = synth.make_batch(str(tmp_path / "a" / "runs"), paradigm="grid2v")
    out = tmp_path / "b" / "exports" / "samples.jsonl"
    assert main(["--runs", batch, "--out", str(out), "--stage", "all", "--relative"]) == 0
    with open(out, encoding="utf-8") as f:
        assert '"/' not in f.read()
    samples = pipeline.load_samples(str(out))
    assert samples and all(os.path.isabs(r) and os.path.isfile(r) for s in samples for r in _media_refs(s))


def test_dialogue_and_multi_image_gating(tmp_path):
    _, samples = _export(tmp_path, "--stage", "all", paradigm="grid2v")
    by_id = {s.prompt_id: s for s in samples}
    with_line = by_id["sample_001__video__ep1__shot1__veo_3_1"]
    without = by_id["sample_001__video__ep1__shot0__veo_3_1"]
    assert registry.has_dialogue(with_line) and not registry.has_dialogue(without)
    assert "V-B3" in {d["k"] for d in schema.select_active_dims(with_line)}
    grid_frame = next(s for pid, s in by_id.items() if pid.startswith("sample_001__image__ep1__shotframe_0__"))
    assert registry.has_multi_img(grid_frame)


def test_mock_evaluation_runs_on_export(tmp_path):
    batch = synth.make_batch(str(tmp_path / "runs"), paradigm="smartref")
    out = tmp_path / "samples.jsonl"
    assert main(["--runs", batch, "--out", str(out), "--stage", "all"]) == 0
    samples = pipeline.load_samples(str(out))
    index = asyncio.run(pipeline.run_pipeline(str(out), out_dir=str(tmp_path / "eval"), mode="mock"))
    subtasks = [st for d in index["dramas"] for st in d["subtasks"]]
    assert index["total_samples"] == len(samples) == sum(st["n"] for st in subtasks)
    assert all(st["n_failed"] == 0 for st in subtasks)
