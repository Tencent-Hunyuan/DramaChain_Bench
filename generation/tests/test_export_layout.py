"""导出：运行目录发现、媒体路径解析、组件名切分、配置读取与文件编码。"""
import json
import os
import shutil
import sys
from collections import Counter

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import export_synth as synth  # noqa: E402

from dramachain_agent.export import ExportInputError, ExportOptions, export_samples  # noqa: E402
from dramachain_agent.export.layout import (RefResolver, discover, infer_stages, load_run_config,  # noqa: E402
                                            parse_with_meta, read_simple_yaml, shot_indices, solve_branch_names,
                                            split_episode, three_way_splits)


def _export(paths, **kw):
    return export_samples(paths if isinstance(paths, list) else [paths], ExportOptions(**kw))


def _frames(res):
    return [s for s in res.samples if s["meta_info"].get("elem_kind") == "frame"]


# ---------------------------------------------------------------- 媒体路径


def test_resolver_order_and_forms(tmp_path):
    run = tmp_path / "b" / "run"
    front = synth.png(str(run / "character_portraits" / "0_A" / "front.png"))
    synth.png(str(run / "shots" / "1" / "first_frame.png"))
    resolver = RefResolver(str(run))
    for raw in ("character_portraits/0_A/front.png",                              # 相对运行目录
                "character_portraits\\0_A\\front.png",                            # Windows 分隔符
                ".working_dir/batch_runs/b/run/character_portraits/0_A/front.png",  # 相对启动目录
                "/elsewhere/old/run/character_portraits/0_A/front.png",           # 批次搬家前的绝对路径
                "C:\\gen\\b\\run\\character_portraits\\0_A\\front.png",           # 带盘符
                "file://" + front):
        ref = resolver.resolve(raw)
        assert ref is not None and ref.path == front and ref.rel == "character_portraits/0_A/front.png", raw
    assert resolver.resolve("shots\\1\\first_frame.png").rel == "shots/1/first_frame.png"
    assert resolver.unresolved == 0
    for raw in ("https://example.com/a.png", "data:image/png;base64,xx", "character_portraits/0_A/side.png", ""):
        assert resolver.resolve(raw) is None
    resolver.resolve("character_portraits/0_A/side.png")
    assert resolver.unresolved == 4


def test_resolver_uses_last_anchor_and_files_outside_the_run(tmp_path):
    run = tmp_path / "shots" / "b" / "run"
    target = synth.png(str(run / "shots" / "2" / "last_frame.png"))
    resolver = RefResolver(str(run))
    assert resolver.resolve(str(tmp_path / "gone" / "shots" / "b" / "run" / "shots" / "2" / "last_frame.png")
                            ).path == target
    outside = synth.png(str(tmp_path / "loose.png"))
    ref = resolver.resolve(outside)
    assert ref.path == outside and ref.rel == outside


@pytest.mark.parametrize("paradigm", ["fflf2v", "grid2v", "keyframe2v"])
@pytest.mark.parametrize("style", ["cwd", "windows"])
def test_keyframe_refs_with_cwd_relative_and_windows_paths(tmp_path, monkeypatch, paradigm, style):
    proj = tmp_path / "proj"
    batch = synth.make_batch(str(proj / ".working_dir" / "batch_runs"), paradigm=paradigm, video=("v.yaml",),
                             path_style=style, path_root=str(proj))
    first = json.dumps(synth.read_json(next(
        os.path.join(d, f) for d, _, fs in os.walk(batch) for f in fs if f.endswith(
            ("_selector_output.json", "composite_grid_prompt.json", "panel_0_prompt.json")))))
    assert str(proj) not in first
    for cwd in (str(proj), "/"):
        monkeypatch.chdir(cwd)
        frames = _frames(_export(batch, stage="image"))
        assert frames and all(s["meta_info"].get("ref_inputs_ordered") and s["meta_info"].get("kf_inputs")
                              for s in frames), cwd
        res = _export(batch, stage="video")
        assert all(s["reference_urls"] for s in res.samples if s["shot_scope"] == "single")
        assert not res.notes.get("ref_unresolved") and not res.notes.get("video_inputs_from_files")


def test_batch_moved_after_generation(tmp_path):
    src = synth.make_batch(str(tmp_path / "orig"), paradigm="multiref2v", video=("v.yaml",))
    dst = str(tmp_path / "moved" / os.path.basename(src))
    shutil.copytree(src, dst)
    shutil.rmtree(str(tmp_path / "orig"))
    res = _export(dst, stage="all")
    assert not res.notes.get("ref_unresolved")
    videos = [s for s in res.samples if s["stage"] == "video" and s["shot_scope"] == "single"]
    assert videos and all(len(s["meta_info"]["ref_inputs_ordered"]) == 2 for s in videos)
    assert all(p.startswith(dst) for s in res.samples for p in s["reference_urls"])


def test_unresolved_reference_frames_fall_back_to_files(tmp_path):
    run = synth.make_run(str(tmp_path / "a-b-c__s"), paradigm="fflf2v")
    idx_path = os.path.join(run, "shots", "1", "video_candidates", "index.json")
    idx = synth.read_json(idx_path)
    idx["reference_frames"] = ["shots/1/first_frame.png", "shots/1/missing_last.png"]
    synth.write_json(idx_path, idx)
    res = _export(run, stage="video")
    s = next(x for x in res.samples if x["prompt_id"] == "s__video__ep1__shot1__c")
    assert [os.path.relpath(p, run) for p in s["reference_urls"]] == ["shots/1/first_frame.png",
                                                                      "shots/1/last_frame.png"]
    assert res.notes["video_inputs_from_files"] == 1 and res.notes["ref_unresolved"] == 1


# ---------------------------------------------------------------- 配置与编码


def test_read_simple_yaml_parses_run_config(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text(
        "adaptive_duration: true\n"
        "chat_model:\n  init_args:\n    model: gpt-5.5\n    temperature: 0.4\n"
        "composite_grid: {enabled: false, strategy: keyframe2v}\n"
        "multiref:\n  enabled: 'yes'\n"
        "notes: |\n  enabled: true\n  more text\n"
        "smartref:\n  enabled: off  # comment\n"
        "supported_durations:\n- 4\n- 6\n"
        "title: \"a: b\"\n"
        "long: \"first line\n  continues: here\"\n"
        "after: 3\n", encoding="utf-8")
    cfg = read_simple_yaml(str(p))
    assert cfg["adaptive_duration"] is True
    assert cfg["chat_model"]["init_args"] == {"model": "gpt-5.5", "temperature": 0.4}
    assert cfg["composite_grid"] == {"enabled": False, "strategy": "keyframe2v"}
    assert cfg["multiref"] == {"enabled": "yes"}
    assert cfg["notes"] == "enabled: true\nmore text\n" and "enabled" not in cfg
    assert cfg["smartref"] == {"enabled": False}
    assert cfg["supported_durations"] == [4, 6]
    assert cfg["title"] == "a: b" and cfg["after"] == 3
    assert cfg["long"] == "first line continues: here" and "continues" not in cfg
    assert read_simple_yaml(str(tmp_path / "missing.yaml")) is None


def test_empty_or_foreign_run_config_counts_as_missing(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / ".temp_config.yaml").write_text("", encoding="utf-8")
    assert load_run_config(str(run)) is None
    (run / ".temp_config.yaml").write_text("foo: 1\nbar:\n  baz: 2\n", encoding="utf-8")
    assert load_run_config(str(run)) is None
    (run / ".temp_config.yaml").write_text("\ufeffchat_model:\n  init_args:\n    model: m\n", encoding="utf-8")
    assert load_run_config(str(run))["chat_model"]["init_args"]["model"] == "m"


def test_empty_config_does_not_force_grid(tmp_path):
    run = synth.make_run(str(tmp_path / "a-b-c__s"), paradigm="fflf2v", stop_after="llm_text")
    synth.write_text(os.path.join(run, ".temp_config.yaml"), "")
    res = _export(run, stage="storyboard")
    assert res.samples == [] and res.skips["paradigm_unknown"] == 1


def test_bom_json_and_undecodable_script(tmp_path):
    run = synth.make_run(str(tmp_path / "a-b-c__s"), paradigm="fflf2v")
    board = os.path.join(run, "storyboard.json")
    text = open(board, encoding="utf-8").read()
    with open(board, "w", encoding="utf-8-sig") as f:
        f.write(text)
    assert len(_export(run, stage="storyboard").samples) == 1
    with open(os.path.join(run, "script.txt"), "wb") as f:
        f.write(synth.SCRIPT_ZH.encode("gbk"))
    res = _export(run, stage="all")
    assert res.skips["undecodable_script"] == 2 and "no_script" not in res.skips
    assert {s["stage"] for s in res.samples} == {"image", "video"}
    assert all("lang" not in s["meta_info"] and "character_bios" not in s["meta_info"] for s in res.samples)


def test_undecodable_script_falls_back_to_batch_meta(tmp_path):
    batch = synth.make_batch(str(tmp_path), paradigm="fflf2v", video=("v.yaml",))
    run = os.path.join(batch, "gpt_5_5-nano_banana_2-v__sample_001")
    with open(os.path.join(run, "script.txt"), "wb") as f:
        f.write(synth.SCRIPT_ZH.encode("gbk"))
    res = _export(batch, stage="storyboard")
    assert len(res.samples) == 1 and res.samples[0]["meta_info"]["lang"] == "zh"


def test_only_numeric_shot_directories(tmp_path):
    run = synth.make_run(str(tmp_path / "a-b-c__s"), paradigm="fflf2v", n_shots=11)
    os.makedirs(os.path.join(run, "shots", "tmp_edit"))
    assert shot_indices(run) == [str(i) for i in range(11)]
    res = _export(run, stage="episode")
    assert len(res.samples) == 1 and not res.skips


# ---------------------------------------------------------------- 组件名切分


def test_three_way_splits_and_meta_parse():
    assert three_way_splits("a-b-c") == [("a", "b", "c")]
    assert len(three_way_splits("gpt-5.5-nano_banana_2-wan-3.0")) == 6
    assert three_way_splits("a-b") == []
    meta = {"llm_list": ["configs/components/llm/gpt-5.yaml"], "image_list": ["img-a.yaml"],
            "video_list": ["vid.yaml", "vid-b.yaml"]}
    assert parse_with_meta("gpt-5-img-a-vid-b__s_ep2", meta) == ("gpt-5", "img-a", "vid-b", "s_ep2")
    assert parse_with_meta("x-y-z__s", meta) is None
    assert split_episode("drama_x_ep3") == ("drama_x", 3) and split_episode("sample_001") == ("sample_001", 1)


def test_solver_uses_cartesian_structure_and_configs():
    heads = ["a-b-x-v", "a-x-v"]                      # LLM 取 a-b 与 a
    fps = {"a-b-x-v": ("L1", "I", "V"), "a-x-v": ("L2", "I", "V")}
    (sol,) = solve_branch_names(heads, fps)
    assert sol == {"a-b-x-v": ("a-b", "x", "v"), "a-x-v": ("a", "x", "v")}
    assert len(solve_branch_names(heads, {})) == 2   # 没有配置时 (a, b-x, v) 也说得通
    fixed_hyphen = ["gpt-5.5-nano_banana_2-veo_3_1", "gpt-5.5-nano_banana_2-wan-3.0"]
    assert len(solve_branch_names(fixed_hyphen, {})) == 2
    assert solve_branch_names(["a-b-c", "a-b-d", "x-y-z"], {}) == []


def test_batch_without_meta_and_hyphenated_llm_is_split_uniquely(tmp_path):
    batch = synth.make_batch(str(tmp_path), paradigm="fflf2v", llm=("gpt-5.5.yaml", "claude.yaml"),
                             video=("veo_3_1.yaml",), meta=False, stop_after="llm_text")
    res = _export(batch)
    assert res.batches[0].stages == ("storyboard",)
    assert sorted(s["video_model"] for s in res.samples) == ["claude", "gpt-5.5"]
    assert not res.warnings


def test_batch_without_meta_with_ambiguous_names_requires_stage(tmp_path):
    batch = synth.make_batch(str(tmp_path), paradigm="fflf2v", llm=("gpt-5.5.yaml",),
                             video=("veo_3_1.yaml", "wan-3.0.yaml"), meta=False)
    res = _export(batch)
    assert res.samples == [] and res.batches[0].stages == () and res.skips["stage_not_inferred"] == 2
    assert res.warnings and "--stage" in res.warnings[0]
    res = _export(batch, stage="video")
    assert sorted({s["video_model"] for s in res.samples}) == ["veo_3_1", "wan-3.0"]
    assert res.notes["model_names_from_config"] == 2


def test_batch_without_meta_and_a_deleted_branch(tmp_path):
    batch = synth.make_batch(str(tmp_path), paradigm="grid2v", image=("x.yaml", "y.yaml"), video=("v.yaml", "w.yaml"),
                             meta=False, stop_after="frames")
    shutil.rmtree(os.path.join(batch, "gpt_5_5-y-w__sample_001"))
    res = _export(batch)
    assert res.batches[0].stages == ("image",) and not res.warnings
    assert sorted({s["video_model"] for s in res.samples}) == ["x", "y"]


def test_batch_without_meta_image_varies_with_hyphenated_llm(tmp_path):
    batch = synth.make_batch(str(tmp_path), paradigm="grid2v", llm=("g-5.yaml",), image=("n.yaml", "s.yaml"),
                             video=("v.yaml",), meta=False, stop_after="frames")
    batches = discover([batch], Counter())
    assert batches[0].counts is None                 # (g, 5-n, v) 与 (g-5, n, v) 都与配置相符
    assert infer_stages(batches[0])[0] is None


# ---------------------------------------------------------------- 发现


def test_discover_recursive_parent_and_single_runs(tmp_path):
    synth.make_batch(str(tmp_path / "all_batches"), name="b1_00000001", paradigm="fflf2v")
    synth.make_batch(str(tmp_path / "all_batches" / "nested"), name="b2_00000002", paradigm="grid2v",
                     llm=("a.yaml", "b.yaml"), video=("v.yaml",))
    res = _export(str(tmp_path / "all_batches"))
    assert [(os.path.basename(b.path), b.stages) for b in res.batches] == [
        ("b1_00000001", ("video", "episode")), ("b2_00000002", ("storyboard",))]
    assert res.skips["shared_stage_dir"] == 2
    lone = synth.make_run(str(tmp_path / "loose" / "x-y-z__s"), paradigm="fflf2v")
    res = _export([lone, lone])
    assert len(res.batches) == 1 and res.batches[0].path is None and res.batches[0].runs == 1
    with pytest.raises(ExportInputError):
        _export(str(tmp_path / "nope"))


def test_single_run_joins_parent_batch_meta(tmp_path):
    batch = synth.make_batch(str(tmp_path), paradigm="fflf2v")
    run = os.path.join(batch, "gpt_5_5-nano_banana_2-veo_3_1__sample_001")
    res = _export(run)
    assert res.batches[0].path == batch and res.batches[0].stages == ("video", "episode")
    assert {s["video_model"] for s in res.samples} == {"veo_3_1"}
