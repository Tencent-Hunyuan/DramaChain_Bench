"""导出：各类样本、四种范式、跳过规则、阶段推断、prompt_id 与人物小传（合成运行目录）。"""
import json
import os
import shutil
import sys
from collections import Counter

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import export_synth as synth  # noqa: E402

from dramachain_agent.export import PARADIGMS, ExportOptions, ExportUsageError, export_samples  # noqa: E402
from dramachain_agent.export.layout import discover, infer_stages  # noqa: E402
from dramachain_agent.export.rules import (anchored_prompt, character_bios, content_type_of,  # noqa: E402
                                           format_storyboard, has_dialogue, keyframe_prompt, lang_of,
                                           paradigm_from_config, ref_label, strip_scene_ids, video_prompt)


def _export(paths, **kw):
    return export_samples(paths if isinstance(paths, list) else [paths], ExportOptions(**kw))


def _by_id(samples):
    return {s["prompt_id"]: s for s in samples}


def _rel(sample_paths, run_dir):
    return [os.path.relpath(p, run_dir) for p in sample_paths]


def _run(tmp_path, name="gpt_5_5-nano_banana_2-veo_3_1__sample_001", **kw):
    return synth.make_run(str(tmp_path / name), **kw)


# ---------------------------------------------------------------- 纯函数


def test_format_storyboard_renders_numbered_shots():
    text = format_storyboard([{"idx": 0, "visual_desc": " 雨夜街口 ", "audio_desc": "[Speaker] A: hi"},
                              {"idx": 4, "visual_desc": "推门"}, {"visual_desc": "无编号"}, "bad"])
    assert text == "【镜头 1】\n画面：雨夜街口\n\n【镜头 5】\n画面：推门\n\n【镜头 3】\n画面：无编号"
    assert format_storyboard(None) == ""


def test_strip_scene_ids_lang_and_bios():
    assert strip_scene_ids("[Element_SD_1a2B3c] 便利店（夜）：雨") == "便利店（夜）：雨"
    assert strip_scene_ids("[Element_Store] keep") == "[Element_Store] keep"
    assert lang_of("林夏：门口滑") == "zh" and lang_of("MARA: who is there?") == "en" and lang_of("") is None
    assert character_bios(strip_scene_ids(synth.SCRIPT_ZH)) == synth.BIOS_ZH
    assert character_bios("【人物小传】\nA：甲") == "A：甲"
    assert character_bios(synth.SCRIPT_EN) == ""


@pytest.mark.parametrize("style, expected", [
    ("动漫风格", "anime"), ("二次元番剧", "anime"), ("写实，真人风格，电影级光影", "live_action"),
    ("cinematic, photorealistic", "live_action"), ("动漫风格，非写实、非真人实拍", "anime"),
    ("动漫风格，电影级光影", "anime"), ("非动漫，真人实拍", "live_action"), ("no anime, live action", "live_action"),
    ("水彩插画", "anime"), ("", "anime"),
])
def test_content_type_keywords(style, expected):
    assert content_type_of(style) == expected


def test_has_dialogue_reads_shot_and_cut_audio():
    assert has_dialogue({"audio_desc": "[Speaker] 林夏 (平静): 走吧"})
    assert has_dialogue({"audio_desc": "", "internal_cuts": [{"audio_desc": "[Sound Effect] 雨"},
                                                             {"audio_desc": "[Speaker] 陈叔: 等等"}]})
    assert not has_dialogue({"audio_desc": "[Sound Effect] 雨声"})
    assert not has_dialogue(None)


@pytest.mark.parametrize("config, expected", [
    ({}, "grid2v"),
    ({"composite_grid": None}, "grid2v"),
    ({"composite_grid": {}}, "grid2v"),
    ({"composite_grid": {"enabled": False}}, "fflf2v"),
    ({"composite_grid": {"enabled": True, "strategy": "keyframe2v"}}, "keyframe2v"),
    ({"composite_grid": {"strategy": "KeyFrame2V"}}, "keyframe2v"),
    ({"composite_grid": {"enabled": True, "strategy": "bogus"}}, "grid2v"),
    ({"multiref": {"enabled": True}}, "multiref2v"),
    ({"multiref": {"enabled": True}, "composite_grid": {"enabled": True}}, "multiref2v"),
    ({"smartref": {"enabled": True}, "composite_grid": {"enabled": False}}, "multiref2v"),
    ({"ff_lf_mode": {"enabled": True}, "composite_grid": {"enabled": False}}, "fflf2v"),
    ({"ff_lf_mode": {"enabled": True}}, "grid2v"),
])
def test_paradigm_from_config_follows_pipeline_defaults(config, expected):
    assert paradigm_from_config(config) == expected


def test_keyframe_and_video_prompts():
    shot = {"internal_cuts": [
        {"cut_idx": 1, "visual_desc": "第二格", "motion_desc": "陈叔推门<<<image_2>>>",
         "audio_desc": "[Speaker] 陈叔: 还营业？\n[Sound Effect] 门铃"},
        {"cut_idx": 0, "visual_desc": "第一格", "motion_desc": "林夏抬头"}],
        "motion_desc": "整体运动", "ff_desc": "首帧"}
    assert keyframe_prompt(shot, "grid2v") == "【宫格 Panel #1 / 共2】\n第二格\n\n【宫格 Panel #2 / 共2】\n第一格"
    assert keyframe_prompt(shot, "keyframe2v").startswith("【关键帧 #1 / 共2】")
    assert keyframe_prompt({"internal_cuts": [{"visual_desc": "唯一"}]}) == "唯一"
    assert keyframe_prompt({"ff_desc": "首帧描述"}) == "首帧描述"
    assert video_prompt(shot, "grid2v") == ("Cut 1：\n林夏抬头\n\nCut 2：\n陈叔推门\n[Sound Effect] 门铃\n"
                                            "[Speaker] 陈叔: 还营业？")
    standard = {"motion_desc": "林夏抬头<<<image_1>>>，说：\"走吧\"\n[Speaker] 林夏: 走吧\n[Sound Effect] 风声"}
    assert video_prompt(standard, "fflf2v") == "林夏抬头，说：\"走吧\""


@pytest.mark.parametrize("tail", [
    "\n\nVoice Style\n林夏: 清亮\n\n视频风格要求：动漫风格\n\nno music. no subtitles.",
    "\n\n视频风格要求：动漫风格\n\nno music. no subtitles.",
    "\n\nAudio: [Speaker] 林夏: 走吧\n\nno music. no subtitles.",
    "\n\nno music. no subtitles.",
    "",
])
def test_anchored_prompt_drops_pipeline_boilerplate(tail):
    body = "林夏<<<image_1>>>站在 <<< image_2 >>>门口。"
    assert anchored_prompt(body + tail) == "林夏[Image 1]站在 [Image 2]门口。"
    fallback = "This shot uses 2 reference image(s):\n  <<<image_1>>>: 林夏\n  <<<image_2>>>: 便利店\n林夏走进店里"
    assert anchored_prompt(fallback + tail) == ("This shot uses 2 reference image(s):\n [Image 1]: 林夏\n"
                                                " [Image 2]: 便利店\n林夏走进店里")


def test_ref_labels():
    names = {"Element_Store": "便利店"}
    assert ref_label("character_portraits/0_林夏/side.png", names) == "<林夏>侧面"
    assert ref_label("character_portraits/0_林夏/front_candidates/candidate_1.png", names) == "<林夏>正面"
    assert ref_label("key_elements/scenes/Element_Store/front.png", names) == "<便利店>"
    assert ref_label("key_elements/props/Element_Old_Key/front.png", names) == "<Old Key>"
    assert ref_label("shots/3/first_frame_candidates/candidate_0.png", names, shot="3") == "<首帧>"
    assert ref_label("shots/2/first_frame.png", names, shot="3") == "<上一镜首帧>"
    assert ref_label("shots/2/last_frame.png", names, shot="3") == "<上一镜尾帧>"
    assert ref_label("shots/3/first_frame.png", names, shot="3") == "<首帧>"
    assert ref_label("/srv/shots/b/run/shots/3/first_frame.png", names, shot="3") == "<首帧>"
    assert ref_label("shots/3/last_frame.png", names, "video") == "<尾帧>"
    assert ref_label("shots/3/composite_grid.png", names, "video") == "<宫格图>"
    assert ref_label("shots/3/grid_panels/panel_1.png", names, "video") == "<关键帧>"
    assert ref_label("shots/3/inherit_candidates/seg_0.png", names) == "<上一镜末帧>"
    assert ref_label("script_reference_images/a.png", names) == ""


# ---------------------------------------------------------------- 各类样本


def test_storyboard_sample(tmp_path):
    run = _run(tmp_path, paradigm="fflf2v")
    (s,) = _export(run, stage="storyboard").samples
    assert s["prompt_id"] == "sample_001__storyboard__ep1__shotall__gpt_5_5"
    assert (s["stage"], s["shot_scope"], s["paradigm"]) == ("storyboard", "single", "fflf2v")
    assert s["prompt"].startswith("【镜头 1】\n画面：镜头0：林夏")
    assert s["video_model"] == s["meta_info"]["gen_model"] == "gpt_5_5"
    mi = s["meta_info"]
    assert "[Element_SD_" not in mi["script"] and "【人物小传】" in mi["script"]
    assert mi["has_dialogue"] is True and mi["shot_id"] == "all" and "character_bios" not in mi
    assert (mi["drama_id"], mi["episode"], mi["lang"], mi["content_type"]) == ("sample_001", 1, "zh", "anime")
    assert s["reference_urls"] == [] and s["video_res_url"] == ""


def test_storyboard_without_storyboard_json_is_skipped(tmp_path):
    run = _run(tmp_path, stop_after="llm_text")
    os.remove(os.path.join(run, "storyboard.json"))
    res = _export(run, stage="storyboard")
    assert res.samples == [] and res.skips["no_storyboard"] == 1


def test_image_character_and_element_samples(tmp_path):
    run = _run(tmp_path, paradigm="multiref2v")
    samples = _by_id(_export(run, stage="image").samples)
    char = samples["sample_001__image__ep1__shotchar_林夏__nano_banana_2"]
    assert _rel(char["reference_urls"], run) == ["character_portraits/0_林夏/front.png",
                                                 "character_portraits/0_林夏/side.png",
                                                 "character_portraits/0_林夏/back.png"]
    assert char["prompt"] == "二十多岁，短发，深蓝色围裙" and char["meta_info"]["elem_kind"] == "char"
    assert char["meta_info"]["elem_name"] == "林夏" and char["paradigm"] == "multiref2v"
    scene = samples["sample_001__image__ep1__shotscene_便利店__nano_banana_2"]
    prop = samples["sample_001__image__ep1__shotelement_雨伞__nano_banana_2"]
    assert _rel(scene["reference_urls"], run) == ["key_elements/scenes/Element_Store/front.png"]
    assert _rel(prop["reference_urls"], run) == ["key_elements/props/Element_Umbrella/front.png"]
    assert prop["meta_info"]["elem_kind"] == "element" and prop["prompt"] == "一把折断了伞骨的黑伞"
    assert not any("路人" in pid for pid in samples)
    assert not any(s["shot_scope"] == "cross" for s in samples.values())


def test_image_frames_fflf_split_first_and_last(tmp_path):
    run = _run(tmp_path, paradigm="fflf2v")
    samples = _by_id(_export(run, stage="image").samples)
    first = samples["sample_001__image__ep1__shotframe_1_ff__nano_banana_2"]
    last = samples["sample_001__image__ep1__shotframe_1_lf__nano_banana_2"]
    assert "sample_001__image__ep1__shotframe_0_lf__nano_banana_2" not in samples
    assert first["prompt"] == "镜头1首帧：林夏站在便利店门口，动漫风格" and first["paradigm"] == "fflf2v"
    assert _rel(first["meta_info"]["output_frames"], run) == ["shots/1/first_frame.png"]
    assert first["meta_info"]["ref_input_labels"] == ["<林夏>正面", "<林夏>侧面"]
    mi = last["meta_info"]
    assert _rel(mi["output_frames"], run) == ["shots/1/last_frame.png"]
    assert _rel(mi["ref_inputs_ordered"], run) == ["shots/1/first_frame_candidates/candidate_0.png",
                                                   "character_portraits/0_林夏/front.png",
                                                   "character_portraits/1_陈叔/front.png", "shots/0/first_frame.png"]
    assert mi["ref_input_labels"] == ["<首帧>", "<林夏>正面", "<陈叔>正面", "<上一镜首帧>"]
    assert _rel(mi["kf_inputs"]["char"], run) == ["character_portraits/0_林夏/front.png",
                                                  "character_portraits/1_陈叔/front.png"]
    assert _rel(mi["kf_inputs"]["other"], run) == ["shots/1/first_frame_candidates/candidate_0.png",
                                                   "shots/0/first_frame.png"]
    assert last["reference_urls"] == [] and mi["elem_name"] == "镜头1尾帧"


def test_same_shot_frame_label_when_runs_live_under_a_shots_directory(tmp_path):
    run = synth.make_run(str(tmp_path / "shots" / "b" / "a-b-c__s1"), paradigm="fflf2v")
    sel_path = os.path.join(run, "shots", "1", "last_frame_selector_output.json")
    sel = synth.read_json(sel_path)
    sel["reference_image_path_and_text_pairs"].append([os.path.join(run, "shots", "1", "first_frame.png"), "本镜"])
    synth.write_json(sel_path, sel)
    lf = _by_id(_export(run, stage="image").samples)["s1__image__ep1__shotframe_1_lf__b"]
    assert lf["meta_info"]["ref_input_labels"][-2:] == ["<上一镜首帧>", "<首帧>"]


def test_image_frames_grid_merged_with_layout(tmp_path):
    run = _run(tmp_path, paradigm="grid2v")
    samples = _by_id(_export(run, stage="image").samples)
    s = samples["sample_001__image__ep1__shotframe_0__nano_banana_2"]
    mi = s["meta_info"]
    assert s["paradigm"] == "grid2v" and _rel(mi["output_frames"], run) == ["shots/0/composite_grid.png"]
    assert s["prompt"] == ("【宫格 Panel #1 / 共2】\n镜头0第一格：林夏抬头\n\n"
                           "【宫格 Panel #2 / 共2】\n镜头0第二格：陈叔推门")
    assert _rel(mi["kf_inputs"]["char"], run) == ["character_portraits/0_林夏/front.png",
                                                  "character_portraits/1_陈叔/front.png"]
    assert _rel(mi["kf_inputs"]["scene"], run) == ["key_elements/scenes/Element_Store/front.png"]
    assert mi["ref_input_labels"] == ["<林夏>正面", "<陈叔>正面", "<便利店>"]
    assert len(mi["ref_inputs_ordered"]) == 3 and (mi["grid_rows"], mi["grid_cols"]) == (2, 2)


def test_image_frames_keyframe_merged(tmp_path):
    run = _run(tmp_path, paradigm="keyframe2v")
    samples = _by_id(_export(run, stage="image").samples)
    s = samples["sample_001__image__ep1__shotframe_2__nano_banana_2"]
    assert s["paradigm"] == "keyframe2v" and s["prompt"].startswith("【关键帧 #1 / 共2】")
    assert _rel(s["meta_info"]["output_frames"], run) == ["shots/2/grid_panels/panel_0.png",
                                                          "shots/2/grid_panels/panel_1.png"]
    assert "grid_rows" not in s["meta_info"]
    cross = samples["sample_001__image__ep1__shotcross__nano_banana_2"]
    assert len(cross["meta_info"]["cross_frames"]) == 6
    assert cross["reference_urls"] == cross["meta_info"]["cross_frames"]


def test_keyframe_sample_skipped_when_frames_failed_or_panels_missing(tmp_path):
    run = _run(tmp_path, paradigm="keyframe2v", frame_failed={0}, panels_missing={1})
    res = _export(run, stage="image")
    frames = [s["meta_info"]["shot_id"] for s in res.samples if s["meta_info"].get("elem_kind") == "frame"]
    assert frames == ["frame_2"]
    assert res.skips["frame_failed_marker"] == 1 and res.skips["keyframe_panels_incomplete"] == 1
    fflf = _run(tmp_path, name="a-b-c__f", paradigm="fflf2v", frame_failed={1})
    res = _export(fflf, stage="all")
    ids = {s["meta_info"]["shot_id"] for s in res.samples}
    assert "frame_1_ff" not in ids and "frame_1_lf" not in ids and "frame_0_ff" in ids
    assert "1" not in ids and res.skips["shot_failed_marker"] == 1


def test_image_cross_needs_two_frames(tmp_path):
    ok = _run(tmp_path, paradigm="fflf2v")
    cross = _by_id(_export(ok, stage="image").samples)["sample_001__image__ep1__shotcross__nano_banana_2"]
    assert (cross["shot_scope"], cross["meta_info"]["elem_kind"]) == ("cross", "cross_frames")
    assert _rel(cross["meta_info"]["cross_frames"], ok) == ["shots/0/first_frame.png", "shots/1/first_frame.png",
                                                            "shots/1/last_frame.png", "shots/2/first_frame.png"]
    one = _run(tmp_path, name="a-b-c__one", paradigm="fflf2v", n_shots=1, medium_shots=())
    res = _export(one, stage="image")
    assert not any(s["shot_scope"] == "cross" for s in res.samples)
    assert res.skips["image_cross_too_few_frames"] == 1


@pytest.mark.parametrize("paradigm, shot, inputs, labels", [
    ("fflf2v", "1", ["shots/1/first_frame.png", "shots/1/last_frame.png"], ["<首帧>", "<尾帧>"]),
    ("grid2v", "0", ["shots/0/grid_panels/panel_0.png", "shots/0/grid_panels/panel_1.png"], ["<关键帧>", "<关键帧>"]),
    ("keyframe2v", "0", ["shots/0/grid_panels/panel_0.png", "shots/0/grid_panels/panel_1.png"],
     ["<关键帧>", "<关键帧>"]),
    ("multiref2v", "0", ["character_portraits/0_林夏/front.png", "key_elements/scenes/Element_Store/front.png"],
     ["<林夏>正面", "<便利店>"]),
])
@pytest.mark.parametrize("with_index", [True, False])
def test_video_inputs_per_paradigm(tmp_path, paradigm, shot, inputs, labels, with_index):
    run = _run(tmp_path, paradigm=paradigm, index_json=with_index)
    s = _by_id(_export(run, stage="video").samples)[f"sample_001__video__ep1__shot{shot}__veo_3_1"]
    assert s["paradigm"] == paradigm and s["video_model"] == "veo_3_1"
    assert _rel(s["reference_urls"], run) == inputs
    assert s["meta_info"]["ref_inputs_ordered"] == s["reference_urls"]
    assert s["meta_info"]["ref_input_labels"] == labels
    assert os.path.relpath(s["video_res_url"], run) == f"shots/{shot}/video.mp4"
    assert "<<<" not in s["prompt"]
    if with_index:
        assert s["meta_info"]["duration_s"] == 4


def test_video_prompt_per_paradigm(tmp_path):
    fflf = _by_id(_export(_run(tmp_path, paradigm="fflf2v"), stage="video").samples)
    s = fflf["sample_001__video__ep1__shot1__veo_3_1"]
    assert s["prompt"] == "林夏抬头，雨水顺着招牌滴落（镜头1）。" and s["meta_info"]["has_dialogue"] is True
    assert fflf["sample_001__video__ep1__shot0__veo_3_1"]["meta_info"]["has_dialogue"] is False
    grid = _by_id(_export(_run(tmp_path, name="a-b-c__g", paradigm="grid2v"), stage="video").samples)
    g = grid["g__video__ep1__shot1__c"]
    assert g["prompt"] == ("Cut 1：\n林夏缓缓抬头\n[Sound Effect] 雨声\n\nCut 2：\n陈叔推门而入\n"
                           "[Speaker] 林夏 (平静): 门口滑，车停棚子底下。")
    assert g["meta_info"]["has_dialogue"] is True


def test_flf2v_degraded_to_refimg2v_uses_first_and_last_frames(tmp_path):
    run = _run(tmp_path, paradigm="fflf2v", flf_refimg2v=True)
    s = _by_id(_export(run, stage="video").samples)["sample_001__video__ep1__shot1__veo_3_1"]
    assert s["paradigm"] == "fflf2v" and "[Image" not in s["prompt"]
    assert _rel(s["reference_urls"], run) == ["shots/1/first_frame.png", "shots/1/last_frame.png"]
    assert s["meta_info"]["ref_input_labels"] == ["<首帧>", "<尾帧>"]


def test_video_anchor_prompt_from_final_report(tmp_path):
    run = _run(tmp_path, paradigm="multiref2v")
    s = _by_id(_export(run, stage="video").samples)["sample_001__video__ep1__shot1__veo_3_1"]
    assert s["prompt"] == "林夏[Image 1]站在便利店[Image 2]门口（镜头1）。"
    mi = s["meta_info"]
    assert mi["ref_inputs_ordered"] == s["reference_urls"]
    assert _rel(mi["ref_inputs_ordered"], run) == ["character_portraits/0_林夏/front.png",
                                                   "key_elements/scenes/Element_Store/front.png"]
    assert mi["ref_input_labels"] == ["<林夏>正面", "<便利店>"]


def test_video_anchor_prompt_from_shot_description_without_report(tmp_path):
    run = _run(tmp_path, paradigm="multiref2v", final_report=False)
    s = _by_id(_export(run, stage="video").samples)["sample_001__video__ep1__shot2__veo_3_1"]
    assert s["prompt"] == "林夏[Image 1]站在便利店[Image 2]门口（镜头2）。"
    assert len(s["meta_info"]["ref_inputs_ordered"]) == 2


def test_video_anchor_falls_back_when_an_input_is_missing(tmp_path):
    run = _run(tmp_path, paradigm="multiref2v")
    os.remove(os.path.join(run, "key_elements", "scenes", "Element_Store", "front.png"))
    res = _export(run, stage="video")
    s = _by_id(res.samples)["sample_001__video__ep1__shot0__veo_3_1"]
    assert "[Image" not in s["prompt"] and s["prompt"].startswith("林夏抬头，雨水顺着招牌滴落")
    assert _rel(s["reference_urls"], run) == ["character_portraits/0_林夏/front.png"]
    assert s["meta_info"]["ref_inputs_ordered"] == s["reference_urls"]
    assert res.notes["anchored_prompt_input_missing"] == 3 and res.notes["video_inputs_from_files"] == 3


def test_smartref_puts_the_continuation_frame_first(tmp_path):
    run = _run(tmp_path, paradigm="smartref")
    samples = _by_id(_export(run, stage="video").samples)
    s = samples["sample_001__video__ep1__shot1__veo_3_1"]
    assert s["paradigm"] == "multiref2v"
    assert s["prompt"] == "承接上一镜[Image 1]，林夏[Image 2]站在便利店[Image 3]门口（镜头1）。"
    assert _rel(s["reference_urls"], run)[0] == "shots/1/inherit_candidates/seg_0.png"
    assert s["meta_info"]["ref_input_labels"] == ["<上一镜末帧>", "<林夏>正面", "<便利店>"]
    assert len(samples["sample_001__video__ep1__shot0__veo_3_1"]["reference_urls"]) == 2


def test_multiref_text_to_video_shot(tmp_path):
    run = _run(tmp_path, paradigm="multiref2v", t2v_shots={2})
    s = _by_id(_export(run, stage="video").samples)["sample_001__video__ep1__shot2__veo_3_1"]
    assert s["paradigm"] == "multiref2v" and s["reference_urls"] == []
    assert "ref_inputs_ordered" not in s["meta_info"] and "[Image" not in s["prompt"]


def test_video_cross_and_episode(tmp_path):
    run = _run(tmp_path, paradigm="fflf2v")
    samples = _by_id(_export(run, stage="all").samples)
    cross = samples["sample_001__video__ep1__shotcross__veo_3_1"]
    assert (cross["stage"], cross["shot_scope"], cross["paradigm"]) == ("video", "cross", "fflf2v")
    assert [(v["shot_id"], os.path.relpath(v["url"], run)) for v in cross["meta_info"]["cross_shot_videos"]] == [
        ("0", "shots/0/video.mp4"), ("1", "shots/1/video.mp4"), ("2", "shots/2/video.mp4")]
    assert cross["video_res_url"] == cross["meta_info"]["cross_shot_videos"][0]["url"]
    assert cross["meta_info"]["has_dialogue"] is True
    ep = samples["sample_001__episode__ep1__shotall__veo_3_1"]
    assert (ep["stage"], ep["shot_scope"]) == ("episode", "single")
    assert os.path.relpath(ep["video_res_url"], run) == "final_video.mp4"
    assert ep["prompt"] == ep["meta_info"]["script"] and "[Element_SD_" not in ep["prompt"]
    assert ep["meta_info"]["has_dialogue"] is True and ep["video_model"] == "veo_3_1"


def test_character_bios_on_image_and_video_samples(tmp_path):
    run = _run(tmp_path, paradigm="grid2v")
    samples = _export(run, stage="all").samples
    for s in samples:
        if s["stage"] in ("image", "video"):
            assert s["meta_info"]["character_bios"] == synth.BIOS_ZH, s["prompt_id"]
        else:
            assert "character_bios" not in s["meta_info"]
    en = _run(tmp_path, name="a-b-c__en", paradigm="grid2v", script=synth.SCRIPT_EN)
    assert not any("character_bios" in s["meta_info"] for s in _export(en, stage="all").samples)


# ---------------------------------------------------------------- 跳过


def test_missing_broken_and_failed_shots_are_skipped(tmp_path):
    run = _run(tmp_path, paradigm="fflf2v", n_shots=4, missing_video={0}, broken_video={1}, failed_marker={2})
    res = _export(run, stage="all")
    videos = [s for s in res.samples if s["stage"] == "video"]
    assert [s["meta_info"]["shot_id"] for s in videos] == ["3"]
    assert not any(s["stage"] == "episode" for s in res.samples)
    assert res.skips["shot_video_missing"] == 1 and res.skips["shot_video_broken"] == 1
    assert res.skips["shot_failed_marker"] == 1
    assert res.skips["video_cross_incomplete_episode"] == 1 and res.skips["episode_incomplete"] == 1


@pytest.mark.parametrize("kw", [{"drop_shots": {1}}, {"drop_shots": {2}}, {"report_missing": {1}}])
def test_incomplete_episode_has_no_cross_or_episode(tmp_path, kw):
    run = _run(tmp_path, paradigm="grid2v", **kw)
    res = _export(run, stage="all")
    assert any(s["stage"] == "video" and s["shot_scope"] == "single" for s in res.samples)
    assert not any(s["stage"] == "video" and s["shot_scope"] == "cross" for s in res.samples)
    assert not any(s["stage"] == "episode" for s in res.samples)


def test_cross_shot_video_sample_skipped_above_ten_shots(tmp_path):
    for n, expect_cross in ((10, True), (11, False)):
        run = _run(tmp_path, name=f"a-b-c__n{n}", paradigm="fflf2v", n_shots=n)
        res = _export(run, stage="video")
        has_cross = any(s["shot_scope"] == "cross" for s in res.samples)
        assert has_cross is expect_cross
        assert sum(s["shot_scope"] == "single" for s in res.samples) == n
        assert bool(res.skips.get("video_cross_over_10_shots")) is not expect_cross


def test_broken_or_missing_final_video(tmp_path):
    missing = _run(tmp_path, final_video=False)
    assert _export(missing, stage="episode").skips["episode_video_missing"] == 1
    broken = _run(tmp_path, name="a-b-c__broken")
    synth.mp4(os.path.join(broken, "final_video.mp4"), size=10)
    assert _export(broken, stage="episode").skips["episode_video_broken"] == 1


def test_run_without_videos_is_reported_once(tmp_path):
    run = _run(tmp_path, paradigm="fflf2v", stop_after="frames")
    res = _export(run, stage="video")
    assert res.samples == [] and res.skips["videos_not_generated"] == 1
    assert "shot_video_missing" not in res.skips


def test_shared_stage_dirs_are_skipped(tmp_path):
    batch = synth.make_batch(str(tmp_path), paradigm="fflf2v")
    res = _export(batch, stage="all")
    assert res.skips["shared_stage_dir"] == 1
    assert not any("_shared__" in json.dumps(s, ensure_ascii=False) for s in res.samples)
    res = _export(os.path.join(batch, "_shared__sample_001"), stage="all")
    assert res.samples == [] and res.skips["shared_stage_dir"] == 1


# ---------------------------------------------------------------- 阶段推断


@pytest.mark.parametrize("llm, image, video, stages", [
    (("a.yaml", "b.yaml"), ("x.yaml",), ("v.yaml",), {"storyboard"}),
    (("a.yaml",), ("x.yaml", "y.yaml"), ("v.yaml",), {"image"}),
    (("a.yaml",), ("x.yaml",), ("v.yaml", "w.yaml"), {"video", "episode"}),
    (("a.yaml",), ("x.yaml",), ("v.yaml",), {"storyboard", "image", "video", "episode"}),
])
@pytest.mark.parametrize("meta", [True, False])
def test_stage_inference(tmp_path, llm, image, video, stages, meta):
    batch = synth.make_batch(str(tmp_path), llm=llm, image=image, video=video, paradigm="grid2v", meta=meta)
    res = _export(batch)
    assert {s["stage"] for s in res.samples} == stages
    assert set(res.batches[0].stages) == stages
    model_of = {"storyboard": "llm", "image": "image", "video": "video", "episode": "video"}
    for s in res.samples:
        names = {"llm": llm, "image": image, "video": video}[model_of[s["stage"]]]
        assert s["video_model"] in {synth.stem(n) for n in names}


def test_stage_inference_single_run_and_override(tmp_path):
    run = _run(tmp_path, paradigm="fflf2v")
    batches = discover([run], Counter())
    assert infer_stages(batches[0])[0] == ("storyboard", "image", "video", "episode")
    assert {s["stage"] for s in _export(run).samples} == {"storyboard", "image", "video", "episode"}
    assert {s["stage"] for s in _export(run, stage="episode").samples} == {"episode"}


# ---------------------------------------------------------------- 范式


def test_paradigm_from_config_before_any_image(tmp_path):
    run = _run(tmp_path, paradigm="grid2v", stop_after="llm_text")
    (s,) = _export(run, stage="storyboard").samples
    assert s["paradigm"] == "grid2v"
    run2 = _run(tmp_path, name="a-b-c__mr", paradigm="multiref2v", stop_after="llm_text")
    assert _export(run2, stage="storyboard").samples[0]["paradigm"] == "multiref2v"


def test_paradigm_from_batch_meta_without_run_config(tmp_path):
    batch = synth.make_batch(str(tmp_path), paradigm="keyframe2v", video=("v.yaml",), config=False,
                             stop_after="llm_text")
    (s,) = _export(batch, stage="storyboard").samples
    assert s["paradigm"] == "keyframe2v"


def test_config_decides_run_level_paradigm(tmp_path):
    run = _run(tmp_path, paradigm="grid2v")
    donor = synth.make_run(str(tmp_path / "donor"), paradigm="fflf2v")
    for i in ("1", "2"):
        shutil.rmtree(os.path.join(run, "shots", i))
        shutil.copytree(os.path.join(donor, "shots", i), os.path.join(run, "shots", i))
    samples = _by_id(_export(run, stage="all").samples)
    for pid in ("sample_001__storyboard__ep1__shotall__gpt_5_5", "sample_001__video__ep1__shotcross__veo_3_1",
                "sample_001__episode__ep1__shotall__veo_3_1"):
        assert samples[pid]["paradigm"] == "grid2v"
    assert samples["sample_001__video__ep1__shot0__veo_3_1"]["paradigm"] == "grid2v"
    assert samples["sample_001__video__ep1__shot1__veo_3_1"]["paradigm"] == "fflf2v"
    assert samples["sample_001__image__ep1__shotframe_2_ff__nano_banana_2"]["paradigm"] == "fflf2v"


def test_shot_votes_decide_when_there_is_no_config(tmp_path):
    run = _run(tmp_path, paradigm="grid2v", config=False)
    donor = synth.make_run(str(tmp_path / "donor"), paradigm="fflf2v")
    for i in ("1", "2"):
        shutil.rmtree(os.path.join(run, "shots", i))
        shutil.copytree(os.path.join(donor, "shots", i), os.path.join(run, "shots", i))
    samples = _by_id(_export(run, stage="all").samples)
    assert samples["sample_001__storyboard__ep1__shotall__gpt_5_5"]["paradigm"] == "fflf2v"


def test_paradigm_override_changes_label_only(tmp_path):
    run = _run(tmp_path, paradigm="grid2v")
    samples = _export(run, stage="all", paradigm="multiref2v").samples
    assert {s["paradigm"] for s in samples} == {"multiref2v"}
    video = _by_id(samples)["sample_001__video__ep1__shot0__veo_3_1"]
    assert video["prompt"].startswith("Cut 1：")


def test_unknown_paradigm_requires_override(tmp_path):
    run = _run(tmp_path, stop_after="llm_text", config=False)
    res = _export(run, stage="storyboard")
    assert res.samples == [] and res.skips["paradigm_unknown"] == 1
    assert res.warnings and "--paradigm" in res.warnings[0]
    (s,) = _export(run, stage="storyboard", paradigm="fflf2v").samples
    assert s["paradigm"] == "fflf2v"


@pytest.mark.parametrize("paradigm", list(PARADIGMS) + ["smartref"])
def test_only_evaluation_paradigms_are_written(tmp_path, paradigm):
    batch = synth.make_batch(str(tmp_path), paradigm=paradigm)
    samples = _export(batch, stage="all").samples
    assert samples and {s["paradigm"] for s in samples} <= set(PARADIGMS)


# ---------------------------------------------------------------- 命名与路径


def test_drama_and_episode_from_script_id_and_overrides(tmp_path):
    run = _run(tmp_path, name="gpt_5_5-nano_banana_2-veo_3_1__rainy_night_ep3", script=synth.SCRIPT_EN,
               style="cinematic, photorealistic")
    (s,) = _export(run, stage="storyboard").samples
    assert s["prompt_id"] == "rainy_night__storyboard__ep3__shotall__gpt_5_5"
    mi = s["meta_info"]
    assert (mi["drama_id"], mi["episode"], mi["lang"], mi["content_type"]) == ("rainy_night", 3, "en", "live_action")
    (o,) = _export(run, stage="storyboard", drama_id="d9", episode=7, content_type="anime").samples
    assert o["prompt_id"] == "d9__storyboard__ep7__shotall__gpt_5_5"
    assert (o["meta_info"]["drama_id"], o["meta_info"]["episode"], o["meta_info"]["content_type"]) == ("d9", 7, "anime")


def test_overrides_refuse_several_scripts(tmp_path):
    batch = synth.make_batch(str(tmp_path), paradigm="fflf2v", video=("v.yaml",), scripts=("s1", "s2"))
    for kw in ({"drama_id": "d1"}, {"episode": 2}):
        with pytest.raises(ExportUsageError, match="export each script separately"):
            _export(batch, stage="storyboard", **kw)
    same_script = synth.make_batch(str(tmp_path / "two_models"), paradigm="fflf2v")
    samples = _export(same_script, stage="video", drama_id="d1").samples
    assert samples and {s["meta_info"]["drama_id"] for s in samples} == {"d1"}


def test_model_names_from_run_config_when_dir_name_is_custom(tmp_path):
    run = _run(tmp_path, name="my_run", paradigm="fflf2v")
    res = _export(run, stage="all")
    assert {s["video_model"] for s in res.samples} == {"gpt-5.5", "gemini-3.1-flash-image",
                                                       "veo-3.1-generate-preview"}
    assert res.samples[0]["meta_info"]["drama_id"] == "my_run" and res.notes["model_names_from_config"] == 1


def test_relative_media_paths(tmp_path):
    run = _run(tmp_path, paradigm="multiref2v")
    out_dir = tmp_path / "exports"
    samples = _export(run, stage="all", relative_to=str(out_dir)).samples
    paths = []
    for s in samples:
        paths += s["reference_urls"] + ([s["video_res_url"]] if s["video_res_url"] else [])
        paths += [v["url"] for v in s["meta_info"].get("cross_shot_videos", [])]
        paths += s["meta_info"].get("ref_inputs_ordered", [])
    assert paths and all(not os.path.isabs(p) for p in paths)
    assert all(os.path.isfile(os.path.normpath(os.path.join(out_dir, p))) for p in paths)


def test_prompt_ids_unique_and_deterministic(tmp_path):
    batch = synth.make_batch(str(tmp_path), paradigm="grid2v")
    first = _export(batch, stage="all").samples
    ids = [s["prompt_id"] for s in first]
    assert len(ids) == len(set(ids))
    storyboard = [i for i in ids if "__storyboard__" in i]
    assert len(storyboard) == 2 and len({i.rsplit("__", 1)[0] for i in storyboard}) == 1
    assert "sample_001__video__ep1__shot0__veo_3_1" in ids
    assert json.dumps(first, ensure_ascii=False) == json.dumps(_export(batch, stage="all").samples,
                                                                ensure_ascii=False)


def test_duplicate_ids_within_one_run_get_a_counter(tmp_path):
    run = _run(tmp_path, paradigm="multiref2v")
    reg_path = os.path.join(run, "key_elements_registry.json")
    registry = synth.read_json(reg_path)
    registry[1]["name"] = registry[0]["name"]
    registry[1]["type"] = "scene"
    synth.write_json(reg_path, registry)
    ids = [s["prompt_id"] for s in _export(run, stage="image").samples]
    assert "sample_001__image__ep1__shotscene_便利店__nano_banana_2" in ids
    assert "sample_001__image__ep1__shotscene_便利店__nano_banana_2__2" in ids


def test_limit_keeps_ids_stable(tmp_path):
    batch = synth.make_batch(str(tmp_path), paradigm="fflf2v")
    full = _export(batch, stage="all").samples
    res = _export(batch, stage="all", limit=5)
    assert [s["prompt_id"] for s in res.samples] == [s["prompt_id"] for s in full[:5]]
    assert res.truncated == len(full) - 5
