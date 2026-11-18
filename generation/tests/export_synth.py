"""合成运行目录：按生成侧的目录布局写出小图、占位视频与 JSON，供导出测试与冒烟使用。

``make_run`` 写一个运行目录，``make_batch`` 写一个批次（分支目录 + ``_batch_meta.json`` +
共享阶段目录）。图片用 Pillow 画 16×16 的纯色图；视频只是不小于 2 KB 的占位字节，不能解码。
"""
from __future__ import annotations

import itertools
import json
import os
import shutil
from typing import Dict, Iterable, Optional, Sequence, Tuple

from PIL import Image

SCRIPT_ZH = (
    "【人物小传】\n"
    "林夏：二十多岁，便利店夜班店员，短发，深蓝色围裙。\n"
    "陈叔：五十出头，外卖骑手，反光雨衣，说话快。\n"
    "【场景设计】\n"
    "[Element_SD_1a2b3c4d] 便利店（front / 夜）：暴雨夜的街角便利店，霓虹招牌倒映在积水里。\n"
    "【正文】\n"
    "林夏：门口滑，车停棚子底下。\n"
    "陈叔：还营业？就差这单了。\n"
)
SCRIPT_EN = (
    "Characters: MARA, keeper of the lighthouse. IO, a tide-born messenger.\n\n"
    "Scene 1  Lantern room  Night\nThe lamp turns. MARA: Who is there?\n"
)
BIOS_ZH = "林夏：二十多岁，便利店夜班店员，短发，深蓝色围裙。\n陈叔：五十出头，外卖骑手，反光雨衣，说话快。"

PARADIGM_BLOCKS: Dict[str, Dict[str, Optional[dict]]] = {
    "fflf2v": {"composite_grid": {"enabled": False}, "multiref": None, "smartref": None},
    "grid2v": {"composite_grid": None, "multiref": None, "smartref": None},
    "keyframe2v": {"composite_grid": {"enabled": True, "strategy": "keyframe2v"}, "multiref": None, "smartref": None},
    "multiref2v": {"composite_grid": None, "multiref": {"enabled": True}, "smartref": None},
    "smartref": {"composite_grid": None, "multiref": None, "smartref": {"enabled": True}},
}
DEFAULT_MODELS = ("gpt-5.5", "gemini-3.1-flash-image", "veo-3.1-generate-preview")

_colors = itertools.cycle([(200, 60, 60), (60, 200, 60), (60, 60, 200), (200, 200, 60), (60, 200, 200)])


def png(path: str) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.new("RGB", (16, 16), next(_colors)).save(path)
    return path


def mp4(path: str, size: int = 4096) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"\x00\x00\x00\x20ftypisom" + b"\x00" * max(0, size - 12))
    return path


def write_json(path: str, obj) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    return path


def read_json(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_text(path: str, text: str) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return path


def _yaml_block(name: str, block: Optional[dict]) -> str:
    if block is None:
        return ""
    lines = [f"{name}:"]
    for k, v in block.items():
        lines.append(f"  {k}: {str(v).lower() if isinstance(v, bool) else v}")
    return "\n".join(lines) + "\n"


def run_config(paradigm: str, run_dir: str, *, write_blocks: bool = True,
               models: Tuple[str, str, str] = DEFAULT_MODELS) -> str:
    """模仿 ``yaml.dump(default_flow_style=False)`` 写出的运行配置（键按字母序）。"""
    blocks = PARADIGM_BLOCKS[paradigm] if write_blocks else {"composite_grid": None, "multiref": None,
                                                             "smartref": None}
    return (
        "adaptive_duration: true\n"
        "chat_model:\n"
        "  class_path: dramachain_agent.tools.LLMVLMGenerator\n"
        "  init_args:\n"
        f"    model: {models[0]}\n"
        "    provider: openai\n"
        + _yaml_block("composite_grid", blocks["composite_grid"])
        + "image_generator:\n"
        "  candidate_count: 1\n"
        "  init_args:\n"
        f"    model: {models[1]}\n"
        + _yaml_block("multiref", blocks["multiref"])
        + _yaml_block("smartref", blocks["smartref"])
        + "video_generator:\n"
        "  inference_params:\n"
        "    duration: 5\n"
        "    ratio: '16:9'\n"
        "  init_args:\n"
        f"    model: {models[2]}\n"
        "  supported_durations:\n"
        "  - 4\n"
        "  - 6\n"
        f"working_dir: {run_dir}\n"
    )


_STAGE_ORDER = {"llm_text": 0, "characters": 1, "frames": 2, None: 3}


def make_run(run_dir: str, *, paradigm: str = "fflf2v", n_shots: int = 3, script: str = SCRIPT_ZH,
             style: str = "动漫风格", dialogue_shots: Sequence[int] = (1,), medium_shots: Iterable[int] = (1,),
             stop_after: Optional[str] = None, missing_video: Iterable[int] = (), broken_video: Iterable[int] = (),
             failed_marker: Iterable[int] = (), frame_failed: Iterable[int] = (), drop_shots: Iterable[int] = (),
             panels_missing: Iterable[int] = (), t2v_shots: Iterable[int] = (), flf_refimg2v: bool = False,
             final_report: bool = True, final_video: bool = True, config: bool = True, index_json: bool = True,
             report_missing: Iterable[int] = (), models: Tuple[str, str, str] = DEFAULT_MODELS,
             path_style: str = "absolute", path_root: Optional[str] = None) -> str:
    """写一个运行目录并返回其路径。

    - ``paradigm``：fflf2v / grid2v / keyframe2v / multiref2v / smartref（smartref 的镜头从第二个起在多参考
      前面加一张上一镜续接帧）；``stop_after`` 与生成侧的截止阶段同义（llm_text / characters / frames /
      None=跑完）。
    - 失败与残缺：``missing_video`` / ``broken_video`` / ``failed_marker`` 分别让指定镜头没有视频、视频只有
      100 字节、带 ``video_FAILED.txt``（视频照常存在）；``frame_failed`` 写 ``frame_FAILED.txt``；
      ``panels_missing`` 删掉多关键帧镜头的第二张分格图；``drop_shots`` 删掉整个镜头目录；
      ``report_missing`` 写进成片装配报告的 missing。
    - 视频输入：``t2v_shots`` 让多参考镜头没有任何参考图（文生视频）；``flf_refimg2v`` 让需要尾帧的首尾帧
      镜头走 refimg2v（视频模型不支持首尾帧时的降级）。
    - ``path_style`` 决定生成侧按工作目录拼接后写进 JSON 的路径形态：absolute（绝对路径）、cwd（相对
      ``path_root``，即默认命令行的工作目录相对启动目录）、windows（带盘符、反斜杠，相对运行目录的路径
      也用反斜杠）。``path_root`` 默认取运行目录往上两级。
    """
    level = _STAGE_ORDER[stop_after]
    medium_shots = set(medium_shots)
    missing_video, broken_video, failed_marker = set(missing_video), set(broken_video), set(failed_marker)
    frame_failed, drop_shots, report_missing = set(frame_failed), set(drop_shots), set(report_missing)
    panels_missing, t2v_shots = set(panels_missing), set(t2v_shots)
    smartref = paradigm == "smartref"
    bundle_mode = paradigm in ("multiref2v", "smartref")
    root = path_root or os.path.dirname(os.path.dirname(os.path.abspath(run_dir)))

    def rec(path: str) -> str:
        ap = os.path.abspath(path)
        if path_style == "absolute":
            return ap
        rel = os.path.relpath(ap, root)
        return rel if path_style == "cwd" else "C:\\gen\\" + rel.replace("/", "\\")

    def rel_rec(rel: str) -> str:
        return rel.replace("/", "\\") if path_style == "windows" else rel

    os.makedirs(run_dir, exist_ok=True)
    write_text(os.path.join(run_dir, "script.txt"), script)
    write_text(os.path.join(run_dir, "style.txt"), style)
    write_text(os.path.join(run_dir, "language.txt"), "")
    if config:
        write_text(os.path.join(run_dir, ".temp_config.yaml"), run_config(paradigm, run_dir, models=models))
    write_json(os.path.join(run_dir, "characters.json"), [
        {"idx": 0, "identifier_in_scene": "林夏", "is_visible": True, "static_features": "二十多岁，短发，深蓝色围裙"},
        {"idx": 1, "identifier_in_scene": "陈叔", "is_visible": True, "static_features": "五十出头，反光雨衣"},
        {"idx": 2, "identifier_in_scene": "路人", "is_visible": False, "static_features": ""},
    ])
    scene_png = os.path.join(run_dir, "key_elements", "scenes", "Element_Store", "front.png")
    elements = [("Element_Store", "scene", "便利店", "暴雨夜的街角便利店")]
    if bundle_mode:
        elements.append(("Element_Umbrella", "prop", "雨伞", "一把折断了伞骨的黑伞"))
    if paradigm != "fflf2v":
        registry = []
        for eid, etype, name, desc in elements:
            entry = {"element_id": eid, "type": etype, "name": name, "description": desc, "views": ["front"]}
            if level >= 1:
                rel = f"key_elements/{'scenes' if etype == 'scene' else 'props'}/{eid}/front.png"
                png(os.path.join(run_dir, rel))
                entry.update({"image_paths": {"front": rel_rec(rel)}, "image_path": rel_rec(rel)})
            registry.append(entry)
        write_json(os.path.join(run_dir, "key_elements_registry.json"), registry)
    portraits = {}
    if level >= 1:
        for d, views in (("0_林夏", ("front", "side", "back")), ("1_陈叔", ("front",))):
            for view in views:
                portraits[(d, view)] = png(os.path.join(run_dir, "character_portraits", d, f"{view}.png"))

    board = []
    for i in range(n_shots):
        speech = "[Speaker] 林夏 (平静): 门口滑，车停棚子底下。" if i in dialogue_shots else "[Sound Effect] 雨声"
        board.append({"idx": i, "is_last": i == n_shots - 1, "cam_idx": 0,
                      "visual_desc": f"镜头{i}：林夏在便利店门口抬头望向雨幕。", "audio_desc": speech})
    write_json(os.path.join(run_dir, "storyboard.json"), board)
    write_json(os.path.join(run_dir, "shot_durations.json"), {str(i): 4 for i in range(n_shots)})

    used = []
    for i in range(n_shots):
        sdir = os.path.join(run_dir, "shots", str(i))
        speech = board[i]["audio_desc"]
        desc = {"idx": i, "is_last": i == n_shots - 1, "cam_idx": 0, "visual_desc": board[i]["visual_desc"],
                "variation_type": "medium" if i in medium_shots else "small", "variation_reason": "",
                "motion_desc": f"林夏抬头<<<image_1>>>，雨水顺着招牌滴落（镜头{i}）。\n{speech}",
                "audio_desc": speech}
        if paradigm == "fflf2v":
            desc["ff_desc"] = f"镜头{i}首帧：林夏站在门口"
            if i in medium_shots:
                desc["lf_desc"] = f"镜头{i}尾帧：陈叔推门进来"
        if paradigm in ("grid2v", "keyframe2v"):
            desc["audio_desc"] = ""
            desc["internal_cuts"] = [
                {"cut_idx": 0, "visual_desc": f"镜头{i}第一格：林夏抬头", "motion_desc": "林夏缓缓抬头",
                 "audio_desc": "[Sound Effect] 雨声"},
                {"cut_idx": 1, "visual_desc": f"镜头{i}第二格：陈叔推门", "motion_desc": "陈叔推门而入",
                 "audio_desc": speech},
            ]
            if paradigm == "grid2v":
                desc["composite_grid_config"] = {"grid_rows": 2, "grid_cols": 2}
            else:
                desc["grid_config"] = {"_strategy": "keyframe2v",
                                       "panel_paths": [rel_rec(f"shots/{i}/grid_panels/panel_{c}.png")
                                                       for c in range(2)]}
        bundle = []
        if bundle_mode:
            desc["key_element_ids"] = ["Element_Store", "Element_Umbrella"]
            if i not in t2v_shots:
                bundle = [{"path": "character_portraits/0_林夏/front.png",
                           "label": "front portrait of character <林夏>"},
                          {"path": "key_elements/scenes/Element_Store/front.png",
                           "label": "scene reference [Element_Store] 便利店"}]
                anchored = f"林夏<<<image_1>>>站在便利店<<<image_2>>>门口（镜头{i}）。"
                if smartref and i > 0:
                    cont = f"shots/{i}/inherit_candidates/seg_0.png"
                    if level >= 2:
                        png(os.path.join(run_dir, cont))
                    bundle.insert(0, {"path": cont, "label": "continuity hand-off frame from the previous shot"})
                    anchored = f"承接上一镜<<<image_1>>>，林夏<<<image_2>>>站在便利店<<<image_3>>>门口（镜头{i}）。"
                if level >= 2:
                    desc["_anchored_motion_desc"] = anchored
            if level >= 2:
                desc["_resolved_ref_bundle"] = [{"path": rel_rec(b["path"]), "label": b["label"]} for b in bundle]
        write_json(os.path.join(sdir, "shot_description.json"), desc)

        if level >= 2 and paradigm == "fflf2v":
            png(os.path.join(sdir, "first_frame.png"))
            cand = png(os.path.join(sdir, "first_frame_candidates", "candidate_0.png"))
            write_json(os.path.join(sdir, "first_frame_selector_output.json"), {
                "reference_image_path_and_text_pairs": [[rec(portraits[("0_林夏", "front")]), "林夏正面"],
                                                        [rec(portraits[("0_林夏", "side")]), "林夏侧面"]],
                "text_prompt": f"镜头{i}首帧：林夏站在便利店门口，动漫风格"})
            if i in medium_shots:
                png(os.path.join(sdir, "last_frame.png"))
                pairs = [[rec(cand), "首帧候选"], [rec(portraits[("0_林夏", "front")]), "林夏正面"],
                         [rec(portraits[("1_陈叔", "front")]), "陈叔正面"]]
                if i > 0:
                    pairs.append([rec(os.path.join(run_dir, "shots", str(i - 1), "first_frame.png")), "上一镜首帧"])
                write_json(os.path.join(sdir, "last_frame_selector_output.json"), {
                    "reference_image_path_and_text_pairs": pairs, "text_prompt": f"镜头{i}尾帧：陈叔推门进来"})
        if level >= 2 and paradigm == "grid2v":
            grid = png(os.path.join(sdir, "composite_grid.png"))
            shutil.copyfile(grid, os.path.join(sdir, "first_frame.png"))
            write_json(os.path.join(sdir, "composite_grid_prompt.json"), {
                "text_prompt": "2x2 宫格分镜", "grid_rows": 2, "grid_cols": 2, "n_cuts": 2,
                "reference_image_paths": [rec(scene_png), rec(portraits[("0_林夏", "side")]),
                                          rec(portraits[("0_林夏", "front")]), rec(portraits[("1_陈叔", "front")])]})
            for c in range(2):
                png(os.path.join(sdir, "grid_panels", f"panel_{c}.png"))
        if level >= 2 and paradigm == "keyframe2v":
            for c in range(2):
                png(os.path.join(sdir, "grid_panels", f"panel_{c}.png"))
                write_json(os.path.join(sdir, "grid_panels", f"panel_{c}_prompt.json"), {
                    "cut_idx": c, "text_prompt": f"第{c + 1}个关键帧",
                    "reference_image_paths": [rec(portraits[("0_林夏", "front")]), rec(portraits[("1_陈叔", "front")]),
                                              rec(scene_png)]})
            shutil.copyfile(os.path.join(sdir, "grid_panels", "panel_0.png"), os.path.join(sdir, "first_frame.png"))
        if level >= 2 and i in frame_failed:
            write_text(os.path.join(sdir, "frame_FAILED.txt"), "frame generation failed\n")

        if level >= 3:
            if paradigm == "fflf2v":
                refs = [f"shots/{i}/first_frame.png"] + ([f"shots/{i}/last_frame.png"] if i in medium_shots else [])
                mode = ("refimg2v" if flf_refimg2v else "flf2v") if i in medium_shots else "ff2v"
                index = {"shot_idx": i, "mode": mode, "reference_frames": [rel_rec(r) for r in refs]}
            elif paradigm in ("grid2v", "keyframe2v"):
                refs = [rel_rec(f"shots/{i}/grid_panels/panel_{c}.png") for c in range(2)]
                grid_cfg = {"panel_paths": refs, "_strategy": paradigm}
                if paradigm == "grid2v":
                    grid_cfg.update({"grid_rows": 2, "grid_cols": 2})
                index = {"shot_idx": i, "mode": "refimg2v", "reference_frames": refs, "grid_config": grid_cfg}
            else:
                index = {"shot_idx": i, "mode": "refimg2v" if bundle else "t2v",
                         "reference_frames": [rel_rec(b["path"]) for b in bundle],
                         "reference_labels": [b["label"] for b in bundle], "multiref": True,
                         "key_element_ids": ["Element_Store", "Element_Umbrella"]}
            index.update({"video_params": {"duration": 5}, "actual_duration": 4,
                          "candidates": [{"index": 0, "path": f"shots/{i}/video_candidates/video_0.mp4", "ok": True}]})
            if index_json:
                write_json(os.path.join(sdir, "video_candidates", "index.json"), index)
            if i not in missing_video:
                mp4(os.path.join(sdir, "video.mp4"), size=100 if i in broken_video else 4096)
                used.append({"shot_idx": i, "path": f"shots/{i}/video.mp4"})
            if i in failed_marker:
                write_text(os.path.join(sdir, "video_FAILED.txt"), "all candidates failed\n")
        if i in panels_missing:
            os.remove(os.path.join(sdir, "grid_panels", "panel_1.png"))

    if level >= 3:
        if final_video:
            mp4(os.path.join(run_dir, "final_video.mp4"), size=8192)
        write_json(os.path.join(run_dir, "final_video_report.json"),
                   {"used": used, "missing": sorted(report_missing), "open_failed": []})
        if final_report:
            shots = []
            for i in range(n_shots):
                desc = read_json(os.path.join(run_dir, "shots", str(i), "shot_description.json"))
                if bundle_mode and desc.get("_anchored_motion_desc"):
                    prompt = (desc["_anchored_motion_desc"] + "\n\nVoice Style\n林夏: 清亮女声\n\n"
                              "视频风格要求：动漫风格\n\nno music. no subtitles.")
                else:
                    prompt = f"基于提供的多张关键帧（image #1 → image #2）合成视频（镜头{i}）。"
                shots.append({"idx": i, "video": {"actual_prompt": prompt}})
            write_json(os.path.join(run_dir, "final_report.json"), {"shots": shots})
    for i in drop_shots:
        shutil.rmtree(os.path.join(run_dir, "shots", str(i)), ignore_errors=True)
    return run_dir


def stem(name: str) -> str:
    return os.path.splitext(os.path.basename(name))[0]


def split_point(llm: Sequence[str], image: Sequence[str], video: Sequence[str]) -> str:
    if len(llm) > 1:
        return "none"
    if len(image) > 1:
        return "llm"
    if len(video) > 1:
        return "llm_image"
    return "all"


def make_batch(root: str, *, name: str = "demo_1a2b3c4d", llm: Sequence[str] = ("gpt_5_5.yaml",),
               image: Sequence[str] = ("nano_banana_2.yaml",),
               video: Sequence[str] = ("veo_3_1.yaml", "seedance_2_5.yaml"),
               scripts: Sequence[str] = ("sample_001",), paradigm: str = "fflf2v", meta: bool = True,
               shared_dir: bool = True, style: str = "动漫风格", **run_kwargs) -> str:
    """写一个批次目录并返回其路径：每个 (llm, image, video, 剧本) 组合一个分支目录。

    各分支运行配置里的 ``init_args.model`` 取组件文件名，同一组件在各分支写出相同的配置段。
    """
    batch = os.path.join(root, name)
    os.makedirs(batch, exist_ok=True)
    for sid in scripts:
        for lm, im, vm in itertools.product(llm, image, video):
            make_run(os.path.join(batch, f"{stem(lm)}-{stem(im)}-{stem(vm)}__{sid}"), paradigm=paradigm,
                     style=style, models=(stem(lm), stem(im), stem(vm)), **run_kwargs)
        if shared_dir:
            shared = os.path.join(batch, f"_shared__{sid}")
            write_json(os.path.join(shared, "storyboard.json"), [{"idx": 0, "visual_desc": "shared"}])
            write_json(os.path.join(shared, "shots", "0", "shot_description.json"), {"idx": 0})
    if meta:
        blocks = PARADIGM_BLOCKS[paradigm]
        script_text = run_kwargs.get("script", SCRIPT_ZH)
        write_json(os.path.join(batch, "_batch_meta.json"), {
            "llm_list": list(llm), "image_list": list(image), "video_list": list(video),
            "split_point": split_point(llm, image, video), "style": style, "language": "", "requirement": "",
            "keep_shared": shared_dir, "scripts": [[sid, script_text, []] for sid in scripts],
            "selection_mode": "manual", "adaptive_duration": True, "force_ff2v_only": False,
            "composite_grid": blocks["composite_grid"], "multiref": blocks["multiref"],
            "smartref": blocks["smartref"], "ff_lf_mode": None, "reuse_source_dir": None, "reuse_stage": None,
            "candidate_overrides": None})
    return batch
