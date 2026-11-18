"""共享视频提示词预备的落盘/复用逻辑测试。

覆盖 pipelines/script2video_pipeline.py 中的：
- _persist_prepared_multiref_prompt：把 bundle（相对 working_dir 路径）+ 锚点落盘
- _load_prepared_multiref_prompt：命中时复用、引用图缺失时回退 None、未预备时 None
- _resolve_multiref_prepared：有预备产物则复用（不调 LLM/VLM），否则现算

不触发任何真实 pipeline / API 调用：用 __new__ 造轻量实例，只依赖 self.working_dir。
"""

import asyncio
import json
import os

from dramachain_agent.pipelines.script2video_pipeline import Script2VideoPipeline


class _FakeShot:
    def __init__(self, idx):
        self.idx = idx


def _bare_pipeline(working_dir):
    """不跑 __init__，仅设置 _load/_persist 需要的 working_dir。"""
    p = Script2VideoPipeline.__new__(Script2VideoPipeline)
    p.working_dir = working_dir
    return p


def _shot_dir(working_dir, idx):
    d = os.path.join(working_dir, "shots", str(idx))
    os.makedirs(d, exist_ok=True)
    return d


def test_persist_then_load_roundtrip(tmp_path):
    wd = str(tmp_path)
    p = _bare_pipeline(wd)
    shot_dir = _shot_dir(wd, 0)

    # 造两张真实存在的参考图（路径在 working_dir 内）
    img1 = os.path.join(wd, "key_elements", "scene_1", "front.png")
    img2 = os.path.join(wd, "characters", "alice", "front.png")
    for img in (img1, img2):
        os.makedirs(os.path.dirname(img), exist_ok=True)
        with open(img, "wb") as f:
            f.write(b"x")

    prepared = {
        "reference_descriptors": [
            (img1, "scene reference [scene_1] 客厅"),
            (img2, "front portrait of character <alice>"),
        ],
        "frame_paths": [img1, img2],
        "video_mode": "refimg2v",
        "anchored_motion_desc": "镜头1：客厅<<<image_1>>>里 alice<<<image_2>>> 走动。",
        "cont_descriptor": None,
    }
    p._persist_prepared_multiref_prompt(shot_dir, prepared)

    # 落盘：相对路径 + 锚点
    sd_path = os.path.join(shot_dir, "shot_description.json")
    data = json.load(open(sd_path, encoding="utf-8"))
    bundle = data["_resolved_ref_bundle"]
    assert [b["path"] for b in bundle] == [
        os.path.relpath(img1, wd),
        os.path.relpath(img2, wd),
    ]
    assert not any(os.path.isabs(b["path"]) for b in bundle)
    assert data["_anchored_motion_desc"].startswith("镜头1：")

    # 复用：abs 路径还原、video_mode 推导、锚点带回
    loaded = p._load_prepared_multiref_prompt(_FakeShot(0), shot_dir)
    assert loaded is not None
    assert loaded["frame_paths"] == [img1, img2]
    assert loaded["video_mode"] == "refimg2v"
    assert loaded["reference_descriptors"][1] == (
        img2, "front portrait of character <alice>"
    )
    assert loaded["anchored_motion_desc"] == prepared["anchored_motion_desc"]
    assert loaded["cont_descriptor"] is None


def test_load_returns_none_when_not_prepared(tmp_path):
    wd = str(tmp_path)
    p = _bare_pipeline(wd)
    shot_dir = _shot_dir(wd, 1)
    # 有 shot_description.json 但无 _resolved_ref_bundle → 视为未预备
    with open(os.path.join(shot_dir, "shot_description.json"), "w", encoding="utf-8") as f:
        json.dump({"idx": 1, "motion_desc": "走动"}, f)
    assert p._load_prepared_multiref_prompt(_FakeShot(1), shot_dir) is None
    # 完全没有 shot_description.json
    empty_dir = _shot_dir(wd, 99)
    assert p._load_prepared_multiref_prompt(_FakeShot(99), empty_dir) is None


def test_load_returns_none_when_ref_image_missing(tmp_path):
    """预备 bundle 引用的图在本分支不存在（如换 image 模型）→ 回退 None。"""
    wd = str(tmp_path)
    p = _bare_pipeline(wd)
    shot_dir = _shot_dir(wd, 2)
    with open(os.path.join(shot_dir, "shot_description.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "_resolved_ref_bundle": [
                    {"path": "key_elements/gone/front.png", "label": "missing"}
                ],
                "_anchored_motion_desc": "...",
            },
            f,
        )
    assert p._load_prepared_multiref_prompt(_FakeShot(2), shot_dir) is None


def test_load_empty_bundle_is_valid_t2v(tmp_path):
    """空 bundle 是合法预备结果（t2v 兜底），应复用而非回退。"""
    wd = str(tmp_path)
    p = _bare_pipeline(wd)
    shot_dir = _shot_dir(wd, 3)
    with open(os.path.join(shot_dir, "shot_description.json"), "w", encoding="utf-8") as f:
        json.dump({"_resolved_ref_bundle": []}, f)
    loaded = p._load_prepared_multiref_prompt(_FakeShot(3), shot_dir)
    assert loaded is not None
    assert loaded["frame_paths"] == []
    assert loaded["video_mode"] == "t2v"
    assert loaded["anchored_motion_desc"] == ""


def test_persist_clears_stale_anchor_on_fallback(tmp_path):
    """fallback（无锚点）落盘时显式清空旧 _anchored_motion_desc。"""
    wd = str(tmp_path)
    p = _bare_pipeline(wd)
    shot_dir = _shot_dir(wd, 4)
    with open(os.path.join(shot_dir, "shot_description.json"), "w", encoding="utf-8") as f:
        json.dump({"_anchored_motion_desc": "旧锚点", "motion_desc": "保留"}, f)
    p._persist_prepared_multiref_prompt(
        shot_dir,
        {"reference_descriptors": [], "anchored_motion_desc": ""},
    )
    data = json.load(open(os.path.join(shot_dir, "shot_description.json"), encoding="utf-8"))
    assert "_anchored_motion_desc" not in data
    assert data["_resolved_ref_bundle"] == []
    assert data["motion_desc"] == "保留"  # 既有字段不丢


def test_resolve_reuses_prepared_without_recompute(tmp_path):
    """_resolve_multiref_prepared：有预备产物时直接复用，绝不调 _prepare_*。"""
    wd = str(tmp_path)
    p = _bare_pipeline(wd)
    shot_dir = _shot_dir(wd, 5)
    img = os.path.join(wd, "key_elements", "s", "front.png")
    os.makedirs(os.path.dirname(img), exist_ok=True)
    open(img, "wb").write(b"x")
    with open(os.path.join(shot_dir, "shot_description.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "_resolved_ref_bundle": [{"path": "key_elements/s/front.png", "label": "s"}],
                "_anchored_motion_desc": "锚点A",
            },
            f,
        )

    async def _boom(*a, **k):
        raise AssertionError("复用命中时不应调用 _prepare_multiref_shot_prompt")

    p._prepare_multiref_shot_prompt = _boom  # type: ignore[assignment]
    out = asyncio.run(
        p._resolve_multiref_prepared(
            shot_description=_FakeShot(5),
            shot_dir=shot_dir,
            shot_idx=5,
            smartref_cont_ref=None,
        )
    )
    assert out["anchored_motion_desc"] == "锚点A"
    assert out["frame_paths"] == [img]


def test_load_returns_none_when_bundle_exceeds_cap(tmp_path):
    """兜底：预备 bundle 超出当前视频模型 cap → 回退分支内重算。"""
    wd = str(tmp_path)
    p = _bare_pipeline(wd)
    p._max_reference_images = 1  # 当前模型 cap=1
    shot_dir = _shot_dir(wd, 7)
    imgs = []
    for i in range(2):
        img = os.path.join(wd, "key_elements", f"e{i}", "front.png")
        os.makedirs(os.path.dirname(img), exist_ok=True)
        open(img, "wb").write(b"x")
        imgs.append(os.path.relpath(img, wd))
    with open(os.path.join(shot_dir, "shot_description.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "_resolved_ref_bundle": [{"path": imgs[0], "label": "a"}, {"path": imgs[1], "label": "b"}],
                "_anchored_motion_desc": "x",
            },
            f,
        )
    # 2 张 > cap=1 → None
    assert p._load_prepared_multiref_prompt(_FakeShot(7), shot_dir) is None
    # 放宽 cap=2 → 命中复用
    p._max_reference_images = 2
    assert p._load_prepared_multiref_prompt(_FakeShot(7), shot_dir) is not None


def test_resolve_grid_panel_paths_sorted_skips_empty(tmp_path):
    """grid 视觉精修预备用的 panel 解析：按 panel_<n> 数字升序，跳过空文件与非 panel。"""
    wd = str(tmp_path)
    p = _bare_pipeline(wd)
    panels_dir = os.path.join(wd, "shots", "0", "grid_panels")
    os.makedirs(panels_dir, exist_ok=True)
    # 乱序写入 + 一个空文件 + 一个非 panel 文件
    for n in (2, 0, 10, 1):
        with open(os.path.join(panels_dir, f"panel_{n}.png"), "wb") as f:
            f.write(b"x")
    open(os.path.join(panels_dir, "panel_5.png"), "wb").close()  # 空 → 跳过
    open(os.path.join(panels_dir, "notes.txt"), "wb").write(b"x")  # 非 panel → 跳过
    out = p._resolve_grid_panel_paths_from_disk(0)
    assert [os.path.basename(x) for x in out] == [
        "panel_0.png", "panel_1.png", "panel_2.png", "panel_10.png",
    ]


def test_resolve_grid_panel_paths_empty_when_no_dir(tmp_path):
    p = _bare_pipeline(str(tmp_path))
    assert p._resolve_grid_panel_paths_from_disk(3) == []


def test_grid_prepare_noop_when_visual_refine_off(tmp_path):
    """visual_refine_with_vlm=False → grid 预备直接返回，不触碰任何 shot。"""
    wd = str(tmp_path)
    p = _bare_pipeline(wd)
    p._visual_refine_with_vlm = False

    async def _boom(*a, **k):
        raise AssertionError("关闭视觉精修时不应解析 panel / 调 VLM")

    p._resolve_grid_panel_paths_from_disk = _boom  # type: ignore[assignment]
    # 不应抛出
    asyncio.run(p._prepare_grid_video_prompts([_FakeShot(0)]))


def test_resolve_computes_when_no_prepared(tmp_path):
    """无预备产物时回退现算并落盘。"""
    wd = str(tmp_path)
    p = _bare_pipeline(wd)
    shot_dir = _shot_dir(wd, 6)
    p._max_reference_images = 7

    async def _fake_prepare(shot_description, cap, smartref_cont_ref):
        assert cap == 7
        assert smartref_cont_ref is None
        return {
            "reference_descriptors": [],
            "frame_paths": [],
            "video_mode": "t2v",
            "anchored_motion_desc": "",
            "cont_descriptor": None,
        }

    p._prepare_multiref_shot_prompt = _fake_prepare  # type: ignore[assignment]
    out = asyncio.run(
        p._resolve_multiref_prepared(
            shot_description=_FakeShot(6),
            shot_dir=shot_dir,
            shot_idx=6,
            smartref_cont_ref=None,
        )
    )
    assert out["video_mode"] == "t2v"
    # 现算结果应已落盘
    data = json.load(open(os.path.join(shot_dir, "shot_description.json"), encoding="utf-8"))
    assert data["_resolved_ref_bundle"] == []
