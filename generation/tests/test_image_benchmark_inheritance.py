"""图像模型对比集间复用：reuse=llm_text 仍跨集继承肖像/关键元素图。

覆盖：
- web/series_runner._is_independent：reuse_stage=llm_text（图像模型对比）非独立、其余复用独立。
- inherited_assets._load_reused_char_idx_map：读复用 characters.json 的 name→idx。
- inherited_assets._materialize_characters reuse-mode：把继承肖像 hardlink 到「复用文本里
  该角色 idx」目录、建 registry、不覆盖复用 characters.json、跳过不在复用文本中的继承角色。
- inherited_assets._route_inherited_key_elements_onto_reused：把继承元素图路由叠加到复用
  registry 同 id 条目（patch image_paths），跳过不匹配的。
"""

import json
import os

import pytest

from dramachain_agent.pipelines import inherited_assets as ia
from dramachain_agent.interfaces.inherited_assets import (
    CharacterInherit, KeyElementInherit, SourceTaskRef, InheritedAssetsReport,
)


@pytest.fixture
def sr():
    pytest.importorskip("fastapi")
    from dramachain_agent.web import series_runner
    return series_runner


# ───────────────────────── _is_independent ─────────────────────────

def test_is_independent_image_benchmark_not_independent(sr):
    cfg = {"reuse_from_series": "s", "reuse_from_combo": "c", "reuse_stage": "llm_text"}
    assert sr._is_independent(cfg) is False  # 图像模型对比 → 继承启用


def test_is_independent_video_benchmark_independent(sr):
    cfg = {"reuse_from_series": "s", "reuse_from_combo": "c", "reuse_stage": "frames"}
    assert sr._is_independent(cfg) is True


def test_is_independent_llm_text_stop_independent(sr):
    assert sr._is_independent({"stop_after_stage": "llm_text"}) is True


def test_is_independent_normal_multiepisode_not_independent(sr):
    assert sr._is_independent({}) is False


# ───────────────────────── _load_reused_char_idx_map ─────────────────────────

def test_load_reused_char_idx_map(tmp_path):
    wd = str(tmp_path)
    with open(os.path.join(wd, "characters.json"), "w", encoding="utf-8") as f:
        json.dump([
            {"idx": 0, "identifier_in_scene": "林夏", "is_visible": True},
            {"idx": 3, "identifier_in_scene": "陈叔", "is_visible": False},
        ], f)
    m = ia._load_reused_char_idx_map(wd)
    assert m == {"林夏": 0, "陈叔": 3}


def test_load_reused_char_idx_map_missing(tmp_path):
    assert ia._load_reused_char_idx_map(str(tmp_path)) == {}


# ───────────────────────── _materialize_characters reuse-mode ─────────────────────────

def _make_source_task(tmp_path, name="林夏", idx=0):
    """造一个含 characters.json + 全三视图肖像的源任务，返回 (SourceTaskRef, task_id)。"""
    src = tmp_path / "src_task"
    src.mkdir()
    with open(src / "characters.json", "w", encoding="utf-8") as f:
        json.dump([{"idx": idx, "identifier_in_scene": name, "is_visible": True,
                    "static_features": "黑发红裙", "voice_style": ""}], f)
    pdir = src / "character_portraits" / f"{idx}_{name}"
    pdir.mkdir(parents=True)
    for view in ("front", "side", "back"):
        (pdir / f"{view}.png").write_bytes(b"img")
    return SourceTaskRef(task_id="ep1", working_dir=str(src))


def test_materialize_characters_reuse_mode_routes_onto_reused_idx(tmp_path):
    wd = tmp_path / "ep2"
    wd.mkdir()
    # 复用文本：该角色在 ep2 里 idx=5（与源 idx=0 不同）→ 肖像须落到 5_林夏
    with open(wd / "characters.json", "w", encoding="utf-8") as f:
        json.dump([{"idx": 5, "identifier_in_scene": "林夏", "is_visible": True,
                    "static_features": "ep2 文本（权威，不可被覆盖）"}], f)
    src_ref = _make_source_task(tmp_path, name="林夏", idx=0)

    ci = CharacterInherit(
        source_task_id="ep1", source_name="林夏",
        portrait_source_task_id="ep1", static_features_source_task_id="ep1",
        carry_portraits=True, regenerate_portrait=False,
    )
    report = InheritedAssetsReport()
    ia._materialize_characters(
        str(wd), [ci], {"ep1": src_ref}, report,
        idx_by_name=ia._load_reused_char_idx_map(str(wd)),
        write_characters_json=False,
    )

    # 肖像路由到复用 idx 目录
    routed = wd / "character_portraits" / "5_林夏"
    assert (routed / "front.png").exists()
    # registry 建好且键名一致
    reg = json.load(open(wd / "character_portraits_registry.json", encoding="utf-8"))
    assert "林夏" in reg and "front" in reg["林夏"]
    # 复用 characters.json 文本未被覆盖
    chars = json.load(open(wd / "characters.json", encoding="utf-8"))
    assert chars[0]["static_features"] == "ep2 文本（权威，不可被覆盖）"
    assert "_inherited" not in chars[0]


def test_materialize_characters_reuse_mode_skips_char_absent_in_reused_text(tmp_path):
    wd = tmp_path / "ep2"
    wd.mkdir()
    # 复用文本里没有 "路人甲" → 继承它应被跳过（不建孤儿目录）
    with open(wd / "characters.json", "w", encoding="utf-8") as f:
        json.dump([{"idx": 0, "identifier_in_scene": "林夏", "is_visible": True}], f)
    src_ref = _make_source_task(tmp_path, name="路人甲", idx=2)
    ci = CharacterInherit(
        source_task_id="ep1", source_name="路人甲",
        portrait_source_task_id="ep1", static_features_source_task_id="ep1",
        carry_portraits=True, regenerate_portrait=False,
    )
    report = InheritedAssetsReport()
    ia._materialize_characters(
        str(wd), [ci], {"ep1": src_ref}, report,
        idx_by_name=ia._load_reused_char_idx_map(str(wd)),
        write_characters_json=False,
    )
    assert not (wd / "character_portraits").exists() or not any(
        (wd / "character_portraits").iterdir()
    )


# ───────────────────────── key elements reuse-mode ─────────────────────────

def test_route_inherited_key_elements_patches_image_paths(tmp_path):
    wd = tmp_path / "ep2"
    wd.mkdir()
    # 复用 registry（llm_text 档）：元素文本，无 image_paths
    with open(wd / "key_elements_registry.json", "w", encoding="utf-8") as f:
        json.dump([
            {"element_id": "Element_Teahouse", "name": "茶馆", "type": "scene",
             "description": "木桌竹椅"},
            {"element_id": "Element_New", "name": "新道具", "type": "prop"},
        ], f)
    # 源任务 ep1：含 Element_Teahouse 的场景图 + 源 registry
    src = tmp_path / "src"
    edir = src / "key_elements" / "scenes" / "Element_Teahouse"
    edir.mkdir(parents=True)
    (edir / "front.png").write_bytes(b"img")
    with open(src / "key_elements_registry.json", "w", encoding="utf-8") as f:
        json.dump([{"element_id": "Element_Teahouse", "name": "茶馆", "type": "scene",
                    "image_paths": {"front": "key_elements/scenes/Element_Teahouse/front.png"}}], f)
    src_ref = SourceTaskRef(task_id="ep1", working_dir=str(src))

    ke = KeyElementInherit(source_task_id="ep1", source_name="Element_Teahouse")
    report = InheritedAssetsReport()
    ia._route_inherited_key_elements_onto_reused(str(wd), [ke], {"ep1": src_ref}, report)

    reg = json.load(open(wd / "key_elements_registry.json", encoding="utf-8"))
    teahouse = next(e for e in reg if e["element_id"] == "Element_Teahouse")
    # image_paths 被路由到 hardlink 进来的继承图
    assert teahouse["image_paths"]["front"] == "key_elements/scenes/Element_Teahouse/front.png"
    assert (wd / "key_elements/scenes/Element_Teahouse/front.png").exists()
    # 复用文本保留、未标 _inherited
    assert teahouse["description"] == "木桌竹椅"
    assert "_inherited" not in teahouse
    # 不匹配的复用元素（Element_New）保持原样、无 image_paths
    new = next(e for e in reg if e["element_id"] == "Element_New")
    assert "image_paths" not in new
