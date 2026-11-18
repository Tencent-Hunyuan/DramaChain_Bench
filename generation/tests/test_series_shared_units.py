"""短剧/多集系列「共享阶段 vs 笛卡尔积」执行单元构建逻辑测试。

覆盖 web/series_runner.py 新增的：
- _build_units：regular（笛卡尔积）/ shared（按 (LLM,Image) 分组共享前置）单元展开
- _video_share_key：按高级模式支持 / duration-aware 时长能力分桶（自动降级）
- _combo_label / _combo_from_rec：多视频单元标签与新旧 schema 兼容

不触发任何真实 pipeline / API 调用，纯逻辑校验。
"""

import pytest

pytest.importorskip("fastapi")
from dramachain_agent.web import series_runner as s


# 真实存在的视频组件 YAML（其 max_reference_images / supported_durations 决定可否共享）
#   seedance_2_5 : max_reference_images=30, maxdur=30
#   wan_3_0      : max_reference_images=10, maxdur=30
#   minimax_h3   : max_reference_images=9,  maxdur=15
#   veo_3_1      : max_reference_images=3,  maxdur=8
V_SEEDANCE = "seedance_2_5.yaml"
V_WAN = "wan_3_0.yaml"
V_MINIMAX = "minimax_h3.yaml"
V_VEO = "veo_3_1.yaml"

# 高级生成范式（multiref / grid）只在「支持多参考图」的视频模型间做对比。
# veo_3_1 cap=3，grid 需要 mri≥4，不纳入。
_ADV_VIDEOS = [V_SEEDANCE, V_WAN, V_MINIMAX]

L = "l.yaml"
I = "i.yaml"


def _videos_of(units):
    return [sorted(u["videos"]) for u in units]


# ─────────────────────────── regular（笛卡尔积）───────────────────────────

def test_regular_is_full_cartesian():
    """regular 模式：每个 (LLM,Image,Video) 各成一个单元，shared 全 False。"""
    units = s._build_units([L], [I], [V_MINIMAX, V_VEO], "regular", None, False)
    assert len(units) == 2
    assert all(u["shared"] is False for u in units)
    assert all(len(u["videos"]) == 1 for u in units)


def test_regular_multi_llm_image_cartesian_count():
    units = s._build_units(["l1.yaml", "l2.yaml"], ["i1.yaml"], [V_MINIMAX, V_VEO],
                           "regular", None, False)
    # 2 LLM × 1 Image × 2 Video = 4 个独立单元
    assert len(units) == 4
    assert all(not u["shared"] for u in units)


# ─────────────────────────── shared（共享阶段）───────────────────────────

def test_shared_standard_no_das_all_share():
    """标准模式 + 非 duration-aware：同 (LLM,Image) 下所有视频模型共享前置（1 个单元）。"""
    units = s._build_units([L], [I], [V_MINIMAX, V_VEO, V_WAN], "shared", None, False)
    assert len(units) == 1
    assert units[0]["shared"] is True
    assert sorted(units[0]["videos"]) == sorted([V_MINIMAX, V_VEO, V_WAN])


def test_shared_duration_aware_splits_by_max_duration():
    """duration-aware：按 max(supported_durations) 分桶。

    seedance_2_5=30 与 wan_3_0=30 → 同 30s 桶共享；minimax_h3=15 → 单独一桶。
    """
    units = s._build_units([L], [I], [V_SEEDANCE, V_MINIMAX, V_WAN], "shared", None, True)
    shared = sorted(sorted(u["videos"]) for u in units if u["shared"])
    solo = [u["videos"] for u in units if not u["shared"]]
    assert shared == [sorted([V_SEEDANCE, V_WAN])]
    assert solo == [[V_MINIMAX]]


def test_shared_duration_aware_same_duration_shares():
    """duration-aware 但时长能力一致（都 30s）→ 仍可共享。"""
    units = s._build_units([L], [I], [V_SEEDANCE, V_WAN], "shared", None, True)
    assert len(units) == 1
    assert units[0]["shared"] is True


def test_shared_multiref_buckets_by_ref_count():
    """multiref（需 mri≥2）：按精确 max_reference_images 分桶。

    seedance=30 / wan=10 / minimax=9 三个不同 cap → 三个单模型桶（shared=False）。
    """
    units = s._build_units([L], [I], _ADV_VIDEOS, "shared", "multiref", False)
    got = sorted(sorted(u["videos"]) for u in units)
    assert got == sorted([[V_SEEDANCE], [V_WAN], [V_MINIMAX]])
    assert all(not u["shared"] for u in units)


def test_shared_grid_buckets_by_ref_count():
    """grid（需 mri≥4）：同样按 ref 上限分三桶。"""
    units = s._build_units([L], [I], _ADV_VIDEOS, "shared", "grid", False)
    got = sorted(sorted(u["videos"]) for u in units)
    assert got == sorted([[V_SEEDANCE], [V_WAN], [V_MINIMAX]])
    assert all(not u["shared"] for u in units)


def test_shared_advanced_duration_aware_keeps_ref_buckets():
    """时长感知开启时仍按 (duration, ref) 分桶：seedance 与 wan 同 30s 但 cap 不同，
    不会合成一桶。"""
    for mode in ("multiref", "grid"):
        units = s._build_units([L], [I], _ADV_VIDEOS, "shared", mode, True)
        got = sorted(sorted(u["videos"]) for u in units)
        assert got == sorted([[V_SEEDANCE], [V_WAN], [V_MINIMAX]]), f"mode={mode} got {got}"


def test_shared_advanced_unified_cap_collapses_to_one_bucket():
    """统一参考图 cap=9：三个高级模型 min(cap, 9) 全部落 ref:9 → 1 个共享桶。"""
    for mode in ("multiref", "grid"):
        units = s._build_units([L], [I], _ADV_VIDEOS, "shared", mode, False,
                               ref_cap_override=9)
        assert len(units) == 1, f"mode={mode} units={units}"
        assert units[0]["shared"] is True
        assert sorted(units[0]["videos"]) == sorted(_ADV_VIDEOS), f"mode={mode}"


def test_shared_advanced_unified_cap_cap4_collapses():
    """统一 cap=4（grid 下界）：min(cap, 4) 对所有模型都=4 → 同样塌成 1 桶。"""
    units = s._build_units([L], [I], _ADV_VIDEOS, "shared", "grid", False,
                           ref_cap_override=4)
    assert len(units) == 1
    assert sorted(units[0]["videos"]) == sorted(_ADV_VIDEOS)


def test_shared_advanced_unified_cap_min_semantics_keeps_lower_separate():
    """min 语义：override 高于部分模型能力时，低能力模型保留自身上限、独立分桶。

    cap=10：seedance/wan → 10；minimax → min(9,10)=9 → 2 桶。
    """
    units = s._build_units([L], [I], _ADV_VIDEOS, "shared", "grid", False,
                           ref_cap_override=10)
    got = sorted(sorted(u["videos"]) for u in units)
    assert got == sorted([
        sorted([V_SEEDANCE, V_WAN]),
        [V_MINIMAX],
    ])


def test_video_share_key_unified_cap_aligns_buckets():
    """_video_share_key：cap=9 时 cap-30 与 cap-9 模型得到相同 ref 桶标识。"""
    k_seed = s._video_share_key(V_SEEDANCE, "multiref", False, ref_cap_override=9)
    k_mm = s._video_share_key(V_MINIMAX, "multiref", False, ref_cap_override=9)
    assert k_seed == k_mm
    assert k_seed.endswith("ref:9")
    assert s._video_share_key(V_SEEDANCE, "multiref", False) != \
        s._video_share_key(V_MINIMAX, "multiref", False)


def test_shared_groups_per_llm_image():
    """shared 模式按 (LLM,Image) 分组：2 LLM × 1 Image，各组内多视频共享 → 2 个共享单元。"""
    units = s._build_units(["l1.yaml", "l2.yaml"], [I], [V_MINIMAX, V_VEO],
                           "shared", None, False)
    assert len(units) == 2
    assert all(u["shared"] is True for u in units)
    assert {u["llm"] for u in units} == {"l1.yaml", "l2.yaml"}


def test_shared_single_video_is_not_shared():
    """shared 模式但只选 1 个视频模型 → 单元 shared=False（等价单次执行）。"""
    units = s._build_units([L], [I], [V_MINIMAX], "shared", None, False)
    assert len(units) == 1
    assert units[0]["shared"] is False


# ─────────────────────────── 标签 / 记录 schema 兼容 ───────────────────────────

def test_combo_label_single_vs_group():
    assert s._combo_label(L, I, [V_MINIMAX]) == "l×i×minimax_h3"
    assert s._combo_label(L, I, [V_MINIMAX, V_VEO]) == "l×i×minimax_h3+veo_3_1"
    assert s._combo_label(L, I, [V_VEO, V_MINIMAX]) == "l×i×minimax_h3+veo_3_1"


def test_combo_from_rec_legacy_single_video():
    """旧系列记录（单 video 字符串、无 videos/shared）→ 解析为单视频常规单元。"""
    llm, img, videos, shared = s._combo_from_rec({"llm": L, "image": I, "video": V_MINIMAX})
    assert (llm, img, videos, shared) == (L, I, [V_MINIMAX], False)


def test_combo_from_rec_new_shared_schema():
    llm, img, videos, shared = s._combo_from_rec(
        {"llm": L, "image": I, "videos": [V_MINIMAX, V_VEO], "shared": True}
    )
    assert videos == [V_MINIMAX, V_VEO]
    assert shared is True


def test_video_caps_reads_real_yaml():
    """能力读取应能从真实 YAML 取到字段（确保分组判据基于真实配置）。"""
    caps = s._video_caps(V_SEEDANCE)
    assert caps.get("max_reference_images") == 30
    assert isinstance(caps.get("supported_durations"), list)


def test_grid_placeholder_is_shipped_and_grid_capable():
    """短剧图像模型对比 grid 占位必须是已收录、且 cap≥4 的高级视频模型。"""
    ph = s._grid_frame_placeholder_video()
    assert ph == "minimax_h3.yaml"
    caps = s._video_caps(ph)
    assert caps.get("max_reference_images") >= 4
    assert max(caps.get("supported_durations") or [0]) >= 8


def test_judger_ui_fallbacks_exist_on_disk():
    from pathlib import Path
    d = Path("configs/components/judger")
    for name in (
        "gemini_3_flash.yaml",
        "gemini_3_1_pro.yaml",
        "gpt_5_5.yaml",
        "claude_opus_4_8.yaml",
    ):
        assert (d / name).is_file(), name
