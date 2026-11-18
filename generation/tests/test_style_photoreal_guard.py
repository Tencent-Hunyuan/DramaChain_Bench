"""风格题材判定与「反写实」约束的回归测试（不触发任何 API 调用）。

锁定两个已知问题：

1. **否定语境误判**（interfaces/style_preset.py）
   ``live_action`` 按文件名排在 ``manju`` 之前，朴素子串匹配又不看否定语境，于是
   ``"动漫风格，非写实、非真人实拍"`` 会命中 live_action、把 allow_photoreal 反向
   打开，产出与意图完全相反的写实画面。而"不要真人"正是最自然的表达方式。

2. **关键元素图硬编码实拍锚点**（agents/key_element_image_generator.py）
   scene/prop 模板原先硬编码 "Roger Deakins composition" / "plausible film grain"，
   只有一行 ``Style: 动漫风格`` 会被压倒，漫剧任务因此容易产出写实 CG 场景图。这些图正是
   grid2v / multiref2v 喂给 refimg2v 的参考图，写实参考图会把视频链路整体带偏。
   composite_grid_generator 与 grid_video_prompt 早有 allow_photoreal 分支，此处漏了。

   该切换由 ``DRAMACHAIN_AGENT_KEY_ELEMENT_STYLE_AWARE`` 控制且**默认关**：默认 prompt 固定不变、
   不随题材变化，保证不同图像模型收到逐字相同的输入、结果之间可比；本文件的
   ``test_default_*_prompt_is_fixed`` 负责看门。

跑法：
    ./.venv/bin/python -m pytest tests/test_style_photoreal_guard.py -v
"""

import pytest

from dramachain_agent.agents.key_element_image_generator import (
    _PROMPT_TEMPLATE_PROP_FRONT,
    _PROMPT_TEMPLATE_SCENE_FRONT,
    _STYLE_AWARE_ENV,
    KeyElementImageGenerator,
)
from dramachain_agent.interfaces.style_preset import resolve_preset_for_style, style_allows_photoreal

ANIME = "动漫风格"
LIVE = "写实，真人风格，电影级光影，真实人物质感，实拍质感"


# ─────────────────── 题材判定：否定语境不得反向命中 ───────────────────

@pytest.mark.parametrize("style", [
    ANIME,
    "动漫风格，日式二维动画，赛璐璐平涂上色，清晰线稿",
    # 以下四条都含 live_action 的关键词（写实/真人/实拍/真实），但都是否定语境
    "动漫风格，非写实、非3D、非真人实拍",
    "动漫风格，避免真实质感",
    "动漫风格，尽量不要出现写实画面",
    "动漫风格，禁止真人实拍",
])
def test_anime_style_never_flips_to_photoreal(style):
    """漫剧 style 里出现被否定的写实类关键词，仍须判为 manju + 禁止写实。"""
    preset = resolve_preset_for_style(style)
    assert preset is not None and preset.id == "manju", style
    assert style_allows_photoreal(style) is False, style


@pytest.mark.parametrize("style", [
    LIVE,
    "写实真人短剧，不要动漫化",   # 反向：动漫是被否定的，不能因此丢掉 live_action
    "photorealistic cinematic look",
])
def test_live_action_still_detected(style):
    """真人剧判定不能被否定语境改造破坏。"""
    preset = resolve_preset_for_style(style)
    assert preset is not None and preset.id == "live_action", style
    assert style_allows_photoreal(style) is True, style


def test_unmatched_style_defaults_to_no_photoreal():
    """未命中任何预设时回退禁止写实（保持漫剧历史行为）。"""
    assert resolve_preset_for_style("") is None
    assert style_allows_photoreal("") is False
    assert style_allows_photoreal("水彩绘本") is False


# ─────────────────── 关键元素图：默认措辞固定 / 开关开才按题材切换 ───────────────────

def _scene_prompt(style: str, allow_photoreal=None) -> str:
    frag = KeyElementImageGenerator._photoreal_fragments(style, allow_photoreal)
    return _PROMPT_TEMPLATE_SCENE_FRONT.format(
        name="老街茶馆", slugline="INT. 茶馆 - 夜", description="翻倒的竹椅与散落的茶碗",
        aspect_ratio="16:9", style=style,
        medium_scene=frag["medium_scene"],
        render_directive_scene=frag["render_directive_scene"],
        core_rules_head=frag["core_rules_head"],
        style_anchor_scene=frag["style_anchor_scene"],
        render_quality_scene=frag["render_quality_scene"],
        photoreal_guard=frag["photoreal_guard"],
    )


def _prop_prompt(style: str, allow_photoreal=None) -> str:
    frag = KeyElementImageGenerator._photoreal_fragments(style, allow_photoreal)
    return _PROMPT_TEMPLATE_PROP_FRONT.format(
        name="油纸伞", description="红色油纸伞", aspect_ratio="16:9", style=style,
        medium_prop=frag["medium_prop"],
        render_directive_prop=frag["render_directive_prop"],
        core_rules_head=frag["core_rules_head"],
        style_anchor_prop=frag["style_anchor_prop"],
        render_quality_prop=frag["render_quality_prop"],
        photoreal_guard=frag["photoreal_guard"],
    )


@pytest.fixture
def style_aware(monkeypatch):
    """打开按题材切换的总开关（默认关，见 _style_aware_enabled）。"""
    monkeypatch.setenv(_STYLE_AWARE_ENV, "1")


@pytest.fixture(autouse=True)
def _switch_off_by_default(monkeypatch):
    monkeypatch.delenv(_STYLE_AWARE_ENV, raising=False)


# ── 默认措辞契约：开关关时 prompt 逐字固定 ──
# 默认 prompt 固定不变，保证不同图像模型之间可比：开关关时每个模型收到的都是下面这些
# 原文。行内的**三连空格**来自原模板的行接续，属于固定措辞的一部分，不是笔误 ——
# 顺手"清理"掉就会让改动前后的结果不可比。
_FIXED_SCENE_LINES = (
    "Cinematic core rules (weave naturally into the rendered image, do NOT print as text):",
    "- Professional style anchor: write the look as an authored cinematographic style"
    "   (e.g. inspired by classic noir, Roger Deakins composition).",
    "- Rendering quality: fine texture, intricate material detail, plausible film"
    "   grain — production-grade, not generic stock.",
)
_FIXED_PROP_LINES = (
    "Cinematic core rules (weave naturally, do NOT print as text):",
    "- Professional style anchor: authored cinematic look (consistent with the rest"
    "   of this project's reference set).",
    "- Rendering quality: rich material micro-detail, scratches / wear / patina if the"
    "   description specifies condition, accurate scale cues.",
)


@pytest.mark.parametrize("style", [ANIME, LIVE, "水彩绘本", ""])
def test_default_scene_prompt_is_fixed(style):
    """开关关（默认）：无论什么题材，场景图 prompt 都逐字等于固定的默认措辞。"""
    p = _scene_prompt(style)
    assert p.startswith("Generate a single cinematic reference still of the location")
    assert "Render this as a cinematic empty-set still — frame the space, NOT the people." in p
    for line in _FIXED_SCENE_LINES:
        assert line in p, line
    assert "NO photorealism" not in p


@pytest.mark.parametrize("style", [ANIME, LIVE, "水彩绘本", ""])
def test_default_prop_prompt_is_fixed(style):
    """开关关（默认）：无论什么题材，道具图 prompt 都逐字等于固定的默认措辞。"""
    p = _prop_prompt(style)
    assert p.startswith("Generate a single cinematic product / hero-prop reference still")
    assert "Render this as a clean cinematic still of the prop only." in p
    for line in _FIXED_PROP_LINES:
        assert line in p, line
    assert "NO photorealism" not in p


@pytest.mark.parametrize("build", [_scene_prompt, _prop_prompt])
def test_anime_prompt_drops_live_action_anchors(build, style_aware):
    """漫剧（开关开）：不得出现具体实拍摄影锚点（这是产出写实 CG 的直接原因）。"""
    p = build(ANIME)
    assert "Roger Deakins" not in p
    assert "reference still" not in p
    # film grain 只允许出现在否定约束里
    for line in p.splitlines():
        if "film grain" in line:
            assert "NO " in line, line


@pytest.mark.parametrize("build", [_scene_prompt, _prop_prompt])
def test_anime_prompt_adds_photoreal_guard(build, style_aware):
    """漫剧（开关开）：必须显式反写实，并声明 Style 是媒介的唯一依据。"""
    p = build(ANIME)
    assert "NO photorealism" in p
    assert "2D illustration" in p
    assert "illustration" in p.lower()


@pytest.mark.parametrize("build", [_scene_prompt, _prop_prompt])
def test_live_action_prompt_keeps_original_anchors(build, style_aware):
    """真人剧（开关开）：保持原有实拍措辞，且不得注入反写实约束。"""
    p = build(LIVE)
    assert "Professional style anchor" in p
    assert "NO photorealism" not in p
    assert "2D illustration" not in p


def test_scene_and_prop_keep_their_own_photoreal_anchor(style_aware):
    """场景与道具的实拍锚点措辞各不相同，不能合并成一条 —— 合并会改掉道具的默认措辞。"""
    assert "Roger Deakins" in _scene_prompt(LIVE)
    assert "Roger Deakins" not in _prop_prompt(LIVE)
    assert "consistent with the rest" in _prop_prompt(LIVE)


@pytest.mark.parametrize("build", [_scene_prompt, _prop_prompt])
def test_style_declaration_always_present(build):
    """两种题材都必须把 style 原文写进 prompt。"""
    assert ANIME in build(ANIME)
    assert LIVE in build(LIVE)


def test_explicit_allow_photoreal_overrides_switch():
    """显式传 allow_photoreal 时不看开关也不看 style（调用方可单点强制覆盖）。"""
    assert "Roger Deakins" in _scene_prompt(ANIME, allow_photoreal=True)
    assert "NO photorealism" in _scene_prompt(LIVE, allow_photoreal=False)


def test_fragments_default_to_anime_on_unknown_style(style_aware):
    """开关开时未命中预设的 style 回退到禁止写实（与 style_allows_photoreal 一致）。"""
    frag = KeyElementImageGenerator._photoreal_fragments("水彩绘本", None)
    assert "NO photorealism" in frag["photoreal_guard"]


def test_switch_off_ignores_style_parsing():
    """开关关时不看 style：漫剧也拿写实片段（= 默认措辞），保证不同图像模型之间可比。"""
    frag = KeyElementImageGenerator._photoreal_fragments(ANIME, None)
    assert frag["photoreal_guard"] == ""
    assert "Roger Deakins" in frag["style_anchor_scene"]


# ── 任务级隔离：开关必须逐任务注入，不能污染并行的其它对比 ──────────────────

def test_switch_is_task_level_not_global():
    """``key_element_style_aware`` 默认 False：不设时不注入环境变量，
    并行运行、沿用默认 prompt 的其它任务完全不受影响。"""
    pytest.importorskip("fastapi")
    from dramachain_agent.web.models import SeriesCreateRequest, TaskSubmitRequest
    t = TaskSubmitRequest(task_name="t", llm=["a"], image=["b"], video=["c"])
    s = SeriesCreateRequest(archive="x", llm=["a"], image=["b"], video=["c"])
    assert t.key_element_style_aware is False
    assert s.key_element_style_aware is False


def test_series_passes_switch_down_to_episode_tasks():
    """系列级开关必须逐集传递，否则同一系列内各集措辞会不一致。"""
    pytest.importorskip("fastapi")
    from dramachain_agent.web.series_runner import _FULL_PROBE_SHARED_KEYS
    assert "key_element_style_aware" in _FULL_PROBE_SHARED_KEYS


@pytest.mark.parametrize("view,kwargs", [
    ("front", {}),
    ("left", {}),                                             # 非 front：以 front 为锚
    ("left", {"variant_anchor_image_path": "/tmp/a.png"}),    # 同视图状态变体
    ("left", {"cross_view_anchor_image_path": "/tmp/c.png"}),  # 跨视图直推
])
def test_all_view_paths_honour_anime_branch(view, kwargs):
    """四条出图路径都要按题材切换 —— 只修 front 会让 top/left 等视图漏回实拍措辞。"""
    import asyncio

    from dramachain_agent.interfaces import ImageOutput, KeyElement

    captured = {}

    class _FakeImageGen:
        async def generate_single_image(self, prompt, **_kw):
            captured["prompt"] = prompt
            return ImageOutput(fmt="url", ext="png", data="http://x/a.png")

    gen = KeyElementImageGenerator(image_generator=_FakeImageGen())
    element = KeyElement(element_id="E1", type="prop", name="油纸伞",
                         description="红色油纸伞", views=["front", "left"])
    asyncio.run(gen.generate(element=element, view=view, style=ANIME,
                             front_image_path="/tmp/f.png",
                             allow_photoreal=False, **kwargs))
    p = captured["prompt"]
    assert "NO photorealism" in p, f"{view}/{kwargs} 缺反写实约束"
    assert "cinematic reference still" not in p, f"{view}/{kwargs} 残留实拍措辞"


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
