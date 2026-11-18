"""角色肖像完整性校验：不可见角色应跳过（不可见角色本就不生成肖像）。

回归 bug：``_collect_missing_required_portraits`` 曾对所有角色要求 front/side/back，
把不可见角色（如旁白/提及但不出镜的人物）误判为"缺失" → 抛
``Character portrait stage incomplete``，中断流水线。修复后不可见角色直接跳过。
"""

from dramachain_agent.pipelines.script2video_pipeline import Script2VideoPipeline
from dramachain_agent.interfaces import CharacterInScene


def _bare_pipeline():
    p = Script2VideoPipeline.__new__(Script2VideoPipeline)
    p.working_dir = "/nonexistent_wd_for_test"
    return p


def _char(idx, name, visible):
    return CharacterInScene(
        idx=idx, identifier_in_scene=name, is_visible=visible,
        static_features="x" if visible else "", dynamic_features="",
    )


def test_invisible_character_not_flagged_missing():
    p = _bare_pipeline()
    chars = [_char(0, "陈叔", visible=False)]
    # registry 为空（不可见角色没生成肖像）→ 不应判为缺失
    missing = p._collect_missing_required_portraits(chars, {})
    assert missing == []


def test_visible_character_still_flagged_when_missing():
    p = _bare_pipeline()
    chars = [_char(0, "林夏", visible=True)]
    missing = p._collect_missing_required_portraits(chars, {})
    assert len(missing) == 1
    assert missing[0]["character"] == "林夏"
    assert set(missing[0]["missing_views"]) == {"front", "side", "back"}


def test_mixed_only_visible_missing_reported():
    p = _bare_pipeline()
    chars = [
        _char(0, "陈叔", visible=False),
        _char(1, "林夏", visible=True),
    ]
    missing = p._collect_missing_required_portraits(chars, {})
    assert [m["character"] for m in missing] == ["林夏"]
