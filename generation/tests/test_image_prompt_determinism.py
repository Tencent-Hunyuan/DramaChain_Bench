"""图像组件对比「提示词统一」固化测试。

结论：图像阶段（角色肖像 + 关键元素）的 prompt 是**纯模板拼装**——
- `build_front/side/back_portrait_prompt` = `str.format(...)`，无 LLM/VLM；
- `KeyElementImageGenerator.generate` 同样用 `*_template.format(...)`。

输入（角色 `static_features` / 关键元素描述）来自 LLM 文本产物，图像模型对比里通过
`reuse=llm_text` 在各图像模型间共享；`style` 固定。故同一角色/元素喂给不同图像模型
的 prompt **字节级一致**——天然满足"图像组件对比提示词统一"，无需共享改写阶段。

本测试固化该性质（防止未来在 prompt 构建里引入每分支 LLM/VLM 改写而破坏一致性）。
"""

from dramachain_agent.agents.character_portraits_generator import (
    build_front_portrait_prompt,
    build_side_portrait_prompt,
    build_back_portrait_prompt,
)
from dramachain_agent.interfaces import CharacterInScene


def _char():
    return CharacterInScene(
        idx=0,
        identifier_in_scene="林夏",
        is_visible=True,
        static_features="短发，灰色连帽衫，深蓝色围裙",
        dynamic_features="",
    )


def test_front_prompt_deterministic_and_input_driven():
    c = _char()
    style = "动漫风格"
    a = build_front_portrait_prompt(c, style)
    b = build_front_portrait_prompt(c, style)
    assert a == b  # 纯函数：同输入同输出
    # prompt 完全由 identifier + static_features + style 决定（无随机/无 LLM）
    assert "林夏" in a
    assert "短发，灰色连帽衫，深蓝色围裙" in a
    assert "动漫风格" in a


def test_side_back_prompt_deterministic_no_features_leak():
    c = _char()
    style = "真人风格"
    assert build_side_portrait_prompt(c, style) == build_side_portrait_prompt(c, style)
    assert build_back_portrait_prompt(c, style) == build_back_portrait_prompt(c, style)
    # 侧/背视图靠正面参考图驱动，不内联 features（仅显式重申 style）
    side = build_side_portrait_prompt(c, style)
    assert "短发，灰色连帽衫，深蓝色围裙" not in side
    assert "真人风格" in side


def test_same_inputs_identical_across_calls_simulating_image_models():
    """模拟两个图像模型分支：输入（角色文本 + style）相同 → prompt 字节级一致。"""
    c = _char()
    style = "动漫风格"
    # 分支 A 与分支 B 用同一份复用自 llm_text 的角色文本构建 prompt
    branch_a = build_front_portrait_prompt(c, style)
    branch_b = build_front_portrait_prompt(
        CharacterInScene(
            idx=0,
            identifier_in_scene="林夏",
            is_visible=True,
            static_features="短发，灰色连帽衫，深蓝色围裙",
            dynamic_features="",
        ),
        style,
    )
    assert branch_a == branch_b
