# -*- coding: utf-8 -*-
"""
InternalCut — 镜头内部节拍（多宫格生视频的原子单元）

每个 InternalCut 对应宫格合成图中的一个格子（cell），描述该格子应当呈现的
视觉内容、可见角色以及时长提示。多个 InternalCut 组合成一张 contact sheet，
再由视频生成器（refimg2v 模式）转化为连续视频。
"""

from pydantic import BaseModel, Field
from typing import List, Optional


class InternalCut(BaseModel):
    """
    镜头内部节拍：宫格合成图中的单个格子。

    cut_idx 从 0 开始，按时间顺序排列（即宫格中的显示顺序和视频播放顺序一致）。
    """

    cut_idx: int = Field(
        ge=0,
        description="节拍索引，从 0 开始，决定在宫格中的顺序和编号（宫格中显示 cut_idx+1）",
        examples=[0, 1, 2],
    )

    visual_desc: str = Field(
        description=(
            "该节拍的视觉描述，用于合成图的生成 prompt。"
            "应包含角色位置/动作/表情、场景环境、镜头语言等信息。"
            "角色标识符需用尖括号括起（如 <Alice>）。"
        ),
        examples=[
            "Medium shot of <Alice> turning around, surprise on her face, warm café lighting.",
            "Close-up of the cup of coffee, steam rising, blurred background.",
        ],
    )

    vis_char_idxs: List[int] = Field(
        default_factory=list,
        description="该节拍中可见角色的索引列表（对应 characters 列表中的 idx）",
        examples=[[0, 1], [0], []],
    )

    duration_hint: Optional[float] = Field(
        default=None,
        ge=0.5,
        description=(
            "该节拍在最终视频中的建议时长（秒）。"
            "None 表示由 pipeline 根据总时长均分。"
        ),
        examples=[2.0, 3.5, None],
    )

    motion_desc: Optional[str] = Field(
        default=None,
        description=(
            "该节拍的动态描述，用于视频生成 prompt。"
            "若为 None，则使用 visual_desc 作为替代。"
        ),
        examples=[
            "Alice slowly turns her head, eyes widening with realization.",
            None,
        ],
    )

    audio_desc: Optional[str] = Field(
        default=None,
        description=(
            "该节拍的音频描述，格式与 ShotDescription.audio_desc 一致。"
            "可为 [Sound Effect]、[Speaker] 或混合格式。"
        ),
        examples=[
            "[Speaker] Alice (Surprised): What?!",
            "[Sound Effect] Café ambient noise, distant chatter",
            None,
        ],
    )

    def get_display_number(self) -> int:
        """返回在宫格图中显示的编号（1-indexed）。"""
        return self.cut_idx + 1

    def get_motion_or_visual(self) -> str:
        """返回动态描述，若无则回退到视觉描述。"""
        return self.motion_desc if self.motion_desc else self.visual_desc


__all__ = ["InternalCut"]
