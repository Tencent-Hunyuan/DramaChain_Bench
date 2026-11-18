# -*- coding: utf-8 -*-
"""
CompositeGridImageConfig — 宫格 / 多关键帧合成图配置与元数据

本模块定义"多节拍参考图集合"的统一数据模型，覆盖两条业务路线：

- **路线 A (grid2v)**：N 个 ``InternalCut`` → GPT Image 2 一次生成 1 张大宫格
  contact-sheet（``composite_image_path`` 非空），再裁剪为 N 张分图
  （``cropped_panel_paths``）。视频阶段用整张合成图作为 ``refimg2v`` 的
  单参考。
- **路线 B (keyframe2v)**：N 个 ``InternalCut`` → image_generator 多次独立
  调用产 N 张关键帧（``cropped_panel_paths`` 直接持有 N 条路径，
  ``composite_image_path = None``）。视频阶段把 N 张图作为 ``refimg2v``
  的多参考，pipeline 在 prompt 里注入 ``Cut N → grid 位置``。

判定规则：``composite_image_path is not None`` ⇒ 路线 A；否则 ⇒ 路线 B。
两条路线共用 ``cuts / grid_rows / grid_cols / cropped_panel_paths`` 字段。
"""

import math
from typing import List, Optional, Tuple
from pydantic import BaseModel, Field

from .internal_cut import InternalCut


# ──────────────────────────────────────────────────────────────────────────────
# 宫格尺寸计算工具
# ──────────────────────────────────────────────────────────────────────────────

def compute_grid_dimensions(
    num_cuts: int,
    video_ratio: str = "16:9",
) -> Tuple[int, int]:
    """
    根据节拍数量和目标视频比例，自动计算最优的宫格行列数。

    策略：
    1. 枚举所有合理的 rows × cols 组合（rows, cols ∈ [1, max_dim]）
    2. 选取满足 rows * cols >= num_cuts 的最小矩形
    3. 在候选中，选整体宫格图宽高比最接近视频比例的那个

    Args:
        num_cuts: 节拍（格子）总数，≥ 1
        video_ratio: 目标视频宽高比，如 "16:9" / "9:16" / "1:1"

    Returns:
        (rows, cols) 元组
    """
    if num_cuts <= 0:
        raise ValueError(f"num_cuts 必须 ≥ 1，当前值: {num_cuts}")

    # 解析目标宽高比
    try:
        w_str, h_str = video_ratio.strip().split(":")
        target_ratio = float(w_str) / float(h_str)
    except Exception:
        target_ratio = 16.0 / 9.0

    max_dim = max(num_cuts, 6)  # 最大行/列数上限

    best: Optional[Tuple[int, int]] = None
    best_score = float("inf")

    for rows in range(1, max_dim + 1):
        for cols in range(1, max_dim + 1):
            if rows * cols < num_cuts:
                continue
            # 空格子数（越少越好）
            waste = rows * cols - num_cuts
            # 宫格图整体的宽高比 ≈ cols / rows（每格假设为正方形，整体比例为列宽/行高）
            # 实际每格宽高比应接近 video_ratio，这里用格子数比来近似
            grid_ratio = cols / rows
            ratio_diff = abs(grid_ratio - target_ratio)
            # 打分：废格惩罚 + 比例差惩罚
            score = waste * 2.0 + ratio_diff * 3.0
            if score < best_score:
                best_score = score
                best = (rows, cols)

    if best is None:
        # fallback: 单行
        return (1, num_cuts)

    return best


# ──────────────────────────────────────────────────────────────────────────────
# 数据模型
# ──────────────────────────────────────────────────────────────────────────────

class CompositeGridImageConfig(BaseModel):
    """
    宫格 / 多关键帧的统一参考图集合配置 + 生成结果元数据。

    两条路线共用本模型，由 ``composite_image_path`` 是否为空来区分：

    - **路线 A (grid2v)**：``composite_image_path`` 是单张大宫格 contact-sheet
      的绝对路径；``cropped_panel_paths`` 是从该合成图裁剪出的 N 张分图，
      仅作画质增强 / 调试用，不参与视频生成调用。
    - **路线 B (keyframe2v)**：``composite_image_path = None``；
      ``cropped_panel_paths`` 直接持有 N 张独立生成的关键帧图。

    在 pipeline 的视频阶段：
    - 路线 A：``frame_paths = [composite_image_path]``，video_mode=refimg2v。
    - 路线 B：``frame_paths = cropped_panel_paths``，video_mode=refimg2v + pipeline
      在 prompt 中注入 ``Cut N → grid 位置``。
    """

    # ── 来自 InternalCut 列表 ──────────────────────────────────────────────────

    cuts: List[InternalCut] = Field(
        description="按时间顺序排列的节拍列表（至少 2 个）",
        min_length=2,
    )

    # ── 网格布局 ───────────────────────────────────────────────────────────────
    # 仅路线 A (grid2v / 合成图) 真正需要 grid 概念 —— 路线 B (keyframe2v) 是
    # N 张独立关键帧，不需要任何 grid 排布／网格坐标，因此 grid_rows / grid_cols
    # 在路线 B 下为 None；prompt 拼装阶段也会跳过任何 "grid position" 文案。

    grid_rows: Optional[int] = Field(
        default=None,
        ge=1,
        description="合成图的行数（仅路线 A 必填；路线 B 留 None）",
    )

    grid_cols: Optional[int] = Field(
        default=None,
        ge=1,
        description="合成图的列数（仅路线 A 必填；路线 B 留 None）",
    )

    cell_aspect_ratio: str = Field(
        default="16:9",
        description=(
            "每个格子的宽高比，应与最终视频的 ratio 保持一致。"
            "格式：'16:9' / '9:16' / '1:1'。"
        ),
    )

    # ── 生成结果路径（pipeline 填充）────────────────────────────────────────────

    composite_image_path: Optional[str] = Field(
        default=None,
        description=(
            "路线 A：合成图 PNG 绝对路径。"
            "路线 B：固定为 None（无单张大图，只有 N 张独立关键帧）。"
        ),
    )

    cropped_panel_paths: List[str] = Field(
        default_factory=list,
        description=(
            "按 cut_idx 顺序排列的 N 张面板图绝对路径（.png）。"
            "路线 A：从合成图裁剪而来；路线 B：image_generator 独立产出。"
        ),
    )

    # ── 可选样式控制 ──────────────────────────────────────────────────────────

    separator_color: str = Field(
        default="neutral gray",
        description="格子分隔线颜色描述（写入 prompt），如 'neutral gray' / 'white' / 'black'",
    )

    show_cut_indices: bool = Field(
        default=True,
        description="是否在每个格子左上角显示节拍编号（如 ①②③）",
    )

    style_hint: Optional[str] = Field(
        default=None,
        description=(
            "可选的风格提示，追加到合成图 prompt 末尾。"
            "如 'cinematic film grain' / 'high contrast noir style'。"
        ),
    )

    # ── 属性计算 ──────────────────────────────────────────────────────────────

    @property
    def total_cells(self) -> int:
        """网格总格子数（仅路线 A 有意义；路线 B 返回关键帧数量作为兜底）。"""
        if self.grid_rows is None or self.grid_cols is None:
            return len(self.cropped_panel_paths) or self.num_cuts
        return self.grid_rows * self.grid_cols

    @property
    def num_cuts(self) -> int:
        """节拍数量。"""
        return len(self.cuts)

    @property
    def has_empty_cells(self) -> bool:
        """是否有空格子（grid 空间 > 节拍数）。路线 B 不存在 grid 概念，恒为 False。"""
        if self.grid_rows is None or self.grid_cols is None:
            return False
        return self.total_cells > self.num_cuts

    @property
    def is_route_a_composite(self) -> bool:
        """是否为路线 A（已生成单张合成图）。"""
        return self.composite_image_path is not None

    @property
    def is_route_b_keyframes(self) -> bool:
        """是否为路线 B（多张独立关键帧，无单张合成图）。"""
        return self.composite_image_path is None and len(self.cropped_panel_paths) > 0

    def is_generated(self) -> bool:
        """检查参考图（合成图或关键帧集合）是否已生成。"""
        return self.is_route_a_composite or len(self.cropped_panel_paths) > 0

    def get_cut_at_position(self, row: int, col: int) -> Optional[InternalCut]:
        """
        获取指定网格位置的节拍（仅路线 A 有意义；路线 B 调用会 raise）。

        节拍按行优先（row-major）顺序排列：
          (0,0)=cut[0], (0,1)=cut[1], ..., (0,cols-1)=cut[cols-1], (1,0)=cut[cols], ...

        若该位置超出节拍数范围，返回 None（对应空格子）。
        """
        if self.grid_rows is None or self.grid_cols is None:
            raise ValueError(
                "get_cut_at_position 仅适用于路线 A（grid2v 合成图）；"
                "路线 B 没有 grid 排布，请直接按 cuts 时间顺序读取。"
            )
        linear_idx = row * self.grid_cols + col
        if linear_idx < len(self.cuts):
            return self.cuts[linear_idx]
        return None

    def get_cell_size_pixels(
        self,
        composite_width: int = 1536,
    ) -> Tuple[int, int]:
        """
        根据合成图总宽度，计算每个格子的像素尺寸（仅路线 A）。

        Args:
            composite_width: 合成图总宽度（像素），默认 1536（GPT Image 2 默认宽度）

        Returns:
            (cell_width, cell_height) 元组
        """
        if self.grid_cols is None:
            raise ValueError(
                "get_cell_size_pixels 仅适用于路线 A；路线 B 没有 grid 概念。"
            )
        try:
            w_str, h_str = self.cell_aspect_ratio.split(":")
            ar = float(w_str) / float(h_str)
        except Exception:
            ar = 16.0 / 9.0

        cell_w = composite_width // self.grid_cols
        cell_h = round(cell_w / ar)
        return (cell_w, cell_h)

    @classmethod
    def from_internal_cuts(
        cls,
        cuts: List[InternalCut],
        video_ratio: str = "16:9",
        **kwargs,
    ) -> "CompositeGridImageConfig":
        """
        从 InternalCut 列表构建 CompositeGridImageConfig，自动计算网格尺寸。

        Args:
            cuts: 节拍列表（按时间顺序，≥ 2 个）
            video_ratio: 目标视频宽高比，用于网格布局优化
            **kwargs: 其他字段（separator_color、style_hint 等）

        Returns:
            CompositeGridImageConfig 实例
        """
        if len(cuts) < 2:
            raise ValueError(f"宫格模式需要至少 2 个节拍，当前只有 {len(cuts)} 个")

        rows, cols = compute_grid_dimensions(len(cuts), video_ratio)

        return cls(
            cuts=cuts,
            grid_rows=rows,
            grid_cols=cols,
            cell_aspect_ratio=video_ratio,
            **kwargs,
        )


__all__ = [
    "InternalCut",
    "CompositeGridImageConfig",
    "compute_grid_dimensions",
]
