# -*- coding: utf-8 -*-
"""
Composite Image Utilities — 宫格合成图相关工具函数

本模块提供合成图（contact sheet）的裁剪、验证等基础操作：
- crop_composite_to_panels: 按算术分割将合成图切成独立面板
- detect_grid_separators: 可选的智能分隔线检测（基于像素强度）
- validate_composite_image: 验证合成图基本属性
"""

import logging
import os
from typing import List, Optional, Tuple

try:
    from PIL import Image
except ImportError:  # pragma: no cover
    Image = None


logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# 主裁剪函数
# ──────────────────────────────────────────────────────────────────────────────

def crop_composite_to_panels(
    composite_image_path: str,
    grid_rows: int,
    grid_cols: int,
    output_dir: str,
    num_cuts: Optional[int] = None,
    panel_filename_prefix: str = "panel",
    panel_filename_suffix: str = "png",
    inner_margin_ratio: float = 0.0,
) -> List[str]:
    """
    将合成图按 rows × cols 网格算术裁剪为独立面板图。

    面板按行优先（row-major）顺序输出：
      cut_idx 0 → (row=0, col=0)
      cut_idx 1 → (row=0, col=1)
      ...
      cut_idx (cols-1)            → (row=0, col=cols-1)
      cut_idx cols                → (row=1, col=0)
      ...

    Args:
        composite_image_path: 合成图绝对路径
        grid_rows: 网格行数
        grid_cols: 网格列数
        output_dir: 面板输出目录
        num_cuts: 实际节拍数（≤ rows*cols）。若为 None，按所有格子裁剪。
        panel_filename_prefix: 面板文件名前缀
        panel_filename_suffix: 面板文件扩展名（不含 ".")
        inner_margin_ratio: 每个面板向内的裁剪比例（0~0.1），用于剪除分隔线
            （如 0.02 表示每边裁掉 2%）

    Returns:
        裁剪后的面板路径列表（按 cut_idx 顺序）
    """
    if Image is None:
        raise RuntimeError("PIL 未安装，无法裁剪合成图")

    if not os.path.exists(composite_image_path):
        raise FileNotFoundError(f"合成图不存在: {composite_image_path}")

    if grid_rows < 1 or grid_cols < 1:
        raise ValueError(f"非法网格尺寸: {grid_rows} x {grid_cols}")

    total_cells = grid_rows * grid_cols
    if num_cuts is None:
        num_cuts = total_cells
    if num_cuts > total_cells:
        raise ValueError(f"num_cuts ({num_cuts}) > 总格子数 ({total_cells})")

    os.makedirs(output_dir, exist_ok=True)

    with Image.open(composite_image_path) as im:
        im = im.convert("RGB")
        W, H = im.size
        cell_w = W // grid_cols
        cell_h = H // grid_rows

        margin_x = int(cell_w * inner_margin_ratio)
        margin_y = int(cell_h * inner_margin_ratio)

        panel_paths: List[str] = []
        for idx in range(num_cuts):
            row = idx // grid_cols
            col = idx % grid_cols

            left = col * cell_w + margin_x
            top = row * cell_h + margin_y
            right = (col + 1) * cell_w - margin_x
            bottom = (row + 1) * cell_h - margin_y

            panel = im.crop((left, top, right, bottom))
            out_path = os.path.join(
                output_dir,
                f"{panel_filename_prefix}_{idx}.{panel_filename_suffix}",
            )
            panel.save(out_path)
            panel_paths.append(out_path)
            logger.debug(
                "Cropped panel %d -> %s (box=%s)",
                idx, out_path, (left, top, right, bottom),
            )

    return panel_paths


# ──────────────────────────────────────────────────────────────────────────────
# 验证
# ──────────────────────────────────────────────────────────────────────────────

def validate_composite_image(
    composite_image_path: str,
    expected_min_size: Tuple[int, int] = (512, 512),
) -> bool:
    """
    验证合成图基本属性（存在、可打开、尺寸合理）。

    Args:
        composite_image_path: 合成图路径
        expected_min_size: 期望的最小尺寸 (width, height)

    Returns:
        True 表示合成图有效，否则抛出异常
    """
    if Image is None:
        raise RuntimeError("PIL 未安装")

    if not os.path.exists(composite_image_path):
        raise FileNotFoundError(f"合成图不存在: {composite_image_path}")

    try:
        with Image.open(composite_image_path) as im:
            w, h = im.size
            if w < expected_min_size[0] or h < expected_min_size[1]:
                raise ValueError(
                    f"合成图尺寸过小: {w}x{h} < {expected_min_size}"
                )
    except Exception as e:
        raise ValueError(f"合成图无法打开或验证失败: {e}") from e

    return True


# ──────────────────────────────────────────────────────────────────────────────
# 可选：智能分隔线检测（用于更鲁棒的裁剪）
# ──────────────────────────────────────────────────────────────────────────────

def detect_grid_separators(
    composite_image_path: str,
    grid_rows: int,
    grid_cols: int,
    threshold: float = 1.5,
    search_window_ratio: float = 0.06,
) -> Optional[Tuple[List[int], List[int]]]:
    """
    通过分析像素亮度的"分隔带"（暗带或亮带）来精确定位网格切割位置。

    支持两种分隔线情形：
    - 浅色（白色 / 浅灰）分隔线：对应行/列均值高于全图均值
    - 深色（黑色 / 深灰）分隔线：对应行/列均值低于全图均值

    在每个理想算术切割位置附近 ±search_window_ratio*cell_size 范围内，
    寻找均值偏离全局最大的水平/垂直线作为实际分隔线位置。

    Args:
        composite_image_path: 合成图路径
        grid_rows: 网格行数
        grid_cols: 网格列数
        threshold: 偏离阈值（|local - mean| / std 的最低倍数），越大越严格
        search_window_ratio: 在理想位置附近的搜索窗口比例

    Returns:
        (row_separators, col_separators) 像素位置列表（含 0 和 W/H 边界）；
        若检测失败（任何一条理想分隔线都没有显著偏离）返回 None。
    """
    if Image is None:
        return None
    # 单行 / 单列时没有分隔线，直接成功
    if grid_rows < 2 and grid_cols < 2:
        try:
            with Image.open(composite_image_path) as im:
                W, H = im.size
            return ([0, H], [0, W])
        except Exception:
            return None

    try:
        with Image.open(composite_image_path) as im:
            im = im.convert("L")
            W, H = im.size
            pixels = im.load()

            row_means = [
                sum(pixels[x, y] for x in range(W)) / W for y in range(H)
            ]
            col_means = [
                sum(pixels[x, y] for y in range(H)) / H for x in range(W)
            ]
            global_mean = sum(row_means) / max(len(row_means), 1)

            def _stddev(vs, m):
                if not vs:
                    return 1.0
                v = sum((x - m) ** 2 for x in vs) / len(vs)
                return max(v ** 0.5, 1.0)

            row_std = _stddev(row_means, global_mean)
            col_std = _stddev(col_means, global_mean)

            row_seps = [0]
            if grid_rows >= 2:
                ideal_row_step = H / grid_rows
                search_y = max(1, int(ideal_row_step * search_window_ratio))
                for r in range(1, grid_rows):
                    ideal_y = int(r * ideal_row_step)
                    lo = max(0, ideal_y - search_y)
                    hi = min(H, ideal_y + search_y)
                    window = row_means[lo:hi]
                    if not window:
                        return None
                    # 找窗口内偏离全图均值最多的那条（兼顾亮线与暗线）
                    best_local = max(
                        range(len(window)),
                        key=lambda i: abs(window[i] - global_mean),
                    )
                    deviation = abs(window[best_local] - global_mean) / row_std
                    if deviation < threshold:
                        return None
                    row_seps.append(lo + best_local)
            row_seps.append(H)

            col_seps = [0]
            if grid_cols >= 2:
                ideal_col_step = W / grid_cols
                search_x = max(1, int(ideal_col_step * search_window_ratio))
                for c in range(1, grid_cols):
                    ideal_x = int(c * ideal_col_step)
                    lo = max(0, ideal_x - search_x)
                    hi = min(W, ideal_x + search_x)
                    window = col_means[lo:hi]
                    if not window:
                        return None
                    best_local = max(
                        range(len(window)),
                        key=lambda i: abs(window[i] - global_mean),
                    )
                    deviation = abs(window[best_local] - global_mean) / col_std
                    if deviation < threshold:
                        return None
                    col_seps.append(lo + best_local)
            col_seps.append(W)

            return (row_seps, col_seps)
    except Exception as e:
        logger.debug("Separator detection failed: %s", e)
        return None


__all__ = [
    "crop_composite_to_panels",
    "detect_grid_separators",
    "validate_composite_image",
]
