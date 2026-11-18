"""image_zoom_in_tool_reason —— 按 bbox 裁剪并放大某块区域.

坐标约定
--------
- bbox_2d 四元数组，坐标归一化到 0-1000（千分比）
- 顺序由 ToolContext.bbox_order 决定：
    xyxy（默认，Claude / GPT / Qwen 等）— [x1, y1, x2, y2]
    yxyx（Gemini 原生）—             [y1, x1, y2, x2]
- img_idx = 0 指原图；后续索引指之前某个工具产出的图像

实现算法借鉴 qwen-agent image_zoom_in_reason.py，但剥离了 qwen-agent 耦合。
"""

from __future__ import annotations

import json
import math
from PIL import Image

from ._image_io import (
    ZOOM_IMAGE_FACTOR,
    ZOOM_MIN_PIXELS,
    open_image_from_ctx,
    save_output_png,
    smart_resize,
)
from .registry import (
    ToolContext,
    ToolResult,
    ToolSpec,
    bbox_order_label,
    register_tool,
    reorder_bbox_from_input,
)


def _make_parameters(bbox_order: str = "xyxy") -> dict:
    order_label = bbox_order_label(bbox_order)
    return {
        "type": "object",
        "properties": {
            "reason": {
                "type": "string",
                "description": (
                    "为什么要放大这个区域。建议包括："
                    "(1) 上一次放大（如有）看到了什么、(2) 为什么还要看这个新区域、"
                    "(3) 跟之前的放大有什么不同。例：'之前看到牌子但字糊了，这次缩小到字本身'。"
                ),
            },
            "img_idx": {
                "type": "integer",
                "description": "要放大的图像索引。0 = 原图；之后每次工具产出新图像，索引加 1。",
                "minimum": 0,
            },
            "bbox_2d": {
                "type": "array",
                "items": {"type": "number"},
                "minItems": 4,
                "maxItems": 4,
                "description": (
                    f"要放大的区域，格式 {order_label}，坐标归一化到 0-1000。"
                    "(0,0) 是图像左上角，(1000,1000) 是右下角。"
                ),
            },
            "label": {
                "type": "string",
                "description": "可选。目标区域的语义标签，如 'store_sign'、'底部小字'。",
            },
        },
        "required": ["reason", "img_idx", "bbox_2d"],
    }


_PARAMETERS = _make_parameters("xyxy")


def _validate_and_resize_bbox(
    x1: float, y1: float, x2: float, y2: float, w: int, h: int, min_side: int = 32
) -> tuple[int, int, int, int]:
    """clamp → 有序 → 最小边 32x32 膨胀（若过小）。返回整数像素坐标。"""
    x1 = max(0.0, min(float(w), x1))
    x2 = max(0.0, min(float(w), x2))
    y1 = max(0.0, min(float(h), y1))
    y2 = max(0.0, min(float(h), y2))
    if x1 >= x2:
        x1, x2 = x2, x1
    if y1 >= y2:
        y1, y2 = y2, y1
    if x1 >= x2 or y1 >= y2:
        # 退化到画面中央 50% 区域
        x1, x2 = w * 0.25, w * 0.75
        y1, y2 = h * 0.25, h * 0.75

    cur_w = x2 - x1
    cur_h = y2 - y1
    if cur_w < min_side or cur_h < min_side:
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        ratio = min_side / max(1.0, min(cur_w, cur_h))
        half_w = math.ceil(cur_w * ratio * 0.5)
        half_h = math.ceil(cur_h * ratio * 0.5)
        x1 = max(0.0, math.floor(cx - half_w))
        x2 = min(float(w), math.ceil(cx + half_w))
        y1 = max(0.0, math.floor(cy - half_h))
        y2 = min(float(h), math.ceil(cy + half_h))
    return int(x1), int(y1), int(x2), int(y2)


def _call(params: dict, ctx: ToolContext) -> ToolResult:
    reason = str(params.get("reason", "")).strip()
    label = str(params.get("label", "")).strip()
    bbox = params.get("bbox_2d")
    img_idx = params.get("img_idx", 0)

    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        raise ValueError(f"bbox_2d 必须是长度 4 的列表，实际: {bbox!r}")
    try:
        bbox_raw = [float(v) for v in bbox]
    except (TypeError, ValueError) as e:
        raise ValueError(f"bbox_2d 元素必须是数字: {bbox!r}") from e
    if any(not math.isfinite(v) for v in bbox_raw):
        raise ValueError(f"bbox_2d 包含非有限值: {bbox_raw!r}")

    # 按 ctx.bbox_order 把模型填的 4 元数规整到内部 xyxy 顺序
    bbox_f = reorder_bbox_from_input(bbox_raw, ctx.bbox_order)

    img = open_image_from_ctx(ctx.images, img_idx=img_idx)
    w, h = img.size

    # 内部是 xyxy → 像素
    x1_px = bbox_f[0] / 1000.0 * w
    y1_px = bbox_f[1] / 1000.0 * h
    x2_px = bbox_f[2] / 1000.0 * w
    y2_px = bbox_f[3] / 1000.0 * h
    x1, y1, x2, y2 = _validate_and_resize_bbox(x1_px, y1_px, x2_px, y2_px, w, h)

    cropped = img.crop((x1, y1, x2, y2))
    new_h, new_w = smart_resize(
        h=y2 - y1, w=x2 - x1,
        factor=ZOOM_IMAGE_FACTOR,
        min_pixels=ZOOM_MIN_PIXELS,
    )
    cropped = cropped.resize((new_w, new_h), resample=Image.Resampling.BICUBIC)

    # step 编号由 agent 主循环决定；这里用 ctx.images 当前长度做近似（工具链调用时会递增）
    step = len(ctx.images)
    out_path = save_output_png(cropped, ctx.work_dir, step=step, tool_name="zoom_in")

    ctx.logger(
        f"[zoom_in] img_idx={img_idx} raw_input={bbox_raw} "
        f"order={ctx.bbox_order} → xyxy_norm={bbox_f} → "
        f"crop=({x1},{y1},{x2},{y2}) resize=({new_w},{new_h}) → {out_path.name}"
    )

    text_summary = {
        "cropped_bbox_px_xyxy": [x1, y1, x2, y2],
        "output_size_wh": [new_w, new_h],
        "reason": reason,
        "label": label,
        "new_img_idx": step,  # 新图像在 ctx.images 里的位置（agent 会追加）
        "note": "已放大并附带新图像。下一轮你可以引用 img_idx={} 进一步操作。".format(step),
    }
    return ToolResult(
        text=json.dumps(text_summary, ensure_ascii=False),
        image_path=str(out_path),
        extra={"bbox_px": [x1, y1, x2, y2], "reason": reason, "label": label},
    )


register_tool(
    ToolSpec(
        name="image_zoom_in_tool_reason",
        description=(
            "放大图像的某个矩形区域，返回裁剪并放大后的新图像。"
            "必填：reason（为什么放大）、img_idx（基于哪张图，0 = 原图）、bbox_2d（0-1000 归一化；顺序见 schema description）。"
        ),
        parameters=_PARAMETERS,
        callable=_call,
        make_parameters=_make_parameters,
    )
)
