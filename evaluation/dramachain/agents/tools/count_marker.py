"""image_count_marker —— 在图上打点并编号，用于计数类问题的视觉辅助.

使用场景：模型判断「图里有几个 X」时，可以先在图上标出它认为的每个 X，
再把标注图回传给自己复核数量是否正确。
"""

from __future__ import annotations

import json

from PIL import Image, ImageDraw

from ._image_io import (
    load_font_with_cjk_fallback,
    open_image_from_ctx,
    save_output_png,
)
from .registry import (
    ToolContext,
    ToolResult,
    ToolSpec,
    register_tool,
    reorder_xy_from_input,
    xy_order_label,
)


def _make_parameters(bbox_order: str = "xyxy") -> dict:
    order_label = xy_order_label(bbox_order)
    return {
        "type": "object",
        "properties": {
            "reason": {
                "type": "string",
                "description": "为什么要打点（例：'数量题，先标出我认为的 N 个对象再复核'）。",
            },
            "img_idx": {
                "type": "integer",
                "description": "要标注的图像索引。0 = 原图。",
                "minimum": 0,
            },
            "points": {
                "type": "array",
                "description": "要标记的点列表。",
                "items": {
                    "type": "object",
                    "properties": {
                        "xy_0_1000": {
                            "type": "array",
                            "items": {"type": "number"},
                            "minItems": 2,
                            "maxItems": 2,
                            "description": f"{order_label}，坐标归一化到 0-1000。",
                        },
                        "label": {
                            "type": "string",
                            "description": "可选。点的文字标签，不给则用序号。",
                        },
                    },
                    "required": ["xy_0_1000"],
                },
                "minItems": 1,
            },
        },
        "required": ["reason", "img_idx", "points"],
    }


_PARAMETERS = _make_parameters("xyxy")


_DOT_COLOR = (239, 68, 68, 255)  # red-500
_DOT_OUTLINE = (255, 255, 255, 255)
_LABEL_BG = (0, 0, 0, 200)
_LABEL_FG = (255, 255, 255, 255)


# 字体由 _image_io.load_font_with_cjk_fallback() 加载：自动探测系统 CJK 字体，
# 中文 label 不会显示为豆腐块；和 draw_bbox 共享同一字体探测缓存。


def _call(params: dict, ctx: ToolContext) -> ToolResult:
    reason = str(params.get("reason", "")).strip()
    img_idx = params.get("img_idx", 0)
    points = params.get("points") or []
    if not isinstance(points, list) or not points:
        raise ValueError(f"points 必须是非空列表，实际: {points!r}")

    img = open_image_from_ctx(ctx.images, img_idx=img_idx)
    w, h = img.size

    canvas = img.convert("RGBA").copy()
    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    dot_r = max(6, int(round(min(w, h) / 150.0)))
    font_size = max(14, int(round(min(w, h) / 50.0)))
    font = load_font_with_cjk_fallback(font_size)

    normalized: list[dict] = []
    for i, pt in enumerate(points):
        if not isinstance(pt, dict):
            continue
        xy_in = pt.get("xy_0_1000")
        if not isinstance(xy_in, (list, tuple)) or len(xy_in) != 2:
            raise ValueError(f"points[{i}].xy_0_1000 必须是长度 2 的列表: {xy_in!r}")
        # 根据 ctx.bbox_order 规整为 [x, y]
        xy = reorder_xy_from_input(list(xy_in), ctx.bbox_order)
        try:
            x_norm, y_norm = float(xy[0]), float(xy[1])
        except (TypeError, ValueError) as e:
            raise ValueError(f"points[{i}].xy_0_1000 元素必须是数字: {xy!r}") from e
        x_px = max(0, min(w - 1, int(round(x_norm / 1000.0 * w))))
        y_px = max(0, min(h - 1, int(round(y_norm / 1000.0 * h))))
        label = str(pt.get("label", "") or f"{i+1}")

        # 外圈白底 + 内圈红点
        draw.ellipse(
            [x_px - dot_r - 2, y_px - dot_r - 2, x_px + dot_r + 2, y_px + dot_r + 2],
            fill=_DOT_OUTLINE,
        )
        draw.ellipse(
            [x_px - dot_r, y_px - dot_r, x_px + dot_r, y_px + dot_r],
            fill=_DOT_COLOR,
        )

        # label 贴在点右上 —— 用 MixedCJKLatinFont 的 getbbox + draw_text 接口，
        # 中英文 / 数字混排（如「鸭子1」「店铺-A」）按字符分派字体，避免 ASCII 出现 tofu
        text_bbox = font.getbbox(label)
        text_w = text_bbox[2] - text_bbox[0] + 6
        text_h = text_bbox[3] - text_bbox[1] + 4
        bg_x1 = min(w - text_w, x_px + dot_r + 2)
        bg_y1 = max(0, y_px - dot_r - text_h - 2)
        bg_x2 = bg_x1 + text_w
        bg_y2 = bg_y1 + text_h
        draw.rectangle([bg_x1, bg_y1, bg_x2, bg_y2], fill=_LABEL_BG)
        font.draw_text(draw, (bg_x1 + 3, bg_y1 + 1), label, fill=_LABEL_FG)

        normalized.append({"xy_px": [x_px, y_px], "label": label})

    out_img = Image.alpha_composite(canvas, overlay).convert("RGB")
    step = len(ctx.images)
    out_path = save_output_png(out_img, ctx.work_dir, step=step, tool_name="count_marker")

    ctx.logger(
        f"[count_marker] img_idx={img_idx} n={len(normalized)} → {out_path.name}"
    )
    return ToolResult(
        text=json.dumps(
            {
                "total_marked": len(normalized),
                "points": normalized,
                "reason": reason,
                "new_img_idx": step,
            },
            ensure_ascii=False,
        ),
        image_path=str(out_path),
        extra={"points": normalized, "reason": reason},
    )


register_tool(
    ToolSpec(
        name="image_count_marker",
        description=(
            "在图上打点编号，用于计数类问题的视觉复核。"
            "必填：reason、img_idx、points（每项含 xy_0_1000 与可选 label）；xy 顺序见 schema description。"
        ),
        parameters=_PARAMETERS,
        callable=_call,
        make_parameters=_make_parameters,
    )
)
