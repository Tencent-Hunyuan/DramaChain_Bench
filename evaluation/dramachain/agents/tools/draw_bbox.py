"""image_draw_bbox_tool_reason —— 在图上画框并标注.

用于模型向自己 / 读者「标记我到底在说哪个对象」的视觉确认工具。
不改变底图尺寸，只在副本上叠加红框（默认色）+ label 文字。
"""

from __future__ import annotations

import json

from PIL import Image, ImageDraw

from ._image_io import (
    load_font_with_cjk_fallback,
    normalize_bbox_xyxy_0_1000,
    open_image_from_ctx,
    save_output_png,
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
                "description": "为什么要标注这些框（例如：'标记出我认为正确答案对应的物体'）。",
            },
            "img_idx": {
                "type": "integer",
                "description": "在哪张图上标注。0 = 原图。",
                "minimum": 0,
            },
            "boxes": {
                "type": "array",
                "description": "要标注的框列表。每项 {bbox_2d, label}。",
                "items": {
                    "type": "object",
                    "properties": {
                        "bbox_2d": {
                            "type": "array",
                            "items": {"type": "number"},
                            "minItems": 4,
                            "maxItems": 4,
                            "description": f"{order_label}，0-1000 归一化。",
                        },
                        "label": {
                            "type": "string",
                            "description": "可选。框的文字标签。",
                        },
                    },
                    "required": ["bbox_2d"],
                },
                "minItems": 1,
            },
        },
        "required": ["reason", "img_idx", "boxes"],
    }


_PARAMETERS = _make_parameters("xyxy")

_DEFAULT_COLOR = (239, 68, 68)  # Tailwind red-500
_DEFAULT_TEXT_COLOR = (255, 255, 255)


# 字体由 _image_io.load_font_with_cjk_fallback() 加载：自动探测系统 CJK 字体，
# 支持中文 label；和 count_marker 共享同一字体探测缓存。


def _call(params: dict, ctx: ToolContext) -> ToolResult:
    reason = str(params.get("reason", "")).strip()
    img_idx = params.get("img_idx", 0)
    boxes = params.get("boxes") or []
    if not isinstance(boxes, list) or not boxes:
        raise ValueError(f"boxes 必须是非空列表，实际: {boxes!r}")

    img = open_image_from_ctx(ctx.images, img_idx=img_idx)
    w, h = img.size

    canvas = img.convert("RGBA").copy()
    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    line_w = max(2, int(round(min(w, h) / 300.0)))
    font_size = max(14, int(round(min(w, h) / 40.0)))
    font = load_font_with_cjk_fallback(font_size)

    normalized: list[dict] = []
    for i, box in enumerate(boxes):
        if not isinstance(box, dict):
            continue
        bbox_raw_in = box.get("bbox_2d")
        if not isinstance(bbox_raw_in, (list, tuple)) or len(bbox_raw_in) != 4:
            raise ValueError(f"boxes[{i}].bbox_2d 必须是长度 4 的列表: {bbox_raw_in!r}")
        bbox_xyxy = reorder_bbox_from_input(list(bbox_raw_in), ctx.bbox_order)
        x1, y1, x2, y2 = normalize_bbox_xyxy_0_1000(bbox_xyxy, w, h)
        label = str(box.get("label", "") or f"#{i+1}")
        draw.rectangle([x1, y1, x2, y2], outline=_DEFAULT_COLOR + (255,), width=line_w)

        # label 背景框 —— 用 MixedCJKLatinFont 的 getbbox + draw_text 接口，
        # 中英文 / 数字混排（如「duck_1」「鸭子-A」）按字符分派字体，ASCII 不会变 tofu
        text_bbox = font.getbbox(label)
        text_w = text_bbox[2] - text_bbox[0] + 6
        text_h = text_bbox[3] - text_bbox[1] + 4
        bg_x1 = x1
        bg_y1 = max(0, y1 - text_h)
        bg_x2 = min(w, x1 + text_w)
        bg_y2 = max(text_h, y1)
        draw.rectangle([bg_x1, bg_y1, bg_x2, bg_y2], fill=_DEFAULT_COLOR + (220,))
        font.draw_text(draw, (bg_x1 + 3, bg_y1 + 1), label, fill=_DEFAULT_TEXT_COLOR)

        normalized.append(
            {"bbox_px_xyxy": [x1, y1, x2, y2], "label": label}
        )

    out_img = Image.alpha_composite(canvas, overlay).convert("RGB")
    step = len(ctx.images)
    out_path = save_output_png(out_img, ctx.work_dir, step=step, tool_name="draw_bbox")

    ctx.logger(
        f"[draw_bbox] img_idx={img_idx} n={len(normalized)} → {out_path.name}"
    )
    return ToolResult(
        text=json.dumps(
            {"drawn_boxes": normalized, "reason": reason, "new_img_idx": step},
            ensure_ascii=False,
        ),
        image_path=str(out_path),
        extra={"boxes": normalized, "reason": reason},
    )


register_tool(
    ToolSpec(
        name="image_draw_bbox_tool_reason",
        description=(
            "在图像上画红框标注关心的区域（可多个），返回一张标注后的新图像。"
            "必填：reason、img_idx、boxes（每项含 bbox_2d 与可选 label）；bbox_2d 顺序见 schema description。"
        ),
        parameters=_PARAMETERS,
        callable=_call,
        make_parameters=_make_parameters,
    )
)
