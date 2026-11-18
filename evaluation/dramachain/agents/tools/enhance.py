"""image_enhance_contrast / image_sharpen / image_super_resolution —— 图像增强工具集.

三个工具共用一个文件：都基于 PIL.ImageEnhance / ImageFilter，实现简单。
- enhance_contrast：对比度增强，默认因子 1.5
- sharpen：锐化，使用 UnsharpMask
- super_resolution：PIL bicubic 上采样近似 SR（不引 ESRGAN）
"""

from __future__ import annotations

import json

from PIL import Image, ImageEnhance, ImageFilter

from ._image_io import open_image_from_ctx, save_output_png
from .registry import ToolContext, ToolResult, ToolSpec, register_tool


# ──────────────────────────────────────────────────────────────────────────
# image_enhance_contrast
# ──────────────────────────────────────────────────────────────────────────

_ENHANCE_CONTRAST_PARAMETERS = {
    "type": "object",
    "properties": {
        "reason": {
            "type": "string",
            "description": "为什么要增强对比度（例：'原图偏灰，看不清物体轮廓'）。",
        },
        "img_idx": {
            "type": "integer",
            "description": "要处理的图像索引。0 = 原图。",
            "minimum": 0,
        },
        "factor": {
            "type": "number",
            "description": "对比度因子，1.0 = 原图，>1 增强，<1 减弱。建议 1.2~2.0。",
            "default": 1.5,
        },
    },
    "required": ["reason", "img_idx"],
}


def _call_enhance_contrast(params: dict, ctx: ToolContext) -> ToolResult:
    reason = str(params.get("reason", "")).strip()
    img_idx = params.get("img_idx", 0)
    factor = float(params.get("factor", 1.5) or 1.5)
    factor = max(0.1, min(5.0, factor))

    img = open_image_from_ctx(ctx.images, img_idx=img_idx)
    out = ImageEnhance.Contrast(img).enhance(factor)
    step = len(ctx.images)
    out_path = save_output_png(out, ctx.work_dir, step=step, tool_name="enhance_contrast")
    ctx.logger(f"[enhance_contrast] img_idx={img_idx} factor={factor} → {out_path.name}")
    return ToolResult(
        text=json.dumps(
            {"factor": factor, "reason": reason, "new_img_idx": step},
            ensure_ascii=False,
        ),
        image_path=str(out_path),
        extra={"factor": factor, "reason": reason},
    )


register_tool(
    ToolSpec(
        name="image_enhance_contrast",
        description=(
            "增强图像对比度，factor=1.0 为原图，>1 增强（默认 1.5）。"
            "必填：reason、img_idx；可选 factor。"
        ),
        parameters=_ENHANCE_CONTRAST_PARAMETERS,
        callable=_call_enhance_contrast,
    )
)


# ──────────────────────────────────────────────────────────────────────────
# image_sharpen
# ──────────────────────────────────────────────────────────────────────────

_SHARPEN_PARAMETERS = {
    "type": "object",
    "properties": {
        "reason": {
            "type": "string",
            "description": "为什么要锐化（例：'文字/边缘模糊'）。",
        },
        "img_idx": {
            "type": "integer",
            "description": "要处理的图像索引。0 = 原图。",
            "minimum": 0,
        },
        "strength": {
            "type": "number",
            "description": "锐化强度，建议 100~300（对应 UnsharpMask percent）。默认 200。",
            "default": 200,
        },
    },
    "required": ["reason", "img_idx"],
}


def _call_sharpen(params: dict, ctx: ToolContext) -> ToolResult:
    reason = str(params.get("reason", "")).strip()
    img_idx = params.get("img_idx", 0)
    strength = float(params.get("strength", 200) or 200)
    strength = max(10.0, min(500.0, strength))

    img = open_image_from_ctx(ctx.images, img_idx=img_idx)
    out = img.filter(
        ImageFilter.UnsharpMask(radius=3.0, percent=int(strength), threshold=0)
    )
    step = len(ctx.images)
    out_path = save_output_png(out, ctx.work_dir, step=step, tool_name="sharpen")
    ctx.logger(f"[sharpen] img_idx={img_idx} strength={strength} → {out_path.name}")
    return ToolResult(
        text=json.dumps(
            {"strength": strength, "reason": reason, "new_img_idx": step},
            ensure_ascii=False,
        ),
        image_path=str(out_path),
        extra={"strength": strength, "reason": reason},
    )


register_tool(
    ToolSpec(
        name="image_sharpen",
        description=(
            "锐化图像（UnsharpMask radius=3, threshold=0），strength 对应 percent 参数，默认 200。"
            "必填：reason、img_idx；可选 strength。"
        ),
        parameters=_SHARPEN_PARAMETERS,
        callable=_call_sharpen,
    )
)


# ──────────────────────────────────────────────────────────────────────────
# image_super_resolution（bicubic 上采样近似）
# ──────────────────────────────────────────────────────────────────────────

_SUPER_RESOLUTION_PARAMETERS = {
    "type": "object",
    "properties": {
        "reason": {
            "type": "string",
            "description": "为什么要超分辨率（例：'局部区域像素太少，看不清'）。",
        },
        "img_idx": {
            "type": "integer",
            "description": "要处理的图像索引。0 = 原图。",
            "minimum": 0,
        },
        "scale": {
            "type": "number",
            "description": "放大倍数，建议 2~4，默认 2。注意产出会被限制长边 2048px。",
            "default": 2,
        },
    },
    "required": ["reason", "img_idx"],
}


def _call_super_resolution(params: dict, ctx: ToolContext) -> ToolResult:
    reason = str(params.get("reason", "")).strip()
    img_idx = params.get("img_idx", 0)
    scale = float(params.get("scale", 2) or 2)
    scale = max(1.0, min(4.0, scale))

    img = open_image_from_ctx(ctx.images, img_idx=img_idx)
    w, h = img.size
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    out = img.resize((new_w, new_h), resample=Image.Resampling.BICUBIC)

    # 产出大小由 save_output_png 的 cap_image_size 处理
    step = len(ctx.images)
    out_path = save_output_png(out, ctx.work_dir, step=step, tool_name="super_resolution")
    ctx.logger(
        f"[super_resolution] img_idx={img_idx} {w}x{h} → {new_w}x{new_h} "
        f"(scale={scale}, capped) → {out_path.name}"
    )
    return ToolResult(
        text=json.dumps(
            {
                "requested_scale": scale,
                "original_size_wh": [w, h],
                "output_size_wh": [new_w, new_h],
                "note": "使用 bicubic 上采样近似超分辨率（非 ESRGAN）。产出长边最多 2048px。",
                "reason": reason,
                "new_img_idx": step,
            },
            ensure_ascii=False,
        ),
        image_path=str(out_path),
        extra={"scale": scale, "original_size": [w, h], "reason": reason},
    )


register_tool(
    ToolSpec(
        name="image_super_resolution",
        description=(
            "用 PIL bicubic 对图像做超分辨率近似（非 ESRGAN）。scale 默认 2、上限 4。"
            "产出长边最多 2048px。必填：reason、img_idx；可选 scale。"
        ),
        parameters=_SUPER_RESOLUTION_PARAMETERS,
        callable=_call_super_resolution,
    )
)
