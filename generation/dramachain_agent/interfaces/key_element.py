# -*- coding: utf-8 -*-
"""
KeyElement — 关键元素（key_elements）数据模型

关键元素要覆盖剧本中的关键主体（角色、物体等）、关键地点/场景以及关键道具（如有）。

本模型只表达"非角色"的关键元素（场景 / 道具）。角色仍由现有的
``CharacterInScene`` + ``character_portraits_registry`` 体系处理（已有 3-view
肖像）。多参考生视频（multiref2v）模式下，pipeline 会把 character portrait +
scene/prop 各视图图 一起作为 refimg2v 的参考集合送给 Seedance / Wan / MiniMax / Veo。

各字段对每条元素的描述要求：
- ``element_id``：稳定标识（例如 ``Element_Office_Noir``），用于 storyboard
  中的 ``key_element_ids`` 引用与文件名落盘。
- ``description``：场景的位置/朝向/重点物体；道具的形状/材质/颜色/尺寸/
  状况/独特标记。
- ``views``：LLM 根据剧本需要为该元素挑选的视图（front 必选，其它视图按
  剧情需要追加，从起始 / 高潮 / 结束帧各需要什么机位来考虑）。每个视图最终
  生成一张独立参考图。
- ``image_paths``：image_generator 生成后由 pipeline 填充的 view → 相对路径
  映射；生成前为空 dict。
"""

from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field, field_validator


KeyElementType = Literal["scene", "prop"]

# 6 个标准视图。``front`` 必选作为 baseline，其它视图由 LLM 视剧本需要选取：
# - back     ：反向视角（reverse-shot / 背对镜头时 / 路线进入背面构图）
# - left/right：水平 90° 侧视（道具在手中旋转 / 角色从侧面进入场景）
# - top      ：俯视 / 鸟瞰（航拍场景 / 桌面平铺道具如地图、文件）
# - bottom   ：仰视（极少；权杖底座 / 地下视角）
KeyElementView = Literal["front", "back", "left", "right", "top", "bottom"]

# Pipeline / video stage 在拼 reference_image_paths 时使用的稳定排序，
# 保证同一元素的多视图按可预测顺序进入视频生成器（front 始终在前）。
CANONICAL_VIEW_ORDER: List[str] = ["front", "back", "left", "right", "top", "bottom"]


class KeyElement(BaseModel):
    element_id: str = Field(
        description=(
            "Stable identifier for this element, used for cross-referencing "
            "across the storyboard and as the file stem when the pipeline "
            "generates its reference image. Use a short PascalCase token "
            "prefixed with the element type, e.g. 'Element_Office_Noir', "
            "'Element_Vintage_Pocket_Watch'."
        ),
        examples=[
            "Element_Office_Noir",
            "Element_Vintage_Pocket_Watch",
            "Element_Chief_Office",
        ],
    )

    type: KeyElementType = Field(
        description=(
            "Element type: 'scene' for a location/setting, 'prop' for a "
            "key object that drives plot or visual continuity."
        ),
        examples=["scene", "prop"],
    )

    name: str = Field(
        description="Short human-readable name (used in UI and logs).",
        examples=["Detective Li's office", "Vintage pocket watch"],
    )

    slugline: Optional[str] = Field(
        default=None,
        description=(
            "For type='scene' only: the screenplay slugline "
            "(INT./EXT. LOCATION - TIME). Optional for type='prop'."
        ),
        examples=["INT. OFFICE - NIGHT", None],
    )

    description: str = Field(
        description=(
            "Detailed visual description used as the image-generation prompt's "
            "main body. For scenes: layout, important objects' positions and "
            "orientations, performance area, lighting, palette. For props: "
            "shape, material, color, size, condition, distinctive markings. "
            "Avoid placing main characters inside scene descriptions — "
            "characters layer in at the video stage."
        ),
    )

    views: List[KeyElementView] = Field(
        default_factory=lambda: ["front"],
        description=(
            "Which reference views to render for this element. ``front`` is REQUIRED "
            "as the baseline image (added automatically if missing). Other views are "
            "OPTIONAL and should ONLY be picked when the script genuinely needs them, "
            "because each extra view costs an image-generation call:\n"
            "  - back: reverse-shot composition; subject turning around; entering from behind\n"
            "  - left / right: in-hand rotation of a prop; lateral approach to a scene\n"
            "  - top: aerial / bird's-eye establishing shot; flat-lay of a document or map\n"
            "  - bottom: low-angle reveal (rare)\n"
            "Cap: at most 3 views per element. front is always implicitly included."
        ),
        examples=[
            ["front"],
            ["front", "back"],
            ["front", "top"],
            ["front", "left", "right"],
        ],
    )

    image_paths: Dict[str, str] = Field(
        default_factory=dict,
        description=(
            "View → generated reference-image path (relative to working_dir). "
            "Keys are a subset of ``views`` (only successfully-generated entries appear). "
            "Filled by the pipeline after image generation; empty before."
        ),
    )

    # ── Backwards-compat: legacy single ``image_path`` field ─────────────────
    # Earlier versions of this model carried a single ``image_path`` (the front image).
    # Persisted registries on disk may still contain that key; accept it transparently,
    # then merge into ``image_paths['front']`` via the validator below.
    image_path: Optional[str] = Field(
        default=None,
        description=(
            "DEPRECATED legacy alias for image_paths['front']. "
            "Kept for backwards-compatibility with old key_elements_registry.json on disk; "
            "new code should read image_paths."
        ),
    )

    # ── Variant lineage ──────────────────────────────────────────────────────
    # When this element is a deliberate visual variant of another element
    # (different state of the SAME physical place / object — e.g. pristine vs
    # ransacked, intact vs flooded, day vs night when the lighting change is
    # dramatic enough to warrant a separate reference image), the LLM sets
    # this field to the base element's element_id. The pipeline then passes
    # that base element's front.png as a reference image when generating this
    # element's front view, anchoring visual identity (architecture / geometry
    # / prop placement) while letting description-driven changes (state /
    # lighting / season / damage) come through.
    #
    # Applies in two equivalent scenarios:
    #   (a) Intra-episode — the base is another element in the same extractor
    #       output. Pipeline waits for the base's front.png before starting
    #       this variant. Chains are allowed (B variant_of A, C variant_of B).
    #   (b) Cross-episode — the base is an element inherited from a previous
    #       episode via inherited_assets.json. Base front.png is already on
    #       disk; the pipeline picks it up directly.
    #
    # Leave None for genuinely independent elements with no related base.
    variant_of: Optional[str] = Field(
        default=None,
        description=(
            "OPTIONAL variant lineage. Set to the element_id of another key "
            "element (either elsewhere in this same extractor output OR in "
            "the inherited_elements list from previous episodes) that "
            "represents the SAME physical place/object in a different state "
            "(pristine vs ransacked, intact vs flooded, before vs after a "
            "story event). The pipeline then passes that base element's "
            "front.png as a reference image so the variant inherits "
            "architecture / geometry / identity from the original and only "
            "diverges on the description-stated state change. Leave None "
            "for independent elements with no related base. Restrictions: "
            "the referenced element_id must exist either in the same batch "
            "or in the inherited list; cycles (A→B→A) are forbidden. "
            "Invalid references are silently ignored at pipeline time."
        ),
        examples=[None, "Element_Office_Noir"],
    )

    @field_validator("views", mode="before")
    @classmethod
    def _ensure_front_in_views(cls, v):
        """Force ``front`` to be present (as the first entry) and de-dup while preserving order."""
        if not v:
            return ["front"]
        seen = set()
        ordered: List[str] = []
        for view in v:
            if view in seen:
                continue
            seen.add(view)
            ordered.append(view)
        if "front" not in seen:
            ordered = ["front"] + ordered
        return ordered

    def model_post_init(self, __context) -> None:  # type: ignore[override]
        """Merge legacy ``image_path`` into ``image_paths['front']`` if present."""
        if self.image_path and "front" not in self.image_paths:
            self.image_paths["front"] = self.image_path

    # ── Convenience accessors ────────────────────────────────────────────────

    def get_image_path(self, view: str = "front") -> Optional[str]:
        """Return the generated path for ``view`` (or None if not yet generated)."""
        return self.image_paths.get(view)

    @property
    def front_image_path(self) -> Optional[str]:
        """Shortcut for ``image_paths['front']``; returns None before generation."""
        return self.image_paths.get("front")

    def ordered_view_paths(self) -> List[tuple]:
        """Return [(view, abs_or_rel_path), ...] in CANONICAL_VIEW_ORDER, only for
        views that have a populated path. Used by the video stage to assemble
        refimg2v reference bundles deterministically.
        """
        return [
            (view, self.image_paths[view])
            for view in CANONICAL_VIEW_ORDER
            if view in self.image_paths and self.image_paths[view]
        ]


__all__ = ["KeyElement", "KeyElementType", "KeyElementView", "CANONICAL_VIEW_ORDER"]
