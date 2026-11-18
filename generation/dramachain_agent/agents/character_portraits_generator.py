import logging
import os
import asyncio
from pydantic import BaseModel, Field
from typing import List, Optional, Dict
from dramachain_agent.interfaces import CharacterInScene, ImageOutput



prompt_template_front = \
"""
Generate a full-body, front-view portrait of character {identifier} based on the following description, with a pure white background. The character should be centered in the image, occupying most of the frame. Gazing straight ahead. Standing with arms relaxed at sides. Natural expression.
Features: {features}
Style: {style}
"""

prompt_template_side = \
"""
Generate a full-body, side-view portrait of character {identifier} based on the provided front-view portrait, with a pure white background. The character should be centered in the image, occupying most of the frame. Facing left. Standing with arms relaxed at sides.

IMPORTANT: The character MUST maintain EXACT consistency with the front-view portrait in:
- Facial features (face shape, eyes, nose, mouth, skin tone)
- Hairstyle and hair color
- Body type and proportions
- Clothing and accessories (same outfit, colors, patterns, details)
- Artistic style and rendering technique
The side view should look like the same person photographed from a different angle.
"""

prompt_template_back = \
"""
Generate a full-body, back-view portrait of character {identifier} based on the provided front-view portrait, with a pure white background. The character should be centered in the image, occupying most of the frame. No facial features should be visible.

IMPORTANT: The character MUST maintain EXACT consistency with the front-view portrait in:
- Hairstyle and hair color (viewed from behind)
- Body type and proportions
- Clothing and accessories (same outfit, colors, patterns, details - back view)
- Artistic style and rendering technique
The back view should look like the same person photographed from behind.
"""


def _style_reinforce_clause(style: str) -> str:
    """侧/背视图的显式风格重申句。

    侧/背视图历史上仅靠正面参考图 + "Artistic style and rendering technique"
    措辞继承风格，存在风格漂移风险（尤其切换真人剧/写实题材时）。当任务带有
    全局 ``style`` 时，显式再声明一次，降低漂移。``style`` 为空时返回空串，
    保持与历史行为完全一致。
    """
    style = (style or "").strip()
    if not style:
        return ""
    return f"\nThe overall visual style MUST remain: {style}."


def build_side_portrait_prompt(character: CharacterInScene, style: str = "") -> str:
    """侧视图 prompt 的单一构建入口（模板 + 可选风格重申）。"""
    return (
        prompt_template_side.format(identifier=character.identifier_in_scene).strip()
        + _style_reinforce_clause(style)
    )


def build_back_portrait_prompt(character: CharacterInScene, style: str = "") -> str:
    """背视图 prompt 的单一构建入口（模板 + 可选风格重申）。"""
    return (
        prompt_template_back.format(identifier=character.identifier_in_scene).strip()
        + _style_reinforce_clause(style)
    )


def build_front_portrait_prompt(character: CharacterInScene, style: str) -> str:
    """Single source of truth for the FRONT-view portrait prompt.

    Both ``CharacterPortraitsGenerator.generate_front_portrait`` (when calling
    the image API) and the pipeline / web layer (when persisting & displaying
    the prompt) MUST go through this function — never re-implement the
    "Features:" wrapping inline. That guarantees the persisted
    ``portrait_prompt.json`` and the prompt actually shipped to the image
    model can never drift apart.

    Side / back views are reference-image driven (no Features field), so they
    don't need this helper.
    """
    features = character.static_features or ""
    return prompt_template_front.format(
        identifier=character.identifier_in_scene,
        features=features,
        style=style,
    ).strip()


class CharacterPortraitsGenerator:
    def __init__(
        self,
        image_generator,
        image_inference_params: Optional[Dict] = None,
    ):
        self.image_generator = image_generator
        self.image_inference_params = image_inference_params or {}


    async def generate_front_portrait(
        self,
        character: CharacterInScene,
        style: str,
        reference_image_paths: Optional[List[str]] = None,
    ) -> ImageOutput:
        prompt = build_front_portrait_prompt(character, style)
        kwargs = dict(self.image_inference_params)
        if reference_image_paths:
            kwargs["reference_image_paths"] = reference_image_paths
        image_output = await self.image_generator.generate_single_image(
            prompt=prompt,
            **kwargs,
        )
        return image_output

    async def generate_side_portrait(
        self,
        character: CharacterInScene,
        front_image_path: str,
        style: str = "",
    ) -> ImageOutput:
        prompt = build_side_portrait_prompt(character, style)
        image_output = await self.image_generator.generate_single_image(
            prompt=prompt,
            reference_image_paths=[front_image_path],
            **self.image_inference_params,
        )
        return image_output


    async def generate_back_portrait(
        self,
        character: CharacterInScene,
        front_image_path: str,
        style: str = "",
    ) -> ImageOutput:
        prompt = build_back_portrait_prompt(character, style)
        image_output = await self.image_generator.generate_single_image(
            prompt=prompt,
            reference_image_paths=[front_image_path],
            **self.image_inference_params,
        )
        return image_output
