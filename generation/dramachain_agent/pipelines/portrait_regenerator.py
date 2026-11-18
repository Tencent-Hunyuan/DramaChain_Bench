"""Portrait regenerator — image-to-image regeneration for static-feature evolution.

When a character's static features evolve between episodes (新发型, 留胡子,
年龄推进, etc.), we don't want to hardlink the old portrait — that would
contradict the new static-features text downstream stages will read. Instead
we feed the source portrait as an *image-to-image reference* and the merged
static-features text as a prompt with a strong "preserve identity" constraint.

This is the **静态特征演变** path. Dynamic emotional expression is handled
per-shot at the storyboard / frame stage and is unrelated to this module.

Public entry: ``regenerate_portrait`` — async, called from
``pipelines/inherited_assets.py``'s materialization hook in parallel with
the recap LLM.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import time
from dataclasses import dataclass
from typing import Any

from dramachain_agent.interfaces import CharacterInScene, ImageOutput

log = logging.getLogger(__name__)


_REGEN_PROMPT_TEMPLATE = """\
Generate a full-body, front-view portrait of character {identifier} based on
the provided reference portrait of the SAME PERSON from a previous episode,
plus the updated visual description below. The output must keep the same
underlying identity (face shape, fundamental features) as the reference, but
reflect the changes described.

CRITICAL — Identity preservation:
- The face/identity MUST be recognizably the SAME PERSON as the reference image.
- Only modify visual attributes that are explicitly described as changed.
- Pure white background. Character centered, full body, gazing straight ahead.
- Natural expression. Standing with arms relaxed at sides.

Updated features (the text below has appended revisions under "本集修订" /
"Episode revision"; revisions OVERRIDE any conflicting items above them):
{features}

Style: {style}
"""


@dataclass
class RegenerateResult:
    output_path: str  # Absolute path to the new front.png in the target task
    duration_seconds: float
    success: bool
    error: str | None = None


def merge_static_features(source_features: str, override: str | None) -> str:
    """Combine source static_features with the user's override text.

    We **do not** ask an LLM to merge — instead we use a deterministic
    "append + explicit override marker" strategy. The downstream
    image-generation prompt explicitly tells the model that revisions
    override conflicting items above them.
    """
    src = (source_features or "").strip()
    ov = (override or "").strip()
    if not ov:
        return src
    if not src:
        return ov
    return f"{src}\n\n【本集修订（覆盖以上冲突项）】\n{ov}"


def _build_regen_prompt(character: CharacterInScene, style: str) -> str:
    return _REGEN_PROMPT_TEMPLATE.format(
        identifier=character.identifier_in_scene,
        features=character.static_features or "",
        style=style or "",
    ).strip()


async def regenerate_portrait(
    *,
    target_working_dir: str,
    character_name: str,
    character_index: int,
    reference_portrait_path: str,
    merged_static_features: str,
    style: str,
    image_generator: Any,
    image_inference_params: dict | None = None,
    is_visible: bool = True,
) -> RegenerateResult:
    """Regenerate a single character's front portrait via image-to-image.

    Side and back views are then derived from the new front portrait using the
    standard ``CharacterPortraitsGenerator`` flow (called from the pipeline's
    portrait-generation stage which won't be skipped for this character because
    we leave the directory partially empty here — see materialization layer).

    Args:
        target_working_dir: new task's working_dir.
        character_name: the rename_to or original name (final identifier).
        character_index: idx in the new characters.json — drives directory naming.
        reference_portrait_path: absolute path to the source task's front.png.
        merged_static_features: pre-merged source-features + override text.
        style: style string from the new task's .temp_config.yaml.
        image_generator: an instantiated ImageGenerator (same as pipeline).
        image_inference_params: kwargs forwarded to image_generator.generate_single_image.
        is_visible: passed through to the ephemeral CharacterInScene.

    Returns:
        ``RegenerateResult`` — never raises for image-API failures (they're
        captured in ``error`` and ``success=False``); only a misconfigured
        image_generator or filesystem error escalates.

    Side effects:
        - Writes ``character_portraits/<idx>_<name>/front.png``.
        - Writes ``character_portraits/<idx>_<name>/_regen_meta.json`` for audit.
        - Does NOT generate side/back views — that happens later in the pipeline's
          portrait-generation stage (which detects the directory is incomplete).
    """
    if image_inference_params is None:
        image_inference_params = {}

    if not os.path.exists(reference_portrait_path):
        return RegenerateResult(
            output_path="",
            duration_seconds=0.0,
            success=False,
            error=f"reference portrait does not exist: {reference_portrait_path}",
        )

    char_dir = os.path.join(
        target_working_dir,
        "character_portraits",
        f"{character_index}_{character_name}",
    )
    os.makedirs(char_dir, exist_ok=True)
    output_path = os.path.join(char_dir, "front.png")

    # Build an ephemeral CharacterInScene to reuse the prompt template machinery.
    ephemeral = CharacterInScene(
        idx=character_index,
        identifier_in_scene=character_name,
        is_visible=is_visible,
        static_features=merged_static_features,
        dynamic_features="",
    )
    prompt = _build_regen_prompt(ephemeral, style)

    started = time.time()
    error: str | None = None
    image_output: ImageOutput | None = None
    try:
        kwargs = dict(image_inference_params)
        kwargs["reference_image_paths"] = [reference_portrait_path]
        image_output = await image_generator.generate_single_image(
            prompt=prompt,
            **kwargs,
        )
    except Exception as e:
        error = f"{type(e).__name__}: {e}"
        log.exception("regenerate_portrait: image generation failed for %s", character_name)
    duration = time.time() - started

    if error or image_output is None:
        return RegenerateResult(
            output_path="",
            duration_seconds=duration,
            success=False,
            error=error or "image_generator returned None",
        )

    # Save the output image using ImageOutput.save() — supports all formats
    # (b64, url, pil, np) transparently.
    try:
        image_output.save(output_path)
    except Exception as e:
        return RegenerateResult(
            output_path="",
            duration_seconds=duration,
            success=False,
            error=f"Failed to save generated image: {type(e).__name__}: {e}",
        )

    # Also create front_candidates/candidate_0.png so the pipeline's normal
    # portrait stage (which checks candidate_dir) won't re-generate front
    # from scratch (without the reference image).
    candidate_dir = os.path.join(char_dir, "front_candidates")
    os.makedirs(candidate_dir, exist_ok=True)
    candidate_0_path = os.path.join(candidate_dir, "candidate_0.png")
    if not os.path.exists(candidate_0_path):
        try:
            shutil.copy2(output_path, candidate_0_path)
        except OSError:
            pass

    # Audit log
    meta = {
        "regenerated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime()),
        "duration_seconds": round(duration, 3),
        "character_name": character_name,
        "character_index": character_index,
        "reference_portrait_path": reference_portrait_path,
        "merged_static_features": merged_static_features,
        "prompt": prompt,
    }
    try:
        with open(os.path.join(char_dir, "_regen_meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
    except OSError as e:
        log.warning("regenerate_portrait: could not write _regen_meta.json: %s", e)

    # Write portrait_prompt.json so the frontend's "生图模型输入 Prompt" block
    # can display both the text prompt AND the source portrait as reference image.
    # Format matches what the normal pipeline writes (Script2VideoPipeline.generate_character_portraits).
    try:
        portrait_prompt_data = {
            "text_prompt": prompt,
            "reference_images": [[reference_portrait_path, "源集角色肖像（identity reference）"]],
            "reference_image_paths": [reference_portrait_path],
            "_regenerated": True,
            "_static_features_override": merged_static_features,
        }
        with open(os.path.join(char_dir, "portrait_prompt.json"), "w", encoding="utf-8") as f:
            json.dump(portrait_prompt_data, f, ensure_ascii=False, indent=2)
    except OSError as e:
        log.warning("regenerate_portrait: could not write portrait_prompt.json: %s", e)

    return RegenerateResult(
        output_path=output_path,
        duration_seconds=duration,
        success=True,
        error=None,
    )


__all__ = ["regenerate_portrait", "RegenerateResult", "merge_static_features"]
