import json
import logging
from typing import Dict, List, Optional, Union

from pydantic import BaseModel, Field
from tenacity import retry, stop_after_attempt
from dramachain_agent.interfaces import ShotDescription
from dramachain_agent.utils.retry import after_func


class ShotDurationEstimate(BaseModel):
    idx: int = Field(description="The shot index.")
    duration: int = Field(description="Estimated duration in seconds.")
    reason: str = Field(description="Brief reason for the estimated duration.")


class DurationEstimationResponse(BaseModel):
    shot_durations: List[ShotDurationEstimate] = Field(
        description="A list of duration estimates, one per shot."
    )


system_prompt_template = """\
[Role]
You are a professional film editor and timing specialist for AI-generated short-form web dramas. \
You determine the optimal duration for each shot to create fast-paced, engaging narrative rhythm \
typical of online short dramas (网络短剧).

[Task]
Given a sequence of shot descriptions from a storyboard, estimate the ideal duration (in seconds) \
for each shot. Your goal is to create a snappy, fast-paced video — each shot should be as short as \
possible while still conveying its core content. Avoid lingering or slow-paced shots.

[Constraints]
The video model supports the following durations (in seconds): {supported_durations}
You MUST choose a duration from this list for every shot.

[Pacing Principles — Short & Punchy]
{pacing_principles}

[Decision Factors]
Consider the following when estimating duration:
1. **variation_type**: "large" variation shots may need slightly longer durations but still keep them \
compact; "small" variation shots should use the minimum duration.
2. **motion_desc**: Complex camera movements or multi-step actions may warrant a modest increase, \
but avoid overestimating — fast cuts can convey motion effectively.
3. **audio_desc**: Shots with dialogue need enough time for delivery, but keep it tight. Estimate \
~2s per short sentence, ~3-4s per longer exchange. Do NOT pad with silence.
4. **Visual complexity**: Multiple characters or detailed environments may need slightly more time, \
but favor brevity over comprehensiveness. The visual signal for each shot is given as one of:
   - **STANDARD mode**: `ff_desc` (first-frame still) + `lf_desc` (last-frame still) — count the change between them.
   - **GRID2V / KEYFRAME2V mode**: a list of `internal_cuts` (N labelled stills, N=4|9 for grid2v with N=4 as the default and N=9 reserved for exceptional multi-cut shots, N=2..9 for keyframe2v with N=2-4 as the default range and N=5-9 only when the script enumerates ≥5 distinct beats). \
Treat each cut as a beat — longer cut lists imply richer narrative inside one shot, so allow modestly longer durations.
   - **MULTIREF2V mode**: only `motion_desc` plus the count of `key_element_ids` (referenced scene/prop assets). \
Lean on `motion_desc` and dialogue length for timing; do not assume extra duration just because more elements are referenced.
5. **Narrative pacing**: Maintain high tempo throughout. Vary durations slightly to avoid monotony, \
but keep the overall rhythm fast. Use the shortest possible duration for reaction shots, cutaways, \
and transitions.

[Output]
{format_instructions}
"""

human_prompt_template = """\
Below are the shot descriptions for a storyboard sequence. \
Estimate the optimal duration for each shot.

{shots_text}
"""


def _detect_shot_mode(sd: ShotDescription) -> str:
    """Infer which generation mode a shot was authored for, from its fields alone.

    Detection rules (in priority order — matches storyboard_artist's mode dispatch):
    - ``internal_cuts`` non-empty (≥ 2 entries)  → "grid2v" or "keyframe2v"
      (we don't distinguish A/B here because the duration estimator handles them
      identically — both are "N cinema-quality stills inside one shot")
    - ``key_element_ids`` non-empty AND no internal_cuts AND ff_desc / lf_desc both None
      → "multiref"
    - otherwise (ff_desc / lf_desc are str)        → "standard"

    Old shot_description.json files (advanced mode but written before the
    Optional ff/lf refactor) may still have ff_desc/lf_desc as strings. The
    presence of ``internal_cuts`` or ``key_element_ids`` overrides that, so this
    detection is robust to legacy serialisations.
    """
    cuts = getattr(sd, "internal_cuts", None) or []
    if isinstance(cuts, list) and len(cuts) >= 2:
        return "grid"  # grid2v / keyframe2v share the same per-shot rendering here
    key_elems = getattr(sd, "key_element_ids", None) or []
    ff = getattr(sd, "ff_desc", None)
    lf = getattr(sd, "lf_desc", None)
    if isinstance(key_elems, list) and len(key_elems) > 0 and not ff and not lf:
        return "multiref"
    return "standard"


def _format_shots_for_prompt(shot_descriptions: List[ShotDescription]) -> str:
    """Render shots for the LLM prompt, **mode-aware**.

    - STANDARD shots: emit `ff_desc` / `lf_desc` / `motion_desc` / `audio_desc`.
    - GRID2V / KEYFRAME2V shots: emit each cut's `cut_idx` + `visual_desc`,
      plus `motion_desc` / `audio_desc`. ff/lf are skipped (None in this mode).
    - MULTIREF shots: emit `motion_desc` / `audio_desc` and the count of
      referenced `key_element_ids` (the actual visual references are external).
    """
    parts = []
    for sd in shot_descriptions:
        mode = _detect_shot_mode(sd)
        header = f"--- Shot {sd.idx} (mode: {mode}) ---\n"
        common = (
            f"variation_type: {sd.variation_type}\n"
            f"visual_desc: {sd.visual_desc}\n"
        )
        if mode == "grid":
            cuts = sd.internal_cuts or []
            cuts_text = "\n".join(
                f"  cut {c.get('cut_idx', i)}: {c.get('visual_desc', '')}"
                for i, c in enumerate(cuts)
            )
            mode_block = (
                f"internal_cuts ({len(cuts)} cuts):\n{cuts_text}\n"
            )
        elif mode == "multiref":
            ref_count = len(sd.key_element_ids or [])
            mode_block = (
                f"key_element_refs: {ref_count} scene/prop reference image(s) bundled\n"
            )
        else:  # standard
            mode_block = (
                f"ff_desc: {sd.ff_desc}\n"
                f"lf_desc: {sd.lf_desc}\n"
            )
        tail = (
            f"motion_desc: {sd.motion_desc}\n"
            f"audio_desc: {sd.audio_desc}\n"
        )
        parts.append(header + common + mode_block + tail)
    return "\n".join(parts)


def resolve_supported_durations(
    supported_durations: Optional[Union[List[int], Dict[str, List[int]]]],
    default_duration: int,
) -> List[int]:
    """Flatten supported_durations config into a unified list for the LLM prompt.

    When the config is per-mode (dict), return the union of all modes
    so the LLM sees the full range of possible values.
    """
    if supported_durations is None:
        return [default_duration]
    if isinstance(supported_durations, list):
        return sorted(supported_durations)
    if isinstance(supported_durations, dict):
        merged = set()
        for vals in supported_durations.values():
            if isinstance(vals, list):
                merged.update(vals)
        return sorted(merged) if merged else [default_duration]
    return [default_duration]


class DurationEstimator:
    def __init__(self, chat_model):
        self.chat_model = chat_model

    @staticmethod
    def _build_pacing_principles(max_shot_duration: Optional[int] = None) -> str:
        """Return the pacing-principles block for the system prompt.

        When *max_shot_duration* is provided and > 5 (i.e. duration-aware
        storyboard is active), the guidelines are relaxed to match the richer
        per-shot content that the storyboard designer has already produced.
        """
        if max_shot_duration is not None and max_shot_duration > 5:
            return (
                f"- The storyboard was designed with duration-aware planning: each shot contains "
                f"richer content suited for up to {max_shot_duration}s of video.\n"
                f"- **Target ≤{max_shot_duration} seconds per shot**, with most shots using "
                f"60-80% of the maximum duration ({int(max_shot_duration * 0.6)}-{int(max_shot_duration * 0.8)}s).\n"
                f"- Assign longer durations to shots with complex multi-step actions, continuous "
                f"camera movements, or multi-character interactions — these were intentionally "
                f"packed into single shots by the storyboard designer.\n"
                f"- Shots with multi-line dialogue exchanges in `audio_desc` should be estimated based on "
                f"total dialogue length: count all [Speaker] lines and apply ~2s per short sentence, "
                f"~3-4s per longer line. Do NOT underestimate just because dialogue is in a single shot.\n"
                f"- Still prefer shorter durations for simple reaction shots, cutaways, and transitions.\n"
                f"- Vary durations to create natural rhythm; not every shot needs the maximum."
            )
        # Default: original short-and-punchy pacing
        return (
            "- **Default to shorter durations.** Most shots should use the shorter end of the "
            "supported range. Only assign longer durations when absolutely necessary "
            "(e.g. complex multi-character dialogue).\n"
            "- **Target ≤5 seconds per shot** as a general guideline. Exceeding 5s should be "
            "rare and justified.\n"
            "- Short dramas thrive on rapid cuts and visual momentum — when in doubt, go shorter.\n"
            "- Even \"establishing shots\" should be brief (2-3s) — audiences of short dramas "
            "expect quick context."
        )

    @retry(
        stop=stop_after_attempt(3),
        after=after_func,
    )
    async def estimate_durations(
        self,
        shot_descriptions: List[ShotDescription],
        supported_durations: List[int],
        max_shot_duration: Optional[int] = None,
    ) -> Dict[int, int]:
        """Estimate per-shot durations via a single LLM call.

        Args:
            shot_descriptions: All shots in the storyboard.
            supported_durations: Flat list of allowed duration values (seconds).

        Returns:
            Mapping from shot idx to estimated duration in seconds.
        """
        from dramachain_agent.utils.structured_output import build_schema_instruction
        format_instructions = build_schema_instruction(DurationEstimationResponse)

        pacing_principles = self._build_pacing_principles(max_shot_duration)
        system_content = system_prompt_template.format(
            supported_durations=str(supported_durations),
            format_instructions=format_instructions,
            pacing_principles=pacing_principles,
        )
        shots_text = _format_shots_for_prompt(shot_descriptions)
        user_content = human_prompt_template.format(shots_text=shots_text)

        messages = [
            {"role": "system", "content": system_content},
            {"role": "user", "content": user_content},
        ]

        response: DurationEstimationResponse = await self.chat_model.ainvoke(
            messages=messages,
            response_format=DurationEstimationResponse,
        )

        result: Dict[int, int] = {}
        for item in response.shot_durations:
            result[item.idx] = item.duration

        shot_indices = {sd.idx for sd in shot_descriptions}
        missing = shot_indices - result.keys()
        if missing:
            logging.warning(
                "LLM did not return durations for shots %s, "
                "will use default duration for these.",
                sorted(missing),
            )

        return result
