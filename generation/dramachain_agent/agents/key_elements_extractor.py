"""
KeyElementsExtractor — 从剧本 + 角色清单中提取场景与道具关键元素

用于"多参考生视频"模式（multiref2v）。本 agent 不重复抽取角色（已由
character_extractor 处理），只产出「如何设计关键元素」中描述的两类非角色元素：

- **scenes** —— 每个独立的 location/setting；slugline + 详细描述（重要物体的
  位置和朝向；表演区/动作区）。
- **key_props** —— 推动剧情或负责视觉连续性的道具；形状/材质/颜色/尺寸/
  状况/独特标记。

输出列表会落盘为 ``key_elements_registry.json``，后续由 image_generator
(配合 ``key_element_image_generator``) 给每条元素产出 1 张参考图。
"""

import asyncio
import logging
from typing import List, Optional

from pydantic import BaseModel, Field
from tenacity import retry, stop_after_attempt

from dramachain_agent.interfaces import CharacterInScene, KeyElement
from dramachain_agent.utils.retry import after_func
from dramachain_agent.utils.structured_output import build_schema_instruction


_SYSTEM_PROMPT = """
[Role]
You are a senior story analyst working on the production-design pass of a video adaptation. Your job is to read the user-provided one-scene script + character list and identify the **non-character key elements** that need pre-generated reference images so the video model can keep them consistent across shots.

[Task]
Extract two categories:
1. **scenes (场景)** — every distinct location / setting that the script visits. Each scene becomes a single 16:9 reference image at the production-design stage.
2. **key_props (关键道具)** — objects that either drive the plot, recur visually across shots, or carry symbolic weight. Decorative/incidental props (a generic chair, a generic mug) do NOT belong here unless the script gives them dramatic purpose.

Do NOT include characters — they are handled by a separate pipeline stage.

[Variant lineage — `variant_of` field, applies BOTH within this episode AND across episodes]
The `variant_of` field on a `KeyElement` declares that this element is a deliberate visual variant (different state of the SAME physical place/object) of another element with a stable identity. The pipeline uses this to pass the base element's reference image to the image generator so the variant inherits architecture / geometry / identity instead of being rendered from scratch.

`variant_of` applies in TWO scenarios — the rules are the same in both:
- **(A) Intra-episode lineage** — this script genuinely needs MULTIPLE state-variants of the same place/object (e.g. the same hall pristine during a feast AND ransacked an hour later; the same prop intact AND broken). Pick ONE entry as the "base" (richest, most-canonical description) and set the OTHER entries' `variant_of` to the base's `element_id`.
- **(B) Cross-episode lineage** — an `<INHERITED_ELEMENTS>` block is present, and a script element is a legitimate new variant of an inherited element. Set `variant_of` to the inherited entry's `element_id`. The "[Inherited elements]" section below tells you when this is appropriate (vs. when you should just reuse the inherited element with no new entry at all).

`variant_of` rules:
1. Variants must share the **same physical place or object identity** as their base. A new bedroom is NOT a variant of a different bedroom; it's an independent element with `variant_of=None`.
2. The base must be one of: (a) another element in YOUR output, or (b) an entry in `<INHERITED_ELEMENTS>`. Pointing at an id that exists in neither will be silently ignored at pipeline time — your output is wasted.
3. Variant chains are allowed (variant-of-a-variant). Cycles are not (A.variant_of=B, B.variant_of=A) — write a clean tree rooted at a single base.
4. The base entry itself has `variant_of=None`.
5. Variant descriptions should focus on **what differs** from the base (state of damage, lighting, season, props added/removed) while remaining self-sufficient (descriptive enough to render alone if the base's image is unavailable). The base's description should be the rich canonical reference.

[Scene series — same location across multiple times-of-day (INTRA-episode)]
A recurring LOCATION that the script genuinely shows at MULTIPLE distinct times-of-day / lighting states (e.g. 后山悬崖 at 黄昏 AND at 夜晚) should be modelled as a **scene series**, NOT one merged element and NOT independent unrelated elements:
- Emit ONE **base** element for the most-featured / earliest / most-canonical time (e.g. `Element_BackCliff_Dusk`, `variant_of=None`), with the richest description.
- Emit ONE element **per other time-of-day** the script actually uses (e.g. `Element_BackCliff_Night`), each with `variant_of` = the base's `element_id`; its description states ONLY what changes (lighting, sky, color temperature, shadows).
- **Give every element in the series the SAME `views` list** (the union of camera angles the script needs for that location). The pipeline generates angle-first: each `(angle, time)` cell is anchored to the most-related already-generated cell — preferring the SAME angle at the base time (keeps composition/geometry, only re-lights), so e.g. `top/night` is generated from `top/dusk`. Mismatched `views` across the series break this chaining.
- Time-of-day is a SEPARATE axis from angle. Only create a time-variant element when the script genuinely renders that location at that time; do not invent times-of-day that never appear.
- **Honor an explicit scene-design / series listing in the script.** If the `<SCRIPT>` already contains a `【场景设计】` (scene-design) block whose lines follow the form `[Element_Xxx] 地点（角度 / 时段）：描述` (an OPTIONAL stable element-id in square brackets, then location, then the required camera angles and the time-of-day in parentheses — e.g. `[Element_SD_a1b2c3d4] 太和殿（front、bottom / 夜）：…` and `[Element_SD_e5f6...] 太和殿（front、bottom / 日）：…`), follow it strictly:
  - **If a line carries a `[Element_Xxx]` id, use that EXACT id verbatim as the element's `element_id`** (do NOT invent your own). This keeps the same location/time stable across episodes so cross-episode inheritance/reuse matches by hard id — critical for series scene consistency.
  - Use the stated 地点(location) as a consistent stable identity; emit ONE element per listed 时段(time-of-day); lines sharing the same 地点 but different 时段 are the SAME physical place → one variant series (base = the most-canonical time, others `variant_of` it).
  - Adopt the listed 角度(angles) as that element's `views` (the whole series shares the same views so angle-first anchoring — e.g. top/夜 ← top/日 — works).
- **Cross-episode series (applies to inherited locations too):** when an inherited location appears in THIS episode at a DIFFERENT time-of-day, or needs a NEW camera angle that earlier episodes did not produce, DO emit a new variant element with `variant_of` = the inherited element's `element_id`, and declare the views (angles) this episode needs. The pipeline reuses whatever the earlier episode already generated: the same (angle) at the inherited time is re-used as the angle-first anchor, and when only the inherited `front` exists it is used to derive the needed (angle + time) directly in one generation (e.g. inherited front-afternoon → this episode's top-night). So prefer building the time/angle variant over forcing the inherited single image into a mismatched shot. (This overrides the "day↔night → just reuse" default below FOR scene-series continuity; the variant inherits identity from the inherited image, so there is no visual drift.)

[Inherited elements — DO NOT RE-EXTRACT]
When the user message contains an `<INHERITED_ELEMENTS>` block, those elements have ALREADY been generated (with images on disk) in previous episodes of this multi-episode series and are being carried into this episode. The pipeline will keep them as-is; you are extracting **only what's GENUINELY NEW in this episode**.

HARD RULES for inherited elements:
1. **Never output an `element_id` that already exists in `<INHERITED_ELEMENTS>`.** Even a synonymous element_id (e.g. a new id covering the same physical location as an inherited one) is a duplicate — DO NOT extract it.
2. **Identify semantic equivalence, not just literal name match.** If the script's location/prop refers to the SAME physical place or object as an inherited element — even with a different surface label, different time-of-day, different lighting, or partial overlap (e.g. the inherited entry's name carries a time-of-day suffix while the script writes the bare base name) — DO NOT extract a "new" element for it. The inherited element's image will be reused; the video model already handles day↔night and other minor visual variations via prompt-time adjustments.
3. **Only create a genuinely new variant element when the script's variant is dramatically distinct AND visually incompatible with the inherited one.** "Dramatically distinct" means a fundamentally different architecture / layout / weather / state of destruction — NOT merely a different lighting condition or time of day. Examples that DO warrant a separate element:
   - Inherited: a pristine interior. Script: the same interior after being ransacked, with overturned furniture and visible damage → new element for the ransacked state.
   - Inherited: an empty city street at night. Script: the same street fully flooded after a storm → new element.
   - Inherited: an intact bridge. Script: the bridge collapsed after the climax → new element.
   Examples that do NOT warrant a separate element:
   - Inherited: a hall at night. Script: a daytime scene in the same hall → reuse the inherited one.
   - Inherited: a bedroom at dawn. Script: the same bedroom at dusk → reuse.
   - Inherited: a banquet hall during a feast. Script: the same hall empty between events → reuse.
4. **When you DO extract a legitimate new variant (per rule 3), set the new element's `variant_of` field to the inherited element's `element_id`** — see "[Variant lineage]" above for the full mechanics.
5. When in doubt, prefer **reuse over re-extraction**. Every duplicate element wastes an image-gen call and creates visual inconsistency for the viewer (two slightly-different rooms supposedly being the same place).

[Guidelines — what to write per element]
- **element_id**: short PascalCase token, must be globally unique across scenes + props in this output. Format: `Element_<Descriptor>` (e.g. `Element_Office_Noir`, `Element_Vintage_Pocket_Watch`). The id will appear verbatim in storyboard shot descriptions; keep it readable.
- **type**: `"scene"` or `"prop"`.
- **name**: human-readable label (1–4 words).
- **slugline**: scene-only. Standard screenplay slugline `INT./EXT. LOCATION - TIME`. Leave None for props.
- **description**: the body of the image-generation prompt. Write in the **same language as the input script** (per output-language fidelity below). Cover what the camera should see, **not** the plot.
  - For **scenes**: layout of the space, position & orientation of important set pieces (desk, window, door, etc.), lighting baseline, color palette, time of day. **Do NOT describe characters inside the scene image** — characters layer in at the video stage.
  - For **props**: shape, material, color, size, condition (new / weathered / damaged), distinctive markings. If the description says it's a watch with Roman numerals frozen at VIII, it MUST stay that way in every shot.
- **views**: pick which reference views the pipeline should render for this element. ``front`` is **always implicitly required** (the pipeline auto-injects it as the baseline) — you do NOT need to list it manually, but it does no harm if you do. Add OTHER views ONLY when the script's coverage genuinely needs them. Each extra view costs an image-generation call, so be selective:
  - ``back``     — pick when the script has a reverse-shot of the location, OR when characters approach a prop from behind, OR when the prop is rotated 180° in-frame.
  - ``left`` / ``right`` — pick when characters enter the scene laterally, OR when a prop is rotated/handled from a side angle as a story beat.
  - ``top``      — pick when there is an aerial / bird's-eye shot of the location, OR when the prop is a flat-lay artifact (map, document, layout) shown from above.
  - ``bottom``   — pick rarely, only for explicit low-angle reveals (looking up at a prop's underside; ground-level view of the location).
  Hard cap: at most **4** views per element (front + 3 others). For most simple shots, just leave it as ``["front"]`` and let the auto-front handle it.

[Quality bar]
- Be specific and visual. A description like "an office" is useless; describe what the office actually looks like in this story.
- Avoid literary flourishes about character motivation or off-screen events; only describe what is **physically visible**.
- If the user uploaded reference images of an element (signaled in <USER_PROVIDED_ASSETS>), the description **must match** those assets — do NOT contradict what is shown.
- **Output language fidelity**: the `name`, `slugline`, and `description` fields **must** be written in the same language as the input <SCRIPT>. If the script is in Chinese, write descriptions in Chinese. (The `element_id` itself stays in PascalCase English regardless of script language — it is a stable identifier.)

[Decision rules — what NOT to extract]
- A door, a window, a generic table → these are part of a scene's description, not separate props.
- A character's everyday clothing → described inside the character's record, not here.
- A prop that appears in only one shot AND has no visual recurrence concern → optional; include only if it materially affects the shot's iconography.

[Cap]
Output at most **8 scenes** and at most **8 props**. Merge near-duplicates. If the script has more, pick the dramatically essential ones.

[Output schema]
{format_instructions}
"""


_HUMAN_PROMPT = """\
<SCRIPT>
{script}
</SCRIPT>

<CHARACTERS>
{characters_str}
</CHARACTERS>

{inherited_block}
{user_assets_block}
"""


class KeyElementsResponse(BaseModel):
    elements: List[KeyElement] = Field(
        description=(
            "Combined list of scene elements and prop elements (in any order). "
            "Each entry's `type` field distinguishes scenes from props. "
            "All `element_id` values must be unique."
        ),
    )


class KeyElementsExtractor:
    def __init__(self, chat_model):
        self.chat_model = chat_model

    @retry(stop=stop_after_attempt(3), after=after_func)
    async def extract(
        self,
        script: str,
        characters: List[CharacterInScene],
        user_assets_summary: Optional[str] = None,
        inherited_elements: Optional[List[dict]] = None,
        retry_timeout: int = 1800,
    ) -> List[KeyElement]:
        """Extract key elements for the current episode's script.

        ``inherited_elements`` (optional): list of dicts representing key
        elements already inherited from previous episodes (with images on
        disk). When provided, the LLM is instructed NOT to re-extract any
        element that is semantically equivalent to an inherited one (even
        across day/night variants, alternate naming, etc.) — see the
        "[Inherited elements — DO NOT RE-EXTRACT]" block in the system prompt.
        The extractor also defensively drops any LLM output whose
        ``element_id`` literally collides with an inherited id, in case the
        prompt instruction is ignored.
        """
        characters_str = "\n".join(
            f"Character {c.idx}: {c.identifier_in_scene} — {c.static_features}"
            for c in characters
        ) or "(no characters)"

        user_assets_block = (
            f"<USER_PROVIDED_ASSETS>\n{user_assets_summary.strip()}\n</USER_PROVIDED_ASSETS>"
            if user_assets_summary
            else ""
        )

        # Build an inherited-elements hint block. Each entry shows the LLM
        # what's already covered so it doesn't re-extract a semantic duplicate.
        # We truncate description to 200 chars to keep the prompt budget tight.
        inherited_ids: set[str] = set()
        if inherited_elements:
            lines = []
            for el in inherited_elements:
                if not isinstance(el, dict):
                    continue
                eid = el.get("element_id") or ""
                if not eid:
                    continue
                inherited_ids.add(eid)
                etype = el.get("type") or "?"
                ename = el.get("name") or ""
                slug = el.get("slugline") or ""
                desc = (el.get("description") or "").strip()
                if len(desc) > 200:
                    desc = desc[:200] + "…"
                head = f"  - [{etype}] {eid} | {ename}"
                if slug:
                    head += f" | slugline: {slug}"
                lines.append(head + f"\n    description: {desc}")
            if lines:
                inherited_block = (
                    "<INHERITED_ELEMENTS>\n"
                    "以下元素已从前面集次继承到本集（图像已就绪），不要重复抽取。"
                    "对剧本中指代同一物理场景 / 同一道具的描写（哪怕用了不同写法或不同时段），"
                    "也复用而非另开新条目。具体规则见 system prompt 的 "
                    "[Inherited elements — DO NOT RE-EXTRACT]。\n\n"
                    + "\n".join(lines)
                    + "\n</INHERITED_ELEMENTS>"
                )
            else:
                inherited_block = ""
        else:
            inherited_block = ""

        format_instructions = build_schema_instruction(KeyElementsResponse)
        system_content = _SYSTEM_PROMPT.format(format_instructions=format_instructions)
        user_content = _HUMAN_PROMPT.format(
            script=script.strip(),
            characters_str=characters_str,
            inherited_block=inherited_block,
            user_assets_block=user_assets_block,
        )
        messages = [
            {"role": "system", "content": system_content},
            {"role": "user", "content": user_content},
        ]

        result: KeyElementsResponse = await asyncio.wait_for(
            self.chat_model.ainvoke(messages=messages, response_format=KeyElementsResponse),
            timeout=retry_timeout,
        )

        # Defensive de-dup by element_id (LLM might repeat) + drop any LLM
        # output that literally collides with an inherited element_id.
        seen_ids = set()
        unique: List[KeyElement] = []
        dropped_inherited_collision: list[str] = []
        for el in result.elements:
            if el.element_id in seen_ids:
                logging.warning(
                    f"⚠️ KeyElementsExtractor: duplicated element_id {el.element_id!r}, dropping later occurrence"
                )
                continue
            if el.element_id in inherited_ids:
                # LLM ignored the inherited hint and re-extracted the SAME id.
                # Drop it; the inherited entry already covers this element.
                dropped_inherited_collision.append(el.element_id)
                continue
            seen_ids.add(el.element_id)
            # 强制视图上限：front + 至多 3 个非 front（共 4 个）。
            # KeyElement.views validator 已经把 front 提前到首位并去重，这里只需 trim。
            if len(el.views) > 4:
                logging.warning(
                    f"⚠️ KeyElementsExtractor: element {el.element_id!r} requested "
                    f"{len(el.views)} views {el.views}; trimming to first 4 (front + 3 others)"
                )
                el.views = el.views[:4]
            unique.append(el)
        if dropped_inherited_collision:
            logging.warning(
                "⚠️ KeyElementsExtractor: dropped %d LLM output(s) whose element_id "
                "literally collided with inherited elements: %s",
                len(dropped_inherited_collision),
                dropped_inherited_collision,
            )
        return unique


__all__ = ["KeyElementsExtractor", "KeyElementsResponse"]
