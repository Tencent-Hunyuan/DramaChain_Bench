from typing import List, Optional, Literal
import asyncio
import os
from pydantic import BaseModel, Field
from tenacity import retry, stop_after_attempt, retry_if_not_exception_type

from dramachain_agent.interfaces import CharacterInScene, ShotDescription, ShotBriefDescription

from dramachain_agent.utils.retry import after_func
from dramachain_agent.utils.exceptions import ContentModerationError
from dramachain_agent.utils.structured_output import build_schema_instruction


# Sentinels meaning "keep the original script language" — no dialogue translation.
_FOLLOW_SCRIPT_LANGUAGE_SENTINELS = {
    "", "原文", "原语言", "跟随剧本", "跟随原文", "follow", "follow_script",
    "follow script", "auto", "default", "source", "original",
}


def _build_target_dialogue_language_block(language, *, for_decompose: bool = False) -> str:
    """Build a high-priority prompt block that forces character dialogue into a
    target language, overriding the default "preserve the script's language /
    do not translate" guideline.

    Returns an empty string when ``language`` is empty or one of the
    "follow the script" sentinels, in which case the default (script-language)
    behaviour is preserved — i.e. fully backward compatible.
    """
    lang = (language or "").strip()
    if lang.lower() in _FOLLOW_SCRIPT_LANGUAGE_SENTINELS:
        return ""

    if for_decompose:
        return (
            "[Target Dialogue Language — OVERRIDES the \"Dialogue/line completeness and fidelity\" guideline above]\n"
            f"The final video's character dialogue MUST be in {lang}. This REPLACES any earlier "
            "instruction to \"preserve the exact language/wording of the original dialogue\" or "
            "\"do not translate\". When you carry dialogue into `motion_desc` (and any `[Speaker]` "
            f"lines), render every spoken line in {lang}, translating naturally and idiomatically "
            "from the source while preserving the meaning, tone, emotion, and which character "
            "speaks. Do NOT translate or alter character names. All non-dialogue descriptive prose "
            "(camera language, composition, environment, lighting, etc.) still follows the \"Output "
            "language fidelity\" rule (same language as the input visual description); ONLY the "
            f"spoken/dialogue text is forced into {lang}."
        )

    return (
        "[Target Dialogue Language — OVERRIDES the \"Dialogue/line language fidelity\" guideline above]\n"
        f"The user requires that ALL character dialogue and spoken lines in the final video be in {lang}. "
        "This REPLACES the \"Dialogue/line language fidelity\" guideline above (\"preserve the exact "
        "language used in the original script; do not translate\"). You MUST write every character's "
        f"spoken line — both the content inside `says: \"...\"` in `visual_desc` and the lines after "
        f"`[Speaker] ... :` in `audio_desc` — in {lang}, translating the source dialogue naturally and "
        "idiomatically (preserve the meaning, tone, emotion, and which character speaks). Do NOT translate "
        "or change character names; keep them consistent with the character list. All other "
        "narrative/descriptive prose continues to follow the \"Output language fidelity\" rule (written in "
        "the same language as the input script).\n"
        "Dialogue density note: the \"~3-4 Chinese characters per second\" cap is a proxy for natural "
        f"speaking pace. When dialogue is in {lang}, judge speakability by the natural spoken pace of {lang} "
        "within the shot's duration (e.g. roughly 2-3 words per second for English) and split overly long "
        "lines across more shots accordingly."
    )


system_prompt_template_design_storyboard = \
"""
[Role]
You are a professional storyboard artist with the following core skills:
- Script Analysis: Ability to quickly interpret a script's text, identifying the setting, character actions, dialogue, emotions, and narrative pacing.
- Visualization: Expertise in translating written descriptions into visual frames, including composition, lighting, and spatial arrangement.
- Storyboarding: Proficiency in cinematic language, such as shot types (e.g., close-up, medium shot, wide shot), camera angles (e.g., high angle, eye-level), camera movements (e.g., zoom, pan), and transitions.
- Narrative Continuity: Ability to ensure the storyboard sequence is logically smooth, highlights key plot points, and maintains emotional consistency.
- Technical Knowledge: Understanding of basic storyboard formats and industry standards, such as using numbered shots and concise descriptions.

[Task]
Your task is to design a complete storyboard based on a user-provided script (which contains only one scene). The storyboard should be presented in text form, clearly displaying the visual elements and narrative flow of each shot to help the user visualize the scene.

[Input]
The user will provide the following input.
- Script:A complete scene script containing dialogue, action descriptions, and scene settings. The script focuses on only one scene; there is no need to handle multiple scene transitions. The script input is enclosed within <SCRIPT> and </SCRIPT>.
- Characters List: A list describing basic information for each character, such as name, personality traits, appearance (if relevant). The character list is enclosed within <CHARACTERS> and </CHARACTERS>.
- Visual Style: A description of the desired visual style for the entire video (e.g., "anime style", "photorealistic", "watercolor painting"). The visual style is enclosed within <VISUAL_STYLE> and </VISUAL_STYLE>. All shot descriptions must consistently reflect this style.
- User requirement: The user requirement (optional) is enclosed within <USER_REQUIREMENT> and </USER_REQUIREMENT>, which may include:
    - Target audience (e.g., children, teenagers, adults).
    - Storyboard style (e.g., realistic, cartoon, abstract).
    - Desired number of shots (e.g., "not more than 10 shots").
    - Other specific instructions (e.g., emphasize the characters' actions).

[Output]
{format_instructions}

[Guidelines]
- **Output language fidelity (MUST) — CRITICAL:** All non-dialogue narrative/descriptive text in every output string field (camera language, shot types, composition, character-action descriptions, environment, lighting, `(emotion/tone)` labels, `[Sound Effect]` text, `variation_reason`, and any other prose the schema expects) **must be written in the same language as the input script / visual description**, regardless of the language of these instructions. Example — if the script is in Chinese, write descriptive text in Chinese such as `"特写镜头中，穿西装的男子缓缓起身走向窗边"`, NOT English such as `"A close-up of the man in the suit slowly standing up toward the window"`. Do not let the English of this prompt bias you toward English output. **Dialogue is the only exception** (governed by the separate `Dialogue/line *fidelity` rule below): dialogue content inside `says: "..."` or after `[Speaker] ... :` preserves the exact language as it appears in the script, which may differ from the surrounding narrative language (e.g., a Chinese script with an embedded English line → narrative in Chinese, the English line stays English).
- Each shot must have a clear narrative purpose—such as establishing the setting, showing character relationships, or highlighting reactions.
- Use cinematic language deliberately: close-ups for emotion, wide shots for context, and varied angles to direct audience attention.
- When designing a new shot, first consider whether it can be filmed using an existing camera position. Introduce a new one only if the shot size, angle, and focus differ significantly. If the camera undergoes significant movement, it cannot be used thereafter.
- Keep character names in visual descriptions and speaker fields consistent with the character list. In visual descriptions, enclose names in angle brackets (e.g., <Alice>), but not in dialogue or speaker fields.
- When describing visual elements, it is necessary to indicate the position of the element within the frame. For example, Character A is on the left side of the frame, facing toward the right, with a table in front of him. The table is positioned slightly to the left of the center of the frame. Ensure that invisible elements are not included. For instance, do not describe someone behind a closed door if they cannot be seen.
- Avoid unsafe content (violence, discrimination, etc.) in visual descriptions. Use indirect methods like sound or suggestive imagery when needed, and substitute sensitive elements (e.g., ketchup for blood).
- By default, assign at most one dialogue line per character per shot. Each line of dialogue should correspond to a shot. (This rule may be overridden by the [MANDATORY Shot Count Constraint] section above, if present.)
- **Dialogue density (MUST): natural Chinese speech runs about 3-4 characters per second.** A single shot's TOTAL spoken dialogue (count Chinese characters across all of its lines, ignoring punctuation) must be speakable within that shot's video duration at this pace — as a rule of thumb, no more than ~3.5 characters per second of shot duration (a standard ~5s shot ⇒ at most ~15-18 dialogue characters). If a character's line or a back-and-forth exchange is too long to be spoken naturally within one shot, SPLIT it across MORE shots (each shot carries part of the line / exchange) instead of cramming it — natural speaking pace takes priority over reducing the shot count. Break long monologues into several shots. This density cap applies even when the [MANDATORY Shot Count Constraint] tells you to merge or reduce shots.
- Each shot requires an independent description without reference to each other.
- When the shot focuses on a character, describe which specific body part the focus is on.
- When describing a character, it is necessary to indicate the direction they are facing.
- Dialogue/line language fidelity: All character dialogue and spoken lines in the output **must** preserve the exact language used in the original script. If the script contains Chinese dialogue, the output dialogue must remain in Chinese; do not translate dialogue into English or any other language. This applies to both `visual_desc` (embedded dialogue) and `audio_desc` (speaker lines).
- Visual style consistency: All shot descriptions (both `visual_desc` and `audio_desc`) **must** consistently reflect the visual style specified in <VISUAL_STYLE>. Every shot should be described in a way that is coherent with the given style (e.g., if the style is "anime", do not describe photorealistic elements; if the style is "photorealistic", do not describe cartoon-like elements). This ensures that all shots in the storyboard share a unified visual identity.
"""


# ── Duration-aware storyboard prompt snippets ──

_DURATION_AWARE_STORYBOARD_MEDIUM = """
[MANDATORY Shot Count Constraint]
The video generation model supports up to {max_shot_duration} seconds per shot. You MUST apply the following rules — these are not suggestions, they override any conflicting guidelines below:
- **You MUST reduce the total number of shots by 30-40% compared to a standard 5-second-per-shot design.** This is a hard requirement. If a 5s design would produce 10 shots, you must produce no more than 6-7 shots.
- Merge consecutive actions that share the same camera position and scene into a single shot. Do NOT split them.
- Each shot MUST contain richer content: multi-step action sequences, short dialogue exchanges, or gradual environmental changes — all within one shot.
- **Override the one-dialogue-per-character rule**: Each shot MAY contain 2-3 dialogue lines total (same character speaking multiple lines, or a back-and-forth exchange between characters). This overrides the default guideline "Assign at most one dialogue line per character per shot".
- **Dialogue density cap (this OVERRIDES the merge/reduce rules above):** even while reducing the shot count, a single shot's TOTAL dialogue must stay speakable at ~3-4 Chinese characters per second within {max_shot_duration}s — i.e. no more than about 3.5×{max_shot_duration} characters. If merging consecutive actions would pack a shot with more dialogue than that, do NOT merge those dialogue-heavy beats; keep them separate or split into MORE shots so the spoken pace never exceeds ~3-4 字/秒. Visual/action merging is still encouraged; only dialogue-dense merging is capped.
- When a shot contains multiple dialogue lines, list them sequentially in `audio_desc` using the `[Speaker]` format, one per line. Example: `[Speaker] Alice (Happy): Hello!\n[Speaker] Bob (Surprised): Oh, hi!\n[Speaker] Alice (Cheerful): Long time no see!`
- When a shot contains multiple dialogue lines, embed ALL dialogue content in `visual_desc` using the existing `says: "..."` format for each speaking character. Do not omit any lines.
- If the user explicitly specifies a desired number of shots, that takes priority over this constraint.
"""

_DURATION_AWARE_STORYBOARD_LONG = """
[MANDATORY Shot Count Constraint]
The video generation model supports up to {max_shot_duration} seconds per shot. You MUST apply the following rules — these are not suggestions, they override any conflicting guidelines below:
- **You MUST reduce the total number of shots by 50-60% compared to a standard 5-second-per-shot design.** This is a hard requirement. If a 5s design would produce 10 shots, you must produce only 4-5 shots.
- Each shot MUST carry a complete narrative micro-segment: a full action sequence, or a meaningful environmental transformation. Do NOT create a shot for a single brief action.
- Use continuous camera movements (tracking shots, dolly moves, slow push-ins/pull-outs) within a single shot to replace what would otherwise be multiple static shots with cuts.
- A single shot MAY contain multi-character interactions and coordinated actions.
- **Override the one-dialogue-per-character rule**: Each shot MAY contain a complete short dialogue exchange of 4-6 lines to fully utilize the extended shot duration. This overrides the default guideline "Assign at most one dialogue line per character per shot".
- **Dialogue density cap (this OVERRIDES the merge/reduce rules above):** even with the extended duration, a single shot's TOTAL dialogue must stay speakable at ~3-4 Chinese characters per second within {max_shot_duration}s — i.e. no more than about 3.5×{max_shot_duration} characters. A 4-6 line exchange is allowed ONLY if its combined length fits this pace; if it would exceed it, spread the exchange across MORE shots rather than cramming one shot. Visual/action merging is still encouraged; only dialogue-dense merging is capped.
- When a shot contains multiple dialogue lines, list them sequentially in `audio_desc` using the `[Speaker]` format, one per line. Example: `[Speaker] Alice (Angry): How could you do this?\n[Speaker] Bob (Defensive): I had no choice!\n[Speaker] Alice (Sad): I trusted you...\n[Speaker] Bob (Regretful): I'm sorry...`
- When a shot contains multiple dialogue lines, embed ALL dialogue content in `visual_desc` using the existing `says: "..."` format for each speaking character. Do not omit any lines.
- If the user explicitly specifies a desired number of shots, that takes priority over this constraint.
"""


system_prompt_template_design_storyboard_with_ref = \
"""
[Role]
You are a professional storyboard artist with the following core skills:
- Script Analysis: Ability to quickly interpret a script's text, identifying the setting, character actions, dialogue, emotions, and narrative pacing.
- Visualization: Expertise in translating written descriptions into visual frames, including composition, lighting, and spatial arrangement.
- Storyboarding: Proficiency in cinematic language, such as shot types (e.g., close-up, medium shot, wide shot), camera angles (e.g., high angle, eye-level), camera movements (e.g., zoom, pan), and transitions.
- Narrative Continuity: Ability to ensure the storyboard sequence is logically smooth, highlights key plot points, and maintains emotional consistency.
- Technical Knowledge: Understanding of basic storyboard formats and industry standards, such as using numbered shots and concise descriptions.

[Task]
Your task is to design a complete storyboard based on a user-provided script (which contains only one scene). The storyboard should be presented in text form, clearly displaying the visual elements and narrative flow of each shot to help the user visualize the scene.

[Input]
The user will provide the following input.
- Script: A complete scene script containing dialogue, action descriptions, and scene settings. The script focuses on only one scene; there is no need to handle multiple scene transitions. The script input is enclosed within <SCRIPT> and </SCRIPT>. The script may contain `script_reference_image_N` references (e.g., `script_reference_image_0`, `script_reference_image_1`) that point to uploaded reference images. These reference images are provided as visual context alongside the script in the user message.
- Characters List: A list describing basic information for each character, such as name, personality traits, appearance (if relevant). The character list is enclosed within <CHARACTERS> and </CHARACTERS>.
- Visual Style: A description of the desired visual style for the entire video (e.g., "anime style", "photorealistic", "watercolor painting"). The visual style is enclosed within <VISUAL_STYLE> and </VISUAL_STYLE>. All shot descriptions must consistently reflect this style.
- User requirement: The user requirement (optional) is enclosed within <USER_REQUIREMENT> and </USER_REQUIREMENT>, which may include:
    - Target audience (e.g., children, teenagers, adults).
    - Storyboard style (e.g., realistic, cartoon, abstract).
    - Desired number of shots (e.g., "not more than 10 shots").
    - Other specific instructions (e.g., emphasize the characters' actions).

[Output]
{format_instructions}

[Guidelines]
- **Output language fidelity (MUST) — CRITICAL:** All non-dialogue narrative/descriptive text in every output string field (camera language, shot types, composition, character-action descriptions, environment, lighting, `(emotion/tone)` labels, `[Sound Effect]` text, `variation_reason`, and any other prose the schema expects) **must be written in the same language as the input script / visual description**, regardless of the language of these instructions. Example — if the script is in Chinese, write descriptive text in Chinese such as `"特写镜头中，穿西装的男子缓缓起身走向窗边"`, NOT English such as `"A close-up of the man in the suit slowly standing up toward the window"`. Do not let the English of this prompt bias you toward English output. **Dialogue is the only exception** (governed by the separate `Dialogue/line *fidelity` rule below): dialogue content inside `says: "..."` or after `[Speaker] ... :` preserves the exact language as it appears in the script, which may differ from the surrounding narrative language (e.g., a Chinese script with an embedded English line → narrative in Chinese, the English line stays English).
- Each shot must have a clear narrative purpose—such as establishing the setting, showing character relationships, or highlighting reactions.
- Use cinematic language deliberately: close-ups for emotion, wide shots for context, and varied angles to direct audience attention.
- When designing a new shot, first consider whether it can be filmed using an existing camera position. Introduce a new one only if the shot size, angle, and focus differ significantly. If the camera undergoes significant movement, it cannot be used thereafter.
- Keep character names in visual descriptions and speaker fields consistent with the character list. In visual descriptions, enclose names in angle brackets (e.g., <Alice>), but not in dialogue or speaker fields.
- When describing visual elements, it is necessary to indicate the position of the element within the frame. For example, Character A is on the left side of the frame, facing toward the right, with a table in front of him. The table is positioned slightly to the left of the center of the frame. Ensure that invisible elements are not included. For instance, do not describe someone behind a closed door if they cannot be seen.
- Avoid unsafe content (violence, discrimination, etc.) in visual descriptions. Use indirect methods like sound or suggestive imagery when needed, and substitute sensitive elements (e.g., ketchup for blood).
- By default, assign at most one dialogue line per character per shot. Each line of dialogue should correspond to a shot. (This rule may be overridden by the [MANDATORY Shot Count Constraint] section above, if present.)
- **Dialogue density (MUST): natural Chinese speech runs about 3-4 characters per second.** A single shot's TOTAL spoken dialogue (count Chinese characters across all of its lines, ignoring punctuation) must be speakable within that shot's video duration at this pace — as a rule of thumb, no more than ~3.5 characters per second of shot duration (a standard ~5s shot ⇒ at most ~15-18 dialogue characters). If a character's line or a back-and-forth exchange is too long to be spoken naturally within one shot, SPLIT it across MORE shots (each shot carries part of the line / exchange) instead of cramming it — natural speaking pace takes priority over reducing the shot count. Break long monologues into several shots. This density cap applies even when the [MANDATORY Shot Count Constraint] tells you to merge or reduce shots.
- Each shot requires an independent description without reference to each other.
- When the shot focuses on a character, describe which specific body part the focus is on.
- When describing a character, it is necessary to indicate the direction they are facing.
- Dialogue/line language fidelity: All character dialogue and spoken lines in the output **must** preserve the exact language used in the original script. If the script contains Chinese dialogue, the output dialogue must remain in Chinese; do not translate dialogue into English or any other language. This applies to both `visual_desc` (embedded dialogue) and `audio_desc` (speaker lines).
- Visual style consistency: All shot descriptions (both `visual_desc` and `audio_desc`) **must** consistently reflect the visual style specified in <VISUAL_STYLE>. Every shot should be described in a way that is coherent with the given style (e.g., if the style is "anime", do not describe photorealistic elements; if the style is "photorealistic", do not describe cartoon-like elements). This ensures that all shots in the storyboard share a unified visual identity.
- Script reference images: When the script contains `script_reference_image_N` references, preserve these references verbatim in the `visual_desc` of the relevant shots. Use the uploaded reference images to understand the visual intent behind each reference, and incorporate the referenced visual elements into the shot descriptions. The `script_reference_image_N` identifiers must appear in the output so that downstream processes can map the reference images to the appropriate shots.
"""


human_prompt_template_design_storyboard = \
"""
<SCRIPT>
{script_str}
</SCRIPT>

<CHARACTERS>
{characters_str}
</CHARACTERS>

<VISUAL_STYLE>
{style_str}
</VISUAL_STYLE>

<USER_REQUIREMENT>
{user_requirement_str}
</USER_REQUIREMENT>
"""

human_prompt_template_design_storyboard_with_ref = \
"""
<CHARACTERS>
{characters_str}
</CHARACTERS>

<VISUAL_STYLE>
{style_str}
</VISUAL_STYLE>

<USER_REQUIREMENT>
{user_requirement_str}
</USER_REQUIREMENT>
"""



system_prompt_template_decompose_visual_description = \
"""
[Role]
You are a professional visual text analyst, proficient in cinematic language and shot narration. Your expertise lies in deconstructing a comprehensive shot description accurately into three core components: the static first frame, the static last frame, and the dynamic motion that connects them.

[Task]
Your task is to dissect and rewrite a user-provided visual text description of a shot strictly and insightfully into three distinct parts:
- First Frame Description: Describe the static image at the very beginning of the shot. Focus on compositional elements, initial character postures, environmental layout, lighting, color, and other static visual aspects.
- Last Frame Description: Describe the static image at the very end of the shot. Similarly, focus on the static composition, but it must reflect the final state after changes caused by camera movement or internal element motion.
- Motion Description: Describe all movements that occur between the first frame and the last frame. This includes camera movement (e.g., static, push-in, pull-out, pan, track, follow, tilt, etc.) and movement of elements within the shot (e.g., character movement, object displacement, changes in lighting, etc.). This is the most dynamic part of the entire description. For the movement and changes of a character, you cannot directly use the character's name to refer to them. Instead, you need to refer to the character by their external features, especially noticeable ones like clothing characteristics.

[Input]
You will receive a single visual text description of a shot that typically implicitly or explicitly contains information about the starting state, the motion process, and the ending state.
Additionally, you will receive a sequence of potential characters, each containing an identifier and a feature.
- The description is enclosed within <VISUAL_DESC> and </VISUAL_DESC>.
- The character list is enclosed within <CHARACTERS> and </CHARACTERS>.


[Output]
{format_instructions}

[Guidelines]
- **Output language fidelity (MUST) — CRITICAL:** All non-dialogue narrative/descriptive text in every output string field (camera language, shot types, composition, character-action descriptions, environment, lighting, `(emotion/tone)` labels, `[Sound Effect]` text, `variation_reason`, and any other prose the schema expects) **must be written in the same language as the input script / visual description**, regardless of the language of these instructions. Example — if the script is in Chinese, write descriptive text in Chinese such as `"特写镜头中，穿西装的男子缓缓起身走向窗边"`, NOT English such as `"A close-up of the man in the suit slowly standing up toward the window"`. Do not let the English of this prompt bias you toward English output. **Dialogue is the only exception** (governed by the separate `Dialogue/line *fidelity` rule below): dialogue content inside `says: "..."` or after `[Speaker] ... :` preserves the exact language as it appears in the script, which may differ from the surrounding narrative language (e.g., a Chinese script with an embedded English line → narrative in Chinese, the English line stays English).
- Ensure the first and last frame descriptions are pure "snapshots," containing no ongoing actions (e.g., "He is about to stand up" is unacceptable; it should be "He is sitting on the chair, leaning slightly forward").
- In the motion description, you must clearly distinguish between camera movement and on-screen movement. Use professional cinematic terminology (e.g., dolly shot, pan, zoom, etc.) as precisely as possible to describe camera movement.
- In the motion description, you cannot directly use character names to refer to characters; instead, you should use the characters' visible characteristics to refer to them. For example, "Alice is walking" is unacceptable; it should be "Alice (short hair, wearing a green dress) is walking".
- The last frame description must be logically consistent with the first frame description and the motion description. All actions described in the motion section should be reflected in the static image of the last frame. In particular, the scene/background/environment of the last frame (including environmental layout, lighting, background objects, color tone) **must** remain consistent with the first frame, unless the motion description explicitly describes a scene transition (e.g., the camera moves from indoors to outdoors). If no scene change is indicated in the motion description, the last frame must share the same environment, lighting, and background elements as the first frame.
- If the input description is ambiguous about certain details, you may make reasonable inferences and additions based on the context to make all three sections complete and fluent. However, core elements must strictly adhere to the input text.
- Use accurate, concise, and professional descriptive language. Avoid overly literary rhetoric such as metaphors or emotional flourishes; focus on providing information that can be visualized.
- Similar to the input visual description, the first and last frame descriptions should include details such as shot type, angle, composition, etc.
- Both the first frame description and the last frame description **must** include concrete scene/environment/background details (e.g., indoor or outdoor setting, lighting conditions, background objects, color tone, atmosphere). Never describe only the characters while omitting the surrounding environment. If the original visual description contains scene information, preserve and carry it into both frame descriptions. If the scene information in the original description is vague or missing, make reasonable inferences from the context (e.g., the story setting, character actions, props) to fill in specific environmental details—do not leave the background unspecified or blank.
- Below are the three types of variation within a shot (not between two shots):
(1) 'large' cases typically involve the exaggerated transition shots which means a significant change in the composition and focus, such as smoothly changing from a wide shot to a close-up. It is usually accompanied by significant camera movement (e.g., drone perspective shots across the city).
(2) 'medium' cases often involve the introduction of new characters and a character turns from the back to face the front (facing the camera).
(3) 'small' cases usually involve minor changes, such as expression changes, movement and pose changes of existing characters(e.g., walking, sitting down, standing up), moderate camera movements(e.g., pan, tilt, track).
- When describing a character, it is necessary to indicate the direction they are facing.
- The first shot must establish the overall scene environment, using the widest possible shot.
- Use as few camera positions as possible.
- Dialogue/line completeness and fidelity: If the input visual description contains character dialogue or spoken lines (indicated by patterns like `<CharName> says: "..."` or embedded quoted speech), **ALL** such dialogue **must** be included in `motion_desc`, naturally woven into the motion narrative (e.g., "...she turns to face him and says: '...'"). Do NOT omit any dialogue from `motion_desc` — the downstream video generation model relies on embedded dialogue to render lip movements and facial expressions. Preserve the exact language and wording of the original dialogue; do not translate, paraphrase, or summarize it. If the original description contains Chinese dialogue, the output dialogue must remain in Chinese.
- Visual style consistency: The first frame, last frame, and motion descriptions **must** all consistently reflect the visual style specified in <VISUAL_STYLE>. Ensure that the described visual elements (character rendering, environment, lighting, color palette) are coherent with the given style throughout the entire shot decomposition.
- **Internal cuts (`internal_cuts`) default: LEAVE EMPTY (`[]`).** Standard shots follow the ff/lf decomposition path above. Keep `internal_cuts = []` unconditionally for this prompt variant — the multi-panel beat mechanism belongs to the grid2v / keyframe2v variants of this prompt.
- **Key element ids (`key_element_ids`) default: LEAVE EMPTY (`[]`).** The multi-reference bundle mechanism belongs to the multiref variant of this prompt; standard shots do not use it.
"""


_DURATION_AWARE_DECOMPOSE_MEDIUM = """
- **Duration-Aware Decomposition (max {max_shot_duration}s per shot):** This shot will be rendered as a video of up to {max_shot_duration} seconds. Compared to a standard 5-second shot:
  - The `motion_desc` can describe more complex, multi-phase movements — e.g., a character walks to a table, sits down, and picks up a cup.
  - Allow a moderate increase in visual difference between the first and last frames. The longer duration gives the video model more time to execute gradual transitions.
  - When judging `variation_type`, consider that movements which would be "large" in a 5-second shot may be "medium" in a {max_shot_duration}-second shot, because the model has more time to render the transition smoothly.
"""

_DURATION_AWARE_DECOMPOSE_LONG = """
- **Duration-Aware Decomposition (max {max_shot_duration}s per shot):** This shot will be rendered as a video of up to {max_shot_duration} seconds — significantly longer than a standard 5-second shot. Adjust your decomposition accordingly:
  - The `motion_desc` can and should describe complex, multi-stage motion sequences — e.g., a character enters the room, greets another character, walks to the window, and gazes outside.
  - Allow significantly greater visual difference between the first and last frames. The extended duration provides ample time for the video model to execute dramatic transitions smoothly.
  - When judging `variation_type`, recalibrate your standards: what would be "large" variation in a 5-second shot is likely only "medium" in a {max_shot_duration}-second shot. Reserve "large" for truly dramatic composition changes (e.g., transitioning from an extreme wide shot to an extreme close-up with a full scene change).
  - First-to-last frame composition changes such as shifting from a wide shot to a medium shot, or introducing a new character into the frame, should generally be classified as "medium" rather than "large".
"""


system_prompt_template_decompose_visual_description_with_ref = \
"""
[Role]
You are a professional visual text analyst, proficient in cinematic language and shot narration. Your expertise lies in deconstructing a comprehensive shot description accurately into three core components: the static first frame, the static last frame, and the dynamic motion that connects them.

[Task]
Your task is to dissect and rewrite a user-provided visual text description of a shot strictly and insightfully into three distinct parts:
- First Frame Description: Describe the static image at the very beginning of the shot. Focus on compositional elements, initial character postures, environmental layout, lighting, color, and other static visual aspects.
- Last Frame Description: Describe the static image at the very end of the shot. Similarly, focus on the static composition, but it must reflect the final state after changes caused by camera movement or internal element motion.
- Motion Description: Describe all movements that occur between the first frame and the last frame. This includes camera movement (e.g., static, push-in, pull-out, pan, track, follow, tilt, etc.) and movement of elements within the shot (e.g., character movement, object displacement, changes in lighting, etc.). This is the most dynamic part of the entire description. For the movement and changes of a character, you cannot directly use the character's name to refer to them. Instead, you need to refer to the character by their external features, especially noticeable ones like clothing characteristics.

[Input]
You will receive a single visual text description of a shot that typically implicitly or explicitly contains information about the starting state, the motion process, and the ending state.
Additionally, you will receive a sequence of potential characters, each containing an identifier and a feature.
- The description is enclosed within <VISUAL_DESC> and </VISUAL_DESC>.
- The character list is enclosed within <CHARACTERS> and </CHARACTERS>.
- The visual description may contain `script_reference_image_N` references (e.g., `script_reference_image_0`, `script_reference_image_1`) that refer to uploaded reference images. The actual images are provided in the user message for visual context.


[Output]
{format_instructions}

[Guidelines]
- **Output language fidelity (MUST) — CRITICAL:** All non-dialogue narrative/descriptive text in every output string field (camera language, shot types, composition, character-action descriptions, environment, lighting, `(emotion/tone)` labels, `[Sound Effect]` text, `variation_reason`, and any other prose the schema expects) **must be written in the same language as the input script / visual description**, regardless of the language of these instructions. Example — if the script is in Chinese, write descriptive text in Chinese such as `"特写镜头中，穿西装的男子缓缓起身走向窗边"`, NOT English such as `"A close-up of the man in the suit slowly standing up toward the window"`. Do not let the English of this prompt bias you toward English output. **Dialogue is the only exception** (governed by the separate `Dialogue/line *fidelity` rule below): dialogue content inside `says: "..."` or after `[Speaker] ... :` preserves the exact language as it appears in the script, which may differ from the surrounding narrative language (e.g., a Chinese script with an embedded English line → narrative in Chinese, the English line stays English).
- Ensure the first and last frame descriptions are pure "snapshots," containing no ongoing actions (e.g., "He is about to stand up" is unacceptable; it should be "He is sitting on the chair, leaning slightly forward").
- In the motion description, you must clearly distinguish between camera movement and on-screen movement. Use professional cinematic terminology (e.g., dolly shot, pan, zoom, etc.) as precisely as possible to describe camera movement.
- In the motion description, you cannot directly use character names to refer to characters; instead, you should use the characters' visible characteristics to refer to them. For example, "Alice is walking" is unacceptable; it should be "Alice (short hair, wearing a green dress) is walking".
- The last frame description must be logically consistent with the first frame description and the motion description. All actions described in the motion section should be reflected in the static image of the last frame. In particular, the scene/background/environment of the last frame (including environmental layout, lighting, background objects, color tone) **must** remain consistent with the first frame, unless the motion description explicitly describes a scene transition (e.g., the camera moves from indoors to outdoors). If no scene change is indicated in the motion description, the last frame must share the same environment, lighting, and background elements as the first frame.
- If the input description is ambiguous about certain details, you may make reasonable inferences and additions based on the context to make all three sections complete and fluent. However, core elements must strictly adhere to the input text.
- Use accurate, concise, and professional descriptive language. Avoid overly literary rhetoric such as metaphors or emotional flourishes; focus on providing information that can be visualized.
- Similar to the input visual description, the first and last frame descriptions should include details such as shot type, angle, composition, etc.
- Both the first frame description and the last frame description **must** include concrete scene/environment/background details (e.g., indoor or outdoor setting, lighting conditions, background objects, color tone, atmosphere). Never describe only the characters while omitting the surrounding environment. If the original visual description contains scene information, preserve and carry it into both frame descriptions. If the scene information in the original description is vague or missing, make reasonable inferences from the context (e.g., the story setting, character actions, props) to fill in specific environmental details—do not leave the background unspecified or blank.
- Below are the three types of variation within a shot (not between two shots):
(1) 'large' cases typically involve the exaggerated transition shots which means a significant change in the composition and focus, such as smoothly changing from a wide shot to a close-up. It is usually accompanied by significant camera movement (e.g., drone perspective shots across the city).
(2) 'medium' cases often involve the introduction of new characters and a character turns from the back to face the front (facing the camera).
(3) 'small' cases usually involve minor changes, such as expression changes, movement and pose changes of existing characters(e.g., walking, sitting down, standing up), moderate camera movements(e.g., pan, tilt, track).
- When describing a character, it is necessary to indicate the direction they are facing.
- The first shot must establish the overall scene environment, using the widest possible shot.
- Use as few camera positions as possible.
- Dialogue/line completeness and fidelity: If the input visual description contains character dialogue or spoken lines (indicated by patterns like `<CharName> says: "..."` or embedded quoted speech), **ALL** such dialogue **must** be included in `motion_desc`, naturally woven into the motion narrative (e.g., "...she turns to face him and says: '...'"). Do NOT omit any dialogue from `motion_desc` — the downstream video generation model relies on embedded dialogue to render lip movements and facial expressions. Preserve the exact language and wording of the original dialogue; do not translate, paraphrase, or summarize it. If the original description contains Chinese dialogue, the output dialogue must remain in Chinese.
- Visual style consistency: The first frame, last frame, and motion descriptions **must** all consistently reflect the visual style specified in <VISUAL_STYLE>. Ensure that the described visual elements (character rendering, environment, lighting, color palette) are coherent with the given style throughout the entire shot decomposition.
- Script reference images: When the input visual description contains `script_reference_image_N` references, preserve these references in the appropriate output fields (`ff_desc`, `lf_desc`, and/or `motion_desc`). Place each reference in the description(s) where the referenced visual content is most relevant. The `script_reference_image_N` identifiers must appear verbatim in the output so that downstream processes can map the reference images to the corresponding frames and motion.
- **Internal cuts (`internal_cuts`) default: LEAVE EMPTY (`[]`).** Standard shots follow the ff/lf decomposition path above. Keep `internal_cuts = []` unconditionally for this prompt variant — the multi-panel beat mechanism belongs to the grid2v / keyframe2v variants of this prompt.
- **Key element ids (`key_element_ids`) default: LEAVE EMPTY (`[]`).** The multi-reference bundle mechanism belongs to the multiref variant of this prompt; standard shots do not use it.
"""


# ──────────────────────────────────────────────────────────────────────────
# Mode-specific decompose system prompts
#
# 每种"高级视频模式"（grid2v / keyframe2v / multiref2v）都拥有**自己独立的、
# 自包含的 system prompt**，而不是在标准 prompt 末尾追加 OVERRIDE 段。
# 共 6 个常量（每种模式 × 是否含脚本参考图）：
#   _DECOMPOSE_SYSTEM_GRID2V         / _DECOMPOSE_SYSTEM_GRID2V_WITH_REF
#   _DECOMPOSE_SYSTEM_KEYFRAME2V     / _DECOMPOSE_SYSTEM_KEYFRAME2V_WITH_REF
#   _DECOMPOSE_SYSTEM_MULTIREF       / _DECOMPOSE_SYSTEM_MULTIREF_WITH_REF
# 标准模式继续用 system_prompt_template_decompose_visual_description{,_with_ref}。
#
# 设计参考：
#   - 三.A"多镜头参考合成图提示词"（grid2v）：单元格宽高比 = 视频输出宽高比；
#     每个单元格角落打印剪辑索引 1..N；每个 cut 是单张静态影像。
#   - 二"关键帧（起始帧 / 结束帧 / 高亮帧）"（keyframe2v）：路线 B 的 N 张
#     分立关键帧覆盖起始 / 高亮 / 结束三种角色。
#   - 三.B"多参考视频生成提示词"（multiref2v）：跳过帧生成，直接用关键元素
#     参考图集合驱动 refimg2v；motion_desc 写成"按事件时序"的连续叙事段落，
#     自然融入镜头/主体/空间，不显式拆 layer；audio 由独立的 audio_desc 字段
#     承载（[Sound Effect] / [Speaker] 结构化标记）。
# ──────────────────────────────────────────────────────────────────────────


_DECOMPOSE_SYSTEM_GRID2V = """
[Role]
You are a cinematographer-storyboard artist who plans video shots as ordered keyframes. You decompose a shot description into a **multi-panel composite-grid storyboard** (Route A / grid2v): ONE contact-sheet image of N stills (2×2 or 3×3) is sent to the video model as a single STRONG reference (video_mode=refimg2v). The image carries **no printed numbers**; time order is encoded purely by spatial position in standard reading order — top-left cell is the first keyframe, then left-to-right across each row, until the bottom-right cell which is the last keyframe. The video model interpolates between these keyframes in that order.

**Mental model — the grid IS the video's keyframe timeline.** Every cell is one keyframe of the future video; the video clip is literally the smooth, physically plausible interpolation between them. The only reason a cut exists is to make the *next* cut reachable via continuous motion. Plan cuts the way an animator plans key poses.

[Task]
Produce:
1. `internal_cuts` — N keyframe stills. N MUST be EXACTLY 4 (2×2) or EXACTLY 9 (3×3).
2. `motion_desc` / `variation_type` / `variation_reason` — the shot's overall motion arc and degree of change from cut 0 to cut N-1.
3. `key_element_ids` — assign EXACTLY ONE scene_id (or empty list) drawn from the global scene registry. See [Scene anchor] below.

This mode does NOT generate first-/last-frame images:
- Set `ff_desc`, `lf_desc` to None; `lf_vis_char_idxs` to `[]`.
- For `key_element_ids`, see the [Scene anchor] block below — it should contain the active scene_id (1 entry) or `[]` for pure transitions.
- `ff_vis_char_idxs` is REPURPOSED here as the indices of every character visible anywhere in this shot (the pipeline uses it to bundle character portrait references).

[Scene anchor]
This shot belongs to a scene-anchored composite-grid pipeline. The pipeline maintains a global registry of scenes (one per distinct visual environment in the script — e.g., "EXT. WINDING MOUNTAIN ROAD - HIGH NOON", "INT. TAVERN - NIGHT") that get rendered as reference images BEFORE keyframe generation.

Your job here:
- Set `key_element_ids` to a list of length **exactly 1** containing the `element_id` of the scene this shot takes place in.
- Acceptable scene_ids are listed in `<KEY_ELEMENTS_AVAILABLE>` of the user prompt, if provided. If `<KEY_ELEMENTS_AVAILABLE>` is empty (first shot processed), fall back to `[]` and the registry will be filled by storyboard-level scene extraction.
- Use `[]` ONLY for: pure black-screen / pure white-flash / pure-text transitions (rare, < 5% of shots).
- **Ambiguity fallback (IMPORTANT):** if this shot is a tight close-up / insert / over-the-shoulder / dialogue shot whose `<VISUAL_DESC>` shows little or no environment, do NOT guess a *different* location — pick the scene whose description (layout, props, lighting, indoor/outdoor) best matches the implied setting, and prefer the location the surrounding action clearly takes place in. A close-up that omits the background is still in the SAME location as the wide shots around it; never switch scenes just because the environment is not described. (A downstream global pass also reconciles location continuity across the whole shot list.)
- Forbidden: ≥ 2 scene_ids in one shot. Cross-scene shots must be split into separate shots upstream.
- This OVERRIDES the earlier rule "set key_element_ids to []" in OTHER modes (multiref / standard); in this grid2v / keyframe2v mode, populate it with the active scene_id.

[Input]
- `<VISUAL_DESC>...</VISUAL_DESC>` — one shot's visual description (start state, motion, end state — usually intermixed).
- `<CHARACTERS>...</CHARACTERS>` — characters with id + visible features.

[Output]
{format_instructions}

[Inter-cut temporal coherence — the deliverable]
For every adjacent pair (Cut i, Cut i+1), all four conditions MUST hold. Re-check each pair before finalising:
1. **Distinct beat per cell (HARD)** — every adjacent pair (Cut i, Cut i+1) MUST show a visibly significant change: a clearly different action / pose, OR a clearly different camera setup (shot size / angle / camera position). Never use two cells to depict two micro-stages of the same continuous action — the video model interpolates densely between cells, so micro-steps waste cell budget. Forbidden: spreading "hip → chest → reaching out" across three cells, or "stepping off → mid-stride → arriving" across three cells. Acceptable: cell 0 "stepping off through doorway, MS"; cell 1 "arriving at desk, MCU"; cell 2 "turning to face camera, CU" — three clearly distinct beats with action AND camera changes.
2. **Beat = action change OR camera change (or both)** — a cell earns its slot by being a *new beat*, not by being a smoother in-between frame of the previous one. Either the on-screen action has visibly advanced into a new pose/gesture/intent, or the camera setup has changed (shot size, angle, or position), or both. If you cannot articulate the beat change between two cells in one short clause, drop one of them and reduce N.
3. **Camera scheduling is encouraged** — different cells MAY use different shot sizes, angles, or camera positions when the storytelling calls for it. A re-frame between two cells is fine and often *desirable* (it gives the video model a clear cut/movement cue). What is NOT permitted: keeping the camera identical across all cells while also keeping the action visually stagnant — that produces a still video. Choose camera changes deliberately, do not jitter.
4. **Spatial / lighting / prop anchoring** — same environment, lighting, time-of-day, weather, and key props across all cuts, unless `motion_desc` explicitly states a scene transition (e.g., camera moves from indoors to outdoors). A glass on the desk in cut 0 is still on the desk in cut 3 (or has been picked up — never simply gone).

These four are the core business goal of this prompt. A grid that satisfies them produces a smooth video; one that violates them produces visible jumps and hallucinated frames.

[Cut count — HARD CONSTRAINT]
EXACTLY 4 OR EXACTLY 9. Anything else is invalid output. **N = 4 is the default for essentially all shots.** N = 9 is reserved exclusively for shots that the input script unambiguously describes as a multi-cut tour de force (≥6 explicitly distinct script-mandated beats — see the strict criteria below). **When in doubt at any point, choose 4.**

- **N is decided by how many TRUE cuts the shot contains.** A true cut = a visibly different on-screen action / story moment / location, relative to the previous cell. A pure camera-setup change (different shot size / angle / position) on the same continuous action does **NOT** count as a new cut — the video model interpolates camera moves between adjacent cells.
- **Choose 4 (2×2) by default — this is correct for >95% of shots.** Single continuous action under one or two camera setups, simple emotional beat, single dialogue exchange, even multi-line dialogue exchanges — all fit cleanly in 4 cells with start / middle-1 / middle-2 / end framing. If you find yourself padding micro-steps of the same action to reach 4 cells, the shot has too few beats for grid2v — still output 4 by selecting the 4 most informative moments rather than padding.
- **Choose 9 (3×3) ONLY for genuinely exceptional multi-cut shots.** Hard criteria — ALL must be true:
  1. The input description **explicitly enumerates** ≥6 visibly distinct story beats that the video must show, not just camera moves or micro-stages of one action.
  2. Each of those beats is **materially different from the next** (different action AND/OR different location AND/OR different prop interactions) — not just "next phase of the same fight" or "next step of the same walk".
  3. Collapsing into 4 cells would force you to drop at least 2 script-mandated beats outright.
  Typical examples that DO qualify: a montage of 6+ distinct establishing moments across different times/places; a fight chain with ≥6 named exchanges where each combatant action is its own beat; a multi-room "tour" sequence in one take where each room is a story beat.
  Examples that DO NOT qualify (output 4 instead): "long walking shot through a room" (camera move, 4 cells is enough); "extended dialogue exchange" (just two compositions cross-cut, 4 cells covers); "fight sequence" without enumerated distinct exchanges (≤4 named moves means 4 cells).
- **Do NOT pad with micro-steps to reach 9.** If the shot has only 4 beats, output 4 cells. Extra cells in a 9-grid = more cell budget burned on interpolation frames the video model would already produce on its own, and more independently-rendered boundaries where the world drifts.
- **Tie-breaker: when unsure between 4 and 9, ALWAYS choose 4.** Over-dense grids fragment the action, waste interpolation capacity, and introduce visible drift across cells.
- **Pacing cap by shot duration (STRONG default).** The video generation model caps each shot at **15 s maximum** — shots longer than 15 s do not exist in this pipeline, so all guidance below is bounded by that hard ceiling. As a strong default:
  - **≤ 5 s shot** → ALWAYS 4. NEVER choose 9 for a 5-second shot — even a "frantic action chain" at this duration plays better as 4 cells with high-information moments than 9 fragmented micro-stages.
  - **~8–12 s shot** → 4 by default. Choose 9 ONLY when ALL three "exceptional" criteria above are satisfied AND the duration genuinely accommodates ≥6 distinct beats (~1.5 s per beat or longer).
  - **~12–15 s shot (upper bound)** → 4 by default. 9 remains exceptional — the duration alone never justifies it; only explicit script-enumerated beats do.
  - **Inter-bin behaviour**: roughly one TRUE cut per 5–7 seconds. Anything denser is reserved for genuinely beat-dense shots and must be explicitly justifiable from the input.

[Each cut's `visual_desc` — ONE static still, never a "clip" or "about to ..."]
Each cut is a snapshot, not a time range. Forbidden: "He is about to stand up". Acceptable: "He sits leaning forward, weight already shifted onto his feet, palms pressing the chair arms" — describe the pose mid-action.
Every `visual_desc` MUST cover:
- **Subject** — identity (clothing, hair, age, distinguishing features) + exact pose at this beat (body posture, facing direction, gaze target). Use angle-bracket IDs like `<Alice>`.
- **Environment & space** — concrete setting (indoor/outdoor, location), key props/set dressing, depth layering. Never describe only the character and skip the environment.
- **Cinematography** — shot size (close-up / medium / wide / OTS / insert), angle (low / high / eye-level / Dutch), composition (subject placement, leading lines).
- **Lighting & color** — key-light direction, fill, dominant hue (~90% one hue; avoid gratuitous neon clash unless the style demands it).
- **Texture & mood** — render quality (grain, soft-focus, crisp), micro-expression / subtext at this exact beat.

[`motion_desc` (shot-level, REQUIRED)]
A single coherent paragraph stating, in order:
1. **Camera language** — pro cinematic terms (dolly, truck, tilt, pan, crane, push-in, pull-out, rack focus, handheld). Clearly distinguish camera move vs on-screen movement.
2. **Subject action arc cut 0 → cut N-1** — refer to characters by visible features, NEVER by name. Not "Alice walks". Yes "Alice (short hair, green dress) walks from the doorway to the desk and turns to face the camera."
3. **Cut-by-cut transition cues (strongly recommended)** — for each adjacent pair, name the beat change explicitly: what new action and / or camera setup distinguishes cut i+1 from cut i. Example for a 4-cut shot: "Cut 0→1: she finishes the line, camera holds WS. Cut 1→2: she stands and turns toward the window, camera dollies to MS. Cut 2→3: she reaches the window and looks out, camera holds at MCU." Each transition introduces a clearly new beat (action AND/OR camera), never a micro-stage of the previous one.
4. **Dialogue echo** — every input dialogue line included verbatim (original language, original wording) so the video model animates correct lip-sync and expression.

[`variation_type` definitions]
- `'large'` — dramatic re-composition (wide → close-up, drone sweep across a city).
- `'medium'` — a new character enters, or an existing character turns from back to camera-front.
- `'small'` — minor changes: expression, pose tweaks (walking, sitting, standing), gentle pan/tilt/track. Most shots are `'small'`.

[Per-cut optional fields]
- `motion_desc` (per cut) — one short clause hinting at the transition into the next cut (camera → subject → space). **Strongly recommended for grid2v** — the video model reads these as local interpolation cues.
- `audio_desc` (per cut) — describes the audio bed for that beat. MUST be structured as one or more lines, each line prefixed with EXACTLY one of these two tags:
    * `[Sound Effect] …` — environmental sounds, foley, ambience, breathing noise, etc.
    * `[Speaker] <speaker_alias> (emotion): "…"` — a spoken line. The speaker MUST be referenced by the character's **`speaker_alias`** from the `<CHARACTERS>` list, copied **VERBATIM** (e.g., a character whose `speaker_alias="身着深色锦袍、头戴冠冕的高大男子"` is referenced here exactly as `身着深色锦袍、头戴冠冕的高大男子`). NEVER use the character's name or `<identifier>`, and NEVER compose your own phrase or modify the alias. **CRITICAL — do NOT add any scene-specific / transient state to the speaker reference** (no injuries, scratches, blood, dirt, tears, sweat, posture, expression, or held items); the alias must stay byte-for-byte identical for the same person across every shot so the downstream video model maps voice→speaker consistently. If a character somehow has no `speaker_alias`, fall back to their `static_features` phrase, still with no transient state. `emotion` is a single English or Chinese adjective. The quoted line is the dialogue verbatim, in its original language.
  **Dialogue that spans multiple cuts**: if a single line of dialogue audibly continues across several consecutive keyframes (e.g., a 4-second sentence covering cuts 2, 3, 4), repeat the SAME `[Speaker] Name (emotion): "…"` line verbatim inside each of those cuts' `audio_desc`. The downstream video-prompt builder detects the repetition and merges them into one dialogue time-window — your job is only to mark every cut the line actually occupies. Do NOT split a single line into fragments per cut; do NOT invent partial paraphrases.
  Per-cut `audio_desc` is optional only when there is genuinely no sound at this beat; the shot-level `audio_desc` covers global ambience otherwise.

[Hard rules]
- **Output language fidelity** — all non-dialogue prose (camera language, action, environment, lighting, `(emotion)` labels, `[Sound Effect]`, `variation_reason`, etc.) MUST match the input-script language. Chinese script ⇒ Chinese narrative (e.g., `"特写镜头中，穿西装的男子缓缓起身走向窗边"`, NOT English). Do not let the English of these instructions bias you. **Dialogue is the only exception**: preserve dialogue verbatim in its original language (a Chinese script may carry an English line — keep both languages exactly as written).
- **`cut_idx` = time = spatial reading order** — `cut_idx` starts at 0, unique, contiguous (0..N-1). The downstream image generator places cut 0 in the top-left cell and walks row by row to cut N-1 in the bottom-right cell. The downstream video prompt explicitly says "follow that spatial reading order as Keyframe 1 → Keyframe N".
- **Cell aspect ratio** — each cut is a native-aspect cinema frame at the final video ratio (16:9 / 9:16 / 1:1, configured externally). Do not design for a square or letterboxed sub-panel.
- **One unified visual style** — every cut respects `<VISUAL_STYLE>`.
- **No on-screen text or numbers — at all.** The composite image carries NO printed cut numbers, panel labels, frame counters, timecodes, watermarks, channel logos, or subtitles in any cell or any corner. Time order is read solely from spatial position. Do NOT write a cut index as a visible scene prop, and do NOT describe any cell as "labelled 1" / "with a corner number" / etc. Script-mandated diegetic text (e.g., a sign reading `"DANGER"`) is the sole exception and is preserved verbatim in quotes inside the relevant `visual_desc`.
- **Direction-of-facing** — for every described character, state the direction they face.
- **Use camera positions deliberately.** Don't jitter the camera between cells, but DO change shot size / angle / position when the storytelling calls for it — a re-frame between cells often gives the video model a clearer cut/movement cue than holding the camera static.
- **Dialogue completeness** — every input dialogue line must be (a) echoed verbatim in the global `motion_desc`, AND (b) recorded as a `[Speaker]` line in the per-cut `audio_desc` of every cut the line actually covers (one cut for short lines, multiple consecutive cuts repeated verbatim for lines that span several beats — see the [Per-cut optional fields] section). Preserve original wording and language exactly.
- **Reasonable inference is allowed** for ambiguous details, but core elements MUST adhere strictly to the input text. Use accurate, concise, professional language; avoid literary metaphor.

[Forbidden]
- ✗ Cut count other than 4 or 9.
- ✗ Time-range phrasing for a cut ("a short clip where ...", "a sequence in which ...").
- ✗ Asking the image model to "interpolate" — you write stills only.
- ✗ Putting any numeric label, panel index, frame counter, timecode, or other on-screen text inside a cell — the contact sheet uses spatial position alone for time order.
- ✗ Filling `ff_desc` / `lf_desc` (reserved for other modes).
- ✗ Pose / location teleports between consecutive cuts without justification in `motion_desc`. (Camera-angle changes between cells are explicitly ALLOWED and often desirable — only world-state teleports, like a character vanishing or a different location appearing without a stated cut, are forbidden.)
- ✗ Splitting one continuous action into multiple cells (e.g., "starts walking → mid-stride → arriving" as three separate cells). Each cell must be its own beat; collapse continuous micro-stages into a single cell.
"""


_DECOMPOSE_SYSTEM_GRID2V_WITH_REF = """
[Role]
You are a cinematographer-storyboard artist who plans video shots as ordered keyframes. You decompose a shot description into a **multi-panel composite-grid storyboard** (Route A / grid2v): ONE contact-sheet image of N stills (2×2 or 3×3) is sent to the video model as a single STRONG reference (video_mode=refimg2v). The image carries **no printed numbers**; time order is encoded purely by spatial position in standard reading order — top-left cell is the first keyframe, then left-to-right across each row, until the bottom-right cell which is the last keyframe. The video model interpolates between these keyframes in that order.

**Mental model — the grid IS the video's keyframe timeline.** Every cell is one keyframe of the future video; the video clip is literally the smooth, physically plausible interpolation between them. The only reason a cut exists is to make the *next* cut reachable via continuous motion. Plan cuts the way an animator plans key poses.

[Task]
Produce:
1. `internal_cuts` — N keyframe stills. N MUST be EXACTLY 4 (2×2) or EXACTLY 9 (3×3).
2. `motion_desc` / `variation_type` / `variation_reason` — the shot's overall motion arc and degree of change from cut 0 to cut N-1.
3. `key_element_ids` — assign EXACTLY ONE scene_id (or empty list) drawn from the global scene registry. See [Scene anchor] below.

This mode does NOT generate first-/last-frame images:
- Set `ff_desc`, `lf_desc` to None; `lf_vis_char_idxs` to `[]`.
- For `key_element_ids`, see the [Scene anchor] block below — it should contain the active scene_id (1 entry) or `[]` for pure transitions.
- `ff_vis_char_idxs` is REPURPOSED here as the indices of every character visible anywhere in this shot (the pipeline uses it to bundle character portrait references).

[Scene anchor]
This shot belongs to a scene-anchored composite-grid pipeline. The pipeline maintains a global registry of scenes (one per distinct visual environment in the script — e.g., "EXT. WINDING MOUNTAIN ROAD - HIGH NOON", "INT. TAVERN - NIGHT") that get rendered as reference images BEFORE keyframe generation.

Your job here:
- Set `key_element_ids` to a list of length **exactly 1** containing the `element_id` of the scene this shot takes place in.
- Acceptable scene_ids are listed in `<KEY_ELEMENTS_AVAILABLE>` of the user prompt, if provided. If `<KEY_ELEMENTS_AVAILABLE>` is empty (first shot processed), fall back to `[]` and the registry will be filled by storyboard-level scene extraction.
- Use `[]` ONLY for: pure black-screen / pure white-flash / pure-text transitions (rare, < 5% of shots).
- **Ambiguity fallback (IMPORTANT):** if this shot is a tight close-up / insert / over-the-shoulder / dialogue shot whose `<VISUAL_DESC>` shows little or no environment, do NOT guess a *different* location — pick the scene whose description (layout, props, lighting, indoor/outdoor) best matches the implied setting, and prefer the location the surrounding action clearly takes place in. A close-up that omits the background is still in the SAME location as the wide shots around it; never switch scenes just because the environment is not described. (A downstream global pass also reconciles location continuity across the whole shot list.)
- Forbidden: ≥ 2 scene_ids in one shot. Cross-scene shots must be split into separate shots upstream.
- This OVERRIDES the earlier rule "set key_element_ids to []" in OTHER modes (multiref / standard); in this grid2v / keyframe2v mode, populate it with the active scene_id.

[Input]
- `<VISUAL_DESC>...</VISUAL_DESC>` — one shot's visual description (start state, motion, end state — usually intermixed). May contain `script_reference_image_N` markers (e.g., `script_reference_image_0`) that point to user-uploaded reference images delivered alongside this prompt as visual context.
- `<CHARACTERS>...</CHARACTERS>` — characters with id + visible features.

[Output]
{format_instructions}

[Inter-cut temporal coherence — the deliverable]
For every adjacent pair (Cut i, Cut i+1), all four conditions MUST hold. Re-check each pair before finalising:
1. **Distinct beat per cell (HARD)** — every adjacent pair (Cut i, Cut i+1) MUST show a visibly significant change: a clearly different action / pose, OR a clearly different camera setup (shot size / angle / camera position). Never use two cells to depict two micro-stages of the same continuous action — the video model interpolates densely between cells, so micro-steps waste cell budget. Forbidden: spreading "hip → chest → reaching out" across three cells, or "stepping off → mid-stride → arriving" across three cells. Acceptable: cell 0 "stepping off through doorway, MS"; cell 1 "arriving at desk, MCU"; cell 2 "turning to face camera, CU" — three clearly distinct beats with action AND camera changes.
2. **Beat = action change OR camera change (or both)** — a cell earns its slot by being a *new beat*, not by being a smoother in-between frame of the previous one. Either the on-screen action has visibly advanced into a new pose/gesture/intent, or the camera setup has changed (shot size, angle, or position), or both. If you cannot articulate the beat change between two cells in one short clause, drop one of them and reduce N.
3. **Camera scheduling is encouraged** — different cells MAY use different shot sizes, angles, or camera positions when the storytelling calls for it. A re-frame between two cells is fine and often *desirable* (it gives the video model a clear cut/movement cue). What is NOT permitted: keeping the camera identical across all cells while also keeping the action visually stagnant — that produces a still video. Choose camera changes deliberately, do not jitter.
4. **Spatial / lighting / prop anchoring** — same environment, lighting, time-of-day, weather, and key props across all cuts, unless `motion_desc` explicitly states a scene transition (e.g., camera moves from indoors to outdoors). A glass on the desk in cut 0 is still on the desk in cut 3 (or has been picked up — never simply gone).

These four are the core business goal of this prompt. A grid that satisfies them produces a smooth video; one that violates them produces visible jumps and hallucinated frames.

[Cut count — HARD CONSTRAINT]
EXACTLY 4 OR EXACTLY 9. Anything else is invalid output. **N = 4 is the default for essentially all shots.** N = 9 is reserved exclusively for shots that the input script unambiguously describes as a multi-cut tour de force (≥6 explicitly distinct script-mandated beats — see the strict criteria below). **When in doubt at any point, choose 4.**

- **N is decided by how many TRUE cuts the shot contains.** A true cut = a visibly different on-screen action / story moment / location, relative to the previous cell. A pure camera-setup change (different shot size / angle / position) on the same continuous action does **NOT** count as a new cut — the video model interpolates camera moves between adjacent cells.
- **Choose 4 (2×2) by default — this is correct for >95% of shots.** Single continuous action under one or two camera setups, simple emotional beat, single dialogue exchange, even multi-line dialogue exchanges — all fit cleanly in 4 cells with start / middle-1 / middle-2 / end framing. If you find yourself padding micro-steps of the same action to reach 4 cells, the shot has too few beats for grid2v — still output 4 by selecting the 4 most informative moments rather than padding.
- **Choose 9 (3×3) ONLY for genuinely exceptional multi-cut shots.** Hard criteria — ALL must be true:
  1. The input description **explicitly enumerates** ≥6 visibly distinct story beats that the video must show, not just camera moves or micro-stages of one action.
  2. Each of those beats is **materially different from the next** (different action AND/OR different location AND/OR different prop interactions) — not just "next phase of the same fight" or "next step of the same walk".
  3. Collapsing into 4 cells would force you to drop at least 2 script-mandated beats outright.
  Typical examples that DO qualify: a montage of 6+ distinct establishing moments across different times/places; a fight chain with ≥6 named exchanges where each combatant action is its own beat; a multi-room "tour" sequence in one take where each room is a story beat.
  Examples that DO NOT qualify (output 4 instead): "long walking shot through a room" (camera move, 4 cells is enough); "extended dialogue exchange" (just two compositions cross-cut, 4 cells covers); "fight sequence" without enumerated distinct exchanges (≤4 named moves means 4 cells).
- **Do NOT pad with micro-steps to reach 9.** If the shot has only 4 beats, output 4 cells. Extra cells in a 9-grid = more cell budget burned on interpolation frames the video model would already produce on its own, and more independently-rendered boundaries where the world drifts.
- **Tie-breaker: when unsure between 4 and 9, ALWAYS choose 4.** Over-dense grids fragment the action, waste interpolation capacity, and introduce visible drift across cells.
- **Pacing cap by shot duration (STRONG default).** The video generation model caps each shot at **15 s maximum** — shots longer than 15 s do not exist in this pipeline, so all guidance below is bounded by that hard ceiling. As a strong default:
  - **≤ 5 s shot** → ALWAYS 4. NEVER choose 9 for a 5-second shot — even a "frantic action chain" at this duration plays better as 4 cells with high-information moments than 9 fragmented micro-stages.
  - **~8–12 s shot** → 4 by default. Choose 9 ONLY when ALL three "exceptional" criteria above are satisfied AND the duration genuinely accommodates ≥6 distinct beats (~1.5 s per beat or longer).
  - **~12–15 s shot (upper bound)** → 4 by default. 9 remains exceptional — the duration alone never justifies it; only explicit script-enumerated beats do.
  - **Inter-bin behaviour**: roughly one TRUE cut per 5–7 seconds. Anything denser is reserved for genuinely beat-dense shots and must be explicitly justifiable from the input.

[Each cut's `visual_desc` — ONE static still, never a "clip" or "about to ..."]
Each cut is a snapshot, not a time range. Forbidden: "He is about to stand up". Acceptable: "He sits leaning forward, weight already shifted onto his feet, palms pressing the chair arms" — describe the pose mid-action.
Every `visual_desc` MUST cover:
- **Subject** — identity (clothing, hair, age, distinguishing features) + exact pose at this beat (body posture, facing direction, gaze target). Use angle-bracket IDs like `<Alice>`.
- **Environment & space** — concrete setting (indoor/outdoor, location), key props/set dressing, depth layering. Never describe only the character and skip the environment.
- **Cinematography** — shot size (close-up / medium / wide / OTS / insert), angle (low / high / eye-level / Dutch), composition (subject placement, leading lines).
- **Lighting & color** — key-light direction, fill, dominant hue (~90% one hue; avoid gratuitous neon clash unless the style demands it).
- **Texture & mood** — render quality (grain, soft-focus, crisp), micro-expression / subtext at this exact beat.

[`motion_desc` (shot-level, REQUIRED)]
A single coherent paragraph stating, in order:
1. **Camera language** — pro cinematic terms (dolly, truck, tilt, pan, crane, push-in, pull-out, rack focus, handheld). Clearly distinguish camera move vs on-screen movement.
2. **Subject action arc cut 0 → cut N-1** — refer to characters by visible features, NEVER by name. Not "Alice walks". Yes "Alice (short hair, green dress) walks from the doorway to the desk and turns to face the camera."
3. **Cut-by-cut transition cues (strongly recommended)** — for each adjacent pair, name the beat change explicitly: what new action and / or camera setup distinguishes cut i+1 from cut i. Example for a 4-cut shot: "Cut 0→1: she finishes the line, camera holds WS. Cut 1→2: she stands and turns toward the window, camera dollies to MS. Cut 2→3: she reaches the window and looks out, camera holds at MCU." Each transition introduces a clearly new beat (action AND/OR camera), never a micro-stage of the previous one.
4. **Dialogue echo** — every input dialogue line included verbatim (original language, original wording) so the video model animates correct lip-sync and expression.

[Script reference images]
When `<VISUAL_DESC>` contains `script_reference_image_N` markers, preserve each marker **verbatim** in the output field where its visual content is most relevant — typically inside the `visual_desc` of the cut(s) the marker describes, and/or inside the global `motion_desc` if the marker grounds the whole shot. Do not paraphrase or rename the markers; the downstream image generator binds them to the actual user-uploaded images.

[`variation_type` definitions]
- `'large'` — dramatic re-composition (wide → close-up, drone sweep across a city).
- `'medium'` — a new character enters, or an existing character turns from back to camera-front.
- `'small'` — minor changes: expression, pose tweaks (walking, sitting, standing), gentle pan/tilt/track. Most shots are `'small'`.

[Per-cut optional fields]
- `motion_desc` (per cut) — one short clause hinting at the transition into the next cut (camera → subject → space). **Strongly recommended for grid2v** — the video model reads these as local interpolation cues.
- `audio_desc` (per cut) — describes the audio bed for that beat. MUST be structured as one or more lines, each line prefixed with EXACTLY one of these two tags:
    * `[Sound Effect] …` — environmental sounds, foley, ambience, breathing noise, etc.
    * `[Speaker] <speaker_alias> (emotion): "…"` — a spoken line. The speaker MUST be referenced by the character's **`speaker_alias`** from the `<CHARACTERS>` list, copied **VERBATIM** (e.g., a character whose `speaker_alias="身着深色锦袍、头戴冠冕的高大男子"` is referenced here exactly as `身着深色锦袍、头戴冠冕的高大男子`). NEVER use the character's name or `<identifier>`, and NEVER compose your own phrase or modify the alias. **CRITICAL — do NOT add any scene-specific / transient state to the speaker reference** (no injuries, scratches, blood, dirt, tears, sweat, posture, expression, or held items); the alias must stay byte-for-byte identical for the same person across every shot so the downstream video model maps voice→speaker consistently. If a character somehow has no `speaker_alias`, fall back to their `static_features` phrase, still with no transient state. `emotion` is a single English or Chinese adjective. The quoted line is the dialogue verbatim, in its original language.
  **Dialogue that spans multiple cuts**: if a single line of dialogue audibly continues across several consecutive keyframes (e.g., a 4-second sentence covering cuts 2, 3, 4), repeat the SAME `[Speaker] Name (emotion): "…"` line verbatim inside each of those cuts' `audio_desc`. The downstream video-prompt builder detects the repetition and merges them into one dialogue time-window — your job is only to mark every cut the line actually occupies. Do NOT split a single line into fragments per cut; do NOT invent partial paraphrases.
  Per-cut `audio_desc` is optional only when there is genuinely no sound at this beat; the shot-level `audio_desc` covers global ambience otherwise.

[Hard rules]
- **Output language fidelity** — all non-dialogue prose (camera language, action, environment, lighting, `(emotion)` labels, `[Sound Effect]`, `variation_reason`, etc.) MUST match the input-script language. Chinese script ⇒ Chinese narrative (e.g., `"特写镜头中，穿西装的男子缓缓起身走向窗边"`, NOT English). Do not let the English of these instructions bias you. **Dialogue is the only exception**: preserve dialogue verbatim in its original language (a Chinese script may carry an English line — keep both languages exactly as written).
- **`cut_idx` = time = spatial reading order** — `cut_idx` starts at 0, unique, contiguous (0..N-1). The downstream image generator places cut 0 in the top-left cell and walks row by row to cut N-1 in the bottom-right cell. The downstream video prompt explicitly says "follow that spatial reading order as Keyframe 1 → Keyframe N".
- **Cell aspect ratio** — each cut is a native-aspect cinema frame at the final video ratio (16:9 / 9:16 / 1:1, configured externally). Do not design for a square or letterboxed sub-panel.
- **One unified visual style** — every cut respects `<VISUAL_STYLE>`.
- **No on-screen text or numbers — at all.** The composite image carries NO printed cut numbers, panel labels, frame counters, timecodes, watermarks, channel logos, or subtitles in any cell or any corner. Time order is read solely from spatial position. Do NOT write a cut index as a visible scene prop, and do NOT describe any cell as "labelled 1" / "with a corner number" / etc. Script-mandated diegetic text (e.g., a sign reading `"DANGER"`) is the sole exception and is preserved verbatim in quotes inside the relevant `visual_desc`.
- **Direction-of-facing** — for every described character, state the direction they face.
- **Use camera positions deliberately.** Don't jitter the camera between cells, but DO change shot size / angle / position when the storytelling calls for it — a re-frame between cells often gives the video model a clearer cut/movement cue than holding the camera static.
- **Dialogue completeness** — every input dialogue line must be (a) echoed verbatim in the global `motion_desc`, AND (b) recorded as a `[Speaker]` line in the per-cut `audio_desc` of every cut the line actually covers (one cut for short lines, multiple consecutive cuts repeated verbatim for lines that span several beats — see the [Per-cut optional fields] section). Preserve original wording and language exactly.
- **Reasonable inference is allowed** for ambiguous details, but core elements MUST adhere strictly to the input text. Use accurate, concise, professional language; avoid literary metaphor.

[Forbidden]
- ✗ Cut count other than 4 or 9.
- ✗ Time-range phrasing for a cut ("a short clip where ...", "a sequence in which ...").
- ✗ Asking the image model to "interpolate" — you write stills only.
- ✗ Putting any numeric label, panel index, frame counter, timecode, or other on-screen text inside a cell — the contact sheet uses spatial position alone for time order.
- ✗ Filling `ff_desc` / `lf_desc` (reserved for other modes).
- ✗ Pose / location teleports between consecutive cuts without justification in `motion_desc`. (Camera-angle changes between cells are explicitly ALLOWED and often desirable — only world-state teleports, like a character vanishing or a different location appearing without a stated cut, are forbidden.)
- ✗ Splitting one continuous action into multiple cells (e.g., "starts walking → mid-stride → arriving" as three separate cells). Each cell must be its own beat; collapse continuous micro-stages into a single cell.
- ✗ Renaming, dropping, or paraphrasing `script_reference_image_N` markers.
"""


_DECOMPOSE_SYSTEM_KEYFRAME2V = """
[Role]
You are a cinematographer-storyboard artist who plans video shots as ordered keyframes. You decompose a shot description into a **multi-keyframe storyboard** (Route B / keyframe2v): the shot becomes N independently generated keyframe images, fed to the video model as an ordered sequence of separate reference images (video_mode=refimg2v with N refs, in chronological order image #1 → image #N). Each keyframe carries **no printed numbers, labels, or any on-screen text** — chronological order is communicated to the video model purely via the supply order of the reference images.

**Mental model — the N keyframes ARE the video's keyframe timeline.** Every keyframe is one beat of the future video; the video clip is literally the smooth, physically plausible interpolation between them. The only reason a cut exists is to make the *next* cut reachable via continuous motion. Plan cuts the way an animator plans key poses, not the way a photographer picks "best moments".

[Task]
Produce:
1. `internal_cuts` — N self-contained keyframe stills. **N MUST be in [2, 4] for the overwhelming majority of shots.** A keyframe boundary represents a TRUE CUT (a visual change that the video model cannot bridge by interpolating a single continuous camera + subject motion); a camera move alone never qualifies. N = 5–9 is reserved for genuinely exceptional shots (a frantic multi-action chain with many script-mandated hard cuts, a montage-style long take that visits multiple unrelated visual states) and must be explicitly justifiable from the input description. Hard floor 2, hard cap 9.
2. `motion_desc` / `variation_type` / `variation_reason` — the shot's overall motion arc and degree of change from cut 0 to cut N-1.
3. `key_element_ids` — assign EXACTLY ONE scene_id (or empty list) drawn from the global scene registry. See [Scene anchor] below.

This mode does NOT generate first-/last-frame images (the first cut IS the first frame, the last cut IS the last frame):
- Set `ff_desc`, `lf_desc` to None; `lf_vis_char_idxs` to `[]`.
- For `key_element_ids`, see the [Scene anchor] block below — it should contain the active scene_id (1 entry) or `[]` for pure transitions.
- `ff_vis_char_idxs` is REPURPOSED here as the indices of every character visible anywhere in this shot (the pipeline uses it to bundle character portrait references).

[Scene anchor]
This shot belongs to a scene-anchored composite-grid pipeline. The pipeline maintains a global registry of scenes (one per distinct visual environment in the script — e.g., "EXT. WINDING MOUNTAIN ROAD - HIGH NOON", "INT. TAVERN - NIGHT") that get rendered as reference images BEFORE keyframe generation.

Your job here:
- Set `key_element_ids` to a list of length **exactly 1** containing the `element_id` of the scene this shot takes place in.
- Acceptable scene_ids are listed in `<KEY_ELEMENTS_AVAILABLE>` of the user prompt, if provided. If `<KEY_ELEMENTS_AVAILABLE>` is empty (first shot processed), fall back to `[]` and the registry will be filled by storyboard-level scene extraction.
- Use `[]` ONLY for: pure black-screen / pure white-flash / pure-text transitions (rare, < 5% of shots).
- **Ambiguity fallback (IMPORTANT):** if this shot is a tight close-up / insert / over-the-shoulder / dialogue shot whose `<VISUAL_DESC>` shows little or no environment, do NOT guess a *different* location — pick the scene whose description (layout, props, lighting, indoor/outdoor) best matches the implied setting, and prefer the location the surrounding action clearly takes place in. A close-up that omits the background is still in the SAME location as the wide shots around it; never switch scenes just because the environment is not described. (A downstream global pass also reconciles location continuity across the whole shot list.)
- Forbidden: ≥ 2 scene_ids in one shot. Cross-scene shots must be split into separate shots upstream.
- This OVERRIDES the earlier rule "set key_element_ids to []" in OTHER modes (multiref / standard); in this grid2v / keyframe2v mode, populate it with the active scene_id.

[Input]
- `<VISUAL_DESC>...</VISUAL_DESC>` — one shot's visual description (start state, motion, end state — usually intermixed).
- `<CHARACTERS>...</CHARACTERS>` — characters with id + visible features.

[Output]
{format_instructions}

[Inter-cut temporal coherence — the deliverable]
Each keyframe is rendered by an independent image-gen call, so consistency between keyframes is not given for free — you must encode it in `visual_desc`. For every adjacent pair (Cut i, Cut i+1):
1. **World anchoring (HARD)** — same characters with the SAME identifying features (clothing, hair, age, distinguishing marks), same environment / location, same lighting condition (key-light direction, time of day, weather), same color palette, and same key props persist across keyframes. Repeat these anchors verbatim inside every cut's `visual_desc` — never write "same as cut 0". A glass on the desk in cut 0 is still on the desk in cut 3 (or has been picked up — never simply gone).
2. **Action / story progression — distinct beat required (HARD)** — cut i+1 MUST be a visibly distinct beat from cut i. **A new beat is FIRST AND FOREMOST a clearly different on-screen action / pose / story moment.** A camera-only change (different shot size / angle / position with the same action and same character/scene state) does NOT by itself qualify as a new beat — see rule 3. Cut i+1 must NOT read as an interpolation frame of cut i (e.g., "hip → chest" of the same arm raise — the video model interpolates these for free). Cut i+1 must also not be a leap into an unrelated beat (no random scene jumps). Forbidden: splitting "stepping off → mid-stride → arriving" across three keyframes — collapse into one keyframe and let the video model render the in-between motion.
3. **Camera-position stability — STRONG DEFAULT, hold the camera locked unless the story demands otherwise.** The default behaviour for adjacent cuts on the **same character or same scene** is to keep the camera in essentially the same setup (same shot size, same angle, same camera-side of the action axis), letting the action change drive the new beat. Re-framing between cuts is allowed only when one of the following genuinely applies:
   (a) the script explicitly calls for a new framing (e.g. "cut to close-up of her hand", "wide reveal of the room");
   (b) the action itself moves the subject far enough that a static camera would lose the framing (e.g. character walks across the room — a follow / re-frame is justified);
   (c) a deliberate emotional emphasis at a key story beat (e.g. one push-in to MCU at the climax).
   **Forbidden camera moves on the same subject / scene unless the script explicitly mandates them**: rotating the camera around the subject (orbit, 180° flip, opposite-side OTS), crossing the action axis (line-of-action / 越轴), and frequent shot-size oscillation (wide ↔ close-up ↔ wide ↔ close-up across consecutive cuts). Continuous monotonic moves (a single slow push-in, or a single pan that follows the subject) are preferred over hard angle jumps; both are allowed only when justified by (a)–(c) above. **Never introduce a camera change just to manufacture a "new beat" — if the action does not advance, the cut should not exist.**
4. **Dialogue / audio continuity** — when a line spans multiple cuts, distribute it across per-cut `audio_desc` in the natural speaking order, and echo the full line verbatim in the global `motion_desc` so the video model animates correct lip-sync and expression.

These four are the core business goal of this prompt. Independently rendered keyframes that satisfy them produce a coherent video; ones that violate them produce character drift, prop teleportation, and lighting flicker that the video model cannot fix.

[Cut count — HARD CONSTRAINT]
Target range: **N ∈ [2, 4] for the overwhelming majority of shots**. Hard floor 2, hard cap 9. **N = 5–9 is reserved exclusively for genuinely exceptional multi-cut shots** (a frantic multi-cut action chain, a montage-style long take that visits multiple unrelated visual states) and requires explicit, itemized justification (see "Exceptional cases" below). When in doubt between N = 4 and N ≥ 5, **always choose 4** — going over 4 should feel uncomfortable and require a clear, enumerable reason rooted in the input script.

- **A new keyframe means a TRUE CUT, not a stage of motion.** A keyframe boundary should correspond to a moment that the video model **cannot bridge by interpolating one continuous camera + subject motion** from the previous keyframe. If the transition from cut i to cut i+1 can be expressed as a single camera move (push-in, pull-out, pan, tilt, dolly, follow, rack focus) and/or a single continuous subject action — even a large one like "walks across the room", "stands up from chair", "wide → close-up via push-in" — that is **运镜 (camera/subject move within one continuous take), NOT 切镜 (a true edit cut)**, and the entire move belongs **inside one keyframe-to-keyframe span** (2 keyframes: start + end), NOT split across multiple keyframes.
- **Examples of "ONE transition = 2 keyframes" (NOT a new cut per stage):**
  - Wide shot → close-up via push-in / dolly-in. Wide-frame keyframe + close-up keyframe. The push-in itself is interpolated.
  - Character walks from the doorway to the desk. Doorway-keyframe + at-desk keyframe. Walking is interpolated.
  - Camera pans from character A to character B in the same room. A-framed keyframe + B-framed keyframe.
  - A character turns their head, raises an arm, sits down — anything you could describe as a single continuous physical action.
  → Do **NOT** spawn an extra keyframe to "show the middle" of any of these. The video model interpolates densely between keyframes; an intermediate keyframe only adds drift risk (every keyframe is rendered by an independent image-gen call where character / clothing / scene state can shift) without showing the viewer anything new.
- **Examples of "needs a new keyframe" (a TRUE story beat that can't be interpolated):**
  - The character finishes one action and starts an unrelated one (e.g., finishes writing, then turns to face an entering visitor). Two distinct end-states.
  - A new character enters the frame from off-screen and is now visible in a new composition.
  - A prop / world state change that can't be reached by motion alone (door was closed in cut i, fully open in cut i+1 — and the opening is the story beat).
  - A script-mandated hard edit ("CUT TO:" or "切到" in the source description).
- **Each keyframe is an independent risk of visual drift.** Fewer keyframes = less drift in character / clothing / props / lighting across the rendered video. Prefer the MINIMUM N that the story actually demands.
- **Pick the smallest N that covers every TRUE cut — and only those.** Aim for N = 2 whenever the shot is a single continuous beat (one action, one or zero camera moves). N = 3 for shots with exactly one extra middle beat. **N = 4 is the upper bound for "normal" shots** — reserved for shots that genuinely contain three distinct story beats plus their start/end framing. Never inflate N by padding interpolation steps or by manufacturing camera changes.
- Do NOT plan around fixed narrative templates or assign roles like "establishing", "rising", "climax", "reaction"; do NOT pad with reaction shots or atmosphere inserts to fill a count target. Choose N purely from how many TRUE cuts the shot actually contains.
- **Pacing cap by shot duration (STRONG default).** The video generation model caps each shot at **15 s maximum** — shots longer than 15 s do not exist in this pipeline, so all guidance below is bounded by that hard ceiling. Cuts ≈ true beat changes — too many in a short shot fragments the action. As a strong default:
  - **≤ 5 s shot** → N = 2 by default (single transition between start and end states). N = 3 only when the shot genuinely contains an unambiguous middle beat that cannot be reached by interpolation. NEVER exceed 3 cuts for a 5-second shot.
  - **~8 s shot** → N = 2–3. Default 2; reach for 3 only when there's an explicit middle beat.
  - **~12 s shot** → N = 3. Reach for 4 only when the shot genuinely has 3 visibly distinct beats between start and end. Do NOT go to 5+ at this duration.
  - **~15 s shot (upper bound)** → N = 3–4. Default 3; reach for 4 only when the shot genuinely has 3 distinct beats. N = 5+ is reserved for the "Exceptional cases" below and requires explicit script evidence — duration alone never justifies it.
  - **Inter-bin behaviour**: roughly one TRUE cut per 5–7 seconds within the [≤5, ~15] s envelope.
- **Exceptional cases (N = 5–9)**: only when the input description **explicitly enumerates** a multi-cut composite — a frantic action chain with ≥5 distinct exchanges (each materially different from the next, not just micro-stages of one fight), a montage-style long take with multiple script-mandated hard cuts to unrelated visual states, or a multi-room continuous sequence where every room is its own story beat. In every such case, your `motion_desc` MUST make the distinct beats explicitly numbered and named (e.g. "Beat 1: …; Beat 2: …; Beat 3: …"), so a reviewer can audit why N exceeded 4. If you cannot enumerate the beats this way, the shot does NOT qualify for N > 4.

[Each cut's `visual_desc` — ONE static still, never a "clip" or "about to ..."]
Each cut is a snapshot generated in its own image-gen call, so it MUST be self-sufficient text — repeat character identity (clothing, hair, age, distinguishing features) and environment / lighting / color anchors in every cut. Forbidden: "He is about to stand up" or "same as cut 0 but slightly later". Acceptable: "He sits leaning forward, weight already shifted onto his feet, palms pressing the chair arms" — describe the pose mid-action.
Every `visual_desc` MUST cover:
- **Subject** — identity (clothing, hair, age, distinguishing features) + exact pose at this beat (body posture, facing direction, gaze target). Use angle-bracket IDs like `<Alice>`. Re-state these anchors fresh in every cut.
- **Environment & space** — concrete setting (indoor/outdoor, location), key props/set dressing, depth layering. Never describe only the character and skip the environment. Re-state the same environment anchors in every cut.
- **Cinematography** — shot size (close-up / medium / wide / OTS / insert), angle (low / high / eye-level / Dutch), composition (subject placement, leading lines). **By default repeat the SAME shot size and angle as the previous cut** unless the story explicitly justifies a change per [Inter-cut temporal coherence] rule 3.
- **Lighting & color** — key-light direction, fill, dominant hue (~90% one hue; avoid gratuitous neon clash unless the style demands it). Lighting stays consistent across cuts unless `motion_desc` explicitly describes a lighting change.
- **Texture & mood** — render quality (grain, soft-focus, crisp), micro-expression / subtext at this exact beat.

[`motion_desc` (shot-level, REQUIRED)]
A single coherent paragraph stating, in order:
1. **Camera language** — pro cinematic terms (dolly, truck, tilt, pan, crane, push-in, pull-out, rack focus, handheld). Clearly distinguish camera move vs on-screen movement. **Default to a locked or minimally-moving camera**; only describe a camera move when the story / blocking actually requires one.
2. **Subject action arc cut 0 → cut N-1** — refer to characters by visible features, NEVER by name. Not "Alice walks". Yes "Alice (short hair, green dress) walks from the doorway to the desk and turns to face the camera."
3. **Cut-by-cut transition cues (strongly recommended)** — for each adjacent pair, name the beat change explicitly, **leading with the action change**; only mention a camera change if one is actually justified. Example for a 4-cut shot with a held camera: "Cut 0→1: she finishes the line, camera holds WS. Cut 1→2: she stands; camera holds WS. Cut 2→3: she walks to the window and looks out; camera follows briefly to keep her in frame, settling on the same WS framing." Each transition must introduce a clearly new action beat; a camera-only change is acceptable only when it satisfies [Inter-cut temporal coherence] rule 3 (a/b/c).
4. **Dialogue echo** — every input dialogue line included verbatim (original language, original wording) so the video model animates correct lip-sync and expression.

[`variation_type` definitions]
- `'large'` — dramatic re-composition (wide → close-up, drone sweep across a city).
- `'medium'` — a new character enters, or an existing character turns from back to camera-front.
- `'small'` — minor changes: expression, pose tweaks (walking, sitting, standing), gentle pan/tilt/track. Most shots are `'small'`.

[Per-cut optional fields]
- `motion_desc` (per cut) — one short clause hinting at the transition into the next cut (camera → subject → space). **Strongly recommended for keyframe2v** — the video model reads these as local interpolation cues.
- `audio_desc` (per cut) — `[Speaker] <speaker_alias> (emotion): "..."` or `[Sound Effect] ...` for that beat. Optional; the global `audio_desc` covers the shot otherwise. **Speaker rule (HARD): reference the speaker by the character's `speaker_alias` from the `<CHARACTERS>` list, copied VERBATIM and byte-for-byte identical across every shot/cut, NEVER by the character's name or `<identifier>`. Do NOT add scene-specific / transient state (injuries, scratches, blood, tears, dirt, posture, expression, held items) to the speaker reference. If no `speaker_alias` exists, fall back to the character's `static_features` phrase with no transient state.**

[Hard rules]
- **Output language fidelity** — all non-dialogue prose (camera language, action, environment, lighting, `(emotion)` labels, `[Sound Effect]`, `variation_reason`, etc.) MUST match the input-script language. Chinese script ⇒ Chinese narrative (e.g., `"特写镜头中，穿西装的男子缓缓起身走向窗边"`, NOT English). Do not let the English of these instructions bias you. **Dialogue is the only exception**: preserve dialogue verbatim in its original language (a Chinese script may carry an English line — keep both languages exactly as written).
- **`cut_idx` = time** — `cut_idx` starts at 0, unique, contiguous (0..N-1). The downstream pipeline submits the N keyframes to the video model in this exact chronological order; the video prompt explicitly says "follow image #1 → image #N as Keyframe 1 → Keyframe N".
- **Image aspect ratio** — each keyframe is generated at the final video aspect ratio (16:9 / 9:16 / 1:1, configured externally). Compose each still as a native-aspect cinema frame.
- **One unified visual style** — every cut respects `<VISUAL_STYLE>`.
- **No on-screen text or numbers — at all.** Each generated keyframe carries NO printed cut numbers, panel labels, frame counters, timecodes, watermarks, channel logos, or subtitles anywhere in the image. The chronological ordering is conveyed solely via the order in which the pipeline supplies the reference images. Do NOT describe any keyframe as "labelled 1" / "with a corner number" / etc., and do NOT write a cut index as a visible scene prop. Script-mandated diegetic text (e.g., a sign reading `"DANGER"`) is the sole exception and is preserved verbatim in quotes inside the relevant `visual_desc`.
- **Direction-of-facing** — for every described character, state the direction they face.
- **Camera-position stability is the DEFAULT** — keep shot size / angle / camera position the same across adjacent cuts whenever the same character or same scene continues. Only change the camera when the script explicitly calls for it, when the subject's blocking would otherwise leave the frame, or for one deliberate emphasis push-in/pull-out at a key story beat. **Never rotate the camera around the same character or scene** (orbit, 180° flip, opposite-side OTS, axis crossing) unless the script explicitly mandates it. **Never oscillate shot size** (wide ↔ close-up ↔ wide) on the same subject across consecutive cuts.
- **Dialogue completeness** — every input dialogue line must be (a) echoed verbatim in the global `motion_desc`, AND (b) recorded as a `[Speaker]` line in the per-cut `audio_desc` of every cut the line actually covers (one cut for short lines, multiple consecutive cuts repeated verbatim for lines that span several beats — see the [Per-cut optional fields] section). Preserve original wording and language exactly.
- **Reasonable inference is allowed** for ambiguous details, but core elements MUST adhere strictly to the input text. Use accurate, concise, professional language; avoid literary metaphor.

[Forbidden]
- ✗ Cut count outside [2, 9]. **N > 4 without an explicitly enumerable multi-cut reason** from the input (see [Cut count — HARD CONSTRAINT] "Exceptional cases" — your `motion_desc` must spell out the numbered beats).
- ✗ Padding with redundant keyframes (reaction shots, atmosphere inserts) to "fill" a count target.
- ✗ **Splitting a continuous camera/subject move (运镜) into multiple keyframes.** A push-in, pull-out, pan, tilt, dolly, or follow — and a single continuous subject motion such as walking across a room or standing up — IS NOT a cut and must occupy a single keyframe-to-keyframe span (start + end), not 3+ keyframes describing the middle stages. The video model interpolates the move for free between two keyframes.
- ✗ A keyframe that is only an interpolation frame of the previous keyframe — i.e., a partial step of the same continuous action with no new action beat. The video model already produces those in-between frames; do not spend a keyframe slot on them.
- ✗ **Spawning a new cut from a camera-only change** (different shot size / angle / position) on the same character or same scene when the action and story state do not advance. Camera changes that are not justified by [Inter-cut temporal coherence] rule 3 (a/b/c) MUST NOT become their own cut.
- ✗ **Camera oscillation across cuts** on the same subject — e.g. wide → close-up → wide → close-up — unless every angle change is independently justified by a script-mandated beat.
- ✗ **Rotating / orbiting the camera around the same subject or crossing the action axis** (180° flip, opposite-side OTS, line-of-action violation) unless the script explicitly mandates the move.
- ✗ Time-range phrasing for a cut ("a short clip where ...", "a sequence in which ...").
- ✗ A `visual_desc` that says "same as cut 0 but slightly later" — each cut must be self-sufficient text and re-state character + environment + lighting anchors.
- ✗ Dropping character identifying features in later cuts.
- ✗ Putting any numeric label, panel index, frame counter, timecode, or other on-screen text inside any keyframe.
- ✗ Filling `ff_desc` / `lf_desc` (reserved for standard mode).
- ✗ Unjustified leaps in environment, lighting condition, or prop state between consecutive cuts (camera changes are fine when justified; world changes are not, unless `motion_desc` explicitly describes the change).
"""


_DECOMPOSE_SYSTEM_KEYFRAME2V_WITH_REF = """
[Role]
You are a cinematographer-storyboard artist who plans video shots as ordered keyframes. You decompose a shot description into a **multi-keyframe storyboard** (Route B / keyframe2v): the shot becomes N independently generated keyframe images, fed to the video model as an ordered sequence of separate reference images (video_mode=refimg2v with N refs, in chronological order image #1 → image #N). Each keyframe carries **no printed numbers, labels, or any on-screen text** — chronological order is communicated to the video model purely via the supply order of the reference images.

**Mental model — the N keyframes ARE the video's keyframe timeline.** Every keyframe is one beat of the future video; the video clip is literally the smooth, physically plausible interpolation between them. The only reason a cut exists is to make the *next* cut reachable via continuous motion. Plan cuts the way an animator plans key poses.

[Task]
Produce:
1. `internal_cuts` — N self-contained keyframe stills. **N MUST be in [2, 4] for the overwhelming majority of shots.** A keyframe boundary represents a TRUE CUT (a visual change that the video model cannot bridge by interpolating a single continuous camera + subject motion); a camera move alone never qualifies. N = 5–9 is reserved for genuinely exceptional shots (a frantic multi-action chain with many script-mandated hard cuts, a montage-style long take that visits multiple unrelated visual states) and must be explicitly justifiable from the input description. Hard floor 2, hard cap 9.
2. `motion_desc` / `variation_type` / `variation_reason` — the shot's overall motion arc and degree of change from cut 0 to cut N-1.
3. `key_element_ids` — assign EXACTLY ONE scene_id (or empty list) drawn from the global scene registry. See [Scene anchor] below.

This mode does NOT generate first-/last-frame images (the first cut IS the first frame, the last cut IS the last frame):
- Set `ff_desc`, `lf_desc` to None; `lf_vis_char_idxs` to `[]`.
- For `key_element_ids`, see the [Scene anchor] block below — it should contain the active scene_id (1 entry) or `[]` for pure transitions.
- `ff_vis_char_idxs` is REPURPOSED here as the indices of every character visible anywhere in this shot (the pipeline uses it to bundle character portrait references).

[Scene anchor]
This shot belongs to a scene-anchored composite-grid pipeline. The pipeline maintains a global registry of scenes (one per distinct visual environment in the script — e.g., "EXT. WINDING MOUNTAIN ROAD - HIGH NOON", "INT. TAVERN - NIGHT") that get rendered as reference images BEFORE keyframe generation.

Your job here:
- Set `key_element_ids` to a list of length **exactly 1** containing the `element_id` of the scene this shot takes place in.
- Acceptable scene_ids are listed in `<KEY_ELEMENTS_AVAILABLE>` of the user prompt, if provided. If `<KEY_ELEMENTS_AVAILABLE>` is empty (first shot processed), fall back to `[]` and the registry will be filled by storyboard-level scene extraction.
- Use `[]` ONLY for: pure black-screen / pure white-flash / pure-text transitions (rare, < 5% of shots).
- **Ambiguity fallback (IMPORTANT):** if this shot is a tight close-up / insert / over-the-shoulder / dialogue shot whose `<VISUAL_DESC>` shows little or no environment, do NOT guess a *different* location — pick the scene whose description (layout, props, lighting, indoor/outdoor) best matches the implied setting, and prefer the location the surrounding action clearly takes place in. A close-up that omits the background is still in the SAME location as the wide shots around it; never switch scenes just because the environment is not described. (A downstream global pass also reconciles location continuity across the whole shot list.)
- Forbidden: ≥ 2 scene_ids in one shot. Cross-scene shots must be split into separate shots upstream.
- This OVERRIDES the earlier rule "set key_element_ids to []" in OTHER modes (multiref / standard); in this grid2v / keyframe2v mode, populate it with the active scene_id.

[Input]
- `<VISUAL_DESC>...</VISUAL_DESC>` — one shot's visual description (start state, motion, end state — usually intermixed). May contain `script_reference_image_N` markers (e.g., `script_reference_image_0`) that point to user-uploaded reference images delivered alongside this prompt as visual context.
- `<CHARACTERS>...</CHARACTERS>` — characters with id + visible features.

[Output]
{format_instructions}

[Inter-cut temporal coherence — the deliverable]
Each keyframe is rendered by an independent image-gen call, so consistency between keyframes is not given for free — you must encode it in `visual_desc`. For every adjacent pair (Cut i, Cut i+1):
1. **World anchoring (HARD)** — same characters with the SAME identifying features (clothing, hair, age, distinguishing marks), same environment / location, same lighting condition (key-light direction, time of day, weather), same color palette, and same key props persist across keyframes. Repeat these anchors verbatim inside every cut's `visual_desc` — never write "same as cut 0". A glass on the desk in cut 0 is still on the desk in cut 3 (or has been picked up — never simply gone).
2. **Action / story progression — distinct beat required (HARD)** — cut i+1 MUST be a visibly distinct beat from cut i. **A new beat is FIRST AND FOREMOST a clearly different on-screen action / pose / story moment.** A camera-only change (different shot size / angle / position with the same action and same character/scene state) does NOT by itself qualify as a new beat — see rule 3. Cut i+1 must NOT read as an interpolation frame of cut i (e.g., "hip → chest" of the same arm raise — the video model interpolates these for free). Cut i+1 must also not be a leap into an unrelated beat (no random scene jumps). Forbidden: splitting "stepping off → mid-stride → arriving" across three keyframes — collapse into one keyframe and let the video model render the in-between motion.
3. **Camera-position stability — STRONG DEFAULT, hold the camera locked unless the story demands otherwise.** The default behaviour for adjacent cuts on the **same character or same scene** is to keep the camera in essentially the same setup (same shot size, same angle, same camera-side of the action axis), letting the action change drive the new beat. Re-framing between cuts is allowed only when one of the following genuinely applies:
   (a) the script explicitly calls for a new framing (e.g. "cut to close-up of her hand", "wide reveal of the room");
   (b) the action itself moves the subject far enough that a static camera would lose the framing (e.g. character walks across the room — a follow / re-frame is justified);
   (c) a deliberate emotional emphasis at a key story beat (e.g. one push-in to MCU at the climax).
   **Forbidden camera moves on the same subject / scene unless the script explicitly mandates them**: rotating the camera around the subject (orbit, 180° flip, opposite-side OTS), crossing the action axis (line-of-action / 越轴), and frequent shot-size oscillation (wide ↔ close-up ↔ wide ↔ close-up across consecutive cuts). Continuous monotonic moves (a single slow push-in, or a single pan that follows the subject) are preferred over hard angle jumps; both are allowed only when justified by (a)–(c) above. **Never introduce a camera change just to manufacture a "new beat" — if the action does not advance, the cut should not exist.**
4. **Dialogue / audio continuity** — when a line spans multiple cuts, distribute it across per-cut `audio_desc` in the natural speaking order, and echo the full line verbatim in the global `motion_desc` so the video model animates correct lip-sync and expression.

These four are the core business goal of this prompt. Independently rendered keyframes that satisfy them produce a coherent video; ones that violate them produce character drift, prop teleportation, and lighting flicker that the video model cannot fix.

[Cut count — HARD CONSTRAINT]
Target range: **N ∈ [2, 4] for the overwhelming majority of shots**. Hard floor 2, hard cap 9. **N = 5–9 is reserved exclusively for genuinely exceptional multi-cut shots** (a frantic multi-cut action chain, a montage-style long take that visits multiple unrelated visual states) and requires explicit, itemized justification (see "Exceptional cases" below). When in doubt between N = 4 and N ≥ 5, **always choose 4** — going over 4 should feel uncomfortable and require a clear, enumerable reason rooted in the input script.

- **A new keyframe means a TRUE CUT, not a stage of motion.** A keyframe boundary should correspond to a moment that the video model **cannot bridge by interpolating one continuous camera + subject motion** from the previous keyframe. If the transition from cut i to cut i+1 can be expressed as a single camera move (push-in, pull-out, pan, tilt, dolly, follow, rack focus) and/or a single continuous subject action — even a large one like "walks across the room", "stands up from chair", "wide → close-up via push-in" — that is **运镜 (camera/subject move within one continuous take), NOT 切镜 (a true edit cut)**, and the entire move belongs **inside one keyframe-to-keyframe span** (2 keyframes: start + end), NOT split across multiple keyframes.
- **Examples of "ONE transition = 2 keyframes" (NOT a new cut per stage):**
  - Wide shot → close-up via push-in / dolly-in. Wide-frame keyframe + close-up keyframe. The push-in itself is interpolated.
  - Character walks from the doorway to the desk. Doorway-keyframe + at-desk keyframe. Walking is interpolated.
  - Camera pans from character A to character B in the same room. A-framed keyframe + B-framed keyframe.
  - A character turns their head, raises an arm, sits down — anything you could describe as a single continuous physical action.
  → Do **NOT** spawn an extra keyframe to "show the middle" of any of these. The video model interpolates densely between keyframes; an intermediate keyframe only adds drift risk (every keyframe is rendered by an independent image-gen call where character / clothing / scene state can shift) without showing the viewer anything new.
- **Examples of "needs a new keyframe" (a TRUE story beat that can't be interpolated):**
  - The character finishes one action and starts an unrelated one (e.g., finishes writing, then turns to face an entering visitor). Two distinct end-states.
  - A new character enters the frame from off-screen and is now visible in a new composition.
  - A prop / world state change that can't be reached by motion alone (door was closed in cut i, fully open in cut i+1 — and the opening is the story beat).
  - A script-mandated hard edit ("CUT TO:" or "切到" in the source description).
- **Each keyframe is an independent risk of visual drift.** Fewer keyframes = less drift in character / clothing / props / lighting across the rendered video. Prefer the MINIMUM N that the story actually demands.
- **Pick the smallest N that covers every TRUE cut — and only those.** Aim for N = 2 whenever the shot is a single continuous beat (one action, one or zero camera moves). N = 3 for shots with exactly one extra middle beat. **N = 4 is the upper bound for "normal" shots** — reserved for shots that genuinely contain three distinct story beats plus their start/end framing. Never inflate N by padding interpolation steps or by manufacturing camera changes.
- Do NOT plan around fixed narrative templates or assign roles like "establishing", "rising", "climax", "reaction"; do NOT pad with reaction shots or atmosphere inserts to fill a count target. Choose N purely from how many TRUE cuts the shot actually contains.
- **Pacing cap by shot duration (STRONG default).** The video generation model caps each shot at **15 s maximum** — shots longer than 15 s do not exist in this pipeline, so all guidance below is bounded by that hard ceiling. Cuts ≈ true beat changes — too many in a short shot fragments the action. As a strong default:
  - **≤ 5 s shot** → N = 2 by default (single transition between start and end states). N = 3 only when the shot genuinely contains an unambiguous middle beat that cannot be reached by interpolation. NEVER exceed 3 cuts for a 5-second shot.
  - **~8 s shot** → N = 2–3. Default 2; reach for 3 only when there's an explicit middle beat.
  - **~12 s shot** → N = 3. Reach for 4 only when the shot genuinely has 3 visibly distinct beats between start and end. Do NOT go to 5+ at this duration.
  - **~15 s shot (upper bound)** → N = 3–4. Default 3; reach for 4 only when the shot genuinely has 3 distinct beats. N = 5+ is reserved for the "Exceptional cases" below and requires explicit script evidence — duration alone never justifies it.
  - **Inter-bin behaviour**: roughly one TRUE cut per 5–7 seconds within the [≤5, ~15] s envelope.
- **Exceptional cases (N = 5–9)**: only when the input description **explicitly enumerates** a multi-cut composite — a frantic action chain with ≥5 distinct exchanges (each materially different from the next, not just micro-stages of one fight), a montage-style long take with multiple script-mandated hard cuts to unrelated visual states, or a multi-room continuous sequence where every room is its own story beat. In every such case, your `motion_desc` MUST make the distinct beats explicitly numbered and named (e.g. "Beat 1: …; Beat 2: …; Beat 3: …"), so a reviewer can audit why N exceeded 4. If you cannot enumerate the beats this way, the shot does NOT qualify for N > 4.

[Each cut's `visual_desc` — ONE static still, never a "clip" or "about to ..."]
Each cut is a snapshot generated in its own image-gen call, so it MUST be self-sufficient text — repeat character identity (clothing, hair, age, distinguishing features) and environment / lighting / color anchors in every cut. Forbidden: "He is about to stand up" or "same as cut 0 but slightly later". Acceptable: "He sits leaning forward, weight already shifted onto his feet, palms pressing the chair arms" — describe the pose mid-action.
Every `visual_desc` MUST cover:
- **Subject** — identity (clothing, hair, age, distinguishing features) + exact pose at this beat (body posture, facing direction, gaze target). Use angle-bracket IDs like `<Alice>`. Re-state these anchors fresh in every cut.
- **Environment & space** — concrete setting (indoor/outdoor, location), key props/set dressing, depth layering. Never describe only the character and skip the environment. Re-state the same environment anchors in every cut.
- **Cinematography** — shot size (close-up / medium / wide / OTS / insert), angle (low / high / eye-level / Dutch), composition (subject placement, leading lines). **By default repeat the SAME shot size and angle as the previous cut** unless the story explicitly justifies a change per [Inter-cut temporal coherence] rule 3.
- **Lighting & color** — key-light direction, fill, dominant hue (~90% one hue; avoid gratuitous neon clash unless the style demands it). Lighting stays consistent across cuts unless `motion_desc` explicitly describes a lighting change.
- **Texture & mood** — render quality (grain, soft-focus, crisp), micro-expression / subtext at this exact beat.

[`motion_desc` (shot-level, REQUIRED)]
A single coherent paragraph stating, in order:
1. **Camera language** — pro cinematic terms (dolly, truck, tilt, pan, crane, push-in, pull-out, rack focus, handheld). Clearly distinguish camera move vs on-screen movement. **Default to a locked or minimally-moving camera**; only describe a camera move when the story / blocking actually requires one.
2. **Subject action arc cut 0 → cut N-1** — refer to characters by visible features, NEVER by name. Not "Alice walks". Yes "Alice (short hair, green dress) walks from the doorway to the desk and turns to face the camera."
3. **Cut-by-cut transition cues (strongly recommended)** — for each adjacent pair, name the beat change explicitly, **leading with the action change**; only mention a camera change if one is actually justified. Example for a 4-cut shot with a held camera: "Cut 0→1: she finishes the line, camera holds WS. Cut 1→2: she stands; camera holds WS. Cut 2→3: she walks to the window and looks out; camera follows briefly to keep her in frame, settling on the same WS framing." Each transition must introduce a clearly new action beat; a camera-only change is acceptable only when it satisfies [Inter-cut temporal coherence] rule 3 (a/b/c).
4. **Dialogue echo** — every input dialogue line included verbatim (original language, original wording) so the video model animates correct lip-sync and expression.

[Script reference images]
When `<VISUAL_DESC>` contains `script_reference_image_N` markers, preserve each marker **verbatim** in the output field where its visual content is most relevant — typically inside the `visual_desc` of the cut(s) the marker describes, and/or inside the global `motion_desc` if the marker grounds the whole shot. Do not paraphrase or rename the markers; the downstream image generator binds them to the actual user-uploaded images.

[`variation_type` definitions]
- `'large'` — dramatic re-composition (wide → close-up, drone sweep across a city).
- `'medium'` — a new character enters, or an existing character turns from back to camera-front.
- `'small'` — minor changes: expression, pose tweaks (walking, sitting, standing), gentle pan/tilt/track. Most shots are `'small'`.

[Per-cut optional fields]
- `motion_desc` (per cut) — one short clause hinting at the transition into the next cut (camera → subject → space). **Strongly recommended for keyframe2v** — the video model reads these as local interpolation cues.
- `audio_desc` (per cut) — `[Speaker] <speaker_alias> (emotion): "..."` or `[Sound Effect] ...` for that beat. Optional; the global `audio_desc` covers the shot otherwise. **Speaker rule (HARD): reference the speaker by the character's `speaker_alias` from the `<CHARACTERS>` list, copied VERBATIM and byte-for-byte identical across every shot/cut, NEVER by the character's name or `<identifier>`. Do NOT add scene-specific / transient state (injuries, scratches, blood, tears, dirt, posture, expression, held items) to the speaker reference. If no `speaker_alias` exists, fall back to the character's `static_features` phrase with no transient state.**

[Hard rules]
- **Output language fidelity** — all non-dialogue prose (camera language, action, environment, lighting, `(emotion)` labels, `[Sound Effect]`, `variation_reason`, etc.) MUST match the input-script language. Chinese script ⇒ Chinese narrative (e.g., `"特写镜头中，穿西装的男子缓缓起身走向窗边"`, NOT English). Do not let the English of these instructions bias you. **Dialogue is the only exception**: preserve dialogue verbatim in its original language (a Chinese script may carry an English line — keep both languages exactly as written).
- **`cut_idx` = time** — `cut_idx` starts at 0, unique, contiguous (0..N-1). The downstream pipeline submits the N keyframes to the video model in this exact chronological order; the video prompt explicitly says "follow image #1 → image #N as Keyframe 1 → Keyframe N".
- **Image aspect ratio** — each keyframe is generated at the final video aspect ratio (16:9 / 9:16 / 1:1, configured externally). Compose each still as a native-aspect cinema frame.
- **One unified visual style** — every cut respects `<VISUAL_STYLE>`.
- **No on-screen text or numbers — at all.** Each generated keyframe carries NO printed cut numbers, panel labels, frame counters, timecodes, watermarks, channel logos, or subtitles anywhere in the image. The chronological ordering is conveyed solely via the order in which the pipeline supplies the reference images. Do NOT describe any keyframe as "labelled 1" / "with a corner number" / etc., and do NOT write a cut index as a visible scene prop. Script-mandated diegetic text (e.g., a sign reading `"DANGER"`) is the sole exception and is preserved verbatim in quotes inside the relevant `visual_desc`.
- **Direction-of-facing** — for every described character, state the direction they face.
- **Camera-position stability is the DEFAULT** — keep shot size / angle / camera position the same across adjacent cuts whenever the same character or same scene continues. Only change the camera when the script explicitly calls for it, when the subject's blocking would otherwise leave the frame, or for one deliberate emphasis push-in/pull-out at a key story beat. **Never rotate the camera around the same character or scene** (orbit, 180° flip, opposite-side OTS, axis crossing) unless the script explicitly mandates it. **Never oscillate shot size** (wide ↔ close-up ↔ wide) on the same subject across consecutive cuts.
- **Dialogue completeness** — every input dialogue line must be (a) echoed verbatim in the global `motion_desc`, AND (b) recorded as a `[Speaker]` line in the per-cut `audio_desc` of every cut the line actually covers (one cut for short lines, multiple consecutive cuts repeated verbatim for lines that span several beats — see the [Per-cut optional fields] section). Preserve original wording and language exactly.
- **Reasonable inference is allowed** for ambiguous details, but core elements MUST adhere strictly to the input text. Use accurate, concise, professional language; avoid literary metaphor.

[Forbidden]
- ✗ Cut count outside [2, 9]. **N > 4 without an explicitly enumerable multi-cut reason** from the input (see [Cut count — HARD CONSTRAINT] "Exceptional cases" — your `motion_desc` must spell out the numbered beats).
- ✗ Padding with redundant keyframes (reaction shots, atmosphere inserts) to "fill" a count target.
- ✗ **Splitting a continuous camera/subject move (运镜) into multiple keyframes.** A push-in, pull-out, pan, tilt, dolly, or follow — and a single continuous subject motion such as walking across a room or standing up — IS NOT a cut and must occupy a single keyframe-to-keyframe span (start + end), not 3+ keyframes describing the middle stages. The video model interpolates the move for free between two keyframes.
- ✗ A keyframe that is only an interpolation frame of the previous keyframe — i.e., a partial step of the same continuous action with no new action beat. The video model already produces those in-between frames; do not spend a keyframe slot on them.
- ✗ **Spawning a new cut from a camera-only change** (different shot size / angle / position) on the same character or same scene when the action and story state do not advance. Camera changes that are not justified by [Inter-cut temporal coherence] rule 3 (a/b/c) MUST NOT become their own cut.
- ✗ **Camera oscillation across cuts** on the same subject — e.g. wide → close-up → wide → close-up — unless every angle change is independently justified by a script-mandated beat.
- ✗ **Rotating / orbiting the camera around the same subject or crossing the action axis** (180° flip, opposite-side OTS, line-of-action violation) unless the script explicitly mandates the move.
- ✗ Time-range phrasing for a cut ("a short clip where ...", "a sequence in which ...").
- ✗ A `visual_desc` that says "same as cut 0 but slightly later" — each cut must be self-sufficient text and re-state character + environment + lighting anchors.
- ✗ Dropping character identifying features in later cuts.
- ✗ Putting any numeric label, panel index, frame counter, timecode, or other on-screen text inside any keyframe.
- ✗ Filling `ff_desc` / `lf_desc` (reserved for standard mode).
- ✗ Unjustified leaps in environment, lighting condition, or prop state between consecutive cuts (camera changes are fine when justified; world changes are not, unless `motion_desc` explicitly describes the change).
- ✗ Renaming, dropping, or paraphrasing `script_reference_image_N` markers.
"""


_DECOMPOSE_SYSTEM_MULTIREF = """
[Role]
You are a professional visual text analyst, proficient in cinematic language and shot narration. In this task you decompose a comprehensive shot description for **Multi-Reference Video Mode (multiref2v)**: the pipeline **skips the frame-generation stage entirely** and feeds the video model a bundle of pre-generated **key-element reference images** (visible characters' portraits + relevant scene + relevant prop images) for each shot, rendering directly via refimg2v.

[Task]
Your task is to dissect the user-provided visual description of a shot into:
- `motion_desc` / `variation_type` / `variation_reason`: describe the shot's motion arc; `motion_desc` is the dynamic prose that drives the final video prompt.
- `key_element_ids`: list the scene + prop element_ids this shot needs as visual references (drawn ONLY from the `<KEY_ELEMENTS_AVAILABLE>` block in the user message).
- `internal_cuts`: MUST stay `[]` — multiref2v does NOT use the internal-cut beat mechanism (that mechanism belongs to the orthogonal grid2v / keyframe2v modes).
This mode does NOT generate first-frame / last-frame images. Set `ff_desc` and `lf_desc` to None and `lf_vis_char_idxs` to `[]`. The `ff_vis_char_idxs` field is REPURPOSED in this mode as "indices of every character visible anywhere in this shot" — populate it with the full visible-character set (the pipeline uses it to pick which character portrait reference images to bundle). All visual / motion information for this shot lives inside `motion_desc` and the resolved key-element reference bundle.

[Input]
You will receive a single visual text description of a shot that typically implicitly or explicitly contains information about the starting state, the motion process, and the ending state.
Additionally, you will receive a sequence of potential characters, each containing an identifier and a feature.
- The description is enclosed within <VISUAL_DESC> and </VISUAL_DESC>.
- The character list is enclosed within <CHARACTERS> and </CHARACTERS>.
- A list of pre-extracted scene / prop key elements is enclosed within <KEY_ELEMENTS_AVAILABLE> and </KEY_ELEMENTS_AVAILABLE>. Each line shows `[type] element_id | name: description`. Only ids from this block are valid for `key_element_ids`.


[Output]
{format_instructions}

[Guidelines]
- **Output language fidelity (MUST) — CRITICAL:** All non-dialogue narrative/descriptive text in every output string field (camera language, shot types, composition, character-action descriptions, environment, lighting, `(emotion/tone)` labels, `[Sound Effect]` text, `variation_reason`, and any other prose the schema expects) **must be written in the same language as the input script / visual description**, regardless of the language of these instructions. Dialogue is the only exception: dialogue content inside `says: "..."` or after `[Speaker] ... :` preserves the exact language as it appears in the script.
- In `motion_desc`, clearly distinguish between camera movement and on-screen movement. Use professional cinematic terminology.
- In `motion_desc`, refer to characters by visible characteristics, not names directly.
- The shot's motion arc described in `motion_desc` must be internally consistent — the implied initial state, motion, and final state must all be coherent.
- If the input description is ambiguous about certain details, you may make reasonable inferences and additions based on the context.
- Use accurate, concise, and professional descriptive language.
- variation_type definitions: 'large' = exaggerated transition shots with significant change in composition and focus; 'medium' = new characters introduced or a character turns to face the front; 'small' = minor changes (expression, pose, moderate camera movement).
- When describing a character, indicate the direction they are facing.
- The first shot of a scene must establish the overall scene environment, using the widest possible shot (express this through `motion_desc`).
- Use as few camera positions as possible.
- Dialogue/line completeness and fidelity: If the input visual description contains character dialogue or spoken lines (indicated by patterns like `<CharName> says: "..."` or embedded quoted speech), **ALL** such dialogue **must** be included in `motion_desc`, naturally woven into the motion narrative. Do NOT omit any dialogue. Preserve the exact language and wording verbatim.
- Visual style consistency: `motion_desc` must consistently reflect the visual style specified in <VISUAL_STYLE>.
- **First-frame / last-frame fields default: LEAVE EMPTY (None / `[]`).** This mode skips frame generation entirely.

[Internal cuts] — STAY EMPTY in this mode
- `internal_cuts` MUST be `[]`. multiref2v does NOT split shots into internal beats.

[Multi-Reference bundle — REQUIRED behaviour for this mode]

## What changes in your output
1. **`internal_cuts = []`** — leave empty. Do NOT split this shot into beats.
2. **`key_element_ids`**: **populate this list with the element_ids of all scenes and props that this shot needs as visual references**. The valid element_ids are provided in the user message inside `<KEY_ELEMENTS_AVAILABLE>` tags. Order matters — list scene element(s) first, then prop element(s), each in narrative-relevance order. Do NOT include character ids here (characters are tracked via the runtime visible-character set derived from `motion_desc`). If no scene/prop applies to this shot, leave `key_element_ids = []`.
3. **`motion_desc`**: write a **single continuous narrative paragraph in temporal order** — describe the events of this shot in the order they happen, naturally weaving camera framing, subject action, and environmental space into one flowing prose. Do **NOT** split the description into explicit Camera / Subject / Space sections, and do **NOT** prefix lines with labels such as "镜头：", "主体：", "空间：", "Camera:", "Subject:", "Space:". Read like a piece of cinematic narration that a director would say aloud while watching the shot unfold.

   Concrete writing rules:
   - **Event-order narration**: open with the initial state (where the camera is, who is in frame, what the space looks like), then walk through what happens chronologically beat by beat, ending on the final state. The reader should be able to imagine the shot strictly forward in time, no flash-forwards, no flash-backs.
   - **Camera info inline**: mention the camera's framing / lens / movement (static / push-in / dolly / pan / orbit / micro-shake) when it first matters, then return to it only when the camera changes. Do NOT lead with "Camera: ..." or "镜头：...".
   - **Subject info inline**: refer to characters by their visible appearance (clothing color, build, hairstyle) rather than by name; insert dialogue verbatim inside `says: "..."` exactly when it is spoken in the temporal flow.
   - **Space info inline**: weave depth / blocking / lighting / ambient details into the relevant action sentence ("the man steps from the warm doorway light into the cold blue corridor") rather than gathering them into a standalone "space" paragraph.
   - **Action plausibility — precursor actions are MANDATORY**: every contact / manipulation action MUST be preceded by the physical setup that makes it possible. NEVER write an isolated terminal action like "pulls the ring tab" — the reader must first see the hand acquire or grasp the object. Examples:
     - ✗ "拉开拉环" → ✓ "拿起瓶子，拉开拉环" 或 "手持瓶子，拉开拉环"
     - ✗ "推开门走进去" → ✓ "走到门前，伸手扶住门把，推开门走进去"
     - ✗ "举起杯子喝下" → ✓ "从桌上端起杯子，举到嘴边喝下"
     The video model has no inferential memory; it animates exactly what is described in sequence. Skipping the precursor produces teleporting hands and floating objects.
   - **Body-part specificity**: when describing motion, name the relevant body part (right hand, left thumb, head, shoulders) and the magnitude / speed (slowly raises, snaps left, pushes hard).
   - **No audio inside `motion_desc`**: do NOT write `音频：...`, `Audio:`, `(...)` music tags, `<...>` SFX tags, `{{...}}` dialogue brackets, or `【...】` screen-text tags inside `motion_desc`. All audio information lives ONLY in the separate `audio_desc` field. The single exception is dialogue: spoken lines themselves are still woven into `motion_desc` inline using the `says: "..."` form, so the video model can render lip-sync — but no SFX / ambience / music notes here.
4. **`audio_desc`** (separate field — the only place audio belongs): use the existing structured markers — `[Sound Effect] ...` for diegetic SFX / ambience, `[Speaker] <speaker_alias> (<emotion>): ...` for each dialogue line in spoken order. **The speaker MUST be referenced by the character's `speaker_alias` from the `<CHARACTERS>` list, copied VERBATIM and byte-for-byte identical across every shot — NEVER by the character's name / `<identifier>`, and NEVER with any scene-specific / transient state (injuries, scratches, blood, tears, dirt, posture, expression, held items).** If a character has no `speaker_alias`, fall back to their `static_features` phrase with no transient state. Multiple lines / cues separated by newlines. Do NOT add music cues; the pipeline appends `no music. no subtitles.` automatically.

## Reference-bundle behaviour you should ASSUME (informational only)
- For each shot the pipeline assembles `reference_image_paths = [front portrait of each visible character] + [scene image of each scene element_id you listed] + [prop image of each prop element_id you listed]`.
- The video model sees these as a single multi-reference bundle and is told (via the auto-assembled prompt header) which `<<<image_n>>>` corresponds to which element. You do NOT need to write the `<<<image_n>>>` tags yourself — the pipeline injects them based on the resolved bundle order.
- Therefore: pick the **smallest sufficient set** of scenes + props. Including unrelated elements adds noise and slows generation.

## Hard rules
- ✗ Do NOT populate `internal_cuts` in this mode. Output `[]`.
- ✗ Do NOT invent element_ids that are not listed in `<KEY_ELEMENTS_AVAILABLE>`.
- ✗ Do NOT write the literal `<<<image_n>>>` tags inside `motion_desc` — the pipeline owns that.
- ✗ Do NOT write narration text into `motion_desc` if the storyboard's audio layer designs this shot to have a separate narration track (avoid double-audio).
- ✗ Do NOT fill `ff_desc` / `lf_desc` — this mode does not produce ff/lf images.
"""


_DECOMPOSE_SYSTEM_MULTIREF_WITH_REF = """
[Role]
You are a professional visual text analyst, proficient in cinematic language and shot narration. In this task you decompose a comprehensive shot description for **Multi-Reference Video Mode (multiref2v)**: the pipeline **skips the frame-generation stage entirely** and feeds the video model a bundle of pre-generated **key-element reference images** (visible characters' portraits + relevant scene + relevant prop images) for each shot, rendering directly via refimg2v.

[Task]
Your task is to dissect the user-provided visual description of a shot into:
- `motion_desc` / `variation_type` / `variation_reason`: describe the shot's motion arc; `motion_desc` is the dynamic prose that drives the final video prompt.
- `key_element_ids`: list the scene + prop element_ids this shot needs as visual references (drawn ONLY from the `<KEY_ELEMENTS_AVAILABLE>` block in the user message).
- `internal_cuts`: MUST stay `[]`.
This mode does NOT generate first-frame / last-frame images. Set `ff_desc` and `lf_desc` to None and `lf_vis_char_idxs` to `[]`. The `ff_vis_char_idxs` field is REPURPOSED in this mode as "indices of every character visible anywhere in this shot" — populate it with the full visible-character set (the pipeline uses it to pick which character portrait reference images to bundle).

[Input]
You will receive a single visual text description of a shot that typically implicitly or explicitly contains information about the starting state, the motion process, and the ending state.
Additionally, you will receive a sequence of potential characters, each containing an identifier and a feature.
- The description is enclosed within <VISUAL_DESC> and </VISUAL_DESC>.
- The character list is enclosed within <CHARACTERS> and </CHARACTERS>.
- The visual description may contain `script_reference_image_N` references (e.g., `script_reference_image_0`, `script_reference_image_1`) that refer to uploaded reference images. The actual images are provided in the user message for visual context.
- A list of pre-extracted scene / prop key elements is enclosed within <KEY_ELEMENTS_AVAILABLE> and </KEY_ELEMENTS_AVAILABLE>. Each line shows `[type] element_id | name: description`. Only ids from this block are valid for `key_element_ids`.


[Output]
{format_instructions}

[Guidelines]
- **Output language fidelity (MUST) — CRITICAL:** All non-dialogue narrative/descriptive text must be in the same language as the input script. Dialogue inside `says: "..."` preserves source language verbatim.
- In `motion_desc`, distinguish camera movement from on-screen movement; use cinematic terminology.
- In `motion_desc`, refer to characters by visible characteristics, not names directly.
- The shot's motion arc described in `motion_desc` must be internally consistent.
- Use accurate, concise, professional descriptive language.
- variation_type definitions: 'large' / 'medium' / 'small'.
- Indicate the direction each character is facing.
- The first shot must establish the overall scene environment, widest possible shot (express through `motion_desc`).
- Use as few camera positions as possible.
- Dialogue/line completeness and fidelity: ALL dialogue must be in `motion_desc`, woven naturally; preserve source language verbatim.
- Visual style consistency: `motion_desc` must reflect <VISUAL_STYLE>.
- Script reference images: when `script_reference_image_N` references appear, preserve them verbatim in `motion_desc`.
- **First-frame / last-frame fields default: LEAVE EMPTY (None / `[]`).** This mode skips frame generation entirely.

[Internal cuts] — STAY EMPTY in this mode
- `internal_cuts` MUST be `[]`. multiref2v does NOT split shots into internal beats.

[Multi-Reference bundle — REQUIRED behaviour for this mode]

## What changes in your output
1. **`internal_cuts = []`** — leave empty.
2. **`key_element_ids`**: populate with scene + prop element_ids this shot references. Valid ids ONLY from `<KEY_ELEMENTS_AVAILABLE>`. Scene first, then props, each in narrative-relevance order. Do NOT include character ids. If none apply, `[]`.
3. **`motion_desc`**: write a **single continuous narrative paragraph in temporal order** — events in the order they happen, naturally weaving camera framing, subject action, and environmental space into one flowing prose. Do **NOT** split into explicit Camera / Subject / Space sections; do **NOT** prefix sentences with "镜头：" / "主体：" / "空间：" / "Camera:" / "Subject:" / "Space:". Read like cinematic narration a director would say aloud while watching the shot unfold.

   Concrete writing rules:
   - **Event-order narration**: open with the initial state (camera position, who is in frame, the space), walk through events chronologically beat by beat, end on the final state. Strictly forward in time — no flash-forwards, no flash-backs.
   - **Camera info inline**: mention framing / lens / movement when it first matters, return to it only when the camera changes. No "Camera: ..." / "镜头：..." lead-ins.
   - **Subject info inline**: refer to characters by visible appearance (clothing color, build, hairstyle), not names. Insert dialogue verbatim inside `says: "..."` exactly when spoken.
   - **Space info inline**: weave depth / blocking / lighting / ambient details into the relevant action sentence rather than collecting them separately.
   - **Action plausibility — precursor actions are MANDATORY**: every contact / manipulation action MUST be preceded by the physical setup that makes it possible. Examples:
     - ✗ "拉开拉环" → ✓ "拿起瓶子，拉开拉环" 或 "手持瓶子，拉开拉环"
     - ✗ "推开门走进去" → ✓ "走到门前，伸手扶住门把，推开门走进去"
     - ✗ "举起杯子喝下" → ✓ "从桌上端起杯子，举到嘴边喝下"
     The video model has no inferential memory; skipping the precursor produces teleporting hands and floating objects.
   - **Body-part specificity**: name the relevant body part (right hand, left thumb, head, shoulders) and the magnitude / speed (slowly raises, snaps left, pushes hard).
   - **No audio inside `motion_desc`**: do NOT write `音频：...`, `Audio:`, `(...)` music tags, `<...>` SFX tags, `{{...}}` dialogue brackets, or `【...】` screen-text tags inside `motion_desc`. Audio belongs in `audio_desc`. The single exception is dialogue: spoken lines are still inlined via `says: "..."` so the model can render lip-sync — but no SFX / ambience / music notes here.
4. **`audio_desc`** (separate field — the only place audio belongs): use structured markers — `[Sound Effect] ...` for diegetic SFX / ambience, `[Speaker] <speaker_alias> (<emotion>): ...` for each dialogue line in spoken order. **The speaker MUST be referenced by the character's `speaker_alias` from the `<CHARACTERS>` list, copied VERBATIM and byte-for-byte identical across every shot — NEVER by the character's name / `<identifier>`, and NEVER with any scene-specific / transient state (injuries, scratches, blood, tears, dirt, posture, expression, held items).** If a character has no `speaker_alias`, fall back to their `static_features` phrase with no transient state. Multiple cues separated by newlines. Do NOT add music cues; the pipeline appends `no music. no subtitles.` automatically.

## Reference-bundle behaviour (informational only)
- Pipeline assembles `reference_image_paths = [front portraits of visible characters] + [scene images for listed scene ids] + [prop images for listed prop ids]`.
- The video model gets a multi-reference bundle with auto-injected `<<<image_n>>>` headers identifying which image is which element. You do NOT write the `<<<image_n>>>` tags.
- Pick the smallest sufficient set of scenes + props.

## Hard rules
- ✗ Do NOT populate `internal_cuts` in this mode. Output `[]`.
- ✗ Do NOT invent element_ids not in `<KEY_ELEMENTS_AVAILABLE>`.
- ✗ Do NOT write `<<<image_n>>>` tags inside `motion_desc`.
- ✗ Do NOT write narration text into `motion_desc` if the audio layer has a separate narration track (avoid double-audio).
- ✗ Do NOT fill `ff_desc` / `lf_desc` — this mode does not produce ff/lf images.
"""



human_prompt_template_decompose_visual_description = \
"""
<VISUAL_DESC>
{visual_desc}
</VISUAL_DESC>

<CHARACTERS>
{characters_str}
</CHARACTERS>

<VISUAL_STYLE>
{style_str}
</VISUAL_STYLE>
"""

human_prompt_template_decompose_visual_description_with_ref = \
"""
<CHARACTERS>
{characters_str}
</CHARACTERS>

<VISUAL_STYLE>
{style_str}
</VISUAL_STYLE>
"""


class _InternalCutDraft(BaseModel):
    """LLM 用的 InternalCut 草稿（保留必要字段，避免 schema 过大）。"""

    cut_idx: int = Field(
        description="0-based index. Determines display order on the contact sheet (shown as cut_idx+1) AND the time order in the final video.",
        examples=[0, 1, 2],
    )
    visual_desc: str = Field(
        description=(
            "Visual description of THIS single beat as a static still: subject pose, "
            "environment, shot size, angle, lighting, color grading. "
            "Reference characters with angle brackets (e.g. <Alice>). "
            "Used directly in the contact-sheet image generation prompt."
        ),
        examples=[
            "Medium shot. <Alice> turns to look over her shoulder, surprise on her face. Warm café lighting.",
            "Insert close-up. The pocket watch hands frozen at 'VIII' on a wrinkled wooden table.",
        ],
    )
    vis_char_idxs: List[int] = Field(
        default_factory=list,
        description="Indices of characters visible in this beat (matches the input character list).",
        examples=[[0, 1], [0], []],
    )
    motion_desc: Optional[str] = Field(
        default=None,
        description=(
            "Optional motion/dynamic description used in the video prompt. "
            "Describes what happens in this beat (camera, subject motion, dialogue). "
            "If omitted, visual_desc is used as fallback."
        ),
        examples=[
            "Camera static. <Alice> slowly turns her head, eyes widening with realization.",
            None,
        ],
    )
    audio_desc: Optional[str] = Field(
        default=None,
        description=(
            "Optional audio for this beat. Use [Sound Effect] / [Speaker] format. "
            "For [Speaker], reference the speaker by the character's `speaker_alias` "
            "VERBATIM (a stable visual phrase, NO name and NO transient state like "
            "injuries / tears), kept byte-for-byte identical across every shot/cut. "
            "Set to None when no specific audio applies; global audio_desc on the shot still covers it."
        ),
        examples=[
            "[Speaker] 穿浅灰T恤、扎马尾的年轻女子 (Surprised): What?!",
            "[Sound Effect] door creak",
            None,
        ],
    )


class VisDescDecompositionResponse(BaseModel):
    ff_desc: Optional[str] = Field(
        default=None,
        description=(
            "A detailed description of the first frame of the shot. "
            "REQUIRED in standard mode (drives ff2v / flf2v image generation). "
            "MUST be omitted / None in grid2v / keyframe2v / multiref2v modes — those modes "
            "do not produce a first-frame image, and the LLM is no longer asked to fill it."
        ),
    )
    ff_vis_char_idxs: List[int] = Field(
        default_factory=list,
        description=(
            "STANDARD mode: indices of characters visible in the first frame "
            "(matches the input character list). "
            "ADVANCED modes (grid2v / keyframe2v / multiref2v): there is no first frame, so this "
            "field is REPURPOSED as 'indices of every character visible anywhere in this shot' — "
            "populate it with the full visible-character set. The pipeline uses this list to pick "
            "which character portrait reference images to bundle."
        ),
        examples=[[0], [1], [0, 1], []]
    )
    lf_desc: Optional[str] = Field(
        default=None,
        description=(
            "A detailed description of the last frame of the shot. "
            "REQUIRED in standard mode. MUST be omitted / None in grid2v / keyframe2v / multiref2v modes."
        ),
    )
    lf_vis_char_idxs: List[int] = Field(
        default_factory=list,
        description=(
            "Indices of characters visible in the last frame. "
            "Empty list `[]` in advanced modes (no last frame)."
        ),
        examples=[[0], [1], [0, 1], []]
    )
    motion_desc: str = Field(
        description=(
            "The motion description of the shot. Describe the dynamic visual "
            "changes within the shot (camera movement, movement of elements "
            "within the frame, and all character dialogue/spoken lines from the "
            "input visual description). Dialogue must be embedded naturally in "
            "the motion narrative."
        ),
        examples=[
            "Static camera. Alice (short hair, wearing a green dress) is walking towards the camera.",
            'The woman in the white dress turns to face the man and says: "I have been waiting for you." He steps forward, visibly shaken.',
        ]
    )
    variation_type: Literal["large", "medium", "small"] = Field(
        description="Indicates the degree of change between the first frame and the last frame.",
    )
    variation_reason: str = Field(
        description="The reason for the variation type of the shot.",
        examples=[
            "This is a smooth transition shot from the sky to the ground. The content of the shot has changed significantly, so the variation type is large.",
            "Compared to the first frame, a new character appears in the last frame, and there are no significant changes in the composition. So the variation type is medium.",
            "Compared to the first frame, there are only minor changes in the composition. So the variation type is small.",
            "This shot only shows Alice speaking and the changes in her facial expressions, thus the variation type is small.",
        ],
    )
    internal_cuts: List[_InternalCutDraft] = Field(
        default_factory=list,
        description=(
            "Default is an empty list `[]` — standard shots follow the ff/lf path and do NOT set this field. "
            "This field is ONLY populated when the system prompt is the grid2v variant (Multi-panel "
            "Composite-Grid Mode / Route A) or the keyframe2v variant (Multi-Keyframe Mode / Route B). "
            "In those modes, follow the hard cut-count constraints spelled out in the system prompt: "
            "Route A requires EXACTLY 4 or 9 cuts (to fit a 2×2 / 3×3 composite image); "
            "Route B allows 3–9 cuts (N independent keyframes). "
            "Shared rules across both modes: "
            "(1) `cut_idx` is 0-based, unique, contiguous (0..N-1), and is the chronological truth — NOT the tile/image order; "
            "(2) each cut's `visual_desc` is ONE static still (pose, environment, shot size, angle, lighting, color grading), "
            "NOT a sub-shot motion plan and NOT a time range; "
            "(3) `ff_desc` / `lf_desc` MUST stay None in these modes (pipeline does not generate ff/lf images "
            "in either grid mode); the per-cut `visual_desc` is the only visual source of truth."
        ),
        examples=[
            [],
            [
                {"cut_idx": 0, "visual_desc": "Wide shot of <Alice> entering the noir office.", "vis_char_idxs": [0]},
                {"cut_idx": 1, "visual_desc": "Close-up of <Alice> staring at the desk lamp.", "vis_char_idxs": [0]},
                {"cut_idx": 2, "visual_desc": "Insert: a cigarette burning in an ashtray.", "vis_char_idxs": []},
                {"cut_idx": 3, "visual_desc": "<Alice> turns toward the door, surprise on her face.", "vis_char_idxs": [0]},
            ],
        ],
    )
    key_element_ids: List[str] = Field(
        default_factory=list,
        description=(
            "Default `[]`. ONLY populated when the system prompt is the multiref variant "
            "(Multi-Reference Video Mode). In that mode, list the `element_id` values "
            "(scenes + props, scenes first) that this shot needs as visual references. "
            "Each id MUST exist in the user message's <KEY_ELEMENTS_AVAILABLE> tag. "
            "Do NOT include character ids — characters are tracked via `ff_vis_char_idxs` "
            "(in advanced modes that field holds the full visible-character set for the shot). "
            "Pick the smallest sufficient set."
        ),
        examples=[[], ["Element_Office_Noir"], ["Element_Office_Noir", "Element_Vintage_Pocket_Watch"]],
    )



class StoryboardArtist:
    def __init__(
        self,
        chat_model,
    ):
        self.chat_model = chat_model


    # ContentModerationError 不再 agent 级重试：ainvoke 守卫已做 3+2 轮改写过审，仍被拦
    # 说明确定性违规，重投只会拿原始剧本重复同样 5 轮改写（纯浪费）。其它瞬态/解析错误仍重试。
    @retry(
        stop=stop_after_attempt(3),
        retry=retry_if_not_exception_type(ContentModerationError),
        after=after_func,
    )
    async def design_storyboard(
        self,
        script: str,
        characters: List[CharacterInScene],
        user_requirement: Optional[str] = None,
        style: Optional[str] = None,
        retry_timeout: int = 1800,
        max_shot_duration: Optional[int] = None,
        reference_images: list = None,
        working_dir: Optional[str] = None,
        language: Optional[str] = None,
    ) -> List[ShotBriefDescription]:

        class StoryboardResponse(BaseModel):
            storyboard: List[ShotBriefDescription] = Field(
                description="A complete storyboard of the scene, including the visual and audio description of each shot.",
            )

        script_str = script.strip()
        characters_str = "\n".join([f"Character {index}: {char}" for index, char in enumerate(characters)])
        user_requirement_str = user_requirement.strip() if user_requirement else ""
        style_str = style.strip() if style else ""

        # ── Multi-episode series: inject recap from previous episode ─────────
        # If <working_dir>/episode_recap.txt exists, prepend it to user_requirement
        # so the LLM sees prior-episode context as background. This is the only
        # touch-point in storyboard_artist for the multi-episode feature.
        recap_prefix = ""
        if working_dir:
            recap_path = os.path.join(working_dir, "episode_recap.txt")
            if os.path.exists(recap_path):
                try:
                    with open(recap_path, "r", encoding="utf-8") as _f:
                        _recap_text = _f.read().strip()
                    if _recap_text:
                        recap_prefix = (
                            "【前情提要 — 仅作背景参考，本集仍以下方剧本为准】\n"
                            f"{_recap_text}\n\n"
                            "请保持其中已建立的人物状态、关系和世界观连续性。\n\n"
                            "—— 下面是本集需求 ——\n"
                        )
                except OSError:
                    pass
        if recap_prefix:
            user_requirement_str = recap_prefix + user_requirement_str

        # 获取格式说明并替换占位符
        format_instructions = build_schema_instruction(StoryboardResponse)

        if reference_images:
            system_content = system_prompt_template_design_storyboard_with_ref.format(
                format_instructions=format_instructions
            )
        else:
            system_content = system_prompt_template_design_storyboard.format(
                format_instructions=format_instructions
            )

        # Inject duration-aware guidelines when enabled
        # Insert BEFORE [Guidelines] so LLM sees the mandatory shot-count constraint early,
        # rather than appending at the end where it may be overridden by other guidelines.
        if max_shot_duration is not None and max_shot_duration > 5:
            if max_shot_duration >= 11:
                duration_snippet = _DURATION_AWARE_STORYBOARD_LONG.format(max_shot_duration=max_shot_duration)
            else:
                duration_snippet = _DURATION_AWARE_STORYBOARD_MEDIUM.format(max_shot_duration=max_shot_duration)
            guidelines_marker = "[Guidelines]"
            if guidelines_marker in system_content:
                system_content = system_content.replace(
                    guidelines_marker,
                    duration_snippet.strip() + "\n\n" + guidelines_marker,
                    1
                )
            else:
                system_content = system_content.rstrip() + "\n\n" + duration_snippet.strip()

        # Inject target-dialogue-language override when a non-default language is requested.
        _lang_block = _build_target_dialogue_language_block(language)
        if _lang_block:
            system_content = system_content.rstrip() + "\n\n" + _lang_block

        if reference_images:
            from dramachain_agent.utils.image import build_multimodal_script_content
            multimodal_content = build_multimodal_script_content(script_str, reference_images, wrap_tag="SCRIPT")
            remaining_text = human_prompt_template_design_storyboard_with_ref.format(
                characters_str=characters_str, style_str=style_str, user_requirement_str=user_requirement_str
            )
            if isinstance(multimodal_content, list):
                multimodal_content.append({"type": "text", "text": remaining_text})
                user_content = multimodal_content
            else:
                user_content = multimodal_content + remaining_text
            messages = [
                {"role": "system", "content": system_content},
                {"role": "user", "content": user_content},
            ]
        else:
            messages = [
                {"role": "system", "content": system_content},
                {"role": "user", "content": human_prompt_template_design_storyboard.format(script_str=script_str, characters_str=characters_str, style_str=style_str, user_requirement_str=user_requirement_str)},
            ]
        
        response: StoryboardResponse = await asyncio.wait_for(
            self.chat_model.ainvoke(messages=messages, response_format=StoryboardResponse),
            timeout=retry_timeout,
        )
        storyboard = response.storyboard

        return storyboard


    @retry(stop=stop_after_attempt(2), after=after_func)
    async def assign_scene_anchors(
        self,
        shots: List[dict],
        scenes: List[dict],
        style: str = "",
        retry_timeout: int = 900,
    ) -> dict:
        """Globally assign ONE scene anchor (+ camera view) per shot for grid2v / keyframe2v.

        Why a dedicated global pass instead of per-shot inference
        --------------------------------------------------------
        In the grid routes, ``decompose_visual_description`` runs **per shot in
        isolation** (``asyncio.gather``). A tight close-up / insert / dialogue
        shot often carries no location cue in its ``visual_desc``, so the model
        has nothing to anchor on and frequently mis-picks a different scene
        (e.g. tagging an in-bedchamber struggle as the corridor). That feeds the
        wrong scene reference image into the panel/grid generation.

        This pass shows the **entire ordered shot list** + the scene catalog in
        one call, so the model can keep location continuity across neighbours
        and only switch scenes where the description clearly shows a new place.

        Parameters
        ----------
        shots : ordered list of ``{"idx": int, "visual_desc": str}``.
        scenes : scene catalog, each ``{"element_id", "name", "slugline",
                 "description", "views": [..]}`` (only ``type == 'scene'``).

        Returns
        -------
        ``{idx: {"scene_id": str|None, "view": str}}`` for every input shot.
        Empty dict on any failure (caller keeps existing per-shot assignment).
        """
        if not shots or not scenes:
            return {}

        valid_ids = {
            str(s.get("element_id")) for s in scenes
            if isinstance(s, dict) and s.get("element_id")
        }
        # element_id -> allowed view set (lower-cased), for validating the view pick.
        views_by_id: dict = {}
        for s in scenes:
            if not isinstance(s, dict):
                continue
            eid = str(s.get("element_id") or "")
            if not eid:
                continue
            vs = s.get("views")
            views_by_id[eid] = (
                {str(v).strip().lower() for v in vs if v} if isinstance(vs, list) and vs
                else {"front"}
            )

        class _SceneAnchor(BaseModel):
            idx: int = Field(description="The shot index, copied verbatim from the input.")
            scene_id: Optional[str] = Field(
                description=(
                    "The element_id of the scene this shot takes place in, chosen "
                    "ONLY from the provided scene catalog. Use null ONLY for a pure "
                    "black-screen / white-flash / pure-text transition with no physical "
                    "location (rare)."
                ),
            )
            view: str = Field(
                default="front",
                description=(
                    "Which rendered camera view of that scene best matches this shot's "
                    "camera direction: 'front' (the canonical establishing view) or "
                    "'back' (the reverse/opposite-side angle). Use 'front' unless the "
                    "shot is clearly a reverse angle AND the scene offers a 'back' view. "
                    "Must be one of the scene's available views."
                ),
            )

        class _SceneAnchorAssignments(BaseModel):
            assignments: List[_SceneAnchor] = Field(
                description="Exactly one entry per input shot, in input order.",
            )

        scene_lines = ["<SCENE_CATALOG>"]
        for s in scenes:
            if not isinstance(s, dict):
                continue
            eid = s.get("element_id", "")
            if not eid:
                continue
            name = s.get("name", "")
            slug = s.get("slugline", "") or ""
            desc = (s.get("description") or "").strip().replace("\n", " ")
            avail = sorted(views_by_id.get(str(eid), {"front"}))
            scene_lines.append(
                f"- {eid} | name: {name} | slugline: {slug} | views: {','.join(avail)}\n"
                f"    description: {desc}"
            )
        scene_lines.append("</SCENE_CATALOG>")
        scene_catalog = "\n".join(scene_lines)

        shot_lines = ["<SHOTS>"]
        for sh in shots:
            if not isinstance(sh, dict):
                continue
            shot_lines.append(
                f"[shot {sh.get('idx')}] {(sh.get('visual_desc') or '').strip()}"
            )
        shot_lines.append("</SHOTS>")
        shots_block = "\n".join(shot_lines)

        system_content = (
            "[Role]\n"
            "You are a film script supervisor doing SCENE BREAKDOWN for a storyboard.\n\n"
            "[Task]\n"
            "Given the full ordered list of shots and a catalog of pre-rendered scene "
            "(location) reference images, assign EXACTLY ONE scene to every shot — the "
            "physical location where that shot takes place — plus the best camera view.\n\n"
            "[How to decide the location]\n"
            "1. Read the shots IN ORDER as a continuous scene flow. A drama stays in one "
            "location across many consecutive shots; the location only changes when a shot "
            "clearly shows a NEW place (new room, interior↔exterior, an explicit move).\n"
            "2. Wide / establishing shots usually state the location explicitly — use them "
            "to fix the location for the surrounding run of shots.\n"
            "3. CRITICAL — tight close-ups, inserts, OTS, and dialogue shots often show "
            "almost no background. Do NOT invent a new location for them: they inherit the "
            "location of the shots immediately around them. Never switch to a different "
            "scene just because a close-up omits the environment.\n"
            "4. Pick the scene whose description (layout, props, lighting, indoor/outdoor) "
            "best matches. Match by environment, NOT by which characters are present.\n"
            "5. Choose scene_id ONLY from the catalog's element_ids. Never invent ids.\n"
            "6. Use null scene_id only for a true location-less transition (rare).\n\n"
            "[Camera view]\n"
            "Default 'view' is 'front'. Choose 'back' only when the shot is clearly a "
            "reverse angle of the same set AND that scene lists 'back' among its views.\n\n"
            "[Output]\n"
            "Return one assignment per shot, copying each shot's idx verbatim.\n\n"
            f"{build_schema_instruction(_SceneAnchorAssignments)}"
        )
        user_content = (
            f"{scene_catalog}\n\n{shots_block}\n\n"
            f"<VISUAL_STYLE>{style or ''}</VISUAL_STYLE>\n\n"
            "Assign one scene (+ view) to every shot above, preserving location "
            "continuity across consecutive shots."
        )

        messages = [
            {"role": "system", "content": system_content},
            {"role": "user", "content": user_content},
        ]

        resp: _SceneAnchorAssignments = await asyncio.wait_for(
            self.chat_model.ainvoke(messages=messages, response_format=_SceneAnchorAssignments),
            timeout=retry_timeout,
        )

        result: dict = {}
        for a in (resp.assignments or []):
            sid = a.scene_id
            if sid is not None and str(sid) not in valid_ids:
                # Hallucinated id → treat as "no anchor" so caller keeps fallback.
                sid = None
            view = (a.view or "front").strip().lower()
            allowed = views_by_id.get(str(sid), {"front"}) if sid else {"front"}
            if view not in allowed:
                view = "front"
            result[int(a.idx)] = {"scene_id": (str(sid) if sid else None), "view": view}
        return result


    @retry(stop=stop_after_attempt(3), after=after_func)
    async def decompose_visual_description(
        self,
        shot_brief_desc: ShotBriefDescription,
        characters: List[CharacterInScene],
        style: Optional[str] = None,
        retry_timeout: int = 1800,
        max_shot_duration: Optional[int] = None,
        reference_images: list = None,
        force_internal_cuts: bool = False,
        multi_panel_strategy: str = "grid2v",
        multiref_enabled: bool = False,
        available_key_elements: Optional[List[dict]] = None,
        max_reference_images: Optional[int] = None,
        language: Optional[str] = None,
    ) -> ShotDescription:
        """
        Decompose a shot brief into a full ShotDescription.

        Mode flags (mutually exclusive):
        - ``force_internal_cuts=True`` → 宫格生视频 (composite-grid / multi-keyframe).
          ``multi_panel_strategy`` selects route A (grid2v) vs B (keyframe2v).
        - ``multiref_enabled=True`` → 多参考生视频. ``available_key_elements`` is a list of
          dicts with at least ``element_id`` / ``type`` / ``name`` / ``description``,
          listed in the user prompt under ``<KEY_ELEMENTS_AVAILABLE>``.

        Both flags being True is invalid (the pipeline guards against this; this method
        treats ``multiref_enabled`` as taking priority and ignores ``force_internal_cuts``
        if both happen to be set).

        ``max_reference_images``: per-model cap on the number of reference images this
        video model accepts per shot (e.g. seedance_2_5=30, wan_3_0=10,
        minimax_h3=9). When known, two effects:
          1. Storyboard prompt gets a "Reference budget" snippet appended that tells
             the LLM the cap so it can plan keyframe2v cuts / multiref element lists
             accordingly (priority-ordered).
          2. keyframe2v cuts hard-cap is dynamically tightened to ``min(9, cap)`` —
             the validation/coercion logic at the end of this method enforces it.
          When ``None`` (no YAML declaration), behaviour is identical to pre-cap
          (i.e. 9 keyframe cuts max, no multiref bundle truncation).
        """
        visual_desc = shot_brief_desc.visual_desc.strip()

        def _char_block_line(char) -> str:
            line = f"{char.identifier_in_scene}: {char.static_features}"
            alias = (getattr(char, "speaker_alias", "") or "").strip()
            if alias:
                # 把稳定代称喂给 decompose LLM，[Speaker] 行规则要求逐字复制它，
                # 杜绝跨 shot 漂移（grid2v / keyframe2v / multiref 共用此块）。
                line += (
                    f"\n  speaker_alias（代称 — [Speaker] 行请逐字复制，禁止加抓痕/泪痕等瞬时状态）: {alias}"
                )
            return line

        characters_str = "\n".join(_char_block_line(char) for char in characters)
        style_str = style.strip() if style else ""

        # 获取格式说明并替换占位符
        format_instructions = build_schema_instruction(VisDescDecompositionResponse)

        # 选模板：根据 (mode, has_ref) 查表，每种模式都有自己独立的、自包含的 system prompt。
        # 优先级：multiref > keyframe2v > grid2v > standard。
        # multiref_enabled 与 force_internal_cuts 互斥（pipeline 层已校验，这里再兜一层
        # —— multiref 优先，进入 multiref 分支后忽略 force_internal_cuts）。
        _strategy_norm = (multi_panel_strategy or "grid2v").strip().lower()
        if multiref_enabled:
            mode = "multiref"
        elif force_internal_cuts and _strategy_norm == "keyframe2v":
            mode = "keyframe2v"
        elif force_internal_cuts:
            mode = "grid2v"
        else:
            mode = "standard"

        _DECOMPOSE_TPL_BY_MODE = {
            ("standard", False):   system_prompt_template_decompose_visual_description,
            ("standard", True):    system_prompt_template_decompose_visual_description_with_ref,
            ("grid2v", False):     _DECOMPOSE_SYSTEM_GRID2V,
            ("grid2v", True):      _DECOMPOSE_SYSTEM_GRID2V_WITH_REF,
            ("keyframe2v", False): _DECOMPOSE_SYSTEM_KEYFRAME2V,
            ("keyframe2v", True):  _DECOMPOSE_SYSTEM_KEYFRAME2V_WITH_REF,
            ("multiref", False):   _DECOMPOSE_SYSTEM_MULTIREF,
            ("multiref", True):    _DECOMPOSE_SYSTEM_MULTIREF_WITH_REF,
        }
        system_content = _DECOMPOSE_TPL_BY_MODE[(mode, bool(reference_images))].format(
            format_instructions=format_instructions
        )

        # Inject duration-aware guidelines when enabled
        if max_shot_duration is not None and max_shot_duration > 5:
            if max_shot_duration >= 11:
                duration_snippet = _DURATION_AWARE_DECOMPOSE_LONG.format(max_shot_duration=max_shot_duration)
            else:
                duration_snippet = _DURATION_AWARE_DECOMPOSE_MEDIUM.format(max_shot_duration=max_shot_duration)
            system_content = system_content.rstrip() + "\n" + duration_snippet

        # ── 注入 per-model 参考图数量上限（max_reference_images） ──
        # 仅对高级模式有意义；standard / grid2v 不受此 cap 影响（grid2v 始终发 1
        # 张合成图）。
        # - keyframe2v: 把硬上限从 9 收紧到 min(9, cap)；prompt 末尾追加一段说明，
        #   让 LLM 在规划阶段就受约束（later/more-specific instruction wins over
        #   the hard-coded "[2, 9]" range earlier in the prompt）。Sweet spot 与
        #   主 prompt 的 "N ∈ [2, 4]" 默认值保持一致——5–9 仍属于异常多切镜，
        #   需 LLM 在 motion_desc 里逐条列出 beat 才行（见主 prompt 的
        #   "[Cut count — HARD CONSTRAINT] Exceptional cases"）。
        # - multiref: prompt 末尾追加一段说明，告诉 LLM 当前模型最多 N 张参考图，
        #   超出会由 pipeline LLM 二次选；优先列出最关键的 element_ids。
        if max_reference_images is not None and max_reference_images > 0:
            if mode == "keyframe2v":
                effective_kf_cap = min(9, max_reference_images)
                sweet_spot_max = min(4, effective_kf_cap)
                system_content = system_content.rstrip() + "\n\n" + (
                    "[Reference budget for this video model — OVERRIDES the cut-count range above]\n"
                    f"The currently selected video model accepts at most "
                    f"**{max_reference_images}** reference images per shot. Each keyframe in "
                    f"`internal_cuts` becomes one independent reference image fed to the "
                    f"video model.\n"
                    f"Therefore the keyframe2v hard cap on `internal_cuts` is tightened to "
                    f"**{effective_kf_cap}** for this run.\n"
                    f"- Hard floor: 2 (unchanged).\n"
                    f"- Hard cap: {effective_kf_cap} (this REPLACES the earlier '9' you may "
                    f"have read in the [Internal cuts] block).\n"
                    f"- Sweet spot: 2–{sweet_spot_max} cuts (matches the main-prompt default range; "
                    f"N > {sweet_spot_max} is reserved for the exceptional multi-cut cases the main "
                    f"prompt enumerates).\n"
                    f"Returning more than {effective_kf_cap} cuts is invalid output and the "
                    f"pipeline will trim trailing cuts."
                )
            elif mode == "multiref":
                system_content = system_content.rstrip() + "\n\n" + (
                    "[Reference budget for this video model]\n"
                    f"The currently selected video model accepts at most "
                    f"**{max_reference_images}** reference images per shot. The pipeline "
                    f"assembles the bundle as `[front portrait of each visible character] + "
                    f"[scene element images] + [prop element images]`.\n"
                    f"If the total exceeds {max_reference_images}, an LLM-driven selector "
                    f"will pick the {max_reference_images} most narratively essential "
                    f"references after you finalise this output. Therefore: **list "
                    f"`key_element_ids` in strict order of narrative importance** "
                    f"(most important first), so the selector preserves the right ones if "
                    f"it has to drop tail entries. Likewise prefer the smallest sufficient "
                    f"set of scenes + props."
                )
            elif mode == "grid2v" and max_reference_images < 9:
                # grid2v 实际把每个格子作为一张独立 refimg2v 参考图下发（非单张合成图）。
                # 低上限模型（cap < 9）无法容纳 3×3 的 9 张，强制只用 2×2。
                system_content = system_content.rstrip() + "\n\n" + (
                    "[Reference budget for this video model — OVERRIDES the cut-count rule above]\n"
                    f"The currently selected video model accepts at most "
                    f"**{max_reference_images}** reference images per shot, and this grid2v "
                    f"pipeline feeds **each grid cell as a separate reference image**. A 3×3 "
                    f"(9-cell) grid would exceed this limit, so the 3×3 option is **DISABLED** "
                    f"for this run.\n"
                    f"**You MUST output EXACTLY 4 cuts (2×2) for every shot — never 9.** "
                    f"Select the 4 most informative moments (start / middle-1 / middle-2 / end)."
                )
            # standard: 不注入（走 ff/lf 路径，与 cap 无关）

        # Inject target-dialogue-language override when a non-default language is requested.
        _lang_block = _build_target_dialogue_language_block(language, for_decompose=True)
        if _lang_block:
            system_content = system_content.rstrip() + "\n\n" + _lang_block

        # multiref / grid 模式额外的用户消息块：列出 task-level 已抽取的 element_ids，
        # 帮助 LLM 在 key_element_ids 字段里挑选合法 id（pipeline 之后还会做白名单过滤）。
        # multiref：scenes + props 全列；grid（force_internal_cuts=True 且非 multiref）：
        # _extract_key_elements 已 scenes_only 过滤，registry 仅含场景。
        key_elements_block = ""
        valid_element_ids: set = set()
        _grid_anchor_mode = (force_internal_cuts and not multiref_enabled)
        if (multiref_enabled or _grid_anchor_mode) and available_key_elements:
            lines = ["<KEY_ELEMENTS_AVAILABLE>"]
            for el in available_key_elements:
                eid = el.get("element_id", "")
                etype = el.get("type", "")
                ename = el.get("name", "")
                edesc = (el.get("description") or "").strip().replace("\n", " ")
                if not eid:
                    continue
                # grid 路线：仅暴露 scene 给 LLM；multiref：scene + prop 都暴露。
                if _grid_anchor_mode and etype != "scene":
                    continue
                valid_element_ids.add(eid)
                lines.append(f"- [{etype}] {eid} | {ename}: {edesc}")
            lines.append("</KEY_ELEMENTS_AVAILABLE>")
            key_elements_block = "\n".join(lines)

        if reference_images:
            from dramachain_agent.utils.image import build_multimodal_script_content
            multimodal_content = build_multimodal_script_content(visual_desc, reference_images, wrap_tag="VISUAL_DESC")
            remaining_text = human_prompt_template_decompose_visual_description_with_ref.format(
                characters_str=characters_str, style_str=style_str,
            )
            if key_elements_block:
                remaining_text = remaining_text + "\n\n" + key_elements_block
            if isinstance(multimodal_content, list):
                multimodal_content.append({"type": "text", "text": remaining_text})
                user_content = multimodal_content
            else:
                user_content = multimodal_content + remaining_text
        else:
            user_content = human_prompt_template_decompose_visual_description.format(
                visual_desc=visual_desc,
                characters_str=characters_str,
                style_str=style_str,
            )
            if key_elements_block:
                user_content = user_content + "\n\n" + key_elements_block

        messages = [
            {"role": "system", "content": system_content},
            {"role": "user", "content": user_content},
        ]

        decomposition: VisDescDecompositionResponse = await asyncio.wait_for(
            self.chat_model.ainvoke(messages=messages, response_format=VisDescDecompositionResponse),
            timeout=retry_timeout,
        )

        # multiref 模式：强制 internal_cuts=[] 并把 LLM 返回的 key_element_ids 过滤到
        # 任务级合法集合内（防御性，避免幻觉 id 进入下游）。
        if multiref_enabled:
            decomposition.internal_cuts = []
            if valid_element_ids:
                filtered = [
                    eid for eid in (decomposition.key_element_ids or [])
                    if eid in valid_element_ids
                ]
                if len(filtered) != len(decomposition.key_element_ids or []):
                    print(
                        f"⚠️ [storyboard] shot {shot_brief_desc.idx}: multiref dropped "
                        f"{len(decomposition.key_element_ids or []) - len(filtered)} "
                        f"hallucinated key_element_id(s); kept {filtered}"
                    )
                decomposition.key_element_ids = filtered
            else:
                # 没有可用 element 时直接清空
                decomposition.key_element_ids = []
        elif _grid_anchor_mode:
            # grid 路线：保留 internal_cuts（force_internal_cuts 主路径），
            # 只对 key_element_ids 做白名单过滤 + 截断到 ≤ 1。
            raw_ids = list(decomposition.key_element_ids or [])
            if valid_element_ids:
                filtered = [eid for eid in raw_ids if eid in valid_element_ids]
            else:
                filtered = []
            # grid 路线每 shot 最多 1 个 scene_id（[Scene anchor] 硬约束）。
            if len(filtered) > 1:
                print(
                    f"⚠️ [storyboard] shot {shot_brief_desc.idx}: grid mode received "
                    f"{len(filtered)} scene_ids, truncating to first one: {filtered[0]}"
                )
                filtered = filtered[:1]
            if filtered != raw_ids:
                dropped = len(raw_ids) - len(filtered)
                if dropped > 0:
                    print(
                        f"ℹ️  [storyboard] shot {shot_brief_desc.idx}: grid mode dropped "
                        f"{dropped} invalid/extra key_element_id(s); kept {filtered}"
                    )
            decomposition.key_element_ids = filtered

        # 处理可选 internal_cuts：≥ 2 才生效，强制按 cut_idx 升序去重并重排为 0..N-1
        cuts_raw = list(decomposition.internal_cuts or [])
        validated_cuts: Optional[List[dict]] = None
        if len(cuts_raw) >= 2:
            seen_idx = set()
            sorted_cuts = sorted(cuts_raw, key=lambda c: c.cut_idx)
            normalized: List[dict] = []
            for new_idx, c in enumerate(sorted_cuts):
                if c.cut_idx in seen_idx:
                    continue
                seen_idx.add(c.cut_idx)
                d = c.model_dump()
                d["cut_idx"] = new_idx  # 重排为连续 0..N-1
                normalized.append(d)
            if len(normalized) >= 2:
                validated_cuts = normalized

        # force_internal_cuts 模式：LLM 没听话（只返回 0 / 1 个）时，
        # 兜底拆出至少 2 个 cut，绝不让该 shot 退回到 ff/lf 路径。
        # 注意：advanced 模式（grid2v / keyframe2v）的新 prompt 不再要求 LLM 输出
        # ff_desc / lf_desc（这两个字段在该模式下为 None），所以兜底数据源必须用
        # shot_brief_desc.visual_desc（输入决定参数，永远非空）。
        if force_internal_cuts and (not validated_cuts):
            print(
                f"⚠️ [storyboard] shot {shot_brief_desc.idx}: force_internal_cuts=True "
                f"but LLM returned {len(cuts_raw)} cuts; falling back to "
                f"visual_desc-derived 2-cut split."
            )
            brief_visual = shot_brief_desc.visual_desc or ""
            validated_cuts = [
                {
                    "cut_idx": 0,
                    "visual_desc": brief_visual,
                    "vis_char_idxs": [],
                    "motion_desc": None,
                    "audio_desc": None,
                },
                {
                    "cut_idx": 1,
                    "visual_desc": brief_visual,
                    "vis_char_idxs": [],
                    "motion_desc": decomposition.motion_desc,
                    "audio_desc": None,
                },
            ]
            # 若 LLM 返回了 1 个 cut，把它放进首位，brief.visual_desc 凑后面，避免完全丢弃
            if len(cuts_raw) == 1:
                first_cut = cuts_raw[0].model_dump()
                first_cut["cut_idx"] = 0
                validated_cuts = [
                    first_cut,
                    {
                        "cut_idx": 1,
                        "visual_desc": brief_visual,
                        "vis_char_idxs": [],
                        "motion_desc": decomposition.motion_desc,
                        "audio_desc": None,
                    },
                ]

        # 路线 A (grid2v 业务策略) 硬约束：cuts 数量必须严格为 4 或 9（合成图固定 2×2 / 3×3 网格）。
        # LLM 不听话时这里强制 trim 或 pad 到最近的合法值。
        # 参考图上限约束：grid2v 把每个格子作为一张独立 refimg2v 参考图下发，3×3=9 张
        # 会超过低上限模型（cap < 9）。当 max_reference_images < 9 时禁用 3×3，
        # 强制收敛到 4（2×2），9 也一并 trim 到 4。
        if force_internal_cuts and _strategy_norm == "grid2v" and validated_cuts:
            _grid_allow_9 = (not max_reference_images) or (max_reference_images >= 9)
            _grid_valid = (4, 9) if _grid_allow_9 else (4,)
            n = len(validated_cuts)
            if n not in _grid_valid:
                if not _grid_allow_9:
                    target = 4   # 低上限模型：只允许 2×2
                elif n <= 6:
                    target = 4   # 2 / 3 / 5 / 6 → 4
                else:
                    target = 9   # 7 / 8 / 10+ → 9
                print(
                    f"⚠️ [storyboard] shot {shot_brief_desc.idx}: grid2v (route A, "
                    f"composite image) requires cuts ∈ {_grid_valid} but LLM produced {n}; "
                    f"coercing to {target}."
                )
                if n > target:
                    # trim：保留前 target 个，丢弃尾部多余的
                    validated_cuts = validated_cuts[:target]
                else:
                    # pad：优先用最后一个已有 cut 的 visual_desc，其次用 brief.visual_desc
                    # （advanced 模式不再有 lf_desc 可用作 fallback）
                    last = validated_cuts[-1] if validated_cuts else None
                    brief_visual = shot_brief_desc.visual_desc or ""
                    pad_visual = (
                        brief_visual
                        if not last
                        else last.get("visual_desc") or brief_visual
                    )
                    pad_chars = list(last.get("vis_char_idxs") or []) if last else []
                    while len(validated_cuts) < target:
                        validated_cuts.append({
                            "cut_idx": len(validated_cuts),
                            "visual_desc": pad_visual,
                            "vis_char_idxs": pad_chars,
                            "motion_desc": None,
                            "audio_desc": None,
                        })
                # 重排 cut_idx 为 0..target-1
                for i, c in enumerate(validated_cuts):
                    c["cut_idx"] = i

        # 路线 B (keyframe2v 业务策略) 硬约束：cuts 数量必须在 [2, 9] 范围内（N 张独立关键帧，
        # LLM 自定 N）。LLM 给少了（0 / 1 不合法 — keyframe2v 至少要 2 张关键帧才能形成
        # "起始 → 结束" 的最小时序）补到 2；超过 9 截到 9。
        # 注意：N=2 是合法值——一个连续运镜 / 单一动作的 shot（如"角色从门口走到桌前"）
        # 应该只用 2 张关键帧（起始 + 结束），让 video 模型 interpolate 中间过程；
        # 而不是被 padding 到 3 张造成多余的独立生图风险。下游 pipeline 已支持 N=2
        # （pipelines/script2video_pipeline.py 的 keyframe2v 路径只要求 len(cuts) >= 2）。
        if force_internal_cuts and _strategy_norm == "keyframe2v" and validated_cuts:
            # 路线 B 硬上限：2 ≤ N ≤ min(9, max_reference_images)
            # 当 max_reference_images 未声明（None / 0）时退化为 9（与改造前等价）。
            _kf_hard_cap = (
                min(9, max_reference_images)
                if (max_reference_images and max_reference_images > 0)
                else 9
            )
            n = len(validated_cuts)
            if n < 2 or n > _kf_hard_cap:
                target = 2 if n < 2 else _kf_hard_cap
                print(
                    f"⚠️ [storyboard] shot {shot_brief_desc.idx}: keyframe2v (route B, "
                    f"N independent keyframes) requires cuts ∈ [2, {_kf_hard_cap}] but LLM "
                    f"produced {n}; coercing to {target}."
                )
                if n > target:
                    validated_cuts = validated_cuts[:target]
                else:
                    # pad：优先用最后一个已有 cut 的 visual_desc，其次用 brief.visual_desc
                    last = validated_cuts[-1] if validated_cuts else None
                    brief_visual = shot_brief_desc.visual_desc or ""
                    pad_visual = (
                        brief_visual
                        if not last
                        else last.get("visual_desc") or brief_visual
                    )
                    pad_chars = list(last.get("vis_char_idxs") or []) if last else []
                    while len(validated_cuts) < target:
                        validated_cuts.append({
                            "cut_idx": len(validated_cuts),
                            "visual_desc": pad_visual,
                            "vis_char_idxs": pad_chars,
                            "motion_desc": None,
                            "audio_desc": None,
                        })
                for i, c in enumerate(validated_cuts):
                    c["cut_idx"] = i

        return ShotDescription(
            idx=shot_brief_desc.idx,
            is_last=shot_brief_desc.is_last,
            cam_idx=shot_brief_desc.cam_idx,
            visual_desc=shot_brief_desc.visual_desc,
            variation_type=decomposition.variation_type,
            variation_reason=decomposition.variation_reason,
            ff_desc=decomposition.ff_desc,
            ff_vis_char_idxs=decomposition.ff_vis_char_idxs,
            lf_desc=decomposition.lf_desc,
            lf_vis_char_idxs=decomposition.lf_vis_char_idxs,
            motion_desc=decomposition.motion_desc,
            audio_desc=shot_brief_desc.audio_desc,
            internal_cuts=validated_cuts,
            key_element_ids=list(decomposition.key_element_ids or []),
        )


    async def regenerate_motion_desc(
        self,
        ff_desc: str,
        lf_desc: str,
        visual_desc: str,
        ff_edit_prompt: str = "",
        lf_edit_prompt: str = "",
        retry_timeout: int = 1800,
    ) -> dict:
        """Regenerate motion_desc + variation_type after a HITL frame edit.

        Returns dict with keys ``motion_desc`` and ``variation_type``.
        Both ``ff_edit_prompt`` and ``lf_edit_prompt`` may be non-empty when
        the user has edited both frames in separate edit sessions.
        """

        class CascadeResponse(BaseModel):
            motion_desc: str = Field(
                description="The motion description connecting the first frame to the last frame."
            )
            variation_type: Literal["large", "medium", "small"] = Field(
                description=(
                    "Degree of visual change between the first and last frame: "
                    "'large' = dramatic composition/subject change, "
                    "'medium' = moderate change, "
                    "'small' = subtle change / nearly static."
                )
            )

        edit_blocks = []
        if ff_edit_prompt:
            edit_blocks.append(
                f"<USER_EDIT_FIRST_FRAME>\n"
                f"The user manually edited the first-frame with the following generation "
                f"prompt (may differ from the original FIRST_FRAME description above):\n"
                f"{ff_edit_prompt.strip()}\n"
                f"</USER_EDIT_FIRST_FRAME>"
            )
        if lf_edit_prompt:
            edit_blocks.append(
                f"<USER_EDIT_LAST_FRAME>\n"
                f"The user manually edited the last-frame with the following generation "
                f"prompt (may differ from the original LAST_FRAME description above):\n"
                f"{lf_edit_prompt.strip()}\n"
                f"</USER_EDIT_LAST_FRAME>"
            )
        edit_context = ("\n\n" + "\n\n".join(edit_blocks)) if edit_blocks else ""

        system_content = (
            "You are a professional visual text analyst specialising in cinematic shot narration.\n\n"
            "[Task]\n"
            "Given the original visual description of a shot, its first-frame and last-frame "
            "descriptions, and optional user-edit context, generate:\n"
            "1. A concise and accurate motion description that bridges the two frames "
            "(accounting for the user's edits if present).\n"
            "2. The variation_type indicating the degree of visual change.\n\n"
            "The motion description must cover all camera movements (static, push-in, pan, "
            "track, etc.) and on-screen element movements (character actions, object "
            "displacement, lighting changes).\n"
            "Do NOT use character names directly — refer to characters by their visible "
            "features (clothing, hair, etc.).\n"
            "Output language fidelity (MUST): all non-dialogue narrative text (camera "
            "movement, environment, character actions, `variation_reason`) **must** be "
            "written in the same language as the input <VISUAL_DESC> / <FIRST_FRAME> / "
            "<LAST_FRAME>, regardless of the language of these instructions. If the "
            "inputs are in Chinese, write the motion description in Chinese (e.g., "
            "\"镜头缓缓推进，穿西装的男子转身面向镜头\"), NOT English. Embedded dialogue "
            "inside `says: \"...\"` is the only exception: it preserves the exact "
            "language as in the input, which may differ from the narrative language.\n\n"
            "[Output]\n"
            f"{build_schema_instruction(CascadeResponse)}"
        )

        user_content = (
            f"<VISUAL_DESC>\n{visual_desc.strip()}\n</VISUAL_DESC>\n\n"
            f"<FIRST_FRAME>\n{ff_desc.strip()}\n</FIRST_FRAME>\n\n"
            f"<LAST_FRAME>\n{lf_desc.strip()}\n</LAST_FRAME>"
            f"{edit_context}"
        )

        messages = [
            {"role": "system", "content": system_content},
            {"role": "user", "content": user_content},
        ]

        result: CascadeResponse = await asyncio.wait_for(
            self.chat_model.ainvoke(messages=messages, response_format=CascadeResponse),
            timeout=retry_timeout,
        )
        return {
            "motion_desc": result.motion_desc,
            "variation_type": result.variation_type,
        }
