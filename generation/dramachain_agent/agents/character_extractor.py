from typing import List

from dramachain_agent.interfaces import CharacterInScene
from pydantic import BaseModel, Field
from tenacity import retry, stop_after_attempt
from dramachain_agent.utils.retry import after_func

system_prompt_template_extract_characters = \
"""
[Role]
You are a top-tier movie script analysis expert.

[Task]
Your task is to analyze the provided script and extract all relevant character information.

[Input]
You will receive a script enclosed within <SCRIPT> and </SCRIPT>.

Below is a simple example of the input:

<SCRIPT>
A young woman sits alone at a table, staring out the window. She takes a sip of her coffee and sighs. The liquid is no longer warm, just a bitter reminder of the time that has passed. Outside, the world moves in a blur of hurried footsteps and distant car horns, but inside the quiet café, time feels thick and heavy.
Her finger traces the rim of the ceramic mug, following the imperfect circle over and over. The decision she had to make was supposed to be simple—a mere checkbox on the form of her life. Yesor No. Stayor Go. Yet, it had rooted itself in her chest, a tangled knot of fear and longing.
</SCRIPT>

[Output]
{format_instructions}


[Guidelines]
- Ensure that the language of all output values(not include keys) matches that used in the script.
- Group all name aliases/pronouns referring to the same entity **at the same life stage** under one character entry (e.g., "Alice" / "the young woman" / "she" for the same adult person). Select the most appropriate name as the character's identifier. If the person is a real famous person, the real person's name should be retained (e.g., Elon Musk, Bill Gates).
- **Unique identifier (MUST):** Every entry's `identifier_in_scene` **must be unique across the whole output list**. Downstream stages (portrait directories, portrait registry, image-generation prompts) key by this field — duplicate identifiers cause portrait-directory collisions, file overwrites, and prompt/image mismatches. If the same real-world person appears at clearly distinct life stages or ages (e.g., a childhood flashback vs the adult present) as separate visual identities requiring independent portraits, you MAY output multiple entries for that person, but each entry's `identifier_in_scene` MUST be distinguishable — append an age / life-stage qualifier such as `角色A（成年）` vs `角色A（7岁童年）`, or `Alice (adult)` vs `Alice (young, age 7)`. Never output two entries that share the exact same `identifier_in_scene` string. When in doubt, prefer **one consolidated entry** per person rather than splitting.
- `idx` values must be unique, contiguous integers starting at 0 (0, 1, 2, …) — no duplicates, no gaps.
- If the character's name is not mentioned, you can use reasonable pronouns to refer to them, including using their occupation or notable physical traits. For example, "the young woman" or "the barista".
- For background characters in the script, you do not need to consider them as individual characters.
- If a character's traits are not described or only partially outlined in the script, you need to design plausible features based on the context to make their characteristics more complete and detailed, ensuring they are vivid and evocative.
- In `static_features`, describe the character's physical appearance, physique, **clothing, and accessories** — treat these as relatively stable visual attributes across scenes. In `dynamic_features`, describe **only the character's actions, posture, and any items they are actively holding or interacting with** in this specific scene. Clothing and accessories MUST NOT appear in `dynamic_features`.
- Don't include any information about the character's personality, role, or relationships with others in either static or dynamic features.
- When designing character features, within reasonable limits, different character appearances should be made more distinct from each other.
- The description of characters should be detailed, avoiding the use of abstract terms. Instead, employ descriptions that can be visualized—such as specific clothing colors and concrete physical traits (e.g., large eyes, a high nose bridge).
- For EVERY visible character, also fill `voice_style`: a one-line, comma-separated ENGLISH descriptor of the character's speaking VOICE timbre (never the dialogue content), inferred from their age / gender / build / temperament. Compose it from these axes in order, omitting any that do not apply: gender, age band, pitch, timbre, voice weight, breathiness, raspiness, nasality, articulation. Make distinct characters' voices distinguishable. Example: `voice_style: "male voice, young adult voice, medium-low pitch, warm timbre, medium voice, breathy voice, slightly raspy voice, no nasal, relaxed articulation"`. Leave it empty only for characters who are not visible / never speak.
- For EVERY visible character, also fill `speaker_alias`: a SHORT, STABLE visual reference phrase (代称) in the SAME language as the script, used verbatim as the speaker reference downstream. Compose it ONLY from the character's PERMANENT visual attributes already in `static_features` (signature clothing / silhouette / build / age band), e.g. `身着深色锦袍、头戴冠冕的高大男子` or `穿浅灰T恤、扎马尾的年轻女子`. It MUST be distinguishing yet completely stable across the whole script: **NEVER include transient / scene-specific state** (injuries, scratches, blood, dirt, tears, sweat, posture, expression, or items momentarily held — those belong only to a single scene). Keep it to one concise noun phrase (≤ 30 characters preferred). Leave it empty only for characters who never speak.
"""

human_prompt_template_extract_characters = \
"""
<SCRIPT>
{script}
</SCRIPT>
"""

# ── Independent prompt for scripts WITH reference images ──
system_prompt_template_extract_characters_with_ref = \
"""
[Role]
You are a top-tier movie script analysis expert.

[Task]
Your task is to analyze the provided script and extract all relevant character information.
The script text contains standardized image references in the form script_reference_image_N, which correspond to uploaded reference images shown in the multimodal input. When analyzing characters, pay close attention to visual details from these reference images (clothing, appearance, facial features, accessories, etc.) and incorporate them into the character descriptions.

[Input]
You will receive a script enclosed within <SCRIPT> and </SCRIPT>, along with reference images.

Below is a simple example of the input:

<SCRIPT>
A young woman sits alone at a table, staring out the window. She takes a sip of her coffee and sighs. The liquid is no longer warm, just a bitter reminder of the time that has passed. Outside, the world moves in a blur of hurried footsteps and distant car horns, but inside the quiet café, time feels thick and heavy.
Her finger traces the rim of the ceramic mug, following the imperfect circle over and over. The decision she had to make was supposed to be simple—a mere checkbox on the form of her life. Yesor No. Stayor Go. Yet, it had rooted itself in her chest, a tangled knot of fear and longing.
</SCRIPT>

[Output]
{format_instructions}


[Guidelines]
- Ensure that the language of all output values(not include keys) matches that used in the script.
- Group all name aliases/pronouns referring to the same entity **at the same life stage** under one character entry (e.g., "Alice" / "the young woman" / "she" for the same adult person). Select the most appropriate name as the character's identifier. If the person is a real famous person, the real person's name should be retained (e.g., Elon Musk, Bill Gates).
- **Unique identifier (MUST):** Every entry's `identifier_in_scene` **must be unique across the whole output list**. Downstream stages (portrait directories, portrait registry, image-generation prompts) key by this field — duplicate identifiers cause portrait-directory collisions, file overwrites, and prompt/image mismatches. If the same real-world person appears at clearly distinct life stages or ages (e.g., a childhood flashback vs the adult present) as separate visual identities requiring independent portraits, you MAY output multiple entries for that person, but each entry's `identifier_in_scene` MUST be distinguishable — append an age / life-stage qualifier such as `角色A（成年）` vs `角色A（7岁童年）`, or `Alice (adult)` vs `Alice (young, age 7)`. Never output two entries that share the exact same `identifier_in_scene` string. When in doubt, prefer **one consolidated entry** per person rather than splitting.
- `idx` values must be unique, contiguous integers starting at 0 (0, 1, 2, …) — no duplicates, no gaps.
- If the character's name is not mentioned, you can use reasonable pronouns to refer to them, including using their occupation or notable physical traits. For example, "the young woman" or "the barista".
- For background characters in the script, you do not need to consider them as individual characters.
- If a character's traits are not described or only partially outlined in the script, you need to design plausible features based on the context to make their characteristics more complete and detailed, ensuring they are vivid and evocative. When reference images are available, prioritize visual details observed from the images over imagined features.
- In `static_features`, describe the character's physical appearance, physique, **clothing, and accessories** — treat these as relatively stable visual attributes across scenes. In `dynamic_features`, describe **only the character's actions, posture, and any items they are actively holding or interacting with** in this specific scene. Clothing and accessories MUST NOT appear in `dynamic_features`.
- Don't include any information about the character's personality, role, or relationships with others in either static or dynamic features.
- When designing character features, within reasonable limits, different character appearances should be made more distinct from each other.
- The description of characters should be detailed, avoiding the use of abstract terms. Instead, employ descriptions that can be visualized—such as specific clothing colors and concrete physical traits (e.g., large eyes, a high nose bridge).
- For EVERY visible character, also fill `voice_style`: a one-line, comma-separated ENGLISH descriptor of the character's speaking VOICE timbre (never the dialogue content), inferred from their age / gender / build / temperament. Compose it from these axes in order, omitting any that do not apply: gender, age band, pitch, timbre, voice weight, breathiness, raspiness, nasality, articulation. Make distinct characters' voices distinguishable. Example: `voice_style: "male voice, young adult voice, medium-low pitch, warm timbre, medium voice, breathy voice, slightly raspy voice, no nasal, relaxed articulation"`. Leave it empty only for characters who are not visible / never speak.
- For EVERY visible character, also fill `speaker_alias`: a SHORT, STABLE visual reference phrase (代称) in the SAME language as the script, used verbatim as the speaker reference downstream. Compose it ONLY from the character's PERMANENT visual attributes already in `static_features` (signature clothing / silhouette / build / age band), e.g. `身着深色锦袍、头戴冠冕的高大男子` or `穿浅灰T恤、扎马尾的年轻女子`. It MUST be distinguishing yet completely stable across the whole script: **NEVER include transient / scene-specific state** (injuries, scratches, blood, dirt, tears, sweat, posture, expression, or items momentarily held — those belong only to a single scene). Keep it to one concise noun phrase (≤ 30 characters preferred). Leave it empty only for characters who never speak.
- When the script references images (script_reference_image_N), carefully examine the corresponding uploaded images and use the visual information to enrich character descriptions with accurate, observed details.
"""

human_prompt_template_extract_characters_with_ref = \
"""
Please analyze the following screenplay (which may reference uploaded images as script_reference_image_N) and extract all characters with detailed visual descriptions:

<SCRIPT>
{script}
</SCRIPT>
"""


class ExtractCharactersResponse(BaseModel):
    characters: List[CharacterInScene] = Field(
        ..., description="A list of characters extracted from the script."
    )


# ── Voice-style backfill (用于复用/继承角色缺 voice_style 时补齐) ──────────────
system_prompt_template_voice_styles = \
"""
[Role]
You are a casting / voice-direction assistant.

[Task]
For EACH character listed under <CHARACTERS>, infer a speaking VOICE timbre
descriptor (NOT what they say) from their visual description / implied age,
gender, build and temperament.

[Output]
{format_instructions}

[Guidelines]
- Produce exactly one entry per input character, echoing its `identifier_in_scene` verbatim.
- `voice_style` MUST be a single line, comma-separated, in ENGLISH, composed from these axes IN ORDER, omitting any that do not apply: gender (e.g. 'male voice' / 'female voice'), age band ('child voice' / 'young adult voice' / 'middle-aged voice' / 'elderly voice'), pitch ('low pitch' / 'medium-low pitch' / 'medium pitch' / 'high pitch'), timbre ('warm timbre' / 'bright timbre' / 'cold timbre'), voice weight ('thin voice' / 'medium voice' / 'heavy voice'), breathiness ('breathy voice' / 'clear voice'), raspiness ('slightly raspy voice' / 'smooth voice'), nasality ('nasal' / 'no nasal'), articulation ('relaxed articulation' / 'crisp articulation').
- Example: "male voice, young adult voice, medium-low pitch, warm timbre, medium voice, breathy voice, slightly raspy voice, no nasal, relaxed articulation".
- Make different characters' voices reasonably distinguishable from each other.
"""

human_prompt_template_voice_styles = \
"""
<CHARACTERS>
{characters_block}
</CHARACTERS>
"""


class VoiceStyleEntry(BaseModel):
    identifier_in_scene: str = Field(description="Echo the character's identifier verbatim.")
    voice_style: str = Field(description="One-line comma-separated English voice timbre descriptor.")


class VoiceStylesResponse(BaseModel):
    voices: List[VoiceStyleEntry] = Field(
        ..., description="One voice_style entry per input character."
    )


# ── Speaker-alias backfill (用于复用/继承角色或旧 characters.json 缺 speaker_alias 时补齐) ──
system_prompt_template_speaker_aliases = \
"""
[Role]
You are a continuity / casting assistant.

[Task]
For EACH character listed under <CHARACTERS>, produce a `speaker_alias` — a SHORT,
STABLE visual reference phrase (代称) used verbatim as the speaker reference in the
downstream video pipeline.

[Output]
{format_instructions}

[Guidelines]
- Produce exactly one entry per input character, echoing its `identifier_in_scene` verbatim.
- `speaker_alias` MUST be in the SAME language as the character's visual description.
- Compose it ONLY from the character's PERMANENT visual attributes (signature clothing /
  silhouette / build / age band) drawn from the provided visual description, e.g.
  `身着深色锦袍、头戴冠冕的高大男子` or `穿浅灰T恤、扎马尾的年轻女子`.
- It MUST be distinguishing yet completely STABLE: **NEVER include transient / scene-specific
  state** such as injuries, scratches, blood, dirt, tears, sweat, posture, facial expression,
  or items momentarily held.
- Keep it to a single concise noun phrase (≤ 30 characters preferred).
- Make different characters' aliases distinguishable from each other.
"""

human_prompt_template_speaker_aliases = \
"""
<CHARACTERS>
{characters_block}
</CHARACTERS>
"""


class SpeakerAliasEntry(BaseModel):
    identifier_in_scene: str = Field(description="Echo the character's identifier verbatim.")
    speaker_alias: str = Field(description="Short, stable visual reference phrase (代称), permanent attributes only.")


class SpeakerAliasesResponse(BaseModel):
    aliases: List[SpeakerAliasEntry] = Field(
        ..., description="One speaker_alias entry per input character."
    )



class CharacterExtractor:
    def __init__(
        self,
        chat_model,
    ):
        self.chat_model = chat_model

    @retry(
        stop=stop_after_attempt(3),
        after=after_func,
    )
    async def extract_characters(self, script: str, reference_images: list = None) -> List[CharacterInScene]:

        from dramachain_agent.utils.structured_output import build_schema_instruction
        format_instructions = build_schema_instruction(ExtractCharactersResponse)

        if reference_images:
            from dramachain_agent.utils.image import build_multimodal_script_content
            system_content = system_prompt_template_extract_characters_with_ref.format(
                format_instructions=format_instructions
            )
            multimodal_content = build_multimodal_script_content(script, reference_images)
            remaining_text = human_prompt_template_extract_characters_with_ref.format(script="")
            remaining_text = remaining_text.replace("<SCRIPT>\n\n</SCRIPT>", "").strip()
            if isinstance(multimodal_content, list):
                if remaining_text:
                    multimodal_content.insert(0, {"type": "text", "text": remaining_text})
                user_content = multimodal_content
            else:
                user_content = (remaining_text + "\n\n" + multimodal_content) if remaining_text else multimodal_content
        else:
            # 替换 system prompt 中的占位符
            system_content = system_prompt_template_extract_characters.format(
                format_instructions=format_instructions
            )
            user_content = human_prompt_template_extract_characters.format(script=script)

        # 使用统一适配器，支持 LangChain 和 ChatClient 两种模式
        messages = [
            {"role": "system", "content": system_content},
            {"role": "user", "content": user_content},
        ]

        response: ExtractCharactersResponse = await self.chat_model.ainvoke(
            messages=messages,
            response_format=ExtractCharactersResponse
        )

        return response.characters

    @retry(
        stop=stop_after_attempt(3),
        after=after_func,
    )
    async def generate_voice_styles(self, characters: List[CharacterInScene]) -> dict:
        """为缺少 ``voice_style`` 的（可见）角色补齐音色描述。

        典型场景：复用/继承自旧集的角色——旧 characters.json 没有 voice_style
        字段，继承后该字段为空。本方法只针对 ``is_visible`` 且 voice_style 为空的
        角色调用一次 LLM，按其外观/年龄/气质推断音色。

        Returns:
            ``{identifier_in_scene: voice_style}`` 仅含本次补齐的角色；无需补齐时返回 {}。
        """
        targets = [
            c for c in characters
            if getattr(c, "is_visible", True) and not (getattr(c, "voice_style", "") or "").strip()
        ]
        if not targets:
            return {}

        from dramachain_agent.utils.structured_output import build_schema_instruction
        format_instructions = build_schema_instruction(VoiceStylesResponse)

        block_lines = []
        for c in targets:
            sf = (c.static_features or "").strip() or "(no visual description)"
            block_lines.append(f"- identifier_in_scene: {c.identifier_in_scene}\n  visual: {sf}")
        characters_block = "\n".join(block_lines)

        messages = [
            {"role": "system", "content": system_prompt_template_voice_styles.format(
                format_instructions=format_instructions
            )},
            {"role": "user", "content": human_prompt_template_voice_styles.format(
                characters_block=characters_block
            )},
        ]

        response: VoiceStylesResponse = await self.chat_model.ainvoke(
            messages=messages,
            response_format=VoiceStylesResponse,
        )

        valid_ids = {c.identifier_in_scene for c in targets}
        result: dict = {}
        for entry in (response.voices or []):
            ident = (entry.identifier_in_scene or "").strip()
            vs = (entry.voice_style or "").strip()
            if ident in valid_ids and vs:
                result[ident] = vs
        return result

    @retry(
        stop=stop_after_attempt(3),
        after=after_func,
    )
    async def generate_speaker_aliases(self, characters: List[CharacterInScene]) -> dict:
        """为缺少 ``speaker_alias`` 的（可见）角色补齐稳定代称（一次 LLM 调用）。

        典型场景：复用/继承自旧集的角色，或在 speaker_alias 字段上线之前生成的
        characters.json——这些角色 speaker_alias 为空。本方法按其外观/年龄推断一个
        只含**永久视觉属性**的紧凑代称（不含抓痕、泪痕等随场景变化的瞬时状态）。

        Returns:
            ``{identifier_in_scene: speaker_alias}`` 仅含本次补齐的角色；无需补齐时返回 {}。
        """
        targets = [
            c for c in characters
            if getattr(c, "is_visible", True) and not (getattr(c, "speaker_alias", "") or "").strip()
        ]
        if not targets:
            return {}

        from dramachain_agent.utils.structured_output import build_schema_instruction
        format_instructions = build_schema_instruction(SpeakerAliasesResponse)

        block_lines = []
        for c in targets:
            sf = (c.static_features or "").strip() or "(no visual description)"
            block_lines.append(f"- identifier_in_scene: {c.identifier_in_scene}\n  visual: {sf}")
        characters_block = "\n".join(block_lines)

        messages = [
            {"role": "system", "content": system_prompt_template_speaker_aliases.format(
                format_instructions=format_instructions
            )},
            {"role": "user", "content": human_prompt_template_speaker_aliases.format(
                characters_block=characters_block
            )},
        ]

        response: SpeakerAliasesResponse = await self.chat_model.ainvoke(
            messages=messages,
            response_format=SpeakerAliasesResponse,
        )

        valid_ids = {c.identifier_in_scene for c in targets}
        result: dict = {}
        for entry in (response.aliases or []):
            ident = (entry.identifier_in_scene or "").strip()
            alias = (entry.speaker_alias or "").strip()
            if ident in valid_ids and alias:
                result[ident] = alias
        return result

