"""ShortDramaDecomposer — split a full novel/story into a short-drama series.

Given the plain text of a story (typically extracted from an uploaded ``.docx``;
the story is often long and will NOT be fully adapted) plus a target episode
count ``n``, this agent adapts the story **from its beginning** into consecutive
short-drama episodes and outputs **only the first n episodes**, in ONE structured
LLM call. It produces:

1. **人物小传** (character bios) — stable visual descriptions for every
   recurring character that appears in the first n episodes. These are
   authoritative and shared across those episodes; downstream image generation
   reads them when a character first appears in some episode.
2. **场景设计** (scene designs) — stable visual descriptions for every distinct
   location appearing in the first n episodes.
3. **前 n 集剧本** (the first n episode scripts) — a *faithful* adaptation of the
   **opening** of the story into the first n episodes at natural short-drama
   pacing (NOT the whole story compressed into n; no new plot invented), in
   professional screenplay format (scene headers + △ action lines + 角色名:
   dialogue). Story content beyond episode n is simply left unadapted.
4. Per-episode membership: which global characters / scenes appear in each
   episode, so the web layer can inject only the relevant bios into each
   episode's stored script header.

The agent is model-agnostic: it wraps an ``LLMVLMGenerator``-compatible
``chat_model`` exposing ``await chat_model.ainvoke(messages, response_format=...)``.
"""

from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field
from tenacity import retry, stop_after_attempt

from dramachain_agent.utils.retry import after_func
from dramachain_agent.utils.structured_output import build_schema_instruction


class ShortDramaCharacter(BaseModel):
    name: str = Field(description="角色唯一标识名（与剧本正文出现的称呼一致）。")
    static_features: str = Field(
        description=(
            "稳定视觉特征：相貌、体型、发型、标志性服饰与配饰、视觉年龄等——"
            "只写可被画面呈现的具体外观，不写性格/身份/关系。同剧本语言。"
        )
    )
    speaker_alias: str = Field(
        default="",
        description=(
            "简短稳定的视觉代称（仅由永久外观属性构成，如『身着深色锦袍的高大男子』），"
            "≤30 字，同剧本语言；不可含临时状态（受伤/血污/表情/手持物）。"
        ),
    )
    voice_style: str = Field(
        default="",
        description=(
            "英文、逗号分隔的音色描述（不是台词内容），按 性别,年龄段,音高,音色,"
            "厚度,气声,沙哑,鼻音,咬字 顺序，缺项可略。"
        ),
    )


class ShortDramaScene(BaseModel):
    name: str = Field(description="场景人类可读名称（1-4 词），同剧本语言。")
    location: str = Field(
        default="",
        description=(
            "稳定的『物理地点标识』——同一地点（无论出现在哪一集、什么时段、什么角度）"
            "必须用**完全相同**的 location 字符串（如『太和殿』）。用于后续按系列生成"
            "场景参考图：同 location 的不同时段/角度归为一个系列、跨集复用同一套底图。"
            "留空则视为与 name 相同。"
        ),
    )
    time_of_day: str = Field(
        default="",
        description=(
            "本条场景的时段/光照状态（如『日』『黄昏』『夜』『雨夜』）。同一 location 在"
            "不同 time_of_day 出现时，应分别输出一条（共享同一 location），形成时段系列。"
        ),
    )
    views: List[str] = Field(
        default_factory=lambda: ["front"],
        description=(
            "该地点在前 n 集中真正需要的相机角度（来自 front/back/left/right/top/bottom）。"
            "front 必选；仅当剧本确有该角度镜头（如俯拍→top、反打→back、侧入→left/right）"
            "才追加。同一 location 的各时段条目应声明**相同的 views**，以便系列里『同角度换时段』"
            "的最近邻锚定生效。"
        ),
    )
    slugline: str = Field(
        default="",
        description="影视场景头 INT./EXT. 地点 - 时间（如『内 皇宫大殿 日』），同剧本语言。",
    )
    description: str = Field(
        description=(
            "场景视觉设计：空间布局、重要陈设位置、光线基调、色调、时间——"
            "只写镜头能看到的环境，不写人物、不写剧情。同剧本语言。"
            "同一 location 的时段变体，description 应突出**与基准时段相比变了什么**"
            "（光照/天色/色温/阴影），其余保持一致。"
        )
    )


class ShortDramaEpisode(BaseModel):
    index: int = Field(description="集数，从 1 开始且连续。")
    title: str = Field(default="", description="本集标题（可选）。")
    script: str = Field(
        description=(
            "本集完整剧本正文（专业影视剧本格式：场景头标地点/时间/内外景，"
            "△ 标动作/环境描述，角色名前缀标台词）。**不要**在这里重复写人物小传或"
            "场景设计——它们由全局字段统一提供。台词与叙述用剧本原语言。"
        )
    )
    character_names: List[str] = Field(
        default_factory=list,
        description="本集出现的全局人物 name 列表（必须取自 characters 列表里的 name）。",
    )
    scene_names: List[str] = Field(
        default_factory=list,
        description="本集出现的全局场景 name 列表（必须取自 scenes 列表里的 name）。",
    )


class ShortDramaDecomposition(BaseModel):
    title: str = Field(description="短剧/作品标题。")
    characters: List[ShortDramaCharacter] = Field(
        description="人物小传列表（覆盖前 n 集出现的主要/反复角色）。"
    )
    scenes: List[ShortDramaScene] = Field(
        description="场景设计列表（覆盖前 n 集出现的场景）。"
    )
    episodes: List[ShortDramaEpisode] = Field(
        description="原文开头起的前 n 集分集剧本，按 index 升序（不是把整篇压缩成 n 集）。"
    )


_SYSTEM_PROMPT = """\
[角色]
你是资深短剧改编编剧 + 制片设计统筹。你的任务是把一篇**故事/小说**从**开头**起按短剧节奏
忠实改编成连续分集，并**只输出最前面的 n 集**；同时抽取这 n 集统一的人物与场景设计，供后续
逐集生成画面时复用。

[输入]
- <STORY> 与 </STORY> 之间是故事原文（可能很长，本次往往讲不完，也不要求讲完）。
- <EPISODE_COUNT> 是本次要改编出的**前 n 集**的集数 n。

[输出]
{format_instructions}

[硬性要求]
1. **取前 n 集，而不是把整篇压缩成 n 集**：从原文**开头**起、按情节自然推进**依次**改编，
   每集都是原文的一段**连续**片段，并保持短剧应有的叙事节奏与篇幅（单集别塞太多情节）。
   只改编到第 n 集自然收束为止；原文中第 n 集之后的剩余内容**本次一律不改编、直接舍弃**。
   **严禁**为了在 n 集里讲完整个故事而压缩、概述、跳读或快进剧情；也不得杜撰原文没有的
   事件或反转。换言之：n 小、原文长时，你只覆盖故事的**开头一小段**即可。
   - 若原文本身已按「第X集 / 第X章 / Episode X」等分集分章，则**直接取其最前面的 n 段**作为
     第 1~n 集（保持原有边界），不要重新切分或合并。
2. **人物小传（characters）**：列出**前 n 集中**出现的主要/反复角色。`static_features`
   只写可视化外观（相貌、体型、发型、标志性服饰配饰、视觉年龄），避免抽象词；
   不要写性格、身份、人物关系。不同角色的外观应彼此可区分。为会说话的角色填写
   `voice_style`（英文音色）与 `speaker_alias`（稳定视觉代称）。
3. **场景设计（scenes）— 必须为「按系列生成场景参考图」服务**（只覆盖前 n 集出现的地点）：
   - 先按**物理地点**归并：同一个地点（无论出现在前 n 集的哪一集）用**完全一致**的 `location` 字符串。
   - 同一 `location` 在前 n 集里出现于**多个时段/光照**（如太和殿白天 + 夜晚）时，**每个时段各输出一条**
     scene（共享同一 `location`，不同 `time_of_day` 与 slugline 时间），形成**时段系列**；其中
     描述最完整、最常出现的那个时段作为基准，其余时段的 `description` 只强调"相对基准变了什么光照/天色"。
   - 为每个地点填 `views`：列出该地点在前 n 集真正需要的相机角度（front 必选；有俯拍→top、反打→back、
     侧入→left/right 才追加）。**同一 location 的各时段条目声明相同的 `views`**，让系列里"同角度换时段"
     的最近邻锚定能命中（如 top/夜 复用 top/日）。
   - `description` 只写镜头可见的环境（布局、陈设、光线、色调、时间），不要写人物、不要写剧情。
   - 不要为同一地点的同一时段重复出条；不同地点即使相似也分开。
4. **分集剧本（episodes）**：每集 `script` 用专业影视剧本格式：
   - 场景头：标注地点 / 时间 / 内外景（如『1-1. 皇宫大殿 日 内』）；
   - 用 △ 开头写动作/环境提示；
   - 角色台词前标注角色名（如『裴清：……』）；
   - **不要**在 script 里重复人物小传或场景设计文字（它们由全局字段统一提供，
     系统会在生成时按需注入）。
5. **成员标注**：每集的 `character_names` / `scene_names` 必须只引用 characters /
   scenes 列表中存在的 name（逐字一致），列出该集真正出现的人物与场景。
6. **语言一致**：所有人类可读输出（小传、场景描述、剧本正文、台词）使用与原文相同的
   语言；仅 `voice_style` 用英文。
7. **集数**：episodes 必须恰好 n 集，index 从 1 连续到 n，按剧情先后升序，且都取自原文
   **最前面**的连续内容（即原文开头起的第 1~n 集），不要跳到原文后段或概述结局。
"""

_HUMAN_PROMPT = """\
<STORY>
{story}
</STORY>

<EPISODE_COUNT>
{episode_count}
</EPISODE_COUNT>
"""


class ShortDramaDecomposer:
    """LLM agent — single async entry ``decompose()``."""

    def __init__(self, chat_model):
        self.chat_model = chat_model

    @retry(stop=stop_after_attempt(3), after=after_func)
    async def decompose(
        self,
        story_text: str,
        episode_count: int,
        retry_timeout: int = 3600,
    ) -> ShortDramaDecomposition:
        format_instructions = build_schema_instruction(ShortDramaDecomposition)
        system_content = _SYSTEM_PROMPT.format(format_instructions=format_instructions)
        user_content = _HUMAN_PROMPT.format(
            story=story_text.strip(),
            episode_count=int(episode_count),
        )
        messages = [
            {"role": "system", "content": system_content},
            {"role": "user", "content": user_content},
        ]
        result: ShortDramaDecomposition = await self.chat_model.ainvoke(
            messages=messages,
            response_format=ShortDramaDecomposition,
        )
        return result
