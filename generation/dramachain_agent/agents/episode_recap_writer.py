"""Episode recap writer — produces the 200-400 char "前情提要" that gets
prepended to the next episode's storyboard prompt.

Chained accumulation: the recap of episode N takes as input
*the previous episode's own recap*, so the chain naturally accumulates across
ep01..ep(N-1) without re-reading every prior script.
"""

from __future__ import annotations

import logging
from typing import Optional

from pydantic import BaseModel, Field
from tenacity import retry, stop_after_attempt

from dramachain_agent.interfaces.inherited_assets import RecapRequest, RecapResponse
from dramachain_agent.utils.retry import after_func

log = logging.getLogger(__name__)


_SYSTEM_PROMPT = """\
[Role]
You are a serial-drama recap editor. The episode you are recapping is one in a
running series; your output will be silently injected as background context
for the *next* episode's storyboard agent.

[Output]
{format_instructions}

[Guidelines]
1. Recap the **events and character-state changes** that happened in the
   previous episode, but also **preserve key facts from earlier episodes**
   (these arrive via the "累积前情" block — fold them in).
2. Highlight characters that will appear in the next episode (provided as
   ``inherited_character_names``).
3. End with one sentence about the **unresolved tension or hook** so the next
   episode has a natural seam to pick up from.
4. Tight prose, no paragraph breaks, no meta-language ("上集回顾："/"Recap:"/etc).
5. Strict character limit: at most ``target_length_chars + 50``. When you must
   compress, drop earlier-episode detail first; preserve the most-recent
   episode's main thread.
6. Use the same language as the input script.
"""


_HUMAN_PROMPT = """\
截至上一集为止的累积前情（可能为空，表示上一集是第 1 集）：
<<<
{previous_recap_or_empty}
>>>

上一集剧本：
<<<
{previous_script_canonical}
>>>

上一集分镜（节选关键场景）：
<<<
{compressed_storyboard}
>>>

下一集会出场的角色（请重点保留这些角色的状态变化）：
{inherited_character_names}

目标字数（含浮动 ±50）：{target_length_chars}
"""


class EpisodeRecapWriter:
    """LLM agent — single async entry method.

    Failure semantics: this agent is invoked from
    ``pipelines/inherited_assets.py`` as an asyncio.create_task. Any exception
    is caught by the caller and converted to ``episode_recap.FAILED.txt``;
    the storyboard stage continues with empty recap.
    """

    def __init__(self, chat_model):
        self.chat_model = chat_model

    @retry(stop=stop_after_attempt(3), after=after_func)
    async def write_recap(self, request: RecapRequest) -> RecapResponse:
        from dramachain_agent.utils.structured_output import build_schema_instruction

        format_instructions = build_schema_instruction(RecapResponse)
        system_content = _SYSTEM_PROMPT.format(format_instructions=format_instructions)

        # Compose the human turn. Keep the storyboard compressed so we don't
        # blow the LLM's context (a full storyboard.json can be 50k tokens).
        names_str = (
            "、".join(request.inherited_character_names)
            if request.inherited_character_names
            else "（暂无信息）"
        )

        user_content = _HUMAN_PROMPT.format(
            previous_recap_or_empty=request.previous_recap or "（无）",
            previous_script_canonical=request.previous_script_canonical or "（无）",
            compressed_storyboard=request.previous_storyboard_compressed or "（无）",
            inherited_character_names=names_str,
            target_length_chars=request.target_length_chars,
        )

        messages = [
            {"role": "system", "content": system_content},
            {"role": "user", "content": user_content},
        ]

        response: RecapResponse = await self.chat_model.ainvoke(
            messages=messages,
            response_format=RecapResponse,
        )

        # Defensive: very rarely the LLM returns the placeholder text (e.g.
        # "（无）") when context was empty; coerce to clearer empty.
        if response.recap_text and response.recap_text.strip() in {"（无）", "无"}:
            response.recap_text = ""

        return response


__all__ = ["EpisodeRecapWriter", "RecapRequest", "RecapResponse"]
