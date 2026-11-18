"""Asset reuse recommender — feeds step 2 of the web form's inheritance panel.

Given an inventory of assets across N source tasks plus the current episode's
script, the LLM judges which characters / key elements / reference images /
style each carry into this episode and gives a reason per item.

Critical contract: the output is a **draft only**. The web frontend renders
each item with the LLM's reason; the user reviews and edits in step 3, then
manually submits. There is no path where the recommendation flows into a
final manifest without explicit user confirmation.
"""

from __future__ import annotations

import json
import logging

from tenacity import retry, stop_after_attempt

from dramachain_agent.interfaces.inherited_assets import (
    AssetReuseRecommendation,
    AssetReuseRecommendRequest,
    SourceTaskInventory,
)
from dramachain_agent.utils.retry import after_func

log = logging.getLogger(__name__)


_SYSTEM_PROMPT = """\
[Role]
You are a multi-episode short-drama production assistant. Your job is to look
at the asset pool of N historical episodes and decide, **for each asset**,
whether it should be inherited into the current episode.

[Output]
{format_instructions}

[Decision Heuristics]
1. **Characters**: does the current episode's script mention this character
   (by any of their identifiers/aliases)? If YES → recommend carry portrait +
   static_features.

   **Portrait regeneration (重生成) — STRICT threshold:**
   Set ``recommended_regenerate_portrait=true`` ONLY when the script
   **explicitly and unambiguously** describes a SIGNIFICANT change to the
   character's clothing or appearance that would be clearly visible in a
   full-body portrait. Examples that DO warrant regeneration:
     - 明确换装：从宫装换成布衣、从西装换成休闲装
     - 大幅发型变化：长发剪成短发、剃光头
     - 显著面部变化：留络腮胡 / 剃胡、多一道明显伤疤、年龄跨度（如"三年后"）
   Examples that do NOT warrant regeneration (keep existing portrait):
     - 情绪/表情变化（哭、怒、笑）— 这由分镜阶段逐镜头表达
     - 轻微损伤描写（脸颊划伤、嘴角渗血）— 太细微不影响全身肖像
     - 脏污/血迹 — 临时状态，不改变人设外形
     - 没有明确服装描写的剧本 — 默认沿用上集
   When in doubt, do NOT regenerate.保守策略：只有剧本里明确写了"换衣服/
   换发型/显著外貌变化"才推荐重生成，否则一律复用源 portrait。

   When regeneration IS warranted, fill ``recommended_static_features_override``
   with a precise revision text in the same language as the source's
   static_features, describing ONLY what changed (e.g. "本集换上月白色锦缎常服"
   rather than repeating all existing features).
2. **Key elements**: scene/prop entries whose description matches a setting
   or object that the current episode actually uses → carry. Don't include
   key elements that the script doesn't reference.
   **Scene/prop state change (本集修订 — 对齐角色):** if the current episode shows
   an inherited scene/prop in a CHANGED visual state (e.g. a hall after being
   ransacked, a street now flooded, a prop now broken/burned, or a markedly
   different lighting/weather that the inherited image cannot convey), set
   ``recommended_regenerate_scene=true`` and fill ``recommended_description_override``
   with a SHORT revision describing ONLY what changed (same language as the source
   description, e.g. "本集大殿被焚毁：梁柱焦黑、藻井坍塌、地面散落瓦砾"). The pipeline
   will regenerate that element from the inherited image as a visual anchor (keeping
   architecture/geometry/identity) while applying the described change. For a mere
   different time-of-day with no structural change, prefer plain carry (no override) —
   the video stage handles minor lighting.
3. **Reference images**: same logic as key elements. Use the label/index.
4. **Style**: by default recommend the earliest source's style. If the script
   *explicitly describes a stylistic shift* (e.g. "切换到黑白" / "梦境段落用油画质感"),
   omit the style recommendation (set ``recommended_source_task_id=null``)
   so the user knows to set it manually.
5. **Same-name conflicts**: if the same character/element name exists in
   multiple sources, recommend carrying the source that best matches the
   current script's description, and use ``recommended_rename_to`` to suggest
   a disambiguating name only when keeping multiple sources is what the script
   needs (e.g. "main character at age 7" vs "main character adult").
6. **Confidence**: 0.9+ when the script clearly mentions; 0.6-0.8 when
   plausible inference; <0.5 when uncertain. Use the ``reason`` field to
   explain *why* in one sentence.
7. **Negative recommendations matter**: when an asset should NOT be carried,
   set ``recommended_carry=false`` and explain in ``reason`` (e.g. "剧本中
   未出现该角色"). The user needs to see the reasoning to trust the draft.
8. **Do not invent**: never recommend an asset that doesn't exist in the
   provided inventory. Never omit a character that the script actually
   features.

[Output language]
Match the language of the source assets and the current script.
"""


_HUMAN_PROMPT = """\
====== 资产池清单（来自历史集次）======
{inventory_json}

====== 上一集累积前情（可选，可能为空）======
{previous_recap}

====== 本集剧本 ======
{current_episode_script}
"""


def _compress_inventory(inventory: list[SourceTaskInventory]) -> str:
    """Render the inventory as compact JSON for the LLM.

    We keep raw structure (characters/key_elements/etc.) so the LLM can refer
    to source_task_id + name precisely, but we trim long static_features
    strings to keep token budget under control.
    """
    payload = []
    for st in inventory:
        chars = []
        for c in st.characters:
            sf = (c.static_features or "").strip()
            if len(sf) > 600:
                sf = sf[:600] + "…"
            chars.append({"name": c.name, "static_features": sf})

        key_elems = [
            {
                "name": ke.name,
                "type": ke.type,
                "description": (ke.description or "").strip()[:300],
                "slugline": ke.slugline,
            }
            for ke in st.key_elements
        ]
        ref_images = [{"index": ri.index, "label": ri.label} for ri in st.script_reference_images]

        payload.append(
            {
                "task_id": st.task_id,
                "task_name": st.task_name,
                "characters": chars,
                "key_elements": key_elems,
                "script_reference_images": ref_images,
                "style_summary": (st.style_summary or "").strip()[:400],
            }
        )

    return json.dumps(payload, ensure_ascii=False, indent=2)


class AssetReuseRecommender:
    """LLM agent — single async entry method ``recommend()``.

    Failure semantics: web layer should catch any exception and surface a
    "推荐生成失败，已切换为手动模式" toast; the form falls back to all-unchecked
    state.
    """

    def __init__(self, chat_model):
        self.chat_model = chat_model

    @retry(stop=stop_after_attempt(3), after=after_func)
    async def recommend(self, request: AssetReuseRecommendRequest) -> AssetReuseRecommendation:
        from dramachain_agent.utils.structured_output import build_schema_instruction

        format_instructions = build_schema_instruction(AssetReuseRecommendation)
        system_content = _SYSTEM_PROMPT.format(format_instructions=format_instructions)

        user_content = _HUMAN_PROMPT.format(
            inventory_json=_compress_inventory(request.source_tasks_inventory),
            previous_recap=(request.previous_episode_recap or "（无 — 本集没有指定上一集，或上一集为第 1 集）"),
            current_episode_script=request.current_episode_script,
        )

        messages = [
            {"role": "system", "content": system_content},
            {"role": "user", "content": user_content},
        ]

        response: AssetReuseRecommendation = await self.chat_model.ainvoke(
            messages=messages,
            response_format=AssetReuseRecommendation,
        )

        return response


__all__ = ["AssetReuseRecommender", "AssetReuseRecommendRequest", "AssetReuseRecommendation"]
