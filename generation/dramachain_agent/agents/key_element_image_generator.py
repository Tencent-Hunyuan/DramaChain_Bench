"""
KeyElementImageGenerator — 给 KeyElement (scene / prop) 生成多视图参考图

prompt 规则：
- 自然语言描述（不要文学化情绪解释）
- 应用 6 大核心规则：专业风格锚点 / 构图与镜头 / 光影（强调负补光）/
  克制调色（90% 单一主色调）/ 视觉渲染（纹理、细节）/ 氛围与潜台词
- 不在画面中放文字（除非剧本明确要求）
- 场景图：不放主角人物，留给视频生成阶段叠加
- 道具图：纯净背景或场景内特写，保持镜间一致的关键视觉特征

视图机制：``front`` 视图是基准图，单独按 description + 6 大核心规则生成；
其它视图（back / left / right / top / bottom）以 front 视图为 reference image
（同 ``character_portraits_generator.generate_side/back_portrait`` 的做法），
强制保持身份一致性 — 同一个场景 / 同一个道具 在不同视角下不能变成另一物。

调用模式与 ``character_portraits_generator.py`` 完全一致：复用现有
``image_generator.generate_single_image``，无新文件、无新 generator 类型。
"""

import logging
import os
from typing import Dict, List, Optional

from dramachain_agent.interfaces import ImageOutput, KeyElement


# 按题材切换措辞的总开关（默认关）。关闭时无论 style 是什么都走写实措辞，默认 prompt
# **逐字固定**、不随题材变化，保证不同图像模型收到完全相同的输入、结果之间可比。
# 需要漫剧走插画措辞时，置 DRAMACHAIN_AGENT_KEY_ELEMENT_STYLE_AWARE=1，
# 或由调用方显式传 generate(allow_photoreal=False) 单点绕过。
_STYLE_AWARE_ENV = "DRAMACHAIN_AGENT_KEY_ELEMENT_STYLE_AWARE"


def _style_aware_enabled() -> bool:
    return os.environ.get(_STYLE_AWARE_ENV, "").strip().lower() in ("1", "true", "yes", "on")


# ── front 基准 prompt ───────────────────────────────────────────────────────

# ── Variant-anchor instruction (appended when this front render is a state-
#    variant of an already-rendered inherited element; see _gen_one + pipeline) ──
# The reference image attached to this generation is the same physical
# location / object in its baseline state. The text-described variant
# (damage / season / state-change) should be applied ON TOP OF that baseline,
# not invented from scratch. Without this instruction the image model often
# treats the reference as just a style hint and re-imagines the architecture
# / geometry / prop placement, producing a "visibly different room/object"
# that breaks viewer continuity.
_VARIANT_ANCHOR_INSTRUCTION = """\

[Variant anchor — REQUIRED behaviour for this generation]
A reference image of this exact location/object in its baseline state is \
provided as an additional input. The new render MUST:
- Inherit the architecture, geometry, room layout, prop placement, materials, \
  and color identity from the reference image — same walls, same windows, \
  same furniture in the same positions, same fixed props.
- Apply ONLY the state changes described in "Visible content" above (e.g. \
  added damage / new fixtures / weather state / lighting condition / time of \
  day / season). Everything not explicitly altered by the description stays \
  identical to the reference.
- Render from the same camera position and framing as the reference so the \
  two images cross-cut without visual whiplash.
- Do NOT recompose, re-arrange furniture, or re-imagine the architecture \
  from scratch. Treat the reference as ground truth for "where things are"; \
  the description is ground truth only for "what state things are in".
"""


# ── 按题材切换的措辞片段（allow_photoreal）─────────────────────────────────────
# 与 utils/grid_video_prompt.py 和 pipelines/composite_grid_generator.py 同一口径：
# 写实题材（真人剧）保留具体的实拍摄影锚点；2D 题材（漫剧）必须换掉它们并显式反写实。
#
# 为什么必须切换而不是只靠一行 ``Style: 动漫风格``：模板原先硬编码的
# "Roger Deakins composition" / "plausible film grain" 这类**具体实拍摄影锚点**在数量和
# 具体性上会压倒那一行风格声明，漫剧任务的场景图因此容易带上写实 CG 质感 —— 而
# 这些图正是 grid2v / multiref2v 喂给 refimg2v 的参考图，写实参考图会把整条视频链路带偏。
#
# ⚠ True 分支是**默认措辞契约**：逐字等于按题材切换之前的模板，包括几处由行接续产生的
# 三连空格。改动它 = 让不同时间跑的图像模型收到不同输入、结果不再可比，
# tests/test_style_photoreal_guard.py 会直接拦下。要调措辞请只改 False 分支，或新开一组片段。
_PHOTOREAL_FRAGMENTS = {
    True: {
        "medium_scene": "cinematic reference still",
        "medium_prop": "cinematic product / hero-prop reference still",
        "medium_view": "cinematic reference still",
        "render_directive_scene": "Render this as a cinematic empty-set still",
        "render_directive_prop": "Render this as a clean cinematic still of the prop only.",
        "core_rules_head": "Cinematic core rules",
        "style_anchor_scene": (
            "- Professional style anchor: write the look as an authored cinematographic "
            "style   (e.g. inspired by classic noir, Roger Deakins composition)."
        ),
        "style_anchor_prop": (
            "- Professional style anchor: authored cinematic look (consistent with the "
            "rest   of this project's reference set)."
        ),
        "render_quality_scene": (
            "- Rendering quality: fine texture, intricate material detail, plausible "
            "film   grain — production-grade, not generic stock."
        ),
        "render_quality_prop": (
            "- Rendering quality: rich material micro-detail, scratches / wear / patina "
            "if the   description specifies condition, accurate scale cues."
        ),
        "photoreal_guard": "",
    },
    False: {
        "medium_scene": "reference background illustration",
        "medium_prop": "reference prop illustration",
        "medium_view": "reference illustration",
        "render_directive_scene": "Render this as an empty-set establishing image",
        "render_directive_prop": "Render this as a clean image of the prop only.",
        "core_rules_head": "Core rules",
        "style_anchor_scene": (
            "- Style anchor: render entirely in the illustrated visual style declared "
            "under \"Style\" below — that declaration outranks every other art-direction "
            "note here. Do NOT substitute a live-action or photographic look."
        ),
        "style_anchor_prop": (
            "- Style anchor: render entirely in the illustrated visual style declared "
            "under \"Style\" below — that declaration outranks every other art-direction "
            "note here. Do NOT substitute a live-action or photographic look."
        ),
        "render_quality_scene": (
            "- Rendering quality: clean illustrated rendering with the linework, shading "
            "and colour treatment of the declared style; detailed but unmistakably drawn, "
            "NOT photographic and NOT 3D-rendered."
        ),
        "render_quality_prop": (
            "- Rendering quality: clean illustrated rendering of the prop's distinguishing "
            "details in the declared style; drawn shading, NOT photographic material scans."
        ),
        "photoreal_guard": (
            "\n- NO photorealism, NO live-action photography, NO 3D/CG render, NO film "
            "grain or lens artefacts — the image must read as 2D illustration in the "
            "declared style."
        ),
    },
}


_PROMPT_TEMPLATE_SCENE_FRONT = """\
Generate a single {medium_scene} of the location described below \
(front / canonical eye-level establishing view). \
Aspect ratio: {aspect_ratio}. The image will be reused across multiple shots as a \
production-design anchor — keep the visual identity unmistakable.

Scene name: {name}
Slugline: {slugline}

Visible content:
{description}

{render_directive_scene} — frame the space, NOT the people. \
Do NOT include any human characters, faces, or silhouettes; the cast layers in \
at the video stage. Show the environment's layout, the position and orientation \
of important set pieces, lighting baseline, and color palette as described above.

{core_rules_head} (weave naturally into the rendered image, do NOT print as text):
{style_anchor_scene}
- Composition & shot: explicit cinematic framing — wide establishing or specific \
  scene-coverage geometry — and clear shot size; show depth and leading lines.
- Lighting: detailed key direction, embrace negative fill for contrast, allow \
  deep shadows / chiaroscuro where the scene's mood supports it.
- Restrained color grade: anchor ~90% of the frame in one dominant hue palette; \
  avoid neon magenta-vs-cyan clashes unless the script explicitly calls for it.
{render_quality_scene}
- Atmosphere & subtext: convey the scene's emotional baseline through space, \
  light, and arrangement (oppressive, hopeful, sterile, intimate, predatory, …).

Style: {style}

Hard rules:
- NO text, captions, signage, watermarks, subtitles, or chyrons inside the image \
  (unless the description explicitly demands diegetic on-set text in quotes).
- NO characters, NO body parts, NO silhouettes of people.
- NO collage / split-screen / contact-sheet layout — output a single coherent frame.{photoreal_guard}
"""


_PROMPT_TEMPLATE_PROP_FRONT = """\
Generate a single {medium_prop} of the object \
described below (front / canonical orthographic view). Aspect ratio: {aspect_ratio}. \
The image will be reused across multiple shots as a continuity anchor — every \
distinctive detail must read clearly.

Prop name: {name}

Visible content:
{description}

{render_directive_prop} Compose tight enough \
that the prop fills most of the frame; include just enough surface or context \
(simple table, neutral fabric, the prop's natural resting place) to ground it \
materially. Do NOT include people; do NOT include other unrelated props.

{core_rules_head} (weave naturally, do NOT print as text):
{style_anchor_prop}
- Composition & shot: specific framing (close-up, insert, macro detail) that \
  showcases the prop's distinguishing features and condition.
- Lighting: a single intentional key direction with negative fill; let the prop's \
  material (metal, fabric, wood, glass) reveal its texture under the light.
- Restrained color grade: dominant hue chosen to harmonize with the project's \
  scene palette; avoid clashing accent colors.
{render_quality_prop}
- Atmosphere & subtext: the prop's narrative weight reads through its state \
  (newly polished / weather-worn / blood-stained / fresh out of the box).

Style: {style}

Hard rules:
- NO text, captions, watermarks, brand stickers (unless the description includes \
  diegetic markings in quotes).
- NO people, NO body parts.
- Output a single coherent frame, not a contact sheet.{photoreal_guard}
"""


# ── 非 front 视图（以 front 为 reference image，强制视觉一致性）──────────────
# 与 character_portraits_generator.prompt_template_side / _back 同思路：
# 不重复描述 description（已在 front 中体现），只描述视角变化 + 一致性要求。

_VIEW_INSTRUCTIONS_SCENE = {
    "back": (
        "Render the SAME location as the provided front-view reference, but viewed "
        "from the OPPOSITE side (180° around) — as if the camera turned to face "
        "the previously-blocked area of the set."
    ),
    "left": (
        "Render the SAME location as the provided front-view reference, but viewed "
        "from the LEFT side of the set (camera 90° to the left of the front view)."
    ),
    "right": (
        "Render the SAME location as the provided front-view reference, but viewed "
        "from the RIGHT side of the set (camera 90° to the right of the front view)."
    ),
    "top": (
        "Render the SAME location as the provided front-view reference, but viewed "
        "from a TOP-DOWN aerial / bird's-eye angle, looking straight down at the floor / ground plane."
    ),
    "bottom": (
        "Render the SAME location as the provided front-view reference, but viewed "
        "from a LOW-ANGLE / ground-level perspective looking upward toward the ceiling."
    ),
}

_VIEW_INSTRUCTIONS_PROP = {
    "back": (
        "Render the SAME prop as the provided front-view reference, but viewed from BEHIND "
        "(prop rotated 180° on its vertical axis)."
    ),
    "left": (
        "Render the SAME prop as the provided front-view reference, but viewed from the LEFT side "
        "(prop rotated 90° to the left, so its right side now faces the camera)."
    ),
    "right": (
        "Render the SAME prop as the provided front-view reference, but viewed from the RIGHT side "
        "(prop rotated 90° to the right, so its left side now faces the camera)."
    ),
    "top": (
        "Render the SAME prop as the provided front-view reference, but viewed from DIRECTLY ABOVE "
        "(top-down / flat-lay angle — the prop's top surface fills the frame)."
    ),
    "bottom": (
        "Render the SAME prop as the provided front-view reference, but viewed from DIRECTLY BELOW "
        "(low-angle bottom view — the prop's underside fills the frame)."
    ),
}


# ── Same-view state variant prompt ───────────────────────────────────────────
# Used for a scene-series cell (angle, time) when its anchor is the BASE element's
# SAME view at a different time-of-day/state (angle-first nearest-neighbour, e.g.
# top/night anchored to top/dusk). The reference is already the correct angle, so
# we only re-light / re-state — keep the exact framing & geometry.
_PROMPT_TEMPLATE_SAMEVIEW_VARIANT = """\
Generate a single {medium_view} of the {kind} "{name}" from the {view} view.
A reference image showing the SAME {kind} from the SAME {view} view (in a different \
time-of-day / state) is provided as an additional input.

[View] {view_instruction}

[Visible content]
{description}

Aspect ratio: {aspect_ratio}. Style anchor: {style}.{photoreal_guard}""" + _VARIANT_ANCHOR_INSTRUCTION


# ── Cross-view + cross-state variant prompt ───────────────────────────────────
# Used when the only available anchor for a scene-series cell (angle, time) is the
# base location from a DIFFERENT angle AND/OR different time (e.g. ep1 only made
# front-afternoon, ep3 needs top-night → derive top-night directly from
# front-afternoon in ONE generation). Preserve the place's IDENTITY (architecture,
# materials, layout) from the reference, but change BOTH the camera viewpoint to the
# target view AND the lighting/state per the description.
_PROMPT_TEMPLATE_CROSSVIEW_VARIANT = """\
Generate a single {medium_view} of the {kind} "{name}" from the {view} view.
A reference image of the SAME physical {kind} is provided as an additional input, but it \
is from a DIFFERENT camera angle and/or a different time-of-day. Treat it as ground \
truth for IDENTITY only.

[View] {view_instruction}

[Visible content / target state]
{description}

[Cross-view + state — REQUIRED behaviour]
- Keep the SAME architecture, geometry, layout, materials, fixed props and color identity \
  as the reference {kind} — it must read as the exact same place, not a different one.
- CHANGE the camera viewpoint to the {view} view described above (the reference is a \
  different angle; re-frame accordingly while preserving spatial relationships).
- APPLY the time-of-day / lighting / state described in "Visible content / target state" \
  (the reference's lighting may differ; do not copy it — follow the description).
- Do NOT invent new architecture or rearrange the layout; only viewpoint and \
  lighting/state change.

Aspect ratio: {aspect_ratio}. Style anchor: {style}.{photoreal_guard}
"""


_PROMPT_TEMPLATE_NON_FRONT = """\
Generate a single {medium_view} of the {kind} shown in the provided \
front-view reference image, BUT FROM A DIFFERENT VIEW.

Kind: {kind}
Element name: {name}

View instruction:
{view_instruction}

CRITICAL — visual identity consistency:
The {kind} MUST be the EXACT SAME {kind} as the front-view reference. Preserve:
- Overall geometry, layout, scale, proportions
- Material, color palette, lighting baseline, color grade
- All distinctive markings, textures, wear patterns
- The same artistic style and rendering technique
The new view should look like the same {kind} seen from a different camera angle, NOT a different {kind}.

Aspect ratio: {aspect_ratio}. Style: {style}.

Hard rules:
- NO text, captions, signage, watermarks, subtitles, brand stickers.
- NO people, NO body parts, NO silhouettes of characters.
- Output a single coherent frame, not a contact sheet.{photoreal_guard}
"""


class KeyElementImageGenerator:
    def __init__(
        self,
        image_generator,
        image_inference_params: Optional[Dict] = None,
    ):
        self.image_generator = image_generator
        self.image_inference_params = image_inference_params or {}

    @staticmethod
    def _photoreal_fragments(style: str, allow_photoreal: Optional[bool]) -> Dict[str, str]:
        """按题材取措辞片段。

        ``allow_photoreal`` 显式传值时直接生效。传 ``None``（默认）时：
        总开关关（默认）→ 一律取写实措辞，即固定的默认 prompt；开关开 → 由 style 文本解析
        风格预设（未命中预设回退 False，即漫剧行为），与 grid_video_prompt /
        composite_grid 同一判定入口。
        """
        if allow_photoreal is None:
            if not _style_aware_enabled():
                return _PHOTOREAL_FRAGMENTS[True]
            try:
                from dramachain_agent.interfaces.style_preset import style_allows_photoreal
                allow_photoreal = style_allows_photoreal(style)
            except Exception:
                allow_photoreal = False
        return _PHOTOREAL_FRAGMENTS[bool(allow_photoreal)]

    async def generate(
        self,
        element: KeyElement,
        view: str = "front",
        style: str = "",
        aspect_ratio: str = "16:9",
        front_image_path: Optional[str] = None,
        reference_image_paths: Optional[List[str]] = None,
        variant_anchor_image_path: Optional[str] = None,
        cross_view_anchor_image_path: Optional[str] = None,
        allow_photoreal: Optional[bool] = None,
    ) -> ImageOutput:
        """Generate a reference image for ``element`` from ``view``.

        ``allow_photoreal``：是否允许写实 / 实拍 / 3D 质感。``False``（漫剧等 2D 题材）
        时把模板里的实拍摄影锚点换成插画措辞并追加反写实硬约束 —— 否则容易产出写实
        CG 场景图，污染 grid2v / multiref2v 的参考图。``None``（默认）时按题材自动判定
        与否取决于 ``DRAMACHAIN_AGENT_KEY_ELEMENT_STYLE_AWARE``，见 :func:`_style_aware_enabled`。

        - ``view="front"``：忽略 ``front_image_path``，直接按 description 生成基准图。
          额外的 ``reference_image_paths`` 仍可传入（例如用户上传的资产参考），保留
          扩展点。当本元素是某条已继承元素的"状态变体"（pipeline 上层根据
          ``KeyElement.variant_of`` 解析到对应 inherited 元素的 front.png）时，
          调用方应传 ``variant_anchor_image_path``：该路径会**作为第一张
          reference image**送给 image_generator，同时 prompt 末尾追加
          [Variant anchor] 段，要求图像模型保留原始建筑 / 几何 / 道具布局，
          只在描述里写的地方应用状态变化。
        - 其它 view：必须传 ``front_image_path``（pipeline 在生成完 front 之后才调用），
          以 front 作为强制一致性参考；额外 ``reference_image_paths`` 会被附加在 front
          之后一起送给 image_generator。
        """
        if element.type == "scene":
            front_template = _PROMPT_TEMPLATE_SCENE_FRONT
            view_instruction_map = _VIEW_INSTRUCTIONS_SCENE
            kind = "scene"
        elif element.type == "prop":
            front_template = _PROMPT_TEMPLATE_PROP_FRONT
            view_instruction_map = _VIEW_INSTRUCTIONS_PROP
            kind = "prop"
        else:
            raise ValueError(f"Unsupported KeyElement.type: {element.type!r}")

        kwargs = dict(self.image_inference_params)
        frag = self._photoreal_fragments(style, allow_photoreal)

        if view == "front":
            if element.type == "scene":
                prompt = front_template.format(
                    name=element.name,
                    slugline=element.slugline or "(no slugline)",
                    description=element.description.strip(),
                    aspect_ratio=aspect_ratio,
                    style=style or "(project default)",
                    medium_scene=frag["medium_scene"],
                    render_directive_scene=frag["render_directive_scene"],
                    core_rules_head=frag["core_rules_head"],
                    style_anchor_scene=frag["style_anchor_scene"],
                    render_quality_scene=frag["render_quality_scene"],
                    photoreal_guard=frag["photoreal_guard"],
                )
            else:
                prompt = front_template.format(
                    name=element.name,
                    description=element.description.strip(),
                    aspect_ratio=aspect_ratio,
                    style=style or "(project default)",
                    medium_prop=frag["medium_prop"],
                    render_directive_prop=frag["render_directive_prop"],
                    core_rules_head=frag["core_rules_head"],
                    style_anchor_prop=frag["style_anchor_prop"],
                    render_quality_prop=frag["render_quality_prop"],
                    photoreal_guard=frag["photoreal_guard"],
                )

            # Variant lineage: when an anchor image is supplied, prepend it to
            # the reference set AND append the variant-anchor instruction so
            # the image model knows to preserve architecture / geometry rather
            # than re-imagining from the description.
            refs_front: list[str] = []
            if variant_anchor_image_path:
                refs_front.append(variant_anchor_image_path)
                prompt = prompt.rstrip() + _VARIANT_ANCHOR_INSTRUCTION
            if reference_image_paths:
                refs_front.extend(reference_image_paths)
            if refs_front:
                kwargs["reference_image_paths"] = refs_front
        else:
            view_instruction = view_instruction_map.get(view)
            if not view_instruction:
                raise ValueError(
                    f"Unsupported view {view!r} for element type {element.type!r}; "
                    f"valid views: {list(view_instruction_map.keys()) + ['front']}"
                )
            if variant_anchor_image_path:
                # 场景系列·角度优先：anchor 是 base 的 **同一 view**（不同时段/状态），
                # 只需保持构图换光/换状态，无需从 front 推导视角。
                prompt = _PROMPT_TEMPLATE_SAMEVIEW_VARIANT.format(
                    kind=kind,
                    name=element.name,
                    view=view,
                    view_instruction=view_instruction,
                    description=element.description.strip(),
                    aspect_ratio=aspect_ratio,
                    style=style or "(project default)",
                    medium_view=frag["medium_view"],
                    photoreal_guard=frag["photoreal_guard"],
                )
                refs = [variant_anchor_image_path]
                if reference_image_paths:
                    refs.extend(reference_image_paths)
                kwargs["reference_image_paths"] = refs
            elif cross_view_anchor_image_path:
                # 场景系列·跨视图直推：anchor 是 base 的 **不同 view / 不同时段**
                # （如 front-afternoon → top-night）。保身份、同时换视角 + 换时段一步出。
                prompt = _PROMPT_TEMPLATE_CROSSVIEW_VARIANT.format(
                    kind=kind,
                    name=element.name,
                    view=view,
                    view_instruction=view_instruction,
                    description=element.description.strip(),
                    aspect_ratio=aspect_ratio,
                    style=style or "(project default)",
                    medium_view=frag["medium_view"],
                    photoreal_guard=frag["photoreal_guard"],
                )
                refs = [cross_view_anchor_image_path]
                if reference_image_paths:
                    refs.extend(reference_image_paths)
                kwargs["reference_image_paths"] = refs
            else:
                if not front_image_path:
                    raise ValueError(
                        f"Generating non-front view {view!r} for element "
                        f"{element.element_id!r} requires front_image_path."
                    )
                prompt = _PROMPT_TEMPLATE_NON_FRONT.format(
                    kind=kind,
                    name=element.name,
                    view_instruction=view_instruction,
                    aspect_ratio=aspect_ratio,
                    style=style or "(project default)",
                    medium_view=frag["medium_view"],
                    photoreal_guard=frag["photoreal_guard"],
                )
                refs = [front_image_path]
                if reference_image_paths:
                    refs.extend(reference_image_paths)
                kwargs["reference_image_paths"] = refs

        logging.info(
            f"🎨 Generating key-element image: {element.element_id} "
            f"(type={element.type}, view={view})"
        )
        img = await self.image_generator.generate_single_image(
            prompt=prompt,
            **kwargs,
        )
        # Expose the exact prompt + reference set that was actually sent to the
        # image model, so the pipeline can persist them into
        # key_elements_registry.json for frontend display (parallels how the
        # frame/grid stages surface their image-gen prompts). Attached as plain
        # attributes; ImageOutput is a lightweight class so this is harmless.
        try:
            img.text_prompt = prompt
            img.prompt_reference_paths = list(kwargs.get("reference_image_paths", []) or [])
        except Exception:
            pass
        return img


__all__ = ["KeyElementImageGenerator"]
