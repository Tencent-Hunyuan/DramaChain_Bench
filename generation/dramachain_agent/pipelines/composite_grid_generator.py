# -*- coding: utf-8 -*-
"""
CompositeGridGenerator — 宫格合成图生成核心逻辑

负责：
1. 判断 ShotDescription 是否启用宫格模式（internal_cuts 非空）
2. 构建合成图 prompt：各格按行优先顺序逐格描述，画面内不出现编号与文字
3. 调用 image_generator（推荐 GPT Image 2）一次性生成合成图
4. 将合成图按网格裁剪为独立面板图（用于检查/降级/后续处理）

合成图作为单张参考图传给视频模型（refimg2v 模式），
模型按格子上的编号（1…N）顺序解读时间流。
"""

import logging
import os
import shutil
from typing import Any, Dict, List, Optional, Tuple

from dramachain_agent.interfaces.composite_grid_image import (
    CompositeGridImageConfig,
    compute_grid_dimensions,
)
from dramachain_agent.interfaces.image_output import ImageOutput
from dramachain_agent.interfaces.internal_cut import InternalCut
from dramachain_agent.utils.composite_image_utils import (
    crop_composite_to_panels,
    validate_composite_image,
)


logger = logging.getLogger(__name__)


# 场景锚定 prompt 前缀（grid2v / keyframe2v 路线下，关键帧 / 合成图都用这套话术
# 把"场景图作为 Image1，角色 image2..N"的语义钉死）。模板用 .format() 注入
# {grid_rows} / {grid_cols} / {N}。
SCENE_ANCHOR_PROMPT_PREFIX = (
    "Generate {grid_rows}x{grid_cols} photo grid contains {N} frames of a single environment "
    "with consistent characters.\n"
    "You must maintain the time-space continuity across each frames.\n"
    "Image1 is the scene where the story happens. The other images are used for character reference.\n"
    "Keep the style of the generated image consistent with the character and scene image. "
    "Strictly prohibit any form of text overlays, including speech bubbles, dialogue boxes, "
    "subtitles, and timestamps within the frames. "
    "The character must remain identical across all frames (matches reference 100%). "
    "Maintain the same location, lighting mood, and visual aesthetic throughout the grid. "
    "Keep the same level of technical detail (lens specs, aperture, lighting notes, color grade, "
    "mood descriptors).\n"
)


# 场景锚定 prompt 前缀（grid2v / keyframe2v 路线下，关键帧 / 合成图都用这套话术
# 把"场景图作为 Image1，角色 image2..N"的语义钉死）。模板用 .format() 注入
# {grid_rows} / {grid_cols} / {N}。
SCENE_ANCHOR_PROMPT_PREFIX = (
    "Generate {grid_rows}x{grid_cols} photo grid contains {N} frames of a single environment "
    "with consistent characters.\n"
    "You must maintain the time-space continuity across each frames.\n"
    "Image1 is the scene where the story happens. The other images are used for character reference.\n"
    "Keep the style of the generated image consistent with the character and scene image. "
    "Strictly prohibit any form of text overlays, including speech bubbles, dialogue boxes, "
    "subtitles, and timestamps within the frames. "
    "The character must remain identical across all frames (matches reference 100%). "
    "Maintain the same location, lighting mood, and visual aesthetic throughout the grid. "
    "Keep the same level of technical detail (lens specs, aperture, lighting notes, color grade, "
    "mood descriptors).\n"
)


class CompositeGridGenerator:
    """
    宫格合成图生成器。

    用法：
        gen = CompositeGridGenerator(
            image_generator=image_gen,
            image_inference_params={"size": "1536x1024", "quality": "high"},
            working_dir="/path/to/run",
        )

        if gen.has_internal_cuts(shot_description):
            cfg = await gen.generate_composite_image(
                shot_idx=0,
                shot_description=shot_description,
                video_ratio="16:9",
                reference_image_path_and_text_pairs=[(p, d), ...],
                style="cinematic film noir",
            )
            # cfg.composite_image_path -> 合成图绝对路径
            # cfg.cropped_panel_paths   -> 各面板裁剪图
    """

    def __init__(
        self,
        image_generator,
        image_inference_params: Optional[Dict[str, Any]] = None,
        working_dir: Optional[str] = None,
        composite_max_cuts_per_shot: int = 6,
        fallback_on_error: bool = True,
        max_reference_images: Optional[int] = None,
    ):
        self.image_generator = image_generator
        self.image_inference_params = image_inference_params or {}
        self.working_dir = working_dir
        self.composite_max_cuts_per_shot = composite_max_cuts_per_shot
        self.fallback_on_error = fallback_on_error
        # 视频模型 refimg2v 参考图数量上限（来自 video YAML 的 max_reference_images）。
        # grid2v 把每个格子作为一张独立参考图下发，3×3=9 张会超过低上限模型
        # （cap < 9）。当上限 < 9 时，强制只用 2×2（4 格），绝不 3×3。
        self.max_reference_images = max_reference_images

    # ─────────────────────────────────────────────────────────────────────────
    # 模式判断
    # ─────────────────────────────────────────────────────────────────────────

    def has_internal_cuts(self, shot_description) -> bool:
        """判断 shot 是否启用宫格合成图模式。"""
        cuts = getattr(shot_description, "internal_cuts", None)
        return bool(cuts) and len(cuts) >= 2

    def parse_internal_cuts(self, shot_description) -> List[InternalCut]:
        """从 ShotDescription.internal_cuts (list[dict]) 解析为 InternalCut 列表。"""
        raw = getattr(shot_description, "internal_cuts", None) or []
        cuts: List[InternalCut] = []
        for entry in raw:
            if isinstance(entry, InternalCut):
                cuts.append(entry)
            elif isinstance(entry, dict):
                cuts.append(InternalCut.model_validate(entry))
            else:
                raise ValueError(
                    f"internal_cuts 条目类型不合法: {type(entry)} ({entry!r})"
                )
        # 按 cut_idx 升序排列
        cuts.sort(key=lambda c: c.cut_idx)
        return cuts

    # ─────────────────────────────────────────────────────────────────────────
    # Prompt 构建
    # ─────────────────────────────────────────────────────────────────────────

    def build_composite_prompt(
        self,
        cuts: List[InternalCut],
        grid_rows: int,
        grid_cols: int,
        cell_aspect_ratio: str = "16:9",
        style: str = "",
        separator_color: str = "neutral gray",
        style_hint: Optional[str] = None,
        anchored_visual_descs: Optional[Dict[int, str]] = None,
        reference_image_descriptors: Optional[List[Tuple[str, str]]] = None,
        allow_photoreal: Optional[bool] = None,
    ) -> str:
        """
        构建 contact sheet 图像生成 prompt。

        关键约束：
        - **画面内不出现任何数字编号** —— 不在格子里印 1/2/3、01/02、Cut 1 等
          字样、角标或水印。时序信息完全由空间布局承载（行优先，从左到右、
          从上到下：左上 = 第一帧 → 右下 = 最后一帧）。
        - 每个格子按目标视频宽高比构图，整张图的画风、光线、色调统一。
        - 描述按时间顺序逐格展开 —— LLM 端 cuts 已按 cut_idx 升序排序，因此
          描述顺序天然对应画面 row-major 空间顺序。

        ``anchored_visual_descs``: ``{cut_idx -> anchored_text}``，命中的 cut 用
        anchored 文本（含 ``<<<image_n>>>`` 锚点）替换原 visual_desc。
        ``reference_image_descriptors``: ``[(path, label)]``，非空时在 prompt 顶部
        加 reference 列表块（与 multiref2v 的 anchored prompt 风格一致）。
        """
        N = len(cuts)
        # 风格基调：写实题材（真人剧）用 photoreal live-action header；2D 题材
        # （漫剧）改用风格无关措辞，把画风完全交给下方 ``Global style``，避免历史
        # 写死的 "Photorealistic live-action" 与动漫 style 冲突。allow_photoreal=None
        # 时由 style 文本解析预设决定（未命中回退到 False，即漫剧行为）。
        if allow_photoreal is None:
            try:
                from dramachain_agent.interfaces.style_preset import style_allows_photoreal
                allow_photoreal = style_allows_photoreal(style)
            except Exception:
                allow_photoreal = False
        _style_clause = (
            "Photorealistic live-action cinematic style"
            if allow_photoreal
            else "Rendered consistently in the visual style specified below"
        )
        # cuts 在调用方已按 cut_idx 升序排好；此处描述顺序 = 空间 row-major 顺序。
        header = (
            f"A single image: a contact sheet of {N} separated cinematic stills, arranged in a "
            f"{grid_rows}-row by {grid_cols}-column grid. Each still is composed in a native "
            f"{cell_aspect_ratio} aspect ratio to match the final video, with thin {separator_color} "
            f"separator lines between cells (the only graphic that crosses cell borders). "
            f"Time order is encoded purely by spatial position in standard reading order: the "
            f"top-left cell is the first beat, continue left-to-right along the top row, then drop "
            f"to the next row, until the bottom-right cell which is the last beat. The cell "
            f"descriptions below are listed in the same order; place description #1 in the top-left "
            f"cell and continue row by row. {_style_clause}; characters, "
            f"wardrobe, hair, makeup, environment, lighting and color palette stay strictly "
            f"consistent across all cells unless a description explicitly states a transition."
        )

        cut_lines: List[str] = []
        for spatial_pos, cut in enumerate(cuts, start=1):
            # 优先使用 anchored_visual_desc（含 <<<image_n>>> 标记）
            ci = getattr(cut, "cut_idx", spatial_pos - 1)
            if isinstance(cut, dict):
                ci = cut.get("cut_idx", spatial_pos - 1)
            avd = (anchored_visual_descs or {}).get(int(ci))
            if not avd:
                avd = (
                    cut.get("visual_desc") if isinstance(cut, dict)
                    else getattr(cut, "visual_desc", "")
                ) or ""
            cut_lines.append(
                f"Panel #{spatial_pos} (row-major position #{spatial_pos} of {N}): "
                f"{avd.strip()}"
            )

        # 强负面约束 —— 严禁画面内编号 / 文字 / 字幕 / 水印。
        negative = (
            "STRICT NEGATIVE CONSTRAINTS — do NOT render any of the following anywhere inside the "
            "image: numeric indices (1, 2, 3, … or 01, 02, …), digits or numerals of any kind in "
            "any cell or its corners, labels such as \"Cut 1\" / \"Panel 1\" / \"#1\", frame "
            "counters, shot codes, timecodes, subtitles, captions, channel logos, station bugs, "
            "watermarks, or any other on-screen text or typography. Each cell looks like a clean "
            "cinematic still with no overlay; the thin neutral separator line described above is "
            "the only graphic between cells. Diegetic text that the script explicitly mandates "
            "inside the scene (e.g., a sign reading \"DANGER\") is the sole exception and is kept "
            "verbatim if and only if a cell description quotes it."
        )

        sections: List[str] = []

        # 顶部 reference 列表块（与 multiref2v 的 anchored prompt 风格一致）
        if reference_image_descriptors:
            ref_lines: List[str] = [
                f"This shot uses {len(reference_image_descriptors)} reference image(s):"
            ]
            for n, (_p, lbl) in enumerate(reference_image_descriptors, start=1):
                ref_lines.append(f"  <<<image_{n}>>>: {lbl or '(no label)'}")
            sections.append("\n".join(ref_lines))

        sections.append(header)
        sections.append("\n".join(cut_lines))
        if style:
            sections.append(f"Global style: {style.strip()}")
        if style_hint:
            sections.append(style_hint.strip())
        sections.append(negative)

        return "\n\n".join(sections)

    # ─────────────────────────────────────────────────────────────────────────
    # 路径管理
    # ─────────────────────────────────────────────────────────────────────────

    def _shot_dir(self, shot_idx: int, working_dir: Optional[str] = None) -> str:
        wd = working_dir or self.working_dir
        if not wd:
            raise ValueError("CompositeGridGenerator: working_dir 未设置")
        return os.path.join(wd, "shots", str(shot_idx))

    def get_composite_image_path(
        self, shot_idx: int, working_dir: Optional[str] = None
    ) -> str:
        return os.path.join(self._shot_dir(shot_idx, working_dir), "composite_grid.png")

    def get_panels_dir(
        self, shot_idx: int, working_dir: Optional[str] = None
    ) -> str:
        return os.path.join(self._shot_dir(shot_idx, working_dir), "grid_panels")

    # ─────────────────────────────────────────────────────────────────────────
    # 主入口：生成合成图
    # ─────────────────────────────────────────────────────────────────────────

    async def generate_composite_image(
        self,
        shot_idx: int,
        shot_description,
        video_ratio: str = "16:9",
        reference_image_path_and_text_pairs: Optional[List[Tuple[str, str]]] = None,
        style: str = "",
        working_dir: Optional[str] = None,
        force_regenerate: bool = False,
        also_copy_to_first_frame: bool = True,
        scene_image_path: Optional[str] = None,
        anchored_visual_descs: Optional[Dict[int, str]] = None,
        reference_image_descriptors: Optional[List[Tuple[str, str]]] = None,
    ) -> CompositeGridImageConfig:
        """
        为 shot 生成宫格合成图，并裁剪为独立面板。

        Args:
            shot_idx: shot 索引
            shot_description: ShotDescription 实例（含 internal_cuts）
            video_ratio: 最终视频的宽高比（也是每个格子的宽高比）
            reference_image_path_and_text_pairs: 参考图对（角色肖像/场景图等），
                作为 GPT Image 2 的 ref2i 输入；为 None 或空时走 t2i 通路
            style: 全局风格描述（追加到 prompt）
            working_dir: 覆盖 self.working_dir
            force_regenerate: 即使已存在也重新生成
            also_copy_to_first_frame: 是否同时复制为 first_frame.png（向后兼容
                现有 frame_events 与下游路径检查）
            scene_image_path: 场景参考图绝对路径（grid 路线下从 shot.key_element_ids[0]
                解析）。非空时：(a) 装入 reference_image_paths 首位作为 Image1；
                (b) 在 prompt 顶部注入 SCENE_ANCHOR_PROMPT_PREFIX 把"场景图 + 角色图"
                的语义关系告诉模型。None 时降级为旧行为。
            anchored_visual_descs: ``{cut_idx -> anchored_visual_desc}``，由
                pipeline 调 ``_build_anchored_visual_descs`` LLM 注入 ``<<<image_n>>>``
                锚点后的版本。命中的 cut_idx 用 anchored 文本替代原 visual_desc 拼
                prompt；未命中的走 fallback。None 时全部走原 visual_desc。
            reference_image_descriptors: ``[(path, label)]`` 顺序对，描述 image_1..N
                每张参考图代表的元素。非空时在 prompt 顶部加 reference 列表块，
                与 multiref2v 的 anchored prompt 风格一致。

        Returns:
            CompositeGridImageConfig（已填充 composite_image_path / cropped_panel_paths）
        """
        wd = working_dir or self.working_dir
        if not wd:
            raise ValueError("generate_composite_image 需要 working_dir")

        # 1. 解析 internal_cuts
        cuts = self.parse_internal_cuts(shot_description)
        if len(cuts) < 2:
            raise ValueError(
                f"Shot {shot_idx} internal_cuts 数量不足: {len(cuts)} (需 ≥ 2)"
            )
        # 路线 A (composite) 硬约束：合成图必须严格按 2×2 或 3×3 排列，因此 cuts
        # 必须为 4 或 9。storyboard agent 在 force_internal_cuts + strategy=composite 时
        # 已经在前置 prompt + 兜底 trim/pad 把 cuts 收敛到 {4, 9}。这里仅做最终防御。
        #
        # 参考图上限约束：grid2v 把每个格子作为一张独立 refimg2v 参考图下发，3×3=9 张
        # 会超过低上限模型（cap < 9）而被上游拒绝。故当
        # max_reference_images < 9 时，禁用 3×3，强制收敛到 2×2（4 格），多余 cut 截断。
        _allow_9 = (self.max_reference_images is None) or (self.max_reference_images >= 9)
        _valid_counts = (4, 9) if _allow_9 else (4,)
        if len(cuts) not in _valid_counts:
            if _allow_9:
                target = 4 if len(cuts) <= 6 else 9
            else:
                target = 4  # 低上限模型：只允许 2×2
            logger.warning(
                "Shot %d composite-grid: cuts=%d coerce 到 %d (allow_9=%s, max_ref=%s)",
                shot_idx, len(cuts), target, _allow_9, self.max_reference_images,
            )
            if len(cuts) > target:
                cuts = cuts[:target]
            else:
                # 用最后一个 cut 复制补齐（与 storyboard 兜底策略一致）
                from dramachain_agent.interfaces.internal_cut import InternalCut as _IC
                while len(cuts) < target:
                    src = cuts[-1]
                    cuts.append(_IC(
                        cut_idx=len(cuts),
                        visual_desc=src.visual_desc,
                        vis_char_idxs=list(src.vis_char_idxs or []),
                    ))
            for i, c in enumerate(cuts):
                c.cut_idx = i

        # 2. 强制 2×2 / 3×3 网格（路线 B 的硬约束，**不**用 compute_grid_dimensions）
        if len(cuts) == 4:
            rows, cols = 2, 2
        else:  # len(cuts) == 9
            rows, cols = 3, 3
        cfg = CompositeGridImageConfig(
            cuts=cuts,
            grid_rows=rows,
            grid_cols=cols,
            cell_aspect_ratio=video_ratio,
        )

        # 3. 准备路径
        shot_dir = self._shot_dir(shot_idx, wd)
        os.makedirs(shot_dir, exist_ok=True)
        composite_path = self.get_composite_image_path(shot_idx, wd)
        panels_dir = self.get_panels_dir(shot_idx, wd)

        # 4. 缓存检查
        if (
            not force_regenerate
            and os.path.exists(composite_path)
            and os.path.exists(panels_dir)
            and any(
                fn.startswith("panel_") and fn.endswith(".png")
                for fn in os.listdir(panels_dir)
            )
        ):
            logger.info(
                "Shot %d 已存在合成图，复用: %s", shot_idx, composite_path
            )
            cfg.composite_image_path = composite_path
            cfg.cropped_panel_paths = sorted(
                [
                    os.path.join(panels_dir, fn)
                    for fn in os.listdir(panels_dir)
                    if fn.startswith("panel_") and fn.endswith(".png")
                ],
                key=lambda p: int(
                    os.path.splitext(os.path.basename(p))[0].split("_")[-1]
                ),
            )
            if also_copy_to_first_frame:
                self._mirror_to_first_frame(shot_idx, composite_path, wd)
            # 缓存命中也补写 prompt 文件（前端展示用）。当历史任务在 prompt 持久化
            # 功能上线之前生成的合成图，第一次刷新页面会触发本路径，按当前 prompt
            # 构造逻辑事后回填一份 composite_grid_prompt.json。
            cg_prompt_path = os.path.join(shot_dir, "composite_grid_prompt.json")
            if not os.path.exists(cg_prompt_path):
                try:
                    _cached_prompt = self.build_composite_prompt(
                        cuts=cuts, grid_rows=rows, grid_cols=cols,
                        cell_aspect_ratio=video_ratio, style=style,
                        anchored_visual_descs=anchored_visual_descs,
                        reference_image_descriptors=reference_image_descriptors,
                    )
                    _scene_used_cached = bool(scene_image_path) and os.path.exists(scene_image_path or "")
                    if _scene_used_cached:
                        _cached_prompt = SCENE_ANCHOR_PROMPT_PREFIX.format(
                            grid_rows=rows, grid_cols=cols, N=len(cuts)
                        ) + _cached_prompt
                    _cached_refs: List[str] = []
                    _cached_seen: set = set()
                    if _scene_used_cached:
                        _cached_refs.append(scene_image_path)
                        _cached_seen.add(os.path.abspath(scene_image_path))
                    if reference_image_path_and_text_pairs:
                        for _p, _ in reference_image_path_and_text_pairs:
                            if not (_p and os.path.exists(_p)):
                                continue
                            _k = os.path.abspath(_p)
                            if _k in _cached_seen:
                                continue
                            _cached_seen.add(_k)
                            _cached_refs.append(_p)
                    import json as _json
                    from datetime import datetime as _dt
                    with open(cg_prompt_path, "w", encoding="utf-8") as _pf:
                        _json.dump({
                            "text_prompt": _cached_prompt,
                            "reference_image_paths": _cached_refs,
                            "scene_anchor_used": _scene_used_cached,
                            "scene_image_path": scene_image_path if _scene_used_cached else None,
                            "grid_rows": rows, "grid_cols": cols, "n_cuts": len(cuts),
                            "video_ratio": video_ratio,
                            "ts": _dt.now().isoformat(),
                            "_backfilled_from_cache": True,
                        }, _pf, ensure_ascii=False, indent=2)
                except Exception as _be:
                    logger.debug("composite_grid_prompt.json 回补失败: %s", _be)
            return cfg

        # 5. 构建 prompt
        prompt = self.build_composite_prompt(
            cuts=cuts,
            grid_rows=rows,
            grid_cols=cols,
            cell_aspect_ratio=video_ratio,
            style=style,
            anchored_visual_descs=anchored_visual_descs,
            reference_image_descriptors=reference_image_descriptors,
        )

        # 5.1 场景锚定前缀（仅在传入 scene_image_path 且文件存在时注入）。
        scene_anchor_used = bool(scene_image_path) and os.path.exists(scene_image_path or "")
        if scene_anchor_used:
            prompt = SCENE_ANCHOR_PROMPT_PREFIX.format(
                grid_rows=rows, grid_cols=cols, N=len(cuts)
            ) + prompt

        # 5.2 reference_image_paths 装配：scene 首位（如果存在），其余按原顺序追加
        # 并按绝对路径去重（避免 scene_path 同时也在 character pairs 里时重复）。
        ref_paths: List[str] = []
        seen_refs: set = set()
        if scene_anchor_used:
            ref_paths.append(scene_image_path)
            seen_refs.add(os.path.abspath(scene_image_path))
        if reference_image_path_and_text_pairs:
            for path, _desc in reference_image_path_and_text_pairs:
                if not (path and os.path.exists(path)):
                    continue
                key = os.path.abspath(path)
                if key in seen_refs:
                    continue
                seen_refs.add(key)
                ref_paths.append(path)

        logger.info(
            "Shot %d 生成宫格合成图: %dx%d (%d cuts), scene=%s, refs=%d, ratio=%s",
            shot_idx, rows, cols, len(cuts), "yes" if scene_anchor_used else "no",
            len(ref_paths), video_ratio,
        )

        # 持久化 prompt + 参考图路径，供前端 artifacts 展示（与 first_frame_selector_output
        # 同等地位 — 让用户看清合成图是怎么"被生成"的）。
        try:
            import json as _json
            from datetime import datetime as _dt
            prompt_record = {
                "text_prompt": prompt,
                "reference_image_paths": list(ref_paths),
                "scene_anchor_used": scene_anchor_used,
                "scene_image_path": scene_image_path if scene_anchor_used else None,
                "grid_rows": rows,
                "grid_cols": cols,
                "n_cuts": len(cuts),
                "video_ratio": video_ratio,
                "ts": _dt.now().isoformat(),
            }
            with open(
                os.path.join(shot_dir, "composite_grid_prompt.json"),
                "w",
                encoding="utf-8",
            ) as _pf:
                _json.dump(prompt_record, _pf, ensure_ascii=False, indent=2)
        except Exception as _pe:
            logger.debug("composite_grid_prompt.json 写入失败: %s", _pe)

        # 6. 调用 image_generator
        params = dict(self.image_inference_params or {})
        # 合成图建议用更大尺寸，确保每个格子细节充足
        # 不在此处强制覆盖 size，由调用方/YAML 决定
        try:
            img: ImageOutput = await self.image_generator.generate_single_image(
                prompt=prompt,
                reference_image_paths=ref_paths,
                **params,
            )
        except Exception as e:
            logger.error("Shot %d 合成图生成失败: %s", shot_idx, e)
            raise

        # 7. 保存合成图
        img.save(composite_path)
        validate_composite_image(composite_path)

        # 8. 裁剪面板
        panel_paths = crop_composite_to_panels(
            composite_image_path=composite_path,
            grid_rows=rows,
            grid_cols=cols,
            output_dir=panels_dir,
            num_cuts=len(cuts),
        )

        cfg.composite_image_path = composite_path
        cfg.cropped_panel_paths = panel_paths

        # 9. 兼容拷贝
        if also_copy_to_first_frame:
            self._mirror_to_first_frame(shot_idx, composite_path, wd)

        logger.info(
            "Shot %d 合成图完成: %s (panels=%d)",
            shot_idx, composite_path, len(panel_paths),
        )

        return cfg

    def _mirror_to_first_frame(
        self, shot_idx: int, composite_path: str, working_dir: str
    ) -> None:
        """
        将合成图复制为 shots/<idx>/first_frame.png（向后兼容现有 pipeline 检查）。

        现有视频生成路径在多处假定 first_frame.png 存在；为减少风险，
        我们保留这一文件作为 alias。
        """
        try:
            ff_path = os.path.join(
                working_dir, "shots", str(shot_idx), "first_frame.png"
            )
            if not os.path.exists(ff_path) or not os.path.samefile(
                composite_path, ff_path
            ):
                shutil.copy(composite_path, ff_path)
        except Exception as e:
            logger.debug(
                "镜像 composite -> first_frame.png 失败 (shot %d): %s",
                shot_idx, e,
            )


def create_composite_grid_generator(
    image_generator,
    image_inference_params: Optional[Dict[str, Any]] = None,
    working_dir: Optional[str] = None,
    **kwargs,
) -> CompositeGridGenerator:
    """工厂函数。"""
    return CompositeGridGenerator(
        image_generator=image_generator,
        image_inference_params=image_inference_params,
        working_dir=working_dir,
        **kwargs,
    )


__all__ = [
    "CompositeGridGenerator",
    "create_composite_grid_generator",
]
