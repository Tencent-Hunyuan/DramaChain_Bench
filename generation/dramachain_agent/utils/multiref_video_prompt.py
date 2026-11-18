# -*- coding: utf-8 -*-
"""
共享 helper：构建 multiref2v / smartref2v 模式的视频生成 prompt（展示/重建用）。

本模块是 ``pipelines/script2video_pipeline.py:_build_multiref_video_prompt`` 的
展示侧单一 source of truth，供 web（artifacts.py / evaluation.py / edit.py）以及
``tools/export_report.py`` 报告组装复用，避免同一段 anchored prompt 装配逻辑被
独立复刻多份导致漂移。

放在 ``utils/`` 而非 ``web/helpers.py``，是为了让 ``tools/export_report.py``
这类独立 CLI 工具能在**不引入 FastAPI / web 目录初始化副作用**的前提下复用。
``web/helpers.py`` 仍 re-export 同名符号以保持向后兼容。
"""
from __future__ import annotations


def build_multiref_video_prompt_for_display(
    *,
    shot_desc_data: dict,
    reference_labels: list[str],
    style_text: str = "",
    characters: list | None = None,
    use_anchored: bool = True,
) -> str:
    """Reconstruct the multiref2v / smartref2v video prompt for display.

    ``characters`` (optional): characters.json 解析后的 list[dict]。传入时会对
    motion_desc / audio_desc / _anchored_motion_desc 中的 ``[Speaker] <phrase>``
    行做跨 shot 代称统一化（fuzzy 匹配 ``static_features`` 紧凑短语）。

    ``use_anchored``：
      - True（默认）= 打标后：优先用持久化的 ``_anchored_motion_desc``（含内联
        ``<<<image_n>>>`` 锚点）；缺失时走 pipeline fallback（顶部 reference 列表 +
        原 motion_desc）。这是实际下发给视频模型的 prompt。
      - False = 打标前：忽略锚点版本，直接用原始 ``motion_desc``（无任何 image 标签），
        用于前端「打标前 / 打标后」对比展示。"""
    anchored = (shot_desc_data.get("_anchored_motion_desc") or "").strip() \
        if isinstance(shot_desc_data, dict) else ""
    motion_desc = (shot_desc_data.get("motion_desc") or "").strip() \
        if isinstance(shot_desc_data, dict) else ""
    audio_desc = (shot_desc_data.get("audio_desc") or "").strip() \
        if isinstance(shot_desc_data, dict) else ""

    # [Speaker] 代称跨 shot 统一化
    if characters:
        try:
            from dramachain_agent.utils.speaker_normalize import normalize_speaker_phrases_in_text
            anchored = normalize_speaker_phrases_in_text(anchored, characters)
            motion_desc = normalize_speaker_phrases_in_text(motion_desc, characters)
            audio_desc = normalize_speaker_phrases_in_text(audio_desc, characters)
        except Exception:
            pass

    lines: list[str] = []

    if not use_anchored:
        # 打标前：纯原始 motion_desc，不含 <<<image_n>>> 锚点 / reference 列表。
        if motion_desc:
            lines.append(motion_desc)
    elif anchored:
        lines.append(anchored)
    else:
        # Fallback: top reference list + raw motion_desc (matches pipeline
        # fallback when LLM anchoring failed or hasn't run yet).
        if reference_labels:
            lines.append(
                f"This shot uses {len(reference_labels)} reference image(s):"
            )
            for n, lbl in enumerate(reference_labels, start=1):
                lines.append(f"  <<<image_{n}>>>: {lbl}")
        if motion_desc:
            lines.append(motion_desc)

    # Voice Style（音色）— 与 pipeline _build_multiref_video_prompt 一致，放在
    # Audio 之前；无 voice_style / 无匹配说话人时不输出，避免 UI 与实际 prompt 不一致。
    if characters and audio_desc:
        try:
            from dramachain_agent.utils.speaker_normalize import build_voicestyle_lines
            _vs = build_voicestyle_lines(audio_desc.splitlines(), characters)
            if _vs:
                lines.append("Voice Style\n" + "\n".join(_vs))
        except Exception:
            pass

    # 新范式：实际下发的 anchored 正文已把 {台词}/<音效> 内联，不单列 Audio 段。
    # 仅当展示的不是 anchored 正文时（打标前预览，或 anchored 缺失走 fallback）才补 Audio，
    # 与 pipeline _build_multiref_video_prompt 的行为保持一致，避免 UI 与实际 prompt 不符。
    _body_is_anchored = bool(use_anchored and anchored)
    if audio_desc and not _body_is_anchored:
        lines.append(f"Audio: {audio_desc}")
    if style_text:
        lines.append(f"视频风格要求：{style_text}")
    lines.append("no music. no subtitles.")

    return "\n\n".join(lines)


__all__ = ["build_multiref_video_prompt_for_display"]
