# -*- coding: utf-8 -*-
"""
共享 helper：构建 grid2v / keyframe2v 模式的视频生成 prompt。

本模块是 ``pipelines/script2video_pipeline.py:_build_composite_grid_video_prompt``
与 web 三处 prompt 重建（artifacts.py / evaluation.py / edit.py）的**单一 source
of truth**，避免同一段时间戳/Storyboard 模板逻辑被独立复刻多份导致漂移。

设计要点：
  1. helper 自身**不读 YAML、不读 inference_params、不解析字符串型 duration**
     —— 解析责任全交给调用方，helper 只接受 ``Optional[float]`` 总时长。
     调用方应该用 ``coerce_duration_seconds`` 把 int / float / str 都
     normalize 成 float 后再传进来。
  2. **时间戳新优先级**（修复 prompt 时间线被错误固定为 5s 的 bug）：

       有 _total 已知:
           hints 全有 → 按 hints 比例缩放，使 sum = _total
           hints 不全 → _total / N 等分

       无 _total（adaptive_duration off + YAML 也没填）:
           hints 全有 → 用 hints 绝对值（保留旧 fallback 行为，无回归）
           hints 不全 → 不写时间戳，只列 "Cut k：…"

     旧逻辑 "hints 全有就强用 hint sum" 是错的：storyboard agent 在
     duration_estimation 之前就跑完，LLM 写 ``duration_hint`` 时根本不知道
     adapted duration，hint sum 与真实视频时长几乎不可能一致；hints 应该被
     视为"相对节拍"，而不是绝对秒数。
"""
from __future__ import annotations

import re
from typing import List, Optional, Tuple


def coerce_duration_seconds(value) -> Optional[float]:
    """把 int / float / str（'5' / '12.5'） / None 都 normalize 成 float。

    Why：``_apply_adaptive_duration`` 用 ``original_type(clamped)`` 保留 vparams
    原 dtype，所以部分模型（YAML 里 ``duration: '5'``）
    出来仍然是字符串。同样 ``video_candidates/index.json`` 里的 ``actual_duration``
    虽然历史上一直是 int，但保险起见也走同一套 normalize。

    Returns:
        ``float > 0`` 表示有效；``None`` 表示无法解析或 <= 0。
    """
    if value is None:
        return None
    if isinstance(value, bool):  # bool 是 int 的子类，单独排除避免误判 True=1.0
        return None
    if isinstance(value, (int, float)):
        return float(value) if value > 0 else None
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return None
        try:
            v = float(s)
        except (ValueError, TypeError):
            return None
        return v if v > 0 else None
    return None


def build_grid_video_prompt_for_display(
    *,
    shot_desc_data: dict,
    is_multi_keyframe: bool,
    grid_rows: Optional[int] = None,
    grid_cols: Optional[int] = None,
    total_duration: Optional[float] = None,
    style_text: str = "",
    refined_motion_descs: Optional[dict] = None,
    characters: Optional[list] = None,
    allow_photoreal: Optional[bool] = None,
) -> str:
    """构建 grid2v / keyframe2v 模式的 Storyboard 视频 prompt。

    ``characters``：当任务是含对白的剧本时传入 characters.json 解析后的 list[dict]
    （或 ``CharacterInScene`` 列表）。pipeline 会基于此对每个 cut 的 audio_desc
    中 ``[Speaker] <phrase>`` 行做跨 shot 代称统一化（fuzzy 匹配 ``static_features``
    紧凑短语）。``None`` 时跳过规范化。

    输出包含五段：
      1. ``Storyboard Content`` — 顶部基准声明（强调"每帧作为关键帧"）+ 按 cut
         时间窗逐段输出 ``cut.motion_desc``（fallback ``cut.visual_desc``）。
      2. ``Storyboard Audio Description`` — 仅 ``[Sound Effect]`` 行，按 cut 时间窗。
      3. ``Storyboard Dialogue`` — 仅 ``[Speaker]`` 行；相邻 cut 同句台词合并为
         单一时间窗（speaker + 台词正文规范化匹配，忽略 emotion 差异）。
      4. ``视频风格要求：…`` — 全局风格。
      5. 固定收尾：``保持风格和参考图一致 / 不能出现水印和字幕 / 不要生成
         背景音乐 / 流畅自然符合物理``；仅当 ``allow_photoreal=False``（漫剧等
         2D 题材）时追加 ``不能出现写实和 3D 动画``。

    Args:
        shot_desc_data: shot_description.json 解析后的 dict（pipeline 调用方应
            传 ``shot_description.model_dump()``）。读取键：``internal_cuts``、
            ``audio_desc``。
        is_multi_keyframe: ``True`` = keyframe2v / grid2v 切片（两者 prompt 文案
            统一为"N 张独立关键帧按时间顺序"）；``False`` = 单张 contact-sheet
            旧布局（仅历史任务可能走到，文案描述 grid_rows × grid_cols 阅读时序）。
        grid_rows: 仅 ``is_multi_keyframe=False`` 路径用，描述 contact-sheet 行数。
        grid_cols: 同上，列数。
        total_duration: 已 normalize 的真实总秒数（pipeline 来源：vparams 适配后
            的 ``duration_seconds`` / ``duration``；web 来源：``video_candidates/
            index.json`` 的 ``actual_duration``，fallback YAML 默认）。
            ``None`` 时进入兜底分支（见模块 docstring 时间戳新优先级）。
        style_text: 全局风格文本。pipeline 来源：``self._style``；web 来源：
            ``style.txt``。空字符串时不写"视频风格要求：…"段。
        allow_photoreal: 是否允许写实 / 真人 / 3D 画面。``None``（默认）→ 由
            ``style_text`` 经 ``dramachain_agent.interfaces.style_preset.style_allows_photoreal``
            解析（未命中预设回退到 ``False``，即漫剧行为）。``True`` 时收尾约束
            **不再**注入"不能出现写实和 3D 动画"，从而支持真人剧。
        refined_motion_descs: 可选 ``{cut_idx: refined_motion_desc}`` 映射。当传入
            且对应 cut_idx 命中时，**优先使用 refined 文本替代原 motion_desc**。
            来源：VLM 视觉精修步骤（``_load_or_build_visual_refined_motion_descs``
            的输出，落盘在 ``shots/<idx>/_visual_refined_motion_descs.json``）。
            未命中或 ``None`` 时仍走原 cut.motion_desc / visual_desc 文本路径。

    Returns:
        拼好的 Storyboard 视频 prompt 字符串。
    """
    # —— 1. 解析 cuts ——（dict 形式，复用既有顺序：按 cut_idx 升序）
    cuts_raw = (shot_desc_data or {}).get("internal_cuts") or []
    cuts: List[dict] = [c for c in cuts_raw if isinstance(c, dict)]
    cuts.sort(key=lambda c: c.get("cut_idx", 0))
    N = len(cuts)

    # —— 1.5 [Speaker] 代称跨 shot 统一化 ——
    # 把每个 cut 的 audio_desc + motion_desc 中 [Speaker] 行的 phrase 替换为
    # 基于 characters.static_features 的 canonical 短语，确保下游视频模型在跨
    # shot 看到同一人时收到完全一致的 visible-feature phrase。
    if characters:
        try:
            from dramachain_agent.utils.speaker_normalize import normalize_speaker_phrases_in_text
            _normalized_cuts: List[dict] = []
            for _c in cuts:
                _nc = dict(_c)
                if "audio_desc" in _nc:
                    _nc["audio_desc"] = normalize_speaker_phrases_in_text(
                        _nc.get("audio_desc"), characters
                    )
                if "motion_desc" in _nc:
                    _nc["motion_desc"] = normalize_speaker_phrases_in_text(
                        _nc.get("motion_desc"), characters
                    )
                _normalized_cuts.append(_nc)
            cuts = _normalized_cuts
            # shot-level audio_desc 也规范化（兜底分支可能用到）
            shot_desc_data = dict(shot_desc_data or {})
            if "audio_desc" in shot_desc_data:
                shot_desc_data["audio_desc"] = normalize_speaker_phrases_in_text(
                    shot_desc_data.get("audio_desc"), characters
                )
        except Exception:
            pass

    # —— 2. 计算每段时间戳（新优先级）——
    _seg_starts: List[Optional[float]] = [None] * N
    _seg_ends: List[Optional[float]] = [None] * N
    _hints = [c.get("duration_hint") for c in cuts]
    _all_hints = N > 0 and all(
        isinstance(h, (int, float)) and not isinstance(h, bool) and h and h > 0
        for h in _hints
    )

    if total_duration and total_duration > 0 and N > 0:
        if _all_hints:
            # hints 视为相对节拍，按 total_duration / hint_sum 等比缩放。
            _hint_sum = sum(float(h) for h in _hints)
            _scale = (total_duration / _hint_sum) if _hint_sum > 0 else 1.0
            _t = 0.0
            for _i, _h in enumerate(_hints):
                _seg_starts[_i] = _t
                _t += float(_h) * _scale
                _seg_ends[_i] = _t
        else:
            # hints 不全：按 total_duration 等分到 N 段。
            _step = total_duration / N
            for _i in range(N):
                _seg_starts[_i] = _i * _step
                _seg_ends[_i] = (_i + 1) * _step
    elif _all_hints:
        # _total 未知（adaptive off + YAML 也没填）：fallback 用 hints 绝对值，
        # 避免回归。
        _t = 0.0
        for _i, _h in enumerate(_hints):
            _seg_starts[_i] = _t
            _t += float(_h)
            _seg_ends[_i] = _t
    # else: _total 缺失且 hints 不全 → 全 None，不写时间戳，下方落到 "Cut k：" 序号。

    def _fmt_t(x: Optional[float]) -> str:
        if x is None:
            return ""
        # 整数显示为整数（"3"），否则按 1 位小数（"3.5"）；末尾零去掉。
        if abs(x - round(x)) < 1e-6:
            return f"{int(round(x))}"
        return f"{x:.1f}".rstrip("0").rstrip(".")

    lines: List[str] = []

    # —— 段 1：分镜叙事内容 ——（去掉 "Storyboard Content" 段头：用户偏好，
    # 视频 prompt 顶部直接以"基于多张关键帧合成视频..."的内容文起手，更接近
    # 模型期望的自然指令语气，避免出现协议风格的标签。）
    _content_lines: List[str] = []
    if is_multi_keyframe:
        # keyframe2v 与 grid2v 切片共用 — N 张独立关键帧按时间顺序。
        _content_lines.append(
            f"基于提供的多张关键帧（image #1 → image #{N}）合成高质量动画视频。"
            "请以这套关键帧为核心剧情线索与构图基准，从 image #1 开始，"
            "在保持画面风格与叙事逻辑高度一致的基础上，平滑演进至后续画面。"
            "视频应呈现连贯的动态流转与自然的视觉过渡，整体节奏紧凑流畅，"
            "重点实现镜头间的有机衔接与主体动作表达："
        )
    else:
        # 历史单张 contact-sheet 布局 — 单张大图按 grid 排布阅读时序。
        _gr = grid_rows or (3 if N == 9 else 2)
        _gc = grid_cols or (3 if N == 9 else 2)
        if _gr == 2 and _gc == 2:
            _reading_order = "标准阅读时序：左上→右上→左下→右下"
        elif _gr == 3 and _gc == 3:
            _reading_order = (
                "标准阅读时序：左上→中上→右上→左中→正中→右中→左下→中下→右下"
            )
        else:
            _reading_order = "标准阅读时序：先沿首行从左到右，再换行向下，直至右下"
        _content_lines.append(
            f"基于 {_gr}×{_gc} {N} 格分镜关键帧（{_reading_order}）合成高质量动画视频，"
            "以该套分镜图为剧情走向与画面构图基准，从左上角第一帧分镜起始，"
            "逐格按时序串联所有关键帧；"
            f"{N} 格均为独立时间节点画面，通过关键帧间平滑时序插帧衔接，"
            "全程不出现宫格分屏、拼接及宫格本体画面；"
            "整体节奏紧凑流畅，镜头与动作编排："
        )

    # 把 refined_motion_descs 的 key 统一成 int（来自 JSON 时可能是 str）。
    _refined: dict = {}
    if isinstance(refined_motion_descs, dict):
        for _k, _v in refined_motion_descs.items():
            try:
                _refined[int(_k)] = (_v or "").strip()
            except (TypeError, ValueError):
                continue

    for _i, _c in enumerate(cuts):
        # VLM refined 优先，按 cut_idx 命中；缺失时回到原 motion_desc / visual_desc。
        _ci = _c.get("cut_idx")
        try:
            _ci_int = int(_ci) if _ci is not None else None
        except (TypeError, ValueError):
            _ci_int = None
        _md = ""
        if _ci_int is not None and _ci_int in _refined:
            _md = _refined[_ci_int]
        if not _md:
            _md = (_c.get("motion_desc") or _c.get("visual_desc") or "").strip()
        if not _md:
            continue
        _ts = _seg_starts[_i]
        _te = _seg_ends[_i]
        if _ts is not None and _te is not None:
            _content_lines.append(f"{_fmt_t(_ts)}-{_fmt_t(_te)}s：")
        else:
            _content_lines.append(f"Cut {_i + 1}：")
        _content_lines.append(_md)
    lines.append("\n".join(_content_lines))

    # —— 段 2/3 准备：把每个 cut 的 audio_desc 拆成 SFX 行 vs [Speaker] 行 ——
    # 规则（与 storyboard 系统提示词保持一致）：
    #   - "[Sound Effect]" 起头 → SFX
    #   - "[Speaker]"        → Dialogue
    #   - 其它无 tag 行       → 保守归 SFX
    # 台词跨 cut 合并：相邻 cut 出现同一行 [Speaker] 文案（按 speaker+台词正文
    # 规范化签名比对，忽略 emotion 大小写差异）合并为同一时间窗。
    def _classify_audio_lines(raw: str) -> Tuple[List[str], List[str]]:
        sfx_out: List[str] = []
        dlg_out: List[str] = []
        for ln in (raw or "").splitlines():
            s = ln.strip()
            if not s:
                continue
            head = s[:32].lower()
            if head.startswith("[sound effect]"):
                sfx_out.append(s)
            elif head.startswith("[speaker]"):
                dlg_out.append(s)
            else:
                sfx_out.append(s)
        return sfx_out, dlg_out

    def _dlg_signature(line: str) -> str:
        s = line.strip()
        m = re.match(r"^\[Speaker\]\s*(.+?)\s*(?:\(([^)]*)\))?\s*[:：]\s*(.+)$", s, re.IGNORECASE)
        if not m:
            return s.lower()
        name = (m.group(1) or "").strip().lower()
        text = (m.group(3) or "").strip().lower()
        return f"{name}|{text}"

    _sfx_per_cut: List[List[str]] = [[] for _ in range(N)]
    _dlg_per_cut: List[List[str]] = [[] for _ in range(N)]
    _has_any_cut_audio = False
    for _i, _c in enumerate(cuts):
        _ad = (_c.get("audio_desc") or "").strip()
        if not _ad:
            continue
        _has_any_cut_audio = True
        _sfx_per_cut[_i], _dlg_per_cut[_i] = _classify_audio_lines(_ad)

    # —— 段 2：Storyboard Audio Description（仅 SFX，按 cut 时间窗逐段输出）——
    _audio_lines: List[str] = []
    if _has_any_cut_audio and any(_sfx_per_cut):
        _audio_lines.append("Storyboard Audio Description")
        for _i in range(N):
            _sfx = _sfx_per_cut[_i]
            if not _sfx:
                continue
            _ts = _seg_starts[_i]
            _te = _seg_ends[_i]
            if _ts is not None and _te is not None:
                _audio_lines.append(f"{_fmt_t(_ts)}~{_fmt_t(_te)}s:")
            else:
                _audio_lines.append(f"Cut {_i + 1}:")
            _audio_lines.append("\n".join(_sfx))
    elif not _has_any_cut_audio:
        # 兜底：cut 全无 audio 时用 shot 级 audio_desc（不区分 SFX/台词）
        _ga = ((shot_desc_data or {}).get("audio_desc") or "").strip()
        if _ga:
            _audio_lines.append("Storyboard Audio Description")
            _audio_lines.append(_ga)
    if _audio_lines:
        lines.append("\n".join(_audio_lines))

    # —— 段 3：Storyboard Dialogue（仅 [Speaker] 行；相邻 cut 同句台词合并）——
    _dlg_segments: List[Tuple[Optional[float], Optional[float], List[str]]] = []
    for _i in range(N):
        for line in _dlg_per_cut[_i]:
            sig = _dlg_signature(line)
            if (
                _dlg_segments
                and _dlg_segments[-1][2] == [line]  # 完全相同原文
                and _dlg_segments[-1][1] is not None
                and _seg_starts[_i] is not None
                and abs(_dlg_segments[-1][1] - _seg_starts[_i]) < 1e-6
            ):
                # 同一行原文紧邻续接 → 直接拓宽末段右边界
                prev = _dlg_segments[-1]
                _dlg_segments[-1] = (prev[0], _seg_ends[_i], prev[2])
                continue
            # 退化合并：签名一致（忽略 emotion 差异）也允许合并
            if (
                _dlg_segments
                and len(_dlg_segments[-1][2]) == 1
                and _dlg_signature(_dlg_segments[-1][2][0]) == sig
                and _dlg_segments[-1][1] is not None
                and _seg_starts[_i] is not None
                and abs(_dlg_segments[-1][1] - _seg_starts[_i]) < 1e-6
            ):
                prev = _dlg_segments[-1]
                _dlg_segments[-1] = (prev[0], _seg_ends[_i], prev[2])
                continue
            _dlg_segments.append((_seg_starts[_i], _seg_ends[_i], [line]))

    if _dlg_segments:
        # —— 段 3.0：Voice Style（放在 Storyboard Dialogue 之前）——
        # 为本 shot 出现的说话角色列出与其绑定的 voice_style，使音频可用的
        # 视频模型能把"声音→说话人"对应上。character 用与 [Speaker] 行一致的
        # canonical 代称。无 voice_style / 无匹配说话人时不输出该段。
        if characters:
            try:
                from dramachain_agent.utils.speaker_normalize import build_voicestyle_lines
                _all_dlg_lines = [t for _seg in _dlg_segments for t in _seg[2]]
                _vs_lines = build_voicestyle_lines(_all_dlg_lines, characters)
                if _vs_lines:
                    lines.append("Voice Style\n" + "\n".join(_vs_lines))
            except Exception:
                pass

        _dlg_lines: List[str] = ["Storyboard Dialogue"]
        for _ts, _te, _texts in _dlg_segments:
            if _ts is not None and _te is not None:
                _dlg_lines.append(f"{_fmt_t(_ts)}~{_fmt_t(_te)}s:")
            _dlg_lines.append("\n".join(_texts))
        lines.append("\n".join(_dlg_lines))

    # —— 段 4：视频风格要求 ——
    style_text = (style_text or "").strip()
    if style_text:
        lines.append(f"视频风格要求：{style_text}")

    # —— 段 5：固定收尾约束 ——
    # 反写实约束仅在"不允许写实"（漫剧等 2D 题材）时注入。allow_photoreal=None
    # 时由 style_text 解析预设决定，未命中预设回退到 False（保持漫剧历史行为）。
    if allow_photoreal is None:
        try:
            from dramachain_agent.interfaces.style_preset import style_allows_photoreal
            allow_photoreal = style_allows_photoreal(style_text)
        except Exception:
            allow_photoreal = False
    _closing = (
        "保持风格和参考图一致，视频中不能出现水印和字幕。不要生成背景音乐。"
        "视频中要保证流畅、自然且符合物理规律的动态化效果，不要出现静态平移的动作。"
    )
    if not allow_photoreal:
        _closing += "不能出现任何写实和3D动画的画面效果。"
    lines.append(_closing)

    return "\n\n".join(lines)


