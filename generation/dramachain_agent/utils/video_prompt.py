import os
import re
from typing import Any, Mapping, Optional

import yaml


def _is_truthy(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "y", "on"}:
            return True
        if normalized in {"0", "false", "no", "n", "off", ""}:
            return False
    return default


def get_video_generator_ref(video_generator: Any) -> str:
    if video_generator is None:
        return ""
    cls = video_generator.__class__
    return f"{cls.__module__}.{cls.__name__}"


def load_working_dir_video_generator_config(working_dir: Optional[str]) -> dict:
    if not isinstance(working_dir, str) or not working_dir:
        return {}

    temp_config_path = os.path.join(working_dir, ".temp_config.yaml")
    if not os.path.exists(temp_config_path):
        return {}

    try:
        with open(temp_config_path, "r", encoding="utf-8") as f:
            temp_config = yaml.safe_load(f)
    except Exception:
        return {}

    if not isinstance(temp_config, dict):
        return {}

    video_cfg = temp_config.get("video_generator")
    return video_cfg if isinstance(video_cfg, dict) else {}


def video_generator_supports_audio(
    video_generator_ref: Optional[str],
    inference_params: Optional[Mapping[str, Any]] = None,
    mode: Optional[str] = None,
) -> bool:
    ref = str(video_generator_ref or "").lower()
    params = dict(inference_params or {})
    normalized_mode = str(mode or "").strip().lower()

    if "veo" in ref:
        return _is_truthy(params.get("generate_audio"), default=True)

    if "seedance" in ref:
        return _is_truthy(params.get("generate_audio"), default=False)

    if "generate_audio" in params:
        return _is_truthy(params.get("generate_audio"), default=False)
    if "generate_audio_switch" in params:
        return _is_truthy(params.get("generate_audio_switch"), default=False)
    if "sound" in params:
        return _is_truthy(params.get("sound"), default=False)
    return False


# Regex pattern matching speaker/dialogue lines in audio_desc.
# Covers both English "[Speaker]" and Chinese "[说话]" prefixes.
_SPEAKER_LINE_RE = re.compile(r"^\s*\[(Speaker|说话)\]", re.IGNORECASE)

# Extract the actual dialogue text after the colon in a [Speaker] line.
_SPEAKER_DIALOGUE_RE = re.compile(
    r"^\s*\[(Speaker|说话)\]\s*[^:：]*[：:]\s*(.+)$", re.IGNORECASE
)

_SHORT_DIALOGUE_THRESHOLD = 6

_QUOTE_OPEN_CHARS = "\u201c\u300c\u2018\""


def _dialogue_present_in_motion(dialogue: str, motion: str) -> bool:
    """Check whether *dialogue* is already represented in *motion*.

    For longer dialogue (> threshold) a plain substring check is reliable.
    For shorter dialogue, require it to be preceded by an opening quote
    character to avoid false positives from partial-word matches in
    Chinese text (e.g. ``"啊"`` matching inside ``"惊啊"``).
    """
    if not dialogue or not motion:
        return False
    if len(dialogue) > _SHORT_DIALOGUE_THRESHOLD:
        return dialogue in motion
    return any(f"{q}{dialogue}" in motion for q in _QUOTE_OPEN_CHARS)


def _strip_redundant_speaker_lines(audio_text: str, motion_text: str) -> str:
    """Remove speaker/dialogue lines from *audio_text* only when the
    dialogue content is already present in *motion_text*.

    Lines whose dialogue is NOT found in *motion_text* are kept so that
    audio-capable video generators still receive the dialogue cues.

    Returns the filtered text (may be empty).
    """
    if not audio_text:
        return ""
    kept = []
    for line in audio_text.splitlines():
        if _SPEAKER_LINE_RE.match(line):
            m = _SPEAKER_DIALOGUE_RE.match(line)
            if m and motion_text:
                dialogue = m.group(2).strip()
                if dialogue and _dialogue_present_in_motion(dialogue, motion_text):
                    continue
            kept.append(line)
        else:
            kept.append(line)
    return "\n".join(kept).strip()


def build_video_generation_prompt(
    motion_desc: Optional[str],
    audio_desc: Optional[str],
    video_generator_ref: Optional[str],
    inference_params: Optional[Mapping[str, Any]] = None,
    mode: Optional[str] = None,
    style: Optional[str] = None,
    characters: Optional[list] = None,
) -> str:
    motion_text = str(motion_desc or "").strip()
    audio_text = str(audio_desc or "").strip()

    # [Speaker] 代称跨 shot 统一化（与 grid_video_prompt 一致）：
    # 用 characters.static_features 的紧凑短语替换 LLM 漂移的 phrase。
    if characters and (audio_text or motion_text):
        try:
            from dramachain_agent.utils.speaker_normalize import normalize_speaker_phrases_in_text
            if audio_text:
                audio_text = normalize_speaker_phrases_in_text(audio_text, characters)
            if motion_text:
                motion_text = normalize_speaker_phrases_in_text(motion_text, characters)
        except Exception:
            pass

    # Voice Style 段：为本 shot 出现的说话角色列出与其绑定的 voice_style，
    # 放在台词（[Speaker] 行）之前，使音频可用的视频模型把"声音→说话人"对应上。
    # 无 voice_style / 无匹配说话人时为空字符串（不影响原 prompt）。
    _vs_block = ""
    if characters and audio_text:
        try:
            from dramachain_agent.utils.speaker_normalize import build_voicestyle_lines
            _vs = build_voicestyle_lines(audio_text.splitlines(), characters)
            if _vs:
                _vs_block = "Voice Style\n" + "\n".join(_vs)
        except Exception:
            _vs_block = ""

    if audio_text and video_generator_supports_audio(
        video_generator_ref=video_generator_ref,
        inference_params=inference_params,
        mode=mode,
    ):
        filtered_audio = _strip_redundant_speaker_lines(audio_text, motion_text)
        _dlg_part = (f"{_vs_block}\n{filtered_audio}" if _vs_block else filtered_audio) if filtered_audio else ""
        if _dlg_part and motion_text:
            prompt = f"{motion_text}\n{_dlg_part}"
        elif _dlg_part:
            prompt = _dlg_part
        else:
            prompt = motion_text
    else:
        prompt = motion_text

    style_text = str(style or "").strip()
    if style_text and prompt:
        prompt = f"{prompt}\n视频风格要求：{style_text}"

    # 末尾固定负面约束：抑制视频模型自动生成的背景音乐与画面字幕。与 grid /
    # multiref 路径（script2video_pipeline._build_multiref_video_prompt、
    # utils/grid_video_prompt.py）保持一致，标准单帧（t2v / ff2v / flf2v）路径同样适用。
    # 仅约束音乐与字幕，不影响台词配音（开启音频时人声仍保留）。
    if prompt:
        prompt = f"{prompt}\nno music. no subtitles."

    return prompt
