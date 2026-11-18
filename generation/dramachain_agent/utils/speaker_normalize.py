"""speaker_normalize — Storyboard Dialogue 中 [Speaker] 行代称统一化

**问题背景**

Storyboard agent 在每个 shot 独立 LLM 调用中写入 ``audio_desc`` 里的 ``[Speaker]
<phrase> (emotion): "..."`` 行。LLM 被指示从 ``<CHARACTERS>`` 列表的
``static_features`` 取 phrase，但实际 LLM 输出常发生**跨 shot 漂移**——同一角色
在不同 shot 写成不同代称（"身着官服的中年男子" vs "穿青色长袍的官员"）。下游视频
模型只看 phrase 文本，跨 shot 漂移的 phrase 会导致它把同一人误认为多个角色。

**修复策略**

在视频 prompt 装配阶段（`build_grid_video_prompt_for_display` /
`build_video_generation_prompt`）做后处理：

1. 从 ``characters.json`` 构建 canonical phrase 表（每个角色一个）。
2. 扫描 ``audio_desc`` 中的 ``[Speaker] <phrase>`` 行，用 fuzzy 匹配把 phrase
   规范化到 canonical。
3. 同 cut 内 ``motion_desc`` 的 dialogue echo 同样规范化（pipeline 系统提示词
   要求 motion_desc 末尾按原文 echo 每条 dialogue，包含 speaker phrase）。

匹配算法：
  - exact equality
  - substring containment（observed ⊂ canonical 或 canonical ⊂ observed）
  - 字符重合率 ≥ 60% 的 best match

**故意的保守策略**：当无任何 canonical 匹配（< 60% overlap）时保留原文，绝不
替换为可能错误的 canonical。
"""

from __future__ import annotations

import json
import re
from typing import List, Optional, Tuple, Any


_SPEAKER_LINE_RE = re.compile(r"^\s*\[(?:Speaker|说话)\]", re.IGNORECASE)
# 情绪括注同时支持 ASCII () 与中文全角（）—— storyboard agent 输出常用全角，
# 旧正则只认 ASCII 括号，导致情绪没被剥离（代称带上"（哭腔质问）"且无法去重）。
_SPEAKER_PARSE_RE = re.compile(
    r"^(\s*\[(?:Speaker|说话)\])\s*(.+?)\s*([（(][^）)]*[）)])?\s*([:：])\s*(.+)$",
    re.IGNORECASE,
)

_MAX_CANONICAL_LEN = 30  # 紧凑短语长度上限（超过则截首段）
_MIN_LCS_ANCHOR = 5      # 漂移代称与 canonical 的最小公共子串长度（命中即视为同一人）


def _lcs_len(a: str, b: str) -> int:
    """最长公共子串（连续）长度。用于识别"稳定服饰锚点"——同一角色在不同
    shot 的代称即便漂移（加了"嘴角血迹"等瞬时状态），仍会共享一段较长的服饰
    描述子串（如"身着深色锦袍"），据此可靠地归并到同一 canonical。"""
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    best = 0
    for i in range(1, len(a) + 1):
        cur = [0] * (len(b) + 1)
        ai = a[i - 1]
        for j in range(1, len(b) + 1):
            if ai == b[j - 1]:
                cur[j] = prev[j - 1] + 1
                if cur[j] > best:
                    best = cur[j]
        prev = cur
    return best


def _build_canonical_phrases(characters: List[dict]) -> List[Tuple[str, str]]:
    """从 characters.json 构建 [(canonical_phrase, search_text)] 列表。

    canonical_phrase（替换目标，下游 [Speaker] / voicestyle 统一用它）优先级：
      1. ``speaker_alias`` —— 角色设计阶段就定好的稳定代称（无瞬时状态），首选。
      2. 回退：``static_features`` 的紧凑形式（≤30 全文，否则截首段）。

    search_text（匹配用文本，尽量宽）= alias + 完整 static_features + identifier，
    使被规范化的 observed 代称（可能含瞬时状态/措辞漂移）有足够命中面。
    """
    result: List[Tuple[str, str]] = []
    seen_canonicals: set = set()
    for c in characters or []:
        if not isinstance(c, dict):
            continue
        sf = (c.get("static_features") or "").strip()
        ident = (c.get("identifier_in_scene") or "").strip()
        alias = (c.get("speaker_alias") or "").strip()
        if not (sf or alias):
            continue
        if alias:
            canonical = alias
        elif len(sf) <= _MAX_CANONICAL_LEN:
            canonical = sf
        else:
            parts = re.split(r"[，。、,;.\s]+", sf, maxsplit=1)
            canonical = (parts[0] if parts else sf).strip()
            if not canonical or len(canonical) > _MAX_CANONICAL_LEN:
                canonical = sf[:_MAX_CANONICAL_LEN].strip()
        if canonical in seen_canonicals:
            # 不同角色提取出相同 canonical（罕见）— 保留首个，跳过后续避免歧义
            continue
        seen_canonicals.add(canonical)
        search_text = " ".join(p for p in (alias, sf, ident) if p)
        result.append((canonical, search_text))
    return result


def _match_phrase_to_canonical(
    observed: str,
    canonicals: List[Tuple[str, str]],
    overlap_threshold: float = 0.6,
) -> Optional[str]:
    """规则 fuzzy 匹配。返回 canonical phrase 或 None（无匹配）。

    ``canonicals``: [(canonical_replacement, search_text)]。匹配在 search_text 上做
    （宽），命中后返回 canonical_replacement（窄、稳定）。

    匹配优先级：
      1. exact equality（observed == canonical）
      2. substring containment（observed ⊂ search_text 或 canonical ⊂ observed）
      3. 字符重合率 ≥ overlap_threshold
      4. 最长公共子串 ≥ _MIN_LCS_ANCHOR（稳定服饰锚点）——救回带瞬时状态的漂移代称
    """
    if not observed or not canonicals:
        return None
    obs = observed.strip()
    if not obs:
        return None

    # 1) exact equality（与 canonical 本身完全一致）
    for canonical, _search in canonicals:
        if canonical == obs:
            return canonical

    # 2) substring containment — 取最短的匹配 canonical（更精确）
    contain_matches: List[str] = []
    for canonical, search in canonicals:
        if obs and (obs in search or canonical in obs):
            contain_matches.append(canonical)
    if contain_matches:
        return min(contain_matches, key=len)

    # 3) char overlap ratio（against search_text）
    best: Optional[str] = None
    best_ratio = 0.0
    for canonical, search in canonicals:
        if not search:
            continue
        common = sum(1 for ch in obs if ch in search)
        ratio = common / max(len(obs), len(search))
        if ratio > best_ratio:
            best_ratio = ratio
            best = canonical
    if best_ratio >= overlap_threshold:
        return best

    # 4) 最长公共子串锚点（救回"身着深色锦袍、嘴角…血迹的男子"这类漂移）
    best_lcs = 0
    best_lcs_canonical: Optional[str] = None
    for canonical, search in canonicals:
        l = _lcs_len(obs, search)
        if l > best_lcs:
            best_lcs = l
            best_lcs_canonical = canonical
    if best_lcs >= _MIN_LCS_ANCHOR:
        return best_lcs_canonical
    return None


def normalize_speaker_phrases_in_text(
    text: Optional[str],
    characters: Optional[List[Any]],
) -> str:
    """规范化文本中所有 ``[Speaker] <phrase>`` 行的代称。

    Args:
        text: 含 ``[Speaker]`` / ``[Sound Effect]`` 行的文本（如 audio_desc / motion_desc）。
        characters: characters.json 解析后的 list[dict]，或 ``CharacterInScene`` 列表。
            后者会被转成 dict。
    Returns:
        新文本字符串；非 ``[Speaker]`` 行原样保留；``[Speaker]`` 行的 phrase 段
        按 canonical 替换（若匹配到）。无匹配时保留原文。
        若 ``characters`` 为空 / None，原样返回输入文本。
    """
    if not text:
        return text or ""
    chars_list: List[dict] = []
    for c in characters or []:
        if isinstance(c, dict):
            chars_list.append(c)
        elif hasattr(c, "model_dump"):
            try:
                chars_list.append(c.model_dump())
            except Exception:
                continue
        elif hasattr(c, "__dict__"):
            chars_list.append({
                "static_features": getattr(c, "static_features", ""),
                "identifier_in_scene": getattr(c, "identifier_in_scene", ""),
            })
    canonicals = _build_canonical_phrases(chars_list)
    if not canonicals:
        return text

    out_lines: List[str] = []
    for line in text.splitlines():
        if not _SPEAKER_LINE_RE.match(line):
            out_lines.append(line)
            continue
        m = _SPEAKER_PARSE_RE.match(line)
        if not m:
            out_lines.append(line)
            continue
        prefix, phrase, emo, sep, dialogue = (
            m.group(1), m.group(2).strip(), m.group(3) or "", m.group(4), m.group(5)
        )
        canonical = _match_phrase_to_canonical(phrase, canonicals)
        if canonical and canonical != phrase:
            new_line = f"{prefix} {canonical}{(' ' + emo) if emo else ''}{sep} {dialogue}"
            out_lines.append(new_line)
        else:
            out_lines.append(line)
    return "\n".join(out_lines)


def _coerce_characters_to_dicts(characters: Optional[List[Any]]) -> List[dict]:
    """把 characters（list[dict] 或 CharacterInScene 列表）统一成 list[dict]，
    保留 ``identifier_in_scene`` / ``static_features`` / ``voice_style``。"""
    chars_list: List[dict] = []
    for c in characters or []:
        if isinstance(c, dict):
            chars_list.append(c)
        elif hasattr(c, "model_dump"):
            try:
                chars_list.append(c.model_dump())
            except Exception:
                continue
        elif hasattr(c, "__dict__"):
            chars_list.append({
                "static_features": getattr(c, "static_features", ""),
                "identifier_in_scene": getattr(c, "identifier_in_scene", ""),
                "voice_style": getattr(c, "voice_style", ""),
            })
    return chars_list


_SPEAKER_PHRASE_RE = re.compile(
    # 情绪括注支持 ASCII () 与中文全角（），否则全角情绪不会被剥离，
    # 导致 voicestyle 的 character 带上"（情绪）"且同一说话人因情绪不同无法去重。
    r"^\s*\[(?:Speaker|说话)\]\s*(.+?)\s*(?:[（(][^）)]*[）)])?\s*[:：]", re.IGNORECASE
)


def extract_speaker_phrases(lines: Optional[List[str]]) -> List[str]:
    """从 [Speaker] 行列表中抽取 speaker 短语（按出现顺序，不去重）。"""
    phrases: List[str] = []
    for line in lines or []:
        m = _SPEAKER_PHRASE_RE.match(line or "")
        if m:
            ph = (m.group(1) or "").strip()
            if ph:
                phrases.append(ph)
    return phrases


def build_voicestyle_lines(
    speaker_lines: Optional[List[str]],
    characters: Optional[List[Any]],
) -> List[str]:
    """为出现在 ``speaker_lines`` 里的说话角色生成 voicestyle 行（去重，按首次
    出现顺序），用于放在 Storyboard Dialogue 之前。

    每行形如::

        voicestyle:{"character":"<canonical 代称>", "voice style":"<voice_style>"}

    其中 ``character`` 用与 [Speaker] 行一致的 canonical 紧凑代称（取自
    ``static_features``），保证视频模型能把"声音→说话人"对应上；``voice style``
    取该角色的 ``voice_style`` 字段。

    返回空列表的情况：characters 为空 / 无任何角色填了 voice_style /
    speaker_lines 里没有能匹配到角色的说话人。
    """
    chars_list = _coerce_characters_to_dicts(characters)
    if not chars_list:
        return []

    # 候选：每个填了 voice_style 的角色，用 (canonical 代称, search_text, voice_style)。
    # canonical 优先 speaker_alias（稳定代称），回退 static_features 截断；search_text
    # 用 alias + 完整 static_features + identifier，命中面尽量宽。
    entries: List[Tuple[str, str, str]] = []  # (canonical, search_text, voice_style)
    seen_canon: set = set()
    for c in chars_list:
        vs = (c.get("voice_style") or "").strip()
        if not vs:
            continue
        ident = (c.get("identifier_in_scene") or "").strip()
        sf = (c.get("static_features") or "").strip()
        alias = (c.get("speaker_alias") or "").strip()
        if alias:
            canonical = alias
        elif len(sf) <= _MAX_CANONICAL_LEN:
            canonical = sf or ident
        else:
            parts = re.split(r"[，。、,;.\s]+", sf, maxsplit=1)
            canonical = (parts[0] if parts else sf).strip() or ident
        if not canonical or canonical in seen_canon:
            continue
        seen_canon.add(canonical)
        search_text = " ".join(p for p in (alias, sf, ident) if p)
        entries.append((canonical, search_text, vs))
    if not entries:
        return []

    # 复用 _match_phrase_to_canonical 的匹配（exact / substring / overlap / LCS 锚点），
    # 命中后返回 (canonical, voice_style)。
    canon_pairs = [(canon, search) for canon, search, _vs in entries]
    vs_by_canon = {canon: vs for canon, _search, vs in entries}

    out: List[str] = []
    seen: set = set()
    for phrase in extract_speaker_phrases(speaker_lines):
        ph = (phrase or "").strip()
        if not ph:
            continue
        canonical = _match_phrase_to_canonical(ph, canon_pairs)
        if not canonical:
            continue
        vs = vs_by_canon.get(canonical)
        if not vs or canonical in seen:
            continue
        seen.add(canonical)
        # character 用 canonical 稳定代称（= speaker_alias），保证同一说话人跨 shot
        # 输出完全一致的 voicestyle，且与 normalize 后的 [Speaker] 行字符串一致。
        out.append(
            "voicestyle:" + json.dumps(
                {"character": canonical, "voice style": vs}, ensure_ascii=False
            )
        )
    return out


def normalize_speaker_phrases_in_shot(
    shot_desc_data: dict,
    characters: Optional[List[Any]],
) -> dict:
    """对单个 shot 的 ``audio_desc`` + 每个 ``internal_cuts[*].audio_desc`` /
    ``motion_desc`` 的 ``[Speaker]`` 行做就地规范化（不修改原 dict，返回新 dict）。

    用于 video prompt 装配前的预处理 — 让 build_grid_video_prompt_for_display
    / build_video_generation_prompt 拿到的就是已统一 phrase 的版本。
    """
    if not shot_desc_data or not characters:
        return shot_desc_data
    out = dict(shot_desc_data)
    if "audio_desc" in out:
        out["audio_desc"] = normalize_speaker_phrases_in_text(out.get("audio_desc"), characters)
    if "motion_desc" in out:
        out["motion_desc"] = normalize_speaker_phrases_in_text(out.get("motion_desc"), characters)
    cuts = out.get("internal_cuts")
    if isinstance(cuts, list):
        new_cuts = []
        for c in cuts:
            if not isinstance(c, dict):
                new_cuts.append(c)
                continue
            new_c = dict(c)
            if "audio_desc" in new_c:
                new_c["audio_desc"] = normalize_speaker_phrases_in_text(new_c.get("audio_desc"), characters)
            if "motion_desc" in new_c:
                new_c["motion_desc"] = normalize_speaker_phrases_in_text(new_c.get("motion_desc"), characters)
            new_cuts.append(new_c)
        out["internal_cuts"] = new_cuts
    return out
