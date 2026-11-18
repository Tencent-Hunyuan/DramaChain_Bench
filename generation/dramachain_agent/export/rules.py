"""样本构造规则：分镜渲染、范式判定、prompt 转写、参考图收集与整集完整性判定（纯标准库）。

所有函数只读运行目录，不解码图片与视频；返回的路径都是存在的本地文件的绝对路径。
"""
from __future__ import annotations

import os
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .layout import REF_ANCHORS, Ref, RefResolver, is_absolute_ref, last_anchor, read_json

PARADIGMS = ("fflf2v", "grid2v", "keyframe2v", "multiref2v")
CONTENT_TYPES = ("anime", "live_action")

# 小于这个字节数的视频视为损坏或截断（正常的镜头视频远大于此）
MIN_VIDEO_BYTES = 1024
_IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp")


# ---------------------------------------------------------------- 文本


_SPEAKER_TAG = re.compile(r"\[(?:speaker|说话)\]", re.IGNORECASE)
_SCENE_ID = re.compile(r"\[Element_SD_[0-9a-fA-F]+\]\s*")
_CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_BIOS_HEADER = "【人物小传】"
_SECTION_HEADER = re.compile(r"【[^】]{1,12}】")


def has_dialogue(shot_desc: Any) -> bool:
    """镜头有没有台词：镜头级或任一镜内分切（宫格范式）的 ``audio_desc`` 里有 ``[Speaker]`` 行。"""
    if not isinstance(shot_desc, Mapping):
        return False
    texts = [shot_desc.get("audio_desc")]
    for cut in shot_desc.get("internal_cuts") or []:
        if isinstance(cut, Mapping):
            texts.append(cut.get("audio_desc"))
    return any(isinstance(t, str) and _SPEAKER_TAG.search(t) for t in texts)


def format_storyboard(shots: Any) -> str:
    """把 ``storyboard.json`` 渲染成分镜文本：每个镜头一段「【镜头 N】\\n画面：visual_desc」，段间空一行。

    N 取 ``idx + 1``（idx 不是整数时按出现顺序编号）；机位与音频不渲染。输入不是列表时返回空串。
    """
    if not isinstance(shots, list):
        return ""
    blocks: List[str] = []
    for shot in shots:
        if not isinstance(shot, Mapping):
            continue
        idx = shot.get("idx")
        no = idx + 1 if isinstance(idx, int) and not isinstance(idx, bool) else len(blocks) + 1
        parts = [f"【镜头 {no}】"]
        visual = str(shot.get("visual_desc") or "").strip()
        if visual:
            parts.append("画面：" + visual)
        blocks.append("\n".join(parts))
    return "\n\n".join(blocks)


def strip_scene_ids(text: str) -> str:
    """去掉剧本【场景设计】行首的场景 id ``[Element_SD_<hex>]``：它只是生成侧跨集对齐用的标识。"""
    return _SCENE_ID.sub("", text or "")


def lang_of(text: str) -> Optional[str]:
    """剧本里出现汉字记 zh，否则记 en；没有剧本时判不出，返回 None。"""
    if not (text or "").strip():
        return None
    return "zh" if _CJK.search(text) else "en"


def character_bios(script: str) -> str:
    """剧本里【人物小传】小节的正文：截取这个小节名之后、下一个不超过 12 个字的【…】小节名之前的部分。

    与评测侧从剧本抽人物小传的规则相同，没有这一节时返回空串。
    """
    if not script or _BIOS_HEADER not in script:
        return ""
    rest = script.split(_BIOS_HEADER, 1)[1]
    m = _SECTION_HEADER.search(rest)
    return (rest[:m.start()] if m else rest).strip()


_ANIME_WORDS = ("动漫", "卡通", "漫画", "二次元", "漫剧", "番剧", "anime", "cartoon", "manga", "comic")
_LIVE_WORDS = ("真人", "写实", "实拍", "电影", "live action", "live-action", "photoreal", "realistic", "cinematic")
_NEGATION_CJK = ("非", "不要", "不能", "不是", "不出现", "避免", "禁止", "无", "别", "去掉", "排除", "杜绝")
_NEGATION_WORD = re.compile(r"(?<![a-z])(?:no|not|non|never|avoid|without|exclude|anti)(?![a-z])")
_CLAUSE_BREAK = re.compile(r"[，,、。；;！!？?\n]")
_NEGATION_WINDOW = 8


def content_type_of(style: str) -> str:
    """由画风文本判定内容类型：先看动漫类关键词，再看真人类关键词，都没有记 anime。

    关键词前 8 个字符内、且与关键词同一分句里出现否定词（「非写实」「no anime」之类）时不算命中。
    """
    low = (style or "").lower()
    if _mentions(low, _ANIME_WORDS):
        return "anime"
    if _mentions(low, _LIVE_WORDS):
        return "live_action"
    return "anime"


def _mentions(low: str, words: Sequence[str]) -> bool:
    for word in words:
        start = 0
        while True:
            pos = low.find(word, start)
            if pos < 0:
                break
            head = _CLAUSE_BREAK.split(low[max(0, pos - _NEGATION_WINDOW):pos])[-1]
            if not (any(n in head for n in _NEGATION_CJK) or _NEGATION_WORD.search(head)):
                return True
            start = pos + len(word)
    return False


# ---------------------------------------------------------------- 范式


def _block(config: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = config.get(key)
    return value if isinstance(value, Mapping) else {}


def paradigm_from_config(config: Mapping[str, Any]) -> str:
    """按流水线的开关、默认值与互斥顺序，把运行配置（或批次元信息）里的范式块映射成评测范式。

    - ``smartref`` 或 ``multiref`` 开启 → multiref2v（smartref 是多参考直驱加上一镜续接帧）；
    - 否则 ``composite_grid`` 开启 → ``strategy: keyframe2v`` 时 keyframe2v，其余 grid2v。流水线在
      没有 ``composite_grid`` 块或块里没写 ``enabled`` 时按开启处理，这里保持一致；
    - 否则（``ff_lf_mode`` 或全部关闭的标准首尾帧流程，含只有首帧的镜头）→ fflf2v。
    """
    if _block(config, "smartref").get("enabled") or _block(config, "multiref").get("enabled"):
        return "multiref2v"
    grid = _block(config, "composite_grid")
    if grid.get("enabled", True):
        strategy = str(grid.get("strategy") or "grid2v").strip().lower()
        return "keyframe2v" if strategy == "keyframe2v" else "grid2v"
    return "fflf2v"


def panel_paths(sdir: str) -> List[str]:
    """``grid_panels/panel_<c>.<图片扩展名>``，按 c 的数值排序。"""
    return [path for _, path in _panels(sdir)]


def _panels(sdir: str) -> List[Tuple[int, str]]:
    root = os.path.join(sdir, "grid_panels")
    try:
        names = os.listdir(root)
    except OSError:
        return []
    out = []
    for n in names:
        stem, ext = os.path.splitext(n)
        if n.startswith("panel") and ext.lower() in _IMAGE_EXTS and os.path.isfile(os.path.join(root, n)):
            tail = stem.rsplit("_", 1)[-1]
            out.append((int(tail) if tail.isdigit() else 1 << 30, os.path.join(root, n)))
    return sorted(out)


def shot_paradigm(sdir: str, shot_desc: Any, index: Any) -> Optional[str]:
    """由单个镜头的产物判定范式；判不出返回 None。

    依次看：``video_candidates/index.json`` 标了多参考 → multiref2v，标了宫格策略 → 该策略；
    有 ``composite_grid.png`` → grid2v；有 ``grid_panels/panel_*`` → keyframe2v；有首帧或尾帧 →
    fflf2v；``shot_description.json`` 里有多参考 bundle → multiref2v。宫格范式下镜内分切不足两个的
    镜头会退回首尾帧流程，所以同一运行里各镜头的范式可以不同。
    """
    if isinstance(index, Mapping):
        if index.get("multiref"):
            return "multiref2v"
        grid_cfg = index.get("grid_config")
        strategy = grid_cfg.get("_strategy") if isinstance(grid_cfg, Mapping) else None
        if strategy in ("grid2v", "keyframe2v"):
            return strategy
    if os.path.isfile(os.path.join(sdir, "composite_grid.png")):
        return "grid2v"
    if _panels(sdir):
        return "keyframe2v"
    if os.path.isfile(os.path.join(sdir, "first_frame.png")) or os.path.isfile(os.path.join(sdir, "last_frame.png")):
        return "fflf2v"
    if isinstance(shot_desc, Mapping) and isinstance(shot_desc.get("_resolved_ref_bundle"), list):
        return "multiref2v"
    return None


def run_paradigm(votes: Counter, config_paradigm: Optional[str]) -> Optional[str]:
    """整个运行的范式：有运行配置时以配置为准；没有配置时取各镜头产物票数最多的范式（并列按
    ``PARADIGMS`` 顺序）；两者都没有返回 None。"""
    if config_paradigm:
        return config_paradigm
    if votes:
        top = max(votes.values())
        return next(p for p in PARADIGMS if votes.get(p) == top)
    return None


# ---------------------------------------------------------------- prompt


def keyframe_prompt(shot_desc: Any, paradigm: str = "") -> str:
    """宫格 / 多关键帧镜头的出图 prompt：各镜内分切的画面描述按序拼接。

    取 ``internal_cuts[].visual_desc``（没有时取 ``grid_config.panels[].panel_prompt``）；多于一格时
    每格前加「【宫格 Panel #i / 共N】」（keyframe2v 为「关键帧」）；只有一格时原样返回；都没有时
    退回 ``ff_desc`` / ``visual_desc``。
    """
    if not isinstance(shot_desc, Mapping):
        return ""
    cuts = shot_desc.get("internal_cuts")
    grid_cfg = shot_desc.get("grid_config")
    if not (isinstance(cuts, list) and cuts):
        cuts = (grid_cfg.get("panels") if isinstance(grid_cfg, Mapping) else None) or []
    descs = []
    for cut in cuts:
        if isinstance(cut, Mapping):
            text = str(cut.get("visual_desc") or cut.get("panel_prompt") or "").strip()
            if text:
                descs.append(text)
    if not descs:
        return str(shot_desc.get("ff_desc") or shot_desc.get("visual_desc") or "").strip()
    if len(descs) == 1:
        return descs[0]
    strategy = (paradigm or (grid_cfg.get("_strategy") if isinstance(grid_cfg, Mapping) else "") or "").lower()
    label = "宫格 Panel" if "grid" in strategy else ("关键帧" if "keyframe" in strategy else "画面")
    n = len(descs)
    return "\n\n".join(f"【{label} #{i + 1} / 共{n}】\n{d}" for i, d in enumerate(descs))


_IMG_ANCHOR = re.compile(r"<<<[^>]*>>>")
_AUDIO_LINE = re.compile(
    r"^\s*(?:\[(?:Speaker|说话|Sound\s*Effect|音效|SFX|BGM|Music|Voice)\b|Voice\s*Style\b|voicestyle\b)",
    re.IGNORECASE)


def _clean_visual(text: str) -> str:
    """画面/运动文本：去掉 ``<<<image_n>>>`` 锚点与整行的音频标签，保留画面里内联的台词。"""
    if not text:
        return ""
    t = _IMG_ANCHOR.sub("", text)
    t = "\n".join(line for line in t.splitlines() if not _AUDIO_LINE.match(line))
    t = re.sub(r"[ \t]{2,}", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def _split_cut_audio(audio_desc: str) -> Tuple[List[str], List[str]]:
    """把一个分切的 ``audio_desc`` 拆成 (音效行, 台词行)：``[Speaker]`` / ``[说话]`` 开头的是台词，其余都算音效。"""
    sfx: List[str] = []
    dialogue: List[str] = []
    for line in (audio_desc or "").splitlines():
        s = line.strip()
        if not s:
            continue
        head = s[:32].lower()
        (dialogue if head.startswith(("[speaker]", "[说话]")) else sfx).append(s)
    return sfx, dialogue


def _cut_block(cut: Mapping[str, Any]) -> str:
    motion = _clean_visual(str(cut.get("motion_desc") or cut.get("visual_desc") or ""))
    sfx, dialogue = _split_cut_audio(str(cut.get("audio_desc") or ""))
    lines = ([motion] if motion else []) + sfx + dialogue
    return "\n".join(lines).strip()


def video_prompt(shot_desc: Any, paradigm: str = "") -> str:
    """镜头视频的生成 prompt（不含音色段与风格样板）。

    宫格 / 多关键帧：按 ``cut_idx`` 顺序取各分切的运动描述，紧接该分切的音效行与台词行；多个分切时
    每段前加「Cut N：」、段间空一行。其余范式：取镜头级 ``motion_desc``（没有时 ``visual_desc``）。
    统一去掉 ``<<<image_n>>>`` 锚点与整行的音频标签。
    """
    if not isinstance(shot_desc, Mapping):
        return ""
    para = (paradigm or "").lower()
    if "grid" in para or "keyframe" in para:
        cuts = shot_desc.get("internal_cuts")
        if isinstance(cuts, list) and cuts:
            ordered = sorted((c for c in cuts if isinstance(c, Mapping)), key=lambda c: c.get("cut_idx") or 0)
            blocks = [b for b in (_cut_block(c) for c in ordered) if b]
            if len(blocks) == 1:
                return blocks[0]
            if blocks:
                return "\n\n".join(f"Cut {i + 1}：\n{b}" for i, b in enumerate(blocks))
    return _clean_visual(str(shot_desc.get("motion_desc") or shot_desc.get("visual_desc") or ""))


# 多参考 prompt 在正文之后由流水线依次追加的段落：音色、兜底的 Audio 段、风格要求与固定的负面约束
_BOILERPLATE = re.compile(
    r"^[ \t]*(?:Voice\s*Style\b|Audio\s*:|视频风格要求\s*[：:]|no music\.\s*no subtitles\.)",
    re.IGNORECASE | re.MULTILINE)
_IMAGE_N = re.compile(r"<<<\s*image_(\d+)\s*>>>", re.IGNORECASE)


def has_image_anchor(text: Any) -> bool:
    return isinstance(text, str) and bool(_IMAGE_N.search(text))


def anchored_prompt(text: str) -> str:
    """把带 ``<<<image_N>>>`` 锚点的视频 prompt 转写成可读形式。

    从第一个流水线追加的样板段（行首的 ``Voice Style``、``Audio:``、``视频风格要求：``、
    ``no music. no subtitles.``）起截掉，锚点改写为 ``[Image N]``（N 从 1 起，第 N 张对应
    ``ref_inputs_ordered[N-1]``），连续空白压成一个空格。
    """
    text = text or ""
    m = _BOILERPLATE.search(text)
    head = (text[:m.start()] if m else text).rstrip()
    head = _IMAGE_N.sub(lambda mm: f"[Image {mm.group(1)}]", head)
    return re.sub(r"[ \t]{2,}", " ", head).strip()


# ---------------------------------------------------------------- 参考图与标签


_SHOT_OF_PATH = re.compile(r"(?:^|/)shots/([^/]+)/")


def _tail(rel: str) -> str:
    """用来判类别与标签的路径：运行目录内的相对路径原样使用；运行目录外的绝对路径从最后一个锚点起截取。"""
    if not is_absolute_ref(rel):
        return rel
    pos = max(last_anchor(rel, anchor) for anchor in REF_ANCHORS)
    return rel[pos:] if pos >= 0 else rel


def ref_kind(rel: str) -> str:
    """参考图类别：char（角色设定图）/ scene（场景图）/ element（道具等关键元素）/ 空串（其他）。"""
    tail = _tail(rel)
    if tail.startswith("character_portraits/"):
        return "char"
    if tail.startswith("key_elements/scenes/"):
        return "scene"
    if tail.startswith("key_elements/"):
        return "element"
    return ""


def _char_key(rel: str) -> str:
    """``character_portraits/<idx>_<name>/<view>.png`` → ``<idx>_<name>``（同一角色的去重键）。"""
    seg = _tail(rel).split("/")
    return seg[1] if len(seg) > 2 and seg[0] == "character_portraits" else ""


def _is_front(path: str) -> bool:
    return os.path.basename(path or "").lower().startswith("front")


def load_element_names(run_dir: str) -> Dict[str, str]:
    """``key_elements_registry.json`` → {element_id: name}。"""
    out: Dict[str, str] = {}
    for el in _registry_items(run_dir):
        eid = el.get("element_id") or el.get("id")
        if eid and el.get("name"):
            out[str(eid)] = str(el["name"])
    return out


def _registry_items(run_dir: str) -> List[Mapping[str, Any]]:
    reg = read_json(os.path.join(run_dir, "key_elements_registry.json"))
    if isinstance(reg, Mapping):
        reg = reg.get("elements")
    return [e for e in reg if isinstance(e, Mapping)] if isinstance(reg, list) else []


def ref_label(rel: str, element_names: Mapping[str, str], ctx: str = "frame", shot: Optional[str] = None) -> str:
    """参考图的中文标签：角色 →「<名>正面/侧面/背面」，场景 / 道具 →「<名称>」；判不出返回空串。

    ``rel`` 是解析后相对运行目录的路径。帧文件按上下文区分：``ctx="video"``（喂给视频模型的输入）里
    首帧 / 尾帧分别标「<首帧>」「<尾帧>」；``ctx="frame"``（出帧时的参考）里本镜（``shot``）的首帧
    候选与首帧标「<首帧>」、尾帧标「<尾帧>」，其他镜头的首帧 / 尾帧标「<上一镜首帧>」「<上一镜尾帧>」。
    宫格图、分格图与上一镜视频截出的续接帧分别标「<宫格图>」「<关键帧>」「<上一镜末帧>」。
    """
    tail = _tail(rel)
    seg = tail.split("/")
    if seg[0] == "character_portraits" and len(seg) > 1:
        name = re.sub(r"^\d+_", "", seg[1])
        f = seg[2].lower() if len(seg) > 2 else ""
        view = "正面" if "front" in f else ("侧面" if "side" in f else ("背面" if "back" in f else ""))
        return f"<{name}>{view}" if name else ""
    if seg[0] == "key_elements" and len(seg) > 1:
        eid = seg[2] if len(seg) > 2 else seg[1]
        name = element_names.get(eid) or re.sub(r"^Element_", "", eid).replace("_", " ").strip()
        return f"<{name}>" if name else ""
    base = seg[-1].lower()
    if base.startswith("composite_grid"):
        return "<宫格图>"
    if "grid_panels" in seg[:-1] or base.startswith("panel"):
        return "<关键帧>"
    if "inherit_candidates" in seg[:-1]:
        return "<上一镜末帧>"
    if ctx == "video":
        if base.startswith("first_frame"):
            return "<首帧>"
        if base.startswith("last_frame"):
            return "<尾帧>"
        return ""
    if "first_frame_candidates" in seg[:-1] or base.startswith("candidate"):
        return "<首帧>"
    if base.startswith(("first_frame", "last_frame")):
        which = "首帧" if base.startswith("first_frame") else "尾帧"
        found = _SHOT_OF_PATH.findall(tail)
        same_shot = shot is not None and bool(found) and found[-1] == str(shot)
        return f"<{which}>" if same_shot else f"<上一镜{which}>"
    return ""


def selector_refs(sdir: str, which: str) -> Tuple[str, List[str]]:
    """读 ``<which>_frame_selector_output.json``（which 为 first / last）：返回 (出图 prompt, 参考图路径)。"""
    data = read_json(os.path.join(sdir, f"{which}_frame_selector_output.json"))
    data = data if isinstance(data, Mapping) else {}
    paths: List[str] = []
    for pair in data.get("reference_image_path_and_text_pairs") or []:
        p = None
        if isinstance(pair, (list, tuple)) and pair:
            p = pair[0]
        elif isinstance(pair, Mapping):
            p = pair.get("path") or pair.get("image_path")
        if isinstance(p, str) and p:
            paths.append(p)
    return str(data.get("text_prompt") or "").strip(), paths


def keyframe_ref_paths(sdir: str) -> List[str]:
    """出该镜头关键帧时实际用作参考的图：首尾帧选图记录、宫格图 prompt 记录、各分格 prompt 记录依次拼接。"""
    paths = selector_refs(sdir, "first")[1] + selector_refs(sdir, "last")[1]
    grid_prompt = read_json(os.path.join(sdir, "composite_grid_prompt.json"))
    if isinstance(grid_prompt, Mapping):
        paths += [p for p in grid_prompt.get("reference_image_paths") or [] if isinstance(p, str)]
    root = os.path.join(sdir, "grid_panels")
    try:
        names = sorted(os.listdir(root))
    except OSError:
        names = []
    for n in names:
        if n.endswith("_prompt.json"):
            data = read_json(os.path.join(root, n))
            if isinstance(data, Mapping):
                paths += [p for p in data.get("reference_image_paths") or [] if isinstance(p, str)]
    return paths


def ordered_refs(resolver: RefResolver, raw_paths: Sequence[Any], element_names: Mapping[str, str],
                 ctx: str = "frame", shot: Optional[str] = None) -> Tuple[List[str], List[str], bool]:
    """按记录顺序解析参考图（不去重，与模型读图顺序一致），返回 (本地路径, 标签, 是否全部解析到)。"""
    paths: List[str] = []
    labels: List[str] = []
    complete = True
    for raw in raw_paths:
        ref = resolver.resolve(raw)
        if ref is None:
            complete = False
            continue
        paths.append(ref.path)
        labels.append(ref_label(ref.rel, element_names, ctx, shot))
    return paths, labels, complete


def frame_refs_by_kind(resolver: RefResolver, raw_paths: Sequence[Any]) -> Dict[str, List[str]]:
    """把一帧（首帧或尾帧）的参考图原样归类为 {char, scene, element, other}：保持顺序，按文件去重。

    选图记录就是这一帧喂给图像模型的参考集，不做「每个角色一张」的合并；归不进前三类的
    （如本镜首帧候选、其他镜头的帧）放进 other。
    """
    out: Dict[str, List[str]] = {"char": [], "scene": [], "element": [], "other": []}
    seen: set = set()
    for raw in raw_paths:
        ref = resolver.resolve(raw)
        if ref is None or ref.path in seen:
            continue
        seen.add(ref.path)
        out[ref_kind(ref.rel) or "other"].append(ref.path)
    return out


def keyframe_inputs(resolver: RefResolver, sdir: str,
                    element_names: Mapping[str, str]) -> Tuple[Dict[str, List[str]], List[str], List[str]]:
    """宫格 / 多关键帧镜头的输入参考，返回 (kf_inputs, 展平后的路径, 对应标签)。

    参考记录列的是出图时的可用参考池，同一角色常带正 / 侧 / 背三视图，所以每个角色只留一张代表图
    （优先正面，按首次出现排序）；场景与道具按出现顺序各取其图，按文件去重。展平顺序为
    角色 → 场景 → 道具，标签与路径一一对应。
    """
    chars: Dict[str, Ref] = {}
    others: List[Tuple[str, Ref]] = []
    for raw in keyframe_ref_paths(sdir):
        ref = resolver.resolve(raw)
        kind = ref_kind(ref.rel) if ref else ""
        if not ref or not kind:
            continue
        if kind == "char":
            key = _char_key(ref.rel) or ref.path
            if key not in chars or (_is_front(ref.path) and not _is_front(chars[key].path)):
                chars[key] = ref
        else:
            others.append((kind, ref))
    picked: Dict[str, List[Ref]] = {"char": [], "scene": [], "element": []}
    seen: set = set()
    for kind, ref in [("char", r) for r in chars.values()] + others:
        if ref.path not in seen:
            seen.add(ref.path)
            picked[kind].append(ref)
    flat = picked["char"] + picked["scene"] + picked["element"]
    kf = {kind: [r.path for r in refs] for kind, refs in picked.items()}
    return kf, [r.path for r in flat], [ref_label(r.rel, element_names) for r in flat]


def _expected_cuts(shot_desc: Any) -> List[int]:
    """镜头应有的分格编号：``internal_cuts`` 的 cut_idx（缺失时用位置），其次 ``grid_config.panel_paths`` 的个数。"""
    if not isinstance(shot_desc, Mapping):
        return []
    cuts = shot_desc.get("internal_cuts")
    if isinstance(cuts, list) and cuts:
        out = set()
        for pos, cut in enumerate(cuts):
            ci = cut.get("cut_idx") if isinstance(cut, Mapping) else None
            out.add(ci if isinstance(ci, int) and not isinstance(ci, bool) else pos)
        return sorted(out)
    grid_cfg = shot_desc.get("grid_config")
    panels = grid_cfg.get("panel_paths") if isinstance(grid_cfg, Mapping) else None
    return list(range(len(panels))) if isinstance(panels, list) else []


def keyframe_outputs(sdir: str, shot_desc: Any) -> Tuple[List[str], List[int]]:
    """镜头的关键帧产物与缺失的分格编号。

    有宫格图取宫格图；否则有分格图时取全部分格，并按镜内分切逐个核对 ``grid_panels/panel_<c>``，
    返回缺失的 c；否则取首帧与尾帧。
    """
    grid = os.path.join(sdir, "composite_grid.png")
    if os.path.isfile(grid):
        return [os.path.abspath(grid)], []
    panels = _panels(sdir)
    if panels:
        have = {idx for idx, _ in panels}
        return [os.path.abspath(p) for _, p in panels], [c for c in _expected_cuts(shot_desc) if c not in have]
    return [os.path.abspath(os.path.join(sdir, n)) for n in ("first_frame.png", "last_frame.png")
            if os.path.isfile(os.path.join(sdir, n))], []


def grid_layout(sdir: str, shot_desc: Any) -> Optional[Tuple[int, int]]:
    """宫格图的行列数：取 ``composite_grid_prompt.json``，没有时取 ``composite_grid_config``。"""
    for src in (read_json(os.path.join(sdir, "composite_grid_prompt.json")),
                shot_desc.get("composite_grid_config") if isinstance(shot_desc, Mapping) else None):
        if isinstance(src, Mapping):
            rows, cols = src.get("grid_rows"), src.get("grid_cols")
            if isinstance(rows, int) and isinstance(cols, int) and rows > 0 and cols > 0:
                return rows, cols
    return None


def video_inputs_fallback(resolver: RefResolver, sdir: str, shot_desc: Any) -> List[Ref]:
    """``index.json`` 缺失或其中的输入图解析不全时，按产物推断喂给视频模型的图。

    宫格与多关键帧都把分格图按顺序作为多参考喂入；首尾帧流程喂首帧（和尾帧）；多参考直驱喂
    ``_resolved_ref_bundle`` 里的图。
    """
    panels = panel_paths(sdir)
    if panels:
        return [resolver.local(p) for p in panels]
    frames = [os.path.join(sdir, n) for n in ("first_frame.png", "last_frame.png")]
    frames = [p for p in frames if os.path.isfile(p)]
    if frames:
        return [resolver.local(p) for p in frames]
    out: List[Ref] = []
    bundle = shot_desc.get("_resolved_ref_bundle") if isinstance(shot_desc, Mapping) else None
    for item in bundle if isinstance(bundle, list) else []:
        ref = resolver.resolve(item.get("path")) if isinstance(item, Mapping) else None
        if ref and ref not in out:
            out.append(ref)
    return out


@dataclass
class FrameSpec:
    """首尾帧流程里单独成为一条样本的一帧。"""

    name: str           # 镜头<i>首帧 / 镜头<i>尾帧
    text: str           # 出图 prompt
    ref_paths: List[str]
    image: str
    shot_token: str     # frame_<i>_ff / frame_<i>_lf


def fflf_frame_specs(sdir: str, sidx: str, shot_desc: Any) -> List[FrameSpec]:
    """首尾帧流程的镜头按首帧、尾帧拆成两条样本；某一帧的选图记录与图片都在时才有这一帧。

    宫格 / 多关键帧镜头没有选图记录，返回空列表，由调用方合并成一条样本。
    """
    sd = shot_desc if isinstance(shot_desc, Mapping) else {}
    specs: List[FrameSpec] = []
    for which, label, desc_key, token in (("first", "首帧", "ff_desc", "ff"), ("last", "尾帧", "lf_desc", "lf")):
        image = os.path.join(sdir, f"{which}_frame.png")
        if not (os.path.isfile(os.path.join(sdir, f"{which}_frame_selector_output.json")) and os.path.isfile(image)):
            continue
        text, paths = selector_refs(sdir, which)
        specs.append(FrameSpec(name=f"镜头{sidx}{label}", text=text or str(sd.get(desc_key) or ""),
                               ref_paths=paths, image=os.path.abspath(image), shot_token=f"frame_{sidx}_{token}"))
    return specs


def character_items(run_dir: str) -> List[Tuple[str, str, List[str]]]:
    """逐个角色收集设定图：返回 [(名字, 外观描述, [正面, 侧面, 背面 中存在的])]，没有设定图的角色不收。

    名字与描述取 ``characters.json``（按目录名 ``<idx>_<name>`` 的 idx 对齐），缺失时退回目录名。
    """
    meta: Dict[int, Mapping[str, Any]] = {}
    chars = read_json(os.path.join(run_dir, "characters.json"))
    for ch in chars if isinstance(chars, list) else []:
        if isinstance(ch, Mapping) and isinstance(ch.get("idx"), int):
            meta[ch["idx"]] = ch
    root = os.path.join(run_dir, "character_portraits")
    try:
        names = [n for n in os.listdir(root) if os.path.isdir(os.path.join(root, n))]
    except OSError:
        return []

    def order(n: str) -> Tuple[int, str]:
        m = re.match(r"^(\d+)_", n)
        return (int(m.group(1)) if m else 1 << 30, n)

    items: List[Tuple[str, str, List[str]]] = []
    for n in sorted(names, key=order):
        paths = [os.path.abspath(os.path.join(root, n, f"{view}.png")) for view in ("front", "side", "back")]
        paths = [p for p in paths if os.path.isfile(p)]
        if not paths:
            continue
        m = re.match(r"^(\d+)_(.*)$", n)
        ch = (meta.get(int(m.group(1))) if m else None) or {}
        name = str(ch.get("identifier_in_scene") or re.sub(r"^\d+_", "", n))
        items.append((name, str(ch.get("static_features") or ""), paths))
    return items


def key_element_items(run_dir: str, resolver: RefResolver
                      ) -> Tuple[List[Tuple[str, str, List[str]]], List[Tuple[str, str, List[str]]]]:
    """逐个场景 / 道具收集参考图（正面图）：返回 (场景, 其他关键元素)，每项为 (名称, 描述, [图])。

    优先读 ``key_elements_registry.json``；没有登记表时扫描 ``key_elements/<类>/<元素>/``，
    名称记作「场景N」「元素N」。
    """
    scenes: List[Tuple[str, str, List[str]]] = []
    elements: List[Tuple[str, str, List[str]]] = []
    registry = _registry_items(run_dir)
    if registry:
        for el in registry:
            views = el.get("image_paths") if isinstance(el.get("image_paths"), Mapping) else {}
            raw = el.get("image_path") or views.get("front")
            ref = resolver.resolve(raw) if raw else None
            if not ref:
                continue
            item = (str(el.get("name") or el.get("element_id") or ""), str(el.get("description") or ""), [ref.path])
            (scenes if el.get("type") == "scene" else elements).append(item)
        return scenes, elements
    root = os.path.join(run_dir, "key_elements")
    try:
        groups = sorted(os.listdir(root))
    except OSError:
        return scenes, elements
    for group in groups:
        gdir = os.path.join(root, group)
        if not os.path.isdir(gdir):
            continue
        bucket = scenes if group == "scenes" else elements
        for el in sorted(os.listdir(gdir)):
            edir = os.path.join(gdir, el)
            if not os.path.isdir(edir):
                continue
            front = os.path.join(edir, "front.png")
            if not os.path.isfile(front):
                pngs = sorted(n for n in os.listdir(edir) if n.lower().endswith(".png"))
                front = os.path.join(edir, pngs[0]) if pngs else ""
            if front and os.path.isfile(front):
                bucket.append(("", "", [os.path.abspath(front)]))
    scenes = [(f"场景{i + 1}", d, p) for i, (_, d, p) in enumerate(scenes)]
    elements = [(f"元素{i + 1}", d, p) for i, (_, d, p) in enumerate(elements)]
    return scenes, elements


# ---------------------------------------------------------------- 完整性


def is_broken_video(path: str) -> bool:
    """视频文件不存在或小于 ``MIN_VIDEO_BYTES`` 字节（写坏 / 截断）即视为损坏。"""
    try:
        return os.path.getsize(path) < MIN_VIDEO_BYTES
    except OSError:
        return True


def frame_failed(sdir: str) -> bool:
    """镜头目录下有 ``frame_FAILED.txt``（帧没能生成）。"""
    return os.path.isfile(os.path.join(sdir, "frame_FAILED.txt"))


def shot_failure(sdir: str) -> Optional[str]:
    """镜头视频不可用的原因；可用时返回 None。

    镜头目录下有任一 ``*_FAILED.txt``（帧或视频失败标记）→ shot_failed_marker；没有 ``video.mp4``
    → shot_video_missing；视频损坏 → shot_video_broken。候选子目录里的单个候选失败标记不算。
    """
    try:
        names = os.listdir(sdir)
    except OSError:
        return "shot_video_missing"
    if any(n.endswith("_FAILED.txt") and os.path.isfile(os.path.join(sdir, n)) for n in names):
        return "shot_failed_marker"
    video = os.path.join(sdir, "video.mp4")
    if not os.path.isfile(video):
        return "shot_video_missing"
    if is_broken_video(video):
        return "shot_video_broken"
    return None


def expected_shot_indices(run_dir: str) -> Optional[set]:
    """本集应有的镜号：优先 ``shot_durations.json`` 的键，其次 ``storyboard.json`` 各镜的 idx；都读不到返回 None。"""
    durations = read_json(os.path.join(run_dir, "shot_durations.json"))
    if isinstance(durations, Mapping):
        idxs = {int(k) for k in durations if str(k).isdigit()}
        if idxs:
            return idxs
    board = read_json(os.path.join(run_dir, "storyboard.json"))
    if isinstance(board, list) and board:
        return {s["idx"] if isinstance(s, Mapping) and isinstance(s.get("idx"), int) else i
                for i, s in enumerate(board)}
    return None


def final_video_incomplete_shots(run_dir: str) -> Optional[List[Any]]:
    """``final_video_report.json`` 里成片缺失（missing）或打不开（open_failed）的镜头；没有报告返回 None。"""
    report = read_json(os.path.join(run_dir, "final_video_report.json"))
    if not isinstance(report, Mapping) or not report:
        return None
    out = []
    for item in list(report.get("missing") or []) + list(report.get("open_failed") or []):
        value = item.get("shot_idx") if isinstance(item, Mapping) else item
        if value is not None:
            out.append(value)
    return out


def shot_numbering_gap(shots: Sequence[str]) -> bool:
    """镜号在最小与最大之间有缺号（整个镜头目录缺失）。不要求从 0 开始。"""
    nums = sorted({int(s) for s in shots})
    return len(nums) >= 2 and nums[-1] - nums[0] + 1 != len(nums)


def episode_incomplete(run_dir: str, shots: Sequence[str], failures: Mapping[str, Optional[str]]) -> bool:
    """本集是否残缺，任一条命中即残缺（残缺集不构造跨镜视频样本与成片样本，也不做任何回退）：

    1. 成片装配报告记录了缺失或打不开的镜头；
    2. 有镜头视频不可用（``failures`` 里有原因：失败标记、缺失或损坏）；
    3. 实有镜头没有覆盖应有镜号（首尾或整段镜头缺失）；
    4. 镜号中间跳号。
    """
    if final_video_incomplete_shots(run_dir):
        return True
    if any(failures.get(s) for s in shots):
        return True
    expected = expected_shot_indices(run_dir)
    if expected is not None and not expected.issubset({int(s) for s in shots}):
        return True
    return shot_numbering_gap(shots)
