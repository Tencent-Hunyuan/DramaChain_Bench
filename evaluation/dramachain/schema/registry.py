# dramachain/schema/registry.py
"""四评测面维度汇总 + 范式/对话/scope 门控（评测端唯一事实源）。"""
import re
from typing import Any, Dict, List, Optional

from . import axes, episode, image, storyboard, video

# 对白标记：短剧脚本约定台词包在「」/『』内；或「说/道/问/喊…：」这类言说动词+冒号。
# 用于从【输入文本】反推是否有台词——meta_info.has_dialogue 标注不可靠（会把明显含台词的
# 样本误标为 False），据此纠偏，避免把真有对白的视听维度(V-E/MV-E/O-E)误门控为 N/A。
_DIALOGUE_QUOTE = re.compile(r"[「『]")
_SPEECH_VERB = re.compile(
    r"(说道|说|道|问道|问|喊道|喊|叫道|叫|吼道|吼|骂道|骂|答道|回答|答|念道|喃喃|嘟囔|"
    r"低声|轻声|开口|says|say|said|asks|ask|asked|shouts|shout|whispers|whisper|"
    r"replies|replied|mutters|muttered)\s*[:：]")


def _text_has_dialogue(text: str) -> bool:
    """从文本（生成 prompt/剧本）判断是否含台词：命中对白引号或言说动词+冒号即视为有对白。"""
    if not text:
        return False
    return bool(_DIALOGUE_QUOTE.search(text) or _SPEECH_VERB.search(text))


def has_dialogue(sample) -> bool:
    """本样本是否含台词（对话门控唯一事实源）。

    规则：标注 has_dialogue=True → True；缺标注 → 沿用默认 True；标注为 False 时不盲信，
    再看【输入 prompt/剧本】是否含台词，命中则纠正为 True（宁可多评：真无对白时 VLM/工具会
    自行判 N/A，而误门控会直接丢掉真实视听信号）。
    """
    mi = sample.meta_info or {}
    ann = mi.get("has_dialogue", None)
    if ann is None:
        return True
    if ann:
        return True
    text = " ".join(str(x) for x in (sample.prompt or "", mi.get("script") or "") if x)
    return _text_has_dialogue(text)

STAGE_DIMS: Dict[str, List[dict]] = {
    "storyboard": storyboard.DIMS,
    "image": image.DIMS,
    "video": video.DIMS,
    "episode": episode.DIMS,
}

# 全阶段 L2 维度扁平索引（key -> {L1 元信息 + L2 定义}）
_L2_INDEX: Dict[str, Dict[str, Any]] = {}
for _stage, _dims in STAGE_DIMS.items():
    for _l1 in _dims:
        for _l2 in _l1["L2"]:
            _L2_INDEX[_l2["k"]] = {
                "stage": _stage,
                "l1_key": _l1["key"],
                "l1_name": _l1["name"],
                "scope": _l1["scope"],
                "naDim": _l1.get("naDim", False),
                **_l2,
            }


def get_schema() -> Dict[str, Any]:
    return {
        "score_labels": axes.SCORE_LABELS,
        "axes": axes.AXES,
        "tiers": axes.TIERS,
        "paradigms": axes.PARADIGMS,
        "stages": axes.STAGES,
        "stage_dims": STAGE_DIMS,
    }


def l2_meta(dim_key: str) -> Optional[Dict[str, Any]]:
    return _L2_INDEX.get(dim_key)


def gen_img_count(sample) -> int:
    """本样本被评测的「生成图」数量。

    视觉参考(image)阶段生成图落在 meta_info.output_frames / gen_refs / cross_frames，
    回退 reference_urls。跨图一致/前后连续维度据此判定是否有「多图可比」。
    """
    mi = sample.meta_info or {}
    for k in ("output_frames", "gen_refs", "cross_frames"):
        v = mi.get(k)
        if v:
            return len(v)
    return len(sample.reference_urls or [])


def has_multi_img(sample) -> bool:
    """是否具备「多图可比」以评跨图一致/前后连续（needs_multi_img 维度门控）。

    常规按生成图张数≥2；但 grid2v 的产物是「一张宫格图」，
    宫格内部含多格、需评宫格内跨图一致，故 grid2v 即便只有 1 张合成图也视为满足。
    """
    return gen_img_count(sample) >= 2 or sample.paradigm == "grid2v"


def select_active_dims(sample) -> List[Dict[str, Any]]:
    """按 stage / shot_scope / paradigm / has_dialogue / needs_multi_img 过滤本样本启用的维度。

    返回启用的 L2 维度元信息列表（含 l1 分组信息）。被门控掉的维度不返回，
    由调用方记为 loss_mask（不计入均值）。
    """
    dims = STAGE_DIMS.get(sample.stage, [])
    has_dlg = has_dialogue(sample)
    multi_img = has_multi_img(sample)
    active: List[Dict[str, Any]] = []
    for l1 in dims:
        if l1["scope"] != sample.shot_scope:          # single / cross 过滤
            continue
        l1_dialogue = l1.get("dialogue", False)
        for l2 in l1["L2"]:
            # 1) 范式门控：paradigms=None 表示全范式适用
            paradigms = l2.get("paradigms")
            if paradigms and sample.paradigm and sample.paradigm not in paradigms:
                continue
            # 2) 对话门控：dialogue 维度仅在有台词时启用（has_dialogue 会纠偏错误标注）
            if (l2.get("dialogue") or l1_dialogue) and not has_dlg:
                continue
            # 3) 多图门控：跨图一致/前后连续(needs_multi_img) 仅在多图可比时启用
            #    （单张生成图的「普通图」样本 → 整组 I-D 置 N/A）
            if l2.get("needs_multi_img") and not multi_img:
                continue
            active.append({
                "stage": sample.stage,
                "l1_key": l1["key"],
                "l1_name": l1["name"],
                "scope": l1["scope"],
                "naDim": l1.get("naDim", False),
                **l2,
            })
    return active


def masked_dims(sample, active_keys) -> List[Dict[str, Any]]:
    """返回因范式/对话门控被屏蔽（loss_mask）的维度，用于在结果里标 N/A。"""
    dims = STAGE_DIMS.get(sample.stage, [])
    active_set = set(active_keys)
    masked: List[Dict[str, Any]] = []
    for l1 in dims:
        if l1["scope"] != sample.shot_scope:
            continue
        for l2 in l1["L2"]:
            if l2["k"] not in active_set:
                masked.append({"l1_key": l1["key"], "l1_name": l1["name"], **l2})
    return masked
