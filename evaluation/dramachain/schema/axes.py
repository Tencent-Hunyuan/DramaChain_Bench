# dramachain/schema/axes.py
"""五通用轴 / 三标准化层 / 四范式 / 阶段元信息（公共常量）。

作为评测端的维度事实源。
"""
from typing import Any, Dict, List

SCORE_LABELS: Dict[int, str] = {5: "优", 4: "较优", 3: "中", 2: "较差", 1: "差"}

AXES: Dict[str, Dict[str, str]] = {
    "Q": {"label": "Q 视觉质量", "desc": "纯成像的技术质量与美学", "color": "#3b82f6"},
    "F": {"label": "F 输入遵循", "desc": "忠实遵循上游输入，不丢不错不杜撰", "color": "#0ea5e9"},
    "C": {"label": "C 内部一致", "desc": "同一要素跨时间/镜头/集稳定", "color": "#22c55e"},
    "P": {"label": "P 生成合理", "desc": "合乎客观规律且下游可执行", "color": "#6366f1"},
    "E": {"label": "E 影视表现力", "desc": "影视语法 + 戏剧感染力 + 视听表现", "color": "#a855f7"},
}

# 三标准化层：决定一个维度走哪条自动化路径（见 agents/subagent.py 的 tier 路由）。
TIERS: Dict[str, Dict[str, str]] = {
    "T1": {"label": "T1 主-子 agent", "desc": "定位/取证 + 客观核对，产出可回放 evidence"},
    "T2": {"label": "T2 小模型/VLM-judge", "desc": "有明晰打分/判断标准"},
    "T3": {"label": "T3 人机协同", "desc": "高阶主观项，机器预标，低置信时标记需人工复核"},
}

PARADIGMS: Dict[str, Dict[str, str]] = {
    "fflf2v": {"label": "① 首尾帧生视频", "desc": "人物参考图 → 首尾帧 → 生视频"},
    "grid2v": {"label": "② 宫格图生视频", "desc": "人物+场景参考图 → 分镜图 2–9 → 生视频"},
    "keyframe2v": {"label": "③ 多关键帧生视频", "desc": "多张关键帧 → 生视频"},
    "multiref2v": {"label": "④ 多参考生视频", "desc": "人物+场景+道具参考图直驱，无中间帧"},
}

STAGES: List[Dict[str, Any]] = [
    {"key": "storyboard", "icon": "①", "name": "分镜设计",
     "sub": "剧本（文字）→ 分镜脚本", "material_kind": "script",
     "evidence_modes": ["text"]},
    {"key": "image", "icon": "②", "name": "视觉参考要素",
     "sub": "分镜/设定 → 参考图 + 关键帧", "material_kind": "gallery",
     "evidence_modes": ["imgbbox", "text"],
     "evidence_modes_cross": ["shot", "shot_range", "text"]},
    {"key": "video", "icon": "③", "name": "分镜视频",
     "sub": "单个分镜(+参考图) → 镜头视频", "material_kind": "video",
     "evidence_modes": ["frame", "seg", "text"],
     "evidence_modes_cross": ["shot", "shot_range", "text"]},
    {"key": "episode", "icon": "④", "name": "多集成片",
     "sub": "剧本 → 单集成片 / 多集连载", "material_kind": "video",
     "evidence_modes": ["text"]},
]
STAGE_KEYS = [s["key"] for s in STAGES]
