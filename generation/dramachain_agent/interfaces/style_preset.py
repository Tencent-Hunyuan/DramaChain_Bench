"""风格预设层 —— 把"漫剧 / 真人剧"等题材建模为可配置预设。

设计目标
========
框架历史上把视觉风格表达为一个**自由文本 ``style``**，并在视频 / 宫格阶段
**硬编码**了"禁止写实和 3D"约束（偏 2D / 漫剧）。本模块引入一个轻量的
**预设注册表**（``configs/styles/*.yaml``），让题材成为正式可选项：

- 每个预设声明 ``style_text`` / ``requirement`` 默认文本、``allow_photoreal``
  开关，以及命中本预设的 ``match_keywords``。
- ``allow_photoreal`` 是核心：``False``（漫剧）→ 下游继续注入反写实约束；
  ``True``（真人剧）→ 移除该约束并改用写实电影 header。

为什么用"关键词匹配 style 文本"而不是持久化 preset_id
=====================================================
``build_grid_video_prompt_for_display`` / ``build_composite_prompt`` 有 4 个调用方
（pipeline + 3 个 web route），它们手上只有 ``style`` 文本 / ``style.txt``。
把 photoreal 决策**收敛进 prompt builder 内部**（由 ``style_text`` 解析预设）
可以让 4 处自动保持一致，无需逐个改签名或新增持久化字段。未命中任何预设时
回退到"禁止写实"（``False``），与历史漫剧行为完全等价 —— 零回归。
"""
from __future__ import annotations

import os
from functools import lru_cache
from typing import List, Optional

import yaml
from pydantic import BaseModel, Field

from dramachain_agent.paths import STYLES_DIR

_STYLES_DIR = str(STYLES_DIR)


# ── 否定语境识别 ─────────────────────────────────────────────────────────────
# 关键词出现在否定语境里时表达的是「排除该题材」，不能算命中。典型踩坑：
# ``"动漫风格，非写实、非真人实拍"`` —— 用户本意是漫剧且强调别出真人，但 "写实" /
# "真人" / "实拍" 都是 live_action 的关键词，朴素的子串匹配会把它判成真人剧，
# 把 allow_photoreal 反向打开，产出与意图完全相反的写实画面。
# （live_action 按文件名排在 manju 之前，先命中即返回，所以后面的 "动漫" 也救不回来。）
_NEGATION_PREFIXES = (
    "非", "不要", "不能", "不是", "不出现", "避免", "禁止", "无", "别", "去掉", "排除", "杜绝",
    "no", "not", "non", "never", "avoid", "without", "exclude", "anti",
)
# 否定词到关键词之间允许的最大间隔（字符）。中文否定一般紧邻，留出窗口容纳
# "尽量不要出现写实" 这类插入了副词/动词的写法。
_NEGATION_WINDOW = 8


def _is_negated_at(low: str, pos: int) -> bool:
    """``low[pos:]`` 处的关键词是否处于否定语境（紧前方出现否定词）。"""
    head = low[max(0, pos - _NEGATION_WINDOW):pos]
    return any(n in head for n in _NEGATION_PREFIXES)


class StylePreset(BaseModel):
    """单个风格预设（题材）。对应 ``configs/styles/<id>.yaml``。"""

    id: str
    name: str
    description: str = ""
    style_text: str = ""
    requirement: str = ""
    allow_photoreal: bool = False
    match_keywords: List[str] = Field(default_factory=list)
    recommended_video: List[str] = Field(default_factory=list)
    discouraged_video: List[str] = Field(default_factory=list)

    def matches(self, style_text: str) -> bool:
        """style 文本是否命中本预设（大小写不敏感）。

        任一关键词以**非否定**方式出现即算命中；只在否定语境里出现的关键词
        （如 "非写实" 里的 "写实"）不算命中，见 :data:`_NEGATION_PREFIXES`。
        """
        if not style_text:
            return False
        low = style_text.lower()
        for kw in self.match_keywords:
            if not kw:
                continue
            k = kw.lower()
            start = 0
            while True:
                pos = low.find(k, start)
                if pos < 0:
                    break
                if not _is_negated_at(low, pos):
                    return True
                start = pos + len(k)
        return False


@lru_cache(maxsize=1)
def _load_presets_cached() -> tuple:
    """从 ``configs/styles/*.yaml`` 加载所有预设（带缓存）。

    返回 tuple 以便 ``lru_cache`` 缓存；解析失败的单个文件被跳过而非整体失败。
    """
    presets: List[StylePreset] = []
    if not os.path.isdir(_STYLES_DIR):
        return tuple(presets)
    for fname in sorted(os.listdir(_STYLES_DIR)):
        if not fname.endswith((".yaml", ".yml")):
            continue
        fpath = os.path.join(_STYLES_DIR, fname)
        try:
            with open(fpath, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            data.setdefault("id", os.path.splitext(fname)[0])
            presets.append(StylePreset.model_validate(data))
        except Exception:
            # 损坏的预设文件不应让整个 pipeline 崩溃。
            continue
    return tuple(presets)


def list_style_presets() -> List[StylePreset]:
    """返回所有已注册的风格预设。"""
    return list(_load_presets_cached())


def get_style_preset(preset_id: str) -> Optional[StylePreset]:
    """按 id 取预设，不存在返回 None。"""
    if not preset_id:
        return None
    for p in _load_presets_cached():
        if p.id == preset_id:
            return p
    return None


def resolve_preset_for_style(style_text: str) -> Optional[StylePreset]:
    """根据 style 文本解析其所属预设；无命中返回 None。"""
    if not style_text:
        return None
    for p in _load_presets_cached():
        if p.matches(style_text):
            return p
    return None


def style_allows_photoreal(style_text: str) -> bool:
    """判断给定 style 文本是否允许写实 / 真人 / 3D 画面。

    这是下游 prompt builder（grid 视频 / 宫格合成图）决定是否注入反写实约束的
    **单一判定入口**。未命中任何预设时返回 ``False``（保持漫剧历史行为）。
    """
    preset = resolve_preset_for_style(style_text)
    if preset is not None:
        return preset.allow_photoreal
    return False
