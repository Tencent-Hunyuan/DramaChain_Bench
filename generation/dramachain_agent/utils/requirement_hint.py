"""任务级提示词增强：给 user_requirement 按运行时 flag 拼接系统级硬约束。

batch / shared 运行器在写 ``user_requirement.txt`` 之前调用本模块，落盘的是增强后的版本
（force_ff2v_only 生效时为首帧约束提示 + 用户原始需求），之后的 LLM 调用与续跑都读这一份；
Web API 配置 Tab 用同一个 helper 在内存里算出增强版本做展示。
"""

from __future__ import annotations

import os
from typing import Any

import yaml

from dramachain_agent.paths import COMPONENTS_DIR


FF2V_ONLY_REQUIREMENT_HINT = """\
[本任务shot分镜文本生成约束]
本任务的视频模型仅支持「首帧生视频」（ff2v）—— 视频内容只能基于每个 shot 的首帧静态图生成，没有尾帧图片信息。

shot分镜文本设计原则：
1、shot分镜文本的内容/人物/场景确保是在首帧图片中存在的，不要引入首帧图片不存在的角色 / 场景元素。
2、请适当切分 shot文本内容 —— 保证只用首帧生视频的情况下，不同 shot 间角色 / 元素形象的一致性。
3、本约束优先级最高；与其他"减少 shot 数 / 合并 shot / 时长感知分镜"等任何 shot 数量类指引冲突时以本约束为准（不必为压缩数量而合并出**首帧图不存在的新出现角色/元素的 shot**）。

"""


# 真正"仅支持首帧生视频（ff2v-only）"的视频组件 substring 兜底名单（与前端
# web/js/config.js `_VIDEO_FF2V_ONLY_MODELS` 同步维护）。仅在无法读到 YAML 的
# flf2v_supported / refimg2v_model 字段时作为兜底 —— 权威信息源是 YAML。
# 注意：不支持 flf2v 但具备 refimg2v 的模型走 flf2v→refimg2v 降级（仍用尾帧），
# **不算 ff2v-only**；无 refimg2v 的才属 ff2v-only。
_VIDEO_FF2V_ONLY_SUBSTRINGS = ()


def compute_effective_user_requirement(
    original: str | None,
    *,
    force_ff2v_only: bool = False,
) -> str:
    """按运行时 flag 计算实际给 LLM 看的 user_requirement。

    batch / shared 运行器把返回值写进 ``user_requirement.txt``；Web API 配置 Tab 用它做展示。

    Args:
        original: 用户填写的原始 requirement，可为 None / 空
        force_ff2v_only: 是否开启 force_ff2v_only 模式

    Returns:
        实际生效的 requirement 文本：
        - force_ff2v_only=False → 直接 return original (or "")
        - force_ff2v_only=True 且原始 requirement 非空 → "{HINT}\\n\\n[用户原始需求]\\n{original}"
        - force_ff2v_only=True 且原始 requirement 为空/None → "{HINT}"
        - original 已以 HINT 开头（续跑读回落盘的增强版本）→ 原样返回，不重复拼接
    """
    base = (original or "").strip()
    if not force_ff2v_only or base.startswith(FF2V_ONLY_REQUIREMENT_HINT.strip()):
        return base
    if not base:
        return FF2V_ONLY_REQUIREMENT_HINT
    return f"{FF2V_ONLY_REQUIREMENT_HINT}\n\n[用户原始需求]\n{base}"


def video_component_forces_ff2v(video_file: str | None, *, comp_dir: str | None = None) -> bool:
    """判定指定 video 组件文件是否声明不支持 flf2v（视频模型 → 自动强制 force_ff2v_only）。

    优先级：
    1. 读 ``configs/components/video/{video_file}`` 的顶层 ``flf2v_supported`` 字段
       —— 这是与 pipeline auto-coerce 同款的权威判定
    2. YAML 读取失败时（文件被删除 / 文件名变更等）退回 substring 兜底

    Args:
        video_file: video 组件 YAML 文件名或 stem
        comp_dir: configs/components 目录路径；不传则用 AGENT_HOME 下的 configs/components

    Returns:
        True 表示该视频模型声明不支持 flf2v，pipeline 会自动强制 force_ff2v_only
    """
    if not video_file:
        return False
    name = str(video_file).strip()
    if not name:
        return False
    # 拼接到 .yaml 后缀
    fname = name if name.lower().endswith((".yaml", ".yml")) else f"{name}.yaml"

    # 1. 优先读 YAML 顶层 flf2v_supported 字段
    if comp_dir is None:
        comp_dir = str(COMPONENTS_DIR)
    yaml_path = os.path.join(comp_dir, "video", fname)
    if os.path.isfile(yaml_path):
        try:
            with open(yaml_path, "r", encoding="utf-8") as f:
                cfg: Any = yaml.safe_load(f) or {}
            if isinstance(cfg, dict) and "flf2v_supported" in cfg:
                if bool(cfg["flf2v_supported"]):
                    return False
                # flf2v 不支持但有 refimg2v 能力 → pipeline 走 flf2v→refimg2v 降级
                # （仍用首+尾帧），不属 ff2v-only，不应注入"仅首帧"硬约束。
                _refimg2v = (cfg.get("init_args") or {}).get("refimg2v_model")
                return not bool(_refimg2v)
        except Exception:
            pass  # 读 YAML 异常时退回 substring 兜底

    # 2. substring 兜底（与前端 _VIDEO_FF2V_ONLY_MODELS 同步）
    stem = fname.lower().rsplit(".", 1)[0]
    return any(m in stem for m in _VIDEO_FF2V_ONLY_SUBSTRINGS)


def resolve_effective_force_ff2v_only(cfg: dict | None) -> bool:
    """综合判定一个任务/子任务级 cfg 实际生效的 force_ff2v_only 值。

    pipeline 端的 auto-coerce 逻辑（init_from_config）一致：
    - 若 cfg.force_ff2v_only=True → True
    - 否则按以下优先级查 video 信息：
      1. ``cfg.video_generator.flf2v_supported``（assembled config 格式 —— pipeline / batch 用）
      2. ``cfg.video``（flat 格式，filename string 或 list —— web meta.config 用）
    - 都没命中 → False

    **mode-aware 例外**（与 pipelines/script2video_pipeline.py:init_from_config 同步）：
    当任务启用了任一高级模式（grid2v / keyframe2v / multiref2v）时，此 auto-coerce
    被跳过 —— 高级模式统一走 refimg2v，不依赖 flf2v 路径。返回值仅取决于用户显式
    设置的 ``cfg.force_ff2v_only``，不再因 video 模型的 flf2v_supported=false 而强制 True。
    这避免了「不支持 flf2v 的模型 + 高级模式」场景下，requirement 被误注入「仅支持首帧生视频」
    的 FF2V_ONLY_REQUIREMENT_HINT（实际跑的是 refimg2v）。

    Args:
        cfg: 任务级 config 字典，可以是两种格式之一（assembled 或 flat）

    Returns:
        生效的 force_ff2v_only 布尔值
    """
    if not isinstance(cfg, dict):
        return False
    if cfg.get("force_ff2v_only"):
        return True

    # mode-aware 跳过：高级模式启用时，video 模型的 flf2v_supported=false 不再强制 ff2v_only
    _grid_enabled = bool((cfg.get("composite_grid") or {}).get("enabled"))
    _multiref_enabled = bool((cfg.get("multiref") or {}).get("enabled"))
    if _grid_enabled or _multiref_enabled:
        return False

    # 1. assembled 格式：cfg.video_generator 是 video YAML 内联，含 flf2v_supported 顶层字段
    vg = cfg.get("video_generator")
    if isinstance(vg, dict) and "flf2v_supported" in vg:
        if bool(vg["flf2v_supported"]):
            return False
        # flf2v 不支持但有 refimg2v 能力 → flf2v→refimg2v 降级（保留尾帧），非 ff2v-only。
        _refimg2v = (vg.get("init_args") or {}).get("refimg2v_model")
        return not bool(_refimg2v)

    # 2. flat 格式：cfg.video 是 yaml 文件名（list 或 single）
    video = cfg.get("video")
    if isinstance(video, list):
        for v in video:
            if v and video_component_forces_ff2v(str(v)):
                return True
        return False
    if isinstance(video, str) and video:
        return video_component_forces_ff2v(video)
    return False
