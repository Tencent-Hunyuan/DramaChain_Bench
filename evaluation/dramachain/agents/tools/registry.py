"""工具注册表 & 类型定义.

该模块定义：
- ToolSpec：一个工具的元数据（name / description / JSON schema / 执行函数）
- ToolContext：工具执行时由 agent 注入的运行时上下文（工作目录、可见图像列表、logger）
- ToolResult：工具执行结果（可选文本 + 可选产出图像路径）
- TOOL_REGISTRY：全局 name → ToolSpec 字典，由各工具模块通过 register_tool() 写入

工具实现按以下约定：
- 同步 callable：`def call(params: dict, ctx: ToolContext) -> ToolResult`
- agent 负责 asyncio.wait_for(asyncio.to_thread(...), timeout) 包裹
- 参数 schema 使用 OpenAI function JSON schema（各 adapter 内部会转 Anthropic / Google 格式）
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable


logger = logging.getLogger(__name__)


BBOX_ORDERS = ("xyxy", "yxyx")


@dataclass
class ToolContext:
    """工具执行时的运行时上下文。"""

    work_dir: Path
    """工具产物的落盘目录。由 agent 构造（通常是 run_dir/tool_work/<sn>_<did>/）。"""

    images: list[str]
    """当前对话中累计可见的图像列表（URL 或本地路径）。
    index 0 = 原图，后续 index = 之前工具产出的图。工具可通过 img_idx 参数引用。"""

    logger: Callable[[str], None] = field(default_factory=lambda: logger.info)
    """日志函数，工具内部用它输出非致命信息，不直接写 stdout。"""

    bbox_order: str = "xyxy"
    """bbox 坐标顺序：
    - "xyxy"（默认,OpenAI / Claude / Qwen / GPT）— [x1, y1, x2, y2]，对应 2D 点 [x, y]
    - "yxyx"（Gemini 原生）— [y1, x1, y2, x2]，对应 2D 点 [y, x]

    Gemini 无视 prompt 里对顺序的说明，强制按内部 yxyx prior 填数；所以对 Gemini marker
    agent 会自动注入 bbox_order="yxyx"。工具据此从 params 里解析/重排坐标。
    """

    videos: list[str] = field(default_factory=list)
    """当前样本可用的视频【本地文件路径】（按 shot 序；单片样本只有一个）。

    与 images 分开放而不是塞进 images[0]，有两个原因：
    · img_idx 语义要保持干净——images 里混进视频后，`image_zoom_in(img_idx=0)` 会拿到 mp4；
    · 判分链路里传给 VLM 的是远端视频 URL，而 ffmpeg/OCR/ASR 这些工具要的是本地路径，
      两者不是同一个东西（media.video_path 是 prepare_sample_media 下载后的本地副本）。
    agents.tools.media.call_video_tool 把视频放在 images[0]，_resolve_video_path 两处都认。
    """

    extras: dict[str, Any] = field(default_factory=dict)
    """工具的「只读业务上下文」。由 pipeline 在创建 agent 时通过 `tool_extras=...` 注入；
    与 session_store 不同：extras 用于纯数据（如 preprocess_dir / sample_id），
    session_store 用于带生命周期的对象（如子进程、外部连接）。

    用法示例：`pre_dir = Path(ctx.extras["preprocess_dir"])`。

    默认 `{}`；不读 extras 的工具不受影响。
    """

    session_store: dict[str, Any] = field(default_factory=dict)
    """跨 tool-call 的 session 存储，为需要保持状态的工具（如持有子进程或外部连接的工具）
    提供「per-record 生命周期」容器。agent.run() 会在最后迭代 session_store 里所有对象，
    若有 `cleanup()` / `shutdown()` 方法就调用，确保资源释放。工具侧用
    `session_store.setdefault(key, factory())` 做 lazy init。"""


@dataclass
class ToolResult:
    """工具执行结果。至少 text / image_path / image_paths 之一非空。"""

    text: str | None = None
    """返回给模型的文本（例如提取到的数字、bbox 坐标等）。会被 JSON-ify 后塞进 role=tool 消息。"""

    image_path: str | None = None
    """工具产出的图像本地路径（单图）。agent 会转成 data URI 放到下一轮 user message 的 media_urls。
    仅当工具只产出一张图时使用；多图走 `image_paths`。两字段都填时 `image_paths` 优先。"""

    image_paths: list[str] | None = None
    """工具产出的多张图像本地路径。一次产出多张图的工具使用。
    agent 会按顺序把每张图转 data URI + append 到 ctx.images，img_idx 也按顺序递增。"""

    extra: dict[str, Any] = field(default_factory=dict)
    """附加元数据，仅用于日志记录，不回传给模型。"""

    def all_image_paths(self) -> list[str]:
        """统一视图：无论工具填的是 image_path 还是 image_paths，返回统一 list。"""
        if self.image_paths:
            return [str(p) for p in self.image_paths]
        if self.image_path:
            return [str(self.image_path)]
        return []


@dataclass
class ToolSpec:
    """一个工具的完整定义。"""

    name: str
    """工具名，OpenAI function.name。需全局唯一。"""

    description: str
    """工具描述，告诉模型什么场景下调用。"""

    parameters: dict
    """OpenAI function.parameters JSON Schema（默认，对应 bbox_order="xyxy"）。"""

    callable: Callable[[dict, ToolContext], ToolResult]
    """同步执行函数。异常会被 agent 捕获并以 {"error": ...} 形式回传模型。"""

    make_parameters: Callable[[str], dict] | None = None
    """可选：根据 bbox_order 动态生成 parameters。若工具的 schema 含 bbox / 2D 点
    等坐标字段，建议实现此钩子，根据 order 切换 description 文字里的 `[x1, y1, x2, y2]`
    / `[y1, x1, y2, x2]` 等说明，让模型知道按哪个顺序填数。
    若为 None，export_openai_schema 会直接用 `parameters` 字段（适合无坐标参数的工具）。"""


# ── 全局注册表 ────────────────────────────────────────────────────────────
def reorder_bbox_from_input(bbox: list, order: str) -> list:
    """把模型按 order 填的 4 元 bbox 规整为内部 xyxy 顺序。

    order="xyxy" → 直接返回（内部本身就是 xyxy）
    order="yxyx" → [y1, x1, y2, x2] → [x1, y1, x2, y2]
    """
    if order == "yxyx":
        y1, x1, y2, x2 = bbox[0], bbox[1], bbox[2], bbox[3]
        return [x1, y1, x2, y2]
    return list(bbox)


def reorder_xy_from_input(xy: list, order: str) -> list:
    """把模型按 order 填的 2 元点坐标规整为内部 [x, y]。

    order="xyxy" → [x, y] 原样
    order="yxyx" → [y, x] → [x, y]
    """
    if order == "yxyx":
        return [xy[1], xy[0]]
    return list(xy)


def bbox_order_label(order: str) -> str:
    """用于 tool description 文字里的顺序说明。"""
    return "[x1, y1, x2, y2]" if order == "xyxy" else "[y1, x1, y2, x2]"


def xy_order_label(order: str) -> str:
    return "[x, y]" if order == "xyxy" else "[y, x]"


TOOL_REGISTRY: dict[str, ToolSpec] = {}


def register_tool(spec: ToolSpec) -> None:
    """注册工具。重复注册同名工具会覆盖，并打 warning。"""
    if spec.name in TOOL_REGISTRY:
        logger.warning(f"Tool {spec.name!r} already registered; overwriting.")
    TOOL_REGISTRY[spec.name] = spec


def get_tools(names: list[str] | None = None) -> list[ToolSpec]:
    """按名字列表取工具；names=None 返回全部。未知工具名抛 KeyError。"""
    if names is None:
        return list(TOOL_REGISTRY.values())
    missing = [n for n in names if n not in TOOL_REGISTRY]
    if missing:
        raise KeyError(
            f"未知工具名: {missing}。已注册: {sorted(TOOL_REGISTRY)}"
        )
    return [TOOL_REGISTRY[n] for n in names]


def export_openai_schema(
    specs: list[ToolSpec],
    bbox_order: str = "xyxy",
) -> list[dict]:
    """把 ToolSpec 列表转成 OpenAI function tools 格式，供各 adapter 消费。

    各家 adapter 内部会再转自己的格式（见 adapters/google.py:_convert_tools 等）。

    bbox_order 控制坐标顺序说明文字；若工具实现了 `make_parameters(order)`，会据此产出
    对应 description。若不实现则退化用 `parameters` 字段（默认 xyxy）。
    """
    if bbox_order not in BBOX_ORDERS:
        raise ValueError(
            f"unknown bbox_order={bbox_order!r}；支持 {BBOX_ORDERS}"
        )
    out: list[dict] = []
    for s in specs:
        params = s.make_parameters(bbox_order) if s.make_parameters else s.parameters
        out.append({
            "type": "function",
            "function": {
                "name": s.name,
                "description": s.description,
                "parameters": params,
            },
        })
    return out
