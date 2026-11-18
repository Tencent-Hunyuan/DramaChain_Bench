# agents/tools —— 评测用的全部工具，import 即注册。
#   底层感知/图像工具：video_tools / zoom_in / draw_bbox / count_marker / enhance
#   取证编排：routing(维度→工具路由+真实信号) / media(下载/抽帧/cv2 指标)
#   perception.py：感知模型封装（torch 系有 CUDA 时用 GPU、否则 CPU；惰加载 + 容错降级），由 routing 按文件路径加载
#     ——不能用包 import，否则会经 agents/__init__ 绕回 master 形成循环。
from . import video_tools, zoom_in, draw_bbox, count_marker, enhance  # noqa: F401  import 即注册
from .registry import TOOL_REGISTRY, ToolContext, ToolResult, get_tools     # noqa: F401
from .routing import route_tools, run_tool, warmup_perception, base_video_context  # noqa: F401
from .media import prepare_sample_media, release_sample_media, MediaCtx     # noqa: F401

__all__ = ["TOOL_REGISTRY", "ToolContext", "ToolResult", "get_tools",
           "route_tools", "run_tool", "warmup_perception", "base_video_context",
           "prepare_sample_media", "release_sample_media", "MediaCtx"]
