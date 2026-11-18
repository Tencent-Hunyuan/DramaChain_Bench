"""判官可自主调用的 agent 工具包（维度上用 `agent_tools` 声明，见 judges.agentic 的 judge_agentic）。

与「取证工具」的区别：取证工具由 tools.routing 按 method 关键词自动跑一遍、结果作为证据注入
prompt；这里的 agent 工具是**交给 VLM 自己决定何时调、调哪个**的，多轮循环里边看边判。

为什么把清单声明在维度上（而不是散在各 pipeline 的 Python 常量里）：
本项目的维度本身就是声明式的（rubric / guide / method / route_exclude 都是维度键），
工具清单挨着 rubric 放，schema diff 里一眼可见、新增维度不必改判官代码。

────────────────────────────────────────────────────────────────────────
⚠ 画质红线：增强类工具（sharpen / super_resolution / enhance_contrast）会**改变像素**，
把它们给「以画质本身为判据」的维度（I-A1 技术质量）等于让判官拿处理后的图评原图清晰度。
增强类只适合评图文一致性这类不看画质的判据，画质维度必须区别对待。
故这里把工具分成两档，`_PIXEL_SAFE` 只做标注/裁剪、不改像素，任何画质相关维度只能用它。
────────────────────────────────────────────────────────────────────────
"""
from typing import Any, Dict, List, Sequence

ZOOM = "image_zoom_in_tool_reason"
BBOX = "image_draw_bbox_tool_reason"
COUNT = "image_count_marker"
SHARPEN = "image_sharpen"
SUPER_RES = "image_super_resolution"
CONTRAST = "image_enhance_contrast"
# 视频侧：先在时间轴上取素材，再交给上面那批图像工具细看
V_FRAME = "video_extract_frame"           # 指定秒抽一帧 → 返回 img_idx，可被 ZOOM/BBOX 引用
V_PROBE = "video_probe"                   # 时长/帧率/分辨率/音轨，定位时间点前先摸清时间轴
V_SCENES = "video_detect_scenes"          # 场景切分（转场/切镜位置）
V_OCR = "video_ocr_frame"                 # 指定时刻做 OCR（文字稳定类维度）
V_ASR = "video_asr_segment"               # 指定时间段转写台词
V_DNSMOS = "video_dnsmos"                 # 无参考语音音质打分
V_AUDIO_EV = "video_detect_audio_events"  # 音频事件检测（有无脚步/关门/配乐）
V_CLIP_AUDIO = "video_extract_clip_audio"  # 切出音频片段
V_SUBS = "video_extract_subtitles"        # 取内嵌字幕轨

# 不改动像素、只裁剪/标注 —— 任何维度都可安全使用
_PIXEL_SAFE = frozenset({ZOOM, BBOX, COUNT})
# 改动像素 —— 仅限「不以画质为判据」的维度。
_PIXEL_ALTERING = frozenset({SHARPEN, SUPER_RES, CONTRAST})
# 需要本机 ffmpeg/ffprobe 的视频工具：缺了抽帧/切音频/OCR/ASR 全都跑不了，
# 运行时不具备就从清单里摘掉，免得判官白花一轮去调一个必然失败的工具。
_FFMPEG_GATED = frozenset({V_FRAME, V_PROBE, V_SCENES, V_OCR, V_ASR, V_DNSMOS,
                           V_AUDIO_EV, V_CLIP_AUDIO, V_SUBS})

TOOLSETS: Dict[str, List[str]] = {
    # 只放大看细节（等价于旧的 agentic_zoom: True）
    "zoom": [ZOOM],
    # 放大 + 画框：把「我看的是这里」落进证据，前端可视化也能直接用
    "detail": [ZOOM, BBOX],
    # 计数类：打点编号复核数量，补 sam_count 只认 COCO 闭集的短板
    "count": [ZOOM, BBOX, COUNT],
    # 小特征比对（痣/配饰）：放大后仍糊时允许锐化与超分 —— 不可用于画质维度
    "fine": [ZOOM, BBOX, SHARPEN, SUPER_RES],
    # 场景陈设比对：逐件核对少不了数件数
    "scene": [ZOOM, BBOX, COUNT],
    # 暗场景陈设比对：再加提对比度 —— 不可用于画质维度
    "lowlight": [ZOOM, BBOX, COUNT, CONTRAST],

    # ── 视频/成片：被评对象是视频，随附媒体里没有可直接放大的静态图。
    # 判官必须先用 video_extract_frame 在某个时刻抽一帧（返回 img_idx），才能接上 ZOOM/BBOX
    # 细看——这条「抽帧 → 放大」的链是视频侧所有视觉核查的入口，故每个视频工具包都含它。
    # video_probe 一并给：定位时间点之前得先知道时长/帧率，否则模型只能瞎猜秒数。
    "v_frame": [V_PROBE, V_FRAME, ZOOM, BBOX],
    # 计数类（数人/数物）：同图阶段，打点编号比目测可靠
    "v_count": [V_PROBE, V_FRAME, ZOOM, BBOX, COUNT],
    # 文字类（V-C6 / MV-C6）：逐时刻 OCR 比肉眼认字稳，且能比对同一文字元素跨时刻是否改字
    "v_text": [V_PROBE, V_FRAME, V_OCR, ZOOM, BBOX],
    # 剪辑节奏类（O-C2）：转场位置交给场景切分，不靠目测数切点
    "v_cut": [V_PROBE, V_FRAME, V_SCENES, ZOOM, BBOX],
    # 语音类（V-E1 / MV-E1）：转写台词核对念错漏字 + 无参考音质分；抽帧用于对口型
    "v_speech": [V_PROBE, V_ASR, V_DNSMOS, V_CLIP_AUDIO, V_SUBS, V_FRAME, ZOOM],
    # 声画同步（V-E2）：要同时拿到某时刻的画面（口型）与该时段的音频
    "v_sync": [V_PROBE, V_FRAME, V_CLIP_AUDIO, V_ASR, ZOOM],
    # 音效配乐（V-E3 / MV-E3）：音频事件检测判「该有的声音有没有」
    "v_audio": [V_PROBE, V_AUDIO_EV, V_CLIP_AUDIO, V_FRAME],
}


def resolve_agent_tools(dim: Dict[str, Any]) -> List[str]:
    """维度 → 判官可用的 agent 工具名列表；未声明返回 []（即不走多轮 agentic 判分）。

    支持三种写法，按优先级：
      "agent_tools": ["image_zoom_in_tool_reason", ...]   显式清单
      "agent_tools": "count"                             引用 TOOLSETS 预设
      "agentic_zoom": True                               旧写法，等价于 ["zoom"]
    """
    spec = dim.get("agent_tools")
    if spec is None:
        return list(TOOLSETS["zoom"]) if dim.get("agentic_zoom") else []
    names = list(TOOLSETS[spec]) if isinstance(spec, str) else list(spec)
    return _guard_runtime(_guard_pixel_safe(dim, names))


def _guard_pixel_safe(dim: Dict[str, Any], names: Sequence[str]) -> List[str]:
    """画质维度强制剔除改像素的工具——配错了也不会污染判分，只在日志里提示。

    判据用维度显式声明的 `pixel_sensitive`，而不是猜维度名：画质相关维度（I-A1 技术质量）
    自己标一次，比在这里维护一份维度名黑名单可靠。
    """
    if not dim.get("pixel_sensitive"):
        return list(names)
    kept = [n for n in names if n not in _PIXEL_ALTERING]
    dropped = [n for n in names if n in _PIXEL_ALTERING]
    if dropped:
        import logging
        logging.getLogger(__name__).warning(
            "维度 %s 标了 pixel_sensitive，已剔除会改像素的 agent 工具 %s"
            "（否则判官会拿处理后的图评原图画质）", dim.get("k"), dropped)
    return kept


def _ffmpeg_available() -> bool:
    """本机有没有 ffmpeg/ffprobe（视频侧工具的硬依赖）。结果缓存，避免每维都探一次。"""
    global _FFMPEG_OK
    if _FFMPEG_OK is None:
        try:
            from dramachain.agents.tools.video_tools import _resolve_media_bin
            _FFMPEG_OK = bool(_resolve_media_bin("ffmpeg", "DRAMACHAIN_FFMPEG")
                              and _resolve_media_bin("ffprobe", "DRAMACHAIN_FFPROBE"))
        except Exception:                        # noqa: BLE001  单独用 schema / 依赖缺失
            _FFMPEG_OK = False
    return _FFMPEG_OK


_FFMPEG_OK: "bool | None" = None


def _guard_runtime(names: Sequence[str]) -> List[str]:
    """摘掉本机运行时不具备的工具，免得判官白花一轮去调一个必然失败的工具。

    video_* 要 ffmpeg/ffprobe；缺则视频侧只剩图像工具，而视频维度本就没有静态图可放大，
    等于回到纯 VLM 判分（这是可接受的降级，但必须留痕，否则会误以为工具在起作用）。
    """
    if any(n in _FFMPEG_GATED for n in names) and not _ffmpeg_available():
        import logging
        logging.getLogger(__name__).info(
            "已从 agent 工具清单摘掉视频工具 %s（本机无 ffmpeg/ffprobe）——判官退回纯 VLM 观看",
            [n for n in names if n in _FFMPEG_GATED])
        names = [n for n in names if n not in _FFMPEG_GATED]
    return list(names)
