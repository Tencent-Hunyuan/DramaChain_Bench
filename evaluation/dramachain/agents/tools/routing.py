"""取证工具：按维度 method 路由，对真实媒体计算真实信号。

有媒体时：
  - 感知小模型（agents/tools/perception.py）：YOLO26 / DINOv3 / ArcFace / DOVER / DOVER++ / SAM2.1 /
    CSD / DNSMOS / Resemblyzer（YOLO26/SAM2.1 需自行安装 ultralytics，DINOv3 需 download.sh --with-dinov3）
  - cv2 / imagehash：清晰度 / 运动 / 雷同度；OCR / ASR：rapidocr / faster-whisper
无媒体时（文本阶段 / 无 URL / 下载失败）：确定性 stub（标注 source），保证可运行。

原则：**不写"模型失败就切劣质代理"的兜底**——模型加载 / 推理 / 依赖 / 输入有问题一律
抛异常暴露。仅 causal_window / event_align 等"本就无专用模型、按 tier 设计交 VLM 判"的语义维度
返回 available=False。
"""
from __future__ import annotations

import difflib
import hashlib
import json
import os
import re
import threading
from typing import Any, Dict, List, Optional, Tuple

# ------------------------------------------------ V-E1 台词准确性：ASR 转写 vs 目标台词
# 目标台词嵌在分镜 prompt 的引号内（`说：“…”` / `says: "…"` / `'…'`），统一抽取引号内文本。
_QUOTE_RE = re.compile(
    r'“([^”\n]{1,150})”'          # 中文双引号
    r'|「([^」\n]{1,150})」'
    r'|『([^』\n]{1,150})』'
    r'|"([^"\n]{1,150})"'          # 直双引号
    r"|‘([^’\n]{1,150})’"          # 中文单引号
    r"|'([^'\n]{2,150})'"          # 直单引号（≥2 字，避开英文缩写 it's 等）
)
# 归一化：去标点/空白只留可比字符（中日韩 + 字母数字），CER 用
_CER_STRIP_RE = re.compile(r"[^0-9A-Za-z\u4e00-\u9fff\u3040-\u30ff]+")
# WER 归一化：去标点保留空白（分词），仅对有空格的语种有意义
_WER_PUNCT_RE = re.compile(r"[，。！？、；：“”‘’\"'()（）\[\]【】…—\-~·,.!?;:]+")


def _extract_target_dialogue(text: str) -> str:
    """从分镜 prompt 抽取引号内台词（对白基本都在引号内，旁白/描写在引号外）。"""
    if not text:
        return ""
    quotes = []
    for m in _QUOTE_RE.finditer(text):
        q = next((g for g in m.groups() if g), "").strip()
        if len(q) >= 2:
            quotes.append(q)
    return " ".join(quotes)


def _levenshtein(a: List[Any], b: List[Any]) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (0 if ca == cb else 1)))
        prev = cur
    return prev[-1]


def _cer(ref: str, hyp: str):
    """字符错误率（中文主用）：编辑距离 / 参考字符数。ref 为空返回 None。"""
    r = _CER_STRIP_RE.sub("", ref or "")
    h = _CER_STRIP_RE.sub("", hyp or "")
    if not r:
        return None
    return round(_levenshtein(list(r), list(h)) / len(r), 4)


def _wer(ref: str, hyp: str):
    """词错误率：仅当参考有词边界(≥2 空白分词)时计算；纯中文无词边界返回 None。"""
    rt = _WER_PUNCT_RE.sub(" ", ref or "").split()
    ht = _WER_PUNCT_RE.sub(" ", hyp or "").split()
    if len(rt) < 2:
        return None
    return round(_levenshtein(rt, ht) / len(rt), 4)

# ---- 真实感知模型后端（agents/tools/perception.py）：惰加载；加载/推理失败直接抛错，不做兜底 ----
_PERC: Any = None


def _perc():
    """按文件路径加载 perception 模块（避开 agents 包 __init__ 循环依赖）。导入失败直接抛错。"""
    global _PERC
    if _PERC is None:
        import importlib.util
        # 同目录兄弟文件；仍按文件路径加载而非 `from .perception import`——后者会触发
        # agents/__init__ → master → .tools → routing 的循环。
        p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "perception.py")
        spec = importlib.util.spec_from_file_location("dramachain_perception", p)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _PERC = mod
    return _PERC

# ----------------------------------------------------- method 关键词 → 工具路由
_METHOD_ROUTE = [
    ("SAM", "sam_count"), ("计数", "sam_count"), ("目标检测", "sam_count"),
    ("OCR", "ocr_track"),
    ("因果", "causal_window"), ("时间窗", "causal_window"),
    ("越轴", "axis_check"), ("朝向", "axis_check"),
    # 物理规律遵循（V-D3）：VideoPhy-2-AutoEval 判物理常识 PC(1~5) → 供 VLM 结合画面判分
    ("VideoPhy", "videophy"),
    # 分镜叙事流畅度（S-C1）：硬切/衔接断裂/镜内顺序/OS 错位 → 文本取证。
    # 必须排在 event_align 之前：event_align 的 order_consistency 衡量分镜 vs 剧本的宏观事件序，
    # 而该维度关注的是镜内对白/动作顺序颠倒，两者口径不同，拿来判会误判「事件顺序混乱」。
    ("叙事流畅", "narrative_flow_audit"), ("转场铺垫", "narrative_flow_audit"),
    ("衔接断裂", "narrative_flow_audit"),
    ("事件清单", "event_align"), ("剧情节点", "event_align"), ("覆盖率", "event_align"),
    ("事件序", "event_align"), ("Kendall", "event_align"),
    ("对白", "dialogue_align"), ("台词", "dialogue_align"), ("WER", "dialogue_align"),
    # 分镜拍摄节奏（S-C2）：单镜动作动词数/时长分布 → 文本取证
    ("动作动词", "shot_stats"), ("单镜动作", "shot_stats"), ("拍摄节奏", "shot_stats"),
    # 分镜情绪表达（S-C3）：逐情绪节点抽视听八通道外化设计 → 文本取证
    ("情绪外化", "emotion_beats"), ("情绪节点", "emotion_beats"),
    # 分镜补充适度性（S-B2）：多余细节 + 跨场景转场衔接 + 关键补充缺口 → 文本取证
    ("多余细节", "supplement_audit"), ("转场衔接", "supplement_audit"),
    ("补充适度性", "supplement_audit"),
    # 技术画质（DOVER 技术分 / cv2 清晰度与帧差运动）→ quality_metric（I-A1/V-A1/V-D*/V-F2）
    ("DOVER", "quality_metric"), ("帧差", "quality_metric"), ("VMBench", "quality_metric"),
    ("VBench", "quality_metric"), ("画质", "quality_metric"),
    ("运镜", "quality_metric"), ("机位", "quality_metric"),
    # 美学质量（LAION-Aes / 美学回归 → DOVER 美学分）→ aesthetic_metric（I-A2/V-A2）
    # 与 quality_metric 分开：I-A1 技术质量 走 quality_metric，I-A2 美学风格 走 aesthetic_metric
    ("LAION", "aesthetic_metric"), ("美学", "aesthetic_metric"),
    ("ArtiMuse", "aesthetic_metric"), ("妙析", "aesthetic_metric"),
    # 身份/角色一致：ArcFace/DINO/身份相似度/gap-decay（MV-C1 等以“身份相似度”命名）
    ("ArcFace", "identity_sim"), ("CIDS", "identity_sim"),
    ("身份", "identity_sim"), ("角色", "identity_sim"), ("gap-decay", "identity_sim"),
    ("服装", "identity_sim"),
    # 场景/背景/道具一致：场景库 CLIP/DINO 嵌入（V-C2 / MV-C2 / I-D3 / MI-D3）
    ("场景库", "scene_consistency"), ("Location Con", "scene_consistency"),
    ("场景类型", "scene_consistency"), ("空间结构", "scene_consistency"),
    ("场景跨", "scene_consistency"),
    ("CSD", "style_csd"), ("ViCLIP", "style_csd"), ("画风", "style_csd"),
    # 人体/手部结构（I-E1）与构图砍头（V-F1）；姿态跨镜比对（V-C4 动作一致）
    ("关键点", "body_structure"), ("人体", "body_structure"), ("手部", "body_structure"),
    ("姿态", "body_structure"),
    ("砍头", "framing_check"), ("主体框", "framing_check"), ("景别", "framing_check"),
    ("构图", "framing_check"),
    # 帧图遵循（V-B3）：SSIM/LPIPS/DINO + bbox
    ("SSIM", "frame_follow"), ("LPIPS", "frame_follow"), ("给定帧", "frame_follow"),
    # 声画/语音
    ("SyncNet", "syncnet"), ("Sync-C", "syncnet"), ("LatentSync", "syncnet"),
    ("ASR", "asr_wer"), ("DNSMOS", "asr_wer"), ("声纹", "asr_wer"), ("Audiobox", "asr_wer"),
    ("音质", "asr_wer"),
    # 音频事件/音效配乐（V-E3 / MV-E3）
    ("音频事件", "audio_events"), ("音效", "audio_events"), ("配乐", "audio_events"),
    ("音乐情绪", "audio_events"), ("音频跨", "audio_events"),
    # 画面雷同/复制
    ("CPR", "copypaste_var"), ("ACP-Var", "copypaste_var"), ("相似度过高", "copypaste_var"),
    ("雷同", "copypaste_var"),
    # 注：镜头硬切/剪辑节奏（cut_detect: n_cuts/cut_rate/asl/cut_times）不按维度路由——
    # 它由 base_video_context 在【所有子维度评分之前】统一算一次，并作为全局基础信息注入到每个
    # 视频/成片维度的 prompt（见 judges.agentic._base_context_lines）。这样避免在每个子维度重复调用。
]

_TOOL_DESC = {
    "sam_count": "目标检测/分割计数（YOLO26n + SAM2.1，缺权重回退 YOLOv8n/MobileSAM；需自行安装 ultralytics；失败抛错）",
    "ocr_track": "文字稳定（RapidOCR 突发式密集抽帧 + bbox 区域匹配，逐持久文字区判乱码/形变/闪烁）",
    "causal_window": "时间窗事件帧序（无专用模型，按 tier 交 VLM 判因果）",
    "axis_check": "主体朝向/越轴（YOLO26n-pose，需自行安装 ultralytics；失败抛错）",
    "videophy": "物理常识评测（VideoPhy-2-AutoEval 7B 视频语言模型，判生成视频物理合理性 PC 1~5；本地独立 venv 子进程，未配置回退 VLM）",
    "event_align": "剧本事件覆盖/叙事顺序（分镜=LLM 文本取证；视频=ASR/VLM）",
    "dialogue_align": "对白保真（分镜=LLM 剧本↔分镜对白对齐；视频=ASR vs 剧本）",
    "shot_stats": "拍摄节奏（分镜=LLM 逐镜动作密度/切分统计）",
    "emotion_beats": "情绪外化捕捉（分镜=LLM 逐情绪节点抽【听】台词/语气/内心独白/音效 与"
                     "【视】动作/神态/镜头/光影 八通道外化设计，并标出仅靠台词直说、用力过猛、情绪被削弱的节点）",
    "supplement_audit": "补充适度性（分镜=LLM 抽多余细节六类[重复外貌/无依据运镜术语/过细描写/臆造等] + "
                        "跨场景转场衔接要素是否补 + 站位/动线/表演等关键补充缺口）",
    "narrative_flow_audit": "叙事流畅度（分镜=LLM 抽跨场景硬切 + 段落内衔接断裂[插入镜头打断/漏铺垫物料/"
                            "转折过快] + 镜内对白动作顺序颠倒 + OS画外音错位 + 单镜景别混写 + 伏笔泄底 + "
                            "无效描写；按 S-C1 的七类问题形态抽取）",
    "quality_metric": "技术画质（cv2 清晰度/亮度/帧差运动 + DOVER/DOVER++ 技术分（仅视频）；失败抛错）",
    "aesthetic_metric": "美学质量（DOVER/DOVER++ 美学分，仅视频；图片无逐图美学模型，交 VLM 判）",
    "identity_sim": "角色/身份一致（人脸主干 ArcFace 质量门控+平均连接聚类 + Re-ID/OSNet 体态补面(缺则 DINOv3，需自行下载) + VLM/Qwen 代表裁剪仲裁纠正误并/误拆；一致性仅在同一角色内算；失败抛错）",
    "scene_consistency": "场景/背景/道具一致（DreamSim 感知相似度，同场景分组后跨帧/跨shot 比对；失败抛错）",
    "style_csd": "风格一致（CSD ViT-L；失败抛错）",
    "body_structure": "人体结构合理性（YOLO26n-pose 关键点完整/对称/越界，需自行安装 ultralytics；失败抛错）",
    "framing_check": "构图/砍头检测（YOLO26n-pose 关键点判砍头 + 主体框贴边，需自行安装 ultralytics；失败抛错）",
    "frame_follow": "帧图遵循（SSIM + DINOv3 vs 给定参考帧，DINOv3 需自行下载；失败抛错）",
    "syncnet": "声画同步（SyncNet/LatentSync 专家模型唇音对齐 → Sync-C/Sync-D；失败抛错）",
    "asr_wer": "语音转写+音质+声纹（faster-whisper large-v3 → WER/CER + DNSMOS + Resemblyzer 跨镜声纹聚合；失败抛错）",
    "audio_events": "音频事件/音效配乐检测（PANNs CNN14）",
    "copypaste_var": "反贴图/复制粘贴（phash 帧雷同率 + 运动幅度；有参考图时附加 ACP-Var 姿态多样性 vs 参考图）",
    "cut_detect": "镜头硬切/剪辑节奏（cv2 颜色+灰度双通道差异 + 自适应峰值判硬切 → n_cuts/cut_rate(每分钟切镜)/asl(平均镜头时长)/cut_times；作动态+运镜客观信号；无视频交 VLM）",
}


def route_tools(dim: Dict[str, Any]) -> List[str]:
    # 显式声明纯 VLM 判分的维度（no_tool=True）直接短路，不走任何取证工具。
    if dim.get("no_tool"):
        return ["vlm_judge"]
    method = dim.get("method", "")
    picked: List[str] = []
    for kw, tool in _METHOD_ROUTE:
        if kw in method and tool not in picked:
            picked.append(tool)
    # 显式排除：某维度 method 关键词会误命中某工具（如 MV-C4「估机位」误中 quality_metric 的
    # 「机位」关键词），可用 route_exclude=[...] 精准剔除，避免改动 method 文案或全局关键词表。
    exclude = set(dim.get("route_exclude") or ())
    if exclude:
        picked = [t for t in picked if t not in exclude]
    return picked or ["vlm_judge"]


# 会加载 torch/torchvision 系重型库的取证工具：首次并发 import torchvision 有竞态，
# 需在并行 fan-out 前先串行预热（见 perception.warmup）。纯文本/OCR/音频子进程工具不涉及。
_TORCH_TOOLS = {
    "quality_metric", "aesthetic_metric", "identity_sim", "scene_consistency", "style_csd",
    "body_structure", "framing_check", "frame_follow", "sam_count",
    "axis_check", "syncnet", "asr_wer",
}


def warmup_perception(tools: List[str] | None = None) -> Dict[str, Any]:
    """并行 fan-out 前串行预热 perception 重型库一次（幂等）。

    仅当 tools 含 torch/torchvision 系工具时才预热（纯文本/OCR/音频子进程工具无需）；
    tools=None → 无条件预热。经 _perc() 走与取证同一个 perception 模块实例，共享缓存与锁。
    """
    if tools is not None and not (_TORCH_TOOLS & set(tools)):
        return {"warmed": False, "reason": "no torch tools"}
    return _perc().warmup()


# ----------------------------------------------------- 多 GPU 分摊（转发到 perception 模块实例）
def gpu_count() -> int:
    """可用 GPU 数（>1 才做多卡轮询）。经 _perc() 与取证共享同一模块实例。"""
    try:
        return int(_perc().gpu_count())
    except Exception:
        return 0


def pick_device() -> str | None:
    """为一个维度轮询分配一张 GPU（'cuda:N'）；不可多卡时返回 None。"""
    try:
        return _perc().pick_device()
    except Exception:
        return None


def set_ctx_device(dev: str | None) -> None:
    """把当前上下文（asyncio 任务 / 线程）的取证设备设为 dev；经 to_thread 传播到工作线程。"""
    try:
        _perc().set_ctx_device(dev)
    except Exception:
        pass


# ----------------------------------------------------- 确定性 stub（无媒体回退）
def _h(*p: str) -> int:
    return int(hashlib.sha256("::".join(p).encode()).hexdigest(), 16)


def _stub(name: str, sample, dim) -> Dict[str, Any]:
    h = _h(sample.prompt_id, dim["k"], name)
    base = {"source": "stub(no-media)", "available": False,
            "reason": "无可处理媒体（文本阶段/无URL/下载失败），已回退确定性占位"}
    extra = {
        "quality_metric": {"sharpness_laplacian": round(40 + h % 120, 1)},
        "aesthetic_metric": {"dover_aesthetic": round((h % 40 - 20) / 1000.0, 3)},
        "ocr_track": {"max_edit_distance": round((h % 5) * 0.05, 3)},
        "asr_wer": {"transcript": "(stub)"},
        "identity_sim": {"identity_proxy": round(0.6 + (h % 35) / 100.0, 3)},
        "scene_consistency": {"scene_proxy": round(0.6 + (h % 35) / 100.0, 3)},
        "style_csd": {"style_hist_corr": round(0.65 + (h % 30) / 100.0, 3)},
        "copypaste_var": {"frame_dup_ratio": round((h % 30) / 100.0, 3)},
        "body_structure": {"structure_anomaly_ratio": round((h % 20) / 100.0, 3)},
        "framing_check": {"subject_top_cut_ratio": round((h % 15) / 100.0, 3)},
        "frame_follow": {"dino_to_ref_mean": round(0.6 + (h % 30) / 100.0, 3)},
        "audio_events": {"audio_events": []},
    }.get(name, {})
    return {**base, **extra}


# ----------------------------------------------------- 真实实现（有媒体）
def _frame_ts(media) -> List[float]:
    return [f["t"] for f in media.frames]


def _frame_bgr(media) -> List[Any]:
    return [f["_bgr"] for f in (media.frames or []) if f.get("_bgr") is not None]


def _frame_shot_ids(media) -> Optional[List[Any]]:
    """与 _frame_bgr 一一对齐的 shot_id 列表（跨镜样本用于按分镜分组）。

    帧缺 shot_id 时用 frame_index 兜底成唯一键（当作独立分镜）；若全部帧都无 shot_id
    （单片/无分镜信息）则返回 None，上层退回帧粒度分组。
    """
    ids: List[Any] = []
    has_shot = False
    for f in (media.frames or []):
        if f.get("_bgr") is None:
            continue
        sid = f.get("shot_id")
        if sid is not None:
            has_shot = True
        ids.append(sid if sid is not None else f"_f{f.get('frame_index')}")
    return ids if has_shot else None


def _frame_cut_shots(media) -> Optional[List[int]]:
    """与 _frame_bgr 一一对齐的【镜头段号】：拿 cut_detect 的硬切时刻切抽帧时间轴。

    单片视频内部也常有硬切；一致性工具若只知道"这些帧来自同一个视频"，跨机位的帧会被当作
    本该长得一样的帧比对，切镜越多相似度越低。有了段号，工具就能把"同机位内飘了"和"换了机位"分开报。

    只对单片视频适用：跨镜样本各 shot 本就是独立视频，边界由 _frame_shot_ids 表达。
    cut_detect 有记忆化缓存（同一视频只扫一次），此处不额外增加开销。失败 → None（不分段）。
    """
    vp = getattr(media, "video_path", None)
    if not vp:
        return None
    ts = [f.get("t") for f in (media.frames or []) if f.get("_bgr") is not None]
    if len(ts) < 2:
        return None
    try:
        cd = _perc().cut_detect(vp, duration_sec=float(getattr(media, "duration", 0) or 0))
        return _perc().frame_shot_segments(cd.get("cut_times") or [], ts)
    except Exception:
        return None


# ---- 文字稳定（V-C6 / MV-C6）：突发式密集抽帧 + bbox 区域匹配，逐区判乱码/形变/闪烁 ----
def _ocr_bursts_for(dur: float, n_anchors: int = 4, burst: int = 3, dt: float = 0.12) -> List[List[float]]:
    """在时长 dur 内均匀取 n_anchors 个锚点，每锚点连抽 burst 帧、帧间 dt 秒 → 突发帧组。

    动机：同一 burst 内帧间隔仅 ~dt 秒，持久文字（招牌/工牌/横幅/水印）本应完全一致，
    故 burst 内任何变化都是真实乱码/形变/闪烁；而合法的换镜/换字幕（秒级）不会落在同一
    burst 内被误判。返回 [[t00,t01,t02],[t10,...],...]。
    """
    dur = float(dur or 0)
    if dur <= 0:
        dur = float(n_anchors)
    anchors = [dur * (i + 1) / (n_anchors + 1) for i in range(n_anchors)]  # 均匀内点，避开首尾黑帧
    bursts: List[List[float]] = []
    for a in anchors:
        grp = [round(max(0.0, min(dur, a + k * dt)), 2) for k in range(burst)]
        bursts.append(grp)
    return bursts


def _poly_rect(poly) -> tuple:
    """4 点 polygon → 轴对齐外接矩形 (x0,y0,x1,y1)。"""
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    return (min(xs), min(ys), max(xs), max(ys))


def _rect_iou(a: tuple, b: tuple) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def _text_ed(a: str, b: str) -> float:
    """归一化文本编辑距离 0~1（1=完全不同）。"""
    return 1.0 - difflib.SequenceMatcher(None, a, b).ratio()


def _img_paths(media) -> List[str]:
    return list(getattr(media, "image_paths", None) or [])


def _ref_img_paths(media) -> List[str]:
    return list(getattr(media, "ref_image_paths", None) or [])


def _ref_grid(sample) -> Optional[Tuple[int, int]]:
    """参考图宫格布局：meta_info.grid_rows/grid_cols 优先；否则 grid2v 范式默认 2×2；其余 None。
    frame_follow 会逐张判断是否真为宫格再拆，人物/场景设定卡不会被误拆。"""
    mi = sample.meta_info or {}
    r, c = mi.get("grid_rows"), mi.get("grid_cols")
    if r and c:
        return (int(r), int(c))
    if getattr(sample, "paradigm", None) == "grid2v":
        return (2, 2)
    return None


def _grid_cells_bgr(sample, media) -> List[Any]:
    """grid2v 宫格图 → 各子格（BGR ndarray，与 _frame_bgr 同约定）。不适用时返回 []。

    schema/image.py 的 I-D 段明确写了「宫格图(grid2v)虽为一张合成图，但内部含多格，需评宫格内
    跨图一致」；若取证侧只看到那一张合成图，style/identity/scene 都会按「单图且无参考」降级交 VLM。
    拆成子格后「跨图」才真的有多张图可比。

    只在「恰好一张生成图 + 该图真的是宫格」时拆：人物/场景设定卡无中缝，_looks_like_grid 不会
    误判（与 frame_follow 的宫格参考图拆分同一套判据）。
    """
    grid = _ref_grid(sample)
    if not grid or grid[0] * grid[1] <= 1:
        return []
    imgs = _img_paths(media)
    if len(imgs) != 1:
        return []
    try:
        P = _perc()
        rgb = P._to_rgb_np(imgs[0])
        if not P._looks_like_grid(rgb, *grid):
            return []
        # _grid_split 产出 RGB，而下游 _to_rgb_np 会把任何 3 通道数组当 BGR 再翻一次通道；
        # 这里翻回 BGR 以维持与 _frame_bgr 相同的约定，否则嵌入全算在错误色彩上。
        return [c[:, :, ::-1].copy() for c in P._grid_split(rgb, *grid) if c.size]
    except Exception:            # 拆格是增强手段，失败就退回原来的单图口径
        return []


def _strip_none(d: Dict[str, Any]) -> Dict[str, Any]:
    """去掉值为 None 的不适用指标项，避免以 null 误导判分（保留 available/source/reason）。"""
    keep = {"available", "source", "reason"}
    return {k: v for k, v in d.items() if v is not None or k in keep}


# ---- 工具可视化：把工具分析的帧/图（检测族叠加检测框）编码成内联预览 ------------------
# 供评测记录里的 API 调用记录展示；检测族工具的框/点能直观解释分数。
_VIZ_ANNOTATED = {"sam_count", "framing_check", "body_structure", "axis_check",
                  "identity_sim", "scene_consistency", "style_csd", "syncnet"}
# 场景分组类一致性工具：可视化帧需对齐到「工具实际分析的帧」（跨镜每 shot 一代表帧），
# 并按工具产出的 scene_groups 同组同色，而非展示全部抽帧、独立重新分组。
_SCENE_GROUPED = {"scene_consistency", "style_csd"}


def _encode_bgr_data_uri(bgr, max_w: int = 460, quality: int = 62) -> Optional[str]:
    """BGR ndarray → 缩放后的 jpeg data URI（前端 <img> 可直接内联展示）。失败→None。"""
    import base64

    import cv2
    if bgr is None:
        return None
    h, w = bgr.shape[:2]
    if w > max_w:
        bgr = cv2.resize(bgr, (max_w, max(1, int(h * max_w / w))))
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        return None
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def _consistency_viz_frames(vf_all: List[Dict[str, Any]],
                            tool_output: Optional[Dict[str, Any]]
                            ) -> Tuple[List[Dict[str, Any]], List[str], Optional[List[List[int]]]]:
    """把 scene/style 一致性工具的可视化帧对齐到【工具实际分析的帧】。

    与 perception._frames_for_consistency 口径一致：跨镜每 shot 取中间帧（覆盖所有 shot，
    ≤_MAX_SHOTS）、单镜取前 _MAX_FRAMES 帧；据 tool_output.scene_groups 给出与所选帧对齐的
    0-based 分组（同组同色边框），避免可视化展示数十张全量抽帧、且独立重新分组与判分不一致。
    """
    from .perception import _MAX_FRAMES, _MAX_SHOTS
    sids = [f.get("shot_id") for f in vf_all]
    distinct = {s for s in sids if s is not None}
    caps: List[str] = []
    if len(distinct) >= 2:                                    # 跨镜：每 shot 一代表帧
        order: List[Any] = []
        by_shot: Dict[Any, List[int]] = {}
        for i, sid in enumerate(sids):
            if sid is None:
                continue
            by_shot.setdefault(sid, []).append(i)
            if sid not in order:
                order.append(sid)
        if len(order) > _MAX_SHOTS:
            picked = [order[round(k * (len(order) - 1) / (_MAX_SHOTS - 1))] for k in range(_MAX_SHOTS)]
            seen: set = set()
            order = [s for s in picked if not (s in seen or seen.add(s))]
        sel: List[int] = []
        for pos, sid in enumerate(order, 1):                 # 展示层从 shot1 起编号（数据 shot_id 仍 0 基）
            idxs = by_shot[sid]
            mid = idxs[len(idxs) // 2]
            sel.append(mid)
            t = vf_all[mid].get("t")
            caps.append(f"shot{pos}" + (f" t={round(float(t), 2)}s" if t is not None else ""))
    else:                                                    # 单镜：前 _MAX_FRAMES 帧
        sel = list(range(min(len(vf_all), _MAX_FRAMES)))
        for i in sel:
            t = vf_all[i].get("t")
            caps.append(f"t={round(float(t), 2)}s" if t is not None else "frame")
    vf = [vf_all[i] for i in sel]
    groups0: Optional[List[List[int]]] = None
    sg = (tool_output or {}).get("scene_groups")             # 1-based，顺序与工具所选帧一致
    if sg:
        groups0 = []
        for g in sg:
            gg = [int(j) - 1 for j in g if isinstance(j, int) and 1 <= int(j) <= len(vf)]
            if gg:
                groups0.append(gg)
    return vf, caps, groups0


def build_tool_visual(tool: str, media, max_items: Optional[int] = None, max_w: int = 640,
                      quality: int = 72, annotated_only: bool = False,
                      tool_output: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """构造工具可视化：视频→抽取的分析帧(带时间戳)，图像→输入图；检测族工具叠加检测框。

    - max_items=None：展示工具实际分析的全部帧/图（不截断）；给正整数则只取前 N。
    - annotated_only=True（评测记录用）：仅对检测族工具（框/点能解释分数）产出，控制体积；
      非检测类工具返回 None，避免逐维逐帧重复内联图撑大 job 记录。
    - tool_output：工具本次产出（含 scene_groups 等），用于让可视化与实际判分口径对齐。
    - best-effort：任何异常/无媒体一律返回 None，绝不影响工具结果本身。
    """
    try:
        import cv2
        annotated = tool in _VIZ_ANNOTATED
        if annotated_only and not annotated:
            return None
        frames = getattr(media, "frames", None) or []
        image_paths = _img_paths(media)
        scene_groups0: Optional[List[List[int]]] = None
        if frames:
            kind = "video"
            vf_all = [f for f in frames if f.get("_bgr") is not None]
            if tool in _SCENE_GROUPED:                        # 对齐工具实际分析帧（跨镜=每 shot 一帧）
                vf, caps, scene_groups0 = _consistency_viz_frames(vf_all, tool_output)
            else:
                vf = vf_all[:max_items]
                caps = [(f"t={round(float(f['t']), 2)}s" if f.get("t") is not None else "frame")
                        for f in vf]
            raw = [f["_bgr"] for f in vf]
        elif image_paths:
            kind = "image"
            raw, caps = [], []
            for p in image_paths[:max_items]:
                im = cv2.imread(p)
                if im is not None:
                    raw.append(im)
                    caps.append(os.path.basename(p))
        else:
            return None
        if not raw:
            return None
        frames_out = raw
        if annotated:
            try:                                             # 检测族叠加框；失败回退原帧
                frames_out = _perc().viz_annotate(tool, raw, max_items=len(raw),
                                                  groups=scene_groups0)
            except Exception:
                frames_out = raw
        items = []
        for img, cap in zip(frames_out, caps):
            uri = _encode_bgr_data_uri(img, max_w, quality)
            if uri:
                items.append({"data_uri": uri, "caption": cap})
        if not items:
            return None
        return {"kind": kind, "tool": tool, "annotated": annotated, "items": items}
    except Exception:
        return None


# 元信息键（非取证产物）与上下文键（辅助信息，不算真实指标产物）
_META_KEYS = {"available", "source", "reason", "note", "tool", "desc"}
_CONTEXT_KEYS = {"n_frames", "frames", "frames_n", "n_segments", "n_shots", "n_shots_with_text",
                 "n_audio_clips", "script_excerpt", "spoken_excerpt", "ocr_texts", "transcript"}


def _finalize(out: Dict[str, Any]) -> Dict[str, Any]:
    """统一收口工具产物：① 去掉 None 指标；② 若 available 但无任何实质指标产物
    （全被判为空/不适用），降级为 available=False + vlm-fallback，交由 VLM 判——
    避免出现"空工具调用/工具调用返回空"（子 agent 会据 vlm-fallback 过滤掉，不入 prompt）。"""
    if not isinstance(out, dict):
        return out
    out = _strip_none(out)
    if not out.get("available", False):
        return out

    def _empty(v: Any) -> bool:
        return v is None or (isinstance(v, (list, str, dict, tuple)) and len(v) == 0)

    payload = [k for k, v in out.items()
               if k not in _META_KEYS and k not in _CONTEXT_KEYS and not _empty(v)]
    if not payload:
        return {"available": False, "source": "vlm-fallback",
                "reason": out.get("reason") or "工具无可用产物（指标为空/不适用），交 VLM 判"}
    return out


# 文字稳定判据阈值（可由 env 覆盖）
_OCR_MIN_CONF = float(os.environ.get("DRAMACHAIN_OCR_MIN_CONF") or 0.5)   # 进入跟踪的最低置信（低于此=噪声，直接丢）
_OCR_IOU_THR = float(os.environ.get("DRAMACHAIN_OCR_IOU_THR") or 0.5)     # 同区域 bbox 重合阈值
_OCR_DEFORM_ED = float(os.environ.get("DRAMACHAIN_OCR_DEFORM_ED") or 0.15)  # 文本变化判形变/乱码阈值
_OCR_GARBLE_CONF = float(os.environ.get("DRAMACHAIN_OCR_GARBLE_CONF") or 0.6)  # 低于此疑似乱码/形变
# 可信真实文字锚点：一个区域须在 burst 内至少有一帧以 ≥ 此置信被识别，才算真实文字（否则=OCR 幻觉，
# 不计入持久区/闪烁）。用于滤掉纹理背景上的低置信虚检。
_OCR_REAL_CONF = float(os.environ.get("DRAMACHAIN_OCR_REAL_CONF") or 0.6)


def _ocr_frames(video_path: str, ts_list: List[float]) -> Dict[float, List[Dict[str, Any]]]:
    """对给定时刻批量 OCR（video_ocr_frame 单次≤8 帧，自动分批），返回 {t: items[]}。"""
    from .media import call_video_tool
    out: Dict[float, List[Dict[str, Any]]] = {}
    for i in range(0, len(ts_list), 8):
        batch = ts_list[i:i + 8]
        r = call_video_tool("video_ocr_frame",
                           {"t_sec_list": batch, "min_conf": _OCR_MIN_CONF, "reason": "文字稳定跨帧比对"},
                           video_path)
        for fr in (r.get("frames") or []):
            t = fr.get("t_sec")
            if t is not None:
                out[round(float(t), 2)] = fr.get("items") or []
    return out


def _ocr_track_single(video_path: str, dur: float, shot_id: Optional[str] = None) -> Dict[str, Any]:
    """对**单个**视频做文字稳定分析：突发式密集抽帧 + bbox 区域匹配，逐持久文字区判乱码/形变/闪烁。

    仅在同一 burst（帧间~0.12s）内比对同一空间区域的文本：持久文字本应完全一致，
    故变化=形变/乱码、时有时无=闪烁；合法的换镜/对白字幕更换（秒级）不落在同一 burst，不误判。
    返回含 _n_items/_n_lowconf 私有键，便于跨 shot 合并（对外由 _ocr_track 去除）。
    """
    if not video_path:
        return {"available": False, "source": "vlm-fallback", "reason": "无视频，文字稳定交 VLM 判"}
    bursts = _ocr_bursts_for(dur)
    all_ts = [t for grp in bursts for t in grp]
    items_by_t = _ocr_frames(video_path, all_ts)
    if not any(items_by_t.get(t) for t in all_ts):
        return {"available": False, "source": "vlm-fallback",
                "reason": "未检出画面文字（无招牌/字幕/UI 文本可比），文字稳定不适用，交 VLM 判"}

    def _tag(d):                          # 跨 shot 时给样例标注来源分镜
        if shot_id is not None:
            d = {"shot_id": shot_id, **d}
        return d

    persistent = 0                       # 在某 burst 内出现≥2 帧的区域数（“应稳定”的持久文字区）
    unstable = 0                         # 持久区中发生形变/乱码或闪烁的区域数
    flicker = 0
    stable = 0                           # 持久区中始终一致（无形变/乱码/低置信）的稳定文字区
    max_ed = 0.0
    n_items = 0
    n_lowconf = 0
    examples: List[Dict[str, Any]] = []
    stable_examples: List[Dict[str, Any]] = []

    for grp in bursts:
        frames = [(t, items_by_t.get(t) or []) for t in grp]
        n_nonempty = sum(1 for _, it in frames if it)
        if n_nonempty < 2:               # 该 burst 抓不到可比帧，跳过
            continue
        tracks: List[Dict[str, Any]] = []   # 每个区域一条轨：{rect, texts, confs, seen}
        for t, items in frames:
            used = set()
            for it in items:
                n_items_local = 1
                n_items += n_items_local
                conf = float(it.get("conf") or 0)
                if conf < _OCR_GARBLE_CONF:
                    n_lowconf += 1
                txt = (it.get("text") or "").strip()
                if not txt:
                    continue
                rect = _poly_rect(it.get("bbox") or [[0, 0]])
                best, best_iou = -1, _OCR_IOU_THR
                for idx, tr in enumerate(tracks):
                    if idx in used:
                        continue
                    iou = _rect_iou(rect, tr["rect"])
                    if iou >= best_iou:
                        best, best_iou = idx, iou
                if best >= 0:
                    used.add(best)
                    tracks[best]["texts"].append(txt)
                    tracks[best]["confs"].append(conf)
                    tracks[best]["seen"] += 1
                    tracks[best]["rect"] = rect
                else:
                    tracks.append({"rect": rect, "texts": [txt], "confs": [conf], "seen": 1,
                                   "t": t})
        for tr in tracks:
            # 可信锚点门槛：区域须至少有一帧被高置信识别为真实文字，否则视为 OCR 幻觉，整条丢弃
            if max(tr["confs"]) < _OCR_REAL_CONF:
                continue
            if tr["seen"] < 2:
                # 只在 burst 单帧出现的『真实文字』：若该 burst 其余帧有文字，则疑似闪烁
                if n_nonempty >= 2:
                    flicker += 1
                    if len(examples) < 4:
                        examples.append(_tag({"t_sec": tr["t"], "flag": "闪烁",
                                              "texts": tr["texts"][:3],
                                              "max_conf": round(max(tr["confs"]), 3)}))
                continue
            persistent += 1
            uniq = list(dict.fromkeys(tr["texts"]))
            ed = max((_text_ed(uniq[0], u) for u in uniq[1:]), default=0.0)
            max_ed = max(max_ed, ed)
            low = min(tr["confs"]) < _OCR_GARBLE_CONF
            if ed >= _OCR_DEFORM_ED:
                unstable += 1
                if len(examples) < 4:
                    examples.append(_tag({"t_sec": tr["t"], "flag": "形变/乱码",
                                          "texts": uniq[:3], "min_conf": round(min(tr["confs"]), 3),
                                          "max_conf": round(max(tr["confs"]), 3)}))
            elif low:
                if len(examples) < 4:
                    examples.append(_tag({"t_sec": tr["t"], "flag": "低置信疑似乱码",
                                          "texts": uniq[:2], "min_conf": round(min(tr["confs"]), 3),
                                          "max_conf": round(max(tr["confs"]), 3)}))
            else:
                # 持久区且各帧文本一致、置信正常 → 稳定文字区
                stable += 1
                if len(stable_examples) < 6:
                    stable_examples.append(_tag({"t_sec": tr["t"], "flag": "稳定",
                                                 "text": uniq[0], "edit_distance": round(ed, 3),
                                                 "min_conf": round(min(tr["confs"]), 3),
                                                 "max_conf": round(max(tr["confs"]), 3)}))

    try:
        from .video_tools import active_ocr_engine
        _eng = active_ocr_engine()
    except Exception:    # noqa: BLE001
        _eng = "ocr"
    return {
        "available": True, "source": f"{_eng}(burst+region)",
        "n_text_regions_persistent": persistent,
        "n_stable_regions": stable,
        "n_unstable_regions": unstable,
        "n_flicker_regions": flicker,
        "stable_region_ratio": round(stable / persistent, 3) if persistent else 0.0,
        "unstable_region_ratio": round(unstable / persistent, 3) if persistent else 0.0,
        "max_region_edit_distance": round(max_ed, 3),
        "low_conf_ratio": round(n_lowconf / n_items, 3) if n_items else 0.0,
        "stable_examples": stable_examples,
        "unstable_examples": examples,
        "_n_items": n_items, "_n_lowconf": n_lowconf,
        "note": "仅比对同一持久文字区在~0.12s 内相邻帧的文本；对白字幕逐句更换属正常、不计入。"
                "已过滤低置信 OCR 幻觉（区域须至少一帧以≥%.2f 置信被识别为真实文字才纳入统计），"
                "故 n_* 计数均为可信的真实文字区。max_region_edit_distance 越高=同区文字形变/乱码越重；"
                "n_flicker_regions=时有时无的闪烁区。" % _OCR_REAL_CONF,
    }


def _ocr_track(media) -> Dict[str, Any]:
    """文字稳定（V-C6 / MV-C6）。跨镜头样本逐 shot 各自分析后合并（每 shot 有独立时间轴，
    不能只看 shot0），单片样本直接分析。计数类跨 shot 相加、max_ed 取最大、样例带 shot_id。"""
    shots = getattr(media, "shots", None) or []
    if shots:
        segs = [(s.get("shot_id"), s.get("video_path"), float(s.get("duration") or 0))
                for s in shots if s.get("video_path")]
    elif getattr(media, "video_path", None):
        segs = [(None, media.video_path, float(getattr(media, "duration", 0) or 0))]
    else:
        segs = []
    if not segs:
        return {"available": False, "source": "vlm-fallback", "reason": "无视频，文字稳定交 VLM 判"}
    if len(segs) == 1:
        sid, vp, dur = segs[0]
        r = _ocr_track_single(vp, dur, sid)
        r.pop("_n_items", None); r.pop("_n_lowconf", None)
        return r

    parts = [_ocr_track_single(vp, dur, sid) for sid, vp, dur in segs]
    ok = [p for p in parts if p.get("available")]
    if not ok:
        return {"available": False, "source": "vlm-fallback",
                "reason": "各分镜均未检出可比画面文字，文字稳定不适用，交 VLM 判"}
    agg = {"persistent": 0, "stable": 0, "unstable": 0, "flicker": 0,
           "max_ed": 0.0, "n_items": 0, "n_lowconf": 0}
    stable_examples: List[Dict[str, Any]] = []
    examples: List[Dict[str, Any]] = []
    for p in ok:
        agg["persistent"] += p["n_text_regions_persistent"]
        agg["stable"] += p["n_stable_regions"]
        agg["unstable"] += p["n_unstable_regions"]
        agg["flicker"] += p["n_flicker_regions"]
        agg["max_ed"] = max(agg["max_ed"], p["max_region_edit_distance"])
        agg["n_items"] += p.get("_n_items", 0)
        agg["n_lowconf"] += p.get("_n_lowconf", 0)
        stable_examples.extend(p.get("stable_examples") or [])
        examples.extend(p.get("unstable_examples") or [])
    per = agg["persistent"]
    return {
        "available": True, "source": ok[0]["source"] + "+xshot",
        "n_shots_with_text": len(ok), "n_shots": len(segs),
        "n_text_regions_persistent": per,
        "n_stable_regions": agg["stable"],
        "n_unstable_regions": agg["unstable"],
        "n_flicker_regions": agg["flicker"],
        "stable_region_ratio": round(agg["stable"] / per, 3) if per else 0.0,
        "unstable_region_ratio": round(agg["unstable"] / per, 3) if per else 0.0,
        "max_region_edit_distance": round(agg["max_ed"], 3),
        "low_conf_ratio": round(agg["n_lowconf"] / agg["n_items"], 3) if agg["n_items"] else 0.0,
        "stable_examples": stable_examples[:8],
        "unstable_examples": examples[:8],
        "note": "逐分镜(shot)各自做 burst+区域比对后合并：计数跨 shot 相加、样例带 shot_id。"
                "同一持久文字区仅比对~0.12s 内相邻帧；对白字幕逐句更换属正常、不计入。"
                "unstable/flicker 高=某些分镜内文字形变/乱码/闪烁（本工具不跨 shot 比同一招牌内容，"
                "跨 shot 同一文字元素是否改字由 VLM 结合样例判）。",
    }


# 整片 ASR 转写的缓存：asr_wer 与 dialogue_align 都要整片转写，不缓存则同一条样本要转两遍，
# 并发时还可能同时转同一段音频。ASR 默认跑 CPU（原因见 video_tools._asr_plans），整片转写开销大。
# 缓存文件落在视频旁边：媒体缓存路径按 URL 哈希稳定，因此重跑/续跑同一样本也能直接命中。
# 锁按视频分：不同视频照常并行，同一视频串行——否则两个维度会各转一遍、缓存也白写。
_ASR_LOCKS: Dict[str, Any] = {}
_ASR_LOCKS_GUARD = threading.Lock()


def _asr_lock(path: str):
    with _ASR_LOCKS_GUARD:
        return _ASR_LOCKS.setdefault(path, threading.Lock())


def _asr_segments(video_path: str) -> Dict[str, Any]:
    """整片 ASR 转写结果（同一视频只真转一次，其余命中缓存）。"""
    from .media import call_video_tool
    cache = f"{video_path}.asr.json"
    with _asr_lock(video_path):
        try:
            if os.path.getmtime(cache) >= os.path.getmtime(video_path):
                with open(cache, encoding="utf-8") as f:
                    return json.load(f)
        except (OSError, ValueError):             # 无缓存/损坏/视频更新 → 重新转写
            pass
        r = call_video_tool("video_asr_segment", {}, video_path)
        if not isinstance(r, dict):
            return {}
        if r.get("segments") or r.get("text"):   # 只缓存成功结果，失败留给下次重试
            try:
                tmp = f"{cache}.part"
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump(r, f, ensure_ascii=False)
                os.replace(tmp, cache)
            except OSError:
                pass
        return r


def _real(name: str, sample, dim, media, marker: str | None = None) -> Dict[str, Any]:
    m = media.metrics or {}
    if name == "quality_metric":
        base = {"available": True, "source": "cv2",
                "sharpness_laplacian": m.get("sharpness_laplacian"),
                "brightness": m.get("brightness"), "contrast": m.get("contrast")}
        # 运动指标仅对视频/多帧适用；单图无帧间运动，不注入 null 以免误导
        for k in ("motion_mean", "motion_min"):
            if m.get(k) is not None:
                base[k] = m[k]
        # 技术分支：cv2 清晰度/亮度/帧差运动 + DOVER 技术分（仅视频）；美学(DOVER 美学分)归 aesthetic_metric
        if media.video_path:
            q = _perc().quality(media.video_path)
            for k in ("dover_technical", "doverpp_technical", "dover_overall"):
                if q.get(k) is not None:
                    base[k] = q[k]
            base["source"] = "cv2+dover" + ("++" if q.get("doverpp_technical") is not None else "")
        return _finalize(base)
    if name == "aesthetic_metric":
        # 美学分支：DOVER 美学分（仅视频）；与技术画质 quality_metric 分开。没有逐图美学模型，图片交 VLM 判
        if not media.video_path:
            return {"available": False, "source": "vlm-fallback",
                    "reason": "无逐图美学模型（图片美学交 VLM 判）"}
        q = _perc().quality(media.video_path)
        out = {"available": True,
               "source": "dover" + ("++" if q.get("doverpp_aesthetic") is not None else "")}
        for k in ("dover_aesthetic", "doverpp_aesthetic"):
            if q.get(k) is not None:
                out[k] = q[k]
        return _finalize(out)
    if name == "copypaste_var":
        out = {"available": True, "source": "phash+cv2",
               "frame_dup_ratio": m.get("frame_dup_ratio"),
               "motion_mean": m.get("motion_mean")}
        # ACP-Var（MuSS 反贴图，与 phash+motion 互补）：生成主体姿态相对参考图的多样性。
        # phash+motion 抓「整段静止/幻灯片/帧复制」（无需参考图）；ACP-Var 抓「有运动但主体
        # 姿态不随参考图变化的 2D 贴纸」。有参考图且能测到人体姿态时附加，复用 YOLO-pose 近似 DWPose。
        refs = _ref_img_paths(media) or None
        gens = _frame_bgr(media) or _img_paths(media)
        if refs and gens:
            try:
                av = _perc().acp_var(gens, refs=refs)
                if av.get("available"):
                    for k in ("acp_var", "acp_pose_sim_mean", "n_pose_frames", "n_ref_poses"):
                        if av.get(k) is not None:
                            out[k] = av[k]
                    out["source"] = out["source"] + "+acp(yolo-pose)"
            except Exception:
                pass
        return _finalize(out)
    if name == "identity_sim":
        # 多 shot（跨镜）与成片（整集）：跨镜/整片身份识别（同人误拆、异人误并）误差偏大，停用
        # identity_sim 判分，改交 VLM 判；工具本身保留（单镜视频/单图仍用）。
        # 人脸相似度在单镜内可作身份一致的信号，一旦跨镜就既无稳定强度也无稳定方向，故默认停用。
        # DRAMACHAIN_IDENTITY_CROSS=1 可对跨镜/成片强制启用，仅供复核。
        _cross_on = (os.environ.get("DRAMACHAIN_IDENTITY_CROSS") or "").strip().lower() \
            in ("1", "true", "yes", "on")
        stage = getattr(sample, "stage", "")
        scope = getattr(sample, "shot_scope", "single")
        if (stage == "episode" or scope == "cross") and not _cross_on:
            where = "成片(整集)" if stage == "episode" else "多shot(跨镜)"
            return {"available": False, "source": "vlm-fallback",
                    "reason": f"{where}任务已暂停 identity_sim（跨镜/整片身份识别误差偏大，易同人误拆/异人误并），"
                              "角色/身份一致改交 VLM 结合画面综合判（工具保留，单镜视频/单图仍启用）"}
        frame_imgs = _frame_bgr(media)
        imgs = frame_imgs or _img_paths(media)                    # 生成：视频帧 / 生成图
        cells = _grid_cells_bgr(sample, media) if not frame_imgs else []
        if len(cells) >= 2:                                       # 宫格图：各子格即跨图比对的对象
            imgs = cells
        refs = _ref_img_paths(media) or None                      # 参考：设定卡/首尾帧
        if len(imgs) < 2 and not refs:
            return {"available": False, "source": "vlm-fallback",
                    "reason": "单图且无参考，身份一致性不适用，交 VLM 判"}
        # 走到这必是单 shot（成片/跨镜已在上方拦截 vlm-fallback）：关掉「无脸体态补面」与「人脸质量
        # 门控」——这两项为跨镜流水线设计，单 shot 里同款戏服的不同角色易被体态误并（宁拆勿并）。
        cshots = _frame_cut_shots(media) if frame_imgs else None
        out = _strip_none(_perc().identity(imgs, refs=refs, vlm_marker=marker,
                                           attach_faceless=False, face_gate=False,
                                           cut_shots=cshots))
        if len(cells) >= 2 and isinstance(out, dict):
            # 打上标记：判官侧据此跳过面向【视频连续帧】的档位锚点（见 judges.agentic._evidence_readout）。
            # 子格来自不同机位的分镜画面，与锚点针对的同一 shot 内连续帧不是一个分布。
            out["n_grid_cells"] = len(cells)
        return out
    if name == "style_csd":
        frame_imgs = _frame_bgr(media)
        imgs = frame_imgs or _img_paths(media)
        cells = _grid_cells_bgr(sample, media) if not frame_imgs else []
        if len(cells) >= 2:                                   # 宫格图：各子格即「跨图」的那几张
            imgs = cells
        refs = _ref_img_paths(media) or None
        if len(imgs) < 2 and not refs:
            return {"available": False, "source": "vlm-fallback",
                    "reason": "单图且无参考，跨图风格一致性不适用，交 VLM 判画风/契合"}
        sids = _frame_shot_ids(media) if frame_imgs else None
        cshots = _frame_cut_shots(media) if frame_imgs else None
        out = _strip_none(_perc().style(imgs, refs=refs, vlm_marker=marker, shot_ids=sids,
                                        cut_shots=cshots))
        if len(cells) >= 2 and isinstance(out, dict):
            # 只打计数标记，口径说明由判官侧统一渲染（n_grid_cells 的词表条目 + 跳过档位那句），
            # 不往 note 里重复塞文案。
            out["n_grid_cells"] = len(cells)
        return out
    if name == "scene_consistency":
        frame_imgs = _frame_bgr(media)
        imgs = frame_imgs or _img_paths(media)
        cells = _grid_cells_bgr(sample, media) if not frame_imgs else []
        if len(cells) >= 2:                                   # 同 style_csd：宫格内各格互比
            imgs = cells
        refs = _ref_img_paths(media) or None
        if len(imgs) < 2 and not refs:
            return {"available": False, "source": "vlm-fallback",
                    "reason": "单图且无参考，场景一致性不适用，交 VLM 判"}
        sids = _frame_shot_ids(media) if frame_imgs else None
        cshots = _frame_cut_shots(media) if frame_imgs else None
        out = _strip_none(_perc().scene(imgs, refs=refs, vlm_marker=marker, shot_ids=sids,
                                        cut_shots=cshots))
        if len(cells) >= 2 and isinstance(out, dict):
            out["n_grid_cells"] = len(cells)
        return out
    if name == "body_structure":
        return _perc().body_structure(_frame_bgr(media) or _img_paths(media))
    if name == "framing_check":
        return _perc().framing(_frame_bgr(media) or _img_paths(media))
    if name == "frame_follow":
        # 生成帧 = 视频抽帧或生成图；参考帧 = 样本参考图（首尾帧/分镜图）
        gen = _frame_bgr(media) or _img_paths(media)
        refs = _ref_img_paths(media) or list((sample.meta_info or {}).get("frame_refs") or [])
        if not refs:
            return {"available": False, "source": "vlm-fallback",
                    "reason": "无给定参考帧/分镜图，帧图遵循交 VLM 判"}
        return _perc().frame_follow(gen, refs, ref_grid=_ref_grid(sample))
    if name == "audio_events":
        if not media.video_path:
            return {"available": False, "reason": "无视频，音频事件检测跳过"}
        from .media import call_video_tool
        r = call_video_tool("video_detect_audio_events", {}, media.video_path)
        if not r.get("available"):
            return {"available": False, "source": "vlm-fallback",
                    "reason": r.get("reason", "音频事件检测不可用，交 VLM 判音效配乐")}
        events = r.get("events") or r.get("segments") or r.get("labels") or []
        return {"available": True, "source": "panns-cnn14",
                "audio_events": events[:20] if isinstance(events, list) else events,
                "n_events": len(events) if isinstance(events, list) else None}
    if name == "ocr_track":
        return _ocr_track(media)
    if name == "asr_wer":                                    # 转写走 _asr_segments（同片只转一次）
        if not media.video_path:
            return {"available": False, "reason": "无视频，ASR 跳过"}
        r = _asr_segments(media.video_path)
        segs = r.get("segments") or []
        transcript = r.get("text") or " ".join(s.get("text", "") for s in segs)
        out = {"available": r.get("available", True), "source": "faster-whisper",
               "transcript": (transcript or "")[:500], "n_segments": len(segs),
               "reason": r.get("reason", "")}
        # ① 台词准确性：ASR 全文 vs prompt 内目标台词 → CER(中文主)/WER(有词边界时)
        target = _extract_target_dialogue(sample.prompt or "")
        if target and transcript:
            out["target_dialogue_excerpt"] = target[:200]
            out["cer"] = _cer(target, transcript)
            out["wer"] = _wer(target, transcript)
            out["source"] += "+cer"
        else:
            out["cer"] = out["wer"] = None
            out["dialogue_note"] = ("未从 prompt 提取到目标台词（或无转写），WER/CER 跳过；"
                                    "台词准确性交 VLM 据 transcript 判")
        P = _perc()                                          # 叠加 DNSMOS 音质 + 声纹一致（失败抛错）
        sq = P.speech_quality(media.video_path)
        out["dnsmos"] = {k: sq[k] for k in ("sig_mos", "bak_mos", "ovr_mos")}
        out["source"] += "+dnsmos"
        vp = P.voiceprint(media.video_path)
        out["voiceprint"] = {k: vp[k] for k in
                             ("speaker_consistency_mean", "speaker_consistency_min",
                              "timbre_sim_to_first_mean", "timbre_sim_to_first_min")}
        out["source"] += "+resemblyzer"
        # ② 跨镜/跨集：各分镜整轨声纹 + 音质/音量逐 shot 一致（MV-E1）
        paths = [s["video_path"] for s in (getattr(media, "shots", None) or [])
                 if s.get("video_path")]
        if len(paths) < 2:                                   # 单片阶段回退：按 cross_shot_videos 下载
            shot_urls = [sv.get("url") for sv in ((sample.meta_info or {}).get("cross_shot_videos") or [])
                         if isinstance(sv, dict) and sv.get("url")]
            if len(shot_urls) >= 2:
                from .media import _download
                dst = media.work_dir or os.path.dirname(media.video_path)
                paths = [p for p in (_download(u, dst) for u in shot_urls) if p]
        if len(paths) >= 2:
            cvp = P.voiceprint_cross(paths, marker=marker)
            if cvp.get("available"):
                out["cross_shot_voiceprint"] = {
                    k: cvp[k] for k in ("cross_shot_speaker_consistency_mean",
                                        "cross_shot_speaker_consistency_min",
                                        "cross_shot_timbre_to_first_mean",
                                        "cross_shot_timbre_to_first_min", "n_shots")}
                out["source"] += "+xshot_vp"
            # 逐 shot DNSMOS → 跨 shot 音质/音量一致（越低/越散=段间音质忽好忽坏）
            ovrs = []
            for p in paths:
                try:
                    ovrs.append(float(P.speech_quality(p)["ovr_mos"]))
                except Exception:  # noqa: BLE001  某 shot 无音轨/失败 → 跳过
                    continue
            if len(ovrs) >= 2:
                out["cross_shot_dnsmos"] = {
                    "ovr_mos_mean": round(sum(ovrs) / len(ovrs), 3),
                    "ovr_mos_min": round(min(ovrs), 3),
                    "ovr_mos_spread": round(max(ovrs) - min(ovrs), 3),
                    "n_shots": len(ovrs)}
                out["source"] += "+xshot_dnsmos"
        return out
    if name == "dialogue_align":
        script = (sample.meta_info or {}).get("script") or sample.prompt or ""
        if media.video_path:
            r = _asr_segments(media.video_path)
            spoken = r.get("text") or " ".join(s.get("text", "") for s in (r.get("segments") or []))
            if spoken:
                ratio = difflib.SequenceMatcher(None, spoken, script).ratio()
                return {"available": True, "source": "asr-vs-script",
                        "spoken_excerpt": spoken[:200], "align_ratio": round(ratio, 3)}
        return {"available": False, "reason": "需 ASR 转写或仅文本，交 VLM 判", "script_excerpt": script[:200]}
    if name == "sam_count":
        return _perc().sam_count(_frame_bgr(media) or _img_paths(media))
    if name == "axis_check":
        return _perc().orientation(_frame_bgr(media) or _img_paths(media))
    if name == "syncnet":
        if not media.video_path:
            raise ValueError("syncnet: 无视频路径，无法做唇音对齐")
        return _perc().syncnet(media.video_path)
    if name == "cut_detect":
        # 镜头硬切/剪辑节奏：跨镜样本逐 shot 聚合(段内切点+段间硬切)；单片整片扫描
        shots = getattr(media, "shots", None) or []
        seg = [(s.get("video_path"), float(s.get("duration") or 0))
               for s in shots if s.get("video_path")]
        if len(seg) >= 2:
            return _perc().cut_detect_cross([p for p, _ in seg], [d for _, d in seg])
        vp = getattr(media, "video_path", None)
        if not vp:
            return {"available": False, "source": "vlm-fallback",
                    "reason": "无视频，镜头切换/剪辑节奏交 VLM 判"}
        return _perc().cut_detect(vp, duration_sec=float(getattr(media, "duration", 0) or 0))
    if name == "causal_window":
        return {"available": False, "source": "vlm-fallback",
                "reason": _TOOL_DESC.get(name, ""),
                "frames": [{"t": f["t"], "frame_index": f["frame_index"],
                            **({"shot_id": f["shot_id"]} if f.get("shot_id") is not None else {})}
                           for f in media.frames],
                "n_frames": len(media.frames)}
    if name == "videophy":
        # VideoPhy-2-AutoEval 判物理常识 PC(1~5)，仅视频适用；作为 VLM 判物理规律的客观旁证。
        # 优先本地子进程（用 media.video_path 本地文件）；否则回退远端 HTTP（用 video_res_url）。
        # 未配置/失败 → 降级 VLM。
        url = getattr(sample, "video_res_url", "") or ""
        vp = getattr(media, "video_path", None)
        if not url and not vp:
            return {"available": False, "source": "vlm-fallback",
                    "reason": "无可用视频（URL/本地文件均缺），物理规律交 VLM 据帧判定"}
        try:
            r = _perc().videophy_pc(video_path=vp, video_uri=url)
        except Exception as e:
            return {"available": False, "source": "vlm-fallback",
                    "reason": f"VideoPhy-2 不可用（{type(e).__name__}），物理规律交 VLM 判：{e}"}
        return {"available": True, "source": r.get("source", "videophy2-autoeval"),
                "videophy_pc": r["pc"]}
    if name == "event_align":
        return {"available": False, "source": "vlm-fallback",
                "reason": "事件覆盖为语义判断，交 VLM 据剧本/帧判定",
                "script_excerpt": ((sample.meta_info or {}).get("script") or "")[:200]}
    # vlm_judge / syncnet / 其它无专用工具 → 没有真实工具，由 VLM 据关键帧判断
    return {"available": False, "source": "vlm-fallback",
            "reason": "无专用工具，由 VLM 据关键帧判断",
            "frames_n": len(media.frames)}


# 纯文本阶段（分镜设计）专用工具：无媒体时用 LLM 做剧本↔分镜取证对齐
_TEXT_TOOLS = {"event_align", "dialogue_align", "shot_stats", "emotion_beats", "supplement_audit",
               "narrative_flow_audit"}

# 需要「调用前 VLM 目标确认」的检测类工具：先据文本提取应有主体/属性清单，再由检测工具核对。
# 命中这些工具的维度（I-B1 主体属性 / I-C3 关键元素 / V-B1 主体属性）会先发一次 VLM 目标确认调用。
_TARGET_CONFIRM_TOOLS = {"sam_count"}


def run_tool(name: str, sample, dim, media=None, marker: str | None = None) -> Dict[str, Any]:
    has_media = media is not None and getattr(media, "available", False)
    # 文本工具且无媒体（分镜设计）→ LLM 文本取证；有媒体（视频/成片）仍走 _real（ASR 等）
    if name in _TEXT_TOOLS and not has_media:
        from .story_analysis import TEXT_TOOL_FNS
        out = TEXT_TOOL_FNS[name](sample, dim, marker)
    elif has_media:
        # 有媒体 → 真实模型（出错直接抛出，不吞异常、不兜底）
        out = _finalize(_real(name, sample, dim, media, marker))
    else:
        out = _stub(name, sample, dim)           # 无媒体、非文本工具 → 确定性 stub
    return {"tool": name, "desc": _TOOL_DESC.get(name, name), "output": out}


def base_video_context(sample, media=None) -> Optional[Dict[str, Any]]:
    """视频/成片样本的全局基础信息（时长 + 镜头切换/剪辑节奏），在所有子维度评分【之前】算一次，
    供每个维度 prompt 共享（自然语言注入）。非视频/无媒体/失败 → None（绝不阻断评测）。

    - 时长：单片取 media.duration；跨镜取各 shot 时长之和（cut_detect_cross 已聚合）。
    - 镜头：复用 cut_detect（单片整片扫描 / 跨镜逐 shot 聚合），得 n_shots/n_cuts/cut_rate/asl。
    只做只读聚合，结果结构化返回，由 judge 层格式化为自然语言。"""
    stage = getattr(sample, "stage", "") or ""
    if stage not in ("video", "episode"):
        return None
    if media is None or not getattr(media, "available", False):
        return None
    dur = float(getattr(media, "duration", 0) or 0)
    shots = getattr(media, "shots", None) or []
    n_seg = sum(1 for s in shots if s.get("video_path"))
    ctx: Dict[str, Any] = {}
    try:
        cd = _real("cut_detect", sample, {"k": "_base", "method": "镜头切换"}, media)
    except Exception:
        cd = {}
    if isinstance(cd, dict) and cd.get("available"):
        for k in ("duration_sec", "n_shots", "n_cuts", "cut_rate", "asl", "cut_times"):
            if cd.get(k) is not None:
                ctx[k] = cd[k]
    if "duration_sec" not in ctx and dur > 0:
        ctx["duration_sec"] = round(dur, 2)
    if n_seg >= 2:
        ctx["n_video_segments"] = n_seg          # 跨镜/成片：由几段视频拼接（区别于镜头段 n_shots）
    return ctx or None
