"""真实媒体处理：下载样本媒体 → 抽帧 → 计算真实信号；并提供调用已注册视频工具的入口。

- 帧采样 / 质量 / 运动 / 一致性：cv2 + numpy + imagehash（真实 CPU 计算）
- ASR / OCR / 场景切分 / 音频质量：调用 video_tools 注册的工具（video_asr_segment /
  video_ocr_frame / video_detect_scenes / video_dnsmos / video_probe）

任何一步失败都安全降级（available=False + reason），绝不返回伪造数值。
"""
from __future__ import annotations

import collections
import os
import hashlib
import json
import logging
import shutil
import tempfile
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from dramachain import _tmpdir, mediaref

logger = logging.getLogger(__name__)


def _media_root() -> str:
    return os.path.join(_tmpdir.cache_dir(), "media")


def _opt_import(name):
    try:
        return __import__(name)
    except Exception:
        return None


_cv2 = _opt_import("cv2")
_np = _opt_import("numpy")


@dataclass
class MediaCtx:
    prompt_id: str
    available: bool = False
    reason: str = ""
    video_path: Optional[str] = None
    duration: float = 0.0
    frames: List[Dict[str, Any]] = field(default_factory=list)   # [{t, path, gray, hash, shot_id}]
    image_paths: List[str] = field(default_factory=list)         # 生成图（图阶段产物；视频阶段为空）
    ref_image_paths: List[str] = field(default_factory=list)     # 参考图（设定卡/首尾帧/分镜参考）
    shots: List[Dict[str, Any]] = field(default_factory=list)    # 跨镜头：每 shot {shot_id, video_path, duration, frames}
    metrics: Dict[str, Any] = field(default_factory=dict)
    metrics_error: str = ""                                      # cv2 辅助指标算失败的原因（媒体本身仍可用）
    work_dir: str = ""
    base_context: Optional[Dict[str, Any]] = None                # 全维度共享的视频基础信息(时长/镜头切换)，评维前算一次


# 内存缓存：同一样本的各维度共用一份下载 + 抽帧结果，键见 media_key。
# 抽出的帧连同 BGR 与灰度像素一起常驻（1080p 单镜 8 帧约 66 MB，跨镜按帧数翻几倍），
# 故只留最近几个样本（LRU），样本评完由主 agent 调 release_sample_media 立即释放。
_CACHE_MAX = 8
_CACHE: "collections.OrderedDict[str, MediaCtx]" = collections.OrderedDict()
_CACHE_LOCK = threading.Lock()

# 决定样本媒体内容的 meta_info 字段（_split_still_urls / _ref_input_still_urls 读的那些）
_MEDIA_META_KEYS = ("output_frames", "gen_refs", "cross_frames", "frame_refs", "ref_inputs_ordered", "kf_inputs")


def media_key(sample) -> str:
    """样本媒体的稳定键，内存缓存与落盘工作目录共用。

    只用 prompt_id 不够：同一 prompt 由多个生成模型各出一份结果时 prompt_id 相同、媒体不同，
    按 prompt_id 缓存会让后面的样本拿到第一条样本的媒体。故把生成模型名与全部媒体引用一起哈希。
    """
    mi = sample.meta_info or {}
    shots = [[str(sv.get("shot_id", i)), sv.get("url")]
             for i, sv in enumerate(mi.get("cross_shot_videos") or []) if isinstance(sv, dict)]
    ident = {"prompt_id": sample.prompt_id, "video_model": sample.video_model or "",
             "video_res_url": sample.video_res_url or "",
             "reference_urls": list(sample.reference_urls or []), "cross_shot_videos": shots,
             **{k: mi.get(k) for k in _MEDIA_META_KEYS}}
    blob = json.dumps(ident, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def _copy_local(src: str, dst_dir: str) -> str:
    """把本地媒体复制进 dst_dir，返回副本路径。

    副本与源文件大小相同、mtime 相差不到 2 秒才复用（有的文件系统时间戳精度粗），源文件改过就重新复制。
    只复制内容再尽力同步 mtime：copy2 连带复制权限等元数据，在有的挂载上会报 EPERM。
    先写同目录临时文件再 os.replace，并发读者不会读到半截文件。
    """
    os.makedirs(dst_dir, exist_ok=True)
    dst = os.path.join(dst_dir, hashlib.sha256(os.path.abspath(src).encode()).hexdigest()[:16]
                       + os.path.splitext(src)[1])
    st = os.stat(src)
    if os.path.exists(dst):
        cached = os.stat(dst)
        if cached.st_size == st.st_size and abs(cached.st_mtime - st.st_mtime) < 2:
            return dst
    fd, tmp = tempfile.mkstemp(dir=dst_dir, suffix=".part")
    os.close(fd)
    try:
        shutil.copyfile(src, tmp)
        try:
            os.utime(tmp, ns=(st.st_atime_ns, st.st_mtime_ns))
        except OSError:
            pass                                 # 同步不了 mtime 只是下次重新复制，不影响正确性
        os.replace(tmp, dst)
    except BaseException:
        _remove_quietly(tmp)
        raise
    return dst


def _remove_quietly(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass


def _redact(ref: Any) -> Any:
    """日志里只留媒体引用的路径部分：签名 URL 的查询串里常带凭据。"""
    return ref.split("?", 1)[0] if isinstance(ref, str) else ref


def _download(url: str, dst_dir: str) -> Optional[str]:
    """把媒体引用（http(s) URL / 本地路径 / file://）落到 dst_dir，返回本地路径；
    取不到（含 data: 等不支持的引用）返回 None。

    失败只记日志不抛：一个引用坏了不能连坐整个样本。
    """
    try:
        if not url:
            return None
        if not isinstance(url, str):
            raise TypeError(f"media ref must be a string, not {type(url).__name__}")
        local = mediaref.local_path(url)
        if local is not None:
            return _copy_local(local, dst_dir) if os.path.isfile(local) else None
        if not url[:8].lower().startswith(("http://", "https://")):
            return None
        import httpx
        os.makedirs(dst_dir, exist_ok=True)
        ext = os.path.splitext(url.split("?")[0])[1][:6] or ".bin"
        fn = hashlib.sha256(url.encode()).hexdigest()[:16] + ext
        path = os.path.join(dst_dir, fn)
        if os.path.exists(path) and os.path.getsize(path) > 0:
            return path
        # 先下到同目录的临时文件，完整下完才改名：半截文件既不会留在缓存位置，也不会被当成缓存
        fd, tmp = tempfile.mkstemp(dir=dst_dir, suffix=".part")
        os.close(fd)
        try:
            with httpx.stream("GET", url, timeout=60, follow_redirects=True) as r:
                if r.status_code != 200:
                    return None
                with open(tmp, "wb") as f:
                    for chunk in r.iter_bytes():
                        f.write(chunk)
            if os.path.getsize(tmp) == 0:
                return None
            os.replace(tmp, path)
            return path
        finally:
            _remove_quietly(tmp)                 # 改名成功后 tmp 已不存在
    except Exception as e:  # noqa: BLE001
        logger.warning("cannot fetch media %.200r: %s: %s", _redact(url), type(e).__name__, e)
        return None


def _pick_video_url(sample) -> Optional[str]:
    if sample.video_res_url:
        return sample.video_res_url
    for sv in (sample.meta_info or {}).get("cross_shot_videos") or []:
        if isinstance(sv, dict) and sv.get("url"):
            return sv["url"]
    return None


def _shot_specs(sample) -> List[tuple]:
    """跨镜头分镜片段 [(shot_id, url), ...]，按 shot_id 数值序排列。
    仅 cross_shot_videos 有 ≥2 段时视为多镜头（否则按单片处理）。"""
    shots = (sample.meta_info or {}).get("cross_shot_videos") or []
    specs = [(str(sv.get("shot_id", i)), sv["url"])
             for i, sv in enumerate(shots)
             if isinstance(sv, dict) and sv.get("url")]

    def _key(s):
        sid = s[0]
        return (int(sid), "") if sid.lstrip("-").isdigit() else (1 << 30, sid)
    return sorted(specs, key=_key)


def _multishot_metrics(shots: List[Dict[str, Any]], all_frames: List[Dict[str, Any]]) -> Dict[str, Any]:
    """跨镜头整体指标：清晰度/亮度/对比度与画面雷同度按**全体帧**计（雷同度跨 shot 恰能测复制粘贴/机位不变），
    运动幅度按**各 shot 内部**均值（避免跨 shot 边界的伪运动），颜色一致取各 shot 内平均。"""
    base = _frame_metrics(all_frames)
    per = [_frame_metrics(s["frames"]) for s in shots if len(s.get("frames") or []) >= 2]
    mm = [p["motion_mean"] for p in per if p.get("motion_mean") is not None]
    if mm:
        base["motion_mean"] = round(sum(mm) / len(mm), 3)
    mn = [p["motion_min"] for p in per if p.get("motion_min") is not None]
    if mn:
        base["motion_min"] = round(min(mn), 3)
    ccs = [c for c in (_color_consistency(s["frames"]) for s in shots) if c is not None]
    if ccs:
        base["color_consistency"] = round(sum(ccs) / len(ccs), 3)
    base["n_shots"] = len(shots)
    base["n_frames"] = len(all_frames)
    return base


def _dedup(urls: List[str], cap: int = 8) -> List[str]:
    seen, out = set(), []
    for u in urls:
        if u and u not in seen:
            seen.add(u); out.append(u)
    return out[:cap]


def _split_still_urls(sample, has_video: bool) -> tuple[List[str], List[str]]:
    """把样本的静态图 URL 拆成 (生成图, 参考图)。

    - 有视频产物：生成物是视频，所有静态图都作参考（设定卡/首尾帧/分镜图）。
    - 图阶段且 meta 有显式生成帧(output_frames/gen_refs/cross_frames)：这些是生成图，
      reference_urls(+frame_refs) 是参考图（设定卡/给定帧）。
    - 图阶段无显式生成帧：reference_urls 本身即产物；frame_refs（若有）作参考。

    参考图里已经出现在生成图中的，不算参考：跨 shot 图样本的 reference_urls 可能就是
    「本集全部帧图」，与 meta 的 cross_frames 是同一批。若照字面把它们同时当生成图和参考图，
    所有「对参考」的信号就变成拿每张图和自己比：acp_pose_sim_mean 恒为满值、acp_var 恒为零
    （后者按 ACP-Var 定档规则会把每条样本都推向「疑似贴图」档），scene_ref_sim /
    style_ref_sim 同样失真。
    """
    mi = sample.meta_info or {}
    gen_meta: List[str] = []
    for k in ("output_frames", "gen_refs", "cross_frames"):
        gen_meta += list(mi.get(k) or [])
    ref_urls = list(sample.reference_urls or [])
    frame_refs = list(mi.get("frame_refs") or [])
    if has_video:
        return [], _dedup(gen_meta + ref_urls + frame_refs)
    # 图阶段：设定卡（ref_inputs_ordered / kf_inputs）也算参考图，见 _ref_input_still_urls。
    # 只在图阶段补——视频阶段上面那支已经把所有静态图都归为参考，口径不变。
    ref_inputs = _ref_input_still_urls(sample)
    if gen_meta:
        gen = _dedup(gen_meta)
        gen_set = set(gen)
        refs = [u for u in _dedup(ref_urls + frame_refs + ref_inputs) if u not in gen_set]
        return gen, refs
    gen = _dedup(ref_urls)                       # 无显式生成帧时 reference_urls 本身即产物
    gen_set = set(gen)
    return gen, [u for u in _dedup(frame_refs + ref_inputs) if u not in gen_set]


def _ref_input_still_urls(sample) -> List[str]:
    """参考输入图（生成时的条件图：角色/场景/元素设定卡）。

    与 judges.agentic._ref_input_urls 同口径——那边管「随附给 VLM 看」，这边管「取证工具的
    ref_image_paths」。单图样本的 reference_urls / frame_refs 通常为空，设定卡只存在于
    meta_info.ref_inputs_ordered / kf_inputs；不读这里，identity_sim 等工具就会误判为
    「单图且无参考」而不跑。
    """
    mi = sample.meta_info or {}
    urls = list(mi.get("ref_inputs_ordered") or [])
    if not urls:
        kf = mi.get("kf_inputs") or {}
        for cat in ("char", "scene", "element", "other"):
            urls += list(kf.get(cat) or [])
    return _dedup(urls)


def _image_urls(sample) -> List[str]:
    mi = sample.meta_info or {}
    urls = list(sample.reference_urls or [])
    for k in ("output_frames", "gen_refs", "cross_frames"):
        urls += list(mi.get(k) or [])
    return _dedup(urls)


def _grab_at(cap, idxs: List[int]) -> Dict[int, Any]:
    """顺序解码取目标帧下标 → {frame_index: bgr}。

    不用 cap.set(CAP_PROP_POS_FRAMES/MSEC) 跳帧——对部分编码（如关键帧稀疏的生成视频片段）
    跳帧不可靠，会反复返回同一关键帧（表现为「反复抽第一帧」、帧看似相同、运动量≈0）。
    这里用 grab()（仅解封装/解码、不做色彩转换，快）逐帧推进，只在命中目标下标时 retrieve()
    取回该帧，保证跨编码稳定拿到互异的帧。
    """
    want = set(idxs)
    maxi = max(idxs) if idxs else -1
    got: Dict[int, Any] = {}
    pos = 0
    while pos <= maxi:
        if not cap.grab():
            break
        if pos in want:
            ok, frame = cap.retrieve()
            if ok:
                got[pos] = frame
        pos += 1
    return got


def _sample_frames(video_path: str, work_dir: str, n: int = 8,
                   prefix: str = "") -> tuple[float, List[Dict[str, Any]]]:
    """cv2 均匀抽 n 帧；返回 (duration, frames)。

    取点公式：
      n = min(max_frames=8, total)；idx = i*(total-1)/(n-1)（含首尾帧、整段均匀）。
    即 count-based「8 帧均匀采样」，非固定 fps。取帧走 _grab_at 顺序解码（见其说明）。
    """
    if _cv2 is None:
        return 0.0, []
    cap = _cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return 0.0, []
    fps = cap.get(_cv2.CAP_PROP_FPS) or 24.0
    total = int(cap.get(_cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = (total / fps) if fps else 0.0
    frames: List[Dict[str, Any]] = []
    if total <= 0:
        cap.release(); return duration, frames
    n = min(n, total)
    idxs = [int(i * (total - 1) / max(n - 1, 1)) for i in range(n)]
    idxs = sorted(set(idxs))           # 去重保序（短视频可能撞 idx）
    got = _grab_at(cap, idxs)
    cap.release()
    for i, fi in enumerate(idxs):
        frame = got.get(fi)
        if frame is None:
            continue
        t = round(fi / fps, 2) if fps else 0.0
        fp = os.path.join(work_dir, f"{prefix}frame_{i}_{int(t*1000)}.png")
        _cv2.imwrite(fp, frame)
        gray = _cv2.cvtColor(frame, _cv2.COLOR_BGR2GRAY)
        frames.append({"t": t, "frame_index": fi, "path": fp, "_gray": gray, "_bgr": frame})
    return duration, frames


def _frame_metrics(frames: List[Dict[str, Any]]) -> Dict[str, Any]:
    """真实 CV 指标：清晰度(Laplacian 方差)、亮度、对比度、相邻帧运动、画面雷同度。"""
    if _cv2 is None or _np is None or not frames:
        return {}
    sharp, bright, contrast = [], [], []
    for f in frames:
        g = f["_gray"]
        sharp.append(float(_cv2.Laplacian(g, _cv2.CV_64F).var()))
        bright.append(float(g.mean())); contrast.append(float(g.std()))
    # 相邻帧运动（归一化平均像素差）。尺寸不一致的相邻对直接跳过：跨 shot 图样本的各图来自
    # 不同分镜、分辨率本就可能不同，absdiff 遇到不同尺寸会抛 OpenCV -209；而"不同分镜之间的
    # 帧间运动"本身也无意义，跳过即是正解（不做 resize 硬凑）。
    motions = []
    for a, b in zip(frames, frames[1:]):
        if a["_gray"].shape != b["_gray"].shape:
            continue
        d = _cv2.absdiff(a["_gray"], b["_gray"])
        motions.append(float(d.mean()) / 255.0)
    # 画面雷同度（imagehash 汉明距离；越小越像）
    dup_ratio = None
    ih = _opt_import("imagehash")
    if ih is not None:
        try:
            from PIL import Image
            hashes = [ih.phash(Image.fromarray(_cv2.cvtColor(f["_bgr"], _cv2.COLOR_BGR2RGB))) for f in frames]
            dists = [ (hashes[i]-hashes[j]) for i in range(len(hashes)) for j in range(i+1,len(hashes)) ]
            if dists:
                near = sum(1 for d in dists if d <= 6)     # 64bit phash，<=6 视为高度雷同
                dup_ratio = round(near / len(dists), 3)
        except Exception:
            pass
    def _r(xs): return round(sum(xs)/len(xs), 3) if xs else None
    return {
        "sharpness_laplacian": _r(sharp), "brightness": _r(bright), "contrast": _r(contrast),
        "motion_mean": _r(motions), "motion_min": (round(min(motions),3) if motions else None),
        "frame_dup_ratio": dup_ratio, "n_frames": len(frames),
    }


def _image_metrics(image_paths: List[str]) -> Dict[str, Any]:
    """图像样本的真实 CV 指标：逐图清晰度/亮度/对比度（复用 _frame_metrics）。

    图像样本不是时间序列——相邻"图"之间的运动无意义，故 motion_mean/motion_min 显式置 None
    （区别于视频的抽帧序列），避免下游把静图当成"零运动的视频"误判。
    """
    if _cv2 is None or _np is None or not image_paths:
        return {}
    frames: List[Dict[str, Any]] = []
    for p in image_paths:
        img = _cv2.imread(p)
        if img is None:
            continue
        gray = _cv2.cvtColor(img, _cv2.COLOR_BGR2GRAY)
        frames.append({"_bgr": img, "_gray": gray})
    if not frames:
        return {}
    m = _frame_metrics(frames)
    m["motion_mean"] = None
    m["motion_min"] = None
    return m


def _color_consistency(frames: List[Dict[str, Any]]) -> Optional[float]:
    """跨帧颜色直方图相关（一致性代理：越高越稳定）。"""
    if _cv2 is None or _np is None or len(frames) < 2:
        return None
    hists = []
    for f in frames:
        h = _cv2.calcHist([f["_bgr"]], [0, 1, 2], None, [8, 8, 8], [0, 256]*3)
        _cv2.normalize(h, h); hists.append(h.flatten())
    cors = []
    for a, b in zip(hists, hists[1:]):
        cors.append(float(_cv2.compareHist(a.astype("float32"), b.astype("float32"), _cv2.HISTCMP_CORREL)))
    return round(sum(cors)/len(cors), 3) if cors else None


# --------------------------------------------------- 调用已注册的视频工具

def call_video_tool(name: str, params: Dict[str, Any], video_path: str) -> Dict[str, Any]:
    """调用已注册的视频工具（video_asr_segment / video_ocr_frame / ...）。"""
    try:
        from . import registry  # noqa: F401 触发注册
        from .registry import TOOL_REGISTRY, ToolContext
        from pathlib import Path
        spec = TOOL_REGISTRY.get(name)
        if spec is None:
            return {"available": False, "reason": f"tool {name} 未注册"}
        ctx = ToolContext(work_dir=Path(os.path.dirname(video_path)), images=[video_path])
        res = spec.callable(params, ctx)
        import json as _json
        txt = res.text
        try:
            data = _json.loads(txt) if isinstance(txt, str) else {"text": txt}
        except Exception:
            return {"available": True, "text": txt}
        # 工具内部以 {"error": ...} 表示失败（缺依赖/缺权重/无音轨等）→ 诚实标 available=False，
        # 不让上层把“错误占位”当成真实产物（否则就是空壳信号）。
        if isinstance(data, dict) and data.get("error"):
            return {"available": False,
                    "reason": str(data.get("error"))
                    + (f"（{data.get('hint')}）" if data.get("hint") else "")}
        return {"available": True, **data}
    except Exception as e:
        return {"available": False, "reason": f"{type(e).__name__}: {e}"}


def prepare_sample_media(sample) -> MediaCtx:
    """下载媒体 + 抽帧 + 算指标（带缓存，键见 media_key）。文本阶段或无媒体则 available=False。"""
    key = media_key(sample)
    with _CACHE_LOCK:
        hit = _CACHE.get(key)
        if hit is not None:
            _CACHE.move_to_end(key)
            return hit
    ctx = MediaCtx(prompt_id=sample.prompt_id)
    work = os.path.join(_media_root(), key)
    ctx.work_dir = work
    try:
        os.makedirs(work, exist_ok=True)
        specs = _shot_specs(sample)
        has_video = bool(specs) or bool(_pick_video_url(sample))
        if len(specs) >= 2:
            # 跨镜头：下载**全部**分镜片段、逐 shot 抽帧后汇总
            per = max(2, min(8, -(-32 // len(specs))))       # 每 shot 帧数（总量约 32，2~8/shot）
            for sid, url in specs:
                vp = _download(url, work)
                if not vp:
                    continue
                dur, fr = _sample_frames(vp, work, n=per, prefix=f"s{sid}_")
                for f in fr:
                    f["shot_id"] = sid
                ctx.shots.append({"shot_id": sid, "video_path": vp, "duration": dur, "frames": fr})
                ctx.frames.extend(fr)
                ctx.duration += dur
            if ctx.shots:
                ctx.video_path = ctx.shots[0]["video_path"]  # 兼容只读单片 video_path 的音频工具
                try:                                        # 同下：辅助指标失败不连坐已下载的媒体
                    ctx.metrics = _multishot_metrics(ctx.shots, ctx.frames)
                except Exception as e:  # noqa: BLE001
                    ctx.metrics_error = f"{type(e).__name__}: {e}"
        else:
            vurl = _pick_video_url(sample)
            if vurl:
                vp = _download(vurl, work)
                if vp:
                    ctx.video_path = vp
                    ctx.duration, ctx.frames = _sample_frames(vp, work)
                    for f in ctx.frames:
                        f["shot_id"] = None
                    try:                                    # 同上：辅助指标失败不连坐已下载的媒体
                        ctx.metrics = _frame_metrics(ctx.frames)
                        cc = _color_consistency(ctx.frames)
                        if cc is not None:
                            ctx.metrics["color_consistency"] = cc
                    except Exception as e:  # noqa: BLE001
                        ctx.metrics_error = f"{type(e).__name__}: {e}"
        # 生成图 / 参考图 分开下载：identity/scene 的“vs 参考”据此强制成对比对
        gen_urls, ref_urls = _split_still_urls(sample, has_video=has_video)
        for iu in gen_urls:
            ip = _download(iu, work)
            if ip:
                ctx.image_paths.append(ip)
        for iu in ref_urls:
            rp = _download(iu, work)
            if rp:
                ctx.ref_image_paths.append(rp)
        # 图像样本（无视频帧）：补算逐图 cv2 指标，避免 sharpness/brightness/contrast 全为 null。
        # 单独 try：cv2 指标只是【辅助】信号，它失败绝不该连坐已经下载好的图（否则会被外层宽
        # except 捕获、整个样本判 unavailable）。指标算不出就留空、把失败原因记在 metrics_error 里，
        # 媒体照常可用。
        if not ctx.frames and ctx.image_paths:
            try:
                ctx.metrics = _image_metrics(ctx.image_paths)
            except Exception as e:  # noqa: BLE001
                ctx.metrics_error = f"{type(e).__name__}: {e}"
        ctx.available = bool(ctx.frames or ctx.image_paths or ctx.ref_image_paths)
        if not ctx.available:
            ctx.reason = "无可下载媒体或下载失败"
    except Exception as e:
        ctx.available = False
        ctx.reason = f"{type(e).__name__}: {e}"
    with _CACHE_LOCK:
        _CACHE[key] = ctx
        _CACHE.move_to_end(key)
        while len(_CACHE) > _CACHE_MAX:
            _CACHE.popitem(last=False)
    return ctx


def release_sample_media(sample) -> None:
    """样本评完后移除它的内存缓存条目（帧像素随之可回收）；落盘的下载与抽帧文件保留。"""
    with _CACHE_LOCK:
        _CACHE.pop(media_key(sample), None)
