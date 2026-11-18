# dramachain/judges/agentic.py
"""真实 VLM 判官（agentic 模式）：按单个维度组装判分 prompt 与随附媒体调用 VLM 打分，
并支持多轮工具调用（放大 / 标注 / 抽帧等）边看边判。

关键点：
  1. **按模型能力决定媒体形态**：marker config 的 `supports_video` 为真 → 视频 URL 直传；
     否则**帧回退**（video_frame_fallback）：把本地抽帧压成 JPEG base64 data-uri 当图片传，
     避免给纯图模型（gpt-5.5 / claude）塞 .mp4 触发 400。
  2. **图片走 URL / data-uri**：参考图/生成图直接给 URL（服务端 fetch；download_images
     的模型由 prepare_question 自动转 base64）。
  3. **结构化输出**：prompt 注入 JSON schema 指令 + json_repair 兜底解析。
  4. **重试 + 优雅失败**：失败重试若干次，最终返回 score=None + reason（不抛、不拖垮整单）。

密钥按模型从厂商环境变量读取（GEMINI_API_KEY / OPENAI_API_KEY / …，可写在 .env），见 dramachain.llm.registry。
"""
from __future__ import annotations

import asyncio
import base64
import json
import os
import random
import re
import time
from functools import lru_cache
from typing import Any, Dict, List, Optional, Sequence

import httpx

from dramachain import _ffmpeg, _tmpdir, mediaref
from dramachain.llm import gateway as bridge
from .base import Judge, JudgeRequest, JudgeResponse

_JSON_RE = re.compile(r"\{.*\}", re.S)


def _env_int(key: str, default: int) -> int:
    """读取可配置的字符预算；<=0 表示不截断（全量注入）。"""
    try:
        v = int(os.environ.get(key, "").strip() or default)
        return v
    except (TypeError, ValueError):
        return default


def _zoom_tmp_base() -> str:
    """agentic zoom 裁剪图落盘目录（项目临时目录下，见 dramachain._tmpdir）。"""
    d = os.path.abspath(os.path.join(_tmpdir.base_dir(), "zoom"))
    os.makedirs(d, exist_ok=True)
    return d


def _safe_json_load(s: Any) -> Any:
    """把工具返回文本尽量解析为 JSON；失败则原样包一层。"""
    if not isinstance(s, str):
        return s
    try:
        return json.loads(s)
    except Exception:
        return {"text": s}


# 注入正文默认**不截断**（全量注入被评内容/剧本/evidence）：硬截断会把长分镜脚本从中间切断、
# 丢掉后面的镜头而导致误判。
# 如个别环境需要限长兜底（超小上下文模型），可设 DRAMACHAIN_PROMPT_*_MAX>0 显式开启截断。
_SCRIPT_MAX = _env_int("DRAMACHAIN_PROMPT_SCRIPT_MAX", 0)
_PROMPT_MAX = _env_int("DRAMACHAIN_PROMPT_GEN_MAX", 0)
_EVIDENCE_MAX = _env_int("DRAMACHAIN_PROMPT_EVIDENCE_MAX", 0)


def _clip(text: str, limit: int, label: str = "正文") -> str:
    """默认不截断（limit<=0 全量）。仅当显式配置 limit>0 且超限才截断，并追加明确标记，
    避免模型把"从中间被切断"误判为生成缺失/截断。"""
    if not text or limit <= 0 or len(text) <= limit:
        return text
    return (text[:limit]
            + f"\n…【{label}过长已截断，省略 {len(text) - limit} 字；"
              f"如需全文请调大 DRAMACHAIN_PROMPT_*_MAX 或置 0 不截断】")

try:
    import cv2 as _cv2
except Exception:
    _cv2 = None


# ---------------------------------------------------------------- 随附媒体的体积预算
# 媒体是内联进请求体的：各预设都开 download_images，_prepare_question 把图片/视频下载后转成
# base64 data URI，体积是原始字节的 4/3；转码后的视频也总是内联（见 _fit_video_payload）。
# 服务端限制的正是这份【编码后的请求体积】（如 Gemini API 单次请求的内联数据上限 100 MB），
# 故两项预算都按编码后的字节算（_inline_bytes）；按原始字节算，实际请求会比预算大三分之一。
#
# 图片预算按【总字节】而不是张数控制：请求大小 = 图片总字节，与张数无关（跨shot样本每条要送
# 本集全部帧图，最容易超）。超预算就下采样重编码，把请求压回服务端能收的范围。
# 只在超预算时才动图：预算内的样本原样直传，既省本地开销，也不改变其判分输入。
_PAYLOAD_BUDGET = _env_int("DRAMACHAIN_MEDIA_PAYLOAD_MB", 32) * 1024 * 1024
# 逐档降边长直到进预算。上限 2048 是刻意留的：判官要放大看痣/疤/耳坠这类小锚点，压太狠会丢证据。
# 真正的细节核对走 agent 的 zoom 工具，而 zoom 裁的是【原图】（ToolContext 里放的是原始 URL），
# 不受这里的缩放影响，所以整图缩到 2048 不损伤细节核查能力。
_FIT_EDGES = (2048, 1536, 1024)


def _inline_bytes(raw: int) -> int:
    """原始字节 → base64 内联后的字节数（每 3 字节编成 4 个字符）。"""
    return (max(0, int(raw)) + 2) // 3 * 4


def _remote_bytes(url: str) -> int:
    """媒体字节数：本地文件取文件大小，远端 HEAD 取 content-length（拿不到返回 0 = 未知）。"""
    local = mediaref.local_path(url)
    if local is None:
        return _head_content_length(url)
    try:
        return os.path.getsize(local)
    except OSError:
        return 0


@lru_cache(maxsize=8192)
def _head_content_length(url: str) -> int:
    try:
        import requests
        r = requests.head(url, timeout=20, allow_redirects=True)
        return int(r.headers.get("content-length") or 0)
    except Exception:                            # noqa: BLE001  拿不到就当未知，不阻断判分
        return 0


@lru_cache(maxsize=384)
def _fitted_data_uri(url: str, max_edge: int) -> str:
    """把图下采样到长边 max_edge 并重编码成 JPEG data URI（失败返回空串 = 用原 URL）。

    远端图先下载，本地路径 / file:// 直接读文件。
    缓存是必需的：同一样本的同一批帧图会被 5 个维度各取一次，不缓存就要重复下载重复编码。
    条目上限 384 ≈ 12 个并发样本 × 20 张图，按单张约 400KB 估约 150MB 常驻。
    """
    try:
        import base64
        import io

        from PIL import Image
        local = mediaref.local_path(url)
        if local is not None:
            with open(local, "rb") as f:
                data = f.read()
        else:
            import requests                      # 只有远端图才要；本地文件不依赖它
            r = requests.get(url, timeout=60)
            r.raise_for_status()
            data = r.content
        img = Image.open(io.BytesIO(data))
        img = img.convert("RGB")
        w, h = img.size
        if max(w, h) > max_edge:
            sc = max_edge / float(max(w, h))
            img = img.resize((max(1, int(w * sc)), max(1, int(h * sc))), Image.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85, optimize=True)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    except Exception:                            # noqa: BLE001  单张失败就退回原 URL
        return ""


# ---------------------------------------------------------------- 视频的体积预算
# 视频同样是内联进请求体的：_prepare_question 对 download_images 的模型会把 mp4 整个下载再
# base64（体积 ×4/3），原片体积越大越容易超出服务端的内联上限（413 / 400）。
# 于是高码率模型会被系统性地评不上——这是链路上限造成的覆盖率偏差，与画质好坏无关，必须消除，
# 否则排行榜里高码率模型的样本量和抽样都是有偏的。故超预算就本地转码压回预算内再送。
# 预算是【一次请求的内联媒体总量】（编码后）：跨镜头一条请求要送全部分镜，单段不大、合计却可能
# 远超上限；同一请求随附的图片也占这份额度（见 _fit_media_payload）。默认 90 MB，给 Gemini API
# 100 MB 的内联上限与 prompt 文本留出余量；其他服务的上限更低时调小 DRAMACHAIN_VIDEO_PAYLOAD_MB。
_VIDEO_BUDGET = _env_int("DRAMACHAIN_VIDEO_PAYLOAD_MB", 90) * 1024 * 1024
# 逐档降分辨率 + 提 CRF 直到进预算，取【第一个】进预算的档，尽量少丢画质：判官要看清穿模/糊脸/
# 手部畸变这类细节，压太狠会把画质缺陷压成"看不出来"，反而把分抬高。
# 只动画面、音轨照抄（-c:a copy）——成片要评对白/音乐/音效。帧率也不动：成片本就按 1fps
# 下发给 Gemini（见 _video_fps_for），保留原帧率不增加任何判分成本。
_VIDEO_FIT_LADDER = ((1440, 26), (1080, 26), (720, 28), (540, 30))


def _video_fit_dir() -> str:
    """转码产物与源片的落盘目录（项目临时目录下，同 _zoom_tmp_base 的约定）。"""
    d = os.path.abspath(os.path.join(_tmpdir.base_dir(), "videofit"))
    os.makedirs(d, exist_ok=True)
    return d


# 转码全局串行：ffmpeg 单条就吃满多核，多维度/多样本并发转码只会互相抢 CPU 拖长总时间。
# 同一条视频的十几个维度会同时走到这里，串行 + 落盘缓存意味着只有第一个真转码，其余命中文件。
_VIDEO_FIT_LOCK: Any = None


def _video_fit_lock() -> Any:
    global _VIDEO_FIT_LOCK
    if _VIDEO_FIT_LOCK is None:
        import threading
        _VIDEO_FIT_LOCK = threading.Lock()
    return _VIDEO_FIT_LOCK


def _video_dims(path: str) -> tuple[int, int]:
    """视频宽高（ffprobe 取不到时返回 (0, 0)）。"""
    import subprocess
    try:
        r = subprocess.run(
            [_ffmpeg.ffprobe_bin(), "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=width,height", "-of", "csv=p=0", path],
            capture_output=True, text=True, timeout=120)
        nums = [int(x) for x in re.findall(r"\d+", r.stdout)][:2]
        return (nums[0], nums[1]) if len(nums) == 2 else (0, 0)
    except Exception:                            # noqa: BLE001  探测失败按未知处理，转码时不缩放
        return (0, 0)


@lru_cache(maxsize=8)
def _h264_available(ffmpeg: str) -> bool:
    """该 ffmpeg 是否带 libx264 编码器（跑一次 `ffmpeg -encoders`，按可执行文件缓存）。"""
    import subprocess
    try:
        r = subprocess.run([ffmpeg, "-hide_banner", "-encoders"],
                           capture_output=True, text=True, timeout=60)
    except Exception:                            # noqa: BLE001  探测失败按没有处理，退回内置编码器
        return False
    return re.search(r"^\s*V\S*\s+libx264\s", r.stdout or "", re.M) is not None


def _video_encoder_args(ffmpeg: str, crf: int) -> List[str]:
    """画面编码参数：有 libx264 就按 CRF 压；没有（不少 ffmpeg 构建不带）退回内置的 mpeg4，
    它不认 CRF，改用固定质量 -q:v 5，分辨率照常逐档降。"""
    if _h264_available(ffmpeg):
        return ["-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf)]
    return ["-c:v", "mpeg4", "-q:v", "5"]


def _transcoded_video(url: str, max_edge: int, crf: int) -> str:
    """把视频降到长边 max_edge、按质量档 crf 重编码，返回本地文件路径（失败返回空串）。

    源片和产物都按 URL+档位 落盘缓存：转码是分钟级开销，同一条视频会被同批多个维度、
    以及 resume 重跑反复取用，重复转码会把批次时间打爆。
    url 也可以是【本地文件路径】或 file:// URI，此时直接拿它当源、跳过下载那一步。
    """
    import hashlib
    import subprocess
    d = _video_fit_dir()
    local_src = mediaref.local_path(url) or ""
    src = (local_src or
           os.path.join(d, hashlib.sha256(url.encode()).hexdigest()[:16] + ".src.mp4"))
    out = os.path.join(d, hashlib.sha256(f"{url}|{max_edge}|{crf}".encode()).hexdigest()[:16] + ".mp4")
    with _video_fit_lock():
        if os.path.exists(out) and os.path.getsize(out) > 0:
            return out
        try:
            ffmpeg = _ffmpeg.ffmpeg_bin()
            if not (os.path.exists(src) and os.path.getsize(src) > 0):
                if local_src:                     # 本地源都不在，无从转码
                    return ""
                import requests
                with requests.get(url, timeout=1800, stream=True) as r:
                    r.raise_for_status()
                    tmp = src + ".part"
                    with open(tmp, "wb") as f:
                        for chunk in r.iter_content(1 << 20):
                            f.write(chunk)
                    os.replace(tmp, src)
            w, h = _video_dims(src)
            sc = min(1.0, max_edge / float(max(w, h))) if max(w, h) else 1.0
            cmd = [ffmpeg, "-y", "-loglevel", "error", "-i", src]
            if sc < 1.0:                          # 尺寸取偶数：yuv420p 要求偶数边长
                cmd += ["-vf", f"scale={max(2, int(w * sc) // 2 * 2)}:{max(2, int(h * sc) // 2 * 2)}"]
            # -f mp4 是必需的：产物先写 .part 再原子改名，而 .part 后缀让 ffmpeg 猜不出容器
            # （Unable to choose an output format），整条转码会直接失败。
            cmd += _video_encoder_args(ffmpeg, crf) + [
                "-pix_fmt", "yuv420p", "-c:a", "copy", "-movflags", "+faststart",
                "-f", "mp4", out + ".part"]
            subprocess.run(cmd, check=True, capture_output=True, timeout=7200)
            os.replace(out + ".part", out)
            return out if os.path.getsize(out) > 0 else ""
        except Exception:                        # noqa: BLE001  转码失败就退回原 URL（大概率仍 413，但不误伤）
            for p in (out + ".part", out):
                try:
                    os.path.exists(p) and os.remove(p)
                except OSError:
                    pass
            return ""


_VIDEO_FIT_SERVER: Dict[str, Any] = {}


def _serve_dir(directory: str) -> Any:
    """在 127.0.0.1 的随机端口起一个只读静态服务并返回它（后台线程）。

    只发 directory 里直接存放的普通文件：不列目录，不跟随指向目录外的符号链接，
    也不逐请求往 stderr 打访问日志（每个维度都会取一次，日志会刷满终端）。
    """
    import threading
    from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
    root = os.path.realpath(directory)

    class _Handler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=root, **kwargs)

        def send_head(self):
            path = os.path.realpath(self.translate_path(self.path))
            if os.path.dirname(path) != root or not os.path.isfile(path):
                self.send_error(404)
                return None
            return super().send_head()

        def list_directory(self, path):
            self.send_error(404)
            return None

        def log_message(self, format, *args):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def _video_fit_url(path: str) -> str:
    """把转码产物挂到进程内的本地静态服务上，返回 127.0.0.1 短 URL（起不来返回空串）。

    刻意【不】返回 base64 data URI：一条成片压完仍可能有几十 MB，内联进 question 会让我们自己
    这一层额外持有 4/3 倍字符串 + json.dumps 再翻一倍，十几个维度并发足以 OOM。换成短 URL
    后，下载与内联仍由 _prepare_question 统一做，内存占用与直传远端 URL 完全一致。
    """
    d = _video_fit_dir()
    if not _VIDEO_FIT_SERVER.get("port"):
        try:
            srv = _serve_dir(d)
            _VIDEO_FIT_SERVER.update({"srv": srv, "port": srv.server_address[1]})
        except Exception:                        # noqa: BLE001
            return ""
    return f"http://127.0.0.1:{_VIDEO_FIT_SERVER['port']}/{os.path.basename(path)}"


def _video_ref_bytes(ref: str) -> int:
    """一条视频引用的字节数：远端取 content-length、本地（路径 / file://）取文件大小（拿不到返回 0=未知）。"""
    return _remote_bytes(ref)


def _video_data_uri(path: str) -> str:
    """本地视频 → data:video/mp4;base64 内联串（失败返回空串）。

    为什么必须内联：google 适配器只认 data URI（inlineData）和带 :// 的 URL（fileData.fileUri），
    裸本地路径会被 _build_media_part 静默丢弃，回环 URL 则由 Gemini API 服务端去取，
    而它取不到本机的 127.0.0.1。本机产物想让判官看见，只有内联这一条路。
    """
    import base64
    try:
        with open(path, "rb") as f:
            return "data:video/mp4;base64," + base64.b64encode(f.read()).decode()
    except OSError:
        return ""


def _fit_video_payload(urls: List[str], fetches_locally: bool = False,
                       reserved: int = 0) -> tuple[List[str], Dict[str, Any]]:
    """视频内联后超预算时逐档转码，把它们换成压过的片子，返回 (可发送的媒体列表, 说明信息)。

    预算按【一次请求的内联媒体总量】算（编码后，见 _VIDEO_BUDGET），不是逐条：跨镜头样本一条
    请求要送全部分镜，单段都不大、合计却可能远超上限——逐条判定会全部放行、一条都救不回来。
    reserved 是同一请求里其他媒体（随附图片）已占用的编码后字节，从预算里先扣掉。
    转码阶梯逐档比较的也是这同一个预算。

    远端 URL 与【本地文件路径】一视同仁：跨镜样本的分镜往往是已下载到本地的片段，若只认
    http 引用，本地片会被整段跳过、预算形同虚设，高码率、多分镜的样本照样超限。
    """
    idx = [i for i, u in enumerate(urls)
           if _looks_like_video(str(u or "")) and not str(u).startswith("data:")]
    out = list(urls)
    if not idx:
        return out, {}
    budget = _VIDEO_BUDGET - max(0, reserved)
    sizes = {i: _video_ref_bytes(str(urls[i])) for i in idx}
    total = sum(sizes.values())
    if not total or _inline_bytes(total) <= budget:   # 体积未知时不动：宁可原样送，也不做无谓转码
        return out, {}
    best: Dict[int, str] = {}
    edge = crf = 0
    after = total
    for edge, crf in _VIDEO_FIT_LADDER:
        paths = {i: p for i in idx if (p := _transcoded_video(str(urls[i]), edge, crf))}
        if not paths:                            # 一条都没压成（ffmpeg/下载失败）→ 原样送
            return out, {}
        after = (sum(_video_ref_bytes(p) for p in paths.values())
                 + sum(sizes[i] for i in idx if i not in paths))
        best = paths
        if _inline_bytes(after) <= budget:
            break
    # 最后一档仍超预算也照送：压过之后至少有机会被服务端接受，比整条评不上强
    n_swapped = 0
    for i, p in best.items():
        # 产物必须以判官取得到的形态回填。回环短 URL 只有 download_images 的模型能用
        # （_prepare_question 会在本机把它下成 data URI，省下我们这层的 4/3 倍字符串）；
        # 不下载的模型会把它原样交给服务端（google 适配器当 fileData.fileUri 交给 Gemini API），
        # 而服务端取不到本机的 127.0.0.1，裸本地路径更会被适配器静默丢弃，只能由我们自己内联。
        u = (_video_fit_url(p) if fetches_locally else "") or _video_data_uri(p)
        if u:
            out[i] = u
            n_swapped += 1
    if not n_swapped:
        return list(urls), {}
    return out, {"video_fitted": {"n": n_swapped, "src_mb": round(total / 1048576, 1),
                                  "out_mb": round(after / 1048576, 1),
                                  "inline_mb": round(_inline_bytes(after) / 1048576, 1),
                                  "budget_mb": round(budget / 1048576, 1),
                                  "max_edge": edge, "crf": crf}}


def _payload_bytes(urls: List[str]) -> int:
    """一组图片内联进请求后的体积（编码后）：data URI 取 base64 串长度，其余按原始字节 ×4/3
    （远端图取 content-length，本地图取文件大小）。

    视频不计入也不按图片那套缩放：它有自己的预算与转码链（见 _fit_video_payload），
    把它算进图片预算只会让同一请求里的图片被无谓地降质。
    """
    tot = 0
    for u in urls:
        s = str(u or "")
        if _looks_like_video(s):
            continue
        if s.startswith("data:"):
            tot += len(s.split(",", 1)[-1])
        else:
            tot += _inline_bytes(_remote_bytes(s))
    return tot


def _fit_media_payload(urls: List[str], fetches_locally: bool = False) -> tuple[List[str], Dict[str, Any]]:
    """把一次请求的随附媒体压进体积预算，返回 (可发送的媒体列表, 说明信息)。

    先看图片：超出图片预算（_PAYLOAD_BUDGET）就逐档下采样；再看视频：视频连同这些图片
    合计超出 _VIDEO_BUDGET 就逐档转码。两项预算都按编码后的请求体积算。

    fetches_locally=模型走 download_images（本机把 URL 下成 base64），决定转码产物能不能
    用回环短 URL 回填，见 _fit_video_payload。

    同步实现（含网络下载与图像编码），调用方须放到 to_thread 里跑，别阻塞事件循环。
    """
    if not urls:
        return urls, {}
    out = list(urls)
    info: Dict[str, Any] = {}
    before = _payload_bytes(urls)
    if before > _PAYLOAD_BUDGET:
        for edge in _FIT_EDGES:
            out = [(_fitted_data_uri(u, edge) or u)
                   if (not str(u).startswith("data:") and not _looks_like_video(u)) else u
                   for u in urls]
            after = _payload_bytes(out)
            if after <= _PAYLOAD_BUDGET:
                info = {"max_edge": edge, "before_mb": round(before / 1048576, 1),
                        "after_mb": round(after / 1048576, 1)}
                break
        else:
            info = {"max_edge": _FIT_EDGES[-1], "over_budget": True,
                    "before_mb": round(before / 1048576, 1),
                    "after_mb": round(_payload_bytes(out) / 1048576, 1)}
    out, vinfo = _fit_video_payload(out, fetches_locally, reserved=_payload_bytes(out))
    info.update(vinfo)
    return out, ({"fitted": True, **info} if info else {})


def _image_ref_urls(sample) -> List[str]:
    """样本里的图片类 URL（参考图 / 生成图 / 帧墙），不含视频。"""
    mi = sample.meta_info or {}
    urls = list(sample.reference_urls or [])
    for k in ("output_frames", "gen_refs", "cross_frames"):
        urls += list(mi.get(k) or [])
    seen, out = set(), []
    for u in urls:
        if u and u not in seen:
            seen.add(u); out.append(u)
    return out


# 参考图（设定卡/首尾帧/分镜参考）只对「需要与给定参考图/帧比对」的维度有意义；画质/美学/运动/
# 物理/视听表现(E)/镜头与表演(E)/内部一致 等与参考图无关，喂参考图反而干扰判分。仅命中下列
# 「与给定参考图/帧比对」的精确措辞才判为需要参考图（避开『自参考』音色、『保真门控』等误命中）。
_REF_KEYWORDS = ("不符参考", "漂离参考", "偏离给定", "给定帧", "给定首尾帧", "首尾帧",
                 "帧图", "分镜图", "多出主体")

# _build_media 随附了参考输入图（设定卡）时会把这句写进 media_kind；build_judge_prompt 据此改口，
# 不再笼统说「随附媒体即被评测内容」——后几张设定卡是比对基准，不是被评对象。
_REF_ATTACHED_MARK = "本身不是被评对象"

# 没有随附媒体（纯文本样本）时 _build_media 给出的 media_kind；命令行 prompt 预览也用它
NO_MEDIA_KIND = "无"


def _dim_uses_refs(dim: Dict[str, Any]) -> bool:
    """该维度 VLM 判分是否需要随附参考图（设定卡/首尾帧/分镜图）。

    - 维度显式声明 use_refs 时以其为准（True/False，可精确覆盖个别维度）；
    - 否则按名称/方法/rubric/标签是否含「与给定参考图/帧比对」的措辞判断（默认不含=不需要）。
    video/episode 阶段裁剪的是 reference_urls 里的参考图/首尾帧；image 阶段那批是被评生成图本身、
    不在此裁剪，改为决定是否追加 meta_info 里的参考输入图（设定卡），见 _build_media。
    典型需要：主体属性(样貌不符参考/多出主体)、帧图遵循(偏离给定帧/首尾帧)、角色参考保真(设定卡)。
    """
    if dim.get("use_refs") is not None:
        return bool(dim["use_refs"])
    # 关键词只在【代表维度语义】的字段里找：name / method / tags / rubric。
    # 刻意不含 guide——图阶段的 guide 是由 schema/_guides.py 按模板批量生成的核查清单，
    # 里面的通用话术一旦含「分镜图」「帧图」这类词，就会命中 _REF_KEYWORDS 而让全部图维度
    # 都被判为需要设定卡。
    # 生成式样板文案不该参与语义判定，否则任何措辞调整都可能悄悄改变随附媒体。
    hay = " ".join(str(dim.get(k, "")) for k in ("name", "method"))
    hay += " " + " ".join(str(x) for x in (dim.get("tags") or []))
    hay += " " + " ".join(str(v) for v in (dim.get("rubric") or {}).values())
    return any(k in hay for k in _REF_KEYWORDS)


def _ref_input_urls(sample) -> tuple[List[str], List[str]]:
    """参考输入图（生成时的条件图：角色/场景/元素参考），返回 (urls, labels)。

    优先 meta_info.ref_inputs_ordered(+ref_input_labels)，否则退回 kf_inputs 各类。
    这些是「输入条件」而非被检测的生成结果——判『多出主体』时，参考图里本就含的元素不算多出。
    """
    mi = sample.meta_info or {}
    urls = list(mi.get("ref_inputs_ordered") or [])
    labels = list(mi.get("ref_input_labels") or [])
    if not urls:
        kf = mi.get("kf_inputs") or {}
        for cat in ("char", "scene", "element", "other"):
            for u in (kf.get(cat) or []):
                urls.append(u); labels.append(cat)
    seen: set = set()
    ou: List[str] = []
    ol: List[str] = []
    for i, u in enumerate(urls):
        if u and u not in seen:
            seen.add(u)
            ou.append(u)
            ol.append(str(labels[i]) if i < len(labels) else "")
    return ou, ol


def _video_url(sample) -> Optional[str]:
    if sample.video_res_url:
        return sample.video_res_url
    for sv in (sample.meta_info or {}).get("cross_shot_videos") or []:
        if isinstance(sv, dict) and sv.get("url"):
            return sv["url"]
    return None


def _video_urls(sample) -> List[str]:
    """跨镜头样本返回**全部**分镜视频 URL（按 shot_id 序），否则返回单个成片 URL。
    跨镜头是整体评测，VLM 需看到所有分镜，不能只给 shot0。"""
    shots = [sv for sv in ((sample.meta_info or {}).get("cross_shot_videos") or [])
             if isinstance(sv, dict) and sv.get("url")]

    def _key(sv):
        sid = str(sv.get("shot_id", 0))
        return (int(sid), "") if sid.lstrip("-").isdigit() else (1 << 30, sid)
    urls = [sv["url"] for sv in sorted(shots, key=_key)]
    if len(urls) >= 2:
        return urls
    v = _video_url(sample)
    return [v] if v else []


def _video_fps_for(sample) -> Optional[float]:
    """按被评视频范围给 Gemini 抽帧帧率（下发到 question.video_fps → google 适配器 videoMetadata.fps）：
    单 shot=5、跨 shot=3、成片=1（长视频降帧控 token、避免超上限）。非视频样本返回 None（不下发；
    图片输入不受影响）。跨/单以随附视频段数判定（≥2 段=跨 shot）。"""
    stage = getattr(sample, "stage", "") or ""
    if stage == "episode":
        return 1.0
    if stage == "video":
        return 3.0 if len(_video_urls(sample)) >= 2 else 5.0
    return None


def _bgr_to_data_uri(bgr, max_w: int = 768, quality: int = 80) -> Optional[str]:
    if _cv2 is None or bgr is None:
        return None
    try:
        h, w = bgr.shape[:2]
        if w > max_w:
            bgr = _cv2.resize(bgr, (max_w, int(h * max_w / w)))
        ok, buf = _cv2.imencode(".jpg", bgr, [_cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            return None
        return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()
    except Exception:
        return None


def _file_to_data_uri(path: str, max_w: int = 768, quality: int = 80) -> Optional[str]:
    if _cv2 is None:
        return None
    img = _cv2.imread(path)
    return _bgr_to_data_uri(img, max_w, quality)


def _safe_media_urls(urls: List[str]) -> List[str]:
    """记录用：base64 data-uri 太长，折叠为占位（避免撑爆 result.jsonl 与前端）。"""
    out = []
    for u in urls:
        if isinstance(u, str) and u.startswith("data:"):
            out.append(f"{u[:32]}…<{len(u)}B base64 内联帧>")
        else:
            out.append(u)
    return out


def _short_media_kind(kind: str) -> str:
    """前端展示用的媒体短标签：从（可能含 shot 枚举/指令的）完整 media_kind 里截到第一个
    中文逗号/括号前，如「10 段分镜视频，每段前…（…）」→「10 段分镜视频」。
    仅用于 api 记录展示；发给模型的仍是完整 media_kind（含 shot 编号说明）。"""
    if not kind:
        return kind
    idxs = [i for i in (kind.find("，"), kind.find("（"), kind.find("(")) if i > 0]
    return kind[:min(idxs)].strip() if idxs else kind.strip()


def _rubric_lines(rubric: Dict[Any, Any]) -> List[str]:
    """渲染 rubric 全部五个档位；缺档位时提示按相邻档内插。"""
    label = {5: "优", 4: "良", 3: "中", 2: "差", 1: "差"}
    keys = sorted((int(k) for k in rubric.keys()), reverse=True)
    if not keys:
        return ["  （无 rubric）"]
    missing = [s for s in (5, 4, 3, 2, 1) if s not in keys]
    head = "【五档评分锚点】" + ("：" if not missing else f"（{'/'.join(map(str, missing))} 档按相邻档内插）：")
    return [head] + [f"  {k} {label.get(k, '')}: {rubric[k]}" for k in keys]


# evidence 产物说明：进入判分 prompt 时，逐工具 + 逐字段解释输出含义与方向，避免 VLM 误读。
# ① 工具级：按 evidence 顶层键（工具名 / 特殊键）解释该工具整体产出与关键口径/坑。
_TOOL_OUTPUT_GLOSSARY: Dict[str, str] = {
    "expected_targets": "取证前置·应有主体清单（据文本、非检测结果）：objects=[{name,expected_count,attributes}] "
                        "表示按剧本/prompt 本应出现的主体及数量/属性，是核对基准。",
    "vlm_detection": "VLM 开放词表主体检测（替代 YOLO）：detected=[{name,count,attributes,matches_expected}] "
                     "图中实际检出的主体/数量/属性及是否符合应有清单；missing=应有却缺失；"
                     "extra=生成图多出且既不在应有清单、也不在参考图里的显著主体"
                     "（参考图本就含有的元素不算多出，判『多出主体』时据此，不要因参考设定里的元素扣分）。",
    "sam_count": "YOLO 检测+SAM 分割计数：n_objects_*=YOLO(COCO 闭集 80 类)目标数、n_person_median=人数、"
                 "class_counts_total=各类计数；n_masks_*=SAM 分割区域数(类别无关，仅表示图能分成多少块，≠主体数)。"
                 "坑：n_objects=0 / class_counts={} 表示 YOLO 未识别到已知类别(主体很可能超出 COCO 词表)，"
                 "此时不能据'检测为 0'判缺主体，也别把 n_masks 当主体数。",
    "quality_metric": "技术画质(cv2 清晰度/亮度/帧差运动 + DOVER/DOVER++ 技术分)，各字段方向见下。",
    "aesthetic_metric": "美学质量(DOVER/DOVER++ 美学分，仅视频)，各字段方向见下。",
    "style_csd": "CSD 跨图风格一致（先分同场景组：默认由评测 VLM 判定、不可用时按 DINOv3 相似度分，来源见 scene_group_source；仅在同场景帧对间比较，正常换场景不计入），各 style_* 字段方向见下。",
    "identity_sim": "身份/外观一致(DINOv3 + 可选 ArcFace)，各 dino_*/face_* 字段见下。",
    "scene_consistency": "场景/背景一致(DINOv3 整图嵌入)，各 scene_* 字段见下。",
    "body_structure": "人体结构合理性(YOLO-pose 关键点)，各 kp_*/limb_*/structure_* 字段见下。",
    "framing_check": "构图/砍头(YOLO-pose：关键点判砍头 + 主体框贴边)：n_person_frames=检出人的帧数(=0 则未检到人、下列构图指标无从计算)，"
                     "subject_* 字段见下。",
    "frame_follow": "帧图遵循(vs 给定参考帧；宫格分镜图会自动拆格逐格比对，n_grids_split=拆开的宫格张数)，ssim_to_ref/dino_to_ref 见下。",
    "copypaste_var": "反贴图/复制粘贴多路信号：① phash 帧雷同率 frame_dup_ratio + 运动幅度 motion_mean("
                     "抓整段静止/幻灯片/帧复制，无需参考图)；② ACP-Var acp_var(有参考图时附加，抓有运动但"
                     "主体姿态不随参考图变化的 2D 贴纸)。各字段见下。",
    "axis_check": "主体朝向/越轴(YOLO-pose)，facings/n_flips_LR 见下。",
    "cut_detect": "镜头硬切/剪辑节奏(cv2 颜色+灰度双通道差异+自适应峰值判硬切)：n_cuts/cut_rate/asl/n_shots 见下。"
                  "cut 本身就是一种运镜与剪辑动态(节奏/正反打)，与 motion_*(画面运动幅度)是两类互补的动态——"
                  "评动态幅度/动态质感/运镜时，快切/正反打密也算『动态呈现』，勿仅因 motion 低判呆滞；"
                  "评『运动平滑/卡顿』时切镜≠卡顿。",
    "ocr_track": "文字稳定(OCR 文字识别 突发式密集抽帧+区域匹配)：只比对同一持久文字区(招牌/工牌/横幅/水印/UI)"
                 "在~0.12s 内相邻帧的文本——**对白字幕逐句更换属正常、已排除不计入**；且已滤除低置信 OCR 幻觉"
                 "(区域须至少一帧被高置信识别为真实文字才纳入)，故 n_* 均为可信真实文字区。各 n_*/ratio/edit 字段见下，"
                 "stable_examples 给出保持稳定(无形变/乱码)的持久文字区示例、"
                 "unstable_examples 给出被标记的区域文本序列与旗标(形变/乱码/闪烁)及 min_conf/max_conf。",
    "asr_wer": "语音转写+台词准确+音质+声纹：transcript=转写文本、n_segments=分段数；"
               "target_dialogue_excerpt=从 prompt 提取的目标台词、cer/wer=台词错误率；"
               "dnsmos/speaker_consistency/cross_shot_voiceprint 见下。",
    "audio_events": "音频事件检测(PANNs)：audio_events=检出事件标签、n_events=事件数。",
    "syncnet": "声画同步(SyncNet/LatentSync 专家模型算唇形-语音对齐)：sync_c/sync_d/av_offset_frames 见下。",
    "dialogue_align": "对白保真(剧本↔分镜/ASR 对齐)：matched_ratio/verbatim_ratio=匹配/逐字保真(0~1 越高越保真)、"
                      "missing_lines=遗漏台词、altered_lines=被改台词、speaker_mismatches=说话人错配；"
                      "或 align_ratio=文本对齐度(0~1)。",
    "videophy": "物理常识评测(VideoPhy-2-AutoEval，7B 视频语言模型，专判生成视频的物理合理性)：videophy_pc="
                "物理常识分 1~5，越高越符合真实物理(重力/惯性/碰撞/质量与动量守恒)，越低=失重漂浮/穿模/"
                "形变/凭空出现消失等物理违例越多。注：该模型在动作中心视频上训练，短剧对话/静态场景略超其分布，"
                "请当作重要旁证，物理违例的最终判断仍以你对画面的观察为准。",
    "event_align": "事件覆盖/叙事顺序(剧本↔分镜)：coverage_ratio=事件覆盖率(0~1)、"
                   "order_consistency=顺序一致度(0~1，1=完全一致)、omitted_events=遗漏事件、"
                   "fabricated_shots=剧本无对应的镜头、order_issues=顺序问题。",
    "narrative_flow_audit": "叙事流畅度取证(按 S-C1 的七类问题形态客观抽取，只列事实、不含判分)：\n"
        "      · 跨场景硬切：scene_boundaries=每个跨场景/跨时间边界及其前后地点·时间、"
        "n_unbridged_boundaries/unbridged_boundaries=其中没有跨边界衔接的（has_bridge 已据 bridge_cues "
        "本地重算，新场首镜自己的建场描写不计为衔接）、bridged_boundary_ratio=有衔接的边界占比；\n"
        "      · 段落内衔接断裂：broken_links/n_broken_links/broken_link_kinds，kind 分插入镜头打断段落、"
        "漏铺垫物料致突兀(missing 字段写明剧本里有而分镜漏掉的物料)、转折跳得太快、因果接不上；\n"
        "      · 镜内顺序：internal_order_issues/n_internal_order_issues=同一镜内对白与动作先后颠倒、"
        "或台词与画面分离（注意这是镜内口径，与「分镜事件序 vs 剧本」无关）；\n"
        "      · OS 错位：os_placement_issues/n_os_placement_issues=独白内容不属于该镜场景、OS 遗漏致"
        "转折突兀、内心独白与对白混淆、说话人不在画面；\n"
        "      · 低频项：mixed_size_shots=单镜内景别混写（相邻镜头间的景别跳变不在此列、不是问题）、"
        "early_reveals=提前泄露后文反转、redundant_narration/redundant_narration_ratio=无效描写及占比。\n"
        "      空列表=该类未命中。这些只是抽取到的事实，是否构成扣分、扣多少，一律按本维度 guide 的"
        "定档规则判断；不要把各类命中数逐条相加当作扣分依据。",
    "shot_stats": "拍摄节奏(逐镜动作统计)：shot_count=镜头数、actions_per_shot_mean=每镜动作数均值、"
                  "overloaded_shots=一镜塞多动作、too_fragmented=是否过碎、pacing_note=节奏说明。",
    "emotion_beats": "情绪外化捕捉(S-C3；LLM 逐情绪节点抽分镜原文，八通道分【听】台词承载情绪/语气语调/"
                     "内心独白/音效配乐 与【视】肢体动作/面部神态/景别运镜/光影氛围)："
                     "emotion_beats=逐节点明细，每条含 shot_nos(承载镜头)、emotion(情绪走向)、"
                     "hit_channels(该节点命中的通道→分镜原文)、missing_channels(该节点没有的通道)、"
                     "n_audio_channels/n_visual_channels(命中的听觉/视觉通道数)、verdict(视听双通道外化/"
                     "仅视觉外化/仅听觉外化/几乎无外化)、strength(外化力度 强/中/薄)；"
                     "thin_beats=写了外化但笼统单薄的节点（只有泛泛特写、无具体微表情/肢体、"
                     "情绪高点无递进光影），附 strength_reason 说明薄在哪——**「写了」不等于「演得出来」，"
                     "判分时这一项与『完全没写』同等重要**；dialogue_only_beats=只靠台词或内心独白直说、"
                     "无神态/动作/镜头/光影承接的节点；flat_beats=八通道全无的平铺直叙节点；"
                     "overwrought_beats=情绪形容词与氛围渲染堆砌但无可拍表演设计的「用力过猛」节点；"
                     "weakened_beats=剧本情绪基调在分镜里被写淡/写偏的节点；"
                     "conflict_arrangement_issues=冲突或情绪转换铺排混乱处；各 ratio/mean 字段见下。"
                     "注意：通道抽取严格以分镜写了什么为准（剧本有而分镜没写不算），"
                     "但『抽到』只代表写了、不代表写得好——外化力度是否够仍以你的整体判断为准。",
    "supplement_audit": "补充适度性取证(S-B2；LLM 对照剧本抽分镜的额外补充与补充缺口)：三部分——"
                        "① 多余细节 redundant_supplements=逐条冗余补充(kind 六类：重复复述人物外貌/"
                        "无依据风格运镜术语/过细环境光影描写/过细器物表情细节/与剧本冲突的臆造/"
                        "多余画面破坏连贯或泄露反转)，redundant_kind_counts=各类计数，"
                        "repeated_appearance_shots=重复复述人物外貌的镜头号，"
                        "style_boilerplate_terms=通篇堆砌的成套运镜/风格术语及其覆盖镜头数，"
                        "contradictions=与剧本冲突的臆造或破坏连贯/泄露反转处；"
                        "② 转场衔接 scene_boundaries=每个跨场景/跨时间边界及其命中的衔接要素"
                        "(淡入淡出/过渡空镜/光影渐变/音效/动作或对白衔接/时间地点交代)，"
                        "unbridged_boundaries=一个衔接要素都没补的硬切边界；"
                        "③ 关键补充缺口 missing_key_supplements=剧本未写明、影响可拍性、分镜也没补的要素"
                        "(站位/动线/人物表演/空间关系/光线氛围/环境交代/镜头调度)。各计数/占比字段见下。"
                        "注意：这些是客观抽取，「有多余细节」本身不等于要压低分——请按本维度 guide 的"
                        "定档规则判断：冗余只影响文本简洁度，真正决定档位的是补充有没有妨碍拍摄"
                        "（关键要素缺补）或破坏一致性（与设定冲突的臆造）。",
}

# ② 字段级：数值指标的口径与方向（高低代表什么）。
_METRIC_GLOSSARY: Dict[str, str] = {
    # 技术画质
    "sharpness_laplacian": "sharpness_laplacian：拉普拉斯方差清晰度（相对量、无固定量纲，随分辨率/内容变化），越高越锐利、很低=模糊/失焦；仅供同片横向比较",
    "brightness": "brightness：平均亮度 0~255（约 <40 偏暗、40~220 正常、>220 偏曝）",
    "contrast": "contrast：对比度（灰度标准差，相对量、无固定量纲），越高对比越强、很低(约<25)=灰蒙发闷；仅供同片横向比较",
    "motion_mean": "motion_mean：相邻帧平均运动幅度 0~1，越大动作越剧烈；≲0.02 近乎静止(幻灯片感)、0.05~0.3 正常运动、>0.5 剧烈",
    "motion_min": "motion_min：相邻帧最小运动幅度 0~1，≲0.01=存在几乎静止的片段",
    "dover_technical": "dover_technical：DOVER 技术质量原始分（约 0 附近的相对量、无固定量纲），越高画面越干净；仅供横向比较，绝对水平以 dover_overall 为准",
    "doverpp_technical": "doverpp_technical：DOVER++ 技术质量单维分（相对量、约 0 附近、无固定量纲；head 专门对齐技术 MOS，比 dover_technical 更可靠），越高画面越干净；仅供同片横向比较",
    "doverpp_aesthetic": "doverpp_aesthetic：DOVER++ 美学质量单维分（相对量、约 0 附近、无固定量纲；head 专门对齐美学 MOS，比 dover_aesthetic 更可靠），越高越好看；仅供同片横向比较",
    "dover_overall": "dover_overall：DOVER 综合质量分 0~1（sigmoid 融合），越高越好；≳0.75 高质量、0.35~0.75 中等、<0.3 低质",
    "n_cuts": "n_cuts：全片检测到的镜头硬切次数（正反打/多镜拼接会较多），本身是剪辑/运镜信号、非画面运动；判画面运动幅度请看 motion_mean",
    "n_shots": "n_shots：镜头段数（=n_cuts+1）",
    "cut_rate": "cut_rate：切镜频率 cuts/min；≲6 慢/少切、6~20 常规短剧、20~40 偏快切、>40 过碎（是否合理需结合剧情节奏与指令）",
    "asl": "asl：平均镜头时长 Average Shot Length(秒)=时长/镜头段数；≳4s 舒缓、1.5~4s 常规、<1.5s 快切/碎剪",
    "cut_times": "cut_times：各硬切时刻(秒)列表，供对照重点戏是否被一带而过/过场是否拖沓",
    # 物理常识（VideoPhy-2-AutoEval，1~5）
    "videophy_pc": "videophy_pc：VideoPhy-2 物理常识分 1~5，越高越符合物理规律（无失重漂浮/穿模/惯性异常/凭空出现）；≳4 物理可信、3 轻微违例、≤2 明显物理违例",
    # 美学
    "dover_aesthetic": "dover_aesthetic：DOVER 美学原始分（约 0 附近的相对量、无固定量纲），越高越好看；仅供横向比较，绝对水平以 dover_overall 为准",
    # 风格一致（CSD 余弦相似度 0~1）
    "style_consistency_mean": "style_consistency_mean：CSD 风格一致（仅同场景帧对的余弦均值）0~1，越高画风越统一；≳0.85 高度统一、0.65~0.85 略有差异、<0.6 画风明显突变；跨场景切换不计入。⚠ 若本工具同时给出 style_consistency_within_shot_mean，**请以那一项为主口径**：本合并值把跨机位的帧对也算了进去，会随切镜数被系统性拉低（镜头段数越多、两者差距越大），照它定档等于按切镜数扣分",
    "style_consistency_min": "style_consistency_min：同场景帧对中风格最差的一对 0~1，越低=某处画风突变；<0.6 存在明显突变点。⚠ 有镜头段拆分时这一对通常正是跨机位对，请改看 style_consistency_within_shot_min",
    "scene_groups": "scene_groups：同场景分组（画面序号，1 起始；默认由评测 VLM 判定，来源见 scene_group_source），如 [[1,2],[3]] 表示 1、2 同场景、3 另一场景",
    "n_scenes": "n_scenes：判定出的场景数；越多说明画面跨越的场景越多",
    "scene_group_source": "scene_group_source：场景分组来源（vlm(...)=评测 VLM（如 Gemini）判定，为默认来源；dino-thrX=VLM 不可用时的 DINOv3 阈值兜底；qwen3-omni=仅在配置了 DRAMACHAIN_QWEN_OMNI_URL 时由 Qwen3-Omni 优先判定）",
    "n_same_scene_pairs": "n_same_scene_pairs：同场景内可比帧对数；为 0 表示各帧分属不同场景、风格一致性未跨场景比较",
    # 机位拆分（cut_detect 硬切时刻切出的镜头段）——场景分组认不出机位变化，故另行拆开
    "n_cut_shots": "n_cut_shots：本片被 cut_detect 硬切时刻切出的镜头段数（参与比对的帧覆盖到的段数）；>1 说明同一场景里换过机位，故一致性另按镜头内/跨镜头分开报",
    "n_within_shot_pairs": "n_within_shot_pairs：同场景帧对中【属于同一镜头段】的对数（机位未变，画面本应几乎一致）",
    "n_cross_shot_pairs": "n_cross_shot_pairs：同场景帧对中【跨镜头段】的对数（中间有硬切、机位/景别已换，画面本就应有差异）",
    "style_consistency_within_shot_mean": "style_consistency_within_shot_mean：**同一镜头段内**的风格一致 0~1。这是判画风漂移的主口径——机位没变，画风就不该变；≳0.9 稳定、0.75~0.9 略有漂移、<0.7 同机位内画风明显突变（真缺陷）",
    "style_consistency_within_shot_min": "style_consistency_within_shot_min：同镜头段内风格最差的一对 0~1，越低=某个机位内部画风突变",
    "style_consistency_cross_shot_mean": "style_consistency_cross_shot_mean：**跨镜头段**的风格一致 0~1。正反打/换景别本就带来构图与光位差异，此值偏低是切镜的正常代价，**不应据此扣分**；仅当它同时远低于同类样本、且画面确有换风格（如实拍转动画、色调体系整体改变）才算缺陷",
    "style_consistency_cross_shot_min": "style_consistency_cross_shot_min：跨镜头段风格最差的一对 0~1，低值多因机位/景别差异，需结合画面确认是否真为画风切换",
    "style_ref_sim": "style_ref_sim：与参考图风格相似度（CSD 余弦）0~1，越高越贴合指定画风；≳0.8 贴合、0.6~0.8 一般、<0.6 画风偏离",
    # 身份/外观一致（DINOv3 余弦 0~1；ArcFace 人脸余弦 0~1）——**仅同一角色内比较**
    "identity_source": "identity_source：身份取证方式（reid-osnet/dinov3-crop+face-anchor=逐人裁剪，人脸质量门控后 ArcFace 平均连接聚类做身份主干、Re-ID/OSNet 体态给无脸裁剪补面，+qwen3-omni/vlm-arb=再经 VLM 对代表裁剪仲裁纠正误并/误拆；dino-whole+…=检不到人时整图分组兜底）。face_thr/body_thr 为同人聚类阈值",
    "n_appearance_identities": "n_appearance_identities：按人像外观聚类判出的【复现】主要角色数（每帧只取最大的前几个人、且只统计出现≥2次的簇，已剔除背景群演/一闪而过的单例）；这是可跨镜比对的主体数，非画面里所有出现过的人",
    "n_transient_singletons": "n_transient_singletons：只出现一次的人像裁剪数（多为背景路人/群演/一闪而过），不计入角色数、不参与一致性比对",
    "n_subject_crops": "n_subject_crops：从各画面裁出的人物总数（每帧前 K 大主体、已滤背景小框）",
    "identity_groups": "identity_groups：整图兜底路径下的同角色分组（画面序号，1 起始），如 [[1,3],[2]] 表示 1、3 同一角色、2 是另一角色",
    "n_identities": "n_identities：整图兜底路径判出的不同角色数",
    "n_same_identity_pairs": "n_same_identity_pairs：同角色内可比对数（人像对或帧对）；为 0 表示检出的角色各不相同、身份一致性未跨角色比较（应交 VLM）",
    "dino_consistency_mean": "dino_consistency_mean：**同一角色**体态外观一致（Re-ID/OSNet 余弦均值，缺权重回退 DINOv3；仅同角色的人像对，身份由人脸主干+VLM 仲裁确定）0~1，越高该角色越稳定；越低=同一角色像换了装/换了人；不同角色不计入（以校准锚点为准）。⚠ 若本工具同时给出 dino_consistency_within_shot_mean，**请以那一项为主口径**：本合并值把跨机位的人像对也算了进去，会随切镜数被系统性拉低，照它定档等于按切镜数扣分",
    "dino_consistency_min": "dino_consistency_min：同一角色人像对中体态外观最差的一对 0~1，越低=该角色某处像换了装/换了人（存在突变点）。⚠ 有镜头段拆分时这一对通常正是跨机位对，请改看 dino_consistency_within_shot_min",
    "dino_consistency_within_shot_mean": "dino_consistency_within_shot_mean：**同一镜头段内**同角色的体态外观一致 0~1。判换装/换人的主口径——机位没切，戏服与体态就不该变；越低=同一机位里角色真的变了（真缺陷）",
    "dino_consistency_within_shot_min": "dino_consistency_within_shot_min：同镜头段内同角色最差的一对 0~1，越低=某机位内部角色外观突变",
    "dino_consistency_cross_shot_mean": "dino_consistency_cross_shot_mean：**跨镜头段**同角色的体态外观一致 0~1。换机位后景别/角度/光位都变（全身→半身、正面→侧背），体态相似度天然下降，**不应据此扣分**；只有当跨镜头明显换了戏服/发型/体型才算不一致",
    "dino_consistency_cross_shot_min": "dino_consistency_cross_shot_min：跨镜头段同角色最差的一对 0~1，低值需结合画面确认是景别变化还是真换装",
    "dino_ref_sim": "dino_ref_sim：生成人像与参考图 DINOv3 相似度（每个生成人像取与参考里最像的一个再求均值，强制比对）0~1，越高越像参考主体；≳0.9 很像、0.7~0.9 一般、<0.6 偏离参考",
    "face_sim_mean": "face_sim_mean：**同一角色**人脸相似度（ArcFace 余弦均值；已做人脸质量门控[置信/尺寸/偏航]并按同人阈值平均连接聚成角色后仅同簇人脸对）0~1，越高该角色的脸越稳定；≳0.60 稳定、0.46~0.60 存疑、<0.40 同一角色像换了脸；图内多角色/不同角色不互相计入。⚠ 若本工具同时给出 face_sim_within_shot_mean，**请以那一项为主口径**：本合并值把跨机位的人脸对也算了进去（换机位后偏航角/景别变化会拉低 ArcFace 余弦），会随切镜数被系统性拉低",
    "face_sim_min": "face_sim_min：同一角色人脸对中最差的一对 0~1，越低=该角色某处像换脸；<0.35 存在明显换脸点。⚠ 有镜头段拆分时这一对通常正是跨机位对，请改看 face_sim_within_shot_min",
    "face_sim_within_shot_mean": "face_sim_within_shot_mean：**同一镜头段内**同角色的人脸相似度 0~1。判换脸的主口径——机位没切，脸就不该变；越低=同一机位里脸真的漂了（真缺陷）",
    "face_sim_within_shot_min": "face_sim_within_shot_min：同镜头段内同角色人脸最差的一对 0~1，越低=某机位内部出现换脸点",
    "face_sim_cross_shot_mean": "face_sim_cross_shot_mean：**跨镜头段**同角色的人脸相似度 0~1。换机位后偏航角/景别/光位变化会拉低 ArcFace 余弦，**不应据此扣分**；判跨镜换脸需明显低于同类样本且画面可见五官改变",
    "face_sim_cross_shot_min": "face_sim_cross_shot_min：跨镜头段同角色人脸最差的一对 0~1，低值多因侧脸/远景，需看画面确认",
    "n_face_within_shot_pairs": "n_face_within_shot_pairs：同角色人脸对中属于同一镜头段的对数",
    "n_face_cross_shot_pairs": "n_face_cross_shot_pairs：同角色人脸对中跨镜头段的对数",
    "n_same_identity_face_pairs": "n_same_identity_face_pairs：同角色内有脸可比的人脸对数；为 0 表示无同角色人脸对（face_sim 未计算，如各图各不同人或仅单脸）",
    "n_face_identities": "n_face_identities：按人脸聚类判出的【复现】主要角色数（每帧只取最大的前几张脸、且只统计出现≥2次的簇，已剔除背景侧脸/一闪而过的单例）；非画面里所有露脸过的人",
    "n_transient_face_singletons": "n_transient_face_singletons：只出现一次的人脸簇数（多为背景/侧脸/一闪而过），不计入角色数、不参与人脸一致性比对",
    "n_grid_cells": "n_grid_cells：本样本是宫格图（如 grid2v 的 2×2），已按中缝拆成这么多子格，"
                    "上面的跨图一致性指标就是在【各子格之间】算的——即「宫格内跨图一致」的口径，"
                    "不是拿整张拼图和别的图比",
    "n_faces_total": "n_faces_total：所有画面累计检测到的人脸总数（含图内多角色）",
    "n_faces_used": "n_faces_used：通过质量门控（置信/尺寸/偏航）后用于身份主干的人脸数；远小于出镜脸数说明多为侧脸/糊脸/小脸，身份判定更依赖体态与 VLM 仲裁",
    # ⚠ AI 生成图与设定卡的 ArcFace 余弦天然远低于「真人同人照片」，通用人脸识别的绝对阈值不适用。
    # 故这里只给方向、把定档交给下面的参考档位（_METRIC_ANCHORS）。
    "face_ref_sim": "face_ref_sim：生成画面各人脸与参考图（设定卡）人脸的相似度（每张生成脸取与所有参考脸最像的一个再求均值）0~1，越高整体越贴合设定角色（含混入的非目标路人会拉低）；本域绝对值天然偏低，【不要按通用人脸识别的阈值理解】，只看下面的参考档位",
    "face_ref_max": "face_ref_max：生成画面里与参考最像的那张脸的相似度 0~1；用于判断「至少有一张脸像设定角色」，同样不要按通用人脸识别的阈值理解——明显高于本图的 face_ref_sim 说明目标角色确有出现、只是被其他路人脸拉低了均值",
    "n_ref_identities": "n_ref_identities：参考图里按人脸聚出的角色数（多角色设定卡时>1）",
    "n_faces_med": "n_faces_med：每帧人脸数中位",
    # 场景一致（DINOv3 余弦 0~1）——**仅同一场景组内比较**
    "scene_consistency_mean": "scene_consistency_mean：**同一场景**内背景一致（DreamSim 感知相似度均值=1-DreamSim 距离，仅同场景帧对）0~1，越高该场景越稳定；≳0.9 稳定、0.8~0.9 轻微变化、<0.7 同一场景内背景/道具/色调突变；正常换场景不计入（DreamSim 比裸 DINO 更贴近人眼判断）。⚠ 若本工具同时给出 scene_consistency_within_shot_mean，**请以那一项为主口径**：本合并值把同一场景里换机位的帧对也算了进去，会随切镜数被系统性拉低",
    "scene_consistency_pairwise_min": "scene_consistency_pairwise_min：同一场景帧对中 DreamSim 相似度最差的一对 0~1，越低=某场景内背景/道具/色调突变；<0.7 存在明显突变（跨场景切换已排除、不计入）。⚠ 有镜头段拆分时这一对通常正是跨机位对，请改看 scene_consistency_within_shot_min",
    "scene_consistency_within_shot_mean": "scene_consistency_within_shot_mean：**同一镜头段内**的场景一致 0~1。判背景/道具穿帮的主口径——机位没动，陈设就不该变；越低=同一机位里背景/道具/色调真的变了（真缺陷）",
    "scene_consistency_within_shot_min": "scene_consistency_within_shot_min：同镜头段内场景最差的一对 0~1，越低=某机位内部背景/道具突变",
    "scene_consistency_cross_shot_mean": "scene_consistency_cross_shot_mean：**跨镜头段**的场景一致 0~1。同一场景换机位（正反打/推近/过肩）拍到的本就是不同角落，此值偏低是正常的，**不应据此扣分**；只有当跨镜头画面呈现的明显是【另一个地点】（陈设体系、户型、时段全变）才按场景不一致论",
    "scene_consistency_cross_shot_min": "scene_consistency_cross_shot_min：跨镜头段场景最差的一对 0~1，低值需结合画面确认是「换机位」还是真「换了地方」",
    "scene_ref_sim": "scene_ref_sim：与参考场景图 DreamSim 感知相似度 0~1，越高越贴合指定场景；≳0.85 贴合、0.7~0.85 一般、<0.7 偏离参考场景",
    # 计数/分割
    "n_objects_median": "n_objects_median：YOLO(COCO 80 类)目标数中位（词表外主体检不到，0 不代表无主体）",
    "n_objects_max": "n_objects_max：YOLO 目标数最大值",
    "n_person_median": "n_person_median：检测人数中位",
    "class_counts_total": "class_counts_total：按 COCO 类别的计数汇总（空={}表示未识别到任何已知类别）",
    "n_masks_median": "n_masks_median：SAM 分割区域数中位（类别无关，仅表示可分多少块，≠主体数）",
    "n_masks_max": "n_masks_max：SAM 分割区域数最大值（≠主体数）",
    # 构图/砍头（比例 0~1）
    "n_person_frames": "n_person_frames：YOLO 检出人的帧数（=0 则未检到人，下列构图指标为空、无从计算）",
    "subject_edge_touch_ratio": "subject_edge_touch_ratio：主体框贴边比例 0~1，越高越可能被画面边缘裁切；≲0.15 基本正常、0.15~0.4 部分贴边、>0.4 频繁贴边/疑似裁切",
    "subject_top_cut_ratio": "subject_top_cut_ratio：主体砍头比例 0~1（姿态关键点判：肩在画面内但头部关键点鼻/眼/耳全缺→砍头，非纯 bbox 顶边贴边，误报更少）；≲0.1 基本正常、0.1~0.3 偶发砍头、>0.3 频繁砍头",
    "subject_area_frac_mean": "subject_area_frac_mean：主体面积占比 0~1，≲0.05 主体太小/太远不突出、0.1~0.5 合适、>0.7 主体占满/过近",
    # 人体结构（比例 0~1）
    "structure_anomaly_ratio": "structure_anomaly_ratio：人体结构异常比例 0~1，越高越可能肢体/关键点崩坏；≲0.1 基本正常、0.1~0.3 偶发异常、>0.3 频繁崩坏",
    "kp_completeness_mean": "kp_completeness_mean：关键点完整度 0~1，越高越完整；≳0.85 完整、0.6~0.85 偶有缺失、<0.6 明显缺肢/遮挡",
    "limb_asymmetry_mean": "limb_asymmetry_mean：左右肢体不对称度（相对量，正常人体接近 0），越高越可能畸形/结构错乱；很低=基本对称、明显偏大=疑似畸形",
    "kp_out_of_bounds_mean": "kp_out_of_bounds_mean：关键点越界比例 0~1，越高越可能结构错位；≲0.1 基本正常、>0.3 明显错位",
    "n_persons_median": "n_persons_median：pose 检出人数中位",
    # 朝向/雷同
    "facings": "facings：各帧主体朝向（left/right/front，用于越轴判断）",
    "n_flips_LR": "n_flips_LR：左右朝向翻转次数（计数），0~1 次多为正常运镜、≥3 次频繁翻转→疑似越轴/朝向跳变",
    "frame_dup_ratio": "frame_dup_ratio：画面雷同比例（phash）0~1，越高重复/复制粘贴/静止感越强；≲0.1 基本无重复、0.1~0.3 有一定雷同、>0.4 严重复制粘贴/静止",
    "acp_var": "acp_var：ACP-Var 反贴图（主体姿态相对参考图的多样性，YOLO-pose 近似 DWPose）0~1，"
               "越高越非贴图（姿态随剧情自然变化）；≲0.15 姿态几乎不变→疑似2D贴纸/复制粘贴、0.15~0.4 变化偏小、"
               ">0.4 姿态变化充分。注：单独低值不能直接断定贴图（也可能剧情本就静态坐姿），需结合 motion/frame_dup 与 VLM 判人景融合",
    "acp_pose_sim_mean": "acp_pose_sim_mean：主体姿态与参考图的平均相似度 0~1（=1−acp_var），越高越像参考图姿态（贴图风险高）",
    "n_ref_poses": "n_ref_poses：ACP-Var 中检到可用人体姿态的参考图数",
    "n_pose_frames": "n_pose_frames：ACP-Var 中检到可用人体姿态、参与比对的生成帧数",
    # 帧图遵循（相似度 0~1）
    "dino_to_ref_mean": "dino_to_ref_mean：与给定参考帧 DINOv3 相似度 0~1，越高越遵循参考帧；≳0.93 高度遵循、0.7~0.93 大致遵循、<0.59 偏离参考帧",
    "ssim_to_ref_mean": "ssim_to_ref_mean：与参考帧 SSIM 结构相似 0~1，越高越贴合；≳0.8 高度贴合、0.5~0.8 中等、<0.4 差异大",
    # 文字/对白（比例/相似度 0~1）
    "max_edit_distance": "max_edit_distance：相邻帧 OCR 文字编辑距离 0~1，越大文字越不稳定/跳变；≲0.1 稳定、0.1~0.3 轻微变动、>0.4 明显不稳定/跳变",
    "max_region_edit_distance": "max_region_edit_distance：同一持久文字区在相邻帧内的文本编辑距离 0~1，越高=该区文字形变/乱码越重；0~0.1 稳定、0.1~0.3 轻微形变、>0.4 严重形变/乱码",
    "n_text_regions_persistent": "n_text_regions_persistent：检出的持久文字区数量（应保持稳定的招牌/工牌/横幅/水印/UI）",
    "n_stable_regions": "n_stable_regions：始终一致(无形变/乱码/低置信)的稳定持久文字区数量；越多说明画面文字越稳",
    "n_unstable_regions": "n_unstable_regions：发生形变/乱码的持久文字区数量",
    "n_flicker_regions": "n_flicker_regions：时有时无(闪烁)的文字区数量",
    "stable_region_ratio": "stable_region_ratio：稳定持久文字区占比 0~1，越高文字越稳定；≳0.9 基本全稳、0.7~0.9 大体稳、<0.6 稳定区偏少",
    "unstable_region_ratio": "unstable_region_ratio：不稳定持久文字区占比 0~1，越高文字越不稳定；≲0.1 稳定、0.1~0.3 部分不稳、>0.4 明显不稳定",
    "low_conf_ratio": "low_conf_ratio：低置信 OCR 文本占比 0~1，偏高(>0.3)可能伴随乱码/形变（辅助信号）",
    "align_ratio": "align_ratio：台词 vs 剧本文本对齐度 0~1，越高台词越保真；≳0.9 高保真、0.7~0.9 少量出入、<0.7 明显偏差",
    "matched_ratio": "matched_ratio：分镜台词与剧本匹配比例 0~1，越高越保真；≳0.9 高保真、0.7~0.9 少量出入、<0.7 明显偏差",
    # 情绪外化（S-C3；分母均为抽出的情绪节点数）
    "n_emotion_beats": "n_emotion_beats：从分镜抽出的情绪节点数（情绪高点/转折/冲突爆发/情绪释放/隐忍克制）；很少(≤2)说明分镜本身情绪起伏点不多，此时各占比的统计意义较弱",
    "channel_hit_counts": "channel_hit_counts：八个外化通道各被命中的节点数（听：台词承载情绪/语气语调提示/内心独白/音效配乐；视：肢体动作/面部神态/景别运镜/光影氛围）；若命中集中在「台词承载情绪+内心独白」而视觉四项接近 0，即典型的『靠台词直说、缺外化』",
    "av_channel_mean": "av_channel_mean：每个情绪节点平均命中的外化通道数 0~8，越高外化手段越丰富；≳4 手段充分、2~4 常规、<1.5 手段单薄（不必要求 8 通道齐全，够用即可）",
    "audio_channel_mean": "audio_channel_mean：每节点平均命中的听觉通道数 0~4（台词/语气/内心独白/音效）",
    "visual_channel_mean": "visual_channel_mean：每节点平均命中的视觉通道数 0~4（动作/神态/镜头/光影），越低=越少用画面把情绪演出来",
    "visual_externalized_ratio": "visual_externalized_ratio：有视觉外化（动作/神态/镜头/光影至少一项）的情绪节点占比 0~1，越高越好；≳0.9 普遍有画面承接、0.6~0.9 个别节点缺、<0.5 多数节点只靠说",
    "audio_externalized_ratio": "audio_externalized_ratio：有听觉外化（台词情绪/语气/内心独白/音效至少一项）的节点占比 0~1（此值高本身不是优点，需与 visual 对照看）",
    "av_both_ratio": "av_both_ratio：视听两方面都有外化设计的节点占比 0~1；≳0.85 每个节点都有视听手段、0.6~0.85 个别节点缺、<0.5 情绪外化明显不足。注意：这只统计『写没写』，写了不等于写得够——力度看 thin_ratio/strong_externalized_ratio",
    "tone_cue_ratio": "tone_cue_ratio：写明了语气/语调/音量/停顿提示的节点占比 0~1；很低(≲0.2)对应『台词缺乏语气、神态等情绪外化设计』",
    "thin_ratio": "thin_ratio：外化「薄」的节点占比 0~1——写了但笼统单薄（只有泛泛特写或一句概括性情绪形容，无具体微表情/肢体，或情绪高点全程一个景别、无递进光影）。「写了」不等于「演得出来」，此项与完全没写同等重要：≲0.15 基本扎实→可给 5；0.15~0.4 个别高点差一口气→4；>0.5 多数高点烘托不足→3 及以下",
    "strong_externalized_ratio": "strong_externalized_ratio：外化「强」（多手段叠加且有具体可拍的递进）的节点占比 0~1，越高情绪层次越足；≳0.5 情绪放大充分、0.2~0.5 常规、<0.15 全篇平实无高潮渲染",
    # 补充适度性（S-B2）
    "n_redundant_supplements": "n_redundant_supplements：抽出的冗余补充条数（绝对数受分镜篇幅影响，判分请看 redundant_per_shot 与 redundant_supplement_ratio）",
    "redundant_per_shot": "redundant_per_shot：每镜平均冗余补充条数，越高越冗余；≲0.5 基本克制、0.5~1.5 有一定冗余、>2 通篇堆砌。注意此值只反映文字冗余度，不反映可拍性受损；除非同时出现关键要素缺补或臆造，否则不构成降到 3 以下的理由",
    "redundant_supplement_ratio": "redundant_supplement_ratio：多余细节文字占分镜正文字数比例 0~1（LLM 估算），越高冗余越重；≲0.1 克制、0.1~0.3 有一定冗余、>0.4 冗余明显挤占正文",
    "boilerplate_max_shot_span": "boilerplate_max_shot_span：同一套运镜/风格修饰术语最多覆盖了几个镜头；接近总镜头数=通篇同质化堆砌。同 redundant_per_shot，属文字冗余而非可拍性问题",
    "n_style_boilerplate_terms": "n_style_boilerplate_terms：剧本未提及却被额外加上的成套摄影/运镜/风格术语种类数",
    "n_contradictions": "n_contradictions：与剧本设定冲突的臆造 / 破坏动作连贯或提前泄露反转的处数；这类比单纯冗余严重得多（伤一致性/产生幻觉），>0 时应实质影响定档",
    "n_scene_boundaries": "n_scene_boundaries：分镜中跨场景/跨时间的镜头边界总数（=需要转场衔接的位置数；为 0 表示全片同一时空、转场衔接不适用，勿据此扣分）",
    # 注：衔接要素清单里不含「在新场首镜写明时间地点」——那是建场描写、是硬切本身，
    # 两个取证工具都按此判定并在本地重算 has_bridge，字段释义须与之一致，否则判官会把硬切读成有衔接。
    "n_unbridged_boundaries": "n_unbridged_boundaries：完全没补任何跨边界衔接要素（淡入淡出/过渡空镜/光影渐变/声音跨镜承接/前后连续的动作或物件）的硬切边界数；新场首镜自身的时间地点与环境描写不算衔接",
    "bridged_boundary_ratio": "bridged_boundary_ratio：补了跨边界衔接要素的跨时空边界占比 0~1，越高时空过渡越顺；=1 全有衔接、0.5~1 部分缺、≲0.3 多段时空切换均为硬切",
    "n_shots_missing_key_supplement": "n_shots_missing_key_supplement：存在补充缺口（站位/动线/人物表演/空间关系/光线氛围/环境交代/镜头调度未补）的镜头数，含「一般」级",
    "n_shots_missing_critical": "n_shots_missing_critical：其中缺口被判为「关键」（不补就难以拍摄）的镜头数",
    "critical_missing_ratio": "critical_missing_ratio：有【关键】级补充缺口的镜头占比 0~1，这是判缺补的主指标；≲0.15 基本补齐→5~4；0.15~0.5 个别镜头难落地→3；>0.6 多数镜头站位/动线/表演都没交代、难以开拍→2~1",
    "shots_missing_key_ratio": "shots_missing_key_ratio：有任意级别补充缺口的镜头占比 0~1（含「一般」级）。注意：「一般」级缺口不妨碍开拍，此值偏高不宜据此压分——判分请以 critical_missing_ratio 为准",
    "verbatim_ratio": "verbatim_ratio：逐字保真比例 0~1，越高越贴原文；≳0.85 基本逐字、0.6~0.85 少量改写、<0.6 大量改写",
    # 语音/声画/音频
    "dnsmos": "dnsmos：DNSMOS 语音质量（sig/bak/ovr_mos，1~5，越高越好；干净语音 ovr 约 3.2）；ovr≳3.3 好、2.7~3.3 中等、<2.7 差（噪声/电音/发闷）",
    "cer": "cer：台词字符错误率（ASR 转写 vs prompt 目标台词，中文主用）0~1+，越低越准；≲0.1 基本念对、0.1~0.3 少量错漏字、>0.3 明显念错/漏字/串词（null=未提取到目标台词，改由 VLM 据 transcript 判）",
    "wer": "wer：台词词错误率（有词边界的语种才算，纯中文常为 null），越低越准；≲0.1 好、0.1~0.3 一般、>0.3 差",
    "speaker_consistency_mean": "speaker_consistency_mean：单条内声纹跨段相似度（余弦 0~1），越高音色越一致；≳0.85 一致、0.7~0.85 略有波动、<0.6 音色明显变化（疑似换音）",
    "speaker_consistency_min": "speaker_consistency_min：单条内声纹跨段相似度最差对 0~1，越低=某处音色变了；<0.6 存在明显换音点",
    "timbre_sim_to_first_mean": "timbre_sim_to_first_mean：单条内以首段为音色锚，后续各段 vs 首段声纹余弦均值（0~1，自参考 NAVA Timbre 代理，无外部参考语音时用），越高=音色自开场起稳定；≳0.78 稳定、0.54~0.78 略偏、<0.49 明显偏离开场音色（换音）",
    "timbre_sim_to_first_min": "timbre_sim_to_first_min：后续段中偏离首段音色最远的一段 0~1，越低=某处音色最偏离开场；<0.49 存在明显偏移点",
    "cross_shot_speaker_consistency_mean": "cross_shot_speaker_consistency_mean：先由 VLM 按同一角色给分镜分组，仅在同角色分镜间算整轨声纹余弦、每角色得一致性再跨角色取平均（0~1），越高同角色音色跨镜越稳；≳0.8 稳定、0.65~0.8 略漂、<0.6 疑似跨镜换音（忽男忽女/换配音）。speaker_grouped=false 时为未分组的全体两两回退值（粗信号）",
    "cross_shot_speaker_consistency_min": "cross_shot_speaker_consistency_min：同角色分镜间声纹相似度最差的一对 0~1，越低=某角色某两镜音色差最大；<0.6 存在跨镜音色突变点",
    "cross_shot_timbre_to_first_mean": "cross_shot_timbre_to_first_mean：各角色以首现分镜为音色锚，其余分镜 vs 首现声纹余弦（0~1，自参考 NAVA Timbre 代理），越高=同角色音色跨镜锚定在首现；≳0.78 稳定、0.54~0.78 略漂、<0.49 后续分镜音色明显偏离首现（换配音）",
    "cross_shot_timbre_to_first_min": "cross_shot_timbre_to_first_min：偏离首现音色最远的分镜 0~1，越低=某镜音色最偏离该角色首现；<0.49 存在跨镜音色突变点",
    "speaker_grouped": "speaker_grouped：跨镜声纹是否已由 VLM 按同一角色分组（true=仅同角色比较，可信；false=VLM 分组不可用、回退全体两两，粗信号）",
    "n_multi_shot_speakers": "n_multi_shot_speakers：出现在≥2 个分镜、可做跨镜音色比较的角色数",
    "cross_shot_dnsmos": "cross_shot_dnsmos：逐分镜整轨 DNSMOS 音质(ovr_mos)聚合——ovr_mos_mean 越高整体越好，ovr_mos_min 某镜最差值，ovr_mos_spread=max-min 越大=段间音质忽好忽坏（>0.8 明显不稳）；服务 MV-E1 跨段音质/音量一致",
    "sync_c": "sync_c：SyncNet/LatentSync 唇音对齐置信度（Sync-C），越高越同步（真人真声约 6~9）；≳5 同步良好、3~5 一般/存疑、<3 明显不同步",
    "sync_d": "sync_d：SyncNet/LatentSync 唇音特征最小距离（Sync-D），越低越同步（真人真声约 6~8）；≲8.5 同步良好、8.5~11 一般、>11 明显不同步",
    "av_offset_frames": "av_offset_frames：唇音时间偏移（帧@25fps，1 帧≈40ms），越接近 0 越同步；|offset|≲1 良好、2~3 轻微、>3(≈>120ms) 明显错位",
    "n_events": "n_events：检测到的音频事件数",
    # 事件/节奏（比例 0~1）
    "coverage_ratio": "coverage_ratio：剧本事件被镜头覆盖率 0~1，越高越全；≳0.85 覆盖全、0.6~0.85 少量遗漏、<0.6 遗漏较多",
    "order_consistency": "order_consistency：镜头顺序与剧本一致度 0~1，1=完全一致；≳0.8 基本一致、0.6~0.8 局部乱序、<0.6 顺序错乱较多",
    # S-C1 narrative_flow_audit 的计数字段（n_scene_boundaries / n_unbridged_boundaries /
    # bridged_boundary_ratio 与 S-B2 共用上面同名条目，勿重复定义——重名会静默覆盖）。
    "redundant_narration_ratio": "redundant_narration_ratio：与情节推进无关的无效描写占分镜正文字数比例 0~1，越低越干净；短剧分镜本就带氛围描写，≲0.15 属正常、0.15~0.3 略显繁琐、>0.3 才算明显挤占主线（经验参考）",
    "n_broken_links": "n_broken_links：段落内衔接断裂处数（插入镜头打断/漏铺垫物料/转折过快/因果接不上）",
    "n_internal_order_issues": "n_internal_order_issues：镜头内动作与念白先后颠倒、或念白与画面分离的处数（镜内口径，与分镜 vs 剧本的宏观事件序无关）",
    "n_os_placement_issues": "n_os_placement_issues：OS/画外音/内心独白位置错位的处数（内容不属该镜场景、OS 遗漏致转折突兀、独白与当众说出的话混淆）",
    "n_mixed_size_shots": "n_mixed_size_shots：单个镜头内同时写了多个互斥景别、导致该镜无法确定怎么拍的镜头数（相邻镜头之间的景别跳变不计入、也不是问题）",
    "actions_per_shot_mean": "actions_per_shot_mean：每镜动作数均值，过高=一镜塞多动作、过低=可能太碎",
    "too_fragmented": "too_fragmented：是否整体切分过碎（true=流水账风险）",
}


def _collect_keys(obj: Any, acc: set) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            acc.add(k)
            _collect_keys(v, acc)
    elif isinstance(obj, (list, tuple)):
        for x in obj:
            _collect_keys(x, acc)


# 逐条明细字段：这些字段的**每一条**（哪个镜头、原文是什么、缺了什么）本身就是判分依据，
# 300 字截断会只剩第一条，故给更宽的上限。仅列举确实以明细为主证的字段，避免整体 prompt 膨胀。
_DETAIL_FIELDS = {
    "emotion_beats", "dialogue_only_beats", "flat_beats", "overwrought_beats", "weakened_beats",
    "redundant_supplements", "scene_boundaries", "unbridged_boundaries",
    "missing_key_supplements", "contradictions",
}
_DETAIL_MAX = 2600


def _fmt_val(v: Any, limit: int = 300) -> str:
    """紧凑格式化字段值：浮点去尾零，dict/list 压成短 JSON（过长截断）。"""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        return f"{v:.3f}".rstrip("0").rstrip(".")
    if isinstance(v, (dict, list)):
        s = json.dumps(v, ensure_ascii=False)
        return s if len(s) <= limit else s[:limit - 3] + "…"
    return str(v)


def _metric_dir(k: str) -> str:
    """取字段方向说明（去掉前缀 'k：'，只留含义/方向部分）。"""
    g = _METRIC_GLOSSARY.get(k)
    if not g:
        return ""
    return g.split("：", 1)[1] if "：" in g else g


def _anchor_band(k: str, v: Any) -> str:
    """按校准锚点算该值落在的参考档位（含命中区间），供逐字段内联展示。"""
    a = _METRIC_ANCHORS.get(k)
    if not a or not isinstance(v, (int, float)) or isinstance(v, bool):
        return ""
    ge = re.search(r"≥([\d.]+)→5", a)
    if ge and v >= float(ge.group(1)):
        return f"参考档位 5/5 分（满分档，≥{ge.group(1)}）"
    for lo, hi, sc in re.findall(r"([\d.]+)~([\d.]+)→(\d)", a):
        if float(lo) <= v < float(hi):
            return f"参考档位 {sc}/5 分（该值落在 {lo}~{hi} 区间）"
    lt = re.search(r"<([\d.]+)→1", a)
    if lt and v < float(lt.group(1)):
        return f"参考档位 1/5 分（最低档，<{lt.group(1)}）"
    return ""


# 图阶段不注入的照片域 IQA 指标：Laplacian 方差是摄影清晰度的经典代理，DOVER 系一并屏蔽；
# 图阶段这些维度以判官对画面的直接观察为准。视频/成片阶段照常注入（其中不给参考档位的见下方
# _NO_BAND），由判官结合画面权衡。
_PHOTO_DOMAIN_IQA = {
    "sharpness_laplacian", "dover_technical", "dover_aesthetic", "dover_overall",
}

# 结构性记账字段：不是测量值，而是工具的入参或抽样计数，【恒为单一取值】（syncnet.vshift 恒 15
# 是 vshift 入参本身；n_grid_cells 恒 4 是宫格固定 2×2；n_audio_clips 恒 3 是切片计数；
# kp_out_of_bounds_mean 恒 0 —— 姿态模型本就把关键点裁到画面内，这个量按构造不可能非 0）。
# 它们对判分零信息，只占 prompt 并稀释真正的证据。
# 注意 n_frames 系列不在此列：它按阶段取 1/4/8，至少说明"看了几帧"，是证据强度信息。
_CONSTANT_BOOKKEEPING = {
    "vshift", "n_grid_cells", "n_audio_clips", "kp_out_of_bounds_mean",
}


def _suppressed_metrics(stage: str) -> set:
    out = set(_CONSTANT_BOOKKEEPING)
    if stage == "image":
        out |= _PHOTO_DOMAIN_IQA
    return out


# ═════════════════════ 不给参考档位（_METRIC_ANCHORS）的登记表 ═════════════════════
# 「参考档位」是唯一把工具数值【直接翻成 1~5 分】的机制：prompt 里写「参考档位 2/5 分」，且末尾
# 附一句「与各指标参考档位综合相差 ≥1 档请在 reason 里说明理由」。
# 下表登记的指标在对应阶段只给数值与方向说明、不附档位（处理方式同下面的宫格口径），由判官据画面定档。
_NO_BAND: Dict[str, Dict[str, str]] = {
    # 图阶段：scene/style_consistency_mean 的宫格样本已被下方 grid_scoped 豁免，
    # 仍登记以覆盖非宫格样本。行尾注释为该指标服务的维度。
    "image": {
        "face_ref_sim": "stage",              # →I-C1
        "dino_ref_sim": "stage",              # →I-C1 / →I-D1
        "face_sim_mean": "stage",             # →I-D1
        "dino_consistency_mean": "stage",     # →I-D1
        "scene_consistency_mean": "stage",    # →I-D3
        "style_consistency_mean": "stage",    # →I-D5
        "style_ref_sim": "stage",             # →I-D5
    },
    # 视频阶段：视频没有宫格豁免。
    "video": {
        "style_consistency_mean": "stage",    # →V-C3 / →MV-C3
        "style_ref_sim": "stage",             # →V-C3
        "scene_consistency_mean": "stage",    # →V-C2
        "face_ref_sim": "stage",              # →V-C1 / →V-B1
        "dover_overall": "stage",             # →V-A1
        "dino_consistency_mean": "stage",     # →V-C1
        "dino_ref_sim": "stage",              # →V-C1 / →V-B1
        "face_sim_mean": "stage",             # →V-C1
    },
}

# 成片阶段直接继承视频的登记表（同一批工具）。成片目前只路由 style_csd /
# identity_sim / scene_consistency / cut_detect，其余项属兜底——若某维度的 method 文案
# 把它们路由进来，档位也不会回到 prompt 里。
_NO_BAND["episode"] = dict(_NO_BAND["video"])

_NO_BAND_NOTE = {
    "stage": "本阶段该指标不给参考档位，只给实测值与方向——请据画面自行定档，不要照搬数值门槛",
    "multiref": "本范式给的是多张参考图，该相似度无唯一所指，"
                "故不给参考档位；请据画面自行判断",
}

# 按范式失效的指标：multiref2v 给的是【多张】参考图，"与参考图的风格相似度"本身没有唯一所指，
# 故该范式下 style_ref_sim 不给参考档位。
_NO_BAND_BY_PARADIGM = {"multiref2v": {"style_ref_sim"}}


def _no_band_metrics(stage: str, paradigm: str = "") -> Dict[str, str]:
    """该阶段/范式下【不给参考档位】的指标 → 理由代码（见 _NO_BAND_NOTE）。"""
    out = dict(_NO_BAND.get(stage, {}))
    for k in _NO_BAND_BY_PARADIGM.get((paradigm or "").strip().lower(), ()):
        out.setdefault(k, "multiref")
    return out


def _evidence_readout(evidence: Any, stage: str = "", paradigm: str = "") -> List[str]:
    """合并式呈现 evidence：逐工具、逐字段把「字段值 = 含义/方向 ｜ 参考档位」写在一行，
    避免「说明书 / 原始 JSON / 档位锚点」三段割裂、需自行对照而误读。

    stage：按阶段屏蔽不适用的指标（见 _PHOTO_DOMAIN_IQA）。
    paradigm：按任务范式去掉在该范式下失效的参考档位（见 _NO_BAND_BY_PARADIGM）。
    """
    if not isinstance(evidence, dict) or not evidence:
        return []
    skip = _suppressed_metrics(stage)
    no_band = _no_band_metrics(stage, paradigm)
    n_bands = 0                      # 实际印出的「参考档位」条数，决定末尾要不要补软约束说明
    out: List[str] = [
        "",
        "",
        "【客观工具取证结果（这些是分析工具对本样本的实测数据，是判分的客观依据）】:",
        "  读法：下面每行格式为「字段名 = 实测值 ｜ 该字段是什么、数值高低代表什么 ｜ 该值对应的参考评分档位」；"
        "请先逐项读懂每个数值的含义与方向，再结合画面综合判分。"]
    for tool, val in evidence.items():
        tg = _TOOL_OUTPUT_GLOSSARY.get(tool, "")
        head = f"  · [{tool}]" + (f" {tg}" if tg else "")
        if isinstance(val, dict) and val.get("source"):
            head += f"（source={val['source']}）"
        body: List[str] = []
        # 宫格子格口径：一致性指标的档位锚点面向【视频连续帧】
        # （style_consistency_mean ≥0.95 才算 5 分——连续帧近乎重复所以门槛很高），而宫格各子格
        # 本就是不同机位/构图的画面，相似度天然低一截，画风统一的宫格套帧口径也会被读成低档。
        # 故这里只给数值与方向、不给档位——否则等于把「全给 5 分」翻成同样错误的「全给 2 分」。
        grid_scoped = bool(isinstance(val, dict) and val.get("n_grid_cells"))
        for fk, fv in (val.items() if isinstance(val, dict) else []):
            if fk in ("available", "source") or fv is None or fk in skip:
                continue
            lim = _DETAIL_MAX if fk in _DETAIL_FIELDS else 300
            line = f"      - {fk} = {_fmt_val(fv, lim)}"
            d = _metric_dir(fk)
            if d:
                line += f" ｜ {d}"
            band = None if (grid_scoped or fk in no_band) else _anchor_band(fk, fv)
            if band:
                line += f" ｜ {band}"
                n_bands += 1
            elif fk in no_band and _METRIC_ANCHORS.get(fk):
                line += f" ｜ {_NO_BAND_NOTE[no_band[fk]]}"
            body.append(line)
        if not isinstance(val, dict):
            body.append(f"      = {_fmt_val(val)}")
        elif grid_scoped:
            body.append("      ※ 上面的一致性指标是在宫格【各子格之间】算的；现有档位锚点面向视频"
                        "连续帧、不适用于这一口径，故本工具只给实测值与方向、不给参考档位——"
                        "请据画面自行定档，不要照搬别处的数值门槛。")
        if body:                     # 整个工具的字段都被本阶段屏蔽 → 连表头一起不出现
            out.append(head)
            out += body
    if len(out) <= 4:                # 只剩表头没有任何取证字段
        return []
    # 若真的印出了参考档位，补一句软约束说明（放在读出之后，紧接参考档位语义）。
    # 判据用「实际印了几条档位」而不是「有没有命中锚点的字段名」：宫格口径下锚点被整块跳过，
    # 若仍按字段名判定，就会出现「通篇没有参考档位、却让判官对照参考档位说明理由」。
    if n_bands:
        out.append(
            "  ※「参考档位」是校准参考（非硬约束）：判分以你对画面的整体判断为准，"
            "但请把它当作重要旁证；若你的分数与各指标参考档位综合相差 ≥1 档，请在 reason 里说明理由，"
            "不要无理由拔高或压低。")
    return out


# ③ 评分校准锚点：客观质量/一致类指标的「数值→档位」大致对应，用于约束判分、防止指标中等却给满分。
#   dover_technical/dover_aesthetic 在 0 附近、量纲不稳，不作锚点。
#   完整度/对齐类（coverage/order/align/matched/verbatim）1.0 为语义理想，按「高值=优」的语义定档。
_METRIC_ANCHORS: Dict[str, str] = {
    "dover_overall": "dover_overall(DOVER 综合,0~1)：≥0.77→5；0.72~0.77→4；0.63~0.72→3；0.50~0.63→2；<0.50→1",
    # 一致性（余弦 0~1）。
    "style_consistency_mean": "style_consistency_mean(风格一致余弦,0~1)：≥0.95→5；0.94~0.95→4；0.90~0.94→3；0.54~0.90→2；<0.54→1",
    # 体态一致用 Re-ID/OSNet（缺则 DINOv3），身份主干=ArcFace 门控+平均连接。
    "dino_consistency_mean": "dino_consistency_mean(体态一致余弦,Re-ID/OSNet,0~1)：≥0.96→5；0.73~0.96→4；0.64~0.73→3；0.58~0.64→2；<0.58→1",
    "scene_consistency_mean": "scene_consistency_mean(场景一致,DreamSim 感知相似,0~1)：≥0.92→5；0.85~0.92→4；0.75~0.85→3；0.6~0.75→2；<0.6→1",
    "dino_to_ref_mean": "dino_to_ref_mean(与参考帧相似,DINOv3,0~1)：≥0.99→5；0.965~0.99→4；0.885~0.965→3；0.59~0.885→2；<0.59→1",
    "face_sim_mean": "face_sim_mean(人脸相似,ArcFace 余弦,0~1)：≥0.75→5；0.60~0.75→4；0.46~0.60→3；0.40~0.46→2；<0.40→1",
    # ── 「与参考图（设定卡）比对」三项：AI 生成图与设定卡的相似度天然低于真人同人照片，
    # 通用人脸识别的绝对阈值（如「≳0.6 很像、<0.35 不像」）不适用，绝对值低不等于不像。
    "face_ref_sim": "face_ref_sim(生成脸 vs 设定卡,ArcFace 余弦,0~1)：≥0.40→5；0.25~0.40→4；0.20~0.25→3；0.16~0.20→2；<0.16→1",
    "dino_ref_sim": "dino_ref_sim(生成人像 vs 设定卡,DINOv3,0~1)：≥0.87→5；0.71~0.87→4；0.55~0.71→3；0.51~0.55→2；<0.51→1",
    "style_ref_sim": "style_ref_sim(画风 vs 参考图,CSD 余弦,0~1)：≥0.95→5；0.88~0.95→4；0.61~0.88→3；0.56~0.61→2；<0.56→1",
    # 物理常识（VideoPhy-2-AutoEval 原生 1~5，近似线性映射到 5 档；作物理规律 V-D3 旁证）。
    "videophy_pc": "videophy_pc(VideoPhy-2 物理常识,1~5)：≥4.5→5；3.5~4.5→4；2.5~3.5→3；1.5~2.5→2；<1.5→1",
    # 完整度/对齐类：1.0 为语义理想，保留高值=优。
    "coverage_ratio": "coverage_ratio(事件覆盖率,0~1)：≥0.98→5；0.90~0.98→4；0.75~0.90→3；0.50~0.75→2；<0.50→1",
    "order_consistency": "order_consistency(顺序一致,0~1)：≥0.99→5；0.96~0.99→4；0.90~0.96→3；0.80~0.90→2；<0.80→1",
    "align_ratio": "align_ratio(台词对齐,0~1)：≥0.98→5；0.92~0.98→4；0.80~0.92→3；0.60~0.80→2；<0.60→1",
    "matched_ratio": "matched_ratio(台词匹配,0~1)：≥0.98→5；0.92~0.98→4；0.80~0.92→3；0.60~0.80→2；<0.60→1",
    "verbatim_ratio": "verbatim_ratio(逐字保真,0~1)：≥0.95→5；0.85~0.95→4；0.70~0.85→3；0.50~0.70→2；<0.50→1",
    # 自参考音色（NAVA Timbre 代理，resemblyzer 跨段/跨镜 vs 首现）。
    "timbre_sim_to_first_mean": "timbre_sim_to_first_mean(自参考音色,后段 vs 首段,0~1)：≥0.78→5；0.74~0.78→4；0.54~0.74→3；0.49~0.54→2；<0.49→1",
    "cross_shot_timbre_to_first_mean": "cross_shot_timbre_to_first_mean(自参考音色,各镜 vs 首现,0~1)：≥0.78→5；0.74~0.78→4；0.54~0.74→3；0.49~0.54→2；<0.49→1",
}


def _original_script(sample) -> str:
    """原始剧本正文（对照基准）。storyboard/episode 阶段的 meta_info.script 是原始剧本。

    - storyboard：被评内容是分镜 prompt（≠ 剧本）→ 注入剧本作对照。
    - episode：被评内容是成片视频，prompt 字段里塞的往往就是整段剧本；此时 script 仍是
      对照基准，应注入（供 O-A1 事件完成度等对照）。
    仅当剧本存在且非空时返回，否则返回空串。
    """
    mi = getattr(sample, "meta_info", None) or {}
    script = mi.get("script") or mi.get("original_script") or ""
    if not isinstance(script, str) or not script.strip():
        return ""
    return script.strip()


def character_bios_from_script(script: str) -> str:
    """从原始剧本正文里抽取【人物小传】小节（各角色应有的长相/发型/身形/服装等设定）。

    剧本结构约定：开头「【人物小传】…」，其后接「【场景设计】/【正文】」等小节。
    截取【人物小传】标题之后、到下一个【…】小节标题之前的正文；无该小节 → 空串。
    """
    if not script or "【人物小传】" not in script:
        return ""
    rest = script.split("【人物小传】", 1)[1]
    m = re.search(r"【[^】]{1,12}】", rest)              # 下一个小节标题（场景设计/正文…）
    body = rest[:m.start()] if m else rest
    return body.strip()


def _character_bios(sample) -> str:
    """本样本对应本集的人物小传：优先取 meta_info.character_bios（load 时按 drama+episode 回填给
    缺原始剧本的 video/image 样本），否则从自带原始剧本里抽取（storyboard/成片）。无则空串。"""
    mi = getattr(sample, "meta_info", None) or {}
    cb = mi.get("character_bios")
    if isinstance(cb, str) and cb.strip():
        return cb.strip()
    return character_bios_from_script(_original_script(sample))


def enrich_character_bios(rows: List[Dict[str, Any]]) -> None:
    """就地给样本回填本集人物小传：以 (drama_id, episode) 为键，从带原始剧本的样本
    （storyboard/成片）抽出【人物小传】，回填到同集缺剧本的样本（video/image）
    meta_info.character_bios。供跨 shot 角色一致等需「角色应有设定」作对照基准的维度使用。
    幂等；无匹配剧本则跳过（不报错）。"""
    idx: Dict[tuple, str] = {}
    for r in rows:
        mi = r.get("meta_info") or {}
        script = mi.get("script") or mi.get("original_script") or ""
        if not (isinstance(script, str) and script.strip()):
            continue
        bios = character_bios_from_script(script)
        if bios:
            idx.setdefault((mi.get("drama_id"), mi.get("episode")), bios)
    if not idx:
        return
    for r in rows:
        mi = r.get("meta_info")
        if not isinstance(mi, dict) or mi.get("script") or mi.get("character_bios"):
            continue                                     # 自带剧本或已回填 → 跳过
        bios = idx.get((mi.get("drama_id"), mi.get("episode")))
        if bios:
            mi["character_bios"] = bios


def _dur_bucket(dur: float, stage: str) -> str:
    """按片段时长给"松紧档"标签：短片段从严、长片段适当放松（避免越长错点越多反而越低分）。"""
    if stage == "episode":
        return "长片段（成片，请重点看整体而非逐帧挑错）"
    if dur <= 0:
        return "时长未知"
    if dur < 6:
        return "短片段（从严）"
    if dur <= 15:
        return "中等片段"
    return "长片段（对时长带来的偶发瑕疵适当放松）"


def _base_context_lines(sample, bc: Dict[str, Any]) -> List[str]:
    """把评分前统一测得的视频基础信息（时长/镜头切换/抽帧 fps）格式化为自然语言，
    注入【所有】视频/成片子维度 prompt，作为共享背景 + 长视频评分校准。"""
    stage = getattr(sample, "stage", "") or ""
    dur = float(bc.get("duration_sec") or 0)
    parts = []
    if dur > 0:
        parts.append(f"片段时长约 {dur:g}s")
    nseg = bc.get("n_video_segments")
    if nseg:
        parts.append(f"由 {nseg} 段视频拼接")
    shot_bits = []
    if bc.get("n_shots") is not None:
        shot_bits.append(f"约 {bc['n_shots']} 个镜头段")
    if bc.get("n_cuts") is not None:
        shot_bits.append(f"硬切 {bc['n_cuts']} 次")
    if bc.get("asl") is not None:
        shot_bits.append(f"平均镜头时长 {bc['asl']:g}s")
    if bc.get("cut_rate") is not None:
        shot_bits.append(f"切镜频率 {bc['cut_rate']:g} 次/分")
    lines = ["", "【视频基础信息（全维度共享 · 评分前统一测得，各维度请一并参考）】："]
    if parts:
        lines.append("· " + "；".join(parts) + "。")
    if shot_bits:
        ct = bc.get("cut_times") or []
        cut_str = ""
        if ct:
            shown = " / ".join(f"{float(t):g}" for t in ct[:12])
            total = bc.get("n_cuts") or len(ct)
            more = f" …等共 {total} 处" if (len(ct) > 12 or total > len(ct)) else ""
            cut_str = f"；硬切时刻(秒)：{shown}{more}"
        lines.append("· 镜头结构：" + "、".join(shot_bits) + cut_str
                     + "。镜头切换/正反打本身是一种运镜与剪辑动态（节奏感）——评【动态幅度/动态质感/运镜】"
                     "时应把它计入，勿仅因画面运动(motion_mean)小就判呆滞/幻灯片；而评【运动平滑】"
                     "时切镜≠卡顿。即『画面运动 motion_*』与『剪辑节奏 cut_*』是两类动态，"
                     "都要看、勿用一类否定另一类。")
    fps = _video_fps_for(sample)
    if fps:
        lines.append(f"· 送评抽帧：本视频以 {fps:g} fps 抽帧输入你分析（非原生逐帧连续播放）。"
                     "相邻抽样帧间的跳变可能来自抽帧或真实切镜，不要仅凭『帧间不连贯』就判『卡顿/PPT感』——"
                     "是否卡顿/静止结合运动指标(motion_mean/motion_min)与画面判断，是否错位以 SyncNet 为准。")
    lines += [
        f"【时长因素与长视频评分校准（重要）】：本片段属「{_dur_bucket(dur, stage)}」。"
        "请按『单位时长的质量』评价，而非可挑出的缺陷绝对数量：片段越长，生成难度越高、瑕疵越易累积，"
        "对因时长增加而偶发的、非致命的瑕疵适当宽容，切勿仅因视频更长、问题点更多就压低分数"
        "（避免『生成越长、错点越多、反而分越低』）；短片段则相应从严。",
    ]
    return lines


# 分镜图阶段专用的定档基准：通用的「默认基准 5 分、举不出缺陷就给 5」只在图阶段替换掉。
# 末条要求先给整图定档再逐维微调，避免各维度独立判分、彼此脱节。
_IMAGE_ANCHOR_LINES = [
    "【图阶段跨维度校准（校准尺度）】：",
    "· 先判断整张图在同类 AI 生成分镜图里的总体水平，再按本维度的清单核查结果在该档上下微调。",
    "· 同一张图的各维度不应彼此脱节：一张整体粗糙的图，很难在某个维度上单独优秀。",
]


# schema/_guides.py 生成的核查清单的段首标记：判官侧据此判断本维度是否真的附了清单
# （附了才要求「逐条报结论」）。两边靠这一个常量对齐，改文案时只需同步这里。
_CHECKLIST_MARK = "逐条核查清单"

# 附了清单的图阶段维度恒定注入：强制 reason 先逐条报出核查结论，再给分。
# 不用「4 分举一处优点、5 分举两处优点」这类写法——那等于给了模型一份满分配方：
# 「编两条优点」是语言模型永远能完成的生成任务。
# 逐条核查的判据是「画面某处有无某个具体缺陷」——可被图像否证，夸奖话术无法满足。
_IMAGE_CHECK_REPORT = (
    "· reason 必须【以逐条核查结论开头】，逐条对应上方【逐条核查清单】的序号，格式形如"
    "「①未命中：<依据>；②命中：<画面何处、具体什么问题>；③…」，清单有几条就写几条，"
    "缺条视为未完成核查；之后再写综合定档理由。",
    "· 『整体优秀 / 没发现明显缺陷 / 优于同类 / 与设定卡一致』这类概括【不能代替】逐条结论；"
    "给 5 分尤其要逐条写明未命中的依据（哪里放大看过、看到什么），而不是一句「均未发现问题」。",
)


def build_judge_prompt(req: JudgeRequest, media_kind: str) -> str:
    dim = req.dim
    rubric = dim.get("rubric", {})
    lines = [
        f"你是短剧生成质量评测子 agent。请只对单个维度【{dim['k']} {dim['name']}】"
        f"（评测轴 {dim.get('axis')}，标准化层 {dim.get('tier')}）给出 5 档评分。",
        "",
        *_rubric_lines(rubric),
    ]
    # 补充说明（逐镜检查要点与定档规则）+ 判分示例（few-shot），仅当该维度定义了才注入
    if dim.get("guide"):
        lines += ["【逐镜检查要点与定档规则】:", str(dim["guide"])]
    if dim.get("examples"):
        lines += ["【判分示例（照此标准打分并说明理由）】:", str(dim["examples"])]
    na_when = dim.get("na_when")
    if na_when:
        lines += ["【是否适用（先判 N/A 再打分）】:", str(na_when),
                  "  · 命中上述不适用条件 → 输出 {\"na\": true} 并在 reason 说明为何不适用（此时 score 置 null）；"
                  "未命中 → 正常按 rubric 打 1-5 分。"]
    lines += [
        f"【可选归因标签】(分数<5 时必须至少选一个): {dim.get('tags', [])}",
        f"【自动化方法提示】: {dim.get('method', '')}",
        "",
        f"【样本】stage={req.sample.stage} scope={req.sample.shot_scope} paradigm={req.sample.paradigm}",
        f"【随附媒体】{media_kind}"
        + ("（请按上面的划分判分）" if _REF_ATTACHED_MARK in media_kind
           else "（即被评测内容，请据此判分）"),
    ]
    # 全维度共享的视频基础信息（时长/镜头切换/抽帧 fps + 长视频评分校准）：master 评维前算一次挂到
    # media.base_context，此处对每个视频/成片维度统一注入（图片阶段无 base_context，自动跳过）。
    _bc = getattr(req.media, "base_context", None) if req.media is not None else None
    if _bc and req.sample.stage in ("video", "episode"):
        lines += _base_context_lines(req.sample, _bc)
    # 原始剧本作为对照基准注入（S-A 事件覆盖/对白保真、S-B2 补充适度、S-C1 叙事流畅、
    # O-A1 事件完成度等均需拿被评内容与原始剧本对照）。
    script = _original_script(req.sample)
    prompt = (req.sample.prompt or "")
    if script:
        lines.append(
            "【原始剧本（对照基准 · ground truth，非被评内容）】: "
            f"{_clip(script, _SCRIPT_MAX, '原始剧本')}")
    # 输入 / 被评测内容段（按阶段区分，避免把「输入指令」误标成「被评测内容」）：
    #   · storyboard：prompt 就是模型生成的分镜脚本，本身即被评测内容；
    #   · image/video/episode：prompt 是【生成输入】（指令/描述），真正被评测的是随附的图像/视频；
    #   · episode 阶段 prompt 常等于整段剧本，此时不重复堆剧本，直接指向随附成片。
    if script and prompt.strip() == script:
        lines.append("【被评测内容】: 见【随附媒体】（成片视频），请对照上方原始剧本判分")
    elif req.sample.stage == "storyboard":
        lines.append(f"【生成分镜脚本（被评测内容）】: {_clip(prompt, _PROMPT_MAX, '生成分镜')}")
    else:
        lines.append(
            "【生成 prompt / 剧本（生成输入 · 指令，非被评测内容；真正被评测的是上方【随附媒体】的图像/视频）】: "
            f"{_clip(prompt, _PROMPT_MAX, '生成prompt')}")
    # 角色一致类维度（如 MV-C1 角色跨shot一致）：注入本集【人物小传】作对照基准——各角色应有的
    # 长相/发型/身形/服装设定，判跨 shot 是否同一角色、服装是否稳定时以此为准（避免只凭画面互比、
    # 漏掉「本就该是这个样子」的信息）。video/image 样本自身无剧本，靠 load 时按 drama+episode 回填。
    if dim.get("use_bios"):
        bios = _character_bios(req.sample)
        if bios:
            lines.append(
                "【本集人物小传（角色设定对照基准 · ground truth，非被评内容）：各角色应有的"
                "长相/发型/身形/服装等设定，判跨 shot 是否同一角色、服装颜色款式是否一致时以此为准】: "
                f"{_clip(bios, _SCRIPT_MAX, '人物小传')}")
    # 事件完成探针：若取证前置已据剧本拆出关键事件清单，注入专门核对区块（非工具取证产物，
    # 单独呈现、不走下方通用取证读出），指导逐条对照成片核实完成率。
    evidence = dict(req.evidence or {})
    exp_events = evidence.pop("expected_events", None)
    ev_list = (exp_events or {}).get("events") if isinstance(exp_events, dict) else None
    if ev_list:
        lines.append("")
        lines.append("【事件完成核对清单（据剧本预先拆解的关键事件 · 对照基准，非被评内容）："
                     "请逐条对照随附成片视频核实每个事件是否真的演出、演完】:")
        for e in ev_list:
            if not isinstance(e, dict):
                continue
            imp = "关键" if str(e.get("importance", "")).lower().startswith("key") else "次要"
            lines.append(f"  [{e.get('id')}]({imp}) {e.get('event', '')}")
        if (exp_events or {}).get("notes"):
            lines.append(f"  备注：{exp_events['notes']}")
        lines += [
            "  核对方式：对上表每一条，判定它在成片中属于【完整演出 / 部分演出(只起头未演完或交代仓促) / "
            "缺失(没演) / 杜撰偏离(演了剧本没有的)】之一；关键事件权重更高。综合逐条结果估算整体事件完成率，"
            "并据完成率与主线连贯性按上方 rubric 定档；reason 里简述每条命中情况与总体完成率。",
        ]
    # 取证证据：仅当有真实工具信号时注入（占位/降级已在子 agent 过滤）。
    # 逐字段合并呈现「字段值 = 含义/方向 ｜ 参考档位」，避免说明与数值割裂而误读。
    if evidence:
        lines += _evidence_readout(evidence, req.sample.stage,
                                   getattr(req.sample, "paradigm", "") or "")
    _is_image = req.sample.stage == "image"
    # 「逐条报核查结论」只对真的注入了核查清单的维度提。图阶段仍有维度没有清单
    # （如 I-C3），对它们提清单只会让判官去找不存在的东西。
    _has_checklist = _is_image and _CHECKLIST_MARK in str(dim.get("guide") or "")
    if _has_checklist:
        _reason_ph = "<先按清单序号逐条给出「①未命中：… ②命中：…」的核查结论，再写综合定档理由>"
    else:
        _reason_ph = "<结合客观工具指标、逐条对照被评内容的详细分析理由>"
    if na_when:
        out_schema = ('{"score": <1-5 整数，或不适用时置 null>, "na": <true/false，不适用为 true>, '
                      '"confidence": <0-1 浮点>, "tags": [<归因标签字符串>], "reason": "' + _reason_ph + '"}')
    else:
        out_schema = ('{"score": <1-5 整数>, "confidence": <0-1 浮点>, '
                      '"tags": [<归因标签字符串>], "reason": "' + _reason_ph + '"}')
    lines += [
        "",
        "【打分硬性要求（对所有维度生效，务必遵守）】：",
        "· 若 score<5：reason 必须指出【具体、可核验】的缺陷——到底是哪个主体/属性/数量/镜头/帧/时间点出问题，"
        "或哪条指标不达标；并至少选一个归因标签。",
        "· 严禁用『按评分压缩原则 / 按要求向中心收缩 / 保守起见 / 一般不给满分 / 整体不错但仍扣一分 / 极低分』"
        "等无实据、套路化或人为往中间档或极端档拉的措辞来给分。分数只由画面/证据里的真实缺陷决定，不做任何人为分布调整。",
        # 压分条款：附了核查清单的图阶段维度恒定注入。
        *(_IMAGE_CHECK_REPORT if _has_checklist else ()),
        *([] if _is_image else
          ["· 若举不出任何具体缺陷、且证据支持逐项达标，就应给 5 分——不要无理由不给满分。"]),
        "",
        *(_IMAGE_ANCHOR_LINES if _is_image else [
            "【扣分与观感影响成正比（校准尺度，不要过严）】：",
            "· 扣分幅度要匹配该缺陷对【整体观感】的实际影响，而非一发现瑕疵就重扣。默认基准是 5 分，按影响向下调。",
            "· 轻微、不易察觉、局部或一闪而过、不影响理解与观看的小瑕疵：至多扣 1 档（给 4），不要因此打到 3 及以下。",
            "· 中等、能被注意到并小幅影响观感、但不破坏整体的问题：给 3。",
            "· 明显损害观感、反复出现、或致命/出戏的问题：才给 2 或 1。",
            "· 多个瑕疵时按对观感的综合影响定档，不要把每个小瑕疵逐一叠加扣分导致过低。",
        ]),
        "",
        "严格只输出 JSON（不要 markdown 代码块、不要多余文字）：",
        out_schema,
    ]
    return "\n".join(lines)


def _release_session(ctx) -> None:
    """回收 agent 工具在 ToolContext.session_store 里留下的带生命周期对象。

    判分结束时凡有 cleanup()/shutdown() 就调一次，失败只记日志、绝不影响判分结果。
    """
    store = getattr(ctx, "session_store", None) or {}
    for key, obj in list(store.items()):
        for meth in ("cleanup", "shutdown"):
            fn = getattr(obj, meth, None)
            if callable(fn):
                try:
                    fn()
                except Exception as e:  # noqa: BLE001
                    import logging
                    logging.getLogger(__name__).warning(
                        "回收 agent 工具资源 %s.%s() 失败: %s", key, meth, e)
                break
    store.clear()


# 判分链路里区分「喂给 VLM 的视频 URL」与「给 ffmpeg 系工具用的本地视频文件」。
_VIDEO_SUFFIXES = (".mp4", ".mov", ".mkv", ".webm", ".avi", ".flv", ".m4v")


def _looks_like_video(ref: str) -> bool:
    """该媒体引用是不是视频（据扩展名或 data URI 的 MIME 判；data:image/... 一律 False）。

    data URI 只看头部：整串 lower() 一份上百 MB 的内联视频既慢又白占内存。
    """
    s = str(ref or "")
    if s[:5].lower() == "data:":
        return s[:11].lower() == "data:video/"
    s = s.split("?")[0].split("#")[0].lower()
    return s.endswith(_VIDEO_SUFFIXES)


def _local_video_paths(media) -> List[str]:
    """样本已下载到本地的视频路径，按 shot 序；供 ToolContext.videos 用。

    prepare_sample_media 会把视频落到本地（media.video_path / media.shots[*].video_path），
    ffmpeg/OCR/ASR 系工具只能吃本地文件——远端 URL 交给 ffmpeg 会挂在网络上。
    """
    out: List[str] = []
    for sh in (getattr(media, "shots", None) or []):
        p = (sh or {}).get("video_path")
        if p and os.path.isfile(p) and p not in out:
            out.append(p)
    p = getattr(media, "video_path", None)
    if p and os.path.isfile(p) and p not in out:
        out.append(p)
    return out


def agent_tools_usage(n_videos: int = 0) -> str:
    """多轮工具的「用法」段。抽成函数供导出 prompt 模板等处复用，
    免得导出的模板与判官实际读到的文案各写一份、悄悄走偏。

    视频维度必须先讲清「抽帧才有 img_idx」：随附媒体是视频、没有可直接放大的静态图，
    模型若照图阶段的说法去 zoom(img_idx=0) 会拿不到图、白掉一轮。
    """
    if not n_videos:
        return ("\n用法：img_idx=0 为第一张图，多图时按序号选图，也可对工具产出的图再次调用；"
                "可分多次核对不同区域。")
    return ("\n用法：本维度被评对象是视频，随附媒体里没有可直接放大的静态图——"
            "要看清某个瞬间的画面细节，先用 video_extract_frame 在指定时刻（秒）抽一帧，"
            "它会返回该帧的 img_idx；之后 image_zoom_in / image_draw_bbox 等图像工具"
            "就能按这个 img_idx 放大或标注它，也可对放大产出的图再次调用。"
            + (f"本样本共 {n_videos} 段视频，抽帧工具默认取第 1 段；"
               "跨段比对请分别抽帧后逐一核对。" if n_videos > 1 else "")
            + "可分多次核对不同时刻。")


_ZOOM_TOOL = "image_zoom_in_tool_reason"
_TOOL_MAX_REPEAT = max(1, _env_int("DRAMACHAIN_AGENT_TOOL_MAX_REPEAT", 2))
_TOOL_TIMEOUT_S = max(5.0, float(_env_int("DRAMACHAIN_AGENT_TOOL_TIMEOUT", 120)))

# 各维度「该看哪里 + 用哪个工具怎么看」：引导里不提的工具，模型基本不会主动用。
# 故按维度写成多工具流程：先看哪、用什么工具、看出什么算问题。文案落点是该维度
# 需要重点核查的问题（未列出的维度用通用措辞）。工具是否真可用由 dim.agent_tools 决定，此处只写用法；
# 画质/风格类维度（pixel_sensitive）不会拿到改像素的工具，故其文案不提锐化与提对比度。
_TOOL_FOCUS: Dict[str, str] = {
    # ── 画质（pixel_sensitive：只有 zoom，绝不能提锐化/超分，否则等于让它自己造清晰度）
    "I-A1": "用 zoom 放大主体与背景的细节区域，核对是否「远看干净、近看糊成一团」——毛发是否结块成片、"
            "织物纹理是否消失、远景人脸与画面文字边缘是否融化；同时留意过度锐化产生的高频颗粒与边缘白边"
            "（同样计为瑕疵）。清晰度是本维度需要重点核查的问题，务必放大确认而非只看整体第一眼。"
            "注意：本维度评的就是原图清晰度，**不要**用任何增强手段改善画面后再判。",
    # ── 主体属性 / 计数
    "I-B1": "逐 facet 核对主体的颜色/材质/形状/数量/文字：先 zoom 放大该主体；"
            "涉及**数量**（「应有 3 个杯子」「两个人」）时用 count_marker 在每个实例上打点编号后再数，"
            "比目测可靠；需要指明「我说的是这一个」时用 draw_bbox 圈出来，框住的区域即判分依据。",
    "I-B2": "先用 zoom 放大**接触点**——手与被握物、拥抱/推搡的贴合处、脚与地面，核对交互是否真的发生"
            "（手是否穿过物体、有没有握住却不接触）；再用 draw_bbox 圈出该动作区域说明你据什么判。"
            "动作做没做、做对没做对是本维度需要重点核查的问题，左右镜像也要一并核对。",
    "I-B3": "核对场景与空间布局：用 draw_bbox 圈出主要物件与人物，标出它们的相对位置关系；"
            "涉及**数量**（几扇窗、几张桌）时用 count_marker 打点编号数清；"
            "近大远小、遮挡关系是否与空间一致，用 zoom 放大交界处确认。",
    # ── 身份 / 外观（fine：允许锐化与超分，因为要看的是小到几乎看不清的锚点）
    "I-C1": "用 zoom 放大人物面部，核对五官比例、脸型与关键视觉锚点（痣/疤/特殊眉眼形状）是否与参考设定卡一致"
            "——锚点消失或变浅都应判为身份漂移。放大后仍糊到看不清锚点时，"
            "可用 sharpen 或 super_resolution 提清再看；用 draw_bbox 圈出你比对的锚点位置。",
    "I-C2": "用 zoom 逐件放大发型、服装款式与配饰（耳饰/项链/腰带/鞋），核对是否与设定卡一致、有无缺失错配"
            "——配饰体积小，不放大容易整个漏掉。小配饰放大后仍不清时用 super_resolution 提清；"
            "用 draw_bbox 圈出缺失或错配的位置。",
    "I-C3": "用 zoom 放大道具/标志物，核对形态/材质/颜色/数量与参考是否一致；"
            "用 draw_bbox 把你核对的那件圈出来，避免与画面里的同类物件混淆。",
    "I-D1": "跨图比对同一角色：分别 zoom 放大各图中该角色的面部与体型，核对是否为同一人"
            "（五官比例、痣/疤等锚点、身形胖瘦）；锚点看不清时用 sharpen/super_resolution 提清；"
            "用 draw_bbox 标出你据以判定的部位。",
    # ── 人景融合（pixel_sensitive：锐化会制造或掩盖边缘伪影，只给 zoom + draw_bbox）
    "I-D2": "判是否「贴图感」，重点看**边缘与光影**：用 zoom 放大人物与背景的交界（发梢、肩线、脚与地面），"
            "核对是否有抠图硬边、羽化白边、边缘与背景不咬合；再看人物受光方向与背景光源是否一致、"
            "地面有无对应投影（悬浮不接地同样算问题）。用 draw_bbox 圈出可疑边缘。"
            "注意：本维度判的就是边缘真实度，**不要**用锐化等手段改动像素后再看。",
    "I-D3": "与给定场景参考逐件比对：用 zoom 放大陈设区域（家具/门窗/墙面装饰/桌面物品），"
            "核对种类、位置、数量是否与参考一致；用 draw_bbox 圈出发生变化的那一件；"
            "件数存疑时用 count_marker 打点数清。",
    "I-D4": "判轴线：先用 draw_bbox 圈出各人物并标注各自朝向（面朝画面左还是右），"
            "再核对同一组对话/对峙中双方是否「相对而立」而非同向；用 zoom 放大面部确认视线方向。"
            "越轴表现为本该相对的两人变成朝同一侧。",
    # ── 结构 / 物理
    "I-E1": "用 zoom 放大手部与关节，核对手指数量与形态、有无多指/少指/粘连/反关节，以及面部比例是否失调；"
            "**数手指用 count_marker 逐根打点编号**，比目测可靠得多。"
            "注意：放大只解决结构硬伤，本维度同样要重点核查姿态僵硬不自然（木偶摆拍/重心不落地），"
            "那一项要看整图而非局部。",
    "I-E2": "判环境物理：用 zoom 放大**接触点与阴影**——物体与支撑面是否真的接触（有无悬浮）、"
            "人与物有无穿模穿墙、阴影与倒影方向是否与光源一致、近大远小是否符合空间关系；"
            "用 draw_bbox 圈出物理矛盾处。真人剧按真实物理，动漫/奇幻按其既定风格自洽即可。",
    # ── 跨 shot（多图）
    "MI-D1": "分别 zoom 放大各段中同一角色的面部，跨段两两比对五官、发型、配饰是否为同一人，"
             "重点确认痣/疤等锚点是否跨段保留——「跨段长相不一」是本维度需要重点核查的问题。"
             "锚点看不清时用 sharpen/super_resolution 提清；用 draw_bbox 标出比对部位。",
    "MI-D2": "跨段判贴图感：用 zoom 放大各段中人物与背景的交界（发梢、肩线、脚部接地），"
             "核对抠图硬边、光影与背景是否一致、有无悬浮；并留意各段人物姿态/表情是否雷同不变"
             "（照搬参考反复贴是本维度扣分点）。用 draw_bbox 圈出可疑处。"
             "本维度判边缘真实度，**不要**改动像素后再看。",
    "MI-D3": "用 zoom 放大同一场景不同段落的陈设区域，逐件比对家具/门窗/桌面物品的位置与数量是否变化"
             "（要具体到哪件陈设、在画面什么位置发生了什么变化）；"
             "暗场景看不清陈设时用 enhance_contrast 提亮对比再看；件数存疑用 count_marker 打点数清；"
             "用 draw_bbox 圈出发生变化的那一件。",
    "MI-D4": "跨段判空间方位：用 draw_bbox 在各段中圈出同一人物并标注朝向，核对跨段是否保持一致的左右关系"
             "（本该在画面左侧的人是否忽然到了右侧）；用 zoom 放大面部确认视线方向。",
}


def _zoom_focus(dim: Dict[str, Any]) -> str:
    """该维度的「看哪里 + 怎么用工具看」引导；未列出的维度给通用措辞。"""
    return _TOOL_FOCUS.get(dim.get("k", ""),
                           "如需看清画面细节，可先放大相关区域，必要时圈出或打点标注后再判分。")


def build_target_prompt(req: JudgeRequest) -> str:
    """检测类维度（主体属性/关键元素）取证前置：仅据文本列出『应有主体与属性』清单，
    供后续检测工具核对（不描述已生成图，避免用生成结果反推期望）。"""
    dim = req.dim
    script = _original_script(req.sample)
    prompt = (req.sample.prompt or "")
    lines = [
        f"你是短剧生成质量评测的【取证前置步骤】。当前维度：{dim['k']} {dim['name']}。",
        "任务：仅依据下方【剧本 / 生成 prompt 文本】，列出本维度后续检测工具需要核对的"
        "『应有主体与关键属性』清单（即按文本应当出现哪些主体/元素、各自数量与颜色/材质/形状等属性）。",
        "注意：只根据文本应有内容输出，不要描述任何已生成的图像。",
        "",
    ]
    if script:
        lines.append(f"【原始剧本(对照基准)】: {_clip(script, _SCRIPT_MAX, '原始剧本')}")
    if prompt and prompt.strip() != script:
        lines.append(f"【生成 prompt(生成描述)】: {_clip(prompt, _PROMPT_MAX, '生成prompt')}")
    lines += [
        "",
        "严格只输出 JSON（不要 markdown、不要多余文字）：",
        '{"objects": [{"name": "<主体/元素名>", "expected_count": <整数或 null>, '
        '"attributes": ["<颜色/材质/形状/数量等应有属性>"]}], "notes": "<可选补充>"}',
    ]
    return "\n".join(lines)


def _parse_targets(raw: str) -> Dict[str, Any]:
    """解析目标确认 JSON（{objects:[...], notes:...}），失败返回 {}。"""
    if not raw:
        return {}
    obj = None
    m = _JSON_RE.search(raw)
    if m:
        try:
            obj = json.loads(m.group(0))
        except Exception:
            obj = None
    if obj is None:
        try:
            from json_repair import repair_json
            obj = json.loads(repair_json(raw))
        except Exception:
            return {}
    return obj if isinstance(obj, dict) and obj.get("objects") is not None else {}


def build_events_prompt(req: JudgeRequest) -> str:
    """事件完成探针（取证前置）：仅据剧本文本，把成片『应当演出的关键事件』拆成一份
    有序、可逐条核对的清单，供后续对照成片视频核实完成率（不描述任何已生成画面）。"""
    dim = req.dim
    script = _original_script(req.sample)
    prompt = (req.sample.prompt or "")
    lines = [
        f"你是短剧生成质量评测的【取证前置步骤·事件拆解】。当前维度：{dim['k']} {dim['name']}。",
        "任务：仅依据下方【剧本文本】，按时间/因果顺序拆解出这段成片『应当完整演出』的关键事件清单，"
        "供后续对照成片视频逐条核实是否演到、演完。要求：",
        "  ① 一条一个事件（含关键动作/因果转折/结局节点），颗粒度适中、可被画面直接核验，避免过细或笼统；",
        "  ② 按发生先后编号排序；标注每条重要度（key=主线关键事件，secondary=次要事件/铺垫/反应）；",
        "  ③ 只列剧本文本里确有的事件，不臆测、不补全未写的情节，不要描述任何已生成画面。",
        "",
    ]
    if script:
        lines.append(f"【原始剧本(对照基准)】: {_clip(script, _SCRIPT_MAX, '原始剧本')}")
    if prompt and prompt.strip() != script:
        lines.append(f"【生成 prompt(生成描述)】: {_clip(prompt, _PROMPT_MAX, '生成prompt')}")
    lines += [
        "",
        "严格只输出 JSON（不要 markdown、不要多余文字）：",
        '{"events": [{"id": <整数序号>, "event": "<该关键事件一句话客观描述>", '
        '"importance": "<key 或 secondary>"}], "notes": "<可选补充>"}',
    ]
    return "\n".join(lines)


def _parse_events(raw: str) -> Dict[str, Any]:
    """解析事件清单 JSON（{events:[...], notes:...}），失败返回 {}。"""
    if not raw:
        return {}
    obj = None
    m = _JSON_RE.search(raw)
    if m:
        try:
            obj = json.loads(m.group(0))
        except Exception:
            obj = None
    if obj is None:
        try:
            from json_repair import repair_json
            obj = json.loads(repair_json(raw))
        except Exception:
            return {}
    if not (isinstance(obj, dict) and isinstance(obj.get("events"), list)):
        return {}
    return obj


def build_detect_prompt(req: JudgeRequest, media_kind: str,
                        n_gen: int = 0, ref_labels: Optional[List[str]] = None) -> str:
    """VLM 开放词表主体检测（替代 YOLO）：据随附图像逐一核查『应有主体/属性』是否出现、
    数量是否正确、属性是否相符，并补报图中实际显著主体。产出结构化 JSON 作为取证证据。

    当随附了参考输入图（生成条件图）时，明确区分「被检测的生成图」与「参考图」，
    并规定：参考图里本就含有的元素不计入 extra（多出主体）。
    """
    dim = req.dim
    exp = (req.evidence or {}).get("expected_targets") or {}
    ref_labels = ref_labels or []
    n_ref = len(ref_labels)
    lines = [
        f"你是短剧生成质量评测的【VLM 检测取证步骤】（替代目标检测小模型），当前维度：{dim['k']} {dim['name']}。",
    ]
    if n_ref > 0 and n_gen > 0:
        lab = "、".join(f"参考图{i+1}={l or '参考'}" for i, l in enumerate(ref_labels))
        lines += [
            f"【随附媒体】共 {n_gen + n_ref} 张：前 {n_gen} 张为【被检测的生成图】，"
            f"后 {n_ref} 张为【参考输入图（生成时的条件图，非被检测对象）】（{lab}）。",
            "只对【生成图】做检测与计数；参考图仅供比对，用于判断某元素是否本就来自参考设定。",
        ]
    else:
        lines.append(f"【随附媒体】{media_kind}（被检测的生成内容）")
    lines += [
        "任务：仅对【生成图】做开放词表的主体/元素检测与计数——",
        "① 逐一核对下列『应有清单』里每项是否出现、数量是否一致、颜色/材质/形状等属性是否相符；",
        "② 另补报生成图中实际出现的其它显著主体/元素及其数量。",
        "不要给维度打分，只客观检测报告。",
    ]
    if exp:
        lines.append(f"【应有主体/属性清单(来自文本)】: {json.dumps(exp, ensure_ascii=False)}")
    else:
        lines.append("【应有清单】: 未提供，请直接客观枚举生成图中显著主体/元素与数量。")
    if n_ref > 0:
        lines.append(
            "【extra 判定规则】：extra 只统计【生成图】中出现、且既不在『应有清单』、"
            "也未出现在【参考图】里的显著主体；若某主体在参考图里本就存在（即来自参考设定），"
            "不要计入 extra。")
    lines += [
        "",
        "严格只输出 JSON（不要 markdown、不要多余文字）：",
        '{"detected": [{"name": "<主体/元素>", "count": <整数>, "attributes": ["<观察到的属性>"], '
        '"matches_expected": <true/false/null>, "note": "<可选>"}], '
        '"missing": ["<应有但生成图中缺失的主体>"], '
        '"extra": ["<生成图多出、且不在应有清单也不在参考图里的显著主体>"]}',
    ]
    return "\n".join(lines)


def _parse_json(raw: str) -> Dict[str, Any]:
    """通用 JSON 对象解析（json_repair 兜底），失败返回 {}。"""
    if not raw:
        return {}
    obj = None
    m = _JSON_RE.search(raw)
    if m:
        try:
            obj = json.loads(m.group(0))
        except Exception:
            obj = None
    if obj is None:
        try:
            from json_repair import repair_json
            obj = json.loads(repair_json(raw))
        except Exception:
            return {}
    return obj if isinstance(obj, dict) else {}


def _dim_check_hint(dim: Dict[str, Any]) -> str:
    """候选维度的一行『检测点』摘要（供主 agent 判断该维在本样本是否有评测对象）。"""
    method = (dim.get("method") or "").split("·")[0].strip()
    method = re.sub(r"\s+", " ", method)
    if len(method) > 80:
        method = method[:80] + "…"
    return method


def build_plan_prompt(sample, dims: List[Dict[str, Any]]) -> str:
    """主 agent · 集中选维：据样本文本+随附媒体判断每个候选维度是否『内容上明显不适用』。

    只做『评/不评』的门控（refine_only）——不新增维度、不改工具。默认全评，拿不准也评，
    仅当画面/音轨明显缺少该维度的评测对象时才置 evaluate=false，避免漏评。
    """
    script = _original_script(sample)
    prompt = (sample.prompt or "")
    mi = getattr(sample, "meta_info", None) or {}
    try:
        from dramachain.schema.registry import has_dialogue as _eff_dialogue
        has_dialogue = _eff_dialogue(sample)      # 纠偏错误标注：按输入文本反推是否有台词
    except Exception:
        has_dialogue = mi.get("has_dialogue", True)
    lines = [
        "你是短剧生成质量评测的【主 agent · 集中选维步骤】。",
        f"当前样本：stage={sample.stage} paradigm={sample.paradigm or '未知'} "
        f"shot_scope={sample.shot_scope}。",
        "任务：结合【样本文本】与【随附媒体】，判断下列候选评测维度里，"
        "哪些【在本样本内容上明显不适用】而应跳过（记 N/A），哪些应正常评测。",
        "",
        "判定原则（重要）：",
        "1) 默认所有维度都要评（evaluate=true）；拿不准一律 evaluate=true（宁多评不漏评）。",
        "2) 仅当内容明显缺少该维度的评测对象时才置 evaluate=false，例如：",
        "   - 画面无任何文字 → 文字稳定类；",
        "   - 无对白/无人声 → 语音质量/台词/声画同步类；",
        "   - 画面无人物 → 人体结构/构图砍头/身份一致/朝向越轴/表演类；",
        "   - 只有单一场景且无关键道具 → 场景道具一致类。",
        "3) 只能对下列已列出的维度 key 作判断，不要新增其它维度。",
        "",
    ]
    if script:
        lines.append(f"【原始剧本】: {_clip(script, _SCRIPT_MAX, '原始剧本')}")
    if prompt and prompt.strip() != script:
        lines.append(f"【生成 prompt】: {_clip(prompt, _PROMPT_MAX, '生成prompt')}")
    lines.append(f"【meta】has_dialogue={has_dialogue}")
    lines.append("")
    lines.append("【候选维度清单】：")
    for d in dims:
        hint = _dim_check_hint(d)
        l1 = d.get("l1_name", "")
        lines.append(f"- {d['k']} [{l1}] {d.get('name', '')}"
                     + (f" — {hint}" if hint else ""))
    lines += [
        "",
        "严格只输出 JSON（不要 markdown、不要多余文字），对每个候选维度 key 给出结论：",
        '{"dims": {"<维度key>": {"evaluate": true/false, '
        '"reason": "<不适用时给简短理由；适用可留空>"}}}',
    ]
    return "\n".join(lines)


def _parse_plan(raw: str, valid_keys: set) -> Dict[str, Dict[str, Any]]:
    """解析集中选维 JSON（{dims:{k:{evaluate,reason}}}）→ 规整为 {k:{evaluate:bool,reason:str}}。

    只保留候选集内的已知 key；缺省/非法条目忽略（调用方对未命中 key 默认保留=评）。失败返回 {}。
    """
    obj = _parse_json(raw)
    dims = obj.get("dims") if isinstance(obj, dict) else None
    if not isinstance(dims, dict):
        return {}
    out: Dict[str, Dict[str, Any]] = {}
    for k, v in dims.items():
        if k not in valid_keys:
            continue
        if isinstance(v, dict):
            ev = v.get("evaluate")
            reason = str(v.get("reason") or "")
        elif isinstance(v, bool):
            ev, reason = v, ""
        else:
            continue
        out[k] = {"evaluate": bool(ev) if ev is not None else True, "reason": reason}
    return out


def _is_throttle(exc: Exception) -> bool:
    """报错是否是限流：只认 HTTP 状态码 403/429。不在报错文本里找这几个数字——URL 里常恰好含有。

    只有 _retry_backoff 用它，而 judge() 只对可重试错误（传输错误、408/429/5xx）退避——
    403 不重试、到不了这里，实际走长退避的是 429。"""
    if not isinstance(exc, httpx.HTTPStatusError):
        return False
    return exc.response.status_code in (403, 429)


def _retry_backoff(exc: Exception, attempt: int) -> float:
    """可重试错误的退避秒数。限流（实际即 429）：10→20→40s 指数退避 + 抖动（打散并发重试，
    避免再次同刻对撞）；其余（传输错误、408、5xx）：1→2→3s 短退避。"""
    if _is_throttle(exc):
        base = min(40.0, 10.0 * (2 ** attempt))     # attempt 0→10, 1→20, 2→40
        return base + random.uniform(0, base * 0.5)  # 抖动 [base, 1.5×base]
    return 1.0 * (attempt + 1)


def _parse(raw: str, dim: Dict[str, Any]) -> Dict[str, Any]:
    if not raw:
        return {"score": None, "reason": "空响应"}
    obj = None
    m = _JSON_RE.search(raw)
    if m:
        try:
            obj = json.loads(m.group(0))
        except Exception:
            obj = None
    if obj is None:
        try:                                   # json_repair 兜底
            from json_repair import repair_json
            obj = json.loads(repair_json(raw))
        except Exception:
            return {"score": None, "reason": f"无法解析: {raw[:120]}"}
    if not isinstance(obj, dict):
        return {"score": None, "reason": f"非对象: {raw[:120]}"}
    # N/A：维度声明了 na_when 且模型判为不适用（na=true 或 score 直接给 "NA"）→ 记为 loss_mask
    sc_raw = obj.get("score")
    na = bool(obj.get("na")) or (isinstance(sc_raw, str) and sc_raw.strip().upper() in ("NA", "N/A"))
    if na and dim.get("na_when"):
        return {"score": None, "na": True, "confidence": float(obj.get("confidence") or 0.0),
                "tags": [], "reason": str(obj.get("reason") or "不适用（N/A）")}
    sc = sc_raw
    try:
        sc = int(sc) if sc is not None else None
    except Exception:
        sc = None
    if sc is not None:
        sc = max(1, min(5, sc))
    tags = obj.get("tags") or []
    if isinstance(tags, str):
        tags = [tags]
    return {"score": sc, "confidence": float(obj.get("confidence") or 0.0),
            "tags": tags, "reason": str(obj.get("reason") or "")}


class MediaUnavailable(RuntimeError):
    """样本有被评视频，但本判官拿不到能看的形态（只收图片，本地又没有视频可抽帧）。"""


class AgenticJudge(Judge):
    name = "agentic"

    def __init__(self, marker: str = "gemini-3.1-pro-preview",
                 max_frames: int = 8, max_retries: int = 2):
        self.marker = marker
        self.max_frames = max_frames
        self.max_retries = max_retries
        # 与判分时同一套检查：未知模型、缺密钥、适配器不支持的流式配置在构造时就报错，不等到判分中途
        bridge.get_call_handles(marker)
        self._client: Optional[httpx.AsyncClient] = None
        self._lock = asyncio.Lock()

    async def _client_get(self, timeout: float) -> httpx.AsyncClient:
        async with self._lock:
            if self._client is None:
                self._client = httpx.AsyncClient(timeout=timeout)
            return self._client

    def _build_media(self, req: JudgeRequest,
                     config: Dict[str, Any]) -> tuple[List[str], str, List[str]]:
        """按模型能力返回 (media_urls, 媒体说明, labels)：视频模型直传 URL；否则帧回退。

        labels 与 urls 一一对齐，供适配器把标签【shotN】/【参考图】就近插在对应媒体前面
        （交错标注），让 VLM 明确「第 N 段视频/帧 ↔ shotN」的对应，不必靠数数（避免串台）。

        样本有没有被评视频看样本本身（video_res_url / cross_shot_videos），不看本地下载成没成功：
        下载失败时，能收视频的判官照样拿原始 URL（由网关下载内联，也取不到则该维度带着报错失败）；
        只收图片的判官没有本地视频可抽帧，抛 MediaUnavailable 让该维度失败——参考图绝不能
        顶替被评视频送去判分。
        """
        s, media = req.sample, req.media
        urls: List[str] = []
        labels: List[str] = []                     # 与 urls 对齐；"" 表示该媒体不加标签
        kind = NO_MEDIA_KIND
        has_video = s.stage in ("video", "episode") and bool(_video_urls(s))
        if has_video:
            if config.get("supports_video"):
                # 跨镜头：传全部分镜视频（按 shot 序）。上限 10 是 Gemini API 的硬约束——超过就
                # 整条请求 400（"has 11 video files but the model only supports up to 10"），
                # 与体积无关。超过 10 段的样本应在准备样本集时剔除，不要指望这里的 [:10]：
                # 截断会静默丢掉后半段剧情，得出的分数比不评更有误导性。
                vs = _video_urls(s)[:10]
                if vs:
                    urls.extend(vs)
                    if len(vs) == 1:
                        labels.append("")
                        kind = "视频"
                    else:
                        labels.extend(f"shot{i+1}" for i in range(len(vs)))
                        lab = "、".join(f"shot{i+1}" for i in range(len(vs)))
                        kind = (f"{len(vs)} 段分镜视频，每段前已用【shotN】就近标注、按随附顺序依次为 "
                                f"{lab}（整体评测；分镜编号从 shot1 起，reason 中请一律用这些 shot 编号指代对应分镜）")
            else:
                frames = getattr(media, "frames", None) or []   # 已含全部 shot 的抽帧（跨镜头汇总）
                ordered_sids = [str(sid) for sid in dict.fromkeys(
                    f.get("shot_id") for f in frames if f.get("shot_id") is not None)]
                n_shots = len(ordered_sids)
                cap = max(self.max_frames, 4 * n_shots) if n_shots >= 2 else self.max_frames
                for f in frames[:cap]:
                    du = _bgr_to_data_uri(f.get("_bgr")) or _file_to_data_uri(f.get("path", ""))
                    if du:
                        urls.append(du)
                        sid = f.get("shot_id")
                        labels.append(f"shot{ordered_sids.index(str(sid)) + 1}"
                                      if n_shots >= 2 and sid is not None else "")
                if not urls:
                    raise MediaUnavailable("video unavailable: download failed" if not _local_video_paths(media)
                                           else "video unavailable: no frames could be extracted")
                if n_shots >= 2:
                    lab = "、".join(f"shot{i+1}" for i in range(n_shots))
                    kind = (f"{len(urls)} 帧关键帧（每帧前已用【shotN】就近标注、依次取自 {lab}；"
                            "分镜编号从 shot1 起，reason 中请用这些 shot 编号指代对应分镜）")
                else:
                    kind = f"{len(urls)} 帧关键帧（视频抽帧回退）"
        # 图片类：图像阶段=被评内容（始终带）；视频/成片阶段=参考图补充，仅对需比对参考的维度带
        #（视听表现/镜头与表演/画质/运动等与参考图无关的维度不喂参考图，避免干扰判分）。
        if has_video and not _dim_uses_refs(req.dim or {}):
            return urls, kind, labels
        imgs = _image_ref_urls(s)
        if imgs:
            urls.extend(imgs)
            # 视频/成片阶段这些是「参考图」补充（标注以别于被评视频）；图像阶段它们本身即被评内容，不标注。
            labels.extend(["参考图" if has_video else "" for _ in imgs])
            # 图像阶段 kind 初值仍是占位的「无」，直接拼会得到「无1 张图片」这种串进 prompt，故整串替换。
            kind = (kind + " + 参考图") if has_video else f"{len(imgs)} 张图片"
        # 图像阶段的参考输入图（角色/场景/元素设定卡，在 meta_info.ref_inputs_ordered / kf_inputs）：
        # 与上面 _image_ref_urls 拿到的不是一回事——图阶段那批是【被评生成图】，设定卡是【生成条件】。
        # I-C1 人脸身份 / I-C2 外观服饰这类「与设定卡比对」的维度，判分时手里必须有设定卡才有比对对象，
        # 故按 _dim_uses_refs 只给需要比对的维度补上，画质/美学/物理等维度不给，
        # 免得多出几张无关图干扰判分（与视频阶段同一条原则）。
        if not has_video and urls and _dim_uses_refs(req.dim or {}):
            n_gen = len(urls)
            pairs = [(u, lb) for u, lb in zip(*_ref_input_urls(s)) if u not in urls]
            if pairs:
                urls.extend(u for u, _ in pairs)
                labels.extend(f"参考输入图·{lb}" if lb else "参考输入图" for _, lb in pairs)
                kind = (f"共 {len(urls)} 张：前 {n_gen} 张为生成图（被评测内容），"
                        f"后 {len(pairs)} 张为参考输入图（生成时的条件图/设定卡，仅供比对，"
                        f"{_REF_ATTACHED_MARK}），每张前已用标签就近标注")
        return urls, kind, labels

    async def confirm_targets(self, req: JudgeRequest) -> tuple[Dict[str, Any], List[Dict[str, Any]]]:
        """检测类维度取证前置：调用一次 VLM 从文本提取『应有主体/属性』清单。

        返回 (targets_dict, call_records)。call_records 会被子 agent 记入 api_calls 展示
        （phase=预取证·目标确认）；targets_dict 作为 evidence['expected_targets'] 供后续判分核对。
        失败不抛，返回 ({}, [失败记录])，不拖垮整维。
        """
        call, adapter, config, _ = bridge.get_call_handles(self.marker)
        prepare_question = bridge.get_prepare_question()
        client = await self._client_get(config.get("timeout", 600))
        question = build_target_prompt(req)
        q = {
            "question": question,
            "media_urls": json.dumps([], ensure_ascii=False),
            "system_prompt": "你是短剧评测的取证前置助手，只依据文本列出应有主体/属性，严格输出 JSON。",
        }
        ts0 = time.time()
        rec: Dict[str, Any] = {"type": "vlm", "name": self.marker, "phase": "预取证·目标确认",
                               "attempt": 1, "ts_start": ts0,
                               "request": {"question": question, "media_kind": "无（仅文本）",
                                           "n_media": 0, "system_prompt": q["system_prompt"]}}
        try:
            qq = await prepare_question(client, config, q)
            result = await call(client, adapter, config, qq)
            raw = getattr(result, "response", "") or ""
            targets = _parse_targets(raw)
            rec["ts_end"] = time.time()
            rec["duration_ms"] = round((rec["ts_end"] - ts0) * 1000, 1)
            rec["ok"] = bool(targets)
            rec["response"] = {"raw": raw}
            rec["usage"] = {**(getattr(result, "usage", {}) or {}), "model": self.marker}
            return targets, [rec]
        except Exception as e:
            rec["ts_end"] = time.time()
            rec["duration_ms"] = round((rec["ts_end"] - ts0) * 1000, 1)
            rec["ok"] = False
            rec["error"] = f"{type(e).__name__}: {e}"
            return {}, [rec]

    async def probe_events(self, req: JudgeRequest) -> tuple[Dict[str, Any], List[Dict[str, Any]]]:
        """事件完成探针（取证前置）：调用一次 VLM 仅据剧本文本拆出『应演出的关键事件清单』。

        返回 (events_dict, call_records)。call_records 记入 api_calls 展示（phase=预取证·事件清单）；
        events_dict 作为 evidence['expected_events'] 供主判分逐条对照成片核实。失败不抛，返回 ({}, [失败记录])。
        """
        call, adapter, config, _ = bridge.get_call_handles(self.marker)
        prepare_question = bridge.get_prepare_question()
        client = await self._client_get(config.get("timeout", 600))
        question = build_events_prompt(req)
        q = {
            "question": question,
            "media_urls": json.dumps([], ensure_ascii=False),
            "system_prompt": "你是短剧评测的取证前置助手，只依据剧本文本拆解应演出的关键事件清单，严格输出 JSON。",
        }
        ts0 = time.time()
        rec: Dict[str, Any] = {"type": "vlm", "name": self.marker, "phase": "预取证·事件清单",
                               "attempt": 1, "ts_start": ts0,
                               "request": {"question": question, "media_kind": "无（仅文本）",
                                           "n_media": 0, "system_prompt": q["system_prompt"]}}
        try:
            qq = await prepare_question(client, config, q)
            result = await call(client, adapter, config, qq)
            raw = getattr(result, "response", "") or ""
            events = _parse_events(raw)
            rec["ts_end"] = time.time()
            rec["duration_ms"] = round((rec["ts_end"] - ts0) * 1000, 1)
            rec["ok"] = bool(events.get("events")) if events else False
            rec["response"] = {"raw": raw}
            rec["usage"] = {**(getattr(result, "usage", {}) or {}), "model": self.marker}
            return events, [rec]
        except Exception as e:
            rec["ts_end"] = time.time()
            rec["duration_ms"] = round((rec["ts_end"] - ts0) * 1000, 1)
            rec["ok"] = False
            rec["error"] = f"{type(e).__name__}: {e}"
            return {}, [rec]

    async def detect_objects(self, req: JudgeRequest) -> tuple[Dict[str, Any], List[Dict[str, Any]]]:
        """VLM 开放词表主体检测（替代 YOLO/sam_count）：据随附图像检测/计数主体并核对应有清单。

        返回 (detection_dict, call_records)。detection_dict 作为 evidence['vlm_detection'] 供判分；
        call_records 记入 api_calls（phase=取证·VLM主体检测）。失败不抛，返回 ({}, [失败记录])。
        """
        call, adapter, config, _ = bridge.get_call_handles(self.marker)
        prepare_question = bridge.get_prepare_question()
        client = await self._client_get(config.get("timeout", 600))
        media_urls, kind, media_labels = self._build_media(req, config)
        # 追加参考输入图（生成条件图），供「多出主体」判定时排除参考里本就有的元素
        ref_urls, ref_labels = _ref_input_urls(req.sample)
        n_gen = len(media_urls)
        ref_urls = [u for u in ref_urls if u not in media_urls]
        ref_labels = ref_labels[: len(ref_urls)]
        all_urls = media_urls + ref_urls
        all_labels = media_labels + [f"参考输入图·{lb}" if lb else "参考输入图" for lb in ref_labels]
        if ref_urls:
            kind = f"{kind} + {len(ref_urls)} 张参考输入图"
        question = build_detect_prompt(req, kind, n_gen=n_gen, ref_labels=ref_labels)
        all_urls, _fit = await asyncio.to_thread(
            _fit_media_payload, all_urls, bool(config.get("download_images")))
        q = {
            "question": question,
            "media_urls": json.dumps(all_urls, ensure_ascii=False),
            "media_labels": json.dumps(all_labels, ensure_ascii=False),
            "video_fps": _video_fps_for(req.sample),
            "system_prompt": "你是短剧评测的 VLM 检测取证助手，只依据随附图像客观检测/计数主体，严格输出 JSON。",
        }
        ts0 = time.time()
        rec: Dict[str, Any] = {"type": "vlm", "name": self.marker, "phase": "取证·VLM主体检测",
                               "attempt": 1, "ts_start": ts0,
                               "request": {"question": question, "media_kind": _short_media_kind(kind),
                                           "n_media": len(all_urls),
                                           "media_urls": _safe_media_urls(all_urls),
                                           "system_prompt": q["system_prompt"]}}
        try:
            qq = await prepare_question(client, config, q)
            result = await call(client, adapter, config, qq)
            raw = getattr(result, "response", "") or ""
            det = _parse_json(raw)
            rec["ts_end"] = time.time()
            rec["duration_ms"] = round((rec["ts_end"] - ts0) * 1000, 1)
            rec["ok"] = bool(det)
            rec["response"] = {"raw": raw}
            rec["usage"] = {**(getattr(result, "usage", {}) or {}), "model": self.marker}
            if det:
                det = {"available": True, "source": f"vlm-detect({self.marker})", **det}
            return det, [rec]
        except Exception as e:
            rec["ts_end"] = time.time()
            rec["duration_ms"] = round((rec["ts_end"] - ts0) * 1000, 1)
            rec["ok"] = False
            rec["error"] = f"{type(e).__name__}: {e}"
            return {}, [rec]

    async def plan(self, sample, dims: List[Dict[str, Any]],
                   media=None) -> tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]]]:
        """主 agent · 集中选维（turn 0）：一次 VLM 调用看全样本+媒体，判定候选维度里
        哪些『内容上明显不适用』应跳过（refine_only），返回 {k:{evaluate,reason}}。

        返回 (decisions, call_records)。call_records 记入 review（phase=主agent·集中选维）；
        decisions 只覆盖候选内已知 key，未命中 key 由调用方默认保留（评）。失败不抛，返回 ({}, [失败记录])。
        """
        call, adapter, config, _ = bridge.get_call_handles(self.marker)
        prepare_question = bridge.get_prepare_question()
        client = await self._client_get(config.get("timeout", 600))
        # 复用 _build_media 取帧/URL（构造一个 dim={} 的最小 JudgeRequest）。
        req = JudgeRequest(sample=sample, dim={}, evidence={}, media=media)
        media_urls, kind, media_labels = self._build_media(req, config)
        media_urls, _fit = await asyncio.to_thread(
            _fit_media_payload, media_urls, bool(config.get("download_images")))
        question = build_plan_prompt(sample, dims)
        q = {
            "question": question,
            "media_urls": json.dumps(media_urls, ensure_ascii=False),
            "media_labels": json.dumps(media_labels, ensure_ascii=False),
            "video_fps": _video_fps_for(sample),
            "system_prompt": "你是短剧评测的主 agent 选维助手，只判断各候选维度是否适用于本样本，"
                             "默认全评、宁多勿漏，严格输出 JSON。",
        }
        ts0 = time.time()
        rec: Dict[str, Any] = {"type": "vlm", "name": self.marker, "phase": "主agent·集中选维",
                               "attempt": 1, "ts_start": ts0,
                               "request": {"question": question, "media_kind": _short_media_kind(kind),
                                           "n_media": len(media_urls),
                                           "media_urls": _safe_media_urls(media_urls),
                                           "system_prompt": q["system_prompt"]}}
        try:
            qq = await prepare_question(client, config, q)
            result = await call(client, adapter, config, qq)
            raw = getattr(result, "response", "") or ""
            decisions = _parse_plan(raw, {d["k"] for d in dims})
            rec["ts_end"] = time.time()
            rec["duration_ms"] = round((rec["ts_end"] - ts0) * 1000, 1)
            rec["ok"] = bool(decisions)
            rec["response"] = {"raw": raw}
            rec["usage"] = {**(getattr(result, "usage", {}) or {}), "model": self.marker}
            return decisions, [rec]
        except Exception as e:
            rec["ts_end"] = time.time()
            rec["duration_ms"] = round((rec["ts_end"] - ts0) * 1000, 1)
            rec["ok"] = False
            rec["error"] = f"{type(e).__name__}: {e}"
            return {}, [rec]

    def _media_failure(self, e: Exception) -> JudgeResponse:
        """被评媒体拿不到：不调模型，该维度直接带着原因失败（主 agent 记入 failed_dims）。"""
        return JudgeResponse(score=None, confidence=0.0, tags=[], reason=str(e),
                             metrics={"source": "vlm", "marker": self.marker, "error": str(e)},
                             usage={"model": self.marker}, calls=[])

    async def judge(self, req: JudgeRequest) -> JudgeResponse:
        call, adapter, config, _ = bridge.get_call_handles(self.marker)
        prepare_question = bridge.get_prepare_question()
        client = await self._client_get(config.get("timeout", 600))

        try:
            media_urls, kind, media_labels = self._build_media(req, config)
        except MediaUnavailable as e:
            return self._media_failure(e)
        media_urls, _fit = await asyncio.to_thread(
            _fit_media_payload, media_urls, bool(config.get("download_images")))
        question = build_judge_prompt(req, kind)
        q = {
            "question": question,
            "media_urls": json.dumps(media_urls, ensure_ascii=False),
            "media_labels": json.dumps(media_labels, ensure_ascii=False),
            "video_fps": _video_fps_for(req.sample),
            "system_prompt": "你是专业的短剧生成质量评测专家，严格按 rubric 打分并只输出 JSON。",
        }
        req_summary = {
            "media_kind": _short_media_kind(kind), "n_media": len(media_urls),
            "media_urls": _safe_media_urls(media_urls),
            "system_prompt": q["system_prompt"], "question": question,
        }

        calls: List[Dict[str, Any]] = []
        last_err = None
        for attempt in range(self.max_retries + 1):
            ts0 = time.time()
            rec: Dict[str, Any] = {"type": "vlm", "name": self.marker,
                                   "attempt": attempt + 1, "ts_start": ts0,
                                   "request": req_summary}
            try:
                qq = await prepare_question(client, config, q)
                result = await call(client, adapter, config, qq)
                raw = getattr(result, "response", "") or ""
                parsed = _parse(raw, req.dim)
                usage = {**(getattr(result, "usage", {}) or {}), "model": self.marker}
                is_na = bool(parsed.get("na"))
                rec["ts_end"] = time.time()
                rec["duration_ms"] = round((rec["ts_end"] - ts0) * 1000, 1)
                rec["ok"] = parsed["score"] is not None or is_na
                rec["response"] = {"raw": raw, "score": parsed["score"], "na": is_na,
                                   "tags": parsed.get("tags", []),
                                   "reason": parsed.get("reason", "")}
                rec["usage"] = usage
                calls.append(rec)
                # N/A 是有效终态（维度不适用），不重试；仅「解析为空」才重试
                if parsed["score"] is None and not is_na and attempt < self.max_retries:
                    last_err = "answer had no parseable score"
                    continue
                return JudgeResponse(
                    score=parsed["score"], na=is_na, confidence=parsed.get("confidence", 0.0),
                    tags=parsed.get("tags", []), reason=parsed.get("reason", ""),
                    metrics={"source": "vlm", "marker": self.marker, "media": kind,
                             **({"na": True} if is_na else {})},
                    usage=usage, calls=calls,
                )
            except Exception as e:
                last_err = f"{type(e).__name__}: {e}"
                rec["ts_end"] = time.time()
                rec["duration_ms"] = round((rec["ts_end"] - ts0) * 1000, 1)
                rec["ok"] = False
                rec["error"] = last_err
                # 只重试传输错误与 408/429/5xx（口径同 gateway._retryable）；401/400 等重试也不会好
                retry = attempt < self.max_retries and bridge._retryable(e)
                # 429 走长退避（10–40s + 抖动），让重试落在服务端限流缓解之后
                delay = _retry_backoff(e, attempt) if retry else 0.0
                rec["retry_in_s"] = round(delay, 1) if retry else None
                calls.append(rec)
                if not retry:
                    break
                await asyncio.sleep(delay)
        # 优雅失败：不抛异常，返回 None + 原因（该维计为已调用，整单不崩）
        return JudgeResponse(score=None, confidence=0.0, tags=[],
                             reason=f"judge call failed: {last_err}",
                             metrics={"source": "vlm", "marker": self.marker, "error": str(last_err)},
                             usage={"model": self.marker}, calls=calls)

    def _bbox_order(self, config: Dict[str, Any]) -> str:
        """Gemini 无视 prompt 里的坐标顺序说明，强制按内部 yxyx 填数；其余家用 xyxy。"""
        if config.get("adapter") == "google":
            return "yxyx"
        s = f"{self.marker} {config.get('model','')}".lower()
        return "yxyx" if ("gemini" in s or "google" in s) else "xyxy"

    async def judge_agentic(self, req: JudgeRequest,
                            tool_names: Optional[Sequence[str]] = None,
                            max_steps: Optional[int] = None) -> JudgeResponse:
        """多轮 agentic 判分：把该维度声明的 agent 工具交给 VLM 自主调用，边看边判。

        工具集由维度的 `agent_tools` 声明（见 schema/_toolsets.py，旧的 `agentic_zoom: True`
        等价于只给 zoom）；tool_names 显式传入时以它为准，便于单测。流程：
          轮 0..N-1：带 tools 提问 → 模型请求看细节 → 本地执行工具，
                     产出图作为下一轮 user 媒体回喂；
          轮 N（步数上限）：不再给 tools，强制模型据已看清的细节输出评分 JSON。
        每轮 VLM 调用与每次工具执行都记入 calls（前端「API 调用记录」可视化产出图）。
        任何异常都不抛，退回结果或由子 agent 回退普通 judge。

        三个护栏（缺了它们模型会把步数刷满或卡死）：
          · 同一 (工具, 参数) 重复调用上限 _TOOL_MAX_REPEAT——超限返回 error 让它换地方看；
          · 单次工具执行超时 _TOOL_TIMEOUT_S；
          · 步数上限 max_steps。
        """
        import tempfile
        from pathlib import Path

        import dramachain.agents.tools as tools  # noqa: F401  触发工具注册（包 __init__ 会 import zoom_in 等）
        from dramachain.agents.tools._image_io import file_to_data_uri
        from dramachain.agents.tools.registry import (TOOL_REGISTRY, ToolContext,
                                     export_openai_schema, get_tools)

        from dramachain.schema._toolsets import resolve_agent_tools

        if tool_names is None:
            tool_names = resolve_agent_tools(req.dim)
        if not tool_names:                       # 该维度没声明 agent 工具 → 普通判分
            return await self.judge(req)
        if max_steps is None:
            max_steps = max(1, _env_int("DRAMACHAIN_ZOOM_MAX_STEPS", 4))
        call, adapter, config, _ = bridge.get_call_handles(self.marker)
        prepare_question = bridge.get_prepare_question()
        client = await self._client_get(config.get("timeout", 600))

        try:
            media_urls, kind, media_labels = self._build_media(req, config)
        except MediaUnavailable as e:
            return self._media_failure(e)
        if not media_urls:                       # 无图可放大 → 普通判分
            return await self.judge(req)
        # 发给模型的整图按字节预算下采样；ToolContext 里【仍放原图 URL】，
        # 这样 zoom 裁的是原始分辨率，痣/疤这类小锚点不会因为整图缩放而丢。
        display_urls, fit_info = await asyncio.to_thread(
            _fit_media_payload, media_urls, bool(config.get("download_images")))
        bbox_order = self._bbox_order(config)
        try:
            tools_schema = export_openai_schema(get_tools(list(tool_names)), bbox_order)
        except Exception:
            return await self.judge(req)

        # 工具说明直接取 ToolSpec.description，避免在 prompt 里手写第二遍、改了工具忘同步
        tool_lines = "\n".join(
            f"  · {n}：{(TOOL_REGISTRY[n].description or '').strip()}"
            for n in tool_names if n in TOOL_REGISTRY)
        # 视频/成片：ffmpeg 系工具（抽帧/切音频/OCR/ASR）要的是【本地文件】，而喂给 VLM 的
        # media_urls 是远端视频 URL；两者不是一回事，故本地路径单独经 ctx.videos 传下去。
        # 同时把视频 URL 从 ctx.images 里剔掉——images 混进 mp4 后 image_zoom_in(img_idx=0)
        # 会拿到视频文件而报错，img_idx 的编号也会跟着串位。
        local_videos = _local_video_paths(req.media)
        img_media = [u for u in media_urls if not _looks_like_video(u)]
        cur_q = build_judge_prompt(req, kind) + (
            "\n\n【看清细节再判（可选，可多轮）】：" + _zoom_focus(req.dim) +
            "\n本维度可用工具：\n" + tool_lines + agent_tools_usage(len(local_videos)) +
            "看清后【不要再调用工具】，直接输出上面要求的评分 JSON。")
        sys_prompt = ("你是专业的短剧生成质量评测专家。可用给定工具逐 facet 核对画面细节，"
                      "核对清楚后严格按 rubric 打分，最终只输出 JSON。")

        work = Path(tempfile.mkdtemp(prefix="zoom_", dir=_zoom_tmp_base()))
        ctx = ToolContext(work_dir=work, images=img_media, videos=local_videos,
                          bbox_order=bbox_order)
        history: List[Dict[str, Any]] = []
        cur_media = list(display_urls)            # 发出去的是缩放后的整图（ctx.images 仍是原图）
        calls: List[Dict[str, Any]] = []
        if fit_info.get("fitted"):
            calls.append({"type": "note", "name": "media_fit", "phase": "随附媒体下采样",
                          "ts_start": time.time(), "ok": True, "output": fit_info})
        repeat: Dict[str, int] = {}              # (工具,参数) → 已调次数，见 _TOOL_MAX_REPEAT
        usage_acc = {"prompt_tokens": 0, "completion_tokens": 0, "model": self.marker}
        parsed: Optional[Dict[str, Any]] = None
        raw = ""

        def _acc(u: Dict[str, Any]) -> None:
            usage_acc["prompt_tokens"] += int((u or {}).get("prompt_tokens", 0) or 0)
            usage_acc["completion_tokens"] += int((u or {}).get("completion_tokens", 0) or 0)

        for step in range(max_steps + 1):
            last = (step == max_steps)           # 最后一轮撤走 tools，强制出分
            # cur_q/cur_media 是「待发送的下一轮 user 消息」，发出即消费掉：这样循环结束后
            # 只要它们还非空，就说明那一轮的放大结果还没送给模型，收尾时要带上（见循环后）。
            send_q, send_media = cur_q, cur_media
            cur_q, cur_media = "", []
            q: Dict[str, Any] = {
                "question": send_q, "system_prompt": sys_prompt,
                "media_urls": json.dumps(send_media, ensure_ascii=False),
                "video_fps": _video_fps_for(req.sample),
                "messages": history,
            }
            if not last:
                q["tools"] = tools_schema
                q["tool_choice"] = "auto"
            ts0 = time.time()
            rec: Dict[str, Any] = {
                "type": "vlm", "name": self.marker, "phase": "判分·zoom核对",
                "attempt": step + 1, "ts_start": ts0,
                "request": {"media_kind": _short_media_kind(kind), "n_media": len(send_media),
                            "media_urls": _safe_media_urls(send_media),
                            "system_prompt": sys_prompt, "question": send_q},
            }
            try:
                qq = await prepare_question(client, config, q)
                result = await call(client, adapter, config, qq)
            except Exception as e:
                rec["ts_end"] = time.time()
                rec["duration_ms"] = round((rec["ts_end"] - ts0) * 1000, 1)
                rec["ok"] = False
                rec["error"] = f"{type(e).__name__}: {e}"
                calls.append(rec)
                _release_session(ctx)
                fb = await self.judge(req)       # 调用失败 → 回退普通判分，附带已产生记录
                fb.calls = calls + (fb.calls or [])
                return fb

            raw = getattr(result, "response", "") or ""
            tcs = getattr(result, "tool_calls", None)
            amsg = getattr(result, "assistant_message", None) or {"role": "assistant", "content": raw}
            _acc(getattr(result, "usage", {}) or {})
            rec["ts_end"] = time.time()
            rec["duration_ms"] = round((rec["ts_end"] - ts0) * 1000, 1)
            rec["ok"] = True
            rec["response"] = {"raw": raw, "n_tool_calls": len(tcs or [])}
            rec["usage"] = {**(getattr(result, "usage", {}) or {}), "model": self.marker}
            calls.append(rec)

            # 落进多轮上下文：当前 user 轮 + assistant（含 tool_calls，供下一轮引用）
            history.append({"role": "user", "content": send_q, "media_urls": send_media})
            history.append(amsg)

            if not tcs:                          # 模型给最终答复 → 解析出分
                parsed = _parse(raw, req.dim)
                break

            # 执行放大工具；assistant(tool_calls) 后紧跟 tool 结果消息（OpenAI 约束）
            next_media: List[str] = []
            for tc in tcs:
                fn = tc.get("function") or {}
                name = fn.get("name") or ""
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except Exception:
                    args = {}
                tstart = time.time()
                trec: Dict[str, Any] = {
                    "type": "tool", "name": name, "phase": "取证·zoom放大",
                    "ts_start": tstart,
                    "request": {"prompt": json.dumps(args, ensure_ascii=False)},
                }
                try:
                    spec = TOOL_REGISTRY.get(name)
                    if spec is None:
                        raise KeyError(f"未注册工具 {name}")
                    # 重复调用护栏：同一 (工具, 参数) 反复调只会把步数刷满、看不到新东西。
                    # 不抛异常而是把 error 回给模型，让它改看别处。
                    dedup = f"{name}|{json.dumps(args, ensure_ascii=False, sort_keys=True)}"
                    repeat[dedup] = repeat.get(dedup, 0) + 1
                    if repeat[dedup] > _TOOL_MAX_REPEAT:
                        raise RuntimeError(
                            f"repeat_limit_exceeded: 已用相同参数调用过 {name} "
                            f"{_TOOL_MAX_REPEAT} 次，请改看其它区域或直接给出评分")
                    tr = await asyncio.wait_for(
                        asyncio.to_thread(spec.callable, args, ctx), timeout=_TOOL_TIMEOUT_S)
                    tool_text = tr.text or ""
                    imgs = tr.all_image_paths()
                    for p in imgs:
                        ctx.images.append(p)
                        next_media.append(file_to_data_uri(p))
                    trec["ok"] = True
                    trec["output"] = _safe_json_load(tool_text)
                    if imgs:
                        trec["visual"] = {
                            "tool": name, "kind": "img", "annotated": name != _ZOOM_TOOL,
                            "items": [{"data_uri": file_to_data_uri(imgs[-1]),
                                       "caption": args.get("label") or args.get("reason") or name}],
                        }
                except Exception as e:
                    tool_text = json.dumps({"error": f"{type(e).__name__}: {e}"}, ensure_ascii=False)
                    trec["ok"] = False
                    trec["error"] = f"{type(e).__name__}: {e}"
                trec["ts_end"] = time.time()
                trec["duration_ms"] = round((trec["ts_end"] - tstart) * 1000, 1)
                # name 供 Google adapter 构造 functionResponse.name（须与 functionCall.name 一致，
                # 否则 Gemini 400）；OpenAI adapter 只读 tool_call_id/content，忽略 name 无副作用。
                history.append({"role": "tool", "tool_call_id": tc.get("id", ""),
                                "name": name, "content": tool_text})
                calls.append(trec)

            if next_media:                       # 把放大结果作为下一轮 user 媒体回喂
                cur_media = next_media
                cur_q = "以上是你请求放大的区域结果。请继续放大核对其它细节，或据此给出最终评分 JSON。"
            else:
                cur_media = []
                cur_q = "放大未产出图像。请根据已看到的内容给出最终评分 JSON。"

        if parsed is None:                       # 步数用尽仍未出分 → 用最后一次 raw 尽力解析
            parsed = _parse(raw, req.dim)
        # 步数用尽仍拿不到分数：最后一轮虽已撤掉 tools，模型却可能依然只回 tool_call、不给任何文本，
        # 于是这里解析到的是空串 → 记「空响应」，前几轮的放大核对全部作废、整条 job 被判失败。
        # 配了多工具的维度尤其常见：撤掉 tools 只是不再【提供】工具，拦不住模型继续【请求】工具。
        # 故补一轮显式收尾——不带工具、把待发的放大结果一并给它，并明确只要 JSON。
        if parsed.get("score") is None and not parsed.get("na"):
            # cur_q 非空 = 最后一轮的放大结果还没送出（循环在工具执行后耗尽），一并带上再要结论。
            close_q = ((cur_q + "\n\n" if cur_q else "")
                       + "【收尾】核对到此结束：请【不要再调用任何工具】，"
                       "仅依据以上你已经看到的内容，严格按前面要求的格式只输出评分 JSON"
                       "（不要 markdown、不要多余文字）。")
            ts0 = time.time()
            rec = {"type": "vlm", "name": self.marker, "phase": "判分·收尾出分",
                   "attempt": max_steps + 2, "ts_start": ts0,
                   "request": {"media_kind": _short_media_kind(kind), "n_media": len(cur_media),
                               "media_urls": _safe_media_urls(cur_media),
                               "system_prompt": sys_prompt, "question": close_q}}
            try:
                qq = await prepare_question(client, config, {
                    "question": close_q, "system_prompt": sys_prompt,
                    "media_urls": json.dumps(cur_media, ensure_ascii=False),
                    "video_fps": _video_fps_for(req.sample), "messages": history})
                result = await call(client, adapter, config, qq)
                raw = getattr(result, "response", "") or ""
                _acc(getattr(result, "usage", {}) or {})
                rec["ok"] = True
                rec["response"] = {"raw": raw, "n_tool_calls": 0}
                rec["usage"] = {**(getattr(result, "usage", {}) or {}), "model": self.marker}
                parsed = _parse(raw, req.dim)
            except Exception as e:                # noqa: BLE001  收尾失败不抛：下面还有一层回退
                rec["ok"] = False
                rec["error"] = f"{type(e).__name__}: {e}"
            rec["ts_end"] = time.time()
            rec["duration_ms"] = round((rec["ts_end"] - ts0) * 1000, 1)
            calls.append(rec)
        _release_session(ctx)                    # 回收带生命周期的工具资源
        # 收尾仍不出分 → 回退普通判分（与上面调用异常时同一处理）。放弃了 zoom 的核对结果，
        # 但至少给出分数，不让整条 job 因为一个维度收不了尾而失败、还得整条续跑。
        if parsed.get("score") is None and not parsed.get("na"):
            fb = await self.judge(req)
            fb.calls = calls + (fb.calls or [])
            return fb
        is_na = bool(parsed.get("na"))
        calls.sort(key=lambda r: r.get("ts_start") or 0)
        n_zoom = sum(1 for c in calls if c.get("phase") == "取证·zoom放大")
        return JudgeResponse(
            score=parsed.get("score"), na=is_na, confidence=parsed.get("confidence", 0.0),
            tags=parsed.get("tags", []), reason=parsed.get("reason", ""),
            metrics={"source": "vlm-zoom", "marker": self.marker, "media": kind,
                     "zoom_steps": n_zoom, **({"na": True} if is_na else {})},
            usage=usage_acc, calls=calls,
        )

    async def aclose(self):
        if self._client is not None:
            await self._client.aclose()
            self._client = None
