"""视频工具集.

8 个工具：

ffmpeg-only（无需额外模型）：
- `video_probe`：ffprobe 拿元数据 + 可选 hardsub 检测 hint（lower-1/3 OCR 抽样）
- `video_extract_frame`：抽指定时刻关键帧 PNG 给模型 zoom-in
- `video_extract_clip_audio`：抽指定时段音频到 wav（落盘记录用，不回传音频给模型）
- `video_extract_subtitles`：提取内嵌字幕轨（softsub）→ SRT 文本
- `video_detect_scenes`：场景切换检测 → 候选时间戳列表

本地 CPU 推理小模型（需要 `perception` extra：pip install -e ".[perception]"）：
- `video_asr_segment`：faster-whisper int8 ASR（依次找 large-v3、large-v3-turbo、small）→ 段级时间戳台词
- `video_ocr_frame`：RapidOCR（默认）→ 帧级 OCR 文本 + bbox；PaddleOCR PP-OCRv5 为可选引擎，
  需另行安装 paddleocr（及 paddlepaddle）并设 DRAMACHAIN_OCR_ENGINE=paddle
- `video_detect_audio_events`：PANNs CNN14 → 全片 / 分段声音事件标签；panns_inference 不在
  perception extra 里，需另行 pip install panns-inference

视频路径约定：优先取 `ctx.videos[0]`，回退 `ctx.images[0]`（见 _resolve_video_path）。
所有工具都先校验文件存在 + 扩展名是视频 / 音频；不是 → 返回 error JSON
不抛异常，让 agent 能处理。

ffmpeg / ffprobe 依赖系统二进制：
  apt-get install ffmpeg     # 含 ffprobe

模型权重：默认放在 `dramachain/agents/.infer_models/`（gitignored，由
dramachain/agents/models/download.sh 下载）；优先级 ``$DRAMACHAIN_INFER_MODELS_DIR`` > 默认路径。
模型/依赖缺失时各工具返回 error JSON（含安装提示），**不会**让 agent 崩。

跨平台：subprocess 跑 ffmpeg / ffprobe，不依赖 python 封装库。
"""

from __future__ import annotations

import json
import logging
import os
import re
import select
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

from dramachain._ffmpeg import find as _resolve_media_bin
from .registry import ToolContext, ToolResult, ToolSpec, register_tool

logger = logging.getLogger(__name__)


_VIDEO_EXTS = {".mp4", ".mov", ".webm", ".mkv", ".m4v", ".avi", ".flv"}
_AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg"}
_MEDIA_EXTS = _VIDEO_EXTS | _AUDIO_EXTS


def _resolve_video_path(ctx: ToolContext) -> str | None:
    """从 ToolContext 里取视频本地路径。

    优先 ctx.videos[0]（判分链路走这里：images 只放图，视频单独给，img_idx 语义才不会串）；
    回退 ctx.images[0]（agents.tools.media.call_video_tool 按此约定传视频）。
    两处都要求是【本地存在的媒体文件】——远端 URL 交给 ffmpeg 会挂在网络上，
    调用方应先落盘（prepare_sample_media 已经这么做）。
    """
    for cand in (list(ctx.videos or []) + list(ctx.images or []))[:8]:
        p = str(cand or "")
        if p and Path(p).suffix.lower() in _MEDIA_EXTS and Path(p).is_file():
            return p
    return None


def _ffmpeg() -> str:
    return _resolve_media_bin("ffmpeg", "DRAMACHAIN_FFMPEG") or "ffmpeg"


def _ffprobe() -> str:
    return _resolve_media_bin("ffprobe", "DRAMACHAIN_FFPROBE") or "ffprobe"


def _check_ffmpeg() -> str | None:
    """返回 None 表示 ffmpeg / ffprobe 都可用；否则返回错误说明."""
    if _resolve_media_bin("ffmpeg", "DRAMACHAIN_FFMPEG") is None:
        return "ffmpeg not found (install ffmpeg or set DRAMACHAIN_FFMPEG=/path/to/ffmpeg)"
    if _resolve_media_bin("ffprobe", "DRAMACHAIN_FFPROBE") is None:
        return "ffprobe not found (install ffmpeg or set DRAMACHAIN_FFPROBE=/path/to/ffprobe)"
    return None


def _run_subprocess(cmd: list[str], *, timeout: int = 60) -> tuple[int, str, str]:
    """跑 subprocess；返回 (returncode, stdout, stderr)；二进制截 8KB 防爆 prompt."""
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True,
            timeout=timeout, check=False,
        )
    except subprocess.TimeoutExpired as e:
        return (-1, "", f"timeout after {timeout}s: {e}")
    except FileNotFoundError as e:
        return (-1, "", f"binary not found: {e}")
    return (result.returncode,
            (result.stdout or "")[:8192],
            (result.stderr or "")[:8192])


# ─────────────────────────────────────────────────────────────────────────
# 本地推理小模型 — 路径解析 + 懒加载单例
#
# faster-whisper / RapidOCR / PANNs 三个工具共享下面的：
#   - _resolve_infer_models_dir()：读 env 优先 / fallback dramachain/agents/.infer_models
#   - _get_ocr_instance() / _get_asr_instance() / _get_sed_instance()
#     模块级单例 + threading.Lock 防并发首调时双初始化；初始化失败的对象会缓存
#     一个 sentinel，避免反复 fall-through 拖慢 agent
#
# 任何推理包 / 权重缺失 → 工具调用层返回 error JSON 不抛异常，让 agent 选择
# 走 ffmpeg-only fallback 路径。
# ─────────────────────────────────────────────────────────────────────────


_INFER_SINGLETONS: dict[str, Any] = {}
_INFER_LOCK = threading.Lock()
_LOAD_FAILED = object()    # sentinel：上次 init 失败 → 不再重试


def _resolve_infer_models_dir() -> Path:
    """优先 env DRAMACHAIN_INFER_MODELS_DIR；fallback dramachain/agents/.infer_models."""
    env = os.environ.get("DRAMACHAIN_INFER_MODELS_DIR")
    if env:
        return Path(env).resolve()
    # dramachain/agents/tools/video_tools.py → dramachain/agents
    return Path(__file__).resolve().parent.parent / ".infer_models"


class _PaddleOCRAdapter:
    """把 PaddleOCR 3.x 的 predict 输出统一成 RapidOCR 风格：调用返回 (items, elapse)，
    items = [[poly(4×[x,y]), text, conf], ...]，供 _video_ocr_frame 原样解析。"""

    def __init__(self, inst: Any):
        self.inst = inst

    def __call__(self, img_path: str):
        try:
            pages = self.inst.predict(img_path)          # 3.x 推荐入口
        except Exception:
            pages = self.inst.ocr(img_path)              # 兜底旧接口
        items: list = []
        for page in (pages or []):
            get = page.get if hasattr(page, "get") else (lambda k, d=None: page[k] if k in page else d)
            texts = get("rec_texts") or []
            scores = get("rec_scores") or []
            polys = get("rec_polys")
            if polys is None:
                polys = get("dt_polys") or []
            for poly, text, score in zip(polys, texts, scores):
                try:
                    pts = [[float(p[0]), float(p[1])] for p in poly]
                except Exception:    # noqa: BLE001
                    continue
                items.append([pts, str(text or ""), float(score or 0.0)])
        return items, 0.0


def _last_physical_gpu() -> str:
    """最后一张物理卡序号字符串（nvidia-smi -L 计数，忽略 CVD 掩码）；无 GPU/失败 → ''。"""
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=10)
        n = sum(1 for ln in out.stdout.splitlines() if ln.strip().startswith("GPU "))
        if n > 0:
            return str(n - 1)
    except Exception:    # noqa: BLE001
        pass
    return ""


def _kill_proc(proc) -> None:
    try:
        if proc and proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
    except Exception:    # noqa: BLE001
        pass


def _readline_timeout(stream, timeout: float):
    """带超时读一行；无数据/超时 → None（可能是子进程段错误或卡死）。"""
    try:
        r, _, _ = select.select([stream], [], [], timeout)
    except Exception:    # noqa: BLE001
        return None
    if not r:
        return None
    try:
        return stream.readline()
    except Exception:    # noqa: BLE001
        return None


class _SubprocPaddleOCR:
    """常驻 paddle OCR 子进程包装：__call__(img)->(items, elapse)，与 _PaddleOCRAdapter 同接口。
    子进程跑同目录的 _ocr_worker.py（协议见其模块说明）。子进程段错误只杀子进程；
    侦测 worker 死亡→重启≤2 次，再不行→透明降级进程内 RapidOCR，
    对上层完全无感（绝不把不可捕获的 SIGSEGV 抛给主流程）。"""

    def __init__(self):
        self.proc = None
        self._fallback = None                 # 一旦降级则常驻 RapidOCR
        self._respawns = 0
        self._lock = threading.Lock()
        self._base = "paddleocr-" + (os.environ.get("DRAMACHAIN_PADDLE_OCR_VERSION") or "PP-OCRv5")

    def label(self) -> str:
        if self._fallback is not None:
            return "rapidocr(paddle-subproc-degraded)"
        return self._base + "(subproc)"

    def _spawn(self) -> None:
        worker = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_ocr_worker.py")
        env = dict(os.environ)
        ocr_dev = (os.environ.get("DRAMACHAIN_OCR_DEVICE") or "gpu").strip().lower()
        cvd = ""
        if ocr_dev.startswith("cpu"):
            env["DRAMACHAIN_OCR_DEVICE"] = "cpu"                 # 显式 CPU（关 oneDNN，慢但稳）
        else:
            forced = (os.environ.get("DRAMACHAIN_OCR_CUDA") or "").strip()
            parent_cvd = (os.environ.get("CUDA_VISIBLE_DEVICES") or "").strip()
            if forced:
                cvd = forced                                  # 显式指定 OCR 卡（物理序号）
                env["CUDA_VISIBLE_DEVICES"] = cvd
                env["DRAMACHAIN_OCR_DEVICE"] = "gpu"
            elif parent_cvd:
                # 父进程已限定可见卡（如多进程分片各自钉卡）→ 继承，勿另挑，避免跨分片撞同一卡
                cvd = parent_cvd
                env["DRAMACHAIN_OCR_DEVICE"] = "gpu"
            else:
                # 单进程全卡可见 → 钉末卡，避开 torch 默认 cuda:0 的争用
                last = _last_physical_gpu()
                if last == "":
                    env["DRAMACHAIN_OCR_DEVICE"] = "cpu"
                else:
                    cvd = last
                    env["CUDA_VISIBLE_DEVICES"] = last
                    env["DRAMACHAIN_OCR_DEVICE"] = "gpu"
        proc = subprocess.Popen(
            [sys.executable, worker], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, env=env, text=True, bufsize=1)
        line = _readline_timeout(proc.stdout, 240)            # 首次含权重加载，放宽
        if not line:
            _kill_proc(proc)
            raise RuntimeError("OCR worker 启动无响应（可能加载超时）")
        try:
            msg = json.loads(line)
        except Exception:    # noqa: BLE001
            _kill_proc(proc)
            raise RuntimeError("OCR worker 启动响应非 JSON")
        if msg.get("fatal") or not msg.get("ready"):
            _kill_proc(proc)
            raise RuntimeError(f"OCR worker 未就绪：{msg.get('fatal') or msg}")
        self.proc = proc
        logger.info(f"OCR 子进程就绪：{msg.get('engine')} device={msg.get('device')} CVD={cvd or 'cpu'}")

    def _ensure_fallback(self):
        if self._fallback is None:
            from rapidocr_onnxruntime import RapidOCR  # type: ignore
            self._fallback = RapidOCR()
            logger.warning("OCR 子进程不可用，透明降级为进程内 RapidOCR")
        return self._fallback

    def __call__(self, img_path: str):
        with self._lock:
            if self._fallback is not None:
                return self._fallback(str(img_path))
            for _ in range(2):
                try:
                    if self.proc is None or self.proc.poll() is not None:
                        if self._respawns >= 2:
                            break
                        self._respawns += 1
                        self._spawn()
                    self.proc.stdin.write(json.dumps({"img": str(img_path)}) + "\n")
                    self.proc.stdin.flush()
                    line = _readline_timeout(self.proc.stdout, 120)
                    if not line:                              # 无响应=段错误/卡死 → 杀掉重试
                        _kill_proc(self.proc)
                        self.proc = None
                        continue
                    msg = json.loads(line)
                    return msg.get("items", []), 0.0
                except (BrokenPipeError, OSError, ValueError):
                    _kill_proc(self.proc)
                    self.proc = None
                    continue
            return self._ensure_fallback()(str(img_path))     # 反复失败 → 永久降级


def _get_ocr_instance() -> Any:
    """懒加载 OCR 单例：DRAMACHAIN_OCR_ENGINE=rapidocr(默认)/paddle。
    PaddleOCR 为可选引擎：需另行安装 paddleocr，并显式设 DRAMACHAIN_OCR_ENGINE=paddle。
    paddle 默认走【隔离子进程】(DRAMACHAIN_OCR_ISOLATE=1，worker 为 _ocr_worker.py)，规避 GPU
    FusedConv2dAddActKernel 段错误串台；子进程崩→透明降级 RapidOCR。paddle 不可用时回退
    rapidocr；均失败返回 _LOAD_FAILED，调用方应返回 error。"""
    with _INFER_LOCK:
        cached = _INFER_SINGLETONS.get("ocr")
        if cached is _LOAD_FAILED:
            return _LOAD_FAILED
        if cached is not None:
            return cached
        engine = (os.environ.get("DRAMACHAIN_OCR_ENGINE") or "rapidocr").strip().lower()
        isolate = (os.environ.get("DRAMACHAIN_OCR_ISOLATE", "1").strip().lower()
                   not in ("0", "false", "no", "off"))
        inst = None
        if engine == "paddle" and isolate:
            # paddle 默认走隔离子进程（不 import torch，paddle 用自带 cuDNN；钉专用卡）→ 免疫段错误
            try:
                w = _SubprocPaddleOCR()
                w._spawn()                          # 立即起 worker + 校验 ready（首用不再等）
                inst = w
                logger.info(f"OCR 引擎：{w.label()}")
            except Exception as e:    # noqa: BLE001
                logger.warning(f"OCR 子进程启动失败，回退 RapidOCR：{e}")
                inst = None
        elif engine == "paddle":
            # 显式关隔离(DRAMACHAIN_OCR_ISOLATE=0)：进程内 paddle（有 GPU 崩风险）
            try:
                os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
                from paddleocr import PaddleOCR  # type: ignore
                ocr_ver = (os.environ.get("DRAMACHAIN_PADDLE_OCR_VERSION") or "PP-OCRv5").strip()
                device = (os.environ.get("DRAMACHAIN_OCR_DEVICE") or "gpu").strip()
                inst = _PaddleOCRAdapter(PaddleOCR(
                    lang="ch",
                    ocr_version=ocr_ver,
                    device=device,
                    enable_mkldnn=False,
                    use_doc_orientation_classify=False,
                    use_doc_unwarping=False,
                    use_textline_orientation=False,
                ))
                logger.info(f"OCR 引擎：PaddleOCR {ocr_ver} (device={device}, 进程内)")
            except Exception as e:    # noqa: BLE001
                logger.warning(f"PaddleOCR 加载失败，回退 RapidOCR：{e}")
                inst = None
        if inst is None:
            try:
                from rapidocr_onnxruntime import RapidOCR  # type: ignore
                inst = RapidOCR()
                logger.info("OCR 引擎：RapidOCR")
            except Exception as e:    # noqa: BLE001
                logger.warning(f"RapidOCR 加载失败：{e}")
                _INFER_SINGLETONS["ocr"] = _LOAD_FAILED
                return _LOAD_FAILED
        _INFER_SINGLETONS["ocr"] = inst
        return inst


def active_ocr_engine() -> str:
    """返回当前实际生效的 OCR 引擎标签（区分 paddle 回退到 rapidocr 的情形）；
    引擎尚未加载时按 DRAMACHAIN_OCR_ENGINE（默认 rapidocr）返回。"""
    inst = _INFER_SINGLETONS.get("ocr")
    if isinstance(inst, _SubprocPaddleOCR):
        return inst.label()
    if isinstance(inst, _PaddleOCRAdapter):
        return "paddleocr-" + (os.environ.get("DRAMACHAIN_PADDLE_OCR_VERSION") or "PP-OCRv5")
    if inst is not None and inst is not _LOAD_FAILED:
        return "rapidocr"
    return (os.environ.get("DRAMACHAIN_OCR_ENGINE") or "rapidocr").strip().lower()


def _asr_plans() -> list[tuple[str, int, str]]:
    """ASR 的设备尝试顺序，元素为 (device, device_index, compute_type)。

    默认 CPU int8，**不是**因为 CPU 更好，而是因为同进程内 GPU 会崩：判分进程一定先加载了
    torch(cuda)，此后 ctranslate2 在 cuda 上构造 WhisperModel 会直接 SIGSEGV，且这是信号级崩溃、
    try/except 抓不到——一旦默认开 GPU，整个 driver 会被打死，比慢得多严重。
    与 InsightFace 走 CPU 是同一类 cuDNN 符号冲突（见 perception._ort_use_gpu）。
    要用 GPU 只能像 OCR 那样放到独立子进程里（见 _SubprocPaddleOCR）。
    `DRAMACHAIN_ASR_DEVICE=gpu` 可显式尝试（会崩，仅供排查该冲突用）；`DRAMACHAIN_ASR_GPU=N` 指定卡。
    不指定卡时按 pid 轮选：同时跑多个 driver 时避免全挤在 0 号卡上。
    """
    want = (os.environ.get("DRAMACHAIN_ASR_DEVICE") or "cpu").strip().lower()
    cpu_plan = ("cpu", 0, "int8")
    if not (want.startswith("gpu") or want.startswith("cuda")):
        return [cpu_plan]
    try:
        import torch
        n = int(torch.cuda.device_count()) if torch.cuda.is_available() else 0
    except Exception:                                            # noqa: BLE001  没装/不可用 → CPU
        n = 0
    if not n:
        return [cpu_plan]
    pin = (os.environ.get("DRAMACHAIN_ASR_GPU") or "").strip()
    idx = int(pin) % n if pin.isdigit() else os.getpid() % n
    return [("cuda", idx, "float16"), cpu_plan]


def _get_asr_instance() -> Any:
    """懒加载 faster-whisper 单例（优先 large-v3，缺权重回退 turbo/small；设备见 _asr_plans）。"""
    with _INFER_LOCK:
        cached = _INFER_SINGLETONS.get("asr")
        if cached is _LOAD_FAILED:
            return _LOAD_FAILED
        if cached is not None:
            return cached
        try:
            from faster_whisper import WhisperModel  # type: ignore
        except ImportError as e:
            logger.warning(f"faster_whisper import 失败：{e}")
            _INFER_SINGLETONS["asr"] = _LOAD_FAILED
            return _LOAD_FAILED

        # 优先 large-v3（全量 1.55B，中文最准），次选 turbo（快），再回退 small
        _fw_base = _resolve_infer_models_dir() / "faster_whisper"
        model_dir = None
        for _name in ("large-v3", "large-v3-turbo", "small"):
            _d = _fw_base / _name
            if (_d / "model.bin").is_file():
                model_dir = _d
                break
        if model_dir is None:
            logger.warning(
                f"faster-whisper 模型未找到（查找 large-v3/large-v3-turbo/small）：{_fw_base}；"
                "请先下载权重到该目录",
            )
            _INFER_SINGLETONS["asr"] = _LOAD_FAILED
            return _LOAD_FAILED

        inst = None
        for device, device_index, compute_type in _asr_plans():
            try:
                cand = WhisperModel(
                    str(model_dir),
                    device=device,
                    device_index=device_index,
                    compute_type=compute_type,
                    num_workers=1,
                )
                # 预热半秒静音：CUDA 的 kernel/cuDNN 初始化发生在【首次推理】而非构造时，
                # 不预热的话「构造成功、一转写就炸」的环境会把错误漏到每一次真实调用上，
                # 那时已经没有回退机会（工具直接判失败）。在这里试一次即可当场降级 CPU。
                import numpy as np
                list(cand.transcribe(np.zeros(8000, dtype="float32"), beam_size=1)[0])
                inst = cand
                _INFER_SINGLETONS["asr_device"] = f"{device}/{compute_type}"
                break
            except Exception as e:    # noqa: BLE001  这一档不行就试下一档（GPU → CPU）
                logger.warning(f"WhisperModel({device}:{device_index}/{compute_type}) 不可用：{e}")
        if inst is None:
            _INFER_SINGLETONS["asr"] = _LOAD_FAILED
            return _LOAD_FAILED
        _INFER_SINGLETONS["asr"] = inst
        _INFER_SINGLETONS["asr_model"] = model_dir.name
        return inst


def _get_sed_instance() -> tuple[Any, list[str]] | object:
    """懒加载 PANNs CNN14 单例 + labels 列表。返回 (AudioTagging, labels)
    或 _LOAD_FAILED."""
    with _INFER_LOCK:
        cached = _INFER_SINGLETONS.get("sed")
        if cached is _LOAD_FAILED:
            return _LOAD_FAILED
        if cached is not None:
            return cached
        try:
            from panns_inference import AudioTagging  # type: ignore
            # 不同版本的 panns_inference labels 位置不同 — 兼容两种
            try:
                from panns_inference.config import labels as panns_labels  # type: ignore
            except ImportError:
                from panns_inference.labels import labels as panns_labels  # type: ignore
        except ImportError as e:
            logger.warning(f"panns_inference import 失败：{e}")
            _INFER_SINGLETONS["sed"] = _LOAD_FAILED
            return _LOAD_FAILED

        ckpt = _resolve_infer_models_dir() / "panns" / "Cnn14_mAP=0.431.pth"
        if not ckpt.is_file():
            logger.warning(
                f"PANNs CNN14 权重未找到：{ckpt}；"
                "请先下载权重到该路径",
            )
            _INFER_SINGLETONS["sed"] = _LOAD_FAILED
            return _LOAD_FAILED

        try:
            inst = AudioTagging(checkpoint_path=str(ckpt), device="cpu")
        except Exception as e:    # noqa: BLE001
            logger.warning(f"AudioTagging 初始化失败：{e}")
            _INFER_SINGLETONS["sed"] = _LOAD_FAILED
            return _LOAD_FAILED
        bundle = (inst, list(panns_labels))
        _INFER_SINGLETONS["sed"] = bundle
        return bundle


def _get_dnsmos_instance() -> tuple[Any, Any] | object:
    """懒加载 DNSMOS（微软 DNS-Challenge P.835）双 onnx 单例。

    返回 (primary_session, p808_session) 或 _LOAD_FAILED。
    - primary：``sig_bak_ovrl.onnx`` 输入 9.01s 原始波形 → [sig, bak, ovrl] 原始分。
    - p808   ：``model_v8.onnx`` 输入 mel 谱 → P808 MOS。
    权重放 ``.infer_models/dnsmos/{sig_bak_ovrl.onnx, model_v8.onnx}``；
    缺则需先下载。CPU onnxruntime 推理。
    """
    with _INFER_LOCK:
        cached = _INFER_SINGLETONS.get("dnsmos")
        if cached is _LOAD_FAILED:
            return _LOAD_FAILED
        if cached is not None:
            return cached
        try:
            import onnxruntime as ort  # type: ignore
        except ImportError as e:
            logger.warning(f"onnxruntime import 失败：{e}")
            _INFER_SINGLETONS["dnsmos"] = _LOAD_FAILED
            return _LOAD_FAILED
        model_dir = _resolve_infer_models_dir() / "dnsmos"
        primary = model_dir / "sig_bak_ovrl.onnx"
        p808 = model_dir / "model_v8.onnx"
        if not (primary.is_file() and p808.is_file()):
            logger.warning(
                f"DNSMOS onnx 未找到：{model_dir}（需 sig_bak_ovrl.onnx + model_v8.onnx）；"
                "请先下载权重到该目录",
            )
            _INFER_SINGLETONS["dnsmos"] = _LOAD_FAILED
            return _LOAD_FAILED
        try:
            so = ort.SessionOptions()
            so.intra_op_num_threads = 1
            primary_sess = ort.InferenceSession(str(primary), sess_options=so, providers=["CPUExecutionProvider"])
            p808_sess = ort.InferenceSession(str(p808), sess_options=so, providers=["CPUExecutionProvider"])
        except Exception as e:    # noqa: BLE001
            logger.warning(f"DNSMOS onnx 初始化失败：{e}")
            _INFER_SINGLETONS["dnsmos"] = _LOAD_FAILED
            return _LOAD_FAILED
        bundle = (primary_sess, p808_sess)
        _INFER_SINGLETONS["dnsmos"] = bundle
        return bundle


def _missing_dep_result(pkg: str, hint_extra: str = "") -> ToolResult:
    """统一的"依赖缺失"返回。"""
    hint = (
        f'运行 pip install -e ".[perception]"（或 pip install {pkg}）'
        + (f"\n{hint_extra}" if hint_extra else "")
    )
    return ToolResult(text=json.dumps(
        {"error": f"依赖 {pkg} 未安装或权重未下载", "hint": hint},
        ensure_ascii=False,
    ))


def _extract_wav_via_ffmpeg(
    video_path: str, out_wav: Path, *, sr: int = 16000, mono: bool = True,
    start_sec: float | None = None, end_sec: float | None = None,
    timeout: int = 180,
) -> tuple[bool, str]:
    """用 ffmpeg 把视频音轨抽到 wav；返回 (ok, stderr_or_empty)."""
    cmd = [_ffmpeg(), "-y", "-loglevel", "error"]
    if start_sec is not None:
        cmd += ["-ss", f"{start_sec:.2f}"]
    if end_sec is not None and start_sec is not None:
        cmd += ["-t", f"{max(0.1, end_sec - start_sec):.2f}"]
    cmd += [
        "-i", video_path,
        "-vn",
        "-ar", str(sr),
        "-ac", "1" if mono else "2",
        "-acodec", "pcm_s16le",
        str(out_wav),
    ]
    rc, _, stderr = _run_subprocess(cmd, timeout=timeout)
    return (rc == 0 and out_wav.is_file() and out_wav.stat().st_size > 0, stderr)


def _detect_probably_hardsub(
    video_path: str, duration_sec: float, ctx: ToolContext,
) -> bool | None:
    """Best-effort 硬字幕检测：抽 3 帧跑 OCR 看 lower 1/3 是否有重复文本。

    Returns
    -------
    True  : ≥2/3 采样帧底部 1/3 区有可信文本（probably hardsub）
    False : 采样帧底部均无可信文本
    None  : OCR 不可用 / 抽帧失败 / 视频太短 — 跳过 hint
    """
    ocr = _get_ocr_instance()
    if ocr is _LOAD_FAILED:
        return None

    sample_ts = [duration_sec * 0.10, duration_sec * 0.50, duration_sec * 0.90]
    work_dir = Path(ctx.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    has_bottom_text_count = 0
    n_succ = 0
    for i, t_sec in enumerate(sample_ts):
        frame_path = work_dir / f"_hardsub_sample_{i}.png"
        cmd = [
            _ffmpeg(), "-y", "-loglevel", "error",
            "-ss", f"{t_sec:.2f}", "-i", video_path,
            "-vframes", "1", "-vf", "scale='min(1280,iw)':-2",
            str(frame_path),
        ]
        rc, _, _ = _run_subprocess(cmd, timeout=10)
        if rc != 0 or not frame_path.is_file():
            continue
        n_succ += 1

        # 拿图像高度
        try:
            from PIL import Image  # type: ignore
            with Image.open(frame_path) as img:
                _, h = img.size
        except Exception:    # noqa: BLE001
            continue

        try:
            ocr_result, _elapse = ocr(str(frame_path))
        except Exception:    # noqa: BLE001
            continue
        finally:
            # 采样帧不留盘
            try:
                frame_path.unlink()
            except OSError:
                pass

        if not ocr_result:
            continue

        bottom_threshold = h * (2.0 / 3.0)
        for poly, text, conf in ocr_result:
            if not text or len(text.strip()) < 2:
                continue
            ys = [float(p[1]) for p in poly]
            avg_y = sum(ys) / len(ys)
            if avg_y >= bottom_threshold and float(conf) > 0.6:
                has_bottom_text_count += 1
                break

    if n_succ == 0:
        return None
    return has_bottom_text_count >= 2


# ─────────────────────────────────────────────────────────────────────────
# Tool 1：video_probe
# ─────────────────────────────────────────────────────────────────────────

def _video_probe(params: dict, ctx: ToolContext) -> ToolResult:
    if (err := _check_ffmpeg()) is not None:
        return ToolResult(text=json.dumps({"error": err}, ensure_ascii=False))
    video_path = _resolve_video_path(ctx)
    if not video_path:
        return ToolResult(text=json.dumps(
            {"error": "未找到本地视频（ctx.images[0] 不是有效视频文件路径）"},
            ensure_ascii=False,
        ))
    rc, stdout, stderr = _run_subprocess([
        _ffprobe(), "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", video_path,
    ], timeout=30)
    if rc != 0:
        return ToolResult(text=json.dumps(
            {"error": f"ffprobe 失败 rc={rc}", "stderr": stderr[:1000]},
            ensure_ascii=False,
        ))
    try:
        probe = json.loads(stdout)
    except json.JSONDecodeError as e:
        return ToolResult(text=json.dumps(
            {"error": f"ffprobe 输出非法 JSON: {e}", "stdout_head": stdout[:500]},
            ensure_ascii=False,
        ))

    fmt = probe.get("format") or {}
    streams = probe.get("streams") or []

    # 提取视频流元数据
    video_streams = [s for s in streams if s.get("codec_type") == "video"]
    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]
    subtitle_streams = [s for s in streams if s.get("codec_type") == "subtitle"]

    def _avg_fps(stream: dict) -> float | None:
        afr = stream.get("avg_frame_rate", "0/0")
        try:
            n, d = afr.split("/")
            n, d = float(n), float(d)
            return round(n / d, 3) if d > 0 else None
        except (ValueError, ZeroDivisionError):
            return None

    summary = {
        "path":            video_path,
        "filename":        Path(video_path).name,
        "size_bytes":      int(fmt.get("size") or 0),
        "duration_sec":    float(fmt.get("duration") or 0.0),
        "format_name":     fmt.get("format_name") or "",
        "bit_rate":        int(fmt.get("bit_rate") or 0) if (fmt.get("bit_rate") or "").isdigit() else None,
        "video_streams":   [
            {
                "codec":      vs.get("codec_name"),
                "width":      vs.get("width"),
                "height":     vs.get("height"),
                "fps":        _avg_fps(vs),
                "pix_fmt":    vs.get("pix_fmt"),
                "duration_sec": float(vs.get("duration") or 0.0) if vs.get("duration") else None,
                "nb_frames":  int(vs.get("nb_frames") or 0) if (vs.get("nb_frames") or "").isdigit() else None,
            }
            for vs in video_streams
        ],
        "audio_streams":   [
            {
                "codec":      as_.get("codec_name"),
                "sample_rate": int(as_.get("sample_rate") or 0) if (as_.get("sample_rate") or "").isdigit() else None,
                "channels":   as_.get("channels"),
                "duration_sec": float(as_.get("duration") or 0.0) if as_.get("duration") else None,
                "language":   (as_.get("tags") or {}).get("language"),
            }
            for as_ in audio_streams
        ],
        "has_audio":       len(audio_streams) > 0,
        "has_subtitle":    len(subtitle_streams) > 0,
        "subtitle_streams": [
            {
                "codec":    ss.get("codec_name"),
                "language": (ss.get("tags") or {}).get("language"),
            }
            for ss in subtitle_streams
        ],
    }

    # 工程改进：hardsub 检测 hint（best-effort）
    # 若 video 没 softsub 轨且时长 >5s → 抽 3 帧（10/50/90%）跑 OCR
    # 看 lower 1/3 区是否有重复出现的字幕样式文本。
    # RapidOCR 未装 / 抽帧失败 → 字段为 null（hint 缺失不影响主流程）。
    if (not summary["has_subtitle"]) and summary["duration_sec"] > 5.0:
        summary["probably_has_hardsub"] = _detect_probably_hardsub(
            video_path, summary["duration_sec"], ctx,
        )
    else:
        summary["probably_has_hardsub"] = None
        if summary["has_subtitle"]:
            summary["_hardsub_note"] = "已检出 softsub 字幕轨 → 优先调 video_extract_subtitles"

    return ToolResult(text=json.dumps(summary, ensure_ascii=False, indent=2))


VIDEO_PROBE_PARAMETERS = {
    "type": "object",
    "properties": {
        "reason": {
            "type": "string",
            "description": "为什么需要查视频元数据（1-2 句话；让人能 follow 你的思路）",
        },
    },
    "required": ["reason"],
}


register_tool(ToolSpec(
    name="video_probe",
    description=(
        "查询当前视频的元数据 —— 时长 / 帧率 / 分辨率 / 编码 / 音轨数 + 语言 / 是否含字幕轨 / 文件大小。"
        "需要核对时长、帧率、有无音轨或字幕轨等基础事实时调用（例如据此决定抽帧时刻、判断有无台词可核对）。"
        "不会消耗 LLM token；返回 JSON 字符串结构化结果。"
    ),
    parameters=VIDEO_PROBE_PARAMETERS,
    callable=_video_probe,
))


# ─────────────────────────────────────────────────────────────────────────
# Tool 2：video_extract_frame
# ─────────────────────────────────────────────────────────────────────────

def _video_extract_frame(params: dict, ctx: ToolContext) -> ToolResult:
    if (err := _check_ffmpeg()) is not None:
        return ToolResult(text=json.dumps({"error": err}, ensure_ascii=False))
    video_path = _resolve_video_path(ctx)
    if not video_path:
        return ToolResult(text=json.dumps(
            {"error": "未找到本地视频"}, ensure_ascii=False,
        ))
    try:
        t_sec = float(params.get("t_sec") or 0.0)
    except (TypeError, ValueError):
        return ToolResult(text=json.dumps(
            {"error": "t_sec 必须是数字"}, ensure_ascii=False,
        ))
    if t_sec < 0:
        t_sec = 0.0

    # 最大宽度 1280（防超大 4K 帧；模型看清足够），保高宽比
    try:
        max_width = int(params.get("max_width") or 1280)
    except (TypeError, ValueError):
        max_width = 1280
    max_width = max(320, min(2048, max_width))

    out_dir = Path(ctx.work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_t = f"{t_sec:.2f}".replace(".", "_")
    next_idx = len(ctx.images)
    out_path = out_dir / f"step_{next_idx:02d}_frame_t{safe_t}.png"

    # ffmpeg -ss <t> -i <video> -frames:v 1 -vf scale=W:-2 <out>
    # -ss 在 -i 前 = fast seek（不精准但快）；放 -i 后是精准 seek 但慢。
    # 快 seek 通常 ±0.5 帧误差可接受；失败再回退精准 seek。
    cmd = [
        _ffmpeg(), "-y", "-loglevel", "error",
        "-ss", f"{t_sec:.3f}", "-i", video_path,
        "-frames:v", "1",
        "-vf", f"scale='min({max_width},iw)':-2",
        str(out_path),
    ]
    rc, _, stderr = _run_subprocess(cmd, timeout=30)
    if rc != 0 or not out_path.is_file() or out_path.stat().st_size == 0:
        # 退路：尝试精准 seek（-ss 放 -i 后），有时 fast seek 在某些容器里抽不出
        cmd2 = [
            _ffmpeg(), "-y", "-loglevel", "error",
            "-i", video_path, "-ss", f"{t_sec:.3f}",
            "-frames:v", "1",
            "-vf", f"scale='min({max_width},iw)':-2",
            str(out_path),
        ]
        rc2, _, stderr2 = _run_subprocess(cmd2, timeout=60)
        if rc2 != 0 or not out_path.is_file() or out_path.stat().st_size == 0:
            return ToolResult(text=json.dumps(
                {"error": "ffmpeg 抽帧失败",
                 "fast_seek_stderr": stderr[:500],
                 "precise_seek_stderr": stderr2[:500]},
                ensure_ascii=False,
            ))

    size = out_path.stat().st_size
    return ToolResult(
        text=json.dumps({
            "ok": True,
            "t_sec": t_sec,
            "img_idx": next_idx,
            "file_path": str(out_path),
            "file_bytes": size,
            "note": f"已抽取 t={t_sec:.2f}s 的关键帧（img_idx={next_idx}）。"
                    "可在下一轮分析中引用此 img_idx 描述细节。",
        }, ensure_ascii=False),
        image_path=str(out_path),
    )


VIDEO_EXTRACT_FRAME_PARAMETERS = {
    "type": "object",
    "properties": {
        "reason": {
            "type": "string",
            "description": "为什么要看这个时刻（1-2 句话；例：『确认 12.5s 时画面中字幕的具体文字』）",
        },
        "t_sec": {
            "type": "number",
            "description": "目标时刻（秒，可含小数）。0 = 第一帧。",
        },
        "max_width": {
            "type": "integer",
            "description": "图像最大宽度（默认 1280）；超大 4K 视频可保持原大小或调到 1920。",
        },
    },
    "required": ["reason", "t_sec"],
}


register_tool(ToolSpec(
    name="video_extract_frame",
    description=(
        "在视频时间轴上指定时刻（秒）抽一帧关键帧，作为新图返回给模型。"
        "**最常用的视频工具**：想仔细看某个时刻的画面细节"
        "（例如核对字幕文字、看清表情、数物品）时调它。返回新图的 img_idx，下一轮可引用。"
        "fast seek 优先，失败回退精准 seek。最多 1280 宽度（保高宽比，可改 max_width）。"
    ),
    parameters=VIDEO_EXTRACT_FRAME_PARAMETERS,
    callable=_video_extract_frame,
))


# ─────────────────────────────────────────────────────────────────────────
# Tool 3：video_extract_clip_audio
# ─────────────────────────────────────────────────────────────────────────

def _video_extract_clip_audio(params: dict, ctx: ToolContext) -> ToolResult:
    """抽取视频指定时段的音频到 wav。

    注意：工具产出的音频不会回传给判官模型（判分链路只回传工具产出的图片）。所以本工具的价值是：
      - 把某段音频落盘并记下时间窗口，方便人工复盘或后续 ASR
      - 模型可在 reason 里写明要核对的是哪段，工具的 file_path 字段给出磁盘位置

    这是"定位"工具，不是"听音"工具：调用它并不能让模型听到这段声音。
    """
    if (err := _check_ffmpeg()) is not None:
        return ToolResult(text=json.dumps({"error": err}, ensure_ascii=False))
    video_path = _resolve_video_path(ctx)
    if not video_path:
        return ToolResult(text=json.dumps(
            {"error": "未找到本地视频"}, ensure_ascii=False,
        ))
    try:
        start = float(params.get("start_sec") or 0.0)
        end = float(params.get("end_sec") or 0.0)
    except (TypeError, ValueError):
        return ToolResult(text=json.dumps(
            {"error": "start_sec / end_sec 必须是数字"}, ensure_ascii=False,
        ))
    if start < 0:
        start = 0.0
    duration = max(0.1, min(120.0, end - start))   # 单段 ≤ 120s

    out_dir = Path(ctx.work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    next_idx = len(ctx.images)   # 不会真把音频塞进 ctx.images，但用 idx 做唯一文件名
    safe_s = f"{start:.1f}_{end:.1f}".replace(".", "_")
    out_path = out_dir / f"step_{next_idx:02d}_audio_{safe_s}.wav"

    # 16 kHz 单声道，方便后续 ASR 复用
    cmd = [
        _ffmpeg(), "-y", "-loglevel", "error",
        "-ss", f"{start:.3f}", "-i", video_path,
        "-t", f"{duration:.3f}",
        "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
        str(out_path),
    ]
    rc, _, stderr = _run_subprocess(cmd, timeout=60)
    if rc != 0 or not out_path.is_file() or out_path.stat().st_size == 0:
        return ToolResult(text=json.dumps(
            {"error": "ffmpeg 抽音频段失败", "stderr": stderr[:1000]},
            ensure_ascii=False,
        ))

    return ToolResult(text=json.dumps({
        "ok":         True,
        "start_sec":  start,
        "end_sec":    start + duration,
        "duration_sec": duration,
        "file_path":  str(out_path),
        "file_bytes": out_path.stat().st_size,
        "format":     "wav 16kHz mono",
        "note": "音频段已落盘，但不会回传给你。"
                "要核对这段台词内容，请用 video_asr_segment 指定同一时间窗转写。",
    }, ensure_ascii=False))


VIDEO_EXTRACT_CLIP_AUDIO_PARAMETERS = {
    "type": "object",
    "properties": {
        "reason": {
            "type": "string",
            "description": "为什么要抽这段音频（1-2 句话）",
        },
        "start_sec": {
            "type": "number",
            "description": "起始时刻（秒）",
        },
        "end_sec": {
            "type": "number",
            "description": "结束时刻（秒）；单段 ≤ 120 秒",
        },
    },
    "required": ["reason", "start_sec", "end_sec"],
}


register_tool(ToolSpec(
    name="video_extract_clip_audio",
    description=(
        "把视频 [start_sec, end_sec] 区间的音频抽到 wav 文件（16 kHz 单声道），返回文件路径与时间窗口。"
        "**只是把时间窗口锚定到磁盘文件**，方便事后人工复盘；"
        "**不会**把音频回传给你，调用它并不能让你听到这段声音。"
        "要核对某段台词内容，请改用 video_asr_segment（可指定同一时间窗转写）。"
    ),
    parameters=VIDEO_EXTRACT_CLIP_AUDIO_PARAMETERS,
    callable=_video_extract_clip_audio,
))


# ─────────────────────────────────────────────────────────────────────────
# Tool 4：video_extract_subtitles（提取内嵌字幕轨 → SRT 文本回给 LLM）
#
# 价值：当视频含 softsub（嵌入字幕轨，ffprobe 能看到 subtitle_streams）时，
# 这条路是拿到台词原文与时间戳最可靠的方式：
#   - 精确时间戳（ms 级，比 LLM 看视频自己估的准）
#   - 原文一字不差（避免 OCR 漏字 / 看错）
#   - 一次性拿到全片，不用反复 video_extract_frame
# 对硬字幕（hardsub，烧进画面的）这工具拿不到 —— 那种只能 video_extract_frame + OCR。
# ─────────────────────────────────────────────────────────────────────────


def _video_extract_subtitles(params: dict, ctx: ToolContext) -> ToolResult:
    """提取视频的第 N 条字幕轨为 SRT，回传文本给 LLM。

    流程：
      1. ffmpeg -i <video> -map 0:s:<track_idx> -c:s srt <work_dir>/step_NN_sub_<n>.srt
      2. 读 SRT 文本前 16 KB 回传（足够覆盖几百条 cue）
    """
    if (err := _check_ffmpeg()) is not None:
        return ToolResult(text=json.dumps({"error": err}, ensure_ascii=False))
    video_path = _resolve_video_path(ctx)
    if not video_path:
        return ToolResult(text=json.dumps(
            {"error": "未找到本地视频"}, ensure_ascii=False,
        ))
    try:
        track_idx = int(params.get("track_idx") or 0)
    except (TypeError, ValueError):
        return ToolResult(text=json.dumps(
            {"error": "track_idx 必须是非负整数"}, ensure_ascii=False,
        ))
    if track_idx < 0:
        track_idx = 0

    out_dir = Path(ctx.work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    step_n = len(ctx.images)
    out_path = out_dir / f"step_{step_n:02d}_subtitles_track{track_idx}.srt"

    # `-c:s srt` 把任意字幕格式（ass/ssa/mov_text/subrip）统一转 SRT 文本
    cmd = [
        _ffmpeg(), "-y", "-loglevel", "error",
        "-i", video_path,
        "-map", f"0:s:{track_idx}",
        "-c:s", "srt",
        str(out_path),
    ]
    rc, _, stderr = _run_subprocess(cmd, timeout=60)
    if rc != 0 or not out_path.is_file() or out_path.stat().st_size == 0:
        # 常见失败：该 idx 对应的轨不是字幕轨 / 视频根本没字幕
        return ToolResult(text=json.dumps(
            {"error": "ffmpeg 提取字幕失败（轨号不存在或不是字幕轨）",
             "stderr": stderr[:1000],
             "hint": "先用 video_probe 看 subtitle_streams 列表，track_idx 取那里的索引"},
            ensure_ascii=False,
        ))

    # 读回 SRT 文本（截到 16 KB 防 prompt 爆量）
    try:
        srt_text = out_path.read_text(encoding="utf-8", errors="replace")
    except OSError as e:
        return ToolResult(text=json.dumps(
            {"error": f"读 SRT 失败: {e}"}, ensure_ascii=False,
        ))
    truncated = len(srt_text) > 16384
    srt_payload = srt_text[:16384]
    # 顺手统计 cue 条数（"\n\n" 分割块），给 LLM 一个 sanity check 上界
    cue_count = len(re.findall(r"^\d+\s*$", srt_text, flags=re.MULTILINE))

    return ToolResult(text=json.dumps({
        "ok":         True,
        "track_idx":  track_idx,
        "file_path":  str(out_path),
        "file_bytes": out_path.stat().st_size,
        "cue_count":  cue_count,
        "srt_truncated": truncated,
        "srt":        srt_payload,
        "note": "SRT 时间戳格式 hh:mm:ss,mmm。可据此核对台词原文（对照剧本/prompt 的目标台词）"
                "与字幕出现的时刻（对照画面与口型）。",
    }, ensure_ascii=False))


VIDEO_EXTRACT_SUBTITLES_PARAMETERS = {
    "type": "object",
    "properties": {
        "reason": {
            "type": "string",
            "description": "为什么要提字幕（1-2 句话，例如「需要精确台词原文 + 时间戳」）",
        },
        "track_idx": {
            "type": "integer",
            "description": "字幕轨索引（0 = 第一条字幕轨）；先用 video_probe 看可用轨",
            "default": 0,
        },
    },
    "required": ["reason"],
}


register_tool(ToolSpec(
    name="video_extract_subtitles",
    description=(
        "提取视频的**内嵌字幕轨**（softsub）为 SRT 文本回给你看。"
        "适用：video_probe 报告 subtitle_streams 非空时调用，**精确**拿到字幕原文 + "
        "时间戳，比 video_extract_frame + 肉眼 OCR 准确得多。"
        "**不适用**硬字幕（烧进画面的），那种只能抽帧看。"
    ),
    parameters=VIDEO_EXTRACT_SUBTITLES_PARAMETERS,
    callable=_video_extract_subtitles,
))


# ─────────────────────────────────────────────────────────────────────────
# Tool 5：video_detect_scenes（场景切换检测 → 候选时间戳列表）
#
# 价值：让 LLM 不用瞎猜「在哪个时刻该 video_extract_frame」。ffmpeg 的 `scene`
# 滤镜会基于像素变化给每个候选切点打分（0~1），threshold 默认 0.3。
# 输出：[{t_sec, score}, ...] 列表，省工具步数、分析更聚焦剧情转折点。
# ─────────────────────────────────────────────────────────────────────────


_SCENE_RE = re.compile(
    r"pts_time:(?P<t>\d+(?:\.\d+)?).*?lavfi\.scene_score=(?P<s>\d+(?:\.\d+)?)",
    re.DOTALL,
)


def _video_detect_scenes(params: dict, ctx: ToolContext) -> ToolResult:
    """探测视频里的场景切换点。

    实现：ffmpeg -i <v> -vf "select='gt(scene,thr)',showinfo,metadata=print" -an -f null -
    解析 stderr 里的 pts_time + lavfi.scene_score。

    上限：返回前 30 个切点（按时间排序），threshold 默认 0.3（典型取值 0.2~0.4）。
    """
    if (err := _check_ffmpeg()) is not None:
        return ToolResult(text=json.dumps({"error": err}, ensure_ascii=False))
    video_path = _resolve_video_path(ctx)
    if not video_path:
        return ToolResult(text=json.dumps(
            {"error": "未找到本地视频"}, ensure_ascii=False,
        ))
    try:
        threshold = float(params.get("threshold") or 0.3)
    except (TypeError, ValueError):
        threshold = 0.3
    threshold = max(0.05, min(0.9, threshold))    # 防极端值
    try:
        max_scenes = int(params.get("max_scenes") or 30)
    except (TypeError, ValueError):
        max_scenes = 30
    max_scenes = max(1, min(200, max_scenes))

    cmd = [
        _ffmpeg(), "-hide_banner",
        "-i", video_path,
        "-vf", f"select='gt(scene,{threshold:.3f})',metadata=print",
        "-an", "-f", "null", "-",
    ]
    rc, _, stderr = _run_subprocess(cmd, timeout=180)
    # ffmpeg 在 null muxer 完成后返回 0；如果出错就停
    if rc != 0:
        return ToolResult(text=json.dumps(
            {"error": "ffmpeg 场景检测失败", "stderr": stderr[:1000]},
            ensure_ascii=False,
        ))

    scenes: list[dict[str, float]] = []
    for m in _SCENE_RE.finditer(stderr):
        try:
            scenes.append({"t_sec": float(m.group("t")), "score": float(m.group("s"))})
        except ValueError:
            continue
    scenes.sort(key=lambda x: x["t_sec"])
    truncated = len(scenes) > max_scenes
    scenes = scenes[:max_scenes]

    return ToolResult(text=json.dumps({
        "ok":            True,
        "threshold":     threshold,
        "n_scenes":      len(scenes),
        "scenes":        scenes,
        "truncated":     truncated,
        "note": "scenes[].t_sec 为场景**结束→新场景开始**的切点；调高 threshold (e.g. 0.5) "
                "可只保留剧烈切换；调用 video_extract_frame 时优先去这些时刻附近抽帧确认细节。",
    }, ensure_ascii=False))


VIDEO_DETECT_SCENES_PARAMETERS = {
    "type": "object",
    "properties": {
        "reason": {
            "type": "string",
            "description": "为什么要做场景检测（1-2 句话）",
        },
        "threshold": {
            "type": "number",
            "description": "场景切换分数阈值（0.05~0.9；默认 0.3；越大候选越少）",
            "default": 0.3,
        },
        "max_scenes": {
            "type": "integer",
            "description": "最多返回多少个切点（默认 30，上限 200）",
            "default": 30,
        },
    },
    "required": ["reason"],
}


register_tool(ToolSpec(
    name="video_detect_scenes",
    description=(
        "用 ffmpeg 场景切换检测列出视频里的候选切点时间戳 + 切换强度。"
        "用法：需要找切镜/转场时刻时调用，拿到 scenes[].t_sec 列表后，video_extract_frame "
        "优先去这些时刻抽帧，核对切镜前后的画面（衔接、越轴、陈设是否突变），可省工具步数。"
    ),
    parameters=VIDEO_DETECT_SCENES_PARAMETERS,
    callable=_video_detect_scenes,
))


# ═════════════════════════════════════════════════════════════════════════
# 本地 CPU 推理工具 — ASR / OCR / SED
#
# 共同特点：
#   - 第一次调用时单例懒加载（threading.Lock 防并发首调双初始化）
#   - 包 / 权重缺失时返回 error JSON 带安装提示，**不抛异常**
#   - 走 CPU，无 CUDA / GPU 依赖
#   - 权重路径：$DRAMACHAIN_INFER_MODELS_DIR > dramachain/agents/.infer_models
# ═════════════════════════════════════════════════════════════════════════


# ─────────────────────────────────────────────────────────────────────────
# Tool 6：video_asr_segment（faster-whisper large-v3 int8 → 段级 ASR）
#
# 价值：当视频无 softsub 轨 / 硬字幕也不全时，拿到带时间戳的台词转写，
# 供核对台词内容、对照口型与剧本；时间戳也比模型自己估的可靠。
#
# 行为：
#   - 全片 / 指定区间 ASR（若给 start_sec/end_sec → 先 ffmpeg 抽段再跑）
#   - language 可选 hint："zh" / "en" / None=自动
#   - 输出 segments[] 段级时间戳 + 文本
# ─────────────────────────────────────────────────────────────────────────


def _video_asr_segment(params: dict, ctx: ToolContext) -> ToolResult:
    if (err := _check_ffmpeg()) is not None:
        return ToolResult(text=json.dumps({"error": err}, ensure_ascii=False))
    video_path = _resolve_video_path(ctx)
    if not video_path:
        return ToolResult(text=json.dumps(
            {"error": "未找到本地视频"}, ensure_ascii=False,
        ))

    asr = _get_asr_instance()
    if asr is _LOAD_FAILED:
        return _missing_dep_result(
            "faster-whisper",
            hint_extra="若包已装：请先下载模型权重（目录见 DRAMACHAIN_INFER_MODELS_DIR）",
        )

    language = params.get("language")
    if language not in ("zh", "en", "ja", "ko", None, ""):
        language = None
    elif language == "":
        language = None

    start_sec = params.get("start_sec")
    end_sec = params.get("end_sec")
    audio_input: str = video_path
    tmp_wav: Path | None = None

    # 指定区间 → 先抽段（faster-whisper 不直接支持区间，需 ffmpeg 切）
    if isinstance(start_sec, (int, float)) and isinstance(end_sec, (int, float)) and end_sec > start_sec:
        work_dir = Path(ctx.work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
        step_n = len(ctx.images)
        tmp_wav = work_dir / f"step_{step_n:02d}_asr_clip_{start_sec:.1f}_{end_sec:.1f}.wav"
        ok, stderr = _extract_wav_via_ffmpeg(
            video_path, tmp_wav, sr=16000, mono=True,
            start_sec=float(start_sec), end_sec=float(end_sec),
        )
        if not ok:
            return ToolResult(text=json.dumps(
                {"error": "ffmpeg 抽 ASR 区间音频失败", "stderr": stderr[:500]},
                ensure_ascii=False,
            ))
        audio_input = str(tmp_wav)

    try:
        # beam_size 小一点（5）；vad_filter 去静音段
        segments_iter, info = asr.transcribe(
            audio_input,
            language=language,
            beam_size=5,
            vad_filter=True,
            condition_on_previous_text=False,
        )
        # iterator → list
        offset = float(start_sec) if isinstance(start_sec, (int, float)) else 0.0
        seg_list: list[dict] = []
        for s in segments_iter:
            seg_list.append({
                "t_start_sec": round(float(s.start) + offset, 2),
                "t_end_sec":   round(float(s.end) + offset, 2),
                "text":        (s.text or "").strip(),
            })
            if len(seg_list) >= 500:    # 安全上界，防超长视频爆 prompt
                break
    except Exception as e:    # noqa: BLE001
        return ToolResult(text=json.dumps(
            {"error": f"ASR 推理失败：{e}"}, ensure_ascii=False,
        ))

    return ToolResult(text=json.dumps({
        "ok":           True,
        "language":     getattr(info, "language", language),
        "language_probability": round(float(getattr(info, "language_probability", 0.0)), 3),
        "duration_sec": round(float(getattr(info, "duration", 0.0)), 2),
        "n_segments":   len(seg_list),
        "segments":     seg_list,
        "model":        (f"faster-whisper-{_INFER_SINGLETONS.get('asr_model', 'small')}/"
                         f"{_INFER_SINGLETONS.get('asr_device', 'cpu/int8')}"),
        "note": "segments 是带时间戳的转写片段，可据此核对台词内容与口型（对照剧本/prompt 的目标台词）。"
                "若已用 video_extract_subtitles 拿到内嵌字幕，以字幕为准，"
                "ASR 仅作补充 / 校验。",
    }, ensure_ascii=False))


VIDEO_ASR_SEGMENT_PARAMETERS = {
    "type": "object",
    "properties": {
        "reason": {
            "type": "string",
            "description": "为什么要跑 ASR（1-2 句话，例：『视频无 softsub，需要精确台词时间戳』）",
        },
        "language": {
            "type": "string",
            "description": "语言 hint（zh / en / ja / ko）；不填则自动检测。"
                          "已知台词语种时建议填写",
        },
        "start_sec": {
            "type": "number",
            "description": "起始时刻（秒）；不填 = 跑全片",
        },
        "end_sec": {
            "type": "number",
            "description": "结束时刻（秒）；与 start_sec 配对使用",
        },
    },
    "required": ["reason"],
}


register_tool(ToolSpec(
    name="video_asr_segment",
    description=(
        "**纯 CPU 本地推理 ASR** — faster-whisper int8（依次找 large-v3、large-v3-turbo、small，用先找到的）拿到段级带时间戳台词。"
        "适用：视频无 softsub 字幕轨（video_probe 报告 subtitle_streams=[]）但有台词时。"
        "返回 segments[]={t_start_sec, t_end_sec, text}。"
        "可据此核对台词内容与口型，是无内嵌字幕时的主要台词来源。"
    ),
    parameters=VIDEO_ASR_SEGMENT_PARAMETERS,
    callable=_video_asr_segment,
))


# ─────────────────────────────────────────────────────────────────────────
# Tool 7：video_ocr_frame（RapidOCR PP-OCRv4 mobile → 帧级 OCR）
#
# 价值：硬字幕 / 招牌 / 屏幕文字 / 公式 / 数字 — 这些"画面内文字"由 LLM 看抽帧
# 自己 OCR 错字率高（尤其小字 / 低分辨率 / 旋转）。本工具用专门 OCR 模型，
# 短视频常见的 hardsub / 短文本场景命中率显著更高。
#
# 行为：
#   - 接收 t_sec_list[]（或 t_sec 单值）→ 对每个时间点抽帧 → 跑 OCR
#   - 返回 frames[].items[]={bbox, text, conf}；bbox 是 4 点 polygon (x, y)
# ─────────────────────────────────────────────────────────────────────────


def _video_ocr_frame(params: dict, ctx: ToolContext) -> ToolResult:
    if (err := _check_ffmpeg()) is not None:
        return ToolResult(text=json.dumps({"error": err}, ensure_ascii=False))
    video_path = _resolve_video_path(ctx)
    if not video_path:
        return ToolResult(text=json.dumps(
            {"error": "未找到本地视频"}, ensure_ascii=False,
        ))

    ocr = _get_ocr_instance()
    if ocr is _LOAD_FAILED:
        return _missing_dep_result("rapidocr-onnxruntime")

    # 参数标准化：t_sec_list[] 或单 t_sec
    t_list = params.get("t_sec_list")
    if not isinstance(t_list, list) or not t_list:
        if "t_sec" in params:
            t_list = [params["t_sec"]]
        else:
            return ToolResult(text=json.dumps(
                {"error": "需要 t_sec_list 或 t_sec 参数"},
                ensure_ascii=False,
            ))
    try:
        t_list = [float(t) for t in t_list if isinstance(t, (int, float))]
    except (TypeError, ValueError):
        return ToolResult(text=json.dumps(
            {"error": "t_sec_list 必须是数字数组"}, ensure_ascii=False,
        ))
    if not t_list:
        return ToolResult(text=json.dumps(
            {"error": "t_sec_list 为空"}, ensure_ascii=False,
        ))
    t_list = t_list[:8]    # 安全上界，单次最多 8 帧

    min_conf = float(params.get("min_conf") or 0.5)
    work_dir = Path(ctx.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    frames_out: list[dict] = []
    for i, t_sec in enumerate(t_list):
        frame_path = work_dir / f"ocr_t{t_sec:.2f}_{i}.png"
        cmd = [
            _ffmpeg(), "-y", "-loglevel", "error",
            "-ss", f"{t_sec:.2f}", "-i", video_path,
            "-vframes", "1", "-vf", "scale='min(1280,iw)':-2",
            str(frame_path),
        ]
        rc, _, stderr = _run_subprocess(cmd, timeout=15)
        if rc != 0 or not frame_path.is_file():
            frames_out.append({"t_sec": t_sec, "error": "抽帧失败",
                               "stderr": stderr[:200]})
            continue
        try:
            ocr_result, _elapse = ocr(str(frame_path))
        except Exception as e:    # noqa: BLE001
            frames_out.append({"t_sec": t_sec, "error": f"OCR 推理失败：{e}"})
            continue

        items: list[dict] = []
        if ocr_result:
            for poly, text, conf in ocr_result:
                conf = float(conf)
                text = (text or "").strip()
                if not text or conf < min_conf:
                    continue
                # 折成整数 px，给模型节省 tokens
                try:
                    bbox = [[int(round(p[0])), int(round(p[1]))] for p in poly]
                except Exception:    # noqa: BLE001
                    bbox = poly
                items.append({"bbox": bbox, "text": text, "conf": round(conf, 3)})

        frames_out.append({"t_sec": t_sec, "items": items})

    total_items = sum(len(f.get("items", [])) for f in frames_out)
    return ToolResult(text=json.dumps({
        "ok":             True,
        "n_frames":       len(t_list),
        "n_items_total":  total_items,
        "min_conf":       min_conf,
        "frames":         frames_out,
        "model":          active_ocr_engine(),
        "note": "items[].bbox 是 4 点 polygon [[x,y]...]；text 可用来核对画面文字"
                "（字幕、招牌、屏幕）是否正确、有无乱码或前后不一。conf < min_conf "
                "已过滤。",
    }, ensure_ascii=False))


VIDEO_OCR_FRAME_PARAMETERS = {
    "type": "object",
    "properties": {
        "reason": {
            "type": "string",
            "description": "为什么要 OCR（1-2 句话，例：『确认 12.5s 时屏幕上的数字』）",
        },
        "t_sec_list": {
            "type": "array",
            "items": {"type": "number"},
            "description": "目标时刻列表（秒，可多个；单次最多 8 帧）",
        },
        "t_sec": {
            "type": "number",
            "description": "（便捷）单一目标时刻；与 t_sec_list 二选一",
        },
        "min_conf": {
            "type": "number",
            "description": "保留 OCR 文本的最小置信度阈值（默认 0.5，0~1）",
            "default": 0.5,
        },
    },
    "required": ["reason"],
}


register_tool(ToolSpec(
    name="video_ocr_frame",
    description=(
        "**纯 CPU 本地推理 OCR** — RapidOCR（可选 PaddleOCR PP-OCRv5）对指定时刻"
        "抽帧后跑 OCR，返回 [{bbox, text, conf}] 列表。"
        "适用：硬字幕 / 屏幕招牌 / 数字 / 公式 — 比 LLM 看抽帧自己 OCR 准。"
        "**优先于 video_extract_frame + 肉眼 OCR** 的场景：video_probe 报告 "
        "probably_has_hardsub=true 或需要批量 OCR 多个时间点。"
    ),
    parameters=VIDEO_OCR_FRAME_PARAMETERS,
    callable=_video_ocr_frame,
))


# ─────────────────────────────────────────────────────────────────────────
# Tool 8：video_detect_audio_events（PANNs CNN14 → 声音事件 SED）
#
# 价值：背景音 / 笑声 / 鼓掌 / 狗叫 / 玻璃碎 等"非台词"声音事件的带时间戳 + 置信度标签
# （AudioSet 521 类预训练的 PANNs CNN14）。判官模型未必能听音轨，这些标签是核对
# 音效 / 配乐的客观依据。
#
# 行为：
#   - 切窗（默认 10s 一窗）→ 每窗跑 audio tagging 拿 top-k 标签
#   - 输出 events[]={t_start_sec, t_end_sec, label, conf} 列表
#   - chunk_sec / top_k / min_conf 可调
# ─────────────────────────────────────────────────────────────────────────


def _video_detect_audio_events(params: dict, ctx: ToolContext) -> ToolResult:
    if (err := _check_ffmpeg()) is not None:
        return ToolResult(text=json.dumps({"error": err}, ensure_ascii=False))
    video_path = _resolve_video_path(ctx)
    if not video_path:
        return ToolResult(text=json.dumps(
            {"error": "未找到本地视频"}, ensure_ascii=False,
        ))

    bundle = _get_sed_instance()
    if bundle is _LOAD_FAILED:
        return _missing_dep_result(
            "panns-inference",
            hint_extra="若包已装：请先下载模型权重（目录见 DRAMACHAIN_INFER_MODELS_DIR）",
        )
    sed, panns_labels = bundle    # type: ignore[misc]

    try:
        import numpy as np
        import librosa
    except ImportError as e:
        return _missing_dep_result(f"numpy/librosa（{e}）")

    chunk_sec = float(params.get("chunk_sec") or 10.0)
    chunk_sec = max(2.0, min(30.0, chunk_sec))
    top_k = int(params.get("top_k") or 3)
    top_k = max(1, min(10, top_k))
    min_conf = float(params.get("min_conf") or 0.1)

    # 1. ffmpeg 抽全片音轨到 32kHz mono wav
    work_dir = Path(ctx.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    step_n = len(ctx.images)
    tmp_wav = work_dir / f"step_{step_n:02d}_sed_audio.wav"
    ok, stderr = _extract_wav_via_ffmpeg(
        video_path, tmp_wav, sr=32000, mono=True, timeout=180,
    )
    if not ok:
        return ToolResult(text=json.dumps(
            {"error": "ffmpeg 抽音频失败", "stderr": stderr[:500]},
            ensure_ascii=False,
        ))

    # 2. 载入 wav
    try:
        audio, _sr_actual = librosa.load(str(tmp_wav), sr=32000, mono=True)
    except Exception as e:    # noqa: BLE001
        return ToolResult(text=json.dumps(
            {"error": f"librosa 加载音频失败：{e}"}, ensure_ascii=False,
        ))
    total_sec = float(len(audio)) / 32000.0
    if total_sec < 0.5:
        return ToolResult(text=json.dumps(
            {"error": "音轨过短（< 0.5s）"}, ensure_ascii=False,
        ))

    # 3. 切窗 + 推理
    chunk_samples = int(chunk_sec * 32000)
    events: list[dict] = []
    n_chunks = 0
    try:
        for start in range(0, len(audio), chunk_samples):
            chunk = audio[start:start + chunk_samples]
            if len(chunk) < int(0.5 * 32000):    # 跳过 < 0.5s 尾段
                continue
            n_chunks += 1
            t_start = start / 32000.0
            t_end = (start + len(chunk)) / 32000.0
            chunk_batch = chunk[None, :].astype(np.float32)
            clipwise_output, _embedding = sed.inference(chunk_batch)
            probs = clipwise_output[0]
            order = np.argsort(-probs)[:top_k]
            for idx in order:
                p = float(probs[idx])
                if p < min_conf:
                    break
                events.append({
                    "t_start_sec": round(t_start, 2),
                    "t_end_sec":   round(t_end, 2),
                    "label":       panns_labels[int(idx)],
                    "conf":        round(p, 3),
                })
            if n_chunks >= 200:    # 安全上界：~33min 视频
                break
    except Exception as e:    # noqa: BLE001
        return ToolResult(text=json.dumps(
            {"error": f"PANNs 推理失败：{e}"}, ensure_ascii=False,
        ))

    # 清理临时 wav（保留可能上百 MB）
    try:
        tmp_wav.unlink()
    except OSError:
        pass

    return ToolResult(text=json.dumps({
        "ok":           True,
        "duration_sec": round(total_sec, 2),
        "chunk_sec":    chunk_sec,
        "n_chunks":     n_chunks,
        "n_events":     len(events),
        "events":       events,
        "model":        "PANNs CNN14 (mAP=0.431, AudioSet 521 cls)",
        "note": "events 按时间窗切分；每窗 top-k 标签 + 置信度。"
                "可据此核对该有的音效 / 配乐是否出现、与画面动作的时间是否对得上；"
                "speech / music / silence 等大类可用来判断有无人声 / 配乐。",
    }, ensure_ascii=False))


VIDEO_DETECT_AUDIO_EVENTS_PARAMETERS = {
    "type": "object",
    "properties": {
        "reason": {
            "type": "string",
            "description": "为什么要做声音事件检测（1-2 句话）",
        },
        "chunk_sec": {
            "type": "number",
            "description": "切窗时长（秒；默认 10，范围 2-30；窗越小时间分辨率越高但耗时增加）",
            "default": 10.0,
        },
        "top_k": {
            "type": "integer",
            "description": "每窗保留 top-k 标签（默认 3，范围 1-10）",
            "default": 3,
        },
        "min_conf": {
            "type": "number",
            "description": "保留事件的最小置信度（默认 0.1，0~1）",
            "default": 0.1,
        },
    },
    "required": ["reason"],
}


register_tool(ToolSpec(
    name="video_detect_audio_events",
    description=(
        "**纯 CPU 本地推理声音事件 SED** — PANNs CNN14 (AudioSet 521 类) 对整片音频"
        "按窗切分跑 audio tagging，输出 [{t_start_sec, t_end_sec, label, conf}]。"
        "适用：识别背景音乐 / 笑声 / 鼓掌 / 动物声 / 物体撞击声等**非台词**声音事件；"
        "判官模型未必能听到音轨，这些标签可作为核对音效 / 配乐的客观依据。"
    ),
    parameters=VIDEO_DETECT_AUDIO_EVENTS_PARAMETERS,
    callable=_video_detect_audio_events,
))


# ── DNSMOS 客观音质 MOS（纯 CPU onnx）──────────────────
# 微软 DNS-Challenge P.835 DNSMOS：对全片音轨按 9.01s 窗推理 SIG/BAK/OVRL + P808 MOS（1-5，越高越好）。
# 实现照官方 dnsmos_local.py：mel 谱 (n_mels=120, n_fft=321, hop=160) + 多项式校准。
DNSMOS_SAMPLING_RATE = 16000
DNSMOS_INPUT_LENGTH = 9.01


def _dnsmos_melspec(audio, sr: int = 16000):
    import numpy as np
    import librosa
    mel = librosa.feature.melspectrogram(
        y=audio, sr=sr, n_fft=321, hop_length=160, n_mels=120,
    )
    mel = (librosa.power_to_db(mel, ref=np.max) + 40.0) / 40.0
    return mel.T


def _dnsmos_polyfit(sig: float, bak: float, ovr: float) -> tuple[float, float, float]:
    """官方 P.835 非个性化多项式校准（is_personalized_MOS=False）。"""
    import numpy as np
    p_ovr = np.poly1d([-0.06766283, 1.11546468, 0.04602535])
    p_sig = np.poly1d([-0.08397278, 1.22083953, 0.0052439])
    p_bak = np.poly1d([-0.13166888, 1.60915514, -0.39604546])
    return float(p_sig(sig)), float(p_bak(bak)), float(p_ovr(ovr))


def _video_dnsmos(params: dict, ctx: ToolContext) -> ToolResult:
    if (err := _check_ffmpeg()) is not None:
        return ToolResult(text=json.dumps({"error": err}, ensure_ascii=False))
    video_path = _resolve_video_path(ctx)
    if not video_path:
        return ToolResult(text=json.dumps({"error": "未找到本地视频"}, ensure_ascii=False))

    bundle = _get_dnsmos_instance()
    if bundle is _LOAD_FAILED:
        return _missing_dep_result(
            "onnxruntime",
            hint_extra="若包已装：请先下载 DNSMOS onnx 权重（目录见 DRAMACHAIN_INFER_MODELS_DIR）",
        )
    primary_sess, p808_sess = bundle    # type: ignore[misc]

    try:
        import numpy as np
        import librosa
    except ImportError as e:
        return _missing_dep_result(f"numpy/librosa（{e}）")

    work_dir = Path(ctx.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    tmp_wav = work_dir / f"step_{len(ctx.images):02d}_dnsmos_audio.wav"
    ok, stderr = _extract_wav_via_ffmpeg(
        video_path, tmp_wav, sr=DNSMOS_SAMPLING_RATE, mono=True, timeout=180,
    )
    if not ok:
        return ToolResult(text=json.dumps(
            {"error": "ffmpeg 抽音频失败（可能无音轨）", "stderr": stderr[:300]}, ensure_ascii=False))
    try:
        audio, _sr = librosa.load(str(tmp_wav), sr=DNSMOS_SAMPLING_RATE, mono=True)
    except Exception as e:    # noqa: BLE001
        return ToolResult(text=json.dumps({"error": f"librosa 加载失败：{e}"}, ensure_ascii=False))
    finally:
        try:
            tmp_wav.unlink(missing_ok=True)
        except Exception:    # noqa: BLE001
            pass

    fs = DNSMOS_SAMPLING_RATE
    len_samples = int(DNSMOS_INPUT_LENGTH * fs)
    if len(audio) < len_samples:
        # 音频不足 9.01s → 平铺到至少一窗（官方做法）
        audio = np.tile(audio, int(np.ceil(len_samples / max(1, len(audio)))))

    num_hops = int(np.floor(len(audio) / fs) - DNSMOS_INPUT_LENGTH) + 1
    num_hops = max(1, num_hops)
    sigs, baks, ovrs, p808s = [], [], [], []
    try:
        in_name = primary_sess.get_inputs()[0].name
        p808_in_name = p808_sess.get_inputs()[0].name
        for idx in range(num_hops):
            seg = audio[int(idx * fs): int((idx * fs) + len_samples)]
            if len(seg) < len_samples:
                continue
            seg32 = seg.astype("float32")
            input_features = seg32[np.newaxis, :]
            p808_mel = _dnsmos_melspec(seg32, fs).astype("float32")[np.newaxis, :, :]
            p808_mos = float(p808_sess.run(None, {p808_in_name: p808_mel})[0][0][0])
            sig_raw, bak_raw, ovr_raw = primary_sess.run(None, {in_name: input_features})[0][0]
            sig, bak, ovr = _dnsmos_polyfit(float(sig_raw), float(bak_raw), float(ovr_raw))
            sigs.append(sig); baks.append(bak); ovrs.append(ovr); p808s.append(p808_mos)
            if idx >= 200:    # 安全上界
                break
    except Exception as e:    # noqa: BLE001
        return ToolResult(text=json.dumps({"error": f"DNSMOS 推理失败：{e}"}, ensure_ascii=False))

    if not ovrs:
        return ToolResult(text=json.dumps({"error": "音轨过短或无有效窗"}, ensure_ascii=False))

    def _clamp_avg(xs: list[float]) -> float:
        return round(max(1.0, min(5.0, sum(xs) / len(xs))), 3)

    result = {
        "ok": True,
        "n_segments": len(ovrs),
        "SIG": _clamp_avg(sigs),    # 语音信号质量 MOS 1-5
        "BAK": _clamp_avg(baks),    # 背景噪声质量 MOS 1-5（越高=噪声越少）
        "OVRL": _clamp_avg(ovrs),   # 综合 MOS 1-5
        "P808_MOS": _clamp_avg(p808s),   # ITU-T P.808 总体 MOS 1-5
        "model": "DNSMOS-P835 (onnx, CPU)",
        "note": (
            "客观音质 MOS（1-5，越高越好）：SIG 语音质量 / BAK 背景噪声(高=干净) / OVRL 综合 / P808 总体。"
            "作五档锚点：OVRL≈4.5+→5档；3.5-4.5→4；2.5-3.5→3；1.5-2.5→2；<1.5→1；"
            "电音/机械感/含糊看 SIG，噪声看 BAK。再结合听感主观确认。"
        ),
    }
    return ToolResult(text=json.dumps(result, ensure_ascii=False))


register_tool(ToolSpec(
    name="video_dnsmos",
    description=(
        "**纯 CPU 本地推理客观音质 MOS** — 微软 DNSMOS P.835（onnx）对整片音轨打分，"
        "返回 SIG(语音质量)/BAK(背景噪声,高=干净)/OVRL(综合)/P808_MOS（均 1-5，越高越好）。"
        "音频本身质量的客观锚点；无音轨/缺权重时返回 error。"
    ),
    parameters={
        "type": "object",
        "properties": {
            "reason": {"type": "string", "description": "为什么取客观音质 MOS（一句话）。"},
        },
        "required": ["reason"],
    },
    callable=_video_dnsmos,
))
