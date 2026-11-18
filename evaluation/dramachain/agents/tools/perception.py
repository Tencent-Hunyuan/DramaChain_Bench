#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""短剧评测 · 感知模型后端（惰加载）。

把 agents/models/ 下的模型封装成子 agent 取证工具的真实实现，供 tools/routing.py 调用。

设计原则：**不编造代理指标**。除下面「覆盖」里注明的模型回退（SAM2.1→MobileSAM、YOLO26→YOLOv8n 等）外，
不写"模型失败就切到劣质代理"的兜底。
  - 模型加载失败 / 推理异常 / 依赖缺失 / 输入非法 → 直接抛异常（由上层暴露为报错）；
  - 只有"数据本身如此"（如某帧没检出人脸、检测到 0 个目标）才作为正常结果返回，绝不伪造数值；
  - 每个模型惰加载并全局缓存。torch 系模型在有 CUDA 时用 GPU（DRAMACHAIN_DEVICE 可固定设备），
    onnxruntime 系默认走 CPU（DRAMACHAIN_ORT_DEVICE=gpu 才上 GPU）；
  - 受许可约束、默认不装的模型（ultralytics/YOLO、DINOv3）缺失时，相关证据缺失并提醒一次，
    不换用其他模型。

覆盖：
  sam_count       YOLO26n+SAM2.1   → sam_count   (V-B1/I-B1 检测计数+分割，回退 YOLOv8n/MobileSAM；ultralytics 需自行安装)
  orientation     YOLO26n-pose     → axis_check  (I-D4/MV-C4 朝向/越轴；ultralytics 需自行安装)
  identity        DINOv3 + ArcFace → identity_sim(V-C1/MV-C1/I-C1 角色一致；DINOv3 需 download.sh --with-dinov3)
  quality         DOVER/DOVER++    → quality_metric / aesthetic_metric (V-A1/A2, V-D1/D2)
  style           CSD ViT-L        → style_csd   (V-C3/I-D5/MV-C3/MI-D5/O-B1 风格)
  speech_quality  DNSMOS(onnx)     → asr_wer     (V-E1 语音质量)
  voiceprint      Resemblyzer      → asr_wer     (V-E1/MV-E1 音色/声纹)
  syncnet         SyncNet v2       → syncnet     (V-E2 唇音对齐)
"""
from __future__ import annotations

import contextvars
import itertools
import logging
import os
import sys
import subprocess
import tempfile
import threading
from typing import Any, Dict, List, Optional, Tuple

from dramachain._ffmpeg import ffmpeg_bin as _ffmpeg_bin, ffprobe_bin as _ffprobe_bin

_HERE = os.path.dirname(os.path.abspath(__file__))          # .../agents/tools
_MODELS = os.path.join(os.path.dirname(_HERE), "models")    # .../agents/models
_MAX_FRAMES = 8                                             # 单镜限帧（CPU 谨慎；GPU 可放宽）
_MAX_SHOTS = 16                                             # 跨镜一致性：每 shot 取 1 代表帧，最多参与的 shot 数
_log = logging.getLogger(__name__)
_REMINDED: set = set()


def _remind_missing(key: str, msg: str) -> None:
    """受许可约束、默认不装的模型缺失时只提醒一次（相关证据缺失，不换用其他模型）。"""
    if key not in _REMINDED:
        _REMINDED.add(key)
        _log.warning(msg)


def _ensure_ffmpeg_on_path() -> None:
    """把已解析的 ffmpeg/ffprobe 所在目录前置到 os.environ['PATH']。

    供**内部用裸 'ffmpeg' 调用**的第三方代码（如 vendored SyncNet 的 SyncNetInstance.py）
    在精简 PATH 的服务上下文下也能找到 ffmpeg，避免 FileNotFoundError: 'ffmpeg'。
    幂等：已在 PATH 则不重复添加。"""
    import shutil
    if shutil.which("ffmpeg") and shutil.which("ffprobe"):
        return
    dirs = []
    for fn in (_ffmpeg_bin, _ffprobe_bin):
        try:
            d = os.path.dirname(fn())
            if d and d not in dirs:
                dirs.append(d)
        except Exception:
            pass
    if dirs:
        cur = os.environ.get("PATH", "")
        parts = cur.split(os.pathsep) if cur else []
        new = [d for d in dirs if d not in parts] + parts
        os.environ["PATH"] = os.pathsep.join(new)

_CACHE: Dict[str, Any] = {}
_LOAD_LOCK = threading.Lock()                              # 主 agent 并发 fan-out 下线程安全惰加载


# ============================================================ 设备选择（多 GPU 轮询 + 可回退 CPU）
# 优先级：contextvar（本次工具调用被分配的 GPU）> 环境变量 DRAMACHAIN_DEVICE > 自动探测。
# 多卡：subagent 按维度轮询把每个维度的取证工具绑到一张卡，通过 contextvar 传入（asyncio.to_thread
# 会把当前 contextvars 传播到工作线程），使不同维度的工具分摊到不同 GPU 并行跑，而非全挤卡 0。
# 模型缓存按「设备」分实例（见 _get），每张卡各持一份权重。
_DEVICE_CACHE: Optional[str] = None
_GPU_COUNT_CACHE: Optional[int] = None
_RR_COUNTER = itertools.count()                            # 维度→GPU 轮询计数器
# 本次工具调用使用的设备（'cuda:N'）。None → 用全局默认 _base_device()。
_CTX_DEVICE: "contextvars.ContextVar[Optional[str]]" = contextvars.ContextVar(
    "dramachain_ctx_device", default=None)


def _base_device() -> str:
    """全局默认设备：DRAMACHAIN_DEVICE 显式指定则尊重之；否则自动探测（结果缓存一次）。"""
    global _DEVICE_CACHE
    if _DEVICE_CACHE is not None:
        return _DEVICE_CACHE
    env = (os.environ.get("DRAMACHAIN_DEVICE") or "").strip().lower()
    if env.startswith("cpu"):
        _DEVICE_CACHE = "cpu"
        return _DEVICE_CACHE
    try:
        import torch
        if torch.cuda.is_available():
            _DEVICE_CACHE = env if env.startswith("cuda") else "cuda:0"
        else:
            _DEVICE_CACHE = "cpu"
    except Exception:
        _DEVICE_CACHE = "cpu"
    return _DEVICE_CACHE


def _torch_device() -> str:
    """返回本次调用应使用的 'cuda[:N]' 或 'cpu'：优先 contextvar，否则全局默认。"""
    ctx = _CTX_DEVICE.get()
    if ctx:
        return ctx
    return _base_device()


def gpu_count() -> int:
    """可用 GPU 数（受 DRAMACHAIN_GPUS 上限约束；CPU 环境或显式 DRAMACHAIN_DEVICE 指定单卡时返回 0）。"""
    global _GPU_COUNT_CACHE
    if _GPU_COUNT_CACHE is not None:
        return _GPU_COUNT_CACHE
    n = 0
    if _base_device().startswith("cuda"):
        env = (os.environ.get("DRAMACHAIN_DEVICE") or "").strip().lower()
        if ":" in env:                     # 显式绑定单卡（如 cuda:2）→ 不做多卡轮询
            n = 0
        else:
            try:
                import torch
                n = int(torch.cuda.device_count())
            except Exception:
                n = 0
            cap = os.environ.get("DRAMACHAIN_GPUS")
            if cap:
                try:
                    n = min(n, max(0, int(cap)))
                except ValueError:
                    pass
    _GPU_COUNT_CACHE = n
    return n


def pick_device() -> Optional[str]:
    """为一个维度轮询分配一张 GPU（'cuda:N'）。多卡不可用时返回 None（沿用默认设备）。"""
    n = gpu_count()
    if n <= 1:
        return None
    return f"cuda:{next(_RR_COUNTER) % n}"


def set_ctx_device(dev: Optional[str]) -> None:
    """把本上下文（当前 asyncio 任务 / 线程）的取证设备设为 dev。dev=None 表示不覆盖默认。"""
    _CTX_DEVICE.set(dev or None)


def _use_cuda() -> bool:
    return _torch_device().startswith("cuda")


def _cuda_index() -> int:
    d = _torch_device()
    if d.startswith("cuda") and ":" in d:
        try:
            return int(d.split(":", 1)[1])
        except ValueError:
            return 0
    return 0 if d.startswith("cuda") else -1


def _yolo_device():
    """ultralytics predict 的 device 参数：GPU 用整数索引，CPU 用 'cpu'。"""
    return _cuda_index() if _use_cuda() else "cpu"


def _map_location() -> str:
    """torch.load 的 map_location。"""
    return _torch_device() if _use_cuda() else "cpu"


def _ort_use_gpu() -> bool:
    """onnxruntime(InsightFace/ArcFace) 是否走 GPU。默认 CPU。

    原因：onnxruntime-gpu 的 cuDNN 与同进程内已加载的 PaddlePaddle-GPU / torch cuDNN
    存在符号冲突，InsightFace 的 CUDA session 首次 run 时会 SIGSEGV（core dumped，
    由 paddle 的信号处理器捕获）。buffalo_l 系模型很小，CPU 足够快，故默认让 onnxruntime
    走 CPU 以彻底规避冲突。若确定本进程不会同时加载 PaddlePaddle，可设
    DRAMACHAIN_ORT_DEVICE=gpu 强制启用 GPU。"""
    dev = (os.environ.get("DRAMACHAIN_ORT_DEVICE") or "cpu").strip().lower()
    return dev.startswith("gpu") or dev.startswith("cuda")


def _ort_providers() -> List[str]:
    """onnxruntime providers：默认 CPU（见 _ort_use_gpu 说明）；DRAMACHAIN_ORT_DEVICE=gpu 时用 CUDA。"""
    if _use_cuda() and _ort_use_gpu():
        try:
            import onnxruntime as ort
            if "CUDAExecutionProvider" in ort.get_available_providers():
                return ["CUDAExecutionProvider", "CPUExecutionProvider"]
        except Exception:
            pass
    return ["CPUExecutionProvider"]


def _ort_ctx_id() -> int:
    """insightface ctx_id：>=0 为 GPU 序号，-1 为 CPU（默认 CPU，见 _ort_use_gpu 说明）。"""
    return _cuda_index() if (_use_cuda() and _ort_use_gpu()) else -1


def _get(key: str, builder):
    """惰加载 + 缓存（线程安全，按设备分实例）。加载失败直接抛异常（不吞、不缓存 False）。

    主 agent 会并发 dispatch 多个维度（asyncio.to_thread），多个线程可能同时首次访问同一模型；
    加锁 + 双检确保重模型（如 CSD 2.3GB）在同一设备上只加载一次，避免重复加载/竞态。
    多卡下缓存键含设备（key::cuda:N），每张卡各持一份权重，builder 内 _torch_device() 会读到
    当前 contextvar 指定的设备，从而把模型建到对应卡上。
    """
    ckey = f"{key}::{_torch_device()}"
    if ckey not in _CACHE:
        with _LOAD_LOCK:
            if ckey not in _CACHE:                          # double-check
                _CACHE[ckey] = builder()
    return _CACHE[ckey]


# ============================================================ 预热：消除并行 fan-out 首次并发导入竞态
_WARMED = False


def warmup() -> Dict[str, Any]:
    """并行 dispatch 前串行预热所有会拉 torchvision 的重型库一次（幂等、进程级）。

    根因：主 agent 按 tool_concurrency 并行 fan-out 多个维度，多个线程「首次」同时
    import torchvision（经 ultralytics / DINOv3 / CSD 等间接触发）会命中
    CPython 的导入死锁规避——后到线程拿到「半初始化」的 torchvision.transforms，报
    `ImportError: cannot import name 'InterpolationMode' ... partially initialized`
    或连带的 `KeyError: 'torchvision'`。torchvision 一旦被完整导入一次即进 sys.modules，
    后续并发加载全部命中缓存、不再有竞态；本函数即在 fan-out 前把该「首次导入」串行做掉。

    _LOAD_LOCK 与模型构建共用：预热期间不与任何 _get 构建并发。
    best-effort：单个库缺失/失败不阻断（真正用到它的维度届时自会抛出真实错误）。
    """
    global _WARMED
    if _WARMED:
        return {"warmed": True, "skipped": True}
    with _LOAD_LOCK:
        if _WARMED:
            return {"warmed": True, "skipped": True}
        ok: List[str] = []
        failed: Dict[str, str] = {}

        def _try(label: str, fn) -> None:
            try:
                fn()
                ok.append(label)
            except Exception as e:                          # noqa: BLE001 预热失败不阻断
                failed[label] = f"{type(e).__name__}: {e}"

        # 顺序关键：先把 torchvision 核心（transforms/models）完整导入，再导入内部依赖
        # torchvision 的上层库，确保它们看到的是已初始化好的 torchvision。
        def _imp_torchvision() -> None:
            import torch  # noqa: F401
            import torchvision  # noqa: F401
            import torchvision.transforms  # noqa: F401
            from torchvision.transforms import InterpolationMode  # noqa: F401
            import torchvision.models  # noqa: F401

        _try("torchvision", _imp_torchvision)
        _try("timm", lambda: __import__("timm"))            # DINOv3(timm) 依赖
        _try("ultralytics", lambda: __import__("ultralytics"))  # sam_count/axis_check/framing
        _try("open_clip", lambda: __import__("open_clip"))  # style_csd/scene
        _try("onnxruntime", lambda: __import__("onnxruntime"))  # identity_sim(ArcFace/insightface)
        _try("insightface", lambda: __import__("insightface"))
        _WARMED = True
    return {"warmed": True, "ok": ok, "failed": failed}


# ============================================================ 图像/音频工具
def _to_rgb_np(x):
    """x: BGR np.ndarray 或 图片路径 → RGB uint8 ndarray（读不到就抛错）。"""
    import numpy as np
    if isinstance(x, str):
        import cv2
        img = cv2.imread(x)
        if img is not None:
            return img[:, :, ::-1].copy()
        from PIL import Image
        return np.array(Image.open(x).convert("RGB"))        # 打不开会抛错
    arr = x
    if arr.ndim == 3 and arr.shape[2] == 3:
        return arr[:, :, ::-1].copy()                        # BGR→RGB
    return arr


def _to_pil(x):
    from PIL import Image
    return Image.fromarray(_to_rgb_np(x).astype("uint8"))


def _load_audio_16k_mono(path: str):
    """ffmpeg 抽 16k 单声道音频 → float32 ndarray。无音轨/抽取失败 → 抛错。"""
    import numpy as np
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp.close()
    cmd = [_ffmpeg_bin(), "-nostdin", "-y", "-i", path, "-ac", "1", "-ar", "16000",
           "-vn", "-f", "wav", tmp.name]
    r = subprocess.run(cmd, capture_output=True, timeout=120)
    if r.returncode != 0 or not os.path.exists(tmp.name) or os.path.getsize(tmp.name) < 1000:
        try:
            os.unlink(tmp.name)
        except OSError:
            pass
        raise RuntimeError(f"ffmpeg 抽音失败（可能无音轨）: {path} :: "
                           f"{r.stderr.decode('utf-8', 'ignore')[-200:]}")
    from scipy.io import wavfile
    sr, data = wavfile.read(tmp.name)
    os.unlink(tmp.name)
    if data.dtype.kind == "i":
        data = data.astype("float32") / np.iinfo(data.dtype).max
    elif data.dtype.kind == "u":
        data = data.astype("float32") / np.iinfo(data.dtype).max * 2 - 1
    else:
        data = data.astype("float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    return data


def _cos(a, b) -> float:
    import numpy as np
    a = np.asarray(a, dtype="float64").ravel()
    b = np.asarray(b, dtype="float64").ravel()
    d = (np.linalg.norm(a) * np.linalg.norm(b)) or 1e-9
    return float(a.dot(b) / d)


def _pairwise_mean_min(embs) -> Dict[str, Optional[float]]:
    if len(embs) < 2:
        return {"mean": None, "min": None}
    cos = [_cos(embs[i], embs[i + 1]) for i in range(len(embs) - 1)]
    return {"mean": round(sum(cos) / len(cos), 4), "min": round(min(cos), 4)}


def _need(images, what: str):
    if not images:
        raise ValueError(f"{what}: 未提供可用帧/图像")
    return images[:_MAX_FRAMES]


# ============================================================ 1) YOLO26 检测/计数（缺权重回退 YOLOv8n）
def _prefuse_yolo(m):
    """在加载锁内预融合一次（Conv+BN）。

    根因：ultralytics 首次 predict 才 fuse；多个维度（sam_count/framing/axis_check/
    body_structure 共享同一 YOLO 实例）并行首次 predict 会并发 fuse——fuse 内先
    `hasattr(m,'bn')` 通过、再 `delattr`，两线程交错时后者访问已删的 bn，报
    `AttributeError: 'Conv' object has no attribute 'bn'`。此处在 _get 的 _LOAD_LOCK
    内串行 fuse 一次，之后 is_fused()=True，并发 predict 不再重复 fuse。best-effort。
    """
    try:
        inner = getattr(m, "model", None)
        if inner is not None and hasattr(inner, "fuse") and not (
                hasattr(inner, "is_fused") and inner.is_fused()):
            inner.fuse(verbose=False)
    except Exception:
        pass
    return m


def _yolo_weight(kind: str) -> str:
    """返回 YOLO 权重路径。优先 YOLO26（NMS-free / DFL-free，CPU 更快），
    权重缺失（如尚未下载）时回退 YOLOv8n，保证可用。kind: 'det' | 'pose'。"""
    name26 = "yolo26n.pt" if kind == "det" else "yolo26n-pose.pt"
    p26 = os.path.join(_MODELS, "yolo26", name26)
    if os.path.exists(p26):
        return p26
    name8 = "yolov8n.pt" if kind == "det" else "yolov8n-pose.pt"
    return os.path.join(_MODELS, "yolov8", name8)


def _yolo_src(kind: str) -> str:
    """证据 source 标签，随实际加载的权重变化（yolo26n / yolov8n）。"""
    name26 = "yolo26n.pt" if kind == "det" else "yolo26n-pose.pt"
    if os.path.exists(os.path.join(_MODELS, "yolo26", name26)):
        return "yolo26n" if kind == "det" else "yolo26n-pose"
    return "yolov8n" if kind == "det" else "yolov8n-pose"


_YOLO_MISSING = ("YOLO 工具未启用：ultralytics 受 AGPL-3.0 约束，不在 perception 依赖里。确认许可后 "
                 "pip install ultralytics 并运行 download.sh --with-yolo 即可启用；在此之前姿态、构图、检测计数"
                 "工具缺失，身份一致性改按整帧取证")


def _ultralytics_yolo():
    """ultralytics.YOLO；没装 → 提醒一次并抛 ModuleNotFoundError（相关工具缺失）。"""
    try:
        from ultralytics import YOLO
    except ImportError:
        _remind_missing("ultralytics", _YOLO_MISSING)
        raise ModuleNotFoundError(_YOLO_MISSING) from None
    return YOLO


def _yolo_det():
    return _prefuse_yolo(_ultralytics_yolo()(_yolo_weight("det")))


def count_objects(images: List[Any], conf: float = 0.35) -> Dict[str, Any]:
    """YOLO26n（缺权重回退 YOLOv8n）目标检测计数：返回总数/人数/按类计数（模型或推理出错则抛异常）。"""
    m = _get("yolo_det", _yolo_det)
    import numpy as np
    imgs = [_to_rgb_np(x) for x in _need(images, "count_objects")]
    res = m.predict(imgs, conf=conf, verbose=False, device=_yolo_device())
    names = m.names
    per_total, per_person = [], []
    cls_counter: Dict[str, int] = {}
    for r in res:
        cls = r.boxes.cls.tolist() if r.boxes is not None else []
        per_total.append(len(cls))
        per_person.append(sum(1 for c in cls if names.get(int(c)) == "person"))
        for c in cls:
            nm = names.get(int(c), str(int(c)))
            cls_counter[nm] = cls_counter.get(nm, 0) + 1
    return {
        "available": True, "source": _yolo_src("det"),
        "n_objects_median": int(np.median(per_total)) if per_total else 0,
        "n_objects_max": int(max(per_total)) if per_total else 0,
        "n_person_median": int(np.median(per_person)) if per_person else 0,
        "per_frame_total": per_total,
        "class_counts_total": dict(sorted(cls_counter.items(), key=lambda kv: -kv[1])),
        "n_frames": len(imgs),
    }


# ============================================================ 1b) MobileSAM 自动分割计数
def _mobile_sam_amg():
    repo = os.path.join(_MODELS, "mobile_sam", "MobileSAM")
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from mobile_sam.build_sam import sam_model_registry
    from mobile_sam.automatic_mask_generator import SamAutomaticMaskGenerator
    w = os.path.join(repo, "weights", "mobile_sam.pt")
    sam = sam_model_registry["vit_t"](checkpoint=w)
    sam.to(device=_torch_device())
    return SamAutomaticMaskGenerator(
        sam,
        points_per_side=16,
        points_per_batch=32,
        pred_iou_thresh=0.86,
        stability_score_thresh=0.92,
        crop_n_layers=0,
        min_mask_region_area=500,
    )


# ---- SAM2.1 自动分割（优先，分割质量更高；权重缺失回退 MobileSAM）----
def _sam2_repo() -> Optional[str]:
    """定位 SAM2 代码仓库根（含 sam2/build_sam.py），即 download.sh clone 到的 models/sam2/segment-anything-2。"""
    repo = os.path.join(_MODELS, "sam2", "segment-anything-2")
    return repo if os.path.isfile(os.path.join(repo, "sam2", "build_sam.py")) else None


def _sam2_ckpt():
    """返回 (权重路径, hydra 配置名)。优先 large，回退 tiny。"""
    d = os.path.join(_MODELS, "sam2", "checkpoints")
    for name, cfg in (
        ("sam2.1_hiera_large.pt", "configs/sam2.1/sam2.1_hiera_l.yaml"),
        ("sam2.1_hiera_tiny.pt", "configs/sam2.1/sam2.1_hiera_t.yaml"),
    ):
        p = os.path.join(d, name)
        if os.path.isfile(p):
            return p, cfg
    return None, None


def _sam2_available() -> bool:
    ckpt, _ = _sam2_ckpt()
    return _sam2_repo() is not None and ckpt is not None


def _sam2_amg():
    repo = _sam2_repo()
    ckpt, cfg = _sam2_ckpt()
    if repo is None or ckpt is None:
        raise RuntimeError("SAM2 仓库或权重未就绪")
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from sam2.build_sam import build_sam2
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    model = build_sam2(cfg, ckpt, device=_torch_device(), apply_postprocessing=False)
    return SAM2AutomaticMaskGenerator(
        model,
        points_per_side=16,
        points_per_batch=32,
        pred_iou_thresh=0.86,
        stability_score_thresh=0.92,
        crop_n_layers=0,
        min_mask_region_area=500,
    )


def sam_mask_count(images: List[Any]) -> Dict[str, Any]:
    """自动掩码：统计显著分割区域数（辅助主体/场景元素计数）。优先 SAM2.1，回退 MobileSAM。"""
    if _sam2_available():
        amg = _get("sam2_amg", _sam2_amg); src = "sam2.1"
    else:
        amg = _get("mobile_sam_amg", _mobile_sam_amg); src = "mobile_sam"
    import numpy as np
    imgs = [_to_rgb_np(x) for x in _need(images, "sam_mask_count")]
    per_masks = []
    for img in imgs:
        per_masks.append(len(amg.generate(img)))
    return {
        "available": True, "source": src,
        "n_masks_median": int(np.median(per_masks)) if per_masks else 0,
        "n_masks_max": int(max(per_masks)) if per_masks else 0,
        "per_frame_masks": per_masks,
        "n_frames": len(imgs),
    }


def sam_count(images: List[Any], conf: float = 0.35) -> Dict[str, Any]:
    """SAM + 目标检测计数：YOLO26n 检测 + SAM2.1 分割（回退 YOLOv8n/MobileSAM；用于 V-B1/I-B1）。"""
    det = count_objects(images, conf=conf)
    seg = sam_mask_count(images)
    return {
        "available": True, "source": f"{_yolo_src('det')}+{seg.get('source', 'mobile_sam')}",
        **{k: v for k, v in det.items() if k not in ("available", "source")},
        **{k: v for k, v in seg.items() if k not in ("available", "source")},
        "n_frames": det.get("n_frames", seg.get("n_frames")),
    }


# ============================================================ 2) YOLO26-pose 朝向
def _yolo_pose():
    return _prefuse_yolo(_ultralytics_yolo()(_yolo_weight("pose")))


def orientation(images: List[Any], conf: float = 0.35) -> Dict[str, Any]:
    """YOLO26n-pose 估计主体朝向（鼻相对双肩中点）→ left/right/front + 跨帧翻转次数。"""
    m = _get("yolo_pose", _yolo_pose)
    imgs = [_to_rgb_np(x) for x in _need(images, "orientation")]
    res = m.predict(imgs, conf=conf, verbose=False, device=_yolo_device())
    facings = []
    for r in res:                                            # COCO kpt: 0 鼻 5 左肩 6 右肩
        kp = getattr(r, "keypoints", None)
        if kp is None or kp.xy is None or len(kp.xy) == 0:
            facings.append(None); continue
        person = kp.xy[0].tolist()
        if len(person) < 7:
            facings.append(None); continue
        nose_x, lsh_x, rsh_x = person[0][0], person[5][0], person[6][0]
        if not (nose_x and lsh_x and rsh_x):
            facings.append(None); continue
        mid = (lsh_x + rsh_x) / 2.0
        w = abs(lsh_x - rsh_x)
        if w < 1e-3:
            facings.append("front"); continue
        rel = (nose_x - mid) / w
        facings.append("right" if rel > 0.15 else "left" if rel < -0.15 else "front")
    valid = [f for f in facings if f in ("left", "right")]
    flips = sum(1 for a, b in zip(valid, valid[1:]) if a != b)
    return {"available": True, "source": _yolo_src("pose"), "facings": facings,
            "n_flips_LR": flips, "n_frames": len(imgs),
            "note": "朝向=鼻相对双肩中点；n_flips_LR 高提示可能越轴/朝向跳变"}


# ============================================================ 3) DINOv3 身份/一致性
# DINOv3 受 DINOv3 License 约束，默认不下载（download.sh --with-dinov3 才下）。没有本地权重时，依赖它的
# 证据缺失并提醒一次：不换用其他骨干，也不让 timm 自动联网下载。
_DINO_SRC = "dinov3-vitl16"                                  # 随实际加载的权重版本更新
_DINO_INPUT = 256
_DINO_MISSING = ("DINOv3 权重未下载：它受 DINOv3 License 约束，默认不下载。确认许可后运行 "
                 "download.sh --with-dinov3 即可启用；在此之前依赖它的证据（身份一致性的体态/整帧相似度、"
                 "帧图遵循的 dino_to_ref_mean、参考人像的 dino_ref_sim）缺失，由判官看画面判断")


def _dinov3_weight() -> Optional[str]:
    """查找 DINOv3 ViT-L/16 官方权重（门控，需手动放入 agents/models/dinov3/）。"""
    import glob
    d = os.path.join(_MODELS, "dinov3")
    hits = (glob.glob(os.path.join(d, "dinov3_vitl16*.pth"))
            + glob.glob(os.path.join(d, "**", "dinov3_vitl16*.pth"), recursive=True))
    return hits[0] if hits else None


def _dinov3_timm_file() -> Optional[str]:
    """download.sh --with-dinov3 下到 agents/models/dinov3/timm/ 的 timm 转换权重。"""
    p = os.path.join(_MODELS, "dinov3", "timm", "model.safetensors")
    return p if os.path.isfile(p) else None


def _dinov3_official() -> bool:
    return bool(_dinov3_weight()) and os.path.isfile(os.path.join(_MODELS, "dinov3", "dinov3", "hubconf.py"))


def _dino_available() -> bool:
    """本地有 DINOv3 权重（官方或 timm 版）；没有 → 提醒一次并返回 False。"""
    ok = _dinov3_official() or _dinov3_timm_file() is not None
    if not ok:
        _remind_missing("dinov3", _DINO_MISSING)
    return ok


def _dino_timm(path: str):
    """DINOv3 ViT-L/16 的 timm 转换权重（HF `timm/vit_large_patch16_dinov3.lvd1689m`），只读本地文件。"""
    import timm
    m = timm.create_model("vit_large_patch16_dinov3.lvd1689m", pretrained=True, num_classes=0,
                          pretrained_cfg_overlay=dict(file=path))
    m.eval().to(_torch_device())
    return m


def _dino_model():
    """身份/一致性骨干 DINOv3 ViT-L/16：本地官方权重优先，其次 timm 转换权重；都没有 → 抛 FileNotFoundError。"""
    global _DINO_SRC
    if not _dino_available():
        raise FileNotFoundError(_DINO_MISSING)
    if _dinov3_official():
        import torch
        repo3 = os.path.join(_MODELS, "dinov3", "dinov3")
        model = torch.hub.load(repo3, "dinov3_vitl16", source="local", weights=_dinov3_weight())
        model.eval().to(_torch_device())
        _DINO_SRC = "dinov3-vitl16"
        return model
    model = _dino_timm(_dinov3_timm_file())
    _DINO_SRC = "dinov3-vitl16(timm)"
    return model


def _dino_embed(images: List[Any]):
    import torch
    import numpy as np
    model = _get("dino", _dino_model)
    dev = _torch_device()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(dev)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(dev)
    embs = []
    for x in images:
        pil = _to_pil(x).resize((_DINO_INPUT, _DINO_INPUT))
        t = torch.from_numpy(np.asarray(pil).astype("float32") / 255.0).permute(2, 0, 1)[None].to(dev)
        t = (t - mean) / std
        with torch.no_grad():
            e = model(t)                                     # CLS 特征 [1, dim]
        if isinstance(e, dict):                              # DINOv3 某些入口返回 dict
            e = e.get("x_norm_clstoken", next(iter(e.values())))
        embs.append(e[0].cpu().numpy())
    return embs


# 同一主体(人物裁剪)外观判定阈值：DINO 人像裁剪余弦 ≥ 此值视为同一角色（按人聚类用）。
# 阈值过低会把"撞衫的不同人"误并成同一角色簇，抬高一致性并造成跨角色误比。
try:
    _DINO_SAME_THR = float(os.environ.get("DRAMACHAIN_DINO_SAME_THR") or 0.6)
except (TypeError, ValueError):
    _DINO_SAME_THR = 0.6

# 身份一致的「只看主体」过滤（防背景群演/路人把身份数刷高）：
#   _ID_MIN_FRAC：人物框面积至少占画面此比例才计入（比通用 0.02 更严，滤掉小背景人）；
#   _ID_TOP_K   ：每帧只保留面积最大的前 K 个人（主角在前景，背景人群不计）。
try:
    _ID_MIN_FRAC = float(os.environ.get("DRAMACHAIN_ID_MIN_FRAC") or 0.04)
except (TypeError, ValueError):
    _ID_MIN_FRAC = 0.04
try:
    _ID_TOP_K = int(os.environ.get("DRAMACHAIN_ID_TOP_K") or 4)
except (TypeError, ValueError):
    _ID_TOP_K = 4


# 无脸体态裁剪【补面】阈值与歧义 margin：仅当某无脸裁剪对某身份的体态相似度既 ≥ 阈值、
# 又比次优身份高出 margin（无歧义）才并入该身份，否则单列（宁可多一个身份，不乱并/乱拆）。
try:
    _ID_ATTACH_MARGIN = float(os.environ.get("DRAMACHAIN_ID_ATTACH_MARGIN") or 0.06)
except (TypeError, ValueError):
    _ID_ATTACH_MARGIN = 0.06


# ---- Person Re-ID（体态外观，视角/姿态不变，比裸 DINO 更利于跨镜同人匹配）----
# torchreid OSNet-x1.0；Re-ID 训练权重放 agents/models/reid/*.pth（download.sh 下，msmt17 优先）。
# 缺库/缺权重 → identity() 回退 DINO。DRAMACHAIN_REID_WEIGHTS 可显式指定权重文件。
_REID_DIR = os.path.join(_MODELS, "reid")
_REID_WEIGHT_CANDS = [os.path.join(_REID_DIR, "osnet_x1_0_msmt17.pth"),
                      os.path.join(_REID_DIR, "osnet_x1_0_market.pth")]
try:
    _REID_SAME_THR = float(os.environ.get("DRAMACHAIN_REID_SAME_THR") or 0.5)
except (TypeError, ValueError):
    _REID_SAME_THR = 0.5


def _reid_weights() -> str:
    """Re-ID 权重路径：env 显式 > msmt17 > market。都没有 → 空串（上层回退 DINO）。"""
    v = os.environ.get("DRAMACHAIN_REID_WEIGHTS")
    if v and os.path.isfile(v):
        return v
    for p in _REID_WEIGHT_CANDS:
        if os.path.isfile(p):
            return p
    return ""


def _reid_model():
    """torchreid OSNet-x1.0 特征抽取器（Re-ID 体态嵌入）。缺库/缺权重 → 抛异常（上层回退 DINO）。"""
    try:                                                     # 兼容两种包布局：1.4.x / 0.2.x(fork)
        from torchreid.utils import FeatureExtractor
    except ImportError:
        from torchreid.reid.utils import FeatureExtractor
    w = _reid_weights()
    if not w:
        raise FileNotFoundError(f"缺 Re-ID 权重: {_REID_WEIGHT_CANDS}")
    dev = "cuda" if _use_cuda() else "cpu"
    return FeatureExtractor(model_name="osnet_x1_0", model_path=w, device=dev)


def _reid_embed(crops: List[Any]):
    """OSNet Re-ID 嵌入（输入 BGR 人物裁剪）；返回 list[np.ndarray]。缺库/权重/推理失败 → 抛。"""
    import numpy as np
    ext = _get("reid", _reid_model)
    rgbs = [_to_rgb_np(x) for x in crops]                     # FeatureExtractor 收 RGB ndarray
    feats = ext(rgbs)                                         # [N, 512] tensor
    return [np.asarray(f) for f in feats.cpu().numpy()]


def _body_embed(crops: List[Any]) -> Tuple[List[Any], str]:
    """体态嵌入：优先 Re-ID（视角/姿态不变），缺失回退 DINO。返回 (embs, 源标签)。"""
    try:
        return _reid_embed(crops), "reid-osnet"
    except Exception:
        return _dino_embed(crops), _DINO_SRC


# ---- 人脸质量门控：低质量脸(低置信/过小/大偏航)嵌入不可靠，是误并/误拆的共因，先滤掉 ----
try:
    _FACE_MIN_DET = float(os.environ.get("DRAMACHAIN_FACE_MIN_DET") or 0.55)
except (TypeError, ValueError):
    _FACE_MIN_DET = 0.55
try:
    _FACE_MIN_PX = int(os.environ.get("DRAMACHAIN_FACE_MIN_PX") or 44)
except (TypeError, ValueError):
    _FACE_MIN_PX = 44
try:
    _FACE_MAX_YAW = float(os.environ.get("DRAMACHAIN_FACE_MAX_YAW") or 55.0)
except (TypeError, ValueError):
    _FACE_MAX_YAW = 55.0


def _face_ok(f) -> bool:
    """人脸是否够可靠做身份比对：det_score / 脸宽(px) / 偏航角(度) 三重门控。"""
    try:
        if float(f.det_score) < _FACE_MIN_DET:
            return False
        if (float(f.bbox[2]) - float(f.bbox[0])) < _FACE_MIN_PX:
            return False
        pose = getattr(f, "pose", None)
        if pose is not None and abs(float(pose[1])) > _FACE_MAX_YAW:   # pose=[pitch,yaw,roll]
            return False
    except Exception:
        return True                                          # 属性缺失不做过度过滤
    return True


# ============================================================ 3b) DreamSim 感知相似（场景一致）
# DreamSim：面向"人类感知相似度"微调的 ViT（LoRA），比裸 DINO 余弦更贴近人眼判断
# 「同一场景内背景/道具/色调是否一致」。model.embed→768d 嵌入，cos(e1,e2)=1-DreamSim 距离。
# 变体可选 dino_vitb16(默认,轻) / clip_vitb32 / open_clip_vitb32 / ensemble(最强,最重)。
_DREAMSIM_TYPE = os.environ.get("DRAMACHAIN_DREAMSIM_TYPE", "dino_vitb16")


def _dreamsim():
    from dreamsim import dreamsim as _ds
    cache = os.path.join(_MODELS, "dreamsim")
    os.makedirs(cache, exist_ok=True)
    dev = _torch_device() if _use_cuda() else "cpu"
    model, preprocess = _ds(pretrained=True, dreamsim_type=_DREAMSIM_TYPE,
                            cache_dir=cache, device=dev)
    model.eval()
    return {"model": model, "preprocess": preprocess}


# DreamSim 的取特征器用 forward hook 往【实例共享】的 self._feats 里收特征，每次调用先把它清空、
# 算完再摘 hook（dreamsim/feature_extraction/extractor.py::_extract_features）。而模型按进程缓存复用，
# 多线程并发调用同一实例时，后进者会清掉前一个刚收的特征、并摘掉它的 hook，前者于是 torch.stack([])
# 抛 "stack expects a non-empty TensorList"；更坏的情况是两边特征混一起、静默算出错的相似度。
# 故这一模型的推理必须串行；单次 forward 只有一张 224×224，串行代价可忽略。
_DREAMSIM_INFER_LOCK = threading.Lock()


def _dreamsim_embed(images: List[Any]):
    """DreamSim 感知嵌入（L2 前的原始特征即可，_cos 会自行归一化）；cos = 1 - DreamSim 距离。"""
    import torch
    inst = _get("dreamsim", _dreamsim)
    model, preprocess = inst["model"], inst["preprocess"]
    dev = _torch_device() if _use_cuda() else "cpu"
    embs = []
    for x in images:
        t = preprocess(_to_pil(x)).to(dev)                   # preprocess 输出含 batch 维 [1,3,224,224]
        with _DREAMSIM_INFER_LOCK, torch.no_grad():
            e = model.embed(t)
        embs.append(e[0].detach().cpu().numpy())
    return embs


def _person_crops(images: List[Any], conf: float = 0.35, min_frac: float = 0.02,
                  top_k: Optional[int] = None) -> List[Any]:
    """YOLO 检出每图人物框并裁剪，返回 **BGR** 裁剪列表（供 _dino_embed 直接消费）。

    过滤过小的框（面积 < min_frac×画面）。图内多角色会各自裁成一块，支持"一张图里多个人"。
    top_k 给定时：每帧只保留【面积最大的前 top_k 个人】——前景主角在前、把成群的背景路人挡在外，
    避免背景群演把身份数刷高。YOLO 不可用 / 无人 → 返回 []。
    """
    try:
        m = _get("yolo_det", _yolo_det)
        rgbs = [_to_rgb_np(x) for x in images]
        res = m.predict(rgbs, conf=conf, verbose=False, device=_yolo_device())
    except Exception:
        return []
    names = m.names
    crops: List[Any] = []
    for r, img in zip(res, rgbs):                            # img 为 RGB
        if r.boxes is None or len(r.boxes) == 0:
            continue
        h, w = img.shape[:2]
        boxes: List[tuple] = []                              # (area, (x1,y1,x2,y2))
        for b, c in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist()):
            if names.get(int(c)) != "person":
                continue
            x1, y1, x2, y2 = (int(max(0, b[0])), int(max(0, b[1])),
                              int(min(w, b[2])), int(min(h, b[3])))
            area = (x2 - x1) * (y2 - y1)
            if x2 <= x1 or y2 <= y1 or area / float(w * h) < min_frac:
                continue
            boxes.append((area, (x1, y1, x2, y2)))
        boxes.sort(key=lambda t: t[0], reverse=True)         # 面积大→小
        if top_k is not None:
            boxes = boxes[:top_k]
        for _, (x1, y1, x2, y2) in boxes:
            crops.append(img[y1:y2, x1:x2, ::-1].copy())     # RGB 裁剪 → 转 BGR 交回
    return crops


def _body_thr(src: str) -> float:
    """体态同人阈值：Re-ID(osnet) 与 DINO 各用各的阈值。"""
    return _REID_SAME_THR if str(src).startswith("reid") else _DINO_SAME_THR


def _detect_persons_faces(images: List[Any], use_face: bool = True, face_gate: bool = True
                          ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """逐图检测【人物框】(YOLO 顶K大+滤小) 与【人脸】(ArcFace + 质量门控)，并把脸关联到所在人物框。

    返回 (crops, faces)：
      crops: [{"fi":帧序,"box":(x1,y1,x2,y2),"crop":BGR,"face":归一化脸emb 或 None}]
      faces: [{"fi":帧序,"box":(...),"emb":归一化脸emb}]   （质量门控 + 每图前 K 大）
    YOLO 挂 → crops 空；ArcFace 挂 → 抛（上层 try 包）。crop.face 与 faces[].emb 为同一 ndarray，
    可用 id() 建映射拿到该脸所属身份簇。
    face_gate=False（单 shot 用）：跳过人脸质量门控（det/尺寸/偏航），采用检出的所有脸
    （侧脸/糊脸也进 ArcFace 聚类），减少因门控滤脸退化为体态判定导致的误并。
    """
    import numpy as np
    rgbs = [_to_rgb_np(x) for x in images]
    per_boxes: List[List[tuple]] = []
    try:
        m = _get("yolo_det", _yolo_det)
        res = m.predict(rgbs, conf=0.35, verbose=False, device=_yolo_device())
        names = m.names
        for r, rgb in zip(res, rgbs):
            h, w = rgb.shape[:2]
            cand: List[tuple] = []
            if r.boxes is not None and len(r.boxes):
                for b, c in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist()):
                    if names.get(int(c)) != "person":
                        continue
                    x1, y1, x2, y2 = (int(max(0, b[0])), int(max(0, b[1])),
                                      int(min(w, b[2])), int(min(h, b[3])))
                    area = (x2 - x1) * (y2 - y1)
                    if x2 <= x1 or y2 <= y1 or area / float(w * h) < _ID_MIN_FRAC:
                        continue
                    cand.append((area, (x1, y1, x2, y2)))
            cand.sort(key=lambda t: t[0], reverse=True)
            per_boxes.append([bx for _, bx in cand[:_ID_TOP_K]])
    except Exception:
        per_boxes = [[] for _ in rgbs]
    per_faces: List[List[tuple]] = [[] for _ in rgbs]        # 每图 [(cx,cy,box,emb),...]
    if use_face:
        app = _get("face_app", _face_app)                    # 挂了抛，上层处理
        for fi, rgb in enumerate(rgbs):
            good: List[tuple] = []
            for f in app.get(rgb[:, :, ::-1]):               # insightface 收 BGR
                if face_gate and not _face_ok(f):
                    continue
                bb = tuple(float(f.bbox[i]) for i in range(4))
                good.append(((bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2, bb,
                             np.asarray(f.normed_embedding)))
            good.sort(key=lambda t: (t[2][2] - t[2][0]) * (t[2][3] - t[2][1]), reverse=True)
            per_faces[fi] = good[:_ID_TOP_K]
    crops: List[Dict[str, Any]] = []
    faces: List[Dict[str, Any]] = []
    for fi, (rgb, boxes) in enumerate(zip(rgbs, per_boxes)):
        for (cx, cy, bb, emb) in per_faces[fi]:
            faces.append({"fi": fi, "box": bb, "emb": emb})
        for (x1, y1, x2, y2) in boxes:
            face_emb = None
            best_area = -1.0
            for (cx, cy, bb, emb) in per_faces[fi]:           # 关联：中心落框内、脸最大的一张
                if x1 <= cx <= x2 and y1 <= cy <= y2:
                    a = (bb[2] - bb[0]) * (bb[3] - bb[1])
                    if a > best_area:
                        best_area, face_emb = a, emb
            crops.append({"fi": fi, "box": (x1, y1, x2, y2),
                          "crop": rgb[y1:y2, x1:x2, ::-1].copy(), "face": face_emb})
    return crops, faces


def _seed_cluster_labels(crops: List[Dict[str, Any]], faces: List[Dict[str, Any]],
                         body_embs, body_src: str, attach_faceless: bool = True
                         ) -> Tuple[List[int], List[List[int]]]:
    """按 identity() 的 ②脸播种 → ③体态补面(attach_faceless 可关) → ④剩余无脸平均连接聚类，
    给每个人物裁剪分配身份 label(int)。返回 (label, face_clusters)。不含 ⑤VLM 仲裁。
    identity() 与 viz_annotate 共用此函数，保证判分口径与可视化 ID# 编号一致。
    attach_faceless=False（单 shot）：无脸裁剪不吸附有脸身份，只彼此聚类，宁拆勿并（少误并）。
    """
    import numpy as np
    n = len(crops)
    face_embs = [f["emb"] for f in faces]
    face_clusters = _cluster_avg(face_embs, _FACE_SAME_THR) if face_embs else []
    face_of = {fidx: cid for cid, cl in enumerate(face_clusters) for fidx in cl}
    femb_to_idx = {id(f["emb"]): i for i, f in enumerate(faces)}
    label = [-1] * n
    for i, c in enumerate(crops):                            # ② 脸播种（脸最可靠，作身份主干）
        if c["face"] is not None:
            fi_idx = femb_to_idx.get(id(c["face"]))
            if fi_idx is not None and fi_idx in face_of:
                label[i] = face_of[fi_idx]
    faced = [i for i in range(n) if label[i] >= 0]
    bthr = _body_thr(body_src)
    if attach_faceless:                                      # ③ 无脸裁剪：体态补面（单 shot 关）
        for i in range(n):
            if label[i] >= 0:
                continue
            sims: Dict[int, List[float]] = {}
            for j in faced:
                sims.setdefault(label[j], []).append(_cos(body_embs[i], body_embs[j]))
            scored = sorted(((float(np.mean(v)), k) for k, v in sims.items()), reverse=True)
            if scored:
                best = scored[0][0]
                second = scored[1][0] if len(scored) > 1 else -1.0
                if best >= bthr and (best - second) >= _ID_ATTACH_MARGIN:
                    label[i] = scored[0][1]
    rest = [i for i in range(n) if label[i] < 0]             # ④ 剩余无脸：彼此平均连接聚类
    if rest:
        base = (max([l for l in label if l >= 0]) + 1) if faced else 0
        for cl in _cluster_avg([body_embs[i] for i in rest], bthr):
            for k in cl:
                label[rest[k]] = base
            base += 1
    return label, face_clusters


def _identity_ref_anchor(out: Dict[str, Any], refs: List[Any],
                         gen_body_embs, gen_faces: Optional[List[Dict[str, Any]]],
                         body_src: str) -> None:
    """E：参考图/设定卡身份锚定——把生成主体对到"最像的已知角色"。

    · 体态：每个生成人像取与参考人像最像的一个 → dino_ref_sim（均值）。
    · 人脸：每张生成脸取与参考脸最像的一个 → face_ref_sim/max；参考脸聚类数 → n_ref_identities。
    · 锚定计数：生成侧身份中，能对到某参考角色（人脸相似 ≥ _FACE_SAME_THR）的记为 matched，
      否则 unmatched（=画面出现了参考卡里没有的角色/或严重不像设定）。
    参考里检不到人/脸则对应部分跳过。异常吞掉（不影响主判分）。
    """
    import numpy as np
    try:
        ref_crops = _person_crops(refs[:4])
        if len(ref_crops) >= 1 and gen_body_embs is not None and len(gen_body_embs) >= 1:
            ref_body, _ = _body_embed(ref_crops)
            out["dino_ref_sim"] = round(float(np.mean(
                [max(_cos(e, r) for r in ref_body) for e in gen_body_embs])), 4)
    except Exception:
        pass
    try:
        _, ref_faces_meta = _detect_persons_faces(refs[:4], use_face=True)
        ref_faces = [f["emb"] for f in ref_faces_meta]
        if ref_faces and gen_faces:
            gen_face_embs = [f["emb"] for f in gen_faces]
            per_best = [max(_cos(g, rf) for rf in ref_faces) for g in gen_face_embs]
            out["face_ref_sim"] = round(float(np.mean(per_best)), 4)
            out["face_ref_max"] = round(float(max(per_best)), 4)
            out["n_ref_identities"] = len(_cluster_avg(ref_faces, _FACE_SAME_THR))
    except Exception:
        pass


def identity(images: List[Any], refs: Optional[List[Any]] = None,
             use_face: bool = True, vlm_marker: Optional[str] = None,
             shot_ids: Optional[List[Any]] = None,
             attach_faceless: bool = True, face_gate: bool = True,
             cut_shots: Optional[List[int]] = None) -> Dict[str, Any]:
    """角色/身份一致：**人脸主干 + 体态补面 + VLM 仲裁**，一致性只在同一角色内比。

    attach_faceless=False：跳过步骤③「无脸裁剪按体态相似吸附到有脸身份」——同款戏服的不同角色
    极易被体态误并（单 shot 里尤甚），关掉后无脸裁剪只彼此按体态聚类、不并入有脸身份，宁拆勿并。
    face_gate=False：不做人脸质量门控（见 _detect_persons_faces）。二者默认 True（跨镜流水线），
    单 shot（单图/单镜视频）由 routing 传 False，误并更少。

    针对跨镜/成片“同人误拆、异人误并”（纯 DINO 单链聚类易被同款戏服误并、被视角/景别误拆）。
    主路径（检出 ≥2 人物裁剪）：
      1) 人脸质量门控(det/尺寸/偏航) → ArcFace 平均连接聚类 = 身份主干（脸最可靠）；
      2) 有关联脸的裁剪直接拿脸身份；
      3) 无脸裁剪用 Re-ID 体态（缺则 DINO）“补面”：仅在体态相似≥阈值且比次优身份高出 margin
         （无歧义）时并入，否则宁可单列；剩余无脸裁剪彼此平均连接聚类成体态身份；
      4) VLM/Qwen 对各身份【代表裁剪】仲裁，合并被嵌入过度拆分的同一角色（纠正误拆）；
      5) 一致性只在同身份内算（体态 + 人脸各自报）。
    无可裁人物（动漫/非人主体）→ 回退整图 DINO + Qwen/VLM 分组。有参考图 → 身份锚定(E)。
    平均连接聚类抑制单链“链化误并”。模型加载/推理失败 → 抛（不回退色彩直方图）。

    cut_shots（与 images 对齐的镜头段号，来自 cut_detect 硬切时刻）：同身份内的一致性另按
    【同机位内 / 跨机位】拆开分别报，见 _shot_split。换机位后景别/角度/光位都变，体态与人脸
    相似度本就会降，不拆开就等于按切镜数惩罚。
    """
    import numpy as np
    imgs = _need(images, "identity")
    cut_of = _cut_shots_for(cut_shots, shot_ids, len(imgs))
    out: Dict[str, Any] = {"available": True, "source": _DINO_SRC}
    gen_body_embs = None
    gen_faces_meta: Optional[List[Dict[str, Any]]] = None
    try:
        crops, faces = _detect_persons_faces(imgs, use_face=use_face, face_gate=face_gate)
    except Exception:                                        # ArcFace 挂：退化为无脸 + 纯体态
        crops = [{"fi": i, "box": None, "crop": c, "face": None}
                 for i, c in enumerate(_person_crops(imgs, min_frac=_ID_MIN_FRAC, top_k=_ID_TOP_K))]
        faces = []

    if len(crops) >= 2:                                      # ===== 主路径 =====
        gen_faces_meta = faces
        body_embs, body_src = _body_embed([c["crop"] for c in crops])
        gen_body_embs = body_embs
        n = len(crops)
        face_embs = [f["emb"] for f in faces]
        # ②脸播种 → ③体态补面(attach_faceless 可关) → ④剩余无脸聚类（与 viz 共用 _seed_cluster_labels）
        label, face_clusters = _seed_cluster_labels(crops, faces, body_embs, body_src,
                                                    attach_faceless=attach_faceless)
        n_face_ids = len(face_clusters)
        bthr = _body_thr(body_src)

        arb_src = None                                       # ⑤ VLM/Qwen 代表裁剪仲裁（纠正误拆）
        ids = sorted(set(label))
        if len(ids) >= 2:
            reps, rep_of = [], []
            for k in ids:
                members = [i for i in range(n) if label[i] == k]
                members.sort(key=lambda i: (crops[i]["face"] is not None,
                                            body_embs is not None), reverse=True)
                reps.append(crops[members[0]]["crop"])
                rep_of.append(k)
            try:
                groups, arb_src = _group_crops(reps, vlm_marker)
            except Exception:
                groups, arb_src = None, None
            if groups:
                remap = {}
                for gi, g in enumerate(groups):
                    for p in g:
                        if 0 <= p < len(rep_of):
                            remap[rep_of[p]] = gi
                if remap:
                    label = [remap.get(l, l) for l in label]

        final_ids = sorted(set(label))                       # ⑥ 同身份内一致性
        clusters = [[i for i in range(n) if label[i] == k] for k in final_ids]
        recurring = [cl for cl in clusters if len(cl) >= 2]
        body_idx = _group_pairs_indexed(body_embs, recurring)
        body_pairs: List[float] = [v for _, _, v in body_idx]
        if cut_of is not None:                               # 同机位内 vs 跨机位，分开报
            out["n_cut_shots"] = len({s for s in cut_of if s is not None})
            crop_shot = [cut_of[c["fi"]] if c["fi"] < len(cut_of) else None for c in crops]
            out.update(_shot_split(body_idx, crop_shot, "dino_consistency"))
        out["source"] = body_src + ("+arcface" if faces else "")
        out["identity_source"] = (f"{body_src}-crop+face-anchor"
                                  + (f"+{arb_src}-arb" if arb_src else "")
                                  + f"(face_thr{_FACE_SAME_THR},body_thr{bthr})")
        out["n_appearance_identities"] = len(recurring)
        out["n_transient_singletons"] = len(clusters) - len(recurring)
        out["n_subject_crops"] = n
        out["n_faces_used"] = len(faces)
        out["n_face_identities"] = n_face_ids
        out["n_same_identity_pairs"] = len(body_pairs)
        out["dino_consistency_mean"] = round(float(np.mean(body_pairs)), 4) if body_pairs else None
        out["dino_consistency_min"] = round(float(min(body_pairs)), 4) if body_pairs else None
        if len(face_embs) >= 2 and face_clusters:            # 人脸一致性（同脸身份簇内）
            face_idx = _group_pairs_indexed(face_embs, face_clusters)
            fpairs: List[float] = [v for _, _, v in face_idx]
            if fpairs:
                out["face_sim_mean"] = round(float(np.mean(fpairs)), 4)
                out["face_sim_min"] = round(float(min(fpairs)), 4)
                out["n_same_identity_face_pairs"] = len(fpairs)
                if cut_of is not None:
                    face_shot = [cut_of[f["fi"]] if f["fi"] < len(cut_of) else None
                                 for f in faces]
                    out.update(_shot_split(face_idx, face_shot, "face_sim", "face"))
        if not body_pairs and not out.get("face_sim_mean"):
            out["note"] = "检出的人物各不相同（无同角色可比对）：不作跨角色比较，交 VLM 判"
    else:                                                    # ===== 回退：无可裁人物 → 整图 =====
        embs = _dino_embed(imgs) if _dino_available() else None   # 缺 DINOv3：只报人脸部分
        gen_body_embs = embs
        if embs is None:
            out["source"] = ""
        if embs is not None and len(embs) >= 2:
            groups, grp_src = _group_frames(imgs, "person", vlm_marker, dino_embs=embs)
            pairs = _group_pairs_indexed(embs, groups)
            vals = [v for _, _, v in pairs]
            mean = round(float(np.mean(vals)), 4) if vals else None
            mn = round(float(min(vals)), 4) if vals else None
            npair = len(vals)
            out["identity_source"] = f"dino-whole+{grp_src}"
            out["identity_groups"] = [[i + 1 for i in g] for g in groups]
            out["n_identities"] = len(groups)
            out["n_same_identity_pairs"] = npair
            if cut_of is not None:                           # 整图回退路径同样按机位拆
                out["n_cut_shots"] = len({s for s in cut_of if s is not None})
                out.update(_shot_split(pairs, cut_of, "dino_consistency"))
            out["dino_consistency_mean"] = mean
            out["dino_consistency_min"] = mn
            if npair == 0:
                out["note"] = "各帧分属不同角色，无同角色可比帧对：不作跨角色比较，交 VLM 判"
        else:
            out["dino_consistency_mean"] = None
            out["dino_consistency_min"] = None
        if use_face:                                         # 整图人脸（回退用 _arcface_sim）
            try:
                face = _arcface_sim(images, refs)
                if face:
                    out.update(face)
                    out["source"] = (out["source"] + "+arcface").lstrip("+")
            except Exception:
                pass
        if not out["source"]:                                # 缺 DINOv3 且人脸也没测到
            raise FileNotFoundError(_DINO_MISSING)

    if refs:                                                 # E：参考身份锚定
        _identity_ref_anchor(out, refs, gen_body_embs, gen_faces_meta,
                             body_src if len(crops) >= 2 else _DINO_SRC)
    return out


# ============================================================ 4) ArcFace(InsightFace, onnx)
def _face_app():
    from insightface.app import FaceAnalysis
    root = os.path.join(_MODELS, "insightface")              # 期望 root/models/buffalo_l/*.onnx
    link = os.path.join(root, "models", "buffalo_l")
    src = os.path.join(root, "buffalo_l")
    if os.path.isdir(src) and not os.path.exists(link):
        os.makedirs(os.path.join(root, "models"), exist_ok=True)
        os.symlink(src, link)
    app = FaceAnalysis(name="buffalo_l", root=root, providers=_ort_providers())
    app.prepare(ctx_id=_ort_ctx_id(), det_size=(640, 640))
    return app


# 同一角色人脸判定阈值：ArcFace 归一化嵌入余弦 ≥ 此值视为同一个人（人脸级聚类用）。
try:
    _FACE_SAME_THR = float(os.environ.get("DRAMACHAIN_FACE_SAME_THR") or 0.4)
except (TypeError, ValueError):
    _FACE_SAME_THR = 0.4


def _arcface_sim(images: List[Any], refs: Optional[List[Any]] = None) -> Dict[str, Any]:
    """有脸→返回 face_sim/ref_sim/人数；整段无脸→返回 {}（正常数据，非错误）。

    **多角色支持**：保留每张图检测到的多张人脸（按面积取前 _ID_TOP_K 张），把跨图所有人脸按
    ArcFace 余弦阈值(_FACE_SAME_THR)聚类成不同角色（人脸级聚类）；face_sim 只在【同一角色
    簇内】的人脸对间计算——因此一张图里出现多个人、或不同图出现不同角色都能正确区分，不会
    把角色 A、B 的脸混算成"换脸"。vs 参考：每张生成脸取与所有参考脸最像的一个（强制比对）。
    模型加载或推理异常 → 抛出。
    """
    import numpy as np
    app = _get("face_app", _face_app)

    def _all_embs(x):
        """一张图检测到的人脸嵌入（按脸面积从大到小，只取最大的前 _ID_TOP_K 张，滤背景小脸）。"""
        faces = app.get(_to_rgb_np(x)[:, :, ::-1])           # insightface 收 BGR
        faces.sort(key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]), reverse=True)
        return [f.normed_embedding for f in faces[:_ID_TOP_K]]

    gen_faces: List[Any] = []                                # 跨图拉平的所有人脸嵌入
    counts: List[int] = []
    for x in images[:_MAX_FRAMES]:
        fe = _all_embs(x)
        counts.append(len(fe))
        gen_faces.extend(fe)
    if not gen_faces:
        return {}                                            # 该片段没有人脸：正常
    res: Dict[str, Any] = {"n_faces_med": int(np.median(counts)) if counts else 0,
                           "n_faces_total": len(gen_faces)}
    # 人脸级聚类：把所有脸按同人阈值并成角色簇，一致性只在同簇人脸对间算。
    # 单例脸簇(只出现一次)多为背景/侧脸，不计作角色身份；一致性 pairs 本就只在同簇内算。
    clusters = _threshold_groups(gen_faces, _FACE_SAME_THR)
    recurring = [c for c in clusters if len(c) >= 2]
    res["n_face_identities"] = len(recurring)
    res["n_transient_face_singletons"] = len(clusters) - len(recurring)
    pairs: List[float] = []
    for c in recurring:
        for a in range(len(c)):
            for b in range(a + 1, len(c)):
                pairs.append(_cos(gen_faces[c[a]], gen_faces[c[b]]))
    if pairs:
        res["face_sim_mean"] = round(sum(pairs) / len(pairs), 4)
        res["face_sim_min"] = round(min(pairs), 4)
        res["n_same_identity_face_pairs"] = len(pairs)
    if refs:
        ref_faces: List[Any] = []
        for r in refs[:4]:
            ref_faces.extend(_all_embs(r))
        if ref_faces:
            per_gen_best = [max(_cos(g, rf) for rf in ref_faces) for g in gen_faces]
            res["face_ref_sim"] = round(float(np.mean(per_gen_best)), 4)   # 每张生成脸→最像参考，取均值
            res["face_ref_max"] = round(float(max(per_gen_best)), 4)       # 至少有一张脸多像参考
            res["n_ref_identities"] = len(_threshold_groups(ref_faces, _FACE_SAME_THR))
    return res


# ============================================================ 5) 镜头硬切检测（cut_detect）：纯 cv2，作为剪辑节奏/运镜客观信号
def _cut_env(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name) or default)
    except (TypeError, ValueError):
        return default


# 硬切绝对判据：颜色分布突变(Bhattacharyya,0~1) 或 灰度结构突变(帧差,0~1) 任一超阈 → 候选切点。
# 单看颜色对"同色调正反打/动漫"漏检严重，故并联灰度结构差；自适应峰再抓弱切换（见 cut_detect）。
_CUT_HD_ABS = _cut_env("DRAMACHAIN_CUT_HD_ABS", 0.35)       # 颜色直方图 Bhattacharyya 距离绝对阈
_CUT_FD_ABS = _cut_env("DRAMACHAIN_CUT_FD_ABS", 0.10)       # 归一化灰度帧差绝对阈
_CUT_K = _cut_env("DRAMACHAIN_CUT_K", 4.0)                  # 自适应阈：median + K·(1.4826·MAD)
_CUT_MIN_GAP = _cut_env("DRAMACHAIN_CUT_MIN_GAP", 0.25)     # 最小镜头间隔(秒)，防同一切换重复计
_CUT_SCAN_FPS = _cut_env("DRAMACHAIN_CUT_SCAN_FPS", 12.0)   # 扫描帧率（越高越不漏快切）


def _frame_sig(x: Any) -> Any:
    """一帧的签名：(HSV(H,S)归一化直方图 50×60, 灰度小图 96×96)。颜色+结构双通道，
    颜色相近但画面不同的切换靠灰度结构差补检。入参 path/PIL/ndarray（经 _to_pil 统一 RGB）。"""
    import cv2
    import numpy as np
    rgb = np.asarray(_to_pil(x).resize((96, 96)))
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h = cv2.calcHist([hsv], [0, 1], None, [50, 60], [0, 180, 0, 256])
    cv2.normalize(h, h, 0, 1, cv2.NORM_MINMAX)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return (h, gray)


def _pair_diff(sig_a: Any, sig_b: Any) -> tuple:
    """相邻帧差异：(hd=颜色 Bhattacharyya 0~1, fd=归一化灰度帧差 0~1)，越大越可能切换。"""
    import cv2
    import numpy as np
    ha, ga = sig_a
    hb, gb = sig_b
    hd = float(cv2.compareHist(ha, hb, cv2.HISTCMP_BHATTACHARYYA))
    fd = float(np.abs(ga.astype("int16") - gb.astype("int16")).mean()) / 255.0
    return hd, fd


# 镜头硬切检测按整片扫描，较昂贵；同一样本会被 base_video_context（评分前统一算一次）、
# 多个子维度路由等重复触发。按【文件身份(路径+mtime+size)】记忆化，
# 保证每个视频/每次内容变更只真正扫描一次，其余调用命中缓存——即“在所有子维度之前算一次、
# 不在每个子维度重复计算”。视频内容变化(mtime/size 变) → key 变 → 自动重算。
_CUT_MEMO: Dict[Any, Dict[str, Any]] = {}
_CUT_MEMO_LOCK = threading.Lock()


def _cut_file_key(video_path: str, *extra: Any) -> Any:
    """文件身份缓存键：绝对路径 + mtime_ns + size（stat 失败退回纯路径）+ 额外参数。"""
    ap = os.path.abspath(video_path or "")
    try:
        st = os.stat(ap)
        return (ap, st.st_mtime_ns, st.st_size, *extra)
    except OSError:
        return (ap, *extra)


def cut_detect(video_path: str, duration_sec: float = 0.0,
               scan_fps: Optional[float] = None, max_scan: int = 2000) -> Dict[str, Any]:
    """cut_detect 的记忆化包装：同一视频只真正扫描一次（见 _CUT_MEMO 说明），失败不缓存。"""
    key = _cut_file_key(video_path, "single", scan_fps, max_scan)
    with _CUT_MEMO_LOCK:
        hit = _CUT_MEMO.get(key)
    if hit is not None:
        return hit
    res = _cut_detect_impl(video_path, duration_sec, scan_fps, max_scan)
    with _CUT_MEMO_LOCK:
        _CUT_MEMO[key] = res
    return res


def _cut_detect_impl(video_path: str, duration_sec: float = 0.0,
                     scan_fps: Optional[float] = None, max_scan: int = 2000) -> Dict[str, Any]:
    """镜头硬切检测（纯 cv2，无大模型）：按 ~scan_fps 顺序扫描全片，逐相邻采样帧算
    颜色(Bhattacharyya)+灰度结构 双通道差异；用【绝对判据 ∪ 自适应峰值】判硬切，兼顾
    明显切换与同色调/正反打弱切换，并用局部峰+最小间隔滤掉快速运动/摇镜的持续高值。
    cut 是「运镜/剪辑」客观信号(切多快/镜头多碎)。产出：
      - n_cuts / n_shots / cut_rate(每分钟切镜) / asl(平均镜头时长s) / cut_times(封顶 50)
    视频不可读 → 抛异常。"""
    import cv2
    import numpy as np
    scan_fps = _CUT_SCAN_FPS if scan_fps is None else scan_fps
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"cut_detect: 无法打开视频 {video_path!r}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    dur = float(duration_sec) or (total / fps if fps > 0 else 0.0)
    step = max(1, int(round(fps / max(0.1, scan_fps))))
    sigs, times, idx, scanned = [], [], 0, 0
    while scanned < max_scan:
        if not cap.grab():
            break
        if idx % step == 0:
            ok, bgr = cap.retrieve()
            if not ok:
                break
            sigs.append(_frame_sig(bgr[:, :, ::-1]))         # BGR→RGB
            times.append(idx / fps if fps > 0 else float(idx))
            scanned += 1
        idx += 1
    cap.release()
    hd = np.array([_pair_diff(sigs[i], sigs[i + 1])[0] for i in range(len(sigs) - 1)])
    fd = np.array([_pair_diff(sigs[i], sigs[i + 1])[1] for i in range(len(sigs) - 1)])
    # 双通道各自 min-max 归一后取较大者，作为切换强度序列（颜色或结构任一突变都算）
    comb = np.maximum(hd, fd) if len(hd) else np.array([])
    # 自适应阈：median + K·(1.4826·MAD)，对不同片源/画风鲁棒；与绝对判据取"或"
    cut_times: List[float] = []
    if len(comb):
        med = float(np.median(comb))
        mad = float(np.median(np.abs(comb - med))) or 1e-6
        adapt_thr = med + _CUT_K * 1.4826 * mad
        min_gap = _CUT_MIN_GAP
        last_t = -1e9
        for i in range(len(comb)):
            t = times[i + 1]
            strong = (hd[i] > _CUT_HD_ABS) or (fd[i] > _CUT_FD_ABS) or (comb[i] > adapt_thr)
            # 局部峰：显著高于左右邻居 → 区分"孤立切点"与"持续运动/摇镜"
            lo = comb[i - 1] if i > 0 else 0.0
            hi = comb[i + 1] if i + 1 < len(comb) else 0.0
            is_peak = comb[i] >= lo and comb[i] >= hi and comb[i] >= 1.25 * max(lo, hi, 1e-6)
            if strong and is_peak and (t - last_t) >= min_gap:
                cut_times.append(round(t, 2))
                last_t = t
    n_cuts = len(cut_times)
    n_shots = n_cuts + 1
    return {
        "available": True, "source": "cv2-hist+graydiff(adaptive)",
        "n_cuts": n_cuts, "n_shots": n_shots,
        "cut_rate": round(n_cuts / dur * 60, 2) if dur > 0 else None,
        "asl": round(dur / n_shots, 2) if dur > 0 else None,
        "duration_sec": round(dur, 2) if dur > 0 else None,
        "n_scanned": len(sigs),
        "cut_times": cut_times[:50],
        "note": (f"颜色(Bhattacharyya)+灰度结构差 双通道，绝对阈∪自适应峰(median+{_CUT_K}·MAD)判硬切，"
                 f"局部峰+最小间隔{_CUT_MIN_GAP}s 滤运动/摇镜；扫描≈{scan_fps}fps；"
                 "n_cuts=硬切次数,cut_rate=每分钟切镜,asl=平均镜头时长(s),n_shots=镜头段数"),
    }


def frame_shot_segments(cut_times: Optional[List[float]], ts: List[float]) -> List[int]:
    """按 cut_detect 的硬切时刻，给每个抽帧时间戳标上它属于第几个镜头段（0-based）。

    一条"单镜头"视频内部也常有硬切；下游一致性工具若只知道"这些帧来自同一个视频"，就会
    把不同机位的帧当作本该长得一样的帧去比——机位一换相似度就掉，被记成风格/场景漂移。
    有了段号才能把"同机位内飘了"和"换了机位"分开报。
    """
    import bisect
    cts = sorted(float(c) for c in (cut_times or []))
    return [bisect.bisect_right(cts, float(t or 0.0)) for t in ts]


def cut_detect_cross(video_paths: List[str], durations: Optional[List[float]] = None) -> Dict[str, Any]:
    """cut_detect_cross 的记忆化包装：同一组分镜视频只聚合一次（段内 cut_detect 本身亦已记忆化）。"""
    key = ("cross", tuple(_cut_file_key(vp) for vp in (video_paths or []) if vp))
    with _CUT_MEMO_LOCK:
        hit = _CUT_MEMO.get(key)
    if hit is not None:
        return hit
    res = _cut_detect_cross_impl(video_paths, durations)
    with _CUT_MEMO_LOCK:
        _CUT_MEMO[key] = res
    return res


def _cut_detect_cross_impl(video_paths: List[str], durations: Optional[List[float]] = None) -> Dict[str, Any]:
    """跨镜样本：各 shot 独立视频，段内 cut_detect 汇总 + 段间硬切(=段数-1)。
    n_cuts=各段内切点之和 + 段间切换；n_shots 按段落+段内切分累加。视频不可读 → 抛异常。"""
    durations = durations or [0.0] * len(video_paths)
    per = [cut_detect(vp, duration_sec=(durations[i] if i < len(durations) else 0.0))
           for i, vp in enumerate(video_paths) if vp]
    if not per:
        raise ValueError("cut_detect_cross: 无可用视频")
    inner_cuts = sum(p["n_cuts"] for p in per)
    between = max(0, len(per) - 1)                           # 段间硬切
    n_cuts = inner_cuts + between
    n_shots = sum(p["n_shots"] for p in per)
    dur = sum(p.get("duration_sec") or 0 for p in per)
    # 全局硬切时刻：各段 cut_times 按前序段累计时长偏移 + 段间边界（除首段），供 VLM 对照重点戏
    cut_times: List[float] = []
    offset = 0.0
    for i, p in enumerate(per):
        if i > 0:
            cut_times.append(round(offset, 2))               # 段间硬切=段边界
        for t in (p.get("cut_times") or []):
            cut_times.append(round(offset + float(t), 2))
        offset += float(p.get("duration_sec") or 0)
    cut_times = sorted(cut_times)[:50]
    return {
        "available": True, "source": "cv2-hsv-hist(cross)",
        "n_cuts": n_cuts, "n_shots": n_shots,
        "cut_rate": round(n_cuts / dur * 60, 2) if dur > 0 else None,
        "asl": round(dur / n_shots, 2) if (dur > 0 and n_shots) else None,
        "duration_sec": round(dur, 2) if dur > 0 else None,
        "cut_times": cut_times,
        "n_segments": len(per),
        "note": ("跨镜聚合：各 shot 段内 cut_detect + 段间硬切(段数-1)；"
                 "n_cuts=段内切点和+段间,asl=总时长/总镜头段数"),
    }


# ============================================================ 6) DOVER 视频质量
def _dover_build(weight_file: str = "DOVER.pth"):
    """从 clone 的 VQAssessment/DOVER 仓库加载 DOVER 架构 + 采样器（权重可选 DOVER.pth / DOVER_plus_plus.pth）。"""
    import torch
    import yaml
    repo = os.path.join(_MODELS, "dover", "DOVER")
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from dover.models import DOVER
    from dover.datasets import UnifiedFrameSampler
    with open(os.path.join(repo, "dover.yml")) as f:
        opt = yaml.safe_load(f)
    model = DOVER(**opt["model"]["args"])
    w = os.path.join(repo, "pretrained_weights", weight_file)
    try:
        sd = torch.load(w, map_location=_map_location())
    except Exception:                                # DOVER++ 含 numpy 标量，官方权重可信
        sd = torch.load(w, map_location=_map_location(), weights_only=False)
    if isinstance(sd, dict) and "state_dict" in sd:  # 兼容带包装的 checkpoint
        sd = sd["state_dict"]
    model.load_state_dict(sd)
    model.eval().to(_torch_device())
    dopt = opt["data"]["val-l1080p"]["args"]
    samplers = {}
    for stype, sopt in dopt["sample_types"].items():
        if "t_frag" not in sopt:
            samplers[stype] = UnifiedFrameSampler(
                sopt["clip_len"], sopt["num_clips"], sopt["frame_interval"])
        else:
            samplers[stype] = UnifiedFrameSampler(
                sopt["clip_len"] // sopt["t_frag"], sopt["t_frag"],
                sopt["frame_interval"], sopt["num_clips"])
    return {"model": model, "dopt": dopt, "samplers": samplers}


def _dover():
    return _dover_build("DOVER.pth")


def _dover_pp():
    """DOVER++（同架构，异 head 权重）：技术/美学两支各自对齐单维 MOS，单维评估更可靠。"""
    return _dover_build("DOVER_plus_plus.pth")


def _doverpp_available() -> bool:
    return os.path.isfile(os.path.join(_MODELS, "dover", "DOVER",
                                       "pretrained_weights", "DOVER_plus_plus.pth"))


def _dover_infer(d, video_path: str):
    """跑一次 DOVER 架构前向：返回 (technical_raw, aesthetic_raw)。results[0]=技术支, results[1]=美学支。"""
    import torch
    from dover.datasets import spatial_temporal_view_decomposition
    dev = _torch_device()
    mean = torch.FloatTensor([123.675, 116.28, 103.53])
    std = torch.FloatTensor([58.395, 57.12, 57.375])
    views, _ = spatial_temporal_view_decomposition(
        video_path, d["dopt"]["sample_types"], d["samplers"])
    for k, v in views.items():
        num_clips = d["dopt"]["sample_types"][k].get("num_clips", 1)
        views[k] = (((v.permute(1, 2, 3, 0) - mean) / std)
                    .permute(3, 0, 1, 2)
                    .reshape(v.shape[0], num_clips, -1, *v.shape[2:])
                    .transpose(0, 1)).to(dev)
    with torch.no_grad():
        tech, aes = [r.mean().item() for r in d["model"](views)]
    return tech, aes


def dover_score(video_path: str) -> Dict[str, float]:
    """DOVER 视频质量：返回技术分/美学分（原始）+ 官方融合总分（sigmoid∈[0,1]）。"""
    import numpy as np
    d = _get("dover", _dover)                          # 先加载：_dover 会把仓库加入 sys.path
    tech, aes = _dover_infer(d, video_path)
    fused = float(1 / (1 + np.exp(-((tech - 0.1107) / 0.07355 * 0.6104
                                    + (aes + 0.08285) / 0.03774 * 0.3896))))
    return {"technical": round(tech, 4), "aesthetic": round(aes, 4),
            "overall_fused": round(fused, 4)}


def doverpp_score(video_path: str) -> Dict[str, float]:
    """DOVER++ 单维质量：technical/aesthetic 两分支各自对齐单一维度 MOS（比 DOVER 纠缠头更可靠）。"""
    d = _get("dover_pp", _dover_pp)
    tech, aes = _dover_infer(d, video_path)
    return {"doverpp_technical": round(tech, 4), "doverpp_aesthetic": round(aes, 4)}


def quality(video_path: str) -> Dict[str, Any]:
    """整段视频质量：DOVER 技术/美学分 + 官方融合总分；有 DOVER++ 权重时附加单维分。

    无视频 → 抛 ValueError；模型加载/推理失败即抛异常。
    """
    if not video_path:
        raise ValueError("quality: 需要视频路径")
    dv = dover_score(video_path)
    out: Dict[str, Any] = {"available": True, "source": "dover",
                           "dover_technical": dv["technical"],
                           "dover_aesthetic": dv["aesthetic"],
                           "dover_overall": dv["overall_fused"]}
    if _doverpp_available():                     # DOVER++ 单维（技术/美学各自可靠）
        dpp = doverpp_score(video_path)
        out["doverpp_technical"] = dpp["doverpp_technical"]
        out["doverpp_aesthetic"] = dpp["doverpp_aesthetic"]
        out["source"] = "dover+dover++"
    return out


# ============================================================ 7) CSD 风格
def _clip_seed_cache():
    """把本地 ViT-L-14.pt 放到 openai-clip 期望缓存路径，避免联网重下（SHA 与官方一致）。"""
    src = os.path.join(_MODELS, "csd", "clip", "ViT-L-14.pt")
    if not os.path.exists(src):
        raise FileNotFoundError(f"缺少 CLIP 主干权重: {src}")
    dst_dir = os.path.expanduser("~/.cache/clip")
    dst = os.path.join(dst_dir, "ViT-L-14.pt")
    if not os.path.exists(dst):
        os.makedirs(dst_dir, exist_ok=True)
        try:
            os.symlink(src, dst)
        except OSError:
            import shutil
            shutil.copy(src, dst)


def _csd():
    import torch
    _clip_seed_cache()
    repo = os.path.join(_MODELS, "csd", "CSD")
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from CSD.model import CSD_CLIP
    model = CSD_CLIP(name="vit_large", content_proj_head="default")
    w = os.path.join(_MODELS, "csd", "CSD-ViT-L", "pytorch_model.bin")
    sd = torch.load(w, map_location="cpu", weights_only=False)  # 作者官方权重，可信
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    sd = {k.replace("module.", ""): v for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    # 骨干/风格头关键权重必须齐全，否则视为加载失败并抛出
    if any("last_layer_style" in k or "backbone.conv1" in k for k in missing):
        raise RuntimeError(f"CSD 权重不匹配，缺失关键层: {missing[:5]} ...")
    model.eval().to(_torch_device())
    return model


def _csd_preprocess(x):
    import torch
    import numpy as np
    pil = _to_pil(x).resize((224, 224))
    t = torch.from_numpy(np.asarray(pil).astype("float32") / 255.0).permute(2, 0, 1)[None]
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)
    return ((t - mean) / std).to(_torch_device())


def _csd_embed(images):
    import torch
    model = _get("csd", _csd)
    embs = []
    for x in images:
        t = _csd_preprocess(x).to(torch.float32)
        with torch.no_grad():
            _, _, sty = model(t)                             # style_output 已 L2 归一
        embs.append(sty[0].cpu().numpy())
    return embs


# 同背景（环境）判定阈值：DINOv3 整图余弦 ≥ 此值视为同一场景/背景（仅 Qwen/VLM 分组都不可用时的回退用）。
try:
    # 阈值用于区分同场景与跨场景帧对；过低会把不同场景全并成一组。仅兜底用，VLM/Qwen 分组优先。
    _SAME_SCENE_THR = float(os.environ.get("DRAMACHAIN_SAME_SCENE_THR") or 0.6)
except (TypeError, ValueError):
    _SAME_SCENE_THR = 0.6

# Qwen3-Omni 自建推理服务（POST /inference）：用于判定各帧/图属于哪个场景。
# 未配置时各分组调用方直接走评测 VLM / DINOv3 回退。
_QWEN_OMNI_URL = (os.environ.get("DRAMACHAIN_QWEN_OMNI_URL") or "").rstrip("/")

# VideoPhy-2-AutoEval（7B mPLUG-Owl-video，判生成视频物理常识 PC 1~5）接入配置。
# mPLUG-Owl-video 硬依赖 transformers==4.28.x，与主环境的 transformers 版本不兼容，
# 故【不在本进程内 import】，而是本地【独立 venv + 子进程】跑官方 inference.py（零网络）：
#   DRAMACHAIN_VIDEOPHY_PY   : 独立 venv 的 python（装了 transformers==4.28.1 + mplug-owl-video）
#   DRAMACHAIN_VIDEOPHY_REPO : VIDEOPHY2 目录（含 inference.py / template.py）
#   DRAMACHAIN_VIDEOPHY_CKPT : videophy_2_auto 权重目录
# 可选 DRAMACHAIN_VIDEOPHY_URL：若改用远端 HTTP 服务则填其地址（本地三项优先）。
# 【自动发现】未显式设 env 时，若本地默认安装（agents/models/videophy 下，download 到位）存在，
# 则直接采用，无需额外设置环境变量。三项都拿不到 → 视为不可用，V-D3 自动降级 VLM（见 routing.videophy）。
_VP_LOCAL = os.path.join(_MODELS, "videophy")
_VP_DEFAULTS = {
    "DRAMACHAIN_VIDEOPHY_PY": os.path.join(_VP_LOCAL, ".venv", "bin", "python"),
    "DRAMACHAIN_VIDEOPHY_REPO": os.path.join(_VP_LOCAL, "videophy", "VIDEOPHY2"),
    "DRAMACHAIN_VIDEOPHY_CKPT": os.path.join(_VP_LOCAL, "videophy_2_auto"),
}


def _vp_conf(key: str) -> str:
    """取 VideoPhy 配置：显式 env 优先；否则回退本地默认安装（仅当该路径确实存在）。"""
    v = os.environ.get(key)
    if v:
        return v
    default = _VP_DEFAULTS.get(key, "")
    return default if default and os.path.exists(default) else ""


_VIDEOPHY_PY = _vp_conf("DRAMACHAIN_VIDEOPHY_PY")
_VIDEOPHY_REPO = _vp_conf("DRAMACHAIN_VIDEOPHY_REPO")
_VIDEOPHY_CKPT = _vp_conf("DRAMACHAIN_VIDEOPHY_CKPT")
_VIDEOPHY_URL = (os.environ.get("DRAMACHAIN_VIDEOPHY_URL") or "").rstrip("/")


def _videophy_cuda() -> str:
    """VideoPhy 子进程固定到哪张卡：DRAMACHAIN_VIDEOPHY_CUDA 优先；否则默认【最后一张物理卡】
    （避开主评测常用的前几张，减少抢显存）。查不到卡数则留空=继承父进程可见卡。"""
    v = os.environ.get("DRAMACHAIN_VIDEOPHY_CUDA")
    if v:
        return v
    try:
        import subprocess
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=10)
        n = sum(1 for ln in out.stdout.splitlines() if ln.strip().startswith("GPU "))
        if n > 0:
            return str(n - 1)                                 # 末卡绝对序号
    except Exception:
        pass
    return ""


def _img_to_data_uri(x) -> str:
    """把图（路径 / BGR ndarray）编码为 jpeg data URI，供 Qwen3-Omni image 字段。"""
    import base64
    import cv2
    rgb = _to_rgb_np(x)
    ok, buf = cv2.imencode(".jpg", rgb[:, :, ::-1])          # RGB→BGR 供 cv2 编码
    if not ok:
        raise RuntimeError("图像 jpeg 编码失败")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def _videophy_pc_local(video_path: str, timeout: float) -> Dict[str, Any]:
    """本地【独立 venv + 子进程】跑官方 inference.py 判物理常识 PC（零网络）。

    写临时 CSV(videopath[,caption]) → 调 DRAMACHAIN_VIDEOPHY_PY 跑 inference.py --task pc
    → 读输出 CSV 的 score 列。失败/无输出 → 抛异常（上层降级 VLM）。
    """
    import csv
    import subprocess
    import tempfile

    if not os.path.isfile(video_path):
        raise RuntimeError(f"VideoPhy 本地推理需本地视频文件，但不存在：{video_path}")
    infer_py = os.path.join(_VIDEOPHY_REPO, "inference.py")
    if not os.path.isfile(infer_py):
        raise RuntimeError(f"未找到 VideoPhy inference.py：{infer_py}")
    d = tempfile.mkdtemp(prefix="videophy_")
    in_csv, out_csv = os.path.join(d, "in.csv"), os.path.join(d, "out.csv")
    with open(in_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["videopath", "caption"])
        w.writerow([os.path.abspath(video_path), ""])
    cmd = [_VIDEOPHY_PY, infer_py, "--input_csv", in_csv,
           "--checkpoint", _VIDEOPHY_CKPT, "--output_csv", out_csv, "--task", "pc"]
    env = dict(os.environ)
    cuda_dev = _videophy_cuda()                              # 默认末卡；DRAMACHAIN_VIDEOPHY_CUDA 可覆盖
    if cuda_dev:
        env["CUDA_VISIBLE_DEVICES"] = cuda_dev
    r = subprocess.run(cmd, cwd=_VIDEOPHY_REPO, capture_output=True,
                       text=True, timeout=timeout, env=env)
    if r.returncode != 0 or not os.path.isfile(out_csv):
        raise RuntimeError(f"VideoPhy inference 失败(rc={r.returncode})：{(r.stderr or '')[-500:]}")
    with open(out_csv, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows or rows[0].get("score") in (None, ""):
        raise RuntimeError(f"VideoPhy 输出无 score：{rows[:1]}")
    return {"pc": round(float(rows[0]["score"]), 3), "source": "videophy2-autoeval(local)"}


def _videophy_pc_http(video: str, timeout: float) -> Dict[str, Any]:
    """（可选）远端 HTTP 服务模式：POST {_VIDEOPHY_URL}/inference。

    请求 {"video": <url|data_uri>, "task": "pc"} → 返回 {"score": <1~5>}（兼容 pc/pc_score）。
    """
    import requests

    payload = {"req_id": "dramachain-videophy", "video": video, "task": "pc"}
    r = requests.post(f"{_VIDEOPHY_URL}/inference", json=payload,
                      headers={"Content-Type": "application/json"}, timeout=timeout)
    r.raise_for_status()
    d = r.json() or {}
    score = d.get("score")
    if score is None:
        score = d.get("pc", d.get("pc_score"))
    if score is None:
        raise RuntimeError(f"VideoPhy-2 服务返回缺少分数字段：{d}")
    return {"pc": round(float(score), 3), "source": "videophy2-autoeval(http)"}


def videophy_pc(video_path: Optional[str] = None, video_uri: str = "",
                timeout: float = 600.0) -> Dict[str, Any]:
    """判视频「物理常识」(PC) 分（1~5，越高越符合物理）。

    优先本地【独立 venv + 子进程】（配好 DRAMACHAIN_VIDEOPHY_PY/REPO/CKPT 且有本地视频）；
    否则回退远端 HTTP 服务（DRAMACHAIN_VIDEOPHY_URL）。两者皆未配置/失败 → 抛异常（降级 VLM）。
    """
    if _VIDEOPHY_PY and _VIDEOPHY_REPO and _VIDEOPHY_CKPT and video_path:
        return _videophy_pc_local(video_path, timeout)
    if _VIDEOPHY_URL:
        return _videophy_pc_http(video_uri or video_path or "", timeout)
    raise RuntimeError("VideoPhy-2 未配置：请设 DRAMACHAIN_VIDEOPHY_PY/REPO/CKPT（本地子进程）"
                       "或 DRAMACHAIN_VIDEOPHY_URL（远端服务）")


def _threshold_groups(embs, thr: float) -> List[List[int]]:
    """并查集：把两两余弦 ≥ thr 的帧连成同一场景组（Qwen 不可用时的回退分组）。"""
    n = len(embs)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i in range(n):
        for j in range(i + 1, n):
            if _cos(embs[i], embs[j]) >= thr:
                parent[find(i)] = find(j)
    buckets: Dict[int, List[int]] = {}
    for i in range(n):
        buckets.setdefault(find(i), []).append(i)
    return list(buckets.values())


def _cluster_avg(embs, thr: float) -> List[List[int]]:
    """平均连接（average-link）凝聚聚类：**仅当两簇成员间的平均余弦 ≥ thr 才合并**。

    对比 `_threshold_groups`（单链并查集）：单链只要 A~B、B~C 各自过阈值就把 A、C 也并进同簇
    （传递链化），在“同款戏服的不同人”上极易把不同角色塌成一簇（identity false-merge 主因）。
    平均连接要求新成员与整簇“整体像”，显著抑制链化误并。用 scipy 层次聚类（cosine 距离 + 平均连接
    + 距离阈值 1-thr 剪枝）；scipy 缺失时回退 O(n³) 朴素平均连接。返回 [[idx,...], ...]。
    """
    import numpy as np
    n = len(embs)
    if n == 0:
        return []
    if n == 1:
        return [[0]]
    X = np.asarray(embs, dtype=float)
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
    try:
        from scipy.cluster.hierarchy import fcluster, linkage
        from scipy.spatial.distance import pdist
        d = pdist(X, metric="cosine")                        # 1 - cos
        Z = linkage(d, method="average")
        labels = fcluster(Z, t=max(1e-6, 1.0 - thr), criterion="distance")
        buckets: Dict[int, List[int]] = {}
        for i, l in enumerate(labels):
            buckets.setdefault(int(l), []).append(i)
        return list(buckets.values())
    except Exception:                                        # 无 scipy：朴素平均连接
        S = X @ X.T
        clusters = [[i] for i in range(n)]
        while len(clusters) > 1:
            best, bi, bj = -1.0, -1, -1
            for a in range(len(clusters)):
                for b in range(a + 1, len(clusters)):
                    m = float(S[np.ix_(clusters[a], clusters[b])].mean())
                    if m > best:
                        best, bi, bj = m, a, b
            if best < thr:
                break
            clusters[bi].extend(clusters[bj])
            del clusters[bj]
        return clusters


def _scene_prompt(n: int, per_shot: bool = False) -> str:
    """场景分组的统一提问文本（Qwen / VLM 回退共用，保证判定口径一致）。

    per_shot=True：每张图代表【一个分镜】（跨镜按 shot 粒度分组，图更少、边界更明确）；
    per_shot=False：每张图是一帧（单镜内逐帧分组）。
    """
    if per_shot:
        return (f"这是按顺序取自同一集短剧的 {n} 个分镜画面（第 1 张=第 1 个分镜，……，"
                f"第 {n} 张=第 {n} 个分镜，每张代表一个分镜）。请判断各分镜分别属于哪个场景："
                "同一地点/背景/环境视为同一场景（即使机位/景别/光线不同，只要还是同一地点就算同场景）；"
                "镜头切到不同环境即为不同场景。"
                "只输出 JSON，不要多余文字，格式：{\"groups\": [[1,2],[3]]}"
                "（用 1 起始的分镜序号分组，每个分镜必须且只能属于一个组）。")
    return (f"这是按顺序给出的 {n} 张画面（第 1 张到第 {n} 张）。请判断它们分别属于哪个场景："
            "同一地点/背景/环境视为同一场景，镜头切到不同环境即为不同场景。"
            "只输出 JSON，不要多余文字，格式：{\"groups\": [[1,2],[3]]}"
            "（用 1 起始的画面序号分组，每张画面必须且只能属于一个组）。")


def _parse_scene_groups(text: str, n: int) -> List[List[int]]:
    """解析场景分组文本 → 0-based 分组；漏分的画面各自单独成组保证覆盖。空则抛异常。"""
    import json as _json
    import re as _re
    m = _re.search(r"\{.*\}", text or "", _re.S)
    obj = _json.loads(m.group(0)) if m else {}
    groups: List[List[int]] = []
    for g in (obj.get("groups") or []):
        idxs = sorted({int(i) - 1 for i in g if str(i).lstrip("-").isdigit() and 1 <= int(i) <= n})
        if idxs:
            groups.append(idxs)
    seen = {i for g in groups for i in g}
    for i in range(n):
        if i not in seen:
            groups.append([i])
    if not groups:
        raise RuntimeError(f"场景分组解析为空：{(text or '')[:120]}")
    return groups


def _qwen_scene_groups(images: List[Any], timeout: float = 120.0,
                       per_shot: bool = False) -> List[List[int]]:
    """用 Qwen3-Omni 判定各帧/图属于哪个场景（同一地点/背景/环境=同一场景）。

    per_shot=True：每张图代表一个分镜（跨镜按 shot 粒度分组）。
    返回 0-based 分组列表（如 [[0,1],[2]]，每项恰属一组）。调用/解析失败 → 抛异常（上层回退）。
    """
    import requests
    content: List[Dict[str, Any]] = [{"type": "image", "image": _img_to_data_uri(x)}
                                     for x in images]
    content.append({"type": "text", "text": _scene_prompt(len(images), per_shot=per_shot)})
    payload = {"req_id": "dramachain-scene-group",
               "messages": [{"role": "user", "content": content}],
               "sampling": {"temperature": 0.0, "top_p": 0.95, "top_k": 20, "max_tokens": 1024}}
    r = requests.post(f"{_QWEN_OMNI_URL}/inference", json=payload,
                      headers={"Content-Type": "application/json"}, timeout=timeout)
    r.raise_for_status()
    return _parse_scene_groups(((r.json() or {}).get("text") or "").strip(), len(images))


def _vlm_scene_groups(marker: str, images: List[Any],
                      per_shot: bool = False) -> List[List[int]]:
    """用评测所用的 VLM（如视频默认 Gemini，marker 由上层传入）判定场景分组。

    per_shot=True：每张图代表一个分镜（跨镜按 shot 粒度分组）。
    经 dramachain.llm.gateway 调用：把各帧编码为 data URI 内联送模型。因在取证工作线程内执行
    （无运行中的事件循环），用独立 asyncio 事件循环 + 新 httpx 客户端发起，避免跨循环。
    调用/解析失败 → 抛异常（上层回退）。
    """
    import asyncio
    import json as _json

    import httpx
    from dramachain.llm import gateway as bridge
    call, adapter, config, _ = bridge.get_call_handles(marker)
    prepare = bridge.get_prepare_question()
    data_uris = [_img_to_data_uri(x) for x in images]
    q = {"question": _scene_prompt(len(images), per_shot=per_shot),
         "media_urls": _json.dumps(data_uris, ensure_ascii=False),
         "system_prompt": "你是短剧评测的场景分组助手，只依据随附画面客观判定同/异场景，严格输出 JSON。"}

    async def _run() -> str:
        async with httpx.AsyncClient(timeout=config.get("timeout", 600)) as client:
            qq = await prepare(client, config, q)
            result = await call(client, adapter, config, qq)
            return getattr(result, "response", "") or ""

    return _parse_scene_groups(asyncio.run(_run()), len(images))


# ---------------------------------------- 跨镜说话人分组（V-E1 音色：只在同角色间比声纹）
def _speaker_prompt(n: int) -> str:
    """按"出镜/说话主要人物是否同一人"分组的提问（Qwen / VLM 回退共用，口径一致）。"""
    return (f"这是按顺序取自同一集短剧 {n} 个分镜的画面（第 1 张到第 {n} 张，每张来自一个分镜）。"
            "请按【画面中出镜/说话的主要人物是不是同一个人】分组：综合五官、发型、体型、服饰、"
            "气质判断，同一角色出现在多个分镜就归入同一组，不同角色分到不同组。"
            "只输出 JSON，不要多余文字，格式：{\"groups\": [[1,2],[3]]}"
            "（用 1 起始的画面序号分组，每张画面必须且只能属于一个组）。")


def _qwen_speaker_groups(images: List[Any], timeout: float = 120.0) -> List[List[int]]:
    """用 Qwen3-Omni 判定各分镜代表帧的主要人物分组（同一角色=同组）。失败 → 抛异常（上层回退）。"""
    import requests
    content: List[Dict[str, Any]] = [{"type": "image", "image": _img_to_data_uri(x)}
                                     for x in images]
    content.append({"type": "text", "text": _speaker_prompt(len(images))})
    payload = {"req_id": "dramachain-speaker-group",
               "messages": [{"role": "user", "content": content}],
               "sampling": {"temperature": 0.0, "top_p": 0.95, "top_k": 20, "max_tokens": 1024}}
    r = requests.post(f"{_QWEN_OMNI_URL}/inference", json=payload,
                      headers={"Content-Type": "application/json"}, timeout=timeout)
    r.raise_for_status()
    return _parse_scene_groups(((r.json() or {}).get("text") or "").strip(), len(images))


def _vlm_speaker_groups(marker: str, images: List[Any]) -> List[List[int]]:
    """用评测 VLM（视频默认 Gemini，marker 由上层传入）按主要人物分组。失败 → 抛异常（上层回退）。"""
    import asyncio
    import json as _json

    import httpx
    from dramachain.llm import gateway as bridge
    call, adapter, config, _ = bridge.get_call_handles(marker)
    prepare = bridge.get_prepare_question()
    data_uris = [_img_to_data_uri(x) for x in images]
    q = {"question": _speaker_prompt(len(images)),
         "media_urls": _json.dumps(data_uris, ensure_ascii=False),
         "system_prompt": "你是短剧评测的说话人分组助手，只依据随附画面客观判定同/异人物，严格输出 JSON。"}

    async def _run() -> str:
        async with httpx.AsyncClient(timeout=config.get("timeout", 600)) as client:
            qq = await prepare(client, config, q)
            result = await call(client, adapter, config, qq)
            return getattr(result, "response", "") or ""

    return _parse_scene_groups(asyncio.run(_run()), len(images))


# ---------------------------------------- 人物裁剪分组（identity 主路径的 VLM/Qwen 仲裁）
def _crop_prompt(n: int) -> str:
    """按"是否同一角色"给【人物裁剪图】分组的提问（Qwen / VLM 回退共用，口径一致）。"""
    return (f"下面是从同一集短剧里裁出的 {n} 张【人物裁剪图】（每张只含一个人，第 1 张到第 {n} 张）。"
            "请按【是不是同一个角色/同一个人】分组：综合五官、发型、体型、服饰、气质判断。"
            "特别注意：① 穿同款/相似衣服的不同人要分到不同组（别只看衣服）；"
            "② 同一个人换了衣服、换了角度/景别、光线不同，也要归为同一组。"
            "只输出 JSON，不要多余文字，格式：{\"groups\": [[1,2],[3]]}"
            "（用 1 起始的序号分组，每张裁剪必须且只能属于一个组）。")


def _qwen_crop_groups(images: List[Any], timeout: float = 120.0) -> List[List[int]]:
    """用 Qwen3-Omni 按同一角色给人物裁剪分组。失败 → 抛异常（上层回退）。"""
    import requests
    content: List[Dict[str, Any]] = [{"type": "image", "image": _img_to_data_uri(x)}
                                     for x in images]
    content.append({"type": "text", "text": _crop_prompt(len(images))})
    payload = {"req_id": "dramachain-crop-group",
               "messages": [{"role": "user", "content": content}],
               "sampling": {"temperature": 0.0, "top_p": 0.95, "top_k": 20, "max_tokens": 1024}}
    r = requests.post(f"{_QWEN_OMNI_URL}/inference", json=payload,
                      headers={"Content-Type": "application/json"}, timeout=timeout)
    r.raise_for_status()
    return _parse_scene_groups(((r.json() or {}).get("text") or "").strip(), len(images))


def _vlm_crop_groups(marker: str, images: List[Any]) -> List[List[int]]:
    """用评测 VLM 按同一角色给人物裁剪分组。失败 → 抛异常（上层回退）。"""
    import asyncio
    import json as _json

    import httpx
    from dramachain.llm import gateway as bridge
    call, adapter, config, _ = bridge.get_call_handles(marker)
    prepare = bridge.get_prepare_question()
    data_uris = [_img_to_data_uri(x) for x in images]
    q = {"question": _crop_prompt(len(images)),
         "media_urls": _json.dumps(data_uris, ensure_ascii=False),
         "system_prompt": "你是短剧评测的人物身份分组助手，只依据随附人物裁剪客观判定同/异角色，严格输出 JSON。"}

    async def _run() -> str:
        async with httpx.AsyncClient(timeout=config.get("timeout", 600)) as client:
            qq = await prepare(client, config, q)
            result = await call(client, adapter, config, qq)
            return getattr(result, "response", "") or ""

    return _parse_scene_groups(asyncio.run(_run()), len(images))


def _group_crops(crop_imgs: List[Any], vlm_marker: Optional[str] = None
                 ) -> Tuple[Optional[List[List[int]]], Optional[str]]:
    """人物裁剪身份分组级联：Qwen3-Omni → 评测 VLM。两者皆失败 → (None, None)（上层用嵌入聚类兜底）。"""
    if _QWEN_OMNI_URL:
        try:
            return _qwen_crop_groups(crop_imgs), "qwen3-omni"
        except Exception:
            pass
    if vlm_marker:
        try:
            return _vlm_crop_groups(vlm_marker, crop_imgs), f"vlm({vlm_marker})"
        except Exception:
            pass
    return None, None


# ---------------------------------------- 统一分组级联（供 scene/identity/style 复用）
def _group_frames(images: List[Any], kind: str,
                  vlm_marker: Optional[str] = None,
                  dino_embs=None, per_shot: bool = False) -> Tuple[List[List[int]], str]:
    """把帧/图按 kind 分组，返回 (0-based 分组, 来源标签)。

    kind='scene' 按同场景（同地点/背景）分组；kind='person' 按同角色（同一个人）分组。
    per_shot=True（仅 scene）：每张 images 代表一个分镜，提问按分镜口径。
    级联：优先 Qwen3-Omni → 回退评测 VLM(vlm_marker) → 最终兜底 DINO 整图余弦阈值聚类。
    目的：一致性只在【同场景/同角色】组内比较，避免把不同场景/不同人物两两相比误判为不一致。
    """
    if kind == "scene":
        q_fn = lambda imgs: _qwen_scene_groups(imgs, per_shot=per_shot)
        v_fn = lambda m, imgs: _vlm_scene_groups(m, imgs, per_shot=per_shot)
    else:
        q_fn = _qwen_speaker_groups
        v_fn = _vlm_speaker_groups
    groups: Optional[List[List[int]]] = None
    src: Optional[str] = None
    if _QWEN_OMNI_URL:
        try:
            groups = q_fn(images)
            src = "qwen3-omni"
        except Exception:
            groups = None
    if groups is None and vlm_marker:
        try:
            groups = v_fn(vlm_marker, images)
            src = f"vlm({vlm_marker})"
        except Exception:
            groups = None
    if groups is None:
        embs = dino_embs if dino_embs is not None else _dino_embed(images)
        groups = _threshold_groups(embs, _SAME_SCENE_THR)
        src = f"dino-thr{_SAME_SCENE_THR}"
    return groups, src


def _shot_rep_frames(images: List[Any], shot_ids: List[Any],
                     cap: int = _MAX_SHOTS) -> Tuple[List[Any], List[Any]]:
    """跨镜一致性挑帧：每个分镜取【中间帧】作代表（覆盖所有 shot），返回 (代表帧, 对齐 shot_ids)。

    分镜数超过 cap 时按顺序均匀抽取 cap 个分镜（保证首尾与整体覆盖），避免图过多超模型上限。
    """
    order: List[Any] = []
    by_shot: Dict[Any, List[int]] = {}
    for i, sid in enumerate(shot_ids):
        if sid is None:
            continue
        by_shot.setdefault(sid, []).append(i)
        if sid not in order:
            order.append(sid)
    if cap and len(order) > cap:
        picked = [order[round(k * (len(order) - 1) / (cap - 1))] for k in range(cap)]
        seen: set = set()
        order = [s for s in picked if not (s in seen or seen.add(s))]
    rep_imgs: List[Any] = []
    rep_sids: List[Any] = []
    for sid in order:
        idxs = by_shot[sid]
        mid = idxs[len(idxs) // 2]
        rep_imgs.append(images[mid])
        rep_sids.append(sid)
    return rep_imgs, rep_sids


def _frames_for_consistency(images: List[Any], shot_ids: Optional[List[Any]],
                            what: str) -> Tuple[List[Any], Optional[List[Any]]]:
    """为 scene/style 一致性选取参与比较的帧，返回 (帧, 对齐 shot_ids 或 None)。

    跨镜（shot_ids 与帧对齐且含 ≥2 个分镜）→ 每 shot 取 1 张代表帧（覆盖【所有】分镜，最多
    _MAX_SHOTS 个），随附对齐的 shot_ids 供 per-shot 分组；
    否则（单镜/无 shot 信息）→ 退回帧级截断（≤_MAX_FRAMES），shot_ids=None 走帧粒度。

    动机：若统一走 _need 只截【前 _MAX_FRAMES 帧】，跨镜时只能覆盖前几个分镜，且帧数与
    shot_ids 长度不一致会使 per-shot 分组无法触发。
    """
    if not images:
        raise ValueError(f"{what}: 未提供可用帧/图像")
    if (shot_ids and len(shot_ids) == len(images)
            and len({s for s in shot_ids if s is not None}) >= 2):
        return _shot_rep_frames(images, shot_ids)
    return _need(images, what), None


def _scene_groups_for(images: List[Any], vlm_marker: Optional[str] = None,
                      shot_ids: Optional[List[Any]] = None) -> Tuple[List[List[int]], str]:
    """场景分组统一入口（scene/style 共用），返回 (帧级 0-based 分组, 来源标签)。

    跨镜（shot_ids 含 ≥2 个不同分镜）时按 **shot 粒度** 分组：每个分镜取【中间帧】做代表交
    VLM 分组（图更少、边界更明确），再把每个分镜的【全部帧】展开归入其所属场景组——这样同一
    分镜的多帧一定在同一场景组，避免帧级分组把同一 shot 拆散。否则（单镜/无 shot 信息）按
    原帧粒度分组。
    """
    if shot_ids and len(images) == len(shot_ids):
        order: List[Any] = []
        by_shot: Dict[Any, List[int]] = {}
        for i, sid in enumerate(shot_ids):
            if sid is None:
                continue
            by_shot.setdefault(sid, []).append(i)
            if sid not in order:
                order.append(sid)
        if len(order) >= 2:                                   # 至少两个分镜才按 shot 粒度分组
            reps = [(sid, by_shot[sid][len(by_shot[sid]) // 2]) for sid in order]   # 每 shot 中间帧
            rep_imgs = [images[i] for (_, i) in reps]
            shot_groups, src = _group_frames(rep_imgs, "scene", vlm_marker, per_shot=True)
            pos_shot = [sid for (sid, _) in reps]             # 代表帧位置 → 分镜 id
            frame_groups: List[List[int]] = []
            for g in shot_groups:
                shots_in = {pos_shot[p] for p in g if 0 <= p < len(pos_shot)}
                idxs = sorted(i for i, sid in enumerate(shot_ids) if sid in shots_in)
                if idxs:
                    frame_groups.append(idxs)
            # 覆盖兜底：漏掉的帧各自单独成组，保证每帧恰属一组
            seen = {i for g in frame_groups for i in g}
            for i in range(len(images)):
                if i not in seen:
                    frame_groups.append([i])
            return frame_groups, f"{src}·per-shot({len(order)}shot)"
    return _group_frames(images, "scene", vlm_marker)


def _cut_shots_for(cut_shots: Optional[List[int]], sids: Optional[List[Any]],
                   n_imgs: int) -> Optional[List[Optional[int]]]:
    """把整片抽帧的镜头段号对齐到本次实际参与比较的帧；不适用 → None（不做镜头内/外拆分）。

    两种不适用：① 跨镜样本（sids 非空）已按分镜取代表帧，边界由 shot_ids 表达，无需再按硬切拆；
    ② 整条只有一个镜头段——此时"镜头内一致度"就等于合并后的那个数，拆了只是重复。
    """
    if sids is not None or not cut_shots or len(cut_shots) < n_imgs:
        return None
    cs: List[Optional[int]] = list(cut_shots[:n_imgs])
    return cs if len({s for s in cs if s is not None}) >= 2 else None


def _group_pairs_indexed(embs, groups: List[List[int]]) -> List[Tuple[int, int, float]]:
    """同组内的帧对 → [(下标a, 下标b, 余弦)]，供按镜头段二次拆分。"""
    out: List[Tuple[int, int, float]] = []
    for g in groups:
        for a in range(len(g)):
            for b in range(a + 1, len(g)):
                out.append((g[a], g[b], _cos(embs[g[a]], embs[g[b]])))
    return out


def _shot_split(pairs: List[Tuple[int, int, float]], shot_of: List[Optional[int]],
                prefix: str, pair_kind: str = "") -> Dict[str, Any]:
    """把已成对的相似度按【同镜头段内 / 跨镜头段】拆成两组分别报。

    动机：单条视频内部常有多个镜头段，而场景分组认不出机位变化，跨机位帧对会被并进"同一场景"
    当成本该一样的帧比对。换机位本就会拉低风格/场景/身份相似度，切镜多的模型因此被系统性扣分，
    而这部分低相似度里有多少是真漂移、多少只是换了机位，混在一个数里分不出来。

    拆开后判官能直接看到：镜头内一致度低=同一机位里画风/背景真的飘了（真问题）；只有跨镜头
    一致度低=换机位带来的正常差异（不该按缺陷扣）。合并后的总指标照常报，这里只附加两个分量。
    """
    within = [v for a, b, v in pairs
              if shot_of[a] is not None and shot_of[a] == shot_of[b]]
    cross = [v for a, b, v in pairs
             if shot_of[a] is None or shot_of[b] is None or shot_of[a] != shot_of[b]]
    k = f"n_{pair_kind}_" if pair_kind else "n_"              # 同一工具报多组对时用于区分计数
    res: Dict[str, Any] = {f"{k}within_shot_pairs": len(within),
                           f"{k}cross_shot_pairs": len(cross)}
    for name, vals in ((f"{prefix}_within_shot", within), (f"{prefix}_cross_shot", cross)):
        res[f"{name}_mean"] = round(float(sum(vals) / len(vals)), 4) if vals else None
        res[f"{name}_min"] = round(float(min(vals)), 4) if vals else None
    return res


def _seq_grab(cap, idxs):
    """顺序解码取目标帧下标 → {frame_index: bgr}。

    不用 cap.set(CAP_PROP_POS_FRAMES) 跳帧——对稀疏关键帧编码（如部分生成视频片段）跳帧不可靠，
    会反复返回同一关键帧（表现为「反复抽同一帧」）。grab() 逐帧推进、命中目标才 retrieve()。
    """
    import cv2  # noqa: F401
    want = set(int(i) for i in idxs)
    maxi = max(want) if want else -1
    got = {}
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


def _shot_repr_frame(video_path: str, n_probe: int = 5):
    """挑一条分镜里"最能代表说话人"的帧：多点抽帧取人脸最大的一帧；无脸则取中间帧。"""
    import cv2
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total <= 0:
        cap.release()
        return None
    idxs = [int(total * (k + 1) / (n_probe + 1)) for k in range(n_probe)]
    try:
        app = _get("face_app", _face_app)
    except Exception:
        app = None
    got = _seq_grab(cap, idxs)                                # 顺序解码，规避跳帧不可靠
    cap.release()
    best, best_area, mid = None, -1.0, None
    for k, fi in enumerate(idxs):
        bgr = got.get(fi)
        if bgr is None:
            continue
        if k == n_probe // 2:
            mid = bgr
        if app is not None:
            faces = app.get(bgr)
            if faces:
                a = max((f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]) for f in faces)
                if a > best_area:
                    best_area, best = a, bgr
    return best if best is not None else mid


def style(images: List[Any], refs: Optional[List[Any]] = None,
          vlm_marker: Optional[str] = None,
          shot_ids: Optional[List[Any]] = None,
          cut_shots: Optional[List[int]] = None) -> Dict[str, Any]:
    """CSD ViT-L 风格一致：**仅在同一场景（同背景/环境）的帧/图对之间**比较风格再均分。

    动机：风格一致性应衡量「同一场景内画风是否稳定」，而正常的场景切换（背景/环境改变）
    本就会带来画面差异，不应被当作风格漂移。故先用 **Qwen3-Omni** 判定各帧/图属于哪个
    场景；Qwen 不可用（如超图片数上限）时回退到评测所用的 **VLM（视频默认 Gemini，由
    vlm_marker 指定）** 分组；两者都不可用才回退 DINOv3 背景余弦阈值作最终兜底。只对同场景
    组内的帧对计算 CSD 风格余弦并均分。若各帧分属不同场景（无同场景可比对），则风格一致性
    不跨场景比较，置空交 VLM。CSD 模型/推理失败 → 抛异常。

    cut_shots（与 images 对齐的镜头段号，来自 cut_detect 硬切时刻）：另按【同机位内 / 跨机位】
    把同场景帧对拆开分别报，见 _shot_split。场景分组认不出机位变化，切镜多的片子会被系统性
    记成"风格漂移"；拆开后判官才能只对同机位内的漂移问责。
    """
    import numpy as np
    imgs, sids = _frames_for_consistency(images, shot_ids, "style")
    embs = _csd_embed(imgs)                                   # CSD 风格嵌入
    n = len(embs)
    res: Dict[str, Any] = {"available": True, "source": "csd-vitl", "n_frames": n}
    if n >= 2:
        # 场景分组：跨镜先降到每 shot 一张代表帧（覆盖所有 shot），再按 shot 粒度交 VLM 分组；
        # 单镜按帧粒度。级联优先 Qwen3-Omni → 回退评测 VLM(如 Gemini) → 最终兜底 DINOv3 阈值。
        groups, grp_src = _scene_groups_for(imgs, vlm_marker, sids)
        pairs = _group_pairs_indexed(embs, groups)            # 仅同场景组内帧对计入风格一致
        same = [v for _, _, v in pairs]
        res["scene_group_source"] = grp_src
        res["scene_groups"] = [[i + 1 for i in g] for g in groups]  # 1-based 展示
        res["n_scenes"] = len(groups)
        res["n_same_scene_pairs"] = len(same)
        cs = _cut_shots_for(cut_shots, sids, n)
        if cs is not None:
            res["n_cut_shots"] = len({s for s in cs if s is not None})
            res.update(_shot_split(pairs, cs, "style_consistency"))
        if same:
            res["style_consistency_mean"] = round(float(np.mean(same)), 4)
            res["style_consistency_min"] = round(float(min(same)), 4)
        else:
            res["style_consistency_mean"] = None
            res["style_consistency_min"] = None
            res["note"] = ("各画面分属不同场景，无同场景可比帧对：风格一致性不作跨场景比较，"
                           "交 VLM 结合画面判定")
    else:
        res["style_consistency_mean"] = None
        res["style_consistency_min"] = None
        res["note"] = "仅单帧/单图，无跨帧风格一致可比"
    if refs:
        r = _csd_embed(refs[:4])
        res["style_ref_sim"] = round(
            float(np.mean([max(_cos(e, rr) for rr in r) for e in embs])), 4)
    return res


# ============================================================ 7b) DINOv3 场景/背景一致
def scene(images: List[Any], refs: Optional[List[Any]] = None,
          vlm_marker: Optional[str] = None,
          shot_ids: Optional[List[Any]] = None,
          cut_shots: Optional[List[int]] = None) -> Dict[str, Any]:
    """场景/背景一致：**先按同一场景分组，只在同场景帧对间**比 DreamSim 感知相似度。

    服务 V-C2 场景道具一致 / MV-C2 场景跨shot一致 / I-D3 / MI-D3。
    一致性度量用 **DreamSim**（面向人类感知相似度微调的 ViT，比裸 DINO 余弦更贴近人眼对
    "同一场景内背景/道具/色调是否一致"的判断）：scene_consistency=同场景帧对的 DreamSim
    相似度（cos=1-DreamSim 距离，越高越一致）。
    分组仍级联 Qwen3-Omni → 评测 VLM(vlm_marker) → DINO 阈值（仅回退），保证一致性只在
    【同地点/背景/环境】组内计算，正常换场景不计入。
    与 identity 的区别：identity 关注主体身份；scene 关注整幅画面（背景布局/陈设/色调）。
    模型/推理失败 → 抛异常（不回退直方图）。

    cut_shots（与 images 对齐的镜头段号，来自 cut_detect 硬切时刻）：另按【同机位内 / 跨机位】
    把同场景帧对拆开分别报，见 _shot_split。同一场景里换机位（正反打、推近）背景构图本就会变，
    混进一个数会把"切镜多"直接读成"场景不一致"。
    """
    import numpy as np
    imgs, sids = _frames_for_consistency(images, shot_ids, "scene")
    embs = _dreamsim_embed(imgs)                             # DreamSim 感知嵌入（cos=1-DreamSim 距离）
    n = len(embs)
    res: Dict[str, Any] = {"available": True,
                           "source": f"dreamsim-{_DREAMSIM_TYPE}(scene)", "n_frames": n}
    if n >= 2:
        # 分组：跨镜先降到每 shot 一张代表帧（覆盖所有 shot），再按 shot 粒度交 VLM 分组；
        # 单镜按帧粒度。VLM 优先、DINO 阈值仅回退。
        groups, grp_src = _scene_groups_for(imgs, vlm_marker, sids)
        pairs = _group_pairs_indexed(embs, groups)
        vals = [v for _, _, v in pairs]
        mean = round(float(np.mean(vals)), 4) if vals else None
        mn = round(float(min(vals)), 4) if vals else None
        npair = len(vals)
        res["scene_group_source"] = grp_src
        res["scene_groups"] = [[i + 1 for i in g] for g in groups]  # 1-based 展示
        res["n_scenes"] = len(groups)
        res["n_same_scene_pairs"] = npair
        cs = _cut_shots_for(cut_shots, sids, n)
        if cs is not None:
            res["n_cut_shots"] = len({s for s in cs if s is not None})
            res.update(_shot_split(pairs, cs, "scene_consistency"))
        res["scene_consistency_mean"] = mean
        res["scene_consistency_pairwise_min"] = mn
        if npair == 0:
            res["note"] = ("各帧分属不同场景，无同场景可比帧对：场景一致性不作跨场景比较，"
                           "交 VLM 结合画面判定")
        else:
            res["note"] = "仅同场景组内整图 DreamSim 感知相似度；低=同一场景内背景/道具/色调突变"
    else:
        res["scene_consistency_mean"] = None
        res["scene_consistency_pairwise_min"] = None
        res["note"] = "仅单帧/单图，无跨帧场景一致可比"
    if refs:
        ref_embs = _dreamsim_embed(refs[:4])
        res["scene_ref_sim"] = round(
            float(np.mean([max(_cos(e, r) for r in ref_embs) for e in embs])), 4)
    return res


# ============================================================ 2b) YOLO26-pose 人体结构合理性
# COCO-17 左右对称关键点对（用于检测明显缺肢/畸形/左右错位）
_SYM_PAIRS = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)]


def body_structure(images: List[Any], conf: float = 0.35) -> Dict[str, Any]:
    """YOLO26n-pose 人体结构合理性：统计每人可见关键点数 / 对称肢体缺失 / 关键点越界，
    给出结构异常率（服务 I-E1 人体结构合理性）。

    仅报客观信号（关键点缺失/不对称/离群），最终“是否畸形”的语义判断交 VLM；模型/推理失败 → 抛。
    """
    import numpy as np
    m = _get("yolo_pose", _yolo_pose)
    imgs = [_to_rgb_np(x) for x in _need(images, "body_structure")]
    res = m.predict(imgs, conf=conf, verbose=False, device=_yolo_device())
    n_persons, kp_completeness, asym_scores, oob = [], [], [], []
    for r, img in zip(res, imgs):
        h, w = img.shape[:2]
        kp = getattr(r, "keypoints", None)
        if kp is None or kp.xy is None or len(kp.xy) == 0:
            n_persons.append(0); continue
        people = kp.xy.tolist()
        n_persons.append(len(people))
        for person in people:
            if len(person) < 17:
                continue
            vis = [1 for (x, y) in person if (x > 0 and y > 0)]
            kp_completeness.append(len(vis) / 17.0)
            # 左右对称肢体一存一缺 → 结构可疑
            miss_pair = 0
            for a, b in _SYM_PAIRS:
                va = person[a][0] > 0 and person[a][1] > 0
                vb = person[b][0] > 0 and person[b][1] > 0
                if va != vb:
                    miss_pair += 1
            asym_scores.append(miss_pair / len(_SYM_PAIRS))
            # 关键点跑出画面边界（明显离群）
            n_oob = sum(1 for (x, y) in person
                        if (x < -5 or y < -5 or x > w + 5 or y > h + 5))
            oob.append(n_oob)
    def _mean(xs): return round(float(np.mean(xs)), 4) if xs else None
    # 结构异常率：低完整度 / 高不对称 / 有越界任一即计为异常人次
    anomalies = 0
    for i in range(len(kp_completeness)):
        c = kp_completeness[i]
        a = asym_scores[i] if i < len(asym_scores) else 0
        o = oob[i] if i < len(oob) else 0
        if c < 0.5 or a > 0.4 or o > 0:
            anomalies += 1
    n_bodies = len(kp_completeness)
    return {
        "available": True, "source": f"{_yolo_src('pose')}(structure)",
        "n_persons_median": int(np.median(n_persons)) if n_persons else 0,
        "kp_completeness_mean": _mean(kp_completeness),
        "limb_asymmetry_mean": _mean(asym_scores),
        "kp_out_of_bounds_mean": _mean(oob),
        "structure_anomaly_ratio": round(anomalies / n_bodies, 3) if n_bodies else None,
        "n_bodies": n_bodies, "n_frames": len(imgs),
        "note": "关键点缺失/左右不对称/越界比例；高=可能缺肢/畸形/结构错乱（终判交VLM）",
    }


# ============================================================ 1c) YOLO26 主体框构图/砍头
# COCO-17：头部关键点(鼻/眼/耳) 与 肩部关键点（用于科学判定“砍头”）
_HEAD_KP = (0, 1, 2, 3, 4)
_SHOULDER_KP = (5, 6)


def framing(images: List[Any], conf: float = 0.25, edge_frac: float = 0.02) -> Dict[str, Any]:
    """人物构图/砍头检测（服务 V-F1 构图）。

    砍头判据用**姿态关键点**（更科学）：主体肩部在画面内、但头部关键点(鼻/眼/耳)全部缺失
    → 判为砍头；而非仅凭 bbox 顶边贴边（站姿全身像天然顶到上边框，纯贴边会大量误报）。
    另给出主体框任一侧贴边比例（通用裁切信号）与主体面积占比（判主体是否突出）。
    用 YOLO-pose 一次拿到人物框 + 关键点；conf 默认放低到 0.25 以减少漏检。无关键点时回退
    bbox 顶边贴边判砍头。检不到人 → 指标置空、交 VLM。模型/推理失败 → 抛。
    """
    import numpy as np
    m = _get("yolo_pose", _yolo_pose)
    imgs = [_to_rgb_np(x) for x in _need(images, "framing")]
    res = m.predict(imgs, conf=conf, verbose=False, device=_yolo_device())
    head_cut, touch_any, area_fracs, n_person_frames = 0, 0, [], 0
    for r, img in zip(res, imgs):
        h, w = img.shape[:2]
        et, eb, el, er = h * edge_frac, h * (1 - edge_frac), w * edge_frac, w * (1 - edge_frac)
        boxes = r.boxes.xyxy.tolist() if (r.boxes is not None and len(r.boxes)) else []
        if not boxes:
            continue
        # 主体 = 最大人物框；取同索引的关键点（ultralytics boxes 与 keypoints 按检测序对齐）
        idx = max(range(len(boxes)),
                  key=lambda i: (boxes[i][2] - boxes[i][0]) * (boxes[i][3] - boxes[i][1]))
        x1, y1, x2, y2 = boxes[idx]
        n_person_frames += 1
        area_fracs.append(((x2 - x1) * (y2 - y1)) / (w * h))
        if (y1 <= et) or (y2 >= eb) or (x1 <= el) or (x2 >= er):
            touch_any += 1
        # 砍头：肩在、头部关键点全缺（关键点缺则回退 bbox 顶边贴边）
        kp = getattr(r, "keypoints", None)
        person_kp = kp.xy[idx].tolist() if (kp is not None and kp.xy is not None
                                            and len(kp.xy) > idx) else None
        if person_kp and len(person_kp) >= 17:
            shoulder_in = any(person_kp[j][0] > 0 and person_kp[j][1] > 0 for j in _SHOULDER_KP)
            head_in = any(person_kp[j][0] > 0 and person_kp[j][1] > 0 for j in _HEAD_KP)
            if shoulder_in and not head_in:
                head_cut += 1
        elif y1 <= et:                                       # 无关键点 → 回退 bbox 顶边贴边
            head_cut += 1
    def _mean(xs): return round(float(np.mean(xs)), 4) if xs else None
    return {
        "available": True, "source": f"{_yolo_src('pose')}(framing)",
        "n_person_frames": n_person_frames,
        "subject_edge_touch_ratio": round(touch_any / n_person_frames, 3) if n_person_frames else None,
        "subject_top_cut_ratio": round(head_cut / n_person_frames, 3) if n_person_frames else None,
        "subject_area_frac_mean": _mean(area_fracs),
        "n_frames": len(imgs),
        "note": "砍头=肩在头缺(姿态关键点判，非纯贴边)；edge_touch=主体框任一侧贴边(疑似裁切)；"
                "area 过小=主体不突出（终判交VLM）",
    }


# ============================================================ 2c) ACP-Var 反贴图（姿态多样性 vs 参考图）
def _pose_norm_kpts(r, idx: int, box):
    """取第 idx 个人的 COCO-17 关键点，按其人物框中心/框高做平移+尺度归一化。
    返回 (norm[17,2], vis[17] bool)；无有效关键点返回 (None, None)。"""
    import numpy as np
    kp = getattr(r, "keypoints", None)
    if kp is None or kp.xy is None or len(kp.xy) <= idx:
        return None, None
    xy = np.asarray(kp.xy[idx].tolist(), dtype=float)          # [17,2]
    if xy.shape[0] < 17:
        return None, None
    vis = (xy[:, 0] > 0) & (xy[:, 1] > 0)
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    s = max(1.0, float(y2 - y1))                               # 框高做尺度 → 平移+尺度不变
    norm = xy.astype(float).copy()
    norm[:, 0] = (xy[:, 0] - cx) / s
    norm[:, 1] = (xy[:, 1] - cy) / s
    return norm, vis


def _pose_sim(a, av, b, bv, sigma: float = 0.15):
    """两组归一化关键点的 OKS 式相似度 [0,1]：仅比双方都可见的点，
    sim = mean_i exp(-d_i^2 / (2σ^2))。公共可见点 <4 视为不可靠 → None。"""
    import numpy as np
    both = av & bv
    if int(both.sum()) < 4:
        return None
    d2 = np.sum((a[both] - b[both]) ** 2, axis=1)
    return float(np.mean(np.exp(-d2 / (2.0 * sigma * sigma))))


def acp_var(gen_images: List[Any], refs: List[Any], conf: float = 0.3) -> Dict[str, Any]:
    """ACP-Var（MuSS 反贴图，近似 DWPose→复用 YOLO-pose）：
    生成主体姿态相对参考图主体姿态的多样性
        acp_var = 1 − mean_t max_r Sim_pose(P(ref_r), P(gen_t))
    越高 = 姿态随剧情变化、越不像贴图；越低(≈0) = 姿态几乎不变、疑似“2D 贴纸”复制粘贴。
    需参考图与生成帧都能检到人体姿态；否则 available=False，交 VLM/其它信号裁定。
    """
    import numpy as np
    m = _get("yolo_pose", _yolo_pose)
    ref = [_to_rgb_np(x) for x in (refs or [])]
    if not ref:
        return {"available": False, "source": "acp-var(yolo-pose)",
                "reason": "无参考图，ACP-Var 不适用"}
    gen = [_to_rgb_np(x) for x in _need(gen_images, "acp_var")]

    def _poses(imgs):
        out = []
        if not imgs:
            return out
        res = m.predict(imgs, conf=conf, verbose=False, device=_yolo_device())
        for r in res:
            boxes = r.boxes.xyxy.tolist() if (r.boxes is not None and len(r.boxes)) else []
            if not boxes:
                out.append((None, None)); continue
            idx = max(range(len(boxes)),
                      key=lambda i: (boxes[i][2] - boxes[i][0]) * (boxes[i][3] - boxes[i][1]))
            out.append(_pose_norm_kpts(r, idx, boxes[idx]))
        return out

    ref_poses = [(a, v) for (a, v) in _poses(ref) if a is not None]
    gen_poses = [(a, v) for (a, v) in _poses(gen) if a is not None]
    if not ref_poses or not gen_poses:
        return {"available": False, "source": "acp-var(yolo-pose)",
                "reason": "参考图或生成帧未检到可用人体姿态，ACP-Var 不适用"}
    sims = []
    for (ga, gv) in gen_poses:
        cand = [s for s in (_pose_sim(ra, rv, ga, gv) for (ra, rv) in ref_poses) if s is not None]
        if cand:
            sims.append(max(cand))                            # 取与最相近参考图的相似度
    if not sims:
        return {"available": False, "source": "acp-var(yolo-pose)",
                "reason": "公共可见关键点不足，ACP-Var 不可靠，交 VLM"}
    sim_mean = float(np.mean(sims))
    return {"available": True, "source": f"{_yolo_src('pose')}(acp-var)",
            "acp_var": round(1.0 - sim_mean, 4),
            "acp_pose_sim_mean": round(sim_mean, 4),
            "n_pose_frames": len(sims), "n_ref_poses": len(ref_poses),
            "note": "ACP-Var=1−主体姿态与参考图平均相似度：越高越非贴图；"
                    "≈0 提示姿态几乎不变(疑似2D贴纸/复制粘贴)。单独低值需结合 VLM 判人景融合，不据此单独定论"}


# ============================================================ 3b) 帧图遵循 SSIM + DINO
def _looks_like_grid(img_rgb, rows: int, cols: int, ratio: float = 0.6, band: float = 0.1) -> bool:
    """判断一张图是否为 rows×cols 宫格：在每条内部分隔线附近的中缝带里，
    存在明显比整体更「平坦」的接缝（列/行梯度显著更低）→ 判为宫格。
    用于混合参考图中只挑出分镜宫格图（人物/场景设定卡无中缝、不会被拆）。"""
    import numpy as np
    import cv2
    if rows * cols <= 1:
        return False
    g = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    h, w = g.shape[:2]

    def _seam_ok(grad, n, length):
        if n <= 1:
            return True
        med = float(np.median(grad)) or 1e-6
        bw = max(1, int(length * band))
        for i in range(1, n):
            c = int(round(length * i / n))
            lo, hi = max(1, c - bw), min(length - 1, c + bw)
            if hi <= lo or float(np.min(grad[lo:hi])) >= ratio * med:
                return False
        return True

    col_grad = np.abs(np.diff(g, axis=1)).mean(axis=0)          # 竖直接缝：逐列水平梯度
    row_grad = np.abs(np.diff(g, axis=0)).mean(axis=1)          # 水平接缝：逐行竖直梯度
    return _seam_ok(col_grad, cols, w - 1) and _seam_ok(row_grad, rows, h - 1)


def _grid_split(img_rgb, rows: int, cols: int, band: float = 0.1, trim: float = 0.02):
    """把一张图按 rows×cols 切成子格：在中缝带内取最平坦列/行为分隔线（去装订缝），
    每格再各边裁 trim 比例，返回子格图像列表（RGB np）。"""
    import numpy as np
    import cv2
    h, w = img_rgb.shape[:2]
    g = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    col_grad = np.abs(np.diff(g, axis=1)).mean(axis=0)
    row_grad = np.abs(np.diff(g, axis=0)).mean(axis=1)

    def _cuts(n, length, grad):
        pos = [0]
        bw = max(1, int(length * band))
        for i in range(1, n):
            c = int(round(length * i / n))
            lo, hi = max(1, c - bw), min(length - 1, c + bw)
            pos.append(lo + int(np.argmin(grad[lo:hi])) if hi > lo else c)
        pos.append(length)
        return pos

    xs, ys = _cuts(cols, w, col_grad), _cuts(rows, h, row_grad)
    cells = []
    for r in range(rows):
        for c in range(cols):
            y1, y2, x1, x2 = ys[r], ys[r + 1], xs[c], xs[c + 1]
            py, px = int((y2 - y1) * trim), int((x2 - x1) * trim)
            cell = img_rgb[y1 + py:y2 - py, x1 + px:x2 - px]
            if cell.size:
                cells.append(cell)
    return cells


def frame_follow(gen_frames: List[Any], ref_frames: List[Any],
                 ref_grid: Optional[Tuple[int, int]] = None) -> Dict[str, Any]:
    """生成帧 vs 给定参考帧（首尾帧/分镜图）的复现度：SSIM（结构）+ DINO（语义）。

    服务 V-B3 帧图遵循。对每张参考图取生成帧中的最佳匹配（SSIM 与 DINO 各自取 max）。
    ref_grid=(rows,cols) 时（如 grid2v 宫格图 (2,2)）：逐张参考图判断是否为该布局宫格，
    是则拆成子格、每格作独立参考帧（避免拿整张拼图比单帧导致系统性压低）；人物/场景设定卡
    无中缝、不会被拆。缺参考图 → available=False（交 VLM）；模型/推理失败 → 抛。
    """
    import numpy as np
    if not ref_frames:
        return {"available": False, "reason": "无参考帧/分镜图，帧图遵循交 VLM 判"}
    gens = _need(gen_frames, "frame_follow")
    n_grids_split = 0
    if ref_grid and ref_grid[0] * ref_grid[1] > 1:
        rows, cols = ref_grid
        expanded = []
        for x in ref_frames:
            xr = _to_rgb_np(x)
            if _looks_like_grid(xr, rows, cols):
                expanded.extend(_grid_split(xr, rows, cols)); n_grids_split += 1
            else:
                expanded.append(xr)
        refs = expanded[:8]
    else:
        refs = ref_frames[:4]
    # SSIM（灰度、统一尺寸）
    try:
        from skimage.metrics import structural_similarity as _ssim
        _has_ssim = True
    except Exception:
        _has_ssim = False
    import cv2

    def _gray(x, size=256):
        g = cv2.cvtColor(_to_rgb_np(x), cv2.COLOR_RGB2GRAY)
        return cv2.resize(g, (size, size))
    ssim_best = None
    if _has_ssim:
        gg = [_gray(x) for x in gens]
        ssim_vals = []
        for r in refs:
            gr = _gray(r)
            ssim_vals.append(max(_ssim(gr, g) for g in gg))
        ssim_best = round(float(np.mean(ssim_vals)), 4)
    # DINO 语义相似（缺 DINOv3 时这部分缺失，只报 SSIM）
    dino_best = None
    if _dino_available():
        gen_embs = _dino_embed(gens)
        ref_embs = _dino_embed(refs)
        dino_best = round(
            float(np.mean([max(_cos(r, g) for g in gen_embs) for r in ref_embs])), 4)
    elif not _has_ssim:
        raise FileNotFoundError(_DINO_MISSING)
    return {
        "available": True,
        "source": "+".join(x for x in ("ssim" if _has_ssim else "",
                                       _DINO_SRC if dino_best is not None else "") if x),
        "ssim_to_ref_mean": ssim_best,
        "dino_to_ref_mean": dino_best,
        "n_gen_frames": len(gens), "n_ref_frames": len(refs),
        "n_grids_split": n_grids_split,
        "note": ("每张参考帧取生成帧最佳匹配；高=忠实复现给定帧图，低=偏离参考"
                 + ("；宫格图已拆格逐格比对" if n_grids_split else "")),
    }


# ============================================================ 8) DNSMOS 语音质量（onnx）
_DNSMOS_FS = 16000
_DNSMOS_LEN = 9.01


def _dnsmos_sess():
    import onnxruntime as ort
    p = os.path.join(_MODELS, "dnsmos", "sig_bak_ovr.onnx")
    return ort.InferenceSession(p, providers=_ort_providers())


def _dnsmos_poly(sig, bak, ovr):
    import numpy as np
    p_sig = np.poly1d([-0.08397278, 1.22083953, 0.0052439])
    p_bak = np.poly1d([-0.13166888, 1.60915514, -0.39604546])
    p_ovr = np.poly1d([-0.06766283, 1.11546468, 0.04602535])
    return float(p_sig(sig)), float(p_bak(bak)), float(p_ovr(ovr))


def speech_quality(path: str) -> Dict[str, Any]:
    """DNSMOS P.835（sig_bak_ovr.onnx）→ SIG/BAK/OVR MOS（1–5）。无音轨/模型错误 → 抛异常。"""
    import numpy as np
    sess = _get("dnsmos", _dnsmos_sess)
    wav = _load_audio_16k_mono(path)                         # 无音轨会抛
    if len(wav) < _DNSMOS_FS:
        raise ValueError("speech_quality: 音频过短(<1s)")
    need = int(_DNSMOS_LEN * _DNSMOS_FS)
    while len(wav) < need:
        wav = np.concatenate([wav, wav])
    n_hops = int(np.floor(len(wav) / _DNSMOS_FS) - _DNSMOS_LEN) + 1
    iname = sess.get_inputs()[0].name
    sigs, baks, ovrs = [], [], []
    for i in range(max(1, n_hops)):
        seg = wav[int(i * _DNSMOS_FS): int(i * _DNSMOS_FS) + need].astype("float32")
        if len(seg) < need:
            break
        o = sess.run(None, {iname: seg[np.newaxis, :]})[0][0]
        s, b, v = _dnsmos_poly(o[0], o[1], o[2])
        sigs.append(s); baks.append(b); ovrs.append(v)
    if not ovrs:
        raise ValueError("speech_quality: 无有效分析窗")
    return {"available": True, "source": "dnsmos-p835",
            "sig_mos": round(float(np.mean(sigs)), 3),
            "bak_mos": round(float(np.mean(baks)), 3),
            "ovr_mos": round(float(np.mean(ovrs)), 3), "n_windows": len(ovrs)}


# ============================================================ 9) Resemblyzer 声纹
def _voice_encoder():
    repo = os.path.join(_MODELS, "resemblyzer", "Resemblyzer")
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from resemblyzer import VoiceEncoder
    w = os.path.join(repo, "resemblyzer", "pretrained.pt")
    return VoiceEncoder(device=_torch_device() if _use_cuda() else "cpu", verbose=False, weights_fpath=w)


def voiceprint(path: str, n_seg: int = 4) -> Dict[str, Any]:
    """Resemblyzer 声纹：分 n_seg 段求 speaker embedding → 段间一致性（音色稳定）。

    音轨过短/有效段不足/模型错误 → 抛异常（不做兜底）。
    """
    import numpy as np
    enc = _get("voice_encoder", _voice_encoder)
    wav = _load_audio_16k_mono(path)
    if len(wav) < _DNSMOS_FS * 2:
        raise ValueError("voiceprint: 音轨过短(<2s)")
    seg_len = len(wav) // n_seg
    embs = [enc.embed_utterance(wav[i * seg_len:(i + 1) * seg_len].astype("float32"))
            for i in range(n_seg) if (seg_len >= _DNSMOS_FS)]
    if len(embs) < 2:
        raise ValueError("voiceprint: 有效语音段不足")
    cos = [_cos(embs[i], embs[j]) for i in range(len(embs)) for j in range(i + 1, len(embs))]
    # 自参考音色（NAVA Timbre 的无外部参考代理）：以首段为音色锚，后续各段 vs 首段余弦
    to_first = [_cos(embs[0], embs[k]) for k in range(1, len(embs))]
    return {"available": True, "source": "resemblyzer",
            "speaker_consistency_mean": round(float(np.mean(cos)), 4),
            "speaker_consistency_min": round(float(min(cos)), 4),
            "timbre_sim_to_first_mean": round(float(np.mean(to_first)), 4),
            "timbre_sim_to_first_min": round(float(min(to_first)), 4),
            "n_segments": len(embs),
            "note": "段间说话人 embedding 余弦；低=音色漂移/换人。"
                    "timbre_sim_to_first=后段 vs 首段音色（自参考 NAVA Timbre 代理），低=音色偏离开场"}


def voiceprint_cross(paths: List[str], marker: Optional[str] = None) -> Dict[str, Any]:
    """跨镜/跨集声纹（同角色）：先用 VLM 按说话人分组，仅在【同一角色】的分镜间比声纹再取平均。

    用途：V-E1/MV-E1 判「同角色音色跨镜/跨集是否漂移换音（忽男忽女/换配音）」。
    流程：① 每条分镜取整轨 speaker embedding + 一张代表帧（人脸最大帧）；② 用 Qwen3-Omni／
    评测 VLM(marker) 按"出镜主要人物是否同一人"给各分镜分组；③ 只在同角色组（≥2 镜）内两两算
    声纹余弦，每个角色得一致性，再跨角色取平均——从而不把"不同角色说话"误判为音色漂移。
    VLM 分组不可用则回退为全体两两比较（粗信号，note 标注）。有效音轨分镜 <2、或无任何同角色
    跨镜可比 → available=False（正常数据，非模型错误）。
    """
    import numpy as np
    enc = _get("voice_encoder", _voice_encoder)
    embs, frames = [], []
    for p in paths or []:
        if not p or not os.path.isfile(p):
            continue
        try:
            wav = _load_audio_16k_mono(p)                     # 无音轨会抛，跨镜场景下逐条容错跳过
        except Exception:
            continue
        if len(wav) < _DNSMOS_FS:                             # <1s 语音信息不足，跳过
            continue
        embs.append(enc.embed_utterance(wav.astype("float32")))
        try:
            frames.append(_shot_repr_frame(p))
        except Exception:
            frames.append(None)
    if len(embs) < 2:
        return {"available": False, "source": "resemblyzer",
                "n_shots": len(embs),
                "reason": f"有效音轨分镜不足({len(embs)}<2)，跨镜音色不适用"}

    # VLM 按说话人分组：Qwen3-Omni → 评测 VLM(marker) → 都不可用则回退全体一组（朴素两两）
    groups, grouped = None, False
    if all(f is not None for f in frames):
        for fn in (((lambda: _qwen_speaker_groups(frames)) if _QWEN_OMNI_URL else None),
                   ((lambda: _vlm_speaker_groups(marker, frames)) if marker else None)):
            if fn is None:
                continue
            try:
                groups = fn()
                grouped = True
                break
            except Exception:
                continue
    if not grouped or not groups:
        groups = [list(range(len(embs)))]

    group_means, within_min, to_first_means, to_first_min = [], [], [], []
    for g in groups:
        if len(g) < 2:
            continue
        gc = [_cos(embs[g[i]], embs[g[j]])
              for i in range(len(g)) for j in range(i + 1, len(g))]
        group_means.append(float(np.mean(gc)))
        within_min.append(min(gc))
        # 自参考音色：组内首现分镜为音色锚，其余分镜 vs 首现（NAVA Timbre 无外部参考代理）
        tf = [_cos(embs[g[0]], embs[g[k]]) for k in range(1, len(g))]
        to_first_means.append(float(np.mean(tf)))
        to_first_min.append(min(tf))
    src = "resemblyzer" + ("+vlm_spk" if grouped else "")
    if not group_means:
        return {"available": False, "source": src, "n_shots": len(embs),
                "n_speaker_groups": len(groups), "speaker_grouped": grouped,
                "reason": "各分镜说话人各不相同（无同一角色跨镜可比），跨镜音色一致性不适用"}
    return {"available": True, "source": src,
            "cross_shot_speaker_consistency_mean": round(float(np.mean(group_means)), 4),
            "cross_shot_speaker_consistency_min": round(float(min(within_min)), 4),
            "cross_shot_timbre_to_first_mean": round(float(np.mean(to_first_means)), 4),
            "cross_shot_timbre_to_first_min": round(float(min(to_first_min)), 4),
            "n_shots": len(embs), "n_speaker_groups": len(groups),
            "n_multi_shot_speakers": len(group_means), "speaker_grouped": grouped,
            "note": ("已用 VLM 按同一角色分组，仅同角色分镜间比声纹并跨角色均分；低=同角色跨镜音色漂移/换音。"
                     "timbre_to_first=各分镜 vs 该角色首现分镜音色（自参考 NAVA Timbre 代理）"
                     if grouped else
                     "VLM 分组不可用，回退全体分镜两两比较（不同角色也会拉低，粗信号）")}


# ============================================================ 10) SyncNet 唇音对齐
def _syncnet_instance():
    repo = os.path.join(_MODELS, "syncnet", "syncnet_python")
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from SyncNetInstance import SyncNetInstance
    model_path = os.path.join(_MODELS, "syncnet", "syncnet_v2.model")
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"缺少 SyncNet 权重: {model_path}")
    s = SyncNetInstance(device=_torch_device() if _use_cuda() else "cpu")
    s.loadParameters(model_path)
    return s


# SyncNet 人脸轨稳定化参数（可由 env 覆盖）：SyncNet 网络定死 25fps（5 帧/0.2s 窗 + 每帧 4 MFCC），
# 提高抽帧密度无益且会破坏音画对齐；准确度关键在【人脸轨是否稳定、是否跨镜/换人】——故不是加密切帧，
# 而是把逐帧检测连成一条平滑单轨、断在镜头切换/换人处、并把音频截到与该轨相同的时间窗。
_SYNC_MAX_GAP = int(os.environ.get("DRAMACHAIN_SYNC_MAX_GAP") or 12)        # 轨内允许的最大检测缺口(帧@25fps≈0.48s)，超过=断轨
_SYNC_JUMP_FRAC = float(os.environ.get("DRAMACHAIN_SYNC_JUMP_FRAC") or 0.6)  # 人脸中心跳变 >此×人脸边长 → 换人/换镜，断轨
_SYNC_SMOOTH_WIN = int(os.environ.get("DRAMACHAIN_SYNC_SMOOTH_WIN") or 7)    # bbox 轨时间平滑窗(奇数)，消抖
_SYNC_MIN_TRACK = int(os.environ.get("DRAMACHAIN_SYNC_MIN_TRACK") or 25)     # 最短有效连续轨(帧@25fps=1s)


def _sync_smooth1d(arr, win: int):
    """对 1D 序列做中值+移动平均平滑（消除逐帧检测抖动）；win<3 或序列过短则原样返回。"""
    import numpy as np
    a = np.asarray(arr, dtype=float)
    if win < 3 or len(a) < 3:
        return a
    win = min(win, len(a))
    if win % 2 == 0:
        win -= 1
    if win < 3:
        return a
    pad = win // 2
    ext = np.pad(a, pad, mode="edge")
    med = np.array([np.median(ext[i:i + win]) for i in range(len(a))])
    ext2 = np.pad(med, pad, mode="edge")
    return np.array([ext2[i:i + win].mean() for i in range(len(a))])


def _syncnet_face_crop_video(video_path: str, out_dir: str, size: int = 224,
                             fps: int = 25, crop_scale: float = 0.4) -> Dict[str, Any]:
    """从原视频用 InsightFace 检人脸 → 连成【平滑单轨】→ 裁 224×224@25fps 人脸轨 + 同时间窗音轨。

    相比逐帧独立裁剪，这里：① 逐 25fps 槽位检最大脸，记录中心/边长；② 按「检测缺口过大 / 人脸
    中心跳变过大」把序列切成多条轨（镜头切换/换人处自然断开），取【检测帧最多的最长单轨】；
    ③ 对该轨 bbox 时间插值补缺口 + 中值/均值平滑，得到稳定不抖的裁剪框；④ 音频只截取该轨对应的
    时间窗 [t0,t1]，与人脸视频同长——避免「整片一条轨跨镜 + 全片音轨」导致的音画错位与抖动误判。

    SyncNet FC 层期望 224×224 人脸；无稳定人脸轨 → available=False（正常数据，非模型错误）。
    """
    import cv2
    import numpy as np
    app = _get("face_app", _face_app)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"syncnet: 无法打开视频 {video_path!r}")
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0) or float(fps)
    step = max(src_fps / float(fps), 1e-6)                    # 源帧→25fps 槽位抽帧步长

    # —— Pass 1：按 25fps 槽位逐帧检最大脸，记录 (源帧号, 中心cx,cy, 人脸边长side) ——
    slots: List[Dict[str, Any]] = []                          # 每个 25fps 输出槽位一条
    idx, written = 0, 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        if idx >= int(round(written * step)):
            det = None
            faces = app.get(bgr)
            if faces:
                faces.sort(key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
                           reverse=True)
                x1, y1, x2, y2 = faces[0].bbox.astype(float)
                det = ((x1 + x2) / 2.0, (y1 + y2) / 2.0, float(max(x2 - x1, y2 - y1)))
            slots.append({"src_idx": idx, "det": det})
            written += 1
        idx += 1
    cap.release()
    det_idx = [i for i, s in enumerate(slots) if s["det"] is not None]
    if len(det_idx) < _SYNC_MIN_TRACK:
        return {"available": False, "n_face_frames": len(det_idx),
                "reason": f"检出人脸的帧不足({len(det_idx)}<{_SYNC_MIN_TRACK})，无法做唇音对齐"}

    # —— 分轨：相邻检测帧的缺口过大 或 人脸中心跳变过大(换人/换镜) → 断成新轨 ——
    tracks: List[List[int]] = []
    cur = [det_idx[0]]
    for prev, i in zip(det_idx, det_idx[1:]):
        (px, py, pside) = slots[prev]["det"]
        (cx, cy, _side) = slots[i]["det"]
        jump = ((cx - px) ** 2 + (cy - py) ** 2) ** 0.5
        if (i - prev) > _SYNC_MAX_GAP or jump > _SYNC_JUMP_FRAC * max(pside, 1.0):
            tracks.append(cur)
            cur = [i]
        else:
            cur.append(i)
    tracks.append(cur)
    best = max(tracks, key=len)                               # 检测帧最多的单轨
    if len(best) < _SYNC_MIN_TRACK:
        return {"available": False, "n_face_frames": len(best),
                "reason": f"最长连续人脸轨过短({len(best)}<{_SYNC_MIN_TRACK}帧，多为跨镜/换人打断)，无法做唇音对齐"}
    a, b = best[0], best[-1]                                  # 该轨覆盖的 25fps 槽位区间(含缺口)

    # —— 该轨内 bbox 时间插值补缺口 + 平滑，得到稳定裁剪框 ——
    xs = [i for i in best]
    grid = np.arange(a, b + 1)
    cxs = _sync_smooth1d(np.interp(grid, xs, [slots[i]["det"][0] for i in xs]), _SYNC_SMOOTH_WIN)
    cys = _sync_smooth1d(np.interp(grid, xs, [slots[i]["det"][1] for i in xs]), _SYNC_SMOOTH_WIN)
    sides = _sync_smooth1d(np.interp(grid, xs, [slots[i]["det"][2] for i in xs]), _SYNC_SMOOTH_WIN)
    target = {slots[a + k]["src_idx"]: k for k in range(b - a + 1)}   # 源帧号 → 轨内序号

    # —— Pass 2：顺序重读源视频，对该轨槽位用平滑框裁剪写帧 ——
    frames_dir = os.path.join(out_dir, "face_frames")
    os.makedirs(frames_dir, exist_ok=True)
    cap2 = cv2.VideoCapture(video_path)
    idx, wrote = 0, 0
    while True:
        ok, bgr = cap2.read()
        if not ok:
            break
        k = target.get(idx)
        if k is not None:
            side = sides[k] * (1.0 + crop_scale)
            cx, cy = cxs[k], cys[k]
            x1c = int(max(0, cx - side / 2)); y1c = int(max(0, cy - side / 2))
            x2c = int(min(bgr.shape[1], cx + side / 2)); y2c = int(min(bgr.shape[0], cy + side / 2))
            crop = bgr[y1c:y2c, x1c:x2c]
            if crop.size > 0:
                crop = cv2.resize(crop, (size, size), interpolation=cv2.INTER_LINEAR)
                cv2.imwrite(os.path.join(frames_dir, f"{wrote:06d}.jpg"), crop)
            wrote += 1
        idx += 1
    cap2.release()
    if wrote < _SYNC_MIN_TRACK:
        return {"available": False, "n_face_frames": wrote,
                "reason": f"有效人脸帧不足({wrote}<{_SYNC_MIN_TRACK})，无法做唇音对齐"}

    # —— 音频只截取该轨对应时间窗 [t0,t1]，与人脸视频同长（关键：音画对齐到同一片段）——
    t0 = a / float(fps)
    dur = wrote / float(fps)
    face_vid = os.path.join(out_dir, "face_noaudio.avi")
    audio_wav = os.path.join(out_dir, "audio.wav")
    face_avi = os.path.join(out_dir, "face_av.avi")
    ff = _ffmpeg_bin()
    # 帧序列 → 无音视频（用 mpeg4：不依赖 ffmpeg 是否编译了 libx264）
    subprocess.run(
        [ff, "-y", "-loglevel", "error", "-framerate", str(fps),
         "-i", os.path.join(frames_dir, "%06d.jpg"),
         "-c:v", "mpeg4", "-q:v", "5", face_vid],
        check=True)
    # 原视频截 [t0, t0+dur] 抽 16k 单声道（-ss/-t 放在 -i 后=精确定位到人脸轨时间窗）
    subprocess.run(
        [ff, "-y", "-loglevel", "error", "-i", video_path,
         "-ss", f"{t0:.3f}", "-t", f"{dur:.3f}",
         "-ac", "1", "-vn", "-acodec", "pcm_s16le", "-ar", "16000", audio_wav],
        check=True)
    # 合成含音频的 avi（SyncNet evaluate 会再抽帧/音频）
    subprocess.run(
        [ff, "-y", "-loglevel", "error", "-i", face_vid, "-i", audio_wav,
         "-c:v", "copy", "-c:a", "pcm_s16le", "-shortest", face_avi],
        check=True)
    return {"available": True, "face_video": face_avi, "n_face_frames": wrote,
            "n_tracks": len(tracks), "track_window_sec": round(dur, 2),
            "n_det_frames": len(det_idx)}


def syncnet(video_path: str, vshift: int = 15, batch_size: int = 4) -> Dict[str, Any]:
    """SyncNet v2 唇音对齐：InsightFace 裁人脸轨 → evaluate 得 AV offset + confidence。

    无人脸 → available=False；ffmpeg/模型/推理异常 → 抛异常。
    """
    import shutil
    import types
    if not video_path or not os.path.isfile(video_path):
        raise ValueError(f"syncnet: 无效视频路径 {video_path!r}")
    _ensure_ffmpeg_on_path()          # vendored SyncNetInstance 内部用裸 'ffmpeg'，确保其在 PATH
    s = _get("syncnet", _syncnet_instance)
    tmp_base = tempfile.mkdtemp(prefix="syncnet_")
    try:
        crop = _syncnet_face_crop_video(video_path, tmp_base)
        if not crop.get("available"):
            return {"available": False, "source": "syncnet_v2+insightface",
                    "n_face_frames": crop.get("n_face_frames", 0),
                    "reason": crop.get("reason", "无人脸")}
        opt = types.SimpleNamespace(
            tmp_dir=tmp_base, reference="clip", vshift=vshift, batch_size=batch_size,
        )
        offset, conf, dists = s.evaluate(opt, crop["face_video"])
        off = int(offset.item() if hasattr(offset, "item") else offset)
        cf = float(conf.item() if hasattr(conf, "item") else conf)
        return {
            "available": True, "source": "syncnet_v2+insightface",
            "sync_c": round(cf, 4),                 # Sync-C：唇音同步置信，越高越同步
            "sync_d": round(float(dists.min()), 4),  # Sync-D：唇音最小特征距离，越低越同步
            "av_offset_frames": off,
            "vshift": vshift,
            "n_face_frames": crop["n_face_frames"],
            "n_tracks": crop.get("n_tracks"),                 # 全片切出的人脸轨数(镜头切换/换人处断轨)
            "track_window_sec": crop.get("track_window_sec"),  # 实际评测的最长单轨时长(音画同窗)
            "n_det_frames": crop.get("n_det_frames"),         # 全片检出人脸的帧数(25fps 槽位计)
            "note": "在【检测帧最多的最长连续人脸单轨】上评测(已消抖+音画同时间窗)；"
                    "Sync-C 高 / Sync-D 低 且 av_offset_frames≈0 → 唇音同步良好。"
                    "注：SyncNet 定死 25fps，已按 25fps 抽帧对齐，无需(也不应)加密切帧。",
        }
    finally:
        shutil.rmtree(tmp_base, ignore_errors=True)


# ============================================================ 接口测试可视化：帧上叠加工具检测结果
def viz_annotate(tool: str, images: List[Any], max_items: Optional[int] = None,
                 groups: Optional[List[List[int]]] = None) -> List[Any]:
    """在帧/图上叠加该工具的检测结果，返回 BGR ndarray 列表，供「接口测试」可视化。

    复用已加载的模型单例（YOLO 检测/姿态、InsightFace），仅画框/点，不改判分逻辑；与评测取证
    解耦。非检测类工具或叠加失败一律回退为原帧（best-effort，绝不抛错影响工具结果）。
    groups（可选，0-based，覆盖传入 images）：scene/style 类工具的实际场景分组，用于同组同色
    边框与判分一致；未提供时回退按整图 DINO 阈值就地分组。
    """
    import cv2
    import numpy as np
    rgbs = [_to_rgb_np(x) for x in (images or [])[:max_items]]
    frames = [np.ascontiguousarray(r[:, :, ::-1]) for r in rgbs]     # BGR 供 cv2 绘制/编码
    if not frames:
        return frames
    GREEN, ORANGE, CYAN = (80, 220, 80), (0, 165, 255), (230, 200, 80)

    # 线宽/字号随分辨率自适应：viz 在原分辨率(常 720p/1080p)上作画，随后会被缩到 ~预览宽，
    # 固定细线缩放后几乎不可见，故按画面宽放大，使缩放后仍有 ~3px 线宽、清晰字号。
    def _lw(img):
        return max(3, round(img.shape[1] / 160))

    def _cr(img):
        return max(3, round(img.shape[1] / 200))

    def _label(img, text, x, y, color):
        # 注意：cv2 的 Hershey 字体不支持中文，标签一律用 ASCII；深色底 + 自适应字号提升可读性。
        fw = img.shape[1]
        fs = max(0.6, fw / 900.0)
        tk = max(1, round(fw / 640))
        x, y = int(x), max(int(y), int(24 * fs))
        (tw, th), bl = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, tk)
        x = max(0, min(x, img.shape[1] - tw - 4))
        cv2.rectangle(img, (x, y - th - bl - 4), (x + tw + 4, y), (25, 25, 25), -1)
        cv2.putText(img, text, (x + 2, y - bl - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, color, tk, cv2.LINE_AA)

    RED = (60, 60, 235)
    try:
        if tool == "sam_count":
            m = _get("yolo_det", _yolo_det)
            res = m.predict(rgbs, conf=0.35, verbose=False, device=_yolo_device())
            names = m.names
            for img, r in zip(frames, res):
                if r.boxes is None:
                    continue
                for b, c in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist()):
                    nm = names.get(int(c), str(int(c)))
                    x1, y1, x2, y2 = (int(v) for v in b)
                    cv2.rectangle(img, (x1, y1), (x2, y2), GREEN, _lw(img))
                    _label(img, nm, x1, y1, GREEN)
        elif tool == "framing_check":
            m = _get("yolo_pose", _yolo_pose)
            res = m.predict(rgbs, conf=0.25, verbose=False, device=_yolo_device())
            for img, r in zip(frames, res):
                boxes = r.boxes.xyxy.tolist() if (r.boxes is not None and len(r.boxes)) else []
                if not boxes:
                    continue
                H, W = img.shape[:2]
                idx = max(range(len(boxes)),
                          key=lambda i: (boxes[i][2] - boxes[i][0]) * (boxes[i][3] - boxes[i][1]))
                kp = getattr(r, "keypoints", None)
                for i, b in enumerate(boxes):
                    x1, y1, x2, y2 = (int(v) for v in b)
                    edge = x1 <= 2 or y1 <= 2 or x2 >= W - 2 or y2 >= H - 2
                    head_cut = False
                    if i == idx and kp is not None and kp.xy is not None and len(kp.xy) > i:
                        pk = kp.xy[i].tolist()
                        if len(pk) >= 17:
                            sh = any(pk[j][0] > 0 and pk[j][1] > 0 for j in _SHOULDER_KP)
                            hd = any(pk[j][0] > 0 and pk[j][1] > 0 for j in _HEAD_KP)
                            head_cut = sh and not hd
                    color = RED if head_cut else (ORANGE if edge else GREEN)
                    cv2.rectangle(img, (x1, y1), (x2, y2), color, _lw(img))
                    tag = "person" + (" head-cut" if head_cut else (" edge" if edge else ""))
                    _label(img, tag, x1, y1, color)
        elif tool == "axis_check":
            # 还原 orientation()：按鼻相对双肩中点判朝向，逐人上色/标注（左/右/正），
            # 并高亮判据用的鼻(黄)+双肩(青)关键点，直观看出朝向与可能的越轴/朝向跳变。
            m = _get("yolo_pose", _yolo_pose)
            res = m.predict(rgbs, conf=0.35, verbose=False, device=_yolo_device())
            BLUE = (255, 170, 60)
            FACE_COLOR = {"left": ORANGE, "right": BLUE, "front": GREEN}
            FACE_TXT = {"left": "facing:L", "right": "facing:R", "front": "facing:F"}
            for img, r in zip(frames, res):
                kp = getattr(r, "keypoints", None)
                if kp is None or kp.xy is None:
                    continue
                boxes = r.boxes.xyxy.tolist() if (r.boxes is not None and len(r.boxes)) else []
                for i, person in enumerate(kp.xy.tolist()):
                    if len(person) < 7:
                        continue
                    nose_x, lsh_x, rsh_x = person[0][0], person[5][0], person[6][0]
                    facing = None
                    if nose_x and lsh_x and rsh_x:
                        mid = (lsh_x + rsh_x) / 2.0
                        wsh = abs(lsh_x - rsh_x)
                        rel = (nose_x - mid) / wsh if wsh >= 1e-3 else 0.0
                        facing = ("front" if wsh < 1e-3 else
                                  "right" if rel > 0.15 else "left" if rel < -0.15 else "front")
                    color = FACE_COLOR.get(facing, CYAN)
                    if i < len(boxes):
                        x1, y1, x2, y2 = (int(v) for v in boxes[i])
                        cv2.rectangle(img, (x1, y1), (x2, y2), color, _lw(img))
                        _label(img, FACE_TXT.get(facing, "facing:?"), x1, y1, color)
                    for j, cc in ((0, (60, 220, 255)), (5, CYAN), (6, CYAN)):  # 鼻/左肩/右肩
                        px, py = person[j][0], person[j][1]
                        if px and py:
                            cv2.circle(img, (int(px), int(py)), _cr(img) + 1, cc, -1)
        elif tool == "body_structure":
            # 还原 body_structure()：逐人算关键点完整度/左右对称/越界，异常人(红)与正常人(绿)分色标注。
            m = _get("yolo_pose", _yolo_pose)
            res = m.predict(rgbs, conf=0.35, verbose=False, device=_yolo_device())
            for img, r in zip(frames, res):
                kp = getattr(r, "keypoints", None)
                if kp is None or kp.xy is None:
                    continue
                H, W = img.shape[:2]
                boxes = r.boxes.xyxy.tolist() if (r.boxes is not None and len(r.boxes)) else []
                for i, person in enumerate(kp.xy.tolist()):
                    if len(person) < 17:
                        for (px, py) in person:
                            if px and py:
                                cv2.circle(img, (int(px), int(py)), _cr(img), CYAN, -1)
                        continue
                    c = sum(1 for (x, y) in person if x > 0 and y > 0) / 17.0
                    miss = sum(1 for a, b in _SYM_PAIRS
                               if ((person[a][0] > 0 and person[a][1] > 0)
                                   != (person[b][0] > 0 and person[b][1] > 0)))
                    asym = miss / len(_SYM_PAIRS)
                    oob = sum(1 for (x, y) in person if x < -5 or y < -5 or x > W + 5 or y > H + 5)
                    anom = c < 0.5 or asym > 0.4 or oob > 0
                    color = RED if anom else GREEN
                    for (px, py) in person:
                        if px and py:
                            cv2.circle(img, (int(px), int(py)), _cr(img), color, -1)
                    if i < len(boxes):
                        x1, y1, x2, y2 = (int(v) for v in boxes[i])
                        cv2.rectangle(img, (x1, y1), (x2, y2), color, _lw(img))
                        _label(img, "abnormal" if anom else "ok", x1, y1, color)
        elif tool == "syncnet":
            app = _get("face_app", _face_app)
            for img in frames:                               # 只标唇音对齐用的最大脸
                faces = app.get(img)
                if not faces:
                    continue
                f = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
                x1, y1, x2, y2 = (int(v) for v in f.bbox)
                cv2.rectangle(img, (x1, y1), (x2, y2), GREEN, _lw(img))
                _label(img, "lip-face", x1, y1, GREEN)
        elif tool == "identity_sim":
            # 复刻 identity() 的【单 shot 口径】按身份簇上色/编号（与判分一致）：不做人脸质量门控
            # (face_gate=False)、无脸裁剪不体态补面(attach_faceless=False)——脸播种作身份主干、无脸
            # 只彼此聚类、不并入有脸身份（避免同款戏服的不同角色被体态误并）。ID# 用 _seed_cluster_labels
            # 与判分同源；FACE# 为 ArcFace 平均连接聚类。VLM 仲裁不在 viz 复现，viz 的 ID 数可能略多。
            PALETTE = [(80, 220, 80), (0, 165, 255), (235, 120, 235), (60, 170, 255),
                       (255, 180, 60), (200, 220, 60), (140, 120, 255)]

            # 只画【复现簇】(size≥2)——与判分口径一致：单例(背景/一闪而过)不计身份、不画框。
            def _draw_clustered(boxes, clusters, prefix, top=True):
                recurring = [cl for cl in clusters if len(cl) >= 2]
                cid = {it: k for k, cl in enumerate(recurring) for it in cl}
                for it, (fi, (x1, y1, x2, y2)) in enumerate(boxes):
                    if it not in cid:                        # 不在复现簇 → 单例，不画
                        continue
                    color = PALETTE[cid[it] % len(PALETTE)]
                    cv2.rectangle(frames[fi], (x1, y1), (x2, y2), color, _lw(frames[fi]))
                    _label(frames[fi], f"{prefix}#{cid[it] + 1}",
                           x1, y1 if top else y2 + 16, color)

            try:                                             # 单 shot 口径检测：不门控脸（含侧脸/糊脸）
                crops_v, faces_v = _detect_persons_faces(rgbs, use_face=True, face_gate=False)
            except Exception:
                crops_v, faces_v = [], []
            try:                                             # ① 身份：脸播种 + 无脸各自聚类（不补面）
                if len(crops_v) >= 2:
                    body_v, body_src_v = _body_embed([c["crop"] for c in crops_v])
                    label_v, _ = _seed_cluster_labels(crops_v, faces_v, body_v, body_src_v,
                                                      attach_faceless=False)
                    id_clusters = [[i for i in range(len(label_v)) if label_v[i] == k]
                                   for k in sorted(set(label_v))]
                    pboxes = [(c["fi"], c["box"]) for c in crops_v]
                    _draw_clustered(pboxes, id_clusters, "ID", top=True)
            except Exception:
                pass
            try:                                             # ② 人脸：ArcFace 平均连接聚类
                if faces_v:
                    fembs = [f["emb"] for f in faces_v]
                    fboxes = [(f["fi"], tuple(int(v) for v in f["box"])) for f in faces_v]
                    _draw_clustered(fboxes, _cluster_avg(fembs, _FACE_SAME_THR),
                                    "FACE", top=False)
            except Exception:
                pass
        elif tool in ("scene_consistency", "style_csd"):
            # 场景/道具/风格一致比的是【整幅画面】(背景/布局/道具/色调/画风)，不是人——不画人/脸框。
            # 优先用工具产出的实际场景分组(groups，与判分口径一致)；未提供才就地按整图 DINO 阈值
            # 分组兜底。给每帧标 scene#k + 同组同色整帧边框：一致性只在同场景组内算。
            PALETTE = [(80, 220, 80), (0, 165, 255), (235, 120, 235), (60, 170, 255),
                       (255, 180, 60), (200, 220, 60), (140, 120, 255)]
            if groups:
                clusters = groups
            else:
                embs = _dino_embed(rgbs)
                clusters = _threshold_groups(embs, _SAME_SCENE_THR) if len(rgbs) >= 2 else [[0]]
            cid = {i: k for k, cl in enumerate(clusters) for i in cl}
            for fi, img in enumerate(frames):
                k = cid.get(fi, 0)
                color = PALETTE[k % len(PALETTE)]
                H, W = img.shape[:2]
                cv2.rectangle(img, (1, 1), (W - 2, H - 2), color, _lw(img) + 2)   # 整帧边框=场景组
                _label(img, f"scene#{k + 1}", 4, 20, color)
    except Exception:
        pass                                                 # 叠加失败 → 返回原帧
    return frames


# ============================================================ 自检（诊断用，故意逐个捕获以汇总）
_BACKENDS = {
    "count_objects (yolo26, opt-in)": _yolo_det,
    "sam_count (mobile_sam, opt-in)": _mobile_sam_amg,
    "sam_count (sam2.1, opt-in)": _sam2_amg,
    "orientation (yolo26-pose, opt-in)": _yolo_pose,
    "identity (dinov3, opt-in)": _dino_model,
    "scene (dreamsim)": _dreamsim,
    "identity_face (insightface)": _face_app,
    "quality_dover (DOVER repo)": _dover,
    "quality_dover++ (DOVER repo)": _dover_pp,
    "style (csd)": _csd,
    "speech_quality (dnsmos)": _dnsmos_sess,
    "voiceprint (resemblyzer)": _voice_encoder,
    "syncnet (syncnet_v2)": _syncnet_instance,
}


def self_test() -> Dict[str, bool]:
    result = {}
    for name, builder in _BACKENDS.items():
        try:
            builder()
            ok, msg = True, ""
        except Exception as e:                               # 仅自检汇总用途，非运行期兜底
            ok, msg = False, f"{type(e).__name__}: {e}"
        result[name] = ok
        print(f"  [{'OK ' if ok else 'FAIL'}] {name}" + ("" if ok else f"   ← {msg}"))
    return result


if __name__ == "__main__":
    print("== perception backend self-check (the first load of each model's weights is slow) ==")
    print(f"models dir: {_MODELS}")
    res = self_test()
    print(f"\nbackends available: {sum(res.values())}/{len(res)}")
