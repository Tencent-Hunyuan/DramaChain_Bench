"""常驻 PaddleOCR 子进程 worker（隔离 paddle GPU 段错误，父进程崩不了）。

由 video_tools._SubprocPaddleOCR 以独立进程启动，仅在 DRAMACHAIN_OCR_ENGINE=paddle 时使用；
paddleocr 需另行安装。

设计要点：
- 【不 import torch】：paddle 用自己的 cuDNN，避免与 torch 的 cuDNN 在同进程内串台
  触发 FusedConv2dAddActKernel 段错误。
- 【干净协议通道】：paddle/paddlex 会往 stdout 打大量日志，会污染 JSON 协议。启动时
  先 dup(1) 保存真实 stdout 作为协议通道，再把 fd1 重定向到 stderr，使所有 paddle
  噪声进 stderr，父进程从 stdout 只读到我们写的 JSON 行。
- 【设备固定】：由父进程通过 CUDA_VISIBLE_DEVICES 把本 worker 钉到某张专用卡，
  于是 device='gpu' 即那张物理卡，天然与感知栈(torch 轮询各卡)错开、避免全挤卡0。
  设备与模型版本分别读 DRAMACHAIN_OCR_DEVICE（gpu/cpu）与 DRAMACHAIN_PADDLE_OCR_VERSION。

协议（stdin/stdout 各一行 JSON）：
  启动完成:                           resp: {"ready": true, "engine": "...", "device": "..."}
  模型加载失败:                        resp: {"fatal": "..."}，随后进程退出
  req:  {"img": "/abs/path.png"}     resp: {"items": [[poly, text, score], ...]}，poly 为 4 个 [x, y]
  req:  {"cmd": "ping"}              resp: {"pong": true}
  req:  {"cmd": "quit"}              进程退出
  出错单帧不致命：resp {"items": [], "error": "..."}；致命错误直接进程退出，父进程回退。
"""
import os
import sys
import json

_proto = None


def _isolate_stdout():
    """保存真实 stdout 作协议通道，再把 fd1 → stderr，隔离 paddle 噪声。"""
    global _proto
    _proto = os.fdopen(os.dup(1), "w", buffering=1, encoding="utf-8")
    os.dup2(2, 1)                      # 之后所有 C 层/print 到 fd1 的输出都进 stderr
    sys.stdout = sys.stderr            # python 层 print 也进 stderr


def _emit(obj):
    _proto.write(json.dumps(obj, ensure_ascii=False) + "\n")
    _proto.flush()


def _main():
    dev = (os.environ.get("DRAMACHAIN_OCR_DEVICE") or "gpu").strip()
    if dev.startswith("cpu"):
        os.environ["FLAGS_use_mkldnn"] = "0"          # CPU 关 oneDNN，绕开 PIR 转换 bug
    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
    try:
        from paddleocr import PaddleOCR
        ocr_ver = (os.environ.get("DRAMACHAIN_PADDLE_OCR_VERSION") or "PP-OCRv5").strip()
        inst = PaddleOCR(
            lang="ch", ocr_version=ocr_ver, device=dev, enable_mkldnn=False,
            use_doc_orientation_classify=False, use_doc_unwarping=False,
            use_textline_orientation=False,
        )
    except Exception as e:                              # 加载失败 → 通知父进程回退
        _emit({"fatal": f"{type(e).__name__}: {e}"})
        return
    _emit({"ready": True, "engine": f"paddleocr-{ocr_ver}", "device": dev})

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except Exception:
            _emit({"items": [], "error": "bad request json"})
            continue
        if req.get("cmd") == "ping":
            _emit({"pong": True})
            continue
        if req.get("cmd") == "quit":
            break
        img = req.get("img")
        if not img:
            _emit({"items": [], "error": "no img"})
            continue
        try:
            pages = inst.predict(img)
        except Exception:
            try:
                pages = inst.ocr(img)
            except Exception as e:
                _emit({"items": [], "error": f"{type(e).__name__}: {e}"})
                continue
        items = []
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
                except Exception:
                    continue
                items.append([pts, str(text or ""), float(score or 0.0)])
        _emit({"items": items})


if __name__ == "__main__":
    _isolate_stdout()
    _main()
