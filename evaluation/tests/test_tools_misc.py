import json
import logging
import os
import subprocess
import sys
import types

from dramachain.agents.tools import _image_io, video_tools


def test_ocr_engine_defaults_to_rapidocr(monkeypatch):
    monkeypatch.delenv("DRAMACHAIN_OCR_ENGINE", raising=False)
    monkeypatch.setattr(video_tools, "_INFER_SINGLETONS", {})
    assert video_tools.active_ocr_engine() == "rapidocr"

    class FakeRapidOCR:
        pass

    class NoPaddle:
        def __init__(self, *args, **kwargs):
            raise AssertionError("PaddleOCR subprocess must not start when DRAMACHAIN_OCR_ENGINE is unset")

    fake_mod = types.ModuleType("rapidocr_onnxruntime")
    fake_mod.RapidOCR = FakeRapidOCR
    monkeypatch.setitem(sys.modules, "rapidocr_onnxruntime", fake_mod)
    monkeypatch.setattr(video_tools, "_SubprocPaddleOCR", NoPaddle)
    assert isinstance(video_tools._get_ocr_instance(), FakeRapidOCR)
    assert video_tools.active_ocr_engine() == "rapidocr"


def test_paddle_worker_ships_inside_package(monkeypatch):
    calls = []

    class FakeProc:
        stdout = None

        def poll(self):
            return None

    def fake_popen(cmd, **kwargs):
        calls.append(cmd)
        return FakeProc()

    ready = json.dumps({"ready": True, "engine": "paddleocr-test", "device": "cpu"}) + "\n"
    monkeypatch.setenv("DRAMACHAIN_OCR_DEVICE", "cpu")        # 走 CPU 分支，不探测显卡
    monkeypatch.setattr(video_tools, "subprocess", types.SimpleNamespace(
        Popen=fake_popen, PIPE=subprocess.PIPE, DEVNULL=subprocess.DEVNULL))
    monkeypatch.setattr(video_tools, "_readline_timeout", lambda stream, timeout: ready)
    video_tools._SubprocPaddleOCR()._spawn()

    worker = calls[0][1]
    assert os.path.isfile(worker)
    assert os.path.dirname(worker) == os.path.dirname(os.path.abspath(video_tools.__file__))
    with open(worker, encoding="utf-8") as f:
        compile(f.read(), worker, "exec")


def test_cjk_font_env_var_is_honoured(monkeypatch, tmp_path):
    font = tmp_path / "custom.ttf"
    font.write_bytes(b"")                                      # 解析阶段只检查文件存在，不加载
    monkeypatch.setattr(_image_io, "_RESOLVED_CJK_FONT_PATH", None)
    monkeypatch.setenv("DRAMACHAIN_CJK_FONT_PATH", str(font))
    assert _image_io._resolve_cjk_font_path() == str(font)


def test_cjk_font_env_var_missing_file_falls_back(monkeypatch, tmp_path, caplog):
    monkeypatch.setattr(_image_io, "_RESOLVED_CJK_FONT_PATH", None)
    monkeypatch.setattr(_image_io, "_CJK_FONT_CANDIDATES", ())
    monkeypatch.setenv("DRAMACHAIN_CJK_FONT_PATH", str(tmp_path / "missing.ttf"))
    with caplog.at_level(logging.WARNING, logger=_image_io.logger.name):
        assert _image_io._resolve_cjk_font_path() is None
    assert "DRAMACHAIN_CJK_FONT_PATH" in caplog.text
    font = _image_io.load_font_with_cjk_fallback(16)
    assert isinstance(font, _image_io.MixedCJKLatinFont) and font.latin is None
