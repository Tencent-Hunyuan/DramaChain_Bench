"""第三方模型许可约束：受限模型默认不装、不下；缺失时证据缺失并提醒，不换用其他模型；已移除的模型不再被引用。"""
import logging
import os
import re
import shutil
import subprocess
import sys
import types

import numpy as np
import pytest

from dramachain.agents.tools import perception, routing

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "dramachain", "agents", "models", "download.sh")

_STUB = """#!/usr/bin/env bash
echo "$(basename "$0") $*" >> "$STUB_LOG"
if [ "$(basename "$0")" = git ] && [ "$1" = clone ]; then mkdir -p "${@: -1}/.git"; fi
out=""; prev=""
for a in "$@"; do [ "$prev" = "-O" ] && out="$a"; prev="$a"; done
if [ -n "$out" ]; then mkdir -p "$(dirname "$out")"; echo x > "$out"; fi
exit 0
"""
_RESTRICTED = ("ultralytics", "yolo", "sam2", "MobileSAM", "dinov3")


def test_perception_extra_excludes_restricted_libraries():
    tomllib = pytest.importorskip("tomllib")
    with open(os.path.join(ROOT, "pyproject.toml"), "rb") as f:
        extra = tomllib.load(f)["project"]["optional-dependencies"]["perception"]
    assert not {"ultralytics", "pyiqa", "torchaudio"} & set(extra)


def _run_download(tmp_path, *flags):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name in ("wget", "git", "python", "python3", "unzip"):
        p = bin_dir / name
        p.write_text(_STUB)
        p.chmod(0o755)
    log = tmp_path / "calls.log"
    env = dict(os.environ, PATH=f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}", STUB_LOG=str(log),
               DRAMACHAIN_MODELS_DIR=str(tmp_path / "models"),
               DRAMACHAIN_INFER_MODELS_DIR=str(tmp_path / "infer"))
    r = subprocess.run(["bash", SCRIPT, *flags], env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout, log.read_text()


@pytest.mark.skipif(not shutil.which("bash"), reason="needs bash")
def test_download_skips_restricted_models_by_default(tmp_path):
    out, calls = _run_download(tmp_path)
    for name in _RESTRICTED:
        assert name not in calls, name
    assert "[license]" not in out
    assert "DOVER.pth" in calls


@pytest.mark.skipif(not shutil.which("bash"), reason="needs bash")
def test_download_flags_fetch_restricted_models_after_notice(tmp_path):
    out, calls = _run_download(tmp_path, "--with-yolo", "--with-dinov3")
    for name in ("yolo26n.pt", "sam2.1_hiera_large.pt", "MobileSAM", "vit_large_patch16_dinov3"):
        assert name in calls, name
    assert "[license] YOLO26 / YOLOv8 (Ultralytics): AGPL-3.0" in out
    assert "[license] DINOv3 ViT-L/16: DINOv3 License" in out


@pytest.fixture
def no_dinov3(tmp_path, monkeypatch):
    monkeypatch.setattr(perception, "_MODELS", str(tmp_path))
    monkeypatch.setattr(perception, "_REMINDED", set())
    return tmp_path


def test_missing_dinov3_is_reported_not_replaced(no_dinov3, caplog):
    caplog.set_level(logging.WARNING)
    assert not perception._dino_available()
    with pytest.raises(FileNotFoundError, match="--with-dinov3"):
        perception._dino_model()
    assert sum("--with-dinov3" in r.getMessage() for r in caplog.records) == 1
    assert "dinov2" not in open(perception.__file__, encoding="utf-8").read().lower()


def test_local_dinov3_timm_weights_enable_dino(no_dinov3):
    (no_dinov3 / "dinov3" / "timm").mkdir(parents=True)
    (no_dinov3 / "dinov3" / "timm" / "model.safetensors").write_bytes(b"x")
    assert perception._dino_available()


def test_identity_keeps_face_evidence_without_dinov3(no_dinov3, monkeypatch):
    frames = [np.zeros((64, 64, 3), np.uint8)] * 2
    monkeypatch.setattr(perception, "_detect_persons_faces", lambda *a, **k: ([], []))
    monkeypatch.setattr(perception, "_arcface_sim", lambda images, refs: {"face_sim_mean": 0.81})
    out = perception.identity(frames)
    assert out["source"] == "arcface" and out["face_sim_mean"] == 0.81
    assert out["dino_consistency_mean"] is None
    monkeypatch.setattr(perception, "_arcface_sim", lambda images, refs: None)
    with pytest.raises(FileNotFoundError, match="--with-dinov3"):
        perception.identity(frames)


def test_frame_follow_keeps_ssim_without_dinov3(no_dinov3, monkeypatch):
    metrics = types.ModuleType("skimage.metrics")
    metrics.structural_similarity = lambda a, b: 0.5
    monkeypatch.setitem(sys.modules, "skimage", types.ModuleType("skimage"))
    monkeypatch.setitem(sys.modules, "skimage.metrics", metrics)
    frame = np.zeros((64, 64, 3), np.uint8)
    out = perception.frame_follow([frame], [frame])
    assert out["source"] == "ssim" and out["ssim_to_ref_mean"] == 0.5
    assert out["dino_to_ref_mean"] is None


def test_missing_ultralytics_is_reported(monkeypatch):
    monkeypatch.setitem(sys.modules, "ultralytics", None)
    monkeypatch.setattr(perception, "_REMINDED", set())
    with pytest.raises(ModuleNotFoundError, match="--with-yolo"):
        perception._yolo_det()


def test_removed_models_are_not_referenced():
    for attr in ("optical_flow", "motion_metrics", "imagebind_av", "imagebind_av_cross"):
        assert not hasattr(perception, attr), attr
    assert "imagebind_av" not in routing._TOOL_DESC
    banned = re.compile(r"pyiqa|musiq|topiq|(?<![a-z])nima(?![a-z])|imagebind|(?<![a-z])raft(?![a-z])|optical_flow",
                        re.I)
    for d, _, files in os.walk(os.path.join(ROOT, "dramachain")):
        for f in files:
            if f.endswith((".py", ".sh")):
                text = open(os.path.join(d, f), encoding="utf-8").read()
                assert not banned.search(text), (f, banned.search(text).group(0))
