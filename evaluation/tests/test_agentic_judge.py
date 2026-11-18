import asyncio
import http.client
import json
import os
import subprocess
import tempfile
import types

import httpx
import pytest
from PIL import Image

from dramachain import _tmpdir
from dramachain.agents.tools import media
from dramachain.contract import Sample
from dramachain.judges import agentic
from dramachain.judges.agentic import AgenticJudge
from dramachain.judges.base import JudgeRequest
from dramachain.llm import gateway, registry
from dramachain.schema import select_active_dims

MB = 1024 * 1024


def _http_error(code):
    req = httpx.Request("POST", "http://judge.test/v1/chat")
    return httpx.HTTPStatusError(f"HTTP {code}", request=req, response=httpx.Response(code, request=req))


def test_agentic_judge_rejects_unsupported_stream_config(tmp_path, monkeypatch):
    p = tmp_path / "models.json"
    p.write_text(json.dumps({"gemini-stream": {"adapter": "google", "model": "g", "base_url": "http://h",
                                               "endpoint": "/v1beta/models/g:generateContent",
                                               "api_key_env": "GEMINI_API_KEY", "stream": True}}))
    monkeypatch.setenv("DRAMACHAIN_MODELS_FILE", str(p))
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    with pytest.raises(ValueError, match="streaming is not supported by the google adapter"):
        AgenticJudge(marker="gemini-stream")


@pytest.mark.parametrize("exc,n_attempts", [
    (_http_error(401), 1),
    (_http_error(400), 1),
    (_http_error(403), 1),
    (ValueError("candidate blocked"), 1),
    (_http_error(408), 3),
    (_http_error(429), 3),
    (_http_error(503), 3),
    (httpx.ConnectError("connection reset"), 3),
])
def test_judge_retries_only_retryable_errors(monkeypatch, exc, n_attempts):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    judge = AgenticJudge(max_retries=2)
    attempts = []

    async def call(client, adapter, config, question):
        attempts.append(question)
        raise exc

    async def prepare(client, config, question):
        return question

    monkeypatch.setattr(gateway, "get_call_handles", lambda marker: (call, None, {"timeout": 5}, None))
    monkeypatch.setattr(gateway, "get_prepare_question", lambda: prepare)
    monkeypatch.setattr(agentic, "_retry_backoff", lambda e, attempt: 0.0)
    s = Sample(prompt_id="retry_demo", stage="storyboard", prompt="【镜头 1】全景，雨夜老街。",
               meta_info={"script": "雨夜，许棠走进茶馆。"})
    req = JudgeRequest(sample=s, dim=select_active_dims(s)[0])

    async def run():
        try:
            return await judge.judge(req)
        finally:
            await judge.aclose()

    resp = asyncio.run(run())
    assert resp.score is None and resp.metrics.get("error")
    assert len(attempts) == n_attempts == len(resp.calls)
    assert all(c["retry_in_s"] is not None for c in resp.calls[:-1])
    assert resp.calls[-1]["retry_in_s"] is None


def test_throttle_detection_reads_the_status_code_only():
    assert agentic._is_throttle(_http_error(429)) and agentic._is_throttle(_http_error(403))
    assert not agentic._is_throttle(_http_error(503))
    # 报错文本里的 URL / 说明恰好含 403、429 不算限流
    assert not agentic._is_throttle(httpx.ConnectError("connect failed: http://cdn.test/429/403.mp4"))
    assert not agentic._is_throttle(RuntimeError("upstream said 429 Too Many Requests"))


def test_media_helpers_accept_local_files(tmp_path, monkeypatch):
    png = tmp_path / "frame.png"
    Image.new("RGB", (64, 48), (200, 30, 30)).save(png)
    size = png.stat().st_size
    for ref in (str(png), f"file://{png}"):
        assert agentic._remote_bytes(ref) == size
        assert agentic._video_ref_bytes(ref) == size
        assert agentic._payload_bytes([ref]) == agentic._inline_bytes(size) == (size + 2) // 3 * 4
        assert agentic._fitted_data_uri(ref, 32).startswith("data:image/jpeg;base64,")
    data_uri = "data:image/png;base64," + "A" * 64
    safe = agentic._safe_media_urls([str(png), f"file://{png}", data_uri])
    assert safe[:2] == [str(png), f"file://{png}"] and safe[2].startswith("data:image/png")
    monkeypatch.setattr(agentic, "_PAYLOAD_BUDGET", 10)
    out, info = agentic._fit_media_payload([f"file://{png}"])
    assert out[0].startswith("data:image/jpeg;base64,") and info["fitted"]


@pytest.mark.parametrize("has_h264,codec_args", [
    (True, ["-c:v", "libx264", "-preset", "veryfast", "-crf", "28"]),
    (False, ["-c:v", "mpeg4", "-q:v", "5"]),
])
def test_transcode_reads_local_source(tmp_path, monkeypatch, has_h264, codec_args):
    src = tmp_path / "clip.mp4"
    src.write_bytes(b"\x00" * 1024)
    monkeypatch.setenv("DRAMACHAIN_TMPDIR", str(tmp_path / "tmp"))
    bins = {}
    for name in ("ffmpeg", "ffprobe"):
        exe = tmp_path / f"fake-{name}"
        exe.write_text("#!/bin/sh\nexit 0\n")
        exe.chmod(0o755)
        monkeypatch.setenv(f"DRAMACHAIN_{name.upper()}", str(exe))
        bins[name] = str(exe)
    monkeypatch.setattr(agentic, "_h264_available", lambda ffmpeg: has_h264)
    cmds = []

    def fake_run(cmd, **kw):
        cmds.append(cmd)
        if cmd[-1].endswith(".part"):
            with open(cmd[-1], "wb") as f:
                f.write(b"\x00" * 10)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    out = agentic._transcoded_video(f"file://{src}", 720, 28)
    assert out and os.path.getsize(out) == 10
    assert out.startswith(str(tmp_path / "tmp"))
    ff = next(c for c in cmds if c[-1].endswith(".part"))
    assert ff[0] == bins["ffmpeg"] and ff[ff.index("-i") + 1] == str(src)
    i = ff.index("-c:v")
    assert ff[i:i + len(codec_args)] == codec_args
    assert [c[0] for c in cmds if c is not ff] == [bins["ffprobe"]]


def test_h264_probe_reads_encoder_list(monkeypatch):
    listings = {
        "ffmpeg-full": " V....D libx264              libx264 H.264 / AVC / MPEG-4 AVC\n"
                       " V....D mpeg4                MPEG-4 part 2\n",
        "ffmpeg-lite": " V....D libx264rgb           libx264 H.264 RGB\n"
                       " V....D mpeg4                MPEG-4 part 2\n",
    }
    calls = []

    def fake_run(cmd, **kw):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout=listings[cmd[0]], stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    agentic._h264_available.cache_clear()
    try:
        assert agentic._h264_available("ffmpeg-full") is True
        assert agentic._h264_available("ffmpeg-lite") is False
        assert agentic._h264_available("ffmpeg-full") is True
        assert [c[0] for c in calls] == ["ffmpeg-full", "ffmpeg-lite"]
        assert "-encoders" in calls[0]
    finally:
        agentic._h264_available.cache_clear()


def test_scratch_and_cache_dirs(monkeypatch, tmp_path):
    monkeypatch.delenv("DRAMACHAIN_TMPDIR", raising=False)
    monkeypatch.delenv("DRAMACHAIN_CACHE_DIR", raising=False)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    base = os.path.join(str(tmp_path), "dramachain")
    assert _tmpdir.base_dir() == base
    assert _tmpdir.cache_dir() == os.path.join(os.path.expanduser("~"), ".cache", "dramachain")
    assert agentic._zoom_tmp_base() == os.path.join(base, "zoom")
    assert agentic._video_fit_dir() == os.path.join(base, "videofit")
    monkeypatch.setenv("DRAMACHAIN_CACHE_DIR", str(tmp_path / "c"))
    assert _tmpdir.cache_dir() == str(tmp_path / "c")


# ---------------------------------------------------------------- 视频下载失败时判官看到什么

VIDEO_URL = "https://media.test/clip.mp4"
FIRST_FRAME = "https://media.test/first.png"


def _dim(sample, key):
    return next(d for d in select_active_dims(sample) if d["k"] == key)


def _media_after_failed_download(monkeypatch, tmp_path, prompt_id):
    s = Sample(prompt_id=prompt_id, stage="video", paradigm="fflf2v", shot_scope="single",
               prompt="中景，程默抬头望向门口", video_res_url=VIDEO_URL, reference_urls=[FIRST_FRAME],
               meta_info={"drama_id": "d", "has_dialogue": False})
    monkeypatch.setenv("DRAMACHAIN_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(media, "_download", lambda url, dst_dir: None)     # 视频和参考图都下不来
    ctx = media.prepare_sample_media(s)
    assert ctx.video_path is None and not ctx.frames
    return s, ctx


def _recording_judge(monkeypatch, supports_video):
    sent = []

    async def call(client, adapter, config, question):
        sent.append(question)
        return types.SimpleNamespace(response='{"score": 4, "confidence": 0.8, "tags": [], "reason": "ok"}',
                                     usage={})

    async def prepare(client, config, question):
        return question

    config = {"timeout": 5, "supports_video": supports_video, "download_images": True}
    monkeypatch.setattr(gateway, "get_call_handles", lambda marker: (call, None, dict(config), None))
    monkeypatch.setattr(gateway, "get_prepare_question", lambda: prepare)
    monkeypatch.setattr(agentic, "_fit_media_payload", lambda urls, fetches_locally=False: (urls, {}))
    return AgenticJudge(), sent


def test_failed_download_still_sends_the_video_to_a_video_judge(monkeypatch, tmp_path):
    s, ctx = _media_after_failed_download(monkeypatch, tmp_path, "dl_fail_video")
    judge, sent = _recording_judge(monkeypatch, supports_video=True)

    async def run():
        try:
            return [await judge.judge(JudgeRequest(sample=s, dim=_dim(s, k), media=ctx)) for k in ("V-A1", "V-B3")]
        finally:
            await judge.aclose()

    assert [r.score for r in asyncio.run(run())] == [4, 4]
    assert [json.loads(q["media_urls"]) for q in sent] == [[VIDEO_URL], [VIDEO_URL, FIRST_FRAME]]
    assert json.loads(sent[1]["media_labels"]) == ["", "参考图"]
    assert all("【随附媒体】视频" in q["question"] for q in sent)


def test_failed_download_fails_the_dimension_for_a_frame_only_judge(monkeypatch, tmp_path):
    s, ctx = _media_after_failed_download(monkeypatch, tmp_path, "dl_fail_frames")
    judge, sent = _recording_judge(monkeypatch, supports_video=False)

    async def run():
        try:
            out = [await judge.judge(JudgeRequest(sample=s, dim=_dim(s, k), media=ctx)) for k in ("V-A1", "V-B3")]
            out.append(await judge.judge_agentic(JudgeRequest(sample=s, dim=_dim(s, "V-B3"), media=ctx),
                                                 tool_names=["image_zoom_in_tool_reason"]))
            return out
        finally:
            await judge.aclose()

    for resp in asyncio.run(run()):
        assert resp.score is None and resp.metrics["error"] == "video unavailable: download failed"
    assert sent == []                            # 参考图不能顶替被评视频送去判分


# ---------------------------------------------------------------- 随附媒体的体积预算

def _payload_env(monkeypatch, tmp_path, sizes, rung_mb):
    """sizes：引用 → 原始字节；rung_mb：转码档 (边长, crf) → 产物原始字节。返回实际走过的转码档。"""
    rungs = []

    def transcode(url, edge, crf):
        p = str(tmp_path / f"fit_{edge}_{crf}.mp4")
        sizes[p] = rung_mb[(edge, crf)] * MB
        rungs.append((edge, crf))
        return p

    monkeypatch.setattr(agentic, "_video_ref_bytes", lambda ref: sizes.get(ref, 0))
    monkeypatch.setattr(agentic, "_remote_bytes", lambda ref: sizes.get(ref, 0))
    monkeypatch.setattr(agentic, "_transcoded_video", transcode)
    monkeypatch.setattr(agentic, "_video_fit_url", lambda p: "http://127.0.0.1:9/" + os.path.basename(p))
    return rungs


@pytest.mark.parametrize("first_rung_mb,expected", [
    (40, [(1440, 26)]),                     # 压一档：40 MB 内联后约 53 MB，进预算
    (70, [(1440, 26), (1080, 26)]),         # 70 MB 内联后约 93 MB，仍超 90 MB，再降一档
])
def test_video_budget_counts_the_inlined_size_for_the_gemini_preset(monkeypatch, tmp_path, first_rung_mb, expected):
    fetches_locally = bool(registry.resolve("gemini-3.1-pro-preview").get("download_images"))
    rungs = _payload_env(monkeypatch, tmp_path, {VIDEO_URL: 80 * MB},
                         {(1440, 26): first_rung_mb, (1080, 26): 60, (720, 28): 30, (540, 30): 20})
    out, info = agentic._fit_media_payload([VIDEO_URL], fetches_locally)
    assert rungs == expected
    edge, crf = expected[-1]
    assert out == [f"http://127.0.0.1:9/fit_{edge}_{crf}.mp4"]
    assert info["fitted"] and info["video_fitted"]["max_edge"] == edge


def test_video_budget_leaves_room_for_the_images_of_the_same_request(monkeypatch, tmp_path):
    img = "https://media.test/ref.png"
    rungs = _payload_env(monkeypatch, tmp_path, {VIDEO_URL: 60 * MB, img: 12 * MB},
                         {(1440, 26): 30, (1080, 26): 20, (720, 28): 10, (540, 30): 5})
    out, info = agentic._fit_media_payload([VIDEO_URL, img], True)
    assert rungs == [(1440, 26)]            # 视频内联约 80 MB 本身在预算内，加上图片的 16 MB 就超了
    assert out == ["http://127.0.0.1:9/fit_1440_26.mp4", img]
    rungs.clear()
    out, info = agentic._fit_media_payload([VIDEO_URL], True)
    assert rungs == [] and out == [VIDEO_URL] and info == {}


def test_video_fit_server_serves_only_files_in_its_directory(tmp_path, capsys):
    d = tmp_path / "videofit"
    d.mkdir()
    (d / "clip.mp4").write_bytes(b"\x00" * 16)
    (d / "sub").mkdir()
    secret = tmp_path / "secret.txt"
    secret.write_text("s3cr3t")
    os.symlink(secret, d / "link.mp4")
    srv = agentic._serve_dir(str(d))

    def get(path):
        conn = http.client.HTTPConnection("127.0.0.1", srv.server_address[1], timeout=10)
        try:
            conn.request("GET", path)
            r = conn.getresponse()
            return r.status, r.read()
        finally:
            conn.close()

    try:
        assert srv.server_address[0] == "127.0.0.1"
        assert get("/clip.mp4") == (200, b"\x00" * 16)
        for path in ("/", "/sub/", "/link.mp4", "/../secret.txt", "/%2e%2e/secret.txt", "/missing.mp4"):
            status, body = get(path)
            assert status == 404 and b"s3cr3t" not in body and b"clip.mp4" not in body, path
    finally:
        srv.shutdown()
        srv.server_close()
    assert capsys.readouterr().err == ""         # 不逐请求往 stderr 打日志
