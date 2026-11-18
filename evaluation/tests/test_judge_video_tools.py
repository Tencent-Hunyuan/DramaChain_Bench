"""视频侧 agent 工具链路：ToolContext 的视频路径传递，以及「抽帧 → zoom」是否真的接得上。

video_* 工具要的是【本地视频文件】（经 ctx.videos 传入），而判分时喂给 VLM 的是视频 URL；
远端 URL 交给 ffmpeg 必然失败，images 里混进 mp4 又会让 image_zoom_in(img_idx=0) 拿到视频。
"""
import asyncio
import json
import os
import subprocess
import types

import pytest
from PIL import Image

import dramachain.agents.tools  # noqa: F401  import 即注册全部工具
from dramachain import _ffmpeg
from dramachain.agents.tools.registry import TOOL_REGISTRY, ToolContext
from dramachain.agents.tools.video_tools import _resolve_video_path
from dramachain.contract import Sample
from dramachain.judges import agentic
from dramachain.judges.agentic import AgenticJudge
from dramachain.judges.base import JudgeRequest
from dramachain.llm import gateway
from dramachain.schema import _toolsets, select_active_dims
from dramachain.schema.registry import STAGE_DIMS


def _media_bins():
    return _ffmpeg.find("ffmpeg", "DRAMACHAIN_FFMPEG"), _ffmpeg.find("ffprobe", "DRAMACHAIN_FFPROBE")


def test_video_url_vs_local_path_detection(tmp_path):
    """喂给 VLM 的视频 URL 与给 ffmpeg 的本地路径要能区分开，且不存在的路径要被滤掉。"""
    assert agentic._looks_like_video("https://example.com/a.mp4")
    assert agentic._looks_like_video("https://example.com/a.mp4?sign=1")   # 带签名查询参数的对象存储链接
    assert agentic._looks_like_video("data:video/mp4;base64,AAAA")
    assert not agentic._looks_like_video("data:image/png;base64,AAA")
    assert not agentic._looks_like_video("https://example.com/b.png")

    missing = types.SimpleNamespace(shots=[{"video_path": str(tmp_path / "a.mp4")}],
                                    video_path=str(tmp_path / "b.mp4"))
    assert agentic._local_video_paths(missing) == []                        # 路径不存在 → 不进 ctx.videos
    shots = [tmp_path / f"shot{i}.mp4" for i in range(2)]
    for p in shots:
        p.write_bytes(b"\x00")
    local = types.SimpleNamespace(shots=[{"video_path": str(p)} for p in shots], video_path=str(shots[0]))
    assert agentic._local_video_paths(local) == [str(p) for p in shots]    # 按 shot 序，且不重复


def test_resolve_video_path_prefers_ctx_videos(tmp_path):
    """_resolve_video_path 优先 ctx.videos，兼容旧约定（视频放 images[0]），且只认本地存在的媒体文件。"""
    vid = tmp_path / "v.mp4"
    vid.write_bytes(b"\x00" * 16)
    img = tmp_path / "f.png"
    Image.new("RGB", (16, 16)).save(img)

    # 新约定：视频在 videos，images 只有图 —— img_idx 语义不被污染
    ctx = ToolContext(work_dir=tmp_path, images=[str(img)], videos=[str(vid)])
    assert _resolve_video_path(ctx) == str(vid)
    # 旧约定：视频在 images[0]
    assert _resolve_video_path(ToolContext(work_dir=tmp_path, images=[str(vid)])) == str(vid)
    # 没有本地视频 → None（远端 URL 不能交给 ffmpeg，图片也不算）
    assert _resolve_video_path(ToolContext(work_dir=tmp_path, images=["https://example.com/a.mp4"])) is None
    assert _resolve_video_path(ToolContext(work_dir=tmp_path, images=[str(img)])) is None


@pytest.mark.skipif(not all(_media_bins()), reason="needs ffmpeg and ffprobe")
def test_extract_frame_then_zoom_chains(tmp_path):
    """抽帧产出的图要能被 image_zoom_in 按 img_idx 引用——这是视频侧视觉核查的入口。"""
    vid = tmp_path / "v.mp4"
    subprocess.run([_media_bins()[0], "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi",
                    "-i", "testsrc=size=320x240:rate=10:duration=2", "-pix_fmt", "yuv420p", str(vid)],
                   check=True, capture_output=True, timeout=120)
    # 判分链路的形态：images 为空（视频阶段没有静态图），视频经 videos 传入
    ctx = ToolContext(work_dir=tmp_path, images=[], videos=[str(vid)])

    res = TOOL_REGISTRY["video_extract_frame"].callable({"reason": "看清 1 秒处的画面", "t_sec": 1.0}, ctx)
    frames = res.all_image_paths()
    assert frames and os.path.isfile(frames[0]), res.text
    assert json.loads(res.text)["img_idx"] == 0
    # judge_agentic 会把产出图追加进 ctx.images，追加后 img_idx=0 指向这一帧
    ctx.images.extend(frames)

    zoom = TOOL_REGISTRY["image_zoom_in_tool_reason"].callable(
        {"reason": "放大左上角核对细节", "img_idx": 0, "bbox_2d": [0, 0, 500, 500], "label": "左上"}, ctx)
    assert json.loads(zoom.text).get("output_size_wh"), zoom.text
    assert zoom.all_image_paths(), "zoom 应产出新图"


def test_video_dims_declare_video_toolsets(monkeypatch):
    """视频维度声明的 agent 工具必须含抽帧工具——否则给了 zoom 也没有图可放大。

    程度判断型维度（整体质感/动态幅度/构图/运镜/表演/演进/可看性）刻意不给工具：
    抽帧放大会把判官的注意力引向局部，而这类维度要看整体。
    """
    monkeypatch.setattr(_toolsets, "_FFMPEG_OK", True)       # 只查声明，不受本机有无 ffmpeg 影响
    no_tool = set()
    for st in ("video", "episode"):
        for l1 in STAGE_DIMS[st]:
            for d in l1.get("L2", []):
                tools = _toolsets.resolve_agent_tools(d)
                if not tools:
                    no_tool.add(d["k"])
                    continue
                assert "video_extract_frame" in tools, f"{d['k']} 有工具却不能抽帧: {tools}"
    assert no_tool == {"V-A2", "V-D2", "V-F1", "V-F2", "V-F3", "MV-F3", "O-B3", "O-C1"}, no_tool


def test_video_tools_dropped_without_ffmpeg(monkeypatch):
    """本机没有 ffmpeg/ffprobe 时，video_* 工具从清单里摘掉，只剩图像工具，免得判官白调必然失败的工具。"""
    monkeypatch.setattr(_toolsets, "_FFMPEG_OK", False)
    assert _toolsets.resolve_agent_tools({"k": "V-B1", "agent_tools": "v_frame"}) == [
        "image_zoom_in_tool_reason", "image_draw_bbox_tool_reason"]


def test_agentic_prompt_tells_model_to_extract_frame_first(tmp_path, monkeypatch):
    """有本地视频时，多轮用法文案必须先讲「抽帧拿 img_idx」，否则模型会对着不存在的图放大；
    图阶段仍用「img_idx=0 为第一张图」的说法。"""
    monkeypatch.setenv("DRAMACHAIN_TMPDIR", str(tmp_path / "tmp"))
    questions = []

    async def call(client, adapter, config, q):
        questions.append(q.get("question") or "")
        return types.SimpleNamespace(response='{"score": 4, "confidence": 0.9, "tags": [], "reason": "ok"}',
                                     tool_calls=None, usage={}, assistant_message=None)

    async def prepare(client, config, q):
        return q

    monkeypatch.setattr(gateway, "get_call_handles",
                        lambda marker: (call, None, {"timeout": 5, "supports_video": True}, None))
    monkeypatch.setattr(gateway, "get_prepare_question", lambda: prepare)

    vid = tmp_path / "clip.mp4"
    vid.write_bytes(b"\x00" * 64)
    png = tmp_path / "frame.png"
    Image.new("RGB", (32, 32)).save(png)
    video = Sample(prompt_id="v_demo", stage="video", paradigm="fflf2v", shot_scope="single",
                   video_res_url=str(vid), meta_info={"has_dialogue": False})
    image = Sample(prompt_id="i_demo", stage="image", paradigm="fflf2v", shot_scope="single",
                   meta_info={"output_frames": [str(png)]})

    def dim(sample, key):
        return next(d for d in select_active_dims(sample) if d["k"] == key)

    async def run():
        judge = AgenticJudge(marker="fake-judge")
        try:
            local = types.SimpleNamespace(video_path=str(vid), shots=[], frames=[])
            v = await judge.judge_agentic(
                JudgeRequest(sample=video, dim=dim(video, "V-A1"), media=local),
                tool_names=["video_probe", "video_extract_frame", "image_zoom_in_tool_reason"])
            i = await judge.judge_agentic(JudgeRequest(sample=image, dim=dim(image, "I-A1")),
                                          tool_names=["image_zoom_in_tool_reason"])
            return v, i
        finally:
            await judge.aclose()

    v, i = asyncio.run(run())
    assert v.score == 4 and i.score == 4
    assert "先用 video_extract_frame 在指定时刻（秒）抽一帧" in questions[0]
    assert "它会返回该帧的 img_idx" in questions[0]
    assert "img_idx=0 为第一张图" in questions[1] and "video_extract_frame" not in questions[1]
