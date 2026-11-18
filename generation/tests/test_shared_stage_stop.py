"""LLM+Image 共享阶段最多跑到帧图，视频由各视频分支用自己的视频模型生成。

共享目录会整体复制到每个视频分支，分支按断点机制跳过已有产物：共享阶段一旦生成视频，所有视频
分支拿到的都是第一个视频模型的视频。覆盖首跑、续跑重跑共享阶段与续跑重建分支三条路径；共享阶段与
分支执行都用替身，不调用任何 API。
"""

import argparse
import asyncio
import json
import os

import pytest

from dramachain_agent import shared_batch

LLM, IMAGE, VIDEOS = "gpt_5_5.yaml", "nano_banana_2.yaml", ("veo_3_1.yaml", "seedance_2_5.yaml")
SCRIPT_ID = "sample_001"
BRANCHES = {
    f"gpt_5_5-nano_banana_2-veo_3_1__{SCRIPT_ID}": ("veo_3_1.yaml", "videos"),
    f"gpt_5_5-nano_banana_2-seedance_2_5__{SCRIPT_ID}": ("seedance_2_5.yaml", "videos"),
}
FRAME_STAGE = (
    "storyboard.json",
    "shots/0/shot_description.json",
    "shots/0/first_frame.png",
    "shots/0/grid_panels/panel_0.png",
    "shots/1/shot_description.json",
    "shots/1/transition_video_from_shot_0.mp4",
)
VIDEO_STAGE = (
    "final_video.mp4",
    "selection.json",
    "shots/0/video.mp4",
    "shots/0/video_candidates",
    "shots/0/video_FAILED.txt",
    "shots/1/inherit_candidates",
)


@pytest.mark.parametrize("requested, expected", [
    (None, "frames"),
    ("llm_text", "llm_text"),
    ("characters", "characters"),
    ("frames", "frames"),
    ("videos", "frames"),
    ("final", "frames"),
])
def test_shared_stage_stop_is_capped_at_frames(requested, expected):
    assert shared_batch.shared_stage_stop(requested) == expected


def _touch(path, data=b"x"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)


def _write_shared_dir(shared_dir, *, with_videos=False):
    """帧图阶段产物；with_videos 时再放一份视频阶段产物（封顶之前跑到 videos 的共享目录会有）。"""
    for rel in FRAME_STAGE:
        _touch(os.path.join(shared_dir, rel), b"{}" if rel.endswith(".json") else b"x")
    if with_videos:
        _touch(os.path.join(shared_dir, "final_video.mp4"))
        _touch(os.path.join(shared_dir, "selection.json"), b"{}")
        _touch(os.path.join(shared_dir, "shots/0/video.mp4"))
        _touch(os.path.join(shared_dir, "shots/0/video_candidates/video_0.mp4"))
        _touch(os.path.join(shared_dir, "shots/0/video_FAILED.txt"))
        _touch(os.path.join(shared_dir, "shots/1/inherit_candidates/seg_0.png"))


def _copied(branch_dir):
    """(缺失的帧图阶段产物, 被复制过来的视频阶段产物)，两者都应为空。"""
    missing = [rel for rel in FRAME_STAGE if not os.path.exists(os.path.join(branch_dir, rel))]
    leaked = [rel for rel in VIDEO_STAGE if os.path.exists(os.path.join(branch_dir, rel))]
    return missing, leaked


class _Recorder:
    def __init__(self):
        self.shared_stops = []
        self.branches = {}
        self.copies = {}


@pytest.fixture
def recorder(monkeypatch):
    rec = _Recorder()

    async def fake_shared_stage(llm_file, image_file, video_file, script, requirement, style, shared_dir,
                                stop_after_stage="frames", **kwargs):
        rec.shared_stops.append(stop_after_stage)
        _write_shared_dir(shared_dir)

    # 断言放在测试函数里：续跑路径用 gather(return_exceptions=True) 收集分支结果，替身里抛出的异常会被吞掉
    async def fake_run_single_task(*, config, working_dir, task_label, stop_after_stage=None, **kwargs):
        rec.branches[os.path.basename(working_dir)] = (config["_component_sources"]["video"], stop_after_stage)
        rec.copies[os.path.basename(working_dir)] = _copied(working_dir)
        return {"task": task_label, "status": "ok", "elapsed": 0, "completed_stage": stop_after_stage,
                "stopped_early": False, "report_path": None, "requested_stop_stage": stop_after_stage}

    monkeypatch.setattr(shared_batch, "_run_shared_llm_image", fake_shared_stage)
    monkeypatch.setattr(shared_batch, "run_single_task", fake_run_single_task)
    return rec


def test_copy_llm_image_artifacts_leaves_video_stage_outputs_behind(tmp_path):
    shared, branch = str(tmp_path / f"_shared__{SCRIPT_ID}"), str(tmp_path / "branch")
    _write_shared_dir(shared, with_videos=True)
    shared_batch.copy_llm_image_artifacts(shared, branch)
    assert _copied(branch) == ([], [])


def test_first_run_stops_shared_stage_at_frames(tmp_path, recorder):
    async def run():
        return await shared_batch._process_single_script(
            script_id=SCRIPT_ID, script_text="剧本", llm_list=[LLM], image_list=[IMAGE], video_list=list(VIDEOS),
            split_point="llm_image", batch_dir=str(tmp_path), semaphore=asyncio.Semaphore(1),
            style="", requirement="", do_export=False, stop_after_stage="videos", keep_shared=True,
        )

    results = asyncio.run(run())
    assert recorder.shared_stops == ["frames"]
    assert recorder.branches == BRANCHES
    assert recorder.copies == {name: ([], []) for name in BRANCHES}
    assert [r["status"] for r in results] == ["ok", "ok"]


def _write_batch(batch_dir, shared_state):
    """split=llm_image 的批次：共享目录里残留视频阶段产物，分支目录都不在。"""
    meta = {"llm_list": [LLM], "image_list": [IMAGE], "video_list": list(VIDEOS), "split_point": "llm_image",
            "style": "", "language": "", "requirement": "", "keep_shared": True,
            "scripts": [[SCRIPT_ID, "剧本", []]]}
    with open(os.path.join(batch_dir, "_batch_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False)
    shared = os.path.join(batch_dir, f"_shared__{SCRIPT_ID}")
    _write_shared_dir(shared, with_videos=True)
    with open(os.path.join(shared, ".pipeline_run_state.json"), "w", encoding="utf-8") as f:
        json.dump({"state": shared_state}, f)


def _resume(batch_dir):
    args = argparse.Namespace(resume=str(batch_dir), parallel=1, export=None, no_report=True,
                              stop_after_stage="videos")
    asyncio.run(shared_batch._run_resume(args))


def test_resume_rebuilds_branches_without_shared_videos(tmp_path, recorder):
    _write_batch(str(tmp_path), shared_state="success")
    _resume(tmp_path)
    assert recorder.shared_stops == []
    assert recorder.branches == BRANCHES
    assert recorder.copies == {name: ([], []) for name in BRANCHES}


def test_resume_reruns_failed_shared_stage_only_up_to_frames(tmp_path, recorder):
    _write_batch(str(tmp_path), shared_state="error")
    _resume(tmp_path)
    assert recorder.shared_stops == ["frames"]
    assert recorder.branches == BRANCHES
    assert recorder.copies == {name: ([], []) for name in BRANCHES}
