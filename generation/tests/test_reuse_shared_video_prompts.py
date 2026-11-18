"""复用上游产物时共享阶段（reuse-shared）的编排辅助逻辑测试。

覆盖 shared_batch._load_shot_descriptions_from_dir —— 共享阶段在不重跑 LLM
的前提下从盘上加载分镜列表，供 prepare_video_prompts 做视频提示词预备。

不触发任何真实 pipeline / API 调用，纯逻辑校验。
"""

import json
import os

import dramachain_agent.shared_batch as rsp


def _write_shot(shots_dir, idx, extra=None):
    d = os.path.join(shots_dir, str(idx))
    os.makedirs(d, exist_ok=True)
    payload = {
        "idx": idx,
        "is_last": False,
        "cam_idx": 0,
        "motion_desc": f"motion {idx}",
        "visual_desc": f"visual {idx}",
        "variation_type": "small",
        "variation_reason": "",
        "audio_desc": "",
    }
    if extra:
        payload.update(extra)
    with open(os.path.join(d, "shot_description.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)


def test_load_shot_descriptions_sorted_by_idx(tmp_path):
    wd = str(tmp_path)
    shots_dir = os.path.join(wd, "shots")
    # 故意乱序写入，并夹杂一个非数字目录
    for idx in (2, 0, 10, 1):
        _write_shot(shots_dir, idx)
    os.makedirs(os.path.join(shots_dir, "_notes"), exist_ok=True)

    out = rsp._load_shot_descriptions_from_dir(wd)
    assert [sd.idx for sd in out] == [0, 1, 2, 10]
    assert out[0].motion_desc == "motion 0"


def test_load_shot_descriptions_empty_when_no_shots(tmp_path):
    assert rsp._load_shot_descriptions_from_dir(str(tmp_path)) == []


def test_load_shot_descriptions_tolerates_extra_fields(tmp_path):
    """shot_description.json 含 _anchored_motion_desc / _resolved_ref_bundle 等额外字段
    （复用源遗留或预备产物）时仍能加载（Pydantic 忽略额外字段）。"""
    wd = str(tmp_path)
    shots_dir = os.path.join(wd, "shots")
    _write_shot(
        shots_dir, 0,
        extra={
            "_anchored_motion_desc": "锚点",
            "_resolved_ref_bundle": [{"path": "key_elements/s/front.png", "label": "s"}],
        },
    )
    out = rsp._load_shot_descriptions_from_dir(wd)
    assert len(out) == 1 and out[0].idx == 0


def test_shot_durations_in_reuse_copy_lists():
    """自适应分镜时长（shot_durations.json）必须随分镜一并复用，避免各分支重跑
    DurationEstimator（LLM 不确定）导致同一分镜视频时长在视频模型间漂移。"""
    import inspect
    from dramachain_agent import reuse
    assert "shot_durations.json" in reuse._REUSE_FRAMES_TOP_FILES
    assert "shot_durations.json" in inspect.getsource(rsp.copy_llm_artifacts)


def test_load_shot_descriptions_skips_corrupt_json(tmp_path):
    wd = str(tmp_path)
    shots_dir = os.path.join(wd, "shots")
    _write_shot(shots_dir, 0)
    bad = os.path.join(shots_dir, "1")
    os.makedirs(bad, exist_ok=True)
    with open(os.path.join(bad, "shot_description.json"), "w", encoding="utf-8") as f:
        f.write("{not json")
    out = rsp._load_shot_descriptions_from_dir(wd)
    assert [sd.idx for sd in out] == [0]
