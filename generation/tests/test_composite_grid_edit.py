"""grid2v / keyframe2v「编辑 prompt 重生成」核心应用逻辑单测。

只测不依赖真实图像 API / FastAPI 路由的纯函数：
- _detect_grid_route：路线判定
- _grid_dims_for_shot：网格维度推断（config → prompt → cuts 兜底）
- _apply_composite_grid_candidate：合成图候选应用（重切 panels + 更新 config +
  同步 first_frame + 清 FAILED）
- _apply_panel_candidate：关键帧候选应用（覆盖 panel + 更新 prompt json +
  panel_0 同步 first_frame）
"""

import json
import os

import pytest

PIL = pytest.importorskip("PIL")
from PIL import Image  # noqa: E402

pytest.importorskip("fastapi")
from dramachain_agent.web.routes.edit import (  # noqa: E402
    _apply_composite_grid_candidate,
    _apply_panel_candidate,
    _detect_grid_route,
    _grid_dims_for_shot,
)


def _make_png(path: str, w: int = 1536, h: int = 1024, color=(80, 90, 100)):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.new("RGB", (w, h), color).save(path)


def _write_json(path: str, data: dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)


def _read_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _make_shot(tmp_path, cuts_n=4, grid_config=None, cg_config=None, cg_prompt=None):
    sd = str(tmp_path)
    shot_dir = os.path.join(sd, "shots", "0")
    os.makedirs(shot_dir, exist_ok=True)
    desc = {
        "idx": 0,
        "internal_cuts": [{"cut_idx": i, "visual_desc": f"cut {i}"} for i in range(cuts_n)],
    }
    if grid_config is not None:
        desc["grid_config"] = grid_config
    if cg_config is not None:
        desc["composite_grid_config"] = cg_config
    _write_json(os.path.join(shot_dir, "shot_description.json"), desc)
    if cg_prompt is not None:
        _write_json(os.path.join(shot_dir, "composite_grid_prompt.json"), cg_prompt)
    return sd, shot_dir


# ── _detect_grid_route ────────────────────────────────────────

def test_detect_route_grid2v(tmp_path):
    _, shot_dir = _make_shot(tmp_path, cuts_n=4)
    assert _detect_grid_route(shot_dir) == "grid2v"


def test_detect_route_keyframe2v(tmp_path):
    _, shot_dir = _make_shot(tmp_path, cuts_n=4, grid_config={"_strategy": "keyframe2v"})
    assert _detect_grid_route(shot_dir) == "keyframe2v"


def test_detect_route_non_grid(tmp_path):
    _, shot_dir = _make_shot(tmp_path, cuts_n=1)  # <2 cuts
    assert _detect_grid_route(shot_dir) == ""


def _write_temp_config(sd, strategy):
    with open(os.path.join(sd, ".temp_config.yaml"), "w", encoding="utf-8") as f:
        f.write(f"composite_grid:\n  enabled: true\n  strategy: {strategy}\n")


def test_detect_route_failed_keyframe2v_via_task_config(tmp_path):
    # 失败 shot：无 grid_config，但任务级 strategy=keyframe2v → 应判定 keyframe2v
    sd, shot_dir = _make_shot(tmp_path, cuts_n=3)  # 无 grid_config
    _write_temp_config(sd, "keyframe2v")
    assert _detect_grid_route(shot_dir, sd) == "keyframe2v"


def test_detect_route_grid2v_via_task_config(tmp_path):
    sd, shot_dir = _make_shot(tmp_path, cuts_n=4)
    _write_temp_config(sd, "grid2v")
    assert _detect_grid_route(shot_dir, sd) == "grid2v"


# ── 自由编辑：内容审核拦截快速失败（不重试） ──

def test_free_edit_moderation_fail_fast():
    from dramachain_agent.utils.retry import retry_with_default_fallback, free_edit_no_moderation_retry
    from dramachain_agent.utils.exceptions import ContentModerationError

    class _Outcome:
        def __init__(self, exc):
            self._exc = exc

        @property
        def failed(self):
            return True

        def exception(self):
            return self._exc

    class _State:
        def __init__(self, exc, n):
            self.outcome = _Outcome(exc)
            self.attempt_number = n

    pred = retry_with_default_fallback()
    mod = ContentModerationError(message="blocked", retry_after_seconds=10.0)

    # 默认（pipeline 批量路径）：审核拦截在 moderation_attempts(3) 次内仍重试
    assert pred(_State(mod, 1)) is True
    assert pred(_State(mod, 3)) is True
    assert pred(_State(mod, 4)) is False

    # 自由编辑开关：审核拦截立即不重试；非审核异常不受影响
    tok = free_edit_no_moderation_retry.set(True)
    try:
        assert pred(_State(mod, 1)) is False
        assert pred(_State(RuntimeError("x"), 1)) is True
    finally:
        free_edit_no_moderation_retry.reset(tok)

    # reset 后恢复默认行为
    assert pred(_State(mod, 1)) is True


def test_free_edit_flag_propagates_through_new_loop():
    """复刻自由编辑真实执行结构：asyncio.to_thread → run_coro_in_new_loop（新事件
    循环）→ 协程内 set 开关 → 嵌套 await 读取。验证开关能被同一 task 上下文里的
    （底层重试判定处）读到，且不污染线程外主上下文。"""
    import asyncio
    from dramachain_agent.utils.retry import free_edit_no_moderation_retry

    async def _inner_reads_flag():
        return free_edit_no_moderation_retry.get()

    async def _gen():
        free_edit_no_moderation_retry.set(True)  # 在协程（task 上下文）内置位
        return await _inner_reads_flag()

    def _run_coro_in_new_loop(coro):
        loop = asyncio.new_event_loop()
        try:
            asyncio.set_event_loop(loop)
            return loop.run_until_complete(coro)
        finally:
            loop.close()

    def _worker():
        return _run_coro_in_new_loop(_gen())

    async def _main():
        return await asyncio.to_thread(_worker)

    got = asyncio.run(_main())
    assert got is True, "自由编辑开关未能传到嵌套 await 的读取处"
    # 线程外主上下文不受影响（默认 False）
    assert free_edit_no_moderation_retry.get() is False


# ── _grid_dims_for_shot ───────────────────────────────────────

def test_dims_from_config(tmp_path):
    _, shot_dir = _make_shot(
        tmp_path, cuts_n=4,
        cg_config={"grid_rows": 2, "grid_cols": 2, "cell_aspect_ratio": "9:16"},
    )
    rows, cols, n, cell = _grid_dims_for_shot(shot_dir)
    assert (rows, cols, n, cell) == (2, 2, 4, "9:16")


def test_dims_from_prompt_json(tmp_path):
    _, shot_dir = _make_shot(
        tmp_path, cuts_n=0,
        cg_prompt={"grid_rows": 3, "grid_cols": 3, "n_cuts": 9, "video_ratio": "16:9"},
    )
    rows, cols, n, cell = _grid_dims_for_shot(shot_dir)
    assert (rows, cols, n, cell) == (3, 3, 9, "16:9")


def test_dims_infer_from_cuts(tmp_path):
    _, shot_dir = _make_shot(tmp_path, cuts_n=4)  # no config/prompt
    rows, cols, n, _ = _grid_dims_for_shot(shot_dir)
    assert (rows, cols, n) == (2, 2, 4)


def test_dims_infer_9(tmp_path):
    _, shot_dir = _make_shot(tmp_path, cuts_n=9)
    rows, cols, n, _ = _grid_dims_for_shot(shot_dir)
    assert (rows, cols, n) == (3, 3, 9)


# ── _apply_composite_grid_candidate ───────────────────────────

def test_apply_composite_grid(tmp_path):
    sd, shot_dir = _make_shot(
        tmp_path, cuts_n=4,
        cg_config={"grid_rows": 2, "grid_cols": 2, "cell_aspect_ratio": "16:9"},
    )
    # 旧 FAILED 标记 + 旧的过期 panel 应被清理/覆盖
    with open(os.path.join(shot_dir, "frame_FAILED.txt"), "w") as f:
        f.write("moderation")
    _make_png(os.path.join(shot_dir, "grid_panels", "panel_9.png"), 100, 100)

    cand = os.path.join(shot_dir, "composite_grid_edits", "v1", "candidate_0.png")
    _make_png(cand)

    _apply_composite_grid_candidate(sd, shot_dir, 0, cand)

    assert os.path.isfile(os.path.join(shot_dir, "composite_grid.png"))
    assert os.path.isfile(os.path.join(shot_dir, "first_frame.png"))
    assert not os.path.exists(os.path.join(shot_dir, "frame_FAILED.txt"))
    # 过期 panel_9 被清理
    assert not os.path.exists(os.path.join(shot_dir, "grid_panels", "panel_9.png"))
    # 4 张 panel 生成
    for i in range(4):
        assert os.path.isfile(os.path.join(shot_dir, "grid_panels", f"panel_{i}.png"))
    cfg = _read_json(os.path.join(shot_dir, "shot_description.json"))["composite_grid_config"]
    assert len(cfg["cropped_panel_paths"]) == 4
    assert cfg["composite_image_path"].endswith("composite_grid.png")
    assert cfg["grid_rows"] == 2 and cfg["grid_cols"] == 2


# ── _apply_panel_candidate ────────────────────────────────────

def test_apply_panel_nonzero(tmp_path):
    sd, shot_dir = _make_shot(tmp_path, cuts_n=4, grid_config={"_strategy": "keyframe2v"})
    panels_dir = os.path.join(shot_dir, "grid_panels")
    _write_json(
        os.path.join(panels_dir, "panel_2_prompt.json"),
        {"text_prompt": "old", "reference_image_paths": ["a.png"], "cut_idx": 2},
    )
    with open(os.path.join(shot_dir, "frame_FAILED.txt"), "w") as f:
        f.write("x")
    cand = os.path.join(shot_dir, "panel_2_edits", "v1", "candidate_0.png")
    _make_png(cand, 512, 512)

    _apply_panel_candidate(sd, shot_dir, 0, 2, cand, "new prompt")

    assert os.path.isfile(os.path.join(panels_dir, "panel_2.png"))
    pp = _read_json(os.path.join(panels_dir, "panel_2_prompt.json"))
    assert pp["text_prompt"] == "new prompt"
    # 参考图字段被保留
    assert pp["reference_image_paths"] == ["a.png"]
    # panel_idx != 0 → 不动 first_frame
    assert not os.path.exists(os.path.join(shot_dir, "first_frame.png"))
    assert not os.path.exists(os.path.join(shot_dir, "frame_FAILED.txt"))


def test_apply_panel_zero_mirrors_first_frame(tmp_path):
    sd, shot_dir = _make_shot(tmp_path, cuts_n=4, grid_config={"_strategy": "keyframe2v"})
    panels_dir = os.path.join(shot_dir, "grid_panels")
    _write_json(os.path.join(panels_dir, "panel_0_prompt.json"), {"text_prompt": "old"})
    cand = os.path.join(shot_dir, "panel_0_edits", "v1", "candidate_0.png")
    _make_png(cand, 512, 512)

    _apply_panel_candidate(sd, shot_dir, 0, 0, cand, "new0")

    assert os.path.isfile(os.path.join(panels_dir, "panel_0.png"))
    assert os.path.isfile(os.path.join(shot_dir, "first_frame.png"))


def test_apply_panel_restore_original_samefile(tmp_path):
    # 「恢复原始版本」：src 就是 canonical panel_1.png 本身，不应抛 SameFileError
    sd, shot_dir = _make_shot(tmp_path, cuts_n=4, grid_config={"_strategy": "keyframe2v"})
    panels_dir = os.path.join(shot_dir, "grid_panels")
    canonical = os.path.join(panels_dir, "panel_1.png")
    _make_png(canonical, 512, 512)
    _write_json(os.path.join(panels_dir, "panel_1_prompt.json"), {"text_prompt": "orig"})

    _apply_panel_candidate(sd, shot_dir, 0, 1, canonical, "orig")

    assert os.path.isfile(canonical)
    assert _read_json(os.path.join(panels_dir, "panel_1_prompt.json"))["text_prompt"] == "orig"


def test_keyframe2v_missing_panels_detection(tmp_path):
    """keyframe2v shot 缺 panel 时应被完整性检查识别为缺失（修复「已完成」误判）。"""
    from dramachain_agent.pipelines.script2video_pipeline import Script2VideoPipeline

    pipe = Script2VideoPipeline.__new__(Script2VideoPipeline)
    pipe._multi_panel_strategy = "keyframe2v"
    pipe.working_dir = str(tmp_path)
    pipe._has_internal_cuts = lambda sd: True

    class _Shot:
        idx = 0
        internal_cuts = [{"cut_idx": 0}, {"cut_idx": 1}, {"cut_idx": 2}]

    panels_dir = os.path.join(str(tmp_path), "shots", "0", "grid_panels")
    _make_png(os.path.join(panels_dir, "panel_0.png"), 100, 100)
    _make_png(os.path.join(panels_dir, "panel_2.png"), 100, 100)  # panel_1 缺失

    assert pipe._keyframe2v_missing_panels(_Shot()) == ["panel_1"]

    coll = pipe._collect_missing_required_frames([_Shot()])
    assert coll and coll[0]["shot_idx"] == 0
    assert "panel_1" in coll[0]["missing_frame_types"]

    # 全部齐全 → 不缺失
    _make_png(os.path.join(panels_dir, "panel_1.png"), 100, 100)
    assert pipe._keyframe2v_missing_panels(_Shot()) == []
    assert pipe._collect_missing_required_frames([_Shot()]) == []

    # 非 keyframe2v 策略 → 不走 panel 校验
    pipe._multi_panel_strategy = "grid2v"
    os.remove(os.path.join(panels_dir, "panel_1.png"))
    assert pipe._keyframe2v_missing_panels(_Shot()) == []


def test_apply_composite_restore_original_samefile(tmp_path):
    # 「恢复原始版本」：src 就是 canonical composite_grid.png 本身，不应抛 SameFileError
    sd, shot_dir = _make_shot(
        tmp_path, cuts_n=4,
        cg_config={"grid_rows": 2, "grid_cols": 2, "cell_aspect_ratio": "16:9"},
    )
    composite = os.path.join(shot_dir, "composite_grid.png")
    _make_png(composite)

    _apply_composite_grid_candidate(sd, shot_dir, 0, composite)

    assert os.path.isfile(composite)
    for i in range(4):
        assert os.path.isfile(os.path.join(shot_dir, "grid_panels", f"panel_{i}.png"))


# ── 失败态兜底：无 panel 的 keyframe2v 也能重建可编辑 prompt+参考图 ──

def test_reconstruct_panel_prompts_force_without_panels(tmp_path):
    from dramachain_agent.web.routes.artifacts import _reconstruct_panel_prompts

    sd = str(tmp_path)
    shot_dir = os.path.join(sd, "shots", "0")
    os.makedirs(shot_dir, exist_ok=True)
    # 角色肖像（front）
    front = os.path.join(sd, "character_portraits", "0_A", "front.png")
    _make_png(front, 256, 256)
    _write_json(os.path.join(sd, "characters.json"), [{"identifier_in_scene": "A"}])
    _write_json(
        os.path.join(sd, "character_portraits_registry.json"),
        {"A": {"front": {"path": front}}},
    )
    shot_desc = {
        "idx": 0,
        "ff_vis_char_idxs": [0],
        "internal_cuts": [
            {"cut_idx": 0, "visual_desc": "镜头一", "vis_char_idxs": [0]},
            {"cut_idx": 1, "visual_desc": "镜头二", "vis_char_idxs": [0]},
        ],
    }
    _write_json(os.path.join(shot_dir, "shot_description.json"), shot_desc)

    # 失败态：grid_panels 目录不存在、无 grid_config、无 panel png
    out = _reconstruct_panel_prompts(sd, shot_dir, shot_desc, force_keyframe2v=True)
    assert len(out) == 2
    assert "镜头一" in out[0]["text_prompt"]
    assert "镜头二" in out[1]["text_prompt"]
    # 参考图重建出角色肖像
    assert out[0]["reference_images"], "应重建出角色参考图"

    # 非 force 且无 panel → 不重建
    assert _reconstruct_panel_prompts(sd, shot_dir, shot_desc, force_keyframe2v=False) == []
