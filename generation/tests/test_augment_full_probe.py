"""增补模型对比（augment）逻辑测试。

覆盖 web/series_runner.py 新增的：
- find_full_probes：按（归档 + 生成模式）过滤 full_probe 候选；
- add_series_combo：去重 + 追加新组合 + 调度续跑（不动系列原有 config / 复用字段）；
- augment_full_probe：按类型路由（llm→①、image→②、video→匹配时长桶的③），
  含视频跨时长桶 skip、缺失阶段复用上游新建。

不触发任何真实 pipeline / API 调用：monkeypatch 持久化与调度，纯逻辑校验。
真实视频组件 YAML 仅用于时长桶计算（seedance_2_5=30s、wan_3_0=30s、minimax_h3=15s）。
"""

import asyncio

import pytest

pytest.importorskip("fastapi")
from dramachain_agent.web import series_runner as s

V_SEEDANCE = "seedance_2_5.yaml"   # dur 30
V_WAN = "wan_3_0.yaml"             # dur 30
V_MINIMAX = "minimax_h3.yaml"      # dur 15


# ─────────────────────────── find_full_probes ───────────────────────────

def test_find_full_probes_filters_by_archive_and_mode(monkeypatch):
    probes = [
        {"probe_id": "p1", "archive": "剧A", "series_name": "剧A", "status": "completed",
         "config": {}, "stages": {}},  # 标准
        {"probe_id": "p2", "archive": "剧A", "series_name": "剧A·grid", "status": "completed",
         "config": {"composite_grid_enabled": True}, "stages": {}},  # grid
        {"probe_id": "p3", "archive": "剧B", "series_name": "剧B", "status": "running",
         "config": {}, "stages": {}},  # 别的归档
    ]
    monkeypatch.setattr(s, "list_full_probes", lambda: probes)

    # 标准模式（"" / "standard" / None 都归一为标准）
    for mode in ("", "standard", None):
        out = s.find_full_probes("剧A", mode)
        assert [p["probe_id"] for p in out] == ["p1"], mode

    # grid 模式
    assert [p["probe_id"] for p in s.find_full_probes("剧A", "grid")] == ["p2"]
    # 别的归档
    assert [p["probe_id"] for p in s.find_full_probes("剧B", "")] == ["p3"]
    # 无匹配
    assert s.find_full_probes("剧C", "") == []


# ─────────────────────────── add_series_combo ───────────────────────────

def _series_rec():
    """阶段②图像模型对比系列：含复用源字段（augment 新组合应继承）。"""
    return {
        "series_id": "sid2",
        "combos": [
            {"llm": "fl.yaml", "image": "img_a.yaml", "videos": ["ph.yaml"],
             "shared": False, "video": "ph"},
        ],
        "config": {
            "llm": ["fl.yaml"], "image": ["img_a.yaml"], "video": ["ph.yaml"],
            "benchmark_dim": "image",
            "reuse_from_series": "sid1", "reuse_from_combo": "fl×fi×ph", "reuse_stage": "llm_text",
        },
        "status": "completed",
    }


def test_add_series_combo_dedup_and_append(monkeypatch):
    state = {"rec": _series_rec()}
    saved = {}
    monkeypatch.setattr(s, "load_series", lambda sid: state["rec"])
    monkeypatch.setattr(s, "_save_series", lambda rec: saved.update(rec=rec))
    monkeypatch.setattr(s, "_recompute_series_status", lambda sid: None)

    async def _noop(*a, **k):
        return True
    monkeypatch.setattr(s, "_run_single_combo", _noop)

    async def _run():
        # 已存在组合（同 llm×image×video）→ 去重，不追加、不调度。
        dup = s.add_series_combo("sid2", "fl.yaml", "img_a.yaml", "ph.yaml")
        assert dup["added"] is False
        assert len(state["rec"]["combos"]) == 1

        # 新图像模型 → 追加为新组合（固定 LLM=fl、占位 video=ph，仅 image 变）。
        res = s.add_series_combo("sid2", "fl.yaml", "img_b.yaml", "ph.yaml")
        assert res["added"] is True
        await asyncio.sleep(0)  # 让 create_task 起步
        return res

    res = asyncio.run(_run())

    combos = state["rec"]["combos"]
    assert len(combos) == 2
    new = combos[-1]
    assert new["llm"] == "fl.yaml" and new["image"] == "img_b.yaml" and new["videos"] == ["ph.yaml"]
    assert new["shared"] is False
    # 复用字段「继承」：新组合落在同一系列下，系列 config 的 reuse 源未被改动 →
    # _submit_episode 会按同一 reuse 源复用，与第一批同源、prompt 一致。
    cfg = state["rec"]["config"]
    assert cfg["reuse_from_series"] == "sid1"
    assert cfg["reuse_from_combo"] == "fl×fi×ph"
    assert cfg["reuse_stage"] == "llm_text"


# ─────────────────────────── augment_full_probe ───────────────────────────

def _probe_rec(stages):
    return {
        "probe_id": "pX", "kind": "full_pipeline_probe", "archive": "剧A",
        "series_name": "剧A", "fixed_llm": "fl.yaml", "fixed_image": "fi.yaml",
        "llm": ["fl.yaml"], "image": ["fi.yaml"], "video": [V_SEEDANCE],
        "config": {}, "status": "completed", "stages": stages,
    }


def _stage_series_cfg(stage):
    """各阶段系列 config（augment 合并时据此取固定组件）。"""
    if stage == "llm":
        return {"llm": ["fl.yaml", "other_llm.yaml"], "image": ["fi.yaml"], "video": ["ph.yaml"]}
    if stage == "image":
        return {"llm": ["fl.yaml"], "image": ["fi.yaml", "other_img.yaml"], "video": ["ph.yaml"]}
    return {"llm": ["fl.yaml"], "image": ["fi.yaml"], "video": [V_SEEDANCE]}


def test_augment_routes_by_type(monkeypatch):
    stages = {
        "llm": {"series_id": "s_llm"},
        "image": {"series_id": "s_img"},
        "video": {"series_id": "s_vid"},
    }
    probe = _probe_rec(stages)
    monkeypatch.setattr(s, "load_full_probe", lambda pid: probe)
    monkeypatch.setattr(s, "_save_full_probe", lambda rec: None)

    _series_by_sid = {
        "s_llm": {"series_id": "s_llm", "config": _stage_series_cfg("llm")},
        "s_img": {"series_id": "s_img", "config": _stage_series_cfg("image")},
        "s_vid": {"series_id": "s_vid", "config": _stage_series_cfg("video")},
    }
    monkeypatch.setattr(s, "load_series", lambda sid: _series_by_sid.get(sid))

    calls = []
    monkeypatch.setattr(s, "add_series_combo",
                        lambda sid, l, i, v: (calls.append((sid, l, i, v))
                                              or {"added": True, "combo_label": f"{l}×{i}×{v}",
                                                  "series_id": sid}))

    out = s.augment_full_probe("pX", {
        "llm": ["new_llm.yaml"], "image": ["new_img.yaml"], "video": [V_WAN],
    })
    by_type = {r["type"]: r for r in out["results"]}
    assert by_type["llm"]["action"] == "merged"
    assert by_type["image"]["action"] == "merged"
    assert by_type["video"]["action"] == "merged"

    # llm aug：变量=LLM，固定 image=fi、占位 video=ph（取阶段①系列 cfg 的固定项）。
    assert ("s_llm", "new_llm.yaml", "fi.yaml", "ph.yaml") in calls
    # image aug：固定 llm=fl、占位 video=ph，仅 image 变。
    assert ("s_img", "fl.yaml", "new_img.yaml", "ph.yaml") in calls
    # video aug：固定 llm=fl、固定 image=fi，仅 video 变（同 30s 桶 → 并入）。
    assert ("s_vid", "fl.yaml", "fi.yaml", V_WAN) in calls


def test_augment_video_cross_bucket_skips(monkeypatch):
    """视频阶段只一个桶(30s)；增补 15s 桶视频 → 无匹配桶 → skip，不并入。"""
    stages = {"video": {"series_id": "s_vid"}}
    probe = _probe_rec(stages)
    monkeypatch.setattr(s, "load_full_probe", lambda pid: probe)
    monkeypatch.setattr(s, "_save_full_probe", lambda rec: None)
    monkeypatch.setattr(s, "load_series",
                        lambda sid: {"series_id": "s_vid", "config": _stage_series_cfg("video")})

    called = []
    monkeypatch.setattr(s, "add_series_combo",
                        lambda *a: called.append(a) or {"added": True, "combo_label": "x", "series_id": "s_vid"})

    out = s.augment_full_probe("pX", {"video": [V_MINIMAX]})  # 15s，与 30s 桶不符
    assert out["results"][0]["action"] == "skip"
    assert "时长桶" in out["results"][0]["reason"]
    assert called == []  # 未并入


def test_augment_missing_image_stage_creates(monkeypatch):
    """图像阶段缺失但①LLM 阶段存在 → 复用①固定上游新建图像阶段系列。"""
    stages = {"llm": {"series_id": "s_llm"}}  # 无 image 阶段
    probe = _probe_rec(stages)
    monkeypatch.setattr(s, "load_full_probe", lambda pid: probe)
    monkeypatch.setattr(s, "_save_full_probe", lambda rec: None)
    monkeypatch.setattr(
        s, "load_series",
        lambda sid: {"series_id": "s_llm", "config": _stage_series_cfg("llm")} if sid == "s_llm" else None)

    created = {}

    def _fake_create_series(req):
        created["req"] = req
        return {"series_id": "s_img_new"}
    monkeypatch.setattr(s, "create_series", _fake_create_series)

    out = s.augment_full_probe("pX", {"image": ["new_img.yaml"]})
    assert out["results"][0]["action"] == "created"
    assert out["results"][0]["series_id"] == "s_img_new"
    # 新建图像阶段须复用①固定组合的 llm_text。
    req = created["req"]
    assert req.reuse_from_series == "s_llm"
    assert req.reuse_stage == "llm_text"
    assert req.benchmark_dim == "image"
    assert req.image == ["new_img.yaml"]
    assert req.llm == ["fl.yaml"]
    # probe.stages 已回写新阶段。
    assert probe["stages"]["image"]["series_id"] == "s_img_new"
