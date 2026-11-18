"""全流程对比「固定组合完成即提前放行下游」的等待闸门测试。

覆盖 web/series_runner.py 的 ``_wait_stage_release``：
- 有下游段（require_combo 非空）：固定组合全集成功即提前放行，不等仍在跑的对比候选；
- 末段（require_combo=None）：等齐整段系列后按整段成功判定；
- 固定组合失败 / 整段先结束：按 (整段成功 or 固定组合成功) 兜底；
- 该段已完成（t=None）：立即按固定组合 / 整段判定。

纯逻辑校验：monkeypatch ``load_series``，用真实 asyncio 任务模拟「整段系列仍在跑」，
不触发任何 pipeline / API 调用。
"""

import asyncio

import pytest

pytest.importorskip("fastapi")
from dramachain_agent.web import series_runner as s

_COMBO = "gpt×img×vid"


def _rec(status="running", combo_done=False, combo=_COMBO):
    """构造一条单集系列记录。combo_done=True 表示该固定组合那一集已成功。"""
    return {
        "episode_ids": ["ep1"],
        "status": status,
        "runs": {
            combo: [{"episode": 1, "status": "completed" if combo_done else "running",
                     "task_id": "t1"}],
        },
    }


# 产物可解析的占位候选：放行闸门现在是「产物级」就绪判定（_combo_release_ready），
# 会对每个成功集调用 _resolve_finished_candidate。纯逻辑测试里 patch 它为恒真即可。
_DUMMY_CAND = {"candidate_id": "t1::sub", "working_dir": "/tmp/x", "task_name": "t1/sub"}


def _patch_products_ready(monkeypatch):
    monkeypatch.setattr(s, "_resolve_finished_candidate", lambda tid: _DUMMY_CAND)


def test_early_release_while_other_candidate_running(monkeypatch):
    """固定组合就绪后立即放行，整段（慢候选）仍在后台跑、不被等待。"""
    state = {"rec": _rec(status="running", combo_done=False)}
    monkeypatch.setattr(s, "load_series", lambda sid: state["rec"])
    _patch_products_ready(monkeypatch)

    async def _run():
        async def _slow_series():
            await asyncio.sleep(10)  # 模拟慢候选 kimi 仍在跑
        t = asyncio.create_task(_slow_series())

        async def _flip_combo_ready():
            await asyncio.sleep(0.02)
            state["rec"] = _rec(status="running", combo_done=True)
        flipper = asyncio.create_task(_flip_combo_ready())

        ok = await asyncio.wait_for(
            s._wait_stage_release("sid", t, _COMBO, poll_sec=0.005), timeout=2.0)

        running_still = not t.done()
        for x in (t, flipper):
            x.cancel()
            try:
                await x
            except asyncio.CancelledError:
                pass
        return ok, running_still

    ok, running_still = asyncio.run(_run())
    assert ok is True            # 提前放行
    assert running_still is True  # 没有等慢候选跑完


def test_last_stage_awaits_whole_series(monkeypatch):
    """末段 require_combo=None：必须等齐整段，按整段成功判定。"""
    state = {"rec": _rec(status="running", combo_done=True)}
    monkeypatch.setattr(s, "load_series", lambda sid: state["rec"])

    async def _run():
        async def _finish_series():
            await asyncio.sleep(0.02)
            state["rec"] = _rec(status="completed", combo_done=True)
        t = asyncio.create_task(_finish_series())
        ok = await asyncio.wait_for(
            s._wait_stage_release("sid", t, None, poll_sec=0.005), timeout=2.0)
        return ok, t.done()

    ok, done = asyncio.run(_run())
    assert ok is True
    assert done is True  # 末段等齐整段


def test_no_release_when_fixed_combo_fails(monkeypatch):
    """固定组合始终未成功、整段以 partial_error 结束 → 不放行。"""
    state = {"rec": _rec(status="running", combo_done=False)}
    monkeypatch.setattr(s, "load_series", lambda sid: state["rec"])

    async def _run():
        async def _fail_series():
            await asyncio.sleep(0.02)
            state["rec"] = {
                "episode_ids": ["ep1"],
                "status": "partial_error",
                "runs": {_COMBO: [{"episode": 1, "status": "error"}]},
            }
        t = asyncio.create_task(_fail_series())
        ok = await asyncio.wait_for(
            s._wait_stage_release("sid", t, _COMBO, poll_sec=0.005), timeout=2.0)
        return ok, t.done()

    ok, done = asyncio.run(_run())
    assert ok is False
    assert done is True


def test_release_immediately_when_stage_already_done(monkeypatch):
    """该段已完成（t=None）且固定组合成功 → 立即放行。"""
    state = {"rec": _rec(status="completed", combo_done=True)}
    monkeypatch.setattr(s, "load_series", lambda sid: state["rec"])
    _patch_products_ready(monkeypatch)

    async def _run():
        return await s._wait_stage_release("sid", None, _COMBO, poll_sec=0.005)

    assert asyncio.run(_run()) is True


def test_no_release_until_reuse_products_resolvable(monkeypatch):
    """回归：固定组合 run-entry 已成功，但复用产物尚不可解析（_resolve_finished_candidate
    返回 None）时**不得放行**下游；产物可解析后才放行。

    复现已修复的竞态：原闸门只看 run-entry 状态即放行，导致下游 _submit_episode 解析复用源
    时抛「复用源第 N 集尚未完成（缺产物）」并硬失败（task_id=None、不可自愈）。
    """
    state = {"rec": _rec(status="running", combo_done=True), "ready": False}
    monkeypatch.setattr(s, "load_series", lambda sid: state["rec"])
    monkeypatch.setattr(
        s, "_resolve_finished_candidate",
        lambda tid: (_DUMMY_CAND if state["ready"] else None),
    )

    async def _run():
        async def _long_series():
            await asyncio.sleep(10)  # 整段仍在后台跑
        t = asyncio.create_task(_long_series())

        # 闸门此刻不应放行：run-entry 成功但产物未就绪
        early = s._combo_release_ready("sid", _COMBO)

        async def _flip_products_ready():
            await asyncio.sleep(0.02)
            state["ready"] = True
        flipper = asyncio.create_task(_flip_products_ready())

        ok = await asyncio.wait_for(
            s._wait_stage_release("sid", t, _COMBO, poll_sec=0.005), timeout=2.0)
        for x in (t, flipper):
            x.cancel()
            try:
                await x
            except asyncio.CancelledError:
                pass
        return early, ok

    early, ok = asyncio.run(_run())
    assert early is False  # 产物未就绪前不放行
    assert ok is True      # 产物就绪后放行
