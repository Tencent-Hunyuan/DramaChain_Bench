"""图像模型对比继承判定统一：同 (series, episode) 只算一次推荐、跨图像模型按前序集位置重映射。

覆盖 web/series_runner：
- _remap_recommendation_to_prior：按位置把 source_task_id 重映射；src==dst / None 直通。
- _recommend_shared：同 key 只调一次底层 _recommend，并发组合共享同一结果。
"""

import asyncio

import pytest

pytest.importorskip("fastapi")
from dramachain_agent.web import series_runner as sr
from dramachain_agent.interfaces.inherited_assets import (
    AssetReuseRecommendation, CharacterRec, KeyElementRec, RefImageRec, StyleRec,
)


def _rec(src_cid):
    return AssetReuseRecommendation(
        characters=[CharacterRec(source_name="林夏", source_task_id=src_cid,
                                 recommended_carry=True, recommended_regenerate_portrait=True)],
        key_elements=[KeyElementRec(source_name="茶馆", source_task_id=src_cid,
                                    recommended_carry=True)],
        script_reference_images=[RefImageRec(source_task_id=src_cid, source_index=0,
                                             recommended_carry=True)],
        style=StyleRec(recommended_source_task_id=src_cid),
    )


def test_remap_by_position():
    rec = _rec("A_ep1")
    out = sr._remap_recommendation_to_prior(rec, ["A_ep1"], ["B_ep1"])
    assert out.characters[0].source_task_id == "B_ep1"
    assert out.key_elements[0].source_task_id == "B_ep1"
    assert out.script_reference_images[0].source_task_id == "B_ep1"
    assert out.style.recommended_source_task_id == "B_ep1"
    # 决策保留（重生成标记不变）
    assert out.characters[0].recommended_regenerate_portrait is True
    # 原对象未被改（深拷贝）
    assert rec.characters[0].source_task_id == "A_ep1"


def test_remap_identity_when_same_cids():
    rec = _rec("A_ep1")
    assert sr._remap_recommendation_to_prior(rec, ["A_ep1"], ["A_ep1"]) is rec


def test_remap_none_passthrough():
    assert sr._remap_recommendation_to_prior(None, ["A"], ["B"]) is None


def test_remap_unmapped_kept():
    rec = _rec("UNKNOWN")
    out = sr._remap_recommendation_to_prior(rec, ["A_ep1"], ["B_ep1"])
    # 映射不到 → 原样保留（_build_manifest 的 by_cid 校验后续会过滤）
    assert out.characters[0].source_task_id == "UNKNOWN"


def test_recommend_shared_computes_once(monkeypatch):
    sr._recommend_share_cache.clear()
    calls = {"n": 0}

    async def _fake_recommend(sources, script, recap, llm):
        calls["n"] += 1
        await asyncio.sleep(0.01)
        return _rec(sources[0]["candidate_id"])

    monkeypatch.setattr(sr, "_recommend", _fake_recommend)

    async def _run():
        # 两个图像模型组合（不同前序集候选）并发请求同一 (series, ep)
        sources_a = [{"candidate_id": "A_ep1", "working_dir": "/a", "task_name": "A"}]
        sources_b = [{"candidate_id": "B_ep1", "working_dir": "/b", "task_name": "B"}]
        ra, rb = await asyncio.gather(
            sr._recommend_shared("series1", 2, sources_a, "script", None, "llm"),
            sr._recommend_shared("series1", 2, sources_b, "script", None, "llm"),
        )
        return ra, rb

    ra, rb = asyncio.run(_run())
    # 底层只调一次
    assert calls["n"] == 1
    # 两组合拿到同一缓存结果（src_cids 为首个计算者的前序集）
    rec_a, src_a = ra
    rec_b, src_b = rb
    assert src_a == src_b  # 同一缓存
    assert rec_a is rec_b
    sr._recommend_share_cache.clear()


def test_recommend_shared_different_episode_recomputes(monkeypatch):
    sr._recommend_share_cache.clear()
    calls = {"n": 0}

    async def _fake_recommend(sources, script, recap, llm):
        calls["n"] += 1
        return _rec(sources[0]["candidate_id"])

    monkeypatch.setattr(sr, "_recommend", _fake_recommend)

    async def _run():
        s = [{"candidate_id": "A_ep1", "working_dir": "/a", "task_name": "A"}]
        await sr._recommend_shared("series1", 2, s, "x", None, "llm")
        await sr._recommend_shared("series1", 3, s, "x", None, "llm")

    asyncio.run(_run())
    assert calls["n"] == 2  # 不同集各算一次
    sr._recommend_share_cache.clear()
