"""端到端冒烟测试（全部离线）：维度门控、核查清单、随附媒体规则、多轮判分收尾、媒体体积控制、
取证缓存与串行、mock 全链路与聚合口径。"""
import asyncio
import os
import threading
import time

import pytest
from PIL import Image

from dramachain import scoring
from dramachain.agents.master import review_sample
from dramachain.agents.tools import media, routing
from dramachain.contract import Sample
from dramachain.judges import agentic, get_judge
from dramachain.judges.agentic import AgenticJudge
from dramachain.judges.base import JudgeRequest
from dramachain.llm import gateway
from dramachain.schema import select_active_dims
from dramachain.schema.registry import STAGE_DIMS

MB = 1024 * 1024


def _keys(sample):
    return {d["k"] for d in select_active_dims(sample)}


def _l2(stages):
    return [d for st in stages for l1 in STAGE_DIMS[st] for d in l1.get("L2", [])]


def test_gating_video_single_dialogue():
    s = Sample(prompt_id="t1", stage="video", paradigm="multiref2v", shot_scope="single",
               meta_info={"has_dialogue": True})
    keys = _keys(s)
    assert "V-A1" in keys and "V-B1" in keys
    assert "V-B3" not in keys          # 帧图遵循仅 fflf2v/grid2v → 屏蔽
    assert "V-E1" in keys              # has_dialogue → 启用语音
    assert all(not k.startswith("MV-") for k in keys)  # single 不含跨shot


def test_gating_no_dialogue_masks_audio():
    s = Sample(prompt_id="t2", stage="video", paradigm="fflf2v", shot_scope="single",
               meta_info={"has_dialogue": False})
    keys = _keys(s)
    assert "V-E1" not in keys and "V-E2" not in keys
    assert "V-B3" in keys              # fflf2v → 帧图遵循启用
    # 标注说没有台词、输入文本里却有对白 → 以文本为准，语音维度照常评
    quoted = Sample(prompt_id="t2q", stage="video", paradigm="fflf2v", shot_scope="single",
                    prompt="她低声说：「走吧。」", meta_info={"has_dialogue": False})
    assert "V-E1" in _keys(quoted)


def test_cross_scope_uses_mv_dims():
    s = Sample(prompt_id="t3", stage="video", paradigm="fflf2v", shot_scope="cross",
               meta_info={"has_dialogue": True})
    keys = _keys(s)
    assert "MV-C1" in keys and "MV-D4" in keys
    assert "V-A1" not in keys


def test_gating_single_img_masks_id():
    """普通单图（1 张生成图）→ 跨图一致组 I-D 整组置 N/A；多图 / 宫格图 → 启用。"""
    single = Sample(prompt_id="i1", stage="image", paradigm="fflf2v", shot_scope="single",
                    meta_info={"output_frames": ["a.png"]})
    keys = _keys(single)
    assert not any(k.startswith("I-D") for k in keys)   # 单图 → I-D 全部不适用
    assert "I-A1" in keys and "I-B1" in keys            # 其余单图维度照常评

    multi = Sample(prompt_id="i2", stage="image", paradigm="keyframe2v", shot_scope="single",
                   meta_info={"output_frames": ["a.png", "b.png", "c.png"]})
    mkeys = _keys(multi)
    assert {"I-D1", "I-D2", "I-D4", "I-D5"}.issubset(mkeys)  # 多图 → 跨图一致启用
    assert "I-D3" not in mkeys                            # I-D3 仅 grid2v/multiref2v

    grid = Sample(prompt_id="i3", stage="image", paradigm="grid2v", shot_scope="single",
                  meta_info={"output_frames": ["grid.png"]})
    gkeys = _keys(grid)
    assert "I-D1" in gkeys and "I-D3" in gkeys           # 宫格图即便 1 张也评宫格内跨图一致


def test_only_comparison_dims_get_ref_inputs():
    """随附设定卡的图维度必须恰好是这 5 个——多喂无关参考图会干扰判分，也会拉长判分时延。

    _dim_uses_refs 不能扫 guide：图阶段的 guide 由 schema/_guides.py 按模板批量生成，通用话术里的
    「分镜图」会命中关键词，让画质、人体结构这类根本不需要比对参考的维度也带上设定卡。
    """
    got = {d["k"] for d in _l2(["image"]) if agentic._dim_uses_refs(d)}
    #        主体属性(判「多出主体」须知道参考图里本有什么) + 人脸/服饰/关键元素/场景（与设定卡比对）
    assert got == {"I-B1", "I-C1", "I-C2", "I-C3", "I-D3"}, got


def test_all_image_dims_have_checklist_guide():
    """图阶段每个维度都得有逐条核查清单——漏掉的维度会退回「凭第一眼印象打分」。

    I-C3 例外：它仅在 multiref2v 启用，没有生成核查清单。
    """
    missing = [d["k"] for d in _l2(["image"])
               if "逐条核查清单" not in (d.get("guide") or "") and d["k"] != "I-C3"]
    assert not missing, f"这些图维度缺逐条核查清单: {missing}"


def test_cross_shot_checklist_asks_for_shot_index():
    """跨 shot 清单必须要求指明是哪一段，且不许用「多数段落一致」盖过个别断裂。

    评测对象是本集全部帧图，沿用单镜措辞（只说「画面何处」）判官给不出可回溯的定位，
    也容易因为整体观感统一就给高分。
    """
    cross = [d for l1 in STAGE_DIMS["image"] if l1.get("scope") == "cross" for d in l1.get("L2", [])]
    assert len(cross) == 5, [d["k"] for d in cross]
    for d in cross:
        g = d.get("guide") or ""
        assert "分镜序号" in g, d["k"]
        assert "多数段落一致" in g, d["k"]
    # 单镜维度不该被跨 shot 措辞污染
    single = [d for l1 in STAGE_DIMS["image"] if l1.get("scope") == "single" for d in l1.get("L2", [])]
    assert all("分镜序号" not in (d.get("guide") or "") for d in single)


def test_all_video_dims_have_checklist_guide():
    """视频/成片维度都得有逐条核查清单，且清单要求写明时间点（视频/成片必须可回溯到秒）。"""
    missing, no_ts = [], []
    for d in _l2(["video", "episode"]):
        g = d.get("guide") or ""
        if "逐条核查清单" not in g:
            missing.append(d["k"])
        elif "时间点" not in g:
            no_ts.append(d["k"])
    assert not missing, f"缺逐条核查清单: {missing}"
    assert not no_ts, f"清单未要求写明时间点: {no_ts}"


def test_video_dims_ref_media_is_explicit():
    """视频侧随附参考图的维度必须恰好是 V-B1/V-B3，且全部维度都显式声明 use_refs。

    关键词隐式判定（扫 name/method/tags/rubric）对视频侧不可靠：改一句文案就可能静默丢掉参考图。
    其余维度判的是视频自身属性或视频内部/段间的自我一致性，喂参考图只会干扰判分并拉长时延。
    """
    dims = _l2(["video", "episode"])
    assert {d["k"] for d in dims if agentic._dim_uses_refs(d)} == {"V-B1", "V-B3"}
    implicit = [d["k"] for d in dims if d.get("use_refs") is None]
    assert not implicit, f"这些维度仍靠关键词隐式判定随附媒体: {implicit}"
    # 角色一致类维度靠人物小传作设定基准（文本），不靠参考图
    assert {d["k"] for d in dims if d.get("use_bios")} == {"MV-C1", "O-B2"}


class _Reply:
    """网关 call 的返回值（判官只读这几个属性）。"""

    def __init__(self, response="", tool_calls=None):
        self.response, self.tool_calls = response, tool_calls
        self.usage = {"prompt_tokens": 10, "completion_tokens": 5}
        self.assistant_message = {"role": "assistant", "content": response}


def _fake_gateway(monkeypatch, call):
    async def prepare(client, config, question):
        return question                          # 原样透传，保留 tools 字段供 call 判别

    monkeypatch.setattr(gateway, "get_call_handles", lambda marker: (call, None, {"timeout": 5}, None))
    monkeypatch.setattr(gateway, "get_prepare_question", lambda: prepare)


def _run_judge(judge, coro):
    async def run():
        try:
            return await coro
        finally:
            await judge.aclose()
    return asyncio.run(run())


def test_agentic_closes_when_model_keeps_calling_tools(tmp_path, monkeypatch):
    """判官一路只回 tool_call、从不给文本时，必须补一轮收尾出分，而不是记「空响应」丢掉整维。

    最后一轮虽已把 tools 从请求里撤掉，模型仍可能只回 tool_call；若循环耗尽后直接解析最后一次的
    空响应，score=None 会让整维判失败，前几轮的放大核对全部作废。
    """
    monkeypatch.setenv("DRAMACHAIN_TMPDIR", str(tmp_path / "tmp"))
    png = tmp_path / "frame.png"
    Image.new("RGB", (64, 48), (120, 90, 60)).save(png)
    sent = []

    async def call(client, adapter, config, q):
        sent.append(q)
        # 即便请求里已经不带 tools，模型仍然只回 tool_call、不给文本；只有收到显式收尾指令时才给最终 JSON
        if "【收尾】" in (q.get("question") or ""):
            return _Reply('{"score": 3, "confidence": 0.5, "tags": ["其他"], "reason": "收尾给分"}')
        return _Reply("", [{"id": f"c{len(sent)}", "function": {
            "name": "image_zoom_in_tool_reason",
            "arguments": '{"reason": "x", "img_idx": 0, "bbox_2d": [0, 0, 500, 500]}'}}])

    _fake_gateway(monkeypatch, call)
    judge = AgenticJudge(marker="fake-judge", max_retries=0)
    s = Sample(prompt_id="zoom_demo", stage="image", paradigm="fflf2v", shot_scope="single",
               meta_info={"output_frames": [str(png)]})
    dim = {"k": "I-A1", "name": "技术质量", "axis": "Q", "tier": "T2",
           "rubric": {5: "好", 1: "差"}, "tags": ["其他"], "agent_tools": "zoom"}
    resp = _run_judge(judge, judge.judge_agentic(JudgeRequest(sample=s, dim=dim), max_steps=2))

    assert resp.score == 3, resp.reason           # 收尾成功出分，而非「空响应」
    assert resp.metrics["source"] == "vlm-zoom"   # 没有退回普通判分
    assert any(c.get("phase") == "取证·zoom放大" and c.get("ok") for c in resp.calls)
    assert any(c.get("phase") == "判分·收尾出分" for c in resp.calls)
    # max_steps=2：前两轮带 tools，第三轮撤掉 tools，第四轮是收尾
    assert ["tools" in q for q in sent] == [True, True, False, False]


def test_asr_transcript_cached_per_video(tmp_path, monkeypatch):
    """同一条视频只做一次 ASR 转写：结果落盘复用，视频更新后才重转。

    asr_wer 与 dialogue_align 都要整片转写，不缓存一条样本就要转两遍；整片转写在 CPU 上可能慢于实时，
    是取证排队的大头。缓存也让重跑/续跑同一样本免于重转。
    """
    vid = tmp_path / "a.mp4"
    vid.write_bytes(b"\x00" * 16)
    calls = []

    def fake(name, params, path):
        calls.append((name, path))
        return {"segments": [{"text": "你好"}], "text": "你好"}

    monkeypatch.setattr(media, "call_video_tool", fake)
    first = routing._asr_segments(str(vid))
    second = routing._asr_segments(str(vid))
    assert first == second == {"segments": [{"text": "你好"}], "text": "你好"}
    assert calls == [("video_asr_segment", str(vid))]      # 第二次命中缓存，不再调转写
    cache = tmp_path / "a.mp4.asr.json"
    assert cache.is_file()

    st = cache.stat()
    os.utime(vid, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
    routing._asr_segments(str(vid))
    assert len(calls) == 2                                 # 视频比缓存新 → 重新转写


def test_media_payload_fit_by_bytes_not_count(monkeypatch):
    """随附媒体按【总字节】而非张数控体积：超预算才下采样，预算内原样直传。

    图片 URL 会被下载后内联进请求体，请求大小 = 图片总字节；超限会撞 413 Payload Too Large，与张数无关。
    """
    sizes = {"https://example.com/big1.jpg": 30 * MB, "https://example.com/big2.jpg": 30 * MB,
             **{f"https://example.com/s{i}.jpg": 1024 for i in range(30)}}
    monkeypatch.setattr(agentic, "_PAYLOAD_BUDGET", 24 * MB)
    monkeypatch.setattr(agentic, "_remote_bytes", lambda u: sizes.get(u, 0))
    monkeypatch.setattr(agentic, "_fitted_data_uri", lambda u, edge: "data:image/jpeg;base64," + "A" * 4000)
    # 张数再多，只要总字节在预算内 → 原样返回，不动图
    small = [f"https://example.com/s{i}.jpg" for i in range(30)]
    assert agentic._fit_media_payload(small) == (small, {})
    # 超预算 → 下采样成 data URI，且压回预算内
    out, info = agentic._fit_media_payload(["https://example.com/big1.jpg", "https://example.com/big2.jpg"])
    assert all(u.startswith("data:") for u in out), out
    assert info["fitted"] and info["before_mb"] == 80.0, info    # 60 MB 的图内联成 base64 是 80 MB
    assert agentic._payload_bytes(out) <= agentic._PAYLOAD_BUDGET
    # 视频不计入图片预算（有自己的预算与转码链，见 test_oversized_video_is_transcoded_before_send）
    vid = ["https://example.com/a.mp4"]
    assert agentic._payload_bytes(vid) == 0
    assert agentic._fit_media_payload(vid) == (vid, {})


def test_dreamsim_embed_is_serialized_across_threads(monkeypatch):
    """DreamSim 推理必须串行：它用 forward hook 往【实例共享】的特征列表里收特征，并发会互相清空。

    模型按进程缓存复用；多线程并发调用同一实例会抛 `stack expects a non-empty TensorList`，
    更坏的情况是两个线程的特征混在一起、静默算出错的相似度，比报错更难发现。
    """
    torch = pytest.importorskip("torch")
    import numpy as np

    from dramachain.agents.tools import perception

    class _Racy:
        """按 dreamsim 取特征器的真实语义模拟：每次调用先清空共享列表，再由 hook 追加。"""

        def __init__(self):
            self.feats = []

        def embed(self, t):
            self.feats.clear()
            time.sleep(0.005)
            self.feats.append(t)
            time.sleep(0.005)
            if not self.feats:                   # 被别的线程清掉 → 并发下的那个报错
                raise RuntimeError("stack expects a non-empty TensorList")
            return torch.zeros(1, 8)

    fake = {"model": _Racy(), "preprocess": lambda im: torch.zeros(1, 3, 4, 4)}

    def fake_get(key, builder):
        assert key == "dreamsim", key            # 绝不走真实 builder（会下载权重）
        return fake

    monkeypatch.setattr(perception, "_DEVICE_CACHE", "cpu")
    monkeypatch.setattr(perception, "_get", fake_get)
    imgs = [np.zeros((8, 8, 3), dtype="uint8")] * 3
    errs = []

    def run():
        try:
            perception._dreamsim_embed(imgs)
        except Exception as e:                   # noqa: BLE001  竞态就是要在这里被抓到
            errs.append(repr(e))

    threads = [threading.Thread(target=run) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errs, errs


def test_oversized_video_is_transcoded_before_send(tmp_path, monkeypatch):
    """超预算的视频先本地转码再送：预算按一次请求的视频总量算，产物按判官取得到的形态回填。

    原片体积越大越容易撞 413，高码率模型会被系统性地评不上——这是链路上限造成的覆盖率偏差，
    不是画质差异。
    """
    shrunk = tmp_path / "small.mp4"
    shrunk.write_bytes(b"\x00" * 1024)
    sizes = {"https://example.com/huge.mp4": 200 * MB, "https://example.com/ok.mp4": 50 * MB,
             **{f"https://example.com/s{i}.mp4": 40 * MB for i in range(3)}}
    monkeypatch.setenv("DRAMACHAIN_TMPDIR", str(tmp_path / "tmp"))
    monkeypatch.setattr(agentic, "_VIDEO_BUDGET", 110 * MB)
    monkeypatch.setattr(agentic, "_remote_bytes", lambda u: sizes.get(u, 0))
    monkeypatch.setattr(agentic, "_transcoded_video", lambda u, edge, crf: str(shrunk))
    # 回环静态服务是进程级单例：本用例起的那个用完即关，不让它带着已删除的临时目录留给后续用例
    server = {}
    monkeypatch.setattr(agentic, "_VIDEO_FIT_SERVER", server)
    try:
        # 预算内的视频原样直传，不做无谓转码
        ok = ["https://example.com/ok.mp4"]
        assert agentic._fit_media_payload(ok) == (ok, {})
        # 适配器自己下载媒体（download_images）→ 回填本机回环短 URL，省掉我们这层的 base64 副本
        out, info = agentic._fit_media_payload(["https://example.com/huge.mp4"], fetches_locally=True)
        assert out[0].startswith("http://127.0.0.1:") and out[0].endswith(".mp4"), out
        assert info["video_fitted"]["src_mb"] == 200.0, info
        # 换过 URL 后仍要被识别成视频，否则会被当图片算进图片预算、跟着一起降质
        assert agentic._looks_like_video(out[0])
        # 适配器不下载（URL 原样交给服务端）→ 只能内联：服务端取不到本机回环地址，裸本地路径也会被丢弃
        out, info = agentic._fit_media_payload(["https://example.com/huge.mp4"])
        assert out[0].startswith("data:video/mp4;base64,"), out[0][:40]
        assert info["video_fitted"]["n"] == 1, info
        # 预算按【一次请求的视频总量】算：跨镜头的每段都不超预算、合计超，也要压
        shots = [f"https://example.com/s{i}.mp4" for i in range(3)]
        out, info = agentic._fit_media_payload(shots, fetches_locally=True)
        assert all(u.startswith("http://127.0.0.1:") for u in out), out
        assert info["video_fitted"]["n"] == 3, info
    finally:
        if server.get("srv"):
            server["srv"].shutdown()
            server["srv"].server_close()


def _mock_review(sample):
    # mock 模式与流水线一致：不下载媒体、不跑取证工具
    return asyncio.run(review_sample(sample, get_judge("mock"), use_tools=False))["review"]


def test_mock_review_scores_every_active_dim():
    s = Sample(prompt_id="e2e_demo", stage="video", paradigm="fflf2v", shot_scope="single",
               video_model="model_a", meta_info={"drama_id": "demo", "has_dialogue": False})
    rv = _mock_review(s)
    assert not rv["execution_failed"], rv["error"]
    assert rv["n_subagent_calls"] == len(rv["active_dims"]) > 0
    assert rv["verdict"]["overall"]["score"] in (1, 2, 3, 4, 5)
    l2 = {k: d for g in rv["verdict"]["dims"].values() for k, d in g["L2"].items()}
    # 每个启用维度都有分；门控掉的维度也写进 verdict，记 N/A（loss_mask），不计入聚合
    assert all(l2[k]["score"] in (1, 2, 3, 4, 5) for k in rv["active_dims"])
    assert {"V-E1", "V-E2"} <= set(rv["masked_dims"])
    assert all(l2[k]["loss_mask"] and l2[k]["score"] is None for k in rv["masked_dims"])


def test_mock_review_is_reproducible():
    s = Sample(prompt_id="fixed", stage="video", paradigm="fflf2v", shot_scope="single",
               video_model="model_a", meta_info={"has_dialogue": True})

    def scores(rv):
        return ({k: d["score"] for g in rv["verdict"]["dims"].values() for k, d in g["L2"].items()},
                rv["verdict"]["overall"]["score_raw"])

    assert scores(_mock_review(s)) == scores(_mock_review(s))


def test_default_lambda_is_zero_for_every_stage():
    if os.environ.get("DRAMACHAIN_AGG_LAMBDA"):
        pytest.skip("DRAMACHAIN_AGG_LAMBDA is set in the environment; this test checks the built-in default")
    for stage in ("storyboard", "image", "video", "episode", None):
        assert scoring.stage_default_lambda(stage) == 0.0, stage


def test_reaggregate_reports_fractional_lambda_change():
    """λ 只改动小数位时 reaggregate_verdict 也必须报「有改动」。

    λ 变化常常只动小数、取整后的 overall.score 不变；若只比取整分，调用方会跳过写回，
    结果里留着旧 λ 下的 score_raw / axis_scores / agg.lambda。
    """
    def mk():
        return {"dims": {"S-A": {"l1_name": "x", "axis": "F", "L2": {
            "S-A1": {"k": "S-A1", "axis": "F", "score": 5},
            "S-A2": {"k": "S-A2", "axis": "F", "score": 3}}}}}

    v0 = mk()
    scoring.reaggregate_verdict(v0, lam=0.0)
    assert v0["overall"]["score_raw"] == 4.0 and v0["overall"]["agg"]["lambda"] == 0.0
    v5 = mk()
    scoring.reaggregate_verdict(v5, lam=0.5)
    assert v5["overall"]["score_raw"] == 3.5

    # 5 与 3 → λ=0 得 4.0、λ=0.25 得 3.75，取整都是 4：仍必须判定为有改动并写进 λ
    v = mk()
    scoring.reaggregate_verdict(v, lam=0.0)
    assert v["overall"]["score"] == 4
    assert scoring.reaggregate_verdict(v, lam=0.25) is True, "λ 只改动小数位时也必须报有改动"
    assert v["overall"]["score"] == 4 and v["overall"]["score_raw"] == 3.75
    assert v["overall"]["agg"]["lambda"] == 0.25
    # 同一个 λ 再算一遍则无改动
    assert scoring.reaggregate_verdict(v, lam=0.25) is False
