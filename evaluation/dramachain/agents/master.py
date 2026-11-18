"""主 agent（编排器）：选维 → 按 tier 并行 dispatch 子 agent → 聚合 verdict。

主 agent 不直接给维度打分，只负责
  1. select_active_dims（范式/对话/scope 门控）；
  2. 把每个启用维度 fan-out 给子 agent（asyncio 并发，对应 parallel_tool_names）；
  3. 归并子 agent 的 DimResult，交 scoring.parse_verdict 重算分；
  4. 拆分 usage_main_agent / usage_subagents，标记 execution_failed。
"""
from __future__ import annotations

import asyncio
import os
import time
from datetime import datetime, timezone
from typing import Any, Dict, List

from dramachain import scoring
from dramachain.contract import Review, Sample, Verdict, failed_dims_error, result_record
from dramachain.schema import masked_dims, select_active_dims
from .subagent import SubAgent


def _env_int(name: str, default: int) -> int:
    try:
        v = os.environ.get(name)
        return int(v) if v not in (None, "") else default
    except (TypeError, ValueError):
        return default


def _env_flag(name: str, default: bool) -> bool:
    v = (os.environ.get(name) or "").strip().lower()
    if v in ("1", "true", "yes", "on"):
        return True
    if v in ("0", "false", "no", "off"):
        return False
    return default


class MasterAgent:
    def __init__(self, judge, parallel_tool_concurrency: int = 8, vlm_concurrency: int | None = None,
                 model_marker: str = "", use_tools: bool = True,
                 gpu_sem=None, vlm_sem=None):
        self.judge = judge
        self.subagent = SubAgent(judge)
        # 双信号量解耦：GPU 取证工具与 VLM 网络调用各限各的，互不挤占。
        #   gpu_sem：GPU 取证工具并发（≈卡数，默认 8）；
        #   vlm_sem：VLM 调用并发（纯网络 I/O，可放宽；默认 DRAMACHAIN_VLM_CONCURRENCY 或 3×工具并发、≥16）。
        # 调用方可注入自己的信号量（同一进程并行跑多个评测任务时传共享的那对），
        # 让「同时跑 N 个任务」不放大对 GPU 工具与网关的总并发；不传则各自新建。
        self.gpu_sem = gpu_sem if gpu_sem is not None else asyncio.Semaphore(max(1, parallel_tool_concurrency))
        if vlm_concurrency is None:
            vlm_concurrency = _env_int("DRAMACHAIN_VLM_CONCURRENCY",
                                       max(16, parallel_tool_concurrency * 3))
        self.vlm_sem = vlm_sem if vlm_sem is not None else asyncio.Semaphore(max(1, vlm_concurrency))
        self.model_marker = model_marker
        # use_tools=True：先下载媒体、跑取证工具再判分（默认）；False：跳过媒体预处理与取证工具，直接判分
        self.use_tools = use_tools

    async def _eval_dim(self, sample: Sample, dim: Dict[str, Any], media=None):
        # dispatch 层不限流：由子 agent 内部分别用 gpu_sem/vlm_sem 精细限流
        # （GPU 工具与 VLM 调用各自独立）。
        return await self.subagent.evaluate(sample, dim, media, use_tools=self.use_tools,
                                            gpu_sem=self.gpu_sem, vlm_sem=self.vlm_sem)

    async def review(self, sample: Sample, resume_dims: List[str] = None,
                     prev_verdict: Dict[str, Any] = None) -> Review:
        """评测样本。

        续跑：resume_dims 给出「本次只重跑的维度 key」（上次失败的维度），
        prev_verdict 为上次已成功维度的 verdict.dims，用于携带回来一起聚合，
        避免重跑昂贵的已成功维度。
        """
        try:
            return await self._review(sample, resume_dims, prev_verdict)
        finally:
            # 评完（含中途抛异常）就释放该样本在内存里的媒体（抽出的帧占内存大头），落盘文件留给后续复用
            if self.use_tools:
                try:
                    from .tools import release_sample_media
                    release_sample_media(sample)
                except Exception:  # noqa: BLE001
                    pass

    async def _review(self, sample: Sample, resume_dims: List[str] = None,
                      prev_verdict: Dict[str, Any] = None) -> Review:
        from dramachain.contract import dimresult_from_dict
        t0 = time.time()
        ran_at = datetime.now(timezone.utc).isoformat()

        # turn 0：主 agent 选维（纯代码门控，不调模型；主 agent 用量只计下面集中选维的真实调用）
        active = select_active_dims(sample)
        masked = masked_dims(sample, [d["k"] for d in active])
        active_by_k = {d["k"]: d for d in active}
        usage_main = {"prompt_tokens": 0, "completion_tokens": 0, "model": self.model_marker}

        review = Review(model_marker=self.model_marker,
                        active_dims=[d["k"] for d in active],
                        masked_dims=[d["k"] for d in masked],
                        usage_main_agent=usage_main, ran_at=ran_at)

        if not active:
            review.execution_failed = True
            review.error = f"no active dimensions (stage={sample.stage}, scope={sample.shot_scope})"
            review.finished_at = datetime.now(timezone.utc).isoformat()
            review.duration_sec = round(time.time() - t0, 3)
            return review

        # 续跑：本次实际要跑的维度（默认全部；resume_dims 给定则只跑这些）
        run_dims = ([d for d in active if d["k"] in set(resume_dims)]
                    if resume_dims is not None else list(active))

        # 携带上次已成功的维度结果（续跑时不重跑），重建为 (dim_def, DimResult) 对
        carried: List = []
        if prev_verdict:
            skip = set(resume_dims or [])
            for g in prev_verdict.values():
                for k, dd in (g.get("L2") or {}).items():
                    if k in skip or dd.get("loss_mask") or k not in active_by_k:
                        continue
                    carried.append((active_by_k[k], dimresult_from_dict(dd)))

        # 预处理：下载真实媒体 + 抽帧 + 算真实信号（一次，跨维度复用）
        media = None
        if run_dims and self.use_tools:
            try:
                from .tools import prepare_sample_media
                media = await asyncio.to_thread(prepare_sample_media, sample)
            except Exception:
                media = None
            # 全维度共享的视频基础信息（时长/镜头切换/fps）：评任何子维度之前算一次，挂到 media，
            # 供各维度 prompt 自然语言注入（cut 也仍作动态/运镜维度的取证信号，此处仅是全局背景）。
            if media is not None:
                try:
                    from .tools import base_video_context
                    media.base_context = await asyncio.to_thread(
                        base_video_context, sample, media)
                except Exception:
                    media.base_context = None

        # turn 0：主 agent 集中选维（refine_only）——一次 VLM 调用看全样本+媒体，在静态候选集内
        # 剔除『内容上明显不适用』的维度（记带理由 N/A，不计均值、不算失败）。工具路由保持不变（dim_only）。
        # 关闭(DRAMACHAIN_MASTER_PLAN=0)/失败/judge 无 plan → 全保留。
        plan_masked: List[Dict[str, Any]] = []
        if run_dims and _env_flag("DRAMACHAIN_MASTER_PLAN", True) and hasattr(self.judge, "plan"):
            try:
                decisions, plan_calls = await self.judge.plan(sample, run_dims, media)
            except Exception as e:
                decisions, plan_calls = {}, [{"type": "vlm", "phase": "主agent·集中选维",
                                              "ok": False, "error": f"{type(e).__name__}: {e}"}]
            dropped_keys = {k for k, v in (decisions or {}).items()
                            if isinstance(v, dict) and v.get("evaluate") is False}
            if dropped_keys:
                kept: List[Dict[str, Any]] = []
                for d in run_dims:
                    if d["k"] in dropped_keys:
                        reason = (decisions[d["k"]].get("reason") or "").strip()
                        plan_masked.append({
                            "l1_key": d["l1_key"], "l1_name": d["l1_name"], "k": d["k"],
                            "name": d.get("name", ""), "axis": d.get("axis", ""),
                            "tier": d.get("tier"),
                            "reason": f"主agent判定不适用：{reason}" if reason else "主agent判定不适用",
                        })
                    else:
                        kept.append(d)
                run_dims = kept
                review.active_dims = [k for k in review.active_dims if k not in dropped_keys]
                review.masked_dims = list(review.masked_dims) + sorted(dropped_keys)
            review.master_plan = {
                "enabled": True,
                "decisions": decisions or {},
                "dropped": [{"k": m["k"], "reason": m["reason"]} for m in plan_masked],
                "calls": plan_calls or [],
            }
            for c in (plan_calls or []):
                u = c.get("usage") or {}
                usage_main["prompt_tokens"] += int(u.get("prompt_tokens", 0) or 0)
                usage_main["completion_tokens"] += int(u.get("completion_tokens", 0) or 0)

        # 预热：并行 fan-out 前串行导入 torch/torchvision 等重型库一次，消除多维度
        # 首次并发 import torchvision 的竞态（半初始化 → ImportError/KeyError）。
        # 仅 use_tools（走取证工具）且本次维度确用 torch 系工具时触发；纯文本维度跳过。
        if run_dims and self.use_tools:
            try:
                from .tools import route_tools, warmup_perception
                need: set = set()
                for d in run_dims:
                    need.update(route_tools(d))
                await asyncio.to_thread(warmup_perception, need)
            except Exception:
                pass

        # turn 1：并行 dispatch 子 agent（携带真实媒体上下文）
        results = await asyncio.gather(
            *[self._eval_dim(sample, d, media) for d in run_dims],
            return_exceptions=True,
        )

        dim_results = list(carried)
        failed_dims: List[Dict[str, Any]] = []
        usage_sub = {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0}
        tool_summary: List[Dict[str, Any]] = []
        for d, r in zip(run_dims, results):
            if isinstance(r, Exception):
                failed_dims.append({"k": d["k"], "name": d.get("name", ""),
                                    "error": f"{type(r).__name__}: {r}"})
                continue
            dim_results.append((d, r))
            usage_sub["prompt_tokens"] += r.usage.get("prompt_tokens", 0)
            usage_sub["completion_tokens"] += r.usage.get("completion_tokens", 0)
            usage_sub["calls"] += 1
            for c in r.tool_calls:
                tool_summary.append({"dim": d["k"], "tool": c["tool"]})
            # judge 优雅失败（VLM 调用失败/解析为空 → score=None）也算失败维度：
            # 保留该维结果（含判官给的理由）供展示，同时记入 failed_dims，可续跑。
            # 但 loss_mask（维度判为不适用 N/A）是正常终态，不算失败、不进续跑队列。
            if getattr(r, "score", None) is None and not getattr(r, "loss_mask", False):
                err = (getattr(r, "metrics", None) or {}).get("error")
                failed_dims.append({"k": d["k"], "name": d.get("name", ""),
                                    "error": f"judge call failed: {err}" if err else "judge returned no score"})

        review.n_subagent_calls = usage_sub["calls"]
        review.usage_subagents = usage_sub
        review.tool_call_summary = tool_summary
        review.failed_dims = failed_dims

        # 全部维度失败（无任何成功结果，含携带的）→ execution_failed（不污染均值）。
        # 注意：主 agent 集中选维把所有维度判为 N/A（plan_masked 非空、无失败）不算失败，
        # 应正常产出「全 N/A」verdict，而非 execution_failed。
        if not dim_results and failed_dims:
            review.execution_failed = True
            review.error = ("; ".join(f"{x['k']}: {x['error']}" for x in failed_dims)
                            or "all subagents failed")
            review.finished_at = datetime.now(timezone.utc).isoformat()
            review.duration_sec = round(time.time() - t0, 3)
            return review

        # turn 2：聚合（代码侧重算分；含携带的已成功维度）。masked 合并主 agent 判 N/A 的维度。
        verdict: Verdict = scoring.parse_verdict(sample, dim_results, masked + plan_masked)
        review.verdict = verdict
        if failed_dims:
            review.error = failed_dims_error(failed_dims)
            # 有失败、且一个维度都没评出分（其余全是 N/A）→ 整条记失败，summary 的 n_failed 才数得到它；
            # verdict 照留，便于排查
            if not any(r.score is not None and not r.loss_mask for _, r in dim_results):
                review.execution_failed = True
        review.finished_at = datetime.now(timezone.utc).isoformat()
        review.duration_sec = round(time.time() - t0, 3)
        return review


async def review_sample(sample: Sample, judge, resume_dims: List[str] = None,
                        prev_verdict: Dict[str, Any] = None, **kw) -> Dict[str, Any]:
    master = MasterAgent(judge, **kw)
    review = await master.review(sample, resume_dims=resume_dims, prev_verdict=prev_verdict)
    return result_record(sample, review)
