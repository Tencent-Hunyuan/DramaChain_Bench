"""子 agent：负责单个 L2 维度的取证 + 判分。

按维度 tier 决定行为（Tier→Agent 编排映射）：
  T1 主-子 agent 取证：先调用客观取证工具（SAM/OCR/因果时间窗…），再由 judge 据证据定档；
  T2 小模型/VLM-judge：调用客观指标工具 + judge 二判；
  T3 人机协同：judge 预标，置信度低于阈值时置 needs_human=True，建议人工复核。
"""
from __future__ import annotations

import logging
import os
from typing import Any, Dict

from dramachain.contract import DimResult, Marker
from dramachain.schema._toolsets import resolve_agent_tools
from dramachain.judges.base import JudgeRequest
from .tools.routing import (_TARGET_CONFIRM_TOOLS, _TEXT_TOOLS, _TOOL_DESC, build_tool_visual,
                           pick_device, route_tools, run_tool, set_ctx_device)

logger = logging.getLogger(__name__)

# T3 维度置信度低于该阈值时标记 needs_human（建议人工复核）
HUMAN_REVIEW_CONF_THRESHOLD = 0.65

# 已告警过的取证工具：同一工具缺包/缺权重时每个维度都会失败一次，只告警一次免得刷屏
_WARNED_TOOLS: set = set()


def _tool_error_call(tool_name: str, e: Exception) -> Dict[str, Any]:
    """取证工具抛异常时的调用记录：记为不可用（不进 evidence），判官照常据媒体判分。"""
    if tool_name not in _WARNED_TOOLS:
        _WARNED_TOOLS.add(tool_name)
        logger.warning("evidence tool %s failed (%s: %s); dimensions that use it are judged without it",
                       tool_name, type(e).__name__, e)
    return {"tool": tool_name, "desc": _TOOL_DESC.get(tool_name, tool_name),
            "output": {"available": False, "source": "error",
                       "reason": f"tool error: {type(e).__name__}: {e}"}}


def _agentic_zoom_on() -> bool:
    """agentic 工具判分总开关（默认开）。仅声明了 agent_tools 的维度且 judge 支持时生效。"""
    v = (os.environ.get("DRAMACHAIN_AGENTIC_ZOOM", "1") or "1").strip().lower()
    return v not in ("0", "false", "no", "off", "")


class SubAgent:
    def __init__(self, judge):
        self.judge = judge

    async def evaluate(self, sample, dim: Dict[str, Any], media=None,
                       use_tools: bool = True, gpu_sem=None, vlm_sem=None) -> DimResult:
        import asyncio
        import contextlib
        import time
        tier = dim.get("tier", "T2")
        # 双信号量解耦：VLM 调用（confirm/detect/judge）走 vlm_sem，GPU 取证工具走 gpu_sem；
        # 未传入（如直接单测）则用 nullcontext 不限流。
        _vlm = vlm_sem if vlm_sem is not None else contextlib.nullcontext()
        _gpu = gpu_sem if gpu_sem is not None else contextlib.nullcontext()
        # 文本取证工具（分镜阶段的 event_align / supplement_audit 等）本质是网关 LLM 调用、
        # 不碰 GPU，若也占 gpu_sem，纯文本阶段会被卡在 GPU 工具的并发上限。
        # 这里按「本次调用实际走哪条路径」选闸：
        # 判据与 tools.routing.run_tool 的分派条件一致——同为 _TEXT_TOOLS 的 dialogue_align，
        # 无媒体时走 LLM 文本取证、有媒体时走 ASR，必须按 media 区分，不能只看工具名。
        _has_media = media is not None and getattr(media, "available", False)

        def _sem_for(tool_name: str):
            """该工具本次调用要占的闸：走模型调用的文本取证 → vlm_sem；真的用 GPU/子进程 → gpu_sem。"""
            if tool_name in _TEXT_TOOLS and not _has_media:
                return _vlm
            return _gpu

        # 1) 取证：按 method 路由工具，对真实媒体计算真实信号（media 为空则回退 stub）。
        #    use_tools=False 时跳过取证工具，直接把媒体交给判官判分（不提供工具证据）。
        tool_calls = []
        api_calls: list = []                        # 统一 API 调用记录（tool + vlm），后续按时间排序
        evidence: Dict[str, Any] = {}
        tool_names = route_tools(dim) if use_tools else []
        judge_marker = getattr(self.judge, "marker", None)   # 文本取证工具用同一评测模型

        # 取证前置 + 检测：检测类维度（sam_count → I-B1/I-C3/V-B1）
        #   ① 先用 VLM 从文本确认『应有主体/属性』（expected_targets）；
        #   ② 检测后端可切换：DRAMACHAIN_DETECT_BACKEND=vlm(默认) 用 VLM 开放词表检测替代 YOLO；
        #      =yolo 则仍走 sam_count 小模型。VLM 检测结果入 evidence['vlm_detection'] 并记入 api_calls。
        is_detect = any(t in _TARGET_CONFIRM_TOOLS for t in tool_names)
        detect_backend = (os.environ.get("DRAMACHAIN_DETECT_BACKEND", "vlm") or "vlm").strip().lower()
        if use_tools and is_detect and hasattr(self.judge, "confirm_targets"):
            try:
                async with _vlm:
                    targets, tconf_calls = await self.judge.confirm_targets(
                        JudgeRequest(sample=sample, dim=dim, evidence={}, media=media))
                if targets:
                    evidence["expected_targets"] = targets
                api_calls.extend(tconf_calls or [])
            except Exception:
                pass
            # 用 VLM 检测替代 YOLO：跑一次 VLM 主体检测，并把 sam_count 从工具列表移除
            if detect_backend == "vlm" and hasattr(self.judge, "detect_objects"):
                try:
                    async with _vlm:
                        det, dcalls = await self.judge.detect_objects(
                            JudgeRequest(sample=sample, dim=dim,
                                         evidence={"expected_targets": evidence.get("expected_targets")},
                                         media=media))
                    if det and det.get("available"):
                        evidence["vlm_detection"] = det
                    api_calls.extend(dcalls or [])
                except Exception:
                    pass
                tool_names = [t for t in tool_names if t not in _TARGET_CONFIRM_TOOLS]

        # 事件完成探针（event_probe，如 O-A1）：先据剧本让 VLM 拆出关键事件清单，
        #   存入 evidence['expected_events']，供主判分逐条对照成片核实完成率。
        if use_tools and dim.get("event_probe") and hasattr(self.judge, "probe_events"):
            try:
                async with _vlm:
                    events, ecalls = await self.judge.probe_events(
                        JudgeRequest(sample=sample, dim=dim, evidence={}, media=media))
                if events and events.get("events"):
                    evidence["expected_events"] = events
                api_calls.extend(ecalls or [])
            except Exception:
                pass

        # 多卡分摊：给本维度轮询绑定一张 GPU（contextvar，asyncio.to_thread 会把它传播到工作线程），
        # 使不同维度的取证工具落到不同 GPU 并行，而非全挤卡 0。单卡/CPU 时 pick_device()=None 不影响。
        if use_tools:
            set_ctx_device(pick_device())

        # 维度内多个取证工具并行跑（各自 to_thread 到线程池，共享本维度分配的那张卡），
        # 而非串行逐个 await；结果按原顺序汇总，保持 evidence/api_calls 记录稳定。
        run_names = [t for t in tool_names if t != "vlm_judge"]

        async def _run_one(tool_name: str):
            ts0 = time.time()
            async with _sem_for(tool_name):      # GPU 工具受 gpu_sem(≈卡数)；文本工具受 vlm_sem
                try:
                    call = await asyncio.to_thread(run_tool, tool_name, sample, dim, media, judge_marker)
                except Exception as e:  # noqa: BLE001  缺包/缺权重/推理出错都不能拖垮整个维度
                    call = _tool_error_call(tool_name, e)
                # 检测族工具：把分析帧+检测框编码进调用记录，供评测记录「API 调用记录」可视化。
                # annotated_only=True 只对框/点能解释分数的检测类工具产出，控制 job 记录体积。
                visual = None
                if bool((call.get("output") or {}).get("available")):
                    try:
                        visual = await asyncio.to_thread(
                            build_tool_visual, tool_name, media, None, 640, 72, True,
                            call.get("output"))
                    except Exception:
                        visual = None
            return tool_name, call, ts0, time.time(), visual

        tool_results = await asyncio.gather(*[_run_one(t) for t in run_names]) if run_names else []
        for tool_name, call, ts0, ts1, visual in tool_results:
            out = call.get("output") or {}
            req_prompt = out.pop("_request_prompt", None)
            available = bool(out.get("available"))
            # 工具无可用产物（占位/降级/不适用/指标为空，available=False）→ 不入 evidence（不进 prompt），
            # 但仍在调用记录里“标记”出来（skipped=True + 原因），便于前端展示“路由到但未采用/降级 VLM”。
            if available:
                tool_calls.append(call)
                evidence[tool_name] = call["output"]
            rec = {
                "type": "tool", "name": tool_name, "desc": call.get("desc", ""),
                "ts_start": ts0, "ts_end": ts1, "duration_ms": round((ts1 - ts0) * 1000, 1),
                "ok": available, "skipped": (not available),
                "source": out.get("source", ""),
                "reason": "" if available else (out.get("reason") or "不适用/无产物，降级 VLM 判"),
                "request": {"prompt": req_prompt} if req_prompt else None,
                "output": out,
            }
            if visual:
                rec["visual"] = visual
            api_calls.append(rec)

        # 2) 判分：交给 judge（mock / vlm），携带 media 供 VLM 按模型能力做视频/帧回退。
        #    维度声明了 agent_tools（或旧写法 agentic_zoom）且 judge 支持多轮工具调用时，
        #    走 judge_agentic：把该维度的工具交给 VLM 自主调用、边看边判；异常回退普通 judge。
        jreq = JudgeRequest(sample=sample, dim=dim, evidence=evidence, media=media)
        agent_tools = resolve_agent_tools(dim) if _agentic_zoom_on() else []
        use_zoom = bool(agent_tools) and hasattr(self.judge, "judge_agentic")
        async with _vlm:                         # 主判分 VLM 调用并发受 vlm_sem 约束
            if use_zoom:
                try:
                    resp = await self.judge.judge_agentic(jreq)
                except Exception as e:
                    # 回退必须留痕：否则「维度开了工具却没有工具记录」无法区分是模型
                    # 没调工具、还是 judge_agentic 抛异常退回了普通判分。
                    api_calls.append({
                        "type": "vlm", "name": self.judge.marker if hasattr(self.judge, "marker") else "judge",
                        "phase": "判分·agentic回退", "ok": False, "ts_start": time.time(),
                        "ts_end": time.time(), "duration_ms": 0.0,
                        "error": f"{type(e).__name__}: {e}",
                        "request": {"agent_tools": list(agent_tools)},
                    })
                    resp = await self.judge.judge(jreq)
            else:
                resp = await self.judge.judge(jreq)

        # 合并 judge 侧的 vlm 调用记录，整体按开始时间排序 → 时间顺序展示
        api_calls.extend(resp.calls or [])
        api_calls.sort(key=lambda r: r.get("ts_start") or 0)

        # 3) T3 低置信 → 标记需人工复核
        needs_human = (tier == "T3" and (resp.confidence or 0) < HUMAN_REVIEW_CONF_THRESHOLD)

        markers = [Marker(**m) for m in (resp.markers or [])]
        return DimResult(
            k=dim["k"], name=dim["name"], axis=dim["axis"], tier=tier,
            score=resp.score, loss_mask=bool(getattr(resp, "na", False)),
            confidence=resp.confidence, needs_human=needs_human,
            tags=resp.tags, reason=resp.reason, metrics=resp.metrics,
            markers=markers, tool_calls=tool_calls, api_calls=api_calls, usage=resp.usage,
            log=f"tools={[c['tool'] for c in tool_calls]}",
        )
