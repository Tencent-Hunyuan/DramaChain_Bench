"""统一的 LLM/VLM 调用器。

通过 ``provider``（openai / anthropic / gemini，见 ``tools/llm_providers.py``）+ ``model``
直接调用各厂商的公网 API；API Key 只从环境变量读取（YAML 里只写 ``api_key_env`` 变量名）。

对外提供的三个接口：
    - ``ainvoke(messages, response_format=None)`` / ``invoke(...)``  —— 供 agents / pipelines
    - ``chat(text, images, videos, response_format, reset)``         —— 供 JudgerVLMClient
    - ``last_usage`` 属性                                              —— 供 metrics_tracker
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from typing import Any, Optional, Type, Union

import httpx
from pydantic import BaseModel

from tenacity import (
    AsyncRetrying,
    stop_after_attempt,
    wait_exponential,
)

from dramachain_agent.tools.llm_providers import create_provider
from dramachain_agent.utils.exceptions import (
    ContentModerationError,
    NonRetryableRequestError,
    ResourceExhaustedError,
)
from dramachain_agent.utils.metrics_tracker import auto_record_token_usage
from dramachain_agent.utils.rate_limiter import RateLimiter
from dramachain_agent.utils.retry import after_func, retry_with_default_fallback
from dramachain_agent.utils.structured_output import (
    build_example_json,
    build_schema_instruction,
    parse_structured_response,
)


# 结构化输出：任何 provider 都不下发 JSON schema —— 部分 OpenAI 兼容服务直接拒绝
# ``json_schema`` 类型，Gemini responseSchema 也不支持 Pydantic 嵌套模型产生的
# ``$defs`` / ``$ref``。统一在 prompt 末尾注入 schema 指令；``json_mode=True`` 时
# openai 下发 ``response_format={"type": "json_object"}``、gemini 下发
# ``responseMimeType=application/json``、anthropic 只靠 prompt；
# 解析交给 ``parse_structured_response``（json_repair 兜底）。

_MODERATION_KEYWORDS = (
    "moderation_blocked",
    "content_policy",
    "safety_violations",
    "ResponsibleAIPolicyViolation",
    # 报错文本里出现 PROHIBITED_CONTENT（Gemini 安全拦截）等字样时归为内容审核
    # （交上层最小改写过审），而非走"未知异常"默认重试。
    "prohibited_content",
    "明确禁止",
    "内容安全",
    "敏感",
)

_RATE_LIMIT_KEYWORDS = (
    "rate limit",
    "rate_limited",
    "too many requests",
    "429",
)


def _normalize_usage(adapter_family: str, raw: dict) -> dict:
    """把各 adapter 返回的 token usage 统一成 ``{prompt_tokens, completion_tokens,
    total_tokens}`` 形态，外加必要的扩展字段（reasoning / cache）。

    四种 adapter 的原始 shape 差异：
    - openai_compat:     ``prompt_tokens / completion_tokens / total_tokens``
    - openai_responses:  ``input_tokens / output_tokens / total_tokens``，
                         ``output_tokens_details.reasoning_tokens`` 独立计量（已含在 output_tokens）
    - anthropic:         ``input_tokens / output_tokens``（❌ 无 total），
                         ``cache_creation_input_tokens`` / ``cache_read_input_tokens`` 是独立计费项，
                         要加到 prompt_tokens 里才算准
    - google/gemini:     ``promptTokenCount / candidatesTokenCount / totalTokenCount``，
                         ``thoughtsTokenCount`` 独立计量且不在 candidatesTokenCount 内，
                         要加到 completion_tokens 里 web 展示才完整

    归一化后的结果既给 ``auto_record_token_usage`` 写入 ``_metrics.json``，
    也留作 ``self.last_usage``（兼容老契约）。未识别字段保留在 ``raw`` 以便排查。
    """
    if not raw:
        return {}

    norm: dict = {}

    if adapter_family == "anthropic":
        prompt = int(raw.get("input_tokens") or 0)
        cache_create = int(raw.get("cache_creation_input_tokens") or 0)
        cache_read = int(raw.get("cache_read_input_tokens") or 0)
        completion = int(raw.get("output_tokens") or 0)
        # Anthropic 计费 = input + cache_creation + cache_read + output
        norm["prompt_tokens"] = prompt + cache_create + cache_read
        norm["completion_tokens"] = completion
        norm["total_tokens"] = norm["prompt_tokens"] + completion
        if cache_read:
            norm["cache_read_input_tokens"] = cache_read
        if cache_create:
            norm["cache_creation_input_tokens"] = cache_create
    elif adapter_family == "google":
        prompt = int(raw.get("promptTokenCount") or 0)
        completion = int(raw.get("candidatesTokenCount") or 0)
        thoughts = int(raw.get("thoughtsTokenCount") or 0)
        total = int(raw.get("totalTokenCount") or 0)
        norm["prompt_tokens"] = prompt
        # 让 completion 体现所有计费的输出 token（含 thinking），web 展示才准
        norm["completion_tokens"] = completion + thoughts
        norm["total_tokens"] = total or (prompt + completion + thoughts)
        if thoughts:
            norm["reasoning_tokens"] = thoughts
    elif adapter_family == "openai_responses":
        prompt = int(raw.get("input_tokens") or 0)
        completion = int(raw.get("output_tokens") or 0)
        total = int(raw.get("total_tokens") or 0)
        norm["prompt_tokens"] = prompt
        norm["completion_tokens"] = completion
        norm["total_tokens"] = total or (prompt + completion)
        details = raw.get("output_tokens_details") or {}
        reasoning = int(details.get("reasoning_tokens") or 0)
        if reasoning:
            norm["reasoning_tokens"] = reasoning
    else:
        # openai_compat + 默认分支
        prompt = int(raw.get("prompt_tokens") or 0)
        completion = int(raw.get("completion_tokens") or 0)
        total = int(raw.get("total_tokens") or 0)
        norm["prompt_tokens"] = prompt
        norm["completion_tokens"] = completion
        norm["total_tokens"] = total or (prompt + completion)
        # 部分 OpenAI-compat（kimi / doubao thinking）在 details 里透出 reasoning_tokens
        details = raw.get("completion_tokens_details") or {}
        reasoning = int(details.get("reasoning_tokens") or 0)
        if reasoning:
            norm["reasoning_tokens"] = reasoning

    # total_tokens == 0 意味着上游没返 usage，不要让 auto_record_token_usage 当作
    # 有效记录；直接返回空 dict，下游会 skip。
    if not norm.get("total_tokens"):
        return {}
    return norm


import re as _re

# ─────────────────────────────────────────────────────────────────────────
# Parse-failure diagnostics helpers
# ─────────────────────────────────────────────────────────────────────────

def _format_usage_summary(usage: dict | None) -> str:
    """Render ``last_usage`` as ``input=N thinking=M output=K total=T`` for
    one-line log inclusion on parse failures. Returns ``usage=n/a`` when the
    provider did not report usage."""
    if not usage:
        return "usage=n/a"
    parts: list[str] = []
    if usage.get("prompt_tokens") is not None:
        parts.append(f"input={usage['prompt_tokens']}")
    if usage.get("reasoning_tokens") is not None:
        parts.append(f"thinking={usage['reasoning_tokens']}")
    if usage.get("completion_tokens") is not None:
        parts.append(f"output={usage['completion_tokens']}")
    if usage.get("total_tokens") is not None:
        parts.append(f"total={usage['total_tokens']}")
    return "usage=" + " ".join(parts) if parts else "usage=n/a"


_REFUSAL_INDICATORS = (
    # OpenAI / Azure safety system canonical refusal phrases
    "cannot assist with",
    "can't assist with",
    "can not assist with",
    "unable to assist",
    "not able to assist",
    "i'm sorry, but i",
    "i am sorry, but i",
    "i cannot help",
    "i can't help",
    "against my policies",
    "violates our policies",
    "violates our content policy",
    "content policy",
    # Anthropic refusal idioms
    "i cannot and will not",
    "i won't be able to",
    # Chinese refusal idioms
    "无法回答",
    "无法协助",
    "不能协助",
    "无法完成",
    "违反了相关",
    "违反我们的",
)


def _looks_like_refusal(raw: str | None) -> bool:
    """Heuristic: does ``raw`` look like a natural-language safety refusal
    rather than a truncated / malformed JSON? Refusals are always short,
    prose-only, non-JSON — and deterministic under the same prompt, so
    re-trying the exact prompt is wasteful. Used purely for log labeling."""
    if not raw:
        return False
    s = raw.strip()
    if not s or len(s) > 500:
        return False
    if s.startswith(("{", "[", "```")):
        return False
    lower = s.lower()
    return any(ind in lower for ind in _REFUSAL_INDICATORS)


def _diagnose_empty_response(usage: dict | None) -> str:
    """When raw is empty, guess why from the usage breakdown."""
    if not usage:
        return "⚠️ empty response (usage=n/a — check API log)"
    reasoning = usage.get("reasoning_tokens") or 0
    completion = usage.get("completion_tokens") or 0
    # For thinking models: completion == reasoning means no visible content
    # emitted, all output-budget went to thinking → classic max-tokens starve.
    if reasoning and completion and completion <= reasoning + 4:
        return (
            f"⚠️ empty visible output; thinking={reasoning} consumed the entire "
            "output budget — consider raising max_output_tokens or lowering "
            "reasoning effort"
        )
    if completion == 0 and reasoning:
        return (
            f"⚠️ empty response; thinking={reasoning} but 0 visible output — "
            "max_tokens likely exhausted during reasoning"
        )
    if completion == 0:
        return "⚠️ empty response (0 output tokens — model emitted nothing)"
    return "⚠️ empty response"


_HTTP_STATUS_PATTERN = _re.compile(r"^HTTP (\d{3}):", _re.IGNORECASE)
_BAD_REQUEST_KEYWORDS = (
    "invalid argument",
    "invalid_argument",
    "invalid request",
    "bad request",
)

# Azure / OpenAI / Gemini 服务端从 image_url / file_url 远端下载素材时的瞬态网络错误。
# 虽然 API 以 HTTP 400 返回，但本质是跨区拉图超时/网络抖动，重试值得尝试
# （下一次服务端重新拉取可能走不同路由就通了）。典型场景：素材托管在与模型服务
# 不同区域的对象存储上（参考图选择、剧本参考图分析、judger 看图等多模态调用）。
_REMOTE_DOWNLOAD_TRANSIENT_KEYWORDS = (
    # Azure / OpenAI Responses 典型措辞
    "timeout while downloading",
    "timed out while downloading",
    "timeout downloading",
    "failed to download",
    "download timeout",
    "unable to download",
    "cannot download",
    "error downloading",
    # Gemini / Google Vertex 典型措辞：
    #   "Cannot fetch content from the provided URL."（Gemini）
    #   "Failed to fetch the URL"（Vertex image download）
    #   "Unable to fetch media from URL"
    "cannot fetch content",
    "cannot fetch the url",
    "failed to fetch",
    "unable to fetch",
    "error fetching",
    "fetch failed",
    "could not fetch",
)


_LLM_KWARG_KEYS = (
    "provider", "model", "base_url", "api_key_env", "temperature", "supports_temperature",
    "max_tokens", "max_tokens_param", "extra_body", "extra_headers", "json_mode",
    "max_retries", "retry_delay",
)


def build_llm_kwargs(init_args: dict, cm_cfg: Optional[dict] = None) -> dict:
    """Map a component YAML ``init_args`` block to ``LLMVLMGenerator`` kwargs.

    API keys are never read from YAML; only ``api_key_env`` (the variable name) is forwarded.
    """
    cm_cfg = cm_cfg or {}
    kwargs: dict[str, Any] = {k: init_args[k] for k in _LLM_KWARG_KEYS if k in init_args}
    if not kwargs.get("model"):
        raise ValueError("LLM component YAML must set init_args.model (and init_args.provider)")
    api_timeout = init_args.get("api_timeout") or cm_cfg.get("api_timeout")
    if api_timeout:
        kwargs["api_timeout"] = api_timeout
    return kwargs


def _classify_upstream_error(exc: Exception) -> Exception:
    """把 httpx / provider 抛出的异常映射到项目统一的语义异常类型。

    - 已分类异常（我们自己抛的）→ 原样返回，不要二次分类
    - ``httpx.HTTPStatusError``（如 provider 预下载媒体失败）→ 按状态码：
      408 / 429 / 5xx → ``ResourceExhaustedError``，其余 4xx → ``NonRetryableRequestError``
    - moderation 关键字 → ``ContentModerationError`` (可重试，非确定性)
    - 429 / rate limit / httpx 网络瞬态 → ``ResourceExhaustedError`` (可重试)
    - 4xx 非 429 / invalid argument → ``NonRetryableRequestError`` (永不重试)
    - 5xx → ``ResourceExhaustedError`` (可重试，服务器瞬态问题)
    - 其他               → 原样返回（兜底由外层 tenacity 按默认策略处理）
    """
    # 已分类的不要重包装
    if isinstance(exc, (ContentModerationError, ResourceExhaustedError, NonRetryableRequestError)):
        return exc

    # httpx 的网络级异常（长连接被 reverse proxy 提前关闭、读超时、连接重置、
    # SSE 流 `RemoteProtocolError` 等）都归为"瞬态"，tenacity 应该多次重试。
    if isinstance(exc, (
        httpx.RemoteProtocolError,
        httpx.ReadError,
        httpx.WriteError,
        httpx.ConnectError,
        httpx.ReadTimeout,
        httpx.WriteTimeout,
        httpx.ConnectTimeout,
        httpx.PoolTimeout,
    )):
        return ResourceExhaustedError(f"transient network error: {type(exc).__name__}: {exc}")

    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        if status in (408, 429) or 500 <= status < 600:
            return ResourceExhaustedError(str(exc))
        if 400 <= status < 500:
            return NonRetryableRequestError(str(exc))

    msg = str(exc)
    msg_lower = msg.lower()

    # moderation 先判，一般也会带 4xx 状态码，但语义是内容审核，单独一类
    if any(kw.lower() in msg_lower for kw in _MODERATION_KEYWORDS):
        return ContentModerationError(msg)

    # HTTP 状态码解析（我们 _execute_once 里抛的 `HTTP 4xx: ...` 格式）
    m = _HTTP_STATUS_PATTERN.match(msg)
    if m:
        status = int(m.group(1))
        if status == 429:
            return ResourceExhaustedError(msg)
        if 400 <= status < 500:
            # 特判：服务端拉取 image_url / file_url 时超时——本质是瞬态网络问题，
            # 而非请求参数错误。归为可重试错误（ResourceExhaustedError），让上层
            # tenacity 按瞬态策略重试，而不是立即放弃。
            if any(kw in msg_lower for kw in _REMOTE_DOWNLOAD_TRANSIENT_KEYWORDS):
                logging.warning(
                    "Upstream returned HTTP %d for remote URL download timeout; "
                    "classifying as transient (will retry). Raw: %s",
                    status, msg[:200],
                )
                return ResourceExhaustedError(msg)
            # 4xx 非 429 属于请求错误，重试无意义（参数错误、认证失败、模型不存在等）
            return NonRetryableRequestError(msg)
        if 500 <= status < 600:
            # 5xx 通常是服务端瞬态，允许重试
            return ResourceExhaustedError(msg)

    # "invalid argument" 等明确的请求错误
    if any(kw in msg_lower for kw in _BAD_REQUEST_KEYWORDS):
        return NonRetryableRequestError(msg)

    if any(kw in msg_lower for kw in _RATE_LIMIT_KEYWORDS):
        return ResourceExhaustedError(msg)

    return exc


class LLMVLMGenerator:
    """统一 LLM / VLM 调用器。

    ``provider``（openai / anthropic / gemini）决定请求协议，``model`` 为厂商模型 ID；
    ``base_url`` / ``api_key_env`` 不填时按 provider 取默认值。YAML 里另可给
    temperature / max_tokens / extra_body / api_timeout / 速率限制等可调参数。

    用法见 ``configs/components/llm/*.yaml`` 与 ``tests/test_llm_vlm_generator.py``。
    """

    def __init__(
        self,
        provider: str = "openai",
        model: str = "",
        *,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        api_key_env: Optional[str] = None,
        temperature: Optional[float] = None,
        supports_temperature: bool = True,
        max_tokens: Optional[int] = None,
        max_tokens_param: Optional[str] = None,
        extra_body: Optional[dict] = None,
        extra_headers: Optional[dict] = None,
        json_mode: bool = True,
        max_retries: int = 10,
        retry_delay: float = 1.0,
        api_timeout: Optional[int] = None,
        rate_limiter: Optional[RateLimiter] = None,
        marker: Optional[str] = None,
    ) -> None:
        if not model:
            raise ValueError("LLMVLMGenerator requires `model`")
        self._provider = create_provider(
            provider, model=model, base_url=base_url, api_key=api_key, api_key_env=api_key_env,
            extra_headers=extra_headers, max_tokens_param=max_tokens_param,
        )
        self.provider = provider
        self.model = model
        self.marker = marker or f"{provider}/{model}"
        self.supports_temperature = supports_temperature
        self.temperature = temperature if supports_temperature else None
        self.max_tokens = max_tokens
        self.extra_body = dict(extra_body or {})
        self.json_mode = json_mode
        self.timeout = api_timeout or 1800
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.rate_limiter = rate_limiter

        self.last_usage: Optional[dict] = None
        # 保留最近一次调用的 thinking/reasoning 内容（provider 未返回时为 None）：
        # Anthropic thinking 块、Gemini thought part、OpenAI 兼容服务的 reasoning_content 等。
        self.last_thinking: Optional[str] = None

        # 多轮 chat (JudgerVLMClient) 用的历史。ainvoke 走无状态路径不碰它。
        self._history: list[dict[str, Any]] = []

        # LLM 文本审核自动改写：当 ainvoke 的输入连续触发内容审核拦截
        # （_execute 内层重试耗尽后 reraise ContentModerationError）时，由 pipeline
        # 注入的 rewriter（_rewrite_text_for_moderation）对**用户消息文本**（含剧本）
        # 做最小范围改写后重投，最多 _moderation_rewrite_max_rounds 轮（前几轮最小改动、
        # 最后几轮兜底，即 3+2）。默认 0=关闭。与图像/视频阶段同源同策略。
        self._moderation_rewriter = None
        self._moderation_rewrite_max_rounds: int = 0
        # LLM 阶段审核改写事件记录（供前端「分镜设计」区域统一展示「原始↔过审」对比）。
        # 每条：{stage, marker, original_prompt, final_prompt, rounds, passed}。
        # _moderation_stage_label 由 pipeline 在各 LLM 子阶段边界设置以归类。
        self.moderation_rewrite_records: list[dict] = []
        self._moderation_stage_label: Optional[str] = None

        logging.info(
            "LLMVLMGenerator ready: marker=%s provider=%s model=%s timeout=%ss",
            self.marker, self.provider, self.model, self.timeout,
        )

    # ------------------------------------------------------------------
    # 供 agents / pipelines 使用的 ainvoke / invoke
    # ------------------------------------------------------------------

    async def ainvoke(
        self,
        messages: Union[str, list[dict]],
        response_format: Optional[Type[BaseModel]] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        max_parse_retries: int = 2,
        **_kwargs: Any,
    ) -> Union[str, BaseModel]:
        """异步调用。支持纯文本 / 多模态 messages、Pydantic 结构化输出。

        ``messages`` 约定：
            - ``str``：直接当 user 消息发送
            - ``list[dict]``：每条 ``{"role": ..., "content": ... }``
              content 可以是 ``str``；也可以是 list，元素为
              ``{"type": "text"/"image_url"/"video_url", ...}``

        ``response_format``：传入 Pydantic 类则返回其实例；schema 指令统一拼到
        末尾 user 消息上（见模块顶部的结构化输出说明）。

        ``max_parse_retries``：结构化解析失败（含 LLM 返回空 / 截断 /
        非 JSON）时，用原 prompt 简单重发请求最多 N 次（默认 2）。
        GPT-5 / Claude 等 thinking 模型偶尔因 reasoning 耗尽输出预算
        返回空内容，同 prompt 重发常可拿到正常输出（采样变化或瞬态原因），
        不需要靠 agent 外层 ``@retry`` 兜底导致整阶段被拖很久。
        """
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]

        # ── 内容审核自动改写守卫 ──
        # 当输入连续触发内容审核（_execute reraise ContentModerationError）且 pipeline
        # 注入了 rewriter 时，对用户消息文本做最小范围改写后重投，最多 N 轮（3+2）。
        # ``_skip_moderation_rewrite=True`` 用于 rewriter 自身的改写调用，避免递归。
        rewriter = getattr(self, "_moderation_rewriter", None)
        mod_max_rounds = int(getattr(self, "_moderation_rewrite_max_rounds", 0) or 0)
        if _kwargs.get("_skip_moderation_rewrite"):
            rewriter = None
        guard_on = bool(rewriter) and mod_max_rounds > 0

        cur_messages = messages
        attempt_round = 0      # 已发起的改写轮数（用于 round_idx / is_final 判定）
        applied_rounds = 0     # 实际成功应用到 cur_messages 的改写次数
        original_text: Optional[str] = None
        while True:
            try:
                result = await self._ainvoke_structured(
                    cur_messages,
                    response_format=response_format,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    max_parse_retries=max_parse_retries,
                )
                if applied_rounds > 0:
                    self._record_moderation_rewrite(
                        original_text, self._extract_user_text(cur_messages),
                        rounds=applied_rounds, passed=True,
                    )
                return result
            except ContentModerationError as e:
                if not guard_on or attempt_round >= mod_max_rounds:
                    if applied_rounds > 0:
                        self._record_moderation_rewrite(
                            original_text, self._extract_user_text(cur_messages),
                            rounds=applied_rounds, passed=False,
                        )
                    raise
                if original_text is None:
                    original_text = self._extract_user_text(cur_messages)
                attempt_round += 1
                # 3+2 策略：前几轮最小改动，最后 2 轮走兜底彻底改写。
                is_final = attempt_round > mod_max_rounds - 2
                logging.warning(
                    "[LLM审核改写] 输入连续触发内容审核，调用大模型做第 %d 轮%s改写后重试 (marker=%s)。",
                    attempt_round, "（兜底）" if is_final else "最小", self.marker,
                )
                try:
                    new_messages = await self._rewrite_messages_for_moderation(
                        cur_messages, rewriter, block_reason=str(e),
                        is_final=is_final, round_idx=attempt_round,
                    )
                except Exception as _re:
                    logging.warning("[LLM审核改写] rewriter 调用失败，停止重试: %r", _re)
                    if applied_rounds > 0:
                        self._record_moderation_rewrite(
                            original_text, self._extract_user_text(cur_messages),
                            rounds=applied_rounds, passed=False,
                        )
                    raise e
                if new_messages is None:
                    logging.warning("[LLM审核改写] 大模型未能改写输入（沿用原文），停止重试。")
                    if applied_rounds > 0:
                        self._record_moderation_rewrite(
                            original_text, self._extract_user_text(cur_messages),
                            rounds=applied_rounds, passed=False,
                        )
                    raise e
                cur_messages = new_messages
                applied_rounds += 1

    @staticmethod
    def _extract_user_text(messages: list[dict]) -> str:
        """把 messages 里所有 user 消息的文本拼成一段，用于审核改写记录的原始/最终对比。"""
        parts: list[str] = []
        for msg in messages or []:
            if not isinstance(msg, dict) or msg.get("role") != "user":
                continue
            content = msg.get("content")
            if isinstance(content, str):
                parts.append(content)
            elif isinstance(content, list):
                for p in content:
                    if (
                        isinstance(p, dict)
                        and p.get("type") == "text"
                        and isinstance(p.get("text"), str)
                    ):
                        parts.append(p["text"])
        return "\n\n".join(parts)

    def _record_moderation_rewrite(
        self, original: Optional[str], final: Optional[str], *, rounds: int, passed: bool
    ) -> None:
        """把一次 LLM 阶段审核改写事件追加到 ``self.moderation_rewrite_records``。

        ``_moderation_stage_label`` 由 pipeline 在各 LLM 子阶段边界设置（角色提取 / 分镜设计…），
        供前端按阶段归类展示。best-effort，任何异常都不影响主流程。
        """
        try:
            self.moderation_rewrite_records.append({
                "stage": getattr(self, "_moderation_stage_label", None),
                "marker": self.marker,
                "original_prompt": original or "",
                "final_prompt": final or "",
                "rounds": int(rounds),
                "passed": bool(passed),
            })
        except Exception:
            pass

    async def _ainvoke_structured(
        self,
        messages: list[dict],
        *,
        response_format: Optional[Type[BaseModel]],
        temperature: Optional[float],
        max_tokens: Optional[int],
        max_parse_retries: int,
    ) -> Union[str, BaseModel]:
        """ainvoke 的核心：单组 messages 的请求 + 结构化解析重试（不含审核改写守卫）。"""
        question = self._messages_to_question(messages, response_format=response_format)
        last_err: Optional[Exception] = None

        for attempt in range(max_parse_retries + 1):
            raw = await self._execute(
                question,
                response_format=response_format,
                temperature=temperature,
                max_tokens=max_tokens,
            )

            if response_format is None:
                return raw

            _usage = _format_usage_summary(self.last_usage)

            # Treat empty / whitespace-only response as a parse failure so the
            # simple-retry loop kicks in instead of immediately raising the
            # generic JSONDecodeError that ``json.loads("")`` produces.
            if not raw or not str(raw).strip():
                _empty_hint = _diagnose_empty_response(self.last_usage)
                last_err = ValueError(f"LLM returned empty content — {_empty_hint}")
                if attempt < max_parse_retries:
                    logging.warning(
                        "ainvoke() empty response (attempt %d/%d) for marker=%s — "
                        "%s %s — retrying",
                        attempt + 1, max_parse_retries + 1, self.marker,
                        _empty_hint, _usage,
                    )
                else:
                    logging.error(
                        "ainvoke() empty response after %d attempts for marker=%s — "
                        "%s %s",
                        max_parse_retries + 1, self.marker, _empty_hint, _usage,
                    )
                continue

            try:
                return parse_structured_response(raw, response_format)
            except Exception as parse_err:
                last_err = parse_err
                _refusal_hint = (
                    " ⚠️ looks like a content-moderation refusal (not a truncated JSON) "
                    "— retrying the same prompt unlikely to succeed"
                    if _looks_like_refusal(raw) else ""
                )
                if attempt < max_parse_retries:
                    logging.warning(
                        "ainvoke() structured parse failed (attempt %d/%d, "
                        "raw_len=%d) for marker=%s: %s — %s%s — retrying",
                        attempt + 1, max_parse_retries + 1, len(raw or ""),
                        self.marker, parse_err, _usage, _refusal_hint,
                    )
                else:
                    logging.error(
                        "ainvoke() structured parse failed after %d attempts "
                        "for marker=%s: %s — %s%s (raw=%r)",
                        max_parse_retries + 1, self.marker, parse_err,
                        _usage, _refusal_hint, raw or "",
                    )

        assert last_err is not None
        raise last_err

    async def _rewrite_messages_for_moderation(
        self,
        messages: list[dict],
        rewriter,
        *,
        block_reason: str,
        is_final: bool,
        round_idx: int = 1,
    ) -> Optional[list[dict]]:
        """对触发审核的 messages 里的**用户消息文本**做最小范围改写。

        只改写 ``role == "user"`` 的文本（剧本等敏感内容所在处）；system 模板
        （结构化输出指令等）逐字保留。content 为 list（多模态）时仅改写
        ``{"type": "text"}`` 片段，图片/视频片段原样保留。

        ``round_idx``（1-based）传给 rewriter，供其按轮次选用不同改写模型。

        Returns:
            改写后的新 messages；若没有任何文本被改动则返回 None（调用方据此停止重试）。
        """
        import copy

        new_messages = copy.deepcopy(messages)
        changed = False
        for msg in new_messages:
            if not isinstance(msg, dict) or msg.get("role") != "user":
                continue
            content = msg.get("content")
            if isinstance(content, str):
                new_text = await rewriter(
                    content, block_reason=block_reason, is_final=is_final, round_idx=round_idx
                )
                if new_text and new_text != content:
                    msg["content"] = new_text
                    changed = True
            elif isinstance(content, list):
                for part in content:
                    if (
                        isinstance(part, dict)
                        and part.get("type") == "text"
                        and isinstance(part.get("text"), str)
                        and part["text"].strip()
                    ):
                        new_text = await rewriter(
                            part["text"], block_reason=block_reason,
                            is_final=is_final, round_idx=round_idx,
                        )
                        if new_text and new_text != part["text"]:
                            part["text"] = new_text
                            changed = True
        return new_messages if changed else None

    def invoke(
        self,
        messages: Union[str, list[dict]],
        response_format: Optional[Type[BaseModel]] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs: Any,
    ) -> Union[str, BaseModel]:
        """同步封装。内部跑新事件循环。"""
        return asyncio.run(
            self.ainvoke(messages, response_format, temperature, max_tokens, **kwargs)
        )

    # ------------------------------------------------------------------
    # 供 JudgerVLMClient 使用的多轮 chat（保留 history）
    # ------------------------------------------------------------------

    async def chat(
        self,
        text: str,
        images: Optional[list[str]] = None,
        videos: Optional[list[str]] = None,
        response_format: Optional[Type[BaseModel]] = None,
        reset: bool = False,
        max_parse_retries: int = 1,
    ) -> Union[str, BaseModel]:
        """多轮对话接口。自动维护 ``self._history``。

        失败 / 解析错误策略：
        1. 结构化解析失败时，追加 "请用合法 JSON 重新回答" 的纠错 user 消息，
           按 ``max_parse_retries`` 次重试。
        2. HTTP 异常归一化为项目统一的语义异常后原样抛出（由上层 tenacity 包住）。
        """
        if reset:
            self._history.clear()

        media_urls = self._resolve_media(images or [], videos or [])
        user_text = text + (
            build_schema_instruction(response_format) if response_format else ""
        )

        # history 条目统一为 {role, content, media_urls}，由 provider 转成各自的消息格式
        self._history.append({
            "role": "user",
            "content": user_text,
            "media_urls": media_urls,
        })

        raw = await self._chat_once(response_format=response_format)
        self._history.append({"role": "assistant", "content": raw})

        if response_format is None:
            return raw

        last_err: Optional[Exception] = None
        try:
            return parse_structured_response(raw, response_format)
        except Exception as first_err:
            last_err = first_err

        for attempt in range(max_parse_retries):
            correction = (
                "Your previous response could not be parsed as valid JSON. "
                "Please respond again with ONLY a valid JSON object matching this example:\n"
                f"{build_example_json(response_format)}"
            )
            self._history.append({"role": "user", "content": correction, "media_urls": []})
            retry_raw = await self._chat_once(response_format=response_format)
            self._history.append({"role": "assistant", "content": retry_raw})
            try:
                return parse_structured_response(retry_raw, response_format)
            except Exception as retry_err:
                last_err = retry_err
                logging.warning(
                    "chat() structured parse retry %d/%d failed: %s",
                    attempt + 1, max_parse_retries, retry_err,
                )

        assert last_err is not None
        raise last_err

    def reset_conversation(self) -> None:
        self._history.clear()

    # ------------------------------------------------------------------
    # 内部实现
    # ------------------------------------------------------------------

    async def _chat_once(
        self,
        response_format: Optional[Type[BaseModel]],
    ) -> str:
        """以 ``self._history`` 为基础发起一次多轮请求。"""
        if not self._history:
            raise RuntimeError("_chat_once called with empty history")

        current = self._history[-1]
        history = self._history[:-1]

        question: dict[str, Any] = {
            "prompt_sn": uuid.uuid4().hex[:12],
            "question": current["content"],
            "media_urls": json.dumps(current.get("media_urls") or [], ensure_ascii=False),
            "system_prompt": "",
            "messages": history,
        }
        return await self._execute(
            question,
            response_format=response_format,
            temperature=self.temperature,
            max_tokens=None,
        )

    def _messages_to_question(
        self,
        messages: list[dict],
        response_format: Optional[Type[BaseModel]],
    ) -> dict[str, Any]:
        """把 agents / pipelines 传入的 messages 列表转换为内部 ``question`` dict。

        - 第一条 system → ``system_prompt``
        - 最后一条 user → ``question`` + ``media_urls``
        - 其余按顺序塞进 ``messages`` 供 provider 拼 history
        """
        if not messages:
            raise ValueError("messages cannot be empty")

        system_prompt = ""
        conv = list(messages)
        if conv and conv[0].get("role") == "system":
            system_prompt = self._stringify_content(conv[0].get("content", ""))
            conv = conv[1:]

        if not conv:
            raise ValueError("messages must contain at least one user/assistant turn")

        # 最后一条必须是 user；若不是就把最后一条当 user 处理（但通常就是 user）
        last = conv[-1]
        prior = conv[:-1]

        # 抽图/视频
        last_text, last_media = self._split_content(last.get("content", ""))
        if response_format is not None:
            # 对**所有** provider 都把 schema 指令拼到 prompt 末尾 —— 这是唯一
            # 跨 provider 稳定的结构化输出保证（见模块顶部的结构化输出说明）。
            last_text = (last_text or "") + build_schema_instruction(response_format)

        history: list[dict[str, Any]] = []
        for m in prior:
            role = m.get("role", "user")
            text, media = self._split_content(m.get("content", ""))
            entry: dict[str, Any] = {"role": role, "content": text or ""}
            if media:
                entry["media_urls"] = media
            history.append(entry)

        return {
            "prompt_sn": uuid.uuid4().hex[:12],
            "question": last_text or "",
            "media_urls": json.dumps(last_media, ensure_ascii=False),
            "system_prompt": system_prompt,
            "messages": history,
        }

    @staticmethod
    def _stringify_content(content: Any) -> str:
        """Concat text-only content blocks into a single string."""
        if content is None:
            return ""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for c in content:
                if isinstance(c, dict) and c.get("type") == "text":
                    parts.append(c.get("text", ""))
                elif isinstance(c, str):
                    parts.append(c)
            return "\n".join(p for p in parts if p)
        return str(content)

    @staticmethod
    def _split_content(content: Any) -> tuple[str, list[str]]:
        """把一条消息的 content 拆成 (纯文本, 媒体 URL 列表)。

        兼容下述结构：
        - str
        - [{"type": "text", "text": ...},
           {"type": "image_url", "image_url": {"url": ...}},
           {"type": "video_url", "value": ...} 或 {"type": "video_url", "video_url": {"url": ...}}]
        """
        if content is None:
            return "", []
        if isinstance(content, str):
            return content, []
        if not isinstance(content, list):
            return str(content), []

        text_parts: list[str] = []
        media: list[str] = []
        for c in content:
            if not isinstance(c, dict):
                if isinstance(c, str):
                    text_parts.append(c)
                continue
            ctype = c.get("type")
            if ctype == "text":
                text_parts.append(c.get("text", ""))
            elif ctype == "image_url":
                url = c.get("image_url", {})
                if isinstance(url, dict):
                    url = url.get("url", "")
                if url:
                    media.append(url)
            elif ctype == "video_url":
                url = c.get("value") or c.get("video_url", "")
                if isinstance(url, dict):
                    url = url.get("url", "")
                if url:
                    media.append(url)
            # 其它类型忽略
        return "\n".join(p for p in text_parts if p), media

    @staticmethod
    def _resolve_media(images: list[str], videos: list[str]) -> list[str]:
        """判断传进来的图/视频已经可以直接交给 provider。

        约定：调用方（如 ``JudgerVLMClient``）已经把本地路径换成公网 URL / 转成
        data URI，所以这里不再做重解析。仅做简单类型合并，让视频排在图片后面。
        """
        return list(images) + list(videos)

    async def _execute(
        self,
        question: dict[str, Any],
        *,
        response_format: Optional[Type[BaseModel]],
        temperature: Optional[float],
        max_tokens: Optional[int],
    ) -> str:
        """带内层重试的调用入口。

        内层重试策略（指数退避 + 429/瞬态多次重试 + 4xx/NonRetryable 立即失败）：
        - ``ResourceExhaustedError``（429 / 5xx / httpx 网络 / 空响应）→ 至多
          ``max_retries`` 次（默认 10）
        - ``ContentModerationError``（内容审核，非确定性）→ 至多 ``max_retries`` 次
        - ``NonRetryableRequestError``（4xx 非 429 / invalid argument）→ 立即 fail
        - 其他未知异常 → 至多 ``max(max_retries // 2, 3)`` 次（保守兜底）

        若 ``max_retries <= 1``（测试或用户禁用时）→ 只试一次，不做任何重试。

        外层 agent / Judger 仍可以用 ``@retry`` 叠加语义级重试（如结构化解析失败），
        两层独立。
        """
        # 用户显式设 max_retries<=1 → 单次调用，绕开重试层（便于测试 / 确定性路径）
        if self.max_retries <= 1:
            try:
                return await self._execute_once(
                    question,
                    response_format=response_format,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
            except Exception as e:
                raise _classify_upstream_error(e) from e

        max_attempts = self.max_retries
        default_attempts = max(self.max_retries // 2, 3)
        # 审核拦截重试策略：若已注入 ainvoke 审核改写守卫（_moderation_rewriter），内层
        # **不再原样重投**——PROHIBITED 这类输入审核是确定性的，重投无意义，立即抛给上层
        # 守卫改写过审（避免每个改写候选都白白重试 N 次）。未注入守卫时保留默认的少量重试，
        # 兜底输出侧偶发的非确定性拦截。
        _guard_active = (
            bool(getattr(self, "_moderation_rewriter", None))
            and int(getattr(self, "_moderation_rewrite_max_rounds", 0) or 0) > 0
        )
        _retry_kwargs = dict(
            non_retryable_types=(NonRetryableRequestError, asyncio.CancelledError),
            high_limit_types=(ResourceExhaustedError, ContentModerationError),
            max_attempts=max_attempts,
            default_attempts=default_attempts,
        )
        if _guard_active:
            _retry_kwargs["moderation_attempts"] = 0  # 命中审核立即失败 → 交守卫改写
        retry_cond = retry_with_default_fallback(**_retry_kwargs)

        # AsyncRetrying + with-attempt 模式下 retry_state.fn 为 None，不能直接用
        # dramachain_agent.utils.retry.after_func。写个轻量 after 钩子打印 marker + 次数 + 异常。
        _marker = self.marker
        def _after(retry_state):
            if retry_state.outcome and retry_state.outcome.failed:
                exc = retry_state.outcome.exception()
                logging.warning(
                    "  [内层重试] %s (%d次) %s",
                    _marker, retry_state.attempt_number, repr(exc),
                )

        async for attempt in AsyncRetrying(
            retry=retry_cond,
            wait=wait_exponential(multiplier=self.retry_delay, min=self.retry_delay, max=60.0),
            stop=stop_after_attempt(max_attempts + 1),  # tenacity 硬上限兜底
            after=_after,
            reraise=True,
        ):
            with attempt:
                return await self._execute_once(
                    question,
                    response_format=response_format,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
        # 不会到这里：reraise=True 时失败会抛；成功会 return
        raise RuntimeError("unreachable: AsyncRetrying exited without result")

    async def _execute_once(
        self,
        question: dict[str, Any],
        *,
        response_format: Optional[Type[BaseModel]],
        temperature: Optional[float],
        max_tokens: Optional[int],
    ) -> str:
        """单次 HTTP 请求（一次尝试）。被 ``_execute`` 的重试循环调用。

        封装了：
        - 速率限制
        - provider 媒体预处理（如 gemini 把 URL 下载成 data URI）
        - 请求构造 / 响应解析（provider）
        - 异常归一化
        - token 统计记录
        - per-subtask api_call.log 追加（input + output + usage + 时长）
        """
        if self.rate_limiter is not None:
            await self.rate_limiter.acquire()

        httpx_timeout = httpx.Timeout(self.timeout, connect=30.0)
        effective_temp = temperature if temperature is not None else self.temperature
        if not self.supports_temperature:
            effective_temp = None
        effective_max_tokens = max_tokens if max_tokens is not None else self.max_tokens

        # ── Build api_call.log input summary once; reused for success + failure paths ──
        from dramachain_agent.utils.api_call_log import record_api_call as _api_log
        _t_start = time.time()
        _media_urls_list: list[str] = []
        try:
            _media_urls_list = json.loads(question.get("media_urls", "[]"))
        except Exception:
            pass
        _log_input = {
            "marker": self.marker,
            "provider": self.provider,
            "model": self.model,
            "system_prompt": question.get("system_prompt"),
            "question": question.get("question"),
            "messages_history_count": len(question.get("messages", []) or []),
            "media_urls": _media_urls_list,
            "response_format": (
                response_format.__name__ if response_format else None
            ),
            "temperature": effective_temp,
            "max_tokens": effective_max_tokens,
        }

        try:
            async with httpx.AsyncClient(timeout=httpx_timeout) as client:
                history, media = await self._provider.prepare(
                    client, question.get("messages") or [], _media_urls_list,
                )
                url, headers, body = self._provider.build_request(
                    system_prompt=question.get("system_prompt") or "",
                    history=history,
                    user_text=question.get("question") or "",
                    media_urls=media,
                    temperature=effective_temp,
                    max_tokens=effective_max_tokens,
                    json_mode=self.json_mode and response_format is not None,
                    extra_body=self.extra_body,
                )
                resp = await client.post(url, headers=headers, json=body)
                if resp.status_code != 200:
                    raise RuntimeError(f"HTTP {resp.status_code}: {resp.text}")
                result = self._provider.parse_response(resp.json())
        except Exception as e:
            _api_log(
                api_type="llm",
                model=self.marker,
                input=_log_input,
                output=None,
                status="failed",
                error=repr(e),
                duration_ms=(time.time() - _t_start) * 1000,
            )
            raise _classify_upstream_error(e) from e

        self.last_usage = _normalize_usage(self._provider.usage_family, result.usage_raw)
        self.last_thinking = result.thinking
        auto_record_token_usage(model=self.marker, usage=self.last_usage)

        content = result.text or ""
        # 守卫：API 偶发返回空串会让空字符串流到结构化解析去撞 JSONDecodeError，
        # 把一次重试机会浪费掉，所以无文本视作瞬态，让 tenacity 走重试路径。
        # 但 provider 识别出的审核拦截（blocked_reason）是确定性的，瞬态重投只会把
        # 重试预算烧光，直接抛 ContentModerationError 交上层审核改写守卫最小改写过审。
        if result.blocked_reason or not content:
            _blocked = bool(result.blocked_reason)
            _err_text = (
                f"provider blocked the prompt ({result.blocked_reason}); marker={self.marker}"
                if _blocked else
                f"LLM returned empty response; marker={self.marker}"
            )
            _api_log(
                api_type="llm",
                model=self.marker,
                input=_log_input,
                output={"response": content, "thinking": result.thinking},
                status="failed",
                error=(f"blocked: {result.blocked_reason}" if _blocked else "empty response"),
                usage=self.last_usage,
                duration_ms=(time.time() - _t_start) * 1000,
            )
            raise (ContentModerationError(_err_text) if _blocked
                   else ResourceExhaustedError(_err_text))

        _api_log(
            api_type="llm",
            model=self.marker,
            input=_log_input,
            output={
                "response": content,
                "thinking": result.thinking,
            },
            status="success",
            usage=self.last_usage,
            duration_ms=(time.time() - _t_start) * 1000,
        )
        return content
