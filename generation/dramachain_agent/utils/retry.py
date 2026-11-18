import asyncio
import contextvars
import random
import tenacity
import traceback
import logging

from tenacity import wait_random_exponential

from dramachain_agent.utils.exceptions import ContentModerationError, NonRetryableRequestError, ResourceExhaustedError, SuspectedModerationError

# 单个 prompt 连续触发文本审核失败的最大次数。达到该阈值后 generator 不再原样重试，
# 直接 reraise ContentModerationError，交由上层（pipeline）改写 prompt 后重投。
MODERATION_MAX_ATTEMPTS = 3

# 自由编辑（用户手改 prompt）路径开关：置 True 时，内容审核拦截（ContentModerationError）
# **立即失败、不重试**——因为此路径由用户手动改 prompt，对同一 prompt 空转 3 次
# （每次可能因厂商 API 拥塞耗时十几分钟）纯属浪费、还让前端长时间「生成中」。
# 那套「审核后重试」的预算本是留给 pipeline 的自动改写重投，与交互式自由编辑无关。
# 用 ContextVar 以便随 asyncio.to_thread / 新事件循环 Task 的 copy_context 正确传播。
free_edit_no_moderation_retry: contextvars.ContextVar = contextvars.ContextVar(
    "free_edit_no_moderation_retry", default=False
)


def after_func(retry_state: tenacity.RetryCallState) -> None:
    if retry_state.outcome.failed:
        exc = retry_state.outcome.exception()
        logging.warning(
            f"  [重试] {retry_state.fn.__name__} "
            f"({retry_state.attempt_number}次) {repr(exc)}"
        )
        logging.debug(traceback.format_exception(type(exc), exc, exc.__traceback__))


class retry_with_default_fallback(tenacity.retry_base):
    """通用重试策略：除明确不可重试的异常外，所有失败均重试。

    五层判定（按顺序）：
    1. non_retryable_types     → 永不重试（参数错误、用户取消等）
    2. moderation_types        → 最多 moderation_attempts 次（文本审核拦截专项；
                                 同一 prompt 连续被审核拦截 N 次后不再原样重试，
                                 reraise 给上层改写 prompt 后重投）
    3. limited_types           → 最多 limited_attempts 次（上游限流/过载专项；
                                 默认包含 ResourceExhaustedError；配合 ≥60s 退避
                                 避免把宝贵的 50 次预算全耗在一条被 overload 的请求上）
    4. high_limit_types        → 最多 max_attempts 次（网络超时、连接断开等瞬态错误）
    5. 其他所有异常             → 最多 default_attempts 次（兜底：空响应等）
    """

    def __init__(
        self,
        # SuspectedModerationError（疑似审核：传输层已连续无信息失败多次）不再原样重试，
        # 直接 reraise 交上层改写守卫改写 prompt 后重投，避免用同一条请求空转重试拖慢改写。
        non_retryable_types=(NonRetryableRequestError, asyncio.CancelledError, SuspectedModerationError),
        limited_types=(ResourceExhaustedError,),
        limited_attempts=30,
        high_limit_types=(),
        max_attempts=50,
        default_attempts=6,
        moderation_types=(ContentModerationError,),
        moderation_attempts=MODERATION_MAX_ATTEMPTS,
    ):
        self.non_retryable_types = tuple(non_retryable_types)
        self.limited_types = tuple(limited_types)
        self.limited_attempts = limited_attempts
        self.high_limit_types = tuple(high_limit_types)
        self.max_attempts = max_attempts
        self.default_attempts = default_attempts
        self.moderation_types = tuple(moderation_types)
        self.moderation_attempts = moderation_attempts
        super().__init__()

    def __call__(self, retry_state):
        if not retry_state.outcome.failed:
            return False
        exc = retry_state.outcome.exception()
        if isinstance(exc, self.non_retryable_types):
            return False
        # moderation 判定优先：同一 prompt 连续审核失败 moderation_attempts 次后停止
        # 原样重试（上层会改写 prompt 再投），避免把重试预算耗在注定被拦的文案上。
        if isinstance(exc, self.moderation_types):
            # 自由编辑路径：审核拦截立即失败，不重试（用户会自行改 prompt）。
            if free_edit_no_moderation_retry.get():
                return False
            return retry_state.attempt_number <= self.moderation_attempts
        # limited 判定**优先于** high_limit；即使调用方把 ResourceExhaustedError 也
        # 塞进 high_limit_types（旧代码约定），这里会先命中 limited 分支。
        if isinstance(exc, self.limited_types):
            return retry_state.attempt_number <= self.limited_attempts
        if isinstance(exc, self.high_limit_types):
            return retry_state.attempt_number <= self.max_attempts
        return retry_state.attempt_number <= self.default_attempts


def make_wait_with_retry_after(multiplier: float = 4.0, exp_max: float = 120.0):
    """构造 tenacity wait callable；各 generator 共用，避免重复实现。

    - ResourceExhaustedError（限流/过载）：**不走指数退避**，固定 wait
      ``retry_after_seconds + 0–3s 抖动``。上游过载通常 10 秒级就恢复，多次
      密集轻轻试比偶尔长等更容易抓住恢复窗口；长间隔只是让我们错过窗口。
    - ContentModerationError（审核）：``max(retry_after_seconds, 指数退避) + 0–5s``；
      安全策略的冷却时间一般较长，给指数退避保险上限。
    - 其他可重试异常（如 aiohttp.ClientError / TimeoutError）：纯指数退避。

    与 retry_with_default_fallback 配合：limited_attempts=30（默认）× 固定
    ~10s ≈ 5-6 分钟总耗时。
    """
    exp_wait = wait_random_exponential(multiplier=multiplier, max=exp_max)

    def _wait(retry_state: tenacity.RetryCallState) -> float:
        base = float(exp_wait(retry_state))
        try:
            exc = retry_state.outcome.exception()
        except Exception:
            exc = None
        retry_after = getattr(exc, "retry_after_seconds", None) if exc else None
        if isinstance(exc, ResourceExhaustedError) and retry_after:
            try:
                return float(retry_after) + random.uniform(0, 3.0)
            except Exception:
                return float(retry_after)
        if isinstance(exc, ContentModerationError) and retry_after:
            try:
                return max(float(retry_after), base) + random.uniform(0, 5.0)
            except Exception:
                return base
        return base

    return _wait
