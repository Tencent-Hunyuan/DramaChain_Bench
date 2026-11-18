from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class ResourceExhaustedError(Exception):
    """
    Represents a transient "resource exhausted / rate limit" condition from upstream services.

    retry_after_seconds is a best-effort hint for how long callers should wait before retrying.
    """

    message: str
    retry_after_seconds: Optional[float] = None

    def __str__(self) -> str:
        return self.message


@dataclass
class ContentModerationError(Exception):
    """
    Upstream safety / content-moderation rejection.

    These blocks can be non-deterministic (same prompt may pass on retry),
    so callers MAY retry with exponential backoff.
    """

    message: str
    retry_after_seconds: Optional[float] = 10.0

    def __str__(self) -> str:
        return self.message


@dataclass
class SuspectedModerationError(ContentModerationError):
    """疑似内容审核（拦截被上游掩盖成无信息 5xx / API 错误）。

    与 ``ContentModerationError`` 的区别：同一条请求在传输层已连续多次无信息失败，
    再用**同一条 prompt** 原样重试基本无意义（要么是 prompt 触审、要么是上游持续不可用）。
    因此调用方（retry 策略）应**不再原样重试**，直接交给上层改写守卫改写 prompt 后重投。
    仍是 ``ContentModerationError`` 的子类，故改写守卫的 ``except ContentModerationError``
    照常捕获并触发改写。
    """

    message: str
    retry_after_seconds: Optional[float] = 10.0

    def __str__(self) -> str:
        return self.message


@dataclass
class NonRetryableRequestError(Exception):
    """
    Represents a permanent / user-fixable request error (invalid params, unsupported feature, etc.).
    Callers should NOT retry automatically.
    """

    message: str

    def __str__(self) -> str:
        return self.message


# 通用「内容审核 / 风控拦截」措辞。各上游模型 / API 返回的拒绝信息各不相同，集中
# 维护一份规范关键词，供所有视频 / 图像适配器统一识别：命中即按内容审核处理（交上层
# 最小改写过审），而非误当限流 / 资源耗尽空转重试。匹配时对消息 lower() 后做子串匹配
# （中文不受 lower() 影响）。仅收录明确属于审核 / 风控的措辞，避免误伤真实资源错误。
MODERATION_KEYWORDS = (
    # 英文通用
    "moderation", "content policy", "content_policy",
    "safety system", "safety_violations", "usage guidelines",
    "responsible ai", "inappropriate", "nsfw", "harmful content",
    "rejected by", "blocked by",
    # 敏感内容：用子串 "sensitive" 统一兜底，覆盖各家措辞——
    #   sensitive word(s) / sensitive content / sensitive information，
    #   以及豆包/火山的错误码 InputTextSensitiveContentDetected /
    #   OutputImageSensitiveContentDetected（lower 后含 "sensitive"，但因无空格
    #   无法被 "sensitive content" 命中，故此前被误判为 ResourceExhaustedError）。
    "sensitive",
    "datainspectionfailed",  # 阿里绿网（DataInspectionFailed）
    "prompt_text_translate_audit_fail", "translate_audit_fail",
    "audit_fail", "audit fail",
    # 风控（Failure to pass the risk control system）
    "risk control", "risk_control", "risk-control",
    # 输出图内容安全拒绝（HTTP 422 "output image not security"）
    "image not security",
    # 中文通用
    "审核", "风控", "风险控制", "命中敏感", "敏感词", "敏感",
)


# 审核 / 风控类报错文本写入 ContentModerationError.message 时的截断上限。部分上游把真正
# 的拒绝原因（如 ``"code":"DataInspectionFailed","message":"Green net check failed for text
# (input)..."``）嵌在 ``{'code':1021,'msg':'大模型结果解析失败:{... 长 JSON ...}'}`` 的尾部，
# 旧的 200 字符截断刚好切在 ``submit_time`` 前，把关键原因全切掉 → FAILED.txt / 异常文本里
# 看不到真实原因。放宽到 1200 字符可完整保留审核原因，同时仍避免把整段超大响应灌进日志。
MODERATION_MSG_MAXLEN = 1200


def brief_moderation_text(text, limit: int = MODERATION_MSG_MAXLEN) -> str:
    """把上游审核/风控响应文本截断到 ``limit`` 字符（供 ContentModerationError.message 用）。

    与旧的 ``msg_str[:200]`` 相比：上限更大以保留真实拒绝原因；超长时追加 ``…(truncated)``
    标记，避免误以为响应到此为止。``limit`` 足够大时一般会带上完整的 ``DataInspectionFailed``
    / ``Green net check failed`` 等审核明细。
    """
    s = "" if text is None else str(text)
    if len(s) <= limit:
        return s
    return s[:limit] + "…(truncated)"


def is_moderation_message(text) -> bool:
    """判断一段上游错误 / 状态消息是否属于内容审核 / 风控拦截。

    供各视频 / 图像适配器统一调用，补齐各自 ``_MODERATION_KEYWORDS`` 可能遗漏的措辞
    （例如 "Failure to pass the risk control system" 应归入审核而非配额耗尽）。
    """
    if not text:
        return False
    s = str(text).lower()
    return any(kw in s for kw in MODERATION_KEYWORDS)


def is_empty_success_shell(payload) -> bool:
    """检测「空成功壳」响应。

    某些上游会把【失败 / 被内容安全审核拦截】的异步视频任务，降级成一个看似成功、
    却没有任何结果的信封返回，例如：

        {'code': 0, 'msg': 'OK', 'answer': None, 'task_id': '', ...}

    这类响应 code/msg 表现为成功，但 ``answer`` 为空、也没有任何错误明细。这种空壳通常
    很快返回（远短于真实生成所需的时间），且只在特定「问题内容」的镜头上稳定复现——
    其本质是入口侧内容/输入审核的静默拦截，应按内容审核处理，而不是当成限流空转重试。

    判定（全部满足）：
      1. payload 是 dict；
      2. 没有可用结果：``answer`` 为空（None / 空列表 / 空串）；
      3. 不是限流 / 过载信号（msg 不含 429 / overloaded / resource exhausted 等关键词）；
      4. 信封显式表现为成功：``code`` 为 0/'0'，或 ``msg`` 为 ok / success / 成功 之类。
         （要求显式成功信号，避免把完全空的 ``{}`` 误判为空壳。）
    """
    if not isinstance(payload, dict):
        return False
    # 有结果就不是空壳
    if payload.get("answer"):
        return False
    msg = str(payload.get("msg", "")).strip().lower()
    rate_keywords = (
        "429", "resource exhausted", "resource_exhausted", "overloaded",
        "engineoverloaded", "too many requests", "servicing too many",
        "please try again later", "rate limit",
    )
    if any(k in msg for k in rate_keywords):
        return False
    code = payload.get("code", "__missing__")
    code_ok = code in (0, "0")
    msg_ok = msg in ("ok", "success", "succeeded", "succeed", "成功")
    return code_ok or msg_ok
