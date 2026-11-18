from __future__ import annotations  # py3.9 compat shim
from abc import ABC, abstractmethod
from dataclasses import dataclass


def normalize_usage(raw: dict | None) -> dict:
    """把各家响应体里的 usage（流式时取自末尾的 SSE 事件）归一成统一键。

    输出键（原始数据里缺的项不输出；total_tokens 缺省时取 prompt 与 completion 之和）：
      prompt_tokens = input_tokens、completion_tokens = output_tokens、total_tokens、
      cache_hit_tokens = cache_read_input_tokens、cache_write_tokens = cache_creation_input_tokens、
      reasoning_tokens

    兼容的输入形态：
      - OpenAI Chat     : prompt_tokens / completion_tokens / *_tokens_details
      - Anthropic       : input_tokens / output_tokens / cache_*_input_tokens
      - OpenAI Responses: input_tokens / output_tokens / *_tokens_details
    """
    if not raw:
        return {}
    usage: dict = {}

    prompt = raw.get("prompt_tokens", raw.get("input_tokens"))
    if prompt is not None:
        usage["prompt_tokens"] = prompt
        usage["input_tokens"] = prompt

    completion = raw.get("completion_tokens", raw.get("output_tokens"))
    if completion is not None:
        usage["completion_tokens"] = completion
        usage["output_tokens"] = completion

    total = raw.get("total_tokens")
    if total is None and prompt is not None and completion is not None:
        total = prompt + completion
    if total is not None:
        usage["total_tokens"] = total

    # cached prompt tokens: OpenAI nests under *_tokens_details, Anthropic is flat
    prompt_details = raw.get("prompt_tokens_details") or raw.get("input_tokens_details") or {}
    cached = prompt_details.get("cached_tokens")
    if cached is None:
        cached = raw.get("cache_read_input_tokens")
    if cached is not None:
        usage["cache_hit_tokens"] = cached
        usage["cache_read_input_tokens"] = cached

    cache_write = raw.get("cache_creation_input_tokens")
    if cache_write is not None:
        usage["cache_write_tokens"] = cache_write
        usage["cache_creation_input_tokens"] = cache_write

    completion_details = raw.get("completion_tokens_details") or raw.get("output_tokens_details") or {}
    reasoning = completion_details.get("reasoning_tokens")
    if reasoning is not None:
        usage["reasoning_tokens"] = reasoning

    return usage


@dataclass
class AnswerResult:
    response: str
    thinking: str | None
    raw_response: dict
    usage: dict
    error: str | None
    # ── Multi-turn & Tool calling extensions ──
    tool_calls: list[dict] | None = None     # tool_call objects from response
    stop_reason: str | None = None           # "stop" | "tool_use" | "end_turn" etc.
    assistant_message: dict | None = None    # full assistant message for passback
    id: str | None = None                    # provider response id from body / SSE chunks


class BaseAdapter(ABC):
    """Base adapter interface.

    ## Question dict schema (extended)

    Single-turn (legacy, always supported):
        {
            "prompt_sn": "T001",
            "question": "图中有几只蝴蝶？",
            "media_urls": "[]",          # JSON-encoded list of image URLs
            "system_prompt": "",
        }

    Multi-turn (new):
        {
            "prompt_sn": "T001",
            "question": "...",           # latest user message
            "media_urls": "[]",          # images for latest turn
            "system_prompt": "",
            "messages": [                # previous conversation turns
                {"role": "user", "content": "..."},
                {"role": "assistant", "content": "...", ...},
                ...
            ],
            "tools": [                   # tool definitions (OpenAI format)
                {"type": "function", "function": {"name": ..., "parameters": ...}},
            ],
        }

    When "messages" is present, the adapter should build the full conversation
    history and append the current turn at the end.

    When "tools" is present, the adapter should include tool definitions in the
    request body.
    """

    @abstractmethod
    def build_request(self, question: dict, model_config: dict) -> dict:
        """Return {url, headers, body}."""

    @abstractmethod
    def parse_response(self, raw: dict) -> AnswerResult:
        """Parse raw API response into unified AnswerResult."""

    async def parse_stream_response(self, response) -> AnswerResult:
        """Parse SSE stream response. Override in subclasses that support streaming."""
        raise NotImplementedError

    def apply_structured_output(
        self, body: dict, *,
        json_schema: dict | None = None,
        schema_name: str = "result",
        json_mode: bool = False,
        temperature: float | None = None,
    ) -> None:
        """Apply structured output config to request body.

        Each adapter overrides this to handle API-specific format differences.
        Default implementation uses OpenAI Chat Completions format.

        Args:
            json_schema: Full JSON Schema for strict structured output.
            json_mode: If True, request JSON output without schema enforcement.
            temperature: Sampling temperature override.
        """
        if json_schema is not None:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": schema_name, "schema": json_schema},
            }
        # json_mode without schema: skip for base adapter (openai_compat)
        # because not all providers support json_object (e.g. Doubao).
        # Prompt-based JSON instruction is sufficient.
        if temperature is not None:
            body["temperature"] = temperature
