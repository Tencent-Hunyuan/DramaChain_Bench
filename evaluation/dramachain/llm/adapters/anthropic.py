from __future__ import annotations  # py3.9 compat shim
import json
import re

from .base import BaseAdapter, AnswerResult, normalize_usage


_DATA_URI_RE = re.compile(r"^data:([^;,]+);base64,(.*)$", re.DOTALL)


def _build_image_source(url: str) -> dict:
    """Map an image reference to an Anthropic-compatible `source` block.

    Anthropic /v1/messages accepts two image source shapes:
    - ``{"type": "url", "url": "https://..."}``   (server-side fetch)
    - ``{"type": "base64", "media_type": "image/png", "data": "..."}``

    When callers pass a ``data:image/<mime>;base64,<payload>`` URI (e.g. a
    local file that was inlined upstream), passing it as ``type=url`` causes
    Claude to attempt a URL download and return HTTP 400 with
    ``"Unable to download the file"``. Detect the data-URI form and
    translate it to the native base64 source shape.
    """
    m = _DATA_URI_RE.match(url)
    if m:
        return {"type": "base64", "media_type": m.group(1), "data": m.group(2)}
    return {"type": "url", "url": url}


def _normalize_tool_result_content(content) -> str | list[dict]:
    """Convert internal text+images tool content to Anthropic tool_result content."""
    if not isinstance(content, dict) or "images" not in content:
        if isinstance(content, str):
            return content if content.strip() else "Tool returned no textual output."
        return json.dumps(content, ensure_ascii=False)

    blocks: list[dict] = []
    text = content.get("text") or content.get("result") or ""
    if text:
        blocks.append({"type": "text", "text": text if isinstance(text, str) else str(text)})
    for idx, image in enumerate(content.get("images") or [], 1):
        if not isinstance(image, dict):
            continue
        data = image.get("data") or image.get("image_base64") or image.get("url")
        if not isinstance(data, str) or not data:
            continue
        mime_type = image.get("mime_type") or image.get("media_type") or "image/png"
        source = _build_image_source(data) if data.startswith(("http://", "https://", "data:")) else {
            "type": "base64",
            "media_type": mime_type,
            "data": data,
        }
        blocks.append({"type": "image", "source": source})
    return blocks or "Tool returned no textual output."


def _clean_text_blocks(content):
    """Remove empty Anthropic text blocks, including nested tool_result content."""
    if isinstance(content, str):
        return content if content.strip() else "Tool returned no textual output."
    if not isinstance(content, list):
        return content

    cleaned = []
    for block in content:
        if not isinstance(block, dict):
            cleaned.append(block)
            continue
        if block.get("type") == "text" and not str(block.get("text", "")).strip():
            continue
        if block.get("type") == "tool_result":
            nested = block.get("content", "")
            block = {**block, "content": _clean_text_blocks(nested)}
        cleaned.append(block)
    return cleaned or [{"type": "text", "text": "Tool returned no textual output."}]


class AnthropicAdapter(BaseAdapter):
    """Adapter for Anthropic /v1/messages API.

    Supports:
    - Single-turn and multi-turn conversations
    - Vision (single/multi-image per turn)
    - Tool use (Anthropic-native format)
    - Extended thinking with thinking block passback
    - Thinking blocks MUST be passed back unmodified in multi-turn

    Anthropic thinking passback rules:
    - thinking blocks are part of the assistant message content array
    - In multi-turn, you MUST include the full thinking blocks from previous turns
    - thinking blocks must NOT be modified
    - tool_use blocks come after thinking in the content array
    """

    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")

    def build_request(self, question: dict, model_config: dict) -> dict:
        model = model_config["model"]
        endpoint = model_config["endpoint"]
        max_tokens = model_config.get("max_tokens", 4096)

        # Prompt Cache 总开关: 注册表不配 cache_control 时,
        # 三处 cache 标记 (system prompt / 历史断点 / 顶层 body) 全部不下发 ——
        # 单轮 / judge 场景 cache 永远不命中, 写入只赔不赚.
        cache_control = model_config.get("cache_control")

        body = {
            "model": model,
            "max_tokens": max_tokens,
            "messages": self._build_messages(question, cache_control=cache_control),
        }

        system_prompt = question.get("system_prompt", "")
        if system_prompt:
            block = {"type": "text", "text": system_prompt}
            if cache_control:
                block["cache_control"] = cache_control
            body["system"] = [block]

        # ── Extra body params (thinking, output_config, etc.) ──
        if model_config.get("extra_body"):
            body.update(model_config["extra_body"])

        # ── Prompt Cache (auto mode: top-level cache_control) ──
        if cache_control:
            body["cache_control"] = cache_control

        # ── Streaming (SSE) ──
        # Anthropic switches to SSE only when the body carries stream:true.
        # The caller (llm/gateway.py) reads model_config["stream"] to pick the stream
        # transport and then calls parse_stream_response to reassemble events.
        # Long max-effort thinking responses otherwise risk the connection being
        # closed before the full body lands (RemoteProtocolError).
        if model_config.get("stream"):
            body["stream"] = True

        # ── Tool use ──
        tools = question.get("tools") or model_config.get("tools")
        if tools:
            # Convert OpenAI tool format to Anthropic format if needed
            body["tools"] = self._convert_tools(tools)
            if question.get("tool_choice") or model_config.get("tool_choice"):
                body["tool_choice"] = (
                    question.get("tool_choice") or model_config.get("tool_choice")
                )

        # ── Extra headers (auth, anthropic-version, anthropic-beta, etc.) ──
        headers = {"Content-Type": "application/json", **(model_config.get("extra_headers") or {})}

        return {
            "url": f"{self.base_url}{endpoint}",
            "headers": headers,
            "body": body,
        }

    def apply_structured_output(
        self, body: dict, *,
        json_schema: dict | None = None,
        schema_name: str = "result",
        json_mode: bool = False,
        temperature: float | None = None,
    ) -> None:
        """Anthropic API does not support response_format / json_schema.

        Structured output is achieved via prompt instructions only.
        Temperature is skipped when thinking is enabled (Anthropic constraint).
        """
        # json_schema: intentionally ignored — prompt must instruct JSON output
        if temperature is not None:
            # Anthropic does not allow temperature when thinking is enabled
            if "thinking" not in body:
                body["temperature"] = temperature

    def parse_response(self, raw: dict) -> AnswerResult:
        text_parts = []
        thinking_parts = []
        tool_use_blocks = []

        for block in raw.get("content", []):
            btype = block.get("type")
            if btype == "text":
                text_parts.append(block["text"])
            elif btype == "thinking":
                thinking_parts.append(block["thinking"])
            elif btype == "tool_use":
                tool_use_blocks.append(block)

        stop_reason = raw.get("stop_reason")  # "end_turn" | "tool_use" | "max_tokens"

        # Build tool_calls in a normalized format
        tool_calls = None
        if tool_use_blocks:
            tool_calls = [
                {
                    "id": tb["id"],
                    "type": "function",
                    "function": {
                        "name": tb["name"],
                        "arguments": json.dumps(tb["input"], ensure_ascii=False),
                    },
                    # Also keep Anthropic-native format for passback
                    "_anthropic_raw": tb,
                }
                for tb in tool_use_blocks
            ]

        # Build assistant_message for passback — MUST include full content array
        # with thinking blocks unmodified for Anthropic multi-turn
        assistant_msg = {
            "role": "assistant",
            "content": raw.get("content", []),  # Pass back the FULL content array
        }

        return AnswerResult(
            response="\n".join(text_parts),
            thinking="\n".join(thinking_parts) if thinking_parts else None,
            raw_response=raw,
            usage={},
            error=None,
            tool_calls=tool_calls,
            stop_reason=stop_reason,
            assistant_message=assistant_msg,
            id=raw.get("id"),
        )

    async def parse_stream_response(self, response) -> AnswerResult:
        """Aggregate an Anthropic Messages SSE stream into an AnswerResult.

        Reconstructs the FULL content array (text / thinking+signature /
        tool_use) and feeds it through parse_response, so the result is
        byte-equivalent to the non-stream path. This is critical for multi-turn
        thinking passback — thinking blocks must be returned unmodified with
        their signature, and tool_use blocks with their parsed input.

        Event sequence (https://docs.anthropic.com/en/api/messages-streaming):
          message_start        → input usage skeleton
          content_block_start   → new block (text / thinking / tool_use)
          content_block_delta   → text_delta | thinking_delta | signature_delta
                                  | input_json_delta (partial tool args JSON)
          content_block_stop    → finalize tool_use input JSON
          message_delta         → stop_reason + cumulative output usage
          message_stop / ping   → ignored
          error                 → surfaced as result.error
        """
        blocks: dict[int, dict] = {}   # index → reconstructed content block
        json_acc: dict[int, str] = {}  # index → accumulated input_json_delta
        stop_reason = None
        usage: dict = {}
        error = None
        message_id = None

        async for raw_line in response.aiter_lines():
            if not raw_line.startswith("data:"):
                continue
            data_str = raw_line[5:].strip()
            if not data_str:
                continue
            try:
                evt = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            etype = evt.get("type", "")

            if etype == "message_start":
                message = evt.get("message") or {}
                message_id = message.get("id")
                usage = dict(message.get("usage", {}) or {})

            elif etype == "content_block_start":
                idx = evt.get("index", len(blocks))
                cb = dict(evt.get("content_block") or {})
                btype = cb.get("type")
                if btype == "text":
                    cb.setdefault("text", "")
                elif btype == "thinking":
                    cb.setdefault("thinking", "")
                    cb.setdefault("signature", "")
                elif btype == "tool_use":
                    cb.setdefault("input", {})
                    json_acc[idx] = ""
                blocks[idx] = cb

            elif etype == "content_block_delta":
                idx = evt.get("index", 0)
                blk = blocks.get(idx)
                if blk is None:
                    continue
                delta = evt.get("delta") or {}
                dtype = delta.get("type")
                if dtype == "text_delta":
                    blk["text"] = blk.get("text", "") + delta.get("text", "")
                elif dtype == "thinking_delta":
                    blk["thinking"] = blk.get("thinking", "") + delta.get("thinking", "")
                elif dtype == "signature_delta":
                    blk["signature"] = blk.get("signature", "") + delta.get("signature", "")
                elif dtype == "input_json_delta":
                    json_acc[idx] = json_acc.get(idx, "") + delta.get("partial_json", "")

            elif etype == "content_block_stop":
                idx = evt.get("index", 0)
                if idx in json_acc:
                    blk = blocks.get(idx)
                    raw_json = json_acc.get(idx) or ""
                    if blk is not None:
                        try:
                            blk["input"] = json.loads(raw_json) if raw_json.strip() else {}
                        except json.JSONDecodeError:
                            blk["input"] = {}

            elif etype == "message_delta":
                d = evt.get("delta") or {}
                if d.get("stop_reason"):
                    stop_reason = d["stop_reason"]
                if evt.get("usage"):
                    usage.update(evt["usage"])

            elif etype == "error":
                error = json.dumps(evt.get("error") or evt, ensure_ascii=False)

        # Reassemble the ordered content array and reuse parse_response so the
        # streamed result matches the non-stream shape exactly.
        content = [blocks[i] for i in sorted(blocks)]
        result = self.parse_response(
            {"id": message_id, "content": content, "stop_reason": stop_reason, "usage": usage}
        )
        result.usage = normalize_usage(usage)
        if error and result.error is None:
            result.error = error
        return result

    def _build_messages(self, question: dict, cache_control: dict | None = None) -> list[dict]:
        """Build messages supporting multi-turn with thinking passback.

        Anthropic multi-turn format:
            [
                {"role": "user", "content": [...]},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "...", "signature": "..."},
                    {"type": "text", "text": "..."},
                    {"type": "tool_use", "id": "...", "name": "...", "input": {...}},
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "...", "content": "..."},
                ]},
                {"role": "user", "content": "下一轮问题"},
            ]
        """
        messages = []

        # ── Previous conversation history ──
        prev_messages = question.get("messages", [])
        for msg in prev_messages:
            messages.append(self._normalize_history_message(msg))

        # ── Prompt caching: mark last history message for cache breakpoint ──
        # 受注册表 cache_control 门控: 未配置时不打断点.
        if messages and cache_control:
            self._inject_cache_control(messages[-1])

        # ── Current turn ──
        if not question.get("_skip_current_turn"):
            media_urls = json.loads(question.get("media_urls", "[]"))
            if media_urls:
                content = [
                    {"type": "image", "source": _build_image_source(u)}
                    for u in media_urls
                ]
                content.append({"type": "text", "text": question["question"]})
                messages.append({"role": "user", "content": content})
            else:
                messages.append({"role": "user", "content": question["question"]})

        return messages

    def _normalize_history_message(self, msg: dict) -> dict:
        """Normalize a history message for Anthropic format.

        Critical: assistant messages with thinking blocks must be passed back
        with the FULL content array (including thinking blocks) unmodified.
        """
        role = msg["role"]

        if role == "user":
            media_urls = msg.get("media_urls", [])
            if isinstance(media_urls, str):
                media_urls = json.loads(media_urls)
            text = msg.get("content", "")

            if media_urls:
                content = [
                    {"type": "image", "source": _build_image_source(u)}
                    for u in media_urls
                ]
                if isinstance(text, str) and text.strip():
                    content.append({"type": "text", "text": text})
                return {"role": "user", "content": content}
            elif isinstance(text, list):
                # Already in Anthropic content block format (e.g., tool_result)
                return {"role": "user", "content": _clean_text_blocks(text)}
            else:
                return {"role": "user", "content": _clean_text_blocks(text)}

        elif role == "assistant":
            content = msg.get("content")
            tool_calls = msg.get("tool_calls") or []

            blocks: list[dict] = []
            if isinstance(content, list):
                # Already in Anthropic content block format (thinking / tool_use / ...)
                blocks.extend(_clean_text_blocks(content))
            elif isinstance(content, str) and content.strip():
                blocks.append({"type": "text", "text": content})

            # Convert OpenAI tool_calls into Anthropic tool_use blocks so a
            # subsequent user.tool_result has a matching tool_use to pair with
            # (Anthropic's Messages API rejects orphan tool_results with
            # ``Each tool_result block must have a corresponding tool_use``).
            for tc in tool_calls:
                fn = tc.get("function") or {}
                try:
                    arguments = json.loads(fn.get("arguments") or "{}")
                except (json.JSONDecodeError, TypeError):
                    arguments = {}
                blocks.append({
                    "type": "tool_use",
                    "id": tc.get("id") or "",
                    "name": fn.get("name") or "",
                    "input": arguments,
                })

            if not blocks:
                blocks = [{"type": "text", "text": "Assistant returned no textual output."}]
            return {"role": "assistant", "content": blocks}

        elif role == "tool":
            # Convert from OpenAI tool format to Anthropic tool_result format.
            # Anthropic supports multimodal tool_result.content blocks, so preserve
            # internal {text, images} tool observations when present.
            return {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": msg.get("tool_call_id", msg.get("tool_use_id", "")),
                        "content": _normalize_tool_result_content(msg.get("content", "")),
                    }
                ],
            }

        else:
            return msg

    @staticmethod
    def _inject_cache_control(msg: dict) -> None:
        """Add cache_control breakpoint to the last content block of a message.

        This marks the end of the cacheable prefix so that Anthropic can
        reuse KV-cache for everything up to (and including) this block.
        """
        content = msg.get("content")
        if isinstance(content, list) and content:
            content[-1]["cache_control"] = {"type": "ephemeral"}
        elif isinstance(content, str):
            # Convert plain string to block format so we can attach cache_control
            msg["content"] = [
                {"type": "text", "text": content, "cache_control": {"type": "ephemeral"}},
            ]

    def _convert_tools(self, tools: list[dict]) -> list[dict]:
        """Convert OpenAI tool format to Anthropic format if needed.

        OpenAI: {"type": "function", "function": {"name": ..., "parameters": ...}}
        Anthropic: {"name": ..., "description": ..., "input_schema": ...}
        """
        result = []
        for tool in tools:
            if "function" in tool:
                # OpenAI format → Anthropic
                fn = tool["function"]
                result.append({
                    "name": fn["name"],
                    "description": fn.get("description", ""),
                    "input_schema": fn.get("parameters", {"type": "object", "properties": {}}),
                })
            elif "name" in tool:
                # Already Anthropic format
                result.append(tool)
            else:
                result.append(tool)
        return result
