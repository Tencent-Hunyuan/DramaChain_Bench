from __future__ import annotations  # py3.9 compat shim
import json
from .base import BaseAdapter, AnswerResult, normalize_usage

_VIDEO_EXTS = (".mp4", ".mov", ".webm", ".avi", ".mkv", ".m4v")


def _is_video_url(url: str) -> bool:
    if url.startswith("data:"):
        return url.startswith("data:video/")
    lower = url.lower().split("?")[0]
    return lower.endswith(_VIDEO_EXTS)


def _responses_media_block(url: str) -> dict:
    """Build Responses API content block: input_video or input_image."""
    if _is_video_url(url):
        return {"type": "input_video", "video_url": url}
    return {"type": "input_image", "image_url": url}


def _as_data_image_url(image: dict) -> str | None:
    data = image.get("data") or image.get("image_base64") or image.get("url")
    if not isinstance(data, str) or not data:
        return None
    if data.startswith(("http://", "https://", "data:")):
        return data
    mime_type = image.get("mime_type") or image.get("media_type") or "image/png"
    return f"data:{mime_type};base64,{data}"


def _build_function_call_output(content):
    """Build experimental multimodal function_call_output.output for Responses API."""
    if not isinstance(content, dict) or "images" not in content:
        return content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)

    blocks = []
    text = content.get("text") or content.get("result") or ""
    if text:
        blocks.append({"type": "input_text", "text": text if isinstance(text, str) else str(text)})
    for image in content.get("images") or []:
        if not isinstance(image, dict):
            continue
        image_url = _as_data_image_url(image)
        if image_url:
            blocks.append({"type": "input_image", "image_url": image_url})
    return blocks or (text if isinstance(text, str) else str(text))


class OpenAIResponsesAdapter(BaseAdapter):
    """Adapter for OpenAI Responses API (POST <base_url>/responses).

    Supports:
    - Single-turn and multi-turn conversations
    - Vision (single/multi-image)
    - Reasoning blocks (non-stream: reasoning_text; stream: reasoning_summary_text)
    - Tool calling (function_call output blocks)
    - SSE streaming via parse_stream_response
    - Multi-turn state via previous_response_id (server-side) or full-history
      replay when use_previous_response_id=False (for gateways that don't
      persist streamed resp_* ids)
    """

    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")

    def build_request(self, question: dict, model_config: dict) -> dict:
        model = model_config["model"]
        endpoint = model_config["endpoint"]
        stream = bool(model_config.get("stream"))

        use_prev_id = model_config.get("use_previous_response_id", True)
        system_role = model_config.get("system_role", "system")
        input_msgs, prev_resp_id = self._build_input(question, use_prev_id, system_role)

        body = {
            "model": model,
            "input": input_msgs,
        }
        if stream:
            body["stream"] = True
        if prev_resp_id:
            body["previous_response_id"] = prev_resp_id
        if model_config.get("extra_body"):
            body.update(model_config["extra_body"])

        # ── Tool calling ──
        tools = question.get("tools") or model_config.get("tools")
        if tools:
            body["tools"] = self._convert_tools(tools)

        return {
            "url": f"{self.base_url}{endpoint}",
            "headers": {"Content-Type": "application/json", **(model_config.get("extra_headers") or {})},
            "body": body,
        }

    def apply_structured_output(
        self, body: dict, *,
        json_schema: dict | None = None,
        schema_name: str = "result",
        json_mode: bool = False,
        temperature: float | None = None,
    ) -> None:
        """Responses API uses text.format for structured output.

        json_schema → json_object fallback because Responses API requires
        strict: true + additionalProperties: false on all objects, which is
        too restrictive for complex/dynamic schemas.
        """
        if json_schema is not None or json_mode:
            body["text"] = {"format": {"type": "json_object"}}
        if temperature is not None:
            body["temperature"] = temperature

    async def parse_stream_response(self, response) -> AnswerResult:
        """Parse Responses API SSE stream.

        Key events (only `data:` lines carry the payload, `event:` is redundant
        since each data object has its own `type` field):
          - response.created / response.completed → response.id, usage
          - response.output_text.delta            → text token
          - response.reasoning_text.delta         → reasoning token
          - response.output_item.added            → function_call skeleton (call_id, name)
          - response.function_call_arguments.delta→ args token (keyed by output_index)
          - response.failed / error               → populate error

        The final response.id is carried into assistant_message.response_id so the
        next turn's _build_input can attach it as previous_response_id.
        """
        text_parts = []
        reasoning_parts = []
        fc_acc: dict[int, dict] = {}
        response_id = None
        status = None
        usage = {}
        error = None
        final_resp = None

        async for raw_line in response.aiter_lines():
            if not raw_line.startswith("data:"):
                continue
            data_str = raw_line[5:].strip()
            if not data_str or data_str == "[DONE]":
                continue
            try:
                evt = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            etype = evt.get("type", "")

            if etype == "response.created":
                resp = evt.get("response") or {}
                if resp.get("id"):
                    response_id = resp["id"]

            elif etype == "response.output_text.delta":
                text_parts.append(evt.get("delta", ""))

            elif etype in (
                "response.reasoning_text.delta",
                "response.reasoning_summary_text.delta",
            ):
                reasoning_parts.append(evt.get("delta", ""))

            elif etype == "response.output_item.added":
                item = evt.get("item") or {}
                if item.get("type") == "function_call":
                    idx = evt.get("output_index", len(fc_acc))
                    fc_acc[idx] = {
                        "id": item.get("call_id", item.get("id", "")),
                        "name": item.get("name", ""),
                        "arguments": "",
                        "_raw": item,
                    }

            elif etype == "response.function_call_arguments.delta":
                idx = evt.get("output_index", 0)
                if idx in fc_acc:
                    fc_acc[idx]["arguments"] += evt.get("delta", "")

            elif etype == "response.completed":
                resp = evt.get("response") or {}
                if resp.get("id"):
                    response_id = resp["id"]
                if resp.get("usage"):
                    usage = resp["usage"]
                status = resp.get("status", "completed")
                final_resp = resp

            elif etype in ("response.failed", "response.incomplete", "error"):
                err = evt.get("error") or evt.get("response", {}).get("error") or evt
                error = json.dumps(err, ensure_ascii=False)
                status = "failed"

        tool_calls = None
        if fc_acc:
            tool_calls = [
                {
                    "id": fc["id"],
                    "type": "function",
                    "function": {
                        "name": fc["name"],
                        "arguments": fc["arguments"] or "{}",
                    },
                    "_responses_raw": fc.get("_raw", {}),
                }
                for _, fc in sorted(fc_acc.items())
            ]

        content_text = "".join(text_parts)
        assistant_msg = {
            "role": "assistant",
            "response_id": response_id,
            "content": content_text,
        }
        if tool_calls:
            assistant_msg["tool_calls"] = tool_calls

        return AnswerResult(
            response=content_text,
            thinking="".join(reasoning_parts) if reasoning_parts else None,
            raw_response=final_resp or {"streamed": True, "id": response_id},
            usage=normalize_usage(usage),
            error=error,
            tool_calls=tool_calls,
            stop_reason=status,
            assistant_message=assistant_msg,
            id=response_id,
        )

    def parse_response(self, raw: dict) -> AnswerResult:
        text_parts = []
        reasoning_parts = []
        function_calls = []

        for block in raw.get("output", []):
            btype = block.get("type")
            if btype == "message":
                for c in block.get("content", []):
                    if c.get("type") == "output_text":
                        text_parts.append(c["text"])
            elif btype == "reasoning":
                for c in block.get("content", []):
                    if c.get("type") == "reasoning_text":
                        reasoning_parts.append(c["text"])
                if not reasoning_parts:
                    for s in block.get("summary", []):
                        if s.get("type") == "summary_text":
                            reasoning_parts.append(s["text"])
            elif btype == "function_call":
                function_calls.append(block)

        stop_reason = raw.get("status")  # "completed" | "incomplete" etc.

        # Normalize tool calls
        tool_calls = None
        if function_calls:
            tool_calls = [
                {
                    "id": fc.get("call_id", fc.get("id", "")),
                    "type": "function",
                    "function": {
                        "name": fc.get("name", ""),
                        "arguments": fc.get("arguments", "{}"),
                    },
                    "_responses_raw": fc,
                }
                for fc in function_calls
            ]

        # Build assistant message for passback — carry response_id for
        # previous_response_id in subsequent turns (server-side state).
        # Also carry content/tool_calls (parity with the streaming path): in
        # full-history-replay mode (use_previous_response_id=False) the input is
        # rebuilt from messages, and without tool_calls the replayed history
        # loses its function_call items (providers then reject the orphan
        # function_call_output, e.g. Doubao MissingParameter input.status).
        assistant_msg = {
            "role": "assistant",
            "response_id": raw.get("id"),
        }
        _text_joined = "\n".join(text_parts)
        if _text_joined:
            assistant_msg["content"] = _text_joined
        if tool_calls:
            assistant_msg["tool_calls"] = tool_calls

        return AnswerResult(
            response="\n".join(text_parts),
            thinking="\n".join(reasoning_parts) if reasoning_parts else None,
            raw_response=raw,
            usage=normalize_usage(raw.get("usage")),
            error=None,
            tool_calls=tool_calls,
            stop_reason=stop_reason,
            assistant_message=assistant_msg,
            id=raw.get("id"),
        )

    def _media_block(self, url: str) -> dict:
        """Build one media content block. Subclasses may override to translate
        refs into provider-specific blocks (e.g. Doubao File API file_id)."""
        return _responses_media_block(url)

    def _build_input(
        self, question: dict, use_prev_id: bool = True,
        system_role: str = "system",
    ) -> tuple[list[dict], str | None]:
        """Build input array and extract previous_response_id.

        Uses previous_response_id for multi-turn state (server-side context).
        When a response_id is found in history, only new messages after the
        last assistant turn are sent; the server fills in the rest.

        If use_prev_id=False, always sends full history (needed when the
        backend doesn't persist streamed responses, so streamed resp_* ids
        aren't retrievable).

        system_role: role for the system prompt item. Defaults to "system";
        some reasoning models (e.g. Meta muse-spark) only honor "developer".
        """
        prev_messages = question.get("messages", [])

        # Find the last assistant message carrying a response_id
        prev_resp_id = None
        last_resp_idx = -1
        if use_prev_id:
            for i, msg in enumerate(prev_messages):
                if msg.get("role") == "assistant" and msg.get("response_id"):
                    prev_resp_id = msg["response_id"]
                    last_resp_idx = i

        messages = []

        if prev_resp_id:
            # Server holds context up to last_resp_idx — only send new items
            for msg in prev_messages[last_resp_idx + 1:]:
                messages.extend(self._normalize_new_message(msg))
        else:
            # First turn or no response_id — send full history
            system_prompt = question.get("system_prompt", "")
            if system_prompt:
                messages.append({"role": system_role, "content": system_prompt})
            for msg in prev_messages:
                messages.extend(self._normalize_new_message(msg))

        # ── Current turn ──
        if not question.get("_skip_current_turn"):
            media_urls = json.loads(question.get("media_urls", "[]"))
            if media_urls:
                content = [self._media_block(u) for u in media_urls]
                content.append({"type": "input_text", "text": question["question"]})
                messages.append({"role": "user", "content": content})
            else:
                messages.append({"role": "user", "content": question["question"]})

        return messages, prev_resp_id

    def _normalize_new_message(self, msg: dict) -> list[dict]:
        """Convert a history message into Responses API input items."""
        role = msg.get("role", "")

        if role == "user":
            media_urls = msg.get("media_urls", [])
            if isinstance(media_urls, str):
                media_urls = json.loads(media_urls)
            text = msg.get("content", "")
            if media_urls:
                content = [self._media_block(u) for u in media_urls]
                content.append({"type": "input_text", "text": text})
                return [{"role": "user", "content": content}]
            return [{"role": "user", "content": text}]

        elif role == "tool":
            return [{
                "type": "function_call_output",
                "call_id": msg.get("tool_call_id", msg.get("call_id", "")),
                "output": _build_function_call_output(msg.get("content", "")),
            }]

        elif role == "assistant":
            # Used when previous_response_id isn't available (e.g. streamed
            # responses on gateways that don't persist) — serialize the full
            # assistant turn back into Responses API input items:
            #   optional assistant text + one function_call item per tool_call.
            items: list[dict] = []
            content = msg.get("content", "")
            if content:
                items.append({"role": "assistant", "content": content})
            for tc in msg.get("tool_calls") or []:
                raw = tc.get("_responses_raw") or {}
                fn = tc.get("function", {})
                items.append({
                    "type": "function_call",
                    "call_id": raw.get("call_id") or tc.get("id", ""),
                    "name": raw.get("name") or fn.get("name", ""),
                    "arguments": raw.get("arguments") or fn.get("arguments", "{}"),
                })
            return items or [{"role": "assistant", "content": ""}]

        else:
            return [msg]

    def _convert_tools(self, tools: list[dict]) -> list[dict]:
        """Convert OpenAI chat tools format to Responses API format.

        Chat Completions: {"type": "function", "function": {"name": ..., "parameters": ...}}
        Responses API:    {"type": "function", "name": ..., "parameters": ..., "description": ...}
        """
        result = []
        for tool in tools:
            fn = tool.get("function")
            if fn:
                converted = {
                    "type": "function",
                    "name": fn["name"],
                }
                if fn.get("description"):
                    converted["description"] = fn["description"]
                if fn.get("parameters"):
                    converted["parameters"] = fn["parameters"]
                result.append(converted)
            else:
                result.append(tool)
        return result
