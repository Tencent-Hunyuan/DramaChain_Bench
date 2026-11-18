from __future__ import annotations  # py3.9 compat shim
import json
import re
from .base import BaseAdapter, AnswerResult, normalize_usage
from .openai_responses import _as_data_image_url  # 多模态 tool result 的图片引用归一（共用约定）


_VIDEO_EXTS = (".mp4", ".mov", ".webm", ".avi", ".mkv", ".m4v")
_AUDIO_EXTS = (".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aac", ".pcm")


def _is_video_url(url: str) -> bool:
    """Infer media type by URL extension. data:video/... URIs also count as video."""
    if url.startswith("data:"):
        return url.startswith("data:video/")
    lower = url.lower().split("?")[0]
    return lower.endswith(_VIDEO_EXTS)


def _is_audio_url(url: str) -> bool:
    if url.startswith("data:"):
        return url.startswith("data:audio/")
    lower = url.lower().split("?")[0]
    return lower.endswith(_AUDIO_EXTS)


def _media_block(url: str) -> dict:
    """Build a message content block for a media URL.

    OpenAI-compatible providers expect:
    - {"type": "video_url", "video_url": {"url": ...}} for videos
    - {"type": "input_audio", "input_audio": {"url": ...}} for audio
    - {"type": "image_url", "image_url": {"url": ...}} for images
    """
    if _is_video_url(url):
        return {"type": "video_url", "video_url": {"url": url}}
    if _is_audio_url(url):
        return {"type": "input_audio", "input_audio": {"url": url}}
    return {"type": "image_url", "image_url": {"url": url}}


class OpenAICompatibleAdapter(BaseAdapter):
    """Adapter for OpenAI-compatible APIs: OpenAI, DeepSeek, Kimi, Doubao, Ali.

    Supports:
    - Single-turn and multi-turn conversations
    - Vision (single/multi-image per turn)
    - Tool calling (functions)
    - Reasoning/thinking extraction (reasoning_content, <think> tags)
    - Streaming (SSE)
    """

    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")

    def build_request(self, question: dict, model_config: dict) -> dict:
        model = model_config["model"]
        endpoint = model_config["endpoint"]

        messages = self._build_messages(question)
        stream = bool(model_config.get("stream"))

        headers = {"Content-Type": "application/json", **(model_config.get("extra_headers") or {})}

        body = {
            "model": model,
            "messages": messages,
        }
        if stream:
            body["stream"] = True
            # 流式响应默认不带 usage, 用 include_usage 让 usage 出现在最后一个 SSE chunk.
            body["stream_options"] = {"include_usage": True}
        if model_config.get("extra_body"):
            body.update(model_config["extra_body"])

        # ── Tool calling ──
        tools = question.get("tools") or model_config.get("tools")
        if tools:
            body["tools"] = tools
            if question.get("tool_choice") or model_config.get("tool_choice"):
                body["tool_choice"] = question.get("tool_choice") or model_config.get("tool_choice")

        # Store per-request flag so parse methods can read it
        self._reasoning_content_as_response = bool(model_config.get("reasoning_content_as_response"))

        return {
            "url": f"{self.base_url}{endpoint}",
            "headers": headers,
            "body": body,
        }

    async def parse_stream_response(self, response) -> AnswerResult:
        """Parse SSE stream, separating reasoning (thinking) from content."""
        thinking_parts = []
        content_parts = []
        usage = {}
        tool_calls_acc = {}  # index -> {id, type, function: {name, arguments}}
        response_id = None

        async for raw_line in response.aiter_lines():
            if not raw_line.startswith("data:"):
                continue
            data_str = raw_line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                chunk = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            if response_id is None and chunk.get("id"):
                response_id = chunk["id"]
            if chunk.get("usage"):
                usage = chunk["usage"]

            choices = chunk.get("choices", [])
            if not choices:
                continue
            delta = choices[0].get("delta", {})

            rc = delta.get("reasoning") or delta.get("reasoning_content") or ""
            if rc:
                thinking_parts.append(rc)
            ct = delta.get("content", "")
            if ct:
                content_parts.append(ct)

            # Accumulate streaming tool calls
            for tc in (delta.get("tool_calls") or []):
                idx = tc.get("index", 0)
                if idx not in tool_calls_acc:
                    tool_calls_acc[idx] = {
                        "id": tc.get("id", ""),
                        "type": "function",
                        "function": {"name": "", "arguments": ""},
                    }
                if tc.get("id"):
                    tool_calls_acc[idx]["id"] = tc["id"]
                fn = tc.get("function", {})
                if fn.get("name"):
                    tool_calls_acc[idx]["function"]["name"] += fn["name"]
                if fn.get("arguments"):
                    tool_calls_acc[idx]["function"]["arguments"] += fn["arguments"]

        thinking = "".join(thinking_parts).strip() or None
        content = "".join(content_parts).strip()

        # Fallback: some models put all output in reasoning_content
        # with content always null/empty. Treat reasoning_content as the response.
        if not content and thinking and getattr(self, "_reasoning_content_as_response", False):
            content = thinking
            thinking = None

        if not thinking and content:
            m = re.match(r"<think>(.*?)</think>\s*(.*)", content, re.DOTALL)
            if m:
                thinking = m.group(1).strip()
                content = m.group(2).strip()

        tool_calls = list(tool_calls_acc.values()) if tool_calls_acc else None

        # Build assistant_message for passback
        assistant_msg = {"role": "assistant", "content": content}
        if thinking:
            assistant_msg["reasoning_content"] = thinking
        if tool_calls:
            assistant_msg["tool_calls"] = tool_calls

        return AnswerResult(
            response=content,
            thinking=thinking,
            raw_response={"streamed": True, "id": response_id, "usage": usage},
            usage=normalize_usage(usage),
            error=None,
            tool_calls=tool_calls,
            stop_reason=None,
            assistant_message=assistant_msg,
            id=response_id,
        )

    def parse_response(self, raw: dict) -> AnswerResult:
        choice = raw["choices"][0]
        message = choice["message"]
        content = message.get("content", "") or ""
        thinking = message.get("reasoning_content")

        # Fallback: some models put all output in reasoning_content
        # with content always null/empty. Treat reasoning_content as the response.
        if not content and thinking and getattr(self, "_reasoning_content_as_response", False):
            content = thinking
            thinking = None

        # Extract thinking from content when not in a separate field
        if not thinking and content:
            # <think>...</think> format (e.g. QwQ, DeepSeek-R1)
            m = re.match(r"<think>(.*?)</think>\s*(.*)", content, re.DOTALL)
            if m:
                thinking = m.group(1).strip()
                content = m.group(2).strip()

        # ── Tool calls ──
        tool_calls = message.get("tool_calls")
        stop_reason = choice.get("finish_reason")  # "stop" | "tool_calls"

        # ── Build assistant_message for multi-turn passback ──
        # This is the full message that should be appended to conversation
        # history for multi-turn. Must include tool_calls, reasoning_content etc.
        assistant_msg = {"role": "assistant"}
        if content:
            assistant_msg["content"] = content
        else:
            assistant_msg["content"] = None  # OpenAI requires content field
        if thinking:
            assistant_msg["reasoning_content"] = thinking
        if tool_calls:
            assistant_msg["tool_calls"] = tool_calls

        return AnswerResult(
            response=content,
            thinking=thinking,
            raw_response=raw,
            usage=normalize_usage(raw.get("usage")),
            error=None,
            tool_calls=tool_calls,
            stop_reason=stop_reason,
            assistant_message=assistant_msg,
            id=raw.get("id"),
        )

    def _build_messages(self, question: dict) -> list[dict]:
        """Build messages array supporting single-turn and multi-turn.

        Multi-turn flow:
            question["messages"] = [
                {"role": "user", "content": "第一轮问题"},
                {"role": "assistant", "content": "第一轮回答",
                 "reasoning_content": "...",     # optional: reasoning passback
                 "tool_calls": [...]},           # optional: tool calls
                {"role": "tool", "tool_call_id": "xxx", "content": "..."},  # tool result
                {"role": "user", "content": "第二轮问题",
                 "media_urls": ["http://..."]},  # optional: images for this turn
            ]

        Tool result messages may also carry a dict content {"text": ..., "images": [...]}
        (same convention as anthropic/google/responses multimodal passback) — serialized
        as chat content parts. NOTE: standard OpenAI chat protocol restricts tool-message
        content to text; only超集网关（如阿里 dashscope 兼容层）accepts image parts here.
        Callers gate this per-model.

        The current turn's question/images are appended at the end, unless
        ``question["_skip_current_turn"]`` is truthy（tool-result followup 场景：
        messages 以 tool 结尾直接续推，同其余 adapter 的既有语义）.
        """
        messages = []

        # System prompt
        system_prompt = question.get("system_prompt", "")
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        # ── Previous conversation history ──
        prev_messages = question.get("messages", [])
        for msg in prev_messages:
            messages.append(self._normalize_history_message(msg))

        # ── Current turn ──
        if not question.get("_skip_current_turn"):
            media_urls = json.loads(question.get("media_urls", "[]"))
            if media_urls:
                content = [_media_block(u) for u in media_urls]
                content.append({"type": "text", "text": question["question"]})
                messages.append({"role": "user", "content": content})
            else:
                messages.append({"role": "user", "content": question["question"]})

        return messages

    def _normalize_history_message(self, msg: dict) -> dict:
        """Normalize a history message for OpenAI format.

        Handles:
        - User messages with inline images (media_urls field)
        - Assistant messages with reasoning_content passback
        - Assistant messages with tool_calls
        - Tool result messages
        """
        role = msg["role"]

        if role == "user":
            # Check for images in history turn
            media_urls = msg.get("media_urls", [])
            if isinstance(media_urls, str):
                media_urls = json.loads(media_urls)
            text = msg.get("content", "")

            if media_urls:
                content = [_media_block(u) for u in media_urls]
                content.append({"type": "text", "text": text})
                return {"role": "user", "content": content}
            else:
                return {"role": "user", "content": text}

        elif role == "assistant":
            result = {"role": "assistant", "content": msg.get("content")}
            # Pass back reasoning_content for models that need it (DeepSeek-R1 etc.)
            if msg.get("reasoning_content"):
                result["reasoning_content"] = msg["reasoning_content"]
            # Pass back tool_calls
            if msg.get("tool_calls"):
                result["tool_calls"] = msg["tool_calls"]
                # OpenAI: content can be null when tool_calls present
                if not result["content"]:
                    result["content"] = None
            return result

        elif role == "tool":
            content = msg.get("content", "")
            if isinstance(content, dict) and "images" in content:
                # 实验性多模态 tool result（与 anthropic/google/responses 同一调用方约定：
                # {"text": ..., "images": [{url|data|image_base64, mime_type}]}）→
                # chat content parts [text, image_url/video_url...]。标准 OpenAI 协议
                # tool 消息只收 text，仅超集网关（如阿里）接受媒体 parts——调用方需按
                # 模型 gate。列表项按 mime 分流：video/* → video_url 块（qwen-omni 等
                # 支持 video_url 的模型可直接观看），其余 → image_url 块。
                blocks: list[dict] = []
                text = content.get("text") or content.get("result") or ""
                if text:
                    blocks.append({"type": "text",
                                   "text": text if isinstance(text, str) else str(text)})
                for image in content.get("images") or []:
                    if not isinstance(image, dict):
                        continue
                    media_url = _as_data_image_url(image)
                    if not media_url:
                        continue
                    mime = (image.get("mime_type") or image.get("media_type") or "")
                    if media_url.startswith("data:") and not mime:
                        mime = media_url.split(":", 1)[1].split(";", 1)[0]
                    if str(mime).startswith("video/"):
                        blocks.append({"type": "video_url", "video_url": {"url": media_url}})
                    else:
                        blocks.append({"type": "image_url", "image_url": {"url": media_url}})
                content = blocks or (text if isinstance(text, str) else str(text))
            return {
                "role": "tool",
                "tool_call_id": msg["tool_call_id"],
                "content": content,
            }

        else:
            # system or other roles — pass through
            return msg
