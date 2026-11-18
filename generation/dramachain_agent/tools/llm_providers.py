"""Public-API providers used by ``LLMVLMGenerator``: OpenAI-compatible, Anthropic, Gemini."""

from __future__ import annotations

import base64
import os
from dataclasses import dataclass, field
from typing import Any, Optional

import httpx

from dramachain_agent.utils.exceptions import NonRetryableRequestError

_VIDEO_EXTS = (".mp4", ".mov", ".webm", ".mkv", ".avi")


@dataclass
class ProviderResult:
    text: str = ""
    thinking: Optional[str] = None
    usage_raw: dict = field(default_factory=dict)
    blocked_reason: Optional[str] = None


def split_data_uri(uri: str) -> tuple[str, str]:
    header, _, payload = uri.partition(",")
    mime = header[5:].split(";", 1)[0] or "application/octet-stream"
    return mime, payload


def is_video_ref(url: str) -> bool:
    if url.startswith("data:"):
        return url[5:].startswith("video/")
    return url.split("?", 1)[0].lower().endswith(_VIDEO_EXTS)


async def fetch_as_data_uri(client: httpx.AsyncClient, url: str) -> str:
    resp = await client.get(url, follow_redirects=True)
    resp.raise_for_status()
    mime = resp.headers.get("content-type", "").split(";", 1)[0].strip()
    if not mime:
        mime = "video/mp4" if is_video_ref(url) else "image/png"
    return f"data:{mime};base64,{base64.b64encode(resp.content).decode('ascii')}"


class BaseProvider:
    name = ""
    usage_family = ""
    default_base_url = ""
    default_api_key_env = ""

    def __init__(
        self,
        *,
        model: str,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        api_key_env: Optional[str] = None,
        extra_headers: Optional[dict] = None,
        max_tokens_param: Optional[str] = None,
    ) -> None:
        self.model = model
        self.base_url = (base_url or self.default_base_url).rstrip("/")
        env = api_key_env or self.default_api_key_env
        self.api_key = api_key or os.environ.get(env, "")
        if not self.api_key:
            raise RuntimeError(f"Missing API key for provider '{self.name}': set environment variable {env}")
        self.extra_headers = dict(extra_headers or {})
        self.max_tokens_param = max_tokens_param or "max_tokens"

    async def prepare(self, client: httpx.AsyncClient, history: list[dict], media_urls: list[str]):
        return history, media_urls

    def build_request(self, **kwargs: Any) -> tuple[str, dict, dict]:
        raise NotImplementedError

    def parse_response(self, data: dict) -> ProviderResult:
        raise NotImplementedError


class OpenAICompatProvider(BaseProvider):
    name = "openai"
    usage_family = "openai_compat"
    default_base_url = "https://api.openai.com/v1"
    default_api_key_env = "OPENAI_API_KEY"
    _BLOCK_FINISH = {"content_filter", "sensitive"}

    @staticmethod
    def _content(text: str, media_urls: list[str]):
        if not media_urls:
            return text
        parts: list[dict] = [{"type": "text", "text": text}] if text else []
        for url in media_urls:
            if is_video_ref(url):
                parts.append({"type": "video_url", "video_url": {"url": url}})
            else:
                parts.append({"type": "image_url", "image_url": {"url": url}})
        return parts

    def build_request(self, *, system_prompt, history, user_text, media_urls, temperature, max_tokens,
                      json_mode, extra_body):
        messages: list[dict] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        for h in history:
            messages.append({"role": h.get("role", "user"),
                             "content": self._content(h.get("content") or "", h.get("media_urls") or [])})
        messages.append({"role": "user", "content": self._content(user_text, media_urls)})
        body: dict[str, Any] = {"model": self.model, "messages": messages}
        if temperature is not None:
            body["temperature"] = temperature
        if max_tokens is not None:
            body[self.max_tokens_param] = max_tokens
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        body.update(extra_body or {})
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json",
                   **self.extra_headers}
        return f"{self.base_url}/chat/completions", headers, body

    def parse_response(self, data):
        usage = data.get("usage") or {}
        choices = data.get("choices") or []
        if not choices:
            return ProviderResult(usage_raw=usage)
        choice = choices[0]
        msg = choice.get("message") or {}
        content = msg.get("content") or ""
        if isinstance(content, list):
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        thinking = msg.get("reasoning_content") or msg.get("reasoning")
        finish = choice.get("finish_reason")
        refusal = msg.get("refusal")
        if finish in self._BLOCK_FINISH:
            blocked = f"finish_reason={finish}"
        elif isinstance(refusal, str) and refusal.strip():
            blocked = f"refusal={refusal[:200]}"
        else:
            blocked = None
        return ProviderResult(text=content, thinking=thinking if isinstance(thinking, str) and thinking else None,
                              usage_raw=usage, blocked_reason=blocked)


class AnthropicProvider(BaseProvider):
    name = "anthropic"
    usage_family = "anthropic"
    default_base_url = "https://api.anthropic.com"
    default_api_key_env = "ANTHROPIC_API_KEY"
    default_max_tokens = 16384

    @staticmethod
    def _content(text: str, media_urls: list[str]) -> list[dict]:
        parts: list[dict] = []
        for url in media_urls:
            if is_video_ref(url):
                raise NonRetryableRequestError(
                    "Anthropic models do not accept video input; enable video_frame_fallback for this judger")
            if url.startswith("data:"):
                mime, payload = split_data_uri(url)
                parts.append({"type": "image", "source": {"type": "base64", "media_type": mime, "data": payload}})
            else:
                parts.append({"type": "image", "source": {"type": "url", "url": url}})
        if text:
            parts.append({"type": "text", "text": text})
        if not parts:
            raise ValueError("Anthropic message content cannot be empty")
        return parts

    def build_request(self, *, system_prompt, history, user_text, media_urls, temperature, max_tokens,
                      json_mode, extra_body):
        messages = [{"role": h.get("role", "user"),
                     "content": self._content(h.get("content") or "", h.get("media_urls") or [])}
                    for h in history]
        messages.append({"role": "user", "content": self._content(user_text, media_urls)})
        body: dict[str, Any] = {"model": self.model, "messages": messages,
                                "max_tokens": max_tokens or self.default_max_tokens}
        if system_prompt:
            body["system"] = system_prompt
        if temperature is not None:
            body["temperature"] = temperature
        body.update(extra_body or {})
        if "thinking" in body:
            body.pop("temperature", None)  # extended thinking rejects a custom temperature
        headers = {"x-api-key": self.api_key, "anthropic-version": "2023-06-01",
                   "content-type": "application/json", **self.extra_headers}
        return f"{self.base_url}/v1/messages", headers, body

    def parse_response(self, data):
        texts, thoughts = [], []
        for block in data.get("content") or []:
            if block.get("type") == "text":
                texts.append(block.get("text", ""))
            elif block.get("type") == "thinking":
                thoughts.append(block.get("thinking", ""))
        blocked = "stop_reason=refusal" if data.get("stop_reason") == "refusal" else None
        return ProviderResult(text="".join(texts), thinking="\n".join(t for t in thoughts if t) or None,
                              usage_raw=data.get("usage") or {}, blocked_reason=blocked)


class GeminiProvider(BaseProvider):
    name = "gemini"
    usage_family = "google"
    default_base_url = "https://generativelanguage.googleapis.com"
    default_api_key_env = "GEMINI_API_KEY"
    _BLOCK_FINISH = {"SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "IMAGE_SAFETY"}

    async def prepare(self, client, history, media_urls):
        async def inline(urls: list[str]) -> list[str]:
            return [u if u.startswith("data:") else await fetch_as_data_uri(client, u) for u in urls]

        new_history = []
        for h in history:
            if h.get("media_urls"):
                h = {**h, "media_urls": await inline(h["media_urls"])}
            new_history.append(h)
        return new_history, await inline(media_urls)

    @staticmethod
    def _parts(text: str, media_urls: list[str]) -> list[dict]:
        parts: list[dict] = []
        for url in media_urls:
            mime, payload = split_data_uri(url)
            parts.append({"inlineData": {"mimeType": mime, "data": payload}})
        if text:
            parts.append({"text": text})
        return parts or [{"text": ""}]

    def build_request(self, *, system_prompt, history, user_text, media_urls, temperature, max_tokens,
                      json_mode, extra_body):
        contents = [{"role": "model" if h.get("role") == "assistant" else "user",
                     "parts": self._parts(h.get("content") or "", h.get("media_urls") or [])}
                    for h in history]
        contents.append({"role": "user", "parts": self._parts(user_text, media_urls)})
        body: dict[str, Any] = {"contents": contents}
        if system_prompt:
            body["systemInstruction"] = {"parts": [{"text": system_prompt}]}
        gen: dict[str, Any] = {}
        if temperature is not None:
            gen["temperature"] = temperature
        if max_tokens is not None:
            gen["maxOutputTokens"] = max_tokens
        if json_mode:
            gen["responseMimeType"] = "application/json"
        extra = dict(extra_body or {})
        gen.update(extra.pop("generationConfig", None) or {})
        if gen:
            body["generationConfig"] = gen
        body.update(extra)
        headers = {"x-goog-api-key": self.api_key, "Content-Type": "application/json", **self.extra_headers}
        return f"{self.base_url}/v1beta/models/{self.model}:generateContent", headers, body

    def parse_response(self, data):
        usage = data.get("usageMetadata") or {}
        feedback = data.get("promptFeedback") or {}
        if feedback.get("blockReason"):
            return ProviderResult(usage_raw=usage, blocked_reason=f"promptFeedback.blockReason={feedback['blockReason']}")
        candidates = data.get("candidates") or []
        if not candidates:
            return ProviderResult(usage_raw=usage)
        cand = candidates[0]
        texts, thoughts = [], []
        for part in (cand.get("content") or {}).get("parts") or []:
            if "text" in part:
                (thoughts if part.get("thought") else texts).append(part["text"])
        finish = cand.get("finishReason")
        blocked = f"finishReason={finish}" if finish in self._BLOCK_FINISH and not texts else None
        return ProviderResult(text="".join(texts), thinking="\n".join(thoughts) or None,
                              usage_raw=usage, blocked_reason=blocked)


PROVIDERS: dict[str, type[BaseProvider]] = {
    "openai": OpenAICompatProvider,
    "anthropic": AnthropicProvider,
    "gemini": GeminiProvider,
}


def create_provider(provider: str, **kwargs: Any) -> BaseProvider:
    try:
        cls = PROVIDERS[provider]
    except KeyError:
        raise ValueError(f"Unknown provider '{provider}'. Choose one of: {', '.join(sorted(PROVIDERS))}") from None
    return cls(**kwargs)
