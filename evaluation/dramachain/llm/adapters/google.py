from __future__ import annotations  # py3.9 compat shim
import json
from .base import BaseAdapter, AnswerResult


def _video_fps(override: float | None = None) -> float:
    """视频抽帧帧率（附到 videoMetadata.fps）。Gemini 默认 1fps，对短剧快动作会漏中间动作
    →理解幻觉。调用方（judge）按被评视频范围下发 override（单shot=5/跨shot=3/成片=1）；
    未下发时用 5。Gemini 允许 (0,24]。"""
    if override is not None:
        try:
            return max(0.1, min(24.0, float(override)))
        except Exception:
            pass
    return 5.0


def _build_media_part(url: str, video_fps: float | None = None) -> dict | None:
    """把一条媒体 URL 转成 Gemini part。视频 part 追加 videoMetadata.fps（须挂在 Part 层，
    与 inlineData/fileData 平级，不能塞进 inlineData 内）——否则 Gemini 按默认 1fps 抽帧。
    video_fps 由调用方按视频范围下发（单/跨/成片不同），None 时回退 _video_fps() 默认。"""
    if not isinstance(url, str) or not url:
        return None
    part: dict = {}
    if url.startswith("data:") and "," in url:
        header, b64_data = url.split(",", 1)
        if not b64_data:
            return None
        mime = header.split(":")[1].split(";")[0]
        part["inlineData"] = {"mimeType": mime, "data": b64_data}
    elif "://" in url:
        mime = _infer_mime(url)
        part["fileData"] = {"fileUri": url, "mimeType": mime}
    else:
        return None
    if str(mime).startswith("video/"):
        part["videoMetadata"] = {"fps": _video_fps(video_fps)}
    return part


_VIDEO_EXT_TO_MIME = {
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
    ".webm": "video/webm",
    ".avi": "video/x-msvideo",
    ".mkv": "video/x-matroska",
    ".m4v": "video/mp4",
}


# promptFeedback.blockReason 枚举（输入被 Gemini 拒绝）— 仅做错误信息可读化
_BLOCK_REASON_DESC = {
    "BLOCKLIST": "输入命中 Gemini 关键词黑名单（与 SAFETY 不同，通常无法绕过）",
    "SAFETY": "输入被安全过滤拦截（暴力/色情/仇恨等）",
    "PROHIBITED_CONTENT": "输入含明确禁止的内容",
    "IMAGE_SAFETY": "图片被安全过滤拦截",
    "OTHER": "其他原因（Gemini 未明示，看 raw）",
}

# candidate.finishReason 枚举（有 candidate 但 parts 为空）
_FINISH_REASON_DESC = {
    "MAX_TOKENS": "输出 token 用尽（含 thinking 预算）\n  建议：加大 maxOutputTokens 或调低 thinkingLevel",
    "SAFETY": "输出被安全过滤拦截",
    "RECITATION": "输出命中受版权保护内容",
    "BLOCKLIST": "输出命中关键词黑名单",
    "PROHIBITED_CONTENT": "输出含明确禁止的内容",
    "SPII": "输出含敏感个人身份信息",
    "LANGUAGE": "不支持的语言",
    "OTHER": "其他原因（Gemini 未明示）",
}


def _infer_mime(url: str) -> str:
    """Infer mimeType for a URL by extension. Falls back to image/jpeg."""
    lower = url.lower().split("?")[0]
    for ext, mime in _VIDEO_EXT_TO_MIME.items():
        if lower.endswith(ext):
            return mime
    if lower.endswith(".png"):
        return "image/png"
    if lower.endswith(".webp"):
        return "image/webp"
    if lower.endswith((".jpg", ".jpeg")):
        return "image/jpeg"
    return "image/jpeg"


def _decode_data_uri(data: str, fallback_mime: str = "image/png") -> tuple[str, str]:
    if data.startswith("data:") and "," in data:
        header, payload = data.split(",", 1)
        mime = header.split(":", 1)[1].split(";", 1)[0] if ":" in header else fallback_mime
        return mime or fallback_mime, payload
    return fallback_mime, data


def _build_function_response_payload(content, fr_media_style: str = "sibling") -> dict:
    """Convert internal text+images tool content to a Gemini functionResponse ``response`` dict.

    fr_media_style（媒体挂载形态，取舍见 _normalize_history_message）：
    - "sibling"（默认）：图片剥离为同轮兄弟 parts，response 文本注明
      "[N image(s) attached below]"。Gemini 3 之前的模型可能拒收官方
      ``functionResponse.parts`` 字段，因此作为默认。
    - "fr_parts"：图片走官方 ``functionResponse.parts``（FunctionResponsePart/
      inlineData，Gemini 3 系官方支持），response 文本注明图片在本响应的 parts 中。
      gemini-3.1-pro 只能可靠消费该官方形态（sibling 形态下输出碎片）。
    """
    if isinstance(content, str):
        try:
            parsed = json.loads(content)
            if isinstance(parsed, dict):
                return parsed
            return {"result": content}
        except json.JSONDecodeError:
            return {"result": content}
    if not isinstance(content, dict):
        return {"result": str(content)}
    if "images" not in content:
        return content

    text = content.get("text") or content.get("result") or ""
    n_images = len(content.get("images") or [])
    if n_images:
        if fr_media_style == "fr_parts":
            text = f"{text}\n[{n_images} image(s) attached in this function response]"
        else:
            # Images are attached as sibling inlineData parts in the same user turn
            # (see _tool_result_image_parts); functionResponse itself can only hold text.
            text = f"{text}\n[{n_images} image(s) attached below]"
    return {"result": text if isinstance(text, str) else str(text)}


def _tool_result_image_parts(content) -> list[dict]:
    """Extract Gemini inlineData parts from a tool result's ``images`` list.

    Gemini's ``functionResponse.response`` can only carry text, so image observations
    returned by tools are emitted as sibling image parts in the same user turn as the
    functionResponse. Without this, the model is blind to every tool-read image.
    Accepts image items as dicts ({data|image_base64|url, mime_type|media_type}) or
    raw/data-URI strings. Inline base64 → ``inlineData``; an http(s) URL (e.g. an image
    offloaded to object storage to keep the request body small) → ``fileData.fileUri``,
    resolved server-side.
    """
    if not isinstance(content, dict):
        return []
    parts: list[dict] = []
    for img in content.get("images") or []:
        data = img.get("data") or img.get("image_base64") or img.get("url") if isinstance(img, dict) else img
        mime = (img.get("mime_type") or img.get("media_type")) if isinstance(img, dict) else None
        if not isinstance(data, str) or not data:
            continue
        if data.startswith("data:") and "," in data:
            header, b64 = data.split(",", 1)
            if not b64:
                continue
            if ";" in header:
                mime = mime or header.split(";", 1)[0].replace("data:", "")
            data = b64
        elif "://" in data:
            parts.append({"fileData": {"fileUri": data, "mimeType": mime or _infer_mime(data)}})
            continue
        if not mime:
            mime = "image/png"
        parts.append({"inlineData": {"mimeType": mime, "data": data}})
    return parts


def _split_tool_result_media(content) -> tuple[list[dict], list[dict]]:
    """fr_parts 形态的媒体拆分：(functionResponse.parts 内嵌项, 兄弟 URL 兜底项).

    官方 ``FunctionResponsePart`` 的 data union **只有 inlineData**（base64），没有
    fileData——因此 base64/data-URI 图片进 functionResponse.parts（官方通道），
    http(s) URL 图片无法内嵌，仍以兄弟 fileData part 兜底（调用方若要全官方通道，
    应传 base64/data URI）。解析规则与 _tool_result_image_parts 一致。
    """
    if not isinstance(content, dict):
        return [], []
    fr_parts: list[dict] = []
    sibling_parts: list[dict] = []
    for img in content.get("images") or []:
        data = img.get("data") or img.get("image_base64") or img.get("url") if isinstance(img, dict) else img
        mime = (img.get("mime_type") or img.get("media_type")) if isinstance(img, dict) else None
        if not isinstance(data, str) or not data:
            continue
        if data.startswith("data:") and "," in data:
            header, b64 = data.split(",", 1)
            if not b64:
                continue
            if ";" in header:
                mime = mime or header.split(";", 1)[0].replace("data:", "")
            data = b64
        elif "://" in data:
            sibling_parts.append({"fileData": {"fileUri": data, "mimeType": mime or _infer_mime(data)}})
            continue
        fr_parts.append({"inlineData": {"mimeType": mime or "image/png", "data": data}})
    return fr_parts, sibling_parts


class GoogleAdapter(BaseAdapter):
    """Adapter for the Gemini API (generateContent).

    Supports:
    - Single-turn and multi-turn conversations
    - Vision (single/multi-image per turn, inline + file URI)
    - Tool calling (function declarations)
    - Thinking config (thinkingLevel)
    - extra_body pass-through (shallow update; `tools` list is concatenated
      with any functionDeclarations entry already present)
    """

    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")

    def build_request(self, question: dict, model_config: dict) -> dict:
        endpoint = model_config["endpoint"]
        if model_config.get("stream"):
            endpoint = endpoint.replace(":generateContent", ":streamGenerateContent?alt=sse")

        headers = {"Content-Type": "application/json", **(model_config.get("extra_headers") or {})}

        # Build contents with history + current turn
        contents = self._build_contents(question)
        body = {"contents": contents}

        system_prompt = question.get("system_prompt", "")
        if system_prompt:
            body["system_instruction"] = {"parts": [{"text": system_prompt}]}

        thinking_level = model_config.get("thinking_level")
        if thinking_level:
            body["generationConfig"] = {
                "thinkingConfig": {"thinkingLevel": thinking_level}
            }

        # ── Tool calling ──
        tools = question.get("tools") or model_config.get("tools")
        if tools:
            body["tools"] = [{"functionDeclarations": self._convert_tools(tools)}]

        # ── extra_body pass-through ──
        # Gemini's `tools` field is a list of tool-config entries
        # (functionDeclarations / google_search / codeExecution / ...),
        # so when both question-level functions and extra_body built-in
        # tools are present, concat them as separate entries instead of
        # letting extra_body clobber the functionDeclarations wrapper.
        if model_config.get("extra_body"):
            for key, val in model_config["extra_body"].items():
                if key == "tools" and isinstance(body.get("tools"), list) and isinstance(val, list):
                    body["tools"].extend(val)
                else:
                    body[key] = val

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
        """Google/Gemini uses generationConfig for structured output."""
        gen_config = body.setdefault("generationConfig", {})
        if json_schema is not None:
            gen_config["responseMimeType"] = "application/json"
            gen_config["responseSchema"] = json_schema
        elif json_mode:
            gen_config["responseMimeType"] = "application/json"
        if temperature is not None:
            gen_config["temperature"] = temperature

    def parse_response(self, raw: dict) -> AnswerResult:
        # 兜底：缺 candidates / parts 时，把 promptFeedback / finishReason / safetyRatings
        # 暴露到异常信息，方便定位安全拦截、思考预算耗尽、超长输入被拒等真实原因。
        cands = raw.get("candidates")
        if not cands:
            pf = raw.get("promptFeedback") or {}
            err = raw.get("error") or {}
            reason = pf.get("blockReason") or err.get("message") or "no candidates"
            reason_desc = _BLOCK_REASON_DESC.get(reason, "未知原因，见 raw")
            rid = raw.get("responseId", "?")
            # 不截断 raw：缺 candidates 时 raw 通常只有 promptFeedback/error 几个字段，
            # 截断容易把 blockReason 后面的 safetyRatings / blockReasonMessage 切掉。
            raise ValueError(
                f"Gemini 拒绝输入 [{reason}] {reason_desc}\n"
                f"  responseId={rid}\n"
                f"  raw={json.dumps(raw, ensure_ascii=False)}"
            )
        candidate = cands[0]
        content = candidate.get("content") or {}
        parts = content.get("parts")
        if not parts:
            fr = candidate.get("finishReason", "?")
            sr = candidate.get("safetyRatings") or []
            fr_desc = _FINISH_REASON_DESC.get(str(fr), "未知，见 finishReason 原值")
            raise ValueError(
                f"Gemini 输出为空 [finishReason={fr}] {fr_desc}\n"
                f"  safetyRatings={sr}"
            )

        text_parts = []
        thinking_parts = []
        function_calls = []

        for p in parts:
            if "text" in p:
                # thinkingConfig.includeThoughts=true 时，思考摘要以 parts 形式返回，
                # 带 thought:true 标记。分流：思考进 thinking，其余进 response 正文。
                if p.get("thought"):
                    thinking_parts.append(p["text"])
                else:
                    text_parts.append(p["text"])
            elif "functionCall" in p:
                function_calls.append(p["functionCall"])

        stop_reason = candidate.get("finishReason")  # "STOP" | "FUNCTION_CALL" etc.

        # Normalize tool_calls to standard format
        tool_calls = None
        if function_calls:
            tool_calls = [
                {
                    "id": fc.get("id") or f"call_{i}",
                    "type": "function",
                    "function": {
                        "name": fc["name"],
                        "arguments": json.dumps(fc.get("args", {}), ensure_ascii=False),
                    },
                    "_google_raw": fc,
                }
                for i, fc in enumerate(function_calls)
            ]

        # Preserve parts exactly as received so Gemini 3 thought signatures stay valid.
        # The one exception: protobuf rejects empty Parts on the next request with
        # ``required oneof field 'data' must have one initialized field``. This happens
        # when Gemini returns ``{"text": ""}`` (empty string is treated as unset in
        # protobuf). To keep the conversation continuous AND preserve any signature
        # bound to such a part, we patch empty text to a single space instead of
        # dropping the part.
        _PAYLOAD_KEYS = (
            "functionCall", "function_call",
            "functionResponse", "function_response",
            "inlineData", "inline_data",
            "fileData", "file_data",
            "executableCode", "executable_code",
            "codeExecutionResult", "code_execution_result",
        )
        clean_parts = []
        for p in parts:
            if not isinstance(p, dict) or not p:
                continue
            text = p.get("text")
            has_other_payload = any(p.get(k) for k in _PAYLOAD_KEYS)
            if isinstance(text, str) and not text and not has_other_payload:
                # Empty text-only part → patch to single space so protobuf accepts it
                # while keeping the rest of the part (incl. thoughtSignature) intact.
                p = dict(p, text=" ")
            clean_parts.append(p)

        assistant_msg = {
            "role": "model",
            "parts": clean_parts,
        }

        # usageMetadata → 标准 usage 键（prompt/completion/total/reasoning）。
        # completion 含 thoughtsTokenCount（gemini 思考 token 计入输出侧），
        # 使 prompt + completion == totalTokenCount 恒成立。
        um = raw.get("usageMetadata") or {}
        usage = {}
        if um:
            prompt_t = int(um.get("promptTokenCount") or 0)
            cand_t = int(um.get("candidatesTokenCount") or 0)
            thought_t = int(um.get("thoughtsTokenCount") or 0)
            usage = {
                "prompt_tokens": prompt_t,
                "completion_tokens": cand_t + thought_t,
                "total_tokens": int(um.get("totalTokenCount") or (prompt_t + cand_t + thought_t)),
                "reasoning_tokens": thought_t,
            }

        return AnswerResult(
            response="\n".join(text_parts),
            # includeThoughts=true 时返回思考摘要（thought:true parts）；否则仅有 token 计数，thinking 为 None
            thinking="\n".join(thinking_parts) if thinking_parts else None,
            raw_response=raw,
            usage=usage,
            error=None,
            tool_calls=tool_calls,
            stop_reason=stop_reason,
            assistant_message=assistant_msg,
            id=raw.get("id") or raw.get("responseId"),
        )

    def _build_contents(self, question: dict) -> list[dict]:
        """Build contents array with history + current turn.

        Google multi-turn format:
            [
                {"role": "user", "parts": [{"text": "..."}]},
                {"role": "model", "parts": [{"text": "..."}]},
                {"role": "user", "parts": [{"text": "..."}]},
                {"role": "model", "parts": [
                    {"functionCall": {"name": "...", "args": {...}}}
                ]},
                {"role": "user", "parts": [
                    {"functionResponse": {"name": "...", "response": {...}}}
                ]},
                {"role": "user", "parts": [{"text": "当前问题"}]},
            ]
        """
        contents = []

        # ── Previous conversation history ──
        # 并行 function calling 修正：模型一轮发出 N 个 functionCall 时，Gemini 要求
        # 下一条 user content 的 parts 里**一次性**包含 N 个 functionResponse（各自
        # 独立成 content 会被 generateContent 400 拒绝）。因此把**连续的 tool 消息**
        # 合并为单条 user content（parts 顺序与 functionCall 顺序一致）。
        prev_messages = question.get("messages", [])
        pending_tool_parts: list[dict] = []

        def _flush_tool_parts() -> None:
            if pending_tool_parts:
                contents.append({"role": "user", "parts": list(pending_tool_parts)})
                pending_tool_parts.clear()

        # 多模态 tool result 的媒体挂载形态（question 级 opt-in，默认 sibling）
        fr_media_style = str(question.get("_fr_media_style") or "sibling")
        for msg in prev_messages:
            if msg.get("role") == "tool":
                pending_tool_parts.extend(
                    self._normalize_history_message(msg, fr_media_style=fr_media_style)["parts"])
                continue
            _flush_tool_parts()
            contents.append(self._normalize_history_message(msg))
        _flush_tool_parts()

        # ── Current turn ──
        if not question.get("_skip_current_turn"):
            contents.append(self._build_current_turn(question))

        return contents

    def _build_current_turn(self, question: dict) -> dict:
        """Build current turn content (legacy single-turn compatible)."""
        media_urls = json.loads(question.get("media_urls", "[]"))
        vfps = question.get("video_fps")
        labels = json.loads(question.get("media_labels", "[]") or "[]")
        parts = []
        for i, url in enumerate(media_urls):
            p = _build_media_part(url, vfps)
            if p is not None:
                lab = labels[i] if i < len(labels) else ""
                if lab:                            # 标签就近插在对应媒体前，明确「第i个媒体↔该标签」
                    parts.append({"text": f"【{lab}】"})
                parts.append(p)
        parts.append({"text": question["question"]})
        return {"role": "user", "parts": parts}

    def _normalize_history_message(self, msg: dict, fr_media_style: str = "sibling") -> dict:
        """Normalize a history message for Google format.

        fr_media_style（仅 role=tool 生效）：多模态 tool result 的媒体挂载形态——
        "sibling"（默认）兄弟 parts / "fr_parts" 官方 functionResponse.parts，
        取舍见 _build_function_response_payload docstring。
        """
        role = msg["role"]

        if role == "user":
            media_urls = msg.get("media_urls", [])
            if isinstance(media_urls, str):
                media_urls = json.loads(media_urls)
            text = msg.get("content", "")

            vfps = msg.get("video_fps")
            parts = []
            for url in media_urls:
                p = _build_media_part(url, vfps)
                if p is not None:
                    parts.append(p)
            if isinstance(text, str) and text:
                parts.append({"text": text})
            return {"role": "user", "parts": parts}

        elif role in ("assistant", "model"):
            content = msg.get("content")
            parts = msg.get("parts")
            if parts:
                # Already in Google parts format — pass through
                return {"role": "model", "parts": parts}
            elif isinstance(content, str):
                return {"role": "model", "parts": [{"text": content}]}
            else:
                return {"role": "model", "parts": [{"text": str(content or "")}]}

        elif role == "tool":
            # Convert tool result to Google functionResponse format, preserving internal
            # {text, images} tool observations when present. Two mounting styles:
            # - sibling（默认）: 图片剥离为同轮兄弟 inlineData/fileData parts（Gemini 3
            #   之前的模型可能拒收官方 functionResponse.parts 字段）；
            # - fr_parts: base64 图片走官方 functionResponse.parts（FunctionResponsePart/
            #   inlineData，Gemini 3 系支持；gemini-3.1-pro 只能可靠消费此形态），
            #   URL 图片官方 union 无 fileData → 仍兄弟 part 兜底。
            name = msg.get("name", msg.get("function_name", ""))
            content = msg.get("content", "")
            response_data = _build_function_response_payload(content, fr_media_style)
            function_response = {
                "name": name,
                "response": response_data,
            }
            if fr_media_style == "fr_parts":
                fr_parts, sibling_parts = _split_tool_result_media(content)
                if fr_parts:
                    function_response["parts"] = fr_parts
                parts: list[dict] = [{"functionResponse": function_response}]
                parts.extend(sibling_parts)
            else:
                parts = [{"functionResponse": function_response}]
                parts.extend(_tool_result_image_parts(content))

            return {
                "role": "user",
                "parts": parts,
            }

        else:
            # Fallback
            return {"role": "user", "parts": [{"text": str(msg.get("content", ""))}]}

    def _convert_tools(self, tools: list[dict]) -> list[dict]:
        """Convert OpenAI tool format to Google functionDeclarations format.

        OpenAI: {"type": "function", "function": {"name": ..., "parameters": ...}}
        Google: {"name": ..., "description": ..., "parameters": ...}
        """
        result = []
        for tool in tools:
            if "function" in tool:
                fn = tool["function"]
                decl = {
                    "name": fn["name"],
                    "description": fn.get("description", ""),
                }
                if fn.get("parameters"):
                    decl["parameters"] = fn["parameters"]
                result.append(decl)
            elif "name" in tool:
                # Already in Google format or similar
                result.append(tool)
        return result
