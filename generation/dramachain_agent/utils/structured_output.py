"""结构化输出工具：把 LLM 返回的文本解析成 Pydantic 模型实例。

抽取自旧的 `utils/chat_client.py` 和 `auto_judger/vlm_client.py`，供 ``LLMVLMGenerator``
和 ``JudgerVLMClient`` 共用。

核心职责：
- 从 markdown 代码块中提取 JSON 文本
- 用 json_repair 修补非严格 JSON
- 用 Pydantic 校验，失败时给出清晰错误信息
- 基于 JSON Schema 生成示例 JSON（用于重试时回传给模型，提示正确格式）
"""

from __future__ import annotations

import json
import logging
from typing import Any, Type

from json_repair import repair_json
from pydantic import BaseModel


def build_schema_instruction(model_cls: Type[BaseModel]) -> str:
    """生成让 LLM 按给定 Pydantic 模型输出 JSON 的指令段。

    当 adapter 不支持原生 response_format（如 Anthropic），把这段拼到 user/system
    prompt 末尾。
    """
    schema = model_cls.model_json_schema()
    return (
        "\n\nYou MUST respond with ONLY a valid JSON object that strictly follows this schema. "
        "Do NOT include any text outside the JSON.\n"
        f"Schema:\n{json.dumps(schema, ensure_ascii=False, indent=2)}"
    )


def build_example_json(model_cls: Type[BaseModel]) -> str:
    """基于 Pydantic JSON Schema 生成一个示例 JSON 字符串（用于 parse 失败重试提示）。"""
    schema = model_cls.model_json_schema()
    example = _schema_to_example(schema, schema.get("$defs", {}))
    return json.dumps(example, indent=2, ensure_ascii=False)


def parse_structured_response(
    raw: str,
    model_cls: Type[BaseModel],
) -> BaseModel:
    """把 LLM 返回的字符串解析成 Pydantic 实例。

    流程：
    1. 去 markdown 代码块 fence（```json...``` 或 ```...```）
    2. 先尝试 json.loads
    3. 失败则用 json_repair
    4. 最后 model_validate

    任一步失败都会 raise，调用方决定是否重试。
    """
    cleaned = _strip_markdown_fence(raw)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as je:
        logging.warning(
            "json.loads failed (%s), attempting json_repair for %s",
            je, model_cls.__name__,
        )
        repaired = repair_json(cleaned, return_objects=True)
        if not isinstance(repaired, (dict, list)):
            logging.error("json_repair could not fix response: %s", cleaned)
            raise
        data = repaired

    return model_cls.model_validate(data)


def _strip_markdown_fence(content: str) -> str:
    """剥掉 ```json 或 ``` 围栏，返回中间的 JSON 字符串。"""
    cleaned = content.strip()
    if "```json" in cleaned:
        cleaned = cleaned.split("```json", 1)[1].split("```", 1)[0].strip()
    elif "```" in cleaned:
        cleaned = cleaned.split("```", 1)[1].split("```", 1)[0].strip()
    return cleaned


# ──────────────────────────────────────────────────────────────────────────
# schema → example JSON（用于 retry 提示）
# ──────────────────────────────────────────────────────────────────────────


def _schema_to_example(schema: dict, defs: dict) -> Any:
    if "$ref" in schema:
        ref_name = schema["$ref"].split("/")[-1]
        return _schema_to_example(defs.get(ref_name, {}), defs)

    if "anyOf" in schema:
        for option in schema["anyOf"]:
            if option.get("type") != "null":
                return _schema_to_example(option, defs)

    schema_type = schema.get("type", "object")

    if schema_type == "object":
        props = schema.get("properties", {})
        return {name: _schema_to_example(p, defs) for name, p in props.items()}

    if schema_type == "array":
        items_schema = schema.get("items", {})
        return [_schema_to_example(items_schema, defs)]

    if schema_type == "integer":
        lo = schema.get("minimum")
        hi = schema.get("maximum")
        if lo is None:
            exc_lo = schema.get("exclusiveMinimum")
            if exc_lo is not None:
                lo = exc_lo + 1
        if hi is None:
            exc_hi = schema.get("exclusiveMaximum")
            if exc_hi is not None:
                hi = exc_hi - 1
        if lo is not None and hi is not None:
            return (lo + hi) // 2
        return schema.get("default", 0)

    if schema_type == "number":
        return schema.get("default", 0.0)
    if schema_type == "string":
        desc = schema.get("description", "")
        return f"<{desc}>" if desc else "<string>"
    if schema_type == "boolean":
        return schema.get("default", False)

    return "<value>"
