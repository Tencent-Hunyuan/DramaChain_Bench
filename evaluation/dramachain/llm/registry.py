"""可选判官模型：公开预设 + 自定义模型。

marker → 调用配置。配置字段：
  adapter          openai_compat | openai_responses | google | anthropic
  model            厂商侧模型 ID
  base_url         默认服务地址；base_url_env 指向的环境变量优先。与各家 SDK 约定一致：
                   OpenAI / Ark 的地址含版本段（…/v1、…/api/v3），Gemini / Anthropic 不含
  endpoint         请求路径
  api_key_env      存放密钥的环境变量名
  supports_video   能否直接输入视频
  download_images  是否先把媒体转成 data URI 内联（公开 API 与本地文件都靠它）
  其余字段（stream / timeout / max_tokens / extra_body / cache_control）原样交给 adapter。

自定义：
  openai-compatible:<model_id>   任意 OpenAI 兼容服务，读 OPENAI_BASE_URL（如 http://localhost:8000/v1）/ OPENAI_API_KEY
  DRAMACHAIN_MODELS_FILE=<json>  {marker: 配置}，新增或覆盖预设
"""
from __future__ import annotations

import copy
import json
import os
from typing import Any, Dict, List

PRESETS: Dict[str, Dict[str, Any]] = {
    "gemini-3.1-pro-preview": {
        "adapter": "google", "model": "gemini-3.1-pro-preview",
        "base_url": "https://generativelanguage.googleapis.com", "base_url_env": "GEMINI_BASE_URL",
        "endpoint": "/v1beta/models/gemini-3.1-pro-preview:generateContent",
        "api_key_env": "GEMINI_API_KEY", "supports_video": True, "download_images": True,
        "timeout": 6000,
        # 视频默认按低分辨率抽帧，细节不够；显式要高分辨率
        "extra_body": {"generationConfig": {"maxOutputTokens": 65536,
                                            "mediaResolution": "MEDIA_RESOLUTION_HIGH"}},
    },
    "gpt-5.6-sol": {
        "adapter": "openai_responses", "model": "gpt-5.6-sol",
        "base_url": "https://api.openai.com/v1", "base_url_env": "OPENAI_BASE_URL",
        "endpoint": "/responses", "api_key_env": "OPENAI_API_KEY",
        "supports_video": False, "download_images": True, "timeout": 5400,
        "extra_body": {"reasoning": {"effort": "xhigh"}, "stream": False},
    },
    "claude-fable-5": {
        "adapter": "anthropic", "model": "claude-fable-5",
        "base_url": "https://api.anthropic.com", "base_url_env": "ANTHROPIC_BASE_URL",
        "endpoint": "/v1/messages", "api_key_env": "ANTHROPIC_API_KEY",
        "supports_video": False, "download_images": True, "timeout": 6000,
        "max_tokens": 128000, "stream": True,
        "extra_body": {"thinking": {"type": "adaptive", "display": "summarized"},
                       "output_config": {"effort": "max"}},
        "cache_control": {"type": "ephemeral"},
    },
    "doubao-seed-2.1-pro": {
        "adapter": "openai_responses", "model": "doubao-seed-2-1-pro-260628",
        "base_url": "https://ark.cn-beijing.volces.com/api/v3", "base_url_env": "ARK_BASE_URL",
        "endpoint": "/responses", "api_key_env": "ARK_API_KEY",
        "supports_video": True, "download_images": True, "timeout": 7200, "stream": True,
        "extra_body": {"max_output_tokens": 256000},
    },
}

OPENAI_COMPAT_PREFIX = "openai-compatible:"


class ConfigError(ValueError):
    """DRAMACHAIN_MODELS_FILE 读不了或格式不对（区别于「未知模型」）。"""


def _custom_models() -> Dict[str, Dict[str, Any]]:
    path = os.environ.get("DRAMACHAIN_MODELS_FILE")
    if not path:
        return {}
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError) as e:
        raise ConfigError(f"DRAMACHAIN_MODELS_FILE: cannot read {path}: {e}") from e
    if not isinstance(data, dict):
        raise ConfigError(f"DRAMACHAIN_MODELS_FILE: {path} must be a JSON object mapping model name to config")
    return data


def _all_models() -> Dict[str, Dict[str, Any]]:
    return {**PRESETS, **_custom_models()}


def resolve(marker: str) -> Dict[str, Any]:
    if marker.startswith(OPENAI_COMPAT_PREFIX):
        model_id = marker[len(OPENAI_COMPAT_PREFIX):]
        if not model_id:
            raise ValueError(f"{OPENAI_COMPAT_PREFIX}<model_id> needs a model id")
        return {"adapter": "openai_compat", "model": model_id,
                "base_url": "https://api.openai.com/v1", "base_url_env": "OPENAI_BASE_URL",
                "endpoint": "/chat/completions", "api_key_env": "OPENAI_API_KEY",
                "supports_video": False, "download_images": True, "timeout": 3600}
    models = _all_models()
    if marker not in models:
        raise ValueError(f"unknown model: {marker} (known: {', '.join(sorted(models))}; "
                         f"or use {OPENAI_COMPAT_PREFIX}<model_id>)")
    return copy.deepcopy(models[marker])


def base_url(config: Dict[str, Any]) -> str:
    env = config.get("base_url_env")
    return ((os.environ.get(env) if env else "") or config.get("base_url") or "").rstrip("/")


def api_key(config: Dict[str, Any]) -> str:
    env = config.get("api_key_env")
    return os.environ.get(env, "") if env else ""


def auth_headers(config: Dict[str, Any]) -> Dict[str, str]:
    key = api_key(config)
    if config.get("adapter") == "anthropic":
        # anthropic-version 是协议必需头，没有密钥（本地兼容服务）也要带
        return {"anthropic-version": "2023-06-01", **({"x-api-key": key} if key else {})}
    if not key:
        return {}
    if config.get("adapter") == "google":
        return {"x-goog-api-key": key}
    return {"Authorization": f"Bearer {key}"}


def list_models() -> List[Dict[str, Any]]:
    out = []
    for marker, cfg in sorted(_all_models().items()):
        out.append({"marker": marker, "adapter": cfg.get("adapter"), "model": cfg.get("model"),
                    "api_key_env": cfg.get("api_key_env") or "",
                    "supports_video": bool(cfg.get("supports_video")),
                    "key_set": bool(api_key(cfg))})
    return out
