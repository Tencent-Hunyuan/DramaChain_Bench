"""模型调用入口：按 marker 解析配置、构造 adapter、带重试地发请求。

判官与文本取证工具都只通过这里调模型：
  call, adapter, config, _ = get_call_handles(marker)
  question = await get_prepare_question()(client, config, question)
  answer = await call(client, adapter, config, question)
"""
from __future__ import annotations

import asyncio
import base64
import json
import mimetypes
import os
from typing import Any, Dict, List, Optional

import httpx

from dramachain import mediaref
from . import registry
from .adapters.anthropic import AnthropicAdapter
from .adapters.base import BaseAdapter
from .adapters.google import GoogleAdapter
from .adapters.openai_compat import OpenAICompatibleAdapter
from .adapters.openai_responses import OpenAIResponsesAdapter
from .media import _sniff_image_mime

_ADAPTERS = {
    "openai_compat": OpenAICompatibleAdapter,
    "openai_responses": OpenAIResponsesAdapter,
    "google": GoogleAdapter,
    "anthropic": AnthropicAdapter,
}

# 单次调用失败后的重试次数与间隔（限流、瞬时 5xx 多是分钟级抖动）。
# DRAMACHAIN_CALL_RETRIES / DRAMACHAIN_CALL_RETRY_WAIT 在调用时读取，未设或写错时用这里的默认值
_CALL_RETRIES = 3
_CALL_RETRY_WAIT = 10.0


class MissingCredentials(RuntimeError):
    pass


def load_env(path: Optional[str] = None) -> None:
    """把 .env 载入 os.environ（不覆盖已有变量）。默认读 $DRAMACHAIN_ENV_FILE，其次当前目录的 .env。"""
    path = path or os.environ.get("DRAMACHAIN_ENV_FILE") or ".env"
    if not os.path.isfile(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k, v = k.strip(), v.strip().strip('"').strip("'")
            if k and v and not os.environ.get(k):
                os.environ[k] = v


def _requires_key(config: Dict[str, Any]) -> bool:
    # OpenAI 兼容服务常是本地 vLLM，不一定要密钥
    return bool(config.get("api_key_env")) and config.get("adapter") != "openai_compat"


def available(marker: str) -> bool:
    try:
        config = registry.resolve(marker)
    except registry.ConfigError:
        raise
    except ValueError:
        return False
    return bool(registry.api_key(config)) or not _requires_key(config)


def list_markers() -> List[str]:
    return [m["marker"] for m in registry.list_models()]


def get_call_handles(marker: str):
    config = registry.resolve(marker)
    if _requires_key(config) and not registry.api_key(config):
        raise MissingCredentials(
            f"model {marker} needs {config['api_key_env']}; set it in the environment or in .env")
    cls = _ADAPTERS.get(config.get("adapter"))
    if cls is None:
        raise ValueError(f"model {marker}: unsupported adapter {config.get('adapter')!r}")
    if config.get("stream") and cls.parse_stream_response is BaseAdapter.parse_stream_response:
        raise ValueError(f"model {marker}: streaming is not supported by the {config['adapter']} adapter")
    config["extra_headers"] = {**(config.get("extra_headers") or {}), **registry.auth_headers(config)}
    return _call, cls(registry.base_url(config)), config, None


def _local_path(ref: str) -> Optional[str]:
    path = mediaref.local_path(ref)
    # 不带协议的引用（原样返回）须确有其文件才算本地；file:// 照原样当本地文件，不存在时读文件处直接报错
    if path is None or (path == ref and not os.path.isfile(path)):
        return None
    return path


def file_to_data_uri(path: str) -> str:
    with open(path, "rb") as f:
        data = f.read()
    mime = _sniff_image_mime(data) or mimetypes.guess_type(path)[0] or "application/octet-stream"
    return f"data:{mime};base64,{base64.b64encode(data).decode()}"


async def _prepare_question(client, config: Dict[str, Any], question: Dict[str, Any]) -> Dict[str, Any]:
    """download_images 的模型：媒体一律转成 data URI（远端下载、本地直接读）。"""
    if not config.get("download_images"):
        return question
    urls = json.loads(question.get("media_urls", "[]"))
    if not urls:
        return question
    from .media import download_as_data_uri
    out = []
    for u in urls:
        u = str(u)
        local = _local_path(u)
        if local is not None:
            out.append(file_to_data_uri(local))
        elif u.startswith("data:"):
            out.append(u)
        else:
            # 本机静态服务（转码后的视频）内容就在本地盘上，不进缓存
            out.append(await download_as_data_uri(
                client, u, use_cache=not u.startswith(("http://127.0.0.1:", "http://localhost:"))))
    return {**question, "media_urls": json.dumps(out, ensure_ascii=False)}


def get_prepare_question():
    return _prepare_question


def _env_number(name: str, cast, default):
    raw = (os.environ.get(name) or "").strip()
    if not raw:
        return default
    try:
        return cast(raw)
    except ValueError:
        return default


def _retryable(e: Exception) -> bool:
    """只重试传输层错误（含超时）与 408 / 429 / 5xx；其余 4xx、解析错误等重试也不会好。"""
    if isinstance(e, httpx.TransportError):
        return True
    if isinstance(e, httpx.HTTPStatusError):
        code = e.response.status_code
        return code in (408, 429) or code >= 500
    return False


async def _call(client, adapter, config: Dict[str, Any], question: Dict[str, Any]):
    retries = max(1, _env_number("DRAMACHAIN_CALL_RETRIES", int, _CALL_RETRIES))
    wait = _env_number("DRAMACHAIN_CALL_RETRY_WAIT", float, _CALL_RETRY_WAIT)
    attempt = 1
    while True:
        try:
            return await _call_once(client, adapter, config, question)
        except Exception as e:  # noqa: BLE001
            if attempt >= retries or not _retryable(e):
                raise
            attempt += 1
            await asyncio.sleep(wait)


async def _call_once(client, adapter, config: Dict[str, Any], question: Dict[str, Any]):
    req = adapter.build_request(question, config)
    if config.get("stream"):
        async with client.stream("POST", req["url"], headers=req["headers"], json=req["body"]) as resp:
            if resp.status_code != 200:
                await resp.aread()
                resp.raise_for_status()
            return await adapter.parse_stream_response(resp)
    resp = await client.post(req["url"], headers=req["headers"], json=req["body"])
    if resp.status_code != 200:
        resp.raise_for_status()
    return adapter.parse_response(resp.json())
