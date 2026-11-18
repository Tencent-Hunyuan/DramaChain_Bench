"""Optional object storage for reference images, judger media and report export.

Backends: ``none`` (default; callers fall back to inline base64) and ``s3`` (any
S3-compatible service through boto3, which is an optional dependency).
"""

from __future__ import annotations

import logging
import mimetypes
import os
from typing import Any, Optional
from urllib.parse import quote

from dramachain_agent.utils.global_config import get_storage_config

_client_cache: dict[str, Any] = {}
_incomplete_s3_warned = False


class StorageDisabledError(RuntimeError):
    """Raised when an upload is requested but no storage backend is configured."""


def _settings() -> dict:
    cfg = get_storage_config()
    s3 = dict(cfg.get("s3") or {})
    key_prefix = os.environ.get("S3_KEY_PREFIX", s3.get("key_prefix") or "")
    if key_prefix and not key_prefix.endswith("/"):
        key_prefix += "/"
    return {
        "backend": (os.environ.get("DRAMACHAIN_AGENT_STORAGE_BACKEND") or cfg.get("backend") or "none").strip().lower(),
        "bucket": os.environ.get("S3_BUCKET") or s3.get("bucket") or "",
        "region": os.environ.get("S3_REGION") or s3.get("region") or None,
        "endpoint_url": os.environ.get("S3_ENDPOINT_URL") or s3.get("endpoint_url") or None,
        "public_url_base": os.environ.get("S3_PUBLIC_URL_BASE") or s3.get("public_url_base") or "",
        "key_prefix": key_prefix,
        "upload_dirs": dict(cfg.get("upload_dirs") or {}),
    }


def storage_enabled() -> bool:
    global _incomplete_s3_warned
    s = _settings()
    if s["backend"] != "s3":
        return False
    missing = [f"{env} (storage.s3.{key})"
               for env, key in (("S3_BUCKET", "bucket"), ("S3_PUBLIC_URL_BASE", "public_url_base"))
               if not s[key]]
    if missing:
        if not _incomplete_s3_warned:
            _incomplete_s3_warned = True
            logging.warning(
                "storage.backend is 's3' but required setting(s) missing: %s; object storage stays "
                "disabled (media are sent inline as base64, reports stay local)",
                ", ".join(missing),
            )
        return False
    return True


def get_upload_dir(name: str) -> str:
    dirs = _settings()["upload_dirs"]
    if name not in dirs:
        raise KeyError(f"Unknown upload dir '{name}'. Available: {sorted(dirs)}")
    path = str(dirs[name])
    return path if path.endswith("/") else path + "/"


def _s3_client(s: dict):
    key = f"{s['endpoint_url']}|{s['region']}"
    if key not in _client_cache:
        try:
            import boto3
        except ImportError as e:
            raise RuntimeError("S3 storage requires boto3: pip install boto3 (or: uv sync --extra s3)") from e
        _client_cache[key] = boto3.client("s3", region_name=s["region"], endpoint_url=s["endpoint_url"])
    return _client_cache[key]


def upload_bytes(data: bytes, dir_name: str, filename: str, content_type: str) -> str:
    s = _settings()
    if s["backend"] != "s3":
        raise StorageDisabledError("object storage is disabled (storage.backend = none)")
    if not (s["bucket"] and s["public_url_base"]):
        raise StorageDisabledError("S3 storage needs both S3_BUCKET and S3_PUBLIC_URL_BASE")
    object_key = f"{s['key_prefix']}{dir_name}{filename}"
    _s3_client(s).put_object(Bucket=s["bucket"], Key=object_key, Body=data, ContentType=content_type)
    return s["public_url_base"].rstrip("/") + "/" + quote(object_key, safe="/")


def upload_file(local_path: str, dir_name: str, filename: Optional[str] = None,
                content_type: Optional[str] = None) -> str:
    filename = filename or os.path.basename(local_path)
    content_type = content_type or mimetypes.guess_type(filename)[0] or "application/octet-stream"
    with open(local_path, "rb") as f:
        return upload_bytes(f.read(), dir_name, filename, content_type)
