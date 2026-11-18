"""URL → data-URI 本地 SQLite 缓存.

设计要点:
- key 用 URL 原文 (strip 空白外不归一化) —— 不冒"presigned URL 命中错对象"的风险.
- 存原始 bytes + mime, 不存拼好的 base64 字符串, 省 ~33% 磁盘.
- 默认路径 ~/.cache/dramachain/data_uri_cache.sqlite, 跨 run / 跨 marker 共享.
- 进程内单飞 (asyncio.Lock + Future) + 跨进程 WAL + INSERT OR REPLACE.
- 无 TTL / 无 LRU —— 要失效就 rm DB 文件.
- 不持有 httpx.AsyncClient, 由调用方传入.
"""
from __future__ import annotations

import asyncio
import base64
import logging
import os
from datetime import datetime, timezone
from pathlib import Path

import aiosqlite
import httpx

from .media import _fetch_url_bytes

log = logging.getLogger(__name__)


_SCHEMA = """
CREATE TABLE IF NOT EXISTS data_uri_cache (
    url         TEXT PRIMARY KEY,
    mime        TEXT NOT NULL,
    content     BLOB NOT NULL,
    bytes_size  INTEGER NOT NULL,
    created_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_created_at ON data_uri_cache(created_at);
"""

_DEFAULT_MAX_BYTES = 32 * 1024 * 1024  # 32 MB


def _default_db_path() -> Path:
    """Resolve cache file path ($DRAMACHAIN_DATA_URI_CACHE_PATH → $DRAMACHAIN_CACHE_DIR → ~/.cache/dramachain).

    使用方说明: rm 这个文件即等于全量失效.
    """
    return Path(os.environ.get("DRAMACHAIN_DATA_URI_CACHE_PATH") or os.path.join(
        os.environ.get("DRAMACHAIN_CACHE_DIR") or os.path.join(os.path.expanduser("~"), ".cache", "dramachain"),
        "data_uri_cache.sqlite")).expanduser()


def _default_max_bytes() -> int:
    env = os.environ.get("DRAMACHAIN_DATA_URI_CACHE_MAX_BYTES")
    if env:
        try:
            return int(env)
        except ValueError:
            log.warning("invalid DRAMACHAIN_DATA_URI_CACHE_MAX_BYTES=%r, falling back to default", env)
    return _DEFAULT_MAX_BYTES


def _assemble_data_uri(mime: str, content: bytes) -> str:
    return f"data:{mime};base64,{base64.b64encode(content).decode()}"


def _redact(url: str) -> str:
    """日志里只留 URL 的路径部分：签名 URL 的查询串里常带凭据。"""
    return url.split("?", 1)[0]


class DataUriCache:
    """异步 SQLite 持久缓存: URL → (mime, content bytes).

    并发保护:
      - 同进程: ``_inflight`` dict + ``_lock`` 做 single-flight, 一个 URL 同时只发一次 HTTP.
      - 跨进程: WAL + busy_timeout + INSERT OR REPLACE, 偶发重复下载可接受.
    """

    def __init__(
        self,
        db_path: str | Path | None = None,
        max_bytes: int | None = None,
    ):
        self._db_path = Path(db_path).expanduser() if db_path else _default_db_path()
        self._max_bytes = max_bytes if max_bytes is not None else _default_max_bytes()
        self._db: aiosqlite.Connection | None = None
        self._init_lock = asyncio.Lock()
        self._flight_lock = asyncio.Lock()
        self._inflight: dict[
            tuple[str, int | None],
            asyncio.Future[tuple[str, bytes]],
        ] = {}

    async def _ensure_db(self) -> aiosqlite.Connection:
        if self._db is not None:
            return self._db
        async with self._init_lock:
            if self._db is not None:
                return self._db
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
            db = await aiosqlite.connect(str(self._db_path))
            db.row_factory = aiosqlite.Row
            await db.execute("PRAGMA journal_mode=WAL")
            await db.execute("PRAGMA busy_timeout=5000")
            await db.executescript(_SCHEMA)
            await db.commit()
            self._db = db
            return db

    async def _get(self, url: str) -> tuple[str, bytes] | None:
        db = await self._ensure_db()
        cursor = await db.execute(
            "SELECT mime, content FROM data_uri_cache WHERE url=?",
            (url,),
        )
        row = await cursor.fetchone()
        await cursor.close()
        if row is None:
            return None
        mime = row["mime"]
        content = bytes(row["content"]) if not isinstance(row["content"], bytes) else row["content"]
        if not mime or not content:
            # Corrupted row — let caller re-fetch and overwrite.
            return None
        return mime, content

    async def _put(self, url: str, mime: str, content: bytes) -> None:
        db = await self._ensure_db()
        now = datetime.now(timezone.utc).isoformat()
        await db.execute(
            """INSERT INTO data_uri_cache (url, mime, content, bytes_size, created_at)
               VALUES (?, ?, ?, ?, ?)
               ON CONFLICT(url) DO UPDATE SET
                 mime=excluded.mime,
                 content=excluded.content,
                 bytes_size=excluded.bytes_size,
                 created_at=excluded.created_at""",
            (url, mime, content, len(content), now),
        )
        await db.commit()

    async def invalidate(self, url: str) -> None:
        """Remove a cached URL after downstream content validation fails."""
        db = await self._ensure_db()
        await db.execute("DELETE FROM data_uri_cache WHERE url=?", (url.strip(),))
        await db.commit()

    async def get_or_fetch(
        self,
        client: httpx.AsyncClient,
        url: str,
        *,
        max_bytes: int | None = None,
    ) -> str:
        """命中缓存即返回; miss 则下载、入库、返回 data URI.

        - 空白 URL 直接抛 ValueError.
        - HTTP 异常向上传 —— 不做负缓存, 让上层决定重试.
        - size > max_bytes 仍返回 data URI, 但跳过写库.
        - ``max_bytes`` 参数限制本次调用可接受的下载大小; 与缓存写入上限独立.
        """
        if not url or not url.strip():
            raise ValueError("data_uri_cache: empty url")
        url = url.strip()

        hit = await self._get(url)
        if hit is not None:
            mime, content = hit
            if max_bytes is not None and len(content) > max_bytes:
                raise ValueError(
                    f"image download exceeds maximum size of {max_bytes} bytes: "
                    f"{len(content)}"
                )
            return _assemble_data_uri(mime, content)

        # Single-flight: 同一进程同一 URL 只发一次 HTTP.
        loop = asyncio.get_running_loop()
        flight_key = (url, max_bytes)
        async with self._flight_lock:
            existing = self._inflight.get(flight_key)
            if existing is None:
                fut: asyncio.Future[tuple[str, bytes]] = loop.create_future()
                self._inflight[flight_key] = fut
                owner = True
            else:
                fut = existing
                owner = False

        if not owner:
            mime, content = await fut
            return _assemble_data_uri(mime, content)

        try:
            mime, content = await self._fetch(client, url, max_bytes=max_bytes)
            if len(content) > self._max_bytes:
                log.warning(
                    "[data_uri_cache] skip cache: %d bytes > max %d for %s",
                    len(content), self._max_bytes, _redact(url),
                )
            else:
                try:
                    await self._put(url, mime, content)
                except Exception as e:
                    log.warning("[data_uri_cache] write failed (%s) for %s", e, _redact(url))
            fut.set_result((mime, content))
            return _assemble_data_uri(mime, content)
        except BaseException as e:
            exc = e if isinstance(e, Exception) else RuntimeError(str(e))
            fut.set_exception(exc)
            # Owner re-raises via `raise` below and never awaits its own future,
            # so mark the exception as retrieved to silence asyncio's
            # "Future exception was never retrieved" warning when no other
            # waiter is in flight. Safe to call even if others are waiting —
            # they get the exception via their own `await fut`.
            fut.exception()
            raise
        finally:
            async with self._flight_lock:
                self._inflight.pop(flight_key, None)

    async def _fetch(
        self,
        client: httpx.AsyncClient,
        url: str,
        *,
        max_bytes: int | None = None,
    ) -> tuple[str, bytes]:
        return await _fetch_url_bytes(client, url, max_bytes=max_bytes)

    async def close(self) -> None:
        if self._db is not None:
            await self._db.close()
            self._db = None


# Module-level lazy singleton — used by download_as_data_uri when caller doesn't
# inject one. Recreated on first use after close (for tests).
_singleton: DataUriCache | None = None
_singleton_lock = asyncio.Lock()


async def _default_cache() -> DataUriCache:
    global _singleton
    if _singleton is not None:
        return _singleton
    async with _singleton_lock:
        if _singleton is None:
            _singleton = DataUriCache()
        return _singleton


def _reset_default_cache_for_tests() -> DataUriCache | None:
    """Reset the module singleton. Returns the previous one (caller closes).

    Used in tests when DRAMACHAIN_DATA_URI_CACHE_PATH changes mid-process.
    """
    global _singleton
    prev = _singleton
    _singleton = None
    return prev
