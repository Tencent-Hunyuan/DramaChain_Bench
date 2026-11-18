"""Process-level shared state for the DramaChain Agent web backend."""

import asyncio
import threading

_active_regens: dict[str, dict] = {}
_active_regens_lock = threading.Lock()

_task_locks: dict[str, asyncio.Lock] = {}
_task_locks_guard = asyncio.Lock()


async def get_task_lock(tid: str) -> asyncio.Lock:
    """Return a per-task asyncio.Lock (created on first access)."""
    async with _task_locks_guard:
        if tid not in _task_locks:
            _task_locks[tid] = asyncio.Lock()
        return _task_locks[tid]
