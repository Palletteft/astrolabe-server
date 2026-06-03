"""Data Studio 预览行（list_rows）进程内 TTL 缓存；不依赖 Redis，多实例间不共享。"""
from __future__ import annotations

import asyncio
import threading
import time
from collections import OrderedDict
from typing import Any, Hashable, Optional


class AsyncTTLCache:
    """异步安全的简单 LRU + TTL 缓存（单进程）。"""

    def __init__(self, ttl_seconds: float, max_entries: int) -> None:
        self._ttl = ttl_seconds
        self._max = max(1, max_entries)
        self._store: OrderedDict[Hashable, tuple[float, Any]] = OrderedDict()
        self._lock = asyncio.Lock()

    def _purge_expired_unlocked(self) -> None:
        now = time.monotonic()
        stale = [k for k, (deadline, _) in self._store.items() if deadline <= now]
        for k in stale:
            del self._store[k]

    async def get(self, key: Hashable) -> Optional[Any]:
        async with self._lock:
            self._purge_expired_unlocked()
            if key not in self._store:
                return None
            deadline, val = self._store[key]
            if deadline <= time.monotonic():
                del self._store[key]
                return None
            self._store.move_to_end(key)
            return val

    async def set(self, key: Hashable, value: Any) -> None:
        async with self._lock:
            self._purge_expired_unlocked()
            self._store[key] = (time.monotonic() + self._ttl, value)
            self._store.move_to_end(key)
            while len(self._store) > self._max:
                self._store.popitem(last=False)


_cache_instance: Optional[AsyncTTLCache] = None
_cache_init_lock = threading.Lock()


def get_preview_rows_cache_sync() -> Optional[AsyncTTLCache]:
    """按配置返回共享缓存实例；未启用时返回 None（同步初始化，避免并发双实例）。"""
    global _cache_instance
    from app.infra.config import settings

    if not settings.data_studio_preview_cache_enabled:
        return None
    if _cache_instance is not None:
        return _cache_instance
    with _cache_init_lock:
        if _cache_instance is None:
            _cache_instance = AsyncTTLCache(
                float(settings.data_studio_preview_cache_ttl_seconds),
                int(settings.data_studio_preview_cache_max_entries),
            )
        return _cache_instance


async def get_preview_rows_cache() -> Optional[AsyncTTLCache]:
    return get_preview_rows_cache_sync()


def preview_rows_cache_key(
    *,
    namespace: str,
    repo_name: str,
    subset: str,
    split: str,
    offset: int,
    limit: int,
    version_seq: str,
) -> tuple[str, str, str, str, int, int, str]:
    return (
        namespace.strip(),
        repo_name.strip(),
        subset.strip(),
        split.strip(),
        offset,
        limit,
        version_seq.strip(),
    )
