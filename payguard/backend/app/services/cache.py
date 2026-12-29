from __future__ import annotations

import json
import logging
import time
from typing import Any, Optional

from backend.app.core.config import get_settings

logger = logging.getLogger(__name__)


class CacheService:
    """Redis-backed cache with transparent in-memory TTL fallback."""

    def __init__(self) -> None:
        settings = get_settings()
        self._redis = None
        self._mem: dict[str, tuple[float, str]] = {}
        self.backend_mode = "in_memory_fallback"
        try:
            import redis

            client = redis.from_url(settings.REDIS_URL, socket_connect_timeout=1.5, decode_responses=True)
            client.ping()
            self._redis = client
            self.backend_mode = "redis_live"
            logger.info("Connected to Redis cache at %s", settings.REDIS_URL)
        except Exception as exc:
            logger.info("Redis unavailable (%s); using in-memory TTL cache.", exc)

    def get_json(self, key: str) -> Optional[Any]:
        if self._redis is not None:
            try:
                raw = self._redis.get(key)
                return json.loads(raw) if raw else None
            except Exception:
                pass
        entry = self._mem.get(key)
        if not entry:
            return None
        expires_at, raw = entry
        if time.monotonic() > expires_at:
            self._mem.pop(key, None)
            return None
        return json.loads(raw)

    def set_json(self, key: str, value: Any, ttl_seconds: int = 30) -> None:
        raw = json.dumps(value, default=str)
        if self._redis is not None:
            try:
                self._redis.setex(key, ttl_seconds, raw)
                return
            except Exception:
                pass
        self._mem[key] = (time.monotonic() + ttl_seconds, raw)

    def invalidate_prefix(self, prefix: str) -> None:
        if self._redis is not None:
            try:
                for k in self._redis.scan_iter(f"{prefix}*"):
                    self._redis.delete(k)
            except Exception:
                pass
        for k in [key for key in self._mem if key.startswith(prefix)]:
            self._mem.pop(k, None)


_cache_singleton: Optional[CacheService] = None


def get_cache() -> CacheService:
    global _cache_singleton
    if _cache_singleton is None:
        _cache_singleton = CacheService()
    return _cache_singleton
