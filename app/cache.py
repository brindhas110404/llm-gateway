"""Response cache: an exact repeat of a request is answered from memory, with no provider call.

Only routes given a time-to-live in providers.yaml (`cache:`) are cached, and only
non-streaming requests that succeeded. The key covers the client, the route and the
whole request body except transport settings (`stream`, `stream_options`), so:
- the same messages with a different temperature, response_format, etc. is a different key;
- one client never receives another client's cached answer.

Like the rate limiter, the Redis version fails open: if Redis errors, the request simply
goes to a provider as if nothing was cached.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections import OrderedDict
from typing import Callable, Protocol

log = logging.getLogger("gateway")

# Fields that change how the answer is delivered, not what it says.
_TRANSPORT_FIELDS = {"stream", "stream_options"}


def cache_key(client: str, route: str, body: dict) -> str:
    content = {k: v for k, v in body.items() if k not in _TRANSPORT_FIELDS}
    digest = hashlib.sha256(json.dumps(content, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return f"gw:cache:{client}:{route}:{digest}"


class ResponseCache(Protocol):
    async def get(self, key: str) -> dict | None: ...
    async def set(self, key: str, value: dict, ttl: int) -> None: ...


class MemoryCache:
    """In-process cache for local runs and tests. Oldest entries go first once it is full."""

    def __init__(self, max_entries: int = 1000, clock: Callable[[], float] = time.monotonic):
        self.max_entries = max_entries
        self.clock = clock
        self._data: OrderedDict[str, tuple[float, dict]] = OrderedDict()

    async def get(self, key: str) -> dict | None:
        item = self._data.get(key)
        if item is None:
            return None
        expires, value = item
        if self.clock() >= expires:
            del self._data[key]
            return None
        self._data.move_to_end(key)
        return value

    async def set(self, key: str, value: dict, ttl: int) -> None:
        self._data[key] = (self.clock() + ttl, value)
        self._data.move_to_end(key)
        while len(self._data) > self.max_entries:
            self._data.popitem(last=False)


class RedisCache:
    """Shared cache in Redis, so it survives restarts and works across several copies."""

    def __init__(self, redis):
        self.redis = redis

    async def get(self, key: str) -> dict | None:
        try:
            raw = await self.redis.get(key)
        except Exception as e:  # noqa: BLE001 - any store failure means "not cached"
            log.warning("cache unavailable on read: %s", type(e).__name__)
            return None
        if raw is None:
            return None
        try:
            return json.loads(raw)
        except ValueError:
            return None

    async def set(self, key: str, value: dict, ttl: int) -> None:
        try:
            await self.redis.set(key, json.dumps(value), ex=ttl)
        except Exception as e:  # noqa: BLE001
            log.warning("cache unavailable on write: %s", type(e).__name__)
