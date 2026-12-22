"""Token bucket rate limiting per client key.

Each key has a bucket holding up to `capacity` tokens that refills at `refill_per_sec`.
A request takes one token; an empty bucket means 429 with a Retry-After header.

With REDIS_URL set, buckets live in Redis and the check runs as one Lua script, so the
read-refill-take step is atomic and every gateway copy shares the same counts.
Without it, buckets live in memory (fine for local runs, wrong with several copies).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Callable, Protocol


@dataclass(frozen=True)
class Decision:
    allowed: bool
    remaining: int
    retry_after: int  # whole seconds until one token is back; 0 when allowed


class RateLimiter(Protocol):
    async def take(self, key: str) -> Decision: ...


# KEYS[1] = bucket key; ARGV = capacity, refill per second, now (seconds, float)
# Returns {allowed (0/1), tokens left (float as string)}
TOKEN_BUCKET_LUA = """
local capacity = tonumber(ARGV[1])
local rate = tonumber(ARGV[2])
local now = tonumber(ARGV[3])
local data = redis.call('HMGET', KEYS[1], 'tokens', 'ts')
local tokens = tonumber(data[1])
local ts = tonumber(data[2])
if tokens == nil then
  tokens = capacity
  ts = now
end
tokens = math.min(capacity, tokens + math.max(0, now - ts) * rate)
local allowed = 0
if tokens >= 1 then
  tokens = tokens - 1
  allowed = 1
end
redis.call('HSET', KEYS[1], 'tokens', tostring(tokens), 'ts', tostring(now))
redis.call('EXPIRE', KEYS[1], math.ceil(capacity / rate) + 60)
return {allowed, tostring(tokens)}
"""


def _decision(allowed: bool, tokens: float, rate: float) -> Decision:
    retry = 0 if allowed else max(1, math.ceil((1 - tokens) / rate))
    return Decision(allowed, int(tokens), retry)


class MemoryRateLimiter:
    def __init__(self, capacity: int, refill_per_sec: float, clock: Callable[[], float] = time.monotonic):
        self.capacity = capacity
        self.rate = refill_per_sec
        self.clock = clock
        self._buckets: dict[str, tuple[float, float]] = {}

    async def take(self, key: str) -> Decision:
        now = self.clock()
        tokens, ts = self._buckets.get(key, (float(self.capacity), now))
        tokens = min(self.capacity, tokens + max(0.0, now - ts) * self.rate)
        allowed = tokens >= 1
        if allowed:
            tokens -= 1
        self._buckets[key] = (tokens, now)
        return _decision(allowed, tokens, self.rate)


class RedisRateLimiter:
    def __init__(self, redis_client, capacity: int, refill_per_sec: float, clock: Callable[[], float] = time.time):
        self.redis = redis_client
        self.capacity = capacity
        self.rate = refill_per_sec
        self.clock = clock
        self._script = redis_client.register_script(TOKEN_BUCKET_LUA)

    async def take(self, key: str) -> Decision:
        allowed, tokens = await self._script(
            keys=[f"gw:bucket:{key}"], args=[self.capacity, self.rate, self.clock()]
        )
        return _decision(bool(int(allowed)), float(tokens), self.rate)
