"""Measures what the gateway does under failure, using fake providers on localhost.

    python -m bench.run            # writes bench/results.json and prints a Markdown summary

Every number comes from real HTTP requests through a running gateway. The providers are
fakes so failures can be set exactly and repeated without spending any quota:
each fake fails at a set rate (seeded, so runs repeat) or stalls for a set time.

1. Failure sweep   success rate calling one provider directly vs through the gateway,
                   when each provider fails independently 10%, 25% or 50% of the time
2. Slow provider   the first provider stalls past the timeout; how many requests pay
                   the wait, with and without the circuit breaker
3. Overhead        latency the gateway adds when the provider answers instantly
4. Rate limit      a burst of 100 requests against a 30-request bucket
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
import socket
import statistics
import threading
import time
from pathlib import Path

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.breaker import CircuitBreaker
from app.config import Provider, Route, Settings
from app.main import create_app
from app.ratelimit import MemoryRateLimiter

MSG = {"messages": [{"role": "user", "content": "hi"}]}
OUT = Path(__file__).parent / "results.json"

# ---------- fake providers ----------

fake = FastAPI()
_rngs: dict[str, random.Random] = {}
_plan: dict[str, dict] = {}  # name -> {"fail": 0.25, "delay": 0.0}


@fake.post("/{name}/v1/chat/completions")
async def fake_chat(name: str, request: Request):
    plan = _plan[name]
    if plan.get("delay"):
        await asyncio.sleep(plan["delay"])
    rng = _rngs.setdefault(name, random.Random(f"seed-{name}"))
    if rng.random() < plan.get("fail", 0.0):
        return JSONResponse({"error": {"message": "fake overload"}}, status_code=503)
    body = await request.json()
    return {
        "id": "x", "object": "chat.completion", "model": body["model"],
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 1},
    }


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Server:
    """Runs an ASGI app with uvicorn in a background thread."""

    def __init__(self, app):
        self.port = free_port()
        self.server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=self.port, log_level="error"))
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    def __enter__(self):
        self.thread.start()
        while not self.server.started:
            time.sleep(0.01)
        return self

    def __exit__(self, *exc):
        self.server.should_exit = True
        self.thread.join()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"


def plan(**providers):
    _plan.clear()
    _rngs.clear()
    _plan.update(providers)


def settings_for(upstream: str, names: list[str], **kw) -> Settings:
    chain = tuple(Provider(n, f"{upstream}/{n}/v1", f"{n}-model", None) for n in names)
    s = Settings(routes={"default": Route("default", chain)}, default_route="default",
                 bucket_capacity=10**9, bucket_refill_per_sec=10**9)
    for k, v in kw.items():
        setattr(s, k, v)
    return s


def pct(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q / 100 * (len(xs) - 1))))]


# ---------- 1. failure sweep ----------

def failure_sweep(upstream: str, n: int = 1000) -> list[dict]:
    rows = []
    for fail in (0.10, 0.25, 0.50):
        for names in (["a", "b"], ["a", "b", "c"]):
            plan(**{x: {"fail": fail} for x in names})
            with httpx.Client(timeout=10) as c:
                direct = sum(
                    c.post(f"{upstream}/a/v1/chat/completions", json={**MSG, "model": "m"}).status_code == 200
                    for _ in range(n)
                )
            plan(**{x: {"fail": fail} for x in names})  # same seeded failures for the gateway run
            app = create_app(settings_for(upstream, names), limiter=MemoryRateLimiter(10**9, 10**9))
            with Server(app) as gw, httpx.Client(timeout=10) as c:
                via = [c.post(f"{gw.url}/v1/chat/completions", json=MSG) for _ in range(n)]
            ok = sum(r.status_code == 200 for r in via)
            fallbacks = sum(r.status_code == 200 and r.headers["x-gateway-provider"] != "a" for r in via)
            rows.append({
                "fail_rate": fail, "providers": len(names), "requests": n,
                "direct_success": direct / n, "gateway_success": ok / n, "answered_by_fallback": fallbacks / n,
            })
    return rows


# ---------- 2. slow provider ----------

def slow_provider(upstream: str, n: int = 60) -> list[dict]:
    rows = []
    for label, failures in (("breaker on (opens after 3)", 3), ("breaker off", 10**9)):
        plan(a={"delay": 2.0}, b={})
        s = settings_for(upstream, ["a", "b"], first_byte_timeout=1.0)
        app = create_app(s, limiter=MemoryRateLimiter(10**9, 10**9), breaker=CircuitBreaker(failures, 30))
        times = []
        with Server(app) as gw, httpx.Client(timeout=10) as c:
            for _ in range(n):
                t = time.perf_counter()
                r = c.post(f"{gw.url}/v1/chat/completions", json=MSG)
                times.append((time.perf_counter() - t) * 1000)
                assert r.status_code == 200, r.text
        rows.append({
            "setting": label, "requests": n,
            "paid_the_timeout": sum(t > 900 for t in times),
            "p50_ms": round(pct(times, 50)), "p95_ms": round(pct(times, 95)),
            "total_s": round(sum(times) / 1000, 1),
        })
    return rows


# ---------- 3. overhead ----------

def overhead(upstream: str, n: int = 2000) -> dict:
    plan(a={})
    app = create_app(settings_for(upstream, ["a"]), limiter=MemoryRateLimiter(10**9, 10**9))
    direct, via = [], []
    with Server(app) as gw, httpx.Client(timeout=10) as c:
        for _ in range(200):  # warm up both paths
            c.post(f"{upstream}/a/v1/chat/completions", json={**MSG, "model": "m"})
            c.post(f"{gw.url}/v1/chat/completions", json=MSG)
        for _ in range(n):
            t = time.perf_counter()
            c.post(f"{upstream}/a/v1/chat/completions", json={**MSG, "model": "m"})
            direct.append((time.perf_counter() - t) * 1000)
            t = time.perf_counter()
            c.post(f"{gw.url}/v1/chat/completions", json=MSG)
            via.append((time.perf_counter() - t) * 1000)
    q = lambda xs, p: round(pct(xs, p), 2)
    return {
        "requests": n,
        "direct_p50_ms": q(direct, 50), "direct_p95_ms": q(direct, 95),
        "gateway_p50_ms": q(via, 50), "gateway_p95_ms": q(via, 95),
        "added_p50_ms": round(q(via, 50) - q(direct, 50), 2), "added_p95_ms": round(q(via, 95) - q(direct, 95), 2),
        "mean_added_ms": round(statistics.mean(via) - statistics.mean(direct), 2),
    }


# ---------- 4. rate limit ----------

def rate_limit(upstream: str, burst: int = 100) -> dict:
    plan(a={})
    s = settings_for(upstream, ["a"], bucket_capacity=30, bucket_refill_per_sec=0.5)
    app = create_app(s, limiter=MemoryRateLimiter(30, 0.5))
    with Server(app) as gw, httpx.Client(timeout=10) as c:
        rs = [c.post(f"{gw.url}/v1/chat/completions", json=MSG) for _ in range(burst)]
        calls = None
    allowed = sum(r.status_code == 200 for r in rs)
    refused = [r for r in rs if r.status_code == 429]
    return {
        "burst": burst, "bucket": 30, "refill_per_s": 0.5,
        "allowed": allowed, "refused_429": len(refused),
        "all_refused_have_retry_after": all("retry-after" in r.headers for r in refused),
    }


def main() -> None:
    logging.getLogger("gateway").setLevel(logging.WARNING)
    with Server(fake) as upstream:
        results = {
            "failure_sweep": failure_sweep(upstream.url),
            "slow_provider": slow_provider(upstream.url),
            "overhead": overhead(upstream.url),
            "rate_limit": rate_limit(upstream.url),
        }
    OUT.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
