"""LLM gateway: one OpenAI-compatible endpoint in front of several providers.

POST /v1/chat/completions   chat, streaming or not; `model` picks a route (unknown -> default)
GET  /v1/models             the routes a client can ask for
GET  /healthz               liveness, plus each provider's breaker state
GET  /metrics               Prometheus metrics
GET  /stats                 the same counts as JSON, for the dashboard
GET  /dashboard             a live page of those counts
"""

from __future__ import annotations

import logging
import os
import secrets
from pathlib import Path
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse

from .breaker import CircuitBreaker
from .cache import MemoryCache, RedisCache, ResponseCache, cache_key
from .config import Settings, load_settings
from .metrics import Metrics, summarize
from .ratelimit import Decision, MemoryRateLimiter, RateLimiter, RedisRateLimiter
from .router import AllProvidersFailed, Router

logging.basicConfig(level=logging.INFO, format="%(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)  # one line per upstream call is noise; our usage log covers it


def _error(status: int, message: str, kind: str, headers: dict | None = None, **extra) -> JSONResponse:
    return JSONResponse({"error": {"message": message, "type": kind, **extra}}, status_code=status, headers=headers)


def create_app(
    settings: Settings | None = None,
    http: httpx.AsyncClient | None = None,
    limiter: RateLimiter | None = None,
    breaker: CircuitBreaker | None = None,
    metrics: Metrics | None = None,
    cache: ResponseCache | None = None,
) -> FastAPI:
    settings = settings or load_settings()
    breaker = breaker or CircuitBreaker(settings.breaker_failures, settings.breaker_cooldown)
    metrics = metrics or Metrics()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        own_http = http is None
        app.state.http = http or httpx.AsyncClient()
        if limiter is not None:
            app.state.limiter = limiter
        elif settings.redis_url:
            import redis.asyncio as aioredis

            redis_client = aioredis.from_url(settings.redis_url)
            app.state.limiter = RedisRateLimiter(
                redis_client, settings.bucket_capacity, settings.bucket_refill_per_sec
            )
        else:
            redis_client = None
            app.state.limiter = MemoryRateLimiter(settings.bucket_capacity, settings.bucket_refill_per_sec)
        if cache is not None:
            app.state.cache = cache
        elif settings.redis_url:
            app.state.cache = RedisCache(redis_client or aioredis.from_url(settings.redis_url))
        else:
            app.state.cache = MemoryCache()
        app.state.router = Router(settings, app.state.http, breaker, metrics)
        yield
        if own_http:
            await app.state.http.aclose()

    app = FastAPI(title="LLM Gateway", lifespan=lifespan)
    app.state.metrics = metrics

    def identify(request: Request) -> str | None:
        """Returns the client's name, or None if the key is missing or wrong."""
        if not settings.client_keys:
            return "local"  # auth off: GATEWAY_KEYS not set
        auth = request.headers.get("authorization", "")
        token = auth[7:] if auth.lower().startswith("bearer ") else ""
        for key, name in settings.client_keys.items():
            if secrets.compare_digest(token, key):
                return name
        return None

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        client = identify(request)
        if client is None:
            metrics.requests.labels("unknown", "unauthorized").inc()
            return _error(401, "Missing or invalid API key.", "invalid_api_key")

        try:
            decision = await request.app.state.limiter.take(client)
        except Exception as e:  # noqa: BLE001 - any store failure
            # Fail open: a broken rate-limit store must not take the whole gateway down.
            # The request goes through unlimited, and the failure is logged and counted.
            logging.getLogger("gateway").warning("rate limiter unavailable, allowing request: %s", type(e).__name__)
            metrics.limiter_errors.inc()
            decision = Decision(allowed=True, remaining=-1, retry_after=0)
        if not decision.allowed:
            metrics.rate_limited.labels(client).inc()
            metrics.requests.labels(client, "rate_limited").inc()
            return _error(
                429, "Rate limit reached for this key.", "rate_limit_exceeded",
                headers={"retry-after": str(decision.retry_after)},
            )

        try:
            body = await request.json()
        except ValueError:
            metrics.requests.labels(client, "bad_request").inc()
            return _error(400, "Request body must be JSON.", "invalid_request_error")
        if not isinstance(body, dict) or not isinstance(body.get("messages"), list) or not body["messages"]:
            metrics.requests.labels(client, "bad_request").inc()
            return _error(400, "`messages` must be a non-empty list.", "invalid_request_error")

        route = settings.route_for(body.get("model"))
        if not route.providers:
            return _error(503, f"Route '{route.name}' has no providers configured.", "no_providers")

        # Response cache: an exact repeat on a cached route is answered without a provider call.
        # Streams are not cached, and a client can skip the cache with "Cache-Control: no-cache".
        use_cache = (
            route.cache_ttl > 0
            and not body.get("stream")
            and "no-cache" not in request.headers.get("cache-control", "").lower()
        )
        key = cache_key(client, route.name, body) if use_cache else None
        if key:
            cached = await request.app.state.cache.get(key)
            metrics.cache.labels(route.name, "hit" if cached else "miss").inc()
            if cached:
                metrics.requests.labels(client, "ok").inc()
                return JSONResponse(
                    cached["body"],
                    headers={
                        "x-gateway-provider": cached.get("provider") or "",
                        "x-gateway-attempts": "",
                        "x-gateway-cache": "hit",
                        "x-ratelimit-remaining": str(decision.remaining),
                    },
                )

        router: Router = request.app.state.router
        try:
            if body.get("stream"):
                result = await router.stream(route, body, client)
            else:
                result = await router.complete(route, body, client)
        except AllProvidersFailed as e:
            metrics.requests.labels(client, "all_failed").inc()
            all_rate_limited = all(a.outcome in ("429", "skipped: breaker open") for a in e.attempts)
            return _error(
                503, "Every provider failed or is cooling down.", "all_providers_failed",
                headers={"retry-after": "30"} if all_rate_limited else None,
                attempts=[a.__dict__ for a in e.attempts],
            )

        metrics.requests.labels(client, "ok" if result.status == 200 else "bad_request").inc()
        headers = {
            "x-gateway-provider": result.provider or "",
            "x-gateway-attempts": ",".join(f"{a.provider}={a.outcome}" for a in result.attempts),
            "x-ratelimit-remaining": str(decision.remaining),
        }
        if key:
            headers["x-gateway-cache"] = "miss"
            if result.status == 200 and result.body is not None:
                await request.app.state.cache.set(key, {"body": result.body, "provider": result.provider}, route.cache_ttl)
        if result.stream is not None:
            return StreamingResponse(result.stream, media_type="text/event-stream", headers=headers)
        return JSONResponse(result.body, status_code=result.status, headers=headers)

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": name, "object": "model", "owned_by": "gateway"} for name in settings.routes]}

    def metrics_allowed(request: Request) -> bool:
        # Optional protection for a public deployment: METRICS_TOKEN=... requires that bearer token.
        token = os.environ.get("METRICS_TOKEN")
        return not token or secrets.compare_digest(request.headers.get("authorization", ""), f"Bearer {token}")

    @app.get("/metrics")
    async def prometheus_metrics(request: Request):
        if not metrics_allowed(request):
            return _error(401, "Metrics need the METRICS_TOKEN bearer token.", "invalid_api_key")
        return Response(metrics.render(), media_type="text/plain; version=0.0.4; charset=utf-8")

    @app.get("/stats")
    async def stats(request: Request):
        # PUBLIC_DASHBOARD=1 makes the dashboard's numbers readable by anyone (read-only:
        # counts, latency, tokens). /metrics stays behind METRICS_TOKEN either way.
        public = os.environ.get("PUBLIC_DASHBOARD") == "1"
        if not public and not metrics_allowed(request):
            return _error(401, "Stats need the METRICS_TOKEN bearer token.", "invalid_api_key")
        return summarize(metrics)

    @app.get("/dashboard")
    async def dashboard():
        return FileResponse(Path(__file__).parent / "static" / "dashboard.html")

    @app.get("/healthz")
    async def health():
        return {
            "ok": True,
            "routes": {n: [p.name for p in r.providers] for n, r in settings.routes.items()},
            "cache": {n: r.cache_ttl for n, r in settings.routes.items() if r.cache_ttl},
            "breakers": breaker.snapshot(),
            "rate_limiter": type(app.state.limiter).__name__,
        }

    return app


def app_factory() -> FastAPI:  # uvicorn app.main:app_factory --factory
    return create_app()
