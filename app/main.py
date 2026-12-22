"""LLM gateway: one OpenAI-compatible endpoint in front of several providers.

POST /v1/chat/completions   chat, streaming or not; `model` picks a route (unknown -> default)
GET  /v1/models             the routes a client can ask for
GET  /healthz               liveness, plus each provider's breaker state
"""

from __future__ import annotations

import logging
import secrets
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from .breaker import CircuitBreaker
from .config import Settings, load_settings
from .ratelimit import MemoryRateLimiter, RateLimiter, RedisRateLimiter
from .router import AllProvidersFailed, Router

logging.basicConfig(level=logging.INFO, format="%(message)s")


def _error(status: int, message: str, kind: str, headers: dict | None = None, **extra) -> JSONResponse:
    return JSONResponse({"error": {"message": message, "type": kind, **extra}}, status_code=status, headers=headers)


def create_app(
    settings: Settings | None = None,
    http: httpx.AsyncClient | None = None,
    limiter: RateLimiter | None = None,
    breaker: CircuitBreaker | None = None,
) -> FastAPI:
    settings = settings or load_settings()
    breaker = breaker or CircuitBreaker(settings.breaker_failures, settings.breaker_cooldown)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        own_http = http is None
        app.state.http = http or httpx.AsyncClient()
        if limiter is not None:
            app.state.limiter = limiter
        elif settings.redis_url:
            import redis.asyncio as aioredis

            app.state.limiter = RedisRateLimiter(
                aioredis.from_url(settings.redis_url), settings.bucket_capacity, settings.bucket_refill_per_sec
            )
        else:
            app.state.limiter = MemoryRateLimiter(settings.bucket_capacity, settings.bucket_refill_per_sec)
        app.state.router = Router(settings, app.state.http, breaker)
        yield
        if own_http:
            await app.state.http.aclose()

    app = FastAPI(title="LLM Gateway", lifespan=lifespan)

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
            return _error(401, "Missing or invalid API key.", "invalid_api_key")

        decision = await request.app.state.limiter.take(client)
        if not decision.allowed:
            return _error(
                429, "Rate limit reached for this key.", "rate_limit_exceeded",
                headers={"retry-after": str(decision.retry_after)},
            )

        try:
            body = await request.json()
        except ValueError:
            return _error(400, "Request body must be JSON.", "invalid_request_error")
        if not isinstance(body, dict) or not isinstance(body.get("messages"), list) or not body["messages"]:
            return _error(400, "`messages` must be a non-empty list.", "invalid_request_error")

        route = settings.route_for(body.get("model"))
        if not route.providers:
            return _error(503, f"Route '{route.name}' has no providers configured.", "no_providers")

        router: Router = request.app.state.router
        try:
            if body.get("stream"):
                result = await router.stream(route, body, client)
            else:
                result = await router.complete(route, body, client)
        except AllProvidersFailed as e:
            all_rate_limited = all(a.outcome in ("429", "skipped: breaker open") for a in e.attempts)
            return _error(
                503, "Every provider failed or is cooling down.", "all_providers_failed",
                headers={"retry-after": "30"} if all_rate_limited else None,
                attempts=[a.__dict__ for a in e.attempts],
            )

        headers = {
            "x-gateway-provider": result.provider or "",
            "x-gateway-attempts": ",".join(f"{a.provider}={a.outcome}" for a in result.attempts),
            "x-ratelimit-remaining": str(decision.remaining),
        }
        if result.stream is not None:
            return StreamingResponse(result.stream, media_type="text/event-stream", headers=headers)
        return JSONResponse(result.body, status_code=result.status, headers=headers)

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": name, "object": "model", "owned_by": "gateway"} for name in settings.routes]}

    @app.get("/healthz")
    async def health():
        return {
            "ok": True,
            "routes": {n: [p.name for p in r.providers] for n, r in settings.routes.items()},
            "breakers": breaker.snapshot(),
        }

    return app


def app_factory() -> FastAPI:  # uvicorn app.main:app_factory --factory
    return create_app()
