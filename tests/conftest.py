"""Fake providers for tests: each one is told what to do next, so failures are repeatable."""

from __future__ import annotations

import json

import httpx
import pytest

from app.breaker import CircuitBreaker
from app.config import Provider, Route, Settings
from app.main import create_app
from app.ratelimit import MemoryRateLimiter


class FakeProviders:
    """Answers OpenAI-style requests. `behave[name]` is a list of actions used in order
    (the last one repeats): "ok", "stream", an int status code, "timeout", "drop",
    or "stream-break" (starts streaming, then the connection drops)."""

    def __init__(self):
        self.behave: dict[str, list] = {}
        self.calls: list[tuple[str, dict]] = []

    def set(self, name: str, *actions):
        self.behave[name] = list(actions)

    def _next(self, name: str):
        actions = self.behave.get(name, ["ok"])
        return actions.pop(0) if len(actions) > 1 else actions[0]

    def handler(self, request: httpx.Request) -> httpx.Response:
        name = request.url.host.split(".")[0]
        body = json.loads(request.content)
        self.calls.append((name, body))
        action = self._next(name)
        if action == "timeout":
            raise httpx.ReadTimeout("slow", request=request)
        if action == "drop":
            raise httpx.ConnectError("refused", request=request)
        if isinstance(action, int):
            return httpx.Response(action, json={"error": {"message": f"fake {action}"}})
        if body.get("stream"):
            chunks = [
                {"choices": [{"delta": {"content": "Hel"}}]},
                {"choices": [{"delta": {"content": "lo"}}]},
                {"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 2}},
            ]
            if action == "stream-break":
                return httpx.Response(200, stream=_BrokenStream(chunks[:1], request))
            text = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
            return httpx.Response(200, content=text.encode(), headers={"content-type": "text/event-stream"})
        return httpx.Response(
            200,
            json={
                "id": "x",
                "object": "chat.completion",
                "model": body["model"],
                "choices": [{"index": 0, "message": {"role": "assistant", "content": f"hi from {name}"}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 3},
            },
        )


class _BrokenStream(httpx.AsyncByteStream):
    def __init__(self, chunks, request):
        self.chunks, self.request = chunks, request

    async def __aiter__(self):
        for c in self.chunks:
            yield f"data: {json.dumps(c)}\n\n".encode()
        raise httpx.ReadError("connection lost", request=self.request)


def provider(name: str, cost: float = 0.0) -> Provider:
    return Provider(name, f"https://{name}.test/v1", f"{name}-model", None, cost, cost)


def make_settings(**overrides) -> Settings:
    chain = (provider("alpha"), provider("beta"), provider("gamma"))
    s = Settings(
        routes={
            "default": Route("default", chain),
            "solo": Route("solo", (provider("beta"),)),
            "cached": Route("cached", (provider("alpha"), provider("beta")), cache_ttl=60),
        },
        default_route="default",
        client_keys={"sk-test": "smartai"},
        bucket_capacity=100,
        bucket_refill_per_sec=100,
        breaker_failures=3,
        breaker_cooldown=30,
    )
    for k, v in overrides.items():
        setattr(s, k, v)
    return s


@pytest.fixture
def fakes():
    return FakeProviders()


@pytest.fixture
def make_client(fakes):
    from fastapi.testclient import TestClient

    def _make(settings=None, limiter=None, breaker=None, cache=None):
        settings = settings or make_settings()
        http = httpx.AsyncClient(transport=httpx.MockTransport(fakes.handler))
        app = create_app(settings, http=http, limiter=limiter, breaker=breaker, cache=cache)
        return TestClient(app)

    return _make


AUTH = {"authorization": "Bearer sk-test"}
MSG = {"messages": [{"role": "user", "content": "hello"}]}
