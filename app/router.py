"""Sends a chat request down a route's providers until one answers.

Fallback rules:
- 400, 413 and 422 mean the request itself is bad. Every provider would reject it too,
  so the error goes straight back to the client and no other provider is tried.
- Anything else that is not a success (429, 5xx, 401/403/404 from a misconfigured
  provider, a timeout, a dropped connection) moves on to the next provider.
- A provider whose circuit breaker is open is skipped without a request, unless every
  other provider has failed: then it is tried anyway as a last resort.

Streaming: the gateway can only switch providers before the first byte reaches the
client. Once a provider has answered 200 and streaming has started, a later failure
ends the stream with an error event instead of switching mid-answer.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from typing import AsyncIterator

import httpx

from .breaker import CircuitBreaker
from .config import Provider, Route, Settings
from .metrics import Metrics

log = logging.getLogger("gateway")

CLIENT_ERRORS = {400, 413, 422}


@dataclass
class Attempt:
    provider: str
    outcome: str  # "ok", "skipped: breaker open", "429", "503", "timeout", ...
    ms: int = 0


@dataclass
class Result:
    status: int
    body: dict | None = None
    stream: AsyncIterator[bytes] | None = None
    provider: str | None = None
    attempts: list[Attempt] = field(default_factory=list)


class AllProvidersFailed(Exception):
    def __init__(self, attempts: list[Attempt]):
        self.attempts = attempts
        super().__init__("all providers failed")


def _request_for(p: Provider, body: dict, stream: bool) -> tuple[str, dict, dict]:
    payload = {**body, "model": p.model, "stream": stream}
    if stream and p.stream_usage and "stream_options" not in body:
        # Ask for token counts in the last chunk, so streamed requests are costed too.
        payload["stream_options"] = {"include_usage": True}
    headers = {"content-type": "application/json"}
    if p.api_key:
        headers["authorization"] = f"Bearer {p.api_key}"
    return f"{p.base_url}/chat/completions", headers, payload


def _cost(p: Provider, usage: dict | None) -> float:
    if not usage:
        return 0.0
    return (
        usage.get("prompt_tokens", 0) * p.input_cost_per_m
        + usage.get("completion_tokens", 0) * p.output_cost_per_m
    ) / 1_000_000


class Router:
    def __init__(self, settings: Settings, http: httpx.AsyncClient, breaker: CircuitBreaker, metrics: Metrics | None = None):
        self.settings = settings
        self.http = http
        self.breaker = breaker
        self.metrics = metrics or Metrics()

    def _finish(self, route: Route, attempts: list[Attempt]) -> None:
        """Counts every attempt and the breaker states once a request is settled."""
        m = self.metrics
        for a in attempts:
            m.attempts.labels(a.provider, m.outcome_label(a.outcome)).inc()
        if attempts and attempts[-1].outcome == "ok" and len(attempts) > 1:
            m.fallbacks.labels(route.name).inc()
        for p in route.providers:
            m.breaker.labels(p.name).set({"closed": 0, "half-open": 1, "open": 2}[self.breaker.state(p.name)])

    def _order(self, route: Route, attempts: list[Attempt]):
        """Providers to try, in order: those whose breaker allows a call, then, only if all of
        those failed, the skipped ones as a last resort. An open breaker should move traffic
        elsewhere, never refuse a request that some provider might still answer."""
        skipped = []
        for p in route.providers:
            if self.breaker.allow(p.name):
                yield p
            else:
                attempts.append(Attempt(p.name, "skipped: breaker open"))
                skipped.append(p)
        yield from skipped

    def _log_usage(self, client: str, p: Provider, usage: dict | None, ms: int, attempts: list[Attempt], stream: bool) -> None:
        cost = _cost(p, usage)
        self.metrics.latency.labels(p.name, str(stream).lower()).observe(ms / 1000)
        self.metrics.record_usage(p.name, usage, cost)
        log.info(
            json.dumps(
                {
                    "event": "completion",
                    "client": client,
                    "provider": p.name,
                    "model": p.model,
                    "stream": stream,
                    "latency_ms": ms,
                    "prompt_tokens": (usage or {}).get("prompt_tokens"),
                    "completion_tokens": (usage or {}).get("completion_tokens"),
                    "cost_usd": round(cost, 8),
                    "fallbacks": sum(1 for a in attempts if a.outcome != "ok"),
                }
            )
        )

    def _timeout(self) -> httpx.Timeout:
        s = self.settings
        # `read` is the longest wait between bytes, which bounds the wait for the first token.
        return httpx.Timeout(connect=s.connect_timeout, read=s.first_byte_timeout, write=10.0, pool=5.0)

    async def complete(self, route: Route, body: dict, client: str = "anonymous") -> Result:
        attempts: list[Attempt] = []
        for p in self._order(route, attempts):
            url, headers, payload = _request_for(p, body, stream=False)
            start = time.monotonic()
            try:
                resp = await self.http.post(url, headers=headers, json=payload, timeout=self._timeout())
            except httpx.TimeoutException:
                self.breaker.record_failure(p.name)
                attempts.append(Attempt(p.name, "timeout", int((time.monotonic() - start) * 1000)))
                continue
            except httpx.TransportError as e:
                self.breaker.record_failure(p.name)
                attempts.append(Attempt(p.name, f"connection error: {type(e).__name__}"))
                continue
            ms = int((time.monotonic() - start) * 1000)

            if resp.status_code == 200:
                self.breaker.record_success(p.name)
                attempts.append(Attempt(p.name, "ok", ms))
                data = resp.json()
                self._log_usage(client, p, data.get("usage"), ms, attempts, stream=False)
                self._finish(route, attempts)
                return Result(200, body=data, provider=p.name, attempts=attempts)
            if resp.status_code in CLIENT_ERRORS:
                # The provider worked; the request was bad. Not the provider's failure.
                attempts.append(Attempt(p.name, str(resp.status_code), ms))
                self._finish(route, attempts)
                return Result(resp.status_code, body=_json_or_text(resp), provider=p.name, attempts=attempts)

            self.breaker.record_failure(p.name)
            attempts.append(Attempt(p.name, str(resp.status_code), ms))
        self._finish(route, attempts)
        raise AllProvidersFailed(attempts)

    async def stream(self, route: Route, body: dict, client: str = "anonymous") -> Result:
        attempts: list[Attempt] = []
        for p in self._order(route, attempts):
            url, headers, payload = _request_for(p, body, stream=True)
            start = time.monotonic()
            req = self.http.build_request("POST", url, headers=headers, json=payload, timeout=self._timeout())
            try:
                resp = await self.http.send(req, stream=True)
            except httpx.TimeoutException:
                self.breaker.record_failure(p.name)
                attempts.append(Attempt(p.name, "timeout", int((time.monotonic() - start) * 1000)))
                continue
            except httpx.TransportError as e:
                self.breaker.record_failure(p.name)
                attempts.append(Attempt(p.name, f"connection error: {type(e).__name__}"))
                continue

            if resp.status_code != 200:
                await resp.aread()
                await resp.aclose()
                ms = int((time.monotonic() - start) * 1000)
                attempts.append(Attempt(p.name, str(resp.status_code), ms))
                if resp.status_code in CLIENT_ERRORS:
                    self._finish(route, attempts)
                    return Result(resp.status_code, body=_json_or_text(resp), provider=p.name, attempts=attempts)
                self.breaker.record_failure(p.name)
                continue

            attempts.append(Attempt(p.name, "ok", int((time.monotonic() - start) * 1000)))
            self._finish(route, attempts)
            return Result(200, stream=self._relay(p, resp, start, attempts, client), provider=p.name, attempts=attempts)
        self._finish(route, attempts)
        raise AllProvidersFailed(attempts)

    async def _relay(self, p: Provider, resp: httpx.Response, start: float, attempts: list[Attempt], client: str):
        """Pass the provider's server-sent events through unchanged, noting usage if it appears."""
        usage = None
        try:
            async for line in resp.aiter_lines():
                if line.startswith("data:") and '"usage"' in line:
                    try:
                        usage = json.loads(line[5:].strip()).get("usage") or usage
                    except ValueError:
                        pass
                yield (line + "\n").encode()
            self.breaker.record_success(p.name)
        except (httpx.TimeoutException, httpx.TransportError) as e:
            self.breaker.record_failure(p.name)
            err = {"error": {"message": f"provider {p.name} failed mid-stream: {type(e).__name__}", "type": "upstream_error"}}
            yield f"data: {json.dumps(err)}\n\n".encode()
            yield b"data: [DONE]\n\n"
        finally:
            await resp.aclose()
            self._log_usage(client, p, usage, int((time.monotonic() - start) * 1000), attempts, stream=True)


def _json_or_text(resp: httpx.Response) -> dict:
    try:
        return resp.json()
    except ValueError:
        return {"error": {"message": resp.text[:500], "type": "upstream_error"}}
