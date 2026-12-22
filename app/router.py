"""Sends a chat request down a route's providers until one answers.

Fallback rules:
- 400, 413 and 422 mean the request itself is bad. Every provider would reject it too,
  so the error goes straight back to the client and no other provider is tried.
- Anything else that is not a success (429, 5xx, 401/403/404 from a misconfigured
  provider, a timeout, a dropped connection) moves on to the next provider.
- A provider whose circuit breaker is open is skipped without a request.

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


def _log_usage(client: str, p: Provider, usage: dict | None, ms: int, attempts: list[Attempt], stream: bool) -> None:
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
                "cost_usd": round(_cost(p, usage), 8),
                "fallbacks": sum(1 for a in attempts if a.outcome not in ("ok",)),
            }
        )
    )


class Router:
    def __init__(self, settings: Settings, http: httpx.AsyncClient, breaker: CircuitBreaker):
        self.settings = settings
        self.http = http
        self.breaker = breaker

    def _timeout(self) -> httpx.Timeout:
        s = self.settings
        # `read` is the longest wait between bytes, which bounds the wait for the first token.
        return httpx.Timeout(connect=s.connect_timeout, read=s.first_byte_timeout, write=10.0, pool=5.0)

    async def complete(self, route: Route, body: dict, client: str = "anonymous") -> Result:
        attempts: list[Attempt] = []
        for p in route.providers:
            if not self.breaker.allow(p.name):
                attempts.append(Attempt(p.name, "skipped: breaker open"))
                continue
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
                _log_usage(client, p, data.get("usage"), ms, attempts, stream=False)
                return Result(200, body=data, provider=p.name, attempts=attempts)
            if resp.status_code in CLIENT_ERRORS:
                # The provider worked; the request was bad. Not the provider's failure.
                attempts.append(Attempt(p.name, str(resp.status_code), ms))
                return Result(resp.status_code, body=_json_or_text(resp), provider=p.name, attempts=attempts)

            self.breaker.record_failure(p.name)
            attempts.append(Attempt(p.name, str(resp.status_code), ms))
        raise AllProvidersFailed(attempts)

    async def stream(self, route: Route, body: dict, client: str = "anonymous") -> Result:
        attempts: list[Attempt] = []
        for p in route.providers:
            if not self.breaker.allow(p.name):
                attempts.append(Attempt(p.name, "skipped: breaker open"))
                continue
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
                    return Result(resp.status_code, body=_json_or_text(resp), provider=p.name, attempts=attempts)
                self.breaker.record_failure(p.name)
                continue

            attempts.append(Attempt(p.name, "ok", int((time.monotonic() - start) * 1000)))
            return Result(200, stream=self._relay(p, resp, start, attempts, client), provider=p.name, attempts=attempts)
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
            _log_usage(client, p, usage, int((time.monotonic() - start) * 1000), attempts, stream=True)


def _json_or_text(resp: httpx.Response) -> dict:
    try:
        return resp.json()
    except ValueError:
        return {"error": {"message": resp.text[:500], "type": "upstream_error"}}
