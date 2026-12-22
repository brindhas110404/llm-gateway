"""Loads the provider list and gateway settings.

Providers live in providers.yaml so the fallback order can change without a code change.
Secrets (provider keys, client keys) come only from environment variables.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Provider:
    name: str
    base_url: str  # OpenAI-compatible base, e.g. https://api.groq.com/openai/v1
    model: str  # model name this provider expects
    api_key_env: str | None  # env var holding the key; None for keyless (local Ollama)
    # Rough USD per 1M tokens, only for the usage log. 0 for free tiers.
    input_cost_per_m: float = 0.0
    output_cost_per_m: float = 0.0
    # Ask for token counts at the end of a stream (stream_options.include_usage).
    # Off by default: turn it on only for providers confirmed to accept it.
    stream_usage: bool = False

    @property
    def api_key(self) -> str | None:
        return os.environ.get(self.api_key_env) if self.api_key_env else None


@dataclass(frozen=True)
class Route:
    """A named chain of providers, tried in order. Clients pick one with the `model` field."""

    name: str
    providers: tuple[Provider, ...]
    # Seconds to keep a successful non-streaming answer for an exact repeat. 0 = no cache.
    cache_ttl: int = 0


@dataclass
class Settings:
    routes: dict[str, Route]
    default_route: str
    # Client keys: {"sk-gw-...": "smartai"}. Empty = auth off (local development only).
    client_keys: dict[str, str] = field(default_factory=dict)
    # Token bucket per client key.
    bucket_capacity: int = 30  # burst size
    bucket_refill_per_sec: float = 0.5  # 30 requests a minute sustained
    # Timeouts, in seconds.
    connect_timeout: float = 5.0
    first_byte_timeout: float = 30.0
    # Circuit breaker.
    breaker_failures: int = 3  # consecutive failures that open the breaker
    breaker_cooldown: float = 30.0  # seconds a provider is skipped once open
    redis_url: str | None = None

    def route_for(self, model: str | None) -> Route:
        return self.routes.get(model or "", self.routes[self.default_route])


def parse_client_keys(raw: str | None) -> dict[str, str]:
    """GATEWAY_KEYS="smartai:sk-gw-abc,demo:sk-gw-xyz" -> {"sk-gw-abc": "smartai", ...}."""
    keys: dict[str, str] = {}
    for part in (raw or "").split(","):
        part = part.strip()
        if not part:
            continue
        name, _, key = part.partition(":")
        if not key:
            raise ValueError(f"GATEWAY_KEYS entry '{part}' must look like name:key")
        keys[key.strip()] = name.strip()
    return keys


def load_settings(path: str | Path | None = None) -> Settings:
    path = Path(path or os.environ.get("GATEWAY_CONFIG", "providers.yaml"))
    data = yaml.safe_load(path.read_text())

    providers = {
        name: Provider(
            name=name,
            base_url=p["base_url"].rstrip("/"),
            model=p["model"],
            api_key_env=p.get("api_key_env"),
            input_cost_per_m=float(p.get("input_cost_per_m", 0)),
            output_cost_per_m=float(p.get("output_cost_per_m", 0)),
            stream_usage=bool(p.get("stream_usage", False)),
        )
        for name, p in data["providers"].items()
    }
    # A provider whose key is missing is left out, so a local run with one key still works.
    def usable(p: Provider) -> bool:
        return p.api_key_env is None or bool(p.api_key)

    cache_ttls = {name: int(ttl) for name, ttl in (data.get("cache") or {}).items()}
    unknown = set(cache_ttls) - set(data["routes"])
    if unknown:
        raise ValueError(f"cache: lists routes that do not exist: {sorted(unknown)}")

    routes = {}
    for name, chain in data["routes"].items():
        chain_providers = tuple(providers[n] for n in chain if usable(providers[n]))
        if os.environ.get("GATEWAY_INCLUDE_LOCAL", "0") != "1":
            chain_providers = tuple(p for p in chain_providers if p.api_key_env is not None)
        routes[name] = Route(name, chain_providers, cache_ttls.get(name, 0))

    limits = data.get("limits", {})
    return Settings(
        routes=routes,
        default_route=data.get("default_route", next(iter(routes))),
        client_keys=parse_client_keys(os.environ.get("GATEWAY_KEYS")),
        bucket_capacity=int(limits.get("bucket_capacity", 30)),
        bucket_refill_per_sec=float(limits.get("bucket_refill_per_sec", 0.5)),
        connect_timeout=float(limits.get("connect_timeout", 5)),
        first_byte_timeout=float(limits.get("first_byte_timeout", 30)),
        breaker_failures=int(limits.get("breaker_failures", 3)),
        breaker_cooldown=float(limits.get("breaker_cooldown", 30)),
        redis_url=os.environ.get("REDIS_URL"),
    )
