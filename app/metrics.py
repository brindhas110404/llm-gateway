"""Prometheus metrics, served at GET /metrics.

Each app gets its own registry, so tests (and several apps in one process) never share counts.
"""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

# Upstream latency buckets in seconds: model calls range from ~100 ms to tens of seconds.
LATENCY_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60)

BREAKER_VALUES = {"closed": 0, "half-open": 1, "open": 2}


class Metrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        r = self.registry
        self.requests = Counter(
            "gateway_requests_total", "Client requests by final result.", ["client", "result"], registry=r
        )
        self.attempts = Counter(
            "gateway_provider_attempts_total",
            "Calls to each provider by outcome (ok, 429, 503, timeout, skipped, ...).",
            ["provider", "outcome"],
            registry=r,
        )
        self.fallbacks = Counter(
            "gateway_fallbacks_total", "Requests answered by a provider other than the first in the route.",
            ["route"], registry=r,
        )
        self.latency = Histogram(
            "gateway_provider_latency_seconds",
            "Time from sending to a provider until its answer (or, when streaming, the end of the stream).",
            ["provider", "stream"],
            buckets=LATENCY_BUCKETS,
            registry=r,
        )
        self.tokens = Counter(
            "gateway_tokens_total", "Tokens reported by providers.", ["provider", "kind"], registry=r
        )
        self.cost = Counter(
            "gateway_cost_usd_total", "Estimated cost from the per-token prices in providers.yaml.",
            ["provider"], registry=r,
        )
        self.rate_limited = Counter(
            "gateway_rate_limited_total", "Requests refused by the per-key rate limit.", ["client"], registry=r
        )
        self.limiter_errors = Counter(
            "gateway_rate_limiter_errors_total",
            "Times the rate-limit store failed and a request was let through unlimited.",
            registry=r,
        )
        self.cache = Counter(
            "gateway_cache_total",
            "Response cache lookups on cached routes: hit (answered from cache) or miss.",
            ["route", "result"],
            registry=r,
        )
        self.breaker = Gauge(
            "gateway_breaker_state", "Circuit breaker per provider: 0 closed, 1 half-open, 2 open.",
            ["provider"], registry=r,
        )

    @staticmethod
    def outcome_label(outcome: str) -> str:
        """Keeps label values few: 'skipped: breaker open' -> 'skipped', 'connection error: X' -> 'connection_error'."""
        if outcome.startswith("skipped"):
            return "skipped"
        if outcome.startswith("connection error"):
            return "connection_error"
        return outcome

    def record_usage(self, provider: str, usage: dict | None, cost_usd: float) -> None:
        if usage:
            self.tokens.labels(provider, "prompt").inc(usage.get("prompt_tokens") or 0)
            self.tokens.labels(provider, "completion").inc(usage.get("completion_tokens") or 0)
        if cost_usd:
            self.cost.labels(provider).inc(cost_usd)

    def render(self) -> bytes:
        return generate_latest(self.registry)


def summarize(metrics: "Metrics") -> dict:
    """A small JSON view of the counters for the built-in dashboard."""
    requests: dict[str, float] = {}
    providers: dict[str, dict] = {}

    def prov(name: str) -> dict:
        return providers.setdefault(
            name, {"attempts": {}, "latency_sum": 0.0, "latency_count": 0, "tokens": 0, "cost_usd": 0.0, "breaker": "closed"}
        )

    fallbacks = 0.0
    rate_limited = 0.0
    cache = {"hit": 0.0, "miss": 0.0}
    for family in metrics.registry.collect():
        for s in family.samples:
            name, labels, value = s.name, s.labels, s.value
            if name == "gateway_requests_total":
                requests[labels["result"]] = requests.get(labels["result"], 0) + value
            elif name == "gateway_provider_attempts_total":
                a = prov(labels["provider"])["attempts"]
                a[labels["outcome"]] = a.get(labels["outcome"], 0) + value
            elif name == "gateway_fallbacks_total":
                fallbacks += value
            elif name == "gateway_rate_limited_total":
                rate_limited += value
            elif name == "gateway_cache_total":
                cache[labels["result"]] = cache.get(labels["result"], 0) + value
            elif name == "gateway_provider_latency_seconds_sum":
                prov(labels["provider"])["latency_sum"] += value
            elif name == "gateway_provider_latency_seconds_count":
                prov(labels["provider"])["latency_count"] += value
            elif name == "gateway_tokens_total":
                prov(labels["provider"])["tokens"] += value
            elif name == "gateway_cost_usd_total":
                prov(labels["provider"])["cost_usd"] += value
            elif name == "gateway_breaker_state":
                prov(labels["provider"])["breaker"] = {0: "closed", 1: "half-open", 2: "open"}[int(value)]

    for p in providers.values():
        n = p.pop("latency_count")
        p["avg_latency_ms"] = round(p.pop("latency_sum") / n * 1000) if n else None
    lookups = cache["hit"] + cache["miss"]
    cache["hit_rate"] = round(cache["hit"] / lookups, 3) if lookups else None
    return {
        "requests": requests,
        "fallbacks": fallbacks,
        "rate_limited": rate_limited,
        "cache": cache,
        "providers": providers,
    }
