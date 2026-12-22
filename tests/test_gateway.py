import json

import fakeredis.aioredis
import pytest

from app.breaker import CircuitBreaker
from app.config import parse_client_keys
from app.ratelimit import MemoryRateLimiter, RedisRateLimiter

from .conftest import AUTH, MSG, make_settings


# ---------- happy path and request shape ----------

def test_first_provider_answers_and_model_is_rewritten(make_client, fakes):
    with make_client() as c:
        r = c.post("/v1/chat/completions", json={**MSG, "model": "default"}, headers=AUTH)
    assert r.status_code == 200
    assert r.json()["choices"][0]["message"]["content"] == "hi from alpha"
    assert r.headers["x-gateway-provider"] == "alpha"
    assert fakes.calls[0][1]["model"] == "alpha-model"  # the provider's own model name


def test_unknown_model_uses_default_route(make_client, fakes):
    with make_client() as c:
        r = c.post("/v1/chat/completions", json={**MSG, "model": "gemini-3.5-flash-lite"}, headers=AUTH)
    assert r.headers["x-gateway-provider"] == "alpha"


def test_named_route_is_used(make_client, fakes):
    with make_client() as c:
        r = c.post("/v1/chat/completions", json={**MSG, "model": "solo"}, headers=AUTH)
    assert r.headers["x-gateway-provider"] == "beta"


# ---------- fallback ----------

@pytest.mark.parametrize("failure", [429, 500, 503, 401, 404, "timeout", "drop"])
def test_falls_back_on_provider_failures(make_client, fakes, failure):
    fakes.set("alpha", failure)
    with make_client() as c:
        r = c.post("/v1/chat/completions", json=MSG, headers=AUTH)
    assert r.status_code == 200
    assert r.headers["x-gateway-provider"] == "beta"
    assert r.headers["x-gateway-attempts"].startswith("alpha=")


@pytest.mark.parametrize("status", [400, 413, 422])
def test_bad_request_is_not_retried(make_client, fakes, status):
    fakes.set("alpha", status)
    with make_client() as c:
        r = c.post("/v1/chat/completions", json=MSG, headers=AUTH)
    assert r.status_code == status
    assert [name for name, _ in fakes.calls] == ["alpha"]  # beta and gamma never called


def test_all_providers_fail_returns_503_with_attempts(make_client, fakes):
    for n in ("alpha", "beta", "gamma"):
        fakes.set(n, 503)
    with make_client() as c:
        r = c.post("/v1/chat/completions", json=MSG, headers=AUTH)
    assert r.status_code == 503
    assert [a["provider"] for a in r.json()["error"]["attempts"]] == ["alpha", "beta", "gamma"]
    assert "retry-after" not in r.headers


def test_all_rate_limited_sets_retry_after(make_client, fakes):
    for n in ("alpha", "beta", "gamma"):
        fakes.set(n, 429)
    with make_client() as c:
        r = c.post("/v1/chat/completions", json=MSG, headers=AUTH)
    assert r.status_code == 503 and r.headers["retry-after"] == "30"


# ---------- circuit breaker ----------

def test_breaker_skips_failing_provider_then_probes_after_cooldown(make_client, fakes):
    now = [0.0]
    breaker = CircuitBreaker(failures=3, cooldown=30, clock=lambda: now[0])
    fakes.set("alpha", 503)
    with make_client(breaker=breaker) as c:
        for _ in range(3):
            c.post("/v1/chat/completions", json=MSG, headers=AUTH)
        assert breaker.state("alpha") == "open"
        calls_before = len(fakes.calls)
        r = c.post("/v1/chat/completions", json=MSG, headers=AUTH)
        assert "alpha=skipped: breaker open" in r.headers["x-gateway-attempts"]
        assert fakes.calls[calls_before][0] == "beta"  # no request sent to alpha

        now[0] = 31  # cool-down over: one probe goes to alpha, and it now succeeds
        fakes.set("alpha", "ok")
        r = c.post("/v1/chat/completions", json=MSG, headers=AUTH)
        assert r.headers["x-gateway-provider"] == "alpha"
        assert breaker.state("alpha") == "closed"


def test_breaker_reopens_after_failed_probe():
    now = [0.0]
    b = CircuitBreaker(failures=2, cooldown=10, clock=lambda: now[0])
    b.record_failure("p"); b.record_failure("p")
    assert b.state("p") == "open" and not b.allow("p")
    now[0] = 10
    assert b.allow("p")          # the probe
    assert not b.allow("p")      # only one probe at a time
    b.record_failure("p")
    assert b.state("p") == "open"


def test_client_errors_do_not_trip_breaker(make_client, fakes):
    breaker = CircuitBreaker(failures=2, cooldown=30)
    fakes.set("alpha", 400)
    with make_client(breaker=breaker) as c:
        for _ in range(3):
            c.post("/v1/chat/completions", json=MSG, headers=AUTH)
    assert breaker.state("alpha") == "closed"


# ---------- streaming ----------

def _events(text):
    return [line[5:].strip() for line in text.splitlines() if line.startswith("data:")]


def test_stream_passes_through(make_client, fakes):
    with make_client() as c:
        r = c.post("/v1/chat/completions", json={**MSG, "stream": True}, headers=AUTH)
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    events = _events(r.text)
    assert events[-1] == "[DONE]"
    content = "".join(json.loads(e)["choices"][0]["delta"]["content"] for e in events[:2])
    assert content == "Hello"
    assert fakes.calls[0][1]["stream"] is True


def test_stream_falls_back_before_first_byte(make_client, fakes):
    fakes.set("alpha", 503)
    with make_client() as c:
        r = c.post("/v1/chat/completions", json={**MSG, "stream": True}, headers=AUTH)
    assert r.status_code == 200 and r.headers["x-gateway-provider"] == "beta"
    assert _events(r.text)[-1] == "[DONE]"


def test_stream_break_mid_answer_ends_with_error_event(make_client, fakes):
    breaker = CircuitBreaker(failures=1, cooldown=30)
    fakes.set("alpha", "stream-break")
    with make_client(breaker=breaker) as c:
        r = c.post("/v1/chat/completions", json={**MSG, "stream": True}, headers=AUTH)
    events = _events(r.text)
    assert "error" in json.loads(events[-2]) and events[-1] == "[DONE]"
    assert [n for n, _ in fakes.calls] == ["alpha"]  # no switch once streaming started
    assert breaker.state("alpha") == "open"


# ---------- auth and input ----------

def test_missing_or_wrong_key_is_401(make_client):
    with make_client() as c:
        assert c.post("/v1/chat/completions", json=MSG).status_code == 401
        assert c.post("/v1/chat/completions", json=MSG, headers={"authorization": "Bearer nope"}).status_code == 401


def test_auth_off_when_no_keys_configured(make_client):
    with make_client(settings=make_settings(client_keys={})) as c:
        assert c.post("/v1/chat/completions", json=MSG).status_code == 200


def test_empty_messages_rejected(make_client, fakes):
    with make_client() as c:
        r = c.post("/v1/chat/completions", json={"messages": []}, headers=AUTH)
    assert r.status_code == 400 and fakes.calls == []


def test_parse_client_keys():
    assert parse_client_keys("smartai:sk-a, demo:sk-b") == {"sk-a": "smartai", "sk-b": "demo"}
    with pytest.raises(ValueError):
        parse_client_keys("no-colon")


# ---------- rate limiting ----------

def test_rate_limit_returns_429_with_retry_after(make_client, fakes):
    now = [0.0]
    limiter = MemoryRateLimiter(capacity=2, refill_per_sec=0.5, clock=lambda: now[0])
    with make_client(limiter=limiter) as c:
        codes = [c.post("/v1/chat/completions", json=MSG, headers=AUTH).status_code for _ in range(3)]
        assert codes == [200, 200, 429]
        r = c.post("/v1/chat/completions", json=MSG, headers=AUTH)
        assert r.headers["retry-after"] == "2"  # one token back after 2 s at 0.5/s
        now[0] = 2.0
        assert c.post("/v1/chat/completions", json=MSG, headers=AUTH).status_code == 200
    assert len(fakes.calls) == 3  # rejected requests never reach a provider


@pytest.mark.asyncio
async def test_redis_token_bucket_matches_memory_version():
    r = fakeredis.aioredis.FakeRedis()
    now = [1000.0]
    limiter = RedisRateLimiter(r, capacity=3, refill_per_sec=1.0, clock=lambda: now[0])
    results = [(await limiter.take("smartai")).allowed for _ in range(4)]
    assert results == [True, True, True, False]
    other = await limiter.take("demo")  # separate bucket per key
    assert other.allowed
    now[0] += 1.0
    assert (await limiter.take("smartai")).allowed
    assert not (await limiter.take("smartai")).allowed


def test_healthz_reports_breakers(make_client, fakes):
    fakes.set("alpha", 503)
    with make_client() as c:
        c.post("/v1/chat/completions", json=MSG, headers=AUTH)
        h = c.get("/healthz").json()
    assert h["ok"] and h["routes"]["default"] == ["alpha", "beta", "gamma"]
    assert h["breakers"]["alpha"] == "closed"  # one failure is below the threshold of 3


# ---------- metrics ----------

def _metric(text: str, line_start: str) -> float:
    for line in text.splitlines():
        if line.startswith(line_start):
            return float(line.rsplit(" ", 1)[1])
    return 0.0


def test_metrics_count_attempts_fallbacks_tokens_and_rate_limits(make_client, fakes):
    from app.ratelimit import MemoryRateLimiter

    fakes.set("alpha", 503, "ok")
    limiter = MemoryRateLimiter(capacity=2, refill_per_sec=0.001)
    with make_client(limiter=limiter) as c:
        c.post("/v1/chat/completions", json=MSG, headers=AUTH)  # alpha 503 -> beta ok
        c.post("/v1/chat/completions", json=MSG, headers=AUTH)  # alpha ok
        c.post("/v1/chat/completions", json=MSG, headers=AUTH)  # bucket empty -> 429
        m = c.get("/metrics").text
    assert _metric(m, 'gateway_provider_attempts_total{outcome="503",provider="alpha"}') == 1
    assert _metric(m, 'gateway_provider_attempts_total{outcome="ok",provider="beta"}') == 1
    assert _metric(m, 'gateway_provider_attempts_total{outcome="ok",provider="alpha"}') == 1
    assert _metric(m, 'gateway_fallbacks_total{route="default"}') == 1
    assert _metric(m, 'gateway_requests_total{client="smartai",result="ok"}') == 2
    assert _metric(m, 'gateway_requests_total{client="smartai",result="rate_limited"}') == 1
    assert _metric(m, 'gateway_tokens_total{kind="completion",provider="alpha"}') == 3
    assert _metric(m, 'gateway_provider_latency_seconds_count{provider="beta",stream="false"}') == 1


def test_metrics_breaker_gauge_and_skips(make_client, fakes):
    fakes.set("alpha", 503)
    with make_client() as c:
        for _ in range(4):
            c.post("/v1/chat/completions", json=MSG, headers=AUTH)
        m = c.get("/metrics").text
    assert _metric(m, 'gateway_breaker_state{provider="alpha"}') == 2  # open
    assert _metric(m, 'gateway_provider_attempts_total{outcome="skipped",provider="alpha"}') == 1


def test_metrics_token_protects_endpoint(make_client, monkeypatch):
    monkeypatch.setenv("METRICS_TOKEN", "m-secret")
    with make_client() as c:
        assert c.get("/metrics").status_code == 401
        assert c.get("/metrics", headers={"authorization": "Bearer m-secret"}).status_code == 200


def test_stream_usage_requested_only_when_enabled(fakes, make_client):
    from dataclasses import replace

    from app.config import Route

    from .conftest import provider

    s = make_settings()
    s.routes["usage"] = Route("usage", (replace(provider("alpha"), stream_usage=True),))
    with make_client(settings=s) as c:
        c.post("/v1/chat/completions", json={**MSG, "stream": True, "model": "usage"}, headers=AUTH)
        c.post("/v1/chat/completions", json={**MSG, "stream": True, "model": "solo"}, headers=AUTH)
        m = c.get("/metrics").text
    assert fakes.calls[0][1]["stream_options"] == {"include_usage": True}
    assert "stream_options" not in fakes.calls[1][1]
    # the fake's last chunk carries usage, so streamed tokens are counted
    assert _metric(m, 'gateway_tokens_total{kind="completion",provider="alpha"}') == 2


def test_stats_and_dashboard(make_client, fakes):
    fakes.set("alpha", 503, "ok")
    with make_client() as c:
        c.post("/v1/chat/completions", json=MSG, headers=AUTH)
        s = c.get("/stats").json()
        page = c.get("/dashboard")
    assert s["requests"]["ok"] == 1 and s["fallbacks"] == 1
    assert s["providers"]["alpha"]["attempts"] == {"503": 1}
    assert s["providers"]["beta"]["attempts"] == {"ok": 1} and s["providers"]["beta"]["tokens"] == 8
    assert page.status_code == 200 and "LLM Gateway" in page.text


def test_all_breakers_open_still_tries_providers_as_last_resort(make_client, fakes):
    """Regression: found by the benchmark. With every breaker open, the gateway used to refuse
    all requests for the whole cool-down without calling anyone."""
    breaker = CircuitBreaker(failures=1, cooldown=30)
    for n in ("alpha", "beta", "gamma"):
        fakes.set(n, 503, "ok")  # fails once, then recovers
    with make_client(breaker=breaker) as c:
        first = c.post("/v1/chat/completions", json=MSG, headers=AUTH)
        assert first.status_code == 503
        assert all(breaker.state(n) == "open" for n in ("alpha", "beta", "gamma"))
        second = c.post("/v1/chat/completions", json=MSG, headers=AUTH)
    assert second.status_code == 200 and second.headers["x-gateway-provider"] == "alpha"
    assert second.headers["x-gateway-attempts"].startswith("alpha=skipped: breaker open,beta=skipped")
    assert breaker.state("alpha") == "closed"  # the last-resort success closed it


def test_rate_limiter_failure_fails_open(make_client, fakes):
    """Found in the first deploy: a bad Redis URL made every request a 500. A broken
    rate-limit store should cost the rate limit, not the whole gateway."""

    class BrokenLimiter:
        async def take(self, key):
            raise ConnectionError("Connection closed by server.")

    with make_client(limiter=BrokenLimiter()) as c:
        r = c.post("/v1/chat/completions", json=MSG, headers=AUTH)
        m = c.get("/metrics").text
        h = c.get("/healthz").json()
    assert r.status_code == 200 and r.headers["x-gateway-provider"] == "alpha"
    assert _metric(m, "gateway_rate_limiter_errors_total") == 1
    assert h["rate_limiter"] == "BrokenLimiter"


def test_public_dashboard_opens_stats_but_not_metrics(make_client, monkeypatch):
    monkeypatch.setenv("METRICS_TOKEN", "m-secret")
    monkeypatch.setenv("PUBLIC_DASHBOARD", "1")
    with make_client() as c:
        assert c.get("/stats").status_code == 200
        assert c.get("/metrics").status_code == 401


# ---------- response cache ----------

from app.cache import MemoryCache, RedisCache, cache_key  # noqa: E402

CACHED = {**MSG, "model": "cached"}


def provider_calls(fakes):
    return [name for name, _ in fakes.calls]


def test_cache_answers_an_exact_repeat_without_a_provider_call(make_client, fakes):
    with make_client() as c:
        first = c.post("/v1/chat/completions", json=CACHED, headers=AUTH)
        second = c.post("/v1/chat/completions", json=CACHED, headers=AUTH)
    assert first.headers["x-gateway-cache"] == "miss"
    assert second.headers["x-gateway-cache"] == "hit"
    assert second.json() == first.json()
    assert second.headers["x-gateway-provider"] == "alpha"  # who answered originally
    assert provider_calls(fakes) == ["alpha"]  # the repeat never reached a provider


def test_cache_key_covers_messages_and_settings_but_not_streaming_flags(make_client, fakes):
    with make_client() as c:
        c.post("/v1/chat/completions", json=CACHED, headers=AUTH)
        other_msg = c.post("/v1/chat/completions", json={**CACHED, "messages": [{"role": "user", "content": "bye"}]}, headers=AUTH)
        other_temp = c.post("/v1/chat/completions", json={**CACHED, "temperature": 0.2}, headers=AUTH)
    assert other_msg.headers["x-gateway-cache"] == "miss"
    assert other_temp.headers["x-gateway-cache"] == "miss"
    assert cache_key("smartai", "cached", {**CACHED, "stream": False}) == cache_key("smartai", "cached", CACHED)


def test_cache_only_on_routes_that_enable_it(make_client, fakes):
    with make_client() as c:
        c.post("/v1/chat/completions", json=MSG, headers=AUTH)
        r = c.post("/v1/chat/completions", json=MSG, headers=AUTH)
    assert "x-gateway-cache" not in r.headers
    assert provider_calls(fakes) == ["alpha", "alpha"]


def test_streams_are_not_cached(make_client, fakes):
    with make_client() as c:
        for _ in range(2):
            r = c.post("/v1/chat/completions", json={**CACHED, "stream": True}, headers=AUTH)
            assert "x-gateway-cache" not in r.headers
    assert provider_calls(fakes) == ["alpha", "alpha"]


def test_no_cache_header_skips_the_cache(make_client, fakes):
    with make_client() as c:
        c.post("/v1/chat/completions", json=CACHED, headers=AUTH)
        r = c.post("/v1/chat/completions", json=CACHED, headers={**AUTH, "cache-control": "no-cache"})
    assert "x-gateway-cache" not in r.headers
    assert provider_calls(fakes) == ["alpha", "alpha"]


def test_clients_never_share_cached_answers(make_client, fakes):
    settings = make_settings(client_keys={"sk-test": "smartai", "sk-other": "other"})
    with make_client(settings) as c:
        c.post("/v1/chat/completions", json=CACHED, headers=AUTH)
        r = c.post("/v1/chat/completions", json=CACHED, headers={"authorization": "Bearer sk-other"})
    assert r.headers["x-gateway-cache"] == "miss"
    assert provider_calls(fakes) == ["alpha", "alpha"]


def test_failures_and_bad_requests_are_not_cached(make_client, fakes):
    fakes.set("alpha", 400, "ok")
    with make_client() as c:
        bad = c.post("/v1/chat/completions", json=CACHED, headers=AUTH)
        retry = c.post("/v1/chat/completions", json=CACHED, headers=AUTH)
    assert bad.status_code == 400
    assert retry.status_code == 200 and retry.headers["x-gateway-cache"] == "miss"


def test_fallback_answer_is_cached_with_its_provider(make_client, fakes):
    fakes.set("alpha", 503)
    with make_client() as c:
        c.post("/v1/chat/completions", json=CACHED, headers=AUTH)
        r = c.post("/v1/chat/completions", json=CACHED, headers=AUTH)
    assert r.headers["x-gateway-cache"] == "hit"
    assert r.headers["x-gateway-provider"] == "beta"


async def test_memory_cache_expires_and_drops_oldest():
    now = [0.0]
    cache = MemoryCache(max_entries=2, clock=lambda: now[0])
    await cache.set("a", {"v": 1}, ttl=10)
    assert await cache.get("a") == {"v": 1}
    now[0] = 10.0
    assert await cache.get("a") is None  # expired
    await cache.set("x", {"v": 1}, ttl=60)
    await cache.set("y", {"v": 2}, ttl=60)
    await cache.set("z", {"v": 3}, ttl=60)
    assert await cache.get("x") is None and await cache.get("z") == {"v": 3}  # oldest dropped


async def test_redis_cache_round_trip_and_expiry():
    r = fakeredis.aioredis.FakeRedis()
    cache = RedisCache(r)
    await cache.set("k", {"body": {"a": 1}, "provider": "alpha"}, ttl=60)
    assert await cache.get("k") == {"body": {"a": 1}, "provider": "alpha"}
    assert 0 < await r.ttl("k") <= 60


def test_broken_cache_store_fails_open(make_client, fakes):
    class BrokenRedis:
        async def get(self, key):
            raise ConnectionError("down")

        async def set(self, key, value, ex=None):
            raise ConnectionError("down")

    with make_client(cache=RedisCache(BrokenRedis())) as c:
        r = c.post("/v1/chat/completions", json=CACHED, headers=AUTH)
    assert r.status_code == 200 and r.headers["x-gateway-cache"] == "miss"


def test_cache_shows_in_stats_and_healthz(make_client, fakes):
    with make_client() as c:
        for _ in range(3):
            c.post("/v1/chat/completions", json=CACHED, headers=AUTH)
        stats = c.get("/stats").json()
        health = c.get("/healthz").json()
    assert stats["cache"]["hit"] == 2 and stats["cache"]["miss"] == 1
    assert stats["cache"]["hit_rate"] == 0.667
    assert health["cache"] == {"cached": 60}


def test_config_cache_section(tmp_path, monkeypatch):
    from app.config import load_settings

    monkeypatch.setenv("K", "x")
    cfg = tmp_path / "p.yaml"
    cfg.write_text(
        "providers:\n  a: {base_url: 'https://a.test/v1', model: m, api_key_env: K}\n"
        "routes:\n  default: [a]\n  fast: [a]\n"
        "cache:\n  fast: 3600\n"
    )
    s = load_settings(cfg)
    assert s.routes["fast"].cache_ttl == 3600 and s.routes["default"].cache_ttl == 0
    cfg.write_text(cfg.read_text().replace("fast: 3600", "nope: 10"))
    with pytest.raises(ValueError):
        load_settings(cfg)
