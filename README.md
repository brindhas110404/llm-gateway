# LLM Gateway

[![tests](https://github.com/brindhas110404/llm-gateway/actions/workflows/tests.yml/badge.svg)](https://github.com/brindhas110404/llm-gateway/actions/workflows/tests.yml)

One OpenAI-compatible endpoint in front of several AI providers. When a provider is down, slow or rate-limited, the gateway moves the request to the next provider in line, so the app calling it still gets an answer.

Apps that call AI models directly break when their one provider has a bad minute, and they have no single place to cap usage or see what each request costs. This gateway handles all of that in one place. My SmartAI app is its first user.

**Live:** [dashboard](https://llm-gateway-z6fa.onrender.com/dashboard) (read-only) · API at `https://llm-gateway-z6fa.onrender.com/v1` (needs a client key). [SmartAI](https://github.com/brindhas110404/smartai) sends its chat, code, planning and vision calls through it.

![SmartAI sends one Smart Assistant prompt; the gateway dashboard counts two requests, the planner and the answer](docs/smartai-gateway-live.gif)

*Recorded live on 2026-12-22, before the planner moved to Groq: one Smart Assistant prompt in SmartAI (right) arrives as two gateway requests (left), the plan and then the answer. SmartAI's Smart Assistant has since become an agent that calls tools in a loop; its turns go through the `fast` route (Groq first).*

> Runs on Render's free plan with Upstash Redis. UptimeRobot pings it every 5 minutes so it stays awake (see [Keeping it awake](#keeping-it-awake)); if it does sleep, SmartAI calls Gemini directly instead of waiting.

## What it does

| Feature | How |
| --- | --- |
| **OpenAI-compatible API** | `POST /v1/chat/completions`, streaming or not. Any OpenAI SDK works by changing `baseURL` and `apiKey`. |
| **Fallback routing** | Providers are tried in the order set in `providers.yaml`. A 429, a 5xx, a timeout or a dropped connection moves on to the next one. |
| **No pointless retries** | A 400, 413 or 422 means the request itself is bad, so it goes straight back to the client instead of failing on every provider. |
| **Circuit breaker** | After 3 failures in a row a provider is skipped for 30 seconds, then one probe request decides whether it is back. |
| **Rate limiting** | A token bucket per client key, stored in Redis and updated by one Lua script, so the check is atomic and shared by every gateway copy. Over the limit returns 429 with `Retry-After`. |
| **Streaming** | Server-sent events pass straight through. The gateway can switch providers until the first byte is sent; after that, a failure ends the stream with an error event instead of mixing two answers. |
| **Response cache** | An exact repeat of a request on a cached route is answered from Redis with no provider call (`x-gateway-cache: hit`). Only the `fast` route is cached; chat answers stay fresh, and a client can opt out per request with `Cache-Control: no-cache`. Each client key has its own cache. |
| **Usage log** | One JSON line per request: client, provider, model, latency, tokens, estimated cost, number of fallbacks. |
| **Visibility** | Every response says which provider answered (`x-gateway-provider`) and what was tried first (`x-gateway-attempts`). `GET /healthz` shows each provider's breaker state. |
| **Metrics and dashboard** | `GET /metrics` serves Prometheus counters and latency histograms; `GET /dashboard` is a live page of the same numbers, with no extra setup. |

## How a request flows

```
App (OpenAI SDK)
   │  POST /v1/chat/completions   Authorization: Bearer <client key>
   ▼
1. Check the client key ──────────── wrong or missing → 401
2. Take a token from the key's bucket ─ empty → 429 + Retry-After  (Redis)
3. Cached route and an exact repeat? ─ yes → answer from the cache, no provider call  (Redis)
4. For each provider in the route:
      breaker open?        → skip for now
      200                  → return it (or stream it), and cache it if the route is cached
      400 / 413 / 422      → return it, no retry
      429, 5xx, timeout    → count a failure, try the next one
   all tried and failed → try the skipped ones as a last resort
   none left → 503 with the list of attempts
```

## Run it locally

```bash
python3 -m venv .venv && source .venv/bin/activate   # needs Python 3.10 or newer
pip install -r requirements-dev.txt
cp .env.example .env          # then add your GEMINI_API_KEY (and GROQ_API_KEY if you have one)
set -a && source .env && set +a
uvicorn app.main:app_factory --factory --port 8000
```

Call it with any OpenAI client:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="sk-gw-change-me")
reply = client.chat.completions.create(
    model="default",  # a route name from providers.yaml; anything else uses the default route
    messages=[{"role": "user", "content": "Hello"}],
)
print(reply.choices[0].message.content)
```

## Results

Measured with `python -m bench.run` on 2026-12-21. Every number comes from real HTTP requests through a running gateway. The providers are fakes on the same machine, so failures can be set exactly and repeated without spending quota. Raw output: [`bench/results.json`](bench/results.json).

![Requests answered when providers fail at random: one provider direct vs the gateway with 2 or 3 providers](docs/fallback-success.svg)

**Fallback under random failures** (1,000 requests per cell; each provider fails independently at the rate shown):

| Each provider fails | One provider, direct | Gateway, 2 providers | Gateway, 3 providers |
| --- | --- | --- | --- |
| 10% | 91.1% | 99.3% | 99.9% |
| 25% | 76.7% | 94.1% | 98.3% |
| 50% | 52.5% | 75.8% | 88.2% |

The gateway's numbers sit close to what independent failures predict: a request fails only if every provider fails, so with failure rate *p* success is 1 − *p*² for 2 providers and 1 − *p*³ for 3 (93.8% and 98.4% at 25%).

**A provider that hangs** (60 requests; the first provider stalls 2 s against a 1 s timeout, the second is healthy):

| Circuit breaker | Requests that waited for the timeout | p50 latency | p95 latency | Total time |
| --- | --- | --- | --- | --- |
| On (opens after 3 failures) | 3 of 60 | 3 ms | 5 ms | 3.2 s |
| Off | 60 of 60 | 1008 ms | 1010 ms | 60.5 s |

**Overhead** (2,000 requests; the fake provider answers instantly, so this is the gateway's own cost): the gateway adds **2.08 ms at p50 and 2.81 ms at p95** (1.52 → 3.6 ms). Real model calls take hundreds of milliseconds or more, so this is small next to them. Measured on a Linux cloud machine with everything on localhost; a network hop to a hosted gateway adds its own time.

**Rate limit:** a burst of 100 requests against a bucket of 30 let **30** through and refused **70** with 429, every one with a `Retry-After` header.

**Response cache** (measured with `python -m bench.cache_check` on 2026-12-22: 5 planner prompts, each sent twice to the cached `fast` route, real Groq calls, the gateway running on my Mac):

| Request | Median time | Provider calls |
| --- | --- | --- |
| First time (miss) | 603 ms | 5 of 5 (Groq) |
| Exact repeat (hit) | 3 ms | 0 of 5 |

A repeated plan comes back about 200 times faster and uses no provider quota. Through the deployed gateway, the network round trip to Render is added to both rows.

**Seen in real traffic.** The tables above use fake providers so failures can be injected on purpose (fault injection) and every run repeats exactly. The gateway has also handled real outages. On the morning of 2026-12-22, Gemini Flash-Lite was overloaded while SmartAI was running through the live gateway. Its dashboard recorded:

| Provider | What happened |
| --- | --- |
| Gemini Flash-Lite | 4 × 503 (overloaded); 3 more requests skipped while its breaker was open |
| Gemini Flash | 2 timeouts |
| Groq gpt-oss-120b | 11 answers, average 429 ms |
| **Result** | **22 requests answered, 7 of them by a backup provider, none refused** |

Earlier the same day, with real keys, Gemini Flash returned 503 during the outage demo and Groq answered in 323 ms. The planner comparison in SmartAI's README and the cache results above also use real provider calls.

### What the benchmark caught

The first run showed the gateway doing **worse** than no gateway: at a 25% failure rate it answered 32.9% of requests, against 76.7% for a single provider called directly ([`bench/results_before_fix.json`](bench/results_before_fix.json)). With random failures, three in a row eventually happen on every provider, so every breaker opened, and the gateway then refused all requests for the 30-second cool-down without calling anyone.

The fix: an open breaker moves traffic to other providers first, but when every provider has failed or been skipped, the skipped ones are still tried as a last resort. An open breaker now never refuses a request that some provider might answer. The same run afterwards gave 94.1%, and a regression test (`test_all_breakers_open_still_tries_providers_as_last_resort`) keeps it fixed.

## Dashboard

Open `http://localhost:8000/dashboard` while the gateway runs. It refreshes every 3 seconds from `GET /stats`.

![Dashboard showing requests answered, answered by a backup, rate-limited, and a per-provider table with breaker state, latency, tokens and cost](docs/dashboard.png)

*Demo traffic from fake providers: the first provider fails 30% of the time, so its breaker has opened and traffic has moved to the second.*

For Prometheus or Grafana, scrape `GET /metrics`:

| Metric | What it counts |
| --- | --- |
| `gateway_requests_total{client, result}` | Client requests by result: ok, rate_limited, all_failed, bad_request, unauthorized |
| `gateway_provider_attempts_total{provider, outcome}` | Calls to each provider: ok, 429, 503, timeout, skipped, ... |
| `gateway_fallbacks_total{route}` | Requests answered by a provider other than the first |
| `gateway_provider_latency_seconds{provider, stream}` | Latency histogram per provider |
| `gateway_tokens_total{provider, kind}`, `gateway_cost_usd_total{provider}` | Tokens and estimated cost |
| `gateway_rate_limited_total{client}` | Requests refused by the rate limit |
| `gateway_rate_limiter_errors_total` | Requests let through because the rate-limit store failed |
| `gateway_breaker_state{provider}` | 0 closed, 1 half-open, 2 open |

On a public deployment, set `METRICS_TOKEN`: `/metrics` and `/stats` then need that bearer token, and the dashboard reads it from `?token=...` in its address. `PUBLIC_DASHBOARD=1` opens `/stats` (and so the dashboard) to anyone, read-only, while `/metrics` stays protected.

### Try an outage

![Outage demo: Flash-Lite goes down, its breaker opens and the backups answer every request; when it recovers, the breaker probes and closes](docs/outage-demo.gif)

*Simulated outage: the real gateway code with fake providers. Flash-Lite goes down and Flash fails half the time, so their breakers open and Groq carries the traffic without a single failed request; when Flash-Lite recovers, its breaker probes after the 8-second cool-down used here and closes.*

`providers-demo.yaml` is the same config with Gemini Flash-Lite pointed at an address where nothing runs, so it always fails:

```bash
GATEWAY_CONFIG=providers-demo.yaml uvicorn app.main:app_factory --factory --port 8000
```

Send a few requests and watch `/dashboard`: Flash-Lite fails, its breaker opens after three failures, and the next provider answers. In a run on 2026-12-21 with real keys, Gemini Flash was also overloaded (503) at that moment, and Groq answered in 323 ms, so the request still succeeded.

## Keeping it awake

Render's free plan puts a service to sleep after 15 minutes without traffic, and waking it takes about 50 seconds. Handling that took four rounds, each fixing what the last one missed.

| Stage | What we had | What went wrong | What we added |
|---|---|---|---|
| 1. First deploy | The gateway on Render's free plan | After a quiet spell, the first SmartAI request waited for the wake-up | SmartAI gives up on the gateway after 8 s (stream start) or 15 s (full answer) and calls Gemini directly |
| 2. Keep-awake ping | A GitHub Actions job calling `/healthz` every 10 minutes | GitHub runs scheduled jobs late or skips them when busy, so the gateway still slept. One Smart Assistant "hey" took about 30 seconds: the plan waited 15 s, then the answer waited again | Kept as a backup, and fixed properly in stage 3 |
| 3. Faster recovery | Stages 1 and 2 | Every step of a request waited the full time on its own, and the gateway waited 30 s for a provider that hung | **UptimeRobot** pings `/healthz` every 5 minutes (GitHub Actions stays as a backup). SmartAI now waits at most **5 s for a plan**, and after a timeout **skips the gateway for a minute** while it wakes. The gateway skips a hung provider after **10 s** instead of 30 s |
| 4. Monitoring | UptimeRobot | Its setup wizard also added a monitor for every page it guessed on the SmartAI site (`/admin`, `/cart`, ...). Pages behind sign-in or that do not exist look "down", which sent a burst of false alerts | Monitor **`/healthz` only**. UptimeRobot also keeps an uptime history and emails me if the gateway really goes down |

**Result**, checked against a simulated sleeping gateway: the plan comes from Gemini directly after 5.0 s, and the next step goes straight to Gemini (0.0 s wait) instead of waiting another 15 s. A normal provider error such as a 503 does not trigger the one-minute skip; only a timeout or a refused connection does.

## Configuration

Providers and routes live in `providers.yaml`; keys come only from environment variables.

- **providers**: name, OpenAI-compatible `base_url`, the provider's `model` name, and the env var holding its key. A provider whose key is not set is left out at startup.
- **routes**: named fallback orders. The default route is Gemini Flash-Lite → Gemini Flash → Groq (→ Ollama when `GATEWAY_INCLUDE_LOCAL=1`); `vision` uses only the Gemini models, since Groq's gpt-oss is text-only.
- **limits**: bucket size and refill rate, timeouts, breaker threshold and cool-down. A provider that has not started replying within `first_byte_timeout` (10 s) is skipped for the next one; a reply that has started is never cut off.
- **cache**: routes whose exact repeats are answered from cache, with a time-to-live in seconds. Only `fast: 3600` is set, chosen for SmartAI's planner: the same prompt should get the same plan. Streams are never cached, and a client can skip the cache with `Cache-Control: no-cache`, which SmartAI's agent now does on every turn (an agent's answer, like a haiku, should be fresh each time).
- **stream_usage** (per provider, off by default): asks the provider to report token counts at the end of a stream (`stream_options.include_usage`), so streamed requests are costed too. Turn it on only for providers confirmed to accept it. It is on for Gemini and Groq (checked with `curl` on 2026-12-22), so the dashboard's token counts include streamed answers.

Model names change often. Check each provider's current model list before deploying.

## Tests

```bash
pytest
```

49 tests run against fake providers, so every failure can be repeated without spending quota. GitHub Actions runs them on every push, on Python 3.10 and 3.13 (the badge at the top). They cover: fallback on each kind of failure, no retry on bad requests, the breaker opening, probing, re-opening and its last-resort rule, streaming (including a stream that breaks mid-answer), auth, the token bucket in memory and in Redis, failing open when the store is down, the response cache (hits, misses, expiry, per-client separation, nothing cached on errors or streams, failing open), and the metrics.

`python -m bench.cache_check` measures the cache against a running gateway (see Results).

The benchmark in `bench/run.py` takes about two minutes: `python -m bench.run`.

## Design decisions

- **OpenAI-compatible, not a custom API.** Apps switch with two lines (`baseURL`, `apiKey`). SmartAI already uses the OpenAI SDK, so it needs no rewrite.
- **Rate limits in Redis, breakers in memory.** Limits must be shared: in-memory counters reset on restart and are wrong with two copies. A breaker that learns per copy costs at most three extra failed requests per copy, which is not worth a network round trip on every request.
- **Cache only what should repeat.** A plan for the same prompt should be the same, so the route SmartAI's planner used is cached. A chat answer should not be: asking for a haiku twice should give two haikus. When SmartAI's planner became an agent on the same route, its answers would have been replayed too, so the agent now sends `Cache-Control: no-cache`. The key covers the whole request (messages, temperature, response format) plus the client, so a cached answer is never served for a different question or to a different app.
- **Fall back only on provider failures.** A bad request would fail on every provider and waste quota on each one.
- **Never switch mid-stream.** Splicing the end of one model's answer onto another's start would produce text no model wrote.
- **A broken rate-limit store fails open.** If Redis is unreachable, requests go through without a limit and the failure is logged and counted (`gateway_rate_limiter_errors_total`), instead of every request returning 500. Found on the first deploy, when a mistyped Redis URL broke every request.
- **An open breaker reorders, it never refuses.** Skipped providers are still tried when everything else has failed (see "What the benchmark caught").

## Roadmap

1. ~~Core proxy with streaming and config-driven providers~~
2. ~~Reliability: fallback, timeouts, circuit breaker, Redis token bucket~~
3. ~~Metrics, a live dashboard, and measured results~~
4. ~~Deploy (Render + Upstash Redis) and move SmartAI onto it~~
5. ~~Response cache for repeated planner requests, CI on every push~~
6. Later: OpenTelemetry traces and a Grafana dashboard (Docker Compose)

## License

MIT
