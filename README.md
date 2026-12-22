# LLM Gateway

One OpenAI-compatible endpoint in front of several AI providers. When a provider is down, slow or rate-limited, the gateway moves the request to the next provider in line, so the app calling it still gets an answer.

Apps that call AI models directly break when their one provider has a bad minute, and they have no single place to cap usage or see what each request costs. This gateway handles all of that in one place. My SmartAI app is its first user.

> Status: stages 1 and 2 of 4 are done. The proxy, fallback, circuit breaker, rate limiting and streaming are built and tested. Metrics, measured results and a deployed version come next (see Roadmap).

## What it does

| Feature | How |
| --- | --- |
| **OpenAI-compatible API** | `POST /v1/chat/completions`, streaming or not. Any OpenAI SDK works by changing `baseURL` and `apiKey`. |
| **Fallback routing** | Providers are tried in the order set in `providers.yaml`. A 429, a 5xx, a timeout or a dropped connection moves on to the next one. |
| **No pointless retries** | A 400, 413 or 422 means the request itself is bad, so it goes straight back to the client instead of failing on every provider. |
| **Circuit breaker** | After 3 failures in a row a provider is skipped for 30 seconds, then one probe request decides whether it is back. |
| **Rate limiting** | A token bucket per client key, stored in Redis and updated by one Lua script, so the check is atomic and shared by every gateway copy. Over the limit returns 429 with `Retry-After`. |
| **Streaming** | Server-sent events pass straight through. The gateway can switch providers until the first byte is sent; after that, a failure ends the stream with an error event instead of mixing two answers. |
| **Usage log** | One JSON line per request: client, provider, model, latency, tokens, estimated cost, number of fallbacks. |
| **Visibility** | Every response says which provider answered (`x-gateway-provider`) and what was tried first (`x-gateway-attempts`). `GET /healthz` shows each provider's breaker state. |

## How a request flows

```
App (OpenAI SDK)
   │  POST /v1/chat/completions   Authorization: Bearer <client key>
   ▼
1. Check the client key ──────────── wrong or missing → 401
2. Take a token from the key's bucket ─ empty → 429 + Retry-After  (Redis)
3. For each provider in the route:
      breaker open?        → skip
      200                  → return it (or stream it)
      400 / 413 / 422      → return it, no retry
      429, 5xx, timeout    → count a failure, try the next one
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

## Configuration

Providers and routes live in `providers.yaml`; keys come only from environment variables.

- **providers**: name, OpenAI-compatible `base_url`, the provider's `model` name, and the env var holding its key. A provider whose key is not set is left out at startup.
- **routes**: named fallback orders. The default route is Gemini Flash-Lite → Gemini Flash → Groq (→ Ollama when `GATEWAY_INCLUDE_LOCAL=1`).
- **limits**: bucket size and refill rate, timeouts, breaker threshold and cool-down.

Model names change often. Check each provider's current model list before deploying.

## Tests

```bash
pytest
```

28 tests run against fake providers, so every failure can be repeated without spending quota: fallback on each kind of failure, no retry on bad requests, the breaker opening, probing and re-opening, streaming (including a stream that breaks mid-answer), auth, and the token bucket in memory and in Redis.

## Design decisions

- **OpenAI-compatible, not a custom API.** Apps switch with two lines (`baseURL`, `apiKey`). SmartAI already uses the OpenAI SDK, so it needs no rewrite.
- **Rate limits in Redis, breakers in memory.** Limits must be shared: in-memory counters reset on restart and are wrong with two copies. A breaker that learns per copy costs at most three extra failed requests per copy, which is not worth a network round trip on every request.
- **Fall back only on provider failures.** A bad request would fail on every provider and waste quota on each one.
- **Never switch mid-stream.** Splicing the end of one model's answer onto another's start would produce text no model wrote.

## Roadmap

1. ~~Core proxy with streaming and config-driven providers~~
2. ~~Reliability: fallback, timeouts, circuit breaker, Redis token bucket~~
3. Observability and measurement: OpenTelemetry, Prometheus, a Grafana dashboard, and measured results (success rate during simulated outages, latency the gateway adds, rate-limit behaviour under load)
4. Deploy (Render + Upstash Redis) and move SmartAI onto it

## License

MIT
