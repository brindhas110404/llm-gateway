"""Measures the response cache on a running gateway: each prompt is sent twice to the
cached `fast` route, and the first (miss) and second (hit) times are compared.

    GATEWAY_URL=https://llm-gateway-z6fa.onrender.com GATEWAY_KEY=sk-gw-... python -m bench.cache_check

Each run adds a fresh tag to the prompts, so the first request is always a real miss.
Times are measured from this machine, so they include the network round trip.
"""

from __future__ import annotations

import os
import statistics
import sys
import time
import uuid

import httpx

PROMPTS = [
    "write a haiku about rain",
    "explain what a hash map is",
    "write a python function to reverse a string",
    "draw a cat wearing a hat",
    "write a haiku about the sea and read it aloud",
]
SYSTEM = "Plan which tool answers the request. Reply with JSON only: {\"tool\": \"...\"}"


def main() -> int:
    url = os.environ.get("GATEWAY_URL", "http://localhost:8001").rstrip("/") + "/v1/chat/completions"
    key = os.environ.get("GATEWAY_KEY", "")
    headers = {"authorization": f"Bearer {key}"} if key else {}
    tag = uuid.uuid4().hex[:8]

    rows = []
    with httpx.Client(timeout=60) as http:
        for prompt in PROMPTS:
            body = {
                "model": "fast",
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": f"{prompt} (run {tag})"},
                ],
            }
            times, states = [], []
            for _ in range(2):
                start = time.perf_counter()
                r = http.post(url, json=body, headers=headers)
                times.append((time.perf_counter() - start) * 1000)
                if r.status_code != 200:
                    print(f"HTTP {r.status_code}: {r.text[:200]}")
                    return 1
                states.append(r.headers.get("x-gateway-cache", "-"))
            rows.append((prompt, times[0], states[0], times[1], states[1], r.headers.get("x-gateway-provider", "")))

    print(f"{'prompt':48} {'1st (ms)':>9} {'':5} {'2nd (ms)':>9} {'':5} provider")
    for prompt, t1, s1, t2, s2, prov in rows:
        print(f"{prompt[:48]:48} {t1:9.0f} {s1:5} {t2:9.0f} {s2:5} {prov}")
    miss = statistics.median(r[1] for r in rows)
    hit = statistics.median(r[3] for r in rows)
    hits = sum(1 for r in rows if r[4] == "hit")
    print(f"\nmedian first request (miss): {miss:.0f} ms")
    print(f"median repeat (hit):         {hit:.0f} ms   ({hits}/{len(rows)} repeats served from cache)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
