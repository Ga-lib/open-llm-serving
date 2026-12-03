"""Read vLLM's Prometheus /metrics endpoint.

Client-side timings say what users experienced; server metrics say WHY: how full the
KV cache was, how many requests were queued instead of running, how often the prefix
cache hit. The benchmark samples them during each run and keeps the interesting peaks.
"""

from __future__ import annotations

import asyncio
import contextlib

import httpx
from prometheus_client.parser import text_string_to_metric_families

# Gauges sampled during a run (we keep the peak) and counters diffed over the run.
GAUGES = {
    "vllm:num_requests_running": "running",
    "vllm:num_requests_waiting": "waiting",
    "vllm:kv_cache_usage_perc": "kv_cache_usage",
    "vllm:gpu_cache_usage_perc": "kv_cache_usage",  # name in older vLLM releases
}
COUNTERS = {
    "vllm:prefix_cache_queries": "prefix_cache_queries",
    "vllm:prefix_cache_hits": "prefix_cache_hits",
    "vllm:num_preemptions": "preemptions",
    "vllm:prompt_tokens": "prompt_tokens",
    "vllm:generation_tokens": "generation_tokens",
}


def parse(text: str) -> dict[str, float]:
    """Sum every sample of the metrics we know, across label sets (e.g. per model)."""
    wanted = GAUGES | COUNTERS
    out: dict[str, float] = {}
    for fam in text_string_to_metric_families(text):
        for s in fam.samples:
            # counters are exposed as <name>_total; match both spellings
            base = s.name.removesuffix("_total")
            if base in wanted and not s.name.endswith(("_created", "_bucket")):
                key = wanted[base]
                out[key] = out.get(key, 0.0) + s.value
    return out


async def scrape(client: httpx.AsyncClient, url: str) -> dict[str, float] | None:
    try:
        r = await client.get(url, timeout=5)
        return parse(r.text) if r.status_code == 200 else None
    except httpx.HTTPError:
        return None


class Sampler:
    """Poll /metrics every `interval` s while a run is in progress."""

    def __init__(self, client: httpx.AsyncClient, url: str, interval: float = 0.5):
        self.client, self.url, self.interval = client, url, interval
        self.first: dict[str, float] | None = None
        self.last: dict[str, float] | None = None
        self.peaks: dict[str, float] = {}
        self._task: asyncio.Task | None = None

    async def _loop(self) -> None:
        while True:
            m = await scrape(self.client, self.url)
            if m:
                self.first = self.first or m
                self.last = m
                for k in set(GAUGES.values()):
                    if k in m:
                        self.peaks[k] = max(self.peaks.get(k, 0.0), m[k])
            await asyncio.sleep(self.interval)

    async def __aenter__(self) -> Sampler:
        self.first = await scrape(self.client, self.url)
        self._task = asyncio.create_task(self._loop())
        return self

    async def __aexit__(self, *exc) -> None:
        if self._task:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
        self.last = await scrape(self.client, self.url) or self.last

    def report(self) -> dict:
        if not self.first or not self.last:
            return {}
        delta = {k: self.last.get(k, 0.0) - self.first.get(k, 0.0)
                 for k in set(COUNTERS.values())}  # fmt: skip
        out = {f"peak_{k}": round(v, 3) for k, v in self.peaks.items()}
        q = delta.get("prefix_cache_queries", 0.0)
        if q:
            out["prefix_cache_hit_rate"] = round(delta.get("prefix_cache_hits", 0.0) / q, 3)
        out["preemptions"] = int(delta.get("preemptions", 0.0))
        return out
