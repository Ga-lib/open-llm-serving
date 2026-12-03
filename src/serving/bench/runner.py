"""Closed-loop load generator: N virtual users, each sending its next request as soon as
its previous one finishes.

Why closed-loop: at fixed concurrency the server always has exactly N requests in
flight, so each sweep point answers "what does one user experience when N people use
this at once?". Throughput then rises with N until the GPU (or CPU) saturates, while
latency rises with it. The knee of that curve is the capacity of the deployment.
"""

from __future__ import annotations

import asyncio
import time

import httpx

from serving.bench.client import RequestResult, send
from serving.bench.stats import SLO, Summary, summarize
from serving.bench.workload import Request
from serving.metrics.prom import Sampler


async def run_point(
    client: httpx.AsyncClient,
    model: str,
    requests: list[Request],
    concurrency: int,
    metrics_url: str | None = None,
    slo: SLO | None = None,
    ignore_eos: bool = True,
    metrics_interval: float = 0.5,
) -> tuple[Summary, list[RequestResult]]:
    queue: asyncio.Queue[Request] = asyncio.Queue()
    for r in requests:
        queue.put_nowait(r)
    results: list[RequestResult] = []

    async def user() -> None:
        while True:
            try:
                req = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            results.append(await send(client, model, req, ignore_eos))

    sampler = Sampler(client, metrics_url, metrics_interval) if metrics_url else None
    start = time.perf_counter()
    if sampler:
        async with sampler:
            await asyncio.gather(*(user() for _ in range(concurrency)))
    else:
        await asyncio.gather(*(user() for _ in range(concurrency)))
    duration = time.perf_counter() - start

    summary = summarize(sorted(results, key=lambda r: r.id), concurrency, duration, slo)
    if sampler:
        summary.server = sampler.report()
    return summary, results


async def warmup(client: httpx.AsyncClient, model: str, request: Request) -> None:
    """One request before measuring: excludes one-off costs (CUDA graph capture, kernel
    compilation, first allocation) that would otherwise inflate the first point's TTFT."""
    await send(client, model, request)
