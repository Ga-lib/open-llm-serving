"""Aggregate per-request timings into one benchmark point.

Percentiles, not means: latency distributions under load have long tails, and the
p99 user is the one who files the complaint. Throughput is measured against wall-clock
time of the whole run, so it includes every idle gap and queueing delay.

Goodput is throughput counting only requests that met the latency SLO, the number a
service actually sells: 100 tokens/s of answers that each took 30 s to start is not
useful capacity.
"""

from __future__ import annotations

from pydantic import BaseModel

from serving.bench.client import RequestResult


def percentile(xs: list[float], q: float) -> float | None:
    """Linear-interpolated percentile, q in [0, 100]."""
    if not xs:
        return None
    s = sorted(xs)
    k = (len(s) - 1) * q / 100
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


class SLO(BaseModel):
    ttft_s: float = 2.0
    tpot_s: float = 0.2  # 5 tokens/s per user: slower than reading speed feels broken


class Summary(BaseModel):
    concurrency: int
    requests: int
    failed: int
    duration_s: float
    request_throughput: float  # requests/s
    output_throughput: float  # generated tokens/s, all users combined
    total_throughput: float  # (prompt + generated) tokens/s
    mean_prompt_tokens: float | None
    mean_output_tokens: float | None
    ttft_ms: dict[str, float | None]
    tpot_ms: dict[str, float | None]
    itl_ms: dict[str, float | None]
    e2e_ms: dict[str, float | None]
    goodput_rps: float
    slo_attainment: float
    server: dict = {}


def _dist(xs: list[float]) -> dict[str, float | None]:
    def ms(v):
        return round(v * 1000, 1) if v is not None else None

    return {
        "mean": ms(sum(xs) / len(xs)) if xs else None,
        "p50": ms(percentile(xs, 50)),
        "p90": ms(percentile(xs, 90)),
        "p99": ms(percentile(xs, 99)),
    }


def summarize(
    results: list[RequestResult], concurrency: int, duration_s: float, slo: SLO | None = None
) -> Summary:
    slo = slo or SLO()
    ok = [r for r in results if r.ok]
    out_tok = sum(r.output_tokens for r in ok)
    in_tok = sum(r.prompt_tokens or 0 for r in ok)
    met = [
        r for r in ok
        if r.ttft_s <= slo.ttft_s and (r.tpot_s is None or r.tpot_s <= slo.tpot_s)
    ]  # fmt: skip
    prompts = [r.prompt_tokens for r in ok if r.prompt_tokens is not None]
    return Summary(
        concurrency=concurrency,
        requests=len(results),
        failed=len(results) - len(ok),
        duration_s=round(duration_s, 2),
        request_throughput=round(len(ok) / duration_s, 3) if duration_s else 0.0,
        output_throughput=round(out_tok / duration_s, 1) if duration_s else 0.0,
        total_throughput=round((out_tok + in_tok) / duration_s, 1) if duration_s else 0.0,
        mean_prompt_tokens=round(sum(prompts) / len(prompts), 1) if prompts else None,
        mean_output_tokens=round(out_tok / len(ok), 1) if ok else None,
        ttft_ms=_dist([r.ttft_s for r in ok]),
        tpot_ms=_dist([r.tpot_s for r in ok if r.tpot_s is not None]),
        itl_ms=_dist([x for r in ok for x in r.itl_s]),
        e2e_ms=_dist([r.e2e_s for r in ok]),
        goodput_rps=round(len(met) / duration_s, 3) if duration_s else 0.0,
        slo_attainment=round(len(met) / len(results), 3) if results else 0.0,
    )
