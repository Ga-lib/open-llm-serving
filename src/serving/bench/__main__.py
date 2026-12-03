"""CLI: sweep concurrency against an OpenAI-compatible server.

  llm-bench --base-url http://localhost:8000/v1 --model Qwen/Qwen3-0.6B \
            --concurrency 1,2,4,8 --requests-per-user 4 --input-tokens 512 \
            --output-tokens 128 --shape shared --label "prefix cache on" \
            --out results/run.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import platform
from datetime import UTC, datetime
from pathlib import Path

import httpx

from serving.bench.runner import run_point, warmup
from serving.bench.stats import SLO
from serving.bench.workload import make_workload


def table(points: list[dict]) -> str:
    head = ("| Users | Req/s | Output tok/s | TTFT p50 / p99 (ms) | TPOT p50 / p99 (ms) | "
            "ITL p99 (ms) | Goodput (req/s) | Failed |")  # fmt: skip
    rows = [head, "|---|---|---|---|---|---|---|---|"]
    for p in points:
        rows.append(
            f"| {p['concurrency']} | {p['request_throughput']} | {p['output_throughput']} | "
            f"{p['ttft_ms']['p50']} / {p['ttft_ms']['p99']} | "
            f"{p['tpot_ms']['p50']} / {p['tpot_ms']['p99']} | {p['itl_ms']['p99']} | "
            f"{p['goodput_rps']} | {p['failed']} |"
        )
    return "\n".join(rows)


async def sweep(args: argparse.Namespace) -> dict:
    levels = [int(x) for x in args.concurrency.split(",")]
    slo = SLO(ttft_s=args.slo_ttft, tpot_s=args.slo_tpot)
    timeout = httpx.Timeout(args.timeout, connect=10)
    limits = httpx.Limits(max_connections=max(levels) + 4)
    points = []
    async with httpx.AsyncClient(base_url=args.base_url, timeout=timeout, limits=limits) as c:
        reqs = make_workload(1, args.input_tokens, args.output_tokens, args.shape, seed=999)
        await warmup(c, args.model, reqs[0])
        for n in levels:
            work = make_workload(n * args.requests_per_user, args.input_tokens,
                                 args.output_tokens, args.shape, seed=n)  # fmt: skip
            s, _ = await run_point(c, args.model, work, n, args.metrics_url, slo,
                                   not args.no_ignore_eos)  # fmt: skip
            points.append(s.model_dump())
            print(f"users={n:<3} {s.output_throughput:>8} tok/s  TTFT p50 {s.ttft_ms['p50']} ms"
                  f"  TPOT p50 {s.tpot_ms['p50']} ms  failed {s.failed}", flush=True)  # fmt: skip
    return {
        "label": args.label,
        "engine": args.engine,
        "model": args.model,
        "workload": {"input_tokens": args.input_tokens, "output_tokens": args.output_tokens,
                     "shape": args.shape, "requests_per_user": args.requests_per_user},
        "slo": slo.model_dump(),
        "host": {"machine": platform.machine(), "python": platform.python_version()},
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "points": points,
    }  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser(prog="llm-bench")
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--metrics-url", default=None, help="e.g. http://localhost:8000/metrics")
    ap.add_argument("--model", required=True)
    ap.add_argument("--concurrency", default="1,2,4,8")
    ap.add_argument("--requests-per-user", type=int, default=4)
    ap.add_argument("--input-tokens", type=int, default=512)
    ap.add_argument("--output-tokens", type=int, default=128)
    ap.add_argument("--shape", choices=["unique", "shared"], default="unique")
    ap.add_argument("--slo-ttft", type=float, default=2.0, help="seconds")
    ap.add_argument("--slo-tpot", type=float, default=0.2, help="seconds per token")
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--no-ignore-eos", action="store_true", help="for servers without it")
    ap.add_argument("--label", default="")
    ap.add_argument(
        "--engine", default="", help='recorded in the results, e.g. "vLLM 0.32.0 (CPU)"'
    )
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    result = asyncio.run(sweep(args))
    print("\n" + table(result["points"]))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
