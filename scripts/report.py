"""Turn benchmark JSON files into one Markdown report.

Usage: python scripts/report.py results/cpu/*.json > results/cpu/README.md
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from serving.bench.__main__ import table


def prefix_comparison(runs: list[dict]) -> str:
    """Side-by-side of runs on the same shared-prefix workload, at their first point."""
    shared = [r for r in runs if r["workload"]["shape"] == "shared"]
    if len(shared) < 2:
        return ""
    rows = ["| Run | TTFT p50 (ms) | TTFT p99 (ms) | Output tok/s | Prefix-cache hit rate |",
            "|---|---|---|---|---|"]  # fmt: skip
    for r in shared:
        p = r["points"][0]
        hit = p.get("server", {}).get("prefix_cache_hit_rate", "—")
        rows.append(f"| {r['label']} | {p['ttft_ms']['p50']} | {p['ttft_ms']['p99']} | "
                    f"{p['output_throughput']} | {hit} |")  # fmt: skip
    return "\n".join(rows)


def main() -> None:
    runs = [json.loads(Path(p).read_text()) for p in sorted(sys.argv[1:])]
    out = []
    for r in runs:
        w = r["workload"]
        out += [
            f"### {r['label'] or r['model']}",
            "",
            f"`{r['model']}` · {w['shape']} prompts · ~{w['input_tokens']} input / "
            f"{w['output_tokens']} output tokens · {r.get('engine', '')} · {r['timestamp']}",
            "",
            table(r["points"]),
            "",
        ]
    comp = prefix_comparison(runs)
    if comp:
        out += ["### Prefix caching on a shared system prompt", "", comp, ""]
    print("\n".join(out))


if __name__ == "__main__":
    main()
