"""Generate the Grafana dashboard JSON (dashboard as code).

Hand-edited dashboard JSON drifts and hides typos: a misspelled metric name just shows
"No data". Generating it from this file keeps every query reviewable, and the tests
check each one against the metric names vLLM documents.

Usage: python scripts/build_dashboard.py > deploy/grafana/dashboards/vllm.json
"""

from __future__ import annotations

import json

DS = {"type": "prometheus", "uid": "prometheus"}
W = "$__rate_interval"


def quantiles(metric: str, qs=(0.5, 0.95, 0.99)) -> list[tuple[str, str]]:
    return [
        (f"histogram_quantile({q}, sum by (le) (rate({metric}_bucket[{W}])))", f"p{int(q * 100)}")
        for q in qs
    ]


PANELS: list[tuple[str, str, list[tuple[str, str]], str]] = [
    # (title, unit, [(expr, legend)], description)
    ("Time to first token", "s", quantiles("vllm:time_to_first_token_seconds"),
     "Queueing + prefill. Rises with prompt length and with load."),
    ("Inter-token latency", "s", quantiles("vllm:inter_token_latency_seconds"),
     "Gap between streamed tokens. Rises as more requests share each decode step."),
    ("End-to-end request latency", "s", quantiles("vllm:e2e_request_latency_seconds", (0.5, 0.99)),
     "Send to last token."),
    ("Queue time", "s", quantiles("vllm:request_queue_time_seconds", (0.5, 0.95)),
     "Time waiting for a slot before prefill starts: the first sign of saturation."),
    ("Token throughput", "tok/s", [
        (f"sum(rate(vllm:prompt_tokens_total[{W}]))", "prompt (prefill)"),
        (f"sum(rate(vllm:generation_tokens_total[{W}]))", "generated (decode)"),
    ], "Tokens processed per second across all requests."),
    ("Requests", "short", [
        ("sum(vllm:num_requests_running)", "running"),
        ("sum(vllm:num_requests_waiting)", "waiting"),
    ], "Waiting > 0 for long means the server is past its capacity."),
    ("KV cache usage", "percentunit", [("max(vllm:kv_cache_usage_perc)", "used")],
     "Near 100% forces preemption: requests are paused and recomputed."),
    ("Prefix cache hit rate", "percentunit", [(
        f"sum(rate(vllm:prefix_cache_hits_total[{W}])) / "
        f"sum(rate(vllm:prefix_cache_queries_total[{W}]))", "hit rate")],
     "Share of prompt tokens served from cache instead of recomputed."),
]  # fmt: skip


def panel(i: int, title: str, unit: str, targets, desc: str) -> dict:
    return {
        "id": i + 1,
        "type": "timeseries",
        "title": title,
        "description": desc,
        "datasource": DS,
        "gridPos": {"h": 8, "w": 12, "x": (i % 2) * 12, "y": (i // 2) * 8},
        "fieldConfig": {"defaults": {"unit": unit}, "overrides": []},
        "options": {"legend": {"displayMode": "list", "placement": "bottom"}},
        "targets": [
            {"refId": chr(65 + j), "datasource": DS, "expr": e, "legendFormat": leg}
            for j, (e, leg) in enumerate(targets)
        ],
    }


def build() -> dict:
    return {
        "uid": "vllm-serving",
        "title": "vLLM serving",
        "tags": ["vllm", "llm"],
        "timezone": "browser",
        "refresh": "5s",
        "time": {"from": "now-30m", "to": "now"},
        "schemaVersion": 39,
        "panels": [panel(i, *p) for i, p in enumerate(PANELS)],
    }


if __name__ == "__main__":
    print(json.dumps(build(), indent=2))
