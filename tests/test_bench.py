"""The harness must measure what the server actually did."""

import pytest

from serving.bench.__main__ import table
from serving.bench.client import RequestResult, send
from serving.bench.runner import run_point
from serving.bench.stats import SLO, percentile, summarize
from serving.bench.workload import make_workload
from serving.metrics.prom import parse
from tests.fake_server import FakeServer, client_for


# ---------------------------------------------------------------- workload
def test_workload_is_reproducible_and_sized():
    a = make_workload(4, input_tokens=260, output_tokens=32, seed=1)
    b = make_workload(4, input_tokens=260, output_tokens=32, seed=1)
    assert a == b and len(a) == 4 and all(r.max_tokens == 32 for r in a)
    words = len(a[0].messages[-1]["content"].split())
    assert 190 <= words <= 215  # ~260 tokens at 1.3 tokens/word, plus a short preamble


def test_shared_shape_has_identical_system_prefix():
    reqs = make_workload(3, input_tokens=500, output_tokens=8, shape="shared")
    systems = {r.messages[0]["content"] for r in reqs}
    assert len(systems) == 1 and reqs[0].messages[0]["role"] == "system"
    assert len({r.messages[-1]["content"] for r in reqs}) == 3  # tails differ
    assert all(len(r.messages) == 1 for r in make_workload(3, 500, 8, shape="unique"))


# ---------------------------------------------------------------- one request
async def test_send_measures_ttft_itl_tpot():
    srv = FakeServer(prefill_s=0.08, decode_s=0.02)
    req = make_workload(1, 50, output_tokens=6)[0]
    async with client_for(srv) as c:
        r = await send(c, "m", req)
    assert r.ok and r.output_tokens == 6 and r.prompt_tokens is not None
    assert 0.07 <= r.ttft_s <= 0.2
    assert len(r.itl_s) == 5 and all(0.015 <= x <= 0.1 for x in r.itl_s)
    assert 0.015 <= r.tpot_s <= 0.1
    assert r.e2e_s >= r.ttft_s + sum(r.itl_s) * 0.9
    body = srv.bodies[0]
    assert body["stream"] and body["ignore_eos"] and body["stream_options"]["include_usage"]


async def test_send_without_usage_counts_chunks():
    srv = FakeServer(prefill_s=0.0, decode_s=0.0, usage=False)
    async with client_for(srv) as c:
        r = await send(c, "m", make_workload(1, 20, output_tokens=4)[0], ignore_eos=False)
    assert r.ok and r.output_tokens == 4 and "ignore_eos" not in srv.bodies[0]


async def test_http_error_is_recorded_not_raised():
    srv = FakeServer(fail_every=1)
    async with client_for(srv) as c:
        r = await send(c, "m", make_workload(1, 20, 4)[0])
    assert not r.ok and "503" in r.error


# ---------------------------------------------------------------- load generation
async def test_concurrency_is_enforced_and_load_raises_latency():
    srv = FakeServer(prefill_s=0.03, decode_s=0.005, slots=2)  # saturates above 2 users
    work = make_workload(12, 50, output_tokens=5)
    async with client_for(srv) as c:
        one, _ = await run_point(c, "m", work[:4], concurrency=1)
        srv.peak_in_flight = 0
        six, results = await run_point(c, "m", work, concurrency=6)
    assert srv.peak_in_flight == 6 and len(results) == 12 and six.failed == 0
    assert six.ttft_ms["p50"] > one.ttft_ms["p50"]  # queueing shows up as TTFT
    assert six.request_throughput > one.request_throughput  # but more work gets done


async def test_failures_are_counted_and_excluded_from_latency():
    srv = FakeServer(prefill_s=0.0, decode_s=0.0, fail_every=3)
    async with client_for(srv) as c:
        s, _ = await run_point(c, "m", make_workload(9, 20, 4), concurrency=3)
    assert s.failed == 3 and s.requests == 9 and s.slo_attainment == pytest.approx(6 / 9, 0.01)


async def test_server_metrics_are_sampled_during_the_run():
    srv = FakeServer(prefill_s=0.05, decode_s=0.01)
    async with client_for(srv) as c:
        s, _ = await run_point(c, "m", make_workload(8, 40, 10), concurrency=4,
                               metrics_url="http://fake/metrics",
                               metrics_interval=0.02)  # fmt: skip
    assert s.server["peak_running"] >= 2
    assert s.server["prefix_cache_hit_rate"] == pytest.approx(0.5)


# ---------------------------------------------------------------- statistics
def test_percentile_interpolates():
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([10], 99) == 10 and percentile([], 50) is None
    assert percentile(list(range(101)), 90) == 90


def test_summary_throughput_and_goodput():
    rs = [
        RequestResult(id=0, ok=True, ttft_s=0.5, e2e_s=1.5, output_tokens=11, prompt_tokens=100),
        RequestResult(id=1, ok=True, ttft_s=3.0, e2e_s=4.0, output_tokens=11, prompt_tokens=100),
        RequestResult(id=2, ok=False, error="x"),
    ]
    s = summarize(rs, concurrency=2, duration_s=4.0, slo=SLO(ttft_s=2.0, tpot_s=0.2))
    assert s.output_throughput == 5.5 and s.total_throughput == 55.5
    assert s.goodput_rps == 0.25 and s.slo_attainment == pytest.approx(1 / 3, 0.01)
    assert s.tpot_ms["p50"] == 100.0  # (1.5-0.5)/10 and (4-3)/10


def test_prometheus_parsing_sums_labels_and_handles_counter_suffix():
    text = (
        "# TYPE vllm:num_requests_running gauge\n"
        'vllm:num_requests_running{model_name="a"} 2\n'
        'vllm:num_requests_running{model_name="b"} 3\n'
        "# TYPE vllm:prefix_cache_hits counter\n"
        'vllm:prefix_cache_hits_total{model_name="a"} 40\n'
        'vllm:prefix_cache_hits_created{model_name="a"} 1.7e9\n'
        "# TYPE other_metric gauge\nother_metric 1\n"
    )
    assert parse(text) == {"running": 5.0, "prefix_cache_hits": 40.0}


def test_markdown_table():
    p = {"concurrency": 4, "request_throughput": 1.2, "output_throughput": 150.0,
         "ttft_ms": {"p50": 80.0, "p99": 200.0}, "tpot_ms": {"p50": 20.0, "p99": 30.0},
         "itl_ms": {"p99": 35.0}, "goodput_rps": 1.1, "failed": 0}  # fmt: skip
    t = table([p])
    assert t.splitlines()[2] == "| 4 | 1.2 | 150.0 | 80.0 / 200.0 | 20.0 / 30.0 | 35.0 | 1.1 | 0 |"


# ---------------------------------------------------------------- CLI end to end + report
async def test_cli_sweep_and_report_end_to_end(tmp_path, monkeypatch, capsys):
    """Run the real CLI sweep against the fake server, then build the report."""
    import argparse
    import json
    import sys

    import httpx

    from serving.bench import __main__ as cli

    srv = FakeServer(prefill_s=0.01, decode_s=0.002)
    real_client = httpx.AsyncClient

    def fake_client(**kw):  # route the CLI's client to the fake server
        kw.pop("limits", None)
        return real_client(transport=srv.transport(), **kw)

    monkeypatch.setattr(cli.httpx, "AsyncClient", fake_client)
    runs = []
    for shape, label in [("shared", "Prefix caching ON"), ("shared", "Prefix caching OFF")]:
        ns = argparse.Namespace(
            base_url="http://fake/v1", metrics_url="http://fake/metrics", model="m",
            concurrency="1,3", requests_per_user=2, input_tokens=100, output_tokens=5,
            shape=shape, slo_ttft=2.0, slo_tpot=0.2, timeout=30, no_ignore_eos=False,
            label=label, engine="fake 1.0",
        )  # fmt: skip
        res = await cli.sweep(ns)
        path = tmp_path / f"{label}.json"
        path.write_text(json.dumps(res))
        runs.append(path)
        assert [p["concurrency"] for p in res["points"]] == [1, 3]
        assert res["engine"] == "fake 1.0" and res["points"][1]["failed"] == 0
    assert srv.seen == 2 * (1 + 2 + 6)  # warm-up + 1x2 + 3x2 requests per run

    sys.path.insert(0, "scripts")
    import report

    monkeypatch.setattr(sys, "argv", ["report", *map(str, runs)])
    report.main()
    out = capsys.readouterr().out
    assert "### Prefix caching on a shared system prompt" in out
    assert "| Prefix caching ON |" in out and "fake 1.0" in out
