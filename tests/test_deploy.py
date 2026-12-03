"""Monitoring as code: the committed dashboard is current and only queries real metrics."""

import json
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build_dashboard  # noqa: E402

# Metric names documented by vLLM (docs.vllm.ai, design/metrics). Counters are exposed
# with a _total suffix; histograms are queried through their _bucket series.
VLLM_METRICS = {
    "vllm:time_to_first_token_seconds_bucket",
    "vllm:inter_token_latency_seconds_bucket",
    "vllm:e2e_request_latency_seconds_bucket",
    "vllm:request_queue_time_seconds_bucket",
    "vllm:prompt_tokens_total",
    "vllm:generation_tokens_total",
    "vllm:num_requests_running",
    "vllm:num_requests_waiting",
    "vllm:kv_cache_usage_perc",
    "vllm:prefix_cache_hits_total",
    "vllm:prefix_cache_queries_total",
}


def test_committed_dashboard_matches_generator():
    committed = json.loads((ROOT / "deploy/grafana/dashboards/vllm.json").read_text())
    assert committed == build_dashboard.build(), "re-run scripts/build_dashboard.py"


def test_every_query_uses_documented_metrics():
    used = set()
    for p in build_dashboard.build()["panels"]:
        for t in p["targets"]:
            used |= set(re.findall(r"vllm:[a-z0-9_]+", t["expr"]))
    assert used and used <= VLLM_METRICS, used - VLLM_METRICS


def test_panels_do_not_overlap_and_ids_unique():
    panels = build_dashboard.build()["panels"]
    assert len({p["id"] for p in panels}) == len(panels)
    cells = {(p["gridPos"]["x"], p["gridPos"]["y"]) for p in panels}
    assert len(cells) == len(panels)


def test_compose_wiring():
    c = yaml.safe_load((ROOT / "deploy/docker-compose.yml").read_text())
    s = c["services"]
    assert s["vllm"]["image"].split(":")[1].startswith("v")  # pinned, not :latest
    assert s["bench"]["profiles"] == ["bench"]  # never starts with a plain `up`
    prom = yaml.safe_load((ROOT / "deploy/prometheus/prometheus.yml").read_text())
    assert prom["scrape_configs"][0]["static_configs"][0]["targets"] == ["vllm:8000"]
    ds = yaml.safe_load(
        (ROOT / "deploy/grafana/provisioning/datasources/prometheus.yml").read_text()
    )
    assert ds["datasources"][0]["uid"] == build_dashboard.DS["uid"]


# ---------------------------------------------------------------- Kaggle GPU runner
def _kaggle():
    sys.path.insert(0, str(ROOT / "kaggle"))
    import bench_gpu

    return bench_gpu


def test_kaggle_metadata_slug_matches_title():
    meta = json.loads((ROOT / "kaggle/kernel-metadata.json").read_text())
    slug = re.sub(r"[^a-z0-9]+", "-", meta["title"].lower()).strip("-")
    assert meta["id"].split("/")[1] == slug  # Kaggle derives the slug from the title
    assert meta["enable_gpu"] and meta["enable_internet"] and meta["is_private"]
    assert meta["code_file"] == "bench_gpu.py"


def test_kaggle_experiments_build_valid_commands(tmp_path):
    k = _kaggle()
    names = [e["name"] for e in k.EXPERIMENTS]
    assert len(names) == len(set(names))
    for e in k.EXPERIMENTS:
        serve = k.serve_cmd(e)
        assert serve[:3] == ["vllm", "serve", e["model"]]
        assert serve[serve.index("--dtype") + 1] == "half"  # T4: no bfloat16
        bench = k.bench_cmd(e, tmp_path / "x.json")
        assert bench[0] == "llm-bench" and bench[bench.index("--model") + 1] == e["model"]
    by = {e["name"]: e for e in k.EXPERIMENTS}
    assert "--no-enable-prefix-caching" in k.serve_cmd(by["prefix_off"])
    assert "--no-enable-prefix-caching" not in k.serve_cmd(by["prefix_on"])
    assert by["prefix_on"]["bench"] == by["prefix_off"]["bench"]  # same workload
    assert k.serve_cmd(by["fp16_tp2"])[-2:] == ["--tensor-parallel-size", "2"]


def test_bench_cmd_parses_with_the_real_cli(tmp_path, monkeypatch):
    """The Kaggle script's arguments must be accepted by llm-bench's own parser."""
    from serving.bench import __main__ as cli

    k = _kaggle()
    captured = {}

    def fake_run(coro):
        coro.close()
        captured["ok"] = True
        return {"points": []}

    monkeypatch.setattr(cli.asyncio, "run", fake_run)
    monkeypatch.setattr(sys, "argv", k.bench_cmd(k.EXPERIMENTS[0], tmp_path / "o.json"))
    cli.main()
    assert captured["ok"]
