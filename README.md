# open-llm-serving

**Serving an open-weight LLM with vLLM and measuring it properly: time to first token, inter-token latency, throughput and goodput under load, with Prometheus and Grafana monitoring and reproducible benchmarks in CI.**

[![CI](https://github.com/Ga-lib/open-llm-serving/actions/workflows/ci.yml/badge.svg)](https://github.com/Ga-lib/open-llm-serving/actions/workflows/ci.yml)
[![CPU benchmark](https://github.com/Ga-lib/open-llm-serving/actions/workflows/bench-cpu.yml/badge.svg)](https://github.com/Ga-lib/open-llm-serving/actions/workflows/bench-cpu.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)

This is the infrastructure layer under my other two projects: [bd-labour-law-rag](https://github.com/Ga-lib/bd-labour-law-rag) (retrieval) and [labour-compliance-auditor](https://github.com/Ga-lib/labour-compliance-auditor) (an agent). Both call a hosted LLM API. This repo answers what it takes to run the model yourself, and how to tell whether the deployment is good enough.

## Results

vLLM 0.34.0 serving `Qwen/Qwen3-0.6B` (bf16) on a free 4-vCPU GitHub runner (AMD EPYC, AVX-512), benchmarked by the [CPU workflow](.github/workflows/bench-cpu.yml). The raw data is in [`results/cpu/`](results/cpu/).

### Concurrency: where is the knee?

~220 prompt tokens and 64 output tokens per request. SLO: TTFT ≤ 2 s and ≤ 200 ms per output token.

| Concurrent users | Output tok/s | TTFT p50 | TPOT p50 | Requests meeting SLO |
|---|---|---|---|---|
| 1 | 20.2 | 0.53 s | 42 ms | 100% |
| 2 | 32.4 | 0.72 s | 51 ms | 100% |
| 4 | 46.9 | 1.84 s | 58 ms | 100% |
| 8 | **58.2** | **3.65 s** | 81 ms | **13%** |

From 1 to 8 users, throughput rises **2.9×** as vLLM batches more requests into each step, but median TTFT rises **6.9×** as new requests queue behind running ones. Total throughput keeps climbing while goodput falls off a cliff after 4 users. **This deployment's capacity is about 4 concurrent users**, which a throughput-only benchmark would have hidden.

### Prefix caching on an agent-style workload

4 concurrent users. Each prompt (~840 tokens) starts with the same long system prompt, like the parallel workers of my compliance agent.

| | TTFT p50 | TTFT p99 | Output tok/s | ITL p99 | Prefix-cache hit rate |
|---|---|---|---|---|---|
| Caching **off** | 6.17 s | 8.25 s | 11.8 | **2,105 ms** | — |
| Caching **on** | **2.28 s** | **3.78 s** | **26.1** | **160 ms** | 70% |

With caching on, 70% of prompt tokens are served from the KV cache instead of being recomputed: TTFT is **2.7× faster** and throughput **2.2× higher**. The tail matters most. With caching off, p99 inter-token latency reaches **2.1 s**. The likely cause is that each new request's full prefill occupies the engine and stalls token streaming for the requests already decoding. Users would see text freeze mid-sentence.

**Limits of these numbers.** CPU serving is a stand-in for a GPU. Absolute speeds are far lower, but the same mechanisms shape the curves: batching gains, queueing and prefix reuse. Each point is one run of 2–4 requests per user, so treat differences under ~20% as noise. Prompt lengths are generated from a word count and come out ~18% shorter in real tokens than targeted; the tables report the measured counts. A GPU run on 2× T4 is ready to go ([below](#gpu-benchmarks-on-kaggle)).

## Architecture

```mermaid
flowchart LR
    subgraph Client["Load generator (llm-bench)"]
        W["Workload<br/>unique or shared-prefix prompts<br/>fixed lengths, seeded"] --> U["N virtual users<br/>closed loop"]
        U --> T["Per-token timestamps<br/>TTFT · ITL · TPOT · e2e"]
        T --> S["Summary<br/>p50/p90/p99 · tok/s · goodput"]
    end

    subgraph Server["vLLM (OpenAI-compatible)"]
        API["/v1/chat/completions<br/>streaming SSE"] --> SCH["Scheduler<br/>continuous batching"]
        SCH --> KV["Paged KV cache<br/>+ prefix cache"]
        M["/metrics"]
    end

    U -- "stream=true, ignore_eos" --> API
    S -. "samples during run" .-> M

    subgraph Monitoring["docker compose"]
        P["Prometheus<br/>5 s scrape"] --> G["Grafana<br/>dashboard as code"]
    end
    M --> P
```

## What the harness measures

| Metric | Definition | Why it matters |
|---|---|---|
| **TTFT** | Send → first streamed token | Queueing + prefill. What "is it doing anything?" feels like |
| **ITL** | Gap between consecutive streamed chunks | Smoothness of streaming. Spikes when prefill interrupts decoding |
| **TPOT** | (e2e − TTFT) / (output tokens − 1) | Average decode speed per user |
| **Throughput** | Output tokens / wall-clock time, all users | Cost efficiency of the hardware |
| **Goodput** | Requests meeting the SLO / time | Capacity that is actually usable |

It also samples vLLM's Prometheus endpoint during every run (running and waiting requests, KV-cache usage, prefix-cache hits, preemptions), so each number comes with the server-side reason behind it.

## Engineering decisions

**Closed-loop load at fixed concurrency.** N virtual users each send their next request as soon as the last one finishes, so each point answers "what does a user experience when N people use this at once?". It is the clearest way to find the capacity knee.

**Fixed output length.** Requests use vLLM's `ignore_eos`, so every run generates exactly the requested number of tokens. Without it, a model that happens to stop early looks "faster".

**Percentiles and goodput, not averages.** Latency under load has a long tail. The p99 user is the one who gives up, and 58 tok/s of answers that each took 3.6 s to start is not 58 tok/s of usable capacity.

**The harness is tested against a server with known timings.** An in-process fake streams tokens with a set prefill delay and decode interval. The tests check that the harness *measures* those timings, that the concurrency limit holds, and that failures are counted rather than raised.

**Monitoring as code.** The Grafana dashboard is generated from [`scripts/build_dashboard.py`](scripts/build_dashboard.py). A test checks that every PromQL query uses a metric name documented by vLLM, because a typo in a metric name fails silently as "No data".

**Pinned and recorded versions.** Docker images are pinned, and every result file records the engine version. Benchmarks are only comparable on the same version.

## What the CI runs taught

| Symptom | Root cause | Fix |
|---|---|---|
| vLLM install failed with 404 | The CPU wheel's file name differs between releases | Pick the wheel from the release's own asset list, walking back to the newest release that ships one |
| Server died at startup with no clear error, and CI waited 15 minutes anyway | The script preloaded two different tcmalloc builds (system + vLLM's bundled one); readiness polling ignored a dead process | Preload exactly one allocator; stop waiting as soon as the server process exits; print the *first* error from the log |

## Run it

**Benchmark any OpenAI-compatible server**, whether vLLM, SGLang, llama.cpp or a hosted API:

```bash
git clone https://github.com/Ga-lib/open-llm-serving && cd open-llm-serving
uv sync --group dev && uv run pytest          # 20 tests, no GPU or model needed

uv run llm-bench --base-url http://localhost:8000/v1 --metrics-url http://localhost:8000/metrics \
  --model Qwen/Qwen3-0.6B --concurrency 1,2,4,8 --input-tokens 256 --output-tokens 64 \
  --out results/my-run.json
uv run python scripts/report.py results/my-run.json
```

**Serve and monitor on a GPU host** (NVIDIA Container Toolkit required):

```bash
cd deploy
docker compose up -d                              # vLLM + Prometheus + Grafana
open http://localhost:3000                        # dashboard: LLM serving / vLLM serving
docker compose --profile bench run --rm bench     # load test from inside the network
MODEL=Qwen/Qwen3-4B-AWQ docker compose up -d      # swap the model
```

**Serve on CPU** (what CI does): `bash scripts/serve_cpu.sh <venv-with-vllm-cpu> Qwen/Qwen3-0.6B`.

## GPU benchmarks on Kaggle

[`kaggle/bench_gpu.py`](kaggle/bench_gpu.py) runs five experiments on Kaggle's free 2× T4 (16 GB each; Turing GPUs have no bfloat16, so fp16):

| Experiment | Question |
|---|---|
| `fp16_tp1` | Baseline: Qwen3-4B on one T4, 1–64 users |
| `awq_tp1` | Does 4-bit AWQ free enough memory for more concurrent users, and at what speed cost? |
| `fp16_tp2` | Does splitting across two T4s (tensor parallel) pay for its communication overhead? |
| `prefix_on` / `prefix_off` | The prefix-caching result above, on a GPU, with ~2,000-token prompts |

### GPU results (Kaggle, 2× T4, vLLM 0.32.0)

Qwen3-4B, ~512 input / 128 output tokens per request, same SLO as above (TTFT ≤ 2 s, ≤ 200 ms per output token). Full tables: [`results/gpu/README.md`](results/gpu/README.md); raw data in [`results/gpu/`](results/gpu/).

| Setup | 1 user: TPOT p50 | 16 users: output tok/s | 16 users: TTFT p50 | 16 users: requests meeting SLO | Peak output tok/s (64 users) |
|---|---|---|---|---|---|
| fp16, 1× T4 | 39.4 ms | 153 | 2.43 s | 33% | 206 |
| AWQ 4-bit, 1× T4 | **17.7 ms** | 200 | 2.43 s | 33% | 246 |
| fp16, 2× T4 tensor parallel | 21.6 ms | **266** | **1.31 s** | **85%** | **398** |

- **4-bit AWQ is the cheap win on one GPU.** On a memory-bandwidth-bound T4, reading 4-bit weights makes single-user decoding **2.2× faster** (39 → 18 ms per token) and lifts peak throughput 19%. It does not move the capacity knee, though: both single-GPU setups meet the SLO for every request at 4 users and for only a third of them at 16, because prefill of new requests, not decoding, is what queues.
- **Two GPUs pay for their communication.** Tensor parallelism halves time-to-first-token at 16 users and keeps 85% of requests inside the SLO there (vs 33%), with **1.9×** the peak throughput of one fp16 GPU. On PCIe-connected T4s with no NVLink this was not a given.
- **Prefix caching holds up on the GPU.** With ~2,000-token prompts sharing a system prompt, 77% of prompt tokens came from the cache: p99 TTFT fell from **12.8 s to 5.2 s** and throughput rose **1.9×** at 8 users.

Each point is 3 requests per user, so p99 values at low concurrency rest on few samples; the medians and throughput are the robust numbers.

The [GPU workflow](.github/workflows/bench-gpu.yml) pushes it as a private Kaggle kernel through the Kaggle API, waits, and downloads the results into `results/gpu/`. To enable it, add a `KAGGLE_API_TOKEN` repository secret (an API token from a phone-verified Kaggle account; set the `KAGGLE_USERNAME` repository variable if yours differs), then run the workflow from the Actions tab. Each run uses about one hour of Kaggle's 30 free GPU hours per week.

## Project structure

```text
src/serving/
  bench/      client.py (streamed request timing) · runner.py (closed-loop load)
              workload.py (seeded prompts) · stats.py (percentiles, goodput) · __main__.py (CLI)
  metrics/    prom.py (scrape and sample vLLM /metrics)
deploy/       docker-compose.yml · Dockerfile.bench · prometheus/ · grafana/ (provisioning, dashboard)
kaggle/       bench_gpu.py · kernel-metadata.json
scripts/      serve_cpu.sh · wait_for_server.py · report.py · build_dashboard.py
results/cpu/  committed benchmark results
tests/        fake streaming server · harness, statistics, CLI, dashboard and Kaggle-config tests
```

## License

MIT
