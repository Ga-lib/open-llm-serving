### Prefix caching OFF

`Qwen/Qwen3-0.6B` · shared prompts · ~1024 input / 32 output tokens · vLLM 0.34.0 (CPU) · 2026-12-03T18:46:36+00:00

| Users | Req/s | Output tok/s | TTFT p50 / p99 (ms) | TPOT p50 / p99 (ms) | ITL p99 (ms) | Goodput (req/s) | Failed |
|---|---|---|---|---|---|---|---|
| 4 | 0.37 | 11.8 | 6166.9 / 8245.7 | 148.0 / 280.0 | 2104.6 | 0.0 | 0 |

### Prefix caching ON

`Qwen/Qwen3-0.6B` · shared prompts · ~1024 input / 32 output tokens · vLLM 0.34.0 (CPU) · 2026-12-03T18:44:44+00:00

| Users | Req/s | Output tok/s | TTFT p50 / p99 (ms) | TPOT p50 / p99 (ms) | ITL p99 (ms) | Goodput (req/s) | Failed |
|---|---|---|---|---|---|---|---|
| 4 | 0.817 | 26.1 | 2284.6 / 3777.0 | 68.7 / 122.3 | 160.2 | 0.136 | 0 |

### Concurrency sweep (CPU, vLLM 0.34.0)

`Qwen/Qwen3-0.6B` · unique prompts · ~256 input / 64 output tokens · vLLM 0.34.0 (CPU) · 2026-12-03T18:44:26+00:00

| Users | Req/s | Output tok/s | TTFT p50 / p99 (ms) | TPOT p50 / p99 (ms) | ITL p99 (ms) | Goodput (req/s) | Failed |
|---|---|---|---|---|---|---|---|
| 1 | 0.316 | 20.2 | 531.0 / 584.0 | 41.7 / 42.4 | 131.8 | 0.316 | 0 |
| 2 | 0.506 | 32.4 | 720.5 / 955.3 | 50.6 / 54.0 | 148.3 | 0.506 | 0 |
| 4 | 0.733 | 46.9 | 1836.8 / 1841.3 | 57.6 / 78.6 | 148.3 | 0.733 | 0 |
| 8 | 0.909 | 58.2 | 3648.2 / 3795.2 | 81.0 / 131.1 | 160.8 | 0.114 | 0 |

### Prefix caching on a shared system prompt

| Run | TTFT p50 (ms) | TTFT p99 (ms) | Output tok/s | Prefix-cache hit rate |
|---|---|---|---|---|
| Prefix caching OFF | 6166.9 | 8245.7 | 11.8 | — |
| Prefix caching ON | 2284.6 | 3777.0 | 26.1 | 0.698 |

