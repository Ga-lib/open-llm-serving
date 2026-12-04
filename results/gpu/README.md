### Qwen3-4B AWQ 4-bit, 1x T4

`Qwen/Qwen3-4B-AWQ` · unique prompts · ~512 input / 128 output tokens · vLLM 0.32.0 (GPU, T4) · 2026-12-04T20:03:52+00:00

| Users | Req/s | Output tok/s | TTFT p50 / p99 (ms) | TPOT p50 / p99 (ms) | ITL p99 (ms) | Goodput (req/s) | Failed |
|---|---|---|---|---|---|---|---|
| 1 | 0.396 | 50.7 | 260.7 / 264.4 | 17.7 / 17.8 | 28.4 | 0.396 | 0 |
| 4 | 0.985 | 126.1 | 984.8 / 994.1 | 24.3 / 29.9 | 35.7 | 0.985 | 0 |
| 16 | 1.564 | 200.2 | 2429.6 / 4093.7 | 60.5 / 78.8 | 736.3 | 0.521 | 0 |
| 32 | 1.817 | 232.6 | 3408.7 / 7641.6 | 109.7 / 133.4 | 1150.0 | 0.284 | 0 |
| 64 | 1.923 | 246.1 | 3697.9 / 16439.2 | 228.7 / 253.3 | 1231.7 | 0.0 | 0 |

### Qwen3-4B fp16, 1x T4

`Qwen/Qwen3-4B` · unique prompts · ~512 input / 128 output tokens · vLLM 0.32.0 (GPU, T4) · 2026-12-04T19:57:22+00:00

| Users | Req/s | Output tok/s | TTFT p50 / p99 (ms) | TPOT p50 / p99 (ms) | ITL p99 (ms) | Goodput (req/s) | Failed |
|---|---|---|---|---|---|---|---|
| 1 | 0.19 | 24.3 | 239.9 / 243.6 | 39.4 / 40.5 | 53.3 | 0.19 | 0 |
| 4 | 0.585 | 74.9 | 937.3 / 956.9 | 46.5 / 51.9 | 55.3 | 0.585 | 0 |
| 16 | 1.194 | 152.9 | 2430.0 / 3708.8 | 85.3 / 103.4 | 724.4 | 0.398 | 0 |
| 32 | 1.509 | 193.2 | 3293.3 / 7691.3 | 138.4 / 162.4 | 1107.4 | 0.236 | 0 |
| 64 | 1.61 | 206.1 | 4788.8 / 16107.9 | 250.2 / 360.8 | 1216.5 | 0.0 | 0 |

### Qwen3-4B fp16, 2x T4 (tensor parallel)

`Qwen/Qwen3-4B` · unique prompts · ~512 input / 128 output tokens · vLLM 0.32.0 (GPU, T4) · 2026-12-04T20:09:16+00:00

| Users | Req/s | Output tok/s | TTFT p50 / p99 (ms) | TPOT p50 / p99 (ms) | ITL p99 (ms) | Goodput (req/s) | Failed |
|---|---|---|---|---|---|---|---|
| 1 | 0.339 | 43.4 | 170.6 / 179.3 | 21.6 / 21.7 | 53.8 | 0.339 | 0 |
| 4 | 1.026 | 131.4 | 603.9 / 641.3 | 25.8 / 29.1 | 57.4 | 1.026 | 0 |
| 16 | 2.076 | 265.7 | 1311.6 / 2206.3 | 50.0 / 58.5 | 343.7 | 1.773 | 0 |
| 32 | 2.64 | 338.0 | 1853.2 / 4619.1 | 79.4 / 91.4 | 640.9 | 1.76 | 0 |
| 64 | 3.109 | 397.9 | 2121.9 / 8745.0 | 141.5 / 155.0 | 704.4 | 0.599 | 0 |

### Prefix caching OFF

`Qwen/Qwen3-4B` · shared prompts · ~2048 input / 64 output tokens · vLLM 0.32.0 (GPU, T4) · 2026-12-04T20:14:52+00:00

| Users | Req/s | Output tok/s | TTFT p50 / p99 (ms) | TPOT p50 / p99 (ms) | ITL p99 (ms) | Goodput (req/s) | Failed |
|---|---|---|---|---|---|---|---|
| 8 | 0.418 | 26.8 | 5149.5 / 12765.1 | 217.7 / 280.9 | 1944.7 | 0.0 | 0 |

### Prefix caching ON

`Qwen/Qwen3-4B` · shared prompts · ~2048 input / 64 output tokens · vLLM 0.32.0 (GPU, T4) · 2026-12-04T20:11:33+00:00

| Users | Req/s | Output tok/s | TTFT p50 / p99 (ms) | TPOT p50 / p99 (ms) | ITL p99 (ms) | Goodput (req/s) | Failed |
|---|---|---|---|---|---|---|---|
| 8 | 0.785 | 50.2 | 3324.7 / 5247.8 | 106.0 / 149.1 | 1094.6 | 0.098 | 0 |

### Prefix caching on a shared system prompt

| Run | TTFT p50 (ms) | TTFT p99 (ms) | Output tok/s | Prefix-cache hit rate |
|---|---|---|---|---|
| Prefix caching OFF | 5149.5 | 12765.1 | 26.8 | — |
| Prefix caching ON | 3324.7 | 5247.8 | 50.2 | 0.769 |

