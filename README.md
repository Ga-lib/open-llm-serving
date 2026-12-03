# open-llm-serving

Serving an open-weight LLM with **vLLM** and measuring it properly: time to first token (TTFT), inter-token latency (ITL), throughput and goodput under load, with Prometheus and Grafana monitoring.

> 🚧 Work in progress. Architecture, setup and benchmark results will be added as milestones land.

## Plan
- **Load-testing harness.** It works against any OpenAI-compatible server and measures TTFT, ITL, time per output token and end-to-end latency per request, plus throughput and goodput across a sweep of concurrency levels.
- **Reproducible benchmarks.**
  - CPU: vLLM's official CPU build on GitHub Actions.
  - GPU: 2× NVIDIA T4 on Kaggle, driven from CI.
- **Experiments.** Concurrency scaling, prefix caching (an agent's shared system prompt), fp16 vs 4-bit AWQ, and 1 vs 2 GPUs.
- **Deployment.** Docker Compose with vLLM, Prometheus and a ready-made Grafana dashboard.
- **End to end.** The [labour-compliance-auditor](https://github.com/Ga-lib/labour-compliance-auditor) agent running on the self-hosted model.

## License
MIT
