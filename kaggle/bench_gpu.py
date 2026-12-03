"""GPU benchmark run on Kaggle (2x NVIDIA T4, 16 GB each). Pushed and collected by
.github/workflows/bench-gpu.yml; can also be pasted into a Kaggle notebook by hand.

Experiments (each one is a fresh vLLM server, then a llm-bench sweep):
  fp16_tp1     Qwen3-4B fp16 on one GPU: the baseline concurrency sweep
  awq_tp1      the same model 4-bit AWQ: less memory per weight, more room for KV cache
  fp16_tp2     fp16 split across both GPUs with tensor parallelism
  prefix_on    agent-style shared system prompt, prefix caching on (vLLM default)
  prefix_off   the same workload with prefix caching disabled

T4s are Turing (compute capability 7.5): no bfloat16, so models run in float16.
A failing experiment is recorded and the run continues with the next one.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

VLLM_VERSION = "0.32.0"
HARNESS = "git+https://github.com/Ga-lib/open-llm-serving"
OUT = Path(os.environ.get("BENCH_OUT", "/kaggle/working/results"))
BASE = ["--dtype", "half", "--max-model-len", "4096", "--gpu-memory-utilization", "0.90"]

SWEEP = {"concurrency": "1,4,16,32,64", "requests_per_user": 3,
         "input_tokens": 512, "output_tokens": 128, "shape": "unique"}  # fmt: skip
PREFIX = {"concurrency": "8", "requests_per_user": 4,
          "input_tokens": 2048, "output_tokens": 64, "shape": "shared"}  # fmt: skip

EXPERIMENTS = [
    {"name": "fp16_tp1", "label": "Qwen3-4B fp16, 1x T4", "model": "Qwen/Qwen3-4B",
     "args": BASE, "bench": SWEEP},
    {"name": "awq_tp1", "label": "Qwen3-4B AWQ 4-bit, 1x T4", "model": "Qwen/Qwen3-4B-AWQ",
     "args": BASE, "bench": SWEEP},
    {"name": "fp16_tp2", "label": "Qwen3-4B fp16, 2x T4 (tensor parallel)",
     "model": "Qwen/Qwen3-4B", "args": [*BASE, "--tensor-parallel-size", "2"], "bench": SWEEP},
    {"name": "prefix_on", "label": "Prefix caching ON", "model": "Qwen/Qwen3-4B",
     "args": BASE, "bench": PREFIX},
    {"name": "prefix_off", "label": "Prefix caching OFF", "model": "Qwen/Qwen3-4B",
     "args": [*BASE, "--no-enable-prefix-caching"], "bench": PREFIX},
]  # fmt: skip


def serve_cmd(exp: dict) -> list[str]:
    return ["vllm", "serve", exp["model"], "--port", "8000", *exp["args"]]


def bench_cmd(exp: dict, out: Path) -> list[str]:
    b = exp["bench"]
    return [
        "llm-bench", "--model", exp["model"], "--metrics-url", "http://localhost:8000/metrics",
        "--concurrency", b["concurrency"], "--requests-per-user", str(b["requests_per_user"]),
        "--input-tokens", str(b["input_tokens"]), "--output-tokens", str(b["output_tokens"]),
        "--shape", b["shape"], "--label", exp["label"],
        "--engine", f"vLLM {VLLM_VERSION} (GPU, T4)", "--out", str(out),
    ]  # fmt: skip


def sh(cmd: str) -> None:
    print(f"$ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True)


def wait_ready(model: str, proc: subprocess.Popen, timeout: float = 1500) -> bool:
    import httpx

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return False  # server exited (e.g. out of memory)
        try:
            ids = [m["id"] for m in httpx.get("http://localhost:8000/v1/models").json()["data"]]
            if model in ids:
                return True
        except Exception:
            pass
        time.sleep(5)
    return False


def run(exp: dict) -> dict:
    log = OUT / f"{exp['name']}.vllm.log"
    with log.open("w") as f:
        proc = subprocess.Popen(serve_cmd(exp), stdout=f, stderr=subprocess.STDOUT)
    started = time.monotonic()
    try:
        if not wait_ready(exp["model"], proc):
            tail = log.read_text()[-2000:]
            return {"name": exp["name"], "ok": False, "error": "server did not start",
                    "log_tail": tail}  # fmt: skip
        ready_s = round(time.monotonic() - started, 1)
        subprocess.run(bench_cmd(exp, OUT / f"{exp['name']}.json"), check=True)
        return {"name": exp["name"], "ok": True, "startup_s": ready_s}
    except subprocess.CalledProcessError as e:
        return {"name": exp["name"], "ok": False, "error": str(e)}
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()
        time.sleep(10)  # let the GPU memory free before the next server


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    sh(f"pip install -q vllm=={VLLM_VERSION} {HARNESS}")
    sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv "
       f"| tee {OUT}/gpu.csv")  # fmt: skip
    only = set(filter(None, os.environ.get("EXPERIMENTS", "").split(",")))
    status = [run(e) for e in EXPERIMENTS if not only or e["name"] in only]
    (OUT / "status.json").write_text(json.dumps(status, indent=2))
    print(json.dumps(status, indent=2))
    if not any(s["ok"] for s in status):
        sys.exit("every experiment failed")


if __name__ == "__main__":
    main()
