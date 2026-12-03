#!/usr/bin/env bash
# Start vLLM's OpenAI-compatible server on CPU in the background and wait until ready.
#   scripts/serve_cpu.sh <venv-dir> <model> [extra vllm serve args...]
# Writes the server log to vllm.log and its PID to vllm.pid.
set -euo pipefail
VENV="$1"; MODEL="$2"; shift 2

# Intel OpenMP + tcmalloc, as the vLLM CPU docs recommend, when the wheel ships them.
for lib in libiomp5.so libtcmalloc_minimal.so.4 libtcmalloc.so.4; do
  p=$(find "$VENV" /usr/lib/x86_64-linux-gnu -name "$lib" 2>/dev/null | head -1 || true)
  [ -n "$p" ] && export LD_PRELOAD="$p${LD_PRELOAD:+:$LD_PRELOAD}"
done
echo "LD_PRELOAD=${LD_PRELOAD:-}"

# 4 GiB of KV cache; leave one core for the API server front end.
export VLLM_CPU_KVCACHE_SPACE=${VLLM_CPU_KVCACHE_SPACE:-4}
export VLLM_CPU_OMP_THREADS_BIND=${VLLM_CPU_OMP_THREADS_BIND:-auto}
export VLLM_CPU_NUM_OF_RESERVED_CPU=${VLLM_CPU_NUM_OF_RESERVED_CPU:-1}

"$VENV/bin/vllm" serve "$MODEL" --dtype bfloat16 --max-model-len 2048 --port 8000 "$@" \
  > vllm.log 2>&1 &
echo $! > vllm.pid
if ! uv run python scripts/wait_for_server.py http://localhost:8000 "$MODEL" 900; then
  tail -50 vllm.log; exit 1
fi
