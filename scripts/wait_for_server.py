"""Block until an OpenAI-compatible server is ready, or fail after a timeout.

vLLM reports /health as soon as the HTTP server is up, before the model may be fully
usable, so we also require /v1/models to list the model.

Usage: python scripts/wait_for_server.py http://localhost:8000 Qwen/Qwen3-0.6B [timeout_s] [pid]
With a pid, give up as soon as that process exits instead of waiting for the timeout.
"""

import os
import sys
import time

import httpx


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    # a zombie (exited, not yet reaped) still answers kill(0); check its state
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().split(")")[-1].split()[0] != "Z"
    except OSError:
        return True


def main() -> None:
    base, model = sys.argv[1].rstrip("/"), sys.argv[2]
    deadline = time.monotonic() + float(sys.argv[3] if len(sys.argv) > 3 else 900)
    pid = int(sys.argv[4]) if len(sys.argv) > 4 else None
    while time.monotonic() < deadline:
        if pid is not None and not _alive(pid):
            sys.exit(f"server process {pid} exited during startup")
        try:
            if httpx.get(f"{base}/health", timeout=5).status_code == 200:
                models = httpx.get(f"{base}/v1/models", timeout=5).json()
                if any(m["id"] == model for m in models.get("data", [])):
                    print(f"ready: {model}")
                    return
        except httpx.HTTPError:
            pass
        time.sleep(5)
    sys.exit(f"server at {base} not ready after timeout")


if __name__ == "__main__":
    main()
