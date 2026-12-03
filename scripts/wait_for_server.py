"""Block until an OpenAI-compatible server is ready, or fail after a timeout.

vLLM reports /health as soon as the HTTP server is up, before the model may be fully
usable, so we also require /v1/models to list the model.

Usage: python scripts/wait_for_server.py http://localhost:8000 Qwen/Qwen3-0.6B [timeout_s]
"""

import sys
import time

import httpx


def main() -> None:
    base, model = sys.argv[1].rstrip("/"), sys.argv[2]
    deadline = time.monotonic() + float(sys.argv[3] if len(sys.argv) > 3 else 900)
    while time.monotonic() < deadline:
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
