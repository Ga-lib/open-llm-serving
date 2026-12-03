"""One streamed chat-completion request, timed token by token.

Definitions (the same ones vLLM's own benchmark uses):

    send ──────────► first token ─► token ─► token ─► ... ─► last token
         └── TTFT ──┘           └ITL┘   └ITL┘
         └─────────────────── end-to-end latency ────────────────────┘

  TTFT  time to first token: queueing + prefill (reading the whole prompt). What a user
        feels as "is it doing anything?". Grows with prompt length and server load.
  ITL   inter-token latency: the gap between consecutive streamed chunks. Set by the
        decode step; grows as more requests share each step (batching).
  TPOT  time per output token after the first: (e2e - TTFT) / (output_tokens - 1).
        The average of ITL per token; what makes streaming text feel fast or slow.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

import httpx

from serving.bench.workload import Request


@dataclass
class RequestResult:
    id: int
    ok: bool
    ttft_s: float | None = None
    e2e_s: float | None = None
    itl_s: list[float] = field(default_factory=list)
    prompt_tokens: int | None = None
    output_tokens: int = 0
    error: str | None = None

    @property
    def tpot_s(self) -> float | None:
        if not self.ok or self.ttft_s is None or self.output_tokens < 2:
            return None
        return (self.e2e_s - self.ttft_s) / (self.output_tokens - 1)


def _sse_events(line: str):
    """Yield the JSON payload of one Server-Sent Events line, if any."""
    if not line.startswith("data:"):
        return None
    data = line[5:].strip()
    if not data or data == "[DONE]":
        return None
    return json.loads(data)


async def send(
    client: httpx.AsyncClient,
    model: str,
    req: Request,
    ignore_eos: bool = True,
    clock=time.perf_counter,
) -> RequestResult:
    body = {
        "model": model,
        "messages": req.messages,
        "max_tokens": req.max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},  # exact token counts in the last chunk
    }
    if ignore_eos:
        # vLLM extension: keep generating to max_tokens, so every request produces the
        # same output length and runs are comparable. Other servers ignore unknown keys.
        body["ignore_eos"] = True

    res = RequestResult(id=req.id, ok=False)
    start = clock()
    last = None
    chunks = 0
    try:
        async with client.stream("POST", "/chat/completions", json=body) as r:
            if r.status_code != 200:
                res.error = f"HTTP {r.status_code}: {(await r.aread())[:200]!r}"
                return res
            async for line in r.aiter_lines():
                ev = _sse_events(line)
                if ev is None:
                    continue
                if usage := ev.get("usage"):
                    res.prompt_tokens = usage.get("prompt_tokens")
                    res.output_tokens = usage.get("completion_tokens") or res.output_tokens
                choices = ev.get("choices") or []
                delta = choices[0].get("delta", {}) if choices else {}
                text = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
                if not text:
                    continue
                now = clock()
                if last is None:
                    res.ttft_s = now - start
                else:
                    res.itl_s.append(now - last)
                last = now
                chunks += 1
    except (httpx.HTTPError, json.JSONDecodeError) as e:
        res.error = f"{type(e).__name__}: {e}"[:300]
        return res

    res.e2e_s = clock() - start
    res.output_tokens = res.output_tokens or chunks  # fall back if the server sent no usage
    res.ok = res.ttft_s is not None
    if not res.ok:
        res.error = "no tokens received"
    return res
