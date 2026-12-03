"""An in-process fake of an OpenAI-compatible streaming server with known timings.

Each request waits `prefill_s` (+ a queueing penalty when more than `slots` requests
are in flight, like a saturated batch), then streams one token every `decode_s`.
Because the timings are known, tests can check that the harness MEASURES them.
"""

from __future__ import annotations

import asyncio
import json

import httpx


class FakeServer:
    def __init__(self, prefill_s=0.05, decode_s=0.01, slots=1000, fail_every=0, usage=True):
        self.prefill_s, self.decode_s, self.slots = prefill_s, decode_s, slots
        self.fail_every, self.usage = fail_every, usage
        self.in_flight = 0
        self.peak_in_flight = 0
        self.seen = 0
        self.bodies: list[dict] = []
        self.prefix_queries = 0.0
        self.prefix_hits = 0.0

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handle)

    async def handle(self, request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/metrics"):
            return httpx.Response(200, text=self.metrics())
        body = json.loads(request.content)
        self.bodies.append(body)
        self.seen += 1
        if self.fail_every and self.seen % self.fail_every == 0:
            return httpx.Response(503, json={"error": "overloaded"})
        return httpx.Response(200, content=self.stream(body),
                              headers={"content-type": "text/event-stream"})  # fmt: skip

    async def stream(self, body: dict):
        self.in_flight += 1
        self.peak_in_flight = max(self.peak_in_flight, self.in_flight)
        try:
            queued = max(0, self.in_flight - self.slots)
            await asyncio.sleep(self.prefill_s * (1 + queued))
            n = body["max_tokens"]
            prompt_tokens = sum(len(m["content"].split()) for m in body["messages"])
            self.prefix_queries += prompt_tokens
            self.prefix_hits += prompt_tokens * 0.5
            for i in range(n):
                if i:
                    await asyncio.sleep(self.decode_s)
                chunk = {"choices": [{"index": 0, "delta": {"content": f"t{i} "}}]}
                yield f"data: {json.dumps(chunk)}\n\n".encode()
            if self.usage:
                tail = {"choices": [], "usage": {"prompt_tokens": prompt_tokens,
                                                 "completion_tokens": n}}  # fmt: skip
                yield f"data: {json.dumps(tail)}\n\n".encode()
            yield b"data: [DONE]\n\n"
        finally:
            self.in_flight -= 1

    def metrics(self) -> str:
        return (
            "# HELP vllm:num_requests_running Running requests.\n"
            "# TYPE vllm:num_requests_running gauge\n"
            f'vllm:num_requests_running{{model_name="m"}} {self.in_flight}\n'
            "# HELP vllm:kv_cache_usage_perc KV cache usage.\n"
            "# TYPE vllm:kv_cache_usage_perc gauge\n"
            f'vllm:kv_cache_usage_perc{{model_name="m"}} {min(1.0, self.in_flight / 10)}\n'
            "# HELP vllm:prefix_cache_queries Prefix cache queries.\n"
            "# TYPE vllm:prefix_cache_queries counter\n"
            f'vllm:prefix_cache_queries_total{{model_name="m"}} {self.prefix_queries}\n'
            "# HELP vllm:prefix_cache_hits Prefix cache hits.\n"
            "# TYPE vllm:prefix_cache_hits counter\n"
            f'vllm:prefix_cache_hits_total{{model_name="m"}} {self.prefix_hits}\n'
        )


def client_for(server: FakeServer) -> httpx.AsyncClient:
    return httpx.AsyncClient(base_url="http://fake/v1", transport=server.transport())
