"""Synthetic, reproducible workloads.

Benchmarks need prompts whose LENGTH is controlled (latency depends on input and output
length far more than on content) and reproducible (same seed -> same prompts, so two
runs differ only in the server configuration).

Two shapes:
  unique  - every prompt is different: no reuse for a prefix cache to find
  shared  - every prompt starts with the same long "system prompt", like the workers of
            an agent, and only the tail differs: the case prefix caching is built for
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Literal

# A neutral vocabulary; ~1.3 tokens per word for typical BPE tokenizers.
_WORDS = (
    "worker employer wage leave notice section clause policy factory shop overtime hours "
    "holiday maternity benefit gratuity probation contract record inspector safety health "
    "welfare register payment month year day week rate period service retirement compensation"
).split()
TOKENS_PER_WORD = 1.3

Shape = Literal["unique", "shared"]


@dataclass(frozen=True)
class Request:
    id: int
    messages: list[dict]
    max_tokens: int


def _words(rng: random.Random, n_tokens: int) -> str:
    n = max(1, round(n_tokens / TOKENS_PER_WORD))
    return " ".join(rng.choice(_WORDS) for _ in range(n))


def make_workload(
    n: int,
    input_tokens: int,
    output_tokens: int,
    shape: Shape = "unique",
    shared_fraction: float = 0.8,
    seed: int = 0,
) -> list[Request]:
    """`n` chat requests of ~`input_tokens` prompt tokens each.

    With shape="shared", `shared_fraction` of every prompt is an identical system message.
    """
    rng = random.Random(seed)
    prefix_tokens = int(input_tokens * shared_fraction) if shape == "shared" else 0
    system = (
        "You audit HR policy clauses. Reference material: " + _words(rng, prefix_tokens)
        if prefix_tokens
        else None
    )
    reqs = []
    for i in range(n):
        tail = _words(rng, input_tokens - prefix_tokens)
        msgs = [{"role": "system", "content": system}] if system else []
        msgs.append({"role": "user", "content": f"Request {i}: summarise this text. {tail}"})
        reqs.append(Request(id=i, messages=msgs, max_tokens=output_tokens))
    return reqs
