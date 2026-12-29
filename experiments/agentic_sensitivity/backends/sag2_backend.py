"""SAG2 as one of the interchangeable retrieval backends.

This is the native SAG2 path (`sag2.search_sag2`), including the agent's relation
state in the JEV context. The only difference from `--mode agentic` is that the
backend is selected by name instead of `--agentic-search`.
"""

from __future__ import annotations

import time

from sag2 import search_sag2

from ..types import RetrievalOutcome
from .base import BaseBackend


class Sag2Backend(BaseBackend):
    name = "sag2"
    display_name = "SAG2"

    def __init__(self, view, index, jev, retrieval: dict) -> None:
        super().__init__(view)
        self.index = index
        self.jev = jev
        self.retrieval = retrieval
        self.last_steps = 0

    def tool_description(self, return_k: int) -> str:
        rounds = self.retrieval.get("max_hops", 2)
        return (
            f"Search the unmodified corpus with SAG2 ({rounds} expansion rounds), "
            f"returning up to {return_k} raw passages. "
        )

    async def search(self, query: str, limit: int, context: dict | None = None) -> RetrievalOutcome:
        started = time.perf_counter()
        retrieval = self.retrieval
        found = await search_sag2(
            self.index,
            self.jev,
            query,
            candidate_k=int(retrieval["candidate_k"]),
            seed_k=int(retrieval["seed_k"]),
            max_hops=int(retrieval["max_hops"]),
            expansion_term_limit=int(retrieval["expansion_term_limit"]),
            hop2_incoming_cap=int(retrieval.get("hop2_incoming_cap", 20)),
            context=context,
            payload_style=retrieval.get("jev_payload_style", "inline"),
            instruction_style=retrieval.get("jev_instruction_style", "numbered"),
            criterion=retrieval.get("jev_criterion", "necessity"),
        )
        usage = dict(found.get("jev_usage") or {})
        usage.setdefault("requests", 0)
        usage.setdefault("input_tokens", 0)
        usage.setdefault("output_tokens", 0)
        usage.setdefault("provider_cost_usd", None)
        self.record_usage(usage)
        return RetrievalOutcome(
            candidates=found["candidates"][:limit],
            usage=usage,
            elapsed_ms=round((time.perf_counter() - started) * 1000),
            trace=found.get("trace") or [],
            algorithm="SAG2",
        )
