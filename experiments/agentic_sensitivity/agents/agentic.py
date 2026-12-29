"""Agentic loop over a swappable retrieval backend.

The loop itself is `agentic_sag2.run_agentic` — the exact code behind the paper's
agentic table. The only change is that the tool call is routed to the backend
passed in `options["backend"]` instead of the hard-coded search engine.
"""

from __future__ import annotations

from typing import Any

from agentic_sag2 import run_agentic


def agent_options(hp, backend, *, return_k: int, rank_k: int) -> dict[str, Any]:
    retrieval = hp.section("retrieval")
    agent = hp.section("agent")
    return {
        "candidate_k": int(retrieval["candidate_k"]),
        "seed_k": int(retrieval["seed_k"]),
        "max_hops": int(retrieval["max_hops"]),
        "expansion_term_limit": int(retrieval["expansion_term_limit"]),
        "top_k": int(rank_k),
        "return_k": int(return_k),
        "max_tool_calls": int(agent["max_tool_calls"]),
        "backend": backend,
    }


async def run_agentic_cell(
    *,
    index,
    jev,
    question: str,
    journal,
    llm_settings: dict,
    api_key: str,
    hp,
    backend,
    return_k: int,
    rank_k: int,
) -> dict:
    result = await run_agentic(
        index,
        jev,
        question,
        journal,
        {
            "base_url": llm_settings["base_url"],
            "model": llm_settings["model"],
            "api": llm_settings["api"],
            "reasoning_effort": llm_settings["reasoning_effort"],
        },
        api_key,
        agent_options(hp, backend, return_k=return_k, rank_k=rank_k),
    )
    result["algorithm"] = f"Agentic {backend.display_name}"
    return result
