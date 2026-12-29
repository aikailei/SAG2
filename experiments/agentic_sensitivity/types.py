"""Shared data types for retrieval backends."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol


@dataclass
class Passage:
    """One retrieved passage, already mapped back to a corpus row."""

    document_id: int
    title: str
    content: str
    full_doc: str
    score: float
    rank: int
    source: str

    def candidate(self) -> dict:
        """The dict shape `agentic_sag2.SAG2Tool` and the benchmark expect.

        `id` is the corpus row id, which is stable across search calls: the same
        document retrieved twice keeps one evidence entry.
        """
        return {
            "id": self.document_id,
            "document_id": self.document_id,
            "title": self.title,
            "heading": "",
            "content": self.content,
            "full_doc": self.full_doc,
            "score": self.score,
            "hop": 0,
            "fusion_score": 1.0 / (61 + self.rank),
            "jev_score": self.score,
        }


@dataclass
class RetrievalOutcome:
    """One retrieval call: ranked candidates plus its own accounting."""

    candidates: list[dict]
    usage: dict = field(default_factory=dict)
    elapsed_ms: int = 0
    trace: list[dict] = field(default_factory=list)
    algorithm: str = ""


def empty_usage() -> dict:
    return {
        "requests": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "provider_cost_usd": 0.0,
    }


class Backend(Protocol):
    """A retrieval method behind a single fixed tool interface."""

    name: str
    display_name: str

    def tool_description(self, return_k: int) -> str:
        """First sentence of the tool description shown to the agent."""

    async def search(
        self, query: str, limit: int, context: dict | None = None
    ) -> RetrievalOutcome:
        """Return up to `limit` passages for `query`.

        `context` is the agent's relation state for this call; only SAG2 uses it.
        """

    def usage_summary(self) -> dict:
        """Cumulative usage since the last reset."""

    def reset_usage(self) -> None: ...

    async def close(self) -> None: ...


def merge_usage(total: dict, usage: dict | None) -> None:
    if not usage:
        return
    for key in ("requests", "input_tokens", "output_tokens"):
        total[key] = total.get(key, 0) + (usage.get(key) or 0)
    cost = usage.get("provider_cost_usd")
    if cost is None:
        total["provider_cost_unknown"] = total.get("provider_cost_unknown", 0) + 1
    else:
        total["provider_cost_usd"] = (total.get("provider_cost_usd") or 0.0) + cost
