"""Token / cost accounting shared by agent, reader and retrieval backends."""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Mapping

# Per-question retrieval usage. Backends are shared across concurrent questions,
# so the caller opens a bucket inside each question's task; every `record_usage`
# call in that task lands in its own bucket.
QUESTION_USAGE: ContextVar[dict[str, Any] | None] = ContextVar(
    "QUESTION_USAGE", default=None
)


def start_question_usage() -> Any:
    return QUESTION_USAGE.set(empty())


def finish_question_usage(token: Any) -> dict[str, Any]:
    usage = QUESTION_USAGE.get() or empty()
    QUESTION_USAGE.reset(token)
    return usage


def record_question_usage(usage: Mapping[str, Any] | None) -> None:
    bucket = QUESTION_USAGE.get()
    if bucket is None or not usage:
        return
    bucket["requests"] += usage.get("requests") or 0
    bucket["input_tokens"] += usage.get("input_tokens") or 0
    bucket["output_tokens"] += usage.get("output_tokens") or 0
    provider = usage.get("provider_cost_usd")
    if provider is None:
        bucket["provider_cost_unknown"] += 1
    else:
        bucket["provider_cost_usd"] += float(provider)



def empty() -> dict[str, Any]:
    return {
        "requests": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "provider_cost_usd": 0.0,
        "provider_cost_unknown": 0,
        "cost_usd": 0.0,
    }


def price_cost(
    prices: Mapping[str, Mapping[str, float]] | None,
    model: str | None,
    input_tokens: int,
    output_tokens: int,
) -> float | None:
    """Cost from a `{model: {input_per_mtok, output_per_mtok}}` table."""
    if not prices or not model:
        return None
    price = prices.get(model)
    if not price:
        return None
    return (
        input_tokens / 1_000_000 * float(price.get("input_per_mtok", 0.0))
        + output_tokens / 1_000_000 * float(price.get("output_per_mtok", 0.0))
    )


@dataclass
class Ledger:
    """Accumulates usage per service; cost prefers the provider's own number."""

    prices: Mapping[str, Mapping[str, float]] | None = None
    services: dict[str, dict[str, Any]] = field(default_factory=dict)
    models: dict[str, set[str]] = field(default_factory=dict)

    def add(self, service: str, usage: Mapping[str, Any] | None, model: str | None = None) -> None:
        if not usage:
            return
        row = self.services.setdefault(service, empty())
        row["requests"] += usage.get("requests") or 0
        row["input_tokens"] += usage.get("input_tokens") or 0
        row["output_tokens"] += usage.get("output_tokens") or 0
        provider = usage.get("provider_cost_usd")
        if provider is None:
            row["provider_cost_unknown"] += 1
        else:
            row["provider_cost_usd"] += float(provider)
        if model:
            self.models.setdefault(service, set()).add(model)

    def finalize(self) -> dict[str, dict[str, Any]]:
        for service, row in self.services.items():
            provider_known = row["provider_cost_unknown"] == 0 and row["requests"] > 0
            if provider_known:
                row["cost_usd"] = row["provider_cost_usd"]
                row["cost_source"] = "provider"
                continue
            model = next(iter(self.models.get(service, [])), None)
            estimate = price_cost(
                self.prices, model, row["input_tokens"], row["output_tokens"]
            )
            if estimate is not None:
                row["cost_usd"] = estimate
                row["cost_source"] = "price_table"
            else:
                row["cost_usd"] = None
                row["cost_source"] = "unknown"
        return self.services

    def total(self, services: tuple[str, ...] | None = None) -> float | None:
        rows = self.finalize()
        keys = services or tuple(rows)
        costs = [rows[key]["cost_usd"] for key in keys if key in rows]
        if not costs or any(cost is None for cost in costs):
            return None
        return sum(costs)
