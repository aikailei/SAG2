"""Shared backend plumbing."""

from __future__ import annotations

import time

from ..accounting import record_question_usage
from ..types import RetrievalOutcome, empty_usage, merge_usage


class BaseBackend:
    name = "base"
    display_name = "Base"

    def __init__(self, view) -> None:
        self.view = view
        self._usage = empty_usage()

    def record_usage(self, usage: dict | None) -> None:
        merge_usage(self._usage, usage)
        record_question_usage(usage)

    def usage_summary(self) -> dict:
        return dict(self._usage)

    def reset_usage(self) -> None:
        self._usage = empty_usage()

    async def close(self) -> None:  # pragma: no cover - trivial
        return None

    def tool_description(self, return_k: int) -> str:
        raise NotImplementedError

    def _outcome(
        self,
        candidates: list[dict],
        started: float,
        usage: dict | None = None,
        trace: list[dict] | None = None,
    ) -> RetrievalOutcome:
        return RetrievalOutcome(
            candidates=candidates,
            usage=usage or {},
            elapsed_ms=round((time.perf_counter() - started) * 1000),
            trace=trace or [],
            algorithm=self.display_name,
        )

    def candidate_rows(self, rows: list[tuple[int, float]], limit: int) -> list[dict]:
        """Turn `(document_id, score)` pairs into ranked, deduped candidates."""
        seen: set[int] = set()
        candidates = []
        for document_id, score in rows:
            if document_id in seen or not 0 <= document_id < len(self.view.corpus):
                continue
            seen.add(document_id)
            document = self.view.document(document_id)
            full_doc = self.view.full_doc(document_id)
            candidates.append(
                {
                    "id": document_id,
                    "document_id": document_id,
                    "title": document.get("title", ""),
                    "heading": "",
                    "content": document.get("text", ""),
                    "full_doc": full_doc,
                    "score": float(score),
                    "hop": 0,
                    "fusion_score": 1.0 / (61 + len(candidates) + 1),
                    "jev_score": float(score),
                }
            )
            if len(candidates) >= limit:
                break
        return candidates
