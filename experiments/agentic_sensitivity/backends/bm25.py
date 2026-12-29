"""BM25 retrieval through the project's SQLite FTS5 index.

Same ranking the SAG2 paper's BM25 baseline uses: the query is turned into the
same FTS expression (`match_query`) and hits come back in `sag_bm25` order.
"""

from __future__ import annotations

import time

from ..types import RetrievalOutcome
from .base import BaseBackend


class Bm25Backend(BaseBackend):
    name = "bm25"
    display_name = "BM25"

    def __init__(self, view, index) -> None:
        super().__init__(view)
        self.index = index

    def tool_description(self, return_k: int) -> str:
        return (
            "Search the unmodified corpus with BM25 keyword ranking "
            f"(no expansion or reranking), returning up to {return_k} raw passages. "
        )

    async def search(self, query: str, limit: int, context: dict | None = None) -> RetrievalOutcome:
        started = time.perf_counter()
        expression = self.index.match_query(query)
        hits = self.index.retrieve(expression, set(), limit) if expression else []
        # CorpusIndex stores document_id as position + 1; the framework uses the
        # 0-based corpus row everywhere (GraphRAG CSV id, LinearRAG prefix).
        rows = [(int(hit["document_id"]) - 1, float(hit["score"])) for hit in hits]
        candidates = self.candidate_rows(rows, limit)
        return self._outcome(
            candidates,
            started,
            trace=[
                {
                    "stage": "bm25",
                    "query": query,
                    "returned": [candidate["id"] for candidate in candidates],
                }
            ],
        )
