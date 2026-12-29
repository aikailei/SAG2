"""BGE dense retrieval over the same one-passage units as SAG2/BM25.

Corpus vectors are computed once through the project's OpenAI-compatible
embedding endpoint (`EMBEDDING_BASE_URL`, `EMBEDDING_MODEL_NAME`) and cached on
disk keyed by corpus fingerprint and model. No Elasticsearch is required; the
existing `--agentic-search dense` path uses ES kNN, this one keeps the vectors
locally so the framework is self-contained.

Scoring is cosine similarity. `numpy` is used when installed (recommended); the
pure-Python fallback is exact but slower.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import math
import re
import time
from array import array
from pathlib import Path

from dense_retriever import EmbeddingClient
from model_api import write_json

from ..types import RetrievalOutcome
from .base import BaseBackend


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", text).strip("-")


def make_token_counter(max_tokens: int):
    """Return `(count_fn, mode)`; BGE WordPiece when the `bge` extra is installed."""
    try:
        from chunking_bge import TokenCounter

        counter = TokenCounter()
        counter.count("warmup")
        return counter.count, "bge-wordpiece"
    except Exception:
        import tiktoken

        encoding = tiktoken.get_encoding("cl100k_base")
        return (lambda text: len(encoding.encode(text))), "tiktoken-cl100k-approx"


def fit_text(text: str, count, max_tokens: int) -> str:
    if count(text) <= max_tokens:
        return text
    low, high = 0, len(text)
    while low < high:
        middle = (low + high + 1) // 2
        if count(text[:middle]) <= max_tokens:
            low = middle
        else:
            high = middle - 1
    return text[:low]


class BgeBackend(BaseBackend):
    name = "bge"
    display_name = "BGE dense"

    def __init__(
        self,
        view,
        session,
        index,
        settings: dict,
        cache_dir: Path,
        *,
        batch_size: int = 32,
        max_tokens: int = 500,
    ) -> None:
        self._build_started = time.perf_counter()
        super().__init__(view)
        self.session = session
        self.index = index
        self.settings = settings
        self.cache_dir = Path(cache_dir)
        self.batch_size = batch_size
        self.max_tokens = max_tokens
        self.count, self.tokenizer_mode = make_token_counter(max_tokens)
        self._ids: list[int] = []
        self._vectors: list = []
        self._norms: list[float] = []
        self._matrix = None
        self._numpy = None
        self.build_usage = {"chat_calls": 0, "chat_input_tokens": 0, "chat_output_tokens": 0}
        self.build_seconds: float | None = None
        self.reused_index = False

    def tool_description(self, return_k: int) -> str:
        return (
            "Search the unmodified corpus with BGE cosine similarity ranking "
            f"(no expansion or reranking), returning up to {return_k} raw passages. "
        )

    # ------------------------------------------------------------------ build
    def _chunks(self) -> list[dict]:
        rows = self.index.db.execute(
            "SELECT id, document_id, full_doc FROM chunks ORDER BY id"
        ).fetchall()
        return [dict(row) for row in rows]

    def _cache_path(self) -> Path:
        fingerprint = hashlib.sha256(
            (self.view.corpus_sha256 + self.settings["model"]).encode()
        ).hexdigest()[:16]
        return self.cache_dir / f"{self.view.name}__{fingerprint}__{_slug(self.settings['model'])}.json"

    def _embedding_client(self) -> EmbeddingClient:
        return EmbeddingClient(
            self.session,
            self.settings["base_url"],
            self.settings["model"],
            self.settings.get("api_key") or "",
            max_concurrency=8,
        )

    async def prepare(self, *, force: bool = False) -> int:
        chunks = self._chunks()
        chunk_ids = [chunk["id"] for chunk in chunks]
        endpoint = hashlib.sha256(self.settings["base_url"].encode()).hexdigest()
        cache_path = self._cache_path()
        if not force and cache_path.is_file():
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
            if (
                payload.get("chunk_ids") == chunk_ids
                and payload.get("tokenizer") == self.tokenizer_mode
                and payload.get("max_tokens") == self.max_tokens
                and payload.get("endpoint_sha256", endpoint) == endpoint
            ):
                self._load_vectors(payload)
                self.build_seconds = payload.get("build_seconds")
                self.build_usage.update(payload.get("build_usage") or {})
                self.reused_index = True
                return len(self._ids)
        client = self._embedding_client()
        texts = [
            fit_text(chunk["full_doc"], self.count, self.max_tokens) for chunk in chunks
        ]
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            group = texts[start : start + self.batch_size]
            vectors.extend(await client.embed_batch(group))
            if (start // self.batch_size) % 20 == 0:
                print(
                    f"{self.view.name}: BGE 向量 {min(start + self.batch_size, len(texts))}"
                    f"/{len(texts)}",
                    flush=True,
                )
        self.build_seconds = round(time.perf_counter() - self._build_started, 3)
        self.build_usage.update(
            embed_calls=client.usage["requests"], embed_tokens=client.usage["input_tokens"]
        )
        payload = {
            "model": self.settings["model"],
            "endpoint_sha256": endpoint,
            "tokenizer": self.tokenizer_mode,
            "max_tokens": self.max_tokens,
            "chunk_ids": chunk_ids,
            "build_seconds": self.build_seconds,
            "build_usage": self.build_usage,
            "vectors": [
                base64.b64encode(array("f", vector).tobytes()).decode() for vector in vectors
            ],
        }
        write_json(cache_path, payload)
        self._load_vectors(payload)
        return len(self._ids)

    def _load_vectors(self, payload: dict) -> None:
        self._ids = list(payload["chunk_ids"])
        self._vectors = [
            array("f", base64.b64decode(item)) for item in payload["vectors"]
        ]
        self._norms = [math.sqrt(sum(value * value for value in vector)) for vector in self._vectors]
        try:
            import numpy as np

            self._numpy = np
            self._matrix = np.asarray(self._vectors, dtype="float32")
            self._norms_np = np.asarray(self._norms, dtype="float32")
        except Exception:
            self._numpy = None
            self._matrix = None

    # ----------------------------------------------------------------- search
    async def search(self, query: str, limit: int, context: dict | None = None) -> RetrievalOutcome:
        started = time.perf_counter()
        client = self._embedding_client()
        query_vector = await client.embed(fit_text(query, self.count, self.max_tokens))
        usage = {
            "requests": client.usage["requests"],
            "input_tokens": client.usage["input_tokens"],
            "output_tokens": 0,
            "provider_cost_usd": None,
        }
        self.record_usage(usage)
        ranked = self._rank(query_vector, limit)
        # chunk id -> document id; several chunks may share a document.
        chunk_rows = self.index.db.execute(
            "SELECT id, document_id FROM chunks WHERE id IN (SELECT value FROM json_each(?))",
            (json.dumps([chunk_id for chunk_id, _ in ranked]),),
        ).fetchall()
        document_by_chunk = {row["id"]: row["document_id"] - 1 for row in chunk_rows}
        rows = [
            (document_by_chunk[chunk_id], score)
            for chunk_id, score in ranked
            if chunk_id in document_by_chunk
        ]
        candidates = self.candidate_rows(rows, limit)
        return self._outcome(
            candidates,
            started,
            usage=usage,
            trace=[
                {
                    "stage": "dense",
                    "query": query,
                    "returned": [candidate["id"] for candidate in candidates],
                }
            ],
        )

    def _rank(self, query_vector: list[float], limit: int) -> list[tuple[int, float]]:
        if not self._ids:
            return []
        if self._numpy is not None:
            query = self._numpy.asarray(query_vector, dtype="float32")
            dot = self._matrix @ query
            denominator = self._norms_np * float(self._numpy.linalg.norm(query))
            denominator[denominator == 0] = 1.0
            scores = dot / denominator
            order = self._numpy.argsort(-scores, kind="stable")[:limit]
            return [(self._ids[int(index)], float(scores[int(index)])) for index in order]
        query_norm = math.sqrt(sum(value * value for value in query_vector)) or 1.0
        scored = []
        for chunk_id, vector, norm in zip(self._ids, self._vectors, self._norms):
            dot = 0.0
            for left, right in zip(query_vector, vector):
                dot += left * right
            scored.append((dot / (norm * query_norm) if norm else 0.0, chunk_id))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [(chunk_id, score) for score, chunk_id in scored[:limit]]


__all__ = ["BgeBackend", "asyncio"]
