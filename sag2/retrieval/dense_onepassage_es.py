"""Agentic 对照工具用的 BGE 稠密检索器：读 Elasticsearch 上的 one-passage 索引。

索引由 experiments/main_results/bge_es_retrieval.py 建好（bge-large-onepassage-<dataset>，
每条语料一个单元，文本 = "标题\\n正文"，向量 = text-embedding-bge-large-en-v1.5）。
本类只读不写，和 dense_retriever.DenseRetriever 的 retrieve() 接口一致，
所以既能给裸 BGE 工具（--agentic-search dense）用，也能作为 search_sag2 的
hop0_retriever 给 BGE+DM 工具（--agentic-search dense-dm）用。

- 相似度：ES script_score + cosineSimilarity，对索引内全部段落精确计算（不走 HNSW），
  与主表 BGE 行（bge_es_retrieval.py）同一口径。
- 查询文本：agent 给的 query 原样送 embedding，不加 instruction 前缀（与主表 BGE 行一致）。
- ES 段落 → 本地 chunk id：开跑前按完整段落文本（= 本地 chunks.full_doc）建一次
  一一映射；映射不全直接抛错，不带残缺映射跑分。
"""

from __future__ import annotations

import asyncio
import logging
import sqlite3
from typing import Any

import aiohttp

from dense_retriever import EmbeddingClient

logger = logging.getLogger(__name__)

MODEL = "text-embedding-bge-large-en-v1.5"


def index_name(dataset: str) -> str:
    return f"bge-large-onepassage-{dataset}"


class OnePassageESDense:
    def __init__(self, index: Any, session: aiohttp.ClientSession, settings: dict, dataset: str):
        self.index = index
        self.session = session
        self.settings = settings
        self.base = settings["es_url"].rstrip("/")
        self.es_index = index_name(dataset)
        if settings["embedding_model"] != MODEL:
            raise ValueError(
                f"EMBEDDING_MODEL_NAME={settings['embedding_model']!r}，索引是用 {MODEL} 建的"
            )
        self.embedder = EmbeddingClient(
            session,
            settings["embedding_base_url"],
            settings["embedding_model"],
            settings["embedding_api_key"],
        )
        self._doc_to_local: dict[int, int] = {}
        self._semaphore = asyncio.Semaphore(20)

    async def _get(self, path: str) -> dict:
        async with self.session.get(f"{self.base}{path}") as response:
            body = await response.json()
            if response.status != 200:
                raise RuntimeError(f"ES GET {path} -> {response.status}: {str(body)[:300]}")
            return body

    async def _post(self, path: str, body: dict) -> dict:
        async with self.session.post(f"{self.base}{path}", json=body) as response:
            payload = await response.json()
            if response.status != 200:
                raise RuntimeError(f"ES POST {path} -> {response.status}: {str(payload)[:300]}")
            return payload

    async def prepare(self) -> int:
        """校验索引元信息，并建 ES doc_index -> 本地 chunk id 的一一映射。"""
        mapping = await self._get(f"/{self.es_index}/_mapping")
        meta = mapping[self.es_index]["mappings"].get("_meta", {})
        if meta.get("model") != MODEL or meta.get("chunk_policy") != "one-passage":
            raise RuntimeError(f"{self.es_index} 元信息不符：{meta}")
        db: sqlite3.Connection = self.index.db
        local: dict[str, int] = {}
        for row in db.execute("SELECT id, full_doc FROM chunks"):
            if row["full_doc"] in local:
                raise RuntimeError("本地索引同一段落有多个 chunk；dense 工具只支持 --chunk-policy one-passage")
            local[row["full_doc"]] = row["id"]
        page = await self._post(
            f"/{self.es_index}/_search?scroll=2m",
            {"size": 2000, "_source": ["doc_index", "passage"], "query": {"match_all": {}}},
        )
        scroll_id, hits = page["_scroll_id"], page["hits"]["hits"]
        mapped: dict[int, int] = {}
        while hits:
            for hit in hits:
                source = hit["_source"]
                local_id = local.get(source["passage"])
                if local_id is None:
                    raise RuntimeError(f"ES 段落 {hit['_id']} 在本地索引里找不到")
                mapped[source["doc_index"]] = local_id
            page = await self._post("/_search/scroll", {"scroll": "2m", "scroll_id": scroll_id})
            scroll_id, hits = page.get("_scroll_id", scroll_id), page["hits"]["hits"]
        try:
            await self.session.delete(f"{self.base}/_search/scroll", json={"scroll_id": scroll_id})
        except aiohttp.ClientError:
            logger.warning("ES scroll context was not deleted cleanly")
        if len(mapped) != len(local) or set(mapped.values()) != set(local.values()):
            raise RuntimeError(
                f"{self.es_index} 映射 {len(mapped)} 段，本地 {len(local)} 段，不是一一对应"
            )
        self._doc_to_local = mapped
        return len(mapped)

    async def _search(self, vector: list[float], size: int) -> list[tuple[int, float]]:
        body = {
            "size": size,
            "_source": ["doc_index"],
            "query": {
                "script_score": {
                    "query": {"match_all": {}},
                    "script": {
                        "source": "cosineSimilarity(params.q, 'embedding') + 1.0",
                        "params": {"q": vector},
                    },
                }
            },
        }
        last_error: Exception | None = None
        for attempt in range(3):
            try:
                async with self._semaphore:
                    payload = await self._post(f"/{self.es_index}/_search", body)
                return [
                    (hit["_source"]["doc_index"], hit["_score"] - 1.0)
                    for hit in payload["hits"]["hits"]
                ]
            except (aiohttp.ClientError, asyncio.TimeoutError, RuntimeError) as error:
                last_error = error
                logger.warning("ES search attempt %d failed: %s", attempt + 1, error)
                await asyncio.sleep(min(2**attempt, 5))
        raise RuntimeError(f"ES search failed after retries: {last_error}") from last_error

    async def retrieve(self, query: str, excluded: set[int], limit: int) -> list[dict]:
        """与 CorpusIndex.retrieve / DenseRetriever.retrieve 同一契约（第 0 跳）。"""
        if not self._doc_to_local:
            raise RuntimeError("OnePassageESDense.prepare() must run before retrieval")
        vector = await self.embedder.embed(query)
        pairs = await self._search(vector, limit + len(excluded))
        wanted = []
        for doc_index, score in pairs:
            local_id = self._doc_to_local[doc_index]
            if local_id in excluded:
                continue
            wanted.append((local_id, score))
            if len(wanted) == limit:
                break
        if not wanted:
            return []
        ids = [local_id for local_id, _ in wanted]
        placeholders = ",".join("?" * len(ids))
        rows = {
            row["id"]: dict(row)
            for row in self.index.db.execute(
                f"SELECT * FROM chunks WHERE id IN ({placeholders})", ids
            )
        }
        return [{**rows[local_id], "score": score} for local_id, score in wanted]
