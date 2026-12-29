"""GraphRAG local search as a retrieval backend (subprocess, own venv)."""

from __future__ import annotations

import time
from pathlib import Path

from ..types import RetrievalOutcome
from .base import BaseBackend
from .remote import WorkerPool

WORKER = Path(__file__).resolve().parents[1] / "workers" / "graphrag_worker.py"


class GraphRagBackend(BaseBackend):
    name = "graphrag"
    display_name = "GraphRAG"

    def __init__(self, view, config: dict) -> None:
        super().__init__(view)
        self.config = config
        self.pool: WorkerPool | None = None
        self.load_seconds = 0.0

    def tool_description(self, return_k: int) -> str:
        return (
            "Search the knowledge graph built from the corpus with GraphRAG local search "
            f"(entity/community graph, no expansion or reranking), returning up to {return_k} "
            "raw passages. "
        )

    def _factory(self):
        from .remote import JsonLineWorker

        return JsonLineWorker(
            [
                self.config["python"],
                str(WORKER),
                "--root",
                self.config["workspace"],
                "--community-level",
                str(self.config.get("community_level", 2)),
                "--project-root",
                self.config["project_root"],
            ],
            cwd=self.config["project_root"],
            env={"GRAPHRAG_COST_PHASE": "query"},
            name=f"graphrag[{self.view.name}]",
            request_timeout=float(self.config.get("timeout_s", 600)),
        )

    async def prepare(self) -> int:
        output = Path(self.config["workspace"]) / "output" / "entities.parquet"
        if not output.is_file():
            raise FileNotFoundError(
                f"GraphRAG index missing: {output}\n"
                "先建库：\n"
                f"  cd {self.config['project_root']}\n"
                "  uv run --frozen --env-file ../../../.env python reproduce/Step_0_prepare_dataset.py "
                f"--dataset {self.view.name} --dataset-root ../../../datasets\n"
                "  uv run --frozen --env-file ../../../.env python reproduce/Step_1_build_index.py "
                f"--dataset {self.view.name}"
            )
        started = time.perf_counter()
        self.pool = WorkerPool(self._factory, size=int(self.config.get("workers", 1)))
        await self.pool.start()
        self.load_seconds = time.perf_counter() - started
        return len(self.view.corpus)

    async def search(self, query: str, limit: int, context: dict | None = None) -> RetrievalOutcome:
        if self.pool is None:
            raise RuntimeError("GraphRAG backend is not prepared")
        started = time.perf_counter()
        response = await self.pool.request({"query": query, "k": limit})
        rows = [
            (int(item["doc_id"]), float(item.get("score", 0.0)))
            for item in response.get("passages", [])
        ]
        candidates = self.candidate_rows(rows, limit)
        usage = dict(response.get("usage") or {})
        usage.setdefault("requests", 0)
        usage.setdefault("input_tokens", 0)
        usage.setdefault("output_tokens", 0)
        usage.setdefault("provider_cost_usd", None)
        self.record_usage(usage)
        return self._outcome(
            candidates,
            started,
            usage=usage,
            trace=[
                {
                    "stage": "graphrag_local",
                    "query": query,
                    "returned": [candidate["id"] for candidate in candidates],
                }
            ],
        )

    async def close(self) -> None:
        if self.pool is not None:
            await self.pool.close()
            self.pool = None
