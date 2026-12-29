"""LinearRAG as a retrieval backend (subprocess, own Python 3.10 venv)."""

from __future__ import annotations

import time
from pathlib import Path

from ..types import RetrievalOutcome
from .base import BaseBackend
from .remote import WorkerPool


class LinearRagBackend(BaseBackend):
    name = "linearrag"
    display_name = "LinearRAG"

    def __init__(self, view, config: dict) -> None:
        super().__init__(view)
        self.config = config
        self.pool: WorkerPool | None = None
        self.load_seconds = 0.0

    def tool_description(self, return_k: int) -> str:
        return (
            "Search the entity-passage graph built from the corpus with LinearRAG "
            f"(no LLM extraction, no expansion), returning up to {return_k} raw passages. "
        )

    def _factory(self):
        from .remote import JsonLineWorker

        return JsonLineWorker(
            [
                self.config["python"],
                "-m",
                "linearrag_benchmark.serve",
                "--dataset",
                self.view.name,
                "--chunks",
                self.config["chunks"],
                "--working-dir",
                self.config["working_dir"],
            ],
            cwd=self.config["project_root"],
            env=self.config.get("env") or {},
            name=f"linearrag[{self.view.name}]",
            request_timeout=float(self.config.get("timeout_s", 600)),
        )

    async def prepare(self) -> int:
        chunks = Path(self.config["chunks"])
        if not chunks.is_file():
            raise FileNotFoundError(
                f"LinearRAG chunks missing: {chunks}\n"
                "先准备数据并建库：\n"
                f"  cd {self.config['project_root']}\n"
                f"  .venv/bin/python reproduce/Step_0_prepare_dataset.py --dataset {self.view.name} "
                "--dataset-root ../../../datasets\n"
                f"  .venv/bin/python reproduce/Step_1_build_index.py --dataset {self.view.name}"
            )
        manifest = Path(self.config["working_dir"]) / self.view.name / "benchmark_manifest.json"
        if not manifest.is_file():
            raise FileNotFoundError(
                f"LinearRAG index missing: {manifest}\n"
                f"先建库：cd {self.config['project_root']} && "
                f".venv/bin/python reproduce/Step_1_build_index.py --dataset {self.view.name}"
            )
        started = time.perf_counter()
        self.pool = WorkerPool(self._factory, size=int(self.config.get("workers", 1)))
        await self.pool.start()
        self.load_seconds = time.perf_counter() - started
        return len(self.view.corpus)

    async def search(self, query: str, limit: int, context: dict | None = None) -> RetrievalOutcome:
        if self.pool is None:
            raise RuntimeError("LinearRAG backend is not prepared")
        started = time.perf_counter()
        response = await self.pool.request({"query": query, "k": limit})
        rows = [
            (int(item["doc_id"]), float(item.get("score", 0.0)))
            for item in response.get("passages", [])
        ]
        candidates = self.candidate_rows(rows, limit)
        usage = {
            "requests": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "provider_cost_usd": None,
        }
        return self._outcome(
            candidates,
            started,
            usage=usage,
            trace=[
                {
                    "stage": "linearrag",
                    "query": query,
                    "returned": [candidate["id"] for candidate in candidates],
                }
            ],
        )

    async def close(self) -> None:
        if self.pool is not None:
            await self.pool.close()
            self.pool = None
