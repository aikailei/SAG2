"""Experiment orchestration: cells in, one row per question out.

A cell is `(dataset, agent, method, preset, return_k, rank_k)`. Questions inside a cell
run concurrently, results are checkpointed to `details.jsonl` (so a run can be
resumed), and `metrics.json` carries everything the result table needs: recall,
all-evidence, EM/F1, per-question time, search calls, tool/LLM cost and build
time/cost.
"""

from __future__ import annotations

import asyncio
import json
import statistics
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import aiohttp
from model_api import RecordedJev, RequestJournal, write_json
from sag2 import CorpusIndex

from .accounting import Ledger, finish_question_usage, start_question_usage
from .agents import run_agentic_cell, run_ircot_cell
from .backends.bge import BgeBackend
from .backends.bm25 import Bm25Backend
from .backends.graphrag import GraphRagBackend
from .backends.linearrag import LinearRagBackend
from .backends.sag2_backend import Sag2Backend
from .build import NO_CHAT_USAGE, build_external
from .corpus import DatasetView
from .hyperparams import (
    Hyperparameters,
    backend_paths,
    embedding_settings,
    jev_settings,
    llm_settings,
    reader_settings,
    require_embedding,
)
from .metrics import answer_metrics, mean, retrieval_metrics
from .reader import Reader

CHUNK_POLICY = "one-passage"


def is_failed_row(row: dict) -> bool:
    """Whether a stored question row should be re-run.

    `error` is a pipeline failure (forced EM/F1=0), and `fallback_rationale`
    marks an agent that never produced a valid final answer. Both are exactly
    the rows `--rerun-failed` replaces; an empty answer without a fallback is a
    legitimate model response, not a failure.
    """
    if row.get("error"):
        return True
    return bool((row.get("agent_final") or {}).get("fallback_rationale"))


class ExperimentRunner:
    def __init__(
        self,
        hp: Hyperparameters,
        cells: list[dict],
        *,
        dataset_dir: Path,
        cache_dir: Path,
        output_root: Path,
        concurrency: int,
        limit: int | None,
        offset: int,
        rebuild: bool = False,
        build_only: bool = False,
        index_workers: int = 4,
        rerun_failed: bool = False,
    ) -> None:
        self.hp = hp
        if concurrency < 1:
            raise ValueError("concurrency must be positive")
        if offset < 0 or (limit is not None and limit < 1):
            raise ValueError("offset must be nonnegative and limit must be positive")
        self.cells = cells
        self.dataset_dir = dataset_dir.resolve()
        self.cache_dir = cache_dir
        self.output_root = output_root
        self.concurrency = concurrency
        self.limit = limit
        self.offset = offset
        self.rebuild = rebuild
        self.build_only = build_only
        self.index_workers = index_workers
        self.rerun_failed = rerun_failed
        self.llm = llm_settings(hp)
        self.jev = jev_settings(hp)
        self.reader_settings = reader_settings(hp)
        self.embedding = embedding_settings(hp)
        self.paths = backend_paths(hp)
        self.session: aiohttp.ClientSession | None = None
        self.index: CorpusIndex | None = None
        self.view: DatasetView | None = None
        self._backends: dict[str, object] = {}
        self._builds: dict[str, dict] = {}
        self._write_lock = asyncio.Lock()

    # ------------------------------------------------------------------ setup
    def _open_index(self, *, force: bool) -> CorpusIndex:
        assert self.view is not None
        path = self.cache_dir / self.view.name / f"{self.view.name}.{CHUNK_POLICY}.sqlite"
        timing_path = path.with_suffix(".build.json")
        chunk_chars = int(self.hp.section("chunking")["chunk_chars"])
        started = time.perf_counter()
        index = CorpusIndex(
            path,
            self.view.corpus,
            self.view.corpus_sha256,
            chunk_chars,
            index_workers=self.index_workers,
            chunk_policy=CHUNK_POLICY,
            force_rebuild=force,
        )
        elapsed = round(time.perf_counter() - started, 3)
        identity = {
            "corpus_sha256": self.view.corpus_sha256,
            "chunk_chars": chunk_chars,
            "index_mtime_ns": path.stat().st_mtime_ns,
        }
        if index.reused_index:
            timing = (
                json.loads(timing_path.read_text(encoding="utf-8"))
                if timing_path.is_file() else {}
            )
            seconds = timing.get("seconds") if all(
                timing.get(key) == value for key, value in identity.items()
            ) else None
        else:
            seconds = elapsed
            write_json(timing_path, {**identity, "seconds": seconds})
        manifest = {
            "method": "index",
            "dataset": self.view.name,
            "seconds": seconds,
            "reused_index": index.reused_index,
            "cost_usd": 0.0,
            "usage": {**NO_CHAT_USAGE, "chunks": index.total, "documents": index.document_count},
        }
        if seconds is None:
            manifest["note"] = "index pre-existed without benchmark build timing; use --rebuild to measure it"
        self._write_build("index", manifest)
        return index

    async def _shared_backend(self, method: str):
        if method in self._backends:
            return self._backends[method]
        assert self.view is not None and self.session is not None
        if method == "bm25":
            assert self.index is not None
            backend = Bm25Backend(self.view, self.index)
        elif method == "bge":
            assert self.index is not None
            require_embedding(self.embedding)
            config = self.hp.section("backends")["bge"]
            backend = BgeBackend(
                self.view,
                self.session,
                self.index,
                self.embedding,
                self.cache_dir / self.view.name / "bge",
                batch_size=int(config.get("batch_size", 32)),
                max_tokens=int(config.get("max_tokens", 500)),
            )
            await backend.prepare(force=self.rebuild)
            manifest = {
                "method": "bge",
                "dataset": self.view.name,
                "seconds": backend.build_seconds,
                "reused_index": backend.reused_index,
                "usage": backend.build_usage,
                "cost_usd": None,
            }
            if backend.build_seconds is None:
                manifest["note"] = "index pre-existed without benchmark build timing; use --rebuild to measure it"
            self._write_build(method, manifest)
        elif method in ("graphrag", "linearrag"):
            config = dict(self.paths[method])
            key = "workspace" if method == "graphrag" else "chunks"
            config[key] = config[key].format(dataset=self.view.name)
            backend_cls = GraphRagBackend if method == "graphrag" else LinearRagBackend
            backend = backend_cls(self.view, config)
            await backend.prepare()
        else:
            raise ValueError(f"unknown backend {method}")
        self._backends[method] = backend
        return backend

    def _write_build(self, method: str, manifest: dict) -> None:
        self._builds[method] = manifest
        target = self.output_root / "build" / (self.view.name if self.view else "dataset")
        target.mkdir(parents=True, exist_ok=True)
        path = target / f"build_{method}.json"
        # BM25 and SAG2 share this manifest across independent reruns.
        if method == "index" and path.is_file():
            if path.read_text(encoding="utf-8") == json.dumps(manifest, ensure_ascii=False, indent=2) + "\n":
                return
        write_json(path, manifest)

    async def _ensure_build(self, method: str) -> dict:
        assert self.view is not None
        if method not in self._builds:
            if method in ("graphrag", "linearrag"):
                self._builds[method] = build_external(
                    method,
                    self.view,
                    self.hp,
                    self.dataset_dir,
                    self.output_root / "build" / self.view.name,
                    force=self.rebuild,
                )
            elif method == "bge":
                await self._shared_backend(method)
            else:
                self._write_build(method, {**self._builds["index"], "method": method})
        build = self._builds[method]
        if build.get("seconds") is None or any(
            build.get("usage", {}).get(key) is None for key in NO_CHAT_USAGE
        ):
            raise ValueError(f"{self.view.name}/{method}: missing index build measurements. Run with --rebuild.")
        return build

    # ------------------------------------------------------------------ cells
    def _cell_dir(self, cell: dict) -> Path:
        assert self.view is not None
        return (
            self.output_root
            / self.view.name
            / cell["agent"]
            / cell["method"]
            / f"k{cell['return_k']}-rank{cell['rank_k']}"
        )

    def _cell_config(self, cell: dict, build: dict) -> dict:
        assert self.view is not None
        return {
            "dataset": self.view.name,
            "agent": cell["agent"],
            "method": cell["method"],
            "preset": cell["preset"],
            "return_k": cell["return_k"],
            "rank_k": cell["rank_k"],
            "chunk_policy": CHUNK_POLICY,
            "corpus_sha256": self.view.corpus_sha256,
            "questions_sha256": self.view.questions_sha256,
            "question_selection": {"limit": self.limit, "offset": self.offset},
            "hyperparameters": self.hp.raw,
            "llm": {key: value for key, value in self.llm.items() if key != "api_key"},
            "reader": {key: value for key, value in self.reader_settings.items() if key != "api_key"},
            "jev_model": self.jev["model"],
            "jev": (
                {key: value for key, value in self.jev.items() if key != "api_key"}
                if cell["method"] == "sag2" else None
            ),
            "embedding": (
                {key: value for key, value in self.embedding.items() if key != "api_key"}
                if cell["method"] in ("bge", "graphrag") else None
            ),
            "build": build,
        }

    def _quarantine_failed_requests(self, cell_dir: Path, row: dict) -> None:
        """Move a failed question's replay cache aside before re-running it.

        `RequestJournal` replays any identical payload from disk, so a re-run
        would otherwise receive the same bad response without calling the
        endpoint. Renaming the cache forces real requests; a reader-only failure
        keeps the agent's cache so only the reader is queried again.
        """
        index = row.get("question_index")
        if index is None:
            return
        base = cell_dir / "requests" / str(index)
        reader_only = bool(row.get("error")) and row.get("failure_stage") == "reader"
        source = base / "reader" if reader_only else base
        if not source.is_dir():
            return
        stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%dT%H%M%S")
        target = source.with_name(f"{source.name}.failed-{stamp}")
        suffix = 1
        while target.exists():
            target = source.with_name(f"{source.name}.failed-{stamp}-{suffix}")
            suffix += 1
        source.rename(target)

    async def _run_cell(self, cell: dict, build: dict) -> dict:
        assert self.view is not None
        cell_dir = self._cell_dir(cell)
        cell_dir.mkdir(parents=True, exist_ok=True)
        config = self._cell_config(cell, build)
        config_path = cell_dir / "config.json"
        if config_path.is_file():
            previous = json.loads(config_path.read_text(encoding="utf-8"))
            # `build` carries wall-clock numbers and changes between runs; it is
            # not part of the resume fingerprint.
            stable_previous = {key: value for key, value in previous.items() if key != "build"}
            stable_current = {key: value for key, value in config.items() if key != "build"}
            if stable_previous != stable_current:
                raise ValueError(
                    f"{cell_dir}: resume settings differ from the existing config; "
                    "use a new output directory or delete this cell"
                )
        write_json(config_path, config)
        details_path = cell_dir / "details.jsonl"
        completed: dict[str, dict] = {}
        if details_path.is_file():
            for line in details_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    completed[str(row["dataset_sample_id"])] = row
        records = self.view.rows(self.limit, self.offset)
        if self.rerun_failed:
            retried = {sample_id for sample_id, row in completed.items() if is_failed_row(row)}
            for sample_id in retried:
                row = completed.pop(sample_id)
                self._quarantine_failed_requests(cell_dir, row)
            print(
                f"[cell] {self.view.name}/{cell['agent']}/{cell['method']}/k{cell['return_k']}: "
                f"re-running {len(retried)} failed questions",
                flush=True,
            )
        pending = [record for record in records if str(record["id"]) not in completed]
        print(
            f"[cell] {self.view.name}/{cell['agent']}/{cell['method']}/k{cell['return_k']}: "
            f"{len(records)} questions, {len(completed)} done, {len(pending)} pending",
            flush=True,
        )
        started = time.perf_counter()
        queue = iter(enumerate(records, self.offset))
        lock = asyncio.Lock()

        async def worker() -> None:
            while True:
                async with lock:
                    item = next(queue, None)
                if item is None:
                    return
                question_index, record = item
                if str(record["id"]) in completed:
                    continue
                row = await self._run_question(cell, record, question_index)
                async with self._write_lock:
                    with details_path.open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                completed[str(record["id"])] = row
                if len(completed) % 10 == 0 or len(completed) == len(records):
                    print(
                        f"[cell] {cell['method']}/{cell['agent']}: {len(completed)}/{len(records)}",
                        flush=True,
                    )

        tasks = [asyncio.create_task(worker()) for _ in range(self.concurrency)]
        await asyncio.gather(*tasks)
        wall_seconds = time.perf_counter() - started
        rows = [completed[str(record["id"])] for record in records if str(record["id"]) in completed]
        summary = self._summarize(cell, rows, build, config, wall_seconds)
        write_json(cell_dir / "metrics.json", summary)
        print(
            f"[cell] {self.view.name}/{cell['agent']}/{cell['method']}/k{cell['return_k']}: "
            f"R@10={summary['metrics'].get('R@10')} EM={summary['metrics'].get('EM')} "
            f"F1={summary['metrics'].get('F1')} cost={summary['cost']['total_usd']}",
            flush=True,
        )
        return summary

    # --------------------------------------------------------------- questions
    async def _run_question(self, cell: dict, record: dict, question_index: int) -> dict:
        assert self.view is not None and self.session is not None
        cell_dir = self._cell_dir(cell)
        journal = RequestJournal(self.session, cell_dir / "requests" / str(question_index))
        usage_token = start_question_usage()
        started = time.perf_counter()
        question = record["question"]
        method = cell["method"]
        result: dict = {}
        reader_result: dict = {}
        ranked: list[str] = []
        error = None
        stage = "agent"
        try:
            if method == "sag2":
                assert self.index is not None
                jev = RecordedJev(
                    journal, self.jev["base_url"], self.jev["model"], self.jev["api_key"]
                )
                backend = Sag2Backend(self.view, self.index, jev, self.hp.section("retrieval"))
            else:
                backend = self._backends[method]
            if cell["agent"] == "agentic":
                result = await run_agentic_cell(
                    index=self.index,
                    jev=None,
                    question=question,
                    journal=journal,
                    llm_settings=self.llm,
                    api_key=self.llm["api_key"],
                    hp=self.hp,
                    backend=backend,
                    return_k=cell["return_k"],
                    rank_k=cell["rank_k"],
                )
                ranked = list(dict.fromkeys(c["full_doc"] for c in result["candidates"]))
            else:
                result = await run_ircot_cell(
                    backend=backend,
                    question=question,
                    journal=journal,
                    llm_settings=self.llm,
                    hp=self.hp,
                    return_k=cell["return_k"],
                    rank_k=cell["rank_k"],
                )
                ranked = result["ranked_docs"]
            ranked = ranked[: cell["rank_k"]]
            stage = "reader"
            reader = Reader(journal, self.reader_settings)
            reader_result = await reader.answer(question, ranked)
            if not reader_result["answer"].strip():
                error = "Reader returned no parseable answer"
            elif reader_result.get("finish_reason") in ("length", "content_filter"):
                error = f"Reader response ended with {reader_result['finish_reason']}"
        except Exception as exc:  # one question must not kill the cell
            error = f"{type(exc).__name__}: {exc}"
        finally:
            elapsed_ms = (time.perf_counter() - started) * 1000
            tool_usage_context = finish_question_usage(usage_token)

        final = result.get("final") or {}
        rounds = result.get("rounds")
        search_calls = result.get("search_calls", 0)
        if error and not result:
            conversation_path = journal.directory / "conversation.json"
            if conversation_path.is_file():
                conversation = json.loads(conversation_path.read_text(encoding="utf-8"))
                rounds = conversation.get("rounds")
                if rounds is not None:
                    search_calls = len(rounds)
                elif "search_calls" in conversation:
                    search_calls = conversation["search_calls"]
                else:
                    search_calls = sum(
                        "passages" in step.get("result", {})
                        for step in conversation.get("tool_trace", [])
                    )
        k_list = sorted({2, 5, 10, *self.hp.k_list})
        gold_answers = self.view.gold_answers(record)
        metrics = retrieval_metrics(record["gold_docs"], ranked, k_list, self.hp.all_evidence_k)
        if error:
            metrics.update(EM=0.0, F1=0.0)
        else:
            metrics.update(
                answer_metrics(
                    reader_result["answer"],
                    gold_answers,
                    self.view.name,
                )
            )
        llm_usage = journal.summary("llm" if cell["agent"] == "agentic" else "ircot")
        jev_usage = journal.summary("jev")
        ids_by_document = {}
        for candidate in result.get("candidates", []):
            ids_by_document.setdefault(candidate["full_doc"], candidate["id"])
        return {
            "question_index": question_index,
            "dataset_sample_id": record["id"],
            "question": question,
            "error": error,
            "failure_stage": stage if error else None,
            "ranked_docs": ranked,
            "ranked_ids": [ids_by_document[doc] for doc in ranked],
            "metrics": metrics,
            "search_calls": search_calls,
            "elapsed_ms": round(elapsed_ms, 3),
            "agent_elapsed_ms": result.get("elapsed_ms"),
            "reader_elapsed_ms": reader_result.get("elapsed_ms"),
            "agent_answer": final.get("answer", ""),
            "agent_final": final,
            "reader_answer": reader_result.get("answer", ""),
            "reader_raw": reader_result.get("raw", ""),
            "reader_finish_reason": reader_result.get("finish_reason"),
            "reader_attempts": reader_result.get("attempts"),
            "reader_retry_problem": reader_result.get("retry_problem"),
            "gold_answers": gold_answers,
            "llm_usage": llm_usage,
            "tool_usage": jev_usage if method == "sag2" else tool_usage_context,
            "jev_usage": jev_usage,
            "reader_usage": journal.summary("reader"),
            "request_dir": str(journal.directory.relative_to(cell_dir)),
            "rounds": rounds,
        }

    # -------------------------------------------------------------- aggregates
    def _summarize(
        self, cell: dict, rows: list[dict], build: dict, config: dict, wall_seconds: float
    ) -> dict:
        assert self.view is not None
        metric_keys: list[str] = []
        for row in rows:
            for key in row.get("metrics", {}):
                if key not in metric_keys:
                    metric_keys.append(key)
        metrics = {key: mean([row["metrics"].get(key) for row in rows]) for key in metric_keys}
        elapsed = [row["elapsed_ms"] for row in rows if row.get("elapsed_ms") is not None]
        sorted_elapsed = sorted(elapsed)
        timing = {
            "wall_seconds": round(wall_seconds, 3),
            "mean_question_seconds": round(statistics.mean(elapsed) / 1000, 3) if elapsed else None,
            "median_question_seconds": round(statistics.median(elapsed) / 1000, 3) if elapsed else None,
            "p90_question_seconds": round(sorted_elapsed[int(0.9 * (len(sorted_elapsed) - 1))] / 1000, 3)
            if elapsed
            else None,
        }
        calls = [row.get("search_calls", 0) for row in rows]
        cost = self._cost(rows, cell)
        # An empty agent answer means the evidence did not contain the answer —
        # a "not found" outcome, not a failure. It is recorded separately so the
        # aggregate can list which questions had no answer; only model-output or
        # tool-loop problems count as agent failures.
        empty_answers = [
            {
                "question_index": row.get("question_index"),
                "dataset_sample_id": row.get("dataset_sample_id"),
                "question": row.get("question"),
            }
            for row in rows
            if not (row.get("agent_answer") or "").strip()
        ]
        return {
            "dataset": self.view.name,
            "agent": cell["agent"],
            "method": cell["method"],
            "preset": cell["preset"],
            "return_k": cell["return_k"],
            "rank_k": cell["rank_k"],
            "status": "completed",
            "question_count": len(rows),
            "failures": sum(1 for row in rows if row.get("error")),
            "agent_failures": sum(
                bool(row.get("agent_final", {}).get("fallback_rationale"))
                for row in rows
            ),
            "empty_answers": {
                "count": len(empty_answers),
                "questions": empty_answers,
            },
            "metrics": metrics,
            "timing": timing,
            "calls": {
                "total": sum(calls),
                "mean_per_question": round(statistics.mean(calls), 3) if calls else None,
            },
            "usage": {
                "llm": sum_usage([row.get("llm_usage") for row in rows]),
                "tool": sum_usage([row.get("tool_usage") for row in rows]),
                "jev": sum_usage([row.get("jev_usage") for row in rows]),
                "reader": sum_usage([row.get("reader_usage") for row in rows]),
            },
            "artifacts": {
                "details": str((self._cell_dir(cell) / "details.jsonl").relative_to(self.output_root)),
                "requests": str((self._cell_dir(cell) / "requests").relative_to(self.output_root)),
            },
            "cost": cost,
            "build": build,
            "config": config,
        }

    def _cost(self, rows: list[dict], cell: dict) -> dict:
        ledger = Ledger(self.hp.raw.get("pricing") or {})
        llm_model = self.llm["model"]
        reader_model = self.reader_settings["model"]
        if cell["method"] == "sag2":
            tool_model = self.jev["model"]
        elif cell["method"] in ("bge", "graphrag"):
            tool_model = self.embedding.get("model")
        else:
            tool_model = None
        for row in rows:
            ledger.add("tool", row.get("tool_usage"), model=tool_model)
            ledger.add("llm", row.get("llm_usage"), model=llm_model)
            ledger.add("reader", row.get("reader_usage"), model=reader_model)
        services = ledger.finalize()
        tool = services.get("tool", {}).get("cost_usd")
        agent_llm = services.get("llm", {}).get("cost_usd")
        reader_llm = services.get("reader", {}).get("cost_usd")
        llm_total = (
            agent_llm + reader_llm
            if agent_llm is not None and reader_llm is not None
            else None
        )
        total = tool + llm_total if tool is not None and llm_total is not None else None
        return {
            "tool_usd": tool,
            "llm_agent_usd": agent_llm,
            "llm_reader_usd": reader_llm,
            "llm_usd": llm_total,
            "total_usd": total,
            "build_usd": self._builds.get(cell["method"], {}).get("cost_usd"),
        }

    # -------------------------------------------------------------------- run
    async def run(self, datasets: list[str]) -> dict:
        self.output_root.mkdir(parents=True, exist_ok=True)
        summaries = []
        timeout = aiohttp.ClientTimeout(total=float(self.hp.section("runtime")["request_timeout_s"]))
        async with aiohttp.ClientSession(timeout=timeout) as session:
            self.session = session
            for dataset in datasets:
                self.view = DatasetView(dataset, self.dataset_dir)
                print(f"[run] {dataset}: {self.view.describe()}", flush=True)
                cells = [cell for cell in self.cells if cell.get("dataset", dataset) == dataset]
                methods = {cell["method"] for cell in cells}
                self._builds.clear()  # build manifests are per dataset
                try:
                    if methods & {"bm25", "bge", "sag2"}:
                        self.index = self._open_index(force=self.rebuild and bool(methods & {"bm25", "sag2"}))
                    for cell in cells:
                        method = cell["method"]
                        build = await self._ensure_build(method)
                        if self.build_only:
                            print(f"[build-only] {method} ready: {json.dumps(build)}", flush=True)
                            continue
                        if method != "sag2":
                            await self._shared_backend(method)
                        summaries.append(await self._run_cell(cell, build))
                finally:
                    for backend in list(self._backends.values()):
                        await backend.close()
                    self._backends.clear()
                    if self.index is not None:
                        self.index.close()
                        self.index = None
        result = {
            "created_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
            "algorithm": "agentic-sensitivity",
            "hyperparameters": self.hp.raw,
            "cells": summaries,
        }
        write_json(self.output_root / "summary.json", result)
        return result


def sum_usage(rows: list[dict | None]) -> dict:
    total = {
        "requests": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "reused_requests": 0,
        "unreported_input_requests": 0,
        "unreported_output_requests": 0,
    }
    costs = []
    for row in rows:
        if not row:
            continue
        for key in total:
            total[key] += row.get(key) or 0
        costs.append(row.get("provider_cost_usd"))
    total["provider_cost_usd"] = (
        sum(costs) if costs and all(cost is not None for cost in costs) and costs else None
    )
    return total
