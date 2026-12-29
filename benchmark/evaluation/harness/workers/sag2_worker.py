#!/usr/bin/env python3
"""Expose the native SAG2 lexical index and multi-hop search to the harness pipeline."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sqlite3
import sys
import tempfile
import time
from contextlib import closing
from pathlib import Path

import aiohttp

from runtime import FatalWorkerFailure, UsageMeter, WorkerFailure, serve

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
import pathsetup  # noqa: E402,F401

import sag2
import sag2_common as common
from harness.datasets import load_corpus


def copy_matching_index(source: Path, target: Path, signature: list) -> None:
    """Seed the private cache from a consistent read-only SQLite snapshot."""
    if not source.is_file():
        return
    with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as reader:
        row = reader.execute("SELECT signature FROM metadata").fetchone()
        if row and json.loads(row[0]) == signature:
            with closing(sqlite3.connect(target)) as writer:
                reader.backup(writer)


class Worker:
    def __init__(self, runner: asyncio.Runner) -> None:
        self.runner = runner
        self.index = None
        self.session = None
        self.client = None
        self.options = {}
        self.doc_ids = {}

    def index_for(self, payload: dict, *, build: bool) -> dict:
        started = time.perf_counter()
        spec = payload["spec"]
        options = payload["options"]
        corpus_path = Path(spec["corpus"])
        corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
        fingerprint = sag2.corpus_fingerprint(corpus_path)
        chars = int(options.get("chunk_chars", common.CHUNK_CHARS))
        policy = options.get("chunk_policy", sag2.CHUNK_POLICY)
        cache = Path(payload["cache_dir"])
        cache.mkdir(parents=True, exist_ok=True)
        path = cache / f"{fingerprint[:16]}-{policy}-{chars}-v{sag2.INDEX_SCHEMA}.sqlite"
        if not path.is_file():
            if not build:
                raise FatalWorkerFailure(f"SAG2 index missing: {path}")
            # Stage the entire index before publishing it. Concurrent builders use
            # the same corpus and chunk signature, and open readers retain their file.
            with tempfile.TemporaryDirectory(dir=cache) as temporary:
                staged = Path(temporary) / path.name
                signature = [
                    fingerprint,
                    chars,
                    sag2.INDEX_SCHEMA,
                    None,
                    policy,
                    "plain-text-default",
                ]
                source = common.DEFAULT_CACHE_DIR / spec["name"] / f"{spec['name']}.sqlite"
                copy_matching_index(source, staged, signature)
                with closing(
                    sag2.CorpusIndex(staged, corpus, fingerprint, chars, chunk_policy=policy)
                ) as index:
                    reused = index.reused_index
                staged.replace(path)
        else:
            reused = True

        self.index = sag2.CorpusIndex(path, corpus, fingerprint, chars, chunk_policy=policy)
        self.options = options
        if not build:
            # Native document_id refers to the original corpus row. Harness numbers
            # deduplicated source texts from zero, so map by canonical source text.
            _, self.doc_ids, _ = load_corpus(corpus_path)
        return {
            "counters": {
                "documents": self.index.document_count,
                "chunks": self.index.total,
                "cache_hits": int(reused),
                "cache_misses": int(not reused),
                "build_seconds": round(time.perf_counter() - started, 3),
            },
            "artifacts": {path.name: path.stat().st_size},
            "notes": [
                f"{self.index.total} chunks, {policy}, {chars} UTF-16 units, corpus SHA256 {fingerprint}"
            ],
        }

    async def open_client(self) -> None:
        # Harness already resolved .env and process overrides from the selected YAML.
        settings = common.jev_settings(os.devnull)
        self.session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=300))
        self.client = common.make_jev_client(
            self.session, settings, question_type=self.options.get("jev_question_type", "noul")
        )

    async def retrieve(self, payload: dict, meter: UsageMeter) -> dict:
        options = self.options
        params = {
            "candidate_k": int(options.get("candidate_k", payload["top_k"])),
            "seed_k": int(options.get("seed_k", common.SEED_K)),
            "expansion_term_limit": int(
                options.get("expansion_term_limit", common.EXPANSION_TERM_LIMIT)
            ),
            "max_hops": int(options.get("max_hops", common.MAX_HOPS)),
            "hop2_incoming_cap": int(options.get("hop2_incoming_cap", sag2.HOP2_INCOMING_CAP)),
            "payload_style": options.get("payload_style", "stateful"),
            "instruction_style": options.get("instruction_style", "numbered"),
            "criterion": options.get("criterion", "necessity"),
            "name_extractor": options.get("name_extractor", "regex"),
        }
        try:
            found = await sag2.search_sag2(self.index, self.client, payload["question"], **params)
        except aiohttp.ClientResponseError as error:
            if error.status in (401, 403, 404, 410):
                raise WorkerFailure(
                    f"JEV HTTP {error.status}: check JEV_BASE_URL, model access and quota",
                    kind="endpoint",
                ) from error
            raise
        expanded = set()
        seeds = []
        for stage in found["trace"]:
            if stage["stage"] == "jev":
                seeds = [item["id"] for item in stage["scores"] if item["id"] not in expanded][
                    : params["seed_k"]
                ]
                expanded.update(seeds)
            elif stage["stage"] == "expansion":
                stage["seed_chunk_ids"] = seeds
        usage = found["jev_usage"]
        meter.data.update(
            {
                "llm.calls": usage["requests"],
                "llm.input": usage["input_tokens"],
                "llm.output": usage["output_tokens"],
            }
        )
        ranking = {}
        for hit in found["candidates"]:
            doc_id = self.doc_ids[hit["full_doc"]]
            if doc_id not in ranking:
                ranking[doc_id] = {
                    "doc_id": doc_id,
                    "document_id": hit["document_id"],
                    "chunk_id": hit["id"],
                    "jev_score": hit["jev_score"],
                    "fusion_score": hit["fusion_score"],
                    "hop": hit["hop"],
                }
            if len(ranking) == payload["top_k"]:
                break
        return {
            "ranked_ids": list(ranking),
            "scores": [item["jev_score"] for item in ranking.values()],
            "details": {
                "algorithm": found["algorithm"],
                "elapsed_ms": found["elapsed_ms"],
                **params,
                "jev_model": self.client.model,
                "jev_question_type": self.client.question_type,
                "jev_question_limit": sag2.jev_question_limit(self.client.endpoint),
                "jev_context_budget": sag2.jev_context_budget(self.client.endpoint),
                "jev_usage": usage,
                "trace": found["trace"],
                "ranked_ids": list(ranking),
                "ranking": list(ranking.values()),
            },
        }

    def close(self) -> None:
        if self.session is not None:
            self.runner.run(self.session.close())
        if self.index is not None:
            self.index.close()

    def handle(self, op: str, payload: dict, meter: UsageMeter) -> dict:
        if op == "ping":
            return {"pong": True, "name": "sag2"}
        if op == "build":
            return self.index_for(payload, build=True)
        if op == "open":
            metadata = self.index_for(payload, build=False)
            self.runner.run(self.open_client())
            return metadata
        if op == "retrieve" and self.client is not None:
            return self.runner.run(self.retrieve(payload, meter))
        raise FatalWorkerFailure(f"Unsupported SAG2 worker operation {op!r} in current state")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--name", default="sag2")
    args = parser.parse_args()
    with asyncio.Runner() as runner:
        worker = Worker(runner)
        try:
            raise SystemExit(serve(worker.handle, name=args.name))
        finally:
            worker.close()
