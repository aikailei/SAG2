#!/usr/bin/env python3
"""LinearRAG NDJSON worker for the SAG2 agentic-sensitivity framework.

Protocol (one JSON object per line on stdout; logs go to stderr):

    -> {"id": 1, "query": "...", "k": 20}
    <- {"id": 1, "ok": true, "passages": [{"doc_id": 3, "score": 0.8}], "elapsed_ms": 12}

    -> {"event": "shutdown"}

On startup it prints exactly one line:

    {"event": "ready", "passages": N, "build_seconds": ..., "device": "cuda"}

Usage:
    python -m linearrag_benchmark.serve --dataset musique --chunks dataset/musique/chunks.json
    python -m linearrag_benchmark.serve --dataset musique --chunks ... --build   # build then exit
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

# 上游 EmbeddingStore 用 print() 打加载日志；协议必须独占 stdout。
_PROTOCOL = sys.stdout
sys.stdout = sys.stderr

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from linearrag_benchmark.config import LinearRAGSettings, ProjectPaths, resolve_device  # noqa: E402
from linearrag_benchmark.engine import build, load, load_chunks  # noqa: E402


def emit(payload: dict) -> None:
    _PROTOCOL.write(json.dumps(payload, ensure_ascii=False) + "\n")
    _PROTOCOL.flush()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--chunks", type=Path, required=True)
    parser.add_argument("--working-dir", type=Path, default=ProjectPaths().working_dir)
    parser.add_argument("--embedding-model", default=LinearRAGSettings.embedding_model)
    parser.add_argument("--spacy-model", default=LinearRAGSettings.spacy_model)
    parser.add_argument("--device", default=LinearRAGSettings.device)
    parser.add_argument("--max-workers", type=int, default=LinearRAGSettings.max_workers)
    parser.add_argument("--vectorized", action="store_true")
    parser.add_argument("--build", action="store_true", help="build the index, then exit")
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()

    settings = LinearRAGSettings(
        embedding_model=args.embedding_model,
        spacy_model=args.spacy_model,
        device=args.device,
        max_workers=args.max_workers,
        use_vectorized_retrieval=args.vectorized or LinearRAGSettings.use_vectorized_retrieval,
    )
    chunks = load_chunks(args.chunks)

    if args.build:
        result = build(args.dataset, chunks, settings, args.working_dir, rebuild=args.rebuild)
        emit(
            {
                "event": "built",
                "passages": result.passages,
                "build_seconds": result.elapsed_seconds,
                # The index uses local embeddings and spaCy NER, so there is no chat usage.
                "llm_usage": {"chat_calls": 0, "chat_input_tokens": 0, "chat_output_tokens": 0},
                "manifest": result.manifest,
            }
        )
        return

    rag, load_seconds = load(args.dataset, chunks, settings, args.working_dir)
    emit(
        {
            "event": "ready",
            "passages": len(chunks),
            "load_seconds": round(load_seconds, 3),
            "device": resolve_device(settings.device),
        }
    )

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
        except ValueError:
            emit({"ok": False, "error": "invalid JSON"})
            continue
        if request.get("event") == "shutdown":
            break
        request_id = request.get("id")
        query = request.get("query")
        if not isinstance(query, str) or not query.strip():
            emit({"id": request_id, "ok": False, "error": "query must be a nonempty string"})
            continue
        k = int(request.get("k") or settings.retrieval_top_k)
        started = time.perf_counter()
        try:
            rows = rag.retrieve_one(query, k)
            elapsed_ms = round((time.perf_counter() - started) * 1000)
            emit(
                {
                    "id": request_id,
                    "ok": True,
                    "passages": [
                        {"doc_id": doc_id, "score": score} for doc_id, score, _text in rows
                    ],
                    "elapsed_ms": elapsed_ms,
                }
            )
        except Exception as error:  # 单题失败不终止 worker
            emit(
                {
                    "id": request_id,
                    "ok": False,
                    "error": f"{type(error).__name__}: {error}",
                    "elapsed_ms": round((time.perf_counter() - started) * 1000),
                }
            )


if __name__ == "__main__":
    main()
