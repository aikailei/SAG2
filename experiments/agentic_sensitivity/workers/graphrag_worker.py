#!/usr/bin/env python3
"""GraphRAG local-search worker for the SAG2 agentic-sensitivity framework.

Runs inside the GraphRAG project venv (`baselines/adapters/graphrag`). It reuses that
project's `Retriever` (which builds the local-search engine from the parquet
index), but extracts the individual source chunks instead of one concatenated
context string, and maps each text unit back to the corpus row id written by
Step 0 (`input/<dataset>.csv`'s `id` column).

Protocol: one JSON object per line on stdout, logs on stderr.

    {"event": "ready", "chunks": N, "text_units": M}
    -> {"id": 1, "query": "...", "k": 20}
    <- {"id": 1, "ok": true, "passages": [{"doc_id": 3, "score": 0.9}], "usage": {...}}
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROTOCOL = sys.stdout
sys.stdout = sys.stderr


def _text_unit_map(root: Path) -> dict[str, int]:
    """Map each Sources table display ID to its first corpus document ID.

    The local-search prompt prints `TextUnit.short_id`, and the query loader
    (`graphrag.query.input.loaders.dfs.read_text_units`) sets that to the
    text-unit row's *positional* index (`row["Index"]` after `reset_index`),
    not to `human_readable_id` (which is position + 1 on this index). Keying
    this map on `human_readable_id` shifts every retrieved passage one corpus
    row and silently corrupts retrieval, so use the row position.
    """
    import pandas as pd

    output = root / "output"
    path = output / "text_units.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"missing {path}; run Step_1_build_index.py first")
    frame = pd.read_parquet(path)
    mapping: dict[str, int] = {}
    for position, row in enumerate(frame.itertuples()):
        document_ids = getattr(row, "document_ids")
        if isinstance(document_ids, str):
            document_ids = [document_ids]
        if document_ids is None or len(document_ids) == 0:
            continue
        try:
            mapping[str(position)] = int(document_ids[0])
        except (TypeError, ValueError):
            continue
    return mapping


def _source_passages(result, text_units: dict[str, int], limit: int) -> list[dict]:
    sources = result.context_records.get("sources")
    if sources is None or sources.empty:
        return []
    if "in_context" in sources:
        sources = sources[sources["in_context"]]
    passages = []
    seen = set()
    for source_id in sources["id"]:
        doc_id = text_units.get(str(source_id))
        if doc_id is None or doc_id in seen:
            continue
        seen.add(doc_id)
        passages.append({"doc_id": doc_id, "score": 1.0 / (len(passages) + 1)})
        if len(passages) >= limit:
            break
    return passages


def _cost_snapshot() -> dict:
    try:
        from graphrag import cost_meter

        return dict((cost_meter._data or {}).get("query") or {})
    except Exception:
        return {}


def _cost_delta(before: dict, after: dict) -> dict:
    embed_calls = int(after.get("embed_calls", 0)) - int(before.get("embed_calls", 0))
    embed_tokens = int(after.get("embed_tokens", 0)) - int(before.get("embed_tokens", 0))
    chat_calls = int(after.get("chat_calls", 0)) - int(before.get("chat_calls", 0))
    return {
        "requests": max(0, embed_calls + chat_calls),
        "input_tokens": max(0, embed_tokens),
        "output_tokens": 0,
        "provider_cost_usd": None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, help="GraphRAG workspace (caches/<dataset>)")
    parser.add_argument("--community-level", type=int, default=2)
    parser.add_argument("--project-root", help="GraphRAG project root, for imports")
    args = parser.parse_args()

    project_root = Path(
        args.project_root
        or Path(__file__).resolve().parents[3] / "baselines" / "adapters" / "graphrag"
    )
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    from graphrag_benchmark.retrieval import Retriever

    root = Path(args.root).resolve()
    text_units = _text_unit_map(root)
    retriever = Retriever(root, args.community_level)
    engine = retriever._engine

    PROTOCOL.write(
        json.dumps(
            {"event": "ready", "text_units": len(text_units), "root": str(root)},
            ensure_ascii=False,
        )
        + "\n"
    )
    PROTOCOL.flush()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        request = json.loads(line)
        if request.get("event") == "shutdown":
            break
        request_id = request.get("id")
        query = request.get("query")
        limit = int(request.get("k") or 20)
        if not isinstance(query, str) or not query.strip():
            PROTOCOL.write(
                json.dumps({"id": request_id, "ok": False, "error": "empty query"}) + "\n"
            )
            PROTOCOL.flush()
            continue
        started = time.perf_counter()
        cost_before = _cost_snapshot()
        try:
            result = engine.context_builder.build_context(
                query=query, **engine.context_builder_params
            )
            passages = _source_passages(result, text_units, limit)
            PROTOCOL.write(
                json.dumps(
                    {
                        "id": request_id,
                        "ok": True,
                        "passages": passages,
                        "usage": _cost_delta(cost_before, _cost_snapshot()),
                        "elapsed_ms": round((time.perf_counter() - started) * 1000),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            PROTOCOL.flush()
        except Exception as error:  # single query failure must not kill the worker
            PROTOCOL.write(
                json.dumps(
                    {
                        "id": request_id,
                        "ok": False,
                        "error": f"{type(error).__name__}: {error}",
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            PROTOCOL.flush()


if __name__ == "__main__":
    main()
