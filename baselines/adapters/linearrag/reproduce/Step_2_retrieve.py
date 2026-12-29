#!/usr/bin/env python3
"""Step 2 — batch retrieval over a question file (SAG-format search_results.json).

This is the standalone verification path. The agentic/IRCoT experiments call the
same engine through `linearrag_benchmark.serve` instead of this script.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from _common import PROJECT_ROOT, load_env, log, pin_venv  # noqa: E402
from linearrag_benchmark.config import LinearRAGSettings, ProjectPaths  # noqa: E402
from linearrag_benchmark.engine import load, load_chunks  # noqa: E402


def main() -> None:
    load_env()
    pin_venv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--chunks", type=Path)
    parser.add_argument("--questions", type=Path)
    parser.add_argument("--working-dir", type=Path, default=ProjectPaths().working_dir)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--embedding-model", default=LinearRAGSettings.embedding_model)
    parser.add_argument("--spacy-model", default=LinearRAGSettings.spacy_model)
    parser.add_argument("--device", default=LinearRAGSettings.device)
    parser.add_argument("--max-workers", type=int, default=LinearRAGSettings.max_workers)
    parser.add_argument("--vectorized", action="store_true")
    args = parser.parse_args()

    dataset_dir = PROJECT_ROOT / "dataset" / args.dataset
    chunks = load_chunks(args.chunks or dataset_dir / "chunks.json")
    questions = json.loads((args.questions or dataset_dir / "questions.json").read_text("utf-8"))
    if args.limit:
        questions = questions[: args.limit]
    corpus = json.loads((dataset_dir / "corpus.json").read_text("utf-8"))

    settings = LinearRAGSettings(
        embedding_model=args.embedding_model,
        spacy_model=args.spacy_model,
        device=args.device,
        max_workers=args.max_workers,
        use_vectorized_retrieval=args.vectorized or LinearRAGSettings.use_vectorized_retrieval,
    )
    rag, load_seconds = load(args.dataset, chunks, settings, args.working_dir)
    log(f"[step2] index loaded in {load_seconds:.1f}s; {len(questions)} questions")

    output = args.output or (
        ProjectPaths().output_dir / args.dataset / "search_results.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    started = time.perf_counter()
    for index, question in enumerate(questions):
        query = question["question"]
        question_started = time.perf_counter()
        hits = rag.retrieve_one(query, args.top_k)
        docs = []
        doc_ids = []
        for doc_id, _score, _text in hits:
            if not 0 <= doc_id < len(corpus):
                continue
            row = corpus[doc_id]
            docs.append(f"{row['title']}\n{row['text']}")
            doc_ids.append(doc_id)
        rows.append(
            {
                "question_index": index,
                "dataset_sample_id": question.get("id"),
                "question": query,
                "retrieved_docs": docs,
                "retrieved_doc_ids": doc_ids,
                "elapsed_ms": round((time.perf_counter() - question_started) * 1000),
            }
        )
        if (index + 1) % 20 == 0 or index + 1 == len(questions):
            log(f"[step2] {index + 1}/{len(questions)}")
    output.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    log(
        f"[step2] {len(rows)} rows -> {output} "
        f"({time.perf_counter() - started:.1f}s, {args.top_k} docs/question)"
    )


if __name__ == "__main__":
    main()
