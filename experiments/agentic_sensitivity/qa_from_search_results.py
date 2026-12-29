#!/usr/bin/env python3
"""Answer + EM/F1 for an existing search_results.json.

Used by `baselines/adapters/linearrag/reproduce/Step_3_qa_eval.py`, and useful on its
own to rescore any method's retrieval output with the unified reader.

    python -m agentic_sensitivity.qa_from_search_results \
        --dataset musique --dataset-dir dataset \
        --search-results ../../baselines/adapters/linearrag/outputs/musique/search_results.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
ROOT = SCRIPTS_DIR.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import pathsetup  # noqa: E402,F401

import aiohttp  # noqa: E402
from model_api import RequestJournal, write_json  # noqa: E402

from agentic_sensitivity.corpus import DatasetView  # noqa: E402
from agentic_sensitivity.hyperparams import (  # noqa: E402
    SAG2_ROOT,
    load,
    reader_settings,
)
from agentic_sensitivity.metrics import answer_metrics, mean  # noqa: E402
from agentic_sensitivity.reader import Reader  # noqa: E402


async def run(args) -> dict:
    hp = load(args.hyperparams)
    settings = reader_settings(hp)
    view = DatasetView(args.dataset, args.dataset_dir)
    rows = json.loads(Path(args.search_results).read_text(encoding="utf-8"))
    if args.limit:
        rows = rows[: args.limit]
    records = {str(record["id"]): record for record in view.records}
    output_dir = Path(args.work_dir) if args.work_dir else Path(args.search_results).parent / "qa_requests"
    output_dir.mkdir(parents=True, exist_ok=True)
    timeout = aiohttp.ClientTimeout(total=float(hp.section("runtime")["request_timeout_s"]))
    results = []
    lock = asyncio.Lock()

    async with aiohttp.ClientSession(timeout=timeout) as session:

        async def one(index: int, row: dict) -> None:
            record = records.get(str(row.get("dataset_sample_id")))
            if record is None:
                async with lock:
                    results.append({"question_index": index, "error": "sample id not found"})
                return
            journal = RequestJournal(session, output_dir / str(index))
            reader = Reader(journal, settings)
            answer = await reader.answer(row["question"], row.get("retrieved_docs") or [])
            metrics = answer_metrics(
                answer["answer"],
                view.gold_answers(record),
                view.name,
            )
            async with lock:
                results.append(
                    {
                        "question_index": index,
                        "dataset_sample_id": record["id"],
                        "question": row["question"],
                        "predicted_answer": answer["answer"],
                        "gold_answers": view.gold_answers(record),
                        "raw": answer["raw"],
                        **metrics,
                    }
                )

        queue = list(enumerate(rows))
        cursor = 0

        async def worker() -> None:
            nonlocal cursor
            while True:
                async with lock:
                    if cursor >= len(queue):
                        return
                    index, row = queue[cursor]
                    cursor += 1
                await one(index, row)

        await asyncio.gather(*(worker() for _ in range(args.concurrency)))

    ordered = sorted(results, key=lambda item: item["question_index"])
    summary = {
        "dataset": view.name,
        "search_results": str(args.search_results),
        "question_count": len(ordered),
        "EM": mean([row.get("EM") for row in ordered]),
        "F1": mean([row.get("F1") for row in ordered]),
        "failures": sum(1 for row in ordered if "error" in row),
    }
    payload = {"summary": summary, "per_question": ordered}
    target = Path(args.output) if args.output else Path(args.search_results).with_name("qa_results.json")
    write_json(target, payload)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--dataset-dir", type=Path, default=SAG2_ROOT / "datasets")
    parser.add_argument("--search-results", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--hyperparams", type=Path)
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--concurrency", type=int, default=10)
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
