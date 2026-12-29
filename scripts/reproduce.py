#!/usr/bin/env python3
"""Smoke reproduction of the main SAG2 result, and the paper-result command index.

    uv run python scripts/reproduce.py --list                 # paper result -> entry point
    uv run python scripts/reproduce.py --smoke                # 10 MuSiQue questions end to end
    uv run python scripts/reproduce.py --smoke --dataset hotpotqa --limit 5

``--smoke`` runs download -> index -> retrieve -> reader -> metrics for a handful of
questions (about $0.04 for 10 MuSiQue questions with the paper's decision model).
The full commands for every table and figure are in ``docs/REPRODUCTION.md``.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PAPER_RESULTS = [
    ("Table 1 SAG2 / BM25 rows", "experiments/main_results/run_sag2_benchmark.py + benchmark/evaluation/run_sag2_postprocess.py"),
    ("Table 1 BGE row", "experiments/main_results/bge_es_retrieval.py"),
    ("Table 1 KiRAG / CIRAG rows", "experiments/main_results/run_pipeline.py (baselines/configs/pipeline.yaml)"),
    ("Table 2 ablation", "experiments/main_results/run_sag2_benchmark.py flags + experiments/ablation/run_jev_backend_ablation.py + run_paper_controls.py"),
    ("Table 3 efficiency (derived)", "metrics.json of the Table 1 run (experiments/efficiency/README.md)"),
    ("Table 6 / Figure 3 EnterpriseRAG-Bench", "experiments/scalability/run_enterprise_scaling.py -> results/aggregate.py, results/plot.py"),
    ("Table 7 agentic sensitivity", "experiments/agentic_sensitivity/run_experiment.py"),
    ("Table 5 parameter sensitivity", "experiments/parameter_sensitivity/run_sensitivity.py"),
    ("Table 11 scoring models", "experiments/main_results/run_sag2_benchmark.py --scorer / --mode local"),
    ("Tables 8, 9, 10, 12, 13 analyses", "details.jsonl of the main / agentic runs"),
]


def run(command: list[str]) -> int:
    print("+", " ".join(command), flush=True)
    return subprocess.call(command, cwd=ROOT)


def smoke(dataset: str, limit: int) -> int:
    suite = ROOT / "output" / "sag2" / f"{dataset}-smoke"
    steps = [
        [sys.executable, "experiments/main_results/run_sag2_benchmark.py",
         "--dataset", dataset, "--download", "--index-only"],
        [sys.executable, "experiments/main_results/run_sag2_benchmark.py",
         "--dataset", dataset, "--limit", str(limit), "--concurrency", "10",
         "--output-dir", str(suite)],
        [sys.executable, "benchmark/evaluation/run_sag2_postprocess.py",
         "--suite", str(suite), "--datasets", dataset, "--methods", "sag2",
         "--reader-concurrency", "10"],
    ]
    for step in steps:
        code = run(step)
        if code != 0:
            return code
    print(f"smoke run finished: {suite}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--list", action="store_true", help="print the paper result -> entry point index")
    parser.add_argument("--smoke", action="store_true", help="run a small end-to-end example")
    parser.add_argument("--dataset", default="musique")
    parser.add_argument("--limit", type=int, default=10)
    args = parser.parse_args()

    if args.list or not args.smoke:
        for result, entry in PAPER_RESULTS:
            print(f"{result:42s} {entry}")
        return 0
    return smoke(args.dataset, args.limit)


if __name__ == "__main__":
    raise SystemExit(main())
