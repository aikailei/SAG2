#!/usr/bin/env python3
"""Run one paper experiment through its entry point.

    uv run python scripts/run_experiment.py main -- --datasets musique
    uv run python scripts/run_experiment.py postprocess -- --suite output/sag2/<run> ...
    uv run python scripts/run_experiment.py baselines -- run --config baselines/configs/pipeline.yaml
    uv run python scripts/run_experiment.py enterprise -- --tier 1144 ...
    uv run python scripts/run_experiment.py ablation -- ...
    uv run python scripts/run_experiment.py controls -- ...
    uv run python scripts/run_experiment.py parameter_sensitivity -- run
    uv run python scripts/run_experiment.py agentic -- --datasets musique
    uv run python scripts/run_experiment.py scalability -- --tier 1144
    uv run python scripts/run_experiment.py aggregate -- --root output/enterprise-wang/tiers ...
    uv run python scripts/run_experiment.py plot -- --root output/enterprise-wang/tiers ...

Arguments after ``--`` are passed through unchanged.  See ``docs/EXPERIMENTS.md``
for the full entry-point table and ``docs/REPRODUCTION.md`` for the commands
behind every paper table and figure.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

ENTRY_POINTS = {
    "main": "experiments/main_results/run_sag2_benchmark.py",
    "postprocess": "benchmark/evaluation/run_sag2_postprocess.py",
    "baselines": "experiments/main_results/run_pipeline.py",
    "bge": "experiments/main_results/bge_es_retrieval.py",
    "enterprise": "experiments/enterprise/run_enterprise.py",
    "enterprise-build": "experiments/enterprise/build_enterprise_index.py",
    "enterprise-prepare": "experiments/enterprise/prepare_enterprise_corpus.py",
    "enterprise-judge": "experiments/enterprise/enterprise_combined_judge.py",
    "enterprise-bm25": "experiments/enterprise/enterprise_paper_bm25.py",
    "ablation": "experiments/ablation/run_jev_backend_ablation.py",
    "controls": "experiments/ablation/run_paper_controls.py",
    "parameter_sensitivity": "experiments/parameter_sensitivity/run_sensitivity.py",
    "agentic": "experiments/agentic_sensitivity/run_experiment.py",
    "scalability": "experiments/scalability/run_enterprise_scaling.py",
    "aggregate": "results/aggregate.py",
    "plot": "results/plot.py",
}


def main() -> int:
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        print("entry points:")
        for name, script in ENTRY_POINTS.items():
            print(f"  {name:22s} {script}")
        return 0
    name = sys.argv[1]
    if name not in ENTRY_POINTS:
        print(f"unknown experiment {name!r}; choose from: {', '.join(ENTRY_POINTS)}", file=sys.stderr)
        return 2
    rest = sys.argv[2:]
    if rest and rest[0] == "--":
        rest = rest[1:]
    return subprocess.call([sys.executable, str(ROOT / ENTRY_POINTS[name]), *rest], cwd=ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
