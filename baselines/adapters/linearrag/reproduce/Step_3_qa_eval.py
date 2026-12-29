#!/usr/bin/env python3
"""Step 3 — answer + EM/F1 with the benchmark's unified reader.

The reader lives in the SAG2 benchmark (`experiments/agentic_sensitivity`), which
has its own environment. This step re-execs that environment instead of importing
it here, so the LinearRAG venv stays free of the benchmark's dependencies.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAG2_ROOT = PROJECT_ROOT.parents[2]
SAG2_PYTHON = SAG2_ROOT / ".venv" / "bin" / "python"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--search-results", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, default=SAG2_ROOT / "datasets")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    python = os.getenv("SAG2_PYTHON") or str(SAG2_PYTHON)
    if not Path(python).exists():
        raise SystemExit(
            f"sag2 venv not found at {python}; set SAG2_PYTHON or run `uv sync` in {SAG2_ROOT}"
        )
    command = [
        python,
        "-m",
        "agentic_sensitivity.qa_from_search_results",
        "--dataset",
        args.dataset,
        "--dataset-dir",
        str(args.dataset_root),
        "--search-results",
        str(args.search_results),
        "--output",
        str(args.output or args.search_results.with_name("qa_results.json")),
    ]
    if args.limit:
        command.extend(["--limit", str(args.limit)])
    raise SystemExit(
        subprocess.call(command, cwd=str(SAG2_ROOT / "experiments"), env=os.environ.copy())
    )


if __name__ == "__main__":
    main()
