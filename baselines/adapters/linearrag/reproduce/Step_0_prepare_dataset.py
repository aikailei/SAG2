#!/usr/bin/env python3
"""Step 0 — convert a SAG2 dataset into LinearRAG's `dataset/<name>/` layout."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from _common import BENCHMARK_ROOT, PROJECT_ROOT, load_env, log, pin_venv  # noqa: E402
from linearrag_benchmark.dataset import convert  # noqa: E402


def main() -> None:
    load_env()
    pin_venv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=BENCHMARK_ROOT / "datasets",
        help="SAG2 dataset 目录（含 <name>.json 与 <name>_corpus.json）",
    )
    parser.add_argument("--output-root", type=Path, default=PROJECT_ROOT / "dataset")
    parser.add_argument("--chunks", type=Path)
    args = parser.parse_args()
    target = convert(args.dataset, args.dataset_root, args.output_root, chunks_path=args.chunks)
    log(f"[step0] {args.dataset}: {target}")


if __name__ == "__main__":
    main()
