#!/usr/bin/env python3
"""Download the four QA datasets into ``datasets/`` and verify the fixed checksums.

MuSiQue, 2WikiMultiHopQA and HotpotQA come from the HippoRAG 2 release; NarrativeQA
is the converted release used by the paper.  The pinned question-ID lists and the
sha256 of every file are in ``datasets/manifests/`` (see ``datasets/README.md``).

    uv run python datasets/download.py                    # download missing files
    uv run python datasets/download.py --verify-only      # check what is already there
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pathsetup  # noqa: E402,F401

from experiments.main_results import run_sag2_benchmark as bench  # noqa: E402

NAMES = ("musique", "2wikimultihopqa", "hotpotqa", "narrativeqa")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(directory: Path, names: list[str]) -> list[str]:
    checksums = json.loads((ROOT / "datasets" / "manifests" / "checksums.json").read_text())
    problems = []
    for name in names:
        spec = checksums["datasets"][name]
        for filename, expected in spec["files"].items():
            path = directory / filename
            if not path.is_file():
                problems.append(f"missing {path}")
            elif path.stat().st_size != expected["bytes"] or sha256_file(path) != expected["sha256"]:
                problems.append(f"checksum mismatch: {path}")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--datasets", nargs="+", default=list(NAMES), choices=NAMES)
    parser.add_argument("--dataset-dir", type=Path, default=ROOT / "datasets")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    if not args.verify_only:
        asyncio.run(
            bench.download_missing(
                argparse.Namespace(dataset_dir=args.dataset_dir), list(args.datasets)
            )
        )
    problems = verify(args.dataset_dir, list(args.datasets))
    if problems:
        print("\n".join(problems), file=sys.stderr)
        return 1
    print(f"datasets verified in {args.dataset_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
