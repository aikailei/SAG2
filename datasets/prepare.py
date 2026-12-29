#!/usr/bin/env python3
"""Prepare the EnterpriseRAG-Bench nine-tier corpora from the frozen manifests.

Thin wrapper around ``experiments/enterprise/prepare_enterprise_corpus.py``.  Needs
the official EnterpriseRAG-Bench directory and the paper's corpus parquet
(``enterprise_corpus_meta.parquet``); see ``datasets/enterprise_frozen/README.md``.

    uv run python datasets/prepare.py --corpus-meta <parquet> \
        --dataset-dir <EnterpriseRAG-Bench> --out-dir datasets/EnterpriseRAG-Wang \
        [--tier 1144 ...]
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    command = [
        sys.executable,
        str(ROOT / "experiments" / "enterprise" / "prepare_enterprise_corpus.py"),
        *sys.argv[1:],
    ]
    return subprocess.call(command, cwd=ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
