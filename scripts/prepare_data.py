#!/usr/bin/env python3
"""Prepare the data used by the paper: QA datasets or EnterpriseRAG-Bench tiers.

    uv run python scripts/prepare_data.py                  # download + verify QA datasets
    uv run python scripts/prepare_data.py --enterprise ... # prepare EnterpriseRAG-Bench tiers

The QA path forwards to ``datasets/download.py``; the Enterprise path forwards to
``datasets/prepare.py``.  Everything they need is described in ``docs/DATASETS.md``.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    argv = sys.argv[1:]
    if argv and argv[0] == "--enterprise":
        argv = argv[1:]
        script = ROOT / "datasets" / "prepare.py"
    else:
        script = ROOT / "datasets" / "download.py"
    return subprocess.call([sys.executable, str(script), *argv], cwd=ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
