#!/usr/bin/env python3
"""Build the SAG2 lexical index (no model calls).

    uv run python scripts/build_index.py --datasets musique hotpotqa 2wikimultihopqa narrativeqa
    uv run python scripts/build_index.py --enterprise --tier 1144 --dataset-dir ...

The QA path is ``run_sag2_benchmark.py --index-only``; the Enterprise path is
``build_enterprise_index.py``.  Indexes land in ``.cache/<dataset>/``.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    argv = sys.argv[1:]
    if argv and argv[0] == "--enterprise":
        script = ROOT / "experiments" / "enterprise" / "build_enterprise_index.py"
        command = [sys.executable, str(script), *argv[1:]]
    else:
        script = ROOT / "experiments" / "main_results" / "run_sag2_benchmark.py"
        command = [sys.executable, str(script), "--index-only", *argv]
    return subprocess.call(command, cwd=ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
