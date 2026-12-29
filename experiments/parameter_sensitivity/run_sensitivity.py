#!/usr/bin/env python3
"""Run or summarize the MuSiQue SAG2 single-parameter sweeps."""

from __future__ import annotations

import argparse
import fcntl
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import pathsetup  # noqa: E402,F401
from parameter_sensitivity.summarize import (
    Cell,
    MAIN_TABLE_DIR,
    EXPECTED,
    OUTPUT,
    cell_result,
    load_cells,
    summarize_directory,
    write_report,
)


def can_skip(row: dict, tolerance: int) -> bool:
    """Keep the measured status even when the sweep tolerates a small gap."""
    if row["status"] == "complete":
        return True
    if row["status"] != "partial" or row["build_status"] != "ok":
        return False
    finished = row["answered"] + row["empty"]
    gap = row["expected"] - min(finished, row["retrieved"])
    return 0 < gap <= tolerance


def run_cell(cell: Cell, cells: list[Cell], tolerance: int) -> bool:
    result = cell_result(cell)
    if can_skip(result, tolerance):
        print(
            f"Skipping {cell.name}: {result['status']}, answered={result['answered']}", flush=True
        )
        return True
    if result["status"] in ("settings_mismatch", "missing_settings"):
        print(f"{cell.name}: {result['status']} in {cell.output}", flush=True)
        return False
    # The pipeline resumes its own journal and retries failed rows. Answered and empty
    # rows remain terminal, including on the single retry of an incomplete run.
    for attempt in range(1, 3):
        print(
            f"Running {cell.name} H={cell.max_hops} B={cell.candidate_k} K={cell.seed_k} "
            f"L={cell.term_limit} M={cell.incoming_cap}, pass {attempt}",
            flush=True,
        )
        code = subprocess.call(
            [
                sys.executable,
                str(MAIN_TABLE_DIR / "run_pipeline.py"),
                "run",
                "--config",
                str(cell.config.source),
            ]
        )
        rows = write_report(cells)
        result = next(r for r in rows if r["cell"] == cell.name)
        if code in (130, -2, -15):
            raise KeyboardInterrupt
        if code:
            raise SystemExit(f"{cell.name}: pipeline exited with {code}, stopping sweep")
        if can_skip(result, tolerance):
            return True
        print(
            f"{cell.name}: {result['status']}, harness exit={code}, "
            f"retrieval details={result['retrieved']}/{EXPECTED}, "
            f"failed={result['failed']}, build={result.get('build_status')}",
            flush=True,
        )
    return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "summarize"), nargs="?", default="run")
    parser.add_argument("--cell", action="append", help="execute only these YAML stems, e.g. k_10")
    parser.add_argument(
        "--max-missing",
        type=int,
        default=2,
        help="skip cells missing at most this many questions (default: 2)",
    )
    parser.add_argument(
        "--output-dir", type=Path, help="summarize only: directory containing cells"
    )
    args = parser.parse_args(argv)
    if args.command == "summarize":
        for row in summarize_directory(args.output_dir or OUTPUT):
            print(f"{row['cell']}: {row['status']}, retrieved {row['retrieved']}/{EXPECTED}")
        return 0
    if args.output_dir:
        parser.error("--output-dir is only valid with summarize")
    if not 0 <= args.max_missing < EXPECTED:
        parser.error(f"--max-missing must be between 0 and {EXPECTED - 1}")
    cells = load_cells()
    selected = set(args.cell or [c.name for c in cells])
    invalid = selected.difference(c.name for c in cells)
    if invalid:
        parser.error(f"Unknown cell(s): {sorted(invalid)}")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / ".sweep.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, "Another sensitivity run already owns this output directory.\n")
        write_report(cells)
        incomplete = []
        for cell in cells:
            if cell.name in selected and not run_cell(cell, cells, args.max_missing):
                incomplete.append(cell.name)
        write_report(cells)
    if incomplete:
        print(f"Incomplete cells: {', '.join(incomplete)}", file=sys.stderr)
    return int(bool(incomplete))


if __name__ == "__main__":
    raise SystemExit(main())
