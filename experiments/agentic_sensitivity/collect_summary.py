#!/usr/bin/env python3
"""Rebuild `summary.json` and the result tables from every finished cell.

One invocation of `run_experiment.py` rewrites `summary.json` with only the cells
it executed, so running the methods one at a time leaves an aggregate that shows
just the last method. This walks the cell directories instead and collects every
`metrics.json` — which the runner only writes after a cell is complete.

    python scripts/agentic_sensitivity/collect_summary.py --output-dir output/agentic_sensitivity
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
ROOT = SCRIPTS_DIR.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import pathsetup  # noqa: E402,F401

from agentic_sensitivity.hyperparams import SAG2_ROOT, load  # noqa: E402
from agentic_sensitivity.report import write_report  # noqa: E402

# <dataset>/<agent>/<method>/k<return_k>-rank<rank_k>/metrics.json
CELL_GLOB = "*/*/*/k*-rank*/metrics.json"


def _row_stats(cell_dir: Path) -> dict | None:
    """Counts computed from the raw rows, newest row per sample.

    Empty answers mean the evidence did not contain the answer — a "not found"
    outcome recorded separately, never a failure. `agent_failures` therefore
    counts only model-output/tool-loop fallbacks; cells written under the older
    definition (which also counted empty answers) are corrected here.
    """
    details = Path(cell_dir) / "details.jsonl"
    if not details.is_file():
        return None
    rows: dict[str, dict] = {}
    for line in details.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            rows[str(row["dataset_sample_id"])] = row
    questions = [
        {
            "question_index": row.get("question_index"),
            "dataset_sample_id": row.get("dataset_sample_id"),
            "question": row.get("question"),
        }
        for row in rows.values()
        if not (row.get("agent_answer") or "").strip()
    ]
    questions.sort(key=lambda item: (item["question_index"] is None, item["question_index"]))
    return {
        "empty_answers": {"count": len(questions), "questions": questions},
        "agent_failures": sum(
            1
            for row in rows.values()
            if (row.get("agent_final") or {}).get("fallback_rationale")
        ),
    }


def collect_cells(output_root: Path) -> list[dict]:
    cells = []
    for path in sorted(Path(output_root).glob(CELL_GLOB)):
        try:
            cell = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            print(f"[collect] skipping {path}: {type(error).__name__}: {error}", flush=True)
            continue
        if not isinstance(cell, dict) or "metrics" not in cell:
            print(f"[collect] skipping {path}: not a cell summary", flush=True)
            continue
        stats = _row_stats(path.parent)
        if stats is not None:
            cell["empty_answers"] = stats["empty_answers"]
            cell["agent_failures"] = stats["agent_failures"]
        cells.append(cell)
    return cells


def collect(output_root: Path, hp) -> dict:
    output_root = Path(output_root)
    cells = collect_cells(output_root)
    result = {
        "created_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
        "algorithm": "agentic-sensitivity",
        "hyperparameters": hp.raw,
        "cells": cells,
    }
    (output_root / "summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_report(output_root, cells)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=SAG2_ROOT / "output" / "agentic_sensitivity")
    parser.add_argument("--hyperparams", type=Path)
    args = parser.parse_args()
    output_root = args.output_dir.resolve()
    if not output_root.is_dir():
        parser.error(f"{output_root} 不存在")
    result = collect(output_root, load(args.hyperparams))
    cells = result["cells"]
    if not cells:
        print(f"[collect] {output_root}: 没有已完成的 cell（metrics.json）", flush=True)
        return
    print(f"[collect] {len(cells)} cells -> {output_root}/summary.json", flush=True)
    for cell in cells:
        metrics = cell.get("metrics") or {}
        print(
            f"  {cell.get('dataset')}/{cell.get('agent')}/{cell.get('method')}: "
            f"R@10={round((metrics.get('R@10') or 0) * 100, 2)} "
            f"EM={round((metrics.get('EM') or 0) * 100, 2)} "
            f"F1={round((metrics.get('F1') or 0) * 100, 2)}",
            flush=True,
        )
    for name in ("table.csv", "table.md", "table.xlsx"):
        print(f"  {output_root / name}", flush=True)


if __name__ == "__main__":
    main()
