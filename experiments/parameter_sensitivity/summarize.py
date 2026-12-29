"""Summarize MuSiQue SAG2 sensitivity journals under one output directory."""

from __future__ import annotations

import csv
import json
import os
import re
import sqlite3
import sys
from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
import pathsetup  # noqa: E402,F401
MAIN_TABLE_DIR = ROOT / "experiments" / "main_results"

from harness.config import Config, PROJECT_ROOT, load_config  # noqa: E402
from harness.summary import build_summary  # noqa: E402

OUTPUT = PROJECT_ROOT / "output/parameter_sensitivity"
EXPECTED = 1000
# H (expansion rounds), B (candidate budget), K (seeds), L (bridge terms),
# M (new passages admitted from round 2; --hop2-incoming-cap).
CENTER = (2, 100, 10, 20, 20)
AXES = "HBKLM"


@dataclass
class Cell:
    config: Config
    max_hops: int
    candidate_k: int
    seed_k: int
    term_limit: int
    output: Path
    incoming_cap: int = 20

    @property
    def name(self) -> str:
        return self.output.name

    def as_point(self) -> tuple[int, int, int, int, int]:
        return (
            self.max_hops,
            self.candidate_k,
            self.seed_k,
            self.term_limit,
            self.incoming_cap,
        )


def load_cells() -> list[Cell]:
    cells = []
    for path in sorted((HERE / "configs").glob("[hbklm]_*.yaml")):
        config = load_config(path)
        options = config.section("baselines.sag2.options")
        cell = Cell(
            config,
            int(options.get("max_hops", 2)),
            int(options.get("candidate_k", 100)),
            options["seed_k"],
            options["expansion_term_limit"],
            config.path(config.require("run.output_dir")),
            int(options.get("hop2_incoming_cap", 20)),
        )
        if (
            config.get("run.datasets") != ["musique"]
            or config.get("run.baselines") != ["sag2"]
            or cell.output != OUTPUT / path.stem
        ):
            raise ValueError(f"{path}: expected an isolated MuSiQue / SAG2 output directory")
        cells.append(cell)
    points = {c.as_point() for c in cells}
    if CENTER not in points or len(points) != len(cells):
        raise ValueError("Include the shared centre once and give each H/B/K/L/M point one config")
    for point in points:
        varied = sum(a != b for a, b in zip(point, CENTER))
        if varied > 1:
            raise ValueError(
                f"{dict(zip(AXES, point))} varies more than one parameter from {CENTER}"
            )
    return sorted(cells, key=lambda c: (c.as_point() != CENTER, c.name))


@lru_cache(maxsize=2)
def question_ids(path: Path) -> set[str]:
    records = json.loads(path.read_text(encoding="utf-8"))
    ids = {str(row["id"]) for row in records}
    if len(records) != EXPECTED or len(ids) != EXPECTED:
        raise ValueError(f"{path}: expected {EXPECTED} questions with distinct IDs")
    return ids


def cell_result(cell: Cell) -> dict:
    expected_ids = question_ids(cell.config.path(cell.config.require("datasets.musique.questions")))
    db = cell.output / "musique" / "state.sqlite3"
    row = {
        "cell": cell.name,
        "H": cell.max_hops,
        "B": cell.candidate_k,
        "K": cell.seed_k,
        "L": cell.term_limit,
        "M": cell.incoming_cap,
        "status": "not_started",
        "questions": 0,
        "retrieved": 0,
        "answered": 0,
        "empty": 0,
        "failed": 0,
        "expected": EXPECTED,
        "R@10": None,
        "Judgments_total": None,
        "Judgments_per_question": None,
    }
    if not db.is_file():
        return row
    snapshot = cell.output / "settings.json"
    if snapshot.is_file():
        options = json.loads(snapshot.read_text(encoding="utf-8"))["baselines"]["sag2"]["options"]
        recorded = (
            int(options.get("max_hops", 2)),
            int(options.get("candidate_k", 100)),
            options["seed_k"],
            options["expansion_term_limit"],
            int(options.get("hop2_incoming_cap", 20)),
        )
        if recorded != cell.as_point():
            row.update(
                status="settings_mismatch",
                recorded_H=int(options.get("max_hops", 2)),
                recorded_B=int(options.get("candidate_k", 100)),
                recorded_K=options["seed_k"],
                recorded_L=options["expansion_term_limit"],
                recorded_M=int(options.get("hop2_incoming_cap", 20)),
            )
            return row

    # Recompute pipeline statistics from the journal so partial runs are visible.
    data = build_summary(cell.config, datasets=["musique"], baselines=["sag2"])
    result = data["datasets"]["musique"]["results"]["sag2"]
    build = result["build"]
    retrieval = result["retrieval"]
    details = retrieval.get("retrieval_details", {})
    row.update(
        retrieval["status"],
        **retrieval["metrics"],
        **details,
        **retrieval["timing_seconds"],
        **retrieval["tokens"],
    )
    row["Judgments_per_question"] = row.pop("Judgments")
    judgments_total = row.pop("judgments_total")
    row["Judgments_total"] = judgments_total if row["judgments_covered"] else None
    row.update(
        questions=retrieval["questions"],
        build_status=build["status"],
        build_seconds=build["seconds"],
        build_error=build["error"],
        state=str(db),
        config=str(cell.config.source),
    )

    # Check the actual ID sets and per-question R@10/Judgments coverage.
    # The query only reads numeric and small metric columns, never hop traces.
    with closing(sqlite3.connect(f"{db.as_uri()}?mode=ro", uri=True)) as conn:
        ids = {
            r[0]
            for r in conn.execute(
                "SELECT qid FROM questions WHERE baseline='sag2' AND dataset='musique'"
            )
        }
        retrieved = set()
        if details.get("covered_questions"):
            retrieved = {
                r[0]
                for r in conn.execute("""
            SELECT qid FROM retrieval_details
             WHERE baseline='sag2' AND dataset='musique' AND judgments IS NOT NULL
               AND json_type(metrics_json, '$."R@10"') IN ('real', 'integer')
            """)
            }
    row["retrieved"] = len(retrieved)
    if build["status"] == "failed":
        row["status"] = "build_failed"
    elif retrieval["questions"] and not snapshot.is_file():
        row["status"] = "missing_settings"
    elif (
        build["status"] == "ok"
        and ids == retrieved == expected_ids
        and row["answered"] + row["empty"] == EXPECTED
        and row["R@10"] is not None
        and row["Judgments_per_question"] is not None
    ):
        row["status"] = "complete"
    else:
        row["status"] = "partial"
    return row


def summarize_directory(root: Path) -> list[dict]:
    """Discover only local K/L/C journals, independent of live YAML and API keys."""
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"Not a directory: {root}")
    cells = []
    for folder in sorted(root.iterdir()):
        match = re.fullmatch(r"([hbklm])_([0-9]+)", folder.name)
        if not match or folder.is_symlink() or not folder.is_dir():
            continue
        snapshot = folder / "settings.json"
        db = folder / "musique" / "state.sqlite3"
        if not db.is_file() or not snapshot.is_file():
            continue
        if not all(path.resolve().is_relative_to(folder) for path in (db, snapshot)):
            raise ValueError(f"Journal or settings outside {folder}")
        data = json.loads(snapshot.read_text(encoding="utf-8"))
        if set(data.get("baselines", {})) != {"sag2"} or set(data.get("datasets", {})) != {
            "musique"
        }:
            continue
        # A copied sweep may contain only a subset of points. Never follow
        # run.output_dir from another checkout or require its environment.
        data["run"] = {"output_dir": str(folder), "datasets": ["musique"], "baselines": ["sag2"]}
        yaml = HERE / "configs" / f"{folder.name}.yaml"
        config = Config(data, env={}, source=yaml if yaml.is_file() else snapshot)
        point = list(CENTER)
        point[AXES.index(match[1].upper())] = int(match[2])
        cells.append(Cell(config, point[0], point[1], point[2], point[3], folder, point[4]))
    if not cells:
        raise ValueError(f"No MuSiQue SAG2 sensitivity journals found under {root}")
    cells.sort(key=lambda c: (c.as_point() != CENTER, c.name))
    return write_report(cells, root)


def write_report(cells: Sequence[Cell], root: Path = OUTPUT) -> list[dict]:
    rows = [cell_result(c) for c in cells]
    axes = {}
    for axis in AXES:
        fixed = {key: value for key, value in zip(AXES, CENTER) if key != axis}
        axes[axis] = sorted(
            (r for r in rows if all(r[key] == value for key, value in fixed.items())),
            key=lambda r: r[axis],
        )
    output = {
        "dataset": "musique",
        "baseline": "sag2",
        "expected_questions_per_cell": EXPECTED,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "units": {
            "R@10": "percent (mean per-question recall over recorded retrievals)",
            "Judgments_total": "sum of candidate passages scored over covered questions",
            "Judgments_per_question": "Judgments_total / judgments_covered",
        },
        "axes": {axis: [r["cell"] for r in points] for axis, points in axes.items()},
        "cells": rows,
    }
    root.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=root, delete=False, encoding="utf-8") as temp:
        json.dump(output, temp, ensure_ascii=False, indent=2, allow_nan=False)
        temp.write("\n")
    os.replace(temp.name, root / "summary.json")

    columns = list(
        dict.fromkeys(
            [
                "axis",
                "H",
                "B",
                "K",
                "L",
                "M",
                "R@10",
                "Judgments_total",
                "Judgments_per_question",
                *(k for r in rows for k in r),
            ]
        )
    )
    with NamedTemporaryFile(mode="w", dir=root, delete=False, newline="", encoding="utf-8") as temp:
        writer = csv.DictWriter(temp, fieldnames=columns)
        writer.writeheader()
        for axis, points in axes.items():
            writer.writerows({"axis": axis, **r} for r in points)
    os.replace(temp.name, root / "summary.csv")
    return rows


if __name__ == "__main__":
    for row in summarize_directory(OUTPUT):
        print(row["cell"], row["status"], row["retrieved"], "/", EXPECTED)
