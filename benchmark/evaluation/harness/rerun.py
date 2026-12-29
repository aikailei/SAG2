"""Replay for the questions that fell over.

Two entry points, both built on the same journal:

``inspect``
    List what is broken, grouped by failure kind, with one example message per
    kind.  Nothing is mutated.

``reset``
    Flip the selected rows back to ``pending`` so the next ``retrieve`` run picks
    them up.  By default that is every ``failed`` row (plus ``empty`` if asked);
    ``--qid`` narrows it to the questions named.  The ``attempts`` table keeps
    the full history, so a replay never erases what happened before it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from .config import Config
from .logkit import get_logger
from .store import EMPTY, FAILED, QuestionStore


def _store_path(config: Config, dataset: str) -> Path:
    return config.output_dir() / dataset / "state.sqlite3"


def inspect(
    config: Config,
    *,
    datasets: Sequence[str] | None = None,
    baselines: Sequence[str] | None = None,
) -> dict:
    """Return {dataset: {baseline: {counts, kinds}}} without changing anything."""
    log = get_logger("rerun")
    selected_datasets = list(datasets or config.section("datasets"))
    selected_baselines = list(baselines or config.section("baselines"))
    report: dict = {}
    for dataset in selected_datasets:
        path = _store_path(config, dataset)
        if not path.is_file():
            continue
        report[dataset] = {}
        with QuestionStore(path) as store:
            for baseline in selected_baselines:
                counts = store.status_counts(baseline, dataset)
                broken = [row for row in store.rows(baseline, dataset)
                          if row["status"] in (FAILED, EMPTY)]
                kinds: dict[str, dict] = {}
                for row in broken:
                    kind = row.get("error_kind") or row["status"]
                    bucket = kinds.setdefault(kind, {"count": 0, "example": "", "qids": []})
                    bucket["count"] += 1
                    if not bucket["example"] and row.get("last_error"):
                        bucket["example"] = str(row["last_error"])[:240]
                    if len(bucket["qids"]) < 5:
                        bucket["qids"].append(row["qid"])
                report[dataset][baseline] = {"counts": counts, "kinds": kinds}
                if broken:
                    log.warning(
                        "%s/%s: %d 题需要重跑 (%s)",
                        baseline, dataset, len(broken),
                        ", ".join(f"{kind}={info['count']}" for kind, info in kinds.items()),
                    )
                else:
                    log.info("%s/%s: 无失败题目", baseline, dataset)
    return report


def reset(
    config: Config,
    *,
    datasets: Sequence[str] | None = None,
    baselines: Sequence[str] | None = None,
    qids: Sequence[str] | None = None,
    include_empty: bool = False,
) -> dict[str, int]:
    """Move failed (and optionally empty) rows back to pending; return counts."""
    log = get_logger("rerun")
    selected_datasets = list(datasets or config.section("datasets"))
    selected_baselines = list(baselines or config.section("baselines"))
    statuses = (FAILED, EMPTY) if include_empty else (FAILED,)
    touched: dict[str, int] = {}
    for dataset in selected_datasets:
        path = _store_path(config, dataset)
        if not path.is_file():
            continue
        with QuestionStore(path) as store:
            for baseline in selected_baselines:
                changed = store.reset(baseline, dataset, qids=qids, statuses=statuses)
                touched[f"{dataset}/{baseline}"] = changed
                log.info("%s/%s: %d 题重置为 pending", baseline, dataset, changed)
    return touched
