"""Final aggregation: per-question rows in SQLite become one JSON file.

The journal is the source of truth, so the summary can be rebuilt at any time
without rerunning a baseline.  Two artifacts are written next to each other in
the output directory:

* ``summary.json`` — everything: per dataset, per baseline, build stage and
  retrieval stage, plus the failure breakdown.
* ``summary.csv`` — one row per (dataset, baseline) with the six reported
  columns first, so it pastes straight into the results table.

A dataset with ``retrieval_metrics: false`` (NarrativeQA) reports ``null`` for
R@/AE@ rather than ``0``: its gold is a whole document, so a recall figure would
be structurally meaningless and averaging it in would be worse than omitting it.
"""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

from .config import Config
from .datasets import specs_from_config
from .logkit import get_logger
from .store import ANSWERED, EMPTY, FAILED, PENDING, RUNNING, SKIPPED, QuestionStore

METRIC_KEYS = ("R@2", "R@5", "R@10", "AE@10", "EM", "F1")
_STATUS_KEYS = (ANSWERED, EMPTY, FAILED, PENDING, RUNNING, SKIPPED)


def _mean_of(values: Iterable[float | None]) -> float | None:
    kept = [float(value) for value in values if value is not None]
    return sum(kept) / len(kept) if kept else None


def _round(value: Any, digits: int = 6) -> float | None:
    if value is None:
        return None
    try:
        return round(float(value), digits)
    except (TypeError, ValueError):
        return None


def _percent(value: Any) -> float | None:
    number = _round(value, 6)
    return None if number is None else round(number * 100, 2)


def _load_build(store: QuestionStore, baseline: str, dataset: str) -> dict:
    record = store.get_build(baseline, dataset) or {}
    stats: dict = {}
    if record.get("stats_json"):
        try:
            stats = json.loads(record["stats_json"])
        except (TypeError, ValueError):
            stats = {}
    artifacts: dict = {}
    if record.get("artifacts_json"):
        try:
            artifacts = json.loads(record["artifacts_json"])
        except (TypeError, ValueError):
            artifacts = {}
    return {
        "status": record.get("status") or "missing",
        "fingerprint": record.get("fingerprint"),
        "seconds": _round(record.get("seconds"), 2),
        "error": record.get("error") or "",
        "artifacts": artifacts,
        "statistics": stats,
    }


def _retrieval_block(
    store: QuestionStore,
    baseline: str,
    dataset: str,
    *,
    with_retrieval_metrics: bool,
) -> dict:
    aggregate = store.aggregate(baseline, dataset)
    total = int(aggregate.get("total") or 0)
    if not total:
        empty = {
            "questions": 0,
            "status": {},
            "metrics": {key: None for key in METRIC_KEYS},
            "timing_seconds": {},
            "tokens": {},
        }
        if baseline == "sag2":
            empty["retrieval_details"] = _summarize_details([], empty["metrics"])
        return empty

    status = {name: int(aggregate.get(name) or 0) for name in _STATUS_KEYS}
    metrics = {
        "R@2": _percent(aggregate.get("r2")) if with_retrieval_metrics else None,
        "R@5": _percent(aggregate.get("r5")) if with_retrieval_metrics else None,
        "R@10": _percent(aggregate.get("r10")) if with_retrieval_metrics else None,
        "AE@10": _percent(aggregate.get("ae10")) if with_retrieval_metrics else None,
        "EM": _percent(aggregate.get("em")),
        "F1": _percent(aggregate.get("f1")),
    }
    retrieve_mean = _round(aggregate.get("retrieve_seconds"))
    reader_mean = _round(aggregate.get("reader_seconds"))
    timing = {
        "retrieve_seconds_mean": retrieve_mean,
        "reader_seconds_mean": reader_mean,
        "question_seconds_mean": (
            _round((retrieve_mean or 0) + (reader_mean or 0)) if retrieve_mean is not None else None
        ),
    }
    tokens = {
        "baseline_llm_input": int(aggregate.get("llm_in") or 0),
        "baseline_llm_output": int(aggregate.get("llm_out") or 0),
        "reader_input": int(aggregate.get("reader_in") or 0),
        "reader_output": int(aggregate.get("reader_out") or 0),
    }
    result = {"questions": total, "status": status, "metrics": metrics,
              "timing_seconds": timing, "tokens": tokens}
    detail_rows = store.retrieval_metric_rows(baseline, dataset)
    if detail_rows or baseline == "sag2":
        status[RUNNING] = store.status_counts(baseline, dataset).get(RUNNING, 0)
        result["retrieval_details"] = _summarize_details(detail_rows, metrics)
    return result


def _summarize_details(rows: list[dict], metrics: dict) -> dict:
    """Retrieval measures cover every recorded ranking, including reader failures."""
    retrieval_scores: dict[str, list[float]] = {}
    for row in rows:
        for metric, score in json.loads(row["metrics_json"]).items():
            retrieval_scores.setdefault(metric, []).append(score)
    for metric, scores in retrieval_scores.items():
        metrics[metric] = _percent(_mean_of(scores))

    judgments = [row["judgments"] for row in rows if row["judgments"] is not None]
    metrics["Judgments"] = _round(_mean_of(judgments))
    return {
        "covered_questions": len(rows),
        "judgments_covered": len(judgments),
        "judgments_total": sum(judgments),
        **{f"{field}_total": sum(row[field] or 0 for row in rows)
           for field in ("requests", "input_tokens", "output_tokens")},
    }


def build_summary(
    config: Config,
    *,
    datasets: Sequence[str] | None = None,
    baselines: Sequence[str] | None = None,
) -> dict:
    """Read every journal and merge into one nested mapping."""
    specs = {spec["name"]: spec for spec in specs_from_config(config)}
    selected_datasets = list(datasets or config.get("run.datasets") or specs)
    selected_baselines = list(baselines or config.get("run.baselines") or config.section("baselines"))
    output_dir = config.output_dir()

    summary: dict = {
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "output_dir": str(output_dir),
        "datasets": {},
        "baselines": selected_baselines,
        "config_fingerprint": config.fingerprint("llm", "reader", "retrieval", "datasets"),
    }

    for dataset in selected_datasets:
        spec = specs.get(dataset)
        if spec is None:
            continue
        path = output_dir / dataset / "state.sqlite3"
        entry: dict = {
            "kind": spec.get("kind", dataset),
            "questions_path": spec.get("questions"),
            "corpus_path": spec.get("corpus"),
            "reader_top_k": spec.get("reader_top_k", 10),
            "retrieval_metrics": bool(spec.get("retrieval_metrics", True)),
            "state": str(path),
            "exists": path.is_file(),
            "results": {},
        }
        if not path.is_file():
            summary["datasets"][dataset] = entry
            continue
        with QuestionStore(path, readonly=True) as store:
            for baseline in selected_baselines:
                entry["results"][baseline] = {
                    "build": _load_build(store, baseline, dataset),
                    "retrieval": _retrieval_block(
                        store, baseline, dataset,
                        with_retrieval_metrics=bool(spec.get("retrieval_metrics", True)),
                    ),
                }
        summary["datasets"][dataset] = entry
    return summary


def summary_rows(summary: dict) -> list[dict]:
    """Flatten the nested summary into the table the paper wants."""
    rows: list[dict] = []
    for dataset, entry in summary.get("datasets", {}).items():
        for baseline, result in entry.get("results", {}).items():
            metrics = result["retrieval"]["metrics"]
            status = result["retrieval"]["status"]
            build = result["build"]
            rows.append(
                {
                    "dataset": dataset,
                    "baseline": baseline,
                    **{key: metrics.get(key) for key in METRIC_KEYS},
                    "questions": result["retrieval"]["questions"],
                    "answered": status.get(ANSWERED, 0),
                    "empty": status.get(EMPTY, 0),
                    "failed": status.get(FAILED, 0),
                    "pending": status.get(PENDING, 0),
                    "build_seconds": build.get("seconds"),
                    "retrieve_seconds_mean": result["retrieval"]["timing_seconds"].get(
                        "retrieve_seconds_mean"
                    ),
                    "reader_seconds_mean": result["retrieval"]["timing_seconds"].get(
                        "reader_seconds_mean"
                    ),
                }
            )
            if "retrieval_details" in result["retrieval"]:
                rows[-1].update(metrics)
                rows[-1].update(result["retrieval"]["retrieval_details"])
    return rows


def write_summary(summary: dict, output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "summary.json"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    csv_path = output_dir / "summary.csv"
    rows = summary_rows(summary)
    columns = [
        "dataset", "baseline", *METRIC_KEYS,
        "questions", "answered", "empty", "failed", "pending",
        "build_seconds", "retrieve_seconds_mean", "reader_seconds_mean",
    ]
    for row in rows:
        columns.extend(key for key in row if key not in columns)
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column) for column in columns})
    return json_path, csv_path


def render_table(rows: Sequence[dict]) -> list[str]:
    """A fixed-width table for the log, one line per row."""
    header = ["dataset", "baseline", *METRIC_KEYS, "EM/F1 n"]
    widths = [max(len(str(cell)) for cell in column) for column in zip(header, *[
        [row.get(column) for column in header] for row in rows
    ])] if rows else [len(cell) for cell in header]

    def line(cells: Sequence[Any]) -> str:
        return "  ".join(str(cell).rjust(width) for cell, width in zip(cells, widths))

    rendered = [line(header), line(["-" * width for width in widths])]
    for row in rows:
        cells = []
        for column in header:
            value = row.get(column)
            if column in METRIC_KEYS:
                cells.append("-" if value is None else f"{value:.2f}")
            elif column == "EM/F1 n":
                cells.append(str(row.get("answered", 0)))
            else:
                cells.append(str(value))
        rendered.append(line(cells))
    return rendered


def emit(
    config: Config,
    *,
    datasets: Sequence[str] | None = None,
    baselines: Sequence[str] | None = None,
) -> dict:
    log = get_logger("summary")
    summary = build_summary(config, datasets=datasets, baselines=baselines)
    output_dir = config.output_dir()
    json_path, csv_path = write_summary(summary, output_dir)
    rows = summary_rows(summary)
    for line in render_table(rows):
        log.info(line)
    log.info("summary written: %s", json_path)
    log.info("table written:   %s", csv_path)
    return summary
