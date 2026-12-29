"""SQLite journal for every question of every (baseline, dataset) pair.

One row per question carries the retrieval ranking, the reader answer, the
scores and the failure classification, so a run can be interrupted at any point
and resumed, and failed questions can be replayed without touching healthy ones.
An append-only ``attempts`` table keeps the history of what was tried.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

PENDING = "pending"
RUNNING = "running"
ANSWERED = "answered"
EMPTY = "empty"
FAILED = "failed"
SKIPPED = "skipped"

FINISHED = (ANSWERED, EMPTY)
RETRYABLE = (FAILED,)

SCHEMA = """
CREATE TABLE IF NOT EXISTS questions (
    baseline       TEXT NOT NULL,
    dataset        TEXT NOT NULL,
    qid            TEXT NOT NULL,
    ordinal        INTEGER NOT NULL DEFAULT 0,
    status         TEXT NOT NULL DEFAULT 'pending',
    attempts       INTEGER NOT NULL DEFAULT 0,
    question       TEXT NOT NULL DEFAULT '',
    gold_doc_ids   TEXT NOT NULL DEFAULT '[]',
    gold_answers   TEXT NOT NULL DEFAULT '[]',
    ranked_ids     TEXT NOT NULL DEFAULT '[]',
    ranked_scores  TEXT NOT NULL DEFAULT '[]',
    evidence_ids   TEXT NOT NULL DEFAULT '[]',
    prediction     TEXT,
    raw_output     TEXT,
    em             REAL,
    f1             REAL,
    r2             REAL,
    r5             REAL,
    r10            REAL,
    ae10           REAL,
    retrieve_seconds REAL,
    reader_seconds   REAL,
    llm_in         INTEGER NOT NULL DEFAULT 0,
    llm_out        INTEGER NOT NULL DEFAULT 0,
    reader_in      INTEGER NOT NULL DEFAULT 0,
    reader_out     INTEGER NOT NULL DEFAULT 0,
    error_kind     TEXT,
    last_error     TEXT,
    created_at     TEXT NOT NULL,
    updated_at     TEXT NOT NULL,
    PRIMARY KEY (baseline, dataset, qid)
);
CREATE INDEX IF NOT EXISTS idx_questions_state
    ON questions (dataset, baseline, status);

CREATE TABLE IF NOT EXISTS attempts (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    baseline   TEXT NOT NULL,
    dataset    TEXT NOT NULL,
    qid        TEXT NOT NULL,
    attempt    INTEGER NOT NULL,
    phase      TEXT NOT NULL,
    status     TEXT NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    seconds    REAL,
    error_kind TEXT,
    error      TEXT,
    detail     TEXT
);
CREATE INDEX IF NOT EXISTS idx_attempts_question
    ON attempts (baseline, dataset, qid);

CREATE TABLE IF NOT EXISTS builds (
    baseline   TEXT NOT NULL,
    dataset    TEXT NOT NULL,
    fingerprint TEXT NOT NULL,
    status     TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT,
    seconds    REAL,
    stats_json TEXT,
    artifacts_json TEXT,
    error      TEXT,
    PRIMARY KEY (baseline, dataset)
);

CREATE TABLE IF NOT EXISTS runs (
    run_id      TEXT PRIMARY KEY,
    started_at  TEXT NOT NULL,
    finished_at TEXT,
    command     TEXT,
    config_fingerprint TEXT,
    status      TEXT NOT NULL DEFAULT 'running',
    note        TEXT
);
"""

# Created on first use by a worker returning structured retrieval details.
DETAIL_SCHEMA = """
CREATE TABLE IF NOT EXISTS retrieval_details (
    baseline       TEXT NOT NULL,
    dataset        TEXT NOT NULL,
    qid            TEXT NOT NULL,
    attempt        INTEGER NOT NULL DEFAULT 0,
    details_json   TEXT NOT NULL,
    metrics_json   TEXT NOT NULL DEFAULT '{}',
    judgments      INTEGER,
    requests       INTEGER,
    input_tokens   INTEGER,
    output_tokens  INTEGER,
    updated_at     TEXT NOT NULL,
    PRIMARY KEY (baseline, dataset, qid)
)
"""


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


def _loads(value: Any, default: Any) -> Any:
    if value in (None, ""):
        return default
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return default


class QuestionStore:
    """One connection, one lock; safe to share between worker threads."""

    def __init__(self, path: str | Path, *, readonly: bool = False) -> None:
        self.path = Path(path)
        self._lock = threading.RLock()
        if readonly:
            self._conn = sqlite3.connect(
                f"{self.path.resolve().as_uri()}?mode=ro", uri=True, check_same_thread=False, timeout=30
            )
            self._conn.row_factory = sqlite3.Row
            # Keep build, status and retrieval queries on the same snapshot
            # even if a worker commits new answers during the summary.
            self._conn.execute("BEGIN")
            return

        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False, timeout=30)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA busy_timeout=30000")
        self._conn.executescript(SCHEMA)
        self._conn.commit()

    # -- lifecycle ------------------------------------------------------------
    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> "QuestionStore":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()

    # -- questions ------------------------------------------------------------
    def register_questions(
        self,
        baseline: str,
        dataset: str,
        questions: Sequence[dict],
    ) -> int:
        """Insert questions that are not in the journal yet; keep existing rows."""
        now = utcnow()
        rows = [
            (
                baseline,
                dataset,
                str(question["qid"]),
                int(question.get("ordinal", index)),
                question["question"],
                _dumps(question.get("gold_doc_ids") or []),
                _dumps(question.get("gold_answers") or []),
                now,
                now,
            )
            for index, question in enumerate(questions)
        ]
        with self._lock, self._conn:
            before = self._conn.total_changes
            self._conn.executemany(
                """
                INSERT INTO questions
                    (baseline, dataset, qid, ordinal, question, gold_doc_ids, gold_answers,
                     created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (baseline, dataset, qid) DO UPDATE SET
                    question = excluded.question,
                    gold_doc_ids = excluded.gold_doc_ids,
                    gold_answers = excluded.gold_answers,
                    ordinal = excluded.ordinal
                """,
                rows,
            )
            return self._conn.total_changes - before

    def set_status(self, baseline: str, dataset: str, qid: str, status: str) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE questions SET status = ?, updated_at = ? "
                "WHERE baseline = ? AND dataset = ? AND qid = ?",
                (status, utcnow(), baseline, dataset, str(qid)),
            )

    def pending_qids(
        self,
        baseline: str,
        dataset: str,
        *,
        include_empty: bool = False,
        include_failed: bool = True,
        only_failed: bool = False,
    ) -> list[str]:
        statuses = [PENDING, RUNNING, SKIPPED]
        if include_failed:
            statuses.append(FAILED)
        if include_empty:
            statuses.append(EMPTY)
        if only_failed:
            statuses = [FAILED] + ([EMPTY] if include_empty else [])
        placeholders = ",".join("?" for _ in statuses)
        query = (
            f"SELECT qid FROM questions WHERE baseline = ? AND dataset = ? "
            f"AND status IN ({placeholders}) ORDER BY ordinal"
        )
        with self._lock:
            rows = self._conn.execute(query, [baseline, dataset, *statuses]).fetchall()
        return [row["qid"] for row in rows]

    def get(self, baseline: str, dataset: str, qid: str) -> dict | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM questions WHERE baseline = ? AND dataset = ? AND qid = ?",
                (baseline, dataset, str(qid)),
            ).fetchone()
        return dict(row) if row else None

    def rows(self, baseline: str, dataset: str) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM questions WHERE baseline = ? AND dataset = ? ORDER BY ordinal",
                (baseline, dataset),
            ).fetchall()
        return [dict(row) for row in rows]

    def status_counts(self, baseline: str, dataset: str) -> dict[str, int]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT status, COUNT(*) AS n FROM questions "
                "WHERE baseline = ? AND dataset = ? GROUP BY status",
                (baseline, dataset),
            ).fetchall()
        return {row["status"]: int(row["n"]) for row in rows}

    def mark_running(self, baseline: str, dataset: str, qid: str, phase: str = "retrieve") -> int:
        """Bump the attempt counter and return the new attempt number."""
        now = utcnow()
        with self._lock, self._conn:
            self._conn.execute(
                """
                UPDATE questions
                   SET status = ?, attempts = attempts + 1, updated_at = ?
                 WHERE baseline = ? AND dataset = ? AND qid = ?
                """,
                (RUNNING, now, baseline, dataset, str(qid)),
            )
            row = self._conn.execute(
                "SELECT attempts FROM questions WHERE baseline = ? AND dataset = ? AND qid = ?",
                (baseline, dataset, str(qid)),
            ).fetchone()
            attempt = int(row["attempts"]) if row else 1
            self._conn.execute(
                """
                INSERT INTO attempts
                    (baseline, dataset, qid, attempt, phase, status, started_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (baseline, dataset, str(qid), attempt, phase, RUNNING, now),
            )
        return attempt

    def record_success(
        self,
        baseline: str,
        dataset: str,
        qid: str,
        *,
        status: str,
        prediction: str,
        raw_output: str | None,
        ranked_ids: Sequence[Any],
        ranked_scores: Sequence[float] | None,
        evidence_ids: Sequence[Any],
        metrics: dict,
        retrieve_seconds: float,
        reader_seconds: float,
        llm_in: int,
        llm_out: int,
        reader_in: int,
        reader_out: int,
    ) -> None:
        now = utcnow()
        with self._lock, self._conn:
            self._conn.execute(
                """
                UPDATE questions SET
                    status = ?, prediction = ?, raw_output = ?,
                    ranked_ids = ?, ranked_scores = ?, evidence_ids = ?,
                    em = ?, f1 = ?, r2 = ?, r5 = ?, r10 = ?, ae10 = ?,
                    retrieve_seconds = ?, reader_seconds = ?,
                    llm_in = ?, llm_out = ?, reader_in = ?, reader_out = ?,
                    error_kind = NULL, last_error = NULL, updated_at = ?
                WHERE baseline = ? AND dataset = ? AND qid = ?
                """,
                (
                    status,
                    prediction,
                    raw_output,
                    _dumps(list(ranked_ids)),
                    _dumps(list(ranked_scores or [])),
                    _dumps(list(evidence_ids)),
                    metrics.get("EM"),
                    metrics.get("F1"),
                    metrics.get("R@2"),
                    metrics.get("R@5"),
                    metrics.get("R@10"),
                    metrics.get("AE@10"),
                    retrieve_seconds,
                    reader_seconds,
                    llm_in,
                    llm_out,
                    reader_in,
                    reader_out,
                    now,
                    baseline,
                    dataset,
                    str(qid),
                ),
            )
            self._conn.execute(
                """
                UPDATE attempts SET status = ?, finished_at = ?,
                       seconds = CASE WHEN phase = 'reader' THEN ? ELSE ? END, detail = ?
                 WHERE id = (
                    SELECT id FROM attempts
                     WHERE baseline = ? AND dataset = ? AND qid = ?
                     ORDER BY id DESC LIMIT 1)
                """,
                (
                    status,
                    now,
                    reader_seconds,
                    retrieve_seconds + reader_seconds,
                    _dumps({"em": metrics.get("EM"), "f1": metrics.get("F1")}),
                    baseline,
                    dataset,
                    str(qid),
                ),
            )

    def record_retrieval_details(
        self,
        baseline: str,
        dataset: str,
        qid: str,
        *,
        attempt: int,
        details: dict,
        metrics: dict,
        ranked_ids: Sequence[int],
        ranked_scores: Sequence[float],
        evidence_ids: Sequence[int],
        retrieve_seconds: float,
    ) -> None:
        """Commit the ranking, metrics and worker trace before calling the reader."""
        usage = details.get("jev_usage") or {}
        now = utcnow()
        key = (baseline, dataset, str(qid))
        with self._lock, self._conn:
            self._conn.execute(DETAIL_SCHEMA)
            self._conn.execute(
                """
                INSERT OR REPLACE INTO retrieval_details
                    (baseline, dataset, qid, attempt, details_json, metrics_json,
                     judgments, requests, input_tokens, output_tokens, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    *key, attempt, _dumps(details), _dumps(metrics), usage.get("judgments"),
                    usage.get("requests"), usage.get("input_tokens"), usage.get("output_tokens"), now,
                ),
            )
            self._conn.execute(
                """
                UPDATE questions SET ranked_ids = ?, ranked_scores = ?, evidence_ids = ?,
                    r2 = ?, r5 = ?, r10 = ?, ae10 = ?, retrieve_seconds = ?, updated_at = ?
                WHERE baseline = ? AND dataset = ? AND qid = ?
                """,
                (
                    _dumps(ranked_ids), _dumps(ranked_scores), _dumps(evidence_ids),
                    metrics.get("R@2"), metrics.get("R@5"), metrics.get("R@10"),
                    metrics.get("AE@10"), retrieve_seconds, now, *key,
                ),
            )

    def retrieval_metric_rows(self, baseline: str, dataset: str) -> list[dict]:
        """Read compact per-question counters without loading the hop traces."""
        with self._lock:
            exists = self._conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='retrieval_details'"
            ).fetchone()
            if not exists:
                return []
            rows = self._conn.execute(
                "SELECT metrics_json, judgments, requests, input_tokens, output_tokens "
                "FROM retrieval_details WHERE baseline = ? AND dataset = ?",
                (baseline, dataset),
            ).fetchall()
        return [dict(row) for row in rows]

    def sag2_checkpoints(self, dataset: str, qids: Sequence[str]) -> dict[str, dict]:
        """Resume the reader from an atomically committed SAG2 ranking and JEV record."""
        wanted = set(qids)
        with self._lock:
            if not self._conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='retrieval_details'"
            ).fetchone():
                return {}
            rows = self._conn.execute(
                """
                SELECT q.qid, q.ranked_ids, q.ranked_scores, q.retrieve_seconds,
                       d.input_tokens, d.output_tokens
                FROM questions q JOIN retrieval_details d USING (baseline, dataset, qid)
                WHERE q.baseline = 'sag2' AND q.dataset = ? AND q.ranked_ids != '[]'
                """, (dataset,),
            ).fetchall()
        return {
            row["qid"]: {
                "ranked_ids": json.loads(row["ranked_ids"]),
                "scores": json.loads(row["ranked_scores"]),
                "retrieve_seconds": row["retrieve_seconds"],
                "llm_in": row["input_tokens"] or 0,
                "llm_out": row["output_tokens"] or 0,
            }
            for row in rows if row["qid"] in wanted
        }

    def record_failure(
        self,
        baseline: str,
        dataset: str,
        qid: str,
        *,
        error_kind: str,
        error: str,
        retrieve_seconds: float = 0.0,
        reader_seconds: float = 0.0,
        llm_in: int = 0,
        llm_out: int = 0,
        reader_in: int = 0,
        reader_out: int = 0,
        ranked_ids: Sequence[Any] | None = None,
        ranked_scores: Sequence[float] | None = None,
        status: str = FAILED,
    ) -> None:
        now = utcnow()
        with self._lock, self._conn:
            self._conn.execute(
                """
                UPDATE questions SET
                    status = ?, error_kind = ?, last_error = ?,
                    retrieve_seconds = ?, reader_seconds = ?,
                    llm_in = llm_in + ?, llm_out = llm_out + ?,
                    reader_in = reader_in + ?, reader_out = reader_out + ?,
                    ranked_ids = COALESCE(?, ranked_ids),
                    ranked_scores = COALESCE(?, ranked_scores),
                    updated_at = ?
                WHERE baseline = ? AND dataset = ? AND qid = ?
                """,
                (
                    status,
                    error_kind,
                    str(error)[:2000],
                    retrieve_seconds,
                    reader_seconds,
                    llm_in,
                    llm_out,
                    reader_in,
                    reader_out,
                    _dumps(list(ranked_ids)) if ranked_ids is not None else None,
                    _dumps(list(ranked_scores)) if ranked_scores is not None else None,
                    now,
                    baseline,
                    dataset,
                    str(qid),
                ),
            )
            self._conn.execute(
                """
                UPDATE attempts SET status = ?, finished_at = ?,
                       seconds = CASE WHEN phase = 'reader' THEN ? ELSE ? END,
                       error_kind = ?, error = ?
                 WHERE id = (
                    SELECT id FROM attempts
                     WHERE baseline = ? AND dataset = ? AND qid = ?
                     ORDER BY id DESC LIMIT 1)
                """,
                (
                    status,
                    now,
                    reader_seconds,
                    retrieve_seconds + reader_seconds,
                    error_kind,
                    str(error)[:2000],
                    baseline,
                    dataset,
                    str(qid),
                ),
            )

    def reset(
        self,
        baseline: str,
        dataset: str,
        *,
        qids: Sequence[str] | None = None,
        statuses: Iterable[str] = (FAILED, EMPTY),
    ) -> int:
        now = utcnow()
        params: list[Any] = [PENDING, now, baseline, dataset]
        query = (
            "UPDATE questions SET status = ?, updated_at = ? "
            "WHERE baseline = ? AND dataset = ?"
        )
        if qids is not None:
            qids = [str(qid) for qid in qids]
            query += f" AND qid IN ({','.join('?' for _ in qids)})"
            params.extend(qids)
        else:
            statuses = list(statuses)
            query += f" AND status IN ({','.join('?' for _ in statuses)})"
            params.extend(statuses)
        with self._lock, self._conn:
            before = self._conn.total_changes
            self._conn.execute(query, params)
            return self._conn.total_changes - before

    def aggregate(self, baseline: str, dataset: str) -> dict:
        """Means over every finished row; empty answers stay in the denominator."""
        with self._lock:
            row = self._conn.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    SUM(CASE WHEN status = 'answered' THEN 1 ELSE 0 END) AS answered,
                    SUM(CASE WHEN status = 'empty' THEN 1 ELSE 0 END) AS empty,
                    SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END) AS failed,
                    SUM(CASE WHEN status = 'skipped' THEN 1 ELSE 0 END) AS skipped,
                    SUM(CASE WHEN status = 'pending' THEN 1 ELSE 0 END) AS pending,
                    SUM(CASE WHEN status = 'running' THEN 1 ELSE 0 END) AS running,
                    AVG(CASE WHEN status IN ('answered','empty') THEN em END) AS em,
                    AVG(CASE WHEN status IN ('answered','empty') THEN f1 END) AS f1,
                    AVG(CASE WHEN status IN ('answered','empty') THEN r2 END) AS r2,
                    AVG(CASE WHEN status IN ('answered','empty') THEN r5 END) AS r5,
                    AVG(CASE WHEN status IN ('answered','empty') THEN r10 END) AS r10,
                    AVG(CASE WHEN status IN ('answered','empty') THEN ae10 END) AS ae10,
                    AVG(CASE WHEN status IN ('answered','empty') THEN retrieve_seconds END) AS retrieve_seconds,
                    AVG(CASE WHEN status IN ('answered','empty') THEN reader_seconds END) AS reader_seconds,
                    SUM(llm_in) AS llm_in, SUM(llm_out) AS llm_out,
                    SUM(reader_in) AS reader_in, SUM(reader_out) AS reader_out
                FROM questions WHERE baseline = ? AND dataset = ?
                """,
                (baseline, dataset),
            ).fetchone()
        return {key: row[key] for key in row.keys()}

    # -- attempts -------------------------------------------------------------
    def attempts(self, baseline: str, dataset: str, qid: str | None = None) -> list[dict]:
        query = "SELECT * FROM attempts WHERE baseline = ? AND dataset = ?"
        params: list[Any] = [baseline, dataset]
        if qid is not None:
            query += " AND qid = ?"
            params.append(str(qid))
        query += " ORDER BY id"
        with self._lock:
            rows = self._conn.execute(query, params).fetchall()
        return [dict(row) for row in rows]

    # -- builds ---------------------------------------------------------------
    def save_build(
        self,
        baseline: str,
        dataset: str,
        *,
        fingerprint: str,
        status: str,
        seconds: float,
        stats_json: str,
        artifacts: dict,
        error: str = "",
    ) -> None:
        now = utcnow()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO builds
                    (baseline, dataset, fingerprint, status, started_at, finished_at,
                     seconds, stats_json, artifacts_json, error)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (baseline, dataset) DO UPDATE SET
                    fingerprint = excluded.fingerprint,
                    status = excluded.status,
                    finished_at = excluded.finished_at,
                    seconds = excluded.seconds,
                    stats_json = excluded.stats_json,
                    artifacts_json = excluded.artifacts_json,
                    error = excluded.error
                """,
                (baseline, dataset, fingerprint, status, now, now, seconds,
                 stats_json, _dumps(artifacts), error),
            )

    def get_build(self, baseline: str, dataset: str) -> dict | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM builds WHERE baseline = ? AND dataset = ?",
                (baseline, dataset),
            ).fetchone()
        return dict(row) if row else None

    # -- runs -----------------------------------------------------------------
    def start_run(self, run_id: str, command: str, fingerprint: str) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO runs (run_id, started_at, command, config_fingerprint, status) "
                "VALUES (?, ?, ?, ?, 'running')",
                (run_id, utcnow(), command, fingerprint),
            )

    def finish_run(self, run_id: str, status: str, note: str = "") -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE runs SET finished_at = ?, status = ?, note = ? WHERE run_id = ?",
                (utcnow(), status, note, run_id),
            )
