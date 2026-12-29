"""Normalized stage statistics.

Every stage of every baseline reports through one abstract type, so a log line
reads the same whether it came from KiRAG or CIRAG.  The type records three
kinds of data and nothing else:

* counters   — how many times something happened (calls, docs, retries, ...)
* gauges     — a level (index size, tokens, questions answered, ...)
* timings    — one sample per event, summarised as n/mean/p50/p95/max

Concrete stages only decide *which rows to show*; collection is shared.
"""

from __future__ import annotations

import math
import statistics
import threading
import time
from abc import ABC, abstractmethod
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, ClassVar

from .logkit import display_width, pad


# ----------------------------------------------------------------------- helpers


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * q
    low, high = math.floor(position), math.ceil(position)
    if low == high:
        return ordered[int(position)]
    weight = position - low
    return ordered[low] + (ordered[high] - ordered[low]) * weight


def latency_summary(values: list[float]) -> dict[str, float] | None:
    """n / mean / p50 / p90 / p95 / max / sum, in the unit the samples carry."""
    if not values:
        return None
    return {
        "n": len(values),
        "mean": statistics.fmean(values),
        "p50": percentile(values, 0.50),
        "p90": percentile(values, 0.90),
        "p95": percentile(values, 0.95),
        "max": max(values),
        "sum": math.fsum(values),
    }


def fmt_int(value: Any) -> str:
    try:
        return f"{int(value):,}"
    except (TypeError, ValueError):
        return str(value)


def fmt_seconds(value: Any) -> str:
    try:
        return f"{float(value):,.2f} s"
    except (TypeError, ValueError):
        return str(value)


def fmt_float(value: Any, digits: int = 4) -> str:
    if value is None:
        return "-"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def fmt_percent(value: Any, digits: int = 2) -> str:
    if value is None:
        return "-"
    try:
        return f"{float(value) * 100:.{digits}f}%"
    except (TypeError, ValueError):
        return str(value)


# ------------------------------------------------------------------------- rows


@dataclass(frozen=True)
class StatRow:
    label: str
    value: Any
    unit: str = ""

    def rendered(self) -> str:
        return f"{self.value} {self.unit}".strip() if self.unit else str(self.value)


@dataclass(frozen=True)
class StatSection:
    title: str
    rows: list[StatRow]

    def __post_init__(self) -> None:
        object.__setattr__(self, "rows", [row for row in self.rows if row is not None])


# ------------------------------------------------------------------------ base


class StageStatistics(ABC):
    """Abstract, normalized statistics for one pipeline stage."""

    stage: ClassVar[str] = "stage"

    def __init__(self, *, label: str = "") -> None:
        self.label = label or self.stage
        self.started_at = time.time()
        self.finished_at: float | None = None
        self._counters: Counter[str] = Counter()
        self._gauges: dict[str, float] = {}
        self._timings: dict[str, list[float]] = defaultdict(list)
        self._tokens: Counter[str] = Counter()
        self._errors: Counter[str] = Counter()
        self._error_samples: list[dict] = []
        self._notes: list[str] = []
        self._lock = threading.RLock()

    # -- recording ------------------------------------------------------------
    def count(self, key: str, n: int | float = 1) -> None:
        with self._lock:
            self._counters[key] += n

    def gauge(self, key: str, value: float) -> None:
        with self._lock:
            self._gauges[key] = float(value)

    def add_gauge(self, key: str, value: float) -> None:
        with self._lock:
            self._gauges[key] = self._gauges.get(key, 0.0) + float(value)

    def timing(self, key: str, seconds: float) -> None:
        with self._lock:
            self._timings[key].append(float(seconds))

    add_time = timing

    def tokens(self, input_tokens: int = 0, output_tokens: int = 0, *, prefix: str = "llm") -> None:
        with self._lock:
            self._tokens[f"{prefix}.input"] += int(input_tokens or 0)
            self._tokens[f"{prefix}.output"] += int(output_tokens or 0)

    def error(self, kind: str, message: str = "", **context: Any) -> None:
        with self._lock:
            self._errors[kind] += 1
            if len(self._error_samples) < 40:
                sample = {"kind": kind, "message": str(message)[:400]}
                sample.update({key: str(value)[:200] for key, value in context.items()})
                self._error_samples.append(sample)

    def note(self, message: str) -> None:
        with self._lock:
            self._notes.append(message)

    def finish(self) -> None:
        if self.finished_at is None:
            self.finished_at = time.time()

    # -- derived --------------------------------------------------------------
    @property
    def elapsed(self) -> float:
        return (self.finished_at or time.time()) - self.started_at

    def counter(self, key: str, default: float = 0) -> float:
        return self._counters.get(key, default)

    def gauge_of(self, key: str, default: float = 0) -> float:
        return self._gauges.get(key, default)

    def tokens_of(self, prefix: str = "llm") -> tuple[int, int]:
        return (
            int(self._tokens.get(f"{prefix}.input", 0)),
            int(self._tokens.get(f"{prefix}.output", 0)),
        )

    def latencies(self, key: str) -> dict[str, float] | None:
        return latency_summary(self._timings.get(key, []))

    # -- required by subclasses ----------------------------------------------
    @abstractmethod
    def sections(self) -> list[StatSection]:
        """Ordered, human-readable sections. The log prints them verbatim."""

    # -- shared output --------------------------------------------------------
    def summary(self) -> dict:
        timings = {
            key: latency_summary(values) for key, values in self._timings.items() if values
        }
        return {
            "stage": self.stage,
            "label": self.label,
            "started_at": round(self.started_at, 3),
            "finished_at": round(self.finished_at, 3) if self.finished_at else None,
            "elapsed_s": round(self.elapsed, 3),
            "counters": dict(self._counters),
            "gauges": dict(self._gauges),
            "tokens": dict(self._tokens),
            "timings": timings,
            "errors": dict(self._errors),
            "error_samples": list(self._error_samples),
            "notes": list(self._notes),
        }

    def render(self, *, indent: int = 0, label_width: int | None = None) -> list[str]:
        lines: list[str] = []
        prefix = " " * indent
        for section in self.sections():
            lines.append(f"{prefix}{section.title}")
            if not section.rows:
                lines.append(f"{prefix}    (none)")
                continue
            width = label_width or max(display_width(row.label) for row in section.rows)
            for row in section.rows:
                value = row.rendered()
                lines.append(f"{prefix}    {pad(row.label, width)}   {value}")
        return lines


# ------------------------------------------------------------------------ build


class BuildStatistics(StageStatistics):
    """What it cost to turn a corpus into a retrievable index."""

    stage = "build"

    def sections(self) -> list[StatSection]:
        llm_in, llm_out = self.tokens_of("llm")
        embed_in, embed_out = self.tokens_of("embed")
        llm_calls = self.counter("llm.calls")
        embed_calls = self.counter("embed.calls")

        overview = StatSection(
            "构建总览 / build overview",
            [
                StatRow("状态 status", self.counter("build.ok") and "ok" or ("failed" if self.counter("build.failed") else "ok")),
                StatRow("墙钟耗时 wall clock", fmt_seconds(self.elapsed)),
                StatRow("语料文档数 documents", fmt_int(self.gauge_of("corpus.documents"))),
                StatRow("知识图谱实体 entities", fmt_int(self.gauge_of("index.entities"))),
                StatRow("知识图谱三元组 triples", fmt_int(self.gauge_of("index.triples"))),
                StatRow("索引事实 facts", fmt_int(self.gauge_of("index.facts"))),
                StatRow("索引大小 index size", f"{self.gauge_of('index.bytes') / 1024 / 1024:,.1f} MB"),
                StatRow("缓存命中 cache hits", fmt_int(self.counter("cache.hits"))),
                StatRow("缓存未命中 cache misses", fmt_int(self.counter("cache.misses"))),
            ],
        )
        llm = StatSection(
            "LLM 消耗 / language model",
            [
                StatRow("调用次数 calls", fmt_int(llm_calls)),
                StatRow("输入 token input", fmt_int(llm_in)),
                StatRow("输出 token output", fmt_int(llm_out)),
                StatRow("合计 token total", fmt_int(llm_in + llm_out)),
                StatRow("平均输入 token/call", fmt_float(llm_in / llm_calls if llm_calls else 0, 1)),
                StatRow("平均输出 token/call", fmt_float(llm_out / llm_calls if llm_calls else 0, 1)),
                StatRow("平均时延 mean latency", fmt_seconds((self.latencies("llm.latency") or {}).get("mean", 0))),
                StatRow("P95 时延 p95 latency", fmt_seconds((self.latencies("llm.latency") or {}).get("p95", 0))),
            ],
        )
        embedding = StatSection(
            "嵌入消耗 / embeddings",
            [
                StatRow("请求次数 calls", fmt_int(embed_calls)),
                StatRow("编码文本数 texts", fmt_int(self.counter("embed.texts"))),
                StatRow("批次数 batches", fmt_int(self.counter("embed.batches"))),
                StatRow("输入 token input", fmt_int(embed_in)),
                StatRow("向量维度 dims", fmt_int(self.gauge_of("embed.dims"))),
                StatRow("平均时延 mean latency", fmt_seconds((self.latencies("embed.latency") or {}).get("mean", 0))),
            ],
        )
        reliability = StatSection(
            "重试与错误 / reliability",
            [
                StatRow("重试次数 retries", fmt_int(self.counter("retry.retries"))),
                StatRow("失败调用 failed calls", fmt_int(sum(self._errors.values()))),
                *[
                    StatRow(f"  {kind}", fmt_int(count))
                    for kind, count in sorted(self._errors.items(), key=lambda item: -item[1])
                ],
            ],
        )
        artifacts = StatSection(
            "构建产物 / artifacts",
            [StatRow(f"  {key[len('artifact.'):]}", f"{value / 1024 / 1024:,.1f} MB")
             for key, value in sorted(self._gauges.items()) if key.startswith("artifact.")],
        )
        notes = StatSection("备注 / notes", [StatRow(f"  {note}", "") for note in self._notes])
        sections = [overview, llm, embedding, reliability, artifacts, notes]
        return [section for section in sections if section.rows]


# -------------------------------------------------------------------- retrieval


class RetrievalStatistics(StageStatistics):
    """Throughput, latency and failures of the answer stage."""

    stage = "retrieval"

    def sections(self) -> list[StatSection]:
        llm_in, llm_out = self.tokens_of("llm")
        reader_in, reader_out = self.tokens_of("reader")
        questions = max(self.counter("questions.total"), 1)
        answered = self.counter("questions.answered")
        empty = self.counter("questions.empty")
        failed = self.counter("questions.failed")
        skipped = self.counter("questions.skipped")
        pending = self.counter("questions.pending")
        scored = answered + empty

        overview = StatSection(
            "检索回答总览 / retrieval overview",
            [
                StatRow("题目总数 questions", fmt_int(self.counter("questions.total"))),
                StatRow("已回答 answered", fmt_int(answered)),
                StatRow("空答案 empty", fmt_int(empty)),
                StatRow("失败 failed", fmt_int(failed)),
                StatRow("跳过 skipped", fmt_int(skipped)),
                StatRow("待处理 pending", fmt_int(pending)),
                StatRow("完成率 completion", fmt_percent(scored / questions)),
                StatRow("墙钟耗时 wall clock", fmt_seconds(self.elapsed)),
                StatRow("平均每题耗时 mean/question", fmt_seconds(self.elapsed / questions)),
            ],
        )
        latency = StatSection(
            "时延分布 / latency",
            [
                StatRow("基线检索均值 baseline mean", fmt_seconds((self.latencies("baseline.seconds") or {}).get("mean", 0))),
                StatRow("基线检索 P50 / P95 / max", " / ".join(
                    fmt_seconds((self.latencies("baseline.seconds") or {}).get(key, 0))
                    for key in ("p50", "p95", "max"))),
                StatRow("阅读器均值 reader mean", fmt_seconds((self.latencies("reader.seconds") or {}).get("mean", 0))),
                StatRow("阅读器 P50 / P95 / max", " / ".join(
                    fmt_seconds((self.latencies("reader.seconds") or {}).get(key, 0))
                    for key in ("p50", "p95", "max"))),
                StatRow("端到端均值 end-to-end mean", fmt_seconds((self.latencies("question.seconds") or {}).get("mean", 0))),
                StatRow("端到端 P95 end-to-end P95", fmt_seconds((self.latencies("question.seconds") or {}).get("p95", 0))),
            ],
        )
        llm = StatSection(
            "LLM 消耗 / language model",
            [
                StatRow("调用次数 calls", fmt_int(self.counter("llm.calls"))),
                StatRow("失败调用 failed calls", fmt_int(self.counter("llm.failures"))),
                StatRow("输入 token input", fmt_int(llm_in)),
                StatRow("输出 token output", fmt_int(llm_out)),
                StatRow("合计 token total", fmt_int(llm_in + llm_out)),
                StatRow("平均每题输入 token/question", fmt_float(llm_in / questions, 1)),
                StatRow("平均每题输出 token/question", fmt_float(llm_out / questions, 1)),
                StatRow("平均每题合计 token/question", fmt_float((llm_in + llm_out) / questions, 1)),
            ],
        )
        reader = StatSection(
            "阅读器 / reader",
            [
                StatRow("调用次数 calls", fmt_int(self.counter("reader.calls"))),
                StatRow("输入 token input", fmt_int(reader_in)),
                StatRow("输出 token output", fmt_int(reader_out)),
                StatRow("平均每题输入 token/question", fmt_float(reader_in / questions, 1)),
                StatRow("平均每题输出 token/question", fmt_float(reader_out / questions, 1)),
                StatRow("平均证据段数 evidence/question", fmt_float(self.gauge_of("reader.evidence") / questions, 2)),
            ],
        )
        quality = StatSection(
            "答案质量 / answer quality",
            [
                StatRow("已评分题数 scored", fmt_int(self.counter("scored.questions"))),
                StatRow("EM 均值", fmt_float(self.gauge_of("score.em.mean"))),
                StatRow("F1 均值", fmt_float(self.gauge_of("score.f1.mean"))),
                StatRow("R@2 均值", fmt_float(self.gauge_of("score.r2.mean"))),
                StatRow("R@5 均值", fmt_float(self.gauge_of("score.r5.mean"))),
                StatRow("R@10 均值", fmt_float(self.gauge_of("score.r10.mean"))),
                StatRow("AE@10 均值", fmt_float(self.gauge_of("score.ae10.mean"))),
            ],
        )
        failures = StatSection(
            "失败与重试 / failures",
            [
                StatRow("重试次数 retries", fmt_int(self.counter("retry.retries"))),
                *[
                    StatRow(f"  {kind}", fmt_int(count))
                    for kind, count in sorted(self._errors.items(), key=lambda item: -item[1])
                ],
            ],
        )
        notes = StatSection("备注 / notes", [StatRow(f"  {note}", "") for note in self._notes])
        sections = [overview, latency, llm, reader, quality, failures, notes]
        return [section for section in sections if section.rows]


# ------------------------------------------------------------------------ group


class StatisticsBook:
    """All stage statistics of a run, keyed by (baseline, dataset, stage)."""

    def __init__(self) -> None:
        self._entries: dict[tuple[str, str, str], StageStatistics] = {}

    def register(self, baseline: str, dataset: str, stats: StageStatistics) -> StageStatistics:
        self._entries[(baseline, dataset, stats.stage)] = stats
        return stats

    def get(self, baseline: str, dataset: str, stage: str) -> StageStatistics | None:
        return self._entries.get((baseline, dataset, stage))

    def items(self):
        for key in sorted(self._entries):
            yield key, self._entries[key]

    def to_dict(self) -> dict:
        book: dict[str, dict[str, dict]] = {}
        for (baseline, dataset, stage), stats in self.items():
            book.setdefault(baseline, {}).setdefault(dataset, {})[stage] = stats.summary()
        return book
