"""The pipeline.

Two stages, in this order and never interleaved:

1. **build** — every baseline turns every selected corpus into its own index
   under ``baselines/adapters/<baseline>/caches/<dataset>``.  A failed build is
   recorded and skipped, not fatal.
2. **retrieve** — every question goes through the baseline's retrieval worker,
   the shared reader answers from the top-k evidence, and the row is written to
   the dataset's SQLite journal. A service-wide failure stops the queue.

Both stages are resumable: the journal is the source of truth, and a build is
skipped when its fingerprint still matches.
"""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Sequence

from .baselines import BaselineAdapter
from .config import Config, ConfigError, embedding_settings, llm_settings
from .datasets import DatasetBundle, load_bundle, specs_from_config
from .logkit import banner, get_logger, log_rows, setup_logging
from .metrics import answer_metrics, retrieval_metrics
from .reader import Reader
from .retry import EndpointError, FatalError, RetriesExhausted, bind_stats
from .stats import BuildStatistics, RetrievalStatistics, StatisticsBook, fmt_int, fmt_seconds
from .store import ANSWERED, EMPTY, FAILED, PENDING, RUNNING, SKIPPED, QuestionStore

K_LIST = (1, 2, 5, 10)
AE_K = 10


class Pipeline:
    def __init__(
        self,
        config: Config,
        *,
        datasets: Sequence[str] | None = None,
        baselines: Sequence[str] | None = None,
        stage: str = "all",
        force_build: bool = False,
        include_empty: bool = False,
        only_failed: bool = False,
        limit: int | None = None,
        concurrency: int | None = None,
        progress_every: int = 25,
    ) -> None:
        self.config = config
        self.log = get_logger("pipeline")
        self.stage = stage
        self.force_build = force_build
        self.include_empty = include_empty
        self.only_failed = only_failed
        self.limit = limit
        self.progress_every = max(1, int(progress_every))

        available_datasets = list(config.section("datasets"))
        available_baselines = list(config.section("baselines"))
        # A YAML may narrow the experiment itself, so a small file can extend the
        # shared one and still run just its own slice.
        selected_datasets = datasets if datasets is not None else config.get("run.datasets")
        selected_baselines = baselines if baselines is not None else config.get("run.baselines")
        self.datasets = list(selected_datasets or available_datasets)
        self.baselines = list(selected_baselines or available_baselines)
        unknown = [name for name in self.datasets if name not in available_datasets]
        if unknown:
            raise ConfigError(f"unknown datasets: {unknown}; configured: {available_datasets}")
        unknown = [name for name in self.baselines if name not in available_baselines]
        if unknown:
            raise ConfigError(f"unknown baselines: {unknown}; configured: {available_baselines}")

        self.specs = {spec["name"]: spec for spec in specs_from_config(config)}
        self.output_dir = config.output_dir()
        self.concurrency = int(
            concurrency if concurrency is not None else config.get("run.concurrency", 8)
        )
        self.candidate_k = int(config.get("retrieval.candidate_k", 100))
        self.book = StatisticsBook()
        self._stores: dict[str, QuestionStore] = {}
        self._stores_lock = threading.Lock()

    # ---------------------------------------------------------------- plumbing
    def dataset_dir(self, dataset: str) -> Path:
        path = self.output_dir / dataset
        (path / "logs").mkdir(parents=True, exist_ok=True)
        return path

    def open_store(self, dataset: str) -> QuestionStore:
        with self._stores_lock:
            store = self._stores.get(dataset)
            if store is None:
                store = QuestionStore(self.dataset_dir(dataset) / "state.sqlite3")
                self._stores[dataset] = store
            return store

    def close(self) -> None:
        for store in self._stores.values():
            store.close()
        self._stores.clear()

    def __enter__(self) -> "Pipeline":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()

    def _enter_dataset(self, dataset: str) -> None:
        setup_logging(self.dataset_dir(dataset) / "logs" / "pipeline.log", level="INFO")
        banner(self.log, f"数据集 / DATASET: {dataset}")

    # ------------------------------------------------------------------ header
    def log_header(self) -> None:
        banner(self.log, "main_table_baselines · 主表基线评测流水线")
        reader_model = "(unset)"
        reader_url = "(unset)"
        try:
            settings = llm_settings(self.config, "llm")
            reader_model = settings["model"]
            reader_url = settings["base_url"]
        except ConfigError:
            pass
        embedding_model = "(unset)"
        try:
            embedding_model = embedding_settings(self.config)["model"]
        except ConfigError:
            pass
        rows = [
            ("配置文件 config", str(self.config.source)),
            ("输出目录 output", str(self.output_dir)),
            ("状态库 state", "每数据集 state.sqlite3"),
            ("数据集 datasets", ", ".join(self.datasets)),
            ("基线 baselines", ", ".join(self.baselines)),
            ("阶段 stage", self.stage),
            ("LLM 模型", f"{reader_model} @ {reader_url}"),
            ("嵌入模型", embedding_model),
            ("阅读器 top-k", ", ".join(
                f"{name}={self.specs[name].get('reader_top_k', 10)}" for name in self.datasets)),
            ("召回指标", ", ".join(
                f"{name}={'on' if self.specs[name].get('retrieval_metrics', True) else 'off'}"
                for name in self.datasets)),
            ("并发 concurrency", self.concurrency),
            ("候选文档 candidate_k", self.candidate_k),
            ("构建指纹", self.config.fingerprint("llm", "embedding", "retrieval")),
        ]
        log_rows(self.log, rows)
        for name in self.baselines:
            try:
                baseline = BaselineAdapter(self.config, name)
            except ConfigError as error:
                self.log.warning("baseline %s is not usable: %s", name, error)
                continue
            log_rows(self.log, [
                (f"  {name} 仓库", str(baseline.repo)),
                (f"  {name} 解释器", " ".join(baseline._command[:1])),
                (f"  {name} 缓存", str(baseline.cache_dir)),
                (f"  {name} 并发 worker", str(baseline.parallel_workers)),
            ])

    # ------------------------------------------------------------------- stage 1
    def build_stage(self) -> None:
        banner(self.log, "阶段 1/2 · 构建 / BUILD STAGE")
        for dataset in self.datasets:
            self._enter_dataset(dataset)
            spec = self.specs[dataset]
            bundle = load_bundle(spec)
            self.log_dataset(dataset, spec, bundle)
            for baseline_name in self.baselines:
                try:
                    self.build_one(dataset, spec, baseline_name)
                except ConfigError as error:
                    self.log.error("[build] %s/%s skipped: %s", baseline_name, dataset, error)
            del bundle

    def log_dataset(self, dataset: str, spec: dict, bundle: DatasetBundle) -> None:
        self.log.info(
            "语料 corpus: %s 段 -> %s 个唯一文档 | 问题 questions: %s | kind=%s",
            fmt_int(bundle.stats.get("corpus_rows")),
            fmt_int(len(bundle.documents)),
            fmt_int(len(bundle.questions)),
            bundle.kind,
        )
        self.log.info(
            "每题 gold 文档数分布: %s | gold 未匹配: %s（%s 题）| 无 gold: %s",
            bundle.stats.get("gold_per_question"),
            fmt_int(bundle.stats.get("gold_text_missing")),
            fmt_int(bundle.stats.get("questions_with_missing_gold")),
            fmt_int(bundle.stats.get("without_gold")),
        )

    def build_one(self, dataset: str, spec: dict, baseline_name: str) -> bool:
        baseline = BaselineAdapter(self.config, baseline_name)
        store = self.open_store(dataset)
        fingerprint = baseline.build_fingerprint(spec)
        record = store.get_build(baseline_name, dataset)
        if (
            record
            and record.get("status") == "ok"
            and record.get("fingerprint") == fingerprint
            and not self.force_build
        ):
            self.log.info(
                "[build] %s/%s: 缓存命中，跳过（fingerprint %s, %.0fs）",
                baseline_name, dataset, fingerprint, float(record.get("seconds") or 0),
            )
            return True

        stats = self.book.register(
            baseline_name, dataset, BuildStatistics(label=f"{baseline_name}/{dataset}")
        )
        banner(self.log, f"构建 / BUILD · {baseline_name} × {dataset}")
        self.log.info("[build] fingerprint=%s cache=%s", fingerprint, baseline.cache_path(dataset))
        log_path = self.dataset_dir(dataset) / "logs" / f"{baseline_name}.build.log"
        status, error, artifacts = "ok", "", {}
        try:
            with bind_stats(stats):
                result, usage = baseline.build_retryable(
                    spec, fingerprint=fingerprint, log_path=log_path
                )
            self.apply_usage(stats, usage)
            artifacts = self.apply_build_result(stats, result)
            stats.count("build.ok")
        except RetriesExhausted as exc:
            status, error = "failed", str(exc)
            stats.count("build.failed")
            stats.error(exc.root_kind, str(exc))
        except BaseException as exc:  # noqa: BLE001 - skip this build, keep the run alive
            status, error = "failed", f"{type(exc).__name__}: {exc}"
            stats.count("build.failed")
            stats.error(getattr(exc, "kind", type(exc).__name__), str(exc))
        stats.finish()

        for line in stats.render():
            self.log.info(line)
        store.save_build(
            baseline_name,
            dataset,
            fingerprint=fingerprint,
            status=status,
            seconds=stats.elapsed,
            stats_json=json.dumps(stats.summary(), ensure_ascii=False, default=str),
            artifacts=artifacts,
            error=error,
        )
        if status != "ok":
            self.log.error("[build] %s/%s failed: %s", baseline_name, dataset, error)
        return status == "ok"

    @staticmethod
    def apply_usage(stats: BuildStatistics, usage: dict) -> None:
        stats.count("llm.calls", usage.get("llm.calls", 0))
        stats.tokens(usage.get("llm.input", 0), usage.get("llm.output", 0), prefix="llm")
        stats.count("embed.calls", usage.get("embed.calls", 0))
        stats.count("embed.texts", usage.get("embed.texts", 0))
        stats.tokens(usage.get("embed.input", 0), 0, prefix="embed")

    @staticmethod
    def apply_build_result(stats: BuildStatistics, result: dict) -> dict:
        counters = result.get("counters") or {}
        stats.gauge("corpus.documents", counters.get("documents", 0))
        stats.gauge("index.entities", counters.get("entities", 0))
        stats.gauge("index.triples", counters.get("triples", 0))
        stats.gauge("index.facts", counters.get("facts", 0))
        stats.count("cache.hits", counters.get("cache_hits", 0))
        stats.count("cache.misses", counters.get("cache_misses", 0))
        if counters.get("build_seconds") is not None:
            stats.gauge("worker.seconds", counters["build_seconds"])

        artifacts = result.get("artifacts") or {}
        total = 0
        for name, size in artifacts.items():
            size = int(size or 0)
            stats.gauge(f"artifact.{name}", size)
            total += size
        stats.gauge("index.bytes", total)
        for note in result.get("notes") or []:
            stats.note(str(note))
        return artifacts

    # ------------------------------------------------------------------- stage 2
    def retrieve_stage(self) -> None:
        banner(self.log, "阶段 2/2 · 检索与回答 / RETRIEVAL STAGE")
        for dataset in self.datasets:
            self._enter_dataset(dataset)
            spec = self.specs[dataset]
            bundle = load_bundle(spec)
            for baseline_name in self.baselines:
                try:
                    self.retrieve_one(dataset, spec, bundle, baseline_name)
                except ConfigError as error:
                    self.log.error("[retrieve] %s/%s skipped: %s", baseline_name, dataset, error)
            del bundle

    def reader_settings(self, spec: dict) -> dict:
        base = llm_settings(self.config, "llm")
        overlay = dict(self.config.section("reader"))
        settings = {**base, **overlay}
        settings["top_k"] = int(spec.get("reader_top_k", overlay.get("top_k", 10)))
        for key in ("base_url", "model"):
            if not settings.get(key):
                raise ConfigError(f"reader.{key} is empty")
        return settings

    def retrieve_one(
        self,
        dataset: str,
        spec: dict,
        bundle: DatasetBundle,
        baseline_name: str,
    ) -> None:
        banner(self.log, f"检索与回答 / RETRIEVE · {baseline_name} × {dataset}")
        store = self.open_store(dataset)
        record = store.get_build(baseline_name, dataset)
        if not record or record.get("status") != "ok":
            self.log.warning(
                "[retrieve] %s/%s: 没有可用的构建（先运行 build）；跳过", baseline_name, dataset
            )
            return

        registered = store.register_questions(
            baseline_name, dataset, [question.as_dict() for question in bundle.questions]
        )
        if registered:
            self.log.info(
                "[retrieve] 题库登记 %s 题（新增/更新 %s）", fmt_int(len(bundle.questions)), fmt_int(registered)
            )

        counts = store.status_counts(baseline_name, dataset)
        pending = store.pending_qids(
            baseline_name,
            dataset,
            include_empty=self.include_empty,
            only_failed=self.only_failed,
        )
        if self.limit:
            pending = pending[: self.limit]

        stats = self.book.register(
            baseline_name, dataset, RetrievalStatistics(label=f"{baseline_name}/{dataset}")
        )
        total_registered = sum(
            counts.get(status, 0) for status in (PENDING, RUNNING, ANSWERED, EMPTY, FAILED, SKIPPED)
        )
        stats.count("questions.total", total_registered)
        stats.count("questions.answered", counts.get(ANSWERED, 0))
        stats.count("questions.empty", counts.get(EMPTY, 0))
        stats.count("questions.failed", counts.get(FAILED, 0))
        stats.count("questions.skipped", counts.get(SKIPPED, 0))
        stats.count("questions.pending", len(pending))

        total = len(pending)
        self.log.info(
            "[retrieve] 已登记 %s 题；本次处理 %s 题（answered=%s, empty=%s, failed=%s）",
            fmt_int(total_registered), fmt_int(total),
            fmt_int(counts.get(ANSWERED, 0)), fmt_int(counts.get(EMPTY, 0)),
            fmt_int(counts.get(FAILED, 0)),
        )
        if not pending:
            stats.finish()
            for line in stats.render():
                self.log.info(line)
            return

        questions = {question.qid: question for question in bundle.questions}
        missing = [qid for qid in pending if qid not in questions]
        if missing:
            raise FatalError(f"{dataset}: {len(missing)} journal qids are not in the dataset")
        reader = Reader(self.reader_settings(spec))
        checkpoints = store.sag2_checkpoints(dataset, pending) if baseline_name == "sag2" else {}
        if checkpoints:
            self.log.info("[retrieve] %s questions resume at the reader", len(checkpoints))
        worker_session = nullcontext()
        if len(checkpoints) < len(pending):
            baseline = BaselineAdapter(self.config, baseline_name)
            worker_session = baseline.open_session(spec, log_dir=self.dataset_dir(dataset) / "logs")

        started = time.perf_counter()
        done = 0
        done_lock = threading.Lock()
        stop = threading.Event()

        def process(qid: str) -> None:
            if stop.is_set():
                return
            try:
                self.answer_one(
                    store=store, baseline_name=baseline_name, dataset=dataset, spec=spec,
                    bundle=bundle, session=session, reader=reader, question=questions[qid],
                    stats=stats, checkpoint=checkpoints.get(qid),
                )
            except EndpointError:
                # Signal the other threads before this thread takes another qid.
                stop.set()
                raise

        with worker_session as session:
            if session is not None:
                self.log.info(
                    "[retrieve] %s workers started (parallel=%d, timeout=%.0fs)",
                    baseline_name, baseline.parallel_workers, baseline.retrieve_timeout,
                )
            with ThreadPoolExecutor(max_workers=min(self.concurrency, total)) as pool:
                futures = {pool.submit(process, qid): qid for qid in pending}
                for future in as_completed(futures):
                    qid = futures[future]
                    try:
                        future.result()
                    except EndpointError:
                        raise
                    except BaseException as exc:  # noqa: BLE001 - never lose the loop
                        self.log.exception("[retrieve] %s/%s: unhandled error", baseline_name, qid)
                        stats.error(getattr(exc, "kind", type(exc).__name__), str(exc))
                        store.record_failure(
                            baseline_name, dataset, qid,
                            error_kind=getattr(exc, "kind", type(exc).__name__),
                            error=str(exc),
                        )
                        stats.count("questions.failed")
                    with done_lock:
                        done += 1
                        current = done
                    if current % self.progress_every == 0 or current == total:
                        elapsed = time.perf_counter() - started
                        rate = current / elapsed if elapsed > 0 else 0.0
                        eta = (total - current) / rate if rate > 0 else 0.0
                        self.log.info(
                            "[retrieve] progress %d/%d (%.1f q/min, elapsed %.1f min, eta %.1f min)",
                            current, total, rate * 60, elapsed / 60, eta / 60,
                        )
        stats.finish()
        stats.gauge("retrieval.wall_seconds", time.perf_counter() - started)
        for line in stats.render():
            self.log.info(line)

    def answer_one(
        self,
        *,
        store: QuestionStore,
        baseline_name: str,
        dataset: str,
        spec: dict,
        bundle: DatasetBundle,
        session: Any,
        reader: Reader,
        question: Any,
        stats: RetrievalStatistics,
        checkpoint: dict | None = None,
    ) -> None:
        with bind_stats(stats):
            qid = question.qid
            attempt = store.mark_running(baseline_name, dataset, qid,
                                         phase="reader" if checkpoint else "retrieve")
            started = time.perf_counter()
            retrieve_seconds = 0.0
            reader_seconds = 0.0
            llm_in = llm_out = 0

            # -- retrieval ----------------------------------------------------
            clock = time.perf_counter()
            try:
                if checkpoint is None:
                    result, usage = session.retrieve(qid, question.question, top_k=self.candidate_k)
                    retrieve_seconds = time.perf_counter() - clock
                    llm_in = int(usage.get("llm.input", 0))
                    llm_out = int(usage.get("llm.output", 0))
                    stats.count("llm.calls", usage.get("llm.calls", 0))
                    stats.tokens(llm_in, llm_out, prefix="llm")
                    stats.count("embed.calls", usage.get("embed.calls", 0))
                    stats.count("embed.texts", usage.get("embed.texts", 0))
                else:
                    result = checkpoint
                    retrieve_seconds = checkpoint["retrieve_seconds"]
            except RetriesExhausted as exc:
                self.fail(
                    stats, store, baseline_name, dataset, qid,
                    kind=exc.root_kind, error=str(exc),
                    retrieve_seconds=time.perf_counter() - clock,
                )
                return
            except BaseException as exc:  # noqa: BLE001
                self.fail(
                    stats, store, baseline_name, dataset, qid,
                    kind=getattr(exc, "kind", type(exc).__name__), error=str(exc),
                    retrieve_seconds=time.perf_counter() - clock,
                )
                if isinstance(exc, EndpointError):
                    raise
                return

            ranked_ids = self._ranked_ids(result, bundle)
            evidence_ids = ranked_ids[: int(spec.get("reader_top_k", 10))]
            ranked_scores = result.get("scores") or []
            # Baselines may expose richer per-question traces, for example
            # SAG2's JEV usage. Persist these immediately after retrieval so
            # reader failures still leave an auditable retrieval record.
            details = result.get("details")
            metrics = retrieval_metrics(
                question.gold_doc_ids,
                ranked_ids,
                K_LIST,
                AE_K,
                enabled=bool(spec.get("retrieval_metrics", True)),
            )
            if isinstance(details, dict):
                store.record_retrieval_details(
                    baseline_name,
                    dataset,
                    qid,
                    attempt=attempt,
                    details=details,
                    metrics=metrics,
                    ranked_ids=ranked_ids,
                    ranked_scores=ranked_scores,
                    evidence_ids=evidence_ids,
                    retrieve_seconds=retrieve_seconds,
                )
            if not ranked_ids:
                self.fail(
                    stats, store, baseline_name, dataset, qid,
                    kind="empty_ranking",
                    error=f"baseline returned no usable document ids: {str(result)[:300]}",
                    retrieve_seconds=retrieve_seconds, llm_in=llm_in, llm_out=llm_out,
                )
                return

            # -- answer -------------------------------------------------------
            evidence = [bundle.documents[doc_id].full_text for doc_id in evidence_ids]
            clock = time.perf_counter()
            try:
                reply = reader.answer(question.question, evidence)
                reader_seconds = time.perf_counter() - clock
            except BaseException as exc:  # noqa: BLE001
                self.fail(
                    stats, store, baseline_name, dataset, qid,
                    kind=getattr(exc, "kind", type(exc).__name__), error=str(exc),
                    retrieve_seconds=retrieve_seconds, reader_seconds=time.perf_counter() - clock,
                    llm_in=llm_in, llm_out=llm_out,
                    ranked_ids=ranked_ids,
                )
                return

            stats.count("reader.calls")
            stats.count("reader.attempts", reply.attempts)
            stats.tokens(reply.input_tokens, reply.output_tokens, prefix="reader")
            stats.add_gauge("reader.evidence", reply.evidence_count)

            if reply.format_failed:
                self.fail(
                    stats, store, baseline_name, dataset, qid,
                    kind="format", error="model output had no 'Answer:' line after retries",
                    retrieve_seconds=retrieve_seconds, reader_seconds=reader_seconds,
                    llm_in=llm_in, llm_out=llm_out,
                    reader_in=reply.input_tokens, reader_out=reply.output_tokens,
                    ranked_ids=ranked_ids,
                )
                return

            # -- score --------------------------------------------------------
            metrics.update(answer_metrics(reply.prediction, question.gold_answers, spec["kind"]))
            status = ANSWERED if reply.prediction.strip() else EMPTY

            store.record_success(
                baseline_name, dataset, qid,
                status=status,
                prediction=reply.prediction,
                raw_output=reply.raw,
                ranked_ids=ranked_ids,
                ranked_scores=ranked_scores,
                evidence_ids=evidence_ids,
                metrics=metrics,
                retrieve_seconds=retrieve_seconds,
                reader_seconds=reader_seconds,
                llm_in=checkpoint["llm_in"] if checkpoint else llm_in,
                llm_out=checkpoint["llm_out"] if checkpoint else llm_out,
                reader_in=reply.input_tokens,
                reader_out=reply.output_tokens,
            )

            total_seconds = time.perf_counter() - started
            stats.count("questions.answered" if status == ANSWERED else "questions.empty")
            stats.timing("baseline.seconds", retrieve_seconds)
            stats.timing("reader.seconds", reader_seconds)
            stats.timing("question.seconds", total_seconds)
            if status == EMPTY:
                stats.count("answers.empty")

    @staticmethod
    def _ranked_ids(result: dict, bundle: DatasetBundle) -> list[int]:
        raw = result.get("ranked_ids") or []
        ids: list[int] = []
        limit = len(bundle.documents)
        for item in raw:
            try:
                doc_id = int(item)
            except (TypeError, ValueError):
                continue
            if 0 <= doc_id < limit and doc_id not in ids:
                ids.append(doc_id)
        return ids

    def fail(
        self,
        stats: RetrievalStatistics,
        store: QuestionStore,
        baseline_name: str,
        dataset: str,
        qid: str,
        *,
        kind: str,
        error: str,
        retrieve_seconds: float = 0.0,
        reader_seconds: float = 0.0,
        llm_in: int = 0,
        llm_out: int = 0,
        reader_in: int = 0,
        reader_out: int = 0,
        ranked_ids: Sequence[int] | None = None,
    ) -> None:
        stats.count("questions.failed")
        stats.error(kind, error, qid=qid)
        if retrieve_seconds:
            stats.timing("baseline.seconds", retrieve_seconds)
        if reader_seconds:
            stats.timing("reader.seconds", reader_seconds)
        store.record_failure(
            baseline_name, dataset, qid,
            error_kind=kind,
            error=error,
            retrieve_seconds=retrieve_seconds,
            reader_seconds=reader_seconds,
            llm_in=llm_in,
            llm_out=llm_out,
            reader_in=reader_in,
            reader_out=reader_out,
            ranked_ids=ranked_ids,
        )
        self.log.debug("[retrieve] %s/%s failed (%s): %s", baseline_name, qid, kind, error)

    # --------------------------------------------------------------------- run
    def run(self) -> dict:
        started = time.perf_counter()
        self.log_header()
        if self.stage in ("build", "all"):
            self.build_stage()
        if self.stage in ("retrieve", "all"):
            self.retrieve_stage()
        elapsed = time.perf_counter() - started
        banner(self.log, f"流水线结束 / PIPELINE DONE · {fmt_seconds(elapsed)}")
        return self.book.to_dict()
