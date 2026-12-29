"""One configured run of the main_table_baselines pipeline, as an importable class.

``Experiment`` is a thin facade over the parts that already exist:

    YAML -> Config -> Pipeline   (build, then retrieve; SQLite journal, workers)
                   -> summary    (journal -> summary.json / summary.csv)
                   -> rerun      (inspect and replay the failed questions)

The class — not the CLI — is the API.  A caller writes::

    from harness.experiment import Experiment

    with Experiment.from_yaml("configs/musique.yaml") as experiment:
        experiment.run()

and a different YAML file is a different experiment with no code change.  The
CLI in ``run_pipeline.py`` is just another caller of the same methods.

Every method returns a process-style code (``0`` ok, non-zero failure) except
``summary`` and ``status``, which return the data they built.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import uuid
from pathlib import Path
from typing import Any, Sequence

from . import rerun as rerun_module
from . import summary as summary_module
from .config import Config, ConfigError, load_config
from .logkit import get_logger, setup_logging
from .pipeline import Pipeline

__all__ = ["Experiment"]


class Experiment:
    """A whole benchmark run: one YAML file, one output directory."""

    def __init__(
        self,
        config: Config | str | Path | None = None,
        *,
        datasets: Sequence[str] | None = None,
        baselines: Sequence[str] | None = None,
        limit: int | None = None,
        concurrency: int | None = None,
        force: bool = False,
        include_empty: bool = False,
        only_failed: bool = False,
        progress_every: int | None = None,
        log_level: str = "INFO",
    ) -> None:
        self.config = config if isinstance(config, Config) else load_config(config)
        self.output_dir = self.config.output_dir()
        setup_logging(self.output_dir / "logs" / "pipeline.log", level=str(log_level).upper())
        self.log = get_logger("experiment")

        self.pipeline = Pipeline(
            self.config,
            datasets=datasets,
            baselines=baselines,
            force_build=force,
            include_empty=include_empty,
            only_failed=only_failed,
            limit=limit,
            concurrency=concurrency,
            progress_every=(progress_every if progress_every is not None
                            else self.config.get("run.progress_every", 25)),
        )
        self.datasets = list(self.pipeline.datasets)
        self.baselines = list(self.pipeline.baselines)
        self.log.info(
            "experiment: config=%s output=%s datasets=%s baselines=%s",
            self.config.source, self.output_dir, self.datasets, self.baselines,
        )

    @classmethod
    def from_yaml(cls, path: str | Path | None = None, **overrides: Any) -> "Experiment":
        """Build an experiment from a YAML file (``None`` uses the default)."""
        return cls(path, **overrides)

    # ---------------------------------------------------------------- lifecycle
    def close(self) -> None:
        self.pipeline.close()

    def __enter__(self) -> "Experiment":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()

    # ------------------------------------------------------------------ stages
    def run(self) -> int:
        """Build every baseline, then answer every question, then summarise."""
        return self._execute("all", "run")

    def build(self) -> int:
        """Only the build stage."""
        return self._execute("build", "build")

    def retrieve(self) -> int:
        """Only the retrieval-and-answer stage."""
        return self._execute("retrieve", "retrieve")

    def rerun(self, *, qids: Sequence[str] | None = None) -> int:
        """Reset failed rows back to pending and replay them."""
        if self.config.get("run.record_settings"):
            self._record_settings()
        touched = rerun_module.reset(
            self.config,
            datasets=self.datasets,
            baselines=self.baselines,
            qids=qids,
            include_empty=self.pipeline.include_empty,
        )
        total = sum(touched.values())
        if not total:
            self.log.info("nothing to replay")
            return 0
        return self._execute("retrieve", "rerun")

    def summary(self) -> dict:
        """Rebuild ``summary.json`` / ``summary.csv`` from the journals."""
        return summary_module.emit(
            self.config, datasets=self.datasets, baselines=self.baselines
        )

    def status(self) -> dict:
        """Report failed questions per dataset/baseline without changing anything."""
        return rerun_module.inspect(
            self.config, datasets=self.datasets, baselines=self.baselines
        )

    # ------------------------------------------------------------------ engine
    def _record_settings(self) -> str:
        """Bind a resumable result directory to the data and settings that produced it."""
        config = self.config.describe()
        sources = {}
        for name in self.datasets:
            spec = self.pipeline.specs[name]
            hashes = {}
            for key in ("questions", "corpus"):
                with open(spec[key], "rb") as stream:
                    hashes[key] = hashlib.file_digest(stream, "sha256").hexdigest()
            sources[name] = {**config["datasets"][name], "sha256": hashes}
        settings = {
            "datasets": sources,
            "baselines": {name: config["baselines"][name] for name in self.baselines},
            "reader": config.get("reader", {}),
            "llm": config.get("llm", {}),
            "retrieval": config.get("retrieval", {}),
        }
        content = json.dumps(settings, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
        target = self.output_dir / "settings.json"
        # Publish a complete snapshot before opening a journal. Concurrent starters
        # must agree on its contents, even if they both observe the first launch.
        if not target.exists():
            with tempfile.NamedTemporaryFile(dir=self.output_dir, mode="w", encoding="utf-8") as stream:
                stream.write(content)
                stream.flush()
                try:
                    os.link(stream.name, target)
                except FileExistsError:
                    pass
        if target.read_text(encoding="utf-8") != content:
            raise ConfigError(f"experiment settings differ from {target}; choose a separate run.output_dir")
        return hashlib.sha256(content.encode()).hexdigest()[:16]

    def _execute(self, stage: str, command: str) -> int:
        """Run one stage under a run id, then refresh the summary."""
        self.pipeline.stage = stage
        run_id = uuid.uuid4().hex[:12]
        fingerprint = (self._record_settings() if self.config.get("run.record_settings")
                       else self.config.fingerprint("llm", "reader", "retrieval"))
        stores = {dataset: self.pipeline.open_store(dataset) for dataset in self.datasets}
        for store in stores.values():
            store.start_run(run_id, command, fingerprint)
        try:
            self.pipeline.run()
        except BaseException as error:
            for store in stores.values():
                store.finish_run(run_id, "failed", str(error)[:500])
            raise
        for store in stores.values():
            store.finish_run(run_id, "ok", "")
        if stage in ("retrieve", "all"):
            self.summary()
        self.log.info("experiment %s finished (run %s)", command, run_id)
        return 0
