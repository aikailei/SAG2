"""Adapters for the baseline repositories (KiRAG, CIRAG, SAG2).

Both baselines are opaque subprocesses.  This module owns their lifecycle —
spawning, the build step, a small pool of retrieval workers, replacement after a
crash — and nothing about their algorithms.  A new repository is onboarded by
writing a worker script and adding a block to ``pipeline.yaml``; no code here
changes.
"""

from __future__ import annotations

import hashlib
import json
import os
import queue
import threading
from pathlib import Path
from typing import Any

from ..config import Config, ConfigError, embedding_settings, llm_settings
from ..retry import RetryPolicy, TimeoutError_, WorkerCrashed, retryable
from ..worker import WorkerProcess


class BaselineAdapter:
    """Configuration plus process management for one baseline repository."""

    def __init__(self, config: Config, name: str) -> None:
        self.config = config
        self.name = name
        block = config.section(f"baselines.{name}")
        if not block:
            raise ConfigError(f"baselines.{name} is not configured")

        self.repo = config.path(block["repo"]) if block.get("repo") else None
        if self.repo is None or not self.repo.is_dir():
            raise ConfigError(f"baselines.{name}.repo does not exist: {self.repo}")

        self.worker_script = config.path(block["worker"])
        if not self.worker_script.is_file():
            raise ConfigError(f"baselines.{name}.worker does not exist: {self.worker_script}")

        self.cache_dir = config.path(block.get("cache_dir", f"baselines/adapters/{name}/caches"))
        self.options = dict(block.get("options") or {})
        self.build_timeout = float(block.get("build_timeout_s", 21600))
        self.retrieve_timeout = float(block.get("retrieve_timeout_s", 900))
        self.startup_timeout = float(block.get("startup_timeout_s", 900))
        self.parallel_workers = max(1, int(block.get("parallel_workers", 1)))
        self.env = {str(key): str(value) for key, value in (block.get("env") or {}).items()}
        self.retry_policy = RetryPolicy(
            attempts=int(block.get("retries", 3)),
            base_delay=float(block.get("retry_base_delay", 2.0)),
            max_delay=float(block.get("retry_max_delay", 60.0)),
        )
        # Endpoints and credentials travel with every request; they never enter
        # the fingerprint, so rotating a key never invalidates a cache.
        self.runtime = {
            "llm": llm_settings(config, "llm"),
            "embedding": embedding_settings(config),
        }
        self._command = self._resolve_command(block)

    # -- process configuration ------------------------------------------------
    def _resolve_command(self, block: dict) -> list[str]:
        if block.get("command"):
            return [str(part) for part in block["command"]]
        python = block.get("python")
        if python:
            interpreter = str(self.config.path(python, resolve=False))
        elif block.get("python_env"):
            variable = str(block["python_env"])
            interpreter = os.environ.get(variable) or self.config.env.get(variable) or ""
            if not interpreter:
                raise ConfigError(
                    f"baselines.{self.name}: environment variable {variable} is not set"
                )
        else:
            raise ConfigError(
                f"baselines.{self.name}: set python, python_env or command"
            )
        if not Path(interpreter).exists() and interpreter.split("/")[0] not in ("uv", "python", "python3"):
            raise ConfigError(f"baselines.{self.name}: interpreter not found: {interpreter}")
        return [
            interpreter,
            str(self.worker_script),
            "--repo",
            str(self.repo),
            "--name",
            self.name,
        ]

    def worker(self, *, log_path: Path, name_suffix: str = "") -> WorkerProcess:
        return WorkerProcess(
            self._command,
            name=f"{self.name}{name_suffix}",
            cwd=self.repo,
            log_path=log_path,
            env=self.env,
            startup_timeout=self.startup_timeout,
        )

    # -- identity -------------------------------------------------------------
    @staticmethod
    def corpus_fingerprint(path: str | Path) -> str:
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()[:16]

    def build_fingerprint(self, dataset_spec: dict) -> str:
        payload = {
            "corpus": self.corpus_fingerprint(dataset_spec["corpus"]),
            "options": self.options,
            "dataset": dataset_spec["name"],
            "kind": dataset_spec.get("kind"),
        }
        blob = json.dumps(payload, sort_keys=True, default=str)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]

    def cache_path(self, dataset: str) -> Path:
        path = self.cache_dir / dataset
        path.mkdir(parents=True, exist_ok=True)
        return path

    # -- stages ---------------------------------------------------------------
    def build(
        self,
        dataset_spec: dict,
        *,
        fingerprint: str,
        log_path: Path,
    ) -> tuple[dict, dict]:
        worker = self.worker(log_path=log_path, name_suffix="-build")
        try:
            worker.start()
            return worker.request(
                "build",
                {
                    "dataset": dataset_spec["name"],
                    "spec": dataset_spec,
                    "cache_dir": str(self.cache_path(dataset_spec["name"])),
                    "fingerprint": fingerprint,
                    "options": self.options,
                    "runtime": self.runtime,
                },
                timeout=self.build_timeout,
            )
        finally:
            worker.close()

    def open_session(self, dataset_spec: dict, *, log_dir: Path) -> "BaselineSession":
        return BaselineSession(self, dataset_spec, log_dir=log_dir)

    @retryable("self", label="baseline.build")
    def build_retryable(self, dataset_spec: dict, *, fingerprint: str, log_path: Path) -> tuple[dict, dict]:
        return self.build(dataset_spec, fingerprint=fingerprint, log_path=log_path)

    def __repr__(self) -> str:
        return f"BaselineAdapter({self.name}, {self.repo})"


class BaselineSession:
    """A pool of already-opened workers over one built dataset."""

    def __init__(self, baseline: BaselineAdapter, dataset_spec: dict, *, log_dir: Path) -> None:
        self.baseline = baseline
        self.dataset_spec = dataset_spec
        self.log_dir = log_dir
        self._pool: queue.Queue[WorkerProcess] = queue.Queue()
        self._all: list[WorkerProcess] = []
        self._lock = threading.Lock()
        self._closed = False
        self.replacements = 0
        self.retry_policy = baseline.retry_policy

    # -- lifecycle ------------------------------------------------------------
    def __enter__(self) -> "BaselineSession":
        self.start()
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()

    def start(self) -> None:
        errors: list[BaseException] = []

        def spawn(index: int) -> None:
            try:
                worker = self._start_one(index)
                self._pool.put(worker)
            except BaseException as error:  # noqa: BLE001
                errors.append(error)

        threads = [
            threading.Thread(target=spawn, args=(index,), daemon=True)
            for index in range(self.baseline.parallel_workers)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        if not self._pool.qsize():
            detail = f": {errors[0]}" if errors else ""
            raise WorkerCrashed(
                f"{self.baseline.name}/{self.dataset_spec['name']}: no retrieval worker started{detail}"
            )

    def _start_one(self, index: int = 0) -> WorkerProcess:
        log_path = self.log_dir / f"{self.baseline.name}.retrieve.{index}.log"
        worker = self.baseline.worker(log_path=log_path, name_suffix=f"-r{index}")
        worker.start()
        worker.request(
            "open",
            {
                "dataset": self.dataset_spec["name"],
                "spec": self.dataset_spec,
                "cache_dir": str(self.baseline.cache_path(self.dataset_spec["name"])),
                "options": self.baseline.options,
                "runtime": self.baseline.runtime,
            },
            timeout=self.baseline.startup_timeout,
        )
        with self._lock:
            self._all.append(worker)
        return worker

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        with self._lock:
            workers, self._all = self._all, []
        for worker in workers:
            worker.close()
        while True:
            try:
                self._pool.get_nowait()
            except queue.Empty:
                break

    # -- calls ----------------------------------------------------------------
    @retryable("self", label="baseline.retrieve")
    def retrieve(self, qid: str, question: str, *, top_k: int = 100) -> tuple[dict, dict]:
        try:
            worker = self._pool.get(timeout=self.baseline.retrieve_timeout)
        except queue.Empty as error:
            raise WorkerCrashed(
                f"{self.baseline.name}: no live retrieval worker left"
            ) from error
        healthy = True
        try:
            result, usage = worker.request(
                "retrieve",
                {
                    "dataset": self.dataset_spec["name"],
                    "qid": str(qid),
                    "question": question,
                    "top_k": int(top_k),
                },
                timeout=self.baseline.retrieve_timeout,
            )
            return result, usage
        except (WorkerCrashed, TimeoutError_):
            healthy = False
            worker.kill()
            replacement = self._replace(worker)
            if replacement is not None:
                self._pool.put(replacement)
            raise
        finally:
            if healthy:
                self._pool.put(worker)

    def _replace(self, dead: WorkerProcess) -> WorkerProcess | None:
        with self._lock:
            self.replacements += 1
        try:
            return self._start_one(index=self.replacements)
        except BaseException:
            return None
