"""NDJSON subprocess protocol.

The pipeline never imports a baseline repository into its own process.  It
starts the repository's own interpreter, which loads that repository's
virtualenv, and talks to it over stdin/stdout:

    {"id": 3, "op": "retrieve", "payload": {...}}
    {"id": 3, "ok": true, "result": {...}, "usage": {...}}

stdout carries protocol lines only: the worker duplicates fd 1 for the protocol
and points the original fd 1 at stderr, so a stray ``print`` inside the baseline
code cannot corrupt the stream.  Worker stderr goes to a per-run log file.
"""

from __future__ import annotations

import json
import queue
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from .retry import (
    EndpointError,
    FatalError,
    ModelOutputError,
    NetworkError,
    ProtocolError,
    ServerError,
    TimeoutError_,
    TransientError,
    WorkerCrashed,
)

_EOF = object()


def encode(message: Mapping[str, Any]) -> str:
    return json.dumps(message, ensure_ascii=False, default=str)


def decode(line: str) -> dict:
    try:
        value = json.loads(line)
    except json.JSONDecodeError as error:
        raise ProtocolError(f"worker emitted non-JSON: {line[:300]!r}") from error
    if not isinstance(value, dict):
        raise ProtocolError(f"worker emitted {type(value).__name__}, expected an object")
    return value


_ERROR_KINDS = {
    "endpoint": EndpointError,
    "fatal": FatalError,
    "network": NetworkError,
    "timeout": TimeoutError_,
    "server": ServerError,
    "model_output": ModelOutputError,
    "parse": ModelOutputError,
    "protocol": ProtocolError,
}


def _error_from(payload: Mapping[str, Any], name: str) -> BaseException:
    kind = str(payload.get("kind") or "transient")
    message = str(payload.get("message") or "worker error")
    traceback_text = payload.get("traceback")
    if traceback_text:
        message = f"{message}\n{traceback_text}"
    cls = _ERROR_KINDS.get(kind, TransientError)
    return cls(f"[{name}] {message}")


class WorkerProcess:
    """One long-lived baseline process, strictly request/response."""

    def __init__(
        self,
        command: Sequence[str],
        *,
        name: str,
        cwd: str | Path | None = None,
        log_path: str | Path | None = None,
        env: Mapping[str, str] | None = None,
        startup_timeout: float = 900.0,
    ) -> None:
        self.command = [str(part) for part in command]
        self.name = name
        self.cwd = str(cwd) if cwd else None
        self.log_path = Path(log_path) if log_path else None
        self.env = dict(env or {})
        self.startup_timeout = startup_timeout

        self._process: subprocess.Popen | None = None
        self._lines: queue.Queue = queue.Queue()
        self._lock = threading.Lock()
        self._next_id = 0
        self._log_handle = None
        self._closed = False

    # -- lifecycle ------------------------------------------------------------
    def start(self) -> None:
        if self._process is not None:
            return
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_handle = open(self.log_path, "a", encoding="utf-8", buffering=1)
        stderr = self._log_handle if self._log_handle is not None else subprocess.DEVNULL
        environment = {"PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
        environment.update(self.env)
        self._process = subprocess.Popen(
            self.command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=stderr,
            cwd=self.cwd,
            env={**__import__("os").environ, **environment},
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        self._reader = threading.Thread(target=self._pump, name=f"worker-{self.name}", daemon=True)
        self._reader.start()
        reply = self.call("ping", {}, timeout=self.startup_timeout)
        if not reply.get("ok"):
            raise WorkerCrashed(f"worker {self.name} failed its ping: {reply}")

    def _pump(self) -> None:
        assert self._process is not None and self._process.stdout is not None
        for line in self._process.stdout:
            self._lines.put(line)
        self._lines.put(_EOF)

    @property
    def alive(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def close(self, *, timeout: float = 15.0) -> None:
        if self._closed:
            return
        self._closed = True
        if self._process is None:
            return
        try:
            if self._process.poll() is None:
                with self._lock:
                    if self._process.stdin is not None:
                        try:
                            self._process.stdin.write(encode({"id": 0, "op": "shutdown"}) + "\n")
                            self._process.stdin.flush()
                        except (BrokenPipeError, ValueError):
                            pass
                try:
                    self._process.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    self._process.kill()
        finally:
            for stream in (self._process.stdin, self._process.stdout):
                try:
                    stream.close()
                except Exception:
                    pass
            if self._log_handle is not None:
                self._log_handle.close()
                self._log_handle = None

    def kill(self) -> None:
        if self._process is not None and self._process.poll() is None:
            self._process.kill()
            try:
                self._process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass

    # -- calls ----------------------------------------------------------------
    def call(self, op: str, payload: Mapping[str, Any] | None = None, *, timeout: float = 1800.0) -> dict:
        if self._process is None:
            raise WorkerCrashed(f"worker {self.name} is not running")
        if self._process.poll() is not None:
            raise WorkerCrashed(
                f"worker {self.name} exited with code {self._process.returncode}; "
                f"see {self.log_path}"
            )
        with self._lock:
            self._next_id += 1
            request_id = self._next_id
            message = {"id": request_id, "op": op, "payload": dict(payload or {})}
            try:
                assert self._process.stdin is not None
                self._process.stdin.write(encode(message) + "\n")
                self._process.stdin.flush()
            except (BrokenPipeError, ValueError) as error:
                raise WorkerCrashed(f"worker {self.name} closed its stdin") from error

        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self.kill()
                raise TimeoutError_(f"worker {self.name}: {op} exceeded {timeout:.0f}s")
            try:
                line = self._lines.get(timeout=min(remaining, 5.0))
            except queue.Empty:
                if self._process.poll() is not None:
                    raise WorkerCrashed(
                        f"worker {self.name} died during {op}; see {self.log_path}"
                    )
                continue
            if line is _EOF:
                raise WorkerCrashed(f"worker {self.name} closed stdout during {op}")
            reply = decode(line)
            if reply.get("id") != request_id:
                raise ProtocolError(
                    f"worker {self.name} answered request {reply.get('id')} while waiting for {request_id}"
                )
            if not reply.get("ok"):
                raise _error_from(reply.get("error") or {}, self.name)
            return reply

    def request(self, op: str, payload: Mapping[str, Any] | None = None, *, timeout: float = 1800.0) -> tuple[dict, dict]:
        reply = self.call(op, payload, timeout=timeout)
        return reply.get("result") or {}, reply.get("usage") or {}
