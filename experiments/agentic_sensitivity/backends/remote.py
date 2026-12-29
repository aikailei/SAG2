"""NDJSON subprocess transport for external-method backends.

GraphRAG and LinearRAG live in their own Python environments, so the benchmark
talks to them over stdin/stdout instead of importing them. One JSON object per
line, one response per request, ids echoed back.
"""

from __future__ import annotations

import asyncio
import json
import os
from collections import deque
from pathlib import Path
from typing import Any


class WorkerError(RuntimeError):
    pass


class JsonLineWorker:
    def __init__(
        self,
        command: list[str],
        *,
        cwd: Path | str,
        env: dict[str, str] | None = None,
        name: str = "worker",
        ready_timeout: float = 900.0,
        request_timeout: float = 600.0,
    ) -> None:
        self.command = [str(part) for part in command]
        self.cwd = str(cwd)
        self.env = {**os.environ, **(env or {})}
        self.name = name
        self.ready_timeout = ready_timeout
        self.request_timeout = request_timeout
        self.process: asyncio.subprocess.Process | None = None
        self.stderr_tail: deque[str] = deque(maxlen=200)
        self._stderr_task: asyncio.Task | None = None
        self._lock = asyncio.Lock()
        self._next_id = 0

    async def start(self) -> dict:
        self.process = await asyncio.create_subprocess_exec(
            *self.command,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=self.cwd,
            env=self.env,
        )
        self._stderr_task = asyncio.create_task(self._drain_stderr())
        line = await asyncio.wait_for(self.process.stdout.readline(), self.ready_timeout)
        if not line:
            raise WorkerError(
                f"{self.name}: worker exited before ready\n{self._tail()}"
            )
        try:
            ready = json.loads(line)
        except ValueError as error:
            raise WorkerError(
                f"{self.name}: invalid ready line {line[:400]!r}\n{self._tail()}"
            ) from error
        if ready.get("event") not in ("ready", "built"):
            raise WorkerError(f"{self.name}: unexpected ready payload {ready}\n{self._tail()}")
        return ready

    async def _drain_stderr(self) -> None:
        assert self.process is not None and self.process.stderr is not None
        while True:
            line = await self.process.stderr.readline()
            if not line:
                return
            self.stderr_tail.append(line.decode("utf-8", "replace").rstrip())

    def _tail(self) -> str:
        return "\n".join(list(self.stderr_tail)[-30:])

    async def request(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self.process is None or self.process.stdin is None:
            raise WorkerError(f"{self.name}: worker is not running")
        async with self._lock:
            self._next_id += 1
            request_id = self._next_id
            body = {**payload, "id": request_id}
            assert self.process.stdin is not None
            self.process.stdin.write((json.dumps(body, ensure_ascii=False) + "\n").encode())
            await self.process.stdin.drain()
            try:
                line = await asyncio.wait_for(
                    self.process.stdout.readline(), self.request_timeout
                )
            except asyncio.TimeoutError as error:
                raise WorkerError(
                    f"{self.name}: request timed out after {self.request_timeout}s\n{self._tail()}"
                ) from error
            if not line:
                raise WorkerError(f"{self.name}: worker exited mid-request\n{self._tail()}")
            response = json.loads(line)
            if response.get("id") not in (None, request_id):
                raise WorkerError(f"{self.name}: response id mismatch: {response.get('id')}")
            if not response.get("ok"):
                raise WorkerError(f"{self.name}: {response.get('error')}")
            return response

    async def close(self) -> None:
        if self.process is None:
            return
        try:
            if self.process.stdin is not None and not self.process.stdin.is_closing():
                self.process.stdin.write(b'{"event":"shutdown"}\n')
                await self.process.stdin.drain()
                self.process.stdin.close()
            await asyncio.wait_for(self.process.wait(), 30)
        except (asyncio.TimeoutError, ProcessLookupError, ConnectionResetError):
            self.process.kill()
        finally:
            if self._stderr_task is not None:
                self._stderr_task.cancel()
            self.process = None


class WorkerPool:
    """Fixed-size pool; requests queue when every worker is busy."""

    def __init__(self, factory, size: int = 1) -> None:
        self.factory = factory
        self.size = max(1, int(size))
        self.workers: list[JsonLineWorker] = []
        self._available: asyncio.Queue | None = None
        self.ready: list[dict] = []

    async def start(self) -> list[dict]:
        self._available = asyncio.Queue()
        for _ in range(self.size):
            worker = self.factory()
            self.ready.append(await worker.start())
            self.workers.append(worker)
            self._available.put_nowait(worker)
        return self.ready

    async def request(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self._available is None:
            raise WorkerError("worker pool is not started")
        worker = await self._available.get()
        try:
            return await worker.request(payload)
        except WorkerError:
            # A dead worker is replaced so one bad query does not kill the cell.
            await worker.close()
            replacement = self.factory()
            self.ready.append(await replacement.start())
            self.workers[self.workers.index(worker)] = replacement
            worker = replacement
            raise
        finally:
            self._available.put_nowait(worker)

    async def close(self) -> None:
        for worker in list(self.workers):
            await worker.close()
        self.workers.clear()
