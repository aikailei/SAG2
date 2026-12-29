"""Server side of the NDJSON protocol, shared by every baseline worker.

A worker script is small: it imports its repository, builds a handler and calls
:func:`serve`.  Everything about framing, usage accounting and error reporting
lives here, so the two repositories cannot drift apart.
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
from typing import Any, Callable, Mapping


class WorkerFailure(Exception):
    """An error the worker wants classified by the parent."""

    def __init__(self, message: str, *, kind: str = "transient") -> None:
        super().__init__(message)
        self.kind = kind


class FatalWorkerFailure(WorkerFailure):
    def __init__(self, message: str) -> None:
        super().__init__(message, kind="fatal")


class UsageMeter:
    """Tokens and calls attributable to the request currently being served."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.data: dict[str, int] = {
            "llm.calls": 0,
            "llm.input": 0,
            "llm.output": 0,
            "embed.calls": 0,
            "embed.texts": 0,
            "embed.input": 0,
        }

    def llm(self, input_tokens: int = 0, output_tokens: int = 0) -> None:
        self.data["llm.calls"] += 1
        self.data["llm.input"] += int(input_tokens or 0)
        self.data["llm.output"] += int(output_tokens or 0)

    def embed(self, texts: int = 0, input_tokens: int = 0) -> None:
        self.data["embed.calls"] += 1
        self.data["embed.texts"] += int(texts or 0)
        self.data["embed.input"] += int(input_tokens or 0)

    def snapshot(self) -> dict[str, int]:
        return dict(self.data)


def log(message: str) -> None:
    """Anything written here lands in the worker's stderr log, never the protocol."""
    print(message, file=sys.stderr, flush=True)


def _protocol_stream():
    """Duplicate fd 1 for the protocol, then point fd 1 (and sys.stdout) at stderr."""
    protocol_fd = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return os.fdopen(protocol_fd, "w", encoding="utf-8", buffering=1)


Handler = Callable[[str, Mapping[str, Any], UsageMeter], Any]


def serve(handler: Handler, *, name: str = "worker") -> int:
    stream = _protocol_stream()
    meter = UsageMeter()
    log(f"[{name}] worker ready (pid {os.getpid()})")
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        request_id: Any = None
        started = time.perf_counter()
        try:
            request = json.loads(line)
            if not isinstance(request, dict):
                raise ValueError("request must be a JSON object")
            request_id = request.get("id")
            op = str(request.get("op") or "")
            if op == "shutdown":
                stream.write(json.dumps({"id": request_id, "ok": True, "result": {"bye": True}}) + "\n")
                stream.flush()
                break
            meter.reset()
            result = handler(op, request.get("payload") or {}, meter)
            reply = {
                "id": request_id,
                "ok": True,
                "result": result,
                "usage": meter.snapshot(),
                "seconds": round(time.perf_counter() - started, 3),
            }
        except WorkerFailure as error:
            log(f"[{name}] {op if 'op' in dir() else '?'} failed: {error}")
            reply = {
                "id": request_id,
                "ok": False,
                "error": {"kind": error.kind, "message": str(error)},
            }
        except BaseException as error:  # noqa: BLE001 - the parent classifies it
            log(f"[{name}] unhandled error:\n{traceback.format_exc()}")
            reply = {
                "id": request_id,
                "ok": False,
                "error": {
                    "kind": "transient",
                    "message": f"{type(error).__name__}: {error}",
                    "traceback": traceback.format_exc(limit=8),
                },
            }
        stream.write(json.dumps(reply, ensure_ascii=False, default=str) + "\n")
        stream.flush()
    log(f"[{name}] worker exiting")
    return 0
