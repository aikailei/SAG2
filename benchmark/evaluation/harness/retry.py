"""Retry machinery.

The decorator is applied to *everything that talks to a network service or a
model*: chat completions, embeddings, worker round-trips and whole retrieval
calls.  It retries only :class:`TransientError` subclasses — a 5xx, a dropped
connection, an empty generation, an unparsable answer — and gives up on
:class:`FatalError` immediately, because repeating a 400 with the same payload
just wastes the budget.

Accounting goes through a context variable, so callers do not thread a
statistics object through every function: :func:`bind_stats` installs the active
stage for the duration of a ``with`` block and every retry inside it is counted
there.
"""

from __future__ import annotations

import functools
import logging
import random
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Callable, Iterable, TypeVar

logger = logging.getLogger("harness.retry")

T = TypeVar("T")


# ------------------------------------------------------------------------ errors


class PipelineError(Exception):
    """Base class for every error this pipeline knows how to classify."""

    kind = "error"


class FatalError(PipelineError):
    """Retrying cannot help: bad request, missing file, unsupported input."""

    kind = "fatal"


class EndpointError(FatalError):
    """A service failure that affects the remaining questions as well."""

    kind = "endpoint"


class TransientError(PipelineError):
    """Worth another attempt."""

    kind = "transient"


class NetworkError(TransientError):
    kind = "network"


class TimeoutError_(NetworkError):
    kind = "timeout"


class ServerError(TransientError):
    kind = "server"


class RateLimitError(TransientError):
    kind = "rate_limit"


class ModelOutputError(TransientError):
    """The model answered, but not in a shape we can use."""

    kind = "model_output"


class ParseError(ModelOutputError):
    kind = "parse"


class ProtocolError(TransientError):
    """A worker process returned something that violates the NDJSON protocol."""

    kind = "protocol"


class WorkerCrashed(TransientError):
    kind = "worker_crash"


class RetriesExhausted(PipelineError):
    """Raised when every attempt failed; carries the last underlying error."""

    kind = "exhausted"

    def __init__(self, attempts: int, last_error: BaseException | None, *, label: str = "") -> None:
        self.attempts = attempts
        self.last_error = last_error
        self.label = label
        detail = f"{type(last_error).__name__}: {last_error}" if last_error else "unknown"
        super().__init__(f"{label or 'call'} failed after {attempts} attempts ({detail})")

    @property
    def root_kind(self) -> str:
        return getattr(self.last_error, "kind", type(self.last_error).__name__ if self.last_error else "unknown")


# ------------------------------------------------------------------------ policy


@dataclass(frozen=True)
class RetryPolicy:
    attempts: int = 4
    base_delay: float = 0.5
    max_delay: float = 20.0
    jitter: float = 0.25
    retry_on: tuple[type[BaseException], ...] = (TransientError,)
    give_up_on: tuple[type[BaseException], ...] = (FatalError,)

    def delay(self, attempt: int) -> float:
        delay = min(self.max_delay, self.base_delay * (2 ** (attempt - 1)))
        if self.jitter:
            delay *= 1 + random.uniform(-self.jitter, self.jitter)
        return max(0.0, delay)


DEFAULT_POLICY = RetryPolicy()


# ----------------------------------------------------------------- stats bridge


_ACTIVE_STATS: ContextVar[Any] = ContextVar("harness_active_stats", default=None)


def active_stats() -> Any:
    return _ACTIVE_STATS.get()


@contextmanager
def bind_stats(stats: Any):
    """Make ``stats`` receive every retry and classified error inside the block."""
    token = _ACTIVE_STATS.set(stats)
    try:
        yield stats
    finally:
        _ACTIVE_STATS.reset(token)


def _record(kind: str, message: str, **context: Any) -> None:
    stats = _ACTIVE_STATS.get()
    if stats is not None:
        stats.error(kind, message, **context)


# --------------------------------------------------------------------- decorator


def retryable(
    policy: RetryPolicy | str | None = None,
    *,
    label: str | None = None,
    on_retry: Callable[[BaseException, int], None] | None = None,
) -> Callable[[Callable[..., T]], Callable[..., T]]:
    """Retry ``fn`` according to ``policy``.

    ``policy`` may also be a method name (``"retryable"`` attribute) so callers
    can keep per-client policies without importing the decorator twice.
    """

    def decorator(fn: Callable[..., T]) -> Callable[..., T]:
        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> T:
            # "self" means: take the policy from the instance's retry_policy
            # attribute, so a client can size its retries from configuration.
            if isinstance(policy, str):
                resolved = getattr(args[0], "retry_policy", None) if args else None
                resolved = resolved or DEFAULT_POLICY
            else:
                resolved = policy or DEFAULT_POLICY
            name = label or getattr(fn, "__qualname__", fn.__name__)
            stats = _ACTIVE_STATS.get()
            last_error: BaseException | None = None
            for attempt in range(1, resolved.attempts + 1):
                try:
                    return fn(*args, **kwargs)
                except resolved.give_up_on as error:
                    _record(getattr(error, "kind", "fatal"), str(error), call=name)
                    raise
                except resolved.retry_on as error:
                    last_error = error
                    kind = getattr(error, "kind", type(error).__name__)
                    if stats is not None:
                        stats.count("retry.attempts")
                        if attempt < resolved.attempts:
                            stats.count("retry.retries")
                    _record(kind, str(error), call=name, attempt=attempt)
                    if attempt >= resolved.attempts:
                        logger.warning("%s: attempt %d/%d failed (%s): %s",
                                       name, attempt, resolved.attempts, kind, error)
                        break
                    delay = resolved.delay(attempt)
                    logger.debug("%s: attempt %d/%d failed (%s), retrying in %.2fs",
                                 name, attempt, resolved.attempts, kind, delay)
                    if on_retry is not None:
                        on_retry(error, attempt)
                    time.sleep(delay)
            raise RetriesExhausted(resolved.attempts, last_error, label=name)

        return wrapper

    return decorator


def retry_call(
    fn: Callable[[], T],
    *,
    policy: RetryPolicy | None = None,
    label: str = "",
) -> T:
    """Retry an arbitrary callable without decorating it."""
    return retryable(policy, label=label)(fn)()


# ----------------------------------------------------------------- classification


def classify_requests_error(error: BaseException) -> BaseException:
    """Map ``requests`` exceptions onto the taxonomy above."""
    import requests

    if isinstance(error, requests.Timeout):
        return TimeoutError_(str(error))
    if isinstance(error, requests.ConnectionError):
        return NetworkError(str(error))
    if isinstance(error, requests.HTTPError) and error.response is not None:
        status = error.response.status_code
        body = (error.response.text or "")[:300]
        if status == 429:
            return RateLimitError(f"HTTP 429: {body}")
        if 500 <= status < 600:
            return ServerError(f"HTTP {status}: {body}")
        return FatalError(f"HTTP {status}: {body}")
    return NetworkError(str(error))


def classify_http_status(status: int, body: str = "") -> BaseException:
    if status == 429:
        return RateLimitError(f"HTTP 429: {body[:300]}")
    if 500 <= status < 600:
        return ServerError(f"HTTP {status}: {body[:300]}")
    if status in (408, 409, 425):
        return TransientError(f"HTTP {status}: {body[:300]}")
    return FatalError(f"HTTP {status}: {body[:300]}")


def summarize_errors(errors: Iterable[BaseException]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for error in errors:
        kind = getattr(error, "kind", type(error).__name__)
        counts[kind] = counts.get(kind, 0) + 1
    return counts
