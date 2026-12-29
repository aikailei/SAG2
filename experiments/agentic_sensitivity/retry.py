"""Retry an answer-producing call when the returned text is unusable.

A retry cannot simply repeat the request: `RequestJournal` replays a saved
response for an identical payload, so resending the same messages returns the
same bad text. Each retry therefore has to change the conversation — normally
by appending the rejected reply and a corrective instruction — which changes
the request digest and forces a fresh generation.
"""

from __future__ import annotations

from typing import Any, Awaitable, Callable, TypeVar

T = TypeVar("T")


async def retry_until(
    attempt: Callable[[int, Any | None, str | None], Awaitable[T]],
    *,
    retries: int,
    failure: Callable[[T], str | None],
) -> tuple[T, str | None, int]:
    """Run `attempt` until `failure` reports no problem.

    `attempt(index, previous, problem)` receives the attempt number, the previous
    result (None on the first try) and the reason that result was rejected, so it
    can build a corrective follow-up. `retries` counts the extra attempts after
    the first. Returns `(last_result, last_problem, attempts)`; `last_problem` is
    None when the call succeeded.
    """
    if retries < 0:
        raise ValueError("retries must be non-negative")
    result: Any = None
    problem: str | None = None
    attempts = 0
    for index in range(retries + 1):
        result = await attempt(index, result, problem)
        attempts = index + 1
        problem = failure(result)
        if problem is None:
            break
    return result, problem, attempts
