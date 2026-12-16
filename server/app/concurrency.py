# File: server/app/concurrency.py
"""Global inference limiter and leak-free ONNX lock/capacity wrapper."""
from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import TypeVar
from weakref import WeakKeyDictionary

MAX_CONCURRENT = 2
MAX_WAIT_S = 8.0
T = TypeVar("T")
_CAP_SEMS: WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore] = WeakKeyDictionary()


class OverloadedError(Exception):
    code = "overloaded"
    status = 503


def _cap_sem() -> asyncio.Semaphore:
    loop = asyncio.get_running_loop()
    sem = _CAP_SEMS.get(loop)
    if sem is None:
        sem = asyncio.Semaphore(MAX_CONCURRENT * 2)
        _CAP_SEMS[loop] = sem
    return sem


def remaining_time(deadline: float | None, ceiling: float | None = None) -> float | None:
    """Return remaining seconds until deadline (capped by ceiling), or raise TimeoutError if expired."""
    return deadline_bound(deadline, ceiling)[0]


def deadline_bound(deadline: float | None, ceiling: float | None = None) -> tuple[float | None, bool]:
    """Return (timeout_s, deadline_capped) cleanly without timer-jitter false negatives."""
    if deadline is None:
        return ceiling, False
    rem = deadline - time.monotonic()
    if rem <= 0:
        raise TimeoutError("request_deadline_exceeded")
    if ceiling is None or rem <= ceiling:
        return rem, True
    return ceiling, False


class Limiter:
    def __init__(self, slots: int = MAX_CONCURRENT, wait_s: float = MAX_WAIT_S) -> None:
        self._sem = asyncio.Semaphore(slots)
        self._wait_s = wait_s

    @asynccontextmanager
    async def slot(self, timeout: float | None = None) -> AsyncIterator[None]:
        wait = self._wait_s if timeout is None else min(self._wait_s, timeout)
        if wait <= 0:
            raise OverloadedError()
        try:
            await asyncio.wait_for(self._sem.acquire(), timeout=wait)
        except TimeoutError:
            raise OverloadedError() from None
        try:
            yield
        finally:
            self._sem.release()


def _release_done(releaser):
    def _cb(task: asyncio.Task) -> None:
        if not task.cancelled():
            task.exception()
        if releaser is not None:
            releaser.release()

    return _cb


async def run_onnx_locked(
    lock: asyncio.Lock | None,
    coro_fn: Callable[[], Awaitable[T]],
    timeout: float | None = None,
) -> T:
    """Run an ONNX task holding `lock` (or capacity sem) until the worker thread finishes."""
    if timeout is not None and timeout <= 0:
        raise TimeoutError("request_deadline_exceeded")
    holder = lock if lock is not None else _cap_sem()
    t0 = time.monotonic()
    try:
        if timeout is not None:
            await asyncio.wait_for(holder.acquire(), timeout=timeout)
        else:
            await holder.acquire()
    except TimeoutError:
        raise TimeoutError("onnx_lock_timeout") from None
    rem = None if timeout is None else timeout - (time.monotonic() - t0)
    if rem is not None and rem <= 0:
        holder.release()
        raise TimeoutError("request_deadline_exceeded")
    try:
        task = asyncio.create_task(coro_fn())
    except BaseException:
        holder.release()
        raise
    task.add_done_callback(_release_done(holder))
    if rem is not None:
        return await asyncio.wait_for(asyncio.shield(task), timeout=rem)
    return await asyncio.shield(task)


limiter = Limiter()
