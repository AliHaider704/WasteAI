# File: server/app/source_runner.py
"""Unified async source invocation contract, ONNX locking, and timing wrapper."""
from __future__ import annotations

import asyncio
import inspect
import time
from typing import Protocol, runtime_checkable

from app import concurrency
from app.response_builder import get_field, pairs


@runtime_checkable
class ClassificationSource(Protocol):
    """Unified classification source contract (.classify or .embed_and_classify)."""

    async def classify(self, data): ...


async def call_source(
    name: str,
    src: ClassificationSource,
    data,
    sublabels: dict[str, dict],
    embeddings: dict[str, object] | None = None,
    timeout: float = 15.0,
    deadline: float | None = None,
    unguarded: bool = False,
) -> tuple[str, bool, list[tuple[str, float]]]:
    """Invoke a single source using one contract (.embed_and_classify or .classify)."""
    embed_fn = getattr(src, "embed_and_classify", None)
    fn = embed_fn if (embed_fn is not None and embeddings is not None) else src.classify
    call_to, capped = (
        (None, False) if unguarded else concurrency.deadline_bound(deadline, timeout)
    )
    try:
        res = fn(data)
        if inspect.isawaitable(res):
            res = await (res if unguarded else asyncio.wait_for(res, call_to))
        if isinstance(res, tuple):
            subs = res[1] if len(res) >= 2 else None
            if len(res) == 3 and embeddings is not None and res[2] is not None:
                embeddings[name] = res[2]
            res = res[0]
            if subs:
                sublabels[name] = subs
        return name, bool(get_field(res, "ok", False)), pairs(get_field(res, "top", []))
    except TimeoutError:
        if capped:
            raise
        return name, False, []
    except Exception:  # a failing source is skipped, never fatal
        return name, False, []


async def timed_source(
    name: str,
    src: ClassificationSource,
    data,
    timings: dict[str, int],
    sublabels: dict[str, dict],
    embeddings: dict[str, object] | None = None,
    timeout: float = 15.0,
    deadline: float | None = None,
    unguarded: bool = False,
) -> tuple[str, bool, list[tuple[str, float]]]:
    """Run one source call and record its duration (monotonic clock, ms)."""
    t = time.perf_counter()
    res = await call_source(
        name, src, data, sublabels, embeddings, timeout, deadline, unguarded=unguarded,
    )
    timings[name] = max(0, int((time.perf_counter() - t) * 1000))
    return res


async def run_stage1(
    stage1: list[tuple[str, ClassificationSource]],
    data,
    timings: dict[str, int],
    sublabels: dict[str, dict],
    embeddings: dict[str, object],
    sequential: bool,
    onnx_lock_fn,
    timeout: float,
    deadline: float | None = None,
) -> list[tuple[str, bool, list[tuple[str, float]]]]:
    """Run Stage-1 sources in parallel or with local ONNX models serialized safely under lock."""
    if not sequential:
        return list(await asyncio.gather(*[
            timed_source(n, s, data, timings, sublabels, embeddings, timeout, deadline)
            for n, s in stage1
        ]))

    local_stage = [(i, n, s) for i, (n, s) in enumerate(stage1) if n in ("local_onnx", "clip")]
    other_stage = [(i, n, s) for i, (n, s) in enumerate(stage1) if n not in ("local_onnx", "clip")]

    async def _run_locals():
        out, lock = [], onnx_lock_fn()
        for idx, n, s in local_stage:
            rem, capped = concurrency.deadline_bound(deadline, timeout)
            t = time.perf_counter()
            try:
                res = await concurrency.run_onnx_locked(
                    lock,
                    lambda n=n, s=s: call_source(
                        n, s, data, sublabels, embeddings, timeout=timeout, unguarded=True,
                    ),
                    rem,
                )
            except TimeoutError:
                if capped:
                    raise
                res = (n, False, [])
            timings[n] = max(0, int((time.perf_counter() - t) * 1000))
            out.append((idx, res))
        return out

    async def _run_other(idx: int, n: str, s: ClassificationSource):
        return [(idx, await timed_source(n, s, data, timings, sublabels, embeddings, timeout, deadline))]

    batches = await asyncio.gather(
        *([_run_locals()] if local_stage else []),
        *[_run_other(i, n, s) for i, n, s in other_stage],
    )
    indexed = sorted((item for batch in batches for item in batch), key=lambda x: x[0])
    return [res for _, res in indexed]


async def run_deferred_azure(
    deferred_az,
    first,
    data,
    timings: dict[str, int],
    sublabels: dict[str, dict],
    usable: dict[str, dict[str, float]],
    results: list,
    local_obj,
    score_fn,
    timeout: float,
    deadline: float | None = None,
) -> bool:
    """Cascade to deferred Azure only when local pipeline failed, disagreed, or stayed uncertain."""
    if deferred_az is None or (first is not None and first.status == "ok" and first.agreement == "full"):
        return False
    az_res = await timed_source(
        "azure", deferred_az, data, timings, sublabels, timeout=timeout, deadline=deadline,
    )
    results.append(az_res)
    if az_res[1] and (scores := score_fn(az_res[2], "azure", local_obj)):
        usable["azure"] = scores
    return True
