# File: server/app/routes/classify.py
import asyncio
import logging
import time
import uuid

from fastapi import APIRouter, File, Request, UploadFile

from app import cache, concurrency, imaging
from app.config import get_settings
from app.deps import client_ip
from app.errors import build_error
from app.logging_setup import note_result
from app.orchestrator import AllSourcesFailed, get_orchestrator
from app.ratelimit import ip_limiter

router = APIRouter()
MAX_BYTES = imaging.MAX_BYTES
LOG = logging.getLogger("wasteai.access")


@router.post("/classify")
async def classify(request: Request, image: UploadFile = File(...), lang: str = "en"):
    rid = str(uuid.uuid4())
    request.state.request_id = rid
    if lang not in ("ar", "en"):
        return build_error("invalid_request", "en", rid)
    wait = ip_limiter.check(client_ip(request))
    if wait:
        return build_error("rate_limited", lang, rid, {"Retry-After": str(wait)})
    raw = await image.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        return build_error("image_too_large", lang, rid)
    try:
        data = await asyncio.to_thread(imaging.prepare, raw)
    except Exception as exc:
        code = getattr(exc, "code", "invalid_image")
        # log scrub: stable code and exception class only, never message, bytes or filename
        LOG.info("upload_rejected", extra={"event": "upload_rejected", "request_id": rid,
                                           "detail": f"{code}:{type(exc).__name__}"})
        return build_error(code, lang, rid)
    del raw
    t0 = time.perf_counter()
    orch = get_orchestrator(request.app)
    key = cache.make_key(
        data.sha256.encode(),
        lang,
        get_settings().pipeline_ver,
    )
    hit = await cache.get(key)
    if hit is not None:
        data.close()
        hit["request_id"] = rid
        for src in hit.get("sources", []):
            src["elapsed_ms"] = None  # no source ran on a cache hit
        hit["elapsed_ms"] = int((time.perf_counter() - t0) * 1000)
        await cache.record_issued(rid)
        note_result(request, hit)
        return hit
    timed_out = False
    deadline = time.monotonic() + get_settings().request_deadline_s
    try:
        rem = concurrency.remaining_time(deadline)
        async with concurrency.limiter.slot(timeout=rem):
            run_rem = concurrency.remaining_time(deadline)
            result = await asyncio.wait_for(
                orch.run(data, lang, rid, deadline=deadline),
                timeout=run_rem,
            )
        if result.get("status") in ("ok", "uncertain"):
            await cache.put(key, result)
            await cache.record_issued(rid)
        note_result(request, result)
        return result
    except AllSourcesFailed:
        return build_error("all_sources_failed", lang, rid)
    except TimeoutError:
        timed_out = True
        return build_error("overloaded", lang, rid, {"Retry-After": "2"})
    except asyncio.CancelledError:
        timed_out = True
        raise
    except Exception as exc:
        if getattr(exc, "code", None) == "overloaded":
            return build_error("overloaded", lang, rid, {"Retry-After": "2"})
        LOG.error("classify_failed", extra={"event": "classify_failed", "request_id": rid,
                                            "detail": type(exc).__name__})
        return build_error("internal_error", lang, rid)
    finally:
        if not timed_out:
            data.close()
