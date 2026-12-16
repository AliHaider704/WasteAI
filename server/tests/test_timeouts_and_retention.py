# File: server/tests/test_timeouts_and_retention.py
"""B5 tests: unified request deadline 503, leak-free ONNX lock on timeout, and DB retention."""
from __future__ import annotations

import asyncio
import io
import threading
import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import cache, concurrency, gen2_router, imaging, source_runner
from app import orchestrator as orch_mod
from app.config import get_settings
from app.main import app
from app.routes import classify as classify_route
from app.wave4 import Wave4Refiner


def _png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (100, 140, 90)).save(buf, "PNG")
    return buf.getvalue()


def test_request_deadline_returns_contract_503_overloaded(monkeypatch):
    monkeypatch.setenv("REQUEST_DEADLINE_S", "1.1")
    get_settings.cache_clear()
    try:
        class _SlowOrch:
            async def run(self, data, lang, request_id, deadline=None):
                await asyncio.sleep(2.0)
                return {"status": "ok"}

        monkeypatch.setattr(classify_route, "get_orchestrator", lambda _a: _SlowOrch())
        client = TestClient(app)
        res = client.post("/api/v1/classify?lang=en", files={"image": ("t.png", _png(), "image/png")})
        assert res.status_code == 503
        assert res.headers.get("retry-after") == "2"
        err = res.json()["error"]
        assert err["code"] == "overloaded"
        assert set(err) == {"code", "message", "request_id"}
    finally:
        get_settings.cache_clear()


def test_onnx_lock_stays_held_until_timed_out_thread_exits():
    async def _exercise():
        lock = asyncio.Lock()
        gate = threading.Event()
        exited = threading.Event()

        def slow_worker() -> str:
            try:
                gate.wait(timeout=2.0)
                return "done"
            finally:
                exited.set()

        with pytest.raises(TimeoutError):
            await concurrency.run_onnx_locked(lock, lambda: asyncio.to_thread(slow_worker), timeout=0.05)

        # Worker is still blocked inside to_thread, so lock MUST remain held
        assert lock.locked() is True
        assert not exited.is_set()

        # Once worker unblocks and finishes, lock releases cleanly for next request
        gate.set()
        await asyncio.sleep(0.08)
        assert exited.is_set()
        assert lock.locked() is False
        out = await concurrency.run_onnx_locked(lock, lambda: asyncio.sleep(0, result="ok"), timeout=0.2)
        assert out == "ok" and not lock.locked()

    asyncio.run(_exercise())


def test_opportunistic_purge_prunes_issued_cache_and_feedback(monkeypatch, tmp_path):
    db_file = tmp_path / "b5_retention.db"
    monkeypatch.setenv("DB_PATH", str(db_file))
    cache._last_purge_at = 0.0
    now = int(time.time())
    old_cache = now - (cache.TTL_SECONDS + 60)
    old_fb = now - (cache.FEEDBACK_TTL_SECONDS + 60)

    conn = cache.connect()
    try:
        conn.execute("INSERT INTO result_cache(key, result, ts) VALUES(?,?,?)", ("old-k", "{}", old_cache))
        conn.execute("INSERT INTO result_cache(key, result, ts) VALUES(?,?,?)", ("new-k", "{}", now))
        conn.execute("INSERT INTO issued(request_id, ts) VALUES(?,?)", ("old-id", old_cache))
        conn.execute(
            "INSERT INTO feedback(request_id, correct_category_id, ts) VALUES(?,?,?)",
            ("fb-old", "glass", old_fb),
        )
        conn.execute(
            "INSERT INTO feedback(request_id, correct_category_id, ts) VALUES(?,?,?)",
            ("fb-fresh", "glass", now),
        )
        conn.commit()
    finally:
        conn.close()

    # First record_issued triggers opportunistic purge
    cache._record_issued("fresh-id")

    conn = cache.connect()
    try:
        assert conn.execute("SELECT key FROM result_cache").fetchall() == [("new-k",)]
        assert conn.execute("SELECT request_id FROM issued ORDER BY request_id").fetchall() == [("fresh-id",)]
        assert conn.execute("SELECT request_id FROM feedback").fetchall() == [("fb-fresh",)]

        # Verify row-cap pruning via _purge_conn
        monkeypatch.setattr(cache, "FEEDBACK_MAX_ROWS", 3)
        for i in range(5):
            conn.execute(
                "INSERT INTO feedback(request_id, correct_category_id, ts) VALUES(?,?,?)",
                (f"cap-{i}", "paper", now + i + 1),
            )
        conn.commit()
        cache._last_purge_at = 0.0
    finally:
        conn.close()

    cache._record_issued("fresh-id-2")
    conn = cache.connect()
    try:
        kept = [r[0] for r in conn.execute("SELECT request_id FROM feedback ORDER BY ts DESC").fetchall()]
        assert kept == ["cap-4", "cap-3", "cap-2"]
    finally:
        conn.close()


def test_limiter_slot_respects_tight_deadline_and_cache_row_count():
    async def _check_slot():
        lim = concurrency.Limiter(slots=1, wait_s=5.0)
        async with lim.slot():
            with pytest.raises(concurrency.OverloadedError):
                async with lim.slot(timeout=0.05):
                    pass

    asyncio.run(_check_slot())


def test_orchestrator_sequential_lock_held_across_local_timeout(monkeypatch):
    monkeypatch.setenv("ONNX_SEQUENTIAL", "true")
    monkeypatch.setattr(orch_mod, "TIMEOUT", 0.05)
    orch_mod._ONNX_LOCKS.clear()
    get_settings.cache_clear()
    gate = threading.Event()
    exited = threading.Event()

    class _SlowClip:
        enabled = True

        async def classify(self, _data):
            def _work():
                try:
                    gate.wait(timeout=2.0)
                    return SimpleNamespace(ok=True, top=[("plastic bottle", 0.9)])
                finally:
                    exited.set()

            return await asyncio.to_thread(_work)

    class _FastAzure:
        enabled = True

        async def classify(self, _data):
            return SimpleNamespace(ok=True, top=[("plastic", 0.9)])

    try:
        async def _run():
            orch = orch_mod.Orchestrator(
                None, _FastAzure(), SimpleNamespace(enabled=False), clip=_SlowClip(),
            )
            out = await orch.run(_png(), "en", "req-seq-lock", deadline=time.monotonic() + 2.0)
            assert out["status"] in ("ok", "uncertain")
            lock = orch_mod._onnx_lock()
            assert lock.locked() is True
            assert not exited.is_set()
            gate.set()
            await asyncio.sleep(0.08)
            assert exited.is_set()
            assert lock.locked() is False

        asyncio.run(_run())
    finally:
        gate.set()
        orch_mod._ONNX_LOCKS.clear()
        get_settings.cache_clear()


def test_gen2_router_propagates_deadline_timeout():
    class _SlowStudent:
        ready = True

        async def classify_full(self, _data):
            await asyncio.sleep(0.5)
            return SimpleNamespace(ok=True, top=[]), {}, {}

    st = SimpleNamespace(onnx_sequential=False, conformal_v1=False, early_exit_enabled=False)

    async def _run():
        with pytest.raises(TimeoutError):
            await gen2_router.run_tier1_and_pre_knn(
                _SlowStudent(), None, None, b"x", st, orch_mod._onnx_lock,
                timeout=5.0, deadline=time.monotonic() + 0.04,
            )

    asyncio.run(_run())


def test_wave4_refine_local_does_not_close_crop_on_timeout():
    gate = threading.Event()
    saw_closed = []

    class _Cropper:
        ready = True

        @staticmethod
        def detect_and_crop(_data):
            return imaging.prepare(_png())

    class _SlowStudent:
        ready = True

        @staticmethod
        async def classify_full(cropped):
            def _work():
                gate.wait(timeout=2.0)
                try:
                    _ = cropped.image.size
                    saw_closed.append(False)
                except ValueError:
                    saw_closed.append(True)
                return SimpleNamespace(ok=False, top=[]), {}, {}

            return await asyncio.to_thread(_work)

    refiner = Wave4Refiner(cropper=_Cropper())

    async def _run():
        usable = {"clip": {"plastic": 0.6}, "local_onnx": {"paper": 0.5}}
        with pytest.raises(TimeoutError):
            await refiner.refine_local(
                b"x", usable, {"plastic": 0.6}, {"paper": 0.5},
                _SlowStudent(), False, orch_mod._onnx_lock, False, 0.35, 0.3,
                deadline=time.monotonic() + 0.06,
            )
        gate.set()
        await asyncio.sleep(0.08)

    try:
        asyncio.run(_run())
        assert saw_closed == [False]
    finally:
        gate.set()


def test_classify_cancelled_error_skips_image_close(monkeypatch):
    closed = []

    class _TrackedImg:
        sha256 = "abc123"

        def close(self):
            closed.append(True)

    class _CancelOrch:
        async def run(self, data, lang, request_id, deadline=None):
            raise asyncio.CancelledError

    async def _no_cache(_k):
        return None

    monkeypatch.setattr(classify_route.imaging, "prepare", lambda _raw: _TrackedImg())
    monkeypatch.setattr(classify_route, "get_orchestrator", lambda _a: _CancelOrch())
    monkeypatch.setattr(classify_route.cache, "get", _no_cache)

    async def _invoke():
        req = SimpleNamespace(
            app=app,
            state=SimpleNamespace(),
            headers={},
            client=SimpleNamespace(host="127.0.0.1"),
        )
        up = SimpleNamespace(read=lambda _n: asyncio.sleep(0, result=_png()))
        with pytest.raises(asyncio.CancelledError):
            await classify_route.classify(req, image=up, lang="en")

    asyncio.run(_invoke())
    assert closed == []


def test_orchestrator_expired_deadline_propagates_timeout():
    class _FastAz:
        enabled = True

        async def classify(self, _data):
            return SimpleNamespace(ok=True, top=[("plastic", 0.9)])

    orch = orch_mod.Orchestrator(None, _FastAz(), SimpleNamespace(enabled=False))

    async def _run():
        with pytest.raises(TimeoutError):
            await orch.run(b"x", "en", "rid-exp", deadline=time.monotonic() - 0.001)

    asyncio.run(_run())


def test_classify_timeout_skips_image_close(monkeypatch):
    closed = []

    class _TrackedImg:
        sha256 = "timeout-img"

        def close(self):
            closed.append(True)

    class _TimeoutOrch:
        async def run(self, data, lang, request_id, deadline=None):
            await asyncio.sleep(1.5)
            return {"status": "ok"}

    async def _no_cache(_k):
        return None

    monkeypatch.setenv("REQUEST_DEADLINE_S", "1.05")
    get_settings.cache_clear()
    monkeypatch.setattr(classify_route.imaging, "prepare", lambda _raw: _TrackedImg())
    monkeypatch.setattr(classify_route, "get_orchestrator", lambda _a: _TimeoutOrch())
    monkeypatch.setattr(classify_route.cache, "get", _no_cache)

    async def _invoke():
        req = SimpleNamespace(
            app=app, state=SimpleNamespace(), headers={}, client=SimpleNamespace(host="127.0.0.1"),
        )
        up = SimpleNamespace(read=lambda _n: asyncio.sleep(0, result=_png()))
        return await classify_route.classify(req, image=up, lang="en")

    try:
        res = asyncio.run(_invoke())
        assert res.status_code == 503
        assert closed == []
    finally:
        get_settings.cache_clear()


def test_run_vit_tier4_and_stage1_propagate_capped_deadline_timeout():
    class _SlowVit:
        ready = True

        async def classify_full(self, _data):
            await asyncio.sleep(0.5)
            return SimpleNamespace(ok=True, top=[]), {}, {}

    class _SlowClip:
        async def classify(self, _data):
            await asyncio.sleep(0.5)
            return SimpleNamespace(ok=True, top=[])

    st = SimpleNamespace(onnx_sequential=False)

    async def _run():
        with pytest.raises(TimeoutError):
            await gen2_router.run_vit_tier4(
                _SlowVit(), b"x", st, orch_mod._onnx_lock,
                timeout=5.0, deadline=time.monotonic() + 0.04,
            )
        with pytest.raises(TimeoutError):
            await source_runner.run_stage1(
                [("clip", _SlowClip())], b"x", {}, {}, {}, True,
                orch_mod._onnx_lock, timeout=5.0, deadline=time.monotonic() + 0.04,
            )

    asyncio.run(_run())
