# File: server/tests/test_wave4_extensions.py
"""Tests for Wave 4 conditional cropper, allowlist OCR, Modal SSRF/timeout & coordinator."""
from __future__ import annotations

import asyncio
import hashlib
import logging

import httpx
import numpy as np
import pytest
from PIL import Image

from app.config import get_settings
from app.imaging import PreparedImage
from app.orchestrator import Orchestrator
from app.sources.cropper import ObjectCropper
from app.sources.ocr_signal import LocalOcrSignal, match_allowlist
from app.sources.vision_modal import VisionModal
from app.sources.vision_student import VisionStudent
from app.wave4 import Wave4Refiner


@pytest.fixture(autouse=True)
def _reset_settings():
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def _prep(size: tuple[int, int] = (96, 96)) -> PreparedImage:
    return PreparedImage(Image.new("RGB", size, (110, 140, 120)), "test")


def test_allowlist_precision_and_zero_raw_text_leak(caplog):
    assert match_allowlist(["Paracetamol 500mg/ml sterile vial"]) == {"medical": 1.0}
    assert match_allowlist(["Tetra Pak UHT Milk 1L"]) == {"carton_beverage": 1.0}
    assert match_allowlist(["AA Alkaline Battery 1.5V"]) == {"battery": 1.0}
    # Bare brand / cardboard tokens like "AA" or "PET FOOD" must NOT trigger false positives
    assert match_allowlist(["Grade AA cardboard box", "Royal Pet Food"]) == {}

    class _FakeDet:
        def get_inputs(self):
            return [type("I", (), {"name": "x"})()]

        def run(self, *_a):
            prob = np.zeros((1, 1, 64, 64), dtype=np.float32)
            prob[0, 0, 10:30, 10:50] = 0.9
            return [prob]

    class _FakeRec:
        def get_inputs(self):
            return [type("I", (), {"name": "x"})()]

        def run(self, *_a):
            # Emit distinct confident tokens (11='A', 12='B', 13='C') -> 'ABC' non-allowlist
            arr = np.zeros((1, 3, 440), dtype=np.float32)
            for t, idx in enumerate((11, 12, 13)):
                arr[0, t, idx] = 0.95
            return [arr]

    ocr = LocalOcrSignal(
        "d", "r", det_session=_FakeDet(), rec_session=_FakeRec()
    )
    with caplog.at_level(logging.DEBUG):
        scores = ocr.extract_scores(_prep((128, 128)))
    assert scores == {}
    assert "ABC" not in "".join(r.message for r in caplog.records)


def test_cropper_decode_bounds_and_sha256_fail_closed(monkeypatch, tmp_path):
    bad = tmp_path / "bad.onnx"
    bad.write_bytes(b"corrupt")
    monkeypatch.setenv("CROP_ENABLED", "true")
    monkeypatch.setenv("CROP_MODEL_PATH", str(bad))
    monkeypatch.setenv("CROP_MODEL_SHA256", hashlib.sha256(b"other").hexdigest())
    monkeypatch.setenv("OCR_ENABLED", "true")
    monkeypatch.setenv("OCR_DET_PATH", str(bad))
    monkeypatch.setenv("OCR_REC_PATH", str(bad))
    monkeypatch.setenv("OCR_DET_SHA256", "0" * 64)
    get_settings.cache_clear()
    c = ObjectCropper.from_env()
    o = LocalOcrSignal.from_env()
    assert c is not None and not c.ready
    assert o is not None and not o.ready

    # Valid synthetic detection box [0.04..0.78] crops cleanly; whole-frame box ignored
    class _FakeYolox:
        def get_inputs(self):
            return [type("I", (), {"name": "images"})()]

        def run(self, *_a):
            arr = np.zeros((1, 3549, 85), dtype=np.float32)
            # Stride 8 anchor (grid 10,10 -> 80px in 416): w=h=exp(4.8)*8=972? Pick exp(2.7)*8=119px
            i = 10 * 52 + 10
            arr[0, i, 0] = 0.0
            arr[0, i, 1] = 0.0
            arr[0, i, 2] = 2.7
            arr[0, i, 3] = 2.7
            arr[0, i, 4] = 0.9
            arr[0, i, 5] = 0.9
            return [arr]

    cropper = ObjectCropper("x", score_min=0.40, session=_FakeYolox())
    out = cropper.detect_and_crop(_prep((200, 200)))
    assert out is not None and 24 <= out.image.width <= 200
    out.close()


def test_modal_ssrf_guard_and_fail_soft_timeout():
    for bad in ("http://example.com/p", "https://localhost/p", "https://localhost./p",
                "https://api.localhost/p", "https://127.0.0.1/p", "https://100.64.0.1/p",
                "https://169.254.169.254/latest", "https://10.0.0.5/p", "https://foo.local/p"):
        assert not VisionModal(bad).ready
    ok_modal = VisionModal("https://ali--wasteai-teacher.modal.run")
    assert ok_modal.ready

    async def _slow_handler(request):
        await asyncio.sleep(0.5)
        return httpx.Response(200, json={"scores": {"glass": 0.9}})

    async def _bad_handler(request):
        return httpx.Response(200, json={"scores": {"not_a_cat": 0.9, "glass": "bad", "battery": 0.8}})

    client_slow = httpx.AsyncClient(transport=httpx.MockTransport(_slow_handler))
    m_slow = VisionModal("https://example.modal.run", timeout_s=0.2, client=client_slow)
    assert asyncio.run(m_slow.classify(_prep())) == {}

    client_filt = httpx.AsyncClient(transport=httpx.MockTransport(_bad_handler))
    m_filt = VisionModal("https://example.modal.run", timeout_s=2.0, client=client_filt)
    assert asyncio.run(m_filt.classify(_prep())) == {"battery": 1.0}


def test_wave4_conditional_invocation_and_hazard_veto(monkeypatch):
    monkeypatch.setenv("HIERARCHICAL_V1", "true")
    get_settings.cache_clear()

    class _StubCropper:
        ready = True
        calls = 0

        def selftest(self):
            return {"status": "up"}

        def detect_and_crop(self, p):
            self.calls += 1
            return _prep((48, 48))

    class _StubOcr:
        ready = True
        calls = 0

        def __init__(self, res):
            self._res = res

        def selftest(self):
            return {"status": "up"}

        def extract_scores(self, p):
            self.calls += 1
            return self._res

    class _StubModal:
        ready = True
        calls = 0

        def health_snapshot(self):
            return {"status": "up"}

        async def classify(self, p):
            self.calls += 1
            return {"medical": 0.9}

    async def _noop_lock():
        class _L:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False
        return _L()

    class _StubStudent:
        ready = True
        calls = 0

        async def classify_full(self, p):
            self.calls += 1
            res = type("R", (), {"ok": True})()
            return res, {}, {"carton_beverage": 0.9, "paper": 0.05}

        blend = staticmethod(VisionStudent.blend)

    # Confident OCR carton rescues paper/cardboard ambiguity unless hazard >= OOD_HAZARD_MIN
    cr = _StubCropper()
    ocr = _StubOcr({"carton_beverage": 1.0})
    mod = _StubModal()
    stu = _StubStudent()
    w4 = Wave4Refiner(cropper=cr, ocr=ocr, modal=mod)

    # Hazard present on Tier 4 must veto benign cropper + OCR ("carton_beverage")
    usable = {
        "clip": {"battery": 0.42, "cardboard": 0.35},
        "local_onnx": {"battery": 0.40, "cardboard": 0.38},
    }
    changed = asyncio.run(
        w4.refine_local(_prep(), usable, usable["clip"], usable["local_onnx"],
                        stu, False, _noop_lock, False, 0.35, 0.45)
    )
    assert not changed and usable["clip"]["battery"] >= 0.40 and stu.calls == 1

    # Benign ambiguity -> Cropper + OCR both contribute cleanly
    usable_b = {"clip": {"paper": 0.45, "cardboard": 0.40}, "local_onnx": {"paper": 0.42, "cardboard": 0.42}}
    changed_b = asyncio.run(
        w4.refine_local(_prep(), usable_b, usable_b["clip"], usable_b["local_onnx"],
                        stu, False, _noop_lock, False, 0.35, 0.45)
    )
    assert changed_b and usable_b["clip"]["carton_beverage"] > 0.50

    # Modal skips when decision is already ok or hazard=True
    from app.aggregator import Decision
    d_ok = Decision("ok", "paper", 0.8, [], "full", False, None)
    d_hz = Decision("uncertain", None, 0.4, [], "none", True, "battery")
    d_unc = Decision("uncertain", None, 0.4, [], "none", False, None)
    assert not asyncio.run(w4.try_modal(_prep(), usable_b, {}, {}, d_ok, 0.5))
    assert not asyncio.run(w4.try_modal(_prep(), usable_b, {}, {}, d_hz, 0.5))
    assert mod.calls == 0

    # Borderline hazard [0.25, 0.35) on existing single local source vetoes Modal benign result
    class _BenignModal:
        ready = True

        async def classify(self, p):
            return {"metal_other": 0.90, "plastic_other": 0.10}

    w4_bm = Wave4Refiner(modal=_BenignModal())
    usable_border = {"clip": {"battery": 0.30, "metal_other": 0.40}}
    assert not asyncio.run(w4_bm.try_modal(_prep(), usable_border, usable_border["clip"], {}, d_unc, 0.5))
    assert "local_onnx" not in usable_border

    # Benign uncertain with active local voice -> Modal blends cleanly
    usable_unc = {"clip": {"paper": 0.45, "glass": 0.45}}
    assert asyncio.run(w4.try_modal(_prep(), usable_unc, usable_unc["clip"], {}, d_unc, 0.5))
    assert usable_unc["clip"]["medical"] > 0.40 and mod.calls == 1

    # Rollback: disabled flags -> None & statuses contract intact
    monkeypatch.setenv("CROP_ENABLED", "false")
    monkeypatch.setenv("OCR_ENABLED", "false")
    monkeypatch.setenv("MODAL_FALLBACK_ENABLED", "false")
    get_settings.cache_clear()
    assert Wave4Refiner.from_env() is None
    assert VisionStudent.overrides_sup_head({"carton_beverage": 0.6})
    az = type("Az", (), {"enabled": False, "status": lambda self: "disabled"})()
    rec = type("Rec", (), {"enabled": False})()
    orch = Orchestrator(None, az, rec, None, wave4=w4)
    assert set(orch.statuses()) <= {"local_onnx", "azure", "reciclapi", "llm", "clip"}
