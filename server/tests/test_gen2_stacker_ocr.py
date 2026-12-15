# File: server/tests/test_gen2_stacker_ocr.py
"""Tests for Gen-2 Part 5 MetaStacker, cropped-ROI bilingual OCR, and Tier-4 routing."""
from __future__ import annotations

import asyncio
import hashlib
import time

import numpy as np
import pytest
from PIL import Image

from app import aggregator
from app.config import get_settings
from app.imaging import PreparedImage
from app.meta_stacker import N_CTX, N_FEAT, MetaStacker
from app.orchestrator import Orchestrator
from app.sources.ocr_signal import LocalOcrSignal, match_allowlist
from app.wave4 import Wave4Refiner


@pytest.fixture(autouse=True)
def _reset_cfg():
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def _prep(size: tuple[int, int] = (96, 96)) -> PreparedImage:
    return PreparedImage(Image.new("RGB", size, (125, 130, 120)), "test")


def _sample_stacker() -> MetaStacker:
    cats = sorted(aggregator.GROUP_OF)
    w = np.zeros((N_CTX, N_FEAT), dtype=np.float64)
    w[0, 0] = 1.6  # student log-prob
    w[0, 1] = 0.6  # clip log-prob
    w[0, 2] = 0.6  # local_onnx log-prob
    w[0, 4] = 1.2  # knn log-prob
    w[0, 5] = 1.4  # ocr log-prob
    return MetaStacker(data={"categories": cats, "W": w, "temperature": 1.0})


def test_meta_stacker_sha256_fail_closed_and_latency(monkeypatch, tmp_path):
    bad = tmp_path / "bad_stacker.npz"
    np.savez(bad, categories=np.array(["paper"]), W=np.zeros((N_CTX, N_FEAT)), temperature=1.0)
    monkeypatch.setenv("META_STACKER_ENABLED", "true")
    monkeypatch.setenv("META_STACKER_PATH", str(bad))
    monkeypatch.setenv("META_STACKER_SHA256", hashlib.sha256(b"mismatch").hexdigest())
    get_settings.cache_clear()
    ms_bad = MetaStacker.from_env()
    assert ms_bad is not None and not ms_bad.ready

    ms = _sample_stacker()
    assert ms.ready
    stu = {"cardboard": 0.72, "carton_beverage": 0.18, "paper": 0.08}
    zc = {"carton_beverage": 0.65, "cardboard": 0.25}
    zl = {"carton_beverage": 0.62, "cardboard": 0.30}
    t0 = time.perf_counter()
    fused = ms.fuse(stu, zc, zl, ocr_probs={"carton_beverage": 1.0})
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert fused is not None
    assert abs(sum(fused.values()) - 1.0) < 1e-2
    assert max(fused, key=fused.get) == "carton_beverage"
    assert elapsed_ms < 25.0


def test_meta_stacker_non_overridable_hazard_veto():
    ms = _sample_stacker()
    # Benign student vs Tier-4 hazard >= 0.12 (without OCR hazard) abstains to Tier-4 raw signals
    stu = {"plastic_pet": 0.85, "glass": 0.10}
    zc = {"hazardous_chemical": 0.36, "plastic_pet": 0.45}
    zl = {"plastic_pet": 0.60, "hazardous_chemical": 0.05}
    assert ms.fuse(stu, zc, zl) is None

    zc_mild = {"battery": 0.14, "plastic_pet": 0.60}
    assert ms.fuse(stu, zc_mild, {"plastic_pet": 0.70, "battery": 0.02}) is None

    # When OCR or student flags hazard, non-overridable OOD_HAZARD_MIN floor is enforced
    out_ocr = ms.fuse(stu, zc, zl, ocr_probs={"hazardous_chemical": 0.60})
    assert out_ocr is not None and out_ocr["hazardous_chemical"] >= 0.599

    stu_haz = {"medical": 0.28, "paper": 0.60}
    out_stu = ms.fuse(stu_haz, {"paper": 0.70}, {"paper": 0.72})
    assert out_stu is not None and out_stu["medical"] >= 0.279

    # Simultaneous dual hazards summing >= 1.0 must zero out benign paper mass
    out_dual = ms.fuse(
        {"medical": 0.60, "paper": 0.40},
        {"battery": 0.60, "paper": 0.40},
        {"paper": 0.99},
    )
    assert out_dual is not None
    assert out_dual.get("paper", 0.0) == 0.0
    assert out_dual["medical"] >= 0.45 and out_dual["battery"] >= 0.45


def test_bilingual_ocr_allowlist_and_roi_first():
    assert match_allowlist(["CR123A", "LI-ion00"]) == {"battery": 1.0}
    assert match_allowlist(["باراسيتامول 500mg"]) == {"medical": 1.0}
    assert match_allowlist(["كلوركس مبيض"]) == {"hazardous_chemical": 1.0}
    assert match_allowlist(["تترا باك عصير"]) == {"carton_beverage": 1.0}
    # Noisy alphanumeric serials & cross-material food words must NOT false-positive
    assert match_allowlist(["STUDJLst500mg", "Crackers Mr.NOODLES", "PASTA TOSCANA"]) == {}

    class _StubCropper:
        ready = True

        def detect_and_crop(self, p):
            return _prep((40, 40))

    class _RoiOcr:
        ready = True
        calls: list[int] = []

        def extract_scores(self, p):
            self.calls.append(p.image.width)
            return {"carton_beverage": 1.0} if p.image.width == 40 else {"paper": 1.0}

    ocr = _RoiOcr()
    w4 = Wave4Refiner(cropper=_StubCropper(), ocr=ocr)
    usable = {"clip": {"cardboard": 0.45, "paper": 0.40}, "local_onnx": {"cardboard": 0.42, "paper": 0.42}}

    async def _noop_lock():
        class _L:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False
        return _L()

    ocr_out: dict[str, float] = {}
    changed = asyncio.run(
        w4.refine_local(
            _prep((96, 96)), usable, usable["clip"], usable["local_onnx"],
            None, False, _noop_lock, False, 0.35, 0.45, ocr_out=ocr_out,
        )
    )
    assert changed and ocr.calls == [40] and ocr_out == {"carton_beverage": 1.0}

    # Direct LocalOcrSignal ROI argument takes priority and scans clean roi without error
    class _Det:
        def get_inputs(self):
            return [type("I", (), {"name": "x"})()]

        def run(self, *_a):
            return [np.zeros((1, 1, 32, 32), dtype=np.float32)]

    class _Rec:
        def get_inputs(self):
            return [type("I", (), {"name": "x"})()]

        def run(self, *_a):
            return [np.zeros((1, 3, 440), dtype=np.float32)]

    real_ocr = LocalOcrSignal("d", "r", det_session=_Det(), rec_session=_Rec())
    assert real_ocr.extract_scores(_prep((96, 96)), roi=_prep((48, 48))) == {}


def test_orchestrator_v7_stacker_preserves_contract_and_fallback(monkeypatch):
    monkeypatch.setenv("HIERARCHICAL_V1", "true")
    monkeypatch.setenv("ONNX_SEQUENTIAL", "false")
    get_settings.cache_clear()

    class _ClipSrc:
        enabled = True
        identity_labels = True
        health = {"status": "up"}

        def __init__(self, pairs, emb):
            self._pairs = pairs
            self._emb = emb

        async def embed_and_classify(self, _p):
            return type("R", (), {"ok": True, "top": self._pairs})(), {}, self._emb

    class _StuSrc:
        ready = True
        identity_labels = True
        health = {"status": "up"}

        async def classify_with_emb(self, _p):
            pairs = [("carton_beverage", 0.75), ("cardboard", 0.20)]
            probs = {"carton_beverage": 0.75, "cardboard": 0.20, "paper": 0.05}
            return type("R", (), {"ok": True, "top": pairs})(), {}, probs, np.ones(1024, np.float32)

        overrides_sup_head = staticmethod(lambda _p: False)
        blend = staticmethod(lambda *_a, **_k: None)

    c1 = _ClipSrc([("cardboard", 0.60), ("carton_beverage", 0.30)], np.ones(1024, np.float32))
    c2 = _ClipSrc([("cardboard", 0.55), ("carton_beverage", 0.35)], np.ones(768, np.float32))
    az = type("Az", (), {"enabled": False, "status": lambda self: "disabled"})()
    rec = type("Rec", (), {"enabled": False})()
    orch = Orchestrator(c2, az, rec, None, clip=c1, student=_StuSrc(), meta_stacker=_sample_stacker())
    res = asyncio.run(orch.run(_prep(), "en", "req-v7"))
    assert set(orch.statuses()) == {"local_onnx", "azure", "reciclapi", "llm", "clip"}
    assert res["status"] == "ok"
    assert res["category"]["id"] == "carton_beverage"
    assert [s["name"] for s in res["sources"]][:3] == ["student", "local_onnx", "clip"]

    # Post-crop hazard (>= 0.25) must never be overwritten by benign OCR stacker re-fusion
    class _StubCropper:
        ready = True

        def detect_and_crop(self, p):
            return _prep((40, 40))

    class _BenignOcr:
        ready = True

        def extract_scores(self, p):
            return {"plastic_pet": 1.0}

    class _CropHazStu(_StuSrc):
        async def classify_with_emb(self, _p):
            probs = {"glass": 0.48, "plastic_pet": 0.42, "medical": 0.05}
            res = type("R", (), {"ok": True, "top": [("glass", 0.48)]})()
            return res, {}, probs, np.ones(1024, np.float32)

        async def classify_full(self, _p):
            return type("R", (), {"ok": True})(), {}, {"medical": 0.99, "paper": 0.01}

        @staticmethod
        def blend(stu_probs, cur_clip, cur_local, _zc, _zl, alpha, **_k):
            ks_c = set(cur_clip) | set(stu_probs)
            ks_l = set(cur_local) | set(stu_probs)
            return (
                {k: (1 - alpha) * cur_clip.get(k, 0.0) + alpha * stu_probs.get(k, 0.0) for k in ks_c},
                {k: (1 - alpha) * cur_local.get(k, 0.0) + alpha * stu_probs.get(k, 0.0) for k in ks_l},
            )

    c1_b = _ClipSrc([("glass", 0.50), ("medical", 0.05)], np.ones(1024, np.float32))
    c2_b = _ClipSrc([("plastic_pet", 0.50), ("medical", 0.05)], np.ones(768, np.float32))
    w4_h = Wave4Refiner(cropper=_StubCropper(), ocr=_BenignOcr())
    orch_h = Orchestrator(
        c2_b, az, rec, None, clip=c1_b,
        student=_CropHazStu(), wave4=w4_h, meta_stacker=_sample_stacker(),
    )
    res_h = asyncio.run(orch_h.run(_prep(), "en", "req-crop-haz"))
    assert res_h["hazard"] and res_h["category"] is not None
    assert res_h["category"]["id"] == "medical"

