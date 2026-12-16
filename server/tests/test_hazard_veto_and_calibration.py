# File: server/tests/test_hazard_veto_and_calibration.py
"""Regression tests for Tier-4 hazard preservation, container OCR guard, veto, and calibration."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import numpy as np
from PIL import Image

from app import aggregator, config, gen2_router
from app.imaging import PreparedImage
from app.meta_stacker import hazard_veto_signal, preserve_vit_hazard
from app.orchestrator import Orchestrator
from app.sources.ocr_signal import match_allowlist
from app.wave4 import Wave4Refiner


def test_preserve_tier4_hazard_guards_clip_and_local_when_vit_absent():
    uc, ul = {"plastic_hdpe": 0.90}, {"plastic_hdpe": 0.90}
    stu = {"plastic_hdpe": 0.85, "hazardous_chemical": 0.03}
    zc = {"plastic_hdpe": 0.50, "hazardous_chemical": 0.23}
    zl = {"plastic_hdpe": 0.65, "hazardous_chemical": 0.05}
    out_c, out_l, guarded = preserve_vit_hazard(uc, ul, stu, zc, zl, vit_probs={})
    assert guarded is True
    assert out_c["hazardous_chemical"] >= 0.23 and out_l["hazardous_chemical"] >= 0.23
    # Summed Tier-4 hazard >= 0.22 triggers even when every single hazard is < 0.12
    _, _, sum_guard = preserve_vit_hazard(
        {"cardboard": 0.90}, {"cardboard": 0.90}, {"cardboard": 0.90},
        {"cardboard": 0.80, "medical": 0.11, "battery": 0.06},
        {"cardboard": 0.85, "hazardous_chemical": 0.06}, {},
    )
    assert sum_guard is True


def test_early_exit_blocks_plastic_lookalikes_and_summed_hazard_mass():
    for blocked in ("plastic_hdpe", "plastic_unknown", "plastic_pet"):
        v = SimpleNamespace(can_early_exit=True, top_id=blocked)
        assert not gen2_router.should_early_exit(v, {blocked: 0.99}, None)
    v_card = SimpleNamespace(can_early_exit=True, top_id="cardboard")
    assert gen2_router.should_early_exit(
        v_card, {"cardboard": 0.94, "medical": 0.02, "battery": 0.025}, None,
    ) is False
    assert gen2_router.should_early_exit(
        v_card, {"cardboard": 0.96, "paper": 0.02, "medical": 0.01}, None,
    ) is True


def test_decide_raw_disagree_calibration_and_hazard_veto(monkeypatch):
    monkeypatch.setenv("DISAGREE_TEMPERATURE", "1.15")
    monkeypatch.setenv("OK_FULL_MIN", "0.52")
    config.get_settings.cache_clear()
    try:
        scores = {
            "clip": {"plastic_hdpe": 0.61, "metal_aluminum": 0.39},
            "local_onnx": {"plastic_hdpe": 0.61, "metal_aluminum": 0.39},
        }
        d_agree = aggregator.decide(scores, raw_disagree=False)
        d_dis = aggregator.decide(scores, raw_disagree=True)
        assert d_agree.status == "ok" and d_agree.confidence == 0.61
        assert d_dis.status == "ok" and d_dis.confidence < d_agree.confidence
        d_dis_low = aggregator.decide(
            {"clip": {"plastic_hdpe": 0.54, "metal_aluminum": 0.46},
             "local_onnx": {"plastic_hdpe": 0.54, "metal_aluminum": 0.46}},
            raw_disagree=True,
        )
        assert d_dis_low.status == "uncertain"
        # Hazards stay unsoftened & keep ok_full_min=0.52 even with raw_disagree=True
        d_haz_dis = aggregator.decide(
            {"clip": {"medical": 0.56, "paper": 0.44}, "local_onnx": {"medical": 0.56, "paper": 0.44}},
            raw_disagree=True,
        )
        assert d_haz_dis.status == "ok" and d_haz_dis.confidence == 0.56

        d_veto = aggregator.decide(
            {"clip": {"plastic_hdpe": 0.92}, "local_onnx": {"plastic_hdpe": 0.92}},
            raw_disagree=True,
            hazard_veto_id="hazardous_chemical",
        )
        assert d_veto.status == "uncertain"
        assert d_veto.hazard is True and d_veto.hazard_id == "hazardous_chemical"
        assert any(c == "hazardous_chemical" for c, _ in d_veto.alternatives)
    finally:
        config.get_settings.cache_clear()


def test_hazard_veto_signal_and_international_bleach_ocr():
    assert hazard_veto_signal(
        [{"plastic_hdpe": 0.80, "hazardous_chemical": 0.16}], peak_min=0.15, sum_min=0.20,
    ) == "hazardous_chemical"
    assert hazard_veto_signal(
        [{"plastic_pp": 0.78, "hazardous_chemical": 0.11, "medical": 0.10}], peak_min=0.15, sum_min=0.20,
    ) == "hazardous_chemical"
    assert hazard_veto_signal([{"battery": 0.5, "medical": 0.5}], peak_min=0.15, sum_min=0.20) == "battery"
    assert hazard_veto_signal(
        [{"cardboard": 0.90, "medical": 0.02, "battery": 0.01}], peak_min=0.15, sum_min=0.20,
    ) is None

    assert match_allowlist(["Eau de Javel 15 Chl"]) == {"hazardous_chemical": 1.0}
    assert match_allowlist(["LEJÍA DESINFECTANTE"]) == {"hazardous_chemical": 1.0}
    assert match_allowlist(["DanKlorix Hygiene"]) == {"hazardous_chemical": 1.0}
    assert match_allowlist(["WHITE KING BLEACH"]) == {"hazardous_chemical": 1.0}
    assert match_allowlist(["Pure Olive Oil 500ml", "Natural Honey Jar"]) == {}


def test_orchestrator_container_ocr_only_catches_bleach_without_cropper():
    class _Src:
        enabled = True
        identity_labels = True
        health = {"status": "up"}

        def __init__(self, pairs):
            self._pairs = pairs

        async def embed_and_classify(self, _p):
            return SimpleNamespace(ok=True, top=self._pairs), {}, np.ones(1024, np.float32)

    class _StubCrop:
        ready = True
        calls = 0

        def detect_and_crop(self, _p):
            self.calls += 1
            return None

    class _StubOcr:
        ready = True

        def __init__(self, res):
            self._res = res

        def extract_scores(self, _p, roi=None):
            return dict(self._res)

    class _Stu:
        ready = True
        identity_labels = True
        health = {"status": "up"}

        async def classify_with_emb(self, _p):
            top = [("plastic_hdpe", 0.92)]
            return SimpleNamespace(ok=True, top=top), {}, {"plastic_hdpe": 0.92}, np.ones(1024, np.float32)

        def overrides_sup_head(self, _p):
            return False

        def blend(self, *_a, **_kw):
            return None

    az = SimpleNamespace(enabled=False, status=lambda: "disabled")
    rec = SimpleNamespace(enabled=False)
    prep = PreparedImage(Image.new("RGB", (64, 64), (240, 240, 240)), "t")
    try:
        crop = _StubCrop()
        w4_bleach = Wave4Refiner(cropper=crop, ocr=_StubOcr({"hazardous_chemical": 1.0}))
        orch = Orchestrator(
            _Src([("plastic_hdpe", 0.91)]), az, rec,
            clip=_Src([("plastic_hdpe", 0.91)]), student=_Stu(), wave4=w4_bleach,
        )
        out = asyncio.run(orch.run(prep, "en", "req-bleach"))
        assert crop.calls == 0 and out["hazard"] is True
        assert not (out["status"] == "ok" and (out.get("category") or {}).get("id") == "plastic_hdpe")

        class _StubVit:
            ready = True

            async def classify_full(self, _p):
                return SimpleNamespace(ok=True), {}, {"plastic_pp": 0.90, "plastic_hdpe": 0.10}

        # Multi-hit OCR hazard [0.15, 0.50) + T4 disagree >=0.72 must trigger container OCR + veto
        w4_multi = Wave4Refiner(
            cropper=crop,
            ocr=_StubOcr({"hazardous_chemical": 0.34, "plastic_hdpe": 0.33, "plastic_pp": 0.33}),
        )
        orch_dis = Orchestrator(
            _Src([("plastic_hdpe", 0.90), ("plastic_pp", 0.05)]), az, rec,
            clip=_Src([("plastic_hdpe", 0.90), ("plastic_pp", 0.05)]),
            student=_Stu(), vit_t4=_StubVit(), wave4=w4_multi,
        )
        out_dis = asyncio.run(orch_dis.run(prep, "en", "req-dis-ocr"))
        assert crop.calls == 0 and out_dis["hazard"] is True and out_dis["status"] == "uncertain"

        w4_water = Wave4Refiner(cropper=crop, ocr=_StubOcr({"plastic_pet": 1.0}))
        orch_w = Orchestrator(
            _Src([("plastic_hdpe", 0.91)]), az, rec,
            clip=_Src([("plastic_hdpe", 0.91)]), student=_Stu(), wave4=w4_water,
        )
        out_w = asyncio.run(orch_w.run(prep, "en", "req-water"))
        assert crop.calls == 0 and out_w["status"] == "ok" and out_w["category"]["id"] == "plastic_hdpe"

        # Single-source fallback path must still propagate student hazard veto
        orch_fb = Orchestrator(_Src([]), az, rec, clip=_Src([("plastic_hdpe", 0.91)]), student=_Stu())
        orch_fb.sources = [("clip", _Src([("plastic_hdpe", 0.91)]))]
        fb_stu = _Stu()
        fb_stu.classify_with_emb = lambda _p: asyncio.sleep(0, result=(
            SimpleNamespace(ok=True, top=[("plastic_hdpe", 0.80)]), {},
            {"plastic_hdpe": 0.80, "hazardous_chemical": 0.16}, np.ones(1024, np.float32),
        ))
        orch_fb.student = fb_stu
        out_fb = asyncio.run(orch_fb.run(prep, "en", "req-fb-veto"))
        assert out_fb["hazard"] is True and out_fb["status"] == "uncertain"

        # Single-source fallback must also honor [0.15, 0.35) hazard in surviving clip/local_onnx
        c_src = _Src([("plastic_hdpe", 0.82), ("hazardous_chemical", 0.18)])
        orch_c = Orchestrator(_Src([]), az, rec, clip=c_src, student=_Stu())
        orch_c.sources = [("clip", c_src)]
        out_c = asyncio.run(orch_c.run(prep, "en", "req-fb-clip-veto"))
        assert out_c["hazard"] is True and out_c["status"] == "uncertain"
    finally:
        prep.close()
