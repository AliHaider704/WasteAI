# File: server/tests/test_cascade_sublabels.py
"""Tests for agreement-aware thresholds, local-first Azure cascade, and sublabels."""
import asyncio

import numpy as np
from PIL import Image

from app import aggregator, config
from app.imaging import PreparedImage
from app.orchestrator import Orchestrator
from app.sources.vision_clip import VisionClip, match_sublabels


def test_agreement_aware_thresholds(monkeypatch):
    monkeypatch.delenv("POLICY_V2", raising=False)
    config.get_settings.cache_clear()
    # Full agreement at 0.56 (< old 0.65, >= 0.52) should be ok
    d = aggregator.decide({
        "clip": {"metal_aluminum": 0.60, "metal_steel": 0.40},
        "local_onnx": {"metal_aluminum": 0.51, "metal_steel": 0.49},
    })
    assert d.status == "ok" and d.agreement == "full" and d.category_id == "metal_aluminum"
    # 50/50 tie must remain uncertain
    dt = aggregator.decide({
        "clip": {"glass": 0.50, "paper": 0.50},
        "local_onnx": {"glass": 0.50, "paper": 0.50},
    })
    assert dt.status == "uncertain"
    # Partial agreement at 0.58 (< old 0.65, >= 0.55) should be ok
    dp = aggregator.decide({
        "clip": {"paper": 0.60, "cardboard": 0.40},
        "local_onnx": {"cardboard": 0.56, "paper": 0.44},
    })
    assert dp.status == "ok" and dp.agreement == "partial"
    # Disagreement stays uncertain
    dn = aggregator.decide({
        "clip": {"glass": 0.60, "paper": 0.40},
        "local_onnx": {"paper": 0.60, "glass": 0.40},
    })
    assert dn.status == "uncertain" and dn.agreement == "none"


def _make_clip(name: str, emb: list[float], subs: list[dict]) -> VisionClip:
    class _Sess:
        def get_inputs(self):
            return [type("I", (), {"name": "x"})()]

        def get_outputs(self):
            return [type("O", (), {"name": "y", "shape": [1, 2]})()]

        def run(self, *_):
            return [np.asarray([emb], dtype=np.float32)]

    return VisionClip(
        None,
        ["glass", "plastic_pet"],
        np.eye(2, dtype=np.float32),
        temperature=10.0,
        name=name,
        session=_Sess(),
        sub_items=subs,
        sub_mat=np.eye(2, dtype=np.float32)[: len(subs)],
    )


class _MockAzure:
    enabled = True

    def __init__(self, top):
        self.top = top
        self.calls = 0

    def status(self):
        return "up"

    async def classify(self, _data):
        self.calls += 1
        return {"ok": True, "top": self.top}


class _Off:
    enabled = False

    def status(self):
        return "disabled"


def test_cascade_skips_azure_on_local_full_agreement(monkeypatch):
    monkeypatch.setenv("AZURE_CASCADE_ONLY", "true")
    config.get_settings.cache_clear()
    az = _MockAzure([("glass", 0.9)])
    subs = [
        {"id": "g", "cat": "glass", "ar": "كوب زجاجي", "en": "glass cup"},
        {"id": "p", "cat": "plastic_pet", "ar": "قارورة ماء", "en": "water bottle"},
    ]
    c1 = _make_clip("clip", [0.0, 1.0], subs)
    c2 = _make_clip("local_onnx", [0.0, 1.0], subs)
    img = PreparedImage(Image.new("RGB", (32, 32), (0, 0, 0)), "t")
    orch = Orchestrator(c2, az, _Off(), clip=c1)
    res = asyncio.run(orch.run(img, "ar", "rid-1"))
    assert az.calls == 0
    assert res["status"] == "ok" and res["category"]["id"] == "plastic_pet"
    assert "clip:قارورة ماء>plastic_pet" in res["reason"]


def test_cascade_calls_azure_on_uncertainty_and_emits_uncertain_reasons(monkeypatch):
    monkeypatch.setenv("AZURE_CASCADE_ONLY", "true")
    config.get_settings.cache_clear()
    az = _MockAzure([("glass", 0.95), ("jar", 0.85)])
    subs = [
        {"id": "g", "cat": "glass", "ar": "كوب زجاجي", "en": "glass cup"},
        {"id": "p", "cat": "plastic_pet", "ar": "قارورة ماء", "en": "water bottle"},
    ]
    c1 = _make_clip("clip", [0.0, 1.0], subs)
    c2 = _make_clip("local_onnx", [1.0, 0.0], subs)
    img = PreparedImage(Image.new("RGB", (32, 32), (0, 0, 0)), "t")
    orch = Orchestrator(c2, az, _Off(), clip=c1)
    res = asyncio.run(orch.run(img, "ar", "rid-2"))
    assert az.calls == 1
    assert any(r.startswith("azure:") for r in res["reason"])


def test_match_sublabels_returns_best_per_category():
    items = [
        {"id": "a", "cat": "glass", "ar": "كوب", "en": "cup"},
        {"id": "b", "cat": "glass", "ar": "مرطبان", "en": "jar"},
        {"id": "c", "cat": "paper", "ar": "صحيفة", "en": "newspaper"},
    ]
    mat = np.asarray([[1.0, 0.0], [0.2, 0.98], [0.0, 1.0]], dtype=np.float32)
    out = match_sublabels(np.asarray([0.0, 1.0]), items, mat, {"glass", "paper"})
    assert out["glass"]["id"] == "b" and out["paper"]["id"] == "c"


def test_vision_clip_classify_rich_with_sublabels():
    subs = [
        {"id": "g", "cat": "glass", "ar": "كوب زجاجي", "en": "glass cup"},
        {"id": "p", "cat": "plastic_pet", "ar": "قارورة ماء", "en": "water bottle"},
    ]
    vc = _make_clip("clip", [0.0, 1.0], subs)
    img = PreparedImage(Image.new("RGB", (32, 32), (0, 0, 0)), "t")
    res, found = asyncio.run(vc.classify_rich(img))
    assert res.ok and found["plastic_pet"]["ar"] == "قارورة ماء"
