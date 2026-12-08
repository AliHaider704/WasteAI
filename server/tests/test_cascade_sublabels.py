# File: server/tests/test_cascade_sublabels.py
"""Tests for agreement-aware thresholds, local-first Azure cascade, and sublabels."""
import asyncio

import numpy as np
from PIL import Image

from app import aggregator, config, mapper
from app.imaging import PreparedImage
from app.orchestrator import Orchestrator
from app.sources import vision_azure
from app.sources.vision_clip import VisionClip, match_sublabels, zero_shot_hybrid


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


def test_three_source_majority_beats_non_extreme_dissent(monkeypatch):
    monkeypatch.delenv("POLICY_V2", raising=False)
    config.get_settings.cache_clear()
    d = aggregator.decide({
        "clip": {"glass": 1.0, "medical": 0.0},
        "azure": {"glass": 0.96, "paper": 0.04},
        "local_onnx": {"medical": 0.67, "glass": 0.29},
    })
    assert d.status == "ok" and d.agreement == "partial" and d.category_id == "glass"


def test_single_source_extreme_hazard_forces_uncertain(monkeypatch):
    monkeypatch.delenv("POLICY_V2", raising=False)
    config.get_settings.cache_clear()
    # clip weight 0.3 -> combined medical ~0.21 < HAZARD_MIN; hits SINGLE_HAZARD_MIN only
    d = aggregator.decide({
        "local_onnx": {"glass": 0.95, "paper": 0.05},
        "azure": {"glass": 0.95, "paper": 0.05},
        "clip": {"medical": 0.90, "glass": 0.10},
    })
    assert d.status == "uncertain"
    monkeypatch.undo()
    config.get_settings.cache_clear() and d.hazard is True and d.hazard_id == "medical"


def test_minority_cannot_ride_other_majority_partial_threshold(monkeypatch):
    monkeypatch.delenv("POLICY_V2", raising=False)
    config.get_settings.cache_clear()
    # clip + azure top glass (2-of-3), while heavy local_onnx tops paper with combined paper < OK_MIN (0.65)
    d = aggregator.decide({
        "clip": {"glass": 0.70, "paper": 0.30},
        "azure": {"glass": 0.70, "paper": 0.30},
        "local_onnx": {"paper": 0.90, "glass": 0.10},
    })
    assert d.status == "uncertain" and d.agreement == "none"


def test_build_reasons_filters_low_scores_and_caps_per_source():
    orch = Orchestrator(_Off(), _Off(), _Off())
    d = aggregator.Decision(
        status="ok",
        agreement="partial",
        category_id="glass",
        confidence=0.76,
        alternatives=[("glass", 0.76)],
        hazard=False,
        hazard_id=None,
        fallback=False,
    )
    results = [
        ("clip", True, [("glass", 0.99), ("medical", 0.01)]),
        ("azure", True, [("glass", 0.96), ("jar", 0.90), ("bottle", 0.85), ("dust", 0.01)]),
    ]
    reasons = orch._build_reasons(d, True, results, {}, "ar")
    assert all("dust" not in r and "medical" not in r for r in reasons)
    assert sum(1 for r in reasons if r.startswith("azure:")) <= 2


def test_bread_three_source_majority_under_heavy_dissent(monkeypatch):
    monkeypatch.delenv("POLICY_V2", raising=False)
    # Exact reproduction under previous 0.55 / 0.45 / 0.40 weights
    for wc, wl, wa in [("0.55", "0.45", "0.4"), ("0.45", "0.45", "0.55")]:
        monkeypatch.setenv("W_CLIP", wc)
        monkeypatch.setenv("W_LOCAL", wl)
        monkeypatch.setenv("W_AZURE", wa)
        config.get_settings.cache_clear()
        d = aggregator.decide({
            "local_onnx": {"organic_food": 0.69, "cardboard": 0.14},
            "azure": {"organic_food": 0.93, "plastic_unknown": 0.07},
            "clip": {"carton_beverage": 0.81, "plastic_unknown": 0.06},
        })
        assert d.status == "ok" and d.agreement == "partial" and d.category_id == "organic_food"
    monkeypatch.undo()
    config.get_settings.cache_clear()


def test_weak_two_of_three_majority_stays_uncertain(monkeypatch):
    monkeypatch.delenv("POLICY_V2", raising=False)
    monkeypatch.setenv("W_CLIP", "0.55")
    monkeypatch.setenv("W_LOCAL", "0.45")
    monkeypatch.setenv("W_AZURE", "0.4")
    config.get_settings.cache_clear()
    d = aggregator.decide({
        "local_onnx": {"organic_food": 0.52, "cardboard": 0.48},
        "azure": {"organic_food": 0.52, "cardboard": 0.48},
        "clip": {"carton_beverage": 0.90, "organic_food": 0.10},
    })
    monkeypatch.undo()
    config.get_settings.cache_clear()
    assert d.status == "uncertain"


def test_organic_food_maps_baked_goods_and_loaf():
    mapped = mapper.map_labels([("baked goods", 0.99), ("loaf", 0.95), ("bread", 0.99)])
    assert mapped.get("organic_food", 0) == 1.0


def test_zero_shot_hybrid_blends_sublabels_and_falls_back():
    ids = ["glass", "medical"]
    mat = np.asarray([[1.0, 0.0], [0.0, 0.2]], dtype=np.float32)
    subs = [{"id": "m1", "cat": "medical", "ar": "كمامة", "en": "surgical mask"}]
    sub_mat = np.asarray([[0.0, 1.0]], dtype=np.float32)
    emb = np.asarray([0.2, 0.98], dtype=np.float32)
    top = zero_shot_hybrid(emb, ids, mat, subs, sub_mat, temperature=10.0, alpha=0.5)
    assert top[0]["label"] == "medical"
    fb = zero_shot_hybrid(emb, ids, mat, [], None, temperature=10.0, alpha=0.5)
    assert fb[0]["label"] in ids


def test_azure_top_labels_case_insensitive_dedup():
    body = {
        "tagsResult": {"values": [
            {"name": "bottle", "confidence": 0.85},
            {"name": "blue", "confidence": 0.99},
        ]},
        "objectsResult": {"values": [{"tags": [{"name": "Bottle", "confidence": 0.91}]}]},
    }
    top = vision_azure.top_labels(body)
    assert top == [{"label": "bottle", "score": 0.91}]


def test_new_paper_and_plastics_rules():
    paper_scores = mapper.map_labels([("paper product", 0.93), ("post-it note", 0.92)])
    assert max(paper_scores, key=paper_scores.get) == "paper"
    hdpe_scores = mapper.map_labels([("laundry supply", 0.85), ("household supply", 0.96)])
    assert max(hdpe_scores, key=hdpe_scores.get) == "plastic_hdpe"
