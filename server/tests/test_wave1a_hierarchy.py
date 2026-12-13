# File: server/tests/test_wave1a_hierarchy.py
"""Wave 1A tests: aspect-preserving letterbox and safe 2-stage hierarchical scoring."""
from __future__ import annotations

import numpy as np
from PIL import Image

from app import aggregator, config, hierarchy
from app.imaging import PreparedImage
from app.sources.vision_clip import VisionClip, _letterbox


def test_letterbox_preserves_aspect_and_neutral_padding():
    wide = Image.new("RGB", (200, 50), (255, 0, 0))
    out_w = _letterbox(wide, 224, (128, 128, 128))
    assert out_w.size == (224, 224)
    # Top/bottom bars hold neutral pad; center holds red content
    assert out_w.getpixel((112, 10)) == (128, 128, 128)
    assert out_w.getpixel((112, 112))[0] > 200

    tall = Image.new("RGB", (50, 200), (0, 255, 0))
    out_t = _letterbox(tall, 256, (128, 128, 128))
    assert out_t.size == (256, 256)
    assert out_t.getpixel((10, 128)) == (128, 128, 128)
    assert out_t.getpixel((128, 128))[1] > 200


def test_vision_clip_letterbox_toggle_changes_padding_vs_squash():
    ids = ["glass", "paper"]
    mat = np.eye(2, dtype=np.float32)
    img = PreparedImage(Image.new("RGB", (200, 40), (240, 20, 20)), "lb")
    lb = VisionClip(None, ids, mat, size=64, norm="siglip", letterbox=True)
    sq = VisionClip(None, ids, mat, size=64, norm="siglip", letterbox=False)
    arr_lb = lb._preprocess(img)
    arr_sq = sq._preprocess(img)
    assert arr_lb.shape == (1, 3, 64, 64) and arr_sq.shape == (1, 3, 64, 64)
    # Letterbox top border is neutral (~0 after siglip norm); squashed top border is red (> 0.5)
    assert abs(float(arr_lb[0, 0, 0, 32])) < 0.02
    assert float(arr_sq[0, 0, 0, 32]) > 0.5


def test_routing_groups_cover_all_26_and_isolate_hazards():
    assert set(hierarchy.ROUTING_GROUP_OF) == set(aggregator.GROUP_OF)
    for hid in aggregator.HAZARD_IDS:
        assert hierarchy.ROUTING_GROUP_OF[hid].startswith("hazard_")
        assert hierarchy.ROUTING_GROUP_OF[hid] not in hierarchy.SAFE_MULTI_GROUPS


def test_hierarchical_v1_off_parity_and_on_plastic_resolution(monkeypatch):
    # Top-2 sum ~0.603 (< 0.65), full plastics mass ~0.767 -> off stays uncertain, on falls back
    scores = {
        "clip": {"plastic_pet": 0.45, "plastic_unknown": 0.20, "plastic_hdpe": 0.13, "glass": 0.22},
        "local_onnx": {"plastic_unknown": 0.30, "plastic_pet": 0.28, "plastic_hdpe": 0.18, "glass": 0.24},
    }
    monkeypatch.setenv("HIERARCHICAL_V1", "false")
    config.get_settings.cache_clear()
    d_off = aggregator.decide(scores)
    assert d_off.status == "uncertain"

    # Subtype dominates group (top=0.50 < 0.52, group ~0.867 >= 0.65, cond ~0.577 >= 0.55)
    scores_strong = {
        "clip": {"plastic_pet": 0.54, "plastic_unknown": 0.12, "plastic_hdpe": 0.14, "glass": 0.20},
        "local_onnx": {"plastic_pet": 0.48, "plastic_unknown": 0.34, "plastic_hdpe": 0.08, "glass": 0.10},
    }
    monkeypatch.setenv("HIERARCHICAL_V1", "true")
    config.get_settings.cache_clear()
    d_on = aggregator.decide(scores_strong)
    config.get_settings.cache_clear()
    assert d_on.status == "ok" and d_on.fallback is False and d_on.category_id == "plastic_pet"


def test_hierarchical_group_fallback_catches_three_way_resin_split(monkeypatch):
    # Top-2 sum = 0.26 + 0.24 = 0.50 (< 0.65), but full plastics group sum = 0.78 (>= 0.65)
    scores = {
        "clip": {"plastic_pet": 0.26, "plastic_unknown": 0.24, "plastic_hdpe": 0.18, "plastic_pp": 0.10,
                 "glass": 0.22},
        "local_onnx": {"plastic_unknown": 0.24, "plastic_pet": 0.26, "plastic_hdpe": 0.18, "plastic_pp": 0.10,
                       "glass": 0.22},
    }
    monkeypatch.setenv("HIERARCHICAL_V1", "false")
    config.get_settings.cache_clear()
    assert aggregator.decide(scores).status == "uncertain"

    monkeypatch.setenv("HIERARCHICAL_V1", "true")
    config.get_settings.cache_clear()
    d_on = aggregator.decide(scores)
    config.get_settings.cache_clear()
    assert d_on.status == "ok" and d_on.fallback is True and d_on.category_id == "plastic_unknown"


def test_hazard_anti_dilution_and_disagreement_guards(monkeypatch):
    monkeypatch.setenv("HIERARCHICAL_V1", "true")
    config.get_settings.cache_clear()
    # 4 sources: 3 benign say glass, 1 says medical=0.78 (< 0.85 SINGLE_HAZARD_MIN, diluted ~0.16 < 0.35)
    diluted = {
        "local_onnx": {"glass": 0.95, "paper": 0.05},
        "azure": {"glass": 0.95, "paper": 0.05},
        "reciclapi": {"glass": 0.95, "paper": 0.05},
        "clip": {"medical": 0.78, "glass": 0.22},
    }
    dh = aggregator.decide(diluted)
    assert dh.status == "uncertain" and dh.hazard is True and dh.hazard_id == "medical"

    # Cross-group disagreement ("none") must NEVER be promoted by hierarchical_ok or fallback
    disagree = {
        "clip": {"glass": 0.70, "paper": 0.30},
        "local_onnx": {"paper": 0.90, "glass": 0.10},
    }
    dd = aggregator.decide(disagree)
    # Sub-threshold single_source must stay uncertain even under hierarchical fallback
    single = aggregator.decide({"local_onnx": {"paper": 0.70, "glass": 0.30}})
    config.get_settings.cache_clear()
    assert dd.agreement == "none" and dd.status == "uncertain"
    assert single.agreement == "single_source" and single.status == "uncertain"
    # Non-RGB exact-size input converts cleanly to RGB
    gray = _letterbox(Image.new("L", (64, 64), 120), 64, (128, 128, 128))
    assert gray.mode == "RGB" and gray.size == (64, 64)
