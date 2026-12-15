# File: server/tests/test_gen2_wave2b_train.py
"""Unit tests for Gen-2 Wave 2B student training, GeM, hard mining, QAT & ONNX export."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from app import aggregator, catalog
from app.imaging import PreparedImage
from app.sources.vision_student import VisionStudent

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"


def _load_mod():
    spec = importlib.util.spec_from_file_location("modal_gen2_train", SCRIPTS_DIR / "modal_gen2_train.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["modal_gen2_train"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_taxonomy_maps_and_constants_sync():
    m = _load_mod()
    expected = tuple(sorted(catalog.by_id("en")))
    assert m.CATS_26 == expected
    assert m.HAZARD_IDS == aggregator.HAZARD_IDS
    assert m._GROUP_OF == aggregator.GROUP_OF
    cat_to_grp, cat_is_haz, med_idx = m.build_taxonomy_maps()
    assert cat_to_grp.shape == (26,) and cat_is_haz.shape == (26,)
    assert m.CATS_26[med_idx] == "medical"
    for i, c in enumerate(m.CATS_26):
        assert m.GROUPS_7[int(cat_to_grp[i])] == aggregator.GROUP_OF[c]
        assert bool(cat_is_haz[i] > 0.5) is (c in aggregator.HAZARD_IDS)


def test_compute_sample_weights_and_hard_mining():
    m = _load_mod()
    _, cat_is_haz, med_idx = m.build_taxonomy_maps()
    bat_idx = m.CATS_26.index("battery")
    pet_idx = m.CATS_26.index("plastic_pet")
    cat_idx = np.array([pet_idx] * 20 + [med_idx] * 5 + [bat_idx] * 5 + [pet_idx] * 2)
    iraqi = np.zeros_like(cat_idx)
    iraqi[-2:] = 1
    w = m.compute_sample_weights(cat_idx, iraqi, cat_is_haz, med_idx)
    assert np.isfinite(w).all() and (w > 0).all()
    assert w[-1] > w[0]
    assert w[20] > w[25] > w[0]

    losses = np.linspace(0.1, 10.0, 100)
    mask = m.select_hard_indices(losses, 0.12)
    assert int(mask.sum()) == 12
    assert mask[-12:].all() and not mask[:-12].any()


def test_fit_temperature_and_quant_parity_gate():
    m = _load_mod()
    rng = np.random.default_rng(11)
    y = np.arange(26).repeat(10)
    logits = rng.normal(0.0, 0.5, size=(len(y), 26)).astype(np.float32)
    logits[np.arange(len(y)), y] += 6.0
    t, ece_before, ece_after = m.fit_temperature_np(logits, y)
    assert 0.3 <= t <= 5.0
    assert ece_after <= ece_before + 0.01

    m.verify_quant_parity(0.9200, 0.9160, 0.005)
    with pytest.raises(RuntimeError, match="parity delta"):
        m.verify_quant_parity(0.9200, 0.9100, 0.005)


def test_torch_model_ste_qat_and_onnx_roundtrip(tmp_path):
    torch = pytest.importorskip("torch")
    m = _load_mod()
    net = m.build_student_model(pretrained=False, drop_path=0.0)
    x = torch.randn(2, 3, 288, 288)
    logits, emb, grp, haz, rad = net(x)
    assert logits.shape == (2, 26)
    assert emb.shape == (2, 1024)
    assert torch.allclose(emb.norm(dim=-1), torch.ones(2), atol=1e-4)
    assert grp.shape == (2, 7) and haz.shape == (2,) and rad.shape == (2, 2304)

    master_w = net.cls_head[1].weight.detach().clone()
    handles = m.enable_ste_weight_qat(net)
    assert len(handles) > 0
    loss = net(x)[0].sum() + net(x)[1].sum()
    loss.backward()
    assert net.cls_head[1].weight.grad is not None
    assert float(net.cls_head[1].weight.grad.abs().sum()) > 0.0
    assert torch.equal(net.cls_head[1].weight.detach(), master_w)
    for h in handles:
        h.remove()

    fp32_p, int8_p, diff = m.export_and_quantize_onnx(net, tmp_path, size=288)
    assert fp32_p.is_file() and int8_p.is_file() and diff < 1e-2

    student = VisionStudent(int8_p, list(m.CATS_26), size=288, temperature=2.0, threads=2)
    student.load()
    prep = PreparedImage(Image.new("RGB", (320, 240), (120, 140, 160)), "test")
    top, _, probs, s_emb = student._infer_full_with_emb(prep)
    assert len(top) == 5 and 0.99 <= sum(probs.values()) <= 1.01
    assert s_emb is not None and s_emb.shape == (1024,)
    assert abs(float(np.linalg.norm(s_emb)) - 1.0) < 1e-4


def test_benign_student_blend_hazard_guard_and_knn_cap():
    sp = {"plastic_hdpe": 0.90, "plastic_pp": 0.09, "medical": 0.01}
    cur_c = {"plastic_hdpe": 0.70, "plastic_pp": 0.30}
    cur_l = {"plastic_hdpe": 0.70, "plastic_pp": 0.30}
    zs_c = {"plastic_hdpe": 0.40, "plastic_pp": 0.60}
    zs_l_haz = {"plastic_hdpe": 0.43, "hazardous_chemical": 0.135}
    assert VisionStudent.blend(sp, cur_c, cur_l, zs_c, zs_l_haz, 0.75, has_knn=False) is None

    zs_l_safe = {"plastic_hdpe": 0.43, "hazardous_chemical": 0.05}
    res = VisionStudent.blend(sp, cur_c, cur_l, zs_c, zs_l_safe, 0.75, has_knn=True)
    assert res is not None and abs(res[0]["plastic_hdpe"] - 0.78) < 0.01
