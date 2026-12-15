# File: server/tests/test_gen2_wave2a_cache.py
"""Tests for Gen-2 Wave 2A deterministic camera views, shard packing & teacher cache gates."""
from __future__ import annotations

import json
import sys
import tarfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import gen2_views as gv  # noqa: E402
import modal_gen2_cache as mgc  # noqa: E402


def test_deterministic_views_and_validation():
    img = Image.linear_gradient("L").resize((320, 240)).convert("RGB")
    for k in (0, 1, 2):
        v_a = gv.make_camera_view(img, item_idx=42, view_k=k, out_size=288)
        v_b = gv.make_camera_view(img, item_idx=42, view_k=k, out_size=288)
        assert v_a.size == (288, 288) and v_a.mode == "RGB"
        assert np.array_equal(np.asarray(v_a), np.asarray(v_b))

    v_diff = gv.make_camera_view(img, item_idx=43, view_k=2, out_size=288)
    assert not np.array_equal(np.asarray(v_a), np.asarray(v_diff))
    with pytest.raises(ValueError):
        gv.make_camera_view(img, item_idx=1, view_k=3)

    clean = gv.make_clean_eval_view(img, out_size=288)
    assert clean.size == (288, 288) and clean.mode == "RGB"


def test_isotropic_normalization_reduces_cone_and_rejects_nan():
    rng = np.random.default_rng(7)
    base = np.ones((64, 128), dtype=np.float32) * 3.0
    raw = base + rng.normal(0.0, 0.35, size=(64, 128)).astype(np.float32)
    raw /= np.linalg.norm(raw, axis=1, keepdims=True)
    raw_cos = float(((raw @ raw.T).sum() - len(raw)) / (len(raw) * (len(raw) - 1)))

    mean = raw.mean(axis=0)
    iso = gv.isotropic_normalize(raw, mean)
    assert iso.dtype == np.float16 and iso.shape == (64, 128)
    iso_f = iso.astype(np.float32)
    norms = np.linalg.norm(iso_f, axis=1)
    assert np.allclose(norms, 1.0, atol=2e-2)
    iso_cos = float(((iso_f @ iso_f.T).sum() - len(iso_f)) / (len(iso_f) * (len(iso_f) - 1)))
    assert iso_cos < raw_cos

    bad = raw.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        gv.isotropic_normalize(bad, mean)
    bad_inf = raw.copy()
    bad_inf[0, 0] = np.inf
    with pytest.raises(ValueError):
        gv.isotropic_normalize(bad_inf, mean)

    tensor_3d = raw[:30].reshape(10, 3, 128)
    iso_3d = gv.isotropic_normalize(tensor_3d, mean)
    assert iso_3d.shape == (10, 3, 128) and iso_3d.dtype == np.float16


def test_pack_split_shards_and_manifest_verification(tmp_path):
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    items = []
    for i, lbl in enumerate(("glass", "medical", "battery", "plastic_pvc", "wood")):
        p = img_dir / f"img_{i}.png"
        Image.new("RGB", (400, 300), (20 * i, 100, 200)).save(p)
        items.append({"label": lbl, "path": str(p), "iraqi": int(i == 1), "dhash": f"{i:016x}"})
    m_path = tmp_path / "split.json"
    m_path.write_text(json.dumps({"items": items}), encoding="utf-8")

    out_dir = tmp_path / "shards"
    meta = gv.pack_split_shards(m_path, out_dir, "mini", mgc.CATS_26, shard_size=3, max_side=288, workers=2)
    assert meta["count"] == 5 and len(meta["shards"]) == 2
    assert len(meta["records"]) == 5 and meta["records"][1]["iraqi"] == 1
    assert (out_dir / "mini_meta.json").is_file()
    with tarfile.open(out_dir / "mini_00.tar", "r") as tf:
        assert tf.getnames() == ["000000.jpg", "000001.jpg", "000002.jpg"]

    valid_summary = {
        "train_total": 87153, "views_per_image": 3, "val_stacker": 1912, "val_conformal": 1931,
        "siglip_dim": 1024, "radio_dim": 1280, "nan_inf_count": 0, "val_stacker_siglip_top1": 0.62,
        "files": {"siglip_mean.npy": {"sha256": "a" * 64}},
    }
    gv.verify_cache_manifest(valid_summary, 87153, 1912, 1931)
    bad = dict(valid_summary, nan_inf_count=2)
    with pytest.raises(ValueError):
        gv.verify_cache_manifest(bad, 87153, 1912, 1931)


def test_verify_no_eval_leak_catches_close_dhash(tmp_path, monkeypatch):
    ctx = tmp_path / "eval_reports"
    ctx.mkdir()
    eval_doc = {"items": [{"path": str(tmp_path / "e0.jpg"), "dhash": "0000000000000000"}]}
    for m in mgc.EVAL_MANIFESTS:
        (ctx / m).write_text(json.dumps(eval_doc), encoding="utf-8")
    (ctx / "gen2_clean.json").write_text(
        json.dumps({"items": [{"path": str(tmp_path / "c0.jpg"), "dhash": "ffffffffffffffff"}]}),
        encoding="utf-8",
    )
    (ctx / "gen2_leak.json").write_text(
        json.dumps({"items": [{"path": str(tmp_path / "l0.jpg"), "dhash": "000000000000000f"}]}),
        encoding="utf-8",
    )
    monkeypatch.setattr(mgc, "CONTEXT_REPORTS", ctx)
    mgc._verify_no_eval_leak(("clean",))
    with pytest.raises(AssertionError, match="dHash leak"):
        mgc._verify_no_eval_leak(("leak",))
