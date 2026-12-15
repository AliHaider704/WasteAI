# File: server/tests/test_gen2_wave0_foundation.py
"""Tests for Gen-2 Part 1 (Wave 0): Modal budget guard, MIT CL audit & 4-way splits."""
from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import clean_dataset_cl as cl  # noqa: E402
import modal_guard as mg  # noqa: E402
import prepare_gen2_splits as gs  # noqa: E402

from app import catalog  # noqa: E402


def test_modal_guard_budget_privacy_and_volume_purge(tmp_path: Path, monkeypatch):
    ledger = tmp_path / "ledger.json"
    env_ok = tmp_path / ".env.example"
    env_ok.write_text("MODAL_FALLBACK_ENABLED=false\n", encoding="utf-8")
    monkeypatch.delenv("MODAL_FALLBACK_ENABLED", raising=False)
    assert mg.check_fallback_disabled(env_ok) is True

    env_bad = tmp_path / ".env.bad"
    env_bad.write_text("MODAL_FALLBACK_ENABLED=true\n", encoding="utf-8")
    with pytest.raises(RuntimeError):
        mg.check_fallback_disabled(env_bad)

    monkeypatch.setenv("MODAL_FALLBACK_ENABLED", "true")
    with pytest.raises(RuntimeError):
        mg.check_fallback_disabled(env_ok)
    monkeypatch.delenv("MODAL_FALLBACK_ENABLED", raising=False)

    res0 = mg.check_budget(ledger, planned_usd=6.0, cap=24.0)
    assert res0["remaining_usd"] == 24.0
    mg.record_spend(ledger, "part3_cache", 6.0, "ok", cap=24.0)
    mg.record_spend(ledger, "part4_train", 8.0, "ok", cap=24.0)
    with pytest.raises(ValueError, match="cap exceeded"):
        mg.check_budget(ledger, planned_usd=10.5, cap=24.0)
    with pytest.raises(ValueError, match="cap exceeded"):
        mg.record_spend(ledger, "too_much", 11.0, cap=24.0)
    for bad_num in (float("nan"), float("inf"), -1.0):
        with pytest.raises(ValueError, match="finite"):
            mg.check_budget(ledger, planned_usd=bad_num, cap=24.0)
        with pytest.raises(ValueError, match="finite"):
            mg.record_spend(ledger, "bad_num", bad_num, cap=24.0)

    calls: list[list[str]] = []

    class _Proc:
        def __init__(self, out: str = "") -> None:
            self.returncode = 0
            self.stdout = out
            self.stderr = ""

    def _fake_run(cmd, **_kw):
        calls.append(cmd)
        if "list" in cmd:
            return _Proc(json.dumps([
                {"name": "wasteai-gen2-tmp"}, {"Name": "wasteai-old"}, {"name": "other-vol"},
            ]))
        return _Proc("")

    monkeypatch.setattr(mg.subprocess, "run", _fake_run)
    with pytest.raises(ValueError, match="prefix"):
        mg.purge_volumes(["modal"], prefix="   ", confirm=True)
    dry = mg.purge_volumes(["modal"], prefix="wasteai-", confirm=False)
    assert dry == ["wasteai-gen2-tmp", "wasteai-old"]
    assert not any("delete" in c for c in calls)

    deleted = mg.purge_volumes(["modal"], prefix="wasteai-", confirm=True)
    assert deleted == ["wasteai-gen2-tmp", "wasteai-old"]
    assert any("delete" in c and "wasteai-gen2-tmp" in c for c in calls)


def test_confident_learning_exemptions_unrepresented_and_cap(tmp_path: Path):
    cats = ["battery", "medical", "plastic_pet", "plastic_pvc", "organic_food"]
    counts = {"battery": 1500, "medical": 7000, "plastic_pet": 2000, "plastic_pvc": 20, "organic_food": 5000}
    probs_rows, labels, sources = [], [], []
    # Populate battery, medical, plastic_pet, plastic_pvc; omit organic_food from off_hf
    for _ in range(10):
        probs_rows.append([0.90, 0.03, 0.03, 0.02, 0.02])
        labels.append(0)
        sources.append("off_hf")
        probs_rows.append([0.03, 0.91, 0.02, 0.02, 0.02])
        labels.append(1)
        sources.append("off_hf")
        probs_rows.append([0.02, 0.02, 0.92, 0.02, 0.02])
        labels.append(2)
        sources.append("off_hf")
        probs_rows.append([0.02, 0.02, 0.03, 0.91, 0.02])
        labels.append(3)
        sources.append("off_hf")

    # Add corrupted rows: battery (exempt), medical (exempt), plastic_pet->organic_food (unrepresented),
    # curated kaggle_orig (keep), plastic_pvc<800 (exempt)
    noisy = [
        ([0.02, 0.02, 0.92, 0.02, 0.02], 0, "off_hf"),
        ([0.02, 0.02, 0.92, 0.02, 0.02], 1, "off_hf"),
        ([0.02, 0.02, 0.02, 0.02, 0.92], 2, "off_hf"),     # idx 42 -> predicted class unrepresented
        ([0.02, 0.02, 0.92, 0.02, 0.02], 2, "kaggle_orig"),
        ([0.02, 0.02, 0.92, 0.02, 0.02], 3, "off_hf"),
    ]
    for pr, lb, sr in noisy:
        probs_rows.append(pr)
        labels.append(lb)
        sources.append(sr)

    idx_list, rep = cl.find_label_issues(
        np.asarray(probs_rows), np.asarray(labels), sources, cats,
        class_counts=counts, max_frac_per_class=0.15,
    )
    assert idx_list == [42]
    assert rep["unrepresented_in_target"] == ["organic_food"]

    # Verify max_frac_per_class truncation on heavily corrupted small-count test
    idx_cap, rep_cap = cl.find_label_issues(
        np.asarray(probs_rows), np.asarray(labels), sources, cats,
        class_counts={
            "battery": 1500, "medical": 7000, "plastic_pet": 6,
            "plastic_pvc": 20, "organic_food": 5000,
        },
        min_class_size=1, max_frac_per_class=0.15,
    )
    assert rep_cap["quarantined_by_class"].get("plastic_pet", 0) == 0  # int(0.15 * 6) == 0

    bad_onnx = tmp_path / "bad.onnx"
    bad_onnx.write_bytes(b"corrupt")
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        cl.score_with_onnx(bad_onnx, [tmp_path / "x.jpg"], expected_sha256="0" * 64)
    assert cl.score_with_onnx(bad_onnx, [], expected_sha256="").shape == (0, 26)


def test_prepare_gen2_splits_disjoint_iraqi_and_fail_closed(tmp_path: Path):
    cats = sorted(catalog.by_id("en"))
    ds_dir = tmp_path / "wasteai_100k"
    ev_dir = tmp_path / "eval_reports"
    ds_dir.mkdir()
    ev_dir.mkdir()
    db_path = ds_dir / "index.db"

    with sqlite3.connect(db_path) as con:
        con.execute(
            """CREATE TABLE images (
                id INTEGER PRIMARY KEY AUTOINCREMENT, rel_path TEXT UNIQUE NOT NULL,
                category_id TEXT NOT NULL, source TEXT NOT NULL, sublabel TEXT NOT NULL,
                region TEXT NOT NULL, is_iraqi_market INTEGER NOT NULL,
                dhash_hex TEXT NOT NULL, ext_id TEXT DEFAULT '', width INT, height INT
            )"""
        )
        seq = 1
        quar_rel = eval_colliding_hash = ""
        for ci, cat in enumerate(cats):
            (ds_dir / cat).mkdir(exist_ok=True)
            n_items = 28 if ci == 0 else 12
            for j in range(n_items):
                rel = f"{cat}/img_{j:03d}.jpg"
                (ds_dir / rel).write_bytes(b"jpg")
                h_val = ((seq * 0x9E3779B97F4A7C15) & ((1 << 64) - 1))
                seq += 1
                hx = f"{h_val:016x}"
                if ci == 0 and j == 0:
                    quar_rel = rel
                if ci == 0 and j == 1:
                    eval_colliding_hash = hx
                # Also plant one duplicate near-hash in cat 0 to verify near-dup purging
                if ci == 0 and j == 2:
                    hx = f"{((seq - 2) * 0x9E3779B97F4A7C15) & ((1 << 64) - 1) ^ 1:016x}"
                is_iq = 1 if (j % 2 == 0) else 0
                src = "off_hf" if j % 2 == 0 else "kaggle_orig"
                con.execute(
                    "INSERT INTO images (rel_path, category_id, source, sublabel, region, "
                    "is_iraqi_market, dhash_hex, width, height) VALUES (?,?,?,?,?,?,?,?,?)",
                    (rel, cat, src, "sub", "en:iraq" if is_iq else "global", is_iq, hx, 256, 256),
                )
        con.commit()

    quar_path = tmp_path / "cl_quarantine.json"
    quar_path.write_text(json.dumps({"quarantined_rel_paths": [quar_rel]}), encoding="utf-8")

    missing_quar = tmp_path / "missing_quarantine.json"
    for i, mname in enumerate(gs.EVAL_MANIFESTS):
        ev_img = tmp_path / f"ev_{i}.jpg"
        ev_img.write_bytes(b"jpg")
        hx = (
            eval_colliding_hash if i == 0
            else f"{((5000 + i) * 0x9E3779B97F4A7C15) & ((1 << 64) - 1):016x}"
        )
        (ev_dir / mname).write_text(
            json.dumps({"items": [{"path": str(ev_img), "dhash": hx, "label": "glass"}]}),
            encoding="utf-8",
        )

    with pytest.raises(FileNotFoundError, match="quarantine"):
        gs.build_gen2_splits(db_path, ds_dir, ev_dir, quarantine_path=missing_quar)

    splits, meta = gs.build_gen2_splits(
        db_path, ds_dir, ev_dir, quarantine_path=quar_path, knn_total_target=80,
    )
    assert meta["leak_assertions_passed"] is True
    assert meta["dropped_quarantine"] == 1
    assert meta["dropped_eval_dhash"] >= 1
    assert meta["iraqi_totals"]["train"] > 0 and meta["iraqi_totals"]["knn_pool"] > 0
    for c, counts in meta["per_category"].items():
        assert counts["train"] >= counts["knn_pool"], f"train < knn_pool for {c}"
    all_rels = [r["rel"] for lst in splits.values() for r in lst]
    assert quar_rel not in all_rels and len(all_rels) == len(set(all_rels))
