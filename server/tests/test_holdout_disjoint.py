# File: server/tests/test_holdout_disjoint.py
"""B3 regression guard: verify holdout_v1 is strictly dHash-disjoint from all splits/evals."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import build_holdout_v1 as bh  # noqa: E402

WORKSPACE = Path(__file__).resolve().parents[3]
HOLDOUT_PATH = WORKSPACE / "waste_context" / "eval_reports" / "eval_manifest_holdout_v1.json"
HOLDOUT_V2_PATH = WORKSPACE / "waste_context" / "eval_reports" / "eval_manifest_holdout_v2.json"
HAZARD_IDS = {"battery", "ewaste_small", "ewaste_large", "hazardous_chemical", "medical"}


def test_verify_manifest_disjoint_detects_cross_internal_and_path_leaks(tmp_path: Path):
    ev_dir = tmp_path / "evals"
    ev_dir.mkdir()
    base_hashes = [0x0123456789ABCDEF + i * 0x1111111111111111 for i in range(4)]
    for i, name in enumerate(bh.ALL_EXISTING_SPLITS):
        items = [{"path": str(tmp_path / f"split_{i}.jpg"), "dhash": f"{base_hashes[0]:016x}"}]
        (ev_dir / name).write_text(json.dumps({"items": items}), encoding="utf-8")

    # 1. Exact path collision fails
    m_path = tmp_path / "m_path.json"
    m_path.write_text(
        json.dumps({"items": [{"path": str(tmp_path / "split_0.jpg"), "dhash": "ffffffffffffffff"}]}),
        encoding="utf-8",
    )
    assert any("path overlap" in e for e in bh.verify_manifest_disjoint(m_path, ev_dir, 6))

    # 2. Cross-split 2-bit near-duplicate fails
    near_h = base_hashes[0] ^ 0x3
    m_cross = tmp_path / "m_cross.json"
    m_cross.write_text(
        json.dumps({"items": [{"path": str(tmp_path / "new1.jpg"), "dhash": f"{near_h:016x}"}]}),
        encoding="utf-8",
    )
    assert any("cross-split dHash overlap" in e for e in bh.verify_manifest_disjoint(m_cross, ev_dir, 6))

    # 3. Internal pairwise near-duplicate fails
    far1 = base_hashes[0] ^ 0xFFFF0000FFFF0000
    far2 = far1 ^ 0x7  # hamming 3 from far1
    m_int = tmp_path / "m_int.json"
    m_int.write_text(
        json.dumps({"items": [
            {"path": str(tmp_path / "a.jpg"), "dhash": f"{far1:016x}"},
            {"path": str(tmp_path / "b.jpg"), "dhash": f"{far2:016x}"},
        ]}),
        encoding="utf-8",
    )
    assert any("internal dHash overlap" in e for e in bh.verify_manifest_disjoint(m_int, ev_dir, 6))

    # 4. Genuinely distant hashes pass
    far3 = 0x0F0F0F0F0F0F0F0F ^ base_hashes[0]
    m_ok = tmp_path / "m_ok.json"
    m_ok.write_text(
        json.dumps({"items": [
            {"path": str(tmp_path / "ok1.jpg"), "dhash": f"{far1:016x}"},
            {"path": str(tmp_path / "ok2.jpg"), "dhash": f"{far3:016x}"},
        ]}),
        encoding="utf-8",
    )
    assert bh.verify_manifest_disjoint(m_ok, ev_dir, 6) == []
    assert bh.find_overlapping_indices(
        np.array([far1], dtype=np.uint64), np.array([far1 ^ 0xF], dtype=np.uint64), 6,
    ).tolist() == [True]


def test_real_holdout_v1_frozen_and_disjoint():
    if not HOLDOUT_PATH.is_file():
        pytest.skip("local waste_context holdout manifest not present in CI")
    doc = json.loads(HOLDOUT_PATH.read_text("utf-8"))
    items = doc.get("items") or []
    assert len(items) >= 300
    assert HAZARD_IDS <= {it["label"] for it in items}
    assert bh.verify_manifest_disjoint(HOLDOUT_PATH, HOLDOUT_PATH.parent, 6) == []


def test_real_holdout_v2_frozen_and_disjoint():
    if not HOLDOUT_V2_PATH.is_file():
        pytest.skip("local waste_context holdout_v2 manifest not present in CI")
    doc = json.loads(HOLDOUT_V2_PATH.read_text("utf-8"))
    items = doc.get("items") or []
    assert len(items) >= 400
    assert doc.get("label_checked_pre_eval") is True
    assert HAZARD_IDS <= {it["label"] for it in items}
    extra = ("eval_manifest_holdout_v1.json", "eval_manifest_live100.json", "val_conformal_manifest.json")
    assert bh.verify_manifest_disjoint(HOLDOUT_V2_PATH, HOLDOUT_V2_PATH.parent, 6, extra_splits=extra) == []
