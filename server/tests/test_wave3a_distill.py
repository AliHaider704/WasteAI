# File: server/tests/test_wave3a_distill.py
"""Unit and smoke tests for Wave 3A dataset builder & C-RADIOv4 distillation script."""
from __future__ import annotations

import importlib.util
import json
import sqlite3
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from app import catalog

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS_DIR / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_cats_26_and_hazard_sync():
    distill = _load_script("distill_dinov3_student")
    prep = _load_script("prepare_wave3a_dataset")
    expected = tuple(sorted(catalog.by_id("en")))
    assert distill.CATS_26 == expected
    assert len(distill.CATS_26) == 26
    assert distill.HAZARD_IDS == prep.HAZARD_IDS
    assert set(distill.GROUP_OF) == set(expected)


def test_prepare_wave3a_dataset_disjoint_and_leak_free(tmp_path):
    prep = _load_script("prepare_wave3a_dataset")
    prep._ensure_imports()
    import eval_harness

    ds_dir = tmp_path / "wasteai_100k"
    eval_dir = tmp_path / "eval_reports"
    eval_dir.mkdir()
    cats = sorted(catalog.by_id("en"))

    # Create 5 distinct synthetic images per category + 1 leaked eval image in medical
    db_path = ds_dir / "index.db"
    rows = []
    for ci, cat in enumerate(cats):
        (ds_dir / cat).mkdir(parents=True, exist_ok=True)
        for j in range(5):
            # Deterministic unique texture per (class, idx) -> distinct 64-bit dHash
            rng_img = np.random.default_rng(ci * 100 + j + 1)
            arr = rng_img.integers(0, 256, (32, 32, 3), dtype=np.uint8)
            rel = f"{cat}/img_{j}.jpg"
            p = ds_dir / rel
            Image.fromarray(arr).save(p)
            hx = f"{eval_harness.dhash(p):016x}"
            rows.append((rel, cat, "kaggle_orig" if j % 2 == 0 else "k_pharma_me", cat, 0, hx))

    with sqlite3.connect(db_path) as con:
        con.execute(
            "CREATE TABLE images (rel_path TEXT, category_id TEXT, source TEXT, "
            "sublabel TEXT, is_iraqi_market INTEGER, dhash_hex TEXT)"
        )
        con.executemany("INSERT INTO images VALUES (?,?,?,?,?,?)", rows)
        con.commit()

    # Mark medical/img_0 by path in eval_manifest_30, and medical/img_1 by dHash from another path
    leaked_p = ds_dir / "medical" / "img_0.jpg"
    dup_img = tmp_path / "external_dup.jpg"
    Image.open(ds_dir / "medical" / "img_1.jpg").save(dup_img)
    dup_hx = f"{eval_harness.dhash(dup_img):016x}"
    (eval_dir / "eval_manifest_30.json").write_text(json.dumps({"items": [{"path": str(leaked_p)}]}))
    (eval_dir / "eval_manifest_200.json").write_text(json.dumps({"items": []}))
    (eval_dir / "eval_manifest_iraqi_val.json").write_text(
        json.dumps({"items": [{"path": str(dup_img), "dhash": dup_hx}]})
    )

    splits, meta = prep.build_splits(db_path, ds_dir, eval_dir, seed=42, hamming_thresh=4)
    assert meta["dropped_eval_path"] == 1
    assert meta["dropped_eval_dhash"] >= 1
    all_test = {r["rel"] for r in splits["test"]}
    all_val = {r["rel"] for r in splits["val"]}
    all_train = {r["rel"] for r in splits["train"]}
    assert all(c > 0 for cat_c in meta["per_category"].values() for c in cat_c.values())
    assert not (all_test & all_val) and not (all_test & all_train) and not (all_val & all_train)
    assert not ({"medical/img_0.jpg", "medical/img_1.jpg"} & (all_test | all_val | all_train))

    out_zip = tmp_path / "wave3a.zip"
    prep.write_outputs(splits, meta, out_zip, tmp_path / "test.json", tmp_path / "val.json")
    assert out_zip.is_file()
    with zipfile.ZipFile(out_zip) as zf:
        assert "metadata.json" in zf.namelist()


def test_distill_math_scan_and_cli_defaults(tmp_path):
    distill = _load_script("distill_dinov3_student")
    (tmp_path / "battery").mkdir()
    Image.new("RGB", (8, 8)).save(tmp_path / "battery" / "a.jpg")
    paths, ys = distill.scan_split(tmp_path)
    assert len(paths) == 1 and ys.tolist() == [0]

    logits = np.array([[4.0, 0.0] + [-2.0] * 24, [0.0, 4.0] + [-2.0] * 24], dtype=np.float32)
    labels = np.array([0, 9], dtype=np.int64)  # 0=battery, 9=medical
    t = distill.fit_temperature(logits, labels)
    assert 0.5 <= t <= 3.5
    s = distill.summarize_logits(logits, labels, temp=1.0)
    assert s["strict_top1"] == 0.5 and s["hazard_recall"] == 0.5 and s["medical_recall"] == 0.0
    no_haz = distill.summarize_logits(logits[:1], np.array([1], dtype=np.int64), temp=1.0)
    assert no_haz["hazard_recall"] == 1.0 and no_haz["hazard_as_safe_ok_rate"] == 0.0
    args = distill.parse_args(["--data-dir", "d", "--out-dir", "o", "--smoke-test"])
    assert args.no_teachers is True and args.epochs == 1 and "convnext_small" in args.backbone
