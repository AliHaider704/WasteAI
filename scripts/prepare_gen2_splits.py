# File: scripts/prepare_gen2_splits.py
"""Gen-2 Part 1: Build 4 strictly dHash-disjoint internal splits (train/knn/stacker/conformal)."""
from __future__ import annotations

import argparse
import json
import random
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SERVER_DIR = ROOT / "server"
EVAL_MANIFESTS = (
    "eval_manifest_30.json",
    "eval_manifest_200.json",
    "eval_manifest_iraqi_val.json",
    "eval_manifest_medical_ext.json",
)
FIXED_VAL_QUOTA = {
    "medical": 160,
    "battery": 90,
    "hazardous_chemical": 90,
    "ewaste_small": 90,
    "ewaste_large": 90,
}


def _ensure_imports() -> None:
    for p in (str(SERVER_DIR), str(ROOT / "scripts")):
        if p not in sys.path:
            sys.path.insert(0, p)


def load_all_eval_exclusions(eval_dir: Path) -> tuple[set[str], np.ndarray]:
    """Load paths and dHashes across ALL 4 frozen eval manifests."""
    _ensure_imports()
    import eval_harness

    paths: set[str] = set()
    hashes: list[int] = []
    for name in EVAL_MANIFESTS:
        mp = eval_dir / name
        if not mp.is_file():
            raise FileNotFoundError(f"required eval manifest missing: {mp}")
        for it in json.loads(mp.read_text("utf-8")).get("items") or []:
            fp = Path(it["path"]).resolve()
            paths.add(str(fp).lower())
            hashes.append(int(it["dhash"], 16) if it.get("dhash") else eval_harness.dhash(fp))
    return paths, np.asarray(hashes, dtype=np.uint64)


def _purge_near(rows: list[dict], ref_hashes: np.ndarray, thresh: int) -> list[dict]:
    from prepare_wave3a_dataset import _masked_le

    if not rows or len(ref_hashes) == 0:
        return list(rows)
    ch = np.asarray([int(r["dhash"], 16) for r in rows], dtype=np.uint64)
    mask = _masked_le(ch, ref_hashes, thresh)
    return [r for r, drop in zip(rows, mask, strict=True) if not drop]


def _pick_val(cat: str, rows: list[dict], target: int, rng: random.Random) -> list[dict]:
    from prepare_wave3a_dataset import _balance_medical, _pick_source_balanced

    if cat == "medical":
        return _balance_medical(rows, min(target, len(rows)), rng)
    return _pick_source_balanced(rows, min(target, len(rows)), rng, prefer_iraqi=False)


def _val_target(cat: str, rem_len: int) -> int:
    if cat in FIXED_VAL_QUOTA:
        return min(FIXED_VAL_QUOTA[cat], max(1, int(0.12 * rem_len)))
    return min(70, max(1, int(0.08 * rem_len)))


def _pick_knn(rows: list[dict], target: int, rng: random.Random) -> list[dict]:
    """Select kNN prototypes while retaining >= 50% of Iraqi-market items for train."""
    if target <= 0 or not rows:
        return []
    pri0: list[dict] = []
    pri1: list[dict] = []
    for r in rows:
        if r["iraqi"] == 1 or r["source"] in ("k_pharma_me", "k_medwaste4"):
            pri0.append(r)
        else:
            pri1.append(r)
    rng.shuffle(pri0)
    rng.shuffle(pri1)
    # Keep half of domain-specific pri0 images for training generalization
    iq_take = min(target, max(1, len(pri0) // 2)) if pri0 else 0
    picked = pri0[:iq_take]
    rem_need = max(0, target - len(picked))
    return picked + pri1[:rem_need]


def build_gen2_splits(
    db_path: Path,
    dataset_dir: Path,
    eval_dir: Path,
    quarantine_path: Path | None = None,
    knn_total_target: int = 10000,
    seed: int = 42,
    hamming_thresh: int = 6,
) -> tuple[dict[str, list[dict]], dict]:
    """Create 4 strictly dHash-disjoint splits without artificial 1,200/class train cap."""
    _ensure_imports()
    from app import catalog
    from prepare_wave3a_dataset import HAZARD_IDS, _masked_le

    cats = sorted(catalog.by_id("en"))
    assert len(cats) == 26
    excl_paths, excl_hashes = load_all_eval_exclusions(eval_dir)

    q_rels: set[str] = set()
    if quarantine_path is not None:
        if not quarantine_path.is_file():
            raise FileNotFoundError(f"required quarantine file missing: {quarantine_path}")
        q_doc = json.loads(quarantine_path.read_text("utf-8"))
        q_rels = set(q_doc.get("quarantined_rel_paths") or [])

    with sqlite3.connect(db_path) as con:
        raw_rows = con.execute(
            "SELECT rel_path, category_id, source, sublabel, is_iraqi_market, dhash_hex FROM images"
        ).fetchall()

    pool: list[dict] = []
    all_hashes: list[int] = []
    drop_path = drop_quar = 0
    for rel, cat, src, sub, irq, hx in raw_rows:
        if cat not in cats:
            continue
        if rel in q_rels:
            drop_quar += 1
            continue
        fp = (dataset_dir / rel).resolve()
        if str(fp).lower() in excl_paths or not fp.is_file():
            drop_path += 1
            continue
        pool.append({"rel": rel, "path": str(fp), "label": cat, "source": src,
                     "sublabel": sub, "iraqi": int(irq), "dhash": hx})
        all_hashes.append(int(hx, 16))

    leak_mask = _masked_le(np.asarray(all_hashes, dtype=np.uint64), excl_hashes, hamming_thresh)
    clean_rows = [r for r, drop in zip(pool, leak_mask, strict=True) if not drop]
    drop_hash = int(leak_mask.sum())

    by_cat: dict[str, list[dict]] = defaultdict(list)
    for r in clean_rows:
        by_cat[r["label"]].append(r)

    rng = random.Random(seed)
    splits: dict[str, list[dict]] = {"val_conformal": [], "val_stacker": [], "knn_pool": [], "train": []}
    per_cat: dict[str, dict[str, int]] = {c: {k: 0 for k in splits} for c in cats}

    rem_by_cat = {c: list(by_cat[c]) for c in cats}
    for pass_name in ("val_conformal", "val_stacker"):
        chosen_hashes: list[int] = []
        for cat in cats:
            items = rem_by_cat[cat]
            assert items, f"missing category {cat}"
            picked = _pick_val(cat, items, _val_target(cat, len(items)), rng)
            p_rels = {r["rel"] for r in picked}
            rem_by_cat[cat] = [r for r in items if r["rel"] not in p_rels]
            splits[pass_name].extend(picked)
            per_cat[cat][pass_name] = len(picked)
            chosen_hashes.extend(int(r["dhash"], 16) for r in picked)
        ref_arr = np.asarray(chosen_hashes, dtype=np.uint64)
        for cat in cats:
            rem_by_cat[cat] = _purge_near(rem_by_cat[cat], ref_arr, hamming_thresh)

    # Pass 3: kNN pool scaled inside target budget while strictly preserving >= 65-85% for train
    base_cap = max(30, knn_total_target // len(cats))
    knn_hashes: list[int] = []
    for cat in cats:
        items = rem_by_cat[cat]
        is_scarce = len(items) < 1500 or (cat in HAZARD_IDS and len(items) < 2000)
        frac_cap = int((0.15 if is_scarce else 0.35) * len(items))
        boost = 150 if any(r["iraqi"] for r in items) else 0
        avail_for_knn = min(base_cap + boost, frac_cap)
        picked = _pick_knn(items, avail_for_knn, rng)
        p_rels = {r["rel"] for r in picked}
        rem_by_cat[cat] = [r for r in items if r["rel"] not in p_rels]
        splits["knn_pool"].extend(picked)
        per_cat[cat]["knn_pool"] = len(picked)
        knn_hashes.extend(int(r["dhash"], 16) for r in picked)
    knn_ref = np.asarray(knn_hashes, dtype=np.uint64)
    for cat in cats:
        rem_by_cat[cat] = _purge_near(rem_by_cat[cat], knn_ref, hamming_thresh)

    # Pass 4: train receives ALL remaining clean golden images (no artificial 1,200 cap)
    for cat in cats:
        tr = rem_by_cat[cat]
        rng.shuffle(tr)
        splits["train"].extend(tr)
        per_cat[cat]["train"] = len(tr)
        assert per_cat[cat]["train"] >= per_cat[cat]["knn_pool"], f"train < knn_pool for {cat}"

    # Exhaustive pairwise dHash leak assertion across all 4 internal splits + 4 eval manifests
    split_hashes = {
        name: np.asarray([int(r["dhash"], 16) for r in lst], dtype=np.uint64)
        for name, lst in splits.items()
    }
    names = list(splits)
    for idx, n1 in enumerate(names):
        assert not _masked_le(split_hashes[n1], excl_hashes, hamming_thresh).any(), f"eval leak in {n1}"
        for n2 in names[idx + 1:]:
            assert not _masked_le(split_hashes[n1], split_hashes[n2], hamming_thresh).any(), (
                f"{n1}<->{n2} leak"
            )

    iraqi_by_split = {
        k: sum(1 for r in v if r["iraqi"] == 1) for k, v in splits.items()
    }
    meta = {
        "seed": seed,
        "hamming_thresh": hamming_thresh,
        "categories": cats,
        "dropped_quarantine": drop_quar,
        "dropped_eval_path": drop_path,
        "dropped_eval_dhash": drop_hash,
        "leak_assertions_passed": True,
        "totals": {k: len(v) for k, v in splits.items()},
        "iraqi_totals": iraqi_by_split,
        "per_category": per_cat,
    }
    return splits, meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    base_ds = ROOT.parent / "datasets_for_WasteAI" / "wasteai_100k"
    ev_dir = ROOT.parent / "waste_context" / "eval_reports"
    ap.add_argument("--db", type=Path, default=base_ds / "_meta" / "index.db")
    ap.add_argument("--dataset-dir", type=Path, default=base_ds)
    ap.add_argument("--eval-dir", type=Path, default=ev_dir)
    ap.add_argument("--quarantine", type=Path, default=base_ds / "_meta" / "cl_quarantine.json")
    ap.add_argument("--knn-target", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--hamming", type=int, default=6)
    args = ap.parse_args(argv)

    splits, meta = build_gen2_splits(
        args.db, args.dataset_dir, args.eval_dir, args.quarantine, args.knn_target, args.seed, args.hamming,
    )
    args.eval_dir.mkdir(parents=True, exist_ok=True)
    for split_name, rows in splits.items():
        mp = args.eval_dir / f"gen2_{split_name}.json"
        payload = {
            "seed": meta["seed"], "hamming": meta["hamming_thresh"],
            "items": [{"label": r["label"], "path": r["path"], "dhash": r["dhash"],
                       "source": r["source"], "iraqi": r["iraqi"]} for r in rows],
        }
        mp.write_bytes((json.dumps(payload, indent=2) + "\n").encode("utf-8"))
    (args.eval_dir / "gen2_splits_summary.json").write_bytes(
        (json.dumps(meta, indent=2) + "\n").encode("utf-8")
    )
    print(
        f"[splits done] totals={meta['totals']} | iraqi={meta['iraqi_totals']} | "
        f"dropped=(quar:{meta['dropped_quarantine']}, "
        f"path:{meta['dropped_eval_path']}, hash:{meta['dropped_eval_dhash']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
