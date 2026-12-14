# File: scripts/prepare_wave3a_dataset.py
"""Wave 3A: build leak-free train/val/test dataset ZIP & manifests from wasteai_100k."""
from __future__ import annotations

import argparse
import json
import random
import sqlite3
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SERVER_DIR = ROOT / "server"
HAZARD_IDS = frozenset({"battery", "hazardous_chemical", "medical", "ewaste_small", "ewaste_large"})
_POP8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
TEST_QUOTA = {"medical": 60, "battery": 15, "hazardous_chemical": 15, "ewaste_small": 15,
              "ewaste_large": 15, "plastic_pvc": 4, "wood": 10}
VAL_QUOTA = {"medical": 120, "plastic_pvc": 3, "wood": 20}
TRAIN_FULL = frozenset({
    "medical", "hazardous_chemical", "battery", "organic_garden", "general_residual",
    "construction", "metal_other", "plastic_other", "plastic_ps", "wood", "plastic_pvc",
})


def _ensure_imports() -> None:
    for p in (str(SERVER_DIR), str(ROOT / "scripts")):
        if p not in sys.path:
            sys.path.insert(0, p)


def _load_excl(eval_dir: Path) -> tuple[set[str], np.ndarray]:
    import eval_harness

    paths: set[str] = set()
    hashes: list[int] = []
    for name in ("eval_manifest_30.json", "eval_manifest_200.json", "eval_manifest_iraqi_val.json"):
        mp = eval_dir / name
        if not mp.is_file():
            raise FileNotFoundError(f"required exclusion manifest missing: {mp}")
        for it in json.loads(mp.read_text("utf-8")).get("items") or []:
            p = Path(it["path"]).resolve()
            paths.add(str(p).lower())
            h = int(it["dhash"], 16) if it.get("dhash") else eval_harness.dhash(p)
            hashes.append(h)
    return paths, np.asarray(hashes, dtype=np.uint64)


def _masked_le(hashes: np.ndarray, excl: np.ndarray, thresh: int) -> np.ndarray:
    if len(hashes) == 0 or len(excl) == 0:
        return np.zeros(len(hashes), dtype=bool)
    out = np.zeros(len(hashes), dtype=bool)
    for start in range(0, len(hashes), 4096):
        chunk = hashes[start:start + 4096]
        xor = (chunk[:, None] ^ excl[None, :]).view(np.uint8).reshape(len(chunk), len(excl), 8)
        dist = _POP8[xor].sum(axis=2)
        out[start:start + 4096] = (dist <= thresh).any(axis=1)
    return out


def _pick_source_balanced(
    rows: list[dict], target: int, rng: random.Random, prefer_iraqi: bool,
) -> list[dict]:
    if target <= 0 or not rows:
        return []
    if len(rows) <= target:
        return list(rows)
    by_src: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_src[r["source"]].append(r)
    for lst in by_src.values():
        rng.shuffle(lst)
        if prefer_iraqi:
            lst.sort(key=lambda x: -int(x["iraqi"]))
    out: list[dict] = []
    srcs = sorted(by_src)
    while len(out) < target and any(by_src[s] for s in srcs):
        for s in srcs:
            if by_src[s] and len(out) < target:
                out.append(by_src[s].pop(0))
    return out


def _balance_medical(rows: list[dict], target: int, rng: random.Random) -> list[dict]:
    by_src: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        key = r["source"] if r["source"] in ("k_medwaste4", "trashbox", "k_pharma_me") else "other"
        by_src[key].append(r)
    for lst in by_src.values():
        rng.shuffle(lst)
    out: list[dict] = []
    main_srcs = [s for s in ("k_medwaste4", "trashbox", "k_pharma_me") if by_src[s]]
    while len(out) < target and any(by_src[s] for s in main_srcs):
        for s in main_srcs:
            if by_src[s] and len(out) < target:
                out.append(by_src[s].pop(0))
    leftover = [r for s in by_src for r in by_src[s]]
    rng.shuffle(leftover)
    return out + leftover[: max(0, target - len(out))]


def build_splits(
    db_path: Path, dataset_dir: Path, eval_dir: Path, seed: int = 42, hamming_thresh: int = 6,
) -> tuple[dict[str, list[dict]], dict]:
    """Create disjoint train / val / test splits across all 26 categories with zero leakage."""
    _ensure_imports()
    from app import catalog

    cats = sorted(catalog.by_id("en"))
    assert len(cats) == 26
    excl_paths, excl_hashes = _load_excl(eval_dir)

    with sqlite3.connect(db_path) as con:
        raw_rows = con.execute(
            "SELECT rel_path, category_id, source, sublabel, is_iraqi_market, dhash_hex FROM images"
        ).fetchall()

    pool: list[dict] = []
    all_hashes: list[int] = []
    drop_path = 0
    for rel, cat, src, sub, irq, hx in raw_rows:
        if cat not in cats:
            continue
        fp = (dataset_dir / rel).resolve()
        if str(fp).lower() in excl_paths or not fp.is_file():
            drop_path += 1
            continue
        pool.append({"rel": rel, "path": str(fp), "label": cat, "source": src,
                     "sublabel": sub, "iraqi": int(irq), "dhash": hx})
        all_hashes.append(int(hx, 16))

    hash_arr = np.asarray(all_hashes, dtype=np.uint64)
    leak_mask = _masked_le(hash_arr, excl_hashes, hamming_thresh)
    clean_rows = [r for r, drop in zip(pool, leak_mask, strict=True) if not drop]
    drop_hash = int(leak_mask.sum())

    by_cat: dict[str, list[dict]] = defaultdict(list)
    for r in clean_rows:
        by_cat[r["label"]].append(r)

    rng = random.Random(seed)
    splits: dict[str, list[dict]] = {"test": [], "val": [], "train": []}
    per_cat_counts: dict[str, dict[str, int]] = {c: {"train": 0, "val": 0, "test": 0} for c in cats}

    # Pass 1: select test split across all 26 categories, then purge near-dups from remaining pool
    rem_by_cat: dict[str, list[dict]] = {}
    for cat in cats:
        items = by_cat[cat]
        assert items, f"missing category {cat}"
        n_test = min(TEST_QUOTA.get(cat, 11), max(1, len(items) // 4))
        t_rows = _balance_medical(items, n_test, rng) if cat == "medical" else _pick_source_balanced(
            items, n_test, rng, prefer_iraqi=True,
        )
        t_rels = {r["rel"] for r in t_rows}
        rem_by_cat[cat] = [r for r in items if r["rel"] not in t_rels]
        splits["test"].extend(t_rows)
        per_cat_counts[cat]["test"] = len(t_rows)

    t_h = np.asarray([int(r["dhash"], 16) for r in splits["test"]], dtype=np.uint64)
    for cat in cats:
        ch = np.asarray([int(r["dhash"], 16) for r in rem_by_cat[cat]], dtype=np.uint64)
        mask = _masked_le(ch, t_h, hamming_thresh)
        rem_by_cat[cat] = [r for r, drop in zip(rem_by_cat[cat], mask, strict=True) if not drop]

    # Pass 2: select conformal val split, then purge near-dups from remaining pool
    for cat in cats:
        rem = rem_by_cat[cat]
        n_val = min(VAL_QUOTA.get(cat, 48), max(1, int(0.15 * len(rem))))
        v_rows = _balance_medical(rem, n_val, rng) if cat == "medical" else _pick_source_balanced(
            rem, n_val, rng, prefer_iraqi=False,
        )
        v_rels = {r["rel"] for r in v_rows}
        rem_by_cat[cat] = [r for r in rem if r["rel"] not in v_rels]
        splits["val"].extend(v_rows)
        per_cat_counts[cat]["val"] = len(v_rows)

    v_h = np.asarray([int(r["dhash"], 16) for r in splits["val"]], dtype=np.uint64)
    tv_h = np.concatenate([t_h, v_h])

    # Pass 3: select balanced train split strictly disjoint from test + val
    for cat in cats:
        rem2 = rem_by_cat[cat]
        ch = np.asarray([int(r["dhash"], 16) for r in rem2], dtype=np.uint64)
        mask = _masked_le(ch, tv_h, hamming_thresh)
        rem2 = [r for r, drop in zip(rem2, mask, strict=True) if not drop]
        if cat == "medical":
            tr_rows = _balance_medical(rem2, min(3500, len(rem2)), rng)
        elif cat in TRAIN_FULL:
            tr_rows = rem2
            rng.shuffle(tr_rows)
        else:
            tr_rows = _pick_source_balanced(rem2, 1200, rng, prefer_iraqi=True)
        splits["train"].extend(tr_rows)
        per_cat_counts[cat]["train"] = len(tr_rows)

    # Strict cross-split leakage & hash assertions (chunk large tr_h axis)
    tr_h = np.asarray([int(r["dhash"], 16) for r in splits["train"]], dtype=np.uint64)
    assert not _masked_le(t_h, excl_hashes, hamming_thresh).any()
    assert not _masked_le(v_h, excl_hashes, hamming_thresh).any()
    assert not _masked_le(tr_h, excl_hashes, hamming_thresh).any()
    assert not _masked_le(tr_h, tv_h, hamming_thresh).any()
    assert not _masked_le(t_h, v_h, hamming_thresh).any()

    meta = {
        "seed": seed, "hamming_thresh": hamming_thresh, "categories": cats,
        "dropped_eval_path": drop_path, "dropped_eval_dhash": drop_hash,
        "totals": {k: len(v) for k, v in splits.items()}, "per_category": per_cat_counts,
    }
    return splits, meta


def write_outputs(splits: dict[str, list[dict]], meta: dict, out_zip: Path,
                  test_manifest: Path, val_manifest: Path) -> None:
    for mpath, split_name in ((test_manifest, "test"), (val_manifest, "val")):
        mpath.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "seed": meta["seed"], "hamming": meta["hamming_thresh"],
            "items": [{"label": r["label"], "path": r["path"], "dhash": r["dhash"], "source": r["source"]}
                      for r in splits[split_name]],
        }
        mpath.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("metadata.json", json.dumps(meta, indent=2))
        for split_name in ("train", "val", "test"):
            for i, r in enumerate(splits[split_name]):
                fname = Path(r["rel"]).name
                zf.write(r["path"], f"{split_name}/{r['label']}/{i:05d}_{fname}")
    print(f"[zip] wrote {out_zip} ({out_zip.stat().st_size / (1024 * 1024):.1f} MB) | {meta['totals']}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    base_ds = ROOT.parent / "datasets_for_WasteAI" / "wasteai_100k"
    ev_dir = ROOT.parent / "waste_context" / "eval_reports"
    ap.add_argument("--db", type=Path, default=base_ds / "_meta" / "index.db")
    ap.add_argument("--dataset-dir", type=Path, default=base_ds)
    ap.add_argument("--eval-dir", type=Path, default=ev_dir)
    ap.add_argument("--out-zip", type=Path, default=Path("wave3a_dataset.zip"))
    ap.add_argument("--test-manifest", type=Path, default=ev_dir / "eval_manifest_medical_ext.json")
    ap.add_argument("--val-manifest", type=Path, default=ev_dir / "val_conformal_manifest.json")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--hamming", type=int, default=6)
    args = ap.parse_args(argv)
    splits, meta = build_splits(args.db, args.dataset_dir, args.eval_dir, args.seed, args.hamming)
    write_outputs(splits, meta, args.out_zip, args.test_manifest, args.val_manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
