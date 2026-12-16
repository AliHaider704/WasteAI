# File: scripts/build_holdout_v1.py
"""Build and verify strictly dHash-disjoint holdout_v1 (>=300) and live100 manifests."""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import io
import json
import random
import shutil
import sqlite3
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = REPO_ROOT.parent
EVAL_DIR = WORKSPACE_ROOT / "waste_context" / "eval_reports"
DS_ROOT = WORKSPACE_ROOT / "datasets_for_WasteAI"
EXTS = {".jpg", ".jpeg", ".png", ".webp"}
_POP8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
ALL_EXISTING_SPLITS = (
    "gen2_train.json", "gen2_knn_pool.json", "gen2_val_stacker.json", "gen2_val_conformal.json",
    "eval_manifest_30.json", "eval_manifest_200.json",
    "eval_manifest_iraqi_val.json", "eval_manifest_medical_ext.json",
)
HAZARD_TARGETS = {
    "medical": 25, "battery": 25, "ewaste_small": 25, "ewaste_large": 25, "hazardous_chemical": 22,
}
BENIGN_TARGETS = {
    "cardboard": 20, "carton_beverage": 18, "paper": 20, "glass": 20,
    "metal_aluminum": 18, "metal_steel": 14, "organic_food": 20, "organic_garden": 15,
    "plastic_pet": 20, "plastic_hdpe": 15, "plastic_ldpe": 15, "plastic_pp": 12,
    "textile": 18, "wood": 15, "construction": 12,
}
TARGETS = {**HAZARD_TARGETS, **BENIGN_TARGETS}
UA = "WasteAI-HoldoutV1/1.0 (https://wasteai.duckdns.org; research)"


def _dhash_img(im: Image.Image) -> int:
    rgb = ImageOps.exif_transpose(im).convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    g = np.asarray(rgb, dtype=np.int16)
    out = 0
    for b in (g[:, 1:] > g[:, :-1]).reshape(-1):
        out = (out << 1) | int(b)
    return out


def find_overlapping_indices(
    cand_hashes: np.ndarray, ref_hashes: np.ndarray, thresh: int = 6
) -> np.ndarray:
    """Return boolean mask of candidate hashes within Hamming <= thresh of any ref hash."""
    if len(cand_hashes) == 0 or len(ref_hashes) == 0:
        return np.zeros(len(cand_hashes), dtype=bool)
    out = np.zeros(len(cand_hashes), dtype=bool)
    for start in range(0, len(cand_hashes), 32):
        chunk = cand_hashes[start:start + 32]
        xor = (chunk[:, None] ^ ref_hashes[None, :]).view(np.uint8).reshape(len(chunk), len(ref_hashes), 8)
        out[start:start + 32] = (_POP8[xor].sum(axis=2) <= thresh).any(axis=1)
    return out


def load_all_exclusions(
    eval_dir: Path = EVAL_DIR, splits: tuple[str, ...] = ALL_EXISTING_SPLITS
) -> tuple[set[str], np.ndarray]:
    """Load all resolved paths and 64-bit dHashes across existing train/val/eval splits."""
    paths: set[str] = set()
    hashes: list[int] = []
    for fn in splits:
        mp = eval_dir / fn
        if not mp.is_file():
            raise FileNotFoundError(f"missing exclusion split: {mp}")
        for it in json.loads(mp.read_text("utf-8")).get("items") or []:
            if "path" in it:
                paths.add(str(Path(it["path"]).resolve()).lower())
            dh = it.get("dhash") or it.get("dhash_hex")
            if dh:
                hashes.append(int(dh, 16))
    return paths, np.asarray(hashes, dtype=np.uint64)


def verify_manifest_disjoint(
    manifest_path: Path,
    eval_dir: Path = EVAL_DIR,
    thresh: int = 6,
    extra_splits: tuple[str, ...] = (),
) -> list[str]:
    """Verify a frozen holdout manifest has 0 path, cross-split, or internal dHash leaks."""
    doc = json.loads(manifest_path.read_text("utf-8"))
    items = doc.get("items") or []
    if not items:
        return ["empty manifest"]
    splits = tuple(dict.fromkeys(ALL_EXISTING_SPLITS + extra_splits))
    excl_paths, excl_hashes = load_all_exclusions(eval_dir, splits)
    cand_hashes = np.asarray([int(it["dhash"], 16) for it in items], dtype=np.uint64)
    errs: list[str] = []
    for i, it in enumerate(items):
        if str(Path(it["path"]).resolve()).lower() in excl_paths:
            errs.append(f"path overlap at index {i}: {it['path']}")
    cross = find_overlapping_indices(cand_hashes, excl_hashes, thresh)
    if cross.any():
        errs.append(f"cross-split dHash overlap (<= {thresh}) on {int(cross.sum())} items")
    for i in range(len(cand_hashes)):
        xor = (cand_hashes[i] ^ cand_hashes[i + 1:]).view(np.uint8).reshape(-1, 8)
        if len(xor) and (_POP8[xor].sum(axis=1) <= thresh).any():
            errs.append(f"internal dHash overlap at index {i}")
            break
    return errs


def _accept_batch(
    cands: list[tuple[str, bytes, str]], taken: dict[str, list[dict]],
    all_hashes: list[int], excl_arr: np.ndarray, img_root: Path, thresh: int = 6,
) -> None:
    parsed: list[tuple[str, bytes, str, int]] = []
    for cat, raw, src in cands:
        if len(taken[cat]) >= TARGETS[cat]:
            continue
        try:
            with Image.open(io.BytesIO(raw)) as im:
                if min(im.size) < 96:
                    continue
                h = _dhash_img(im)
            parsed.append((cat, raw, src, h))
        except Exception:
            continue
    if not parsed:
        return
    h_arr = np.asarray([p[3] for p in parsed], dtype=np.uint64)
    drop = find_overlapping_indices(h_arr, excl_arr, thresh)
    for idx, (cat, raw, src, h) in enumerate(parsed):
        if drop[idx] or len(taken[cat]) >= TARGETS[cat]:
            continue
        if all_hashes and find_overlapping_indices(
            np.array([h], dtype=np.uint64), np.asarray(all_hashes, dtype=np.uint64), thresh
        )[0]:
            continue
        out_dir = img_root / cat
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{cat}_{len(taken[cat]) + 1:04d}.jpg"
        with Image.open(io.BytesIO(raw)) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
            rgb.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
            rgb.save(out_path, "JPEG", quality=92)
        all_hashes.append(h)
        taken[cat].append({
            "label": cat, "path": str(out_path.resolve()), "dhash": f"{h:016x}", "source": src,
        })


def _harvest_folders(
    taken: dict[str, list[dict]], all_hashes: list[int], excl_paths: set[str],
    excl_arr: np.ndarray, img_root: Path, rng: random.Random,
) -> None:
    tb = DS_ROOT / "_raw_downloads/TrashBox/TrashBox_train_dataset_subfolders"
    sources: list[tuple[str, str, Path]] = [
        ("hazardous_chemical", "iraqi_knn", DS_ROOT / "iraqi_knn_bank/hazardous_chemical"),
        ("hazardous_chemical", "trashbox_spray", tb / "metal/spray cans"),
        ("medical", "iraqi_knn", DS_ROOT / "iraqi_knn_bank/medical"),
        ("carton_beverage", "iraqi_knn", DS_ROOT / "iraqi_knn_bank/carton_beverage"),
        ("metal_steel", "iraqi_knn", DS_ROOT / "iraqi_knn_bank/metal_steel"),
        ("metal_aluminum", "iraqi_knn", DS_ROOT / "iraqi_knn_bank/metal_aluminum"),
        ("plastic_hdpe", "iraqi_knn", DS_ROOT / "iraqi_knn_bank/plastic_hdpe"),
        ("plastic_pp", "iraqi_knn", DS_ROOT / "iraqi_knn_bank/plastic_pp"),
        ("plastic_ldpe", "iraqi_knn", DS_ROOT / "iraqi_knn_bank/plastic_ldpe"),
        ("plastic_pet", "iraqi_knn", DS_ROOT / "iraqi_knn_bank/plastic_pet"),
        ("paper", "iraqi_knn", DS_ROOT / "iraqi_knn_bank/paper"),
        ("glass", "iraqi_knn", DS_ROOT / "iraqi_knn_bank/glass"),
        ("cardboard", "iraqi_knn", DS_ROOT / "iraqi_knn_bank/cardboard"),
        ("carton_beverage", "trashbox_tetrapak", tb / "paper/tetra pak"),
        ("glass", "archive_orig", DS_ROOT / "archive/original/glass"),
        ("cardboard", "archive_orig", DS_ROOT / "archive/original/cardboard"),
        ("paper", "archive_orig", DS_ROOT / "archive/original/paper"),
        ("textile", "archive_orig", DS_ROOT / "archive/original/clothes"),
        ("textile", "archive_orig", DS_ROOT / "archive/original/shoes"),
        ("battery", "archive_orig", DS_ROOT / "archive/original/battery"),
    ]
    batch: list[tuple[str, bytes, str]] = []
    for cat, src, folder in sources:
        if len(taken[cat]) >= TARGETS[cat] or not folder.is_dir():
            continue
        files = [f for f in sorted(folder.iterdir()) if f.is_file() and f.suffix.lower() in EXTS]
        rng.shuffle(files)
        for fp in files[:500]:
            if len(taken[cat]) >= TARGETS[cat]:
                break
            if str(fp.resolve()).lower() in excl_paths:
                continue
            batch.append((cat, fp.read_bytes(), src))
            if len(batch) >= 64:
                _accept_batch(batch, taken, all_hashes, excl_arr, img_root)
                batch.clear()
    if batch:
        _accept_batch(batch, taken, all_hashes, excl_arr, img_root)


def _harvest_zips(
    dl_dir: Path, taken: dict[str, list[dict]], all_hashes: list[int],
    excl_arr: np.ndarray, img_root: Path, rng: random.Random,
) -> None:
    con = sqlite3.connect(str(DS_ROOT / "wasteai_100k/_meta/index.db"))
    used_ext = {(s, e) for s, e in con.execute("SELECT source, ext_id FROM images").fetchall() if e}
    con.close()
    ew_large = {"air-conditioner", "microwave", "refrigerator", "television", "washing machine", "printer"}
    seg_map = {
        "food_waste": "organic_food", "leaf_waste": "organic_garden", "wood_waste": "wood",
        "paper_waste": "paper", "metal_cans": "metal_aluminum", "plastic_bags": "plastic_ldpe",
        "plastic_bottles": "plastic_pet", "ewaste": "ewaste_small",
    }

    def map_zip(tag: str, folder: str) -> str | None:
        low = folder.strip().lower()
        if tag in ("k_medwaste4", "k_pharma_me"):
            return "medical"
        if tag == "k_constr":
            return "construction"
        if tag == "k_ewaste18":
            return "battery" if low == "battery" else ("ewaste_large" if low in ew_large else "ewaste_small")
        if tag == "k_seg5":
            return seg_map.get(low)
        return None

    for zname, tag in (
        ("archive.zip", "k_medwaste4"), ("archive_3.zip", "k_ewaste18"),
        ("archive_5.zip", "k_seg5"), ("archive_1.zip", "k_constr"),
    ):
        zp = dl_dir / zname
        if not zp.is_file():
            continue
        with zipfile.ZipFile(zp) as zf:
            names = [n for n in sorted(zf.namelist())
                     if n.lower().endswith(tuple(EXTS)) and "__macosx" not in n.lower()]
            rng.shuffle(names)
            batch: list[tuple[str, bytes, str]] = []
            seen_per_cat: Counter[str] = Counter()
            for n in names:
                if (tag, n) in used_ext:
                    continue
                sub = Path(n).parts[-2] if len(Path(n).parts) >= 2 else ""
                cat = map_zip(tag, sub)
                if (
                    not cat or cat not in TARGETS or len(taken[cat]) >= TARGETS[cat]
                    or seen_per_cat[cat] >= 500
                ):
                    continue
                seen_per_cat[cat] += 1
                batch.append((cat, zf.read(n), tag))
                if len(batch) >= 64:
                    _accept_batch(batch, taken, all_hashes, excl_arr, img_root)
                    batch.clear()
            if batch:
                _accept_batch(batch, taken, all_hashes, excl_arr, img_root)


def _fetch_url(url: str) -> bytes | None:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=8) as r:
            return r.read()
    except (urllib.error.URLError, OSError):
        return None


def _harvest_wikimedia(
    taken: dict[str, list[dict]], all_hashes: list[int], excl_arr: np.ndarray, img_root: Path,
) -> None:
    queries_by_cat = {
        "hazardous_chemical": (
            "bleach bottle", "paint can", "motor oil bottle", "pesticide bottle", "detergent bottle",
        ),
        "battery": ("lithium battery", "car battery", "AA batteries", "rechargeable battery"),
        "ewaste_large": (
            "old microwave oven", "broken refrigerator", "desktop printer",
            "broken television", "washing machine", "computer monitor",
        ),
        "medical": ("medical waste container", "pill blister pack", "disposable syringe"),
        "carton_beverage": ("milk carton", "juice carton", "tetra pak", "drink carton"),
        "paper": ("crumpled paper", "newspaper stack", "waste paper"),
        "glass": ("glass wine bottle", "broken glass jar"),
        "metal_aluminum": ("crushed aluminum can", "soda can", "beer can", "aluminum foil"),
        "metal_steel": ("tin food can", "steel soup can"),
        "plastic_pet": ("plastic water bottle", "clear PET bottle", "plastic soda bottle"),
        "plastic_hdpe": ("plastic milk jug", "shampoo bottle"),
        "plastic_ldpe": ("plastic shopping bag", "bubble wrap"),
        "plastic_pp": ("yogurt cup", "plastic food container"),
        "organic_garden": ("fallen autumn leaves", "garden trimmings compost"),
        "textile": ("old clothes pile", "worn sneakers shoes", "denim jeans"),
        "wood": ("scrap timber wood", "wooden pallet", "sawmill wood"),
        "construction": ("broken concrete rubble", "brick debris pile", "construction waste"),
    }
    for cat, queries in queries_by_cat.items():
        if len(taken[cat]) >= TARGETS[cat]:
            continue
        urls: list[str] = []
        for q in queries:
            params = urllib.parse.urlencode({
                "action": "query", "format": "json", "generator": "search", "gsrnamespace": "6",
                "gsrsearch": q, "gsrlimit": "50", "prop": "imageinfo",
                "iiprop": "url|mime", "iiurlwidth": "480",
            })
            try:
                api_url = f"https://commons.wikimedia.org/w/api.php?{params}"
                req = urllib.request.Request(api_url, headers={"User-Agent": UA})
                with urllib.request.urlopen(req, timeout=8) as r:
                    pages = (json.loads(r.read().decode("utf-8")).get("query") or {}).get("pages") or {}
                for p in pages.values():
                    ii = (p.get("imageinfo") or [{}])[0]
                    url = ii.get("thumburl") or ii.get("url")
                    if url and str(ii.get("mime") or "") in ("image/jpeg", "image/png", "image/webp"):
                        urls.append(str(url))
            except Exception:
                continue
            time.sleep(0.25)
            if len(urls) >= TARGETS[cat] * 2:
                break
        if not urls:
            continue
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            fetched = [(cat, raw, "wikimedia_cc") for raw in pool.map(_fetch_url, urls) if raw]
        _accept_batch(fetched, taken, all_hashes, excl_arr, img_root)
        print(f"  [wiki] {cat}: {len(taken[cat])}/{TARGETS[cat]}", flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=20261216)
    ap.add_argument("--dl-dir", type=Path, default=DS_ROOT / "_raw_downloads")
    ap.add_argument("--out", type=Path, default=EVAL_DIR / "eval_manifest_holdout_v1.json")
    ap.add_argument("--live-out", type=Path, default=EVAL_DIR / "eval_manifest_live100.json")
    ap.add_argument("--img-root", type=Path, default=DS_ROOT / "holdout_v1_clean")
    ap.add_argument("--topup", action="store_true")
    args = ap.parse_args(argv)

    rng = random.Random(args.seed)
    excl_paths, excl_arr = load_all_exclusions(EVAL_DIR)
    taken: dict[str, list[dict]] = {c: [] for c in TARGETS}
    all_hashes: list[int] = []
    if args.topup and args.out.is_file():
        old_items = json.loads(args.out.read_text("utf-8")).get("items") or []
        for it in old_items:
            if it["label"] in taken and Path(it["path"]).is_file():
                taken[it["label"]].append(it)
                all_hashes.append(int(it["dhash"], 16))
        print(f"[topup] loaded {sum(len(v) for v in taken.values())} existing items", flush=True)
    else:
        if args.img_root.exists():
            shutil.rmtree(args.img_root, ignore_errors=True)
        print("[1/3] folders...", flush=True)
        _harvest_folders(taken, all_hashes, excl_paths, excl_arr, args.img_root, rng)
        print(f"[folders] sum={sum(len(v) for v in taken.values())}", flush=True)
        _harvest_zips(args.dl_dir, taken, all_hashes, excl_arr, args.img_root, rng)
        print(f"[zips] sum={sum(len(v) for v in taken.values())}", flush=True)
    _harvest_wikimedia(taken, all_hashes, excl_arr, args.img_root)

    items = [it for c in sorted(TARGETS) for it in taken[c]]
    assert len(items) >= 300, f"expected >= 300 holdout items, got {len(items)}"
    counts = dict(Counter(it["label"] for it in items))
    doc = {
        "name": "eval_manifest_holdout_v1", "seed": args.seed, "hamming_thresh": 6,
        "count": len(items), "per_class": counts, "items": items,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes((json.dumps(doc, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    sha = hashlib.sha256(args.out.read_bytes()).hexdigest()
    errs = verify_manifest_disjoint(args.out, EVAL_DIR, 6)
    if errs:
        raise RuntimeError(f"holdout verification failed: {errs}")

    live_items: list[dict] = []
    used_p: set[str] = set()
    for c in sorted(TARGETS):
        pool = list(taken[c])
        rng.shuffle(pool)
        take = 6 if c in HAZARD_TARGETS else 5
        for it in pool[:take]:
            live_items.append(it)
            used_p.add(it["path"])
    if len(live_items) < 100:
        leftovers = [it for it in items if it["path"] not in used_p]
        rng.shuffle(leftovers)
        live_items.extend(leftovers[: 100 - len(live_items)])
    rng.shuffle(live_items)
    live_items = live_items[:100]
    assert len(live_items) == 100, f"expected 100 live items, got {len(live_items)}"
    live_doc = {
        "name": "eval_manifest_live100", "seed": args.seed, "parent": str(args.out.name),
        "count": len(live_items), "per_class": dict(Counter(it["label"] for it in live_items)),
        "items": live_items,
    }
    args.live_out.write_bytes((json.dumps(live_doc, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    print(f"holdout={len(items)} sha256={sha} counts={counts}")
    print(f"live100={len(live_items)} counts={live_doc['per_class']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
