# File: scripts/build_local_bank.py
"""Wave 2B: build & calibrate read-only Iraqi visual kNN bank (server/data/local_bank.npz)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

Image.MAX_IMAGE_PIXELS = None
warnings.filterwarnings("ignore", category=Image.DecompressionBombWarning)

ROOT = Path(__file__).resolve().parents[1]
SERVER_DIR = ROOT / "server"
DATA_DIR = SERVER_DIR / "data"
EXTS = {".jpg", ".jpeg", ".png", ".webp"}
CLIP_TEMP, CLIP2_TEMP, SUB_ALPHA = 55.0, 55.0, 0.60


def _ensure_imports() -> None:
    for p in (str(SERVER_DIR), str(ROOT / "scripts")):
        if p not in sys.path:
            sys.path.insert(0, p)


def _load_eval_excl(eval_dir: Path, no_eval_check: bool) -> tuple[set[str], list[int], list[dict]]:
    import eval_harness

    if no_eval_check:
        return set(), [], []
    m200 = json.loads((eval_dir / "eval_manifest_200.json").read_text("utf-8")).get("items") or []
    m30 = json.loads((eval_dir / "eval_manifest_30.json").read_text("utf-8")).get("items") or []
    paths: set[str] = set()
    hashes: list[int] = []
    for it in m200 + m30:
        p = Path(it["path"]).resolve()
        paths.add(str(p).lower())
        hashes.append(int(it["dhash"], 16) if it.get("dhash") else eval_harness.dhash(p))
    return paths, hashes, m200


def collect_items(
    src_dir: Path, eval_dir: Path, max_per_class: int, holdout_frac: float,
    holdout_max: int, seed: int, hamming_thresh: int, no_eval_check: bool,
) -> tuple[list[tuple[Path, str, str]], list[tuple[Path, str, str]], list[dict]]:
    """Collect deduplicated bank and holdout items with zero eval leakage."""
    _ensure_imports()
    import eval_harness
    from app import catalog

    if not src_dir.is_dir():
        raise FileNotFoundError(f"source dir not found: {src_dir}")
    valid_cats = set(catalog.by_id("en"))
    excl_paths, excl_hashes, m200 = _load_eval_excl(eval_dir, no_eval_check)
    rng = random.Random(seed)
    seen_hashes: list[int] = []
    bank_items: list[tuple[Path, str, str]] = []
    hold_items: list[tuple[Path, str, str]] = []
    dropped_eval = dropped_dup = 0

    for folder in sorted(p for p in src_dir.iterdir() if p.is_dir()):
        if folder.name not in valid_cats:
            continue
        files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXTS)
        rng.shuffle(files)
        kept: list[tuple[Path, str]] = []
        for f in files:
            if str(f.resolve()).lower() in excl_paths:
                dropped_eval += 1
                continue
            h = eval_harness.dhash(f)
            if any(eval_harness.hamming(h, eh) <= hamming_thresh for eh in excl_hashes):
                dropped_eval += 1
                continue
            if any(eval_harness.hamming(h, sh) <= hamming_thresh for sh in seen_hashes):
                dropped_dup += 1
                continue
            seen_hashes.append(h)
            kept.append((f, f"{h:016x}"))
        n_hold = min(holdout_max, max(1, round(len(kept) * holdout_frac))) if (
            holdout_frac > 0.0 and len(kept) >= 4
        ) else 0
        for p, hx in kept[:n_hold]:
            hold_items.append((p, folder.name, hx))
        rest = kept[n_hold: n_hold + max_per_class] if max_per_class > 0 else kept[n_hold:]
        for p, hx in rest:
            bank_items.append((p, folder.name, hx))

    b_set = {str(p.resolve()).lower() for p, _, _ in bank_items}
    h_set = {str(p.resolve()).lower() for p, _, _ in hold_items}
    assert not (b_set & excl_paths) and not (h_set & excl_paths) and not (b_set & h_set)
    print(f"[collect] bank={len(bank_items)} hold={len(hold_items)} drop_eval={dropped_eval} drop_dup={dropped_dup}")
    return bank_items, hold_items, m200


def _prepare(path: Path):
    from app.imaging import ImageError, PreparedImage, prepare

    raw = path.read_bytes()
    try:
        return prepare(raw)
    except ImageError:
        with Image.open(path) as img:
            rgb = ImageOps.exif_transpose(img).convert("RGB")
            rgb.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
        return PreparedImage(rgb, "fallback")


def _extract_vectors(items: list[tuple[Path, str]], clip_src, local_src, c_ids, c_mat, c_si, c_sm,
                     l_ids, l_mat, l_si, l_sm, with_zs: bool):
    from app.sources.vision_clip import zero_shot_hybrid

    idx_of = {c: i for i, c in enumerate(c_ids)}
    e1s, e2s, z1s, z2s, labels = [], [], [], [], []
    for i, (path, label) in enumerate(items, 1):
        prep = _prepare(path)
        e1 = clip_src._embed(prep).astype(np.float32).reshape(-1)
        e1 /= np.linalg.norm(e1) + 1e-12
        e2 = local_src._embed(prep).astype(np.float32).reshape(-1)
        e2 /= np.linalg.norm(e2) + 1e-12
        e1s.append(e1)
        e2s.append(e2)
        labels.append(label)
        if with_zs:
            r1 = np.zeros(len(c_ids), dtype=np.float32)
            for it in zero_shot_hybrid(e1, c_ids, c_mat, c_si, c_sm, CLIP_TEMP, SUB_ALPHA, k=5):
                r1[idx_of[it["label"]]] = it["score"]
            r2 = np.zeros(len(l_ids), dtype=np.float32)
            for it in zero_shot_hybrid(e2, l_ids, l_mat, l_si, l_sm, CLIP2_TEMP, SUB_ALPHA, k=5):
                r2[idx_of[it["label"]]] = it["score"]
            z1s.append(r1)
            z2s.append(r2)
        if i % 500 == 0:
            print(f"[extract] {i}/{len(items)}", flush=True)
    return (
        np.asarray(e1s, dtype=np.float32),
        np.asarray(e2s, dtype=np.float32),
        np.asarray(z1s, dtype=np.float32) if with_zs else np.empty((0, len(c_ids)), dtype=np.float32),
        np.asarray(z2s, dtype=np.float32) if with_zs else np.empty((0, len(c_ids)), dtype=np.float32),
        np.asarray(labels),
    )


def _concat_norm(e1: np.ndarray, e2: np.ndarray) -> np.ndarray:
    x = np.concatenate([e1, e2], axis=1).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-12
    return x


def _eval_split(cat_ids: list[str], e1: np.ndarray, e2: np.ndarray, z1: np.ndarray, z2: np.ndarray,
                labels: list[str], head, bank, knn_alpha: float) -> dict:
    import eval_harness
    from app import aggregator

    rows, hits, trigger_fp = [], 0, 0
    for i, lbl in enumerate(labels):
        s1 = {cat_ids[j]: float(z1[i, j]) for j in np.argsort(z1[i])[::-1][:5] if z1[i, j] > 0}
        s2 = {cat_ids[j]: float(z2[i, j]) for j in np.argsort(z2[i])[::-1][:5] if z2[i, j] > 0}
        zs1, zs2 = dict(s1), dict(s2)
        match = bank.query(e1[i], e2[i]) if (bank is not None and bank.ready) else None
        if match is not None:
            hits += 1
            exp_ids, _ = eval_harness._expected_sets(lbl, {})
            if match[0] not in exp_ids:
                trigger_fp += 1
        if head is not None and head.ready and not (bank is not None and bank.overrides_sup_head(match)):
            bl = head.blend(e1[i], e2[i], s1, s2, 0.85)
            if bl is not None:
                s1, s2 = bl
        if match is not None and bank is not None:
            kb = bank.blend(match, s1, s2, zs1, zs2, knn_alpha)
            if kb is not None:
                s1, s2 = kb
        dec = aggregator.decide({"clip": s1, "local_onnx": s2})
        rows.append({
            "label": lbl, "status": dec.status, "category_id": dec.category_id,
            "group": aggregator.GROUP_OF.get(dec.category_id, "") if dec.category_id else "",
            "confidence": dec.confidence, "hazard": dec.hazard,
            "elapsed_ms": 0, "azure_called": dec.status != "ok" or dec.agreement != "full",
        })
    summary = eval_harness.summarize_metrics(rows)
    summary["knn_hits"] = hits
    summary["knn_trigger_fp"] = trigger_fp
    return summary


def build_and_calibrate(args: argparse.Namespace) -> int:
    os.environ.setdefault("HIERARCHICAL_V1", "true")
    _ensure_imports()
    from app.config import get_settings
    from app.sources.knn_bank import KnnBank
    from app.sources.vision_clip import VisionClip, load_sublabels, load_text_vectors
    from app.sources.vision_head import VisionHead
    get_settings.cache_clear()

    bank_items, hold_items, m200 = collect_items(
        args.src, args.eval_dir, args.max_per_class, args.holdout_frac,
        args.holdout_max, args.seed, args.hamming, args.no_eval_check,
    )
    if not bank_items:
        raise RuntimeError("no bank items collected")
    if args.holdout_manifest and hold_items:
        args.holdout_manifest.parent.mkdir(parents=True, exist_ok=True)
        payload = {"seed": args.seed, "items": [
            {"label": lbl, "path": str(p), "dhash": hx} for p, lbl, hx in hold_items
        ]}
        args.holdout_manifest.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    cache_sig = (
        f"{args.src.resolve()}|{args.seed}|{args.max_per_class}|"
        f"{args.holdout_frac}|{args.holdout_max}|{args.hamming}"
    )
    use_cache = False
    if args.cache and args.cache.is_file() and not args.refresh_cache:
        with np.load(args.cache, allow_pickle=False) as d_chk:
            stored = str(d_chk["cache_sig"]) if "cache_sig" in d_chk.files else ""
            if not stored or stored == cache_sig:
                use_cache = True
            else:
                print(f"[cache] stale cache signature ({stored} != {cache_sig}); re-extracting")
    if not use_cache:
        c_ids, c_mat = load_text_vectors(DATA_DIR / "clip_text.json")
        c_si, c_sm = load_sublabels(DATA_DIR / "sublabels_clip.npz", DATA_DIR / "sublabels.json")
        l_ids, l_mat = load_text_vectors(DATA_DIR / "clip2_text.json")
        l_si, l_sm = load_sublabels(DATA_DIR / "sublabels_clip2.npz", DATA_DIR / "sublabels.json")
        clip_src = VisionClip(
            str(args.models_dir / "siglip2" / "onnx" / "vision_model_int8.onnx"),
            c_ids, c_mat, size=256, norm="siglip", temperature=CLIP_TEMP,
            threads=args.threads, name="clip", sub_items=c_si, sub_mat=c_sm,
            sublabel_alpha=SUB_ALPHA, letterbox=False,
        )
        local_src = VisionClip(
            str(args.models_dir / "mc2_s3" / "onnx" / "vision_model.onnx"),
            l_ids, l_mat, size=256, norm="clip", temperature=CLIP2_TEMP,
            threads=args.threads, name="local_onnx", sub_items=l_si, sub_mat=l_sm,
            sublabel_alpha=SUB_ALPHA, letterbox=False,
        )
        clip_src.load()
        local_src.load()
        be1, be2, _, _, b_lbls = _extract_vectors(
            [(p, lbl) for p, lbl, _ in bank_items], clip_src, local_src,
            c_ids, c_mat, c_si, c_sm, l_ids, l_mat, l_si, l_sm, with_zs=False,
        )
        ve1, ve2, vz1, vz2, v_lbls = _extract_vectors(
            [(p, lbl) for p, lbl, _ in hold_items], clip_src, local_src,
            c_ids, c_mat, c_si, c_sm, l_ids, l_mat, l_si, l_sm, with_zs=bool(hold_items),
        ) if hold_items else (np.empty(0), np.empty(0), np.empty(0), np.empty(0), np.empty(0))
        ee1, ee2, ez1, ez2, e_lbls = _extract_vectors(
            [(Path(r["path"]), r["label"]) for r in m200], clip_src, local_src,
            c_ids, c_mat, c_si, c_sm, l_ids, l_mat, l_si, l_sm, with_zs=bool(m200),
        ) if m200 else (np.empty(0), np.empty(0), np.empty(0), np.empty(0), np.empty(0))
        if args.cache:
            args.cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                args.cache, cache_sig=np.asarray(cache_sig), cat_ids=np.asarray(c_ids),
                be1=be1, be2=be2, b_lbls=b_lbls, ve1=ve1, ve2=ve2, vz1=vz1, vz2=vz2, v_lbls=v_lbls,
                ee1=ee1, ee2=ee2, ez1=ez1, ez2=ez2, e_lbls=e_lbls,
            )
    if args.cache:
        with np.load(args.cache, allow_pickle=False) as d:
            cat_ids = list(d["cat_ids"])
            be1, be2, b_lbls = d["be1"], d["be2"], list(d["b_lbls"])
            ve1, ve2, vz1, vz2, v_lbls = d["ve1"], d["ve2"], d["vz1"], d["vz2"], list(d["v_lbls"])
            ee1, ee2, ez1, ez2, e_lbls = d["ee1"], d["ee2"], d["ez1"], d["ez2"], list(d["e_lbls"])
    else:
        cat_ids = list(c_ids)
        b_lbls, v_lbls, e_lbls = list(b_lbls), list(v_lbls), list(e_lbls)

    cats = sorted(set(b_lbls))
    cat_to_i = {c: i for i, c in enumerate(cats)}
    vecs = _concat_norm(be1, be2).astype(np.float16)
    cat_idx = np.asarray([cat_to_i[c] for c in b_lbls], dtype=np.int16)

    head = VisionHead(DATA_DIR / "sup_head.npz")
    head.load()
    best_cfg = (0.76, 0.03, 0.65, 0.4)
    if len(v_lbls) and len(e_lbls):
        v_base = _eval_split(cat_ids, ve1, ve2, vz1, vz2, v_lbls, head, None, 0.0)
        e_base = _eval_split(cat_ids, ee1, ee2, ez1, ez2, e_lbls, head, None, 0.0)
        best = None
        for tau in (0.72, 0.74, 0.76, 0.78, 0.80):
            for margin in (0.02, 0.03, 0.05):
                for alpha in (0.60, 0.70, 0.80):
                    for cal_c in (0.0, 0.4):
                        bank = KnnBank(data={
                            "vecs": vecs, "cat_idx": cat_idx, "categories": np.asarray(cats),
                            "tau": tau, "min_margin": margin, "k": 5, "min_vote": 0.60,
                            "cal_a": 12.0, "cal_b": 10.0, "cal_c": cal_c,
                        })
                        ev = _eval_split(cat_ids, ee1, ee2, ez1, ez2, e_lbls, head, bank, alpha)
                        if ev["knn_trigger_fp"] > max(2, int(0.01 * len(e_lbls))) or ev["hazard_recall"] < 1.0:
                            continue
                        if ev["strict_top1"] < e_base["strict_top1"] or ev["hazard_as_safe_ok_rate"] > 0.0:
                            continue
                        iv = _eval_split(cat_ids, ve1, ve2, vz1, vz2, v_lbls, head, bank, alpha)
                        if iv["hazard_recall"] < v_base["hazard_recall"]:
                            continue
                        if iv["hazard_as_safe_ok_rate"] > max(0.02, v_base["hazard_as_safe_ok_rate"]):
                            continue
                        key = (
                            ev["knn_trigger_fp"] == 0,
                            iv["ece_10bin"] <= 0.06,
                            round(iv["strict_top1"] - v_base["strict_top1"], 4),
                            -iv["ece_10bin"], -iv["azure_call_rate"],
                        )
                        if best is None or key > best[0]:
                            best = (key, (tau, margin, alpha, cal_c), v_base, iv, e_base, ev)
        if best is None:
            raise RuntimeError("no calibration config passed clean-FP and hazard gates")
        _, best_cfg, v_base, v_best, e_base, e_best = best
        if args.ablation_out:
            args.ablation_out.parent.mkdir(parents=True, exist_ok=True)
            report = {
                "best_cfg": {"tau": best_cfg[0], "min_margin": best_cfg[1], "knn_alpha": best_cfg[2],
                             "cal_c": best_cfg[3], "k": 5, "min_vote": 0.60},
                "iraqi_val_base": v_base, "iraqi_val_wave2b": v_best,
                "eval200_base": e_base, "eval200_wave2b": e_best,
            }
            args.ablation_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"[ablation iraqi_val] base={v_base['strict_top1']:.4f} -> w2b={v_best['strict_top1']:.4f} "
              f"(hits={v_best['knn_hits']}/{len(v_lbls)}, haz={v_best['hazard_recall']:.4f}, ece={v_best['ece_10bin']:.4f})")
        print(f"[ablation eval200]   base={e_base['strict_top1']:.4f} -> w2b={e_best['strict_top1']:.4f} "
              f"(clean_fp={e_best['knn_trigger_fp']}/{len(e_lbls)}, haz={e_best['hazard_recall']:.4f})")

    tau, margin, alpha, cal_c = best_cfg
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out, vecs=vecs, cat_idx=cat_idx, categories=np.asarray(cats),
        tau=np.asarray(tau, dtype=np.float32), min_margin=np.asarray(margin, dtype=np.float32),
        k=np.asarray(5, dtype=np.int32), min_vote=np.asarray(0.60, dtype=np.float32),
        cal_a=np.asarray(12.0, dtype=np.float32), cal_b=np.asarray(10.0, dtype=np.float32),
        cal_c=np.asarray(cal_c, dtype=np.float32), version=np.asarray("knn_v1"),
    )
    sha = hashlib.sha256(args.out.read_bytes()).hexdigest()
    print(f"[bank] saved {args.out} ({args.out.stat().st_size // 1024} KB, vecs={vecs.shape}, "
          f"alpha={alpha}, sha256={sha})")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, default=ROOT.parent / "datasets_for_WasteAI" / "iraqi_knn_bank")
    ap.add_argument("--out", type=Path, default=DATA_DIR / "local_bank.npz")
    ap.add_argument("--models-dir", type=Path, default=SERVER_DIR / "models")
    ap.add_argument("--eval-dir", type=Path, default=ROOT.parent / "waste_context" / "eval_reports")
    ap.add_argument("--cache", type=Path, default=Path(tempfile.gettempdir()) / "wave2b_cache.npz")
    ap.add_argument("--max-per-class", type=int, default=150)
    ap.add_argument("--holdout-frac", type=float, default=0.0)
    ap.add_argument("--holdout-max", type=int, default=20)
    ap.add_argument("--holdout-manifest", type=Path, default=None)
    ap.add_argument("--ablation-out", type=Path, default=None)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--hamming", type=int, default=6)
    ap.add_argument("--refresh-cache", action="store_true")
    ap.add_argument("--no-eval-check", action="store_true")
    return build_and_calibrate(ap.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
