# File: scripts/clean_dataset_cl.py
"""Gen-2 Part 1: Pure-NumPy MIT Confident Learning audit over wasteai_100k (zero AGPL cleanlab)."""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import queue
import sqlite3
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
SERVER_DIR = ROOT / "server"
HAZARD_IDS = frozenset({"battery", "hazardous_chemical", "medical", "ewaste_small", "ewaste_large"})
EXPECTED_STUDENT_SHA256 = "58c8e75b7dbfa2a034e13b4e93b6a79d5c6cf72c01b832cc31c54ee80b0c86fe"
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def find_label_issues(
    probs: np.ndarray,
    labels: np.ndarray,
    sources: list[str] | tuple[str, ...],
    categories: list[str] | tuple[str, ...],
    class_counts: dict[str, int] | None = None,
    exempt_cats: frozenset[str] = HAZARD_IDS,
    target_sources: tuple[str, ...] = ("off_hf",),
    min_class_size: int = 800,
    low_self_ratio: float = 0.35,
    high_other_prob: float = 0.80,
    max_frac_per_class: float = 0.15,
) -> tuple[list[int], dict]:
    """Identify likely label noise via Northcutt Confident Learning with hard safety exemptions."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    n, k = p.shape
    if len(y) != n or len(sources) != n or len(categories) != k:
        raise ValueError("mismatched Confident Learning array shapes")

    counts_map = dict(class_counts or {})
    if not counts_map:
        for j, cname in enumerate(categories):
            counts_map[cname] = int((y == j).sum())

    thresholds = np.ones(k, dtype=np.float64)
    seen = np.zeros(k, dtype=bool)
    for j in range(k):
        m = y == j
        if m.any():
            thresholds[j] = float(p[m, j].mean())
            seen[j] = True

    joint = np.zeros((k, k), dtype=np.int64)
    pred_top = np.argmax(p, axis=1)
    target_set = set(target_sources)
    cands_by_cls: dict[int, list[tuple[float, int]]] = {j: [] for j in range(k)}

    for i in range(n):
        g = int(y[i])
        confident = np.where(p[i] >= thresholds)[0]
        pred = int(confident[np.argmax(p[i, confident])]) if confident.size else int(pred_top[i])
        joint[g, pred] += 1

        cname = categories[g]
        if cname in exempt_cats or counts_map.get(cname, 0) < min_class_size:
            continue
        if sources[i] not in target_set:
            continue
        pr = int(pred_top[i])
        if pr == g:
            continue
        p_given = float(p[i, g])
        p_pred = float(p[i, pr])
        # Unrepresented categories (absent from target source) use high_other_prob instead of 1.0
        other_thresh = max(thresholds[pr] if seen[pr] else 0.0, high_other_prob)
        if p_given < low_self_ratio * thresholds[g] and p_pred >= other_thresh:
            cands_by_cls[g].append((p_given / max(thresholds[g], 1e-6), i))

    selected: list[int] = []
    by_class: dict[str, int] = {}
    for j, cname in enumerate(categories):
        cands = cands_by_cls[j]
        if not cands:
            continue
        cands.sort(key=lambda x: x[0])
        cap = int(max_frac_per_class * max(1, counts_map.get(cname, 0)))
        picked = [idx for _, idx in cands[:cap]]
        if picked:
            by_class[cname] = len(picked)
            selected.extend(picked)

    selected.sort()
    report = {
        "scored_rows": n,
        "quarantined_count": len(selected),
        "thresholds": {categories[j]: round(float(thresholds[j]), 4) for j in range(k) if seen[j]},
        "unrepresented_in_target": [categories[j] for j in range(k) if not seen[j]],
        "quarantined_by_class": by_class,
        "joint_diagonal_sum": int(np.trace(joint)),
    }
    return selected, report


def _load_batch(paths: list[Path], size: int = 224) -> np.ndarray:
    items = []
    for fp in paths:
        with Image.open(fp) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
        arr = (np.asarray(rgb, dtype=np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        items.append(arr.transpose(2, 0, 1))
    return np.ascontiguousarray(np.stack(items), dtype=np.float32)


def score_with_onnx(
    onnx_path: Path, paths: list[Path], expected_sha256: str = "", temp: float = 2.35, bs: int = 16,
) -> np.ndarray:
    """Run parallel CPU ONNX sessions releasing GIL, returning calibrated softmax probabilities."""
    import onnxruntime as ort

    if expected_sha256:
        got = hashlib.sha256(onnx_path.read_bytes()).hexdigest().lower()
        if got != expected_sha256.strip().lower():
            raise RuntimeError(f"ONNX SHA-256 mismatch: {got} != {expected_sha256}")
    if not paths:
        return np.empty((0, 26), dtype=np.float32)

    n_sess = max(1, min(12, (os.cpu_count() or 4) // 2)) if len(paths) >= 128 else 1
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2 if n_sess > 1 else max(1, min(8, os.cpu_count() or 4))
    opts.inter_op_num_threads = 1
    sessions = [
        ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
        for _ in range(n_sess)
    ]
    inp_name = sessions[0].get_inputs()[0].name
    out_name = (
        "logits"
        if any(o.name == "logits" for o in sessions[0].get_outputs())
        else sessions[0].get_outputs()[0].name
    )
    sess_pool: queue.Queue = queue.Queue()
    for s in sessions:
        sess_pool.put(s)

    batches = [paths[start:start + bs] for start in range(0, len(paths), bs)]
    results: list[np.ndarray | None] = [None] * len(batches)
    t0 = time.perf_counter()

    def _run_batch(b_idx: int) -> int:
        x = _load_batch(batches[b_idx])
        s = sess_pool.get()
        try:
            logits = np.asarray(s.run([out_name], {inp_name: x})[0], dtype=np.float32)
        finally:
            sess_pool.put(s)
        z = logits / max(1e-3, temp)
        z = z - z.max(axis=1, keepdims=True)
        ez = np.exp(z)
        results[b_idx] = ez / (ez.sum(axis=1, keepdims=True) + 1e-12)
        return len(batches[b_idx])

    done_imgs, next_log = 0, 2000
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_sess) as pool:
        for cnt in pool.map(_run_batch, range(len(batches))):
            done_imgs += cnt
            if done_imgs >= next_log:
                dt = max(0.1, time.perf_counter() - t0)
                print(
                    f"  [cl] scored {done_imgs}/{len(paths)} ({done_imgs / len(paths) * 100:.1f}%) "
                    f"at {dt / done_imgs * 1000:.1f} ms/img...",
                    flush=True,
                )
                next_log += 2000
    return np.concatenate([r for r in results if r is not None], axis=0)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    base_ds = ROOT.parent / "datasets_for_WasteAI" / "wasteai_100k"
    ev_dir = ROOT.parent / "waste_context" / "eval_reports"
    ap.add_argument("--db", type=Path, default=base_ds / "_meta" / "index.db")
    ap.add_argument("--dataset-dir", type=Path, default=base_ds)
    ap.add_argument(
        "--onnx", type=Path, default=ROOT.parent / "local_models" / "student_dinov3_convnext_int8.onnx",
    )
    ap.add_argument("--sha256", default=EXPECTED_STUDENT_SHA256)
    ap.add_argument("--out-quarantine", type=Path, default=base_ds / "_meta" / "cl_quarantine.json")
    ap.add_argument("--out-audit", type=Path, default=ev_dir / "gen2_cl_audit.json")
    ap.add_argument("--probs-cache", type=Path, default=base_ds / "_meta" / "cl_off_hf_probs.npz")
    ap.add_argument("--temp", type=float, default=2.35)
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args(argv)

    if str(SERVER_DIR) not in sys.path:
        sys.path.insert(0, str(SERVER_DIR))
    from app import catalog

    cats = sorted(catalog.by_id("en"))
    cat_to_i = {c: i for i, c in enumerate(cats)}
    with sqlite3.connect(args.db) as con:
        rows = con.execute("SELECT rel_path, category_id, source FROM images ORDER BY id").fetchall()

    class_counts = Counter(c for _, c, _ in rows if c in cat_to_i)
    elig = [(rel, cat, src) for rel, cat, src in rows if cat in cat_to_i and src == "off_hf"]
    print(f"[cl] total_db={len(rows)} off_hf_to_score={len(elig)}", flush=True)

    paths = [args.dataset_dir / rel for rel, _, _ in elig]
    labels = np.array([cat_to_i[c] for _, c, _ in elig], dtype=np.int64)
    sources = [src for _, _, src in elig]
    rel_sig = hashlib.sha256("\n".join(r for r, _, _ in elig).encode("utf-8")).hexdigest()

    probs = None
    if args.probs_cache and args.probs_cache.is_file():
        cached = np.load(args.probs_cache, allow_pickle=False)
        if str(cached["sig"]) == rel_sig and cached["probs"].shape == (len(elig), len(cats)):
            probs = cached["probs"]
            print(f"[cl] loaded cached probabilities from {args.probs_cache}", flush=True)
    if probs is None:
        probs = score_with_onnx(args.onnx, paths, args.sha256, args.temp, args.batch_size)
        if args.probs_cache:
            args.probs_cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez(args.probs_cache, probs=probs.astype(np.float16), sig=np.array(rel_sig))

    idx_list, report = find_label_issues(probs, labels, sources, cats, dict(class_counts))
    q_rels = [elig[i][0] for i in idx_list]
    for c in HAZARD_IDS:
        assert report["quarantined_by_class"].get(c, 0) == 0, f"Hazard {c} quarantined!"

    args.out_quarantine.parent.mkdir(parents=True, exist_ok=True)
    args.out_quarantine.write_bytes(
        (json.dumps({"count": len(q_rels), "quarantined_by_class": report["quarantined_by_class"],
                     "quarantined_rel_paths": q_rels}, indent=2) + "\n").encode("utf-8")
    )
    audit = {**report, "total_db_rows": len(rows), "class_counts": dict(class_counts)}
    args.out_audit.parent.mkdir(parents=True, exist_ok=True)
    args.out_audit.write_bytes((json.dumps(audit, indent=2) + "\n").encode("utf-8"))
    print(f"[cl done] quarantined={len(q_rels)} / {len(elig)} | by_class={report['quarantined_by_class']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
