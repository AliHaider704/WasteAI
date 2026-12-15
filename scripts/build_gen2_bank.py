# File: scripts/build_gen2_bank.py
"""Gen-2 Wave 1: build int8-packed dual-indexed 8.9k kNN bank & run 4-dataset ablation."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parents[1]
SERVER_DIR = ROOT / "server"
DATA_DIR = SERVER_DIR / "data"
CONTEXT_REPORTS = ROOT.parent / "waste_context" / "eval_reports"
LOCAL_MODELS = ROOT.parent / "local_models"
EVAL_MANIFESTS = (
    "eval_manifest_30.json",
    "eval_manifest_200.json",
    "eval_manifest_iraqi_val.json",
    "eval_manifest_medical_ext.json",
)
MAX_BANK_BYTES = 32 * 1024 * 1024


def _ensure_imports() -> None:
    for p in (str(SERVER_DIR), str(ROOT / "scripts")):
        if p not in sys.path:
            sys.path.insert(0, p)


def pack_int8_unit(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Quantize L2-normalized float matrix to int8 + per-row float16 scale and verify fidelity."""
    u = np.asarray(mat, dtype=np.float32).copy()
    u /= np.linalg.norm(u, axis=1, keepdims=True) + 1e-12
    scale = (np.maximum(np.max(np.abs(u), axis=1), 1e-8) / 127.0).astype(np.float16)
    q = np.clip(np.rint(u / scale.astype(np.float32)[:, None]), -127, 127).astype(np.int8)
    _ensure_imports()
    from app.sources.knn_bank import _unpack_unit_matrix

    restored = _unpack_unit_matrix(q, scale)
    assert restored is not None, "failed unpacking int8 prototype matrix"
    max_cos_err = float(np.max(1.0 - np.sum(u * restored, axis=1)))
    assert max_cos_err < 0.003, f"int8 quantization cosine error too high: {max_cos_err:.6f}"
    return q, scale, max_cos_err


def _verify_disjoint(pool_items: list[dict], stacker_items: list[dict]) -> None:
    import eval_harness as eh

    eval_paths: set[str] = set()
    eval_hashes: list[int] = []
    for mname in EVAL_MANIFESTS:
        rows = json.loads((CONTEXT_REPORTS / mname).read_text("utf-8"))["items"]
        for r in rows:
            p = Path(r["path"]).resolve()
            eval_paths.add(str(p).lower())
            eval_hashes.append(int(r["dhash"], 16) if r.get("dhash") else eh.dhash(p))

    pool_paths = {str(Path(it["path"]).resolve()).lower() for it in pool_items}
    st_paths = {str(Path(it["path"]).resolve()).lower() for it in stacker_items}
    assert not (pool_paths & eval_paths), "path overlap between gen2_knn_pool and eval manifests"
    assert not (st_paths & eval_paths), "path overlap between gen2_val_stacker and eval manifests"
    assert not (pool_paths & st_paths), "path overlap between gen2_knn_pool and gen2_val_stacker"

    pool_hashes = [int(it["dhash"], 16) for it in pool_items]
    st_hashes = [int(it["dhash"], 16) for it in stacker_items]
    for label, hs in (("knn_pool", pool_hashes), ("val_stacker", st_hashes)):
        for h in hs:
            if any(eh.hamming(h, e) <= 6 for e in eval_hashes):
                raise AssertionError(f"dHash overlap (<=6) between {label} and eval manifest")
    print(
        f"[disjoint ok] pool={len(pool_items)} stacker={len(stacker_items)} eval={len(eval_hashes)}",
        flush=True,
    )


def _extract_model_pool(items: list[dict], workers: int, make_src, fn, tag: str):
    import build_local_bank as blb

    srcs = [make_src() for _ in range(workers)]
    for s in srcs:
        s.load()
    n = len(items)
    out: list[object] = [None] * n

    def _run(idx_item: tuple[int, dict]):
        idx, it = idx_item
        prep = blb._prepare(Path(it["path"]))
        return idx, fn(srcs[idx % workers], prep)

    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for idx, res in ex.map(_run, enumerate(items)):
            out[idx] = res
            done += 1
            if done % 1000 == 0 or done == n:
                print(f"  [{tag}] {done}/{n}", flush=True)
    return out


def _extract_bundle(
    cache_path: Path, pool_items: list[dict], stacker_items: list[dict], eval_docs: dict[str, list[dict]],
    models_dir: Path, refresh: bool,
) -> dict[str, np.ndarray]:
    if cache_path.is_file() and not refresh:
        with np.load(cache_path, allow_pickle=False) as d:
            if int(len(d["kp_lbls"])) == len(pool_items) and int(len(d["vs_lbls"])) == len(stacker_items):
                print(f"[cache hit] {cache_path}", flush=True)
                return {k: d[k] for k in d.files}

    from app.sources.vision_clip import VisionClip, load_sublabels, load_text_vectors, zero_shot_hybrid
    from app.sources.vision_student import VisionStudent

    c_ids, c_mat = load_text_vectors(DATA_DIR / "clip_text.json")
    c_si, c_sm = load_sublabels(DATA_DIR / "sublabels_clip.npz", DATA_DIR / "sublabels.json")
    l_ids, l_mat = load_text_vectors(DATA_DIR / "clip2_text.json")
    l_si, l_sm = load_sublabels(DATA_DIR / "sublabels_clip2.npz", DATA_DIR / "sublabels.json")
    c_idx, l_idx = {c: i for i, c in enumerate(c_ids)}, {c: i for i, c in enumerate(l_ids)}

    all_items = pool_items + stacker_items + [it for m in EVAL_MANIFESTS for it in eval_docs[m]]
    stu_path = models_dir / "student_dinov3_convnext_int8.onnx"
    clip_path = models_dir / "siglip2_large" / "vision_model_int8.onnx"
    loc_path = models_dir / "mobileclip2_s3" / "vision_model.onnx"

    def _mk_stu():
        return VisionStudent(stu_path, c_ids, size=224, temperature=2.35, threads=2)

    def _stu_fn(s: VisionStudent, prep):
        _, _, probs, emb = s._infer_full_with_emb(prep)
        p_vec = np.asarray([probs[c] for c in c_ids], dtype=np.float32)
        return p_vec, (emb if emb is not None else np.zeros(1024, dtype=np.float32))

    stu_res = _extract_model_pool(all_items, 12, _mk_stu, _stu_fn, "student")
    stu_probs_all = np.asarray([r[0] for r in stu_res], dtype=np.float32)
    stu_emb_all = np.asarray([r[1] for r in stu_res], dtype=np.float32)

    def _mk_clip1():
        return VisionClip(str(clip_path), c_ids, c_mat, 256, "siglip", 55.0, 2, "clip", letterbox=False)

    def _clip1_fn(s: VisionClip, prep):
        emb = s._embed(prep).astype(np.float32).reshape(-1)
        emb /= np.linalg.norm(emb) + 1e-12
        zs = np.zeros(len(c_ids), dtype=np.float32)
        for it in zero_shot_hybrid(emb, c_ids, c_mat, c_si, c_sm, 55.0, 0.60, k=5):
            zs[c_idx[it["label"]]] = it["score"]
        return emb, zs

    c1_res = _extract_model_pool(all_items, 6, _mk_clip1, _clip1_fn, "siglip2")
    e1_all = np.asarray([r[0] for r in c1_res], dtype=np.float32)
    z1_all = np.asarray([r[1] for r in c1_res], dtype=np.float32)

    def _mk_clip2():
        return VisionClip(str(loc_path), l_ids, l_mat, 256, "clip", 55.0, 2, "local_onnx", letterbox=False)

    def _clip2_fn(s: VisionClip, prep):
        emb = s._embed(prep).astype(np.float32).reshape(-1)
        emb /= np.linalg.norm(emb) + 1e-12
        zs = np.zeros(len(l_ids), dtype=np.float32)
        for it in zero_shot_hybrid(emb, l_ids, l_mat, l_si, l_sm, 55.0, 0.60, k=5):
            zs[l_idx[it["label"]]] = it["score"]
        return emb, zs

    c2_res = _extract_model_pool(all_items, 6, _mk_clip2, _clip2_fn, "mc2_s3")
    e2_all = np.asarray([r[0] for r in c2_res], dtype=np.float32)
    z2_all = np.asarray([r[1] for r in c2_res], dtype=np.float32)

    np_map: dict[str, np.ndarray] = {"cat_ids": np.asarray(c_ids)}
    off = 0

    def _slice(prefix: str, rows: list[dict]):
        nonlocal off
        k = len(rows)
        sl = slice(off, off + k)
        off += k
        np_map[f"{prefix}_stu_p"] = stu_probs_all[sl]
        np_map[f"{prefix}_stu_e"] = stu_emb_all[sl]
        np_map[f"{prefix}_e1"] = e1_all[sl]
        np_map[f"{prefix}_z1"] = z1_all[sl]
        np_map[f"{prefix}_e2"] = e2_all[sl]
        np_map[f"{prefix}_z2"] = z2_all[sl]
        np_map[f"{prefix}_lbls"] = np.asarray([r["label"] for r in rows])

    _slice("kp", pool_items)
    _slice("vs", stacker_items)
    for m in EVAL_MANIFESTS:
        _slice(m.replace(".json", ""), eval_docs[m])

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(".tmp.npz")
    np.savez(tmp, **np_map)
    os.replace(tmp, cache_path)
    print(f"[cache saved] {cache_path}", flush=True)
    return np_map


def _eval_cascade(
    cat_ids: list[str], data: dict[str, np.ndarray], prefix: str, items: list[dict],
    head, bank, gate, knn_alpha: float, enable_pre_knn: bool, t4_fallback: bool,
) -> dict:
    import eval_harness as eh
    from app import aggregator
    from app.gen2_router import should_early_exit
    from app.sources.vision_student import VisionStudent

    stu_p, stu_e = data[f"{prefix}_stu_p"], data[f"{prefix}_stu_e"]
    e1, z1, e2, z2 = data[f"{prefix}_e1"], data[f"{prefix}_z1"], data[f"{prefix}_e2"], data[f"{prefix}_z2"]
    rows: list[dict] = []
    pre_hits = pre_blocks = t4_hits = t4_fp = 0
    for i, it in enumerate(items):
        sp = {c: float(stu_p[i, j]) for j, c in enumerate(cat_ids)}
        v = gate.evaluate(sp)
        use_stu_knn = enable_pre_knn and bank is not None and bank.ready_student
        pre_m = bank.query_student(stu_e[i]) if use_stu_knn else None
        pre_hits += int(pre_m is not None)
        allow_exit = should_early_exit(v, sp, pre_m) if enable_pre_knn else v.can_early_exit
        if v.can_early_exit and not allow_exit:
            pre_blocks += 1
        if allow_exit:
            rows.append({
                "label": it["label"], "expected_ids": it.get("expected_ids"), "status": "ok",
                "category_id": v.top_id, "group": aggregator.GROUP_OF.get(v.top_id, ""),
                "confidence": round(v.top_prob, 2), "hazard": False,
                "elapsed_ms": 250, "azure_called": False,
            })
            continue
        s1 = {cat_ids[j]: float(z1[i, j]) for j in np.argsort(z1[i])[::-1][:5] if z1[i, j] > 0}
        s2 = {cat_ids[j]: float(z2[i, j]) for j in np.argsort(z2[i])[::-1][:5] if z2[i, j] > 0}
        zs1, zs2 = dict(s1), dict(s2)
        km = bank.query(e1[i], e2[i]) if (bank is not None and bank.ready) else None
        if km is None and t4_fallback:
            km = pre_m
        if km is not None:
            t4_hits += 1
            exp_ids, _ = eh._expected_sets(it["label"], it)
            t4_fp += int(km[0] not in exp_ids)
        veto = (bank is not None and bank.overrides_sup_head(km)) or VisionStudent.overrides_sup_head(sp)
        if head is not None and head.ready and not veto:
            s1, s2 = head.blend(e1[i], e2[i], s1, s2, 0.85) or (s1, s2)
        if km is not None and bank is not None:
            s1, s2 = bank.blend(km, s1, s2, zs1, zs2, knn_alpha) or (s1, s2)
        s1, s2 = VisionStudent.blend(sp, s1, s2, zs1, zs2, 0.55, has_knn=km is not None) or (s1, s2)
        d = aggregator.decide({"clip": s1, "local_onnx": s2})
        rows.append({
            "label": it["label"], "expected_ids": it.get("expected_ids"), "status": d.status,
            "category_id": d.category_id, "group": aggregator.GROUP_OF.get(d.category_id or "", ""),
            "confidence": round(d.confidence, 2), "hazard": d.hazard, "elapsed_ms": 1400,
            "azure_called": d.status != "ok" or d.agreement != "full",
        })
    s = eh.summarize_metrics(rows)
    s.update({"pre_hits": pre_hits, "pre_blocks": pre_blocks, "t4_knn_hits": t4_hits, "t4_knn_fp": t4_fp})
    return s


def _make_bank(
    q_vecs, q_scale, cat_idx, cats, tau: float, margin: float, cal_c: float,
    q_stu=None, q_stu_scale=None, stu_mean=None, stau: float = 0.88, smargin: float = 0.05,
):
    from app.sources.knn_bank import KnnBank

    payload = {
        "vecs": q_vecs, "vecs_scale": q_scale, "cat_idx": cat_idx, "categories": np.asarray(cats),
        "tau": tau, "min_margin": margin, "k": 5, "min_vote": 0.60,
        "cal_a": 12.0, "cal_b": 10.0, "cal_c": cal_c,
    }
    if q_stu is not None and q_stu_scale is not None:
        payload.update({
            "stu_vecs": q_stu, "stu_vecs_scale": q_stu_scale,
            "stu_tau": stau, "stu_min_margin": smargin, "stu_min_vote": 0.60,
        })
        if stu_mean is not None:
            payload["stu_mean"] = stu_mean
    return KnnBank(data=payload)


def build_and_ablate(args: argparse.Namespace) -> int:
    os.environ.update({"HIERARCHICAL_V1": "true", "W_CLIP": "0.45", "W_LOCAL": "0.45",
                       "OK_FULL_MIN": "0.52", "OK_PARTIAL_MIN": "0.55"})
    _ensure_imports()
    from app import config
    from app.conformal import ConformalGate
    from app.sources.knn_bank import KnnBank
    from app.sources.vision_head import VisionHead
    config.get_settings.cache_clear()

    pool_items = json.loads((CONTEXT_REPORTS / "gen2_knn_pool.json").read_text("utf-8"))["items"]
    stacker_items = json.loads((CONTEXT_REPORTS / "gen2_val_stacker.json").read_text("utf-8"))["items"]
    eval_docs = {m: json.loads((CONTEXT_REPORTS / m).read_text("utf-8"))["items"] for m in EVAL_MANIFESTS}
    _verify_disjoint(pool_items, stacker_items)

    bundle = _extract_bundle(
        args.cache, pool_items, stacker_items, eval_docs, args.models_dir, args.refresh_cache,
    )
    cat_ids = [str(c) for c in bundle["cat_ids"]]
    cats = sorted({str(r["label"]) for r in pool_items})
    cat_to_i = {c: i for i, c in enumerate(cats)}
    cat_idx = np.asarray([cat_to_i[str(r["label"])] for r in pool_items], dtype=np.int16)

    dual_raw = np.concatenate([bundle["kp_e1"], bundle["kp_e2"]], axis=1)
    q_vecs, q_scale, err_dual = pack_int8_unit(dual_raw)
    kp_u = bundle["kp_stu_e"] / (np.linalg.norm(bundle["kp_stu_e"], axis=1, keepdims=True) + 1e-12)
    stu_mean = kp_u.mean(axis=0).astype(np.float32)
    q_stu, q_stu_scale, err_stu = pack_int8_unit(kp_u - stu_mean[None, :])
    print(f"[pack int8] dual err={err_dual:.6f}, stu err={err_stu:.6f}", flush=True)

    head = VisionHead(DATA_DIR / "sup_head.npz")
    head.load()
    gate = ConformalGate(DATA_DIR / "conformal_calib.json")
    gate.load()

    # Keep Gen-1 local_bank.npz in memory for side-by-side baseline comparison
    old_bank = KnnBank(DATA_DIR / "local_bank.npz")
    old_bank.load()

    # Calibrate ONLY on disjoint gen2_val_stacker.json
    vs_base = _eval_cascade(cat_ids, bundle, "vs", stacker_items, head, None, gate, 0.0, False, False)
    best_t4 = None
    for tau in (0.74, 0.76, 0.78, 0.80):
        for margin in (0.05, 0.08):
            for alpha in (0.75, 0.80):
                for cal_c in (0.0, 0.4):
                    b_cand = _make_bank(q_vecs, q_scale, cat_idx, cats, tau, margin, cal_c)
                    vm = _eval_cascade(
                        cat_ids, bundle, "vs", stacker_items, head, b_cand, gate, alpha, False, False,
                    )
                    if (
                        vm["hazard_as_safe_ok_rate"] > vs_base["hazard_as_safe_ok_rate"]
                        or vm["hazard_recall"] < vs_base["hazard_recall"]
                    ):
                        continue
                    fp_rate = vm["t4_knn_fp"] / max(1, len(stacker_items))
                    if fp_rate > 0.025:
                        continue
                    score = (-vm["hazard_as_safe_ok_rate"], round(vm["strict_top1"], 4), -fp_rate)
                    if best_t4 is None or score > best_t4[0]:
                        best_t4 = (score, (tau, margin, alpha, cal_c), vm["hazard_as_safe_ok_rate"])
    assert best_t4 is not None, "no Tier-4 kNN config passed val_stacker safety gate"
    tau, margin, alpha, cal_c = best_t4[1]
    vs_t4_safe_ok = best_t4[2]

    best_stu = None
    for stau in (0.86, 0.88, 0.90, 0.92):
        for smargin in (0.04, 0.05, 0.06):
            b_cand = _make_bank(
                q_vecs, q_scale, cat_idx, cats, tau, margin, cal_c,
                q_stu, q_stu_scale, stu_mean, stau, smargin,
            )
            vm = _eval_cascade(cat_ids, bundle, "vs", stacker_items, head, b_cand, gate, alpha, True, False)
            if vm["hazard_as_safe_ok_rate"] > vs_t4_safe_ok or vm["hazard_recall"] < vs_base["hazard_recall"]:
                continue
            sc = (
                -vm["hazard_as_safe_ok_rate"],
                round(vm["strict_top1"], 4),
                vm["pre_blocks"] > 0,
                -vm["pre_blocks"],
            )
            if best_stu is None or sc > best_stu[0]:
                best_stu = (sc, (stau, smargin))
    assert best_stu is not None
    stau, smargin = best_stu[1]

    bank = _make_bank(
        q_vecs, q_scale, cat_idx, cats, tau, margin, cal_c,
        q_stu, q_stu_scale, stu_mean, stau, smargin,
    )

    report: dict = {
        "cfg": {"tau": tau, "min_margin": margin, "knn_alpha": alpha, "cal_c": cal_c,
                "stu_tau": stau, "stu_min_margin": smargin, "n_protos": int(len(pool_items)),
                "err_dual_cos": round(err_dual, 6), "err_stu_cos": round(err_stu, 6)},
        "datasets": {},
    }
    for m in EVAL_MANIFESTS:
        pfx = m.replace(".json", "")
        its = eval_docs[m]
        g1 = _eval_cascade(cat_ids, bundle, pfx, its, head, old_bank, gate, 0.80, False, False)
        g2 = _eval_cascade(cat_ids, bundle, pfx, its, head, bank, gate, alpha, True, False)
        g2_fb = _eval_cascade(cat_ids, bundle, pfx, its, head, bank, gate, alpha, True, True)
        report["datasets"][m] = {"gen1_v5c": g1, "gen2_v6a_preexit": g2, "gen2_v6a_preexit_t4fb": g2_fb}
        print(f"{m:28s} | v5c top1={g1['strict_top1']:.4f} haz={g1['hazard_recall']:.4f} "
              f"| v6a top1={g2['strict_top1']:.4f} haz={g2['hazard_recall']:.4f} pre_blk={g2['pre_blocks']} "
              f"| fb top1={g2_fb['strict_top1']:.4f} fp={g2_fb['t4_knn_fp']}", flush=True)

    # Assert strict Gen-2 promotion gates on untouched eval manifests
    e200 = report["datasets"]["eval_manifest_200.json"]["gen2_v6a_preexit"]
    e200_1 = report["datasets"]["eval_manifest_200.json"]["gen1_v5c"]
    ir_2 = report["datasets"]["eval_manifest_iraqi_val.json"]["gen2_v6a_preexit"]
    ir_1 = report["datasets"]["eval_manifest_iraqi_val.json"]["gen1_v5c"]
    md_2 = report["datasets"]["eval_manifest_medical_ext.json"]["gen2_v6a_preexit"]
    md_1 = report["datasets"]["eval_manifest_medical_ext.json"]["gen1_v5c"]
    assert e200["t4_knn_fp"] == 0, f"eval200 FP > 0: {e200['t4_knn_fp']}"
    assert e200["hazard_recall"] >= 1.0 and e200["hazard_as_safe_ok_rate"] == 0.0
    assert ir_2["strict_top1"] >= ir_1["strict_top1"], f"iraqi_val did not improve over {ir_1['strict_top1']}"
    assert md_2["hazard_recall"] >= md_1["hazard_recall"] and md_2["hazard_as_safe_ok_rate"] == 0.0
    assert e200["strict_top1"] >= e200_1["strict_top1"] - 0.01

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp_bank = args.out.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp_bank, vecs=q_vecs, vecs_scale=q_scale, cat_idx=cat_idx, categories=np.asarray(cats),
        tau=np.asarray(tau, dtype=np.float32), min_margin=np.asarray(margin, dtype=np.float32),
        k=np.asarray(5, dtype=np.int32), min_vote=np.asarray(0.60, dtype=np.float32),
        cal_a=np.asarray(12.0, dtype=np.float32), cal_b=np.asarray(10.0, dtype=np.float32),
        cal_c=np.asarray(cal_c, dtype=np.float32),
        stu_vecs=q_stu, stu_vecs_scale=q_stu_scale, stu_mean=stu_mean,
        stu_tau=np.asarray(stau, dtype=np.float32), stu_min_margin=np.asarray(smargin, dtype=np.float32),
        stu_min_vote=np.asarray(0.60, dtype=np.float32), version=np.asarray("knn_v2"),
    )
    os.replace(tmp_bank, args.out)
    sz = args.out.stat().st_size
    assert sz < MAX_BANK_BYTES, f"bank size {sz} >= {MAX_BANK_BYTES}"
    sha = hashlib.sha256(args.out.read_bytes()).hexdigest()
    report["artifact"] = {"path": str(args.out), "bytes": sz, "sha256": sha}
    args.ablation_out.write_bytes((json.dumps(report, indent=2) + "\n").encode("utf-8"))
    print(f"[saved] {args.out} bytes={sz} ({sz/(1024*1024):.2f} MB) sha256={sha}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DATA_DIR / "local_bank.npz")
    ap.add_argument("--models-dir", type=Path, default=LOCAL_MODELS)
    ap.add_argument("--cache", type=Path, default=LOCAL_MODELS / "gen2_w1_embeddings_cache.npz")
    ap.add_argument("--ablation-out", type=Path, default=CONTEXT_REPORTS / "eval_gen2_w1_ablation.json")
    ap.add_argument("--refresh-cache", action="store_true")
    return build_and_ablate(ap.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
