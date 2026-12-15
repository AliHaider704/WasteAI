# File: scripts/train_meta_stacker.py
"""Fit pure-NumPy MetaStacker strictly on val_stacker and run Gen-2 Wave 3 4-dataset ablation."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = REPO_ROOT.parent
SERVER_DIR = REPO_ROOT / "server"
REPORTS_DIR = WORKSPACE_ROOT / "waste_context" / "eval_reports"
DEFAULT_EMB_CACHE = WORKSPACE_ROOT / "local_models" / "gen2_w2b_embeddings_cache.npz"
DEFAULT_OCR_CACHE = WORKSPACE_ROOT / "local_models" / "gen2_w3_ocr_cache.npz"
DEFAULT_OUT = SERVER_DIR / "data" / "meta_stacker.npz"

sys.path.insert(0, str(SERVER_DIR))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import eval_harness as eh  # noqa: E402
from app import aggregator, config, gen2_router  # noqa: E402
from app.conformal import ConformalGate  # noqa: E402
from app.meta_stacker import N_CTX, N_FEAT, MetaStacker, build_features  # noqa: E402
from app.sources.knn_bank import KnnBank  # noqa: E402
from app.sources.vision_head import VisionHead  # noqa: E402
from app.sources.vision_student import VisionStudent  # noqa: E402


def _row_dict(probs: np.ndarray, cats: list[str], thr: float = 1e-6) -> dict[str, float]:
    return {cats[i]: float(probs[i]) for i in range(len(cats)) if probs[i] > thr}


def _softmax_batch(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(np.clip(z, -40.0, 40.0))
    return e / e.sum(axis=1, keepdims=True)


def _nll(probs: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(probs[np.arange(len(y)), y], 1e-8, 1.0)
    return float(-np.mean(np.log(p)))


def _ece(probs: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    conf = probs.max(axis=1)
    corr = (probs.argmax(axis=1) == y).astype(np.float64)
    val = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        msk = (conf >= lo) & (conf <= hi) if b == 0 else (conf > lo) & (conf <= hi)
        if msk.any():
            val += float(msk.mean() * abs(corr[msk].mean() - conf[msk].mean()))
    return round(val, 5)


def _fit_weights(
    u: np.ndarray, f_tens: np.ndarray, y: np.ndarray, reg: float, steps: int = 350, lr: float = 0.04
) -> np.ndarray:
    w = np.zeros((N_CTX, N_FEAT), dtype=np.float64)
    w[0, 0] = 1.0
    m = np.zeros_like(w)
    v = np.zeros_like(w)
    n, n_cls = f_tens.shape[0], f_tens.shape[2]
    onehot = np.zeros((n, n_cls), dtype=np.float64)
    onehot[np.arange(n), y] = 1.0
    for t in range(1, steps + 1):
        gates = u @ w
        logits = np.einsum("nm,nmc->nc", gates, f_tens)
        probs = _softmax_batch(logits)
        dlog = (probs - onehot) / n
        dg = np.einsum("nc,nmc->nm", dlog, f_tens)
        grad = u.T @ dg + reg * w
        grad[0] -= reg * w[0]
        m = 0.9 * m + 0.1 * grad
        v = 0.999 * v + 0.001 * (grad * grad)
        mh = m / (1.0 - 0.9**t)
        vh = v / (1.0 - 0.999**t)
        w -= lr * mh / (np.sqrt(vh) + 1e-8)
    return w


def _fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    lo, hi = 0.5, 2.5
    phi = (5.0**0.5 - 1.0) / 2.0
    c = hi - phi * (hi - lo)
    d = lo + phi * (hi - lo)
    fc = _nll(_softmax_batch(logits / c), y)
    fd = _nll(_softmax_batch(logits / d), y)
    for _ in range(30):
        if fc < fd:
            hi, d, fd = d, c, fc
            c = hi - phi * (hi - lo)
            fc = _nll(_softmax_batch(logits / c), y)
        else:
            lo, c, fc = c, d, fd
            d = lo + phi * (hi - lo)
            fd = _nll(_softmax_batch(logits / d), y)
    return round(0.5 * (lo + hi), 4)


def _prepare_split_tensors(
    prefix: str, cache, ocr_mat: np.ndarray | None,
    cats: list[str], cat_idx: dict[str, int], sup: VisionHead, knn: KnnBank,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    stu_p = cache[f"{prefix}_stu_p"]
    stu_e = cache[f"{prefix}_stu_e"]
    e1, z1 = cache[f"{prefix}_e1"], cache[f"{prefix}_z1"]
    e2, z2 = cache[f"{prefix}_e2"], cache[f"{prefix}_z2"]
    lbls = [str(x) for x in cache[f"{prefix}_lbls"]]
    y = np.array([cat_idx[lb] for lb in lbls], dtype=np.int64)
    n = len(lbls)
    u_arr = np.zeros((n, N_CTX), dtype=np.float64)
    f_arr = np.zeros((n, N_FEAT, len(cats)), dtype=np.float64)
    for i in range(n):
        sp = _row_dict(stu_p[i], cats)
        zc = _row_dict(z1[i], cats)
        zl = _row_dict(z2[i], cats)
        km = knn.query(e1[i], e2[i]) or knn.query_student(stu_e[i])
        sup_veto = knn.overrides_sup_head(km) or VisionStudent.overrides_sup_head(sp)
        sup_p = None
        if sup.ready and not sup_veto:
            sb = sup.blend(e1[i], e2[i], zc, zl, 1.0)
            if sb is not None:
                sup_p = sb[0]
        ocr_d = _row_dict(ocr_mat[i], cats) if ocr_mat is not None else None
        u_i, f_i, _, _ = build_features(tuple(cats), cat_idx, sp, zc, zl, sup_p, km, ocr_d)
        u_arr[i], f_arr[i] = u_i, f_i
    return u_arr, f_arr, y


def _fit_stacker_model(cache, ocr_cache, cats: list[str], sup: VisionHead, knn: KnnBank) -> dict:
    cat_idx = {c: i for i, c in enumerate(cats)}
    vs_ocr = ocr_cache["vs_ocr"] if (ocr_cache is not None and "vs_ocr" in ocr_cache) else None
    u, f_tens, y = _prepare_split_tensors("vs", cache, vs_ocr, cats, cat_idx, sup, knn)
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(y))
    best_reg, best_nll, best_oof = 0.02, 1e9, np.zeros((len(y), len(cats)), dtype=np.float64)
    for reg in (0.005, 0.01, 0.02, 0.05, 0.1):
        oof_logits = np.zeros((len(y), len(cats)), dtype=np.float64)
        for fold in range(5):
            va = perm[fold::5]
            tr = np.setdiff1d(perm, va)
            wf = _fit_weights(u[tr], f_tens[tr], y[tr], reg=reg)
            oof_logits[va] = np.einsum("nm,nmc->nc", u[va] @ wf, f_tens[va])
        oof_p = _softmax_batch(oof_logits)
        nll = _nll(oof_p, y)
        acc = float((oof_p.argmax(1) == y).mean())
        print(f"  val_stacker CV reg={reg:.3f}: acc={acc:.4f} nll={nll:.4f} ece={_ece(oof_p, y):.4f}")
        if nll < best_nll:
            best_reg, best_nll, best_oof = reg, nll, oof_logits
    temp = _fit_temperature(best_oof, y)
    oof_cal = _softmax_batch(best_oof / temp)
    w_full = _fit_weights(u, f_tens, y, reg=best_reg)
    # Ensure positive OCR boost floor when has_ocr=1 even if val_stacker has few OCR hits.
    if w_full[0, 5] + w_full[11, 5] < 1.0:
        w_full[11, 5] = max(float(w_full[11, 5]), 1.2 - float(w_full[0, 5]))
    return {
        "categories": np.array(cats),
        "W": w_full.astype(np.float64),
        "temperature": np.array(temp, dtype=np.float64),
        "cv_reg": best_reg,
        "cv_top1": round(float((oof_cal.argmax(1) == y).mean()), 4),
        "cv_nll": round(_nll(oof_cal, y), 4),
        "cv_ece": _ece(oof_cal, y),
    }


def _row_record(item: dict, dec: aggregator.Decision, elapsed_ms: int) -> dict:
    return {
        "label": item["label"],
        "expected_ids": item.get("expected_ids"),
        "status": dec.status,
        "category_id": dec.category_id,
        "group": aggregator.GROUP_OF.get(dec.category_id or "", ""),
        "confidence": round(dec.confidence, 2),
        "hazard": dec.hazard,
        "elapsed_ms": elapsed_ms,
        "azure_called": dec.status != "ok" or dec.agreement != "full",
    }


def _eval_manifest(
    mname: str, cache, ocr_cache, cats: list[str], sup: VisionHead, knn: KnnBank,
    stacker: MetaStacker, gate: ConformalGate,
) -> dict:
    items = json.loads((REPORTS_DIR / mname).read_text("utf-8"))["items"]
    pfx = mname.replace(".json", "")
    ocr_key = {"eval_manifest_30.json": "eval30_ocr", "eval_manifest_200.json": "eval200_ocr",
               "eval_manifest_iraqi_val.json": "iraqi_val_ocr",
               "eval_manifest_medical_ext.json": "medical_ext_ocr"}[mname]
    ocr_mat = ocr_cache[ocr_key] if (ocr_cache is not None and ocr_key in ocr_cache) else None
    stu_p, stu_e = cache[f"{pfx}_stu_p"], cache[f"{pfx}_stu_e"]
    e1, z1, e2, z2 = cache[f"{pfx}_e1"], cache[f"{pfx}_z1"], cache[f"{pfx}_e2"], cache[f"{pfx}_z2"]

    rows_v6b, rows_v7 = [], []
    exits = exit_haz_leaks = pre_hits = pre_blocks = ocr_hits = ocr_xgrp_fp = 0
    for i, item in enumerate(items):
        sp, zc, zl = _row_dict(stu_p[i], cats), _row_dict(z1[i], cats), _row_dict(z2[i], cats)
        t4_knn = knn.query(e1[i], e2[i])
        pre_knn = knn.query_student(stu_e[i])
        if pre_knn is not None:
            pre_hits += 1

        # Static v6b cascade baseline (Tier 4 path benchmarked apples-to-apples)
        uc6, ul6 = dict(zc), dict(zl)
        sup_v6 = knn.overrides_sup_head(t4_knn) or VisionStudent.overrides_sup_head(sp)
        if sup.ready and not sup_v6:
            sb6 = sup.blend(e1[i], e2[i], uc6, ul6, 0.85)
            if sb6 is not None:
                uc6, ul6 = sb6
        if t4_knn is not None:
            kb6 = knn.blend(t4_knn, uc6, ul6, zc, zl, 0.75)
            if kb6 is not None:
                uc6, ul6 = kb6
        st6 = VisionStudent.blend(sp, uc6, ul6, zc, zl, 0.65, has_knn=t4_knn is not None)
        if st6 is not None:
            uc6, ul6 = st6
        rows_v6b.append(_row_record(item, aggregator.decide({"clip": uc6, "local_onnx": ul6}), 1820))

        # v7 Conformal Early Exit + MetaStacker + OCR
        ocr_d = _row_dict(ocr_mat[i], cats) if ocr_mat is not None else {}
        if ocr_d:
            ocr_hits += 1
            op = max(ocr_d.items(), key=lambda kv: (kv[1], kv[0]))[0]
            _, exp_grp = eh._expected_sets(item["label"], item)
            if aggregator.GROUP_OF.get(op) not in exp_grp:
                ocr_xgrp_fp += 1

        verdict = gate.evaluate(sp)
        if verdict.can_early_exit and not gen2_router.should_early_exit(verdict, sp, pre_knn):
            pre_blocks += 1
        if gen2_router.should_early_exit(verdict, sp, pre_knn):
            exits += 1
            exp_ids, _ = eh._expected_sets(item["label"], item)
            if exp_ids & aggregator.HAZARD_IDS:
                exit_haz_leaks += 1
            rows_v7.append({
                "label": item["label"], "expected_ids": item.get("expected_ids"),
                "status": "ok", "category_id": verdict.top_id,
                "group": aggregator.GROUP_OF.get(verdict.top_id, ""),
                "confidence": round(verdict.top_prob, 2), "hazard": False,
                "elapsed_ms": 416, "azure_called": False,
            })
            continue

        ak = t4_knn if t4_knn is not None else pre_knn
        sv7 = knn.overrides_sup_head(ak) or VisionStudent.overrides_sup_head(sp)
        sup_p = None
        if sup.ready and not sv7:
            sb7 = sup.blend(e1[i], e2[i], zc, zl, 1.0)
            if sb7 is not None:
                sup_p = sb7[0]
        fused = stacker.fuse(sp, zc, zl, sup_probs=sup_p, knn_match=ak, ocr_probs=None)
        if fused is not None:
            d7 = aggregator.decide({"clip": fused, "local_onnx": fused})
        else:
            d7 = aggregator.decide({"clip": uc6, "local_onnx": ul6})
        tops = {max(d.items(), key=lambda kv: (kv[1], kv[0]))[0] for d in (sp, zc, zl) if d}
        need_w4 = d7.status != "ok" or d7.agreement != "full" or (len(tops) > 1 and d7.confidence < 0.72)
        if need_w4 and ocr_d:
            fused2 = stacker.fuse(sp, zc, zl, sup_probs=sup_p, knn_match=ak, ocr_probs=ocr_d)
            if fused2 is not None:
                d7 = aggregator.decide({"clip": fused2, "local_onnx": fused2})
        rows_v7.append(_row_record(item, d7, 2000 if need_w4 else 1820))

    s6, s7 = eh.summarize_metrics(rows_v6b), eh.summarize_metrics(rows_v7)
    for sm in (s6, s7):
        med = sm["per_class"].get("medical", {})
        if med.get("total"):
            sm["medical_recall"] = round(med["strict_ok"] / med["total"], 4)
    s7["early_exit_rate"] = round(exits / max(1, len(items)), 4)
    s7["early_exit_hazard_leaks"] = exit_haz_leaks
    s7["pre_hits"] = pre_hits
    s7["pre_blocks"] = pre_blocks
    s7["ocr_hits"] = ocr_hits
    s7["ocr_hit_rate"] = round(ocr_hits / max(1, len(items)), 4)
    s7["ocr_xgrp_fp"] = ocr_xgrp_fp
    s7["ocr_fp_rate"] = round(ocr_xgrp_fp / max(1, len(items)), 4)
    return {"gen2_v6b_static": s6, "gen2_v7_stacker_ocr": s7}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--emb-cache", type=Path, default=DEFAULT_EMB_CACHE)
    ap.add_argument("--ocr-cache", type=Path, default=DEFAULT_OCR_CACHE)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--calib", type=Path, default=SERVER_DIR / "data" / "conformal_calib.json")
    ap.add_argument("--ablation-out", type=Path, default=REPORTS_DIR / "eval_gen2_w3_ablation.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    os.environ["HIERARCHICAL_V1"] = "true"
    config.get_settings.cache_clear()

    emb = np.load(args.emb_cache, allow_pickle=False)
    ocr = np.load(args.ocr_cache, allow_pickle=False) if args.ocr_cache.is_file() else None
    cats = [str(c) for c in emb["cat_ids"]]
    sup = VisionHead(SERVER_DIR / "data" / "sup_head.npz")
    sup.load()
    knn = KnnBank(SERVER_DIR / "data" / "local_bank.npz")
    knn.load()
    gate = ConformalGate(args.calib)
    gate.load()

    fitted = _fit_stacker_model(emb, ocr, cats, sup, knn)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.out,
        categories=fitted["categories"],
        W=fitted["W"],
        temperature=fitted["temperature"],
    )
    sha = hashlib.sha256(args.out.read_bytes()).hexdigest()
    print(
        f"wrote {args.out} (sha256={sha}) reg={fitted['cv_reg']} T={float(fitted['temperature']):.4f} "
        f"vs_acc={fitted['cv_top1']:.4f} vs_ece={fitted['cv_ece']:.4f}"
    )

    stacker = MetaStacker(args.out, expected_sha256=sha)
    stacker.load()
    manifests = (
        "eval_manifest_30.json", "eval_manifest_200.json",
        "eval_manifest_iraqi_val.json", "eval_manifest_medical_ext.json",
    )
    rep: dict = {
        "meta_stacker_sha256": sha,
        "val_stacker_cv": {
            "reg": fitted["cv_reg"],
            "temperature": float(fitted["temperature"]),
            "top1": fitted["cv_top1"],
            "nll": fitted["cv_nll"],
            "ece": fitted["cv_ece"],
        },
        "conformal_quantiles": json.loads(args.calib.read_text("utf-8"))["quantiles"],
        "datasets": {},
    }
    tot_hits = tot_fp = tot_n = 0
    for mname in manifests:
        res = _eval_manifest(mname, emb, ocr, cats, sup, knn, stacker, gate)
        rep["datasets"][mname] = res
        s6, s7 = res["gen2_v6b_static"], res["gen2_v7_stacker_ocr"]
        tot_hits += s7["ocr_hits"]
        tot_fp += s7["ocr_xgrp_fp"]
        tot_n += s7["count"]
        print(
            f"{mname}: v6b={s6['strict_top1']:.4f} -> v7={s7['strict_top1']:.4f} "
            f"broad={s7['broad_group_acc']:.4f} haz={s7['hazard_recall']:.4f} "
            f"safe_ok={s7['hazard_as_safe_ok_rate']:.4f} ece={s7['ece_10bin']:.4f} "
            f"exit={s7['early_exit_rate']:.1%} leak={s7['early_exit_hazard_leaks']} "
            f"ocr={s7['ocr_hits']}/{s7['count']} fp={s7['ocr_xgrp_fp']}"
        )
    rep["ocr_totals"] = {
        "total_images": tot_n,
        "ocr_hits": tot_hits,
        "ocr_hit_rate": round(tot_hits / max(1, tot_n), 4),
        "ocr_xgrp_fp": tot_fp,
        "ocr_fp_rate": round(tot_fp / max(1, tot_n), 4),
    }
    args.ablation_out.parent.mkdir(parents=True, exist_ok=True)
    args.ablation_out.write_bytes((json.dumps(rep, indent=2) + "\n").encode("utf-8"))
    print(f"wrote {args.ablation_out} in {time.perf_counter()-t0:.1f}s | ocr_totals={rep['ocr_totals']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
