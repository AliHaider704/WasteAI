# File: scripts/eval_b1_compare.py
"""Offline 5-benchmark B1 comparison: v5c vs v8 vs val_conformal recalibrated."""
from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = REPO_ROOT.parent
SERVER_DIR = REPO_ROOT / "server"
REPORTS_DIR = WORKSPACE / "waste_context" / "eval_reports"
LM_DIR = WORKSPACE / "local_models"
sys.path.insert(0, str(SERVER_DIR))

from app import aggregator, config, gen2_router  # noqa: E402
from app.conformal import ConformalGate, calibrate_stratified  # noqa: E402
from app.imaging import PreparedImage  # noqa: E402
from app.meta_stacker import MetaStacker, preserve_vit_hazard  # noqa: E402
from app.sources.cropper import ObjectCropper  # noqa: E402
from app.sources.knn_bank import KnnBank  # noqa: E402
from app.sources.ocr_signal import LocalOcrSignal  # noqa: E402
from app.sources.vision_clip import (  # noqa: E402
    VisionClip,
    load_sublabels,
    load_text_vectors,
)
from app.sources.vision_head import VisionHead  # noqa: E402
from app.sources.vision_student import VisionStudent  # noqa: E402
from app.wave4 import Wave4Refiner, _blend_probs  # noqa: E402

sys.path.insert(0, str(REPO_ROOT / "scripts"))
import eval_harness as eh  # noqa: E402

MANIFESTS = (
    "eval_manifest_30.json",
    "eval_manifest_200.json",
    "eval_manifest_iraqi_val.json",
    "eval_manifest_medical_ext.json",
)


def _row_dict(vec: np.ndarray, cats: list[str], thr: float = 1e-6) -> dict[str, float]:
    return {cats[i]: float(vec[i]) for i in range(len(cats)) if vec[i] > thr}


def _vec_from_dict(d: dict[str, float], cats: list[str]) -> np.ndarray:
    return np.array([float(d.get(c, 0.0)) for c in cats], dtype=np.float32)


async def _noop_lock():
    class _L:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return False

    return _L()


def _calibrate_recal_from_val_only(alpha_haz: float = 0.025) -> dict:
    d = np.load(LM_DIR / "gen2_student/val_conformal_logits.npz", allow_pickle=False)
    logits, labels = d["logits"].astype(np.float64), d["labels"].astype(np.int64)
    cats = [str(x) for x in d["categories"]]
    temp = 1.0986
    z = logits / temp
    z -= z.max(axis=1, keepdims=True)
    probs = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
    return calibrate_stratified(
        probs, labels, cats, temperature=temp,
        alpha_medical=0.01, alpha_hazard=alpha_haz,
        alpha_benign_group=0.08, alpha_benign_class=0.05,
    )


def _eval_v5c_dataset(
    items: list[dict], cats: list[str], v5c_p: np.ndarray, e1: np.ndarray,
    z1: np.ndarray, e2: np.ndarray, z2: np.ndarray, sup: VisionHead, knn1: KnnBank,
    stu1: VisionStudent, gate1: ConformalGate, w4: Wave4Refiner,
) -> dict:
    rows, exits, leaks = [], 0, 0
    for i, item in enumerate(items):
        sp = _row_dict(v5c_p[i], cats)
        v = gate1.evaluate(sp)
        if v.can_early_exit:
            exits += 1
            exp_ids, _ = eh._expected_sets(item["label"], item)
            if exp_ids & aggregator.HAZARD_IDS:
                leaks += 1
            rows.append({
                "label": item["label"], "expected_ids": item.get("expected_ids"),
                "status": "ok", "category_id": v.top_id,
                "group": aggregator.GROUP_OF.get(v.top_id, ""),
                "confidence": round(v.top_prob, 2), "hazard": False,
                "elapsed_ms": 267, "azure_called": False,
            })
            continue
        zc, zl = _row_dict(z1[i], cats), _row_dict(z2[i], cats)
        km = knn1.query(e1[i], e2[i])
        uc, ul = dict(zc), dict(zl)
        if sup.ready and not (knn1.overrides_sup_head(km) or stu1.overrides_sup_head(sp)):
            uc, ul = sup.blend(e1[i], e2[i], uc, ul, 0.85) or (uc, ul)
        if km is not None:
            uc, ul = knn1.blend(km, uc, ul, zc, zl, 0.80) or (uc, ul)
        uc, ul = stu1.blend(sp, uc, ul, zc, zl, 0.55, has_knn=km is not None) or (uc, ul)
        d = aggregator.decide({"clip": uc, "local_onnx": ul})
        if d.status != "ok" or d.agreement != "full":
            with Image.open(item["path"]) as raw:
                prep = PreparedImage(raw.convert("RGB"), "b1")
                usable = {"clip": uc, "local_onnx": ul}
                ok = asyncio.run(w4.refine_local(
                    prep, usable, zc, zl, stu1, km is not None, _noop_lock, False, 0.35, 0.45,
                ))
                if ok:
                    d = aggregator.decide(usable)
        rows.append({
            "label": item["label"], "expected_ids": item.get("expected_ids"),
            "status": d.status, "category_id": d.category_id,
            "group": aggregator.GROUP_OF.get(d.category_id or "", ""),
            "confidence": round(d.confidence, 2), "hazard": d.hazard,
            "elapsed_ms": 1800, "azure_called": d.status != "ok" or d.agreement != "full",
        })
    sm = eh.summarize_metrics(rows)
    med = sm["per_class"].get("medical", {})
    if med.get("total"):
        sm["medical_recall"] = round(med["strict_ok"] / med["total"], 4)
    sm["early_exit_rate"] = round(exits / max(1, len(items)), 4)
    sm["early_exit_hazard_leaks"] = leaks
    return sm


def _eval_gen2_dataset(
    items: list[dict], cats: list[str], stu_p: np.ndarray, stu_e: np.ndarray,
    e1: np.ndarray, z1: np.ndarray, e2: np.ndarray, z2: np.ndarray,
    vit_m: np.ndarray, ocr_m: np.ndarray, sup: VisionHead, knn2: KnnBank,
    stu2: VisionStudent, gate: ConformalGate, stacker: MetaStacker,
    crop_probs: list[dict | None],
) -> dict:
    rows, exits, leaks = [], 0, 0
    for i, item in enumerate(items):
        sp = _row_dict(stu_p[i], cats)
        zc, zl = _row_dict(z1[i], cats), _row_dict(z2[i], cats)
        vit_d, ocr_d = _row_dict(vit_m[i], cats), _row_dict(ocr_m[i], cats)
        pre_k = knn2.query_student(stu_e[i]) if knn2.ready_student else None
        v = gate.evaluate(sp)
        if gen2_router.should_early_exit(v, sp, pre_k):
            exits += 1
            exp_ids, _ = eh._expected_sets(item["label"], item)
            if exp_ids & aggregator.HAZARD_IDS:
                leaks += 1
            rows.append({
                "label": item["label"], "expected_ids": item.get("expected_ids"),
                "status": "ok", "category_id": v.top_id,
                "group": aggregator.GROUP_OF.get(v.top_id, ""),
                "confidence": round(v.top_prob, 2), "hazard": False,
                "elapsed_ms": 462, "azure_called": False,
            })
            continue
        t4_k = knn2.query(e1[i], e2[i])
        ak = t4_k if t4_k is not None else pre_k
        sup_v = knn2.overrides_sup_head(ak) or stu2.overrides_sup_head(sp)
        sup_p = None
        if sup.ready and not sup_v:
            sb = sup.blend(e1[i], e2[i], zc, zl, 1.0)
            if sb is not None:
                sup_p = sb[0]
        tops = {
            max(d.items(), key=lambda kv: (kv[1], kv[0]))[0]
            for d in (sp, zc, zl, vit_d) if d
        }
        vit_haz = max((vit_d.get(h, 0.0) for h in aggregator.HAZARD_IDS), default=0.0)
        disagree = len(tops) > 1 or vit_haz >= 0.12

        fused = stacker.fuse(sp, zc, zl, sup_probs=sup_p, knn_match=ak, vit_probs=vit_d)
        if fused is not None:
            uc, ul = dict(fused), dict(fused)
        else:
            uc, ul = dict(zc), dict(zl)
            v_uc, v_ul, vg = preserve_vit_hazard(uc, ul, sp, zc, zl, vit_d)
            if vg:
                uc, ul = v_uc, v_ul
            else:
                if sup.ready and not sup_v:
                    uc, ul = sup.blend(e1[i], e2[i], uc, ul, 0.85) or (uc, ul)
                if t4_k is not None:
                    uc, ul = knn2.blend(t4_k, uc, ul, zc, zl, 0.75) or (uc, ul)
                uc, ul = stu2.blend(sp, uc, ul, zc, zl, 0.65, has_knn=t4_k is not None) or (uc, ul)

        d = aggregator.decide({"clip": uc, "local_onnx": ul})
        if d.status != "ok" or d.agreement != "full" or (disagree and d.confidence < 0.72):
            usable = {"clip": dict(uc), "local_onnx": dict(ul)}
            changed = False
            cp = crop_probs[i]
            if cp is not None:
                sb_c = stu2.blend(
                    cp, usable["clip"], usable["local_onnx"], zc, zl, 0.35, has_knn=t4_k is not None,
                )
                if sb_c is not None:
                    usable["clip"], usable["local_onnx"] = sb_c
                    changed = True
            if ocr_d:
                bl = _blend_probs(usable, ocr_d, zc, zl, 0.45)
                ocr_haz = any(ocr_d.get(h, 0.0) >= 0.50 for h in aggregator.HAZARD_IDS)
                if bl or ocr_haz:
                    ref = stacker.fuse(
                        sp, zc, zl, sup_probs=sup_p, knn_match=ak, ocr_probs=ocr_d, vit_probs=vit_d,
                    )
                    veto = any(
                        max(usable["clip"].get(h, 0.0), usable["local_onnx"].get(h, 0.0)) >= 0.25
                        and (not ref or ref.get(h, 0.0) < 0.25)
                        for h in aggregator.HAZARD_IDS
                    )
                    if ref and not veto:
                        usable["clip"] = usable["local_onnx"] = ref
                        changed = True
                if bl:
                    changed = True
            if changed:
                d = aggregator.decide(usable)
        rows.append({
            "label": item["label"], "expected_ids": item.get("expected_ids"),
            "status": d.status, "category_id": d.category_id,
            "group": aggregator.GROUP_OF.get(d.category_id or "", ""),
            "confidence": round(d.confidence, 2), "hazard": d.hazard,
            "elapsed_ms": 2261, "azure_called": d.status != "ok" or d.agreement != "full",
        })
    sm = eh.summarize_metrics(rows)
    med = sm["per_class"].get("medical", {})
    if med.get("total"):
        sm["medical_recall"] = round(med["strict_ok"] / med["total"], 4)
    sm["early_exit_rate"] = round(exits / max(1, len(items)), 4)
    sm["early_exit_hazard_leaks"] = leaks
    return sm


def _extract_holdout_cache(
    items: list[dict], cats: list[str], stu1: VisionStudent, stu2: VisionStudent,
    clip1: VisionClip, clip2: VisionClip, vit: VisionStudent,
    cropper: ObjectCropper, ocr: LocalOcrSignal,
) -> dict[str, np.ndarray]:
    cpath = LM_DIR / "b1_holdout_cache.npz"
    if cpath.is_file():
        return dict(np.load(cpath, allow_pickle=False))
    n, k = len(items), len(cats)
    out = {
        "v5c_p": np.zeros((n, k), np.float32), "v8_p": np.zeros((n, k), np.float32),
        "v8_e": np.zeros((n, 1024), np.float16), "e1": np.zeros((n, 1024), np.float16),
        "z1": np.zeros((n, k), np.float32), "e2": np.zeros((n, 768), np.float16),
        "z2": np.zeros((n, k), np.float32), "vit_p": np.zeros((n, k), np.float32),
        "ocr_p": np.zeros((n, k), np.float32), "crop_v8_p": np.zeros((n, k), np.float32),
    }
    t0 = time.perf_counter()
    for i, it in enumerate(items):
        with Image.open(it["path"]) as raw:
            prep = PreparedImage(raw.convert("RGB"), "b1h")
            _, _, sp1 = stu1._infer_full(prep)
            _, _, sp2, se2 = stu2._infer_full_with_emb(prep)
            t1, _, emb1 = clip1._infer_full(prep)
            t2, _, emb2 = clip2._infer_full(prep)
            _, _, vp = vit._infer_full(prep)
            cr = cropper.detect_and_crop(prep)
            ocr_s = ocr.extract_scores(prep, roi=cr) if cr is not None else ocr.extract_scores(prep)
            if cr is not None:
                try:
                    _, _, cp2 = stu2._infer_full(cr)
                    out["crop_v8_p"][i] = _vec_from_dict(cp2, cats)
                finally:
                    cr.close()
        out["v5c_p"][i] = _vec_from_dict(sp1, cats)
        out["v8_p"][i] = _vec_from_dict(sp2, cats)
        out["v8_e"][i] = se2.astype(np.float16)
        out["e1"][i] = emb1.astype(np.float16)
        out["z1"][i] = _vec_from_dict({x["label"]: x["score"] for x in t1}, cats)
        out["e2"][i] = emb2.astype(np.float16)
        out["z2"][i] = _vec_from_dict({x["label"]: x["score"] for x in t2}, cats)
        out["vit_p"][i] = _vec_from_dict(vp, cats)
        out["ocr_p"][i] = _vec_from_dict(ocr_s, cats)
        if (i + 1) % 60 == 0:
            print(f"  [holdout_v1] {i + 1}/{n} in {time.perf_counter() - t0:.1f}s", flush=True)
    np.savez(cpath, **out)
    return out


def _build_4bench_extra(
    stu1: VisionStudent, stu2: VisionStudent, cropper: ObjectCropper, cats: list[str],
) -> dict:
    epath = LM_DIR / "b1_4bench_extra.npz"
    if epath.is_file():
        return dict(np.load(epath, allow_pickle=False))
    out: dict[str, np.ndarray] = {}
    for mf in MANIFESTS:
        items = json.loads((REPORTS_DIR / mf).read_text("utf-8"))["items"]
        v5p = np.zeros((len(items), len(cats)), np.float32)
        crp = np.zeros((len(items), len(cats)), np.float32)
        for i, it in enumerate(items):
            with Image.open(it["path"]) as raw:
                prep = PreparedImage(raw.convert("RGB"), "b1e")
                _, _, sp1 = stu1._infer_full(prep)
                v5p[i] = _vec_from_dict(sp1, cats)
                cr = cropper.detect_and_crop(prep)
                if cr is not None:
                    try:
                        _, _, cp2 = stu2._infer_full(cr)
                        crp[i] = _vec_from_dict(cp2, cats)
                    finally:
                        cr.close()
        out[f"{mf}_v5c_p"] = v5p
        out[f"{mf}_crop_v8_p"] = crp
        print(f"  [extra] finished {mf} ({len(items)})", flush=True)
    np.savez(epath, **out)
    return out


def main() -> int:
    os.environ.update({
        "HIERARCHICAL_V1": "true", "W_CLIP": "0.45", "W_LOCAL": "0.45",
        "OK_FULL_MIN": "0.52", "OK_PARTIAL_MIN": "0.55",
    })
    config.get_settings.cache_clear()
    dd = SERVER_DIR / "data"
    ids1, mat1 = load_text_vectors(dd / "clip_text.json")
    s1i, s1m = load_sublabels(dd / "sublabels_clip.npz")
    clip1 = VisionClip(
        str(LM_DIR / "siglip2_large/vision_model_int8.onnx"), ids1, mat1, 256, "siglip", 55.0, 4,
        "clip", sub_items=s1i, sub_mat=s1m, letterbox=False,
    )
    clip1.load()
    ids2, mat2 = load_text_vectors(dd / "clip2_text.json")
    s2i, s2m = load_sublabels(dd / "sublabels_clip2.npz")
    clip2 = VisionClip(
        str(LM_DIR / "mobileclip2_s3/vision_model.onnx"), ids2, mat2, 256, "clip", 55.0, 4,
        "local_onnx", sub_items=s2i, sub_mat=s2m, letterbox=False,
    )
    clip2.load()
    stu1 = VisionStudent(
        LM_DIR / "student_dinov3_convnext_int8.onnx", ids1, size=224, temperature=2.35, threads=4,
    )
    stu1.load()
    stu2 = VisionStudent(
        LM_DIR / "gen2_student/student_dinov3_convnext_base_288_int8.onnx",
        ids1, size=288, temperature=1.0986, threads=4,
    )
    stu2.load()
    vit = VisionStudent(
        LM_DIR / "gen2_vit/tier4_dinov3_vit_base_224_int8.onnx",
        ids1, size=224, temperature=1.0016, threads=4, name="vit_t4",
    )
    vit.load()
    sup = VisionHead(dd / "sup_head.npz")
    sup.load()
    knn1 = KnnBank(LM_DIR / "gen1_v5c_local_bank.npz")
    knn1.load()
    knn2 = KnnBank(dd / "local_bank.npz")
    knn2.load()
    stacker = MetaStacker(dd / "meta_stacker.npz")
    stacker.load()
    cropper = ObjectCropper(LM_DIR / "wave4/yolox_nano.onnx", score_min=0.40, threads=4)
    cropper.load()
    ocr = LocalOcrSignal(LM_DIR / "wave4/ppocrv4_det.onnx", LM_DIR / "wave4/ppocr_en_rec.onnx", threads=4)
    ocr.load()
    w4 = Wave4Refiner(cropper=cropper, ocr=ocr)

    gate_v5c = ConformalGate(data=json.loads((LM_DIR / "gen1_v5c_conformal_calib.json").read_text("utf-8")))
    gate_v8 = ConformalGate(data=json.loads((dd / "conformal_calib.json").read_text("utf-8")))
    recal_data = _calibrate_recal_from_val_only(alpha_haz=0.025)
    (LM_DIR / "conformal_calib_v8_recal.json").write_bytes(
        (json.dumps(recal_data, indent=2) + "\n").encode("utf-8"),
    )
    gate_recal = ConformalGate(data=recal_data)

    emb = np.load(LM_DIR / "gen2_w2b_embeddings_cache.npz", allow_pickle=False)
    vit_c = np.load(LM_DIR / "gen2_vit/vit_cache_1v.npz", allow_pickle=False)
    ocr_c = np.load(LM_DIR / "gen2_w3_ocr_cache.npz", allow_pickle=False)
    cats = [str(c) for c in emb["cat_ids"]]
    extra = _build_4bench_extra(stu1, stu2, cropper, cats)

    results = {"recal_calib": recal_data, "datasets": {}}
    ocr_key = {
        "eval_manifest_30.json": "eval30_ocr", "eval_manifest_200.json": "eval200_ocr",
        "eval_manifest_iraqi_val.json": "iraqi_val_ocr", "eval_manifest_medical_ext.json": "medical_ext_ocr",
    }
    for mf in MANIFESTS:
        items = json.loads((REPORTS_DIR / mf).read_text("utf-8"))["items"]
        p = mf[:-5]
        e1, z1 = emb[f"{p}_e1"].astype(np.float32), emb[f"{p}_z1"].astype(np.float32)
        e2, z2 = emb[f"{p}_e2"].astype(np.float32), emb[f"{p}_z2"].astype(np.float32)
        sp, se = emb[f"{p}_stu_p"].astype(np.float32), emb[f"{p}_stu_e"].astype(np.float32)
        vm, om = vit_c[f"{p}_p1"].astype(np.float32), ocr_c[ocr_key[mf]].astype(np.float32)
        cp = [
            _row_dict(extra[f"{mf}_crop_v8_p"][i], cats) if extra[f"{mf}_crop_v8_p"][i].sum() > 0 else None
            for i in range(len(items))
        ]
        results["datasets"][mf] = {
            "v5c": _eval_v5c_dataset(
                items, cats, extra[f"{mf}_v5c_p"], e1, z1, e2, z2, sup, knn1, stu1, gate_v5c, w4,
            ),
            "v8": _eval_gen2_dataset(
                items, cats, sp, se, e1, z1, e2, z2, vm, om, sup, knn2, stu2, gate_v8, stacker, cp,
            ),
            "v8_recal": _eval_gen2_dataset(
                items, cats, sp, se, e1, z1, e2, z2, vm, om, sup, knn2, stu2, gate_recal, stacker, cp,
            ),
        }

    h_items = json.loads((REPORTS_DIR / "eval_manifest_holdout_v1.json").read_text("utf-8"))["items"]
    hc = _extract_holdout_cache(h_items, cats, stu1, stu2, clip1, clip2, vit, cropper, ocr)
    cp_h = [
        _row_dict(hc["crop_v8_p"][i], cats) if hc["crop_v8_p"][i].sum() > 0 else None
        for i in range(len(h_items))
    ]
    e1h = hc["e1"].astype(np.float32)
    e2h = hc["e2"].astype(np.float32)
    seh = hc["v8_e"].astype(np.float32)
    z1h, z2h = hc["z1"], hc["z2"]
    results["datasets"]["eval_manifest_holdout_v1.json"] = {
        "v5c": _eval_v5c_dataset(
            h_items, cats, hc["v5c_p"], e1h, z1h, e2h, z2h, sup, knn1, stu1, gate_v5c, w4,
        ),
        "v8": _eval_gen2_dataset(
            h_items, cats, hc["v8_p"], seh, e1h, z1h, e2h, z2h,
            hc["vit_p"], hc["ocr_p"], sup, knn2, stu2, gate_v8, stacker, cp_h,
        ),
        "v8_recal": _eval_gen2_dataset(
            h_items, cats, hc["v8_p"], seh, e1h, z1h, e2h, z2h,
            hc["vit_p"], hc["ocr_p"], sup, knn2, stu2, gate_recal, stacker, cp_h,
        ),
    }

    (REPORTS_DIR / "eval_b1_comparison.json").write_bytes(
        (json.dumps(results, indent=2) + "\n").encode("utf-8"),
    )
    for ds_name, cfg_map in results["datasets"].items():
        print(f"\n=== {ds_name} ===")
        for cfg in ("v5c", "v8", "v8_recal"):
            m = cfg_map[cfg]
            print(
                f"  {cfg:8s}: top1={m['strict_top1']:.4f} broad={m['broad_group_acc']:.4f} "
                f"haz={m['hazard_recall']:.4f} safe_ok={m['hazard_as_safe_ok_rate']:.4f} "
                f"ece={m['ece_10bin']:.4f} exit={m['early_exit_rate']:.1%} "
                f"leaks={m['early_exit_hazard_leaks']} az={m['azure_call_rate']:.4f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
