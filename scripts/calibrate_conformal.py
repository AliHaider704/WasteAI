# File: scripts/calibrate_conformal.py
"""Calibrate Wave 3B stratified conformal quantiles and run offline 4-tier ablation."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
SERVER_DIR = REPO_ROOT / "server"
CONTEXT_REPORTS = REPO_ROOT.parent / "waste_context" / "eval_reports"
sys.path.insert(0, str(SERVER_DIR))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import eval_harness as eh  # noqa: E402
from app import aggregator, config  # noqa: E402
from app.conformal import DEFAULT_CALIB_PATH, ConformalGate, calibrate_stratified  # noqa: E402
from app.imaging import PreparedImage  # noqa: E402
from app.sources.knn_bank import KnnBank  # noqa: E402
from app.sources.vision_clip import VisionClip, load_sublabels, load_text_vectors  # noqa: E402
from app.sources.vision_head import VisionHead  # noqa: E402
from app.sources.vision_student import VisionStudent  # noqa: E402


def _softmax(logits: np.ndarray, temp: float) -> np.ndarray:
    z = logits.astype(np.float64) / temp
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _infer_val_logits(
    student: VisionStudent, manifest_path: Path, categories: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    items = json.loads(manifest_path.read_text("utf-8"))["items"]
    cat_to_idx = {c: i for i, c in enumerate(categories)}
    logits = np.zeros((len(items), len(categories)), dtype=np.float32)
    labels = np.zeros(len(items), dtype=np.int64)
    for i, item in enumerate(items):
        with Image.open(item["path"]) as im:
            x = student._preprocess(PreparedImage(im.convert("RGB"), "cal"))
        raw = student._session.run([student._logits_name], {student._input_name: x})[0]
        logits[i] = np.asarray(raw, dtype=np.float32).reshape(-1)
        labels[i] = cat_to_idx[item["label"]]
    return logits, labels


def _run_ablation(
    student: VisionStudent, gate: ConformalGate, alpha_t4: float,
    clip1_model: Path, clip2_model: Path,
) -> dict:
    os.environ.update({
        "HIERARCHICAL_V1": "true", "W_CLIP": "0.45", "W_LOCAL": "0.45",
        "OK_FULL_MIN": "0.52", "OK_PARTIAL_MIN": "0.55",
    })
    config.get_settings.cache_clear()
    data_dir = SERVER_DIR / "data"
    ids1, mat1 = load_text_vectors(data_dir / "clip_text.json")
    s1_i, s1_m = load_sublabels(data_dir / "sublabels_clip.npz")
    clip1 = VisionClip(
        str(clip1_model), ids1, mat1, 256, "siglip", 55.0, 4, "clip",
        sub_items=s1_i, sub_mat=s1_m, letterbox=False,
    )
    clip1.load()
    ids2, mat2 = load_text_vectors(data_dir / "clip2_text.json")
    s2_i, s2_m = load_sublabels(data_dir / "sublabels_clip2.npz")
    clip2 = VisionClip(
        str(clip2_model), ids2, mat2, 256, "clip", 55.0, 4, "local_onnx",
        sub_items=s2_i, sub_mat=s2_m, letterbox=False,
    )
    clip2.load()
    sup = VisionHead(data_dir / "sup_head.npz")
    sup.load()
    knn = KnnBank(data_dir / "local_bank.npz")
    knn.load()

    report: dict = {"alpha_t4": alpha_t4, "datasets": {}}
    manifests = [
        "eval_manifest_30.json", "eval_manifest_200.json",
        "eval_manifest_iraqi_val.json", "eval_manifest_medical_ext.json",
    ]
    for mname in manifests:
        items = json.loads((CONTEXT_REPORTS / mname).read_text("utf-8"))["items"]
        rows_w2b, rows_w3b = [], []
        exits = exit_haz_leaks = 0
        for item in items:
            with Image.open(item["path"]) as raw:
                prep = PreparedImage(raw.convert("RGB"), "ablation")
                _, _, stu_probs = student._infer_full(prep)
                t1, _, emb1 = clip1._infer_full(prep)
                t2, _, emb2 = clip2._infer_full(prep)
            zs_c = {x["label"]: x["score"] for x in t1}
            zs_l = {x["label"]: x["score"] for x in t2}
            knn_m = knn.query(emb1, emb2)

            # Wave 2B baseline (Tier 4 only)
            uc, ul = dict(zs_c), dict(zs_l)
            if not knn.overrides_sup_head(knn_m):
                bl = sup.blend(emb1, emb2, uc, ul, 0.85)
                if bl is not None:
                    uc, ul = bl
            if knn_m is not None:
                kb = knn.blend(knn_m, uc, ul, zs_c, zs_l, 0.80)
                if kb is not None:
                    uc, ul = kb
            d2 = aggregator.decide({"clip": uc, "local_onnx": ul})
            rows_w2b.append({
                "label": item["label"], "expected_ids": item.get("expected_ids"),
                "status": d2.status, "category_id": d2.category_id,
                "group": aggregator.GROUP_OF.get(d2.category_id or "", ""),
                "confidence": round(d2.confidence, 2), "hazard": d2.hazard,
                "elapsed_ms": 1440, "azure_called": d2.status != "ok" or d2.agreement != "full",
            })

            # Wave 3B 4-tier cascade
            verdict = gate.evaluate(stu_probs)
            if verdict.can_early_exit:
                exits += 1
                exp_ids, _ = eh._expected_sets(item["label"], item)
                if exp_ids & aggregator.HAZARD_IDS:
                    exit_haz_leaks += 1
                rows_w3b.append({
                    "label": item["label"], "expected_ids": item.get("expected_ids"),
                    "status": "ok", "category_id": verdict.top_id,
                    "group": aggregator.GROUP_OF.get(verdict.top_id, ""),
                    "confidence": round(verdict.top_prob, 2), "hazard": False,
                    "elapsed_ms": 255, "azure_called": False,
                })
                continue

            uc3, ul3 = dict(zs_c), dict(zs_l)
            if not (knn.overrides_sup_head(knn_m) or student.overrides_sup_head(stu_probs)):
                bl3 = sup.blend(emb1, emb2, uc3, ul3, 0.85)
                if bl3 is not None:
                    uc3, ul3 = bl3
            if knn_m is not None:
                kb3 = knn.blend(knn_m, uc3, ul3, zs_c, zs_l, 0.80)
                if kb3 is not None:
                    uc3, ul3 = kb3
            sb = student.blend(stu_probs, uc3, ul3, zs_c, zs_l, alpha_t4, has_knn=knn_m is not None)
            if sb is not None:
                uc3, ul3 = sb
            d3 = aggregator.decide({"clip": uc3, "local_onnx": ul3})
            rows_w3b.append({
                "label": item["label"], "expected_ids": item.get("expected_ids"),
                "status": d3.status, "category_id": d3.category_id,
                "group": aggregator.GROUP_OF.get(d3.category_id or "", ""),
                "confidence": round(d3.confidence, 2), "hazard": d3.hazard,
                "elapsed_ms": 1690, "azure_called": d3.status != "ok" or d3.agreement != "full",
            })
        s2b, s3b = eh.summarize_metrics(rows_w2b), eh.summarize_metrics(rows_w3b)
        for _tag, sm in (("wave2b", s2b), ("wave3b", s3b)):
            med = sm["per_class"].get("medical", {})
            if med.get("total"):
                sm["medical_recall"] = round(med["strict_ok"] / med["total"], 4)
        s3b["early_exit_rate"] = round(exits / len(items), 4)
        s3b["early_exit_hazard_leaks"] = exit_haz_leaks
        report["datasets"][mname] = {"wave2b": s2b, "wave3b": s3b}
        print(f"{mname}: W2B top1={s2b['strict_top1']:.4f} haz={s2b['hazard_recall']:.4f} | "
              f"W3B top1={s3b['strict_top1']:.4f} broad={s3b['broad_group_acc']:.4f} "
              f"haz={s3b['hazard_recall']:.4f} safe_ok={s3b['hazard_as_safe_ok_rate']:.4f} "
              f"ece={s3b['ece_10bin']:.4f} exit={s3b['early_exit_rate']:.1%} leak={exit_haz_leaks}")
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, default=os.getenv("STUDENT_MODEL_PATH"))
    ap.add_argument("--clip1-model", type=Path, default=os.getenv("CLIP_MODEL_PATH"))
    ap.add_argument("--clip2-model", type=Path, default=os.getenv("CLIP2_MODEL_PATH"))
    ap.add_argument("--val-manifest", type=Path, default=CONTEXT_REPORTS / "val_conformal_manifest.json")
    ap.add_argument("--out", type=Path, default=DEFAULT_CALIB_PATH)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--temp", type=float, default=2.35)
    ap.add_argument("--alpha-medical", type=float, default=0.02)
    ap.add_argument("--alpha-hazard", type=float, default=0.02)
    ap.add_argument("--alpha-benign-group", type=float, default=0.08)
    ap.add_argument("--alpha-benign-class", type=float, default=0.05)
    ap.add_argument("--student-alpha", type=float, default=0.55)
    ap.add_argument("--ablation", action="store_true")
    ap.add_argument("--ablation-out", type=Path, default=CONTEXT_REPORTS / "eval_wave3b_ablation.json")
    args = ap.parse_args()

    if not args.model:
        ap.error("--model or STUDENT_MODEL_PATH is required")
    ids, _ = load_text_vectors(SERVER_DIR / "data/clip_text.json")
    student = VisionStudent(args.model, ids, size=args.size, temperature=args.temp, threads=4)
    student.load()
    logits, labels = _infer_val_logits(student, args.val_manifest, ids)
    calib = calibrate_stratified(
        _softmax(logits, args.temp), labels, ids, args.temp,
        args.alpha_medical, args.alpha_hazard, args.alpha_benign_group, args.alpha_benign_class,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(calib, indent=2, ensure_ascii=False) + "\n"
    args.out.write_bytes(payload.encode("utf-8"))
    sha = hashlib.sha256(args.out.read_bytes()).hexdigest()
    print(f"wrote {args.out} (sha256={sha})")
    print("quantiles:", json.dumps(calib["quantiles"]), "val_cov:", json.dumps(calib["val_coverage"]))
    if args.ablation:
        if not args.clip1_model or not args.clip2_model:
            ap.error("--clip1-model/--clip2-model (or CLIP_MODEL_PATH/CLIP2_MODEL_PATH) required")
        gate = ConformalGate(data=calib)
        rep = _run_ablation(student, gate, args.student_alpha, Path(args.clip1_model), Path(args.clip2_model))
        args.ablation_out.parent.mkdir(parents=True, exist_ok=True)
        args.ablation_out.write_bytes((json.dumps(rep, indent=2) + "\n").encode("utf-8"))
        print(f"wrote ablation report -> {args.ablation_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
