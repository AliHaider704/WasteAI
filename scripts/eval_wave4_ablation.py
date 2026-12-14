# File: scripts/eval_wave4_ablation.py
"""Offline 4-dataset ablation comparing Wave 3B vs Wave 4 (Cropper + Allowlist OCR)."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
SERVER_DIR = REPO_ROOT / "server"
CONTEXT_REPORTS = REPO_ROOT.parent / "waste_context" / "eval_reports"
sys.path.insert(0, str(SERVER_DIR))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import eval_harness as eh  # noqa: E402
from app import aggregator, config  # noqa: E402
from app.conformal import ConformalGate  # noqa: E402
from app.imaging import PreparedImage  # noqa: E402
from app.sources.cropper import ObjectCropper  # noqa: E402
from app.sources.knn_bank import KnnBank  # noqa: E402
from app.sources.ocr_signal import LocalOcrSignal  # noqa: E402
from app.sources.vision_clip import VisionClip, load_sublabels, load_text_vectors  # noqa: E402
from app.sources.vision_head import VisionHead  # noqa: E402
from app.sources.vision_student import VisionStudent  # noqa: E402
from app.wave4 import _blend_probs  # noqa: E402


def _eval_row(item: dict, d, elapsed_ms: int) -> dict:
    return {
        "label": item["label"],
        "expected_ids": item.get("expected_ids"),
        "status": d.status,
        "category_id": d.category_id,
        "group": aggregator.GROUP_OF.get(d.category_id or "", ""),
        "confidence": round(d.confidence, 2),
        "hazard": d.hazard,
        "elapsed_ms": elapsed_ms,
        "azure_called": d.status != "ok" or d.agreement != "full",
    }


def run_ablation(args: argparse.Namespace) -> int:
    os.environ.update({
        "HIERARCHICAL_V1": "true", "W_CLIP": "0.45", "W_LOCAL": "0.45",
        "OK_FULL_MIN": "0.52", "OK_PARTIAL_MIN": "0.55",
    })
    config.get_settings.cache_clear()
    data_dir = SERVER_DIR / "data"
    ids1, mat1 = load_text_vectors(data_dir / "clip_text.json")
    s1_i, s1_m = load_sublabels(data_dir / "sublabels_clip.npz")
    clip1 = VisionClip(str(args.clip1_model), ids1, mat1, 256, "siglip", 55.0, 4, "clip",
                       sub_items=s1_i, sub_mat=s1_m, letterbox=False)
    clip1.load()
    ids2, mat2 = load_text_vectors(data_dir / "clip2_text.json")
    s2_i, s2_m = load_sublabels(data_dir / "sublabels_clip2.npz")
    clip2 = VisionClip(str(args.clip2_model), ids2, mat2, 256, "clip", 55.0, 4, "local_onnx",
                       sub_items=s2_i, sub_mat=s2_m, letterbox=False)
    clip2.load()
    sup = VisionHead(data_dir / "sup_head.npz")
    sup.load()
    knn = KnnBank(data_dir / "local_bank.npz")
    knn.load()
    student = VisionStudent(args.student_model, ids1, temperature=2.35, threads=4)
    student.load()
    gate = ConformalGate(data_dir / "conformal_calib.json")
    gate.load()
    cropper = ObjectCropper(args.crop_model, score_min=0.40, threads=4)
    cropper.load()
    ocr = LocalOcrSignal(args.ocr_det, args.ocr_rec, threads=4)
    ocr.load()

    manifests = [
        "eval_manifest_30.json", "eval_manifest_200.json",
        "eval_manifest_iraqi_val.json", "eval_manifest_medical_ext.json",
    ]
    out: dict = {"datasets": {}}
    for mname in manifests:
        items = json.loads((CONTEXT_REPORTS / mname).read_text("utf-8"))["items"]
        rows_w3b, rows_w4 = [], []
        crop_hits = ocr_hits = ocr_fp = 0
        for item in items:
            with Image.open(item["path"]) as raw:
                prep = PreparedImage(raw.convert("RGB"), "w4_eval")
                _, _, sp = student._infer_full(prep)
                v = gate.evaluate(sp)
                if v.can_early_exit:
                    row = {
                        "label": item["label"], "expected_ids": item.get("expected_ids"),
                        "status": "ok", "category_id": v.top_id,
                        "group": aggregator.GROUP_OF.get(v.top_id, ""),
                        "confidence": round(v.top_prob, 2), "hazard": False,
                        "elapsed_ms": 255, "azure_called": False,
                    }
                    rows_w3b.append(row)
                    rows_w4.append(row)
                    continue
                t1, _, e1 = clip1._infer_full(prep)
                t2, _, e2 = clip2._infer_full(prep)
                zs_c = {x["label"]: x["score"] for x in t1}
                zs_l = {x["label"]: x["score"] for x in t2}
                km = knn.query(e1, e2)
                uc, ul = dict(zs_c), dict(zs_l)
                if not (knn.overrides_sup_head(km) or student.overrides_sup_head(sp)):
                    uc, ul = sup.blend(e1, e2, uc, ul, 0.85) or (uc, ul)
                if km is not None:
                    uc, ul = knn.blend(km, uc, ul, zs_c, zs_l, 0.80) or (uc, ul)
                uc, ul = student.blend(sp, uc, ul, zs_c, zs_l, 0.55, has_knn=km is not None) or (uc, ul)
                d3 = aggregator.decide({"clip": uc, "local_onnx": ul})
                rows_w3b.append(_eval_row(item, d3, 1690))

                if d3.status == "ok" and d3.agreement == "full":
                    rows_w4.append(_eval_row(item, d3, 1690))
                    continue

                uc4, ul4 = dict(uc), dict(ul)
                cr = cropper.detect_and_crop(prep)
                if cr is not None:
                    crop_hits += 1
                    try:
                        _, _, sp_c = student._infer_full(cr)
                    finally:
                        cr.close()
                    uc4, ul4 = student.blend(sp_c, uc4, ul4, zs_c, zs_l, args.crop_alpha, has_knn=km is not None) or (uc4, ul4)
                ocr_sc = ocr.extract_scores(prep)
                if ocr_sc:
                    ocr_hits += 1
                    exp_ids, _ = eh._expected_sets(item["label"], item)
                    if max(ocr_sc, key=ocr_sc.get) not in exp_ids:
                        ocr_fp += 1
                    u_tmp = {"clip": uc4, "local_onnx": ul4}
                    if _blend_probs(u_tmp, ocr_sc, zs_c, zs_l, args.ocr_alpha):
                        uc4, ul4 = u_tmp["clip"], u_tmp["local_onnx"]
                d4 = aggregator.decide({"clip": uc4, "local_onnx": ul4})
                rows_w4.append(_eval_row(item, d4, 1790))

        s3, s4 = eh.summarize_metrics(rows_w3b), eh.summarize_metrics(rows_w4)
        s4.update({"crop_hits": crop_hits, "ocr_hits": ocr_hits, "ocr_fp": ocr_fp})
        out["datasets"][mname] = {"wave3b_postveto": s3, "wave4": s4}
        print(f"{mname}: W3B top1={s3['strict_top1']:.4f} haz={s3['hazard_recall']:.4f} | "
              f"W4 top1={s4['strict_top1']:.4f} broad={s4['broad_group_acc']:.4f} "
              f"haz={s4['hazard_recall']:.4f} safe_ok={s4['hazard_as_safe_ok_rate']:.4f} "
              f"crop={crop_hits} ocr={ocr_hits}(fp={ocr_fp})")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes((json.dumps(out, indent=2) + "\n").encode("utf-8"))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--student-model", type=Path, default=os.getenv("STUDENT_MODEL_PATH"))
    ap.add_argument("--clip1-model", type=Path, default=os.getenv("CLIP_MODEL_PATH"))
    ap.add_argument("--clip2-model", type=Path, default=os.getenv("CLIP2_MODEL_PATH"))
    ap.add_argument("--crop-model", type=Path, default=os.getenv("CROP_MODEL_PATH"))
    ap.add_argument("--ocr-det", type=Path, default=os.getenv("OCR_DET_PATH"))
    ap.add_argument("--ocr-rec", type=Path, default=os.getenv("OCR_REC_PATH"))
    ap.add_argument("--crop-alpha", type=float, default=0.35)
    ap.add_argument("--ocr-alpha", type=float, default=0.45)
    ap.add_argument("--out", type=Path, default=CONTEXT_REPORTS / "eval_wave4_ablation.json")
    args = ap.parse_args()
    for req in ("student_model", "clip1_model", "clip2_model", "crop_model", "ocr_det", "ocr_rec"):
        if not getattr(args, req):
            ap.error(f"--{req.replace('_', '-')} is required")
    return run_ablation(args)


if __name__ == "__main__":
    raise SystemExit(main())
