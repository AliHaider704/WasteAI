# File: scripts/eval_harness.py
"""Wave 0 evaluation harness: dHash dedup, API runner, metrics/ECE, and promotion gates."""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import httpx
import numpy as np
from PIL import Image

HAZARD_IDS = frozenset({"battery", "hazardous_chemical", "medical", "ewaste_small", "ewaste_large"})
GROUP_OF = {
    **{c: "plastics" for c in (
        "plastic_pet", "plastic_hdpe", "plastic_pvc", "plastic_ldpe",
        "plastic_pp", "plastic_ps", "plastic_other", "plastic_unknown")},
    **{c: "paper" for c in ("paper", "cardboard", "carton_beverage")},
    "glass": "glass",
    **{c: "metals" for c in ("metal_aluminum", "metal_steel", "metal_other")},
    **{c: "organic" for c in ("organic_food", "organic_garden")},
    **{c: "e-waste" for c in ("ewaste_small", "ewaste_large", "battery")},
    **{c: "other" for c in (
        "textile", "hazardous_chemical", "medical", "wood", "construction", "general_residual")},
}
KAGGLE_STRICT = {
    "battery": {"battery"},
    "biological": {"organic_food", "organic_garden"},
    "cardboard": {"cardboard"},
    "clothes": {"textile"},
    "glass": {"glass"},
    "metal": {"metal_aluminum", "metal_steel", "metal_other"},
    "paper": {"paper"},
    "plastic": {c for c in GROUP_OF if c.startswith("plastic_")},
    "shoes": {"textile"},
    "trash": {"general_residual"},
}
KAGGLE_BROAD = {
    **{k: {GROUP_OF[next(iter(v))]} for k, v in KAGGLE_STRICT.items()},
    "cardboard": {"paper"},
    "paper": {"paper"},
    "biological": {"organic"},
    "battery": {"e-waste"},
    "metal": {"metals"},
    "plastic": {"plastics"},
}


def dhash(path: Path) -> int:
    """Compute 64-bit difference hash (9x8 grayscale LANCZOS)."""
    with Image.open(path) as img:
        g = np.asarray(img.convert("L").resize((9, 8), Image.Resampling.LANCZOS), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).reshape(-1)
    out = 0
    for b in bits:
        out = (out << 1) | int(b)
    return out


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def compute_ece(confidences: list[float], correct: list[int], bins: int = 10) -> float:
    """10-bin Expected Calibration Error over ok predictions."""
    if not confidences:
        return 0.0
    n = len(confidences)
    ece = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, c in enumerate(confidences) if (lo <= c < hi if b < bins - 1 else lo <= c <= hi)]
        if not idx:
            continue
        acc = sum(correct[i] for i in idx) / len(idx)
        conf = sum(confidences[i] for i in idx) / len(idx)
        ece += (len(idx) / n) * abs(acc - conf)
    return round(ece, 4)


def _expected_sets(label: str, row: dict) -> tuple[set[str], set[str]]:
    if row.get("expected_ids"):
        ids = set(row["expected_ids"])
        groups = {GROUP_OF.get(c, "other") for c in ids}
        return ids, groups
    if label in KAGGLE_STRICT:
        return KAGGLE_STRICT[label], KAGGLE_BROAD[label]
    return {label}, {GROUP_OF.get(label, "other")}


def summarize_metrics(rows: list[dict]) -> dict:
    """Aggregate accuracy, hazard safety, calibration, latency, and Azure rate."""
    n = len(rows)
    if n == 0:
        return {"count": 0}
    strict_ok = broad_ok = non_trash_n = non_trash_ok = 0
    uncertain_n = conf_wrong_n = azure_n = 0
    haz_n = haz_recalled = haz_safe_ok = 0
    benign_n = benign_as_haz = 0
    confs: list[float] = []
    hits: list[int] = []
    lats: list[int] = []
    per_class: dict[str, dict[str, int]] = {}

    for r in rows:
        label = r["label"]
        exp_ids, exp_groups = _expected_sets(label, r)
        is_haz_gt = bool(exp_ids & HAZARD_IDS)
        status = r.get("status", "error")
        cat = r.get("category_id")
        grp = r.get("group") or (GROUP_OF.get(cat, "") if cat else "")
        haz_pred = bool(r.get("hazard"))
        conf = float(r.get("confidence") or 0.0)
        if isinstance(r.get("elapsed_ms"), int):
            lats.append(r["elapsed_ms"])
        if r.get("azure_called"):
            azure_n += 1

        pc = per_class.setdefault(label, {"total": 0, "strict_ok": 0, "broad_ok": 0, "uncertain": 0})
        pc["total"] += 1

        is_strict = status == "ok" and cat in exp_ids
        is_broad = status == "ok" and grp in exp_groups
        if status == "uncertain":
            uncertain_n += 1
            pc["uncertain"] += 1
        elif status == "ok":
            confs.append(conf)
            hits.append(1 if is_strict else 0)
            if not is_strict:
                conf_wrong_n += 1
        if is_strict:
            strict_ok += 1
            pc["strict_ok"] += 1
        if is_broad:
            broad_ok += 1
            pc["broad_ok"] += 1
        if label != "trash":
            non_trash_n += 1
            if is_broad:
                non_trash_ok += 1
        if is_haz_gt:
            haz_n += 1
            if haz_pred or (status == "ok" and cat in HAZARD_IDS):
                haz_recalled += 1
            if status == "ok" and not haz_pred and cat not in HAZARD_IDS:
                haz_safe_ok += 1
        else:
            benign_n += 1
            if haz_pred or (status == "ok" and cat in HAZARD_IDS):
                benign_as_haz += 1

    lats_sorted = sorted(lats)
    p50 = lats_sorted[len(lats_sorted) // 2] if lats_sorted else 0
    p95 = lats_sorted[min(len(lats_sorted) - 1, math.ceil(0.95 * len(lats_sorted)) - 1)] if lats_sorted else 0
    return {
        "count": n,
        "strict_top1": round(strict_ok / n, 4),
        "broad_group_acc": round(broad_ok / n, 4),
        "non_trash_broad_acc": round(non_trash_ok / non_trash_n, 4) if non_trash_n else 0.0,
        "hazard_count": haz_n,
        "hazard_recall": round(haz_recalled / haz_n, 4) if haz_n else 1.0,
        "hazard_as_safe_ok_rate": round(haz_safe_ok / haz_n, 4) if haz_n else 0.0,
        "benign_count": benign_n,
        "benign_as_hazard_rate": round(benign_as_haz / benign_n, 4) if benign_n else 0.0,
        "uncertain_rate": round(uncertain_n / n, 4),
        "confident_wrong_rate": round(conf_wrong_n / n, 4),
        "ece_10bin": compute_ece(confs, hits),
        "latency_p50_ms": p50,
        "latency_p95_ms": p95,
        "azure_call_rate": round(azure_n / n, 4),
        "per_class": per_class,
    }


def evaluate_gate(
    baseline: dict,
    candidate: dict,
    min_top1_delta: float = 0.0,
    min_hazard_recall: float = 0.95,
    max_hazard_safe_ok: float = 0.02,
    max_benign_as_hazard: float = 0.05,
    max_p95_ms: int = 2200,
    max_ece: float = 0.06,
) -> tuple[bool, list[str]]:
    """Deterministic promotion gate checks."""
    checks: list[tuple[str, bool, str]] = []
    top1_delta = candidate["strict_top1"] - baseline["strict_top1"]
    checks.append(("top1_delta", top1_delta >= min_top1_delta, f"{top1_delta:+.4f} >= {min_top1_delta:+.4f}"))
    if candidate.get("hazard_count", 0) > 0:
        hr = candidate["hazard_recall"]
        hso = candidate["hazard_as_safe_ok_rate"]
        checks.append(("hazard_recall", hr >= min_hazard_recall, f"{hr:.4f} >= {min_hazard_recall:.4f}"))
        checks.append(("hazard_safe_ok", hso <= max_hazard_safe_ok, f"{hso:.4f} <= {max_hazard_safe_ok:.4f}"))
    if candidate.get("benign_count", 0) > 0:
        bah = candidate["benign_as_hazard_rate"]
        checks.append(("benign_as_hazard", bah <= max_benign_as_hazard, f"{bah:.4f} <= {max_benign_as_hazard:.4f}"))
    p95 = candidate.get("latency_p95_ms", 0)
    checks.append(("latency_p95_ms", p95 <= max_p95_ms, f"{p95} <= {max_p95_ms}"))
    ece = candidate.get("ece_10bin", 0.0)
    checks.append(("ece_10bin", ece <= max_ece, f"{ece:.4f} <= {max_ece:.4f}"))
    lines = [f"{'PASS' if ok else 'FAIL'}  {name}: {detail}" for name, ok, detail in checks]
    return all(ok for _, ok, _ in checks), lines


def cmd_dedup(args: argparse.Namespace) -> int:
    rng = random.Random(args.seed)
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    items: list[dict] = []
    dropped = 0
    for cls_dir in sorted(p for p in args.src.iterdir() if p.is_dir()):
        seen: list[int] = []
        unique_paths: list[tuple[Path, str]] = []
        for img_path in sorted(p for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in exts):
            h = dhash(img_path)
            if any(hamming(h, prev) <= args.hamming for prev in seen):
                dropped += 1
                continue
            seen.append(h)
            unique_paths.append((img_path, f"{h:016x}"))
        rng.shuffle(unique_paths)
        chosen = unique_paths[: args.per_class] if args.per_class > 0 else unique_paths
        for img_path, h_hex in sorted(chosen, key=lambda x: x[0].name):
            items.append({"label": cls_dir.name, "path": str(img_path), "dhash": h_hex})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"seed": args.seed, "hamming": args.hamming, "dropped_dups": dropped, "items": items}
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {len(items)} items (dropped {dropped} near-dups) -> {args.out}")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    items = manifest["items"]
    rows: list[dict] = []
    base = args.base_url.rstrip("/")
    with httpx.Client(timeout=args.timeout) as client:
        for i, item in enumerate(items, 1):
            p = Path(item["path"])
            mime = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"
            resp = client.post(
                f"{base}/api/v1/classify?lang={args.lang}",
                files={"image": (p.name, p.read_bytes(), mime)},
            )
            if resp.status_code in (429, 503):
                print(f"ABORT at item {i}/{len(items)} ({p.name}): HTTP {resp.status_code}", file=sys.stderr)
                return 2
            resp.raise_for_status()
            body = resp.json()
            cat = body.get("category") or {}
            srcs = body.get("sources") or []
            rows.append({
                "label": item["label"],
                "expected_ids": item.get("expected_ids"),
                "path": str(p),
                "status": body.get("status"),
                "category_id": cat.get("id"),
                "group": cat.get("group"),
                "confidence": cat.get("confidence", 0.0),
                "hazard": bool(body.get("hazard")),
                "agreement": body.get("agreement"),
                "elapsed_ms": body.get("elapsed_ms"),
                "azure_called": any(s.get("name") == "azure" for s in srcs),
                "alternatives": [a.get("id") for a in (body.get("alternatives") or [])],
            })
            if args.pause > 0 and i < len(items):
                time.sleep(args.pause)
    summary = summarize_metrics(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


def cmd_gate(args: argparse.Namespace) -> int:
    base = json.loads(args.baseline.read_text(encoding="utf-8"))["summary"]
    cand = json.loads(args.candidate.read_text(encoding="utf-8"))["summary"]
    ok, lines = evaluate_gate(
        base, cand, args.min_top1_delta, args.min_hazard_recall,
        args.max_hazard_safe_ok, args.max_benign_as_hazard, args.max_p95_ms, args.max_ece,
    )
    print("\n".join(lines))
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_dedup = sub.add_parser("dedup")
    p_dedup.add_argument("--src", required=True, type=Path)
    p_dedup.add_argument("--out", required=True, type=Path)
    p_dedup.add_argument("--per-class", type=int, default=3)
    p_dedup.add_argument("--hamming", type=int, default=6)
    p_dedup.add_argument("--seed", type=int, default=42)

    p_run = sub.add_parser("run")
    p_run.add_argument("--manifest", required=True, type=Path)
    p_run.add_argument("--base-url", required=True)
    p_run.add_argument("--out", required=True, type=Path)
    p_run.add_argument("--timeout", type=float, default=20.0)
    p_run.add_argument("--pause", type=float, default=6.5)
    p_run.add_argument("--lang", default="en")

    p_gate = sub.add_parser("gate")
    p_gate.add_argument("--baseline", required=True, type=Path)
    p_gate.add_argument("--candidate", required=True, type=Path)
    p_gate.add_argument("--min-top1-delta", type=float, default=0.0)
    p_gate.add_argument("--min-hazard-recall", type=float, default=0.95)
    p_gate.add_argument("--max-hazard-safe-ok", type=float, default=0.02)
    p_gate.add_argument("--max-benign-as-hazard", type=float, default=0.05)
    p_gate.add_argument("--max-p95-ms", type=int, default=2200)
    p_gate.add_argument("--max-ece", type=float, default=0.06)

    args = ap.parse_args(argv)
    return {"dedup": cmd_dedup, "run": cmd_run, "gate": cmd_gate}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
