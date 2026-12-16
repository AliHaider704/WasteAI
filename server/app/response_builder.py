# File: server/app/response_builder.py
"""Response assembly, label scoring, evidence strength, and diagram reasons."""
from __future__ import annotations

import time

from app import aggregator, mapper, mapper_v2, policy, weighting

ALT_SHOWN = 2
REASON_MIN = aggregator.ALT_MIN


def get_field(obj, key, default=None):
    """Read a dict key or object attribute safely."""
    return obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)


def pairs(top) -> list[tuple[str, float]]:
    """Normalize top-k source entries into (label, score) tuples."""
    out = []
    for t in top or []:
        if isinstance(t, tuple | list):
            out.append((str(t[0]), float(t[1])))
        else:
            out.append((str(get_field(t, "label", "")), float(get_field(t, "score", 0.0))))
    return out


def clip_items(p) -> list[dict]:
    """Zero-shot sources answer with category ids directly: identity mapping."""
    return [{"label": lb, "score": round(sc, 4), "mapped": True, "cat": lb} for lb, sc in p[:3]]


def is_identity_source(name: str, local_obj) -> bool:
    """Return True when source labels are already canonical WasteAI category IDs."""
    if name in ("clip", "student", "vit_t4"):
        return True
    if name == "local_onnx" and local_obj is not None:
        return local_obj.__class__.__name__ in ("VisionClip", "VisionStudent") or bool(
            getattr(local_obj, "identity_labels", False)
        )
    return False


def source_items(results, timings: dict, local_obj=None) -> list[dict]:
    """Build contract `sources[]` entries preserving per-source timings and mappings."""
    return [
        {
            "name": n,
            "ok": ok,
            "top": clip_items(p) if is_identity_source(n, local_obj) else mapper_v2.mark_items(p),
            "elapsed_ms": timings.get(n),
        }
        for n, ok, p in results
    ]


def strengths(results, usable, local_obj=None) -> dict[str, float] | None:
    """Evidence strength per source for reliability weighting and policy v2."""
    if weighting.mode() != "reliability" and not policy.enabled():
        return None
    out = {}
    for n, ok, p in results:
        if ok and n in usable:
            if is_identity_source(n, local_obj):
                out[n] = max((sc for _, sc in p), default=0.0)
            else:
                out[n] = mapper_v2.map_labels_v2(p).strength()
    return out


def score(label_pairs, name: str = "", local_obj=None) -> dict[str, float]:
    """Per-source category scores: v2 keeps evidence strength, v1 uses legacy mapping."""
    if is_identity_source(name, local_obj):
        return {lb: sc for lb, sc in label_pairs}
    if mapper_v2.v2_enabled():
        return mapper_v2.map_labels_v2(label_pairs).shares()
    return mapper.map_labels(label_pairs)


def hazard_warning(cats: dict) -> list[str]:
    """Generic hazard note taken from content files (never hard-coded)."""
    ref = cats.get("hazardous_chemical", {}).get("warnings", [])
    return ref[-1:]


def build_reasons(d, is_ok: bool, results, sublabels: dict, lang: str, local_obj=None) -> list[str]:
    """Build filtered diagram reasons (>= REASON_MIN, max ALT_SHOWN per source)."""
    reason: list[str] = []
    targets = [d.category_id] if (is_ok and d.category_id) else []
    if d.fallback:
        targets = [c for c, _ in d.alternatives]
    elif not targets:
        targets = ([d.hazard_id] if d.hazard_id else []) + [
            c for c, _ in d.alternatives[:ALT_SHOWN] if c != d.hazard_id
        ]
    lkey = "ar" if lang == "ar" else "en"

    def _lbl(src_name: str, cat: str) -> str:
        sub = (sublabels.get(src_name) or {}).get(cat)
        return sub.get(lkey) if isinstance(sub, dict) and sub.get(lkey) else cat

    for name, ok, src_pairs in results:
        if not ok or not src_pairs:
            continue
        kept = sorted(
            ((lb, sc) for lb, sc in src_pairs if sc >= REASON_MIN),
            key=lambda x: x[1], reverse=True,
        )
        if not kept:
            continue
        src_reasons: list[str] = []
        if is_identity_source(name, local_obj):
            kept_ids = {lb for lb, _ in kept}
            src_reasons = [f"{name}:{_lbl(name, t)}>{t}" for t in targets if t in kept_ids]
            if not src_reasons:
                top_lb = kept[0][0]
                src_reasons.append(f"{name}:{_lbl(name, top_lb)}>{top_lb}")
        else:
            for t in targets:
                src_reasons.extend(f"{name}:{lb}>{t}" for lb in mapper.matching_labels(kept, t))
                if len(src_reasons) >= ALT_SHOWN:
                    break
            if not src_reasons:
                mapped = mapper.map_labels(kept)
                top_c = max(mapped, key=mapped.get) if mapped else None
                if top_c:
                    lbs = mapper.matching_labels(kept, top_c)[:1]
                    src_reasons.extend(f"{name}:{lb}>{top_c}" for lb in lbs)
        reason.extend(src_reasons[:ALT_SHOWN])
    return reason + (["group_fallback"] if d.fallback else [])


def build_response(d, results, timings: dict, sublabels: dict, cats: dict,
                   lang: str, request_id: str, t0: float, local_obj, ev=None) -> dict:
    """Serialize Decision and per-source telemetry into the /classify v1 contract."""
    is_ok = d.status == "ok"
    reason = build_reasons(d, is_ok, results, sublabels, lang, local_obj)
    guide_id = d.category_id if is_ok else d.hazard_id
    guidance = None
    if guide_id:
        g = cats.get(guide_id, {})
        warnings = list(g.get("warnings", []))
        if d.hazard_id and not warnings:
            warnings = hazard_warning(cats)
        guidance = {"bin": g.get("bin", "special"), "summary": g.get("summary", ""),
                    "steps": g.get("steps", []), "warnings": warnings}
    category = None
    if is_ok:
        category = {
            "id": d.category_id,
            "name": cats.get(d.category_id, {}).get("name", d.category_id),
            "group": cats.get(d.category_id, {}).get("group", ""),
            "confidence": round(d.confidence, 2),
        }
    out = {
        "request_id": request_id,
        "status": "ok" if is_ok else "uncertain",
        "category": category,
        "alternatives": [
            {"id": c, "name": cats.get(c, {}).get("name", c), "confidence": round(v, 2)}
            for c, v in d.alternatives[:ALT_SHOWN]
        ],
        "agreement": d.agreement,
        "hazard": d.hazard,
        "guidance": guidance,
        "reason": reason,
        "sources": source_items(results, timings, local_obj),
        "elapsed_ms": int((time.perf_counter() - t0) * 1000),
    }
    if ev:
        out["evidence"] = ev
    return out


def decide_if_usable(
    usable: dict, results: list, local_obj=None,
    raw_disagree: bool = False, hazard_veto_id: str | None = None,
):
    """Run aggregator decision when at least one usable category distribution exists."""
    return (
        aggregator.decide(
            usable, strengths(results, usable, local_obj),
            raw_disagree=raw_disagree, hazard_veto_id=hazard_veto_id,
        )
        if usable else None
    )


def finalize_decision(usable: dict, results: list, timings: dict, sublabels: dict,
                      cats: dict, lang: str, request_id: str, t0: float, local_obj,
                      raw_disagree: bool = False, hazard_veto_id: str | None = None) -> dict:
    """Compute final aggregator decision + label evidence and return contract response."""
    if not usable:
        return {
            "request_id": request_id, "status": "uncertain", "category": None,
            "alternatives": [], "agreement": "none", "hazard": False, "guidance": None,
            "sources": source_items(results, timings, local_obj),
            "elapsed_ms": int((time.perf_counter() - t0) * 1000),
        }
    d = aggregator.decide(
        usable, strengths(results, usable, local_obj),
        raw_disagree=raw_disagree, hazard_veto_id=hazard_veto_id,
    )
    winner = d.category_id or (d.alternatives[0][0] if d.alternatives else None)
    masses = {
        n: mapper_v2.map_labels_v2(p) for n, ok, p in results
        if ok and n in usable and not is_identity_source(n, local_obj)
    }
    ev = mapper_v2.evidence(masses, aggregator.weights(), winner) if masses else None
    return build_response(d, results, timings, sublabels, cats, lang, request_id, t0, local_obj, ev)
