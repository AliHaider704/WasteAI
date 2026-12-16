# File: server/app/aggregator.py
"""Combine per-source category scores into one decision (TECH-SPEC section 5)."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from . import hierarchy, policy, weighting

# Baseline weights (D-031). Runtime values come from env W_LOCAL, W_AZURE,
# W_RECICLAPI via weights(). Defaults stay local-heavy until the A23/A24
# field report shows a cloud-heavy setting (e.g. W_AZURE=0.6, W_LOCAL=0.4) is not
# worse. Rollback: unset the env vars (or set 0.4 / 0.6) and restart the service.
WEIGHTS = {"local_onnx": 0.6, "azure": 0.4, "reciclapi": 0.2, "clip": 0.3}
# Baseline values (A5/A7a, before A14): TEMPERATURE 1.0, OK_MIN 0.65,
# SINGLE_OK_MIN 0.80, HAZARD_MIN 0.35. Change only from field data
# (scripts/fit_temperature.py) and record before/after in DECISIONS.
TEMPERATURE = 1.0  # >1 softens the combined scores, <1 sharpens; 1.0 = off
OK_MIN = 0.65
OK_FULL_MIN = 0.52
OK_PARTIAL_MIN = 0.55
SINGLE_OK_MIN = 0.80
HAZARD_MIN = 0.35
SINGLE_HAZARD_MIN = 0.85
ALT_MIN = 0.05
GROUP_MIN = 0.65  # top-two combined score needed for a group fallback
FALLBACK_CAP = 0.79  # keeps the UI confidence word at "Medium" (High >= 0.80)

# Group fallback targets. Groups missing here (glass, e-waste, other) never fall back.
GROUP_DEFAULT = {
    "plastics": "plastic_unknown",
    "paper": "paper",
    "metals": "metal_other",
    "organic": "organic_food",
}

HAZARD_IDS = frozenset(
    {"battery", "hazardous_chemical", "medical", "ewaste_small", "ewaste_large"}
)

GROUP_OF: dict[str, str] = {
    **{c: "plastics" for c in (
        "plastic_pet", "plastic_hdpe", "plastic_pvc", "plastic_ldpe",
        "plastic_pp", "plastic_ps", "plastic_other", "plastic_unknown")},
    **{c: "paper" for c in ("paper", "cardboard", "carton_beverage")},
    "glass": "glass",
    **{c: "metals" for c in ("metal_aluminum", "metal_steel", "metal_other")},
    **{c: "organic" for c in ("organic_food", "organic_garden")},
    **{c: "e-waste" for c in ("ewaste_small", "ewaste_large", "battery")},
    **{c: "other" for c in (
        "textile", "hazardous_chemical", "medical", "wood",
        "construction", "general_residual")},
}


@dataclass(frozen=True)
class Decision:
    status: str  # "ok" | "uncertain"
    category_id: str | None
    confidence: float
    alternatives: list[tuple[str, float]]
    agreement: str  # full | partial | none | single_source
    hazard: bool
    hazard_id: str | None
    fallback: bool = False  # True when the answer is a group default


def _top_id(scores: dict[str, float]) -> str:
    return max(scores.items(), key=lambda kv: (kv[1], kv[0]))[0]


def weights() -> dict[str, float]:
    """Source weights: config (env) overrides the baseline table."""
    from .config import get_settings

    st = get_settings()
    w = {
        "local_onnx": st.w_local,
        "azure": st.w_azure,
        "reciclapi": st.w_reciclapi,
        "clip": st.w_clip,
    }
    return {k: v for k, v in w.items()}


def combine(scores: dict[str, dict[str, float]],
            strengths: dict[str, float] | None = None) -> dict[str, float]:
    """Weighted mean over the sources that answered (weights renormalized, see weighting.py)."""
    wt = weighting.source_weights(scores, weights(), strengths, GROUP_OF)
    total = sum(wt.values())
    out: dict[str, float] = {}
    for name, cats in scores.items():
        w = wt[name] / total
        for cat, val in cats.items():
            out[cat] = out.get(cat, 0.0) + w * val
    return out


def calibrate(scores: dict[str, float], temperature: float | None = None) -> dict[str, float]:
    """Temperature scaling on combined scores: p^(1/T), renormalized. T=1 is identity."""
    t = TEMPERATURE if temperature is None else temperature
    if t <= 0:
        raise ValueError("temperature must be positive")
    if t == 1.0 or not scores:
        return dict(scores)
    powered = {c: max(v, 1e-12) ** (1.0 / t) for c, v in scores.items()}
    total = sum(powered.values())
    return {c: v / total for c, v in powered.items()}


def group_fallback(ranked: list[tuple[str, float]]) -> tuple[str, float] | None:
    """Group default when the top two share a safe group; never for hazard ids."""
    if len(ranked) < 2:
        return None
    (a, sa), (b, sb) = ranked[0], ranked[1]
    if a in HAZARD_IDS or b in HAZARD_IDS:
        return None
    group = GROUP_OF.get(a)
    if group is None or group != GROUP_OF.get(b) or group not in GROUP_DEFAULT:
        return None
    total = sa + sb
    if total < GROUP_MIN:
        return None
    return GROUP_DEFAULT[group], min(total, FALLBACK_CAP)


def agreement_of(scores: dict[str, dict[str, float]]) -> str:
    if len(scores) < 2:
        return "single_source"
    tops = [_top_id(s) for s in scores.values()]
    if len(set(tops)) == 1:
        return "full"
    if len({GROUP_OF.get(t, "other") for t in tops}) == 1:
        return "partial"
    _, maj_n = Counter(tops).most_common(1)[0]
    if 2 * maj_n > len(tops):
        return "partial"
    return "none"


def decide(scores: dict[str, dict[str, float]],
           strengths: dict[str, float] | None = None,
           raw_disagree: bool = False,
           hazard_veto_id: str | None = None) -> Decision:
    """scores: {source_name: {category_id: score}} for sources that returned ok.

    strengths (optional, A37): {source: evidence strength 0..1}, used only by WEIGHT_MODE=reliability.
    """
    scores = {k: v for k, v in scores.items() if v}
    if not scores:
        raise ValueError("no source scores")
    from .config import get_settings

    st = get_settings()
    scores = weighting.cloud_override(scores, strengths)
    raw_comb = combine(scores, strengths)
    raw_top = _top_id(raw_comb)
    apply_dis = raw_disagree and (raw_top not in HAZARD_IDS)
    cal_t = st.disagree_temperature if apply_dis else (
        st.agg_temperature if st.agg_temperature != 1.0 else TEMPERATURE
    )
    combined = calibrate(raw_comb, cal_t)
    ranked = sorted(combined.items(), key=lambda kv: (-kv[1], kv[0]))
    top_id, top_score = ranked[0]
    agreement = agreement_of(scores)
    pol = policy.params(OK_MIN, SINGLE_OK_MIN) if policy.enabled() else None
    ok_min, single_min = (pol.ok_min, pol.single_ok_min) if pol else (OK_MIN, SINGLE_OK_MIN)
    hazards = [(c, s) for c, s in ranked if c in HAZARD_IDS and s >= HAZARD_MIN]
    single_pairs = sorted(
        (
            (c, s * (strengths.get(src, 1.0) if strengths else 1.0))
            for src, src_scores in scores.items()
            for c, s in src_scores.items()
            if c in HAZARD_IDS and s * (strengths.get(src, 1.0) if strengths else 1.0) >= SINGLE_HAZARD_MIN
        ),
        key=lambda kv: (-kv[1], kv[0]),
    )
    single_hazards = [c for c, _ in single_pairs]
    use_hier = st.hierarchical_v1
    if use_hier:
        for cid in hierarchy.isolated_hazards(scores, strengths, HAZARD_IDS):
            if cid not in single_hazards:
                single_hazards.append(cid)
    hazard_id = hazards[0][0] if hazards else (single_hazards[0] if single_hazards else hazard_veto_id)
    dissent_hazard = next((c for c in single_hazards if c != top_id), None)
    safe_agreement = (hazard_id is None or hazard_id == top_id) and dissent_hazard is None
    if agreement == "partial" and len(scores) >= 3:
        tops = [_top_id(s) for s in scores.values()]
        same_group = len({GROUP_OF.get(t, "other") for t in tops}) == 1
        if not same_group and tops.count(top_id) * 2 <= len(tops):
            agreement = "none"
    if agreement == "full":
        base_need = st.ok_partial_min if apply_dis else st.ok_full_min
        need = base_need if (safe_agreement and not pol) else ok_min
        ok = top_score >= need
    elif agreement == "partial":
        need = st.ok_partial_min if (safe_agreement and not pol) else ok_min
        maj_ok = False
        if len(scores) >= 3 and safe_agreement and not pol:
            maj_srcs = [src for src, s in scores.items() if _top_id(s) == top_id]
            if 2 * len(maj_srcs) > len(scores):
                ws = weights()
                maj_w = sum(ws.get(s, 0.0) for s in maj_srcs)
                if maj_w > 0:
                    maj_score = sum(
                        ws.get(s, 0.0) * scores[s].get(top_id, 0.0) for s in maj_srcs
                    ) / maj_w
                    maj_ok = maj_score >= OK_MIN and top_score >= 0.45
        ok = (top_score >= need) or maj_ok
    elif agreement == "single_source":
        ok = top_score >= single_min
    else:
        ok = False
    ok = ok and safe_agreement
    if use_hier and not ok and safe_agreement and not pol:
        ok = hierarchy.hierarchical_ok(combined, top_id, agreement, safe_agreement, GROUP_MIN)
    if pol and not ok and not hazard_id and dissent_hazard is None:  # A41: strong cloud, weak local
        cloud_cat = policy.cloud_ok(scores, strengths, pol.s_cloud, HAZARD_IDS, GROUP_OF)
        if cloud_cat:
            ok, top_id, top_score = True, cloud_cat, combined.get(cloud_cat, 0.0)
    if ok or hazard_id:
        fb = None
    elif use_hier:
        fb = hierarchy.hierarchical_group_fallback(
            combined, ranked, agreement, HAZARD_IDS, GROUP_DEFAULT, GROUP_MIN, FALLBACK_CAP
        )
    else:
        fb = group_fallback(ranked)
    if fb:
        default_id, conf = fb
        alts = [r for r in ranked[:2] if r[0] != default_id]
        return Decision(
            status="ok",
            category_id=default_id,
            confidence=round(conf, 4),
            alternatives=[(c, round(v, 4)) for c, v in alts],
            agreement=agreement,
            hazard=False,
            hazard_id=None,
            fallback=True,
        )
    if ok:
        alts = [r for r in ranked[1:] if r[1] >= ALT_MIN][:2]
    else:
        alts = ranked[:2]
        if hazard_id and hazard_id not in [a[0] for a in alts]:
            alts = [alts[0], (hazard_id, combined.get(hazard_id, 0.0))]
    return Decision(
        status="ok" if ok else "uncertain",
        category_id=top_id if ok else None,
        confidence=round(top_score, 4),
        alternatives=[(c, round(s, 4)) for c, s in alts],
        agreement=agreement,
        hazard=hazard_id is not None,
        hazard_id=hazard_id,
    )
