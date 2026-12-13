# File: server/app/hierarchy.py
"""Wave 1A: 2-stage hierarchical probabilities with isolated hazard guard."""
from __future__ import annotations

ROUTING_GROUP_OF: dict[str, str] = {
    **{c: "plastics" for c in (
        "plastic_pet", "plastic_hdpe", "plastic_pvc", "plastic_ldpe",
        "plastic_pp", "plastic_ps", "plastic_other", "plastic_unknown")},
    **{c: "paper" for c in ("paper", "cardboard", "carton_beverage")},
    "glass": "glass",
    **{c: "metals" for c in ("metal_aluminum", "metal_steel", "metal_other")},
    **{c: "organic" for c in ("organic_food", "organic_garden")},
    **{c: "hazard_ewaste" for c in ("ewaste_small", "ewaste_large", "battery")},
    "medical": "hazard_medical",
    "hazardous_chemical": "hazard_chemical",
    **{c: "other_benign" for c in ("textile", "wood", "construction", "general_residual")},
}

SAFE_MULTI_GROUPS = frozenset({"plastics", "paper", "metals", "organic"})
MAX_HAZARD_GUARD = 0.75
COND_MIN = 0.55


def group_probs(combined: dict[str, float]) -> dict[str, float]:
    """Sum combined category scores per routing group (isolating hazards from other_benign)."""
    out: dict[str, float] = {}
    for cid, val in combined.items():
        grp = ROUTING_GROUP_OF.get(cid, "other_benign")
        out[grp] = out.get(grp, 0.0) + val
    return out


def conditional_prob(combined: dict[str, float], cat_id: str) -> float:
    """Return P(cat_id | group) inside its routing group."""
    grp = ROUTING_GROUP_OF.get(cat_id, "other_benign")
    g_mass = sum(v for c, v in combined.items() if ROUTING_GROUP_OF.get(c, "other_benign") == grp)
    return combined.get(cat_id, 0.0) / g_mass if g_mass > 0.0 else 0.0


def isolated_hazards(
    scores: dict[str, dict[str, float]],
    strengths: dict[str, float] | None,
    hazard_ids: frozenset[str],
    threshold: float = MAX_HAZARD_GUARD,
) -> list[str]:
    """Detect strong single-source hazard signals outside Stage-1 dilution/gating."""
    pairs = sorted(
        (
            (c, s * (strengths.get(src, 1.0) if strengths else 1.0))
            for src, src_scores in scores.items()
            for c, s in src_scores.items()
            if c in hazard_ids and s * (strengths.get(src, 1.0) if strengths else 1.0) >= threshold
        ),
        key=lambda kv: (-kv[1], kv[0]),
    )
    out: list[str] = []
    for cid, _ in pairs:
        if cid not in out:
            out.append(cid)
    return out


def hierarchical_ok(
    combined: dict[str, float],
    top_id: str,
    agreement: str,
    safe_agreement: bool,
    group_min: float,
    cond_min: float = COND_MIN,
) -> bool:
    """Promote safe multi-class categories when Stage-1 group and Stage-2 conditional clear thresholds."""
    if not safe_agreement or agreement not in ("full", "partial"):
        return False
    grp = ROUTING_GROUP_OF.get(top_id, "other_benign")
    if grp not in SAFE_MULTI_GROUPS:
        return False
    g_mass = group_probs(combined).get(grp, 0.0)
    if g_mass < group_min:
        return False
    return conditional_prob(combined, top_id) >= cond_min


def hierarchical_group_fallback(
    combined: dict[str, float],
    ranked: list[tuple[str, float]],
    agreement: str,
    hazard_ids: frozenset[str],
    group_default: dict[str, str],
    group_min: float,
    fallback_cap: float,
) -> tuple[str, float] | None:
    """Fallback to safe group default on intra-group split when full group mass meets group_min."""
    if agreement == "none" or len(ranked) < 2:
        return None
    if any(cid in hazard_ids for cid, _ in ranked[:2]):
        return None
    grp = ROUTING_GROUP_OF.get(ranked[0][0], "other_benign")
    if grp not in group_default or ROUTING_GROUP_OF.get(ranked[1][0], "other_benign") != grp:
        return None
    g_mass = group_probs(combined).get(grp, 0.0)
    if g_mass < group_min:
        return None
    return group_default[grp], min(g_mass, fallback_cap)
