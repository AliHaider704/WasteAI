# File: server/app/gen2_router.py
"""Gen-2 Tier-1 student + Pre-Exit Tier-2 Iraqi kNN routing and hazard guardrails."""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass

from app import aggregator
from app.aggregator import HAZARD_IDS
from app.sources.vision_head import OOD_HAZARD_MIN


@dataclass
class Tier1Result:
    stu_res: object
    stu_subs: dict
    stu_probs: dict[str, float]
    stu_emb: object
    pre_knn: tuple | None
    t_stu: int
    early_decision: aggregator.Decision | None


def should_early_exit(verdict, stu_probs: dict[str, float], pre_knn: tuple | None) -> bool:
    """Block Early Exit if Pre-Exit Iraqi/local kNN indicates a hazard or disagrees."""
    if verdict is None or not getattr(verdict, "can_early_exit", False):
        return False
    if any(float(stu_probs.get(h, 0.0)) >= OOD_HAZARD_MIN for h in HAZARD_IDS):
        return False
    if pre_knn is not None:
        knn_cat = str(pre_knn[0])
        if knn_cat in HAZARD_IDS or knn_cat != verdict.top_id:
            return False
    return True


async def run_tier1_and_pre_knn(
    student,
    knn_bank,
    conformal,
    data,
    st,
    onnx_lock_fn,
    timeout: float,
    alt_shown: int = 2,
) -> Tier1Result:
    """Run Tier-1 student, query Pre-Exit kNN index, and evaluate safe Conformal Early Exit."""
    stu_res, stu_subs, stu_probs, stu_emb = None, {}, {}, None
    t_stu = 0
    if student is None or not getattr(student, "ready", False):
        return Tier1Result(stu_res, stu_subs, stu_probs, stu_emb, None, 0, None)

    ts = time.perf_counter()
    use_emb = hasattr(student, "classify_with_emb")
    try:
        coro = student.classify_with_emb(data) if use_emb else student.classify_full(data)
        if st.onnx_sequential:
            async with onnx_lock_fn():
                out = await asyncio.wait_for(coro, timeout)
        else:
            out = await asyncio.wait_for(coro, timeout)
        if use_emb:
            stu_res, stu_subs, stu_probs, stu_emb = out
        else:
            stu_res, stu_subs, stu_probs = out
    except Exception:
        stu_res, stu_subs, stu_probs, stu_emb = None, {}, {}, None
    t_stu = max(0, int((time.perf_counter() - ts) * 1000))

    pre_knn = None
    if (
        getattr(stu_res, "ok", False)
        and knn_bank is not None
        and getattr(knn_bank, "ready_student", False)
        and stu_emb is not None
    ):
        pre_knn = knn_bank.query_student(stu_emb)

    early_decision = None
    if (
        getattr(stu_res, "ok", False)
        and stu_probs
        and st.conformal_v1
        and st.early_exit_enabled
        and conformal is not None
        and conformal.ready
    ):
        v = conformal.evaluate(stu_probs)
        if should_early_exit(v, stu_probs, pre_knn):
            ranked = sorted(stu_probs.items(), key=lambda kv: (-kv[1], kv[0]))
            alts = [
                (c, round(p, 4)) for c, p in ranked[1:] if p >= aggregator.ALT_MIN
            ][:alt_shown]
            early_decision = aggregator.Decision(
                "ok", v.top_id, round(v.top_prob, 4), alts, "single_source", False, None
            )

    return Tier1Result(stu_res, stu_subs, stu_probs, stu_emb, pre_knn, t_stu, early_decision)
