# File: server/app/gen2_router.py
"""Gen-2 Tier-1 student + Pre-Exit Tier-2 Iraqi kNN routing and hazard guardrails."""
from __future__ import annotations

import time
from dataclasses import dataclass

from app import aggregator, concurrency
from app.aggregator import HAZARD_IDS
from app.meta_stacker import hazard_veto_signal, preserve_vit_hazard

_EXIT_BLOCK_CATS = frozenset({
    "plastic_hdpe", "plastic_unknown", "plastic_pet", "plastic_pp", "plastic_other",
})
_CONTAINER_OCR_CATS = _EXIT_BLOCK_CATS | {"glass"}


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
    """Block Early Exit on chemical-lookalike bottles, >=4% student hazard mass, or kNN conflict."""
    if verdict is None or not getattr(verdict, "can_early_exit", False):
        return False
    if verdict.top_id in _EXIT_BLOCK_CATS:
        return False
    if sum(float(stu_probs.get(h, 0.0)) for h in HAZARD_IDS) >= 0.04:
        return False
    if pre_knn is not None:
        knn_cat = str(pre_knn[0])
        if knn_cat in HAZARD_IDS or knn_cat != verdict.top_id:
            return False
    return True


async def _call_onnx(coro_fn, st, onnx_lock_fn, timeout: float, deadline: float | None):
    """Run one ONNX stage under bounded deadline and optional sequential lock."""
    rem, capped = concurrency.deadline_bound(deadline, timeout)
    try:
        lock = onnx_lock_fn() if st.onnx_sequential else None
        return await concurrency.run_onnx_locked(lock, coro_fn, rem), True
    except TimeoutError:
        if capped:
            raise
        return None, False
    except Exception:
        return None, False


async def run_tier1_and_pre_knn(
    student,
    knn_bank,
    conformal,
    data,
    st,
    onnx_lock_fn,
    timeout: float,
    alt_shown: int = 2,
    deadline: float | None = None,
) -> Tier1Result:
    """Run Tier-1 student, query Pre-Exit kNN index, and evaluate safe Conformal Early Exit."""
    stu_res, stu_subs, stu_probs, stu_emb = None, {}, {}, None
    t_stu = 0
    if student is None or not getattr(student, "ready", False):
        return Tier1Result(stu_res, stu_subs, stu_probs, stu_emb, None, 0, None)

    ts = time.perf_counter()
    use_emb = hasattr(student, "classify_with_emb")
    fn = (lambda: student.classify_with_emb(data)) if use_emb else (lambda: student.classify_full(data))
    out, ok = await _call_onnx(fn, st, onnx_lock_fn, timeout, deadline)
    if ok:
        if use_emb:
            stu_res, stu_subs, stu_probs, stu_emb = out
        else:
            stu_res, stu_subs, stu_probs = out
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


@dataclass
class Tier4Fusion:
    clip_probs: dict[str, float]
    local_probs: dict[str, float]
    knn_match: tuple | None
    sup_probs: dict[str, float] | None
    disagree: bool
    used_stacker: bool
    hazard_veto_id: str | None = None


def fuse_tier4(
    usable: dict[str, dict[str, float]],
    embeddings: dict[str, object],
    t1: Tier1Result,
    student,
    sup_head,
    knn_bank,
    meta_stacker,
    st,
    vit_probs: dict[str, float] | None = None,
) -> Tier4Fusion:
    """Fuse Tier-1 + Tier-4 (+ ViT) voices via MetaStacker or static fallback."""
    zs_clip, zs_local = usable["clip"], usable["local_onnx"]
    e_c, e_l = embeddings.get("clip"), embeddings.get("local_onnx")
    knn_match = (
        knn_bank.query(e_c, e_l)
        if (knn_bank is not None and knn_bank.ready) else None
    )
    active_knn = knn_match if knn_match is not None else t1.pre_knn
    sup_veto = (knn_bank is not None and knn_bank.overrides_sup_head(active_knn)) or (
        bool(t1.stu_probs) and student is not None and student.overrides_sup_head(t1.stu_probs)
    )
    sup_probs: dict[str, float] | None = None
    uc, ul = zs_clip, zs_local
    if sup_head is not None and getattr(sup_head, "ready", False) and not sup_veto:
        sb = sup_head.blend(e_c, e_l, uc, ul, 1.0)
        if sb is not None:
            sup_probs = sb[0]

    def _top(d: dict[str, float] | None) -> str | None:
        return max(d.items(), key=lambda kv: (kv[1], kv[0]))[0] if d else None

    t4_tops = {c for c in (_top(zs_clip), _top(zs_local), _top(vit_probs)) if c}
    vit_haz = max((float((vit_probs or {}).get(h, 0.0)) for h in HAZARD_IDS), default=0.0)
    t4_disagree = len(t4_tops) > 1 or vit_haz >= 0.12

    knn_p = active_knn[1] if active_knn and len(active_knn) >= 2 and isinstance(active_knn[1], dict) else None

    def _finish(c_p: dict[str, float], l_p: dict[str, float], used_s: bool) -> Tier4Fusion:
        veto_id = hazard_veto_signal(
            (t1.stu_probs, zs_clip, zs_local, vit_probs, knn_p, c_p, l_p),
            st.haz_peak_veto, st.haz_sum_veto,
        )
        return Tier4Fusion(
            c_p, l_p, active_knn if used_s else knn_match, sup_probs,
            t4_disagree or bool(veto_id), used_s, veto_id,
        )

    if meta_stacker is not None and getattr(meta_stacker, "ready", False) and t1.stu_probs:
        fused = meta_stacker.fuse(
            t1.stu_probs, zs_clip, zs_local, sup_probs=sup_probs, knn_match=active_knn, vit_probs=vit_probs,
        )
        if fused:
            return _finish(fused, fused, True)

    v_uc, v_ul, vit_guard = preserve_vit_hazard(uc, ul, t1.stu_probs, zs_clip, zs_local, vit_probs)
    if vit_guard:
        return _finish(v_uc, v_ul, False)

    if sup_head is not None and getattr(sup_head, "ready", False) and not sup_veto:
        uc, ul = sup_head.blend(e_c, e_l, uc, ul, st.sup_head_alpha) or (uc, ul)
    if knn_match is not None and knn_bank is not None:
        uc, ul = knn_bank.blend(knn_match, uc, ul, zs_clip, zs_local, st.knn_alpha) or (uc, ul)
    if t1.stu_probs and student is not None:
        uc, ul = student.blend(
            t1.stu_probs, uc, ul, zs_clip, zs_local, st.student_tier4_alpha, has_knn=knn_match is not None,
        ) or (uc, ul)
    return _finish(uc, ul, False)


async def run_vit_tier4(
    vit_t4,
    data,
    st,
    onnx_lock_fn,
    timeout: float,
    deadline: float | None = None,
) -> tuple[object | None, dict[str, dict], dict[str, float], int]:
    """Run optional Tier-4 DINOv3 ViT-Base specialist strictly on non-early-exit requests."""
    if vit_t4 is None or not getattr(vit_t4, "ready", False):
        return None, {}, {}, 0
    t0 = time.perf_counter()
    out, ok = await _call_onnx(lambda: vit_t4.classify_full(data), st, onnx_lock_fn, timeout, deadline)
    t_ms = max(0, int((time.perf_counter() - t0) * 1000))
    if not ok:
        return None, {}, {}, t_ms
    res, subs, probs = out
    if getattr(res, "ok", False) and probs:
        return res, subs or {}, probs, t_ms
    return None, {}, {}, t_ms


def attach_aux_sources(
    results: list,
    timings: dict[str, int],
    sublabels: dict[str, dict],
    stu_res,
    stu_subs: dict,
    stu_probs: dict[str, float],
    t_stu: int,
    student,
    vit_res,
    vit_subs: dict,
    vit_probs: dict[str, float],
    t_vit: int,
    pairs_fn,
) -> None:
    """Attach active student and Tier-4 ViT engines to results[] for UI diagram visibility."""
    if stu_probs and student is not None:
        results.insert(0, ("student", True, pairs_fn(getattr(stu_res, "top", []))))
        timings["student"] = t_stu
        if stu_subs:
            sublabels["student"] = stu_subs
    if vit_probs and vit_res is not None:
        v_top = pairs_fn(getattr(vit_res, "top", [])) or sorted(
            vit_probs.items(), key=lambda kv: (-kv[1], kv[0])
        )[:3]
        results.append(("vit_t4", True, v_top))
        timings["vit_t4"] = t_vit
        if vit_subs:
            sublabels["vit_t4"] = vit_subs


def apply_student_fallback(
    usable: dict[str, dict[str, float]],
    results: list,
    timings: dict[str, int],
    sublabels: dict[str, dict],
    t1: Tier1Result,
    student,
    local_obj,
    pairs_fn,
) -> tuple[list, object]:
    """Use Tier-1 student as `local_onnx` fallback when Tier-4 local source is missing."""
    if t1.stu_probs and student is not None and "local_onnx" not in usable and t1.stu_res is not None:
        usable["local_onnx"] = t1.stu_probs
        results = [r for r in results if r[0] != "local_onnx"]
        results.append(("local_onnx", True, pairs_fn(getattr(t1.stu_res, "top", []))))
        timings["local_onnx"] = t1.t_stu
        if t1.stu_subs:
            sublabels["local_onnx"] = t1.stu_subs
        return results, student
    return results, local_obj


async def apply_wave4_refinement(
    wave4, first, t4_disagree: bool, data, usable: dict[str, dict[str, float]],
    zs_clip: dict[str, float] | None, zs_local: dict[str, float] | None, student,
    knn_match, sup_probs: dict[str, float] | None, stu_probs: dict[str, float],
    vit_probs: dict[str, float], meta_stacker, st, onnx_lock_fn,
    deadline: float | None = None, veto_out: list[str | None] | None = None,
) -> bool:
    """Run conditional Wave-4 crop/OCR (or container OCR-only) and guarded MetaStacker re-fusion."""
    cont_ocr = (
        first is not None and first.status == "ok" and first.agreement == "full"
        and first.category_id in _CONTAINER_OCR_CATS
    )
    need_w4 = first is None or first.status != "ok" or first.agreement != "full" or (
        t4_disagree and first.confidence < 0.72
    )
    if wave4 is None or not (need_w4 or cont_ocr):
        return False
    ocr_out: dict[str, float] = {}
    ok_w4 = await wave4.refine_local(
        data, usable, zs_clip or {}, zs_local or {}, student, knn_match is not None,
        onnx_lock_fn, st.onnx_sequential, st.crop_alpha, st.ocr_alpha,
        ocr_out=ocr_out, deadline=deadline, ocr_only=(not need_w4 and cont_ocr),
    )
    if ocr_out and veto_out is not None and not veto_out[0]:
        veto_out[0] = hazard_veto_signal((ocr_out,), st.haz_peak_veto, st.haz_sum_veto)
        if veto_out[0]:
            ok_w4 = True
    if (ocr_out and meta_stacker is not None and getattr(meta_stacker, "ready", False)
            and zs_clip and zs_local and stu_probs):
        refused = meta_stacker.fuse(
            stu_probs, zs_clip, zs_local, sup_probs=sup_probs,
            knn_match=knn_match, ocr_probs=ocr_out, vit_probs=vit_probs,
        )
        crop_veto = any(
            max(usable["clip"].get(h, 0.0), usable["local_onnx"].get(h, 0.0)) >= 0.25
            and (not refused or refused.get(h, 0.0) < 0.25)
            for h in HAZARD_IDS
        )
        if refused and not crop_veto:
            usable["clip"] = usable["local_onnx"] = refused
            ok_w4 = True
    return ok_w4


async def resolve_tier4_stage(
    vit_t4, usable: dict[str, dict[str, float]], embeddings: dict[str, object],
    t1: Tier1Result, results: list, timings: dict[str, int], sublabels: dict[str, dict],
    data, student, sup_head, knn_bank, meta_stacker, st, onnx_lock_fn,
    timeout: float, local_obj, pairs_fn, deadline: float | None = None,
) -> tuple[list, object, dict | None, dict | None, object, dict | None, dict[str, float], bool, str | None]:
    """Run Tier-4 ViT + fusion/MetaStacker or fallback to student `local_onnx` scores."""
    zs_clip, zs_local = usable.get("clip"), usable.get("local_onnx")
    if zs_clip and zs_local:
        vit_res, vit_subs, vit_probs, t_vit = await run_vit_tier4(
            vit_t4, data, st, onnx_lock_fn, timeout, deadline=deadline,
        )
        fused = fuse_tier4(
            usable, embeddings, t1, student, sup_head, knn_bank, meta_stacker, st, vit_probs,
        )
        usable["clip"], usable["local_onnx"] = fused.clip_probs, fused.local_probs
        attach_aux_sources(
            results, timings, sublabels, t1.stu_res, t1.stu_subs, t1.stu_probs, t1.t_stu,
            student, vit_res, vit_subs, vit_probs, t_vit, pairs_fn,
        )
        return (
            results, local_obj, zs_clip, zs_local, fused.knn_match, fused.sup_probs,
            vit_probs, fused.disagree, fused.hazard_veto_id,
        )
    results, local_obj = apply_student_fallback(
        usable, results, timings, sublabels, t1, student, local_obj, pairs_fn)
    knn_p = t1.pre_knn[1] if isinstance(t1.pre_knn, tuple) and len(t1.pre_knn) > 1 else None
    voices = (t1.stu_probs, zs_clip, zs_local, knn_p if isinstance(knn_p, dict) else None)
    fb_veto = hazard_veto_signal(voices, st.haz_peak_veto, st.haz_sum_veto)
    return results, local_obj, zs_clip, zs_local, None, None, {}, False, fb_veto


