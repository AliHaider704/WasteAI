# File: server/app/orchestrator.py
"""Pipeline coordinator routing Tier-1 student, Tier-4 local/cloud sources, Wave-4, and fusion."""
from __future__ import annotations

import asyncio
import importlib
import logging
import time
from weakref import WeakKeyDictionary

from app import catalog, gen2_router, response_builder, source_runner
from app.config import get_settings
from app.sources.vision_azure import VisionAzure
from app.sources.vision_reciclapi import VisionReciclAPI

LOG = logging.getLogger("wasteai.health")
TIMEOUT = 15.0
ALT_SHOWN = response_builder.ALT_SHOWN
_ONNX_LOCKS: WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock] = WeakKeyDictionary()
_pairs = response_builder.pairs
_score = response_builder.score
_source_items = response_builder.source_items


def _onnx_lock() -> asyncio.Lock:
    """Process-wide per-loop lock capping concurrent local ONNX execution to 1 request."""
    loop = asyncio.get_running_loop()
    lock = _ONNX_LOCKS.get(loop)
    if lock is None:
        lock = asyncio.Lock()
        _ONNX_LOCKS[loop] = lock
    return lock


class AllSourcesFailed(Exception):
    pass


class Orchestrator:
    def __init__(self, local, azure: VisionAzure, recicl: VisionReciclAPI,
                 clip=None, sup_head=None, knn_bank=None,
                 student=None, conformal=None, wave4=None, meta_stacker=None,
                 vit_t4=None) -> None:
        self.local, self.azure, self.recicl = local, azure, recicl
        self.sup_head, self.knn_bank = sup_head, knn_bank
        self.student, self.conformal = student, conformal
        self.wave4, self.meta_stacker, self.vit_t4 = wave4, meta_stacker, vit_t4
        self.sources = []
        if local is not None:
            self.sources.append(("local_onnx", local))
        if azure.enabled:
            self.sources.append(("azure", azure))
        if recicl.enabled:
            self.sources.append(("reciclapi", recicl))
        self.clip = clip
        if clip is not None and clip.enabled:
            self.sources.append(("clip", clip))

    def local_status(self) -> str:
        if self.local is None:
            return "down"
        return getattr(self.local, "health", {}).get("status", "up")

    async def startup_selftests(self) -> dict:
        """Run at startup: real local + student + vit_t4 + clip + wave4 checks; logs status."""
        for src in (self.student, self.vit_t4, self.local, self.clip):
            if src is not None and hasattr(src, "selftest"):
                await asyncio.to_thread(src.selftest)
        if self.wave4 is not None and hasattr(self.wave4, "selftests"):
            await self.wave4.selftests()
        LOG.info("source_status", extra={"event": "source_status", "source_status": self.statuses()})
        return self.statuses()

    async def deep(self) -> dict:
        """Real check of local and Azure (Azure cached 1 h by VisionAzure.deep_check)."""
        local = (
            await asyncio.to_thread(self.local.selftest)
            if self.local is not None and hasattr(self.local, "selftest")
            else {"status": self.local_status(), "reason": "no_selftest"}
        )
        out = {"local_onnx": local, "azure": await self.azure.deep_check()}
        for k, src in (("clip", self.clip), ("student", self.student), ("vit_t4", self.vit_t4)):
            if src is not None and hasattr(src, "selftest"):
                out[k] = await asyncio.to_thread(src.selftest)
        if self.wave4 is not None and hasattr(self.wave4, "selftests"):
            if (w4 := await self.wave4.selftests()):
                out["wave4"] = w4
        return out

    def statuses(self) -> dict:
        out = {
            "local_onnx": self.local_status(),
            "azure": self.azure.status(),
            "reciclapi": "up" if self.recicl.enabled else "disabled",
        }
        if self.clip is not None:
            out["clip"] = getattr(self.clip, "health", {}).get("status", "down")
        return out

    def _build_reasons(self, d, is_ok: bool, results, sublabels: dict, lang: str,
                       local_obj=None) -> list[str]:
        loc = getattr(self, "local", None) if local_obj is None else local_obj
        return response_builder.build_reasons(d, is_ok, results, sublabels, lang, loc)

    async def run(self, data, lang: str, request_id: str, deadline: float | None = None) -> dict:
        st, t0, timings, sublabels, embeddings = get_settings(), time.perf_counter(), {}, {}, {}
        local_obj, cats = getattr(self, "local", None), catalog.by_id(lang)
        student, vit_t4 = getattr(self, "student", None), getattr(self, "vit_t4", None)
        knn_bank, sup_head = getattr(self, "knn_bank", None), getattr(self, "sup_head", None)
        conformal, wave4 = getattr(self, "conformal", None), getattr(self, "wave4", None)
        meta_stacker = getattr(self, "meta_stacker", None)
        t1 = await gen2_router.run_tier1_and_pre_knn(
            student, knn_bank, conformal, data, st, _onnx_lock, TIMEOUT, ALT_SHOWN, deadline=deadline,
        )
        if t1.early_decision is not None:
            ex_res = [("student", True, _pairs(response_builder.get_field(t1.stu_res, "top", [])))]
            return response_builder.build_response(
                t1.early_decision, ex_res, {"student": t1.t_stu},
                {"student": t1.stu_subs}, cats, lang, request_id, t0, student,
            )
        has_local = any(n in ("local_onnx", "clip") for n, _ in self.sources) or bool(t1.stu_probs)
        cascade_az = bool(st.azure_cascade_only) and has_local
        stage1 = [(n, s) for n, s in self.sources if not (cascade_az and n == "azure")]
        deferred_az = next((s for n, s in self.sources if cascade_az and n == "azure"), None)
        results = await source_runner.run_stage1(
            stage1, data, timings, sublabels, embeddings, st.onnx_sequential, _onnx_lock, TIMEOUT, deadline,
        )
        usable = {n: s for n, ok, p in results if ok and (s := _score(p, n, local_obj))}
        (
            results, local_obj, zs_clip, zs_local, knn_match, sup_probs, vit_probs, t4_dis, veto_id,
        ) = await gen2_router.resolve_tier4_stage(
            vit_t4, usable, embeddings, t1, results, timings, sublabels, data, student,
            sup_head, knn_bank, meta_stacker, st, _onnx_lock, TIMEOUT, local_obj, _pairs, deadline,
        )
        veto_ref = [veto_id]
        first = response_builder.decide_if_usable(usable, results, local_obj, t4_dis, veto_ref[0])
        if await gen2_router.apply_wave4_refinement(
            wave4, first, t4_dis, data, usable, zs_clip, zs_local, student, knn_match,
            sup_probs, t1.stu_probs, vit_probs, meta_stacker, st, _onnx_lock, deadline, veto_ref,
        ):
            first = response_builder.decide_if_usable(usable, results, local_obj, t4_dis, veto_ref[0])
        if await source_runner.run_deferred_azure(
            deferred_az, first, data, timings, sublabels, usable, results, local_obj,
            _score, TIMEOUT, deadline,
        ):
            first = response_builder.decide_if_usable(usable, results, local_obj, t4_dis, veto_ref[0])
        if not any(ok for _, ok, _ in results):
            raise AllSourcesFailed
        if len(stage1) > 1 and sum(ok for _, ok, _ in results) == 1:
            LOG.warning("degraded", extra={"event": "degraded", "request_id": request_id,
                                           "source_status": {n: ok for n, ok, _ in results}})
        if wave4 is not None:
            await wave4.try_modal(
                data, usable, zs_clip or {}, zs_local or {}, first, st.modal_alpha, deadline=deadline,
            )
        return response_builder.finalize_decision(
            usable, results, timings, sublabels, cats, lang, request_id, t0, local_obj, t4_dis, veto_ref[0],
        )


def _build_clip(prefix: str = "CLIP", name: str = "clip"):
    """Load VisionClip for prefix (CLIP or CLIP2); None unless <PREFIX>_ENABLED=true."""
    try:
        from app.sources.vision_clip import VisionClip

        clip = VisionClip.from_env(prefix=prefix, name=name)
        if clip is not None:
            try:
                clip.load()
            except Exception as exc:
                clip.mark_down(f"load_error:{type(exc).__name__}")
        return clip
    except Exception:
        return None


def _build_opt(mod_name: str, cls_name: str, **kwargs):
    """Safely instantiate optional enhancement components via from_env()."""
    try:
        return getattr(importlib.import_module(mod_name), cls_name).from_env(**kwargs)
    except Exception:
        return None


def build_orchestrator() -> Orchestrator:
    local = _build_clip(prefix="CLIP2", name="local_onnx")
    return Orchestrator(
        local, VisionAzure.from_env(), VisionReciclAPI.from_env(),
        _build_clip(prefix="CLIP", name="clip"),
        sup_head=_build_opt("app.sources.vision_head", "VisionHead"),
        knn_bank=_build_opt("app.sources.knn_bank", "KnnBank"),
        student=_build_opt("app.sources.vision_student", "VisionStudent"),
        conformal=_build_opt("app.conformal", "ConformalGate"),
        wave4=_build_opt("app.wave4", "Wave4Refiner"),
        meta_stacker=_build_opt("app.meta_stacker", "MetaStacker"),
        vit_t4=_build_opt("app.sources.vision_student", "VisionStudent", prefix="VIT_T4", name="vit_t4"),
    )


def get_orchestrator(app) -> Orchestrator:
    if getattr(app.state, "orchestrator", None) is None:
        app.state.orchestrator = build_orchestrator()
    return app.state.orchestrator
