# File: server/app/orchestrator.py
import asyncio
import importlib
import inspect
import logging
import time
from weakref import WeakKeyDictionary

from app import aggregator, catalog, concurrency, gen2_router, mapper, mapper_v2, policy, weighting
from app.config import get_settings
from app.sources.vision_azure import VisionAzure
from app.sources.vision_reciclapi import VisionReciclAPI

LOG = logging.getLogger("wasteai.health")
TIMEOUT = 15.0
ALT_SHOWN = 2
REASON_MIN = aggregator.ALT_MIN
_ONNX_LOCKS: WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock] = WeakKeyDictionary()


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


def _get(obj, key, default=None):
    return obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)


def _pairs(top) -> list[tuple[str, float]]:
    out = []
    for t in top or []:
        if isinstance(t, tuple | list):
            out.append((str(t[0]), float(t[1])))
        else:
            out.append((str(_get(t, "label", "")), float(_get(t, "score", 0.0))))
    return out


async def _call(name: str, src, data: bytes, sublabels: dict[str, dict],
                embeddings: dict[str, object] | None = None,
                timeout: float | None = None, deadline: float | None = None,
                unguarded: bool = False):
    embed_fn = getattr(src, "embed_and_classify", None)
    rich = getattr(src, "classify_rich", None)
    fn = embed_fn if (embed_fn is not None and embeddings is not None) else (
        rich or next((getattr(src, m) for m in ("classify", "predict", "run") if hasattr(src, m)), None)
    )
    call_to, capped = (
        (None, False)
        if unguarded
        else concurrency.deadline_bound(deadline, TIMEOUT if timeout is None else timeout)
    )
    try:
        res = fn(data)
        if inspect.isawaitable(res):
            res = await (res if unguarded else asyncio.wait_for(res, call_to))
        if isinstance(res, tuple):
            subs = res[1] if len(res) >= 2 else None
            if len(res) == 3 and embeddings is not None and res[2] is not None:
                embeddings[name] = res[2]
            res = res[0]
            if subs:
                sublabels[name] = subs
        pairs = _pairs(_get(res, "top", []))
        return name, bool(_get(res, "ok", False)), pairs
    except TimeoutError:
        if capped:
            raise
        return name, False, []
    except Exception:  # a failing source is skipped, never fatal
        return name, False, []


async def _timed(name: str, src, data: bytes, timings: dict, sublabels: dict[str, dict],
                 embeddings: dict[str, object] | None = None,
                 timeout: float | None = None, deadline: float | None = None,
                 unguarded: bool = False):
    """Run one source call and record its duration (monotonic clock, ms)."""
    t = time.perf_counter()
    res = await _call(name, src, data, sublabels, embeddings, timeout, deadline, unguarded=unguarded)
    timings[name] = max(0, int((time.perf_counter() - t) * 1000))
    return res


def _clip_items(p) -> list[dict]:
    """Zero-shot sources answer with category ids directly: identity mapping."""
    return [{"label": lb, "score": round(sc, 4), "mapped": True, "cat": lb} for lb, sc in p[:3]]


def _is_identity_source(name: str, local_obj) -> bool:
    if name in ("clip", "student", "vit_t4"):
        return True
    if name == "local_onnx" and local_obj is not None:
        return local_obj.__class__.__name__ in ("VisionClip", "VisionStudent") or bool(
            getattr(local_obj, "identity_labels", False)
        )
    return False


def _source_items(results, timings: dict, local_obj=None) -> list[dict]:
    return [
        {"name": n, "ok": ok,
         "top": _clip_items(p) if _is_identity_source(n, local_obj) else mapper_v2.mark_items(p),
         "elapsed_ms": timings.get(n)}
        for n, ok, p in results
    ]


def _strengths(results, usable, local_obj=None) -> dict[str, float] | None:
    """Evidence strength per source, needed by WEIGHT_MODE=reliability (A39) and POLICY_V2 (A41)."""
    if weighting.mode() != "reliability" and not policy.enabled():
        return None
    out = {}
    for n, ok, p in results:
        if ok and n in usable:
            if _is_identity_source(n, local_obj):
                out[n] = max((sc for _, sc in p), default=0.0)
            else:
                out[n] = mapper_v2.map_labels_v2(p).strength()
    return out


def _score(pairs, name: str = "", local_obj=None) -> dict[str, float]:
    """Per-source category scores: v2 keeps evidence strength (flag MAPPER_V2), v1 is the old way."""
    if _is_identity_source(name, local_obj):
        return {lb: sc for lb, sc in pairs}
    if mapper_v2.v2_enabled():
        return mapper_v2.map_labels_v2(pairs).shares()
    return mapper.map_labels(pairs)


def _hazard_warning(cats: dict) -> list[str]:
    """Generic hazard note, taken from the content files (never hard-coded here)."""
    ref = cats.get("hazardous_chemical", {}).get("warnings", [])
    return ref[-1:]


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
        """Build filtered diagram reasons (>= REASON_MIN, max ALT_SHOWN per source)."""
        local_obj = getattr(self, "local", None) if local_obj is None else local_obj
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

        for name, ok, pairs in results:
            if not ok or not pairs:
                continue
            kept = sorted(
                ((lb, sc) for lb, sc in pairs if sc >= REASON_MIN),
                key=lambda x: x[1], reverse=True,
            )
            if not kept:
                continue
            src_reasons: list[str] = []
            if _is_identity_source(name, local_obj):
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

    def _build_response(self, d, results, timings: dict, sublabels: dict, cats: dict,
                        lang: str, request_id: str, t0: float, local_obj, ev=None) -> dict:
        is_ok = d.status == "ok"
        reason = self._build_reasons(d, is_ok, results, sublabels, lang, local_obj)
        guide_id = d.category_id if is_ok else d.hazard_id
        guidance = None
        if guide_id:
            g = cats.get(guide_id, {})
            warnings = list(g.get("warnings", []))
            if d.hazard_id and not warnings:
                warnings = _hazard_warning(cats)
            guidance = {"bin": g.get("bin", "special"), "summary": g.get("summary", ""),
                        "steps": g.get("steps", []), "warnings": warnings}
        category = None
        if is_ok:
            category = {"id": d.category_id, "name": cats.get(d.category_id, {}).get("name", d.category_id),
                        "group": cats.get(d.category_id, {}).get("group", ""),
                        "confidence": round(d.confidence, 2)}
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
            "sources": _source_items(results, timings, local_obj),
            "elapsed_ms": int((time.perf_counter() - t0) * 1000),
        }
        if ev:
            out["evidence"] = ev
        return out

    async def run(self, data, lang: str, request_id: str, deadline: float | None = None) -> dict:
        st = get_settings()
        t0 = time.perf_counter()
        timings: dict[str, int] = {}
        sublabels: dict[str, dict] = {}
        embeddings: dict[str, object] = {}
        local_obj = getattr(self, "local", None)
        cats = catalog.by_id(lang)
        student = getattr(self, "student", None)
        knn_bank, sup_head = getattr(self, "knn_bank", None), getattr(self, "sup_head", None)
        conformal = getattr(self, "conformal", None)
        t1 = await gen2_router.run_tier1_and_pre_knn(
            student, knn_bank, conformal, data, st, _onnx_lock, TIMEOUT, ALT_SHOWN, deadline=deadline
        )
        stu_res, stu_subs, stu_probs, t_stu = t1.stu_res, t1.stu_subs, t1.stu_probs, t1.t_stu
        if t1.early_decision is not None:
            ex_res = [("student", True, _pairs(_get(stu_res, "top", [])))]
            return self._build_response(
                t1.early_decision, ex_res, {"student": t_stu},
                {"student": stu_subs}, cats, lang, request_id, t0, student,
            )

        has_local = any(n in ("local_onnx", "clip") for n, _ in self.sources) or bool(stu_probs)
        cascade_azure = bool(st.azure_cascade_only) and has_local
        stage1 = [(n, s) for n, s in self.sources if not (cascade_azure and n == "azure")]
        deferred_azure = next((s for n, s in self.sources if cascade_azure and n == "azure"), None)

        if get_settings().onnx_sequential:
            local_stage = [(i, n, s) for i, (n, s) in enumerate(stage1) if n in ("local_onnx", "clip")]
            other_stage = [(i, n, s) for i, (n, s) in enumerate(stage1) if n not in ("local_onnx", "clip")]

            async def _run_locals():
                out, lock = [], _onnx_lock()
                for idx, n, s in local_stage:
                    rem, capped = concurrency.deadline_bound(deadline, TIMEOUT)
                    t = time.perf_counter()
                    try:
                        res = await concurrency.run_onnx_locked(lock, lambda n=n, s=s: _call(
                            n, s, data, sublabels, embeddings, unguarded=True), rem)
                    except TimeoutError:
                        if capped:
                            raise
                        res = (n, False, [])
                    timings[n] = max(0, int((time.perf_counter() - t) * 1000))
                    out.append((idx, res))
                return out

            async def _run_other(idx, n, s):
                return [(idx, await _timed(n, s, data, timings, sublabels, embeddings, deadline=deadline))]

            batches = await asyncio.gather(
                *([_run_locals()] if local_stage else []),
                *[_run_other(i, n, s) for i, n, s in other_stage],
            )
            indexed = sorted((item for batch in batches for item in batch), key=lambda x: x[0])
            results = [res for _, res in indexed]
        else:
            results = await asyncio.gather(
                *[_timed(n, s, data, timings, sublabels, embeddings, deadline=deadline) for n, s in stage1]
            )
        usable = {
            name: scores
            for name, ok, pairs in results
            if ok and (scores := _score(pairs, name, local_obj))
        }
        zs_clip, zs_local = usable.get("clip"), usable.get("local_onnx")
        vit_res, vit_subs, vit_probs, t_vit = (
            await gen2_router.run_vit_tier4(
                getattr(self, "vit_t4", None), data, st, _onnx_lock, TIMEOUT, deadline=deadline
            )
            if (zs_clip and zs_local) else (None, {}, {}, 0)
        )
        knn_match, sup_probs, t4_disagree = None, None, False
        meta_stacker = getattr(self, "meta_stacker", None)
        if zs_clip and zs_local:
            fused = gen2_router.fuse_tier4(
                usable, embeddings, t1, student, sup_head, knn_bank, meta_stacker, st, vit_probs
            )
            usable["clip"], usable["local_onnx"] = fused.clip_probs, fused.local_probs
            knn_match, sup_probs, t4_disagree = fused.knn_match, fused.sup_probs, fused.disagree
            gen2_router.attach_aux_sources(
                results, timings, sublabels, stu_res, stu_subs, stu_probs, t_stu, student,
                vit_res, vit_subs, vit_probs, t_vit, _pairs,
            )
        elif stu_probs and student is not None and "local_onnx" not in usable and stu_res is not None:
            usable["local_onnx"] = stu_probs
            results = [r for r in results if r[0] != "local_onnx"]
            results.append(("local_onnx", True, _pairs(_get(stu_res, "top", []))))
            timings["local_onnx"] = t_stu
            if stu_subs:
                sublabels["local_onnx"] = stu_subs
            local_obj = student
        first = aggregator.decide(usable, _strengths(results, usable, local_obj)) if usable else None
        wave4 = getattr(self, "wave4", None)
        need_w4 = first is None or first.status != "ok" or first.agreement != "full" or (
            t4_disagree and first.confidence < 0.72
        )
        if wave4 is not None and need_w4:
            ocr_out: dict[str, float] = {}
            ok_w4 = await wave4.refine_local(
                data, usable, zs_clip or {}, zs_local or {}, student,
                knn_match is not None, _onnx_lock, st.onnx_sequential, st.crop_alpha, st.ocr_alpha,
                ocr_out=ocr_out, deadline=deadline,
            )
            if (ocr_out and meta_stacker is not None and getattr(meta_stacker, "ready", False)
                    and zs_clip and zs_local and stu_probs):
                refused = meta_stacker.fuse(
                    stu_probs, zs_clip, zs_local, sup_probs=sup_probs,
                    knn_match=knn_match, ocr_probs=ocr_out, vit_probs=vit_probs,
                )
                crop_veto = any(
                    max(usable["clip"].get(h, 0.0), usable["local_onnx"].get(h, 0.0)) >= 0.25
                    and (not refused or refused.get(h, 0.0) < 0.25)
                    for h in aggregator.HAZARD_IDS
                )
                if refused and not crop_veto:
                    usable["clip"] = usable["local_onnx"] = refused
                    ok_w4 = True
            if ok_w4:
                first = aggregator.decide(usable, _strengths(results, usable, local_obj)) if usable else None

        # Local-first cascade: call Azure only if local failed, disagreed, or stayed uncertain
        need_azure = first is None or first.status != "ok" or first.agreement != "full"
        if deferred_azure is not None and need_azure:
            az_res = await _timed("azure", deferred_azure, data, timings, sublabels, deadline=deadline)
            results.append(az_res)
            if az_res[1]:
                scores = _score(az_res[2], "azure", local_obj)
                if scores:
                    usable["azure"] = scores
            first = aggregator.decide(usable, _strengths(results, usable, local_obj)) if usable else None

        if not any(ok for _, ok, _ in results):
            raise AllSourcesFailed
        answered = [n for n, ok, _ in results if ok]
        if len(stage1) > 1 and len(answered) == 1:
            LOG.warning("degraded", extra={
                "event": "degraded", "request_id": request_id,
                "source_status": {n: ok for n, ok, _ in results}})
        if wave4 is not None and await wave4.try_modal(
            data, usable, zs_clip or {}, zs_local or {}, first, st.modal_alpha, deadline=deadline
        ):
            first = aggregator.decide(usable, _strengths(results, usable, local_obj)) if usable else None

        if not usable:
            return {
                "request_id": request_id, "status": "uncertain", "category": None,
                "alternatives": [], "agreement": "none", "hazard": False, "guidance": None,
                "sources": _source_items(results, timings, local_obj),
                "elapsed_ms": int((time.perf_counter() - t0) * 1000),
            }
        d = aggregator.decide(usable, _strengths(results, usable, local_obj))
        winner = d.category_id or (d.alternatives[0][0] if d.alternatives else None)
        masses = {n: mapper_v2.map_labels_v2(p) for n, ok, p in results
                  if ok and n in usable and not _is_identity_source(n, local_obj)}
        ev = mapper_v2.evidence(masses, aggregator.weights(), winner) if masses else None
        return self._build_response(d, results, timings, sublabels, cats, lang, request_id, t0, local_obj, ev)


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
