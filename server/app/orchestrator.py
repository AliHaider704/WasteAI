# File: server/app/orchestrator.py
import asyncio
import importlib
import inspect
import logging
import time
from weakref import WeakKeyDictionary

from app import aggregator, catalog, mapper, mapper_v2, policy, weighting
from app.config import get_settings
from app.sources.vision_azure import VisionAzure
from app.sources.vision_llm import VisionLLM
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
                embeddings: dict[str, object] | None = None):
    embed_fn = getattr(src, "embed_and_classify", None)
    rich = getattr(src, "classify_rich", None)
    fn = embed_fn if (embed_fn is not None and embeddings is not None) else (
        rich if rich is not None else next(
            (getattr(src, m) for m in ("classify", "predict", "run") if hasattr(src, m)), None
        )
    )
    try:
        res = fn(data)
        if inspect.isawaitable(res):
            res = await asyncio.wait_for(res, TIMEOUT)
        if isinstance(res, tuple):
            if len(res) == 3:
                res, subs, emb = res
                if embeddings is not None and emb is not None:
                    embeddings[name] = emb
            elif len(res) == 2:
                res, subs = res
            else:
                subs = None
            if subs:
                sublabels[name] = subs
        pairs = _pairs(_get(res, "top", []))
        return name, bool(_get(res, "ok", False)), pairs
    except Exception:  # a failing source is skipped, never fatal
        return name, False, []


async def _timed(name: str, src, data: bytes, timings: dict, sublabels: dict[str, dict],
                 embeddings: dict[str, object] | None = None):
    """Run one source call and record its duration (monotonic clock, ms)."""
    t = time.perf_counter()
    res = await _call(name, src, data, sublabels, embeddings)
    timings[name] = max(0, int((time.perf_counter() - t) * 1000))
    return res


def _clip_items(p) -> list[dict]:
    """Zero-shot sources answer with category ids directly: identity mapping."""
    return [{"label": lb, "score": round(sc, 4), "mapped": True, "cat": lb} for lb, sc in p[:3]]


def _is_identity_source(name: str, local_obj) -> bool:
    if name in ("clip", "student"):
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
                 llm=None, clip=None, sup_head=None, knn_bank=None,
                 student=None, conformal=None, wave4=None) -> None:
        self.local, self.azure, self.recicl, self.llm = local, azure, recicl, llm
        self.sup_head, self.knn_bank = sup_head, knn_bank
        self.student, self.conformal, self.wave4 = student, conformal, wave4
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
        """Run at startup: real local + student + clip + wave4 checks; logs status."""
        for src in (self.student, self.local, self.clip):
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
        if self.clip is not None and hasattr(self.clip, "selftest"):
            out["clip"] = await asyncio.to_thread(self.clip.selftest)
        if self.student is not None and hasattr(self.student, "selftest"):
            out["student"] = await asyncio.to_thread(self.student.selftest)
        if self.wave4 is not None and hasattr(self.wave4, "selftests"):
            w4 = await self.wave4.selftests()
            if w4:
                out["wave4"] = w4
        return out

    def statuses(self) -> dict:
        out = {
            "local_onnx": self.local_status(),
            "azure": self.azure.status(),
            "reciclapi": "up" if self.recicl.enabled else "disabled",
            "llm": self.llm.status() if self.llm is not None else "disabled",
        }
        if self.clip is not None:
            out["clip"] = getattr(self.clip, "health", {}).get("status", "down")
        return out

    def llm_active(self) -> bool:
        return self.llm is not None and bool(self.llm.enabled)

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

    async def run(self, data, lang: str, request_id: str, allow_cloud_llm: bool = False) -> dict:
        st = get_settings()
        t0 = time.perf_counter()
        timings: dict[str, int] = {}
        sublabels: dict[str, dict] = {}
        embeddings: dict[str, object] = {}
        local_obj = getattr(self, "local", None)
        cats = catalog.by_id(lang)
        student = getattr(self, "student", None)
        stu_res, stu_subs, stu_probs, t_stu = None, {}, {}, 0
        if student is not None and getattr(student, "ready", False):
            ts = time.perf_counter()
            try:
                coro = student.classify_full(data)
                if st.onnx_sequential:
                    async with _onnx_lock():
                        stu_res, stu_subs, stu_probs = await asyncio.wait_for(coro, TIMEOUT)
                else:
                    stu_res, stu_subs, stu_probs = await asyncio.wait_for(coro, TIMEOUT)
            except Exception:
                stu_res, stu_subs, stu_probs = None, {}, {}
            t_stu = max(0, int((time.perf_counter() - ts) * 1000))
            conformal = getattr(self, "conformal", None)
            if (getattr(stu_res, "ok", False) and stu_probs and st.conformal_v1
                    and st.early_exit_enabled and conformal is not None and conformal.ready):
                v = conformal.evaluate(stu_probs)
                if v.can_early_exit:
                    ranked = sorted(stu_probs.items(), key=lambda kv: (-kv[1], kv[0]))
                    alts = [(c, round(p, 4)) for c, p in ranked[1:] if p >= aggregator.ALT_MIN][:ALT_SHOWN]
                    d_ex = aggregator.Decision(
                        "ok", v.top_id, round(v.top_prob, 4), alts, "single_source", False, None
                    )
                    ex_res = [("student", True, _pairs(_get(stu_res, "top", [])))]
                    return self._build_response(
                        d_ex, ex_res, {"student": t_stu},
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
                async with _onnx_lock():
                    return [
                        (idx, await _timed(n, s, data, timings, sublabels, embeddings))
                        for idx, n, s in local_stage
                    ]

            async def _run_other(idx, n, s):
                return [(idx, await _timed(n, s, data, timings, sublabels, embeddings))]

            batches = await asyncio.gather(
                *([_run_locals()] if local_stage else []),
                *[_run_other(i, n, s) for i, n, s in other_stage],
            )
            indexed = sorted((item for batch in batches for item in batch), key=lambda x: x[0])
            results = [res for _, res in indexed]
        else:
            results = await asyncio.gather(
                *[_timed(n, s, data, timings, sublabels, embeddings) for n, s in stage1]
            )
        usable = {
            name: scores
            for name, ok, pairs in results
            if ok and (scores := _score(pairs, name, local_obj))
        }
        zs_clip, zs_local = usable.get("clip"), usable.get("local_onnx")
        e_c, e_l = embeddings.get("clip"), embeddings.get("local_onnx")
        knn_bank, sup_head = getattr(self, "knn_bank", None), getattr(self, "sup_head", None)
        knn_match = (
            knn_bank.query(e_c, e_l)
            if (knn_bank is not None and knn_bank.ready and zs_clip and zs_local) else None
        )
        sup_veto = (knn_bank is not None and knn_bank.overrides_sup_head(knn_match)) or (
            bool(stu_probs) and student is not None and student.overrides_sup_head(stu_probs)
        )
        if zs_clip and zs_local:
            uc, ul = usable["clip"], usable["local_onnx"]
            if sup_head is not None and sup_head.ready and not sup_veto:
                uc, ul = sup_head.blend(e_c, e_l, uc, ul, st.sup_head_alpha) or (uc, ul)
            if knn_match is not None and knn_bank is not None:
                uc, ul = knn_bank.blend(knn_match, uc, ul, zs_clip, zs_local, st.knn_alpha) or (uc, ul)
            if stu_probs and student is not None:
                uc, ul = student.blend(
                    stu_probs, uc, ul, zs_clip, zs_local, st.student_tier4_alpha,
                    has_knn=knn_match is not None,
                ) or (uc, ul)
                results.insert(0, ("student", True, _pairs(_get(stu_res, "top", []))))
                timings["student"] = t_stu
                if stu_subs:
                    sublabels["student"] = stu_subs
            usable["clip"], usable["local_onnx"] = uc, ul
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
        if wave4 is not None and (first is None or first.status != "ok" or first.agreement != "full"):
            ok_w4 = await wave4.refine_local(
                data, usable, zs_clip or {}, zs_local or {}, student,
                knn_match is not None, _onnx_lock, st.onnx_sequential, st.crop_alpha, st.ocr_alpha,
            )
            if ok_w4:
                first = aggregator.decide(usable, _strengths(results, usable, local_obj)) if usable else None

        # Local-first cascade: call Azure only if local failed, disagreed, or stayed uncertain
        need_azure = first is None or first.status != "ok" or first.agreement != "full"
        if deferred_azure is not None and need_azure:
            az_res = await _timed("azure", deferred_azure, data, timings, sublabels)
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
            data, usable, zs_clip or {}, zs_local or {}, first, st.modal_alpha
        ):
            first = aggregator.decide(usable, _strengths(results, usable, local_obj)) if usable else None

        if (allow_cloud_llm and self.llm_active() and not (first and first.hazard)
                and (first is None or first.status != "ok" or first.agreement == "none")):
            name, ok, pairs = await _timed("llm", self.llm, data, timings, sublabels)
            results.append((name, ok, pairs))
            scores = _score(pairs, name, local_obj) if ok else {}
            if scores:
                usable[name] = scores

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


def _build_opt(mod_name: str, cls_name: str):
    """Safely instantiate optional enhancement components via from_env()."""
    try:
        return getattr(importlib.import_module(mod_name), cls_name).from_env()
    except Exception:
        return None


def build_orchestrator() -> Orchestrator:
    local = _build_clip(prefix="CLIP2", name="local_onnx")
    return Orchestrator(
        local, VisionAzure.from_env(), VisionReciclAPI.from_env(), VisionLLM.from_env(),
        _build_clip(prefix="CLIP", name="clip"),
        sup_head=_build_opt("app.sources.vision_head", "VisionHead"),
        knn_bank=_build_opt("app.sources.knn_bank", "KnnBank"),
        student=_build_opt("app.sources.vision_student", "VisionStudent"),
        conformal=_build_opt("app.conformal", "ConformalGate"),
        wave4=_build_opt("app.wave4", "Wave4Refiner"),
    )


def get_orchestrator(app) -> Orchestrator:
    if getattr(app.state, "orchestrator", None) is None:
        app.state.orchestrator = build_orchestrator()
    return app.state.orchestrator
