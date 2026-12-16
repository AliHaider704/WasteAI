# File: server/app/wave4.py
"""Conditional Wave 4 coordinator: YOLOX-Nano cropper, allowlist OCR & Modal GPU fallback."""
from __future__ import annotations

import asyncio

from app import concurrency
from app.aggregator import HAZARD_IDS
from app.sources.cropper import ObjectCropper
from app.sources.ocr_signal import LocalOcrSignal
from app.sources.vision_head import OOD_HAZARD_MIN
from app.sources.vision_modal import VisionModal


def _blend_probs(
    usable: dict[str, dict[str, float]],
    extra: dict[str, float],
    zs_clip: dict[str, float],
    zs_local: dict[str, float],
    alpha: float,
) -> bool:
    """Blend category distribution into existing local Tier-4 voices with OOD_HAZARD_MIN veto."""
    targets = [k for k in ("clip", "local_onnx") if k in usable]
    if not extra or alpha <= 0.0 or not targets:
        return False
    top_c = max(extra.items(), key=lambda kv: (kv[1], kv[0]))[0]
    for h in HAZARD_IDS:
        peak = max(
            *(usable[k].get(h, 0.0) for k in targets),
            zs_clip.get(h, 0.0),
            zs_local.get(h, 0.0),
        )
        if peak >= OOD_HAZARD_MIN and top_c != h:
            return False
    keys = set().union(*(usable[k] for k in targets), extra)
    for key in targets:
        cur = usable[key]
        raw = {k: (1.0 - alpha) * cur.get(k, 0.0) + alpha * extra.get(k, 0.0) for k in keys}
        tot = sum(raw.values()) or 1.0
        usable[key] = {k: v / tot for k, v in raw.items() if v / tot > 1e-4}
    return True


class Wave4Refiner:
    """Holds optional conditional cropper, allowlist OCR, and Modal fallback."""

    def __init__(self, cropper=None, ocr=None, modal=None) -> None:
        self.cropper = cropper
        self.ocr = ocr
        self.modal = modal

    @classmethod
    def from_env(cls) -> Wave4Refiner | None:
        cropper = ObjectCropper.from_env()
        ocr = LocalOcrSignal.from_env()
        modal = VisionModal.from_env()
        if cropper is None and ocr is None and modal is None:
            return None
        return cls(cropper=cropper, ocr=ocr, modal=modal)

    async def selftests(self) -> dict:
        out = {}
        if self.cropper is not None and hasattr(self.cropper, "selftest"):
            out["cropper"] = await asyncio.to_thread(self.cropper.selftest)
        if self.ocr is not None and hasattr(self.ocr, "selftest"):
            out["ocr"] = await asyncio.to_thread(self.ocr.selftest)
        if self.modal is not None and hasattr(self.modal, "health_snapshot"):
            out["modal"] = self.modal.health_snapshot()
        return out

    async def refine_local(
        self,
        data,
        usable: dict[str, dict[str, float]],
        zs_clip: dict[str, float],
        zs_local: dict[str, float],
        student,
        has_knn: bool,
        onnx_lock_fn,
        sequential: bool,
        crop_alpha: float,
        ocr_alpha: float,
        ocr_out: dict[str, float] | None = None,
        deadline: float | None = None,
        ocr_only: bool = False,
    ) -> bool:
        """Run conditional cropper and OCR under ONNX lock on uncertain/disagreed Tier-4 items."""
        if "clip" not in usable or "local_onnx" not in usable:
            return False
        changed = False
        stu_ready = bool(getattr(student, "ready", False))
        cropped = None
        last_ocr: dict[str, float] = {}
        close_crop = True
        try:
            if not ocr_only and self.cropper is not None and getattr(self.cropper, "ready", False):
                cropped = await self._run_locked(
                    lambda: asyncio.to_thread(self.cropper.detect_and_crop, data),
                    onnx_lock_fn, sequential, deadline,
                )
            if cropped is not None and stu_ready:
                res, _, c_probs = await self._run_locked(
                    lambda: student.classify_full(cropped), onnx_lock_fn, sequential, deadline,
                )
                if getattr(res, "ok", False) and c_probs:
                    sb = student.blend(
                        c_probs, usable["clip"], usable["local_onnx"],
                        zs_clip, zs_local, crop_alpha, has_knn=has_knn,
                    )
                    if sb is not None:
                        usable["clip"], usable["local_onnx"] = sb
                        changed = True
            if self.ocr is not None and getattr(self.ocr, "ready", False):
                ocr_probs = (
                    await self._run_locked(
                        lambda: asyncio.to_thread(self.ocr.extract_scores, cropped),
                        onnx_lock_fn, sequential, deadline,
                    )
                    if cropped is not None else {}
                )
                if not ocr_probs:
                    ocr_probs = await self._run_locked(
                        lambda: asyncio.to_thread(self.ocr.extract_scores, data),
                        onnx_lock_fn, sequential, deadline,
                    )
                if ocr_probs:
                    ocr_haz = any(float(ocr_probs.get(h, 0.0)) >= 0.50 for h in HAZARD_IDS)
                    blended = False if (ocr_only and not ocr_haz) else _blend_probs(
                        usable, ocr_probs, zs_clip, zs_local, ocr_alpha,
                    )
                    if blended or any(float(ocr_probs.get(h, 0.0)) > 0.0 for h in HAZARD_IDS):
                        last_ocr = ocr_probs
                    if blended:
                        changed = True
        except BaseException:
            close_crop = False
            raise
        finally:
            if cropped is not None and close_crop:
                cropped.close()
        if ocr_out is not None and last_ocr:
            ocr_out.update(last_ocr)
        return changed

    @staticmethod
    async def _run_locked(coro_fn, onnx_lock_fn, sequential: bool, deadline: float | None = None):
        rem = concurrency.remaining_time(deadline)
        lock = onnx_lock_fn() if sequential else None
        return await concurrency.run_onnx_locked(lock, coro_fn, rem)

    async def try_modal(
        self,
        data,
        usable: dict[str, dict[str, float]],
        zs_clip: dict[str, float],
        zs_local: dict[str, float],
        first,
        modal_alpha: float,
        deadline: float | None = None,
    ) -> bool:
        """Conditional non-blocking serverless GPU fallback when local+Azure stayed uncertain."""
        if self.modal is None or not getattr(self.modal, "ready", False):
            return False
        if (first is not None and first.status == "ok") or (first is not None and first.hazard):
            return False
        if not any(k in usable for k in ("clip", "local_onnx")):
            return False
        rem = concurrency.remaining_time(deadline)
        scores = (
            await asyncio.wait_for(self.modal.classify(data), rem)
            if rem is not None
            else await self.modal.classify(data)
        )
        if not scores:
            return False
        return _blend_probs(usable, scores, zs_clip, zs_local, modal_alpha)
