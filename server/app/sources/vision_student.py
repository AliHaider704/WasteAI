# File: server/app/sources/vision_student.py
"""Distilled DINOv3 ConvNeXt-Small ONNX student source & Tier-4 fusion helpers (Wave 3B)."""
from __future__ import annotations

import asyncio
import logging
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image

from app.aggregator import HAZARD_IDS
from app.config import get_settings
from app.imaging import PreparedImage
from app.sources.base import SourceResult
from app.sources.vision_clip import (
    DATA_DIR,
    DEFAULT_TEXT_PATH,
    ClipError,
    _verify_sha256,
    load_sublabels,
    load_text_vectors,
    match_sublabels,
)
from app.sources.vision_head import OOD_HAZARD_MIN, UNCOVERED_CATS

LOG = logging.getLogger("wasteai.vision_student")
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class VisionStudent:
    """Tier-1 distilled 26-class + 1024-d sublabel ONNX classifier."""

    def __init__(
        self,
        model_path: str | Path | None,
        ids: list[str],
        size: int = 224,
        temperature: float = 2.35,
        threads: int = 2,
        name: str = "local_onnx",
        session=None,
        sub_items: list[dict] | None = None,
        sub_mat: np.ndarray | None = None,
        expected_sha256: str = "",
    ) -> None:
        self.model_path = str(model_path) if model_path else ""
        self.ids = list(ids)
        self.size = int(size)
        self.temperature = max(1e-3, float(temperature))
        self.threads = max(1, int(threads))
        self.name = name
        self._session = session
        self._sub_items = sub_items or []
        self._sub_mat = sub_mat
        self.expected_sha256 = expected_sha256.strip().lower()
        self._input_name = ""
        self._logits_name = ""
        self._emb_name = ""
        self.health = {"status": "down", "reason": "not_loaded", "checked_at": None, "latency_ms": None}
        if session is not None:
            self._bind()

    @classmethod
    def from_env(cls, prefix: str = "STUDENT", name: str = "local_onnx") -> VisionStudent | None:
        st = get_settings()
        enabled = st.student_enabled if prefix == "STUDENT" else st.vit_t4_enabled
        if not enabled:
            return None
        txt_path = os.getenv("CLIP_TEXT_PATH") or DEFAULT_TEXT_PATH
        ids, _ = load_text_vectors(txt_path)
        sub_path = (
            os.getenv(f"{prefix}_SUBLABELS_PATH")
            or os.getenv("STUDENT_SUBLABELS_PATH")
            or (DATA_DIR / "sublabels_clip.npz")
        )
        sub_items, sub_mat = load_sublabels(sub_path)
        student = cls(
            os.getenv(f"{prefix}_MODEL_PATH"),
            ids,
            size=int(os.getenv(f"{prefix}_SIZE", "224")),
            temperature=float(os.getenv(f"{prefix}_TEMP", "2.35" if prefix == "STUDENT" else "1.0")),
            threads=int(os.getenv(f"{prefix}_THREADS", "2")),
            name=name,
            sub_items=sub_items,
            sub_mat=sub_mat,
            expected_sha256=os.getenv(f"{prefix}_MODEL_SHA256", ""),
        )
        try:
            student.load()
        except Exception as exc:
            LOG.warning("%s_ENABLED=true but failed to load %s: %s", prefix, student.model_path, exc)
            student.mark_down(f"load_error:{type(exc).__name__}")
        return student

    @property
    def enabled(self) -> bool:
        return self._session is not None or bool(self.model_path)

    @property
    def ready(self) -> bool:
        return self._session is not None

    def load(self) -> None:
        if self._session is not None:
            return
        resolved = Path(self.model_path).resolve() if self.model_path else None
        if resolved is None or not resolved.is_file():
            raise ClipError(f"student model not found: {self.model_path}")
        _verify_sha256(resolved, self.expected_sha256)
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self.threads
        opts.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(resolved), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self._bind()

    def _bind(self) -> None:
        self._input_name = self._session.get_inputs()[0].name
        outs = [o.name for o in self._session.get_outputs()] if hasattr(self._session, "get_outputs") else []
        self._logits_name = "logits" if "logits" in outs else (outs[0] if outs else "")
        self._emb_name = "sublabel_emb" if "sublabel_emb" in outs else (outs[1] if len(outs) > 1 else "")
        self.health = {"status": "up", "reason": "loaded", "checked_at": None, "latency_ms": None}

    def mark_down(self, reason: str) -> None:
        self.health = {"status": "down", "reason": reason, "checked_at": int(time.time()), "latency_ms": None}

    def _preprocess(self, prepared: PreparedImage) -> np.ndarray:
        img = prepared.image
        if img.mode != "RGB":
            img = img.convert("RGB")
        if img.size != (self.size, self.size):
            img = img.resize((self.size, self.size), Image.Resampling.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = ((arr - _IMAGENET_MEAN) / _IMAGENET_STD).transpose(2, 0, 1)
        return np.ascontiguousarray(arr[np.newaxis, ...], dtype=np.float32)

    def _infer_full_with_emb(
        self, prepared: PreparedImage
    ) -> tuple[list[dict], dict[str, dict], dict[str, float], np.ndarray | None]:
        out_names = [n for n in (self._logits_name, self._emb_name) if n] or None
        raw_outs = self._session.run(out_names, {self._input_name: self._preprocess(prepared)})
        logits = np.asarray(raw_outs[0], dtype=np.float32).reshape(-1)
        if len(logits) != len(self.ids) or not np.isfinite(logits).all():
            raise ClipError("invalid_student_logits")
        z = logits / self.temperature
        z = z - z.max()
        exp_z = np.exp(z)
        p = exp_z / (exp_z.sum() + 1e-12)
        probs = {self.ids[i]: float(p[i]) for i in range(len(self.ids))}
        idx = np.argsort(p)[::-1][:5]
        top = [{"label": self.ids[i], "score": round(float(p[i]), 4)} for i in idx]
        subs: dict[str, dict] = {}
        emb_norm: np.ndarray | None = None
        if len(raw_outs) > 1:
            emb = np.asarray(raw_outs[1], dtype=np.float32).reshape(-1)
            norm = float(np.linalg.norm(emb))
            if emb.size > 0 and np.isfinite(emb).all() and norm > 1e-6:
                emb_norm = np.ascontiguousarray(emb / norm, dtype=np.float32)
                if self._sub_items and self._sub_mat is not None:
                    subs = match_sublabels(
                        emb_norm, self._sub_items, self._sub_mat, {t["label"] for t in top}
                    )
        return top, subs, probs, emb_norm

    def _infer_full(self, prepared: PreparedImage) -> tuple[list[dict], dict[str, dict], dict[str, float]]:
        top, subs, probs, _ = self._infer_full_with_emb(prepared)
        return top, subs, probs

    def selftest(self) -> dict:
        """One real inference on a synthetic image checking finite calibrated probabilities."""
        t0 = time.perf_counter()
        reason = "ok"
        if not self.ready:
            reason = "model_not_loaded"
        else:
            try:
                img = Image.linear_gradient("L").resize((self.size, self.size)).convert("RGB")
                _, _, probs = self._infer_full(PreparedImage(img, "selftest"))
                total = sum(probs.values())
                if not probs or not 0.95 <= total <= 1.05:
                    reason = "bad_probabilities"
            except Exception as exc:
                reason = f"inference_error:{type(exc).__name__}"
        self.health = {
            "status": "up" if reason == "ok" else "down",
            "reason": reason,
            "checked_at": int(time.time()),
            "latency_ms": int((time.perf_counter() - t0) * 1000),
        }
        return self.health

    async def classify_with_emb(
        self, prepared: PreparedImage
    ) -> tuple[SourceResult, dict[str, dict], dict[str, float], np.ndarray | None]:
        """Run student ONNX inference off loop and return result, sublabels, probs, unit emb."""
        if not self.ready:
            return SourceResult(self.name, False, error="model_not_loaded"), {}, {}, None
        try:
            top, subs, probs, emb = await asyncio.to_thread(self._infer_full_with_emb, prepared)
        except Exception as exc:
            return SourceResult(self.name, False, error=type(exc).__name__), {}, {}, None
        return SourceResult(self.name, True, top), subs, probs, emb

    async def classify_full(
        self, prepared: PreparedImage
    ) -> tuple[SourceResult, dict[str, dict], dict[str, float]]:
        """Run student ONNX inference off the event loop and return result, sublabels, probs."""
        res, subs, probs, _ = await self.classify_with_emb(prepared)
        return res, subs, probs

    @staticmethod
    def overrides_sup_head(stu_probs: dict[str, float], min_prob: float = 0.30) -> bool:
        """Veto 9-domain Kaggle VisionHead when student favors an uncovered or hazard class."""
        if not stu_probs:
            return False
        top_c, top_p = max(stu_probs.items(), key=lambda kv: (kv[1], kv[0]))
        return top_p >= min_prob and (top_c in UNCOVERED_CATS or top_c in HAZARD_IDS)

    @staticmethod
    def blend(
        stu_probs: dict[str, float],
        cur_clip: dict[str, float],
        cur_local: dict[str, float],
        zs_clip: dict[str, float],
        zs_local: dict[str, float],
        alpha: float,
        has_knn: bool = False,
    ) -> tuple[dict[str, float], dict[str, float]] | None:
        """Blend Tier-1 student probs into Tier-4 sources while guarding kNN & Tier-4 hazards."""
        if not stu_probs or alpha <= 0.0 or not cur_clip or not cur_local:
            return None
        top_c = max(stu_probs.items(), key=lambda kv: (kv[1], kv[0]))[0]
        a = float(alpha)
        if has_knn and top_c not in HAZARD_IDS:
            a = min(a, 0.40)
        h_thr = 0.12 if top_c not in HAZARD_IDS else OOD_HAZARD_MIN
        for h in HAZARD_IDS:
            peak = max(
                cur_clip.get(h, 0.0), cur_local.get(h, 0.0),
                zs_clip.get(h, 0.0), zs_local.get(h, 0.0),
            )
            if peak >= h_thr and top_c != h:
                return None
        out = []
        keys = set(cur_clip) | set(cur_local) | set(stu_probs)
        for cur in (cur_clip, cur_local):
            raw = {k: (1.0 - a) * cur.get(k, 0.0) + a * stu_probs.get(k, 0.0) for k in keys}
            tot = sum(raw.values()) or 1.0
            out.append({k: v / tot for k, v in raw.items() if v / tot > 1e-4})
        return out[0], out[1]
