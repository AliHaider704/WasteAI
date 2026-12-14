# File: server/app/sources/cropper.py
"""Conditional Apache-2.0 YOLOX-Nano object cropper for cluttered/tiny waste items (Wave 4)."""
from __future__ import annotations

import logging
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image

from app.config import get_settings
from app.imaging import PreparedImage
from app.sources.vision_clip import ClipError, _verify_sha256

LOG = logging.getLogger("wasteai.cropper")
_INPUT_SIZE = 416


class ObjectCropper:
    """Pure-NumPy + PIL YOLOX-Nano ONNX foreground cropper (Apache-2.0)."""

    def __init__(
        self,
        model_path: str | Path | None,
        score_min: float = 0.40,
        threads: int = 2,
        session=None,
        expected_sha256: str = "",
    ) -> None:
        self.model_path = str(model_path) if model_path else ""
        self.score_min = float(score_min)
        self.threads = max(1, int(threads))
        self.expected_sha256 = expected_sha256.strip().lower()
        self._session = session
        self._input_name = ""
        self.health = {"status": "down", "reason": "not_loaded", "checked_at": None, "latency_ms": None}
        if session is not None:
            self._bind()

    @classmethod
    def from_env(cls) -> ObjectCropper | None:
        if not get_settings().crop_enabled:
            return None
        cropper = cls(
            os.getenv("CROP_MODEL_PATH"),
            score_min=float(os.getenv("CROP_SCORE_MIN", "0.40")),
            threads=int(os.getenv("CROP_THREADS", "2")),
            expected_sha256=os.getenv("CROP_MODEL_SHA256", ""),
        )
        try:
            cropper.load()
        except Exception as exc:
            LOG.warning("CROP_ENABLED=true but load failed: %s", type(exc).__name__)
            cropper.mark_down(f"load_error:{type(exc).__name__}")
        return cropper

    @property
    def ready(self) -> bool:
        return self._session is not None

    def load(self) -> None:
        if self._session is not None:
            return
        resolved = Path(self.model_path).resolve() if self.model_path else None
        if resolved is None or not resolved.is_file():
            raise ClipError(f"crop model not found: {self.model_path}")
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
        self.health = {"status": "up", "reason": "loaded", "checked_at": None, "latency_ms": None}

    def mark_down(self, reason: str) -> None:
        self.health = {"status": "down", "reason": reason, "checked_at": int(time.time()), "latency_ms": None}

    def _decode(self, out: np.ndarray, w: int, h: int, scale: float) -> tuple[int, int, int, int] | None:
        grids, strides = [], []
        for st in (8, 16, 32):
            gs = _INPUT_SIZE // st
            yv, xv = np.meshgrid(np.arange(gs), np.arange(gs), indexing="ij")
            g = np.stack((xv, yv), axis=2).reshape(-1, 2)
            grids.append(g)
            strides.append(np.full((g.shape[0], 1), st, dtype=np.float32))
        g_mat = np.concatenate(grids, axis=0).astype(np.float32)
        s_mat = np.concatenate(strides, axis=0).astype(np.float32)
        cxcy = (out[:, :2] + g_mat) * s_mat
        wh = np.exp(np.clip(out[:, 2:4], -20.0, 20.0)) * s_mat
        scores = (out[:, 5:] * out[:, 4:5]).max(axis=1)
        idx = np.where(scores >= self.score_min)[0]
        if not len(idx):
            return None
        for i in idx[np.argsort(scores[idx])[::-1]]:
            x1 = max(0.0, float((cxcy[i, 0] - wh[i, 0] * 0.5) / scale))
            y1 = max(0.0, float((cxcy[i, 1] - wh[i, 1] * 0.5) / scale))
            x2 = min(float(w), float((cxcy[i, 0] + wh[i, 0] * 0.5) / scale))
            y2 = min(float(h), float((cxcy[i, 1] + wh[i, 1] * 0.5) / scale))
            area = ((x2 - x1) * (y2 - y1)) / max(1.0, float(w * h))
            if 0.04 <= area <= 0.78:
                pw, ph = (x2 - x1) * 0.10, (y2 - y1) * 0.10
                box = (max(0, int(x1 - pw)), max(0, int(y1 - ph)),
                       min(w, int(x2 + pw)), min(h, int(y2 + ph)))
                if box[2] - box[0] >= 24 and box[3] - box[1] >= 24:
                    return box
        return None

    def detect_and_crop(self, prepared: PreparedImage) -> PreparedImage | None:
        """Detect dominant object box and return cropped RGB PreparedImage, or None."""
        if not self.ready:
            return None
        img = prepared.image if prepared.image.mode == "RGB" else prepared.image.convert("RGB")
        w, h = img.size
        scale = min(_INPUT_SIZE / max(1, h), _INPUT_SIZE / max(1, w))
        nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
        canvas = np.full((_INPUT_SIZE, _INPUT_SIZE, 3), 114.0, dtype=np.float32)
        resized = img.resize((nw, nh), Image.Resampling.BILINEAR)
        canvas[:nh, :nw] = np.asarray(resized, dtype=np.float32)[:, :, ::-1]
        inp = np.ascontiguousarray(canvas.transpose(2, 0, 1)[None], dtype=np.float32)
        raw = np.asarray(self._session.run(None, {self._input_name: inp})[0], dtype=np.float32)
        if raw.ndim != 3 or raw.shape[1:] != (3549, 85) or not np.isfinite(raw).all():
            return None
        box = self._decode(raw[0], w, h, scale)
        return PreparedImage(img.crop(box), "crop") if box is not None else None

    def selftest(self) -> dict:
        t0 = time.perf_counter()
        reason = "ok"
        if not self.ready:
            reason = "model_not_loaded"
        else:
            try:
                img = Image.linear_gradient("L").resize((64, 64)).convert("RGB")
                self.detect_and_crop(PreparedImage(img, "selftest"))
            except Exception as exc:
                reason = f"inference_error:{type(exc).__name__}"
        self.health = {
            "status": "up" if reason == "ok" else "down",
            "reason": reason,
            "checked_at": int(time.time()),
            "latency_ms": int((time.perf_counter() - t0) * 1000),
        }
        return self.health
