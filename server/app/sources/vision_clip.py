# File: server/app/sources/vision_clip.py
"""Zero-shot image-text ONNX source (A40, upgraded for Dual-Giant ARM64 ensemble + sublabels)."""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image

from app.config import get_settings
from app.imaging import PreparedImage
from app.sources.base import Source, SourceResult

_CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
_CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
_SIGLIP_MEAN = np.array([0.5, 0.5, 0.5], dtype=np.float32)
_SIGLIP_STD = np.array([0.5, 0.5, 0.5], dtype=np.float32)
_UNIT_MEAN = np.array([0.0, 0.0, 0.0], dtype=np.float32)
_UNIT_STD = np.array([1.0, 1.0, 1.0], dtype=np.float32)
DATA_DIR = Path(__file__).resolve().parents[2] / "data"
DEFAULT_TEXT_PATH = DATA_DIR / "clip_text.json"
DEFAULT_SUBLABELS_META = DATA_DIR / "sublabels.json"
DEFAULT_SUBLABEL_ALPHA = 0.60


class ClipError(Exception):
    pass


def _verify_sha256(path: Path, expected: str) -> None:
    """Fail closed if an expected SHA-256 hex digest is configured and mismatches."""
    exp = expected.strip().lower()
    if not exp:
        return
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    if h.hexdigest().lower() != exp:
        raise ClipError("sha256_mismatch")


def _letterbox(img: Image.Image, size: int, fill: tuple[int, int, int]) -> Image.Image:
    """Resize preserving aspect ratio and pad symmetrically to (size, size)."""
    if img.mode != "RGB":
        img = img.convert("RGB")
    if img.width == size and img.height == size:
        return img
    scale = min(size / img.width, size / img.height)
    nw = max(1, round(img.width * scale))
    nh = max(1, round(img.height * scale))
    resized = img.resize((nw, nh), Image.Resampling.BICUBIC)
    canvas = Image.new("RGB", (size, size), fill)
    canvas.paste(resized, ((size - nw) // 2, (size - nh) // 2))
    return canvas


def enabled_by_env(prefix: str = "CLIP") -> bool:
    return os.getenv(f"{prefix}_ENABLED", "false").strip().lower() in ("1", "true", "yes", "on")


def load_text_vectors(path: str | Path) -> tuple[list[str], np.ndarray]:
    """clip_text.json -> (category ids, matrix [n, dim], rows L2-normalized)."""
    data = json.loads(Path(path).read_text("utf-8"))
    cats = data.get("categories") or {}
    if not cats:
        raise ClipError("clip_text.json has no categories")
    ids = sorted(cats)
    mat = np.asarray([cats[c] for c in ids], dtype=np.float32)
    mat /= np.linalg.norm(mat, axis=1, keepdims=True) + 1e-12
    return ids, mat


def load_sublabels(npz_path: str | Path | None, meta_path: str | Path = DEFAULT_SUBLABELS_META):
    """Load optional sublabels matrix + metadata; returns (items, mat) or ([], None)."""
    p_meta = Path(meta_path)
    p_npz = Path(npz_path) if npz_path else None
    if not p_meta.is_file() or p_npz is None or not p_npz.is_file():
        return [], None
    items = json.loads(p_meta.read_text("utf-8")).get("items") or []
    mat = np.load(p_npz)["mat"].astype(np.float32)
    if len(items) != len(mat):
        return [], None
    mat /= np.linalg.norm(mat, axis=1, keepdims=True) + 1e-12
    return items, mat


def zero_shot(embedding: np.ndarray, ids: list[str], mat: np.ndarray,
              temperature: float = 100.0, k: int = 5) -> list[dict]:
    """Cosine similarity to every category, softmax with fixed temperature, top-k."""
    e = np.asarray(embedding, dtype=np.float32).reshape(-1)
    if not np.isfinite(e).all():
        raise ClipError("nan_output")
    e = e / (np.linalg.norm(e) + 1e-12)
    logits = temperature * (mat @ e)
    p = np.exp(logits - logits.max())
    p /= p.sum()
    idx = np.argsort(p)[::-1][: min(k, len(ids))]
    return [{"label": ids[i], "score": round(float(p[i]), 4)} for i in idx]


def zero_shot_hybrid(
    embedding: np.ndarray,
    ids: list[str],
    mat: np.ndarray,
    sub_items: list[dict],
    sub_mat: np.ndarray | None,
    temperature: float = 100.0,
    alpha: float = DEFAULT_SUBLABEL_ALPHA,
    k: int = 5,
) -> list[dict]:
    """Blend category centroid cosine similarity with max per-category sublabel similarity."""
    if not sub_items or sub_mat is None or alpha >= 1.0:
        return zero_shot(embedding, ids, mat, temperature, k)
    e = np.asarray(embedding, dtype=np.float32).reshape(-1)
    if not np.isfinite(e).all():
        raise ClipError("nan_output")
    if e.shape[0] != sub_mat.shape[1]:
        return zero_shot(embedding, ids, mat, temperature, k)
    e = e / (np.linalg.norm(e) + 1e-12)
    c_sims = mat @ e
    s_sims = sub_mat @ e
    cat_sub: dict[str, float] = {}
    for i, it in enumerate(sub_items):
        cat = it["cat"]
        sc = float(s_sims[i])
        if cat not in cat_sub or sc > cat_sub[cat]:
            cat_sub[cat] = sc
    blended = np.array(
        [
            (alpha * float(c_sims[i]) + (1.0 - alpha) * cat_sub[ids[i]])
            if ids[i] in cat_sub
            else float(c_sims[i])
            for i in range(len(ids))
        ],
        dtype=np.float32,
    )
    logits = temperature * blended
    p = np.exp(logits - logits.max())
    p /= p.sum()
    idx = np.argsort(p)[::-1][: min(k, len(ids))]
    return [{"label": ids[i], "score": round(float(p[i]), 4)} for i in idx]


def match_sublabels(embedding: np.ndarray, items: list[dict], mat: np.ndarray | None,
                    target_cats: set[str] | None = None) -> dict[str, dict]:
    """Best granular sub-label per category in <2ms dot product on the already computed image vector."""
    if not items or mat is None:
        return {}
    e = np.asarray(embedding, dtype=np.float32).reshape(-1)
    if not np.isfinite(e).all() or e.shape[0] != mat.shape[1]:
        return {}
    e = e / (np.linalg.norm(e) + 1e-12)
    sims = mat @ e
    best: dict[str, tuple[float, dict]] = {}
    for i, it in enumerate(items):
        cat = it["cat"]
        if target_cats is not None and cat not in target_cats:
            continue
        sc = float(sims[i])
        if cat not in best or sc > best[cat][0]:
            best[cat] = (sc, it)
    return {cat: it for cat, (_, it) in best.items()}


class VisionClip(Source):
    def __init__(self, model_path: str | None, ids: list[str], mat: np.ndarray,
                 size: int = 224, norm: str = "clip", temperature: float = 100.0,
                 threads: int = 1, name: str = "clip", session=None,
                 sub_items: list[dict] | None = None, sub_mat: np.ndarray | None = None,
                 sublabel_alpha: float = DEFAULT_SUBLABEL_ALPHA,
                 expected_sha256: str = "", letterbox: bool = True) -> None:
        self.name = name
        self.model_path, self.ids, self.mat = model_path, ids, mat
        self.expected_sha256 = expected_sha256.strip().lower()
        self.letterbox = bool(letterbox)
        self.size, self.norm = int(size), norm.strip().lower()
        self.temperature, self.threads = float(temperature), max(1, int(threads))
        self._session = session
        self._input_name = ""
        self._output_name = ""
        self._sub_items = sub_items or []
        self._sub_mat = sub_mat
        self.sublabel_alpha = float(sublabel_alpha)
        if self.norm == "siglip":
            mean_std = (_SIGLIP_MEAN, _SIGLIP_STD)
        elif self.norm == "unit":
            mean_std = (_UNIT_MEAN, _UNIT_STD)
        else:
            mean_std = (_CLIP_MEAN, _CLIP_STD)
        self._mean, self._std = mean_std
        self._pad_rgb = tuple(int(round(float(m) * 255)) for m in self._mean)
        self.health = {"status": "down", "reason": "not_loaded", "checked_at": None, "latency_ms": None}
        if session is not None:
            self._bind()

    @classmethod
    def from_env(cls, prefix: str = "CLIP", name: str = "clip") -> VisionClip | None:
        """None unless <PREFIX>_ENABLED=true; supports CLIP and CLIP2."""
        if not enabled_by_env(prefix):
            return None
        is_main = prefix == "CLIP"
        default_txt = DEFAULT_TEXT_PATH if is_main else DEFAULT_TEXT_PATH.with_name("clip2_text.json")
        default_sub = DATA_DIR / ("sublabels_clip.npz" if is_main else "sublabels_clip2.npz")
        ids, mat = load_text_vectors(os.getenv(f"{prefix}_TEXT_PATH") or default_txt)
        sub_items, sub_mat = load_sublabels(os.getenv(f"{prefix}_SUBLABELS_PATH") or default_sub)
        env_lb = os.getenv("PREPROC_LETTERBOX")
        letterbox = (
            env_lb.strip().lower() in ("1", "true", "yes", "on")
            if env_lb is not None
            else get_settings().preproc_letterbox
        )
        return cls(
            os.getenv(f"{prefix}_MODEL_PATH"),
            ids,
            mat,
            size=int(os.getenv(f"{prefix}_SIZE", "224")),
            norm=os.getenv(f"{prefix}_NORM", "clip"),
            temperature=float(os.getenv(f"{prefix}_TEMP", "100")),
            threads=int(os.getenv(f"{prefix}_THREADS", "1")),
            name=name,
            sub_items=sub_items,
            sub_mat=sub_mat,
            sublabel_alpha=float(os.getenv(f"{prefix}_SUBLABEL_ALPHA", str(DEFAULT_SUBLABEL_ALPHA))),
            expected_sha256=os.getenv(f"{prefix}_MODEL_SHA256", ""),
            letterbox=letterbox,
        )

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
            raise ClipError(f"model file not found: {self.model_path}")
        _verify_sha256(resolved, self.expected_sha256)
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self.threads
        opts.inter_op_num_threads = 1
        self._session = ort.InferenceSession(str(resolved), sess_options=opts,
                                             providers=["CPUExecutionProvider"])
        self._bind()

    def _bind(self) -> None:
        self._input_name = self._session.get_inputs()[0].name
        outs = self._session.get_outputs() if hasattr(self._session, "get_outputs") else []
        chosen = next((o.name for o in outs if o.name in ("pooler_output", "image_embeds")), None)
        if chosen is None and outs:
            chosen = next((o.name for o in outs if len(o.shape) == 2), outs[0].name)
        self._output_name = chosen or ""
        self.health = {"status": "up", "reason": "loaded", "checked_at": None, "latency_ms": None}

    def mark_down(self, reason: str) -> None:
        self.health = {"status": "down", "reason": reason, "checked_at": int(time.time()),
                       "latency_ms": None}

    def _preprocess(self, prepared: PreparedImage) -> np.ndarray:
        img = (
            _letterbox(prepared.image, self.size, self._pad_rgb)
            if self.letterbox
            else prepared.image.resize((self.size, self.size))
        )
        arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = ((arr - self._mean) / self._std).transpose(2, 0, 1)
        return np.ascontiguousarray(arr[np.newaxis, ...], dtype=np.float32)

    def _embed(self, prepared: PreparedImage) -> np.ndarray:
        out_names = [self._output_name] if self._output_name else None
        return np.asarray(self._session.run(out_names, {self._input_name: self._preprocess(prepared)})[0])

    def _infer(self, prepared: PreparedImage) -> list[dict]:
        return zero_shot_hybrid(
            self._embed(prepared), self.ids, self.mat,
            self._sub_items, self._sub_mat, self.temperature, self.sublabel_alpha,
        )

    def _infer_full(self, prepared: PreparedImage) -> tuple[list[dict], dict[str, dict], np.ndarray]:
        emb = self._embed(prepared)
        top = zero_shot_hybrid(
            emb, self.ids, self.mat,
            self._sub_items, self._sub_mat, self.temperature, self.sublabel_alpha,
        )
        subs = match_sublabels(emb, self._sub_items, self._sub_mat, {t["label"] for t in top})
        return top, subs, emb

    def _infer_with_sublabels(self, prepared: PreparedImage) -> tuple[list[dict], dict[str, dict]]:
        top, subs, _ = self._infer_full(prepared)
        return top, subs

    def selftest(self) -> dict:
        """One real inference on a generated image; checks dimension, NaN and probabilities."""
        t0 = time.perf_counter()
        reason = "ok"
        if not self.ready:
            reason = "model_not_loaded"
        else:
            try:
                img = Image.linear_gradient("L").resize((self.size, self.size)).convert("RGB")
                top = self._infer(PreparedImage(img, "selftest"))
                if not top or not 0.0 < sum(t["score"] for t in top) <= 1.01:
                    reason = "bad_probabilities"
            except Exception as exc:
                reason = f"inference_error:{type(exc).__name__}"
        self.health = {"status": "up" if reason == "ok" else "down", "reason": reason,
                       "checked_at": int(time.time()),
                       "latency_ms": int((time.perf_counter() - t0) * 1000)}
        return self.health

    async def classify(self, prepared: PreparedImage) -> SourceResult:
        if not self.ready:
            return SourceResult(self.name, False, error="model_not_loaded")
        try:
            top = await asyncio.to_thread(self._infer, prepared)
        except Exception as exc:
            return SourceResult(self.name, False, error=type(exc).__name__)
        return SourceResult(self.name, True, top)

    async def classify_rich(self, prepared: PreparedImage) -> tuple[SourceResult, dict[str, dict]]:
        """Classify and also return best granular sub-label per top category."""
        res, subs, _ = await self.embed_and_classify(prepared)
        return res, subs

    async def embed_and_classify(
        self, prepared: PreparedImage
    ) -> tuple[SourceResult, dict[str, dict], np.ndarray | None]:
        """Classify once and return (result, sublabels, raw_embedding) without double inference."""
        if not self.ready:
            return SourceResult(self.name, False, error="model_not_loaded"), {}, None
        try:
            top, subs, emb = await asyncio.to_thread(self._infer_full, prepared)
        except Exception as exc:
            return SourceResult(self.name, False, error=type(exc).__name__), {}, None
        return SourceResult(self.name, True, top), subs, emb
