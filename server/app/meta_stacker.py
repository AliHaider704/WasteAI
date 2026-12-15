# File: server/app/meta_stacker.py
"""Pure-NumPy context-gated meta-stacker with non-overridable hazard safety veto (Gen-2 Wave 3)."""
from __future__ import annotations

import logging
import math
import os
from pathlib import Path

import numpy as np

from app.aggregator import HAZARD_IDS
from app.config import get_settings
from app.sources.vision_clip import DATA_DIR, _verify_sha256
from app.sources.vision_head import OOD_HAZARD_MIN

LOG = logging.getLogger("wasteai.meta_stacker")
DEFAULT_STACKER_PATH = DATA_DIR / "meta_stacker.npz"
EPS = 1e-5
N_CTX = 15
N_FEAT = 12


def _dict_to_vec(
    scores: dict[str, float] | None, cat_idx: dict[str, int], n_cls: int
) -> tuple[np.ndarray, bool]:
    vec = np.zeros(n_cls, dtype=np.float64)
    if not scores:
        return vec, False
    for k, v in scores.items():
        idx = cat_idx.get(str(k))
        if idx is None:
            continue
        fv = float(v)
        if not math.isfinite(fv) or fv < 0.0:
            return np.zeros(n_cls, dtype=np.float64), False
        vec[idx] = fv
    total = float(vec.sum())
    if total <= 1e-8 or not np.isfinite(total):
        return np.zeros(n_cls, dtype=np.float64), False
    return vec / total, True


def _ent_and_margin(vec: np.ndarray, present: bool, log_c: float) -> tuple[float, float]:
    if not present:
        return 1.0, 0.0
    p = np.clip(vec, 1e-8, 1.0)
    ent = float(-(p * np.log(p)).sum() / max(log_c, 1e-6))
    top2 = np.partition(vec, -2)[-2:] if vec.size >= 2 else vec
    margin = float(top2.max() - top2.min()) if vec.size >= 2 else float(vec[0])
    return max(0.0, min(1.0, ent)), max(0.0, min(1.0, margin))


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max()
    e = np.exp(np.clip(z, -40.0, 40.0))
    s = float(e.sum())
    return e / s if s > 0.0 else np.full_like(e, 1.0 / len(e))


def build_features(
    categories: tuple[str, ...],
    cat_idx: dict[str, int],
    stu_probs: dict[str, float],
    zs_clip: dict[str, float],
    zs_local: dict[str, float],
    sup_probs: dict[str, float] | None = None,
    knn_match: tuple | None = None,
    ocr_probs: dict[str, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, float], dict[str, float]]:
    """Build class-equivariant context vector u (15,) and per-class feature tensor F (12, C)."""
    n_cls = len(categories)
    log_c = math.log(max(2, n_cls))
    knn_p = (
        dict(knn_match[1])
        if knn_match is not None and len(knn_match) >= 2 and isinstance(knn_match[1], dict)
        else {}
    )
    knn_sim = float(knn_match[2]) if knn_match is not None and len(knn_match) >= 3 else 0.0
    knn_mrg = float(knn_match[3]) if knn_match is not None and len(knn_match) >= 4 else 0.0
    ocr_d = dict(ocr_probs or {})

    ps, ok_s = _dict_to_vec(stu_probs, cat_idx, n_cls)
    pc, ok_c = _dict_to_vec(zs_clip, cat_idx, n_cls)
    pl, ok_l = _dict_to_vec(zs_local, cat_idx, n_cls)
    psup, ok_sup = _dict_to_vec(sup_probs, cat_idx, n_cls)
    pk, ok_k = _dict_to_vec(knn_p, cat_idx, n_cls)
    po, ok_o = _dict_to_vec(ocr_d, cat_idx, n_cls)

    p_rows = np.vstack([ps, pc, pl, psup, pk, po])
    oks = (ok_s, ok_c, ok_l, ok_sup, ok_k, ok_o)
    l_rows = np.zeros_like(p_rows)
    for i, ok in enumerate(oks):
        if ok:
            l_rows[i] = np.log(np.clip(p_rows[i], EPS, 1.0))
    f_mat = np.vstack([l_rows, p_rows])

    hs, ms = _ent_and_margin(ps, ok_s, log_c)
    hc, mc = _ent_and_margin(pc, ok_c, log_c)
    hl, ml = _ent_and_margin(pl, ok_l, log_c)
    agr_sc = float(ok_s and ok_c and int(np.argmax(ps)) == int(np.argmax(pc)))
    agr_sl = float(ok_s and ok_l and int(np.argmax(ps)) == int(np.argmax(pl)))
    agr_cl = float(ok_c and ok_l and int(np.argmax(pc)) == int(np.argmax(pl)))
    u = np.array([
        1.0, hs, ms, hc, mc, hl, ml,
        float(ok_k), knn_sim if ok_k else 0.0, knn_mrg if ok_k else 0.0,
        float(ok_sup), float(ok_o), agr_sc, agr_sl, agr_cl,
    ], dtype=np.float64)
    return u, f_mat, knn_p, ocr_d


def apply_hazard_veto(
    probs: np.ndarray,
    categories: tuple[str, ...],
    stu_probs: dict[str, float],
    zs_clip: dict[str, float],
    zs_local: dict[str, float],
    knn_p: dict[str, float],
    ocr_p: dict[str, float],
) -> np.ndarray:
    """Enforce non-overridable OOD_HAZARD_MIN=0.25 & benign-student Tier-4 0.12 hazard floor."""
    out = np.asarray(probs, dtype=np.float64).copy()
    top_stu = max(stu_probs.items(), key=lambda kv: (kv[1], kv[0]))[0] if stu_probs else ""
    benign_stu = top_stu not in HAZARD_IDS
    bumped = np.zeros(len(categories), dtype=bool)
    for i, cat in enumerate(categories):
        if cat not in HAZARD_IDS:
            continue
        t4_peak = max(float(zs_clip.get(cat, 0.0)), float(zs_local.get(cat, 0.0)))
        raw_peak = max(
            float(stu_probs.get(cat, 0.0)),
            t4_peak,
            float(knn_p.get(cat, 0.0)),
            float(ocr_p.get(cat, 0.0)),
        )
        triggered = (
            raw_peak >= OOD_HAZARD_MIN
            or (benign_stu and t4_peak >= 0.12)
            or float(ocr_p.get(cat, 0.0)) >= 0.50
        )
        if triggered and out[i] < raw_peak:
            out[i] = raw_peak
            bumped[i] = True
    if bumped.any():
        b_sum = float(out[bumped].sum())
        other = ~bumped
        o_sum = float(out[other].sum())
        if b_sum >= 1.0 or o_sum <= 0.0:
            out[other] = 0.0
            out[bumped] /= b_sum or 1.0
        else:
            out[other] *= (1.0 - b_sum) / o_sum
    return out


class MetaStacker:
    """Calibrated context-gated Tier-4 Meta-Stacker (zero torch, < 0.2 ms CPU)."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        expected_sha256: str = "",
        data: dict | None = None,
    ) -> None:
        self.model_path = Path(model_path) if model_path else None
        self.expected_sha256 = expected_sha256.strip().lower()
        self._ready = False
        self._categories: tuple[str, ...] = ()
        self._cat_idx: dict[str, int] = {}
        self._W = np.zeros((N_CTX, N_FEAT), dtype=np.float64)
        self._temp = 1.0
        if data is not None:
            self._bind(data)

    def _bind(self, data: dict) -> None:
        self._ready = False
        try:
            cats = tuple(str(c) for c in data["categories"])
            w = np.asarray(data["W"], dtype=np.float64)
            temp = float(data.get("temperature", 1.0))
        except Exception:
            return
        if not cats or w.shape != (N_CTX, N_FEAT):
            return
        if not np.isfinite(w).all() or not math.isfinite(temp) or temp <= 0.0:
            return
        self._categories = cats
        self._cat_idx = {c: i for i, c in enumerate(cats)}
        self._W = np.ascontiguousarray(w, dtype=np.float64)
        self._temp = temp
        self._ready = True

    @property
    def ready(self) -> bool:
        return self._ready

    def load(self) -> None:
        if self._ready or self.model_path is None or not self.model_path.is_file():
            return
        try:
            _verify_sha256(self.model_path, self.expected_sha256)
            with np.load(self.model_path, allow_pickle=False) as npz:
                self._bind({k: npz[k] for k in npz.files})
        except Exception as exc:
            LOG.warning("meta_stacker load failed: %s", exc)
            self._ready = False

    @classmethod
    def from_env(cls) -> MetaStacker | None:
        if not get_settings().meta_stacker_enabled:
            return None
        path = Path(os.getenv("META_STACKER_PATH") or DEFAULT_STACKER_PATH)
        ms = cls(path, expected_sha256=os.getenv("META_STACKER_SHA256", ""))
        ms.load()
        if not ms.ready:
            LOG.warning("META_STACKER_ENABLED=true but failed to load %s", path)
        return ms

    def fuse(
        self,
        stu_probs: dict[str, float],
        zs_clip: dict[str, float],
        zs_local: dict[str, float],
        sup_probs: dict[str, float] | None = None,
        knn_match: tuple | None = None,
        ocr_probs: dict[str, float] | None = None,
    ) -> dict[str, float] | None:
        """Fuse Tier-1 + Tier-4 + kNN + OCR distributions into calibrated class probabilities."""
        if not self._ready or not (stu_probs or zs_clip or zs_local):
            return None
        top_stu = max(stu_probs.items(), key=lambda kv: (kv[1], kv[0]))[0] if stu_probs else ""
        ocr_haz = any(float((ocr_probs or {}).get(h, 0.0)) >= 0.50 for h in HAZARD_IDS)
        if top_stu not in HAZARD_IDS and not ocr_haz:
            t4_peak = max(
                (max(float(zs_clip.get(h, 0.0)), float(zs_local.get(h, 0.0))) for h in HAZARD_IDS),
                default=0.0,
            )
            if t4_peak >= 0.12:
                return None
        u, f_mat, knn_p, ocr_d = build_features(
            self._categories, self._cat_idx,
            stu_probs, zs_clip, zs_local, sup_probs, knn_match, ocr_probs,
        )
        gates = u @ self._W
        logits = (gates @ f_mat) / self._temp
        probs = _softmax(logits)
        safe = apply_hazard_veto(
            probs, self._categories, stu_probs, zs_clip, zs_local, knn_p, ocr_d
        )
        return {
            c: float(safe[i])
            for i, c in enumerate(self._categories)
            if safe[i] > 1e-4
        }
