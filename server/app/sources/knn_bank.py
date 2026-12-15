# File: server/app/sources/knn_bank.py
"""Offline read-only Iraqi visual kNN bank with cosine/margin/vote & hazard gates (Wave 2B)."""
from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np

from app.aggregator import HAZARD_IDS
from app.config import get_settings
from app.sources.vision_clip import DATA_DIR, _verify_sha256
from app.sources.vision_head import OOD_HAZARD_MIN, UNCOVERED_CATS, _norm_vec

LOG = logging.getLogger("wasteai.knn_bank")
DEFAULT_BANK_PATH = DATA_DIR / "local_bank.npz"


def _unpack_unit_matrix(raw_vecs, raw_scale=None) -> np.ndarray | None:
    """Decode float16/float32 or int8+scale prototype matrix into L2-normalized float32."""
    raw = np.asarray(raw_vecs)
    if raw.ndim != 2 or raw.shape[0] <= 0 or raw.shape[1] <= 0:
        return None
    if raw_scale is not None:
        scale = np.asarray(raw_scale, dtype=np.float32).reshape(-1)
        if scale.shape != (raw.shape[0],) or not np.isfinite(scale).all() or not np.all(scale > 0.0):
            return None
        vecs = raw.astype(np.float32) * scale[:, None]
    else:
        vecs = raw.astype(np.float32, copy=True)
    if not np.isfinite(vecs).all():
        return None
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    if not np.all(norms > 1e-6):
        return None
    vecs /= norms
    return np.ascontiguousarray(vecs, dtype=np.float32)


class KnnBank:
    """Read-only dual-indexed cosine kNN prototype bank with hazard safety."""

    def __init__(self, bank_path: str | Path | None = None,
                 expected_sha256: str = "", data: dict | None = None) -> None:
        self.bank_path = Path(bank_path) if bank_path else None
        self.expected_sha256 = expected_sha256.strip().lower()
        self._ready = False
        self._stu_ready = False
        self._vecs = np.empty((0, 0), dtype=np.float32)
        self._stu_vecs = np.empty((0, 0), dtype=np.float32)
        self._stu_mean: np.ndarray | None = None
        self._cat_idx = np.empty(0, dtype=np.int32)
        self._stu_cat_idx = np.empty(0, dtype=np.int32)
        self._categories: tuple[str, ...] = ()
        self._tau = 0.80
        self._min_margin = 0.05
        self._k = 5
        self._min_vote = 0.60
        self._cal_a = 12.0
        self._cal_b = 10.0
        self._cal_c = 0.4
        self._stu_tau = 0.80
        self._stu_min_margin = 0.05
        self._stu_min_vote = 0.60
        self._stu_cal_a = 12.0
        self._stu_cal_b = 10.0
        self._stu_cal_c = 0.4
        if data is not None:
            self._bind(data)

    def _bind(self, data: dict) -> None:
        self._ready = False
        self._stu_ready = False
        self._stu_mean = None
        try:
            vecs = _unpack_unit_matrix(data["vecs"], data.get("vecs_scale"))
            cat_idx = np.asarray(data["cat_idx"], dtype=np.int32).reshape(-1)
            categories = tuple(str(x) for x in data["categories"])
            tau = float(data["tau"])
            min_margin = float(data["min_margin"])
            k = int(data["k"])
            min_vote = float(data["min_vote"])
            cal_a = float(data["cal_a"])
            cal_b = float(data["cal_b"])
            cal_c = float(data["cal_c"])
        except Exception:
            return
        if vecs is None or cat_idx.shape != (vecs.shape[0],) or not categories:
            return
        if int(cat_idx.min()) < 0 or int(cat_idx.max()) >= len(categories):
            return
        scalars = (tau, min_margin, min_vote, cal_a, cal_b, cal_c)
        if k < 1 or not all(np.isfinite(v) for v in scalars):
            return
        self._vecs = vecs
        self._cat_idx = cat_idx
        self._categories = categories
        self._tau, self._min_margin, self._k, self._min_vote = tau, min_margin, k, min_vote
        self._cal_a, self._cal_b, self._cal_c = cal_a, cal_b, cal_c
        self._ready = True
        if "stu_vecs" in data:
            self._bind_student(data)

    def _bind_student(self, data: dict) -> None:
        try:
            svecs = _unpack_unit_matrix(data["stu_vecs"], data.get("stu_vecs_scale"))
            scat_idx = (
                np.asarray(data["stu_cat_idx"], dtype=np.int32).reshape(-1)
                if "stu_cat_idx" in data else self._cat_idx
            )
            stau = float(data.get("stu_tau", self._tau))
            smargin = float(data.get("stu_min_margin", self._min_margin))
            svote = float(data.get("stu_min_vote", self._min_vote))
            sa = float(data.get("stu_cal_a", self._cal_a))
            sb = float(data.get("stu_cal_b", self._cal_b))
            sc = float(data.get("stu_cal_c", self._cal_c))
            smean = (
                np.asarray(data["stu_mean"], dtype=np.float32).reshape(-1)
                if "stu_mean" in data else None
            )
        except Exception:
            return
        if svecs is None or scat_idx.shape != (svecs.shape[0],):
            return
        if smean is not None and (smean.shape != (svecs.shape[1],) or not np.isfinite(smean).all()):
            return
        if int(scat_idx.min()) < 0 or int(scat_idx.max()) >= len(self._categories):
            return
        if not all(np.isfinite(v) for v in (stau, smargin, svote, sa, sb, sc)):
            return
        self._stu_vecs, self._stu_cat_idx, self._stu_mean = svecs, scat_idx, smean
        self._stu_tau, self._stu_min_margin, self._stu_min_vote = stau, smargin, svote
        self._stu_cal_a, self._stu_cal_b, self._stu_cal_c = sa, sb, sc
        self._stu_ready = True

    @property
    def ready(self) -> bool:
        return self._ready

    @property
    def ready_student(self) -> bool:
        return self._stu_ready

    def load(self) -> None:
        if self._ready or self.bank_path is None or not self.bank_path.is_file():
            return
        try:
            _verify_sha256(self.bank_path, self.expected_sha256)
            with np.load(self.bank_path, allow_pickle=False) as npz:
                self._bind({k: npz[k] for k in npz.files})
        except Exception as exc:
            LOG.warning("local_bank load failed: %s", exc)
            self._ready = False

    @classmethod
    def from_env(cls) -> KnnBank | None:
        st = get_settings()
        if not st.knn_enabled:
            return None
        path = Path(os.getenv("KNN_BANK_PATH") or DEFAULT_BANK_PATH)
        bank = cls(path, expected_sha256=os.getenv("KNN_BANK_SHA256", ""))
        bank.load()
        if not bank.ready:
            LOG.warning("KNN_ENABLED=true but failed to load %s; continuing without kNN", path)
        return bank

    def _query_matrix(
        self,
        vecs: np.ndarray,
        cat_idx: np.ndarray,
        x: np.ndarray,
        tau: float,
        min_margin: float,
        min_vote: float,
        cal_a: float,
        cal_b: float,
        cal_c: float,
    ) -> tuple[str, dict[str, float], float, float] | None:
        if x.shape[0] != vecs.shape[1]:
            return None
        sims = vecs @ x
        kk = min(self._k, len(sims))
        if kk == len(sims):
            top_idx = np.argsort(sims)[::-1]
        else:
            cand = np.argpartition(sims, -kk)[-kk:]
            top_idx = cand[np.argsort(sims[cand])[::-1]]
        top_sims = sims[top_idx]
        top_cats = cat_idx[top_idx]
        weights = np.exp((top_sims - top_sims[0]) * 15.0)
        cat_votes: dict[int, float] = {}
        for c_i, wi in zip(top_cats.tolist(), weights.tolist(), strict=True):
            cat_votes[c_i] = cat_votes.get(c_i, 0.0) + wi
        total_w = sum(cat_votes.values()) or 1.0
        best_cat_idx, best_w = max(cat_votes.items(), key=lambda kv: (kv[1], -kv[0]))
        vote_share = best_w / total_w

        sim1 = float(sims[cat_idx == best_cat_idx].max())
        other_mask = cat_idx != best_cat_idx
        sim_other = float(sims[other_mask].max()) if other_mask.any() else 0.0
        margin = sim1 - sim_other
        if sim1 < tau or margin < min_margin or vote_share < min_vote:
            return None

        z = float(np.clip(cal_a * (sim1 - tau) + cal_b * margin + cal_c, -20.0, 20.0))
        conf = float(np.clip(1.0 / (1.0 + np.exp(-z)), 0.55, 0.96))
        best_cat = self._categories[best_cat_idx]
        probs: dict[str, float] = {best_cat: conf}
        rem = 1.0 - conf
        others = {self._categories[c]: v for c, v in cat_votes.items() if c != best_cat_idx}
        if others:
            os_sum = sum(others.values()) or 1.0
            for c, v in others.items():
                probs[c] = rem * (v / os_sum)
        elif len(self._categories) > 1:
            share = rem / (len(self._categories) - 1)
            for c in self._categories:
                if c != best_cat:
                    probs[c] = share
        else:
            probs[best_cat] = 1.0
        return best_cat, probs, sim1, margin

    def query_student(
        self, emb_student: np.ndarray | None,
    ) -> tuple[str, dict[str, float], float, float] | None:
        """Query Tier-1 1024-d student index before ConformalGate Early Exit (< 2 ms)."""
        if not self._stu_ready or emb_student is None:
            return None
        e = np.asarray(emb_student, dtype=np.float32).reshape(-1)
        if e.shape[0] != self._stu_vecs.shape[1] or not np.isfinite(e).all() or np.linalg.norm(e) <= 1e-6:
            return None
        u = _norm_vec(e)
        if self._stu_mean is not None:
            c = u - self._stu_mean
            if np.linalg.norm(c) <= 1e-6:
                return None
            u = _norm_vec(c)
        return self._query_matrix(
            self._stu_vecs, self._stu_cat_idx, u,
            self._stu_tau, self._stu_min_margin, self._stu_min_vote,
            self._stu_cal_a, self._stu_cal_b, self._stu_cal_c,
        )

    def query(
        self, emb_clip: np.ndarray | None, emb_local: np.ndarray | None
    ) -> tuple[str, dict[str, float], float, float] | None:
        """Return (best_cat, probs, sim1, margin) when cosine, margin, and vote gates pass."""
        if not self._ready or emb_clip is None or emb_local is None:
            return None
        e1 = np.asarray(emb_clip, dtype=np.float32).reshape(-1)
        e2 = np.asarray(emb_local, dtype=np.float32).reshape(-1)
        if not (np.isfinite(e1).all() and np.isfinite(e2).all()):
            return None
        if np.linalg.norm(e1) <= 1e-6 or np.linalg.norm(e2) <= 1e-6:
            return None
        x = _norm_vec(np.concatenate([_norm_vec(e1), _norm_vec(e2)]))
        return self._query_matrix(
            self._vecs, self._cat_idx, x,
            self._tau, self._min_margin, self._min_vote,
            self._cal_a, self._cal_b, self._cal_c,
        )

    def overrides_sup_head(self, match: tuple[str, dict[str, float], float, float] | None) -> bool:
        """True when a verified kNN match is an uncovered or hazard class."""
        return match is not None and (match[0] in UNCOVERED_CATS or match[0] in HAZARD_IDS)

    def blend(
        self,
        match: tuple[str, dict[str, float], float, float] | None,
        cur_clip: dict[str, float],
        cur_local: dict[str, float],
        zs_clip: dict[str, float],
        zs_local: dict[str, float],
        alpha: float,
    ) -> tuple[dict[str, float], dict[str, float]] | None:
        """Apply hazard safety veto and blend kNN distribution into both local sources."""
        if not self._ready or match is None or alpha <= 0.0 or not cur_clip or not cur_local:
            return None
        best_cat, p_knn, _, _ = match
        for h in HAZARD_IDS:
            if max(zs_clip.get(h, 0.0), zs_local.get(h, 0.0)) >= OOD_HAZARD_MIN and best_cat != h:
                return None
        out = []
        for cur in (cur_clip, cur_local):
            raw = {
                k: (1.0 - alpha) * cur.get(k, 0.0) + alpha * p_knn.get(k, 0.0)
                for k in set(cur) | set(p_knn)
            }
            total = sum(raw.values()) or 1.0
            out.append({k: v / total for k, v in raw.items() if v / total > 1e-4})
        return out[0], out[1]
