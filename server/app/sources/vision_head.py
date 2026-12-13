# File: server/app/sources/vision_head.py
"""Pure-NumPy supervised domain head with 2-prong OOD abstention and hazard protection (Wave 2A)."""
from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np

from app.aggregator import HAZARD_IDS
from app.config import get_settings
from app.sources.vision_clip import DATA_DIR, _verify_sha256

LOG = logging.getLogger("wasteai.vision_head")
DEFAULT_HEAD_PATH = DATA_DIR / "sup_head.npz"
DOMAIN_TO_CATS: dict[str, tuple[str, ...]] = {
    "battery": ("battery",),
    "biological": ("organic_food",),
    "cardboard": ("cardboard",),
    "glass": ("glass",),
    "metal": ("metal_aluminum", "metal_steel", "metal_other"),
    "paper": ("paper",),
    "plastic": (
        "plastic_pet", "plastic_hdpe", "plastic_pvc", "plastic_ldpe",
        "plastic_pp", "plastic_ps", "plastic_other", "plastic_unknown",
    ),
    "textile": ("textile",),
    "trash": ("general_residual",),
}
UNCOVERED_CATS = frozenset({
    "carton_beverage", "wood", "construction", "organic_garden",
    "hazardous_chemical", "medical", "ewaste_small", "ewaste_large",
})
OOD_HAZARD_MIN = 0.25


def _norm_vec(v: np.ndarray) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float32).reshape(-1)
    return arr / (np.linalg.norm(arr) + 1e-12)


class VisionHead:
    """Supervised 9-domain MLP/Linear head projected to 26 WasteAI categories."""

    def __init__(self, weights_path: str | Path | None = None,
                 expected_sha256: str = "", data: dict | None = None) -> None:
        self.weights_path = Path(weights_path) if weights_path else None
        self.expected_sha256 = expected_sha256.strip().lower()
        self._ready = False
        self._arch = ""
        self._domains: tuple[str, ...] = ()
        self._centroids = np.empty((0, 0), dtype=np.float32)
        self._w1 = self._b1 = self._w2 = self._b2 = np.empty(0, dtype=np.float32)
        self._t_sup = 1.0
        self._ood_cos_min = 0.0
        self._ood_prob_min = 0.0
        if data is not None:
            self._bind(data)

    def _bind(self, data: dict) -> None:
        self._arch = str(data["arch"])
        self._domains = tuple(str(x) for x in data["domains"])
        cents = np.asarray(data["centroids"], dtype=np.float32)
        cents /= np.linalg.norm(cents, axis=1, keepdims=True) + 1e-12
        self._centroids = cents
        self._w1 = np.asarray(data["w1"], dtype=np.float32)
        self._b1 = np.asarray(data["b1"], dtype=np.float32)
        if self._arch == "mlp":
            self._w2 = np.asarray(data["w2"], dtype=np.float32)
            self._b2 = np.asarray(data["b2"], dtype=np.float32)
        self._t_sup = max(1e-3, float(data["t_sup"]))
        self._ood_cos_min = float(data["ood_cos_min"])
        self._ood_prob_min = float(data["ood_prob_min"])
        n_cls = len(self._domains)
        if not n_cls or not (set(self._domains) <= set(DOMAIN_TO_CATS)):
            return
        if self._centroids.ndim != 2 or self._centroids.shape[0] != n_cls:
            return
        in_dim = self._centroids.shape[1]
        if self._w1.ndim != 2 or self._w1.shape[1] != in_dim or self._b1.shape != (self._w1.shape[0],):
            return
        arrays = [self._centroids, self._w1, self._b1]
        if self._arch == "mlp":
            if self._w2.shape != (n_cls, self._w1.shape[0]) or self._b2.shape != (n_cls,):
                return
            arrays.extend([self._w2, self._b2])
        elif self._w1.shape[0] != n_cls:
            return
        if not all(np.isfinite(a).all() for a in arrays):
            return
        if not all(np.isfinite(v) for v in (self._t_sup, self._ood_cos_min, self._ood_prob_min)):
            return
        self._ready = True

    @property
    def ready(self) -> bool:
        return self._ready

    def load(self) -> None:
        if self._ready or self.weights_path is None or not self.weights_path.is_file():
            return
        try:
            _verify_sha256(self.weights_path, self.expected_sha256)
            with np.load(self.weights_path, allow_pickle=False) as npz:
                self._bind({k: npz[k] for k in npz.files})
        except Exception as exc:
            LOG.warning("sup_head load failed: %s", exc)
            self._ready = False

    @classmethod
    def from_env(cls) -> VisionHead | None:
        st = get_settings()
        if not st.sup_head_enabled:
            return None
        path = Path(os.getenv("SUP_HEAD_PATH") or DEFAULT_HEAD_PATH)
        head = cls(path, expected_sha256=os.getenv("SUP_HEAD_SHA256", ""))
        head.load()
        if not head.ready:
            LOG.warning("SUP_HEAD_ENABLED=true but failed to load %s; falling back to zero-shot", path)
        return head

    def predict_domains(self, emb_clip: np.ndarray, emb_local: np.ndarray) -> np.ndarray | None:
        """Concatenate L2-normalized dual embeddings and classify with Prong 1 OOD gates."""
        if not self._ready or emb_clip is None or emb_local is None:
            return None
        e1, e2 = np.asarray(emb_clip, dtype=np.float32), np.asarray(emb_local, dtype=np.float32)
        if not (np.isfinite(e1).all() and np.isfinite(e2).all()):
            return None
        x = _norm_vec(np.concatenate([_norm_vec(e1), _norm_vec(e2)]))
        if x.shape[0] != self._centroids.shape[1]:
            return None
        if float(np.max(self._centroids @ x)) < self._ood_cos_min:
            return None
        logits = (self._w1 @ x + self._b1) if self._arch != "mlp" else (
            self._w2 @ np.maximum(0.0, self._w1 @ x + self._b1) + self._b2
        )
        scaled = logits / self._t_sup
        p = np.exp(scaled - scaled.max())
        p /= p.sum()
        if float(p.max()) < self._ood_prob_min:
            return None
        return p

    def project_to_26(self, p9: np.ndarray, zs: dict[str, float]) -> dict[str, float]:
        """Project 9 domain probabilities to 26 categories, splitting resins/metals by zero-shot."""
        out: dict[str, float] = {}
        for i, dom in enumerate(self._domains):
            prob = float(p9[i])
            cats = DOMAIN_TO_CATS[dom]
            if len(cats) == 1:
                out[cats[0]] = prob
            else:
                zsum = sum(zs.get(c, 0.0) for c in cats)
                for c in cats:
                    out[c] = prob * (zs.get(c, 0.0) / zsum if zsum > 1e-8 else 1.0 / len(cats))
        return out

    def blend(self, emb_clip: np.ndarray | None, emb_local: np.ndarray | None,
              zs_clip: dict[str, float], zs_local: dict[str, float],
              alpha: float) -> tuple[dict[str, float], dict[str, float]] | None:
        """Apply Prong 1+2 OOD/hazard gates and blend supervised projection into both local sources."""
        if not self._ready or alpha <= 0.0 or not zs_clip or not zs_local:
            return None
        if emb_clip is None or emb_local is None:
            return None
        top_c = max(zs_clip.items(), key=lambda kv: (kv[1], kv[0]))[0]
        top_l = max(zs_local.items(), key=lambda kv: (kv[1], kv[0]))[0]
        if top_c in UNCOVERED_CATS and top_l in UNCOVERED_CATS:
            return None
        p9 = self.predict_domains(emb_clip, emb_local)
        if p9 is None:
            return None
        sup_dom = self._domains[int(np.argmax(p9))]
        for h in HAZARD_IDS:
            if max(zs_clip.get(h, 0.0), zs_local.get(h, 0.0)) >= OOD_HAZARD_MIN and (
                h in UNCOVERED_CATS or sup_dom != "battery"
            ):
                return None
        out = []
        for zs in (zs_clip, zs_local):
            sup = self.project_to_26(p9, zs)
            raw = {k: (1.0 - alpha) * zs.get(k, 0.0) + alpha * sup.get(k, 0.0) for k in set(zs) | set(sup)}
            total = sum(raw.values()) or 1.0
            out.append({k: v / total for k, v in raw.items() if v / total > 1e-4})
        return out[0], out[1]
