# File: server/app/conformal.py
"""Stratified class- and group-conditional conformal gate with safe early exit (Wave 3B)."""
from __future__ import annotations

import json
import logging
import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.aggregator import GROUP_OF, HAZARD_IDS
from app.config import get_settings
from app.sources.vision_clip import DATA_DIR, _verify_sha256

LOG = logging.getLogger("wasteai.conformal")
DEFAULT_CALIB_PATH = DATA_DIR / "conformal_calib.json"
DEFAULT_MIN_EXIT_PROB = 0.55
DEFAULT_MIN_EXIT_MARGIN = 0.15


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample split conformal (1 - alpha) quantile of nonconformity scores."""
    arr = np.asarray(scores, dtype=np.float64).reshape(-1)
    n = len(arr)
    if n == 0 or not 0.0 < alpha < 1.0:
        return 1.0
    k = math.ceil((n + 1) * (1.0 - alpha))
    if k > n:
        return 1.0
    return float(np.sort(arr)[max(0, k - 1)])


def calibrate_stratified(
    probs: np.ndarray,
    labels: np.ndarray,
    categories: list[str],
    temperature: float = 2.35,
    alpha_medical: float = 0.02,
    alpha_hazard: float = 0.02,
    alpha_benign_group: float = 0.08,
    alpha_benign_class: float = 0.05,
    min_exit_prob: float = DEFAULT_MIN_EXIT_PROB,
    min_exit_margin: float = DEFAULT_MIN_EXIT_MARGIN,
) -> dict:
    """Calibrate risk-stratified LAC & group conformal quantiles on a disjoint val split."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    if p.ndim != 2 or p.shape != (len(y), len(categories)) or len(y) == 0:
        raise ValueError("invalid calibration shapes")

    s_cls = 1.0 - p[np.arange(len(y)), y]
    med_mask = np.array([categories[i] == "medical" for i in y])
    haz_mask = np.array([categories[i] in HAZARD_IDS and categories[i] != "medical" for i in y])
    ben_mask = np.array([categories[i] not in HAZARD_IDS for i in y])

    q_medical = conformal_quantile(s_cls[med_mask], alpha_medical)
    q_hazard = conformal_quantile(s_cls[haz_mask], alpha_hazard)
    q_benign = conformal_quantile(s_cls[ben_mask], alpha_benign_class)

    groups = sorted(set(GROUP_OF.values()))
    grp_cols = {g: [i for i, c in enumerate(categories) if GROUP_OF[c] == g] for g in groups}
    p_grp = np.column_stack([p[:, grp_cols[g]].sum(axis=1) for g in groups])
    y_grp = np.array([groups.index(GROUP_OF[categories[i]]) for i in y])
    s_grp = 1.0 - p_grp[np.arange(len(y)), y_grp]
    q_benign_group = conformal_quantile(s_grp[ben_mask], alpha_benign_group)

    q_vec = np.array(
        [q_medical if c == "medical" else (q_hazard if c in HAZARD_IDS else q_benign) for c in categories],
        dtype=np.float64,
    )
    in_set = (1.0 - p) <= q_vec[None, :]
    haz_all = med_mask | haz_mask
    cov_all = float(in_set[np.arange(len(y)), y].mean())
    cov_med = float(in_set[med_mask, y[med_mask]].mean()) if med_mask.any() else 1.0
    cov_haz = float(in_set[haz_all, y[haz_all]].mean()) if haz_all.any() else 1.0
    cov_grp = (
        float(((1.0 - p_grp[ben_mask, y_grp[ben_mask]]) <= q_benign_group).mean())
        if ben_mask.any() else 1.0
    )

    return {
        "_path": "server/data/conformal_calib.json",
        "version": 1,
        "n_val": int(len(y)),
        "temperature": round(float(temperature), 4),
        "categories": list(categories),
        "alphas": {
            "medical": alpha_medical,
            "hazard_other": alpha_hazard,
            "benign_class": alpha_benign_class,
            "benign_group": alpha_benign_group,
        },
        "quantiles": {
            "q_medical": round(q_medical, 6),
            "q_hazard_other": round(q_hazard, 6),
            "q_benign_class": round(q_benign, 6),
            "q_benign_group": round(q_benign_group, 6),
        },
        "min_exit_prob": float(min_exit_prob),
        "min_exit_margin": float(min_exit_margin),
        "val_coverage": {
            "overall": round(cov_all, 4),
            "medical": round(cov_med, 4),
            "all_hazards": round(cov_haz, 4),
            "benign_group": round(cov_grp, 4),
        },
    }


@dataclass(frozen=True)
class ConformalVerdict:
    conformal_set: tuple[str, ...]
    group_set: tuple[str, ...]
    hazard_in_set: bool
    can_early_exit: bool
    top_id: str
    top_prob: float
    margin: float


class ConformalGate:
    """Stratified risk-guarded conformal early-exit gate for Tier 1 -> Tier 4 routing."""

    def __init__(self, calib_path: str | Path | None = None,
                 expected_sha256: str = "", data: dict | None = None) -> None:
        self.calib_path = Path(calib_path) if calib_path else None
        self.expected_sha256 = expected_sha256.strip().lower()
        self._ready = False
        self.q_medical = 1.0
        self.q_hazard_other = 1.0
        self.q_benign_class = 1.0
        self.q_benign_group = 1.0
        self.min_exit_prob = DEFAULT_MIN_EXIT_PROB
        self.min_exit_margin = DEFAULT_MIN_EXIT_MARGIN
        self.categories: tuple[str, ...] = ()
        if data is not None:
            self._bind(data)

    def _bind(self, data: dict) -> None:
        self._ready = False
        try:
            q = data["quantiles"]
            qm = float(q["q_medical"])
            qh = float(q["q_hazard_other"])
            qb = float(q["q_benign_class"])
            qg = float(q["q_benign_group"])
            min_p = float(data.get("min_exit_prob", DEFAULT_MIN_EXIT_PROB))
            min_m = float(data.get("min_exit_margin", DEFAULT_MIN_EXIT_MARGIN))
            cats = tuple(str(c) for c in data.get("categories") or ())
        except Exception:
            return
        vals = (qm, qh, qb, qg, min_p, min_m)
        if not cats or not all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in vals):
            return
        self.q_medical, self.q_hazard_other, self.q_benign_class, self.q_benign_group = qm, qh, qb, qg
        self.min_exit_prob, self.min_exit_margin, self.categories = min_p, min_m, cats
        self._ready = True

    @property
    def ready(self) -> bool:
        return self._ready

    def load(self) -> None:
        if self._ready or self.calib_path is None or not self.calib_path.is_file():
            return
        try:
            _verify_sha256(self.calib_path, self.expected_sha256)
            self._bind(json.loads(self.calib_path.read_text(encoding="utf-8")))
        except Exception as exc:
            LOG.warning("conformal_calib load failed: %s", exc)
            self._ready = False

    @classmethod
    def from_env(cls) -> ConformalGate | None:
        if not get_settings().conformal_v1:
            return None
        path = Path(os.getenv("CONFORMAL_CALIB_PATH") or DEFAULT_CALIB_PATH)
        gate = cls(path, expected_sha256=os.getenv("CONFORMAL_CALIB_SHA256", ""))
        gate.load()
        if not gate.ready:
            LOG.warning("CONFORMAL_V1=true but failed to load %s; early exit disabled", path)
        return gate

    def _q_for(self, cat: str) -> float:
        if cat == "medical":
            return self.q_medical
        if cat in HAZARD_IDS:
            return self.q_hazard_other
        return self.q_benign_class

    def evaluate(self, probs: dict[str, float]) -> ConformalVerdict:
        """Return conformal sets and allow early exit only for clear benign group-singletons."""
        if not self._ready or not probs:
            return ConformalVerdict((), (), True, False, "", 0.0, 0.0)
        clean: dict[str, float] = {}
        for cat, val in probs.items():
            fval = float(val)
            if not math.isfinite(fval) or fval < 0.0:
                return ConformalVerdict((), (), True, False, "", 0.0, 0.0)
            clean[str(cat)] = fval
        if sum(clean.values()) <= 0.0:
            return ConformalVerdict((), (), True, False, "", 0.0, 0.0)

        ranked = sorted(clean.items(), key=lambda kv: (-kv[1], kv[0]))
        top_id, top_prob = ranked[0]
        sec_prob = ranked[1][1] if len(ranked) > 1 else 0.0
        margin = top_prob - sec_prob

        conf_set = tuple(cat for cat, p in ranked if (1.0 - p) <= self._q_for(cat))
        hazard_in_set = any(cat in HAZARD_IDS for cat in conf_set)
        grp_probs: dict[str, float] = {}
        for cat, p in clean.items():
            grp = GROUP_OF.get(cat, "other")
            grp_probs[grp] = grp_probs.get(grp, 0.0) + p
        group_set = tuple(
            grp for grp, pg in sorted(grp_probs.items(), key=lambda kv: (-kv[1], kv[0]))
            if (1.0 - pg) <= self.q_benign_group
        )
        can_exit = (
            not hazard_in_set
            and top_id not in HAZARD_IDS
            and len(group_set) == 1
            and top_prob >= self.min_exit_prob
            and margin >= self.min_exit_margin
        )
        return ConformalVerdict(
            conformal_set=conf_set,
            group_set=group_set,
            hazard_in_set=hazard_in_set,
            can_early_exit=can_exit,
            top_id=top_id,
            top_prob=top_prob,
            margin=margin,
        )
