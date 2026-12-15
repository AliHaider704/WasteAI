# File: server/tests/test_gen2_wave1_router.py
"""Tests for Gen-2 Wave 1 dual-indexed kNN (int8+stu), Pre-Exit routing, and ARM64 selector."""
from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from app import catalog
from app.config import get_settings
from app.conformal import ConformalGate
from app.imaging import PreparedImage
from app.orchestrator import Orchestrator
from app.sources.base import SourceResult
from app.sources.knn_bank import KnnBank, _unpack_unit_matrix
from app.sources.vision_student import VisionStudent

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import bench_arm64_gen2 as barm  # noqa: E402


@pytest.fixture(autouse=True)
def _reset_settings():
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def _cats() -> list[str]:
    return sorted(catalog.by_id("en"))


def _fake_calib(cats: list[str]) -> dict:
    return {
        "version": 1,
        "categories": cats,
        "quantiles": {
            "q_medical": 0.945,
            "q_hazard_other": 0.990,
            "q_benign_class": 0.990,
            "q_benign_group": 0.855,
        },
        "min_exit_prob": 0.55,
        "min_exit_margin": 0.15,
    }


def _probs(cats: list[str], overrides: dict[str, float]) -> dict[str, float]:
    out = {c: 0.0 for c in cats}
    out.update(overrides)
    rem = max(0.0, 1.0 - sum(out.values()))
    others = [c for c in cats if c not in overrides]
    if others and rem > 0.0:
        for c in others:
            out[c] = rem / len(others)
    return out


def _dual_int8_bank(cats: tuple[str, ...] = ("cardboard", "carton_beverage", "glass", "medical")) -> KnnBank:
    rng = np.random.default_rng(11)
    dim = 16
    dual, stu, cidx = [], [], []
    for ci in range(len(cats)):
        v = np.zeros(dim, dtype=np.float32)
        v[ci] = 1.0
        for _ in range(4):
            jitter = rng.normal(0.0, 0.02, size=dim).astype(np.float32)
            stu.append(v + jitter)
            dual.append(np.concatenate([v + jitter, v + jitter]))
            cidx.append(ci)
    u_dual = np.asarray(dual, dtype=np.float32)
    u_dual /= np.linalg.norm(u_dual, axis=1, keepdims=True)
    d_scale = (np.max(np.abs(u_dual), axis=1) / 127.0).astype(np.float16)
    d_q = np.clip(np.rint(u_dual / d_scale.astype(np.float32)[:, None]), -127, 127).astype(np.int8)

    u_stu = np.asarray(stu, dtype=np.float32)
    u_stu /= np.linalg.norm(u_stu, axis=1, keepdims=True)
    s_scale = (np.max(np.abs(u_stu), axis=1) / 127.0).astype(np.float16)
    s_q = np.clip(np.rint(u_stu / s_scale.astype(np.float32)[:, None]), -127, 127).astype(np.int8)

    return KnnBank(data={
        "vecs": d_q, "vecs_scale": d_scale, "cat_idx": np.asarray(cidx, dtype=np.int32),
        "categories": np.asarray(cats), "tau": 0.80, "min_margin": 0.05, "k": 4, "min_vote": 0.60,
        "cal_a": 12.0, "cal_b": 10.0, "cal_c": 0.4,
        "stu_vecs": s_q, "stu_vecs_scale": s_scale,
        "stu_tau": 0.80, "stu_min_margin": 0.05, "stu_min_vote": 0.60,
    })


class _StubStudentLegacy:
    ready = True
    identity_labels = True
    name = "student"

    def __init__(self, probs: dict[str, float]):
        self._probs = probs
        self.calls = 0

    def selftest(self) -> dict:
        return {"status": "up", "reason": "ok"}

    async def classify_full(self, prepared: PreparedImage):
        self.calls += 1
        ranked = sorted(self._probs.items(), key=lambda kv: (-kv[1], kv[0]))[:5]
        top = [{"label": k, "score": round(v, 4)} for k, v in ranked]
        return SourceResult("student", True, top), {}, dict(self._probs)

    overrides_sup_head = staticmethod(VisionStudent.overrides_sup_head)
    blend = staticmethod(VisionStudent.blend)


class _StubStudentEmb(_StubStudentLegacy):
    def __init__(self, probs: dict[str, float], emb: np.ndarray | None):
        super().__init__(probs)
        self._emb = emb

    async def classify_with_emb(self, prepared: PreparedImage):
        res, subs, probs = await self.classify_full(prepared)
        return res, subs, probs, self._emb


class _Tier4Src:
    identity_labels = True

    def __init__(self, name: str, cat: str, score: float, emb: np.ndarray):
        self.name, self.enabled, self._cat, self._score, self._emb = name, True, cat, score, emb
        self.health = {"status": "up"}
        self.calls = 0

    def status(self) -> str:
        return "up"

    async def embed_and_classify(self, prepared: PreparedImage):
        self.calls += 1
        top = [
            {"label": self._cat, "score": self._score},
            {"label": "glass", "score": round(1.0 - self._score, 3)},
        ]
        return SourceResult(self.name, True, top), {}, self._emb


class _Disabled:
    enabled = False

    @staticmethod
    def status() -> str:
        return "disabled"


def test_int8_packing_and_student_knn_gates(tmp_path):
    bank = _dual_int8_bank()
    assert bank.ready and bank.ready_student
    restored = _unpack_unit_matrix(bank._stu_vecs, np.ones(len(bank._stu_vecs), dtype=np.float32))
    assert restored is not None and restored.dtype == np.float32

    e_med = np.zeros(16, dtype=np.float32)
    e_med[3] = 1.0
    m = bank.query_student(e_med)
    assert m is not None and m[0] == "medical" and m[2] > 0.90

    # Orthogonal OOD & invalid queries abstain safely
    e_ood = np.zeros(16, dtype=np.float32)
    e_ood[15] = 1.0
    assert bank.query_student(e_ood) is None
    assert bank.query_student(np.full(16, np.nan, dtype=np.float32)) is None

    # Corrupt stu_vecs shape leaves dual index ready while disabling stu index safely
    bad_stu = KnnBank(data={
        "vecs": np.eye(4, dtype=np.float16), "cat_idx": np.arange(4),
        "categories": np.asarray(["a", "b", "c", "d"]),
        "tau": 0.7, "min_margin": 0.05, "k": 1, "min_vote": 0.5, "cal_a": 10.0, "cal_b": 10.0, "cal_c": 0.0,
        "stu_vecs": np.eye(2, dtype=np.float16),  # mismatched rows
    })
    assert bad_stu.ready and not bad_stu.ready_student

    # Verify stu_mean centering shifts queries properly and rejects bad stu_mean shapes
    mean_v = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    centered_b = KnnBank(data={
        "vecs": np.eye(4, dtype=np.float16), "cat_idx": np.arange(4),
        "categories": np.asarray(["glass", "paper", "cardboard", "medical"]),
        "tau": 0.7, "min_margin": 0.05, "k": 1, "min_vote": 0.5, "cal_a": 10.0, "cal_b": 10.0, "cal_c": 0.0,
        "stu_vecs": np.eye(4, dtype=np.float16), "stu_mean": mean_v,
    })
    assert centered_b.ready_student
    q_shifted = np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float32)
    m_c = centered_b.query_student(q_shifted / np.linalg.norm(q_shifted))
    assert m_c is not None and m_c[0] == "paper"
    assert centered_b.query_student(np.ones(2, dtype=np.float32)) is None
    bad_mean = KnnBank(data={
        "vecs": np.eye(4, dtype=np.float16), "cat_idx": np.arange(4),
        "categories": np.asarray(["a", "b", "c", "d"]),
        "tau": 0.7, "min_margin": 0.05, "k": 1, "min_vote": 0.5, "cal_a": 10.0, "cal_b": 10.0, "cal_c": 0.0,
        "stu_vecs": np.eye(4, dtype=np.float16), "stu_mean": np.zeros(2, dtype=np.float32),
    })
    assert bad_mean.ready and not bad_mean.ready_student

    # Verify SHA-256 tamper protection on saved bank file
    p = tmp_path / "bank.npz"
    np.savez_compressed(p, vecs=np.eye(2, dtype=np.float16), cat_idx=np.array([0, 1]),
                        categories=np.array(["glass", "paper"]), tau=0.7, min_margin=0.05,
                        k=1, min_vote=0.5, cal_a=10.0, cal_b=10.0, cal_c=0.0)
    b_bad = KnnBank(p, expected_sha256="0" * 64)
    b_bad.load()
    assert not b_bad.ready
    b_ok = KnnBank(p, expected_sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    b_ok.load()
    assert b_ok.ready and not b_ok.ready_student


def test_pre_exit_knn_hazard_and_disagreement_overrides(monkeypatch):
    monkeypatch.setenv("CONFORMAL_V1", "true")
    monkeypatch.setenv("EARLY_EXIT_ENABLED", "true")
    monkeypatch.setenv("HIERARCHICAL_V1", "true")
    monkeypatch.setenv("KNN_ALPHA", "0.80")
    get_settings.cache_clear()

    cats = _cats()
    gate = ConformalGate(data=_fake_calib(cats))
    bank = _dual_int8_bank()
    prep = PreparedImage(Image.new("RGB", (64, 64), (100, 120, 90)), "t")

    # 1. Pre-Exit Hazard Override: student says cardboard 93%, Iraqi kNN says medical -> MUST NOT early exit!
    e_med = np.zeros(16, dtype=np.float32)
    e_med[3] = 1.0
    c_src = _Tier4Src("clip", "cardboard", 0.65, e_med)
    l_src = _Tier4Src("local_onnx", "cardboard", 0.65, e_med)
    orch = Orchestrator(l_src, _Disabled(), _Disabled(), clip=c_src, knn_bank=bank,
                        student=_StubStudentEmb(_probs(cats, {"cardboard": 0.93}), e_med), conformal=gate)
    out = asyncio.run(orch.run(prep, "en", "req-pre-haz"))
    assert c_src.calls == 1 and l_src.calls == 1
    assert out["category"]["id"] == "medical" and out["hazard"] is True
    assert set(orch.statuses()) == {"local_onnx", "azure", "reciclapi", "llm", "clip"}

    # 2. Pre-Exit Disagreement Override: student says glass 92%, kNN says carton_beverage -> blocks Early Exit
    e_carton = np.zeros(16, dtype=np.float32)
    e_carton[1] = 1.0
    c2 = _Tier4Src("clip", "carton_beverage", 0.70, e_carton)
    l2 = _Tier4Src("local_onnx", "carton_beverage", 0.70, e_carton)
    orch2 = Orchestrator(l2, _Disabled(), _Disabled(), clip=c2, knn_bank=bank,
                         student=_StubStudentEmb(_probs(cats, {"glass": 0.92}), e_carton), conformal=gate)
    out2 = asyncio.run(orch2.run(prep, "en", "req-pre-dis"))
    assert c2.calls == 1 and l2.calls == 1 and out2["category"]["id"] == "carton_beverage"

    # 3. Pre-Exit Confirmation: student says glass 92%, kNN agrees glass -> fast Early Exit (0 Tier-4 calls)
    e_glass = np.zeros(16, dtype=np.float32)
    e_glass[2] = 1.0
    c3 = _Tier4Src("clip", "glass", 0.9, e_glass)
    l3 = _Tier4Src("local_onnx", "glass", 0.9, e_glass)
    orch3 = Orchestrator(l3, _Disabled(), _Disabled(), clip=c3, knn_bank=bank,
                         student=_StubStudentEmb(_probs(cats, {"glass": 0.92}), e_glass), conformal=gate)
    out3 = asyncio.run(orch3.run(prep, "en", "req-pre-ok"))
    assert c3.calls == 0 and l3.calls == 0 and out3["category"]["id"] == "glass"

    # 4. Graceful fallback when legacy student lacks classify_with_emb or knn_bank=None
    orch4 = Orchestrator(
        _Disabled(), _Disabled(), _Disabled(), knn_bank=None,
        student=_StubStudentLegacy(_probs(cats, {"glass": 0.92})), conformal=gate,
    )
    out4 = asyncio.run(orch4.run(prep, "en", "req-legacy"))
    assert out4["status"] == "ok" and out4["category"]["id"] == "glass"


def test_select_tier1_winner_respects_arm64_caps():
    rows = [
        {"name": "dinov3_convnext_base_288", "p50_ms": 522.0, "delta_rss_mb": 237.0},
        {"name": "dinov3_convnext_base_256", "p50_ms": 465.0, "delta_rss_mb": 218.0},
        {"name": "dinov3_convnext_small_256", "p50_ms": 308.0, "delta_rss_mb": 137.0},
        {"name": "convnext_small_224_live", "p50_ms": 244.0, "delta_rss_mb": 134.0},
    ]
    w = barm.select_tier1_winner(rows, max_p50_ms=420.0, max_delta_rss_mb=250.0)
    assert w is not None and w["name"] == "dinov3_convnext_small_256"
    assert barm.select_tier1_winner(rows, max_p50_ms=100.0, max_delta_rss_mb=250.0) is None
    from types import SimpleNamespace

    from app.gen2_router import should_early_exit

    assert not should_early_exit(
        SimpleNamespace(can_early_exit=True, top_id="glass"), {"glass": 0.74, "battery": 0.26}, None,
    )
    assert importlib.util.find_spec("app.gen2_router") is not None
