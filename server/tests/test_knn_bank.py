# File: server/tests/test_knn_bank.py
"""Tests for Wave 2B read-only KnnBank, gating, hazard veto, orchestrator wiring & builder."""
from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from app import catalog
from app.config import get_settings
from app.orchestrator import Orchestrator
from app.sources.base import SourceResult
from app.sources.knn_bank import DATA_DIR, KnnBank
from app.sources.vision_head import VisionHead


@pytest.fixture(autouse=True)
def _reset_settings_cache():
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def _fake_bank(tau: float = 0.80, min_margin: float = 0.05, k: int = 5, min_vote: float = 0.60):
    cats = ("cardboard", "glass", "medical", "plastic_pet")
    # 5 prototypes per category in 10-d space (5-d clip + 5-d local), reserving dim 4 for OOD
    vecs, cat_idx = [], []
    for ci in range(len(cats)):
        v = np.zeros(10, dtype=np.float32)
        v[ci] = 1.0
        v[ci + 5] = 1.0
        for _ in range(5):
            vecs.append(v.copy())
            cat_idx.append(ci)
    return KnnBank(data={
        "vecs": np.asarray(vecs, dtype=np.float32),
        "cat_idx": np.asarray(cat_idx, dtype=np.int32),
        "categories": np.asarray(cats),
        "tau": np.asarray(tau, dtype=np.float32),
        "min_margin": np.asarray(min_margin, dtype=np.float32),
        "k": np.asarray(k, dtype=np.int32),
        "min_vote": np.asarray(min_vote, dtype=np.float32),
        "cal_a": np.asarray(12.0, dtype=np.float32),
        "cal_b": np.asarray(10.0, dtype=np.float32),
        "cal_c": np.asarray(0.4, dtype=np.float32),
    })


def test_real_local_bank_artifact_loads_fast_and_valid():
    path = DATA_DIR / "local_bank.npz"
    assert path.is_file()
    assert path.stat().st_size < 32 * 1024 * 1024
    bank = KnnBank(path)
    bank.load()
    assert bank.ready
    assert set(bank._categories) <= set(catalog.by_id("en"))
    assert np.isfinite(bank._vecs).all()
    e1 = np.ones(1024, dtype=np.float32) / 32.0
    e2 = np.ones(768, dtype=np.float32) / np.sqrt(768)
    t0 = time.perf_counter()
    res = bank.query(e1, e2)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 10.0
    assert res is None or (0.0 <= res[2] <= 1.01 and sum(res[1].values()) <= 1.001)
    if bank.ready_student:
        t1 = time.perf_counter()
        sres = bank.query_student(e1)
        assert (time.perf_counter() - t1) * 1000.0 < 10.0
        assert sres is None or (0.0 <= sres[2] <= 1.01 and sum(sres[1].values()) <= 1.001)


def test_from_env_fail_safe_and_sha256(monkeypatch, tmp_path):
    monkeypatch.setenv("KNN_ENABLED", "false")
    get_settings.cache_clear()
    assert KnnBank.from_env() is None

    monkeypatch.setenv("KNN_ENABLED", "true")
    monkeypatch.setenv("KNN_BANK_PATH", str(tmp_path / "missing.npz"))
    get_settings.cache_clear()
    b = KnnBank.from_env()
    assert b is not None and not b.ready

    corrupt = tmp_path / "corrupt.npz"
    corrupt.write_bytes(b"corrupt")
    monkeypatch.setenv("KNN_BANK_PATH", str(corrupt))
    b_bad = KnnBank.from_env()
    assert b_bad is not None and not b_bad.ready

    real_path = DATA_DIR / "local_bank.npz"
    monkeypatch.setenv("KNN_BANK_PATH", str(real_path))
    monkeypatch.setenv("KNN_BANK_SHA256", "0" * 64)
    assert not KnnBank.from_env().ready

    monkeypatch.setenv("KNN_BANK_SHA256", hashlib.sha256(real_path.read_bytes()).hexdigest())
    assert KnnBank.from_env().ready


def test_three_gates_cosine_margin_vote_and_calibration():
    bank = _fake_bank(tau=0.80, min_margin=0.05, k=5, min_vote=0.60)
    # Gate 1: true orthogonal OOD axis 4 fails cosine tau
    orth = np.array([0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    e_card = np.array([1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    assert bank.query(orth, orth) is None

    # Gate 2: equidistant between cardboard (0) and glass (1) fails margin < 0.05
    tied = np.array([1.0, 0.99, 0.0, 0.0, 0.0], dtype=np.float32)
    assert bank.query(tied, tied) is None

    # Gate 3: split top-k vote share < 0.80 abstains
    mixed = KnnBank(data={
        "vecs": np.asarray([
            [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [0.98, 0.2, 0.0, 0.0, 0.0, 0.98, 0.2, 0.0, 0.0, 0.0],
            [0.97, 0.0, 0.24, 0.0, 0.0, 0.97, 0.0, 0.24, 0.0, 0.0],
        ], dtype=np.float32),
        "cat_idx": np.asarray([0, 1, 2], dtype=np.int32),
        "categories": np.asarray(["cardboard", "glass", "paper"]),
        "tau": np.asarray(0.50, dtype=np.float32),
        "min_margin": np.asarray(0.01, dtype=np.float32),
        "k": np.asarray(3, dtype=np.int32),
        "min_vote": np.asarray(0.80, dtype=np.float32),
        "cal_a": np.asarray(12.0, dtype=np.float32),
        "cal_b": np.asarray(10.0, dtype=np.float32),
        "cal_c": np.asarray(0.4, dtype=np.float32),
    })
    assert mixed.query(e_card, e_card) is None

    # Strong unanimous match -> calibrated prob in [0.55, 0.96], residual mass split evenly across others
    m = bank.query(e_card, e_card)
    assert m is not None and m[0] == "cardboard"
    assert 0.55 <= m[1]["cardboard"] <= 0.96
    assert abs(sum(m[1].values()) - 1.0) < 1e-4
    rem = 1.0 - m[1]["cardboard"]
    assert abs(m[1]["medical"] - rem / 3.0) < 1e-5


def test_hazard_veto_protects_hazards_and_allows_medical_boost():
    bank = _fake_bank()
    e_card = np.array([1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    m_card = bank.query(e_card, e_card)
    assert m_card is not None
    # Benign kNN match vetoed if zero-shot sees medical >= 0.25 or battery >= 0.25
    assert bank.blend(m_card, {"cardboard": 0.9}, {"cardboard": 0.9},
                      {"medical": 0.26, "cardboard": 0.74}, {"cardboard": 0.9}, 0.7) is None
    assert bank.blend(m_card, {"cardboard": 0.9}, {"cardboard": 0.9},
                      {"battery": 0.30, "cardboard": 0.70}, {"cardboard": 0.9}, 0.7) is None

    # Medical kNN match allowed even when zero-shot thought cardboard!
    e_med = np.array([0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    m_med = bank.query(e_med, e_med)
    assert m_med is not None and m_med[0] == "medical"
    blended = bank.blend(m_med, {"cardboard": 0.85, "medical": 0.15},
                         {"cardboard": 0.80, "medical": 0.20},
                         {"cardboard": 0.85}, {"cardboard": 0.80}, 0.75)
    assert blended is not None and max(blended[0], key=blended[0].get) == "medical"


class _FakeSrc:
    def __init__(self, name, cat, score, emb):
        self.name, self.enabled, self.ready = name, True, True
        self._cat, self._score, self._emb = cat, score, emb
        self.health = {"status": "up"}

    async def embed_and_classify(self, _data):
        top = [{"label": self._cat, "score": self._score}, {"label": "glass", "score": 1.0 - self._score}]
        return SourceResult(self.name, True, top), {}, self._emb


class _Disabled:
    enabled = False

    @staticmethod
    def status():
        return "disabled"


def test_orchestrator_medical_override_and_ood_passthrough(monkeypatch):
    monkeypatch.setenv("SUP_HEAD_ALPHA", "0.85")
    monkeypatch.setenv("KNN_ALPHA", "0.75")
    get_settings.cache_clear()
    # VisionHead prefers cardboard along axis 2, proving uncovered/hazard kNN medical override works
    cents = np.zeros((2, 10), dtype=np.float32)
    cents[0, 1] = cents[0, 6] = 1.0 / np.sqrt(2.0)  # glass axis
    cents[1, 2] = cents[1, 7] = 1.0 / np.sqrt(2.0)  # medical axis misattributed to cardboard by head
    head = VisionHead(data={
        "arch": np.asarray("linear"), "domains": np.asarray(["glass", "cardboard"]),
        "centroids": cents, "t_sup": np.asarray(1.0, dtype=np.float32),
        "ood_cos_min": np.asarray(0.50, dtype=np.float32), "ood_prob_min": np.asarray(0.40, dtype=np.float32),
        "w1": cents * 8.0, "b1": np.zeros(2, dtype=np.float32),
    })
    bank = _fake_bank()
    e_med = np.array([0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    orch = Orchestrator(
        _FakeSrc("local_onnx", "cardboard", 0.70, e_med), _Disabled(), _Disabled(),
        clip=_FakeSrc("clip", "cardboard", 0.70, e_med), sup_head=head, knn_bank=bank,
    )
    out = asyncio.run(orch.run(b"fake", "en", "req-knn-1"))
    assert out["status"] == "ok" and out["category"]["id"] == "medical"
    assert out["hazard"] is True
    assert {s["name"] for s in out["sources"]} == {"local_onnx", "clip"}
    assert set(orch.statuses()) <= {"local_onnx", "azure", "reciclapi", "llm", "clip"}

    # True OOD embedding (axis 4) -> knn abstains -> glass passes through cleanly
    e_ood = np.array([0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    orch_ood = Orchestrator(
        _FakeSrc("local_onnx", "glass", 0.90, e_ood), _Disabled(), _Disabled(),
        clip=_FakeSrc("clip", "glass", 0.90, e_ood), sup_head=head, knn_bank=bank,
    )
    out_ood = asyncio.run(orch_ood.run(b"fake", "en", "req-knn-2"))
    assert out_ood["status"] == "ok" and out_ood["category"]["id"] == "glass"


def test_build_local_bank_dedup_and_no_leak(tmp_path):
    script_path = Path(__file__).resolve().parents[2] / "scripts" / "build_local_bank.py"
    spec = importlib.util.spec_from_file_location("build_local_bank", script_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["build_local_bank"] = mod
    spec.loader.exec_module(mod)

    src = tmp_path / "bank_src"
    (src / "medical").mkdir(parents=True)
    (src / "bogus_dir").mkdir(parents=True)
    eval_dir = tmp_path / "eval"
    eval_dir.mkdir()
    # Horizontal gradient has all-1s dHash (~0xffff...), orthogonal to solid gray (0x0000...)
    img1 = Image.linear_gradient("L").transpose(Image.Transpose.ROTATE_90).resize((64, 64)).convert("RGB")
    img2 = Image.new("RGB", (64, 64), (10, 200, 30))
    p_eval = src / "medical" / "dup_eval.jpg"
    p_keep = src / "medical" / "clean.jpg"
    p_skip = src / "bogus_dir" / "ignore.jpg"
    img1.save(p_eval)
    img2.save(p_keep)
    img2.save(p_skip)
    (eval_dir / "eval_manifest_30.json").write_text(json.dumps({"items": [{"path": str(p_eval)}]}))
    (eval_dir / "eval_manifest_200.json").write_text(json.dumps({"items": []}))

    bank_items, hold_items, _ = mod.collect_items(
        src, eval_dir, max_per_class=10, holdout_frac=0.0, holdout_max=5,
        seed=1, hamming_thresh=6, no_eval_check=False,
    )
    assert len(bank_items) == 1 and bank_items[0][0].name == "clean.jpg"
    assert bank_items[0][1] == "medical"
    assert hold_items == []
