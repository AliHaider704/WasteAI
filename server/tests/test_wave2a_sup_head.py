# File: server/tests/test_wave2a_sup_head.py
"""Tests for Wave 2A pure-NumPy VisionHead, OOD/hazard abstention, calibration, and wiring."""
from __future__ import annotations

import asyncio
import hashlib

import numpy as np

from app import aggregator
from app.config import get_settings
from app.orchestrator import Orchestrator
from app.sources.base import SourceResult
from app.sources.vision_head import DATA_DIR, VisionHead


def _fake_head(
    domains=("battery", "biological", "cardboard", "glass", "metal", "paper", "plastic", "textile", "trash"),
):
    n, d = len(domains), 8
    cents = np.zeros((n, d), dtype=np.float32)
    w1 = np.zeros((n, d), dtype=np.float32)
    for i in range(n):
        j = i % d
        cents[i, j] = 1.0 if i < d else -1.0
        w1[i, j] = 8.0 if i < d else -8.0
    return VisionHead(data={
        "arch": np.asarray("linear"),
        "domains": np.asarray(domains),
        "centroids": cents,
        "t_sup": np.asarray(1.0, dtype=np.float32),
        "ood_cos_min": np.asarray(0.55, dtype=np.float32),
        "ood_prob_min": np.asarray(0.45, dtype=np.float32),
        "w1": w1,
        "b1": np.zeros(n, dtype=np.float32),
    })


def test_sup_head_artifact_loads_and_under_budget():
    path = DATA_DIR / "sup_head.npz"
    assert path.is_file()
    assert path.stat().st_size < 500 * 1024
    head = VisionHead(path)
    head.load()
    assert head.ready
    e1 = np.ones(1024, dtype=np.float32) / 32.0
    e2 = np.ones(768, dtype=np.float32) / np.sqrt(768)
    # Orthogonal/uniform filler should cleanly pass shape checks (None or ndarray, never raise)
    res = head.predict_domains(e1, e2)
    assert res is None or res.shape == (9,)


def test_from_env_disabled_and_missing_file_fail_safe(monkeypatch, tmp_path):
    monkeypatch.setenv("SUP_HEAD_ENABLED", "false")
    get_settings.cache_clear()
    assert VisionHead.from_env() is None

    monkeypatch.setenv("SUP_HEAD_ENABLED", "true")
    monkeypatch.setenv("SUP_HEAD_PATH", str(tmp_path / "missing.npz"))
    get_settings.cache_clear()
    head = VisionHead.from_env()
    assert head is not None and not head.ready

    corrupt = tmp_path / "corrupt.npz"
    corrupt.write_bytes(b"not-a-valid-npz")
    monkeypatch.setenv("SUP_HEAD_PATH", str(corrupt))
    c_head = VisionHead.from_env()
    assert c_head is not None and not c_head.ready

    real_path = DATA_DIR / "sup_head.npz"
    monkeypatch.setenv("SUP_HEAD_PATH", str(real_path))
    monkeypatch.setenv("SUP_HEAD_SHA256", "0" * 64)
    bad_sha = VisionHead.from_env()
    assert bad_sha is not None and not bad_sha.ready

    monkeypatch.setenv("SUP_HEAD_SHA256", hashlib.sha256(real_path.read_bytes()).hexdigest())
    good_sha = VisionHead.from_env()
    assert good_sha is not None and good_sha.ready

    monkeypatch.delenv("SUP_HEAD_PATH", raising=False)
    monkeypatch.delenv("SUP_HEAD_SHA256", raising=False)
    monkeypatch.setenv("SUP_HEAD_ENABLED", "false")
    get_settings.cache_clear()


def test_prong1_ood_cosine_and_prob_abstain():
    head = _fake_head(domains=("battery", "glass", "paper"))
    # Orthogonal embedding fails cosine gate
    e1 = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    e2 = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    assert head.predict_domains(e1, e2) is None
    assert head.blend(e1, e2, {"glass": 0.9}, {"glass": 0.9}, 0.85) is None
    # High cosine centroid match but too-high prob threshold fails prob gate
    low_prob = _fake_head(domains=("battery", "glass", "paper"))
    low_prob._ood_prob_min = 0.999999
    eb = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    assert low_prob.predict_domains(eb, eb) is None


def test_prong2_uncovered_both_agree_vs_single_source():
    head = _fake_head(domains=("glass", "cardboard", "paper"))
    e1 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)  # matches cardboard
    e2 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    assert head.blend(
        e1, e2, {"carton_beverage": 0.9, "glass": 0.1}, {"carton_beverage": 0.8, "glass": 0.2}, 0.85
    ) is None
    # Single-source disagreement does NOT suppress supervised head
    blended = head.blend(e1, e2, {"wood": 0.6, "cardboard": 0.4}, {"cardboard": 0.9, "paper": 0.1}, 0.85)
    assert blended is not None
    assert max(blended[0], key=blended[0].get) == "cardboard"


def test_prong2_hazard_veto_never_diluted():
    head = _fake_head(domains=("battery", "paper", "glass"))
    e1 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)  # matches paper
    e2 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    # Medical in one zero-shot source >= 0.25 must veto even if sup says paper
    assert head.blend(e1, e2, {"medical": 0.30, "paper": 0.70}, {"paper": 0.9, "glass": 0.1}, 0.85) is None
    # Battery mismatch (>=0.25 while sup says paper) must veto
    assert head.blend(e1, e2, {"battery": 0.35, "paper": 0.65}, {"paper": 0.9, "glass": 0.1}, 0.85) is None
    # Matching battery agrees cleanly (sup_dom == "battery") while medical >=0.25 still vetoes
    eb = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)  # matches battery
    bat = head.blend(eb, eb, {"battery": 0.40, "paper": 0.60}, {"battery": 0.80, "paper": 0.20}, 0.85)
    assert bat is not None and max(bat[0], key=bat[0].get) == "battery"
    assert head.blend(
        eb, eb, {"medical": 0.30, "battery": 0.70}, {"battery": 0.9, "paper": 0.1}, 0.85
    ) is None


def test_plastic_subtype_projection_preserves_zero_shot_ratio():
    head = _fake_head(domains=("glass", "plastic", "paper"))
    e1 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    e2 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    blended = head.blend(
        e1, e2,
        {"plastic_pet": 0.6, "plastic_pp": 0.2, "glass": 0.2},
        {"plastic_pet": 0.7, "plastic_pp": 0.1, "glass": 0.2},
        0.85,
    )
    assert blended is not None
    c_scores, _ = blended
    assert c_scores["plastic_pet"] > c_scores["plastic_pp"] * 2.5


def test_agg_temperature_scales_decide(monkeypatch):
    scores = {"clip": {"glass": 0.8, "paper": 0.2}, "local_onnx": {"glass": 0.8, "paper": 0.2}}
    monkeypatch.setenv("AGG_TEMPERATURE", "1.0")
    get_settings.cache_clear()
    d1 = aggregator.decide(scores)
    monkeypatch.setenv("AGG_TEMPERATURE", "2.0")
    get_settings.cache_clear()
    d2 = aggregator.decide(scores)
    assert d2.confidence < d1.confidence
    monkeypatch.delenv("AGG_TEMPERATURE", raising=False)
    get_settings.cache_clear()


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


def test_orchestrator_uses_sup_head_without_contract_leak(monkeypatch):
    monkeypatch.setenv("SUP_HEAD_ALPHA", "0.85")
    get_settings.cache_clear()
    head = _fake_head(domains=("glass", "paper", "cardboard"))
    # e matches dim 1 -> "paper", even though zs weakly disagrees ("glass"=0.51 vs "paper"=0.49)
    emb = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    orch = Orchestrator(
        _FakeSrc("local_onnx", "paper", 0.55, emb),
        _Disabled(), _Disabled(), clip=_FakeSrc("clip", "glass", 0.52, emb), sup_head=head,
    )
    out = asyncio.run(orch.run(b"fake", "en", "req-1"))
    assert out["status"] == "ok"
    assert out["category"]["id"] == "paper"
    assert {s["name"] for s in out["sources"]} == {"local_onnx", "clip"}
    assert set(orch.statuses()) <= {"local_onnx", "azure", "reciclapi", "llm", "clip"}

    # OOD orthogonal embedding -> sup_head abstains -> falls back to zero-shot cleanly
    ood_emb = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    orch_ood = Orchestrator(
        _FakeSrc("local_onnx", "glass", 0.9, ood_emb),
        _Disabled(), _Disabled(), clip=_FakeSrc("clip", "glass", 0.9, ood_emb), sup_head=head,
    )
    out_ood = asyncio.run(orch_ood.run(b"fake", "en", "req-2"))
    assert out_ood["status"] == "ok" and out_ood["category"]["id"] == "glass"
    monkeypatch.delenv("SUP_HEAD_ALPHA", raising=False)
    get_settings.cache_clear()
