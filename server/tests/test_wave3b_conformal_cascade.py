# File: server/tests/test_wave3b_conformal_cascade.py
"""Tests for Wave 3B Stratified Conformal Gate, VisionStudent & 4-tier cascade routing."""
from __future__ import annotations

import asyncio
import hashlib
import json

import numpy as np
import pytest
from PIL import Image

from app import catalog
from app.aggregator import HAZARD_IDS, Decision
from app.config import get_settings
from app.conformal import DEFAULT_CALIB_PATH, ConformalGate, calibrate_stratified
from app.imaging import PreparedImage
from app.orchestrator import Orchestrator
from app.sources.base import SourceResult
from app.sources.vision_student import VisionStudent


@pytest.fixture(autouse=True)
def _reset_settings():
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def _cats() -> list[str]:
    return sorted(catalog.by_id("en"))


def _fake_calib(cats: list[str] | None = None) -> dict:
    return {
        "_path": "server/data/conformal_calib.json",
        "version": 1,
        "categories": cats or _cats(),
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
        share = rem / len(others)
        for c in others:
            out[c] = share
    return out


class _StubStudent:
    ready = True
    identity_labels = True
    name = "local_onnx"

    def __init__(self, probs: dict[str, float], subs: dict[str, dict] | None = None, ok: bool = True):
        self._probs = probs
        self._subs = subs or {}
        self._ok = ok
        self.calls = 0

    def selftest(self) -> dict:
        return {"status": "up" if self._ok else "down", "reason": "ok"}

    async def classify_full(self, prepared: PreparedImage):
        self.calls += 1
        ranked = sorted(self._probs.items(), key=lambda kv: (-kv[1], kv[0]))[:5]
        top = [{"label": k, "score": round(v, 4)} for k, v in ranked]
        return SourceResult("local_onnx", self._ok, top), self._subs, dict(self._probs)

    overrides_sup_head = staticmethod(VisionStudent.overrides_sup_head)
    blend = staticmethod(VisionStudent.blend)


class _CountingSource:
    identity_labels = True

    def __init__(self, name: str, top: list[dict], ok: bool = True, emb: np.ndarray | None = None):
        self.name = name
        self.enabled = True
        self._top = top
        self._ok = ok
        self._emb = emb
        self.calls = 0

    def status(self) -> str:
        return "up" if self.enabled else "disabled"

    async def embed_and_classify(self, prepared: PreparedImage):
        self.calls += 1
        return SourceResult(self.name, self._ok, self._top), {}, self._emb

    async def classify(self, prepared: PreparedImage):
        self.calls += 1
        return SourceResult(self.name, self._ok, self._top)


class _SpySupHead:
    ready = True

    def __init__(self):
        self.calls = 0

    def blend(self, *args, **kwargs):
        self.calls += 1
        return None


def _prep() -> PreparedImage:
    return PreparedImage(Image.new("RGB", (64, 64), (100, 140, 80)), "test")


def test_stratified_conformal_coverage_and_rare_class():
    cats = _cats()
    rng = np.random.default_rng(7)
    probs, labels = [], []
    for ci, c in enumerate(cats):
        n = 2 if c == "plastic_pvc" else 40
        for _ in range(n):
            p = rng.uniform(0.0, 0.015, size=len(cats))
            p[ci] = 0.85 if c != "plastic_pvc" else 0.05
            p /= p.sum()
            probs.append(p)
            labels.append(ci)
    calib = calibrate_stratified(np.asarray(probs), np.asarray(labels), cats)
    assert calib["val_coverage"]["medical"] >= 0.98
    assert calib["val_coverage"]["all_hazards"] >= 0.97
    assert calib["val_coverage"]["benign_group"] >= 0.92
    assert set(calib["quantiles"]) == {"q_medical", "q_hazard_other", "q_benign_class", "q_benign_group"}


def test_real_conformal_artifact_loads_if_present():
    if not DEFAULT_CALIB_PATH.is_file():
        pytest.skip("conformal_calib.json not generated yet")
    gate = ConformalGate(DEFAULT_CALIB_PATH)
    gate.load()
    assert gate.ready
    assert gate.q_medical < 1.0 and gate.q_hazard_other < 1.0 and gate.q_benign_group < 1.0


def test_conformal_gate_blocks_hazards_and_ambiguity():
    cats = _cats()
    gate = ConformalGate(data=_fake_calib(cats))
    # Clear benign singleton -> safe early exit
    v_ok = gate.evaluate(_probs(cats, {"glass": 0.92, "plastic_pet": 0.02}))
    assert v_ok.can_early_exit and not v_ok.hazard_in_set and v_ok.group_set == ("glass",)

    # Subtle battery signal inside 98% hazard conformal quantile -> must NOT exit
    v_bat = gate.evaluate(_probs(cats, {"glass": 0.88, "battery": 0.015}))
    assert v_bat.hazard_in_set and not v_bat.can_early_exit

    # Subtle medical signal -> must NOT exit
    v_med = gate.evaluate(_probs(cats, {"paper": 0.85, "medical": 0.06}))
    assert v_med.hazard_in_set and not v_med.can_early_exit

    # Multi-group ambiguity or uniform OOD -> must NOT exit
    v_amb = gate.evaluate(_probs(cats, {"glass": 0.45, "plastic_pet": 0.45}))
    v_ood = gate.evaluate({c: 1.0 / len(cats) for c in cats})
    assert not v_amb.can_early_exit and not v_ood.can_early_exit


def test_safe_early_exit_skips_tier4_and_matches_contract(monkeypatch):
    monkeypatch.setenv("CONFORMAL_V1", "true")
    monkeypatch.setenv("EARLY_EXIT_ENABLED", "true")
    get_settings.cache_clear()
    cats = _cats()
    stu = _StubStudent(
        _probs(cats, {"glass": 0.92, "plastic_pet": 0.02}),
        subs={"glass": {"en": "glass bottle", "ar": "قنينة زجاج"}},
    )
    clip = _CountingSource("clip", [{"label": "glass", "score": 0.9}])
    local = _CountingSource("local_onnx", [{"label": "glass", "score": 0.9}])
    azure = _CountingSource("azure", [{"label": "glass", "score": 0.9}])
    orch = Orchestrator(local, azure, _CountingSource("reciclapi", []), None, clip=clip,
                        student=stu, conformal=ConformalGate(data=_fake_calib(cats)))
    azure.enabled = True
    orch.recicl.enabled = False
    out = asyncio.run(orch.run(_prep(), "ar", "req-exit-1"))
    assert out["status"] == "ok"
    assert out["category"]["id"] == "glass"
    assert out["agreement"] == "single_source"
    assert out["hazard"] is False
    assert [s["name"] for s in out["sources"]] == ["student"]
    assert any(r.startswith("student:") and "قنينة زجاج" in r for r in out["reason"])
    assert stu.calls == 1 and clip.calls == 0 and local.calls == 0 and azure.calls == 0


def test_tier4_escalation_vetoes_sup_head_and_preserves_battery_hazard(monkeypatch):
    monkeypatch.setenv("HIERARCHICAL_V1", "true")
    monkeypatch.setenv("CONFORMAL_V1", "true")
    monkeypatch.setenv("EARLY_EXIT_ENABLED", "true")
    monkeypatch.setenv("STUDENT_TIER4_ALPHA", "0.55")
    get_settings.cache_clear()
    cats = _cats()

    # 1) Student detects medical -> must escalate, veto 9-class VisionHead, return hazard=True
    stu_med = _StubStudent(
        _probs(cats, {"medical": 0.92, "plastic_other": 0.03}),
        subs={"medical": {"en": "syringe", "ar": "محقنة طبية"}},
    )
    clip_m = _CountingSource(
        "clip", [{"label": "medical", "score": 0.65}, {"label": "plastic_other", "score": 0.25}]
    )
    loc_m = _CountingSource(
        "local_onnx", [{"label": "medical", "score": 0.60}, {"label": "plastic_other", "score": 0.25}]
    )
    az = _CountingSource("azure", [])
    az.enabled = False
    rec = _CountingSource("reciclapi", [])
    rec.enabled = False
    spy_sup = _SpySupHead()
    orch = Orchestrator(loc_m, az, rec, None, clip=clip_m, sup_head=spy_sup,
                        student=stu_med, conformal=ConformalGate(data=_fake_calib(cats)))
    out_m = asyncio.run(orch.run(_prep(), "en", "req-med-1"))
    assert out_m["hazard"] is True and out_m["category"]["id"] == "medical"
    assert "student" in [s["name"] for s in out_m["sources"]]
    assert any(r.startswith("student:syringe>medical") for r in out_m["reason"])
    assert spy_sup.calls == 0 and clip_m.calls == 1 and loc_m.calls == 1

    # 2) Student misses borderline battery as metal_other=0.85 while Tier 4 sees battery=0.44 -> vetoed!
    stu_ben = _StubStudent(_probs(cats, {"metal_other": 0.85, "battery": 0.02}))
    clip_b = _CountingSource(
        "clip", [{"label": "battery", "score": 0.44}, {"label": "metal_other", "score": 0.42}]
    )
    loc_b = _CountingSource(
        "local_onnx", [{"label": "battery", "score": 0.44}, {"label": "metal_other", "score": 0.42}]
    )
    orch_b = Orchestrator(loc_b, az, rec, None, clip=clip_b,
                          student=stu_ben, conformal=ConformalGate(data=_fake_calib(cats)))
    out_b = asyncio.run(orch_b.run(_prep(), "en", "req-bat-1"))
    assert out_b["hazard"] is True
    assert set(orch_b.statuses()) <= {"local_onnx", "azure", "reciclapi", "llm", "clip"}

    # 3) When Tier-4 local_onnx fails, student fallback replaces failed entry without duplicates
    loc_fail = _CountingSource("local_onnx", [], ok=False)
    clip_ok = _CountingSource("clip", [{"label": "glass", "score": 0.65}])
    stu_fb = _StubStudent(_probs(cats, {"glass": 0.45, "paper": 0.40}))
    orch_fb = Orchestrator(loc_fail, az, rec, None, clip=clip_ok,
                           student=stu_fb, conformal=ConformalGate(data=_fake_calib(cats)))
    out_fb = asyncio.run(orch_fb.run(_prep(), "en", "req-fb-1"))
    loc_entries = [s for s in out_fb["sources"] if s["name"] == "local_onnx"]
    assert len(loc_entries) == 1 and loc_entries[0]["ok"] is True


def test_student_and_conformal_sha256_fail_closed_and_rollback(monkeypatch, tmp_path):
    bad = tmp_path / "bad.bin"
    bad.write_bytes(b"corrupt")
    monkeypatch.setenv("STUDENT_ENABLED", "true")
    monkeypatch.setenv("STUDENT_MODEL_PATH", str(bad))
    monkeypatch.setenv("STUDENT_MODEL_SHA256", "0" * 64)
    monkeypatch.setenv("CONFORMAL_V1", "true")
    monkeypatch.setenv("CONFORMAL_CALIB_PATH", str(tmp_path / "calib.json"))
    (tmp_path / "calib.json").write_text(json.dumps(_fake_calib()), encoding="utf-8")
    monkeypatch.setenv("CONFORMAL_CALIB_SHA256", hashlib.sha256(b"wrong").hexdigest())
    get_settings.cache_clear()

    stu = VisionStudent.from_env()
    gate = ConformalGate.from_env()
    assert stu is not None and not stu.ready
    assert gate is not None and not gate.ready

    # Rollback parity: STUDENT_ENABLED=false disables loading
    monkeypatch.setenv("STUDENT_ENABLED", "false")
    monkeypatch.setenv("CONFORMAL_V1", "false")
    get_settings.cache_clear()
    assert VisionStudent.from_env() is None and ConformalGate.from_env() is None
    assert HAZARD_IDS


def test_build_reasons_includes_all_running_models_even_when_dissenting_on_ok(monkeypatch):
    monkeypatch.setenv("CONFORMAL_V1", "true")
    monkeypatch.setenv("EARLY_EXIT_ENABLED", "true")
    monkeypatch.setenv("STUDENT_TIER4_ALPHA", "0.70")
    get_settings.cache_clear()
    cats = _cats()
    stu = _StubStudent(
        _probs(cats, {"medical": 0.92, "plastic_pet": 0.02}),
        subs={"medical": {"en": "syringe", "ar": "محقنة طبية"}},
    )
    clip = _CountingSource("clip", [{"label": "plastic_pet", "score": 0.80}])
    loc = _CountingSource("local_onnx", [{"label": "paper", "score": 0.75}])
    az = _CountingSource("azure", [])
    az.enabled = False
    rec = _CountingSource("reciclapi", [])
    rec.enabled = False
    orch = Orchestrator(loc, az, rec, None, clip=clip,
                        student=stu, conformal=ConformalGate(data=_fake_calib(cats)))
    out = asyncio.run(orch.run(_prep(), "en", "req-dissent-1"))
    assert out["status"] == "ok" and out["category"]["id"] == "medical"
    assert any(r.startswith("student:") for r in out["reason"])
    assert any(r.startswith("clip:") for r in out["reason"])
    assert any(r.startswith("local_onnx:") for r in out["reason"])

    d_ok = Decision(
        status="ok", category_id="glass", confidence=0.88,
        alternatives=[], agreement="partial", hazard=False, hazard_id=None,
    )
    reasons = orch._build_reasons(
        d_ok, True,
        [("student", True, [("glass", 0.90)]), ("azure", True, [("cardboard box", 0.72)])],
        {"student": {"glass": {"en": "glass bottle"}}}, "en", loc,
    )
    assert any(r.startswith("student:") for r in reasons)
    assert any(r.startswith("azure:") for r in reasons)
