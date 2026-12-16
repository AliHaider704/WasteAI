# File: server/tests/test_gen2_wave4_vit.py
"""Tests for Gen-2 Part 6 (Wave 4) Tier-4 DINOv3 ViT-Base specialist & 7-voice MetaStacker."""
from __future__ import annotations

import asyncio
import hashlib

import numpy as np
import pytest
from PIL import Image

from app import aggregator
from app.config import get_settings
from app.imaging import PreparedImage
from app.meta_stacker import N_CTX, N_CTX_V1, N_FEAT, N_FEAT_V1, MetaStacker
from app.orchestrator import Orchestrator
from app.sources.vision_student import VisionStudent


@pytest.fixture(autouse=True)
def _reset_cfg():
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def _prep(size: tuple[int, int] = (96, 96)) -> PreparedImage:
    return PreparedImage(Image.new("RGB", size, (130, 125, 115)), "test")


def _stacker_v8() -> MetaStacker:
    cats = sorted(aggregator.GROUP_OF)
    w = np.zeros((N_CTX, N_FEAT), dtype=np.float64)
    w[0, 0] = 1.1  # student log
    w[0, 1] = 0.4  # clip siglip log
    w[0, 2] = 0.3  # local mobileclip2 log
    w[0, 6] = 1.4  # vit_t4 log (7th source)
    return MetaStacker(data={"categories": cats, "W": w, "temperature": 1.0})


def test_vit_t4_from_env_sha256_fail_closed_and_backward_v1_stacker(monkeypatch, tmp_path):
    bad = tmp_path / "bad_vit.onnx"
    bad.write_bytes(b"corrupt")
    monkeypatch.setenv("VIT_T4_ENABLED", "true")
    monkeypatch.setenv("VIT_T4_MODEL_PATH", str(bad))
    monkeypatch.setenv("VIT_T4_MODEL_SHA256", hashlib.sha256(b"other").hexdigest())
    get_settings.cache_clear()
    vit_bad = VisionStudent.from_env(prefix="VIT_T4", name="vit_t4")
    assert vit_bad is not None and not vit_bad.ready

    # Backward-compatible 6-voice (15, 12) MetaStacker matrix still loads and runs cleanly
    cats = sorted(aggregator.GROUP_OF)
    w_v1 = np.zeros((N_CTX_V1, N_FEAT_V1), dtype=np.float64)
    w_v1[0, 0] = 1.2
    ms_v1 = MetaStacker(data={"categories": cats, "W": w_v1, "temperature": 1.0})
    assert ms_v1.ready
    out_v1 = ms_v1.fuse(
        {"plastic_pet": 0.7, "glass": 0.2},
        {"plastic_pet": 0.6},
        {"plastic_pet": 0.6},
        vit_probs={"glass": 0.9},
    )
    assert out_v1 is not None and abs(sum(out_v1.values()) - 1.0) < 1e-2


def test_meta_stacker_v8_vit_boost_and_hazard_veto():
    ms = _stacker_v8()
    assert ms.ready
    stu = {"cardboard": 0.55, "carton_beverage": 0.35, "paper": 0.10}
    zc = {"carton_beverage": 0.50, "cardboard": 0.40}
    zl = {"carton_beverage": 0.48, "cardboard": 0.42}
    vit = {"carton_beverage": 0.88, "cardboard": 0.08}
    out = ms.fuse(stu, zc, zl, vit_probs=vit)
    assert out is not None and max(out, key=out.get) == "carton_beverage"

    # Benign student vs ViT Tier-4 hazard >= 0.12 must abstain cleanly to preserve hazard signal
    assert ms.fuse(
        {"plastic_pet": 0.80, "glass": 0.10},
        {"plastic_pet": 0.65, "medical": 0.02},
        {"plastic_pet": 0.68, "medical": 0.02},
        vit_probs={"medical": 0.42, "plastic_pet": 0.45},
    ) is None

    # When student favors a hazard or OCR confirms hazard, ViT peak is preserved without dilution
    out_haz = ms.fuse(
        {"medical": 0.48, "paper": 0.42},
        {"paper": 0.75},
        {"paper": 0.75},
        vit_probs={"medical": 0.62, "paper": 0.30},
    )
    assert out_haz is not None and out_haz["medical"] >= 0.619


def test_orchestrator_vit_t4_skips_early_exit_and_preserves_health_contract(monkeypatch):
    monkeypatch.setenv("HIERARCHICAL_V1", "true")
    monkeypatch.setenv("CONFORMAL_V1", "true")
    monkeypatch.setenv("EARLY_EXIT_ENABLED", "true")
    monkeypatch.setenv("ONNX_SEQUENTIAL", "false")
    get_settings.cache_clear()

    class _Conformal:
        ready = True

        def evaluate(self, _probs):
            return type("V", (), {
                "can_early_exit": True, "top_id": "glass", "top_prob": 0.96, "margin": 0.90,
            })()

    class _StuEarly:
        ready = True
        identity_labels = True
        health = {"status": "up"}

        async def classify_with_emb(self, _p):
            probs = {"glass": 0.96, "plastic_pet": 0.02}
            return type("R", (), {"ok": True, "top": [("glass", 0.96)]})(), {}, probs, None

        def selftest(self):
            return {"status": "up"}

    class _VitT4:
        ready = True
        calls = 0

        async def classify_full(self, _p):
            self.calls += 1
            return type("R", (), {"ok": True})(), {}, {"carton_beverage": 0.92, "paper": 0.04}

        def selftest(self):
            return {"status": "up", "latency_ms": 180}

    class _ClipSrc:
        enabled = True
        identity_labels = True
        health = {"status": "up"}

        def __init__(self, pairs):
            self._pairs = pairs

        async def embed_and_classify(self, _p):
            return type("R", (), {"ok": True, "top": self._pairs})(), {}, np.ones(1024, np.float32)

    vit = _VitT4()
    az = type("Az", (), {"enabled": False, "status": lambda self: "disabled"})()
    rec = type("Rec", (), {"enabled": False})()
    orch_exit = Orchestrator(
        _ClipSrc([("glass", 0.9)]), az, rec, None,
        clip=_ClipSrc([("glass", 0.9)]), student=_StuEarly(),
        conformal=_Conformal(), meta_stacker=_stacker_v8(), vit_t4=vit,
    )
    res_exit = asyncio.run(orch_exit.run(_prep(), "en", "req-early"))
    assert res_exit["category"]["id"] == "glass" and vit.calls == 0
    assert all(s["name"] != "vit_t4" for s in res_exit["sources"])
    assert not any(r.startswith("vit_t4:") for r in res_exit["reason"])

    # Frozen /api/v1/health keys untouched; vit_t4 surfaced only in deep()
    assert set(orch_exit.statuses()) == {"local_onnx", "azure", "reciclapi", "llm", "clip"}
    az.deep_check = lambda: asyncio.sleep(0, result={"status": "disabled"})
    deep_info = asyncio.run(orch_exit.deep())
    assert deep_info["vit_t4"]["status"] == "up"


def test_orchestrator_vit_t4_active_consensus_and_hazard_preservation(monkeypatch):
    monkeypatch.setenv("HIERARCHICAL_V1", "true")
    monkeypatch.setenv("CONFORMAL_V1", "true")
    monkeypatch.setenv("EARLY_EXIT_ENABLED", "true")
    monkeypatch.setenv("ONNX_SEQUENTIAL", "true")
    get_settings.cache_clear()

    class _NoExit:
        ready = True

        def evaluate(self, _probs):
            return type("V", (), {
                "can_early_exit": False, "top_id": "paper", "top_prob": 0.45, "margin": 0.05,
            })()

    class _Stu:
        ready = True
        identity_labels = True
        health = {"status": "up"}

        def __init__(self, probs):
            self._probs = probs

        async def classify_with_emb(self, _p):
            top = sorted(self._probs.items(), key=lambda kv: (-kv[1], kv[0]))[:3]
            return type("R", (), {"ok": True, "top": top})(), {}, dict(self._probs), np.ones(1024, np.float32)

        def overrides_sup_head(self, _p):
            return False

        def blend(self, *_a, **_kw):
            return {"plastic_pet": 0.91}, {"plastic_pet": 0.91}

    class _VitT4:
        ready = True
        calls = 0

        def __init__(self, probs):
            self._probs = probs

        async def classify_full(self, _p):
            self.calls += 1
            return type("R", (), {"ok": True})(), {}, dict(self._probs)

    class _ClipSrc:
        enabled = True
        identity_labels = True
        health = {"status": "up"}

        def __init__(self, pairs):
            self._pairs = pairs

        async def embed_and_classify(self, _p):
            return type("R", (), {"ok": True, "top": self._pairs})(), {}, np.ones(1024, np.float32)

    az = type("Az", (), {"enabled": False, "status": lambda self: "disabled"})()
    rec = type("Rec", (), {"enabled": False})()
    vit_benign = _VitT4({"carton_beverage": 0.92, "paper": 0.04})
    orch_ok = Orchestrator(
        _ClipSrc([("carton_beverage", 0.70), ("paper", 0.25)]), az, rec, None,
        clip=_ClipSrc([("carton_beverage", 0.65), ("paper", 0.30)]),
        student=_Stu({"paper": 0.50, "carton_beverage": 0.42}),
        conformal=_NoExit(), meta_stacker=_stacker_v8(), vit_t4=vit_benign,
    )
    res_ok = asyncio.run(orch_ok.run(_prep(), "en", "req-active-ok"))
    assert vit_benign.calls == 1
    assert res_ok["status"] == "ok" and res_ok["category"]["id"] == "carton_beverage"
    assert any(s["name"] == "vit_t4" and s["ok"] for s in res_ok["sources"])
    assert any(r.startswith("vit_t4:") for r in res_ok["reason"])

    # High #1 regression guard: benign student/CLIP + ViT hazard (>= 0.12) must never emit benign "ok"
    for vit_haz in ({"medical": 0.85, "plastic_pet": 0.10}, {"medical": 0.42, "plastic_pet": 0.45}):
        orch_haz = Orchestrator(
            _ClipSrc([("plastic_pet", 0.72), ("medical", 0.02)]), az, rec, None,
            clip=_ClipSrc([("plastic_pet", 0.72), ("medical", 0.02)]),
            student=_Stu({"plastic_pet": 0.80, "glass": 0.10, "medical": 0.02}),
            conformal=_NoExit(), meta_stacker=_stacker_v8(), vit_t4=_VitT4(vit_haz),
        )
        res_haz = asyncio.run(orch_haz.run(_prep(), "en", "req-vit-haz"))
        assert vit_haz["medical"] == 0.85 or res_haz["status"] == "uncertain"
        assert res_haz["hazard"] is True
        assert not (res_haz["status"] == "ok" and (res_haz.get("category") or {}).get("id") == "plastic_pet")
