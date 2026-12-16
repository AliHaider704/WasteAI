# File: server/tests/test_wave0_foundation.py
"""Wave 0 tests: sequential ONNX, cache versioning, SHA-256 verification, thread offload, eval gate."""
from __future__ import annotations

import asyncio
import hashlib
import io
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import cache, concurrency, imaging, orchestrator
from app.config import get_settings
from app.main import app
from app.ratelimit import ip_limiter
from app.routes import classify as classify_route
from app.sources.vision_clip import ClipError, VisionClip

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
import eval_harness  # noqa: E402


def _png(color=(20, 140, 210)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color).save(buf, "PNG")
    return buf.getvalue()


def test_cache_version_breaks_stale_entries(monkeypatch, tmp_path):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "wave0.db"))
    monkeypatch.setattr(ip_limiter, "check", lambda ip: 0)
    monkeypatch.setenv("PIPELINE_VER", "v1")
    get_settings.cache_clear()

    class _Src:
        def __init__(self):
            self.calls = 0

        async def classify(self, data):
            self.calls += 1
            return {"ok": True, "top": [("plastic bottle", 0.95)]}

    class _Off:
        enabled = False

        def status(self):
            return "disabled"

    src = _Src()
    orch = orchestrator.Orchestrator(src, _Off(), _Off())
    monkeypatch.setattr(classify_route, "get_orchestrator", lambda a: orch)
    try:
        with TestClient(app) as client:
            r1 = client.post("/api/v1/classify?lang=en", files={"image": ("a.png", _png(), "image/png")})
            assert r1.status_code == 200 and src.calls == 1
            monkeypatch.setenv("PIPELINE_VER", "v2")
            get_settings.cache_clear()
            r2 = client.post("/api/v1/classify?lang=en", files={"image": ("a.png", _png(), "image/png")})
            assert r2.status_code == 200 and src.calls == 2
    finally:
        get_settings.cache_clear()


def test_vision_clip_sha256_fail_closed(monkeypatch, tmp_path):
    model = tmp_path / "dummy.onnx"
    payload = b"fake-onnx-weights-wave0"
    model.write_bytes(payload)
    good_sha = hashlib.sha256(payload).hexdigest()
    ids = ["plastic_pet", "glass"]
    mat = np.eye(2, dtype=np.float32)

    bad = VisionClip(str(model), ids, mat, expected_sha256="0" * 64)
    with pytest.raises(ClipError, match="sha256_mismatch"):
        bad.load()

    class _FakeSess:
        def get_inputs(self):
            return [SimpleNamespace(name="pixel_values")]

        def get_outputs(self):
            return [SimpleNamespace(name="pooler_output", shape=(1, 2))]

    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(
        SessionOptions=lambda: SimpleNamespace(),
        InferenceSession=lambda *a, **kw: _FakeSess(),
    ))
    good = VisionClip(str(model), ids, mat, expected_sha256=good_sha)
    good.load()
    assert good.ready is True


def test_orchestrator_runs_local_onnx_sequentially(monkeypatch):
    monkeypatch.setenv("ONNX_SEQUENTIAL", "true")
    get_settings.cache_clear()
    active = 0
    peak = 0

    class _ClipSrc:
        enabled = True

        async def embed_and_classify(self, data):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.02)
            active -= 1
            return {"ok": True, "top": [{"label": "glass", "score": 0.9}]}, {}, None

    class _Off:
        enabled = False

        def status(self):
            return "disabled"

    orch = orchestrator.Orchestrator(_ClipSrc(), _Off(), _Off(), clip=_ClipSrc())
    orch.local.__class__.__name__ = "VisionClip"  # treated as identity source
    try:
        res = asyncio.run(orch.run(b"x", "en", "rid-seq"))
        assert peak == 1
        assert [s["name"] for s in res["sources"]] == ["local_onnx", "clip"]
    finally:
        get_settings.cache_clear()


def test_concurrency_wait_and_prepare_offload(monkeypatch, tmp_path):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "prep.db"))
    assert concurrency.MAX_WAIT_S == 8.0
    assert cache.make_key(b"abc", "en", "v2").endswith(":en:v2")
    called = []
    orig_to_thread = asyncio.to_thread

    async def spy(fn, *args, **kwargs):
        called.append(fn)
        return await orig_to_thread(fn, *args, **kwargs)

    monkeypatch.setattr(classify_route.asyncio, "to_thread", spy)
    monkeypatch.setattr(ip_limiter, "check", lambda ip: 0)

    class _Src:
        async def classify(self, data):
            return {"ok": True, "top": [("glass bottle", 0.95)]}

    class _Off:
        enabled = False

        def status(self):
            return "disabled"

    orch = orchestrator.Orchestrator(_Src(), _Off(), _Off())
    monkeypatch.setattr(classify_route, "get_orchestrator", lambda a: orch)
    with TestClient(app) as client:
        files = {"image": ("b.png", _png((50, 60, 70)), "image/png")}
        r = client.post("/api/v1/classify?lang=en", files=files)
    assert r.status_code == 200
    assert imaging.prepare in called


def test_eval_harness_metrics_and_gate(tmp_path):
    p1, p2 = tmp_path / "a.png", tmp_path / "b.png"
    Image.new("RGB", (32, 32), (10, 20, 30)).save(p1)
    Image.new("RGB", (32, 32), (10, 20, 30)).save(p2)
    assert eval_harness.hamming(eval_harness.dhash(p1), eval_harness.dhash(p2)) == 0

    rows = [
        {"label": "battery", "status": "ok", "category_id": "battery", "group": "e-waste",
         "confidence": 0.9, "hazard": True, "elapsed_ms": 900, "azure_called": False},
        {"label": "glass", "status": "ok", "category_id": "glass", "group": "glass",
         "confidence": 0.9, "hazard": False, "elapsed_ms": 1100, "azure_called": True},
    ]
    summary = eval_harness.summarize_metrics(rows)
    assert summary["hazard_recall"] == 1.0 and summary["strict_top1"] == 1.0
    assert summary["benign_count"] == 1 and summary["benign_as_hazard_rate"] == 0.0
    ok, _ = eval_harness.evaluate_gate(summary, summary, max_ece=0.15)
    assert ok is True
    bad = {**summary, "hazard_recall": 0.5}
    ok_bad, _ = eval_harness.evaluate_gate(summary, bad)
    assert ok_bad is False
    bad_fp = eval_harness.summarize_metrics(rows + [
        {"label": "paper", "status": "uncertain", "category_id": None, "group": "",
         "confidence": 0.4, "hazard": True, "elapsed_ms": 1000, "azure_called": False},
    ])
    assert bad_fp["benign_count"] == 2 and bad_fp["benign_as_hazard_rate"] == 0.5
    ok_fp, _ = eval_harness.evaluate_gate(summary, bad_fp, max_benign_as_hazard=0.05)
    assert ok_fp is False
