# File: server/tests/test_wave1b_mobileclip2.py
"""Wave 1B tests: unit normalization and re-encoded SigLIP2 + MobileCLIP2-S3 vectors."""
from __future__ import annotations

import asyncio
from pathlib import Path

import numpy as np
from PIL import Image

from app import aggregator, config, orchestrator
from app.imaging import PreparedImage
from app.sources.vision_clip import DATA_DIR, VisionClip, load_sublabels, load_text_vectors


def test_unit_norm_preprocessing_preserves_zero_one_range():
    ids = ["glass", "paper"]
    mat = np.eye(2, dtype=np.float32)
    vc = VisionClip(None, ids, mat, size=32, norm="unit", letterbox=False)
    img = PreparedImage(Image.new("RGB", (32, 32), (255, 128, 0)), "unit")
    arr = vc._preprocess(img)
    assert arr.shape == (1, 3, 32, 32) and arr.dtype == np.float32
    assert abs(float(arr[0, 0, 0, 0]) - 1.0) < 1e-4
    assert abs(float(arr[0, 1, 0, 0]) - (128.0 / 255.0)) < 1e-3
    assert abs(float(arr[0, 2, 0, 0]) - 0.0) < 1e-4


def test_clip_and_mobileclip2_vectors_align_with_sublabels():
    expected_ids = set(aggregator.GROUP_OF)
    for txt_name, npz_name, dim in [
        ("clip_text.json", "sublabels_clip.npz", 1024),
        ("clip2_text.json", "sublabels_clip2.npz", 768),
    ]:
        txt_path = Path(DATA_DIR) / txt_name
        npz_path = Path(DATA_DIR) / npz_name
        ids, mat = load_text_vectors(txt_path)
        assert set(ids) == expected_ids
        assert mat.shape == (26, dim)
        assert np.isfinite(mat).all()
        assert np.allclose(np.linalg.norm(mat, axis=1), 1.0, atol=1e-4)

        items, sub_mat = load_sublabels(npz_path)
        assert len(items) == 660 and sub_mat is not None
        assert sub_mat.shape == (660, dim)
        assert np.isfinite(sub_mat).all()
        assert np.allclose(np.linalg.norm(sub_mat, axis=1), 1.0, atol=1e-4)


def test_onnx_lock_serializes_concurrent_requests(monkeypatch):
    monkeypatch.setenv("ONNX_SEQUENTIAL", "true")
    config.get_settings.cache_clear()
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
    orch.local.__class__.__name__ = "VisionClip"

    async def run_two():
        return await asyncio.gather(
            orch.run(b"x", "en", "rid-1"),
            orch.run(b"y", "en", "rid-2"),
        )

    try:
        res1, res2 = asyncio.run(run_two())
        assert peak == 1
        assert res1["status"] == "ok" and res2["status"] == "ok"
    finally:
        config.get_settings.cache_clear()
