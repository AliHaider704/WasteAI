# File: scripts/bench_arm64_gen2.py
"""Part 2 ARM64 D-009 gate: export dummy INT8 candidates, benchmark on Oracle, select winner."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np

TIER1_PRIORITY = (
    "dinov3_convnext_base_288",
    "dinov3_convnext_base_256",
    "dinov3_convnext_small_256",
    "convnext_small_224_live",
)

CANDIDATES = (
    ("dinov3_convnext_small_256", "convnext_small", 256),
    ("dinov3_convnext_base_256", "convnext_base", 256),
    ("dinov3_convnext_base_288", "convnext_base", 288),
    ("dinov3_vit_base_224", "vit_base_patch16_dinov3", 224),
)

DFINE_BASE = "https://huggingface.co/onnx-community/dfine_s_coco-ONNX/resolve/main/"


def _vm_rss_mb() -> float:
    status = Path("/proc/self/status")
    if status.is_file():
        for line in status.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("VmRSS:"):
                return round(float(line.split()[1]) / 1024.0, 2)
    return 0.0


def _vm_hwm_mb() -> float:
    status = Path("/proc/self/status")
    if status.is_file():
        for line in status.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("VmHWM:"):
                return round(float(line.split()[1]) / 1024.0, 2)
    return _vm_rss_mb()


def select_tier1_winner(
    results: list[dict], max_p50_ms: float = 420.0, max_delta_rss_mb: float = 250.0,
) -> dict | None:
    """Pick strongest Tier-1 ConvNeXt hitting p50 <= max_p50_ms and +RSS <= max_delta_rss_mb."""
    by_name = {r.get("name"): r for r in results if not r.get("error")}
    for name in TIER1_PRIORITY:
        cand = by_name.get(name)
        if cand is None:
            continue
        if (
            float(cand.get("p50_ms", 1e9)) <= max_p50_ms
            and float(cand.get("delta_rss_mb", 1e9)) <= max_delta_rss_mb
        ):
            return cand
    return None


def _export_one(out_dir: Path, name: str, model_id: str, size: int) -> dict:
    import onnx
    import timm
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from onnxruntime.quantization import QuantType, quant_pre_process, quantize_dynamic

    class _DummyStudent(nn.Module):
        def __init__(self, bb_name: str):
            super().__init__()
            self.bb = timm.create_model(bb_name, pretrained=False, num_classes=0)
            feat = int(self.bb.num_features)
            self.cls = nn.Linear(feat, 26)
            self.emb = nn.Linear(feat, 1024)

        def forward(self, x):
            f = self.bb(x)
            return self.cls(f), F.normalize(self.emb(f), dim=-1)

    used_id = model_id
    try:
        mod = _DummyStudent(model_id).eval()
    except Exception:
        if "dinov3" in model_id:
            used_id = "vit_base_patch16_224"
            mod = _DummyStudent(used_id).eval()
        else:
            raise

    x = torch.randn(1, 3, size, size)
    fp32 = out_dir / f"{name}_fp32.onnx"
    prep = out_dir / f"{name}_prep.onnx"
    int8 = out_dir / f"{name}.onnx"
    try:
        torch.onnx.export(
            mod, x, str(fp32), input_names=["pixel_values"], output_names=["logits", "sublabel_emb"],
            opset_version=17, dynamo=False,
            dynamic_axes={"pixel_values": {0: "batch"}, "logits": {0: "batch"}, "sublabel_emb": {0: "batch"}},
        )
    except Exception:
        if "dinov3" in used_id:
            used_id = "vit_base_patch16_224"
            mod = _DummyStudent(used_id).eval()
            dyn = {"pixel_values": {0: "batch"}, "logits": {0: "batch"}, "sublabel_emb": {0: "batch"}}
            torch.onnx.export(
                mod, x, str(fp32), input_names=["pixel_values"],
                output_names=["logits", "sublabel_emb"],
                opset_version=17, dynamo=False, dynamic_axes=dyn,
            )
        else:
            raise
    onnx.save(onnx.load(str(fp32)), str(fp32), save_as_external_data=False)
    try:
        quant_pre_process(str(fp32), str(prep))
        quantize_dynamic(str(prep), str(int8), weight_type=QuantType.QUInt8)
    except Exception:
        quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QUInt8)
    for tmp in (fp32, prep, out_dir / f"{name}_fp32.onnx.data"):
        tmp.unlink(missing_ok=True)
    return {"name": name, "timm_id": used_id, "size": size, "file": int8.name}


def _download_dfine(out_dir: Path) -> list[dict]:
    meta = []
    for key, rel in (("dfine_s_int8", "onnx/model_int8.onnx"), ("dfine_s_uint8", "onnx/model_uint8.onnx")):
        dst = out_dir / f"{key}.onnx"
        if not dst.is_file() or dst.stat().st_size < 1_000_000:
            req = urllib.request.Request(DFINE_BASE + rel, headers={"User-Agent": "WasteAI-Bench/1.0"})
            with urllib.request.urlopen(req, timeout=120) as r:
                dst.write_bytes(r.read())
        meta.append({"name": key, "size": 640, "file": dst.name})
    return meta


def export_candidates(out_dir: Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = [_export_one(out_dir, n, mid, sz) for n, mid, sz in CANDIDATES]
    manifest.extend(_download_dfine(out_dir))
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[export] wrote {len(manifest)} ONNX files to {out_dir}")
    return 0


def _build_feed(sess, size: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(42)
    feed: dict[str, np.ndarray] = {}
    for inp in sess.get_inputs():
        dims = [
            1 if (d is None or isinstance(d, str)) and i == 0 else (
                size if (d is None or isinstance(d, str)) else int(d)
            )
            for i, d in enumerate(inp.shape)
        ]
        t = inp.type
        if "uint8" in t:
            feed[inp.name] = rng.integers(0, 255, size=dims, dtype=np.uint8)
        elif "int64" in t:
            arr = np.zeros(dims, dtype=np.int64)
            if dims[-1] == 2:
                arr[...] = size
            feed[inp.name] = arr
        elif "int32" in t:
            arr = np.zeros(dims, dtype=np.int32)
            if dims[-1] == 2:
                arr[...] = size
            feed[inp.name] = arr
        else:
            feed[inp.name] = rng.standard_normal(dims, dtype=np.float32)
    return feed


def _bench_single(path: Path, name: str, size: int, threads: int, runs: int, warmup: int,
                  dual_slot: bool) -> dict:
    import onnxruntime as ort

    rss_before = _vm_rss_mb()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    try:
        sess = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
        feed = _build_feed(sess, size)
        for _ in range(warmup):
            sess.run(None, feed)
        times_ms: list[float] = []
        for _ in range(runs):
            t0 = time.perf_counter()
            sess.run(None, feed)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        dual_max_ms = 0.0
        if dual_slot:
            lock = threading.Lock()
            waits: list[float] = []

            def _worker():
                tw = time.perf_counter()
                with lock:
                    sess.run(None, feed)
                waits.append((time.perf_counter() - tw) * 1000.0)

            t1, t2 = threading.Thread(target=_worker), threading.Thread(target=_worker)
            t1.start()
            t2.start()
            t1.join()
            t2.join()
            dual_max_ms = round(max(waits), 2)
        rss_peak = max(_vm_hwm_mb(), _vm_rss_mb())
        arr = np.asarray(times_ms, dtype=np.float64)
        return {
            "name": name, "path": str(path), "size": size, "threads": threads,
            "file_mb": round(path.stat().st_size / (1024 * 1024), 2),
            "rss_before_mb": rss_before, "rss_peak_mb": rss_peak,
            "delta_rss_mb": round(max(0.0, rss_peak - rss_before), 2),
            "p50_ms": round(float(np.percentile(arr, 50)), 2),
            "p95_ms": round(float(np.percentile(arr, 95)), 2),
            "mean_ms": round(float(arr.mean()), 2),
            "dual_slot_max_ms": dual_max_ms,
        }
    except Exception as exc:
        return {"name": name, "path": str(path), "error": f"{type(exc).__name__}: {exc}"}


def run_suite(run_dir: Path, threads: int, runs: int, warmup: int, out_json: Path | None) -> int:
    items = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    live_student = Path(
        "/home/ubuntu/waste_ai/models/student_dinov3_convnext/student_dinov3_convnext_int8.onnx"
    )
    if live_student.is_file():
        items.append({"name": "convnext_small_224_live", "size": 224, "path": str(live_student)})
    live_yolox = Path("/home/ubuntu/waste_ai/models/wave4/yolox_nano.onnx")
    if live_yolox.is_file():
        items.append({"name": "yolox_nano_live", "size": 416, "path": str(live_yolox)})

    results: list[dict] = []
    for it in items:
        raw_p = it.get("path") or it.get("file", "")
        p = Path(raw_p)
        if not p.is_file():
            p = run_dir / Path(raw_p.replace("\\", "/")).name
        cmd = [
            sys.executable, str(Path(__file__).resolve()),
            "--single", str(p), "--name", it["name"], "--size", str(it["size"]),
            "--threads", str(threads), "--runs", str(runs), "--warmup", str(warmup), "--dual-slot",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not proc.stdout.strip():
            results.append({"name": it["name"], "error": proc.stderr.strip() or f"rc={proc.returncode}"})
            continue
        res = json.loads(proc.stdout.strip().splitlines()[-1])
        if "timm_id" in it:
            res["timm_id"] = it["timm_id"]
        results.append(res)
        print(json.dumps(res), flush=True)

    winner = select_tier1_winner(results)
    payload = {
        "cpu_count": os.cpu_count(), "threads": threads, "runs": runs, "warmup": warmup,
        "results": results, "winner_tier1": winner,
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("[winner]", json.dumps(winner))
    return 0 if winner is not None else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--export-dir", type=Path, default=None)
    ap.add_argument("--run-dir", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--single", type=Path, default=None)
    ap.add_argument("--name", default="candidate")
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--dual-slot", action="store_true")
    args = ap.parse_args(argv)
    if args.export_dir is not None:
        return export_candidates(args.export_dir)
    if args.single is not None:
        print(json.dumps(_bench_single(
            args.single, args.name, args.size, args.threads, args.runs, args.warmup, args.dual_slot,
        )))
        return 0
    if args.run_dir is not None:
        return run_suite(args.run_dir, args.threads, args.runs, args.warmup, args.out)
    ap.error("Provide --export-dir, --run-dir, or --single")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
