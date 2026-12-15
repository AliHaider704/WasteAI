# File: scripts/modal_gen2_cache.py
"""Gen-2 Wave 2A: Modal L40S multi-view consistent C-RADIOv4 + SigLIP2 FP16 feature cache."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import numpy as np

try:
    import modal
except ImportError:
    modal = None

ROOT = Path(__file__).resolve().parents[1]
SERVER_DIR = ROOT / "server"
DATA_DIR = SERVER_DIR / "data"
CONTEXT_REPORTS = ROOT.parent / "waste_context" / "eval_reports"
LOCAL_SHARDS = ROOT.parent / "local_models" / "gen2_shards"
LOCAL_CACHE_META = ROOT.parent / "local_models" / "gen2_cache_meta"

APP_NAME = "wasteai-gen2-cache"
VOL_NAME = "wasteai-gen2-tmp"
L40S_USD_PER_HR = 1.95
SIGLIP_REPO = "google/siglip2-large-patch16-256"
RADIO_REPO = "nvidia/C-RADIOv4-SO400M"
CATS_26 = (
    "battery", "cardboard", "carton_beverage", "construction", "ewaste_large", "ewaste_small",
    "general_residual", "glass", "hazardous_chemical", "medical", "metal_aluminum", "metal_other",
    "metal_steel", "organic_food", "organic_garden", "paper", "plastic_hdpe", "plastic_ldpe",
    "plastic_other", "plastic_pet", "plastic_pp", "plastic_ps", "plastic_pvc", "plastic_unknown",
    "textile", "wood",
)
EVAL_MANIFESTS = (
    "eval_manifest_30.json", "eval_manifest_200.json",
    "eval_manifest_iraqi_val.json", "eval_manifest_medical_ext.json",
)


def _gpu_extract_impl(batch_size: int = 192, num_workers: int = 6) -> dict:
    """Run inside Modal L40S container to extract K=3 view-consistent teacher shards."""
    import gen2_views as gv
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset
    from torchvision import transforms
    from transformers import AutoModel

    t_start = time.perf_counter()
    vol_root = Path("/vol")
    shards_dir, cache_dir = vol_root / "shards", vol_root / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _load_meta(name: str) -> dict:
        meta = json.loads((shards_dir / f"{name}_meta.json").read_text(encoding="utf-8"))
        for sh in meta["shards"]:
            got = hashlib.sha256((shards_dir / sh["file"]).read_bytes()).hexdigest()
            if got != sh["sha256"]:
                raise RuntimeError(f"shard sha256 mismatch: {sh['file']}")
        return meta

    train_m, vs_m, vc_m = _load_meta("train"), _load_meta("val_stacker"), _load_meta("val_conformal")
    by_shard: dict[str, list[dict]] = {}
    for rec in train_m["records"]:
        by_shard.setdefault(rec["shard"], []).append(rec)

    def _unpack_shard(tar_name: str, dst: Path) -> Path:
        if dst.exists():
            shutil.rmtree(dst)
        dst.mkdir(parents=True, exist_ok=True)
        with tarfile.open(shards_dir / tar_name, "r") as tf:
            tf.extractall(dst, filter="data")
        return dst

    class _MultiViewDS(Dataset):
        def __init__(self, root: Path, recs: list[dict], tfm, multi: bool):
            self.root, self.recs, self.tfm, self.multi = root, recs, tfm, multi

        def __len__(self) -> int:
            return len(self.recs)

        def __getitem__(self, i: int):
            r = self.recs[i]
            with Image.open(self.root / r["member"]) as raw:
                rgb = raw.convert("RGB")
                im = (
                    gv.make_camera_view(rgb, r["idx"], k, 288)
                    for k in range(3)
                ) if self.multi else None
                if im is None:
                    v = gv.make_clean_eval_view(rgb, 288).resize((256, 256), Image.Resampling.BILINEAR)
                    return self.tfm(v)
                return torch.stack([
                    self.tfm(view.resize((256, 256), Image.Resampling.BILINEAR)) for view in im
                ])

    def _run_model(model, kind: str, recs: list[dict], tar_name: str, tfm, multi: bool) -> np.ndarray:
        sdir = _unpack_shard(tar_name, Path("/tmp/cur_shard"))
        bs = max(16, batch_size // 3) if multi else batch_size
        dl = DataLoader(
            _MultiViewDS(sdir, recs, tfm, multi), batch_size=bs, shuffle=False,
            num_workers=num_workers, pin_memory=True, persistent_workers=num_workers > 0,
        )
        outs = []
        with torch.inference_mode(), torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            for x in dl:
                n = x.shape[0]
                flat = x.view(n * 3, *x.shape[2:]) if multi else x
                dt = torch.float32 if kind == "radio" else torch.float16
                xd = flat.to(device, dtype=dt, non_blocking=True)
                if kind == "radio":
                    out = model(xd)
                    emb = out.summary if hasattr(out, "summary") else out[0]
                else:
                    emb = model(pixel_values=xd).pooler_output
                arr = F.normalize(emb.float(), dim=-1).cpu().numpy().astype(np.float16)
                outs.append(arr.reshape(n, 3, -1) if multi else arr)
        del dl
        shutil.rmtree(sdir, ignore_errors=True)
        return np.concatenate(outs, axis=0)

    def _save_npy(path: Path, arr: np.ndarray) -> dict:
        if not np.isfinite(arr).all():
            raise RuntimeError(f"non-finite values detected in {path.name}")
        tmp = path.with_name(f".tmp_{path.name}")
        with tmp.open("wb") as fh:
            np.save(fh, arr)
        os.replace(tmp, path)
        return {"bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "shape": list(arr.shape), "dtype": str(arr.dtype)}

    def _file_entry(path: Path, arr: np.ndarray | None = None) -> dict:
        if arr is None:
            arr = np.load(path, mmap_mode="r")
        return {"bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "shape": list(arr.shape), "dtype": str(arr.dtype)}

    shards_sig = hashlib.sha256(json.dumps(train_m["shards"], sort_keys=True).encode("utf-8")).hexdigest()
    sig_stamp = cache_dir / "siglip_shards.sig"
    files_manifest: dict[str, dict] = {}
    sig_ready = (
        (cache_dir / "siglip_mean.npy").is_file()
        and (cache_dir / "siglip_val_stacker.npy").is_file()
        and (cache_dir / "siglip_val_conformal.npy").is_file()
        and (not sig_stamp.is_file() or sig_stamp.read_text("utf-8").strip() == shards_sig)
        and all((cache_dir / f"siglip_train_{i:02d}.npy").is_file() for i in range(len(train_m["shards"])))
    )

    if sig_ready:
        for i, sh in enumerate(train_m["shards"]):
            fn = f"siglip_train_{i:02d}.npy"
            a = np.load(cache_dir / fn, mmap_mode="r")
            if a.shape != (sh["count"], 3, 1024) or not np.isfinite(a).all():
                sig_ready = False
                break
            files_manifest[fn] = _file_entry(cache_dir / fn, a)
    if sig_ready:
        sm = np.load(cache_dir / "siglip_mean.npy")
        vs_sig = np.load(cache_dir / "siglip_val_stacker.npy")
        vc_sig = np.load(cache_dir / "siglip_val_conformal.npy")
        valid_vals = (
            sm.shape == (1024,)
            and vs_sig.shape == (vs_m["count"], 1024)
            and vc_sig.shape == (vc_m["count"], 1024)
            and bool(np.isfinite(sm).all() and np.isfinite(vs_sig).all() and np.isfinite(vc_sig).all())
        )
        if valid_vals:
            files_manifest["siglip_mean.npy"] = _file_entry(cache_dir / "siglip_mean.npy", sm)
            vs_path = cache_dir / "siglip_val_stacker.npy"
            files_manifest["siglip_val_stacker.npy"] = _file_entry(vs_path, vs_sig)
            vc_path = cache_dir / "siglip_val_conformal.npy"
            files_manifest["siglip_val_conformal.npy"] = _file_entry(vc_path, vc_sig)
            print("[phase A] reused committed SigLIP2 cache shards", flush=True)
        else:
            sig_ready = False
            files_manifest.clear()
    if not sig_ready:
        sig_tfm = transforms.Compose([
            transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ])
        sig_full = AutoModel.from_pretrained(SIGLIP_REPO, torch_dtype=torch.float16)
        sig_model = sig_full.vision_model.eval().to(device)
        del sig_full

        sig_sum = np.zeros(1024, dtype=np.float64)
        sig_n = 0
        for s_idx, sh in enumerate(train_m["shards"]):
            arr = _run_model(sig_model, "siglip", by_shard[sh["file"]], sh["file"], sig_tfm, True)
            fname = f"siglip_train_{s_idx:02d}.npy"
            files_manifest[fname] = _save_npy(cache_dir / fname, arr)
            sig_sum += arr.reshape(-1, 1024).astype(np.float64).sum(axis=0)
            sig_n += arr.shape[0] * 3
        sig_mean = (sig_sum / max(1, sig_n)).astype(np.float32)
        files_manifest["siglip_mean.npy"] = _save_npy(cache_dir / "siglip_mean.npy", sig_mean)

        vs_sig = _run_model(sig_model, "siglip", vs_m["records"], vs_m["shards"][0]["file"], sig_tfm, False)
        vc_sig = _run_model(sig_model, "siglip", vc_m["records"], vc_m["shards"][0]["file"], sig_tfm, False)
        files_manifest["siglip_val_stacker.npy"] = _save_npy(cache_dir / "siglip_val_stacker.npy", vs_sig)
        files_manifest["siglip_val_conformal.npy"] = _save_npy(cache_dir / "siglip_val_conformal.npy", vc_sig)
        sig_stamp.write_text(shards_sig, encoding="utf-8")
        del sig_model
        gc.collect()
        torch.cuda.empty_cache()
        modal.Volume.from_name(VOL_NAME).commit()

    tmeta = shards_dir / "text_meta"
    txt_cats = json.loads((tmeta / "clip_text.json").read_text("utf-8"))["categories"]
    c_ids = sorted(txt_cats)
    c_mat = np.asarray([txt_cats[c] for c in c_ids], dtype=np.float32)
    c_mat /= np.linalg.norm(c_mat, axis=1, keepdims=True) + 1e-12
    sub_items = json.loads((tmeta / "sublabels.json").read_text("utf-8"))["items"]
    sub_mat = np.load(tmeta / "sublabels_clip.npz")["mat"].astype(np.float32)
    sub_mat /= np.linalg.norm(sub_mat, axis=1, keepdims=True) + 1e-12
    sub_groups = [[i for i, it in enumerate(sub_items) if it["cat"] == c] for c in c_ids]

    def _sig_logits(emb: np.ndarray, recs: list[dict], fname: str) -> float:
        ef = emb.astype(np.float32)
        u = ef / np.maximum(np.linalg.norm(ef, axis=1, keepdims=True), 1e-12)
        cs = u @ c_mat.T
        ss = u @ sub_mat.T
        sm = np.column_stack([ss[:, g].max(axis=1) if g else cs[:, ci] for ci, g in enumerate(sub_groups)])
        logits = (0.60 * cs + 0.40 * sm).astype(np.float32)
        files_manifest[fname] = _save_npy(cache_dir / fname, logits)
        gt = np.array([c_ids.index(r["label"]) for r in recs], dtype=np.int64)
        return round(float((logits.argmax(axis=1) == gt).mean()), 4)

    vs_top1 = _sig_logits(vs_sig, vs_m["records"], "val_stacker_siglip_logits.npy")
    vc_top1 = _sig_logits(vc_sig, vc_m["records"], "val_conformal_siglip_logits.npy")

    rad_tfm = transforms.ToTensor()
    rad_model = AutoModel.from_pretrained(RADIO_REPO, trust_remote_code=True).eval().to(device)
    raw_dir = Path("/tmp/radio_raw")
    raw_dir.mkdir(parents=True, exist_ok=True)
    rad_sum = None
    rad_n = 0
    raw_cos = 0.0
    for s_idx, sh in enumerate(train_m["shards"]):
        arr = _run_model(rad_model, "radio", by_shard[sh["file"]], sh["file"], rad_tfm, True)
        np.save(raw_dir / f"t_{s_idx:02d}.npy", arr)
        flat = arr.reshape(-1, arr.shape[-1]).astype(np.float64)
        rad_sum = flat.sum(axis=0) if rad_sum is None else (rad_sum + flat.sum(axis=0))
        rad_n += flat.shape[0]
        if s_idx == 0:
            s0 = arr[: min(512, len(arr)), 0].astype(np.float32)
            raw_cos = round(float(((s0 @ s0.T).sum() - len(s0)) / max(1, len(s0) * (len(s0) - 1))), 4)

    vs_raw = _run_model(rad_model, "radio", vs_m["records"], vs_m["shards"][0]["file"], rad_tfm, False)
    vc_raw = _run_model(rad_model, "radio", vc_m["records"], vc_m["shards"][0]["file"], rad_tfm, False)
    del rad_model
    gc.collect()
    torch.cuda.empty_cache()

    radio_mean = (rad_sum / max(1, rad_n)).astype(np.float32)
    radio_dim = int(radio_mean.shape[0])
    files_manifest["radio_mean.npy"] = _save_npy(cache_dir / "radio_mean.npy", radio_mean)
    iso_cos = 0.0
    for s_idx in range(len(train_m["shards"])):
        iso = gv.isotropic_normalize(np.load(raw_dir / f"t_{s_idx:02d}.npy"), radio_mean)
        if s_idx == 0:
            s0 = iso[: min(512, len(iso)), 0].astype(np.float32)
            iso_cos = round(float(((s0 @ s0.T).sum() - len(s0)) / max(1, len(s0) * (len(s0) - 1))), 4)
        rname = f"radio_train_{s_idx:02d}.npy"
        files_manifest[rname] = _save_npy(cache_dir / rname, iso)
    shutil.rmtree(raw_dir, ignore_errors=True)
    files_manifest["radio_val_stacker.npy"] = _save_npy(
        cache_dir / "radio_val_stacker.npy", gv.isotropic_normalize(vs_raw, radio_mean),
    )
    files_manifest["radio_val_conformal.npy"] = _save_npy(
        cache_dir / "radio_val_conformal.npy", gv.isotropic_normalize(vc_raw, radio_mean),
    )

    gpu_s = round(time.perf_counter() - t_start, 2)
    est_usd = round(gpu_s / 3600.0 * L40S_USD_PER_HR, 4)
    summary = {
        "train_total": int(train_m["count"]), "views_per_image": 3, "train_shards": len(train_m["shards"]),
        "val_stacker": int(vs_m["count"]), "val_conformal": int(vc_m["count"]),
        "siglip_dim": 1024, "radio_dim": radio_dim, "nan_inf_count": 0,
        "val_stacker_siglip_top1": vs_top1, "val_conformal_siglip_top1": vc_top1,
        "radio_raw_avg_cos": raw_cos, "radio_iso_avg_cos": iso_cos,
        "gpu_seconds": gpu_s, "gpu_type": "L40S", "est_usd": est_usd,
        "files": files_manifest,
    }
    (cache_dir / "cache_manifest.json").write_bytes((json.dumps(summary, indent=2) + "\n").encode("utf-8"))
    vol = modal.Volume.from_name(VOL_NAME)
    vol.commit()
    return summary


if modal is not None:
    image = (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install(
            "torch==2.5.1", "torchvision==0.20.1", "timm>=1.0.15", "open-clip-torch", "setuptools",
            "transformers>=4.51.3,<5.0", "einops", "safetensors", "pillow", "numpy", "scipy",
        )
        .add_local_file(Path(__file__).with_name("gen2_views.py"), "/root/gen2_views.py")
    )
    app = modal.App(APP_NAME)
    vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

    @app.function(image=image, gpu="L40S", cpu=8, memory=32768, timeout=3600, volumes={"/vol": vol})
    def extract_teacher_cache(batch_size: int = 192, num_workers: int = 6) -> dict:
        return _gpu_extract_impl(batch_size, num_workers)


def _verify_no_eval_leak(split_names: tuple[str, ...]) -> None:
    eval_paths: set[str] = set()
    eval_hashes: list[int] = []
    for m in EVAL_MANIFESTS:
        for r in json.loads((CONTEXT_REPORTS / m).read_text("utf-8"))["items"]:
            eval_paths.add(str(Path(r["path"]).resolve()).lower())
            eval_hashes.append(int(r["dhash"], 16))
    for s in split_names:
        items = json.loads((CONTEXT_REPORTS / f"gen2_{s}.json").read_text("utf-8"))["items"]
        spaths = {str(Path(it["path"]).resolve()).lower() for it in items}
        assert not (spaths & eval_paths), f"path leak in {s}"
        for it in items:
            h = int(it["dhash"], 16)
            if any((h ^ eh).bit_count() <= 6 for eh in eval_hashes):
                raise AssertionError(f"dHash leak (<=6) in {s}")
    print(f"[leak ok] verified {split_names} against {len(eval_hashes)} eval hashes", flush=True)


def main(argv: list[str] | None = None) -> int:
    sys.path.insert(0, str(ROOT / "scripts"))
    import gen2_views as gv
    import modal_guard as mg

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pack", action="store_true")
    ap.add_argument("--upload", action="store_true")
    ap.add_argument("--run-gpu", action="store_true")
    ap.add_argument("--shards-dir", type=Path, default=LOCAL_SHARDS)
    ap.add_argument("--summary-out", type=Path, default=CONTEXT_REPORTS / "gen2_teacher_cache_summary.json")
    ap.add_argument("--batch-size", type=int, default=192)
    args = ap.parse_args(argv)

    if args.pack:
        _verify_no_eval_leak(("train", "val_stacker", "val_conformal"))
        for split in ("train", "val_stacker", "val_conformal"):
            m = gv.pack_split_shards(CONTEXT_REPORTS / f"gen2_{split}.json", args.shards_dir, split, CATS_26)
            print(f"[packed] {split}: count={m['count']} shards={len(m['shards'])}", flush=True)
        tmeta = args.shards_dir / "text_meta"
        tmeta.mkdir(parents=True, exist_ok=True)
        for fn in ("clip_text.json", "sublabels.json", "sublabels_clip.npz"):
            shutil.copy2(DATA_DIR / fn, tmeta / fn)
        tot_mb = sum(p.stat().st_size for p in args.shards_dir.rglob("*") if p.is_file()) / (1024 * 1024)
        print(f"[pack done] total={tot_mb:.1f} MB in {args.shards_dir}", flush=True)

    if args.upload:
        if modal is None:
            raise RuntimeError("modal package required for --upload")
        v = modal.Volume.from_name(VOL_NAME, create_if_missing=True)
        with v.batch_upload(force=True) as batch:
            batch.put_directory(str(args.shards_dir), "/shards", recursive=True)
        print(f"[uploaded] {args.shards_dir} -> {VOL_NAME}:/shards", flush=True)

    if args.run_gpu:
        if modal is None:
            raise RuntimeError("modal package required for --run-gpu")
        mg.check_fallback_disabled()
        mg.check_budget(planned_usd=6.0)
        with app.run():
            summary = extract_teacher_cache.remote(batch_size=args.batch_size)
        mg.record_spend(
            mg.DEFAULT_LEDGER, "gen2_wave2a_teacher_cache", float(summary.get("est_usd", 0.0)),
            f"L40S {summary.get('gpu_seconds')}s, K=3 train+val, radio_dim={summary.get('radio_dim')}",
        )
        gv.verify_cache_manifest(summary, 87153, 1912, 1931)
        if float(summary["est_usd"]) > 6.0:
            raise RuntimeError(f"Part 3 Modal est_usd exceeded $6: {summary['est_usd']}")
        args.summary_out.parent.mkdir(parents=True, exist_ok=True)
        args.summary_out.write_bytes((json.dumps(summary, indent=2) + "\n").encode("utf-8"))
        LOCAL_CACHE_META.mkdir(parents=True, exist_ok=True)
        rv = modal.Volume.from_name(VOL_NAME)
        for fn in ("cache_manifest.json", "siglip_mean.npy", "radio_mean.npy",
                   "val_stacker_siglip_logits.npy", "val_conformal_siglip_logits.npy"):
            raw_bytes = b"".join(rv.read_file(f"/cache/{fn}"))
            exp_sha = (summary.get("files") or {}).get(fn, {}).get("sha256", "")
            if exp_sha and hashlib.sha256(raw_bytes).hexdigest() != exp_sha:
                raise RuntimeError(f"Downloaded cache file sha256 mismatch: {fn}")
            (LOCAL_CACHE_META / fn).write_bytes(raw_bytes)
        proc = subprocess.run(mg.resolve_modal_bin() + ["container", "list", "--json"],
                              capture_output=True, text=True, check=True)
        if proc.stdout.strip() not in ("", "[]"):
            raise RuntimeError(f"Stale running Modal containers found: {proc.stdout}")
        print(
            f"[gpu done] est=${summary['est_usd']:.4f} "
            f"iso={summary['radio_iso_avg_cos']} < raw={summary['radio_raw_avg_cos']}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
