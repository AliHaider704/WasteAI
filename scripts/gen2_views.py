# File: scripts/gen2_views.py
"""Deterministic multi-view generator, tar shard packer & SigLino normalization for Gen-2."""
from __future__ import annotations

import hashlib
import io
import json
import random
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps

Image.MAX_IMAGE_PIXELS = None


def view_seed(item_idx: int, view_k: int, base_seed: int = 202602) -> int:
    """Return deterministic 64-bit integer seed for (item_idx, view_k)."""
    dig = hashlib.sha256(f"{base_seed}:{item_idx}:{view_k}".encode()).digest()
    return int.from_bytes(dig[:8], "big")


def _crop_frac(img: Image.Image, rng: random.Random, lo: float, hi: float) -> Image.Image:
    w, h = img.size
    frac = rng.uniform(lo, hi)
    cw, ch = max(16, int(round(w * frac))), max(16, int(round(h * frac)))
    x0 = rng.randint(0, max(0, w - cw))
    y0 = rng.randint(0, max(0, h - ch))
    return img.crop((x0, y0, x0 + cw, y0 + ch))


def _border_mean_rgb(img: Image.Image) -> tuple[int, int, int]:
    arr = np.asarray(img.resize((32, 32), Image.Resampling.BILINEAR), dtype=np.float32)
    edges = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]], axis=0)
    m = edges.mean(axis=0)
    return int(round(m[0])), int(round(m[1])), int(round(m[2]))


def make_camera_view(
    img: Image.Image, item_idx: int, view_k: int, out_size: int = 288, base_seed: int = 202602,
) -> Image.Image:
    """Produce deterministic camera view k in {0,1,2} matching Beyer View Consistency."""
    if view_k not in (0, 1, 2):
        raise ValueError(f"view_k must be 0, 1, or 2; got {view_k!r}")
    rng = random.Random(view_seed(item_idx, view_k, base_seed))
    rgb = img if img.mode == "RGB" else img.convert("RGB")
    if view_k == 0:
        out = _crop_frac(rgb, rng, 0.90, 1.00)
        if rng.random() < 0.5:
            out = ImageOps.mirror(out)
        return out.resize((out_size, out_size), Image.Resampling.BILINEAR)
    if view_k == 1:
        fill = _border_mean_rgb(rgb)
        ang = rng.uniform(-18.0, 18.0)
        rot = rgb.rotate(ang, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=fill)
        out = _crop_frac(rot, rng, 0.78, 0.94).resize((out_size, out_size), Image.Resampling.BILINEAR)
        if rng.random() < 0.5:
            out = ImageOps.mirror(out)
        draw = ImageDraw.Draw(out)
        side = rng.randrange(4)
        thick = int(round(out_size * rng.uniform(0.06, 0.14)))
        col = tuple(int(max(0, min(255, c + rng.randint(-28, 28)))) for c in fill)
        boxes = (
            (0, 0, out_size, thick),
            (0, out_size - thick, out_size, out_size),
            (0, 0, thick, out_size),
            (out_size - thick, 0, out_size, out_size),
        )
        draw.rectangle(boxes[side], fill=col)
        return out

    out = _crop_frac(rgb, rng, 0.82, 0.98)
    out = ImageEnhance.Brightness(out).enhance(rng.uniform(0.68, 1.28))
    out = ImageEnhance.Contrast(out).enhance(rng.uniform(0.72, 1.28))
    out = ImageEnhance.Color(out).enhance(rng.uniform(0.70, 1.30))
    arr = np.asarray(out, dtype=np.float32)
    gains = np.array([rng.uniform(0.88, 1.12) for _ in range(3)], dtype=np.float32)
    out = Image.fromarray(np.clip(arr * gains[None, None, :], 0.0, 255.0).astype(np.uint8))
    out = out.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.4, 1.2)))
    out = out.resize((out_size, out_size), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    out.save(buf, format="JPEG", quality=rng.randint(38, 68))
    buf.seek(0)
    with Image.open(buf) as decoded:
        return decoded.convert("RGB")


def make_clean_eval_view(img: Image.Image, out_size: int = 288) -> Image.Image:
    """Clean RGB resize matching VisionStudent._preprocess."""
    rgb = img if img.mode == "RGB" else img.convert("RGB")
    if rgb.size == (out_size, out_size):
        return rgb
    return rgb.resize((out_size, out_size), Image.Resampling.BILINEAR)


def isotropic_normalize(vecs: np.ndarray, mean: np.ndarray) -> np.ndarray:
    """Apply SigLino-style mean-centering & L2 re-normalization into FP16."""
    v = np.asarray(vecs, dtype=np.float32)
    m = np.asarray(mean, dtype=np.float32).reshape(-1)
    if v.ndim < 2 or v.shape[-1] != m.shape[0]:
        raise ValueError(f"shape mismatch: vecs={v.shape} mean={m.shape}")
    v = v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
    centered = v - m.reshape((1,) * (v.ndim - 1) + (m.shape[0],))
    centered = centered / np.maximum(np.linalg.norm(centered, axis=-1, keepdims=True), 1e-12)
    if not np.isfinite(centered).all():
        raise ValueError("non-finite values in isotropic_normalize output")
    return centered.astype(np.float16)


def _encode_member(args: tuple[int, dict, int, int]) -> tuple[int, bytes]:
    idx, item, max_side, quality = args
    with Image.open(item["path"]) as raw:
        rgb = ImageOps.exif_transpose(raw).convert("RGB")
    rgb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=quality, optimize=True)
    return idx, buf.getvalue()


def pack_split_shards(
    manifest_path: Path,
    out_dir: Path,
    split_name: str,
    cats_26: tuple[str, ...],
    shard_size: int = 8000,
    max_side: int = 320,
    jpeg_quality: int = 88,
    workers: int = 12,
) -> dict:
    """Pack a split manifest into deterministic uncompressed JPEG .tar shards + metadata JSON."""
    items = json.loads(manifest_path.read_text(encoding="utf-8"))["items"]
    cat_to_i = {c: i for i, c in enumerate(cats_26)}
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(i, it, max_side, jpeg_quality) for i, it in enumerate(items)]
    shards_meta: list[dict] = []
    records: list[dict] = []

    with ThreadPoolExecutor(max_workers=workers) as ex:
        encoded = list(ex.map(_encode_member, jobs, chunksize=32))

    for s_id, start in enumerate(range(0, len(items), shard_size)):
        end = min(len(items), start + shard_size)
        tar_name = f"{split_name}_{s_id:02d}.tar"
        tar_path = out_dir / tar_name
        with tarfile.open(tar_path, "w") as tf:
            for idx, jpg in encoded[start:end]:
                member = f"{idx:06d}.jpg"
                ti = tarfile.TarInfo(member)
                ti.size = len(jpg)
                ti.mtime = 0
                tf.addfile(ti, io.BytesIO(jpg))
                it = items[idx]
                lbl = str(it["label"])
                records.append({
                    "idx": idx, "shard": tar_name, "member": member,
                    "label": lbl, "cat_idx": cat_to_i[lbl],
                    "iraqi": int(it.get("iraqi", 0)), "dhash": str(it.get("dhash", "")),
                })
        sha = hashlib.sha256(tar_path.read_bytes()).hexdigest()
        shards_meta.append({
            "file": tar_name, "count": end - start,
            "bytes": tar_path.stat().st_size, "sha256": sha,
        })

    meta = {"split": split_name, "count": len(records), "shards": shards_meta, "records": records}
    meta_path = out_dir / f"{split_name}_meta.json"
    meta_path.write_bytes((json.dumps(meta) + "\n").encode("utf-8"))
    return meta


def verify_cache_manifest(
    manifest: dict, expected_train: int, expected_val_stacker: int, expected_val_conformal: int,
) -> None:
    """Assert exact row/view alignment, zero NaN/Inf, SHA-256 presence, and teacher sanity."""
    if int(manifest.get("train_total", -1)) != expected_train:
        raise ValueError(f"train_total mismatch: {manifest.get('train_total')} != {expected_train}")
    if int(manifest.get("views_per_image", -1)) != 3:
        raise ValueError(f"views_per_image != 3: {manifest.get('views_per_image')}")
    if int(manifest.get("val_stacker", -1)) != expected_val_stacker:
        raise ValueError(f"val_stacker mismatch: {manifest.get('val_stacker')}")
    if int(manifest.get("val_conformal", -1)) != expected_val_conformal:
        raise ValueError(f"val_conformal mismatch: {manifest.get('val_conformal')}")
    if int(manifest.get("siglip_dim", 0)) != 1024 or int(manifest.get("radio_dim", 0)) <= 0:
        raise ValueError(f"bad feature dims: {manifest}")
    if int(manifest.get("nan_inf_count", 1)) != 0:
        raise ValueError(f"non-zero NaN/Inf count: {manifest.get('nan_inf_count')}")
    if float(manifest.get("val_stacker_siglip_top1", 0.0)) < 0.45:
        raise ValueError(f"SigLIP2 val_stacker top1 too low: {manifest.get('val_stacker_siglip_top1')}")
    files = manifest.get("files") or {}
    if not files:
        raise ValueError("empty cache manifest file SHA-256 table")
    for name, info in files.items():
        if not info.get("sha256") or len(str(info["sha256"])) != 64:
            raise ValueError(f"missing/invalid sha256 for {name}")
