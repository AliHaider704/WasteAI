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


def unpack_split_shards(shards_dir: Path, split_name: str, dst: Path) -> dict:
    """Verify shard SHA-256 checksums and extract tar shards of `split_name` into `dst`."""
    import shutil

    meta = json.loads((shards_dir / f"{split_name}_meta.json").read_text(encoding="utf-8"))
    shutil.rmtree(dst, ignore_errors=True)
    dst.mkdir(parents=True, exist_ok=True)
    for sh in meta["shards"]:
        tp = shards_dir / sh["file"]
        if hashlib.sha256(tp.read_bytes()).hexdigest() != sh["sha256"]:
            raise RuntimeError(f"shard sha256 mismatch: {sh['file']}")
        with tarfile.open(tp, "r") as tf:
            tf.extractall(dst, filter="data")
    return meta


def build_student_model(
    backbone_id: str = "convnext_base.dinov3_lvd1689m",
    n_classes: int = 26,
    n_groups: int = 7,
    pretrained: bool = True,
    drop_path: float = 0.2,
):
    """Build Multi-Scale GeM DINOv3 ConvNeXt-Base student + auxiliary multi-task heads."""
    import timm
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class _GeM(nn.Module):
        def __init__(self, p: float = 3.0, eps: float = 1e-6):
            super().__init__()
            self.p, self.eps = nn.Parameter(torch.ones(1) * p), eps

        def forward(self, x):
            p = self.p.clamp(1.0, 6.0).float()
            return x.float().clamp(min=self.eps).pow(p).mean(dim=(-2, -1)).pow(1.0 / p)

    class _Gen2StudentNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.bb = timm.create_model(
                backbone_id, pretrained=pretrained, num_classes=0, drop_path_rate=drop_path,
            )
            self.gem3, self.gem4 = _GeM(3.0), _GeM(3.0)
            self.fuse = nn.Sequential(nn.LayerNorm(2560), nn.Linear(2560, 1024))
            nn.init.normal_(self.fuse[1].weight, std=0.01)
            nn.init.zeros_(self.fuse[1].bias)
            self.cls_head = nn.Sequential(nn.Dropout(0.2), nn.Linear(1024, n_classes))
            self.emb_head, self.grp_head = nn.Linear(1024, 1024), nn.Linear(1024, n_groups)
            self.haz_head = nn.Linear(1024, 1)
            self.radio_head = nn.Sequential(nn.Linear(1024, 1536), nn.GELU(), nn.Linear(1536, 2304))

        def forward(self, x):
            f3 = self.bb.stages[2](self.bb.stages[1](self.bb.stages[0](self.bb.stem(x))))
            f4 = self.bb.stages[3](f3)
            g4 = self.bb.head(f4)
            t = g4 + self.fuse(torch.cat([g4, self.gem4(F.relu(f4)), self.gem3(F.relu(f3))], dim=-1))
            emb = F.normalize(self.emb_head(t).float(), dim=-1)
            return (
                self.cls_head(t), emb, self.grp_head(t),
                self.haz_head(t).squeeze(-1), self.radio_head(t).float(),
            )

    return _Gen2StudentNet()


def build_vit_student_model(
    backbone_id: str = "vit_base_patch16_dinov3.lvd1689m",
    n_classes: int = 26,
    n_groups: int = 7,
    pretrained: bool = True,
    drop_path: float = 0.15,
):
    """Build DINOv3 ViT-Base Tier-4 specialist + auxiliary multi-task distillation heads."""
    import timm
    import torch.nn as nn
    import torch.nn.functional as F

    class _Gen2VitNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.bb = timm.create_model(
                backbone_id, pretrained=pretrained, num_classes=0, drop_path_rate=drop_path,
            )
            feat = int(self.bb.num_features)
            self.norm = nn.LayerNorm(feat)
            self.cls_head = nn.Sequential(nn.Dropout(0.2), nn.Linear(feat, n_classes))
            self.emb_head = nn.Linear(feat, 1024)
            self.grp_head = nn.Linear(feat, n_groups)
            self.haz_head = nn.Linear(feat, 1)
            self.radio_head = nn.Sequential(nn.Linear(feat, 1536), nn.GELU(), nn.Linear(1536, 2304))

        def forward(self, x):
            t = self.norm(self.bb(x))
            emb = F.normalize(self.emb_head(t).float(), dim=-1)
            return (
                self.cls_head(t), emb, self.grp_head(t),
                self.haz_head(t).squeeze(-1), self.radio_head(t).float(),
            )

    return _Gen2VitNet()


def enable_ste_weight_qat(model) -> list:
    """Attach per-channel INT8 STE weight fake-quantization hooks; return handles."""
    import torch
    import torch.nn as nn

    def _pre(mod, _inp):
        w = mod.weight
        mod._fp32_w = w
        sc = w.detach().abs().amax(dim=tuple(range(1, w.ndim)), keepdim=True).clamp(min=1e-8) / 127.0
        q = torch.clamp(torch.round(w / sc), -127.0, 127.0) * sc
        mod._parameters["weight"] = w + (q - w).detach()

    def _post(mod, _inp, _out):
        if hasattr(mod, "_fp32_w"):
            mod._parameters["weight"] = mod._fp32_w
            del mod._fp32_w

    hs = []
    subs = (
        model.bb, getattr(model, "fuse", None), getattr(model, "norm", None),
        model.cls_head, model.emb_head,
    )
    for sub in subs:
        if sub is None:
            continue
        for m in sub.modules():
            if isinstance(m, nn.Conv2d | nn.Linear):
                hs.extend((m.register_forward_pre_hook(_pre), m.register_forward_hook(_post)))
    return hs


def export_and_quantize_onnx(net, out_dir: Path, fp32_name: str, int8_name: str, size: int = 288):
    """Export FP32 ONNX (opset 17), check PyTorch parity, and quantize dynamically to INT8."""
    import onnx
    import onnxruntime as ort
    import torch
    import torch.nn as nn

    class _Export(nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base = base

        def forward(self, pixel_values):
            return self.base(pixel_values)[:2]

    out_dir.mkdir(parents=True, exist_ok=True)
    wrapped, dummy = _Export(net.eval().cpu()).eval(), torch.randn(1, 3, size, size)
    with torch.no_grad():
        pt_logits = wrapped(dummy)[0].numpy()
    fp32_p, int8_p = out_dir / fp32_name, out_dir / int8_name
    dyn = {"pixel_values": {0: "batch"}, "logits": {0: "batch"}, "sublabel_emb": {0: "batch"}}
    torch.onnx.export(
        wrapped, dummy, str(fp32_p), input_names=["pixel_values"],
        output_names=["logits", "sublabel_emb"], opset_version=17, dynamo=False, dynamic_axes=dyn,
    )
    onnx.save(onnx.load(str(fp32_p)), str(fp32_p), save_as_external_data=False)
    (out_dir / f"{fp32_name}.data").unlink(missing_ok=True)
    sess = ort.InferenceSession(str(fp32_p), providers=["CPUExecutionProvider"])
    diff = float(np.max(np.abs(pt_logits - sess.run(["logits"], {"pixel_values": dummy.numpy()})[0])))
    if diff >= 1e-2:
        raise RuntimeError(f"PyTorch vs FP32 ONNX logit mismatch: {diff:.5f}")
    del sess
    quantize_fp32_onnx(fp32_p, int8_p)
    return fp32_p, int8_p, diff


def quantize_fp32_onnx(fp32_p: Path, int8_p: Path) -> None:
    """Dynamically quantize FP32 ONNX using per-channel QUInt8 on MatMul/Gemm layers."""
    from onnxruntime.quantization import QuantType, quant_pre_process, quantize_dynamic

    prep_p = int8_p.with_name(f"_prep_{int8_p.name}")
    q_kw = {"weight_type": QuantType.QUInt8, "per_channel": True, "op_types_to_quantize": ["MatMul", "Gemm"]}
    try:
        quant_pre_process(str(fp32_p), str(prep_p))
        quantize_dynamic(str(prep_p), str(int8_p), **q_kw)
    except Exception:
        quantize_dynamic(str(fp32_p), str(int8_p), **q_kw)
    finally:
        prep_p.unlink(missing_ok=True)


def mix_batch_with_teachers(x, ts, tsi, tr, yh, yg, yz, qs, rng):
    """Apply MixUp (25%) or CutMix (25%) consistently across image, labels, and teachers."""
    import math

    import torch
    import torch.nn.functional as F

    r = float(rng.random())
    if r >= 0.50:
        return x, ts, tsi, tr, yh, yg, yz, qs
    b, _, h, w = x.shape
    perm = torch.randperm(b, device=x.device)
    if r < 0.25:
        lam = float(rng.beta(0.4, 0.4))
        xm = lam * x + (1.0 - lam) * x[perm]
    else:
        lam = float(rng.beta(0.8, 0.8))
        cr = math.sqrt(max(0.0, 1.0 - lam))
        cw, ch, cx, cy = int(w * cr), int(h * cr), int(rng.integers(0, w)), int(rng.integers(0, h))
        x1, x2 = max(0, cx - cw // 2), min(w, cx + cw // 2)
        y1, y2 = max(0, cy - ch // 2), min(h, cy + ch // 2)
        xm = x.clone()
        xm[:, :, y1:y2, x1:x2] = x[perm, :, y1:y2, x1:x2]
        lam = 1.0 - ((x2 - x1) * (y2 - y1) / float(w * h))
    m = lambda a: lam * a + (1.0 - lam) * a[perm]  # noqa: E731
    return (xm, F.normalize(m(ts), -1), F.normalize(m(tsi), -1),
            F.normalize(m(tr), -1), m(yh), m(yg), m(yz), m(qs))


def make_image_loader(root: Path, recs: list[dict], img_size: int, train_views: bool, bs: int,
                      num_workers: int = 4, sampler=None, drop_last: bool = False):
    """Create PyTorch DataLoader for deterministic clean or K=3 camera-view JPEG shards."""
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset
    from torchvision import transforms

    tfm = transforms.Compose([
        transforms.ToTensor(), transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])

    class _DS(Dataset):
        def __len__(self):
            return len(recs)

        def __getitem__(self, i: int):
            r, k = recs[i], (int(np.random.randint(3)) if train_views else 0)
            with Image.open(root / r["member"]) as raw:
                rgb = raw.convert("RGB")
                im = (make_camera_view(rgb, r["idx"], k, img_size) if train_views
                      else make_clean_eval_view(rgb, img_size))
            return tfm(im), r["idx"], k, r["cat_idx"]

    kw = {"prefetch_factor": 4, "persistent_workers": train_views} if num_workers > 0 else {}
    return DataLoader(
        _DS(), batch_size=bs, shuffle=False, sampler=sampler, drop_last=drop_last,
        num_workers=num_workers, pin_memory=True, **kw,
    )
