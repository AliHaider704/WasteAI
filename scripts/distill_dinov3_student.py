# File: scripts/distill_dinov3_student.py
"""Wave 3A: C-RADIOv4 + SigLIP2 multi-teacher distillation into DINOv3 ConvNeXt ONNX."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, WeightedRandomSampler
    from torch.utils.data import Dataset as _Dataset
except ImportError:  # Allow CPU/CI import without PyTorch installed
    torch = nn = F = DataLoader = WeightedRandomSampler = None  # type: ignore[assignment]
    _Dataset = object  # type: ignore[misc,assignment]

Image.MAX_IMAGE_PIXELS = None
CATS_26 = (
    "battery", "cardboard", "carton_beverage", "construction", "ewaste_large", "ewaste_small",
    "general_residual", "glass", "hazardous_chemical", "medical", "metal_aluminum", "metal_other",
    "metal_steel", "organic_food", "organic_garden", "paper", "plastic_hdpe", "plastic_ldpe",
    "plastic_other", "plastic_pet", "plastic_pp", "plastic_ps", "plastic_pvc", "plastic_unknown",
    "textile", "wood",
)
HAZARD_IDS = frozenset({"battery", "hazardous_chemical", "medical", "ewaste_small", "ewaste_large"})
_PLASTIC_CATS = (
    "plastic_pet", "plastic_hdpe", "plastic_pvc", "plastic_ldpe",
    "plastic_pp", "plastic_ps", "plastic_other", "plastic_unknown",
)
_OTHER_CATS = ("textile", "hazardous_chemical", "medical", "wood", "construction", "general_residual")
GROUP_OF = {
    **{c: "plastics" for c in _PLASTIC_CATS},
    **{c: "paper" for c in ("paper", "cardboard", "carton_beverage")},
    "glass": "glass",
    **{c: "metals" for c in ("metal_aluminum", "metal_steel", "metal_other")},
    **{c: "organic" for c in ("organic_food", "organic_garden")},
    **{c: "e-waste" for c in ("ewaste_small", "ewaste_large", "battery")},
    **{c: "other" for c in _OTHER_CATS},
}
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def scan_split(split_dir: Path) -> tuple[list[Path], np.ndarray]:
    """Scan `<split_dir>/<cat>/*` into sorted paths and class indices."""
    cat_to_i = {c: i for i, c in enumerate(CATS_26)}
    paths, labels = [], []
    for c in CATS_26:
        d = split_dir / c
        if not d.is_dir():
            continue
        for f in sorted(d.iterdir()):
            if f.is_file() and f.suffix.lower() in EXTS:
                paths.append(f)
                labels.append(cat_to_i[c])
    return paths, np.asarray(labels, dtype=np.int64)


def _softmax_np(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    scaled = logits.astype(np.float32) / max(1e-3, float(temp))
    scaled -= scaled.max(axis=1, keepdims=True)
    ex = np.exp(scaled)
    return ex / np.maximum(ex.sum(axis=1, keepdims=True), 1e-12)


def compute_ece(confs: np.ndarray, hits: np.ndarray, bins: int = 10) -> float:
    if len(confs) == 0:
        return 0.0
    ece = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        mask = (confs >= lo) & (confs < hi if b < bins - 1 else confs <= hi)
        if mask.any():
            delta = abs(float(hits[mask].mean()) - float(confs[mask].mean()))
            ece += (float(mask.sum()) / len(confs)) * delta
    return round(ece, 4)


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Fit positive scalar temperature T minimizing validation NLL (pure NumPy)."""
    idx = np.arange(len(labels))
    best_t, best_nll = 1.0, 1e9
    for t in np.linspace(0.5, 3.5, 121):
        probs = np.clip(_softmax_np(logits, float(t))[idx, labels], 1e-12, 1.0)
        nll = float(-np.log(probs).mean())
        if nll < best_nll:
            best_t, best_nll = float(t), nll
    return round(best_t, 4)


def summarize_logits(logits: np.ndarray, labels: np.ndarray, temp: float = 1.0) -> dict:
    """Compute WasteAI offline accuracy, medical/hazard safety, ECE, and per-class stats."""
    probs = _softmax_np(logits, temp)
    pred = probs.argmax(axis=1)
    conf = probs.max(axis=1)
    n = len(labels)
    med_i = CATS_26.index("medical")
    haz_set = {CATS_26.index(h) for h in HAZARD_IDS}
    grp_hits = sum(
        1 for p, y in zip(pred, labels, strict=True)
        if GROUP_OF[CATS_26[int(p)]] == GROUP_OF[CATS_26[int(y)]]
    )
    med_mask = labels == med_i
    haz_n = int(np.isin(labels, list(haz_set)).sum())
    haz_hits = sum(1 for p, y in zip(pred, labels, strict=True) if int(y) in haz_set and int(p) in haz_set)
    haz_safe_ok = sum(
        1 for p, y in zip(pred, labels, strict=True) if int(y) in haz_set and int(p) not in haz_set
    )
    per_cls = {}
    for ci, cname in enumerate(CATS_26):
        cm = labels == ci
        if cm.any():
            per_cls[cname] = {"total": int(cm.sum()), "acc": round(float((pred[cm] == ci).mean()), 4)}
    return {
        "count": n,
        "strict_top1": round(float((pred == labels).mean()), 4),
        "broad_group_acc": round(grp_hits / max(1, n), 4),
        "medical_recall": round(float((pred[med_mask] == med_i).mean()), 4) if med_mask.any() else 1.0,
        "hazard_count": haz_n,
        "hazard_recall": round(haz_hits / haz_n, 4) if haz_n else 1.0,
        "hazard_as_safe_ok_rate": round(haz_safe_ok / haz_n, 4) if haz_n else 0.0,
        "ece_10bin": compute_ece(conf, (pred == labels).astype(np.float32)),
        "per_class": per_cls,
    }


def _eval_onnx(onnx_path: Path, paths: list[Path], labels: np.ndarray, temp: float, bs: int = 32) -> dict:
    import onnxruntime as ort

    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32)
    std = np.asarray(IMAGENET_STD, dtype=np.float32)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0].name
    all_logits = []
    for start in range(0, len(paths), bs):
        batch = []
        for p in paths[start:start + bs]:
            with Image.open(p) as im:
                rgb = ImageOps.exif_transpose(im).convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
            arr = (np.asarray(rgb, dtype=np.float32) / 255.0 - mean) / std
            batch.append(arr.transpose(2, 0, 1))
        x = np.ascontiguousarray(np.stack(batch), dtype=np.float32)
        all_logits.append(sess.run(["logits"], {inp: x})[0])
    res = summarize_logits(np.concatenate(all_logits), labels, temp)
    res["sha256"] = hashlib.sha256(onnx_path.read_bytes()).hexdigest()
    res["size_mb"] = round(onnx_path.stat().st_size / (1024 * 1024), 2)
    return res


class ImageTupleDataset(_Dataset):
    """Dataset returning transformed image, label, and optional indexed teacher targets."""

    def __init__(self, paths: list[Path], labels: np.ndarray, tfm,
                 radio: np.ndarray | None = None, siglip: np.ndarray | None = None) -> None:
        self.paths, self.labels, self.tfm = paths, labels, tfm
        self.radio, self.siglip = radio, siglip

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        with Image.open(self.paths[idx]) as im:
            x = self.tfm(ImageOps.exif_transpose(im).convert("RGB"))
        y = int(self.labels[idx])
        r = torch.from_numpy(self.radio[idx].astype(np.float32)) if self.radio is not None else torch.empty(0)
        s = (
            torch.from_numpy(self.siglip[idx].astype(np.float32))
            if self.siglip is not None else torch.empty(0)
        )
        return x, y, r, s


def run_distillation(args: argparse.Namespace) -> int:
    if torch is None:
        raise RuntimeError("PyTorch is required to run training")
    if args.epochs < 1:
        raise ValueError("epochs must be >= 1")
    import onnx
    import onnxruntime as ort
    import timm
    from torchvision import transforms

    class FocalLoss(nn.Module):
        def __init__(self, weight, gamma=1.5, smoothing=0.05):
            super().__init__()
            self.weight, self.gamma, self.smoothing = weight, gamma, smoothing

        def forward(self, logits, target):
            log_p = F.log_softmax(logits, dim=-1)
            p = log_p.exp()
            n_cls = logits.size(-1)
            with torch.no_grad():
                smooth = torch.full_like(log_p, self.smoothing / max(1, n_cls - 1))
                smooth.scatter_(1, target.unsqueeze(1), 1.0 - self.smoothing)
            pt = p.gather(1, target.unsqueeze(1)).squeeze(1).clamp(min=1e-6)
            loss = -((1.0 - pt) ** self.gamma) * (smooth * log_p).sum(dim=-1)
            if self.weight is not None:
                loss = loss * self.weight.to(logits.device)[target]
            return loss.mean()

    class WasteStudentNet(nn.Module):
        def __init__(self, backbone, num_classes=26, radio_dim=0, sublabel_dim=1024, pretrained=True):
            super().__init__()
            self.bb = timm.create_model(backbone, pretrained=pretrained, num_classes=0, drop_path_rate=0.15)
            feat_dim = int(self.bb.num_features)
            self.cls_head = nn.Linear(feat_dim, num_classes)
            self.sublabel_head = nn.Linear(feat_dim, sublabel_dim)
            self.radio_head = nn.Linear(feat_dim, radio_dim) if radio_dim > 0 else None

        def forward(self, x):
            feat = self.bb(x)
            r_emb = F.normalize(self.radio_head(feat), dim=-1) if self.radio_head is not None else None
            return self.cls_head(feat), F.normalize(self.sublabel_head(feat), dim=-1), r_emb

    class ExportWrapper(nn.Module):
        def __init__(self, student):
            super().__init__()
            self.student = student

        def forward(self, x):
            logits, sub_emb, _ = self.student(x)
            return logits, sub_emb

    def extract_teacher(paths, repo, kind, device, out_npy):
        sig_file = out_npy.with_suffix(".sig")
        path_sig = hashlib.sha256("\n".join(str(p) for p in paths).encode("utf-8")).hexdigest()
        if out_npy.is_file() and sig_file.is_file() and sig_file.read_text("utf-8").strip() == path_sig:
            arr = np.load(out_npy, mmap_mode="r")
            if arr.shape[0] == len(paths):
                return arr
        from transformers import AutoModel

        print(f"[teacher] extracting {kind} from {repo} on {len(paths)} images...", flush=True)
        if kind == "radio":
            tfm = transforms.Compose([transforms.Resize((256, 256)), transforms.ToTensor()])
            model = AutoModel.from_pretrained(repo, trust_remote_code=True).eval().to(device)
        else:
            tfm = transforms.Compose([transforms.Resize((256, 256)), transforms.ToTensor(),
                                      transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
            kw = {"torch_dtype": torch.float16} if device.type == "cuda" else {}
            full = AutoModel.from_pretrained(repo, **kw)
            model = full.vision_model.eval().to(device)
            del full
        dl = DataLoader(ImageTupleDataset(paths, np.zeros(len(paths), dtype=np.int64), tfm),
                        batch_size=args.teacher_batch, shuffle=False, num_workers=args.workers,
                        pin_memory=device.type == "cuda")
        feats = []
        with torch.inference_mode(), torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            for x, _, _, _ in dl:
                xd = x.to(
                    device, dtype=torch.float32 if (kind == "radio" or device.type != "cuda")
                    else torch.float16, non_blocking=True,
                )
                if kind == "radio":
                    out = model(xd)
                    emb = out.summary if hasattr(out, "summary") else out[0]
                else:
                    emb = model(pixel_values=xd).pooler_output
                feats.append(F.normalize(emb.float(), dim=-1).cpu().numpy().astype(np.float16))
        arr = np.concatenate(feats, axis=0)
        out_npy.parent.mkdir(parents=True, exist_ok=True)
        tmp_npy = out_npy.with_name(f".tmp_{out_npy.name}")
        with tmp_npy.open("wb") as fh:
            np.save(fh, arr)
        os.replace(tmp_npy, out_npy)
        sig_file.write_text(path_sig, encoding="utf-8")
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"[teacher] saved {kind} {arr.shape} -> {out_npy}", flush=True)
        return arr

    @torch.inference_mode()
    def eval_pt(model, dl, device):
        model.eval()
        all_l, all_s, all_y = [], [], []
        for x, y, _, _ in dl:
            lo, su, _ = model(x.to(device, non_blocking=True))
            all_l.append(lo.float().cpu().numpy())
            all_s.append(su.float().cpu().numpy())
            all_y.append(y.numpy())
        return np.concatenate(all_l), np.concatenate(all_s), np.concatenate(all_y)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.cache_dir or (args.out_dir / "cache")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tr_paths, tr_y = scan_split(args.data_dir / "train")
    va_paths, va_y = scan_split(args.data_dir / "val")
    te_paths, te_y = scan_split(args.data_dir / "test")
    assert tr_paths and va_paths and te_paths, "missing split images"

    radio_tgt = siglip_tgt = None
    if not args.no_teachers:
        radio_tgt = extract_teacher(
            tr_paths, args.radio_repo, "radio", device, cache_dir / "radio_train.npy"
        )
        siglip_tgt = extract_teacher(
            tr_paths, args.siglip_repo, "siglip", device, cache_dir / "siglip_train.npy"
        )

    tr_tfm = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.75, 1.0), ratio=(0.85, 1.18)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(0.15, 0.15, 0.15, 0.03),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    ev_tfm = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                                 transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])

    counts = np.maximum(np.bincount(tr_y, minlength=len(CATS_26)).astype(np.float64), 1.0)
    boost = np.array([1.5 if c in HAZARD_IDS else 1.0 for c in CATS_26], dtype=np.float64)
    sampler = WeightedRandomSampler(torch.from_numpy(((1.0 / np.sqrt(counts)) * boost)[tr_y]),
                                    len(tr_y), replacement=True)
    loss_w = np.clip((counts.max() / counts) ** 0.25 * np.where(boost > 1.0, 1.35, 1.0), 0.5, 4.0)

    tr_dl = DataLoader(ImageTupleDataset(tr_paths, tr_y, tr_tfm, radio_tgt, siglip_tgt),
                       batch_size=args.batch_size, sampler=sampler, num_workers=args.workers,
                       pin_memory=device.type == "cuda", drop_last=len(tr_paths) >= args.batch_size)
    va_dl = DataLoader(ImageTupleDataset(va_paths, va_y, ev_tfm), batch_size=args.batch_size,
                       shuffle=False, num_workers=args.workers, pin_memory=device.type == "cuda")

    radio_dim = int(radio_tgt.shape[1]) if radio_tgt is not None else 0
    student = WasteStudentNet(args.backbone, len(CATS_26), radio_dim, 1024, not args.smoke_test).to(device)
    ema = WasteStudentNet(args.backbone, len(CATS_26), radio_dim, 1024, False).to(device)
    ema.load_state_dict(student.state_dict())
    for p in ema.parameters():
        p.requires_grad_(False)

    crit = FocalLoss(torch.tensor(loss_w, dtype=torch.float32))
    head_params = [p for n, p in student.named_parameters() if not n.startswith("bb.")]
    opt = torch.optim.AdamW([{"params": student.bb.parameters(), "lr": args.lr_backbone},
                             {"params": head_params, "lr": args.lr_head}], weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    best_score, best_state, ema_decay = -1.0, None, 0.996

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        freeze = epoch <= args.freeze_epochs and args.epochs > 2
        for p in student.bb.parameters():
            p.requires_grad_(not freeze)
        student.train()
        tot = 0.0
        for x, y, r_tgt, s_tgt in tr_dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                logits, sub_emb, r_emb = student(x)
                loss = crit(logits, y)
                if s_tgt.numel() > 0:
                    s_d = s_tgt.to(device, non_blocking=True)
                    loss = loss + args.w_siglip * (1.0 - (sub_emb * s_d).sum(-1)).mean()
                if r_emb is not None and r_tgt.numel() > 0:
                    r_d = r_tgt.to(device, non_blocking=True)
                    loss = loss + args.w_radio * (1.0 - (r_emb * r_d).sum(-1)).mean()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            with torch.no_grad():
                for ep, sp in zip(ema.parameters(), student.parameters(), strict=True):
                    ep.data.mul_(ema_decay).add_(sp.data, alpha=1.0 - ema_decay)
            tot += float(loss.detach())
        sched.step()
        vl, _, vy = eval_pt(ema, va_dl, device)
        vm = summarize_logits(vl, vy)
        sel = 0.6 * vm["strict_top1"] + 0.4 * vm["medical_recall"]
        if sel > best_score:
            best_score = sel
            best_state = {k: v.cpu().clone() for k, v in ema.state_dict().items()}
        print(f"[ep {epoch:02d}/{args.epochs}] loss={tot/max(1,len(tr_dl)):.4f} "
              f"top1={vm['strict_top1']:.4f} med={vm['medical_recall']:.4f} haz={vm['hazard_recall']:.4f} "
              f"({time.perf_counter()-t0:.1f}s)", flush=True)

    ema.load_state_dict(best_state)
    vl, v_subs, vy = eval_pt(ema, va_dl, device)
    t_student = fit_temperature(vl, vy)
    val_metrics = summarize_logits(vl, vy, t_student)
    np.savez_compressed(
        args.out_dir / "val_logits.npz", logits=vl.astype(np.float32), labels=vy.astype(np.int32),
        categories=np.asarray(CATS_26), temperature=np.asarray(t_student, dtype=np.float32),
        sublabel_embs=v_subs.astype(np.float16),
    )

    wrapper = ExportWrapper(ema.cpu().eval()).eval()
    x_dummy = torch.randn(1, 3, 224, 224)
    fp32 = args.out_dir / "student_dinov3_convnext.onnx"
    torch.onnx.export(
        wrapper, x_dummy, str(fp32), input_names=["pixel_values"],
        output_names=["logits", "sublabel_emb"], opset_version=17, dynamo=False,
        dynamic_axes={"pixel_values": {0: "batch"}, "logits": {0: "batch"}, "sublabel_emb": {0: "batch"}},
    )
    onnx.save(onnx.load(str(fp32)), str(fp32), save_as_external_data=False)
    for p in args.out_dir.glob("student_dinov3_convnext.onnx.*"):
        if p.name != fp32.name:
            p.unlink(missing_ok=True)
    sess = ort.InferenceSession(str(fp32), providers=["CPUExecutionProvider"])
    with torch.inference_mode():
        pt_l, pt_s = wrapper(x_dummy)
    ox_l, ox_s = sess.run(["logits", "sublabel_emb"], {"pixel_values": x_dummy.numpy()})
    max_diff = float(max(np.max(np.abs(pt_l.numpy() - ox_l)), np.max(np.abs(pt_s.numpy() - ox_s))))
    assert max_diff < 1e-2, f"ONNX parity drift too high: {max_diff}"
    int8_path = args.out_dir / "student_dinov3_convnext_int8.onnx"
    prep = args.out_dir / "_prep.onnx"
    try:
        from onnxruntime.quantization import QuantType, quant_pre_process, quantize_dynamic

        quant_pre_process(str(fp32), str(prep))
        quantize_dynamic(str(prep), str(int8_path), weight_type=QuantType.QUInt8)
    except Exception as exc:
        print(f"[onnx] INT8 quantization skipped: {exc}", flush=True)
        int8_path = None
    finally:
        prep.unlink(missing_ok=True)

    te_fp32 = _eval_onnx(fp32, te_paths, te_y, t_student)
    te_int8 = _eval_onnx(int8_path, te_paths, te_y, t_student) if int8_path is not None else None
    report = {
        "backbone": args.backbone, "epochs": args.epochs, "temperature": t_student,
        "onnx_max_diff": round(max_diff, 6), "val": val_metrics,
        "test_fp32": te_fp32, "test_int8": te_int8,
    }
    report_path = args.out_dir / "student_wave3a_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[done] T={t_student} diff={max_diff:.2e} | fp32 top1={te_fp32['strict_top1']} "
          f"med={te_fp32['medical_recall']}")
    if te_int8:
        print(f"[done] int8 top1={te_int8['strict_top1']} med={te_int8['medical_recall']} "
              f"size={te_int8['size_mb']}MB")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, default=None)
    ap.add_argument("--backbone", default="convnext_small.dinov3_lvd1689m")
    ap.add_argument("--radio-repo", default="nvidia/C-RADIOv4-SO400M")
    ap.add_argument("--siglip-repo", default="google/siglip2-large-patch16-256")
    ap.add_argument("--epochs", type=int, default=18)
    ap.add_argument("--freeze-epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--teacher-batch", type=int, default=64)
    ap.add_argument("--lr-backbone", type=float, default=1.5e-4)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--w-radio", type=float, default=0.5)
    ap.add_argument("--w-siglip", type=float, default=0.5)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-teachers", action="store_true")
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args(argv)
    if args.smoke_test:
        args.no_teachers = True
        args.epochs = min(args.epochs, 1)
        args.workers = 0
    return args


def main(argv: list[str] | None = None) -> int:
    return run_distillation(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
