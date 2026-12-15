# File: scripts/modal_gen2_train.py
"""Gen-2 Wave 2B: Multi-Task DINOv3 ConvNeXt-Base@288 Student + Hard-Mining + QAT."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

try:
    import modal
except ImportError:
    modal = None

ROOT = Path(__file__).resolve().parents[1]
CONTEXT_REPORTS = ROOT.parent / "waste_context" / "eval_reports"
LOCAL_OUT = ROOT.parent / "local_models" / "gen2_student"
APP_NAME, VOL_NAME = "wasteai-gen2-train", "wasteai-gen2-tmp"
BACKBONE_ID, IMG_SIZE, A100_80GB_USD_PER_HR = "convnext_base.dinov3_lvd1689m", 288, 2.50
FP32_NAME = "student_dinov3_convnext_base_288_fp32.onnx"
INT8_NAME = "student_dinov3_convnext_base_288_int8.onnx"
CATS_26 = (
    "battery", "cardboard", "carton_beverage", "construction", "ewaste_large", "ewaste_small",
    "general_residual", "glass", "hazardous_chemical", "medical", "metal_aluminum", "metal_other",
    "metal_steel", "organic_food", "organic_garden", "paper", "plastic_hdpe", "plastic_ldpe",
    "plastic_other", "plastic_pet", "plastic_pp", "plastic_ps", "plastic_pvc", "plastic_unknown",
    "textile", "wood",
)
GROUPS_7 = ("plastics", "paper", "glass", "metals", "organic", "e-waste", "other")
HAZARD_IDS = frozenset({"battery", "hazardous_chemical", "medical", "ewaste_small", "ewaste_large"})
_GROUP_OF = {
    **{c: "plastics" for c in CATS_26 if c.startswith("plastic_")},
    **{c: "paper" for c in ("paper", "cardboard", "carton_beverage")},
    "glass": "glass",
    **{c: "metals" for c in ("metal_aluminum", "metal_steel", "metal_other")},
    **{c: "organic" for c in ("organic_food", "organic_garden")},
    **{c: "e-waste" for c in ("ewaste_small", "ewaste_large", "battery")},
    **{c: "other" for c in (
        "textile", "hazardous_chemical", "medical", "wood", "construction", "general_residual",
    )},
}


def build_taxonomy_maps() -> tuple[np.ndarray, np.ndarray, int]:
    """Return per-class group indices (26,), hazard mask (26,), and medical class index."""
    g_to_i = {g: i for i, g in enumerate(GROUPS_7)}
    return (
        np.array([g_to_i[_GROUP_OF[c]] for c in CATS_26], dtype=np.int64),
        np.array([1.0 if c in HAZARD_IDS else 0.0 for c in CATS_26], dtype=np.float32),
        CATS_26.index("medical"),
    )


def compute_sample_weights(
    cat_idx: np.ndarray, iraqi_flags: np.ndarray, cat_is_haz: np.ndarray, med_idx: int,
) -> np.ndarray:
    """Compute class-balanced sqrt-inverse weights with hazard, medical, and Iraqi emphasis."""
    y, ir = np.asarray(cat_idx, dtype=np.int64), np.asarray(iraqi_flags, dtype=np.int64)
    w = 1.0 / np.sqrt(np.maximum(np.bincount(y, minlength=len(CATS_26)).astype(np.float64), 1.0))[y]
    haz = np.where(y == med_idx, 1.35, np.where(cat_is_haz[y] > 0.5, 1.15, 1.0))
    out = w * haz * np.where(ir > 0, 1.25, 1.0)
    return (out / max(1e-12, out.mean())).astype(np.float64)


def select_hard_indices(losses: np.ndarray, top_frac: float = 0.12) -> np.ndarray:
    """Return boolean mask marking the top `top_frac` highest-loss training examples."""
    arr = np.asarray(losses, dtype=np.float64).reshape(-1)
    if arr.size == 0 or not np.isfinite(arr).all() or not 0.0 < top_frac <= 1.0:
        raise ValueError("losses must be finite/non-empty and top_frac in (0, 1]")
    k = max(1, int(math.ceil(arr.size * top_frac)))
    mask = np.zeros(arr.size, dtype=bool)
    mask[np.argpartition(arr, -k)[-k:]] = True
    return mask


def _softmax_np(logits: np.ndarray, temp: float) -> np.ndarray:
    z = logits.astype(np.float64) / max(1e-4, float(temp))
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / np.maximum(e.sum(axis=1, keepdims=True), 1e-12)


def compute_ece_np(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error across uniform confidence bins."""
    conf, pred = probs.max(axis=1), probs.argmax(axis=1)
    acc, edges, ece = (pred == labels).astype(np.float64), np.linspace(0.0, 1.0, n_bins + 1), 0.0
    for i in range(n_bins):
        m = (conf >= edges[i]) & (conf <= edges[i + 1] if i == n_bins - 1 else conf < edges[i + 1])
        if np.any(m):
            ece += (float(m.sum()) / len(labels)) * abs(float(acc[m].mean()) - float(conf[m].mean()))
    return round(float(ece), 5)


def fit_temperature_np(logits: np.ndarray, labels: np.ndarray) -> tuple[float, float, float]:
    """Fit NLL-optimal softmax temperature strictly on val_stacker logits (pure NumPy)."""
    z, y = np.asarray(logits, dtype=np.float64), np.asarray(labels, dtype=np.int64)
    ece_b = compute_ece_np(_softmax_np(z, 1.0), y)
    rows = np.arange(len(y))
    lo, hi, phi = 0.3, 5.0, (math.sqrt(5.0) - 1.0) / 2.0
    nll = lambda t: float(-np.log(np.clip(_softmax_np(z, t)[rows, y], 1e-12, 1.0)).mean())  # noqa: E731
    x1, x2 = hi - phi * (hi - lo), lo + phi * (hi - lo)
    f1, f2 = nll(x1), nll(x2)
    for _ in range(36):
        if f1 < f2:
            hi, x2, f2 = x2, x1, f1
            x1 = hi - phi * (hi - lo)
            f1 = nll(x1)
        else:
            lo, x1, f1 = x1, x2, f2
            x2 = lo + phi * (hi - lo)
            f2 = nll(x2)
    best_t = round((lo + hi) * 0.5, 4)
    return best_t, ece_b, compute_ece_np(_softmax_np(z, best_t), y)


def verify_quant_parity(fp32_top1: float, int8_top1: float, max_drop: float = 0.005) -> None:
    """Fail closed if quantized INT8 ONNX diverges from FP32 ONNX beyond tolerance."""
    if abs(float(fp32_top1) - float(int8_top1)) > max_drop:
        raise RuntimeError(f"INT8 vs FP32 parity delta {abs(fp32_top1 - int8_top1):.4f} > {max_drop}")


def _gv():
    if str(ROOT / "scripts") not in sys.path:
        sys.path.insert(0, str(ROOT / "scripts"))
    import gen2_views as gv
    return gv


def build_student_model(backbone_id: str = BACKBONE_ID, pretrained: bool = True, drop_path: float = 0.2):
    """Build Multi-Scale GeM student network via shared gen2_views builder."""
    return _gv().build_student_model(backbone_id, len(CATS_26), len(GROUPS_7), pretrained, drop_path)


def enable_ste_weight_qat(model) -> list:
    return _gv().enable_ste_weight_qat(model)


def export_and_quantize_onnx(net, out_dir: Path, size: int = IMG_SIZE):
    return _gv().export_and_quantize_onnx(net, out_dir, FP32_NAME, INT8_NAME, size)


def _train_and_export_impl(
    ep_s1: int = 30, ep_s2: int = 6, bs: int = 128, n_workers: int = 14, resume_s1: bool = False,
) -> dict:
    import gen2_views as gv
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from timm.utils import ModelEmaV2
    from torch.utils.data import WeightedRandomSampler

    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    t0, vol = time.perf_counter(), Path("/vol")
    sh_dir, ca_dir, out_dir = vol / "shards", vol / "cache", vol / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dirs = {s: Path(f"/tmp/{s}_imgs") for s in ("train", "val_stacker", "val_conformal")}
    metas = {s: gv.unpack_split_shards(sh_dir, s, dirs[s]) for s in dirs}
    n_sh = len(metas["train"]["shards"])
    feats = {
        "sig": np.concatenate([np.load(ca_dir / f"siglip_train_{i:02d}.npy") for i in range(n_sh)]),
        "rad": np.concatenate([np.load(ca_dir / f"radio_train_{i:02d}.npy") for i in range(n_sh)]),
    }
    sig_m = torch.from_numpy(np.load(ca_dir / "siglip_mean.npy")).float().to(dev)
    sub_np = np.load(sh_dir / "text_meta" / "sublabels_clip.npz")["mat"].astype(np.float32)
    sub_mat = torch.from_numpy(
        sub_np / np.maximum(np.linalg.norm(sub_np, axis=1, keepdims=True), 1e-12),
    ).to(dev)
    c2g, c_haz, med_i = build_taxonomy_maps()
    y_tr = np.array([r["cat_idx"] for r in metas["train"]["records"]], dtype=np.int64)
    ir_tr = np.array([r["iraqi"] for r in metas["train"]["records"]], dtype=np.int64)
    base_w = compute_sample_weights(y_tr, ir_tr, c_haz, med_i)
    grp_t, haz_t = torch.from_numpy(c2g).to(dev), torch.from_numpy(c_haz).to(dev)
    cls_w = torch.tensor(
        [2.0 if i == med_i else (1.5 if c_haz[i] > 0.5 else 1.0) for i in range(26)], device=dev,
    )
    net = gv.build_student_model(BACKBONE_ID, len(CATS_26), len(GROUPS_7), True, 0.2).to(dev)
    ema = ModelEmaV2(net, decay=0.999, device=dev)
    vs_dl = gv.make_image_loader(dirs["val_stacker"], metas["val_stacker"]["records"], IMG_SIZE, False, bs)
    vc_dl = gv.make_image_loader(
        dirs["val_conformal"], metas["val_conformal"]["records"], IMG_SIZE, False, bs,
    )

    def _run(n_ep, w, lr_b, lr_h, dec, mix_on, qat_ep, ckpt_p, init_score: float = -1.0) -> float:
        ema.decay = dec
        smp = WeightedRandomSampler(torch.from_numpy(w), len(y_tr), replacement=True)
        dl = gv.make_image_loader(
            dirs["train"], metas["train"]["records"], IMG_SIZE, True, bs, n_workers, smp, True,
        )
        hd_p = [p for n, p in net.named_parameters() if not n.startswith("bb.")]
        opt = torch.optim.AdamW(
            [{"params": list(net.bb.parameters()), "lr": lr_b}, {"params": hd_p, "lr": lr_h}],
            weight_decay=0.05,
        )
        steps, warm = max(1, n_ep * len(dl)), min(len(dl) * 2, max(1, n_ep * len(dl) // 6))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt,
            lambda s: (s + 1) / warm if s < warm
            else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))),
        )
        rng, best, qat_h, pw = np.random.default_rng(202612), init_score, [], torch.tensor(2.0, device=dev)
        for ep in range(n_ep):
            if qat_ep is not None and ep == qat_ep and not qat_h:
                qat_h = gv.enable_ste_weight_qat(net)
            net.train()
            for x, idx, k, y in dl:
                ix, kn = idx.numpy(), k.numpy()
                x, yd = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
                ts_raw = torch.from_numpy(feats["sig"][ix, kn]).to(dev, non_blocking=True).float()
                ts = F.normalize(ts_raw, dim=-1)
                tsi = F.normalize(ts - sig_m, dim=-1)
                tr = torch.from_numpy(feats["rad"][ix, kn]).to(dev, non_blocking=True).float()
                yh = F.one_hot(yd, 26).float() * 0.95 + 0.05 / 26
                yg, yz = F.one_hot(grp_t[yd], 7).float(), haz_t[yd]
                qs = F.softmax((ts @ sub_mat.T) * 20.0, dim=-1)
                if mix_on:
                    x, ts, tsi, tr, yh, yg, yz, qs = gv.mix_batch_with_teachers(
                        x, ts, tsi, tr, yh, yg, yz, qs, rng,
                    )
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    lg, emb, glg, hlg, rp = net(x)
                    sub_l = F.log_softmax((emb @ sub_mat.T) * 20.0, dim=-1)
                    loss = (
                        -(yh * F.log_softmax(lg.float(), -1) * cls_w).sum(-1).mean()
                        - 0.25 * (yg * F.log_softmax(glg.float(), -1)).sum(-1).mean()
                        + 0.35 * F.binary_cross_entropy_with_logits(hlg.float(), yz, pos_weight=pw)
                        + 1.50 * (1 - F.cosine_similarity(F.normalize(rp, -1), tr, -1)).mean()
                        + 0.80 * (1 - F.cosine_similarity(emb, ts, -1)).mean()
                        + 0.50 * (1 - F.cosine_similarity(F.normalize(emb - sig_m, -1), tsi, -1)).mean()
                        + 0.30 * F.kl_div(sub_l, qs, reduction="batchmean")
                    )
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
                sched.step()
                ema.update(net)
            if (ep % 2 == 1) or (ep == n_ep - 1) or (qat_ep is not None):
                ema.module.eval()
                ok = tot = mok = mtot = 0
                with torch.no_grad():
                    for vx, _, _, vy in vs_dl:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                            vp = ema.module(vx.to(dev))[0].argmax(-1).cpu().numpy()
                        vg = vy.numpy()
                        mm = vg == med_i
                        ok, tot = ok + int((vp == vg).sum()), tot + len(vg)
                        mok, mtot = mok + int((vp[mm] == vg[mm]).sum()), mtot + int(mm.sum())
                sc = 0.6 * (ok / max(1, tot)) + 0.4 * (mok / max(1, mtot))
                print(f"[ep {ep+1}/{n_ep}] vs={ok/tot:.4f} med={mok/mtot:.4f} sc={sc:.4f}", flush=True)
                if sc >= best:
                    best = sc
                    st = {k2: v2.cpu() for k2, v2 in ema.module.state_dict().items()}
                    torch.save({"state": st, "score": best}, ckpt_p)
            if ep in (n_ep // 2 - 1, n_ep - 1):
                modal.Volume.from_name(VOL_NAME).commit()
        for hnd in qat_h:
            hnd.remove()
        return best

    s1_ck, s2_ck = out_dir / "ckpt_s1_best.pt", out_dir / "ckpt_s2_best.pt"
    if resume_s1 and s1_ck.is_file():
        ck = torch.load(s1_ck, map_location=dev, weights_only=True)
        net.load_state_dict(ck["state"])
        ema = ModelEmaV2(net, decay=0.999, device=dev)
        s1_best = _run(ep_s1, base_w, 5e-5, 2.5e-4, 0.999, True, None, s1_ck, float(ck.get("score", -1.0)))
    else:
        s1_best = _run(ep_s1, base_w, 1e-4, 5e-4, 0.999, True, None, s1_ck)
    net.load_state_dict(torch.load(s1_ck, map_location=dev, weights_only=True)["state"])
    losses_np = np.zeros(len(y_tr), dtype=np.float32)
    net.eval()
    mine_dl = gv.make_image_loader(dirs["train"], metas["train"]["records"], IMG_SIZE, False, bs, 8)
    with torch.no_grad():
        for x, idx, _, y in mine_dl:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                lg = net(x.to(dev, non_blocking=True))[0].float()
            losses_np[idx.numpy()] = F.cross_entropy(lg, y.to(dev), reduction="none").cpu().numpy()
    hard_mask = select_hard_indices(losses_np, 0.12)
    ema = ModelEmaV2(net, decay=0.995, device=dev)
    s2_w = np.where(hard_mask, base_w * 3.0, base_w)
    s2_best = _run(ep_s2, s2_w, 3e-5, 1e-4, 0.995, False, ep_s2 // 2, s2_ck)
    best_ck = s2_ck if (s2_ck.is_file() and s2_best >= s1_best - 0.015) else s1_ck
    net.load_state_dict(torch.load(best_ck, map_location=dev, weights_only=True)["state"])
    net.eval()
    feats.clear()
    gc.collect()
    rep = _finalize_export_report(
        net, out_dir, metas, vs_dl, vc_dl, med_i, ep_s1, ep_s2, s1_best, s2_best,
        int(hard_mask.sum()), t0, "A100-80GB",
    )
    for dst in dirs.values():
        shutil.rmtree(dst, ignore_errors=True)
    modal.Volume.from_name(VOL_NAME).commit()
    return rep


def _finalize_export_report(
    net, out_dir, metas, vs_dl, vc_dl, med_i, ep_s1, ep_s2, s1_sc, s2_sc, hard_n, t0, hw,
) -> dict:
    import gen2_views as gv
    import onnxruntime as ort

    fp32_p, int8_p, pt_diff = gv.export_and_quantize_onnx(net, out_dir, FP32_NAME, INT8_NAME, IMG_SIZE)

    def _eval_onnx(onnx_p: Path, dl, recs: list[dict]):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 8
        sess = ort.InferenceSession(str(onnx_p), sess_options=opts, providers=["CPUExecutionProvider"])
        in_n = sess.get_inputs()[0].name
        lg = np.concatenate([sess.run(["logits"], {in_n: x.numpy()})[0] for x, _, _, _ in dl], axis=0)
        gt = np.array([r["cat_idx"] for r in recs], dtype=np.int64)
        pred, mm = lg.argmax(1), np.array([r["cat_idx"] == med_i for r in recs], dtype=bool)
        return lg, gt, round(float((pred == gt).mean()), 4), round(float((pred[mm] == gt[mm]).mean()), 4)

    _, vs_gt, vs32, vs_mr32 = _eval_onnx(fp32_p, vs_dl, metas["val_stacker"]["records"])
    vs_lg8, _, vs8, vs_mr8 = _eval_onnx(int8_p, vs_dl, metas["val_stacker"]["records"])
    _, _, vc32, vc_mr32 = _eval_onnx(fp32_p, vc_dl, metas["val_conformal"]["records"])
    _, _, vc8, vc_mr8 = _eval_onnx(int8_p, vc_dl, metas["val_conformal"]["records"])
    verify_quant_parity(vs32, vs8, 0.005)
    verify_quant_parity(vc32, vc8, 0.005)
    best_temp, ece_b, ece_a = fit_temperature_np(vs_lg8, vs_gt)
    gpu_s = round(time.perf_counter() - t0, 2)
    vs_row = {"fp32_top1": vs32, "fp32_med": vs_mr32, "int8_top1": vs8, "int8_med": vs_mr8}
    vc_row = {"fp32_top1": vc32, "fp32_med": vc_mr32, "int8_top1": vc8, "int8_med": vc_mr8}
    arts = {
        p.name: {"bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
        for p in (fp32_p, int8_p)
    }
    rep = {
        "backbone": BACKBONE_ID, "size": IMG_SIZE, "epochs_s1": ep_s1, "epochs_s2": ep_s2,
        "s1_best_score": round(s1_sc, 4), "s2_best_score": round(s2_sc, 4),
        "hard_mined_count": hard_n, "pt_vs_fp32_max_diff": round(pt_diff, 6),
        "val_stacker": vs_row, "val_conformal_parity": vc_row,
        "fitted_temp": best_temp, "val_stacker_ece_before": ece_b, "val_stacker_ece_after": ece_a,
        "artifacts": arts, "gpu_seconds": gpu_s, "gpu_type": hw,
        "est_usd": round(gpu_s / 3600 * (0.20 if hw == "CPU" else A100_80GB_USD_PER_HR), 4),
    }
    (out_dir / "gen2_train_report.json").write_bytes((json.dumps(rep, indent=2) + "\n").encode("utf-8"))
    return rep


if modal is not None:
    image = (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install(
            "torch==2.5.1", "torchvision==0.20.1", "timm>=1.0.22", "safetensors",
            "pillow", "numpy", "scipy", "onnx>=1.16,<1.18", "onnxruntime>=1.19", "ml_dtypes",
        )
        .add_local_file(Path(__file__).with_name("gen2_views.py"), "/root/gen2_views.py")
    )
    app, vol = modal.App(APP_NAME), modal.Volume.from_name(VOL_NAME, create_if_missing=True)

    @app.function(image=image, gpu="A100-80GB", cpu=16, memory=65536, timeout=10800, volumes={"/vol": vol})
    def train_student_gpu(
        epochs_s1: int = 30, epochs_s2: int = 6, batch_size: int = 128, resume_s1: bool = False,
    ) -> dict:
        return _train_and_export_impl(ep_s1=epochs_s1, ep_s2=epochs_s2, bs=batch_size, resume_s1=resume_s1)


def _quantize_local_impl(out_dir: Path, report_out: Path) -> dict:
    from concurrent.futures import ThreadPoolExecutor

    import onnxruntime as ort
    from PIL import Image

    fp32_p, int8_p = out_dir / FP32_NAME, out_dir / INT8_NAME
    if not fp32_p.is_file():
        raise FileNotFoundError(f"Missing FP32 ONNX: {fp32_p}")
    t0 = time.perf_counter()
    _gv().quantize_fp32_onnx(fp32_p, int8_p)
    mean = np.array((0.485, 0.456, 0.406), dtype=np.float32)
    std = np.array((0.229, 0.224, 0.225), dtype=np.float32)
    cat_to_i = {c: i for i, c in enumerate(CATS_26)}
    med_i = cat_to_i["medical"]

    def _eval_split(onnx_p: Path, mpath: Path):
        items = json.loads(mpath.read_text("utf-8"))["items"]
        sessions = []
        for _ in range(6):
            so = ort.SessionOptions()
            so.intra_op_num_threads = 2
            sessions.append(ort.InferenceSession(str(onnx_p), so, providers=["CPUExecutionProvider"]))
        iname, lname = sessions[0].get_inputs()[0].name, sessions[0].get_outputs()[0].name

        def _one(arg):
            idx, it = arg
            with Image.open(it["path"]) as raw:
                im = _gv().make_clean_eval_view(raw.convert("RGB"), IMG_SIZE)
            arr = ((np.asarray(im, dtype=np.float32) / 255.0 - mean) / std).transpose(2, 0, 1)
            return sessions[idx % 6].run([lname], {iname: np.ascontiguousarray(arr[None])})[0][0]

        with ThreadPoolExecutor(max_workers=6) as ex:
            lg = np.asarray(list(ex.map(_one, enumerate(items))), dtype=np.float32)
        gt = np.array([cat_to_i[it["label"]] for it in items], dtype=np.int64)
        pred, mm = lg.argmax(1), gt == med_i
        return lg, gt, round(float((pred == gt).mean()), 4), round(float((pred[mm] == gt[mm]).mean()), 4)

    vs_m = CONTEXT_REPORTS / "gen2_val_stacker.json"
    vc_m = CONTEXT_REPORTS / "gen2_val_conformal.json"
    _, vs_gt, vs32, vs_mr32 = _eval_split(fp32_p, vs_m)
    vs_lg8, _, vs8, vs_mr8 = _eval_split(int8_p, vs_m)
    _, _, vc32, vc_mr32 = _eval_split(fp32_p, vc_m)
    _, _, vc8, vc_mr8 = _eval_split(int8_p, vc_m)
    verify_quant_parity(vs32, vs8, 0.005)
    verify_quant_parity(vc32, vc8, 0.005)
    best_temp, ece_b, ece_a = fit_temperature_np(vs_lg8, vs_gt)
    arts = {
        p.name: {"bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
        for p in (fp32_p, int8_p)
    }
    rep = {
        "backbone": BACKBONE_ID, "size": IMG_SIZE, "selected_ckpt": "ckpt_s1_best.pt",
        "quant_mode": "dynamic_quint8_per_channel_matmul_gemm",
        "val_stacker": {"fp32_top1": vs32, "fp32_med": vs_mr32, "int8_top1": vs8, "int8_med": vs_mr8,
                        "delta": round(abs(vs32 - vs8), 4)},
        "val_conformal_parity": {"fp32_top1": vc32, "fp32_med": vc_mr32, "int8_top1": vc8, "int8_med": vc_mr8,
                                 "delta": round(abs(vc32 - vc8), 4)},
        "fitted_temp": best_temp, "val_stacker_ece_before": ece_b, "val_stacker_ece_after": ece_a,
        "artifacts": arts, "part4_modal_usd": 6.25, "local_eval_seconds": round(time.perf_counter() - t0, 2),
    }
    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_bytes((json.dumps(rep, indent=2) + "\n").encode("utf-8"))
    return rep


def _download_artifacts(out_dir: Path, report_out: Path, report: dict | None = None) -> dict:
    rv = modal.Volume.from_name(VOL_NAME)
    rep = report or json.loads(b"".join(rv.read_file("/out/gen2_train_report.json")).decode("utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    int8_bytes = b"".join(rv.read_file(f"/out/{INT8_NAME}"))
    if hashlib.sha256(int8_bytes).hexdigest() != rep["artifacts"][INT8_NAME]["sha256"]:
        raise RuntimeError(f"Downloaded {INT8_NAME} SHA-256 mismatch")
    (out_dir / INT8_NAME).write_bytes(int8_bytes)
    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_bytes((json.dumps(rep, indent=2) + "\n").encode("utf-8"))
    return rep


def main(argv: list[str] | None = None) -> int:
    sys.path.insert(0, str(ROOT / "scripts"))
    import modal_guard as mg

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-gpu", action="store_true")
    ap.add_argument("--quantize-local", action="store_true")
    ap.add_argument("--download-only", action="store_true")
    ap.add_argument("--resume-s1", action="store_true")
    ap.add_argument("--epochs-s1", type=int, default=30)
    ap.add_argument("--epochs-s2", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--max-run-usd", type=float, default=8.0)
    ap.add_argument("--out-dir", type=Path, default=LOCAL_OUT)
    ap.add_argument("--report-out", type=Path, default=CONTEXT_REPORTS / "gen2_student_train_report.json")
    args = ap.parse_args(argv)
    if args.run_gpu:
        if modal is None:
            raise RuntimeError("modal package required for --run-gpu")
        mg.check_fallback_disabled()
        mg.check_budget(planned_usd=args.max_run_usd)
        with app.run():
            rep = train_student_gpu.remote(args.epochs_s1, args.epochs_s2, args.batch_size, args.resume_s1)
        est = float(rep.get("est_usd", 0.0))
        job_tag = "gen2_wave2b_student_resume" if args.resume_s1 else "gen2_wave2b_student_train"
        mg.record_spend(
            mg.DEFAULT_LEDGER, job_tag, est,
            f"A100-80GB {rep.get('gpu_seconds')}s, {args.epochs_s1}+{args.epochs_s2}ep",
        )
        if est > args.max_run_usd:
            raise RuntimeError(f"Part 4 Modal est_usd exceeded ${args.max_run_usd:.2f}: {est}")
        _download_artifacts(args.out_dir, args.report_out, rep)
        proc = subprocess.run(
            mg.resolve_modal_bin() + ["container", "list", "--json"],
            capture_output=True, text=True, check=True,
        )
        if proc.stdout.strip() not in ("", "[]"):
            raise RuntimeError(f"Stale running Modal containers found: {proc.stdout}")
        print(f"[done] est=${est:.4f} temp={rep['fitted_temp']} vs8={rep['val_stacker']['int8_top1']}")
    elif args.quantize_local:
        rep = _quantize_local_impl(args.out_dir, args.report_out)
        print(f"[local ok] temp={rep['fitted_temp']} vs={rep['val_stacker']}")
    elif args.download_only:
        if modal is None:
            raise RuntimeError("modal package required for --download-only")
        rep = _download_artifacts(args.out_dir, args.report_out)
        print(f"[dl] {INT8_NAME} temp={rep['fitted_temp']} sha={rep['artifacts'][INT8_NAME]['sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
