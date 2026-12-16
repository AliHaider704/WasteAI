# File: scripts/modal_gen2_vit.py
"""Gen-2 Wave 4: Distill Tier-4 DINOv3 ViT-Base@224 INT8 specialist + QAT on Modal A100."""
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
LOCAL_OUT = ROOT.parent / "local_models" / "gen2_vit"
APP_NAME, VOL_NAME = "wasteai-gen2-vit", "wasteai-gen2-tmp"
BACKBONE_ID, IMG_SIZE, A100_USD_HR = "vit_base_patch16_dinov3.lvd1689m", 224, 2.50
FP32_NAME = "tier4_dinov3_vit_base_224_fp32.onnx"
INT8_NAME = "tier4_dinov3_vit_base_224_int8.onnx"


def _helpers():
    for d in ("/root", str(ROOT / "scripts")):
        if d not in sys.path and Path(d).is_dir():
            sys.path.insert(0, d)
    import gen2_views as gv
    import modal_gen2_train as mgt
    return gv, mgt


def _preflight_onnx_smoke(net, size: int = IMG_SIZE) -> float:
    import tempfile

    import onnxruntime as ort
    import torch
    import torch.nn as nn

    class _W(nn.Module):
        def __init__(self, b):
            super().__init__()
            self.b = b

        def forward(self, pixel_values):
            return self.b(pixel_values)[:2]

    wrapped = _W(net.eval().cpu()).eval()
    dummy = torch.randn(1, 3, size, size)
    with torch.no_grad():
        pt_out = wrapped(dummy)[0].numpy()
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "smoke.onnx"
        torch.onnx.export(
            wrapped, dummy, str(p), input_names=["pixel_values"],
            output_names=["logits", "sublabel_emb"], opset_version=17, dynamo=False,
            dynamic_axes={"pixel_values": {0: "batch"}, "logits": {0: "batch"}, "sublabel_emb": {0: "batch"}},
        )
        sess = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
        diff = float(np.max(np.abs(pt_out - sess.run(["logits"], {"pixel_values": dummy.numpy()})[0])))
    if diff >= 1e-2:
        raise RuntimeError(f"ViT preflight ONNX parity failed: {diff:.5f}")
    return round(diff, 6)


def _train_vit_impl(ep_s1: int = 18, ep_s2: int = 6, bs: int = 256, n_workers: int = 14) -> dict:
    gv, mgt = _helpers()
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from timm.utils import ModelEmaV2
    from torch.utils.data import WeightedRandomSampler

    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    t0, vol = time.perf_counter(), Path("/vol")
    sh_dir, ca_dir, out_dir = vol / "shards", vol / "cache", vol / "out_vit"
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    net = gv.build_vit_student_model(
        BACKBONE_ID, len(mgt.CATS_26), len(mgt.GROUPS_7), pretrained=True, drop_path=0.15,
    )
    smoke_diff = _preflight_onnx_smoke(net, IMG_SIZE)
    print(f"[preflight] ViT-Base ONNX opset-17 smoke OK diff={smoke_diff}", flush=True)
    net = net.to(dev)

    dirs = {s: Path(f"/tmp/vit_{s}_imgs") for s in ("train", "val_stacker", "val_conformal")}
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
    c2g, c_haz, med_i = mgt.build_taxonomy_maps()
    y_tr = np.array([r["cat_idx"] for r in metas["train"]["records"]], dtype=np.int64)
    ir_tr = np.array([r["iraqi"] for r in metas["train"]["records"]], dtype=np.int64)
    base_w = mgt.compute_sample_weights(y_tr, ir_tr, c_haz, med_i)
    grp_t, haz_t = torch.from_numpy(c2g).to(dev), torch.from_numpy(c_haz).to(dev)
    cls_w = torch.tensor(
        [2.0 if i == med_i else (1.5 if c_haz[i] > 0.5 else 1.0) for i in range(26)], device=dev,
    )
    ema = ModelEmaV2(net, decay=0.999, device=dev)
    vs_dl = gv.make_image_loader(dirs["val_stacker"], metas["val_stacker"]["records"], IMG_SIZE, False, bs)
    vc_dl = gv.make_image_loader(dirs["val_conformal"], metas["val_conformal"]["records"], IMG_SIZE, False, bs)

    def _run(n_ep, w, lr_b, lr_h, dec, mix_on, qat_ep, ckpt_p) -> float:
        ema.decay = dec
        smp = WeightedRandomSampler(torch.from_numpy(w), len(y_tr), replacement=True)
        dl = gv.make_image_loader(dirs["train"], metas["train"]["records"], IMG_SIZE, True, bs, n_workers, smp, True)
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
        rng, best, qat_h, pw = np.random.default_rng(202616), -1.0, [], torch.tensor(2.0, device=dev)
        for ep in range(n_ep):
            if qat_ep is not None and ep == qat_ep and not qat_h:
                qat_h = gv.enable_ste_weight_qat(net)
            net.train()
            for x, idx, k, y in dl:
                ix, kn = idx.numpy(), k.numpy()
                x, yd = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
                ts = F.normalize(torch.from_numpy(feats["sig"][ix, kn]).to(dev, non_blocking=True).float(), -1)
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
                print(f"[vit ep {ep+1}/{n_ep}] vs={ok/tot:.4f} med={mok/mtot:.4f} sc={sc:.4f}", flush=True)
                if sc >= best:
                    best = sc
                    torch.save({"state": {k2: v2.cpu() for k2, v2 in ema.module.state_dict().items()}, "score": best}, ckpt_p)
            if ep == n_ep - 1:
                modal.Volume.from_name(VOL_NAME).commit()
        for hnd in qat_h:
            hnd.remove()
        return best

    s1_ck, s2_ck = out_dir / "vit_s1_best.pt", out_dir / "vit_s2_best.pt"
    s1_best = _run(ep_s1, base_w, 5e-5, 4e-4, 0.999, True, None, s1_ck)
    net.load_state_dict(torch.load(s1_ck, map_location=dev, weights_only=True)["state"])
    losses_np = np.zeros(len(y_tr), dtype=np.float32)
    net.eval()
    mine_dl = gv.make_image_loader(dirs["train"], metas["train"]["records"], IMG_SIZE, False, bs, 8)
    with torch.no_grad():
        for x, idx, _, y in mine_dl:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                lg = net(x.to(dev, non_blocking=True))[0].float()
            losses_np[idx.numpy()] = F.cross_entropy(lg, y.to(dev), reduction="none").cpu().numpy()
    hard_mask = mgt.select_hard_indices(losses_np, 0.12)
    ema = ModelEmaV2(net, decay=0.995, device=dev)
    s2_best = _run(ep_s2, np.where(hard_mask, base_w * 3.0, base_w), 1.5e-5, 1e-4, 0.995, False, ep_s2 // 2, s2_ck)
    best_ck = s2_ck if (s2_ck.is_file() and s2_best >= s1_best - 0.015) else s1_ck
    net.load_state_dict(torch.load(best_ck, map_location=dev, weights_only=True)["state"])
    net.eval()
    feats.clear()
    gc.collect()

    import onnxruntime as ort
    fp32_p, int8_p, pt_diff = gv.export_and_quantize_onnx(net, out_dir, FP32_NAME, INT8_NAME, IMG_SIZE)

    def _eval_onnx(onnx_p: Path, dl, recs: list[dict]):
        so = ort.SessionOptions()
        so.intra_op_num_threads = 8
        sess = ort.InferenceSession(str(onnx_p), sess_options=so, providers=["CPUExecutionProvider"])
        in_n = sess.get_inputs()[0].name
        lg = np.concatenate([sess.run(["logits"], {in_n: x.numpy()})[0] for x, _, _, _ in dl], axis=0)
        gt = np.array([r["cat_idx"] for r in recs], dtype=np.int64)
        pred, mm = lg.argmax(1), gt == med_i
        return lg, gt, round(float((pred == gt).mean()), 4), round(float((pred[mm] == gt[mm]).mean()), 4)

    _, vs_gt, vs32, vs_mr32 = _eval_onnx(fp32_p, vs_dl, metas["val_stacker"]["records"])
    vs_lg8, _, vs8, vs_mr8 = _eval_onnx(int8_p, vs_dl, metas["val_stacker"]["records"])
    _, _, vc32, vc_mr32 = _eval_onnx(fp32_p, vc_dl, metas["val_conformal"]["records"])
    _, _, vc8, vc_mr8 = _eval_onnx(int8_p, vc_dl, metas["val_conformal"]["records"])
    best_temp, ece_b, ece_a = mgt.fit_temperature_np(vs_lg8, vs_gt)
    gpu_s = round(time.perf_counter() - t0, 2)
    rep = {
        "backbone": BACKBONE_ID, "size": IMG_SIZE, "epochs_s1": ep_s1, "epochs_s2": ep_s2,
        "s1_best_score": round(s1_best, 4), "s2_best_score": round(s2_best, 4),
        "hard_mined_count": int(hard_mask.sum()), "pt_vs_fp32_max_diff": round(pt_diff, 6),
        "val_stacker": {"fp32_top1": vs32, "fp32_med": vs_mr32, "int8_top1": vs8, "int8_med": vs_mr8},
        "val_conformal_parity": {"fp32_top1": vc32, "fp32_med": vc_mr32, "int8_top1": vc8, "int8_med": vc_mr8},
        "fitted_temp": best_temp, "val_stacker_ece_before": ece_b, "val_stacker_ece_after": ece_a,
        "artifacts": {p.name: {"bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in (fp32_p, int8_p)},
        "gpu_seconds": gpu_s, "gpu_type": "A100-80GB", "est_usd": round(gpu_s / 3600 * A100_USD_HR, 4),
    }
    (out_dir / "gen2_vit_train_report.json").write_bytes((json.dumps(rep, indent=2) + "\n").encode("utf-8"))
    for dst in dirs.values():
        shutil.rmtree(dst, ignore_errors=True)
    modal.Volume.from_name(VOL_NAME).commit()
    return rep


if modal is not None:
    image = (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install(
            "torch==2.5.1", "torchvision==0.20.1", "timm>=1.0.22", "safetensors",
            "pillow", "numpy", "scipy", "onnx>=1.16,<1.18", "onnxruntime>=1.19", "ml_dtypes",
        )
        .add_local_file(Path(__file__).with_name("gen2_views.py"), "/root/gen2_views.py")
        .add_local_file(Path(__file__).with_name("modal_gen2_train.py"), "/root/modal_gen2_train.py")
    )
    app, vol = modal.App(APP_NAME), modal.Volume.from_name(VOL_NAME, create_if_missing=True)

    @app.function(image=image, gpu="A100-80GB", cpu=16, memory=65536, timeout=7200, volumes={"/vol": vol})
    def train_vit_gpu(epochs_s1: int = 18, epochs_s2: int = 6, batch_size: int = 256) -> dict:
        return _train_vit_impl(ep_s1=epochs_s1, ep_s2=epochs_s2, bs=batch_size)


def _download_artifacts(out_dir: Path, report_out: Path, report: dict | None = None) -> dict:
    rv = modal.Volume.from_name(VOL_NAME)
    rep = report or json.loads(b"".join(rv.read_file("/out_vit/gen2_vit_train_report.json")).decode("utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    for fname in (INT8_NAME, FP32_NAME):
        data = b"".join(rv.read_file(f"/out_vit/{fname}"))
        if hashlib.sha256(data).hexdigest() != rep["artifacts"][fname]["sha256"]:
            raise RuntimeError(f"Downloaded {fname} SHA-256 mismatch")
        (out_dir / fname).write_bytes(data)
    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_bytes((json.dumps(rep, indent=2) + "\n").encode("utf-8"))
    return rep


def main(argv: list[str] | None = None) -> int:
    sys.path.insert(0, str(ROOT / "scripts"))
    import modal_gen2_train as mgt
    import modal_guard as mg

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-gpu", action="store_true")
    ap.add_argument("--download-only", action="store_true")
    ap.add_argument("--epochs-s1", type=int, default=18)
    ap.add_argument("--epochs-s2", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--max-run-usd", type=float, default=6.0)
    ap.add_argument("--out-dir", type=Path, default=LOCAL_OUT)
    ap.add_argument("--report-out", type=Path, default=CONTEXT_REPORTS / "gen2_vit_train_report.json")
    args = ap.parse_args(argv)
    if args.run_gpu:
        if modal is None:
            raise RuntimeError("modal package required for --run-gpu")
        mg.check_fallback_disabled()
        mg.check_budget(planned_usd=args.max_run_usd)
        with app.run():
            rep = train_vit_gpu.remote(args.epochs_s1, args.epochs_s2, args.batch_size)
        est = float(rep.get("est_usd", 0.0))
        mg.record_spend(
            mg.DEFAULT_LEDGER, "gen2_wave4_vit_train", est,
            f"A100-80GB {rep.get('gpu_seconds')}s, {args.epochs_s1}+{args.epochs_s2}ep",
        )
        if est > args.max_run_usd:
            raise RuntimeError(f"Part 6 Modal est_usd exceeded ${args.max_run_usd:.2f}: {est}")
        _download_artifacts(args.out_dir, args.report_out, rep)
        proc = subprocess.run(
            mg.resolve_modal_bin() + ["container", "list", "--json"],
            capture_output=True, text=True, check=True,
        )
        if proc.stdout.strip() not in ("", "[]"):
            raise RuntimeError(f"Stale running Modal containers found: {proc.stdout}")
        print(f"[done] est=${est:.4f} temp={rep['fitted_temp']} vs8={rep['val_stacker']['int8_top1']}")
        vs, vc = rep["val_stacker"], rep["val_conformal_parity"]
        mgt.verify_quant_parity(vs["fp32_top1"], vs["int8_top1"], 0.005)
        mgt.verify_quant_parity(vc["fp32_top1"], vc["int8_top1"], 0.005)
    elif args.download_only:
        if modal is None:
            raise RuntimeError("modal package required for --download-only")
        rep = _download_artifacts(args.out_dir, args.report_out)
        print(f"[dl] {INT8_NAME} temp={rep['fitted_temp']} sha={rep['artifacts'][INT8_NAME]['sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
