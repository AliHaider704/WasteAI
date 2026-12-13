# File: scripts/train_waste_head.py
"""Wave 2A: leakage-free dHash dedup, ONNX embedding cache, Linear/MLP head & temp calibration."""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

Image.MAX_IMAGE_PIXELS = None
warnings.filterwarnings("ignore", category=Image.DecompressionBombWarning)

ROOT = Path(__file__).resolve().parents[1]
SERVER_DIR = ROOT / "server"
DATA_DIR = SERVER_DIR / "data"
DEFAULT_EVAL_DIR = ROOT.parent / "waste_context" / "eval_reports"
DEFAULT_DATASET_DIR = ROOT.parent / "datasets_for_WasteAI" / "archive" / "original"
DEFAULT_MODELS_DIR = SERVER_DIR / "models"
DEFAULT_CACHE_PATH = Path(tempfile.gettempdir()) / "wave2a_cache.npz"

DOMAINS = (
    "battery", "biological", "cardboard", "glass",
    "metal", "paper", "plastic", "textile", "trash",
)
CLIP_TEMP, CLIP2_TEMP, SUB_ALPHA = 55.0, 55.0, 0.60


def _dhash(path: Path) -> int:
    with Image.open(path) as img:
        g = np.asarray(img.convert("L").resize((9, 8), Image.Resampling.LANCZOS), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).reshape(-1)
    out = 0
    for b in bits:
        out = (out << 1) | int(b)
    return out


def _hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def _load_manifest(path: Path) -> list[dict]:
    data = json.loads(path.read_text("utf-8"))
    return list(data.get("items") or [])


def _build_split(
    dataset_dir: Path, eval_dir: Path, seed: int = 42, hamming_thresh: int = 6
) -> tuple[list[tuple[Path, str]], list[tuple[Path, str]], list[dict]]:
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"dataset dir not found: {dataset_dir}")
    m200 = _load_manifest(eval_dir / "eval_manifest_200.json")
    m30 = _load_manifest(eval_dir / "eval_manifest_30.json")
    excl_paths: set[str] = set()
    excl_hashes: list[int] = []
    for item in m200 + m30:
        p = Path(item["path"]).resolve()
        excl_paths.add(str(p).lower())
        h = int(item["dhash"], 16) if item.get("dhash") else _dhash(p)
        excl_hashes.append(h)

    rng = random.Random(seed)
    seen_hashes: list[int] = []
    excluded_overlap = 0
    excluded_intradup = 0
    by_folder: dict[str, list[Path]] = {}
    for folder in sorted(p for p in dataset_dir.iterdir() if p.is_dir()):
        files = sorted(p for p in folder.iterdir() if p.is_file())
        rng.shuffle(files)
        kept: list[Path] = []
        for f in files:
            rf = str(f.resolve()).lower()
            if rf in excl_paths:
                excluded_overlap += 1
                continue
            h = _dhash(f)
            if any(_hamming(h, eh) <= hamming_thresh for eh in excl_hashes):
                excluded_overlap += 1
                continue
            if any(_hamming(h, sh) <= hamming_thresh for sh in seen_hashes):
                excluded_intradup += 1
                continue
            seen_hashes.append(h)
            kept.append(f)
        by_folder[folder.name] = kept

    train_items: list[tuple[Path, str]] = []
    val_items: list[tuple[Path, str]] = []
    for dom in DOMAINS:
        if dom == "textile":
            c_list = by_folder["clothes"][:100]
            s_list = by_folder["shoes"][:100]
            assert len(c_list) == 100 and len(s_list) == 100, "insufficient textile images"
            tr = c_list[:80] + s_list[:80]
            va = c_list[80:100] + s_list[80:100]
        else:
            pool = by_folder[dom][:200]
            assert len(pool) == 200, f"insufficient images for {dom}: {len(pool)}"
            tr, va = pool[:160], pool[160:200]
        train_items.extend((p, dom) for p in tr)
        val_items.extend((p, dom) for p in va)

    # Leakage sanity assert
    train_paths = {str(p.resolve()).lower() for p, _ in train_items + val_items}
    assert not (train_paths & excl_paths), "path overlap detected with eval manifests!"
    print(
        f"[split] excluded_eval_overlap={excluded_overlap} excluded_internal_dup={excluded_intradup} "
        f"train={len(train_items)} val={len(val_items)} eval200={len(m200)}"
    )
    return train_items, val_items, m200


def _prepare_pil(path: Path):
    sys.path.insert(0, str(SERVER_DIR))
    from app.imaging import ImageError, PreparedImage, prepare

    raw = path.read_bytes()
    try:
        return prepare(raw)
    except ImageError:
        with Image.open(path) as img:
            rgb = ImageOps.exif_transpose(img).convert("RGB")
            rgb.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
        return PreparedImage(rgb, "fallback")


def _extract_cache(
    cache_path: Path, dataset_dir: Path, eval_dir: Path, models_dir: Path, threads: int
) -> None:
    sys.path.insert(0, str(SERVER_DIR))
    from app.sources.vision_clip import VisionClip, load_sublabels, load_text_vectors, zero_shot_hybrid

    Image.MAX_IMAGE_PIXELS = None
    train_items, val_items, m200 = _build_split(dataset_dir, eval_dir)
    c_ids, c_mat = load_text_vectors(DATA_DIR / "clip_text.json")
    c_sub_items, c_sub_mat = load_sublabels(DATA_DIR / "sublabels_clip.npz", DATA_DIR / "sublabels.json")
    l_ids, l_mat = load_text_vectors(DATA_DIR / "clip2_text.json")
    l_sub_items, l_sub_mat = load_sublabels(DATA_DIR / "sublabels_clip2.npz", DATA_DIR / "sublabels.json")

    clip_src = VisionClip(
        str(models_dir / "siglip2" / "onnx" / "vision_model_int8.onnx"),
        c_ids, c_mat, size=256, norm="siglip", temperature=CLIP_TEMP,
        threads=threads, name="clip", sub_items=c_sub_items, sub_mat=c_sub_mat,
        sublabel_alpha=SUB_ALPHA, letterbox=False,
    )
    local_src = VisionClip(
        str(models_dir / "mc2_s3" / "onnx" / "vision_model.onnx"),
        l_ids, l_mat, size=256, norm="clip", temperature=CLIP2_TEMP,
        threads=threads, name="local_onnx", sub_items=l_sub_items, sub_mat=l_sub_mat,
        sublabel_alpha=SUB_ALPHA, letterbox=False,
    )
    clip_src.load()
    local_src.load()
    assert c_ids == l_ids and len(c_ids) == 26
    dom_idx = {d: i for i, d in enumerate(DOMAINS)}

    def run_batch(items: list[tuple[Path, str]]):
        e1_list, e2_list, zs1_list, zs2_list, y_list = [], [], [], [], []
        for idx, (path, label) in enumerate(items, 1):
            prep = _prepare_pil(path)
            emb1 = clip_src._embed(prep).astype(np.float32).reshape(-1)
            emb1 /= np.linalg.norm(emb1) + 1e-12
            emb2 = local_src._embed(prep).astype(np.float32).reshape(-1)
            emb2 /= np.linalg.norm(emb2) + 1e-12
            top1 = zero_shot_hybrid(emb1, c_ids, c_mat, c_sub_items, c_sub_mat, CLIP_TEMP, SUB_ALPHA, k=26)
            top2 = zero_shot_hybrid(emb2, l_ids, l_mat, l_sub_items, l_sub_mat, CLIP2_TEMP, SUB_ALPHA, k=26)
            m1 = {t["label"]: t["score"] for t in top1}
            m2 = {t["label"]: t["score"] for t in top2}
            e1_list.append(emb1)
            e2_list.append(emb2)
            zs1_list.append([m1.get(c, 0.0) for c in c_ids])
            zs2_list.append([m2.get(c, 0.0) for c in c_ids])
            y_list.append(dom_idx.get(label, -1))
            if idx % 200 == 0:
                print(f"[extract] processed {idx}/{len(items)}", flush=True)
        return (
            np.asarray(e1_list, dtype=np.float32),
            np.asarray(e2_list, dtype=np.float32),
            np.asarray(zs1_list, dtype=np.float32),
            np.asarray(zs2_list, dtype=np.float32),
            np.asarray(y_list, dtype=np.int64),
        )

    tr_e1, tr_e2, tr_zs1, tr_zs2, tr_y = run_batch(train_items)
    va_e1, va_e2, va_zs1, va_zs2, va_y = run_batch(val_items)
    ev_items = [(Path(r["path"]), r["label"]) for r in m200]
    ev_e1, ev_e2, ev_zs1, ev_zs2, _ = run_batch(ev_items)
    ev_labels = np.asarray([r["label"] for r in m200])
    np.savez_compressed(
        cache_path,
        cat_ids=np.asarray(c_ids), domains=np.asarray(DOMAINS),
        tr_e1=tr_e1, tr_e2=tr_e2, tr_zs1=tr_zs1, tr_zs2=tr_zs2, tr_y=tr_y,
        va_e1=va_e1, va_e2=va_e2, va_zs1=va_zs1, va_zs2=va_zs2, va_y=va_y,
        va_doms=np.asarray([lbl for _, lbl in val_items]),
        ev_e1=ev_e1, ev_e2=ev_e2, ev_zs1=ev_zs1, ev_zs2=ev_zs2, ev_labels=ev_labels,
    )
    print(f"[extract] saved cache -> {cache_path} ({cache_path.stat().st_size // 1024} KB)")


def _concat_norm(e1: np.ndarray, e2: np.ndarray) -> np.ndarray:
    x = np.concatenate([e1, e2], axis=1).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-12
    return x


def _fit_stage(cache_path: Path, out_npz: Path) -> None:
    import torch
    import torch.nn as nn

    d = np.load(cache_path, allow_pickle=False)
    x_tr = _concat_norm(d["tr_e1"], d["tr_e2"])
    x_va = _concat_norm(d["va_e1"], d["va_e2"])
    y_tr = d["tr_y"]
    y_va = d["va_y"]

    torch.manual_seed(42)
    xt = torch.from_numpy(x_tr)
    yt = torch.from_numpy(y_tr)
    xv = torch.from_numpy(x_va)
    yv = torch.from_numpy(y_va)
    in_dim, n_cls = xt.shape[1], len(DOMAINS)

    def train_model(kind: str):
        best = {"loss": 1e9, "acc": 0.0, "state": None}
        if kind == "linear":
            model = nn.Sequential(nn.Linear(in_dim, n_cls))
            lr, wd, epochs = 5e-2, 1e-3, 350
        else:
            model = nn.Sequential(nn.Linear(in_dim, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, n_cls))
            lr, wd, epochs = 1e-2, 5e-3, 400
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        loss_fn = nn.CrossEntropyLoss()
        for _ in range(epochs):
            model.train()
            opt.zero_grad()
            loss = loss_fn(model(xt), yt)
            loss.backward()
            opt.step()
            sched.step()
            model.eval()
            with torch.no_grad():
                vlogits = model(xv)
                vloss = float(loss_fn(vlogits, yv))
                vacc = float((vlogits.argmax(1) == yv).float().mean())
            if vloss < best["loss"]:
                best = {
                    "loss": vloss,
                    "acc": vacc,
                    "state": {k: v.clone() for k, v in model.state_dict().items()},
                }
        model.load_state_dict(best["state"])
        model.eval()
        with torch.no_grad():
            vlogits = model(xv)
        # Fit T_sup on val logits
        best_t, best_nll = 1.0, 1e9
        for t in np.linspace(0.5, 4.0, 176):
            nll = float(loss_fn(vlogits / float(t), yv))
            if nll < best_nll:
                best_nll, best_t = nll, float(t)
        return kind, best["acc"], best["loss"], best_t, best_nll, best["state"]

    res_lin = train_model("linear")
    res_mlp = train_model("mlp")
    print(f"[fit] lin: acc={res_lin[1]:.4f} loss={res_lin[2]:.4f} T={res_lin[3]:.2f} nll={res_lin[4]:.4f}")
    print(f"[fit] mlp: acc={res_mlp[1]:.4f} loss={res_mlp[2]:.4f} T={res_mlp[3]:.2f} nll={res_mlp[4]:.4f}")
    winner = res_mlp if res_mlp[4] < res_lin[4] - 0.003 or res_mlp[1] > res_lin[1] + 0.005 else res_lin
    kind, acc, _, t_sup, nll, state = winner

    centroids = np.zeros((n_cls, in_dim), dtype=np.float32)
    for c in range(n_cls):
        m = x_tr[y_tr == c].mean(axis=0)
        centroids[c] = m / (np.linalg.norm(m) + 1e-12)
    val_cos = (x_va @ centroids.T).max(axis=1)
    with torch.no_grad():
        if kind == "linear":
            logits = xv @ state["0.weight"].T + state["0.bias"]
        else:
            h = torch.relu(xv @ state["0.weight"].T + state["0.bias"])
            logits = h @ state["3.weight"].T + state["3.bias"]
        probs = torch.softmax(logits / t_sup, dim=1).numpy()
    val_pmax = probs.max(axis=1)
    ood_cos_min = round(float(np.quantile(val_cos, 0.01) - 0.02), 4)
    ood_prob_min = round(float(max(0.20, np.quantile(val_pmax, 0.01) - 0.05)), 4)
    p01, p50 = np.quantile(val_cos, 0.01), np.median(val_cos)
    print(
        f"[fit] winner={kind} acc={acc:.4f} nll={nll:.4f} T_sup={t_sup:.2f} "
        f"cos(min={val_cos.min():.3f}, p01={p01:.3f}, p50={p50:.3f}) -> "
        f"ood_cos={ood_cos_min} ood_prob={ood_prob_min}"
    )

    payload = {
        "arch": np.asarray(kind),
        "domains": np.asarray(DOMAINS),
        "centroids": centroids.astype(np.float16),
        "t_sup": np.asarray(t_sup, dtype=np.float32),
        "ood_cos_min": np.asarray(ood_cos_min, dtype=np.float32),
        "ood_prob_min": np.asarray(ood_prob_min, dtype=np.float32),
        "w1": state["0.weight"].numpy().astype(np.float16),
        "b1": state["0.bias"].numpy().astype(np.float32),
    }
    if kind == "mlp":
        payload["w2"] = state["3.weight"].numpy().astype(np.float16)
        payload["b2"] = state["3.bias"].numpy().astype(np.float32)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, **payload)
    print(f"[fit] saved {out_npz} ({out_npz.stat().st_size // 1024} KB)")


def _eval_split(cat_ids: list[str], e1: np.ndarray, e2: np.ndarray, zs1: np.ndarray, zs2: np.ndarray,
                labels: list[str], npz: dict | None, alpha: float, agg_temp: float) -> dict:
    sys.path.insert(0, str(SERVER_DIR))
    sys.path.insert(0, str(ROOT / "scripts"))
    from app import aggregator
    from app.sources.vision_head import VisionHead
    import eval_harness

    head = VisionHead(data=npz) if npz is not None else None
    rows, abstained = [], 0
    for i, lbl in enumerate(labels):
        idx1 = np.argsort(zs1[i])[::-1][:5]
        idx2 = np.argsort(zs2[i])[::-1][:5]
        s1 = {cat_ids[j]: float(zs1[i, j]) for j in idx1}
        s2 = {cat_ids[j]: float(zs2[i, j]) for j in idx2}
        if head is not None and alpha > 0.0:
            res = head.blend(e1[i], e2[i], s1, s2, alpha)
            if res is None:
                abstained += 1
            else:
                s1, s2 = res
        old_t = aggregator.TEMPERATURE
        try:
            aggregator.TEMPERATURE = agg_temp
            dec = aggregator.decide({"clip": s1, "local_onnx": s2})
        finally:
            aggregator.TEMPERATURE = old_t
        rows.append({
            "label": lbl, "status": dec.status, "category_id": dec.category_id,
            "group": aggregator.GROUP_OF.get(dec.category_id, "") if dec.category_id else "",
            "confidence": dec.confidence, "hazard": dec.hazard,
            "elapsed_ms": 0, "azure_called": dec.status != "ok" or dec.agreement != "full",
        })
    summary = eval_harness.summarize_metrics(rows)
    summary["abstained"] = abstained
    return summary


def _recompute_zs(e1: np.ndarray, e2: np.ndarray, temp: float) -> tuple[np.ndarray, np.ndarray, list[str]]:
    sys.path.insert(0, str(SERVER_DIR))
    from app.sources.vision_clip import load_sublabels, load_text_vectors, zero_shot_hybrid

    c_ids, c_mat = load_text_vectors(DATA_DIR / "clip_text.json")
    c_si, c_sm = load_sublabels(DATA_DIR / "sublabels_clip.npz", DATA_DIR / "sublabels.json")
    l_ids, l_mat = load_text_vectors(DATA_DIR / "clip2_text.json")
    l_si, l_sm = load_sublabels(DATA_DIR / "sublabels_clip2.npz", DATA_DIR / "sublabels.json")
    idx_of = {c: i for i, c in enumerate(c_ids)}
    z1 = np.zeros((len(e1), len(c_ids)), dtype=np.float32)
    z2 = np.zeros((len(e2), len(l_ids)), dtype=np.float32)
    for i in range(len(e1)):
        for it in zero_shot_hybrid(e1[i], c_ids, c_mat, c_si, c_sm, temp, SUB_ALPHA, k=5):
            z1[i, idx_of[it["label"]]] = it["score"]
        for it in zero_shot_hybrid(e2[i], l_ids, l_mat, l_si, l_sm, temp, SUB_ALPHA, k=5):
            z2[i, idx_of[it["label"]]] = it["score"]
    return z1, z2, c_ids


def _calibrate_and_eval(cache_path: Path, npz_path: Path) -> None:
    d = np.load(cache_path, allow_pickle=False)
    npz = dict(np.load(npz_path, allow_pickle=False))
    va_labels, ev_labels = list(d["va_doms"]), list(d["ev_labels"])
    va_z1, va_z2, cat_ids = _recompute_zs(d["va_e1"], d["va_e2"], CLIP_TEMP)
    ev_z1, ev_z2, _ = _recompute_zs(d["ev_e1"], d["ev_e2"], CLIP_TEMP)

    va_base = _eval_split(cat_ids, d["va_e1"], d["va_e2"], va_z1, va_z2, va_labels, None, 0.0, 1.0)
    print(
        f"[val base] top1={va_base['strict_top1']:.4f} broad={va_base['broad_group_acc']:.4f} "
        f"ece={va_base['ece_10bin']:.4f} unc={va_base['uncertain_rate']:.4f}"
    )

    best = None
    for alpha in (0.75, 0.80, 0.85):
        for agg_t in (0.85, 1.0, 1.15):
            m = _eval_split(cat_ids, d["va_e1"], d["va_e2"], va_z1, va_z2, va_labels, npz, alpha, agg_t)
            if m["hazard_recall"] < 1.0 or m["uncertain_rate"] > 0.20:
                continue
            score = (m["ece_10bin"] <= 0.06, -m["ece_10bin"], m["strict_top1"])
            if best is None or score > best[0]:
                best = (score, alpha, agg_t, m)

    if best is None:
        raise RuntimeError("No valid (alpha, agg_T) candidate met hazard_recall=1.0 and unc<=0.20")
    _, best_alpha, best_t, va_after = best
    print(
        f"[val best] a={best_alpha} T={best_t} top1={va_after['strict_top1']:.4f} "
        f"broad={va_after['broad_group_acc']:.4f} ece={va_after['ece_10bin']:.4f} "
        f"haz={va_after['hazard_recall']:.4f} unc={va_after['uncertain_rate']:.4f} "
        f"az={va_after['azure_call_rate']:.4f} abst={va_after['abstained']}/{len(va_labels)}"
    )
    ev_bz1, ev_bz2, _ = _recompute_zs(d["ev_e1"], d["ev_e2"], 120.0)
    ev_base = _eval_split(cat_ids, d["ev_e1"], d["ev_e2"], ev_bz1, ev_bz2, ev_labels, None, 0.0, 1.0)
    ev_after = _eval_split(cat_ids, d["ev_e1"], d["ev_e2"], ev_z1, ev_z2, ev_labels, npz, best_alpha, best_t)
    print(
        f"[ev200 base] top1={ev_base['strict_top1']:.4f} broad={ev_base['broad_group_acc']:.4f} "
        f"ece={ev_base['ece_10bin']:.4f} haz={ev_base['hazard_recall']:.4f} az={ev_base['azure_call_rate']:.4f}"
    )
    print(
        f"[ev200 w2a]  top1={ev_after['strict_top1']:.4f} broad={ev_after['broad_group_acc']:.4f} "
        f"ece={ev_after['ece_10bin']:.4f} haz={ev_after['hazard_recall']:.4f} "
        f"az={ev_after['azure_call_rate']:.4f} abst={ev_after['abstained']}/{len(ev_labels)}"
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("all", "extract", "fit", "eval"), default="all")
    ap.add_argument("--cache", type=Path, default=DEFAULT_CACHE_PATH)
    ap.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    ap.add_argument("--eval-dir", type=Path, default=DEFAULT_EVAL_DIR)
    ap.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    ap.add_argument("--out", type=Path, default=DATA_DIR / "sup_head.npz")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--torch-python", default="python")
    args = ap.parse_args(argv)

    if args.stage in ("all", "extract") and (args.stage == "extract" or not args.cache.is_file()):
        args.cache.parent.mkdir(parents=True, exist_ok=True)
        _extract_cache(args.cache, args.dataset_dir, args.eval_dir, args.models_dir, args.threads)
    if args.stage in ("all", "fit"):
        try:
            import torch  # noqa: F401
            _fit_stage(args.cache, args.out)
        except ModuleNotFoundError:
            subprocess.check_call([args.torch_python, str(Path(__file__).resolve()), "--stage", "fit",
                                   "--cache", str(args.cache), "--out", str(args.out)])
    if args.stage in ("all", "eval"):
        _calibrate_and_eval(args.cache, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
