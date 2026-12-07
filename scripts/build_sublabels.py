# File: scripts/build_sublabels.py
"""Encode server/data/sublabels.json into compact float16 .npz matrices for SigLIP2 & CLIP."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SUBLABELS = ROOT / "server" / "data" / "sublabels.json"


def encode_texts(sess, tok, texts: list[str], batch: int = 32) -> np.ndarray:
    """Batch-encode prompts using dynamic ONNX inputs (supports SigLIP2 & OpenAI CLIP)."""
    in_names = [i.name for i in sess.get_inputs()]
    eos_id = tok.token_to_id("<eos>") or tok.token_to_id("<|endoftext|>")
    vecs = []
    for i in range(0, len(texts), batch):
        encs = tok.encode_batch(texts[i : i + batch])
        ids_list, mask_list = [], []
        for e in encs:
            ids = list(e.ids)
            if eos_id is not None and eos_id not in ids:
                ids[-1] = eos_id
            ids_list.append(ids)
            mask_list.append(list(e.attention_mask))
        feed = {"input_ids": np.asarray(ids_list, dtype=np.int64)}
        if "attention_mask" in in_names:
            feed["attention_mask"] = np.asarray(mask_list, dtype=np.int64)
        outs = sess.run(None, feed)
        chosen = next(
            (np.asarray(o, dtype=np.float32) for o in outs if np.asarray(o).ndim == 2),
            np.asarray(outs[0], dtype=np.float32),
        )
        chosen /= np.linalg.norm(chosen, axis=1, keepdims=True) + 1e-12
        vecs.append(chosen)
    return np.vstack(vecs).astype(np.float16)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--text-model", required=True, type=Path)
    ap.add_argument("--tokenizer", required=True, type=Path)
    ap.add_argument("--context", type=int, required=True)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    import onnxruntime as ort
    from tokenizers import Tokenizer

    items = json.loads(SUBLABELS.read_text("utf-8"))["items"]
    tok = Tokenizer.from_file(str(a.tokenizer))
    tok.enable_padding(length=a.context)
    tok.enable_truncation(a.context)
    sess = ort.InferenceSession(str(a.text_model), providers=["CPUExecutionProvider"])
    prompts = [f"this is a photo of {it['en']}" for it in items]
    mat = encode_texts(sess, tok, prompts)
    np.savez_compressed(a.out, mat=mat)
    print(f"Wrote {mat.shape} {mat.dtype} ({a.out.stat().st_size // 1024} KB) -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
