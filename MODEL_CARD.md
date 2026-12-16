<!-- File: MODEL_CARD.md -->
# WasteAI Model Card

Summary of the Generation-2 (`v10` live on `oracle-server` at `37fe55d`; dead Early-Exit removed on `main`) classification pipeline behind [WasteAI](https://wasteai.duckdns.org/), covering architecture, backbone licenses, **uncontaminated `holdout_v2`** headline metrics, safety guards, and honest limitations.

## Architecture Overview (Gen-2 Local-First Armored Ensemble)

WasteAI avoids generative VLMs in the hot request path and uses a local-first ONNX + pure-NumPy ensemble running inside a `2 OCPU`, `12 GB RAM` Oracle ARM64 instance (`1.78 GiB` RSS / `1.80 GiB` peak after 130+ live requests, strictly `<= 1.85 GiB`), with bounded request deadlines (`REQUEST_DEADLINE_S=12.0`) and optional Azure AI Vision cloud fallback only when local consensus is low. Dead Conformal Early Exit (which fired on only `0.72%` of `holdout_v2` / `1.35%` of `val_conformal` / `1.46%` of `holdout_v1.1`) was removed on `main`, so requests run the full local pipeline:

| Stage | Engine / Artifact | License & Provenance | Latency (Oracle ARM64) |
| --- | --- | --- | --- |
| **Tier 1** (`student`) | `DINOv3 ConvNeXt-Base@288` selective dynamic `QUInt8` (`98.74 MiB`), multi-task distilled offline (`87,153 x 3` views) from `C-RADIOv4-SO400M` + `SigLIP2-Large` | Distilled from Meta `dinov3_lvd1689m` (DINOv3 License), `nvidia/C-RADIOv4-SO400M` (NVIDIA Open Model License), & `SigLIP2-Large` (Apache-2.0) | `415.9 ms` `p50` (`arm64_gen2_student_p4_bench.json`) |
| **Tier 2** (`knn_bank`) | Dual-indexed visual kNN (`server/data/local_bank.npz`, `8,920` `int8+fp16` Iraqi retail/medical prototypes, SHA-256 pinned, read-only) | MIT custom pure-NumPy (`D-077`) | `1.53–2.72 ms` (`D-077`) |
| **Tier 4a** (`clip` / `local_onnx`) | `onnx-community/siglip2-large-patch16-256-ONNX` INT8 + `AX1Y2JP/MobileCLIP2-S3-ONNX` FP32 + `660` bilingual sub-labels (`float16 .npz`) | `SigLIP2` Apache-2.0; `MobileCLIP2-S3` Apple AMLR (non-commercial research) | Full ensemble **`2,312 ms` `p50` / `3,852 ms` `p95`** (`live100`) |
| **Tier 4b** (`vit_t4`) | `DINOv3 ViT-Base@224` sensitivity-selective dynamic `QUInt8` (`4/74` outlier nodes FP32, `112.29 MiB`), global self-attention specialist | Distilled from Meta `vit_base_patch16_dinov3.lvd1689m` (DINOv3 License) using `nvidia/C-RADIOv4-SO400M` (NVIDIA Open Model License) & `SigLIP2-Large` (Apache-2.0) | `234.6 ms` `p50` (`arm64_gen2_vit_p6_bench.json`) |
| **Tier 4c** (`wave4` / `meta_stacker`) | Conditional cropper (`yolox_nano.onnx`), cropped EN OCR (`ppocrv4_det` + `ppocr_en_rec` with EN/AR allowlist rules, zero raw text saved), 7-voice `(18, 14)` pure-NumPy `MetaStacker` | `YOLOX-Nano` Apache-2.0, `PP-OCRv4/v5` Apache-2.0 (`ppocr_en_dict`), MIT `MetaStacker` (zero AGPL dependencies) | `YOLOX 35.9 ms` `p50` (`eval_gen2_final.json`); stacker `0.126 ms` (`D-081`) |
| **Tier 5** (`azure`) | Azure AI Vision (`uaenorth`, `AZURE_CASCADE_ONLY=true`; `MODAL_FALLBACK_ENABLED=false` permanently) | Cloud service terms | Used on `18.0%` live (`live100`) / `3.33%` (`eval30`) |

## Intended Use and Scope

- **Primary use:** Household waste sorting guidance across 26 categories (8 plastic resin classes, paper/cardboard/cartons, glass, 3 metal classes, food/garden organic, small/large e-waste, batteries, textiles, hazardous chemicals, medical waste, wood, construction rubble, residual trash) in Arabic (RTL) and English (LTR).
- **Out of scope:** Automated industrial conveyor actuation, regulated clinical triage, or legal municipal compliance determination. Hazardous (`battery`, `hazardous_chemical`, `medical`, `ewaste_*`) outputs always instruct users to verify local collection rules.

## Aggregation, Safety Guards & Privacy (`D-008`)

- **Immutable Hazard Protection & Fail-Safe Veto (`v10`):** Combined hazard score `>= 0.35`, single-source weighted hazard `>= 0.85`, multi-voice weak hazard peak (`HAZ_PEAK_VETO=0.15`) or summed hazard mass (`HAZ_SUM_VETO=0.20`), or `preserve_vit_hazard()` / `OOD_HAZARD_MIN=0.25` prevents hazardous/medical items from collapsing into benign `"ok"` outputs. Disagreement temperature scaling (`DISAGREE_TEMPERATURE=1.15`) calibrates non-hazard confidences (`holdout_v2` ECE `0.0693`, `val_conformal` ECE `0.0472`).
- **Container OCR & Crop Veto:** Container `"ok"` verdicts trigger cropped OCR-only allowlist checks (including international bleach/disinfectant tokens) without running YOLOX; `crop_veto` blocks Wave-4 cropped re-fusions if they weaken an active `>= 0.25` hazard signal.
- **Strict Privacy (`D-008`):** Uploaded photos are processed only in RAM and discarded immediately; zero raw OCR text or user-uploaded images are stored, logged, or sent to Modal (`MODAL_FALLBACK_ENABLED=false`).

## Headline Benchmarks (Uncontaminated `holdout_v2` & Live Production)

All offline splits are strictly dHash-disjoint (`hamming > 6`) from training, kNN, stacker (`val_stacker=1,912`), conformal (`val_conformal=1,931`), `live100`, and `holdout_v1`. **Headline accuracy, safety, and false-hazard metrics come strictly from uncontaminated `eval_manifest_holdout_v2.json` (`417` items: `137` hazard, `280` benign, visually audited pre-eval, SHA-256 `b6af60b5...`) and live HTTPS Oracle runs:**

| Headline Benchmark | **`v10` Production (`37fe55d` live)** | Notes |
| --- | --- | --- |
| **Frozen uncontaminated `holdout_v2` (`417` items)** | **`56.35%` Top-1 / `64.99%` Broad / `100.0%` Haz (`137/137`) / `0.00%` Safe-OK / `17.14%` Benign-as-Haz (`48/280`) / `0.0693` ECE** | `eval_v10_holdout_v2.json`: `uncertain 25.90%`, `confident_wrong 17.75%`, `early_exit 0.72%` (`0` leaks) |
| **`val_conformal` (`1,931` items, tuning split)** | **`74.31%` Top-1 / `82.24%` Broad / `99.42%` Haz / `0.38%` Safe-OK / `8.58%` Benign-as-Haz / `0.0472` ECE** | `eval_v10_holdout_v2.json`: `uncertain 13.21%`, `early_exit 1.35%` |
| **Live Oracle `live100` (`100` items EN, uncached)** | **`75.00%` Top-1 / `80.00%` Broad / `100%` Haz (`30/30`) / `0.0%` Safe-OK / `11.43%` Benign-as-Haz (`8/70`) / `0.0602` ECE** | `eval_v10_live100.json`: `confident_wrong 9.0%`, `uncertain 16.0%`, **`p50=2,312 ms`, `p95=3,852 ms`**, `Azure 18.0%` |
| **Oracle `load_probe` (`--n 15 --pause 1.0`)** | `0/15 503`s (`median 2.234 s`, `p95 2.527 s`, `200 x10 / 429 x5`) | Post-130-req `MemoryCurrent=1.78 GiB` (`1.80 GiB` peak `<= 1.85 GiB`), `0` journalctl errors |

### Contaminated & Historical Benchmarks (Non-Headline)

| Historical Split | `v5c` / `v8` / `v9` Reference | `v10` Result | Caveat / Audit Status |
| --- | --- | --- | --- |
| `holdout_v1` (`v1.1-audited`, `343`) | `70.55%` Top-1 / `7.75%` Safe-OK (`v9`) | `68.80%` Top-1 / `99.22%` Haz / `0.78%` Safe-OK / `0.0713` ECE | **Contaminated:** failure audit informed `v10` bleach OCR & veto weights |
| `eval_manifest_30` (`30` items AR live) | `86.67%` (`v9` live30) | `86.67%` Top-1 / `100%` Broad / `100%` Haz / `0.1127` ECE | Live `p50=2,290 ms`, `p95=3,024 ms`, small `N=30` sample |
| `eval_manifest_200` / `medical_ext` / `iraqi_val` | `87.5%` / `78.13%` / `79.37%` (`v8`) | `85.00%` / `75.22%` / `77.58%` Top-1 | Historical ablation splits (`eval_v10_holdout.json`) |

## Known Limitations

1. **Zero Hazard Misses vs Benign False Alarms (`0.00%` Haz-Safe vs `17.14%` Benign-as-Haz on `holdout_v2`):** Aggressive `v10` hazard vetoes (`HAZ_PEAK_VETO=0.15`, `HAZ_SUM_VETO=0.20`) eliminate `hazard_as_safe` leaks (`0.00%` on `holdout_v2` and `live100`) at the cost of `17.14%` false hazard warnings on benign items (`48/280`) and `25.90%` abstention on unseen images. Follow-up unshipped `v11` threshold tuning on `val_conformal` achieved `3.69%` (1-tier) / `1.70%` (2-tier) false hazards in-split, but only reached `9.29%` (1-tier) / `7.50%` (2-tier, `80.29%` Haz Recall, `0.1013` ECE) on blind `holdout_v2` — failing the `<= 5%` gate and remaining unshipped while `oracle-server` stays on `37fe55d`.
2. **Real ARM64 Latency & Dead Early-Exit Removal:** Removing dead Conformal Early Exit (`0.72%` exit rate on `holdout_v2`) reflects actual ARM64 sequential latency (`2,312 ms` `p50`, `3,852 ms` `p95` on `live100`).
3. **Weight Licensing & OCR Scope:** WasteAI source code is MIT-licensed; `MobileCLIP2-S3` carries Apple's `apple-amlr` non-commercial research license, and distilled student/ViT backbones derive from Meta DINOv3 `lvd1689m` & NVIDIA `C-RADIOv4-SO400M` weights. Local OCR covers Latin/numeric allowlist symbols only.
