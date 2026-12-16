<!-- File: MODEL_CARD.md -->
# WasteAI Model Card

Summary of the Generation-2 (`v10`, `bc94491`) classification pipeline behind [WasteAI](https://wasteai.duckdns.org/), covering architecture, backbone licenses, headline audited-holdout evaluation metrics, safety guards, and honest limitations.

## Architecture Overview (Gen-2 `v10` 5-Tier Armored Cascade)

WasteAI avoids generative VLMs in the hot request path and uses a local-first ONNX + pure-NumPy 5-tier cascade running inside a `2 OCPU`, `12 GB RAM` Oracle ARM64 instance (`1.78 GiB` RSS / `1.80 GiB` peak after 130+ live requests, strictly `<= 1.85 GiB`), with bounded request deadlines (`REQUEST_DEADLINE_S=12.0`) and optional Azure AI Vision cloud fallback only when local consensus is low:

| Tier | Engine / Artifact | License & Provenance | Latency (Oracle ARM64) |
| --- | --- | --- | --- |
| **Tier 1** (`student`) | `DINOv3 ConvNeXt-Base@288` selective dynamic `QUInt8` (`98.74 MiB`), multi-task distilled offline (`87,153 x 3` views) from `C-RADIOv4-SO400M` + `SigLIP2-Large` | Distilled from Meta `dinov3_lvd1689m` (DINOv3 License), `nvidia/C-RADIOv4-SO400M` (NVIDIA Open Model License), & `SigLIP2-Large` (Apache-2.0) | `415.9 ms` `p50` (`arm64_gen2_student_p4_bench.json`) |
| **Tier 2** (`knn_bank`) | Pre-Exit dual-indexed visual kNN (`server/data/local_bank.npz`, `8,920` `int8+fp16` Iraqi retail/medical prototypes, SHA-256 pinned, read-only) | MIT custom pure-NumPy (`D-077`) | `1.53–2.72 ms` (`D-077`) |
| **Tier 3** (`conformal`) | Stratified Conformal Early Exit (`conformal_calib.json`, `val_conformal` `1,931`: `100%` medical coverage, `99.81%` hazard coverage, `alpha_haz=0.008`, `1.35%` `val_conformal` / `1.46%` `holdout_v1` exit) | MIT custom pure-NumPy (`eval_v10_holdout.json`) | `~416–462 ms` total exit path (`eval_v10_live30.json`) |
| **Tier 4a** (`clip` / `local_onnx`) | `onnx-community/siglip2-large-patch16-256-ONNX` INT8 + `AX1Y2JP/MobileCLIP2-S3-ONNX` FP32 + `660` bilingual sub-labels (`float16 .npz`) | `SigLIP2` Apache-2.0; `MobileCLIP2-S3` Apple AMLR (non-commercial research) | Included in Tier-4 `~2.22–2.26 s` live `p50` |
| **Tier 4b** (`vit_t4`) | `DINOv3 ViT-Base@224` sensitivity-selective dynamic `QUInt8` (`4/74` outlier nodes FP32, `112.29 MiB`), global self-attention specialist | Distilled from Meta `vit_base_patch16_dinov3.lvd1689m` (DINOv3 License) using `nvidia/C-RADIOv4-SO400M` (NVIDIA Open Model License) & `SigLIP2-Large` (Apache-2.0) | `234.6 ms` `p50` (`arm64_gen2_vit_p6_bench.json`) |
| **Tier 4c** (`wave4` / `meta_stacker`) | Conditional cropper (`yolox_nano.onnx`), cropped EN OCR (`ppocrv4_det` + `ppocr_en_rec` with EN/AR allowlist rules, zero raw text saved), 7-voice `(18, 14)` pure-NumPy `MetaStacker` | `YOLOX-Nano` Apache-2.0, `PP-OCRv4/v5` Apache-2.0 (`ppocr_en_dict`), MIT `MetaStacker` (zero AGPL dependencies) | `YOLOX 35.9 ms` `p50` (`eval_gen2_final.json`); stacker `0.126 ms` (`D-081`) |
| **Tier 5** (`azure`) | Azure AI Vision (`uaenorth`, `AZURE_CASCADE_ONLY=true`; `MODAL_FALLBACK_ENABLED=false` permanently) | Cloud service terms | Used on `3.33%` live (`eval_phaseA_live30_ar.json`) |

## Intended Use and Scope

- **Primary use:** Household waste sorting guidance across 26 categories (8 plastic resin classes, paper/cardboard/cartons, glass, 3 metal classes, food/garden organic, small/large e-waste, batteries, textiles, hazardous chemicals, medical waste, wood, construction rubble, residual trash) in Arabic (RTL) and English (LTR).
- **Out of scope:** Automated industrial conveyor actuation, regulated clinical triage, or legal municipal compliance determination. Hazardous (`battery`, `hazardous_chemical`, `medical`, `ewaste_*`) outputs always instruct users to verify local collection rules.

## Aggregation, Safety Guards & Privacy (`D-008`)

- **Immutable Hazard Protection & Fail-Safe Veto (`v10`):** Combined hazard score `>= 0.35`, single-source weighted hazard `>= 0.85`, multi-voice weak hazard peak (`HAZ_PEAK_VETO=0.15`) or summed hazard mass (`HAZ_SUM_VETO=0.20`), or `preserve_vit_hazard()` / `OOD_HAZARD_MIN=0.25` prevents hazardous/medical items from collapsing into benign `"ok"` outputs. Disagreement temperature scaling (`DISAGREE_TEMPERATURE=1.15`) calibrates non-hazard uncertain/wrong confidences (`val_conformal` ECE `0.0472`, `holdout_v1` ECE `0.0713`).
- **Pre-Exit Tier-2 Override, Container OCR & Crop Veto:** Early Exit blocks all hazard/medical categories plus benign predictions with `stu_haz_sum >= 0.04` or dissenting Pre-Exit Iraqi kNN; container `"ok"` verdicts trigger cropped OCR-only allowlist checks (including international bleach/disinfectant tokens) without running YOLOX; and `crop_veto` blocks Wave-4 cropped re-fusions if they weaken an active `>= 0.25` hazard signal.
- **Strict Privacy (`D-008`):** Uploaded photos are processed only in RAM and discarded immediately; zero raw OCR text or user-uploaded images are stored, logged, or sent to Modal (`MODAL_FALLBACK_ENABLED=false`).

## Headline Benchmarks (Cleaned Frozen Holdout & Live Production)

All offline splits are strictly dHash-disjoint (`hamming > 6`) from training, kNN, stacker (`val_stacker=1,912`), and conformal (`val_conformal=1,931`) splits. **Headline numbers come strictly from the audited frozen `eval_manifest_holdout_v1.json` (`v1.1-audited`, `343` items, SHA-256 `68c28336...`) and live HTTPS Oracle runs:**

| Headline Benchmark | `v9` Baseline (`cff4767`) | `v10` Production (`bc94491`) | Notes |
| --- | --- | --- | --- |
| **Frozen `holdout_v1` (`v1.1-audited`, `343` items)** | `70.55%` Top-1 / `78.72%` Broad / `87.60%` Haz / **`7.75%` Safe-OK (`10/129`)** / `2` exit leaks / `0.0739` ECE | **`68.80%` Top-1 / `76.09%` Broad / `99.22%` Haz (`128/129`) / `0.78%` Safe-OK (`1/129`) / `0` exit leaks / `0.0713` ECE** | `confident_wrong 16.33% -> 12.54%`; `uncertain 13.12% -> 18.66%`; `medical 21/26` (`80.77%`); `hazardous_chemical 13/26` + `12` unc |
| **Live Oracle `live100` (`100` items EN, uncached)** | — | **`75.00%` Top-1 / `80.00%` Broad / `100%` Haz (`30/30`) / `0.0%` Safe-OK / `0.0602` ECE** | `eval_v10_live100.json`: `confident_wrong 9.0%`, `uncertain 16.0%`, `p50=2,312 ms`, `p95=3,852 ms`, `Azure 18.0%` |
| **Live Oracle `eval_manifest_30` (`30` items AR)** | `86.67%` (`v9` live30) | **`86.67%` Top-1 / `100%` Broad / `100%` Haz (`3/3`) / `0.0%` Safe-OK** | `eval_v10_live30.json`: `0.1127` ECE (`N=30` sample), `p50=2,290 ms`, `p95=3,024 ms`, `Azure 3.33%` |
| **Oracle `load_probe` (`--n 15 --pause 1.0`)** | `0/15 503`s | `0/15 503`s (`median 2.234 s`, `p95 2.527 s`, `200 x10 / 429 x5`) | Post-130-req `MemoryCurrent=1.78 GiB` (`1.80 GiB` peak `<= 1.85 GiB`), `0` journalctl errors |

### Secondary Historical Reference Benchmarks (`eval_v10_holdout.json`)

| Historical Split | `v5c` / `v8` Reference | `v10` Offline Replay (`bc94491`) |
| --- | --- | --- |
| `eval_manifest_200` (`200` items) | `88.0%` (`v5c`) / `87.5%` (`v8`) | `85.00%` Top-1 / `100%` Haz / `0.0%` Safe-OK / `0.1035` ECE (`0` exit leaks) |
| `eval_manifest_medical_ext` (`343` items) | `75.51%` (`v5c`) / `78.13%` (`v8`) | `75.22%` Top-1 / `99.17%` Haz / `0.83%` Safe-OK / `0.0525` ECE (`0` exit leaks) |
| `eval_manifest_iraqi_val` (`223` items) | `68.16%` (`v5c`) / `79.37%` (`v8`) | `77.58%` Top-1 / `91.18%` Haz / `2.94%` Safe-OK / `0.0911` ECE (`0` exit leaks) |

## Known Limitations

1. **Safety-vs-Strict-Top-1 & Latency Trade-off:** Tightening hazard veto (`HAZ_PEAK_VETO=0.15`, `HAZ_SUM_VETO=0.20`) and Early-Exit gating (`1.46%` exit rate on `holdout_v1`) cuts `hazard_as_safe` `10x` (`7.75% -> 0.78%`, `0` exit leaks), at the cost of higher abstention (`18.66%` `uncertain` on `holdout_v1`), `-1.75 pp` strict Top-1 (`70.55% -> 68.80%`), lower strict Top-1 on unlabelled `hazardous_chemical` containers (`13/26` strict + `12` uncertain, `1` residual `haz_as_safe` on `hazardous_chemical_0015.jpg`), and `~2.3 s` live `p50` (`3,852 ms` `p95` on `live100`).
2. **Weight licensing boundary:** WasteAI source code is MIT-licensed; `MobileCLIP2-S3` carries Apple's `apple-amlr` non-commercial research license, and distilled student/ViT backbones derive from Meta DINOv3 `lvd1689m` & NVIDIA `C-RADIOv4-SO400M` open model weights.
3. **Client UI & OCR boundaries:** Local OCR covers Latin/numeric allowlist symbols only; switching AR/EN on an already fetched UI result preserves the backend sub-label strings from the original query language until re-analyzed.
