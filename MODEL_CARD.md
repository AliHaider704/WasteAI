<!-- File: MODEL_CARD.md -->
# WasteAI Model Card

Summary of the Generation-2 (`v8`) classification pipeline behind [WasteAI](https://wasteai.duckdns.org/), covering architecture, backbone licenses, evaluation metrics, safety guards, and honest limitations.

## Architecture Overview (Gen-2 `v8` 5-Tier Armored Cascade)

WasteAI avoids generative VLMs in the hot request path because large autoregressive models took 29-60 seconds per image on a 2-OCPU ARM64 host. Instead, classification uses a local-first ONNX + pure-NumPy 5-tier cascade running inside a `2 OCPU`, `12 GB RAM` Oracle ARM64 instance (`1.66 GiB` RSS under load), with optional Azure AI Vision cloud fallback only when local consensus is low:

| Tier | Engine / Artifact | License & Provenance | Latency (Oracle ARM64) |
| --- | --- | --- | --- |
| **Tier 1** (`student`) | `DINOv3 ConvNeXt-Base@288` selective dynamic `QUInt8` (`98.74 MiB`), multi-task distilled offline (`87,153 x 3` views) from `C-RADIOv4-SO400M` + `SigLIP2-Large` | Distilled from Meta `dinov3_lvd1689m` (DINOv3 License), `nvidia/C-RADIOv4-SO400M` (NVIDIA Open Model License), & `SigLIP2-Large` (Apache-2.0) | `415.9 ms` `p50` (2t) |
| **Tier 2** (`knn_bank`) | Pre-Exit dual-indexed visual kNN (`server/data/local_bank.npz`, `8,920` `int8+fp16` Iraqi retail/medical prototypes, SHA-256 pinned, read-only) | MIT custom pure-NumPy (`<= 2.5 ms`) | `< 2.5 ms` |
| **Tier 3** (`conformal`) | Stratified Conformal Early Exit (`conformal_calib.json`, `100%` medical coverage, `99.81%` hazard coverage, `alpha_haz=0.008`, `2.0-6.3%` exit rate) | MIT custom pure-NumPy | `< 0.5 ms` |
| **Tier 4a** (`clip` / `local_onnx`) | `onnx-community/siglip2-large-patch16-256-ONNX` INT8 + `AX1Y2JP/MobileCLIP2-S3-ONNX` FP32 + `660` bilingual sub-labels (`float16 .npz`) | `SigLIP2` Apache-2.0; `MobileCLIP2-S3` Apple AMLR (non-commercial research) | `~803 ms` / `~553 ms` (2t) |
| **Tier 4b** (`vit_t4`) | `DINOv3 ViT-Base@224` sensitivity-selective dynamic `QUInt8` (`4/74` outlier nodes FP32, `112.29 MiB`), global self-attention specialist | Distilled from Meta `vit_base_patch16_dinov3.lvd1689m` (DINOv3 License) using `nvidia/C-RADIOv4-SO400M` (NVIDIA Open Model License) & `SigLIP2-Large` (Apache-2.0) | `234.6 ms` `p50` (2t) |
| **Tier 4c** (`wave4` / `meta_stacker`) | Conditional cropper (`yolox_nano.onnx`), cropped EN OCR (`ppocrv4_det` + `ppocr_en_rec` with EN/AR allowlist rules, zero raw text saved), 7-voice `(18, 14)` pure-NumPy `MetaStacker` (`0.13 ms`) | `YOLOX-Nano` Apache-2.0, `PP-OCRv4/v5` Apache-2.0 (`ppocr_en_dict`), MIT `MetaStacker` (zero AGPL dependencies) | `35.9 ms` `p50` (`97 ms` selftest) / `~7-11 ms` OCR |
| **Tier 5** (`azure`) | Azure AI Vision (`uaenorth`, `AZURE_CASCADE_ONLY=true`; `MODAL_FALLBACK_ENABLED=false` permanently) | Cloud service terms | `~703-852 ms` (rare: `3.3-8.5%`) |

## Intended Use and Scope

- **Primary use:** Household waste sorting guidance across 26 categories (8 plastic resin classes, paper/cardboard/cartons, glass, 3 metal classes, food/garden organic, small/large e-waste, batteries, textiles, hazardous chemicals, medical waste, wood, construction rubble, residual trash) in Arabic (RTL) and English (LTR).
- **Out of scope:** Automated industrial conveyor actuation, regulated clinical triage, or legal municipal compliance determination. Hazardous (`battery`, `hazardous_chemical`, `medical`, `ewaste_*`) outputs always instruct users to verify local collection rules.

## Aggregation, Safety Guards & Privacy (`D-008`)

- **Immutable Hazard Protection:** Combined hazard score `>= 0.35`, single-source weighted hazard `>= 0.85`, or `preserve_vit_hazard()` / `OOD_HAZARD_MIN=0.25` prevents hazardous/medical items from collapsing into benign `"ok"` outputs or exiting early.
- **Pre-Exit Tier-2 Override & Crop Veto:** Pre-Exit Iraqi kNN blocks Early Exit on hazard/disagreement, and `crop_veto` blocks Wave-4 cropped re-fusions if they weaken an active `>= 0.25` hazard signal.
- **Strict Privacy (`D-008`):** Uploaded photos are processed only in RAM and discarded immediately; zero raw OCR text or user-uploaded images are stored, logged, or sent to Modal (`MODAL_FALLBACK_ENABLED=false`).

## Observed Benchmarks (Gen-1 `v5c` vs Gen-2 `v8`)

All offline manifests are strictly dHash-disjoint (`hamming > 6`) from training, kNN, stacker (`val_stacker=1,912`), and conformal (`val_conformal=1,931`) splits:

| Benchmark | Gen-1 (`v5c`) Top-1 / Hazard | Gen-2 (`v8`) Top-1 / Hazard | Notes |
| --- | --- | --- | --- |
| Live `eval_manifest_30` (30 photos, `29/30` uncached HTTPS) | `86.7%` / `100%` | `86.7%` / `100%` (`96.7%` Broad, `100%` non-trash) | `0.0%` Safe-OK leak; Azure `6.7% -> 3.3%` (`1/30`); latency `v5c 267/2,602 ms -> v8 2,261/4,821 ms` (`p50/p95`); `ECE 0.1328 -> 0.1624` (`1` cached `battery_430`, `83.3%` offline) |
| Offline `eval_manifest_200` (200 photos) | `88.0%` / `100%` | `88.0%` / `100%` (`95.5%` Broad, `0.0%` Safe-OK) | Broad `94.5% -> 95.5%`, uncertain `5.5% -> 4.0%`, Azure `6.0% -> 4.0%`, `ECE 0.0921 -> 0.1021`, `0` exit leaks |
| Offline `eval_manifest_medical_ext` (343 photos) | `75.2%` / `96.7%` | `79.01%` / `97.5%` (`100%` Medical, `0.0%` Safe-OK) | Broad `81.34% -> 86.88%`, Azure `13.7% -> 8.45%`, `ECE improved 0.0724 -> 0.0572`, `0` exit leaks |
| Offline `eval_manifest_iraqi_val` (223 photos) | `67.7%` / `88.2%` | `79.37%` / `91.18%` (`100%` Medical) | `+11.66pp` Top-1, Azure `16.59% -> 6.28%`, `ECE improved 0.0470 -> 0.0379`, Safe-OK `2.94% -> 5.88%` (halved vs `v7` `11.76%`) |
| Oracle `load_probe` (`--n 15 --pause 1.0`) | `0/15` `503`s | `0/15` `503`s (`p50=2.179s`, `p95=2.347s`, `1.66 GiB` RSS) | Rate limiter verified (`200 x10, 429 x5`); `0` foreign owners |

## Known Limitations

1. **Sequential multi-model tail latency (`4.5-4.9 s`):** On ambiguous Tier-4 images that also trigger Wave-4 `YOLOX-Nano` cropping and `PP-OCRv4`, running 6 local ONNX models sequentially on 2 ARM64 CPU cores (`ONNX_SEQUENTIAL=true`) reaches `~4.5-4.9 s` (`eval30 p95=4,821 ms`).
2. **Resin code & Iraqi non-medical hazard tail:** Visually identical polymers (`PET`, `HDPE`, `PP`) without visible resin marks or novel non-medical hazards fall back conservatively; `iraqi_val` shows `5.88%` non-medical hazard-as-safe-ok rate.
3. **Weight licensing boundary:** WasteAI source code is MIT-licensed; `MobileCLIP2-S3` carries Apple's `apple-amlr` non-commercial research license, and distilled student/ViT backbones derive from Meta DINOv3 `lvd1689m` & NVIDIA `C-RADIOv4-SO400M` open model weights.
4. **Client UI live language switch:** Switching AR/EN while viewing an already fetched classification updates localized labels and guidance, while raw per-source sub-label strings returned by the earlier API call keep the language queried in `/classify?lang=`.
