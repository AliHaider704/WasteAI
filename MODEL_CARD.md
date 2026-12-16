<!-- File: MODEL_CARD.md -->
# WasteAI Model Card

Summary of the Generation-2 (`v8`) classification pipeline behind [WasteAI](https://wasteai.duckdns.org/), covering architecture, backbone licenses, evaluation metrics, safety guards, and honest limitations.

## Architecture Overview (Gen-2 `v8` 5-Tier Armored Cascade)

WasteAI avoids generative VLMs in the hot request path and uses a local-first ONNX + pure-NumPy 5-tier cascade running inside a `2 OCPU`, `12 GB RAM` Oracle ARM64 instance (`1.66 GiB` RSS under load, `eval_gen2_final.json`), with optional Azure AI Vision cloud fallback only when local consensus is low:

| Tier | Engine / Artifact | License & Provenance | Latency (Oracle ARM64) |
| --- | --- | --- | --- |
| **Tier 1** (`student`) | `DINOv3 ConvNeXt-Base@288` selective dynamic `QUInt8` (`98.74 MiB`), multi-task distilled offline (`87,153 x 3` views) from `C-RADIOv4-SO400M` + `SigLIP2-Large` | Distilled from Meta `dinov3_lvd1689m` (DINOv3 License), `nvidia/C-RADIOv4-SO400M` (NVIDIA Open Model License), & `SigLIP2-Large` (Apache-2.0) | `415.9 ms` `p50` (`arm64_gen2_student_p4_bench.json`) |
| **Tier 2** (`knn_bank`) | Pre-Exit dual-indexed visual kNN (`server/data/local_bank.npz`, `8,920` `int8+fp16` Iraqi retail/medical prototypes, SHA-256 pinned, read-only) | MIT custom pure-NumPy (`D-077`) | `1.53–2.72 ms` (`D-077`) |
| **Tier 3** (`conformal`) | Stratified Conformal Early Exit (`conformal_calib.json`, `val_conformal` `1,931`: `100%` medical coverage, `99.81%` hazard coverage, `alpha_haz=0.008`, `2.04–6.28%` exit rate) | MIT custom pure-NumPy (`eval_b1_comparison.json`) | `~441–462 ms` total exit path (`eval_phaseA_live30_ar.json`) |
| **Tier 4a** (`clip` / `local_onnx`) | `onnx-community/siglip2-large-patch16-256-ONNX` INT8 + `AX1Y2JP/MobileCLIP2-S3-ONNX` FP32 + `660` bilingual sub-labels (`float16 .npz`) | `SigLIP2` Apache-2.0; `MobileCLIP2-S3` Apple AMLR (non-commercial research) | Included in Tier-4 `~2.22–2.26 s` live `p50` |
| **Tier 4b** (`vit_t4`) | `DINOv3 ViT-Base@224` sensitivity-selective dynamic `QUInt8` (`4/74` outlier nodes FP32, `112.29 MiB`), global self-attention specialist | Distilled from Meta `vit_base_patch16_dinov3.lvd1689m` (DINOv3 License) using `nvidia/C-RADIOv4-SO400M` (NVIDIA Open Model License) & `SigLIP2-Large` (Apache-2.0) | `234.6 ms` `p50` (`arm64_gen2_vit_p6_bench.json`) |
| **Tier 4c** (`wave4` / `meta_stacker`) | Conditional cropper (`yolox_nano.onnx`), cropped EN OCR (`ppocrv4_det` + `ppocr_en_rec` with EN/AR allowlist rules, zero raw text saved), 7-voice `(18, 14)` pure-NumPy `MetaStacker` | `YOLOX-Nano` Apache-2.0, `PP-OCRv4/v5` Apache-2.0 (`ppocr_en_dict`), MIT `MetaStacker` (zero AGPL dependencies) | `YOLOX 35.9 ms` `p50` (`eval_gen2_final.json`); stacker `0.126 ms` (`D-081`) |
| **Tier 5** (`azure`) | Azure AI Vision (`uaenorth`, `AZURE_CASCADE_ONLY=true`; `MODAL_FALLBACK_ENABLED=false` permanently) | Cloud service terms | Used on `3.33%` live (`eval_phaseA_live30_ar.json`) |

## Intended Use and Scope

- **Primary use:** Household waste sorting guidance across 26 categories (8 plastic resin classes, paper/cardboard/cartons, glass, 3 metal classes, food/garden organic, small/large e-waste, batteries, textiles, hazardous chemicals, medical waste, wood, construction rubble, residual trash) in Arabic (RTL) and English (LTR).
- **Out of scope:** Automated industrial conveyor actuation, regulated clinical triage, or legal municipal compliance determination. Hazardous (`battery`, `hazardous_chemical`, `medical`, `ewaste_*`) outputs always instruct users to verify local collection rules.

## Aggregation, Safety Guards & Privacy (`D-008`)

- **Immutable Hazard Protection:** Combined hazard score `>= 0.35`, single-source weighted hazard `>= 0.85`, or `preserve_vit_hazard()` / `OOD_HAZARD_MIN=0.25` prevents hazardous/medical items from collapsing into benign `"ok"` outputs or exiting early.
- **Pre-Exit Tier-2 Override & Crop Veto:** Pre-Exit Iraqi kNN blocks Early Exit on hazard/disagreement, and `crop_veto` blocks Wave-4 cropped re-fusions if they weaken an active `>= 0.25` hazard signal.
- **Strict Privacy (`D-008`):** Uploaded photos are processed only in RAM and discarded immediately; zero raw OCR text or user-uploaded images are stored, logged, or sent to Modal (`MODAL_FALLBACK_ENABLED=false`).

## Observed Benchmarks (Gen-1 `v5c` vs Gen-2 `v8`)

All offline manifests are strictly dHash-disjoint (`hamming > 6`) from training, kNN, stacker (`val_stacker=1,912`), and conformal (`val_conformal=1,931`) splits. Unless noted otherwise, offline figures come from the unified comparator `waste_context/eval_reports/eval_b1_comparison.json`:

| Benchmark | Gen-1 (`v5c`, `f70ac42`) | Gen-2 (`v8`, `ea0f999`) | Source & Notes |
| --- | --- | --- | --- |
| Live `eval_manifest_30` (30 photos) | `86.67%` Top-1 / `100%` Hazard / `6.67%` Azure (`267 ms` `p50`, `2,602 ms` `p95`) | `86.67%` Top-1 (`96.67%` Broad, `100%` non-trash) / `100%` Hazard / `3.33%` Azure (`2,222–2,261 ms` `p50`, `2,952–4,821 ms` `p95`, `3.33%` exit) | `eval_wave4_30.json` (`v5c`), `eval_phaseA_live30_ar.json` (uncached AR `v8`), `eval_gen2_live30.json` (`29/30` uncached `v8`), `ECE 0.1328 -> 0.1624` |
| Offline `eval_manifest_200` (200 photos) | `88.00%` Top-1 / `94.50%` Broad / `100%` Hazard / `54.0%` Exit (`0` leaks) | `87.50%` Top-1 / `94.50%` Broad / `100%` Hazard / `3.50%` Exit (`0` leaks) | `eval_b1_comparison.json`: Safe-OK `0.0%` / `0.0%`, Azure `6.50% -> 5.00%`, `ECE 0.0935 -> 0.1014` |
| Offline `eval_manifest_medical_ext` (343 photos) | `75.51%` Top-1 / `81.34%` Broad / `96.67%` Hazard / `34.11%` Exit (`0` leaks) | `78.13%` Top-1 / `86.30%` Broad / `97.50%` Hazard / `2.04%` Exit (`0` leaks) | `eval_b1_comparison.json`: Safe-OK `0.83% -> 0.00%`, Azure `13.12% -> 9.04%`, `ECE 0.0664 -> 0.0531` |
| Offline `eval_manifest_iraqi_val` (223 photos) | `68.16%` Top-1 / `77.13%` Broad / `88.24%` Hazard / `40.36%` Exit (`1` leak) | `79.37%` Top-1 (`+11.21pp`) / `84.75%` Broad / `91.18%` Hazard / `6.28%` Exit (`0` leaks) | `eval_b1_comparison.json`: Safe-OK `2.94% / 2.94%`, Azure `16.14% -> 8.07%`, `ECE 0.0605 -> 0.0443` |
| Unseen `eval_manifest_holdout_v1` (346 photos) | `36.42%` Top-1 / `47.69%` Broad / `57.85%` Hazard / `30.64%` Exit (`7` leaks) | `50.29%` Top-1 (`+13.87pp`) / `60.69%` Broad / `80.17%` Hazard (`+22.32pp`) / `2.60%` Exit (`2` leaks) | `eval_b1_comparison.json`: Safe-OK `18.18% -> 13.22%`, Uncertain `29.77% -> 18.50%`, Azure `30.92% -> 19.08%`, `ECE 0.2670 -> 0.2176` |
| Oracle `load_probe` (`--n 15 --pause 1.0`) | `0/15` `503`s | `0/15` `503`s (`p50=2.179 s`, `p95=2.347 s`, `1.66 GiB` RSS) | `eval_gen2_final.json`: rate limiter verified (`200 x10, 429 x5`); `0` foreign owners |

## Known Limitations

1. **Low Early-Exit rate & higher median latency (`~2.2 s` live vs `267 ms` in `v5c`):** Strict `alpha_haz=0.008` routes `93.7%–98.0%` of images (`96.7%` live) through Tier-4 to prevent hazard early exits (`0` leaks on the 4 legacy benches, `2` vs `7` in `v5c` on unseen `holdout_v1`), pushing live `p50` from `267 ms` (`v5c`) to `2,222–2,261 ms` and `p95` to `2,952–4,821 ms` when 6 local ONNX models run sequentially on 2 ARM64 CPU cores (`ONNX_SEQUENTIAL=true`).
2. **Unseen out-of-distribution generalization & hazard tail:** On the diverse unseen `holdout_v1` (`346` images), `v8` reaches `50.29%` Top-1 and still leaves `13.22%` `hazard_as_safe_ok_rate` and `2` Early-Exit hazard leaks (`"0 exit leaks"` holds only across the 4 original benches); resin-similar plastics (`PET`/`HDPE`/`PP`) and non-medical Iraqi hazards remain the hardest failure mode.
3. **Weight licensing boundary:** WasteAI source code is MIT-licensed; `MobileCLIP2-S3` carries Apple's `apple-amlr` non-commercial research license, and distilled student/ViT backbones derive from Meta DINOv3 `lvd1689m` & NVIDIA `C-RADIOv4-SO400M` open model weights.
4. **Client UI live language switch:** Switching AR/EN while viewing an already fetched classification updates localized labels and guidance, while raw per-source sub-label strings returned by the earlier API call keep the language queried in `/classify?lang=`.
