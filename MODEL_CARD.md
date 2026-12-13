<!-- File: MODEL_CARD.md -->
# WasteAI Model Card

Summary of the classification pipeline behind [WasteAI](https://wasteai.duckdns.org/), covering architecture, evaluation metrics, safety rules, and failure modes.

## Architecture Overview

WasteAI avoids generative VLMs in the hot request path because large autoregressive models took 29-60 seconds per image on a 2-OCPU ARM64 host. Instead, classification uses two zero-shot ONNX vision encoders running locally in parallel, with optional cloud fallback only when local consensus is low:

| Role | Engine / Artifact | Runtime Weight | Latency (Oracle ARM64) |
| --- | --- | --- | --- |
| Primary local encoder (`clip`) | `onnx-community/siglip2-large-patch16-256-ONNX` (INT8, `CLIP_TEMP=120.0`) | `0.45` | ~793 ms (2t) |
| Secondary local encoder (`local_onnx`) | `AX1Y2JP/MobileCLIP2-S3-ONNX` (FP32, `CLIP2_TEMP=140.0`, Apple AMLR research weights) | `0.45` | ~547 ms (2t) |
| Fine-grained label matcher | 660 bilingual Arabic/English sub-labels (`sublabels.json`, float16 `.npz`) | Cosine match (`< 2 ms`) | `< 2 ms` |
| Disagreement referee (`azure`) | Azure AI Vision (`uaenorth`, `AZURE_CASCADE_ONLY=true`) | `0.55` | ~730-1230 ms |

## Intended Use and Scope

- **Primary use:** Household waste sorting guidance across 26 categories (8 plastic resin classes, paper/cardboard/cartons, glass, 3 metal classes, food/garden organic, small/large e-waste, batteries, textiles, hazardous chemicals, medical waste, wood, construction rubble, residual trash) in Arabic (RTL) and English (LTR).
- **Out of scope:** Automated industrial conveyor actuation, regulated clinical triage, or legal municipal compliance determination. Hazardous (`battery`, `hazardous_chemical`, `medical`, `ewaste_*`) outputs always instruct users to verify local collection rules.

## Aggregation Rules and Safety Guards

Decisions are combined in `server/app/aggregator.py`:

- **Agreement thresholds:** `OK_FULL_MIN = 0.52` when all active sources agree on the exact top class; `OK_PARTIAL_MIN = 0.55` when sources share the same material group or reach a 2-of-3 strict majority.
- **2-of-3 consensus safeguard:** When 2 of 3 sources agree safely on a category (`maj_score >= 0.65`, combined `>= 0.45`), a dissenting 3rd source cannot force a false "Not sure" result.
- **Minority-hijack guard:** A dissenting 1-of-3 class cannot borrow the lowered `OK_PARTIAL_MIN` threshold from the other two sources.
- **Hazard fail-safes:** Any combined hazard score `>= 0.35`, or any single-source hazard signal `>= 0.85` (weighted by source strength), overrides consensus and forces an `uncertain` warning (`hazard: true`).

## Observed Benchmark (Held-Out Field Set)

Evaluated on 30 held-out Kaggle test photos across 10 classes (3 per class, uncached inference):

| Metric | Measured Result |
| --- | --- |
| Strict Top-1 accuracy (30 photos) | `23 / 30` (`76.7%`) |
| Broad group accuracy (30 photos) | `24 / 30` (`80.0%`) |
| Broad accuracy on 9 non-`trash` classes | `88.9%` |
| Azure Vision API calls triggered | `9 / 30` (`70.0%` quota saved) |
| Median local-only round-trip | `~1.8 - 2.1 s` |

## Known Limitations

1. **Resin code ambiguity:** Recycled polymers (`PET`, `HDPE`, `PP`) look visually identical without seeing molded recycling stamps; low-confidence plastics fall back to `plastic_unknown`.
2. **Bagged food:** Organic waste wrapped tightly in clear film bags tends to score highest as `plastic_ldpe` because visual appearance reflects the outer film.
3. **Weight licensing boundary:** WasteAI application code is MIT-licensed; `MobileCLIP2-S3` ONNX weights carry Apple's `apple-amlr` non-commercial research license (suitable for academic/public-good deployment, not commercial resale).
4. **Degraded illumination and mixed piles:** Blurry, dark, or multi-object frames surface `alternatives` and collapse safely to `uncertain` rather than guessing confidently.
