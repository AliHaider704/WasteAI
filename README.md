<!-- File: README.md -->
# WasteAI

**Bilingual (Arabic RTL / English LTR) hybrid computer vision assistant for household waste sorting across 26 disposal categories.**

[![CI](https://github.com/AliHaider704/WasteAI/actions/workflows/ci.yml/badge.svg)](https://github.com/AliHaider704/WasteAI/actions/workflows/ci.yml)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-wasteai.duckdns.org-1f6f50)](https://wasteai.duckdns.org/)
[![Python 3.12](https://img.shields.io/badge/python-3.12-3776ab)](https://www.python.org/downloads/release/python-3120/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688)](https://fastapi.tiangolo.com/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-CPU%20INT8-005ced)](https://onnxruntime.ai/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

WasteAI classifies a photo of an everyday waste item into one of 26 actionable bins, translates 660 fine-grained object descriptions into Modern Standard Arabic and English, flags hazardous materials safely, and explains every classification decision with an interactive reasoning graph.

**Live service:** [wasteai.duckdns.org](https://wasteai.duckdns.org/)

---

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hero-dark.png">
    <img src="docs/assets/hero-light.png" alt="WasteAI Desktop & Mobile 8K Showcase" width="100%">
  </picture>
</p>

## Interactive Walkthrough

<p align="center">
  <img src="docs/assets/demo-workflow.gif" alt="WasteAI end-to-end interactive walkthrough" width="100%" />
</p>

## Themes, Bilingual RTL/LTR & Responsive Views

| Four WCAG-Verified Themes (Light, Light HC, Dark, Dark HC) | Native Arabic RTL & English LTR (Desktop + Mobile) |
| --- | --- |
| <img src="docs/assets/themes-matrix-8k.png" alt="Four WasteAI accessible themes in 8K" width="100%" loading="lazy" /> | <img src="docs/assets/bilingual-responsive-8k.png" alt="Arabic RTL vs English LTR desktop and mobile 8K comparison" width="100%" loading="lazy" /> |

---

## System Architecture

```mermaid
flowchart LR
    U[Browser UI<br/>RTL Arabic & LTR English] -->|POST /api/v1/classify| API[FastAPI Server<br/>Nginx TLS + rate limits]
    API --> T1[Tier 1: DINOv3 ConvNeXt-Base@288 INT8<br/>98.74 MiB, p50 416 ms]
    T1 --> T2[Tier 2: Pre-Exit Visual kNN<br/>8,920 Iraqi/Medical Prototypes < 2.5 ms]
    T2 --> GATE{Tier 3: Stratified Conformal<br/>Safe Early Exit?}
    GATE -->|Clear benign 2-6% ~462 ms| RES[Localized Verdict, Hazard Rules<br/>Interactive SVG Diagram & 26/26 Info]
    GATE -->|Tier-4 ~94-98% of images| T4[Tier 4: Appellate Court<br/>SigLIP2 + MobileCLIP2 + DINOv3 ViT-Base INT8<br/>+ YOLOX-Nano ROI & Allowlist OCR + 7-Voice MetaStacker]
    T4 -->|Confident local fusion p50 ~2.26 s| RES
    T4 -->|Rare disagreement ~3.3-9.0% / 19.1% OOD| AZ[Tier 5: Azure AI Vision F0]
    AZ --> RES
```

## Key Capabilities

- **26 fine-grained categories:** 8 resin-coded plastics (`PET` through `Other`), paper, cardboard, laminated drink cartons, glass, steel/aluminum/other metals, food and yard organics, small and large e-waste, batteries, textiles, hazardous chemicals, medical waste, wood, construction debris, and general residual trash.
- **Honest confidence + hazard fail-safes:** Never hides disagreement. Any combined hazard signal `>= 0.35`, or any dissenting single-source hazard `>= 0.85`, overrides consensus cleanly to `uncertain` with disposal safety warnings.
- **Details-gated interactive reasoning graph:** Clicking the Details toggle reveals source timings and an interactive 3-column SVG diagram linking each model's raw visual sub-label through deduplicated rules to the final bin, with keyboard `Escape` support and full WCAG 2.2 AA contrast.
- **Universal "Useful Information" (`معلومات مفيدة`):** Pre-disposal checklist, common mistakes, cited facts (EPA/WHO/UNEP), post-bin recycling journey, and interactive decomposition timeline covering all 26 categories (plus plastic resin codes 1-7).
- **Zero-build accessible frontend:** Pure vanilla ES modules (`<= 150 KB raw` eager budget, lazy feature loading), zero tracking, full RTL/LTR switching, and dark/light themes.

---

## Measured Benchmarks & Engineering Trade-offs

Evaluated across five dHash-disjoint held-out benchmarks (`eval_b1_comparison.json`) plus live Oracle ARM64 HTTPS runs (`eval_gen2_live30.json`, `eval_phaseA_live30_ar.json`, `eval_gen2_final.json`), comparing Gen-2 (`v8`, `ea0f999`) directly against the immediate prior release Gen-1 (`v5c`, `f70ac42`):

| Benchmark | `v5c` Top-1 / Hazard / Exit | `v8` Top-1 / Hazard / Exit | Source JSON |
| --- | --- | --- | --- |
| Live `eval30` (30 photos) | `86.7%` / `100%` (`267 ms` `p50`) | `86.7%` / `100%` / `3.3%` (`2,222–2,261 ms` `p50`, `2,952–4,821 ms` `p95`, `3.3%` Azure) | `eval_phaseA_live30_ar.json`, `eval_gen2_live30.json`, `eval_wave4_30.json` |
| Offline `eval200` (200 photos) | `88.0%` / `100%` / `54.0%` | `87.5%` (`94.5%` Broad) / `100%` / `3.5%` (`0` exit leaks, `5.0%` Azure) | `eval_b1_comparison.json` |
| Offline `medical_ext` (343 photos) | `75.51%` / `96.67%` / `34.11%` | `78.13%` (`86.30%` Broad) / `97.50%` / `2.04%` (`0` exit leaks, `0.0%` Safe-OK) | `eval_b1_comparison.json` |
| Offline `iraqi_val` (223 photos) | `68.16%` / `88.24%` / `40.36%` | `79.37%` (`+11.21pp`) / `91.18%` / `6.28%` (`0` exit leaks, `2.94%` Safe-OK) | `eval_b1_comparison.json` |
| Unseen `holdout_v1` (346 photos) | `36.42%` / `57.85%` / `30.64%` (`7` leaks, `18.18%` Safe-OK) | `50.29%` (`+13.87pp`) / `80.17%` (`+22.32pp`) / `2.60%` (`2` leaks, `13.22%` Safe-OK) | `eval_b1_comparison.json` |
| Oracle `load_probe` (`--n 15`) & RSS | `0/15` `503`s | `p50=2.179 s`, `p95=2.347 s`, `0/15` `503`s, `1.66 GiB` RSS | `eval_gen2_final.json` |

**Why these trade-offs?**
1. **Safety-first Conformal Early Exit (`2.0–6.3%` exit rate):** Under strict `alpha_haz=0.008` + Pre-Exit Iraqi kNN gating, `v8` resolves clear benign items in `~441–462 ms` (`eval_phaseA_live30_ar.json`), while routing `~94–98%` of traffic through Tier-4 (`~2.22–2.26 s` live `p50` vs `267 ms` on `v5c`) to preserve `0` Early-Exit leaks across the 4 original benches (`796` images) and cut unseen `holdout_v1` exit leaks (`7 -> 2`) and hazard-as-safe-ok errors (`18.18% -> 13.22%`).
2. **Local-first cascade (`AZURE_CASCADE_ONLY=true`, `MODAL_FALLBACK_ENABLED=false`):** Tier-1 (`415.9 ms` `p50`, `arm64_gen2_student_p4_bench.json`) through Tier-4 (`234.6 ms` `p50` ViT, `arm64_gen2_vit_p6_bench.json`) resolve `80.9–96.7%` of evaluated images locally (`91.0–96.7%` across legacy benches + live `eval30`; `80.9%` on unseen `holdout_v1`, `eval_b1_comparison.json`) without Modal photo egress.
3. **Pure-NumPy 7-voice `MetaStacker` + `OOD_HAZARD_MIN=0.25`:** Context-gated log-probability fusion (`0.13 ms` CPU, `D-081`) + `preserve_vit_hazard()` guarantees that medical or hazardous detections never collapse into benign `"ok"` outputs.
4. **Budgeted vanilla frontend:** Avoiding frameworks keeps the initial eager load under `52 KB gzip` (`148,943 B` raw / `51,660 B` gzip, `scripts/check_budget.py`) and enforces strict lazy-chunk budgets in CI.

---

## Quick Start

### Option A: Local Python (fastest for development)

```bash
git clone https://github.com/AliHaider704/WasteAI.git
cd WasteAI
cp server/.env.example server/.env

# Backend (port 8100)
cd server && python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --port 8100
```

In a second terminal, launch the static frontend (append `?mock=1` if you haven't downloaded ONNX weights yet):

```bash
cd frontend && python3 -m http.server 8000
# Open http://localhost:8000/?mock=1
```

### Option B: Docker Compose (local demo stack)

Make sure `server/.env` exists (e.g. `cp server/.env.example server/.env`), then run:

```bash
docker compose up --build
# Frontend: http://localhost:8000  |  API: http://localhost:8100/api/v1/health
```

> Production runs bare Ubuntu 24.04 (`systemd` sandbox + Nginx TLS + Certbot) via [`deploy/install.sh`](deploy/install.sh). See [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md).

---

## Verification & CI Gates

All 10 automated checks run cleanly on every push in [`.github/workflows/ci.yml`](.github/workflows/ci.yml):

```bash
cd server && ruff check . && pytest -q && cd ..
python3 scripts/check_paths.py
bash scripts/check_lines.sh
python3 scripts/check_hygiene.py
python3 content/tools/check_content.py
python3 content/tools/check_tokens.py
python3 content/tools/check_ui_leaks.py
python3 content/tools/check_feature_data.py
python3 scripts/check_budget.py
bash scripts/check_features.sh
```

---

## API & Privacy

- **Frozen contract:** [`contract/openapi.yaml`](contract/openapi.yaml) under `/api/v1` (`GET /health`, `GET /categories`, `POST /classify`, `POST /feedback`, `POST /log`).
- **Privacy by design:** Images (`<= 2 MB`) are processed strictly in RAM and discarded immediately; SQLite caches only output JSON keyed by image SHA-256 (7-day TTL) with zero IPs logged. See [`SECURITY.md`](SECURITY.md).

## Documentation & Governance

- [`MODEL_CARD.md`](MODEL_CARD.md) — model weights, evaluation, hazard fail-safes, and honest limitations.
- [`CONTRIBUTING.md`](CONTRIBUTING.md) — local workflow, i18n rules, and CI checklist.
- [`CHANGELOG.md`](CHANGELOG.md) — versioned release notes (`v1.0.0`).
- [`SECURITY.md`](SECURITY.md) — vulnerability reporting policy and server hardening.
- [`CITATION.cff`](CITATION.cff) — structured citation metadata.

## Authors & Credits

Maintained by **Ali Hayder** ([`@AliHaider704`](https://github.com/AliHaider704)) and **Muhammad Najm**, Department of Artificial Intelligence, College of Science, Al-Kafeel University.

| Component | Upstream / Asset | License |
| --- | --- | --- |
| Primary vision encoder (`clip`) | `onnx-community/siglip2-large-patch16-256-ONNX` (INT8) | Apache-2.0 |
| Secondary vision encoder (`local_onnx`) | `AX1Y2JP/MobileCLIP2-S3-ONNX` (FP32 ONNX) | Apple AMLR (non-commercial research) |
| Distilled Tier-1 & Tier-4 specialists | `DINOv3 ConvNeXt-Base@288` & `ViT-Base@224` INT8 (distilled from `C-RADIOv4-SO400M` + `SigLIP2`) | Meta DINOv3 License & NVIDIA Open Model License |
| Object cropper & local OCR (`wave4`) | `YOLOX-Nano` + `PP-OCRv4/v5` ONNX (`det`/`rec`) | Apache-2.0 |
| Optional cascade fallback | Azure AI Vision F0 (`uaenorth`) | Service terms |
| Fonts | IBM Plex Sans, IBM Plex Sans Arabic, Newsreader, Noto Naskh Arabic | SIL OFL 1.1 |
| UI & category icons | IBM Carbon Icons `32x32` (v11.93.0) & custom WasteAI SVG pictograms | Apache-2.0 / MIT |

Licensed under the [MIT License](LICENSE).
