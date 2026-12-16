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
    T1 --> T2[Tier 2: Visual kNN<br/>8,920 Iraqi/Medical Prototypes < 2.5 ms]
    T2 --> T4[Tier 4: Full-Ensemble Appellate Court<br/>SigLIP2 + MobileCLIP2 + DINOv3 ViT-Base INT8<br/>+ YOLOX-Nano ROI & Allowlist OCR + 7-Voice MetaStacker]
    T4 -->|Confident local fusion p50 ~2.3 s| RES[Localized Verdict, Hazard Rules<br/>Interactive SVG Diagram & 26/26 Info]
    T4 -->|Uncertain/disagree ~16–26%| AZ[Tier 5: Azure AI Vision F0]
    AZ --> RES
```

## Key Capabilities

- **26 fine-grained categories:** 8 resin-coded plastics (`PET` through `Other`), paper, cardboard, laminated drink cartons, glass, steel/aluminum/other metals, food and yard organics, small and large e-waste, batteries, textiles, hazardous chemicals, medical waste, wood, construction debris, and general residual trash.
- **Honest confidence + hazard fail-safes (`v10`):** Never hides disagreement. Multi-source hazard veto (`HAZ_PEAK_VETO=0.15` or summed `HAZ_SUM_VETO=0.20` across student/CLIP/SigLIP2/ViT/kNN/OCR), container OCR-only bleach/disinfectant checks, and disagreement temperature calibration (`DISAGREE_TEMPERATURE=1.15`) ensure hazardous/medical items do not pass silently as safe. Dead Conformal Early Exit (`0.72%–1.46%` fire rate) was removed in favor of full-ensemble execution (`~2.3 s p50`, `~3.85 s p95` on ARM64).
- **Details-gated interactive reasoning graph:** Clicking the Details toggle reveals source timings and an interactive 3-column SVG diagram linking each model's raw visual sub-label through deduplicated rules to the final bin, with keyboard `Escape` support and full WCAG 2.2 AA contrast.
- **Universal "Useful Information" (`معلومات مفيدة`):** Pre-disposal checklist, common mistakes, cited facts (EPA/WHO/UNEP), post-bin recycling journey, and interactive decomposition timeline covering all 26 categories (plus plastic resin codes 1-7).
- **Zero-build accessible frontend:** Pure vanilla ES modules (`<= 150 KB raw` eager budget, lazy feature loading), zero tracking, full RTL/LTR switching, and dark/light themes.

---

## Headline Benchmarks (Uncontaminated `holdout_v2` & Live Production)

Headline accuracy, safety, and calibration come strictly from the uncontaminated, pre-eval audited, cryptographically frozen **`holdout_v2` (`417` images: `137` hazard across all 5 classes + `280` benign across 15 classes, SHA-256 `b6af60b5...`)** (`eval_v10_holdout_v2.json`) and uncached live Oracle ARM64 HTTPS runs against `https://wasteai.duckdns.org` (`eval_v10_live100.json`, `eval_v10_live30.json`):

| Headline Benchmark | **`v10` Production (`37fe55d` live)** | Notes / Status |
| --- | --- | --- |
| **Frozen uncontaminated `holdout_v2` (`417`)** | **`56.35%` Top-1 (`64.99%` Broad) / `100.0%` Haz Recall (`137/137`) / `0.00%` Haz-Safe / `17.14%` Benign-as-Haz (`48/280`) / `0.0693` ECE** | `haz_as_safe <= 2%` & `ECE <= 0.08` MET; **`benign_as_hazard <= 5%` MISSED** (`25.90%` uncertain, `17.75%` conf-wrong) |
| **`val_conformal` (`1,931` clean tuning split)** | **`74.31%` Top-1 (`82.24%` Broad) / `99.42%` Haz Recall / `0.38%` Haz-Safe / `8.58%` Benign-as-Haz / `0.0472` ECE** | `13.21%` uncertain (`1.35%` historical early-exit) |
| **Live Oracle `live100` (`100` items EN, `37fe55d`)** | **`75.00%` Top-1 (`80.00%` Broad) / `100%` Haz Recall (`30/30`) / `0.0%` Haz-Safe / `11.43%` Benign-as-Haz (`8/70`) / `0.0602` ECE** | Real ARM64 latency: **`p50=2,312 ms`, `p95=3,852 ms`**, `18.0%` Azure, `16.0%` uncertain, `9.0%` conf-wrong |
| **Oracle Stability & RSS (`37fe55d`)** | **`1.78 GiB` RSS (`1.80 GiB` peak `<= 1.85 GiB`), `0/15 503`s (`load_probe`), `0` errors** | `8,249 MB` host RAM free (`12 GB` ARM64), `systemd-analyze 1.8 OK` |

> **Contaminated / Historical Benchmarks (Not Headline):** Earlier `holdout_v1` (`v1.1-audited`, `343` images: `v9` `70.55%` Top-1 / `7.75%` Haz-Safe vs `v10` `68.80%` Top-1 / `0.78%` Haz-Safe / `0.0713` ECE) is **contaminated/historical** because its failure cases directly informed the `v10` international bleach OCR vocabulary and veto weights. Unaudited historical splits (`eval_manifest_30` live `86.67%` Top-1 / `0.0%` Haz-Safe, `eval200` `85.0%`, `medical_ext` `75.22%`, `iraqi_val` `77.58%`) and exploratory unshipped `v11` veto-threshold sweeps on `val_conformal` (1-tier `9.29%` Benign-as-Haz / `58.27%` Top-1; 2-tier `7.50%` Benign-as-Haz / `51.32%` Top-1 / `80.29%` Haz Recall — halted without deploying per the `<= 5%` gate) are recorded for audit continuity only.

**Why these trade-offs?**
1. **Zero-miss hazard safety vs false alarms (`0.00%` Haz-Safe vs `17.14%` Benign-as-Haz on `holdout_v2`):** Aggressive low hazard vetoes (`HAZ_PEAK_VETO=0.15`, `HAZ_SUM_VETO=0.20`), `OOD_HAZARD_MIN=0.25`, and `DISAGREE_TEMPERATURE=1.15` hold `hazard_as_safe` at `0.00%` on unseen `holdout_v2` and `live100`, at the honest cost of `17.14%` false hazard warnings on benign items (`11.43%` on `live100`) and `56.35%` strict Top-1 on harder unseen images. Raising veto thresholds alone on `val_conformal` did not clear the `<= 5%` `benign_as_hazard` gate on `holdout_v2` without hurting hazard recall or calibration, so `oracle-server` stays untouched on `37fe55d` (`v10`) while future improvements focus on domain-diverse training data rather than threshold tuning.
2. **Honest full-ensemble ARM64 latency (`2.31 s p50`, `3.85 s p95`):** Because Conformal Early Exit triggered on only `0.72%` of `holdout_v2` (`1.35%` `val_conformal`, `1.46%` `holdout_v1.1`), the dead early-exit branch was removed on `main` (`conformal.py` deleted). Nearly all requests run the 6-ONNX + kNN + MetaStacker ensemble sequentially on 2 ARM64 CPU cores (`AZURE_CASCADE_ONLY=true`, `MODAL_FALLBACK_ENABLED=false`, `$0/mo`).
3. **Budgeted vanilla frontend:** Zero-framework vanilla ES modules stay under `52 KB gzip` eager budget (`scripts/check_budget.py`) with strict CI hygiene, RTL/LTR Bidi isolation, and WCAG contrast verification.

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
