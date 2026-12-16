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
    GATE -->|Clear benign ~1.5% ~441 ms| RES[Localized Verdict, Hazard Rules<br/>Interactive SVG Diagram & 26/26 Info]
    GATE -->|Tier-4 ~98.5% of images| T4[Tier 4: Appellate Court<br/>SigLIP2 + MobileCLIP2 + DINOv3 ViT-Base INT8<br/>+ YOLOX-Nano ROI & Allowlist OCR + 7-Voice MetaStacker]
    T4 -->|Confident local fusion p50 ~2.3 s| RES
    T4 -->|Uncertain/disagree ~3.3-18.7%| AZ[Tier 5: Azure AI Vision F0]
    AZ --> RES
```

## Key Capabilities

- **26 fine-grained categories:** 8 resin-coded plastics (`PET` through `Other`), paper, cardboard, laminated drink cartons, glass, steel/aluminum/other metals, food and yard organics, small and large e-waste, batteries, textiles, hazardous chemicals, medical waste, wood, construction debris, and general residual trash.
- **Honest confidence + hazard fail-safes (`v10`):** Never hides disagreement. Multi-source hazard veto (`HAZ_PEAK_VETO=0.15` or summed `HAZ_SUM_VETO=0.20` across student/CLIP/SigLIP2/ViT/kNN/OCR), container OCR-only bleach/disinfectant checks, disagreement temperature calibration (`DISAGREE_TEMPERATURE=1.15`), and Early-Exit hazard blocking ensure hazardous/medical items do not pass silently as safe.
- **Details-gated interactive reasoning graph:** Clicking the Details toggle reveals source timings and an interactive 3-column SVG diagram linking each model's raw visual sub-label through deduplicated rules to the final bin, with keyboard `Escape` support and full WCAG 2.2 AA contrast.
- **Universal "Useful Information" (`معلومات مفيدة`):** Pre-disposal checklist, common mistakes, cited facts (EPA/WHO/UNEP), post-bin recycling journey, and interactive decomposition timeline covering all 26 categories (plus plastic resin codes 1-7).
- **Zero-build accessible frontend:** Pure vanilla ES modules (`<= 150 KB raw` eager budget, lazy feature loading), zero tracking, full RTL/LTR switching, and dark/light themes.

---

## Headline Benchmarks (Cleaned Frozen Holdout & Live Production)

Headline accuracy, safety, and calibration come strictly from the cryptographically frozen, manually audited unseen **`holdout_v1` (`v1.1-audited`, `343` images, SHA-256 `68c28336...`)** (`eval_holdout_v1_1_baseline.json` vs `eval_v10_holdout.json`) and uncached live Oracle ARM64 HTTPS runs against `https://wasteai.duckdns.org` (`eval_v10_live100.json`, `eval_v10_live30.json`):

| Headline Benchmark | `v9` Baseline (`cff4767`) | **`v10` Production (`bc94491`)** | Target / Status |
| --- | --- | --- | --- |
| **Frozen `holdout_v1` (`v1.1-audited`, `343`)** | `70.55%` Top-1 / `7.75%` Haz-Safe (`10/129`) / `2` Exit leaks / `0.0739` ECE | **`68.80%` Top-1 (`76.09%` Broad) / `99.22%` Haz Recall / `0.78%` Haz-Safe (`1/129`) / `0` Exit leaks / `0.0713` ECE** | `haz_as_safe <= 2%` & `ECE <= 0.08` MET (`18.66%` uncertain, `12.54%` conf-wrong, `80.77%` medical) |
| **Live Oracle `live100` (`100` items EN)** | — | **`75.00%` Top-1 (`80.00%` Broad) / `100%` Haz Recall (`30/30`) / `0.0%` Haz-Safe / `0.0602` ECE** | `p50=2,312 ms`, `p95=3,852 ms`, `18.0%` Azure, `16.0%` uncertain |
| **Live Oracle `eval30` (`30` items AR)** | `86.67%` (`v9` live30) | **`86.67%` Top-1 (`100%` Broad) / `100%` Haz Recall (`3/3`) / `0.0%` Haz-Safe** | `0.1127` ECE (`N=30` sample), `p50=2,290 ms`, `p95=3,024 ms`, `3.33%` Azure |
| **Oracle Stability & RSS (`bc94491`)** | `1.56–1.75 GiB` | **`1.78 GiB` RSS (`1.80 GiB` peak `<= 1.85 GiB`), `0/15 503`s (`load_probe`), `0` errors** | `8,249 MB` host RAM free (`12 GB` ARM64), `systemd-analyze 1.8 OK` |

> **Secondary Historical Benchmarks:** Earlier non-holdout / domain-specific sets (`eval_v10_holdout.json`: `eval200` `85.0%` Top-1 / `0.0%` Haz-Safe, `medical_ext` `75.22%` Top-1 / `99.17%` Haz / `0.83%` Haz-Safe / `0.0525` ECE, `iraqi_val` `77.58%` Top-1 / `91.18%` Haz / `2.94%` Haz-Safe, and `eval_manifest_30` offline `83.33%` Top-1 / `0.0%` Haz-Safe) and `v5c`/`v8` comparisons (`eval_b1_comparison.json`) are retained for historical ablation continuity only and are **not** headline metrics.

**Why these trade-offs?**
1. **Hazard veto & calibration (`7.75% -> 0.78%` Haz-Safe on `holdout_v1`):** `hazard_veto_signal` (`HAZ_PEAK_VETO=0.15`, `HAZ_SUM_VETO=0.20`), Early-Exit hazard guards (`stu_haz_sum >= 0.04`), container OCR-only hazard scanning, and `DISAGREE_TEMPERATURE=1.15` cut `holdout_v1` hazard-as-safe misses `10x` (`10 -> 1`), eliminated exit leaks (`2 -> 0`), and dropped `confident_wrong` (`16.33% -> 12.54%`) while intentionally trading `-1.75 pp` `strict_top1` (`70.55% -> 68.80%`) and rising `uncertain_rate` (`13.12% -> 18.66%`).
2. **Local-first cascade (`AZURE_CASCADE_ONLY=true`, `MODAL_FALLBACK_ENABLED=false`):** Runs 6 ONNX models sequentially on 2 ARM64 CPU cores (`~2.29–2.31 s` live `p50`), resolving `81.3%–96.7%` locally without photo egress or Modal spend (`$0/mo`).
3. **Budgeted vanilla frontend:** Zero-framework vanilla ES modules stay under `52 KB gzip` eager budget (`scripts/check_budget.py`) with strict CI hygiene and contrast verification.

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
