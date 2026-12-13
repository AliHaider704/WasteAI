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
    API --> L1[SigLIP2-Large-256 INT8<br/>weight: 0.45]
    API --> L2[MobileCLIP2-S3 FP32<br/>weight: 0.45]
    L1 & L2 --> SUB[660 Bilingual Sub-Labels<br/>float16 .npz match < 2 ms]
    L1 & L2 --> GATE{Consensus<br/>OK?}
    GATE -->|Full or safe partial match| AGG[Weighted Aggregator &<br/>Extreme Hazard Fail-Safe >= 0.85]
    GATE -->|Uncertain / Disagreement| AZ[Azure AI Vision Cascade<br/>weight: 0.55]
    AZ --> AGG
    AGG --> RES[Localized Verdict, Hazard Rules<br/>Interactive SVG Diagram & 26/26 Info]
```

## Key Capabilities

- **26 fine-grained categories:** 8 resin-coded plastics (`PET` through `Other`), paper, cardboard, laminated drink cartons, glass, steel/aluminum/other metals, food and yard organics, small and large e-waste, batteries, textiles, hazardous chemicals, medical waste, wood, construction debris, and general residual trash.
- **Honest confidence + hazard fail-safes:** Never hides disagreement. Any combined hazard signal `>= 0.35`, or any dissenting single-source hazard `>= 0.85`, overrides consensus cleanly to `uncertain` with disposal safety warnings.
- **Details-gated interactive reasoning graph:** Clicking the Details toggle reveals source timings and an interactive 3-column SVG diagram linking each model's raw visual sub-label through deduplicated rules to the final bin, with keyboard `Escape` support and full WCAG 2.2 AA contrast.
- **Universal "Useful Information" (`معلومات مفيدة`):** Pre-disposal checklist, common mistakes, cited facts (EPA/WHO/UNEP), post-bin recycling journey, and interactive decomposition timeline covering all 26 categories (plus plastic resin codes 1-7).
- **Zero-build accessible frontend:** Pure vanilla ES modules (`<= 150 KB raw` eager budget, lazy feature loading), zero tracking, full RTL/LTR switching, and dark/light themes.

---

## Measured Benchmarks & Engineering Trade-offs

Evaluated on **30 held-out Kaggle test images** across 10 classes (3 per class, real uncached Oracle ARM64 CPU runs; full details in [`MODEL_CARD.md`](MODEL_CARD.md)):

| Metric | Measured Result |
| --- | --- |
| Strict Top-1 accuracy (30 photos) | `76.7%` (`23 / 30`) |
| Broad material-group accuracy | `80.0%` (`24 / 30`) |
| Broad accuracy on 9 non-`trash` classes | `88.9%` |
| Cloud API quota saved via local cascade | `70.0%` (`9 / 30` Azure calls) |
| Local Dual-Giant CPU latency | `~1.8 - 2.1 s` |
| Automated test suite & CI gates | `166` `pytest` tests + `10 / 10` CI checks passing |

**Why these trade-offs?**
1. **Dual-Giant ONNX over generative VLMs:** Quantized `SigLIP2-Large` + `MobileCLIP2-S3` answer in ~1.36s on a 2-OCPU ARM64 CPU; a benchmarked `Qwen2.5-VL-3B` local prototype timed out at 29-60s per image.
2. **Local-first cascade (`AZURE_CASCADE_ONLY=true`):** Local encoders resolve ~70% of clear frames free of cloud cost while `Azure AI Vision` acts as a `0.55`-weighted referee strictly on ambiguous items.
3. **2-of-3 consensus + extreme hazard guard (`aggregator.py`):** Prevents a single confused encoder from forcing "Not sure" when the other two sources agree (`maj_score >= 0.65`), while blocking minority hijacks and single-source extreme hazards (`>= 0.85`).
4. **Budgeted vanilla frontend:** Avoiding frameworks keeps the initial eager load under `50 KB gzip` and enforces `< 12.3 KB gzip` per lazy feature module in CI.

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
| Primary vision encoder | `onnx-community/siglip2-large-patch16-256-ONNX` (INT8) | Apache-2.0 |
| Secondary vision encoder | `AX1Y2JP/MobileCLIP2-S3-ONNX` (FP32 ONNX) | Apple AMLR (non-commercial research) |
| Optional cascade fallback | Azure AI Vision F0 (`uaenorth`) | Service terms |
| Fonts | IBM Plex Sans, IBM Plex Sans Arabic, Newsreader, Noto Naskh Arabic | SIL OFL 1.1 |
| UI & category icons | Lucide & custom WasteAI SVG pictograms | ISC / MIT |

Licensed under the [MIT License](LICENSE).
