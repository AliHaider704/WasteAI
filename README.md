<!-- File: README.md -->
# WasteAI — Intelligent Waste Sorting Assistant

Arabic: نظام فصل النفايات باستخدام الذكاء الاصطناعي (D-029, proposed).

**Live site:** https://wasteai.duckdns.org/

WasteAI is a web app that tells you how to dispose of an item. Upload a photo and it returns a waste category and disposal instructions. Arabic (RTL) and English, light and dark themes, works on phones, tablets and desktops.

> **Status:** under active development.
> Built as coursework in the Department of Artificial Intelligence, College of Science, Alkafeel University.

> **This is a guidance tool, not a legal authority.** Hazardous and medical waste always carry a "check your local authorities" note.

---

## Overview

Most people aren't sure which bin an item goes in, and wrong guesses end up contaminating recycling. WasteAI uses computer vision to sort items into 26 categories (plastics by resin code, paper, glass, metals, organic, e-waste, batteries, textiles, hazardous, medical and more), grouped into the broad families recyclable, organic, hazardous, general and e-waste, and shows disposal instructions for each.

Features:

* Classify an item from a photo: camera capture or upload (drag and drop supported).
* A reference section (Browse) covering the categories, disposal rules and recycling symbols, with search and group filters.
* Honest confidence: High / Medium / Not sure, with two alternatives when unsure.
* "Why?" panel showing the labels from each source, in the user's language.
* "This is wrong?" feedback with a full category picker.
* Arabic and English interface, 100% in each language (resin codes and file formats such as PET, HDPE, JPEG are the only Latin tokens inside Arabic text).
* Optional calm sound cues, WCAG AA contrast, keyboard navigation, reduced-motion support.
* Private: photos are never stored; buffers are deleted right after analysis.

## How it works

```
Browser -> Nginx (HTTPS) -> FastAPI -> local ONNX model + Azure AI Vision (+ optional ReciclAPI)
                                    -> rule-based mapper -> aggregator -> localized result
```

No generative AI is required for classification. Two independent local ONNX zero-shot vision engines run in parallel (`SigLIP2-Large-256` INT8 at `0.55` + `CLIP-ViT-Large-14` quantized at `0.45`) over 26 curated waste categories, achieving fast, private on-server inference. Optional cloud sources (Azure AI Vision, ReciclAPI, Gemini tiebreaker) are **off by default**. See `docs/ARCHITECTURE.md`.

## Accuracy

Measured on our own field test of real photos. No marketing claims.

| Metric | Result |
| --- | --- |
| Photos tested | TBD (field test not run yet) |
| Top-1 accuracy | TBD |
| "Not sure" rate | TBD |
| Hazard categories recall | TBD |

Full report: `docs/FIELD_TEST_REPORT.md`. Weak spot: plastic resin types cannot be seen reliably, so the default is "Plastic (type unknown)".

## Authors

Ali Hayder and Muhammad Najm, Department of Artificial Intelligence, College of Science, Alkafeel University.

---

## Tech Stack

| Layer | Technology |
| --- | --- |
| Frontend | Vanilla ES modules, CSS custom properties, no build step |
| Backend | Python 3.12, FastAPI, uvicorn (1 worker) |
| Database | SQLite (cache, quota, feedback) |
| ML | ONNX Runtime (CPU) Dual-Giant zero-shot ensemble (`SigLIP2-Large-256` + `CLIP-ViT-Large-14`), Pillow |
| Server | Ubuntu 24.04, Nginx, systemd, Certbot (no Docker, Redis or Node) |

---

## Getting Started

### Prerequisites

* Python 3.12
* Git
* A modern browser (the camera needs HTTPS or `localhost`)

### Setup

1. Clone the repository:

```bash
   git clone https://github.com/AliHaider704/WasteAI.git
   cd WasteAI
```

2. Copy the example environment file:

```bash
   cp server/.env.example server/.env
```

3. Fill in `server/.env` (secrets stay here only, it is git-ignored):

```env
   CLIP_ENABLED=true
   CLIP_MODEL_PATH=/home/ubuntu/waste_ai/models/siglip2_large/vision_model_int8.onnx
   CLIP2_ENABLED=true
   CLIP2_MODEL_PATH=/home/ubuntu/waste_ai/models/clip_large/vision_model_quantized.onnx
   AZURE_VISION_ENDPOINT=
   AZURE_VISION_KEY=
   RECICLAPI_KEY=
   LOG_LEVEL=INFO
   LLM_TIEBREAKER_ENABLED=false
```

   Azure and ReciclAPI are disabled when their values are empty.

### Run locally

1. Install dependencies and start the server:

```bash
   cd server && python3 -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   uvicorn app.main:app --port 8100
```

2. In a second terminal, start the frontend (no build step):

```bash
   cd frontend
   python3 -m http.server 8000
```

3. Open http://localhost:8000. Until the server runs, add `?mock=1` to use the data in `frontend/mock/` (scenarios: `?scenario=uncertain|hazard|rate_limited|image_too_large|all_sources_failed`).

### Checks

```bash
cd server && pytest -q && ruff check . && cd ..
bash scripts/check_lines.sh               # every file under 500 lines
python3 scripts/check_paths.py            # line 1 names the file's own path
python3 content/tools/check_content.py    # ar/en parity, allow-list, label coverage
python3 content/tools/check_tokens.py     # CSS tokens, contrast, font licences
bash scripts/parity_check.sh              # local versus server parity (read-only)
```

### Deployment

One idempotent script for an Ubuntu 24.04 server: `bash deploy/install.sh --domain <DOMAIN> --email <EMAIL>`. Flags: `--status`, `--rollback`, `--fix-owner`, `--stop-containers`. Run it again after every `git pull`. Details: `docs/DEPLOYMENT.md`.

### API

Base path `/api/v1` (frozen contract in `contract/openapi.yaml`): `GET /health`, `GET /categories?lang=ar|en`, `POST /classify?lang=ar|en` (multipart field `image`, up to 2 MB), `POST /feedback`, `POST /log`. Rate limits apply (429 with `Retry-After`).

### Project structure

```
server/    FastAPI service, sources, mapper, aggregator, tests
frontend/  Vanilla ES modules, CSS tokens, i18n, mock data
content/   Disposal guidance (ar, en) and check tools
contract/  Frozen API contract (OpenAPI, categories, errors)
deploy/    Installer and templates
scripts/   Check scripts, field test, parity check
docs/      Architecture, decisions, deployment, field test
sessions/  Phase and session history files
```

## Privacy

Images are processed in memory and discarded. Only the result JSON is cached (7 days, keyed by image hash). Feedback stores the request ID and the chosen category. Server logs hold no IP address, no request body and no image. No accounts, no tracking.

## Roadmap

- [x] Project structure and backend API setup
- [x] ML image classification integration (100% local Dual-Giant ONNX ensemble `SigLIP2-Large-256` + `CLIP-ViT-Large-14` live on Oracle ARM64)
- [ ] User dashboard and search history (not planned for v1: no accounts)
- [ ] Admin panel for content management
- [ ] Mobile layout and PWA support (mobile layout done in the CSS, PWA only after a real-phone camera test)
- [x] Multi-language support (Arabic and English)

## Contributing

See `CONTRIBUTING.md`. Rules: files under 500 lines, free and open-source dependencies only, all UI text in i18n files, RTL-safe CSS, English for code, comments, commits and logs.

## License

Not added yet. The proposal is MIT (D-016, status proposed). All legacy baseline models were removed and replaced by Apache-2.0 / MIT local ONNX models (`SigLIP2-Large-256` and `CLIP-ViT-Large-14`). The `LICENSE` file is added once the owner closes D-016.

## Credits

| Item | Source | License |
| --- | --- | --- |
| Primary local engine | `onnx-community/siglip2-large-patch16-256-ONNX` INT8 | Apache-2.0 |
| Secondary local engine | `Xenova/clip-vit-large-patch14` quantized ONNX | MIT |
| Optional cloud vision | Azure AI Vision, free tier F0 (disabled by default) | Service terms |
| Fonts | IBM Plex Sans, IBM Plex Sans Arabic, Newsreader, Noto Naskh Arabic (`frontend/assets/fonts/`, each with its `OFL.txt`) | SIL Open Font License 1.1 |
| Interface icons | Lucide (`frontend/assets/icons.svg`) | ISC |
| Category pictograms | Drawn for this project (`frontend/assets/category-icons.svg`) | Project license, once chosen |

Arabic guidance, labels and interface strings were written by Claude and have not had a native-reader review yet. The hazard and medical text is the first to review.
