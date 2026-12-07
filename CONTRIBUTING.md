<!-- File: CONTRIBUTING.md -->
# Contributing to WasteAI

Thank you for helping improve WasteAI. The codebase is organized to stay small, fast, bilingual (Arabic RTL and English LTR), and easy to audit.

## Local Development Setup

```bash
git clone https://github.com/AliHaider704/WasteAI.git
cd WasteAI
cp server/.env.example server/.env
cd server && python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q
```

You can start the frontend with zero Node build steps:

```bash
cd frontend && python3 -m http.server 8000
```

Add `?mock=1` in the browser to preview all UI states without local ONNX weights.

## Repository Conventions

1. **Line limit (`<= 500` lines):** Keep every source, doc, test, CSS, and JSON file at or below 500 lines (`bash scripts/check_lines.sh`).
2. **File path header:** Files under `server/`, `deploy/`, and `scripts/` must declare their own relative path on line 1 (`python3 scripts/check_paths.py`).
3. **Hygiene:** Never commit `.env`, `.db` files, API keys, or personal emails in code/config files (`python3 scripts/check_hygiene.py`).
4. **Bilingual parity & RTL safety:**
   - All visible UI text belongs in `frontend/i18n/` (`ar` and `en` keys in strict sync).
   - Arabic UI copy uses Modern Standard Arabic (`الفصحى`) and wraps Latin identifiers (like `<bdi dir="ltr">PET</bdi>`) cleanly.
   - Use CSS logical properties (`margin-inline`, `border-block-start`, `text-align: start`) and verified theme tokens only.
5. **Size budget & feature guards:** Keep eager JS/CSS within `52,150 B gzip` and each lazy feature within `12,288 B gzip` (`python3 scripts/check_budget.py` and `bash scripts/check_features.sh`).

## Running All 10 CI Checks Before a PR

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

## Pull Request Process

- Keep commits focused and describe *why* the change matters.
- Include test coverage for backend rule or scoring changes.
- Verify both Arabic (`dir="rtl"`) and English (`dir="ltr"`) views when changing UI components.
