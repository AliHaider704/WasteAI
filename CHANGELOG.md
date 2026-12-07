<!-- File: CHANGELOG.md -->
# Changelog

All notable changes to this project are documented in this file.

## [1.0.0] - 2026-12-07

### Added
- Dual-Giant zero-shot ONNX local ensemble (`SigLIP2-Large-256` INT8 + `CLIP-ViT-Large-14` quantized) across 26 waste categories.
- Local-first Azure AI Vision cascade (`AZURE_CASCADE_ONLY=true`) saving ~70% cloud calls on agreed frames while reserving Azure as tiebreaker referee.
- 650 bilingual MSA Arabic and English sub-labels stored in float16 `.npz` matrices (`< 2 ms` embedding match).
- Details-gated interactive 3-column SVG reasoning diagram (`evidence.js`) with deduplicated rule hubs, clickable path highlighting, `role="status"` live updates, `Escape` reset, and WCAG 2.2 AA contrast/focus rings.
- Universal 26/26 category coverage across all 5 "Useful Information" modules (`checklist`, `mistakes`, `facts`, `journey`, `time-machine`).
- Standardized repository docs and governance (`LICENSE` MIT, `MODEL_CARD.md`, `SECURITY.md`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `CITATION.cff`, `.github/ISSUE_TEMPLATE/`, `.github/PULL_REQUEST_TEMPLATE.md`, `dependabot.yml`, `Dockerfile`, `docker-compose.yml`).

### Fixed
- 3-source weighted majority guard (`maj_score >= 0.65`) and `minority_hijack` prevention in `aggregator.py`.
- Single-source extreme hazard fail-safe (`SINGLE_HAZARD_MIN = 0.85`) and `safe_agreement` gate.
- Filtered out `< 5%` noise branches from diagram reasons in `orchestrator.py`.
- Rebalanced production fusion weights (`W_CLIP=0.45`, `W_LOCAL=0.45`, `W_AZURE=0.55`, `CLIP_TEMP=120.0`) and expanded 21 food/bakery rules in `organic.json`.

### Security & Verification
- Verified on Oracle Cloud ARM64 Ubuntu 24.04 with TLS, `fail2ban`, 19-flag `systemd` sandbox, `0` console/network errors in live browser QA, and all 10 GitHub Actions CI gates passing (`166` tests, `ruff` clean).
