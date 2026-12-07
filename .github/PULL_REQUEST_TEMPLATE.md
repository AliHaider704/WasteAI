<!-- File: .github/PULL_REQUEST_TEMPLATE.md -->
## Summary

<!-- Explain what this change does and why. -->

## Checklist

- [ ] `cd server && ruff check . && pytest -q` passes locally
- [ ] All tracked text files stay `<= 500` lines (`bash scripts/check_lines.sh`)
- [ ] Path headers match (`python3 scripts/check_paths.py`) and hygiene check is clean (`python3 scripts/check_hygiene.py`)
- [ ] Arabic (`dir="rtl"`) and English (`dir="ltr"`) keys, contrast, and UI checks pass (`content/tools/check_content.py`, `check_tokens.py`, `check_ui_leaks.py`, `check_feature_data.py`, `scripts/check_budget.py`, `scripts/check_features.sh`)
