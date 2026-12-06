# Contributing to SMILE MSI

- **Env:** `.venv/bin/python` (do not use `uv run`). Install with `uv pip install -e '.[gui,dev]'`.
- **Tests:** `make test` (fast engine), `pytest tests/test_repo_invariants.py` (architecture lints), `QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest tests/test_<area>.py` (targeted GUI).
- **Invariants:** Enforced automatically by `tests/test_repo_invariants.py` (GUI-free engine, lazy heavy deps, canonical `icons.SPEC`, `constants.DEFAULT_TOL_PPM`, valid `registry.REGISTRY`).
- **Scope:** Keep diffs minimal; do not reformat untouched code.
