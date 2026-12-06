# SMILE MSI — Domain & Architecture Judgment Guide

Executable invariants (`tests/test_repo_invariants.py`) enforce engine/GUI isolation, lazy optional deps, icon vocabulary, `DEFAULT_TOL_PPM` single-source, and registry schema. Only irreducible judgment calls live here:

1. **Mass tolerance semantics (`smile_msi/constants.py`):** `DEFAULT_TOL_PPM` (50 ppm) prevents peak splitting across pixels for spatial images; `QUANT_TOL_PPM` (10 ppm) avoids interferents in calibration; `CONSENSUS_TOL_PPM` (20 ppm) is the minimum window for pooled cohort consensus features. Never collapse these into one constant.
2. **Scientific rigor over silent fallbacks:** Never silently substitute a weaker statistical test or clamp out-of-range calibration values. Preserve deterministic/reproducible defaults for exports and figures (non-deterministic fast modes must be opt-in).
3. **Pixel & mask conventions:** 2D spatial masks use row-major `(height, width)` matching `MSIDataset.shape` and `pyqtgraph`'s `imageAxisOrder="row-major"`. Morphological ROI derivations (`spatial.py`) operate on boolean 2D masks, clip to tissue boundaries when provided, and validate degenerate parameters (`inner >= outer`) explicitly without crashing.
4. **GUI navigation & theme:** Navigate tabs via `MainWindow.reveal_view(label)` (never raw tab indices). Tissue canvases stay dark (`ION_CANVAS_BG`) in both light and dark modes; all other chrome derives from `palette(...)` tokens in `smile_msi/gui/common.py`.
5. **Test discipline:** Use `.venv/bin/python -m pytest` (not `uv run`). Run `tests/test_repo_invariants.py` + targeted engine tests; never run all GUI tests in one process (Qt memory growth).
