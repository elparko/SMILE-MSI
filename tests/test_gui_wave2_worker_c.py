"""Regression tests for Wave 2 Worker C GUI responsiveness speedups:
- cohortview.py: off-thread _cembed_cluster_labels, deterministic=False toggle,
  fast _region_peaks_from_targets
- exportdialog.py: off-thread + parallel _export_gallery with style preset & PDF/SVG support
- gallery.py: deduplicated group-label rebuilds in _refresh_gallery
- comapdialog.py: active tol_ppm forwarding (no redundant full-slide re-extraction)
- analysis.py: extract=False when saving co-localized feature lists
"""
from __future__ import annotations

import os
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6 import QtWidgets  # noqa: E402

from smile_msi import cohort, comap, export, multivariate, registry, spatial  # noqa: E402
from smile_msi.constants import DEFAULT_TOL_PPM  # noqa: E402
from smile_msi.msi import MSIDataset  # noqa: E402
from smile_msi.gui import comapdialog as cd  # noqa: E402
from smile_msi.gui import exportdialog as ed  # noqa: E402
from smile_msi.gui import main as M  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _tiny_ds():
    W = H = 6
    coords = np.array([[x, y] for y in range(H) for x in range(W)], dtype=int)
    mzs = [np.array([100.0, 200.0, 300.0]) for _ in range(coords.shape[0])]
    inten = [np.array([1.0 + x, 1.0 + y, 2.0 + x + y], dtype=float) for x, y in coords]
    return MSIDataset.from_arrays(coords, mzs, inten)


def _fake_emb(n=40):
    rng = np.random.default_rng(42)
    coords = rng.normal(size=(n, 2))
    side = 8
    rows = np.arange(n) // side
    cols = np.arange(n) % side
    return SimpleNamespace(
        coords=coords,
        sample_names=["S1"],
        sample_id=np.zeros(n, dtype=int),
        group=["A"] * n,
        method="UMAP",
        targets=np.array([100.0, 200.0]),
        features=rng.random((n, 2)),
        counts={"S1": n},
        px_row=rows,
        px_col=cols,
        shapes={"S1": (side, side)},
        tissue_rc={"S1": (rows, cols)},
    )


# --------------------------------------------------------------------------- #
# 1. cohortview.py
# --------------------------------------------------------------------------- #
def test_cembed_clustering_dispatches_off_gui_thread(app, monkeypatch):
    """Switching Colour-by to Cluster and opening Cluster map both dispatch clustering
    through _run (off the GUI thread) on cache miss, then reuse the cache without _run."""
    win = M.MainWindow()
    run_calls = []

    def spy_run(fn, *args, on_done=None, **kwargs):
        run_calls.append(kwargs.get("busy", ""))
        res = fn(*args)
        if on_done is not None:
            on_done(res)

    win._run = spy_run
    emb = _fake_emb(30)
    win._cembed_emb = emb
    win.cembed_cluster_k.setValue(3)

    # First draw with Cluster colour → cache miss → must dispatch via _run
    win.cembed_color_combo.setCurrentText("Cluster")
    assert len(run_calls) == 1
    assert "Cluster" in run_calls[0]
    assert getattr(emb, "_cluster_labels", None) is not None

    # Second draw with same k/method → cache hit → no _run dispatch
    win._draw_cembed()
    assert len(run_calls) == 1

    # Cluster map on already-cached emb → instant (no extra _run)
    captured = {}
    win._show_figure_dialog = lambda fig, title: captured.update(fig=fig, title=title)
    win._cembed_cluster_map()
    assert "fig" in captured
    assert len(run_calls) == 1

    # Invalidate cache and call Cluster map → must dispatch via _run
    emb._cluster_key = None
    win._cembed_cluster_map()
    assert len(run_calls) == 2

    # Synchronous helper still works directly
    emb._cluster_key = None
    labels = win._cembed_cluster_labels(emb)
    assert len(labels) == 30
    assert len(set(labels.tolist())) == 3
    win.close()


def test_cembed_fast_umap_forwards_deterministic_flag(app, monkeypatch, tmp_path):
    """The Fast UMAP checkbox defaults to checked (deterministic=False) and forwards
    the flag cleanly to multivariate.pooled_embedding."""
    win = M.MainWindow()
    assert win.cembed_fast_chk.isChecked()

    seen = []

    def fake_pooled_embedding(*args, **kwargs):
        seen.append(kwargs.get("deterministic"))
        return _fake_emb(12)

    monkeypatch.setattr(multivariate, "pooled_embedding", fake_pooled_embedding)
    monkeypatch.setattr(win, "_cembed_run_ok", lambda: True)
    monkeypatch.setattr(win, "_cohort_included_refs",
                        lambda: [cohort.SampleRef(name="S1", session_path="", source="/tmp/s1.imzML")])
    monkeypatch.setattr(win, "_cembed_preflight_paths", lambda refs: True)
    monkeypatch.setattr(win, "_cohort_feature_targets", lambda *a, **k: [100.0, 200.0])
    monkeypatch.setattr(win, "_cohort_combo_is_consensus", lambda *a, **k: True)
    monkeypatch.setattr(win, "_render_cembed", lambda *a, **k: None)

    def sync_run(fn, *args, on_done=None, want_progress=False, **kwargs):
        res = fn(progress=lambda *_: None) if want_progress else fn()
        if on_done is not None:
            on_done(res)

    win._run = sync_run
    win.cembed_unit_combo.setCurrentText("Pixels")
    win.cembed_method_combo.setCurrentText("UMAP")

    win._cembed_run()
    assert seen == [False]

    win.cembed_fast_chk.setChecked(False)
    win._cembed_run()
    assert seen == [False, True]
    win.close()


def test_region_peaks_from_targets_uses_cube_mean_and_fast_nearest_bin(app):
    """_region_peaks_from_targets prefers cube_mean_spectrum with a bool mask, short-circuits
    empty masks, and resolves nearest-bin fallback identically to argmin."""
    axis = np.array([100.0, 200.0, 300.0, 400.0])
    spec = np.array([1.0, 5.0, 2.0, 8.0])
    calls = []

    class _DS:
        def cube_mean_spectrum(self, mask=None):
            calls.append(("cube", mask.dtype))
            return axis, spec

        def mean_spectrum(self, mask=None):
            calls.append(("stream", mask.dtype))
            return axis, spec

    win = SimpleNamespace(ds=_DS(), ppm=10.0)
    f = M.MainWindow._region_peaks_from_targets

    # Empty mask short-circuits without touching ds
    assert f(win, np.array([False, False, False]), [200.0]) == []
    assert calls == []

    # Targets outside narrow ±10ppm window hit O(1) nearest-bin fallback
    out = f(win, [1, 0, 1], [50.0, 240.0, 250.0, 360.0, 500.0])
    assert calls == [("cube", np.dtype(bool))]
    got = {p["mz"]: p["intensity"] for p in out}
    assert got[50.0] == 1.0     # clamped to index 0 (100.0)
    assert got[240.0] == 5.0    # closer to 200.0 than 300.0
    assert got[250.0] == 5.0    # equidistant → lower index (200.0), matching argmin
    assert got[360.0] == 8.0    # closer to 400.0 than 300.0
    assert got[500.0] == 8.0    # clamped to last index (400.0)


# --------------------------------------------------------------------------- #
# 2. exportdialog.py
# --------------------------------------------------------------------------- #
def _sample_gallery_items(tmp_path, n, fmt="png"):
    img = np.arange(36, dtype=float).reshape(6, 6)
    items = []
    for i in range(n):
        mz = 700.0 + i * 10.0
        out = str(tmp_path / f"ion_{mz:.1f}.{fmt}")
        kw = dict(
            image=img + i,
            mz=mz,
            label=f"Lipid {i}",
            low=0.0,
            high=100.0,
            window=(0.0, 100.0),
            clip=99.0,
            ppm=20.0,
            cmap="viridis",
            theme="dark",
            overlay_corner="lower left",
            overlay=True,
            show_spectrum=True,
            show_colorbar=True,
            show_scalebar=False,
            show_title=True,
            width_in=4.0,
            dpi=72,
        )
        items.append((out, kw, True, True))
    return items


def test_render_gallery_items_serial_tiny_and_parallel_pool_with_style_and_vector(tmp_path):
    """<=2 items run serially; >2 items run via ProcessPoolExecutor preserving style_spec
    and vector PDF/SVG output."""
    mean_spec = (np.linspace(650.0, 800.0, 200), np.linspace(1.0, 10.0, 200))
    mask = np.ones((6, 6), dtype=bool)

    # Tiny count (2 panels): serial path
    tiny_dir = tmp_path / "tiny"
    tiny_dir.mkdir()
    prog_tiny = []
    n_tiny = ed._render_gallery_items(
        _sample_gallery_items(tiny_dir, 2, fmt="png"),
        dpi=72,
        style_spec="Poster (large type)",
        shared_mean_spectrum=mean_spec,
        shared_subject_mask=mask,
        progress=lambda d, t: prog_tiny.append((d, t)),
    )
    assert n_tiny == 2
    assert prog_tiny == [(1, 2), (2, 2)]
    assert len(list(tiny_dir.glob("*.png"))) == 2

    # >2 panels (4 panels) in PNG via ProcessPoolExecutor
    par_dir = tmp_path / "par_png"
    par_dir.mkdir()
    prog_par = []
    n_par = ed._render_gallery_items(
        _sample_gallery_items(par_dir, 4, fmt="png"),
        dpi=72,
        style_spec="Poster (large type)",
        shared_mean_spectrum=mean_spec,
        shared_subject_mask=mask,
        progress=lambda d, t: prog_par.append((d, t)),
        max_workers=2,
    )
    assert n_par == 4
    assert len(prog_par) == 4 and prog_par[-1] == (4, 4)
    pngs = list(par_dir.glob("*.png"))
    assert len(pngs) == 4 and all(p.stat().st_size > 100 for p in pngs)

    # Vector SVG in parallel pool
    svg_dir = tmp_path / "par_svg"
    svg_dir.mkdir()
    n_svg = ed._render_gallery_items(
        _sample_gallery_items(svg_dir, 3, fmt="svg"),
        dpi=72,
        style_spec="Poster (large type)",
        shared_mean_spectrum=mean_spec,
        shared_subject_mask=mask,
        max_workers=2,
    )
    assert n_svg == 3
    svgs = list(svg_dir.glob("*.svg"))
    assert len(svgs) == 3 and all(b"<svg" in p.read_bytes()[:512] for p in svgs)

    # Vector PDF in parallel pool
    pdf_dir = tmp_path / "par_pdf"
    pdf_dir.mkdir()
    n_pdf = ed._render_gallery_items(
        _sample_gallery_items(pdf_dir, 3, fmt="pdf"),
        dpi=72,
        shared_mean_spectrum=mean_spec,
        shared_subject_mask=mask,
        max_workers=2,
    )
    assert n_pdf == 3
    pdfs = list(pdf_dir.glob("*.pdf"))
    assert len(pdfs) == 3 and all(p.read_bytes().startswith(b"%PDF") for p in pdfs)


def test_render_gallery_items_falls_back_to_serial_when_pool_unavailable(tmp_path, monkeypatch):
    """If ProcessPoolExecutor cannot spawn, _render_gallery_items falls back cleanly to serial."""
    import concurrent.futures

    def broken_pool(*args, **kwargs):
        raise PermissionError("spawn blocked")

    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", broken_pool)
    out_dir = tmp_path / "fallback"
    out_dir.mkdir()
    n = ed._render_gallery_items(
        _sample_gallery_items(out_dir, 3, fmt="png"),
        dpi=72,
        max_workers=2,
    )
    assert n == 3
    assert len(list(out_dir.glob("*.png"))) == 3


# --------------------------------------------------------------------------- #
# 3. gallery.py
# --------------------------------------------------------------------------- #
def test_refresh_gallery_deduplicates_group_label_rebuilds(app, monkeypatch):
    """_refresh_gallery computes group labels once per refresh instead of 8 redundant times,
    while producing identical card enabled states and reasons."""
    win = M.MainWindow()
    ds = _tiny_ds()
    win.ds = ds
    win.peaks = [{"mz": 100.0}, {"mz": 200.0}]
    m1 = np.array([True] * 18 + [False] * 18)
    m2 = ~m1
    win.regions = [
        {"name": "R1", "group": "Control", "mask": m1},
        {"name": "R2", "group": "Treated", "mask": m2},
    ]
    monkeypatch.setattr(win, "_region_pixel_mask", lambda rg, *a, **k: rg.get("mask"))

    # Ensure gallery tab is built
    if not getattr(win, "_gallery_cards", None):
        win._tab_gallery()

    orig = registry._resolve_group_labels
    call_count = [0]

    def counting_resolve(state):
        call_count[0] += 1
        return orig(state)

    monkeypatch.setattr(registry, "_resolve_group_labels", counting_resolve)

    win._refresh_gallery()
    assert call_count[0] == 1, f"Expected 1 group-label build, got {call_count[0]}"

    # Verify every visible card matches direct registry.unmet_needs(state, sd)
    state = win._gallery_state()
    scope = getattr(win, "_gallery_scope", "slide")
    for sd, card, reason in win._gallery_cards:
        if win._gallery_card_out_of_scope(sd, scope):
            continue
        expected = registry.unmet_needs(state, sd)
        assert card.isEnabled() == (not expected)
        assert reason.text() == " · ".join(expected)
    win.close()


# --------------------------------------------------------------------------- #
# 4. comapdialog.py
# --------------------------------------------------------------------------- #
def test_comapdialog_uses_active_tol_ppm_and_avoids_reextraction(app, monkeypatch):
    """CoMapDialog forwards self.main.ppm to cross_modality_correlation and record_step,
    hitting ds._feat cache instead of re-extracting at hardcoded 50.0 ppm."""
    ds = _tiny_ds()
    peaks = [100.0, 200.0]
    ds.ensure_features(peaks, tol_ppm=20.0)

    build_calls = []
    orig_build = ds.build_features

    def spy_build(*args, **kwargs):
        build_calls.append((args, kwargs))
        return orig_build(*args, **kwargs)

    monkeypatch.setattr(ds, "build_features", spy_build)

    X = spatial.feature_matrix(ds, peaks, tol_ppm=20.0, norm="none")
    coords = np.asarray(ds.coordinates, dtype=float)
    grid = comap.ModalityGrid(
        kind="generic",
        feature_names=["g0", "g1"],
        coords_um=coords.copy(),
        values=np.column_stack([2.0 * X[:, 0] + 1.0, -3.0 * X[:, 1] + 5.0]),
    )

    class _Main(QtWidgets.QMainWindow):
        def __init__(self):
            super().__init__()
            self.ds = ds
            self.ppm = 20.0
            self.peaks = [{"mz": m} for m in peaks]
            self.regions = []
            self.recorded = []

        def record_step(self, kind, *, label="", params=None, regions=None, now=None):
            self.recorded.append((kind, label, dict(params or {})))

    main = _Main()
    dlg = cd.CoMapDialog(main)
    dlg.load_from_main()
    dlg.grid = grid
    dlg._populate_features(grid)
    dlg._run()

    assert build_calls == [], "Should reuse cached 20 ppm features without re-extracting"
    assert dlg._result is not None
    assert main.recorded and main.recorded[0][2]["tol_ppm"] == 20.0

    # When main.ppm is absent, falls back cleanly to DEFAULT_TOL_PPM
    delattr(main, "ppm")
    dlg._run()
    assert main.recorded[-1][2]["tol_ppm"] == DEFAULT_TOL_PPM


# --------------------------------------------------------------------------- #
# 5. analysis.py
# --------------------------------------------------------------------------- #
def test_coloc_make_list_uses_extract_false_and_preserves_feature_cache(app, monkeypatch):
    """Saving a co-localized feature list calls _set_peaks(..., extract=False) and does not
    force a synchronous ensure_features / build_features pass on the GUI thread."""
    win = M.MainWindow()
    ds = _tiny_ds()
    win.ds = ds
    win.peaks = [{"mz": 100.0}, {"mz": 200.0}, {"mz": 300.0}]
    ds.ensure_features([100.0, 200.0, 300.0], tol_ppm=win.ppm, reduce=win.reduce)
    cached_before = ds._feat

    in_worker = [False]

    def sync_run(fn, *args, on_done=None, **kwargs):
        in_worker[0] = True
        try:
            res = fn(*args)
        finally:
            in_worker[0] = False
        if on_done is not None:
            on_done(res)

    win._run = sync_run
    monkeypatch.setattr(win, "_save_feature_list_to_library", lambda *a, **k: "coloc-test")
    monkeypatch.setattr(win, "record_undo", lambda *a, **k: None)

    set_peaks_calls = []
    orig_set_peaks = win._set_peaks

    def spy_set_peaks(peaks, *args, **kwargs):
        set_peaks_calls.append((peaks, kwargs))
        return orig_set_peaks(peaks, *args, **kwargs)

    monkeypatch.setattr(win, "_set_peaks", spy_set_peaks)

    gui_ensure_calls = []
    build_calls = []
    orig_ensure = ds.ensure_features
    orig_build = ds.build_features

    def spy_ensure(*args, **kwargs):
        if not in_worker[0]:
            gui_ensure_calls.append((args, kwargs))
        return orig_ensure(*args, **kwargs)

    def spy_build(*args, **kwargs):
        build_calls.append((args, kwargs))
        return orig_build(*args, **kwargs)

    monkeypatch.setattr(ds, "ensure_features", spy_ensure)
    monkeypatch.setattr(ds, "build_features", spy_build)

    win.open_coloc_overlay(100.0)
    dlg = win._coloc_dlg
    # Reset spies after recompute's colocalize() finishes so we only measure make_list()
    gui_ensure_calls.clear()
    build_calls.clear()

    # Click "Save as feature list"
    save_btn = next(b for b in dlg.findChildren(QtWidgets.QPushButton)
                    if "Save as feature list" in b.text())
    save_btn.click()

    assert len(set_peaks_calls) == 1
    assert set_peaks_calls[0][1].get("extract") is False
    assert gui_ensure_calls == [], "make_list should not invoke ensure_features on the GUI thread"
    assert build_calls == [], "make_list should not trigger a full-slide build_features pass"
    assert ds._feat is cached_before, "Superset feature cache should stay intact"
    dlg.close()
    win.close()
