"""Regression tests for Wave 2 Worker A GUI speedups:
1. Zero-freeze session reopen via feature cache + background extraction on miss +
   in-memory column slicing on feature removal.
2. Debounced single-QTimer background autosave with synchronous flush on close.
3. Pixel-space ion image & 10-ion overlay rendering + NaN-safe uint8 cast.
4. O(1) colmax skyline in _plot_mean_spectrum and fast cube_mean_spectrum in _roi_spectrum.
5. Debounced feature window slider (_schedule_feat_window_changed / _feat_window_changed).
"""
from __future__ import annotations

import os
import threading
import time
import warnings

import numpy as np
import pytest
from PySide6 import QtCore, QtWidgets

from smile_msi import library, msi, session
from smile_msi.cubestore import CubeStore
from smile_msi.gui import main as M


@pytest.fixture(scope="module")
def app():
    inst = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    return inst


def _sparse_demo():
    """Return a demo dataset with a sparse grid (extra empty background cells) so
    off-tissue NaNs are exercised in single-ion and overlay rendering."""
    ds = M.load_demo()
    # Space coordinates by 2 so >75% of grid cells are empty (NaN)
    xy = np.asarray(ds.store.coordinates, dtype=int).copy()
    xy[:, 0] *= 2
    xy[:, 1] *= 2
    ds.coordinates = xy
    ds.store.coordinates = xy
    ds.set_orientation(0)
    return ds


def test_apply_session_feature_cache_hit_skips_disk_scan(app, monkeypatch, tmp_path):
    """Reopening a session with a matching feature cache attaches ds._feat immediately
    with zero calls to ds.ensure_features."""
    monkeypatch.setenv("SMILE_MSI_HOME", str(tmp_path))
    w = M.MainWindow()
    ds = M.load_demo()
    ds.source = "cached_slide.imzML"
    w._on_dataset(ds)
    peaks = M.pick_and_build(ds, 3.0, 0.01, w.ppm, w.reduce)
    w._on_peaks(peaks)
    expected_mat = ds._feat.matrix.copy()
    expected_mzs = ds._feat.peaks.copy()
    w._flush_autosave()

    sp = session.managed_path(ds.source, library.dataset_fingerprint(ds))
    assert os.path.exists(session.feature_cache_path(sp))

    # Reopen onto a fresh dataset with no _feat and ensure_features poisoned
    ds2 = M.load_demo()
    ds2.source = "cached_slide.imzML"
    assert ds2._feat is None

    def _forbid(*a, **kw):
        raise AssertionError("ensure_features must not be called on a feature-cache hit")

    monkeypatch.setattr(ds2, "ensure_features", _forbid)
    w._pending_session = session.load_session(sp)
    w._pending_session_path = sp
    w._apply_session(ds2)

    assert ds2._feat is not None
    assert np.array_equal(ds2._feat.peaks, expected_mzs)
    assert np.allclose(ds2._feat.matrix, expected_mat)


def test_apply_session_disk_backed_cache_miss_runs_in_background(app, monkeypatch, tmp_path):
    """On a disk-backed slide with a feature-cache miss, _apply_session does NOT run
    ensure_features synchronously on the GUI thread — it dispatches via _run and saves
    the feature cache when extraction finishes."""
    monkeypatch.setenv("SMILE_MSI_HOME", str(tmp_path))
    w = M.MainWindow()
    ds = M.load_demo()
    ds.source = "disk_slide.imzML"
    w._on_dataset(ds)
    peaks = M.pick_and_build(ds, 3.0, 0.01, w.ppm, w.reduce)
    w._on_peaks(peaks)
    w._flush_autosave()

    sp = session.managed_path(ds.source, library.dataset_fingerprint(ds))
    fcache = session.feature_cache_path(sp)
    if os.path.exists(fcache):
        os.remove(fcache)

    ds2 = M.load_demo()
    ds2.source = "disk_slide.imzML"
    # Simulate a disk-backed store (not in-RAM)
    monkeypatch.setattr(ds2.store, "in_memory", False, raising=False)
    monkeypatch.setattr(ds2.store, "matrix", None, raising=False)
    monkeypatch.setattr(ds2, "_dense", lambda: None)

    dispatched = []
    orig_run = w._run

    def _capture_run(fn, *args, on_done=None, **kwargs):
        dispatched.append((fn, on_done, kwargs.get("busy", "")))
        return None

    monkeypatch.setattr(w, "_run", _capture_run)
    w._pending_session = session.load_session(sp)
    w._pending_session_path = sp
    w._apply_session(ds2)

    # Not extracted synchronously on the GUI thread
    assert ds2._feat is None
    extract_jobs = [d for d in dispatched if "Extracting" in d[2]]
    assert len(extract_jobs) == 1
    fn, on_done, _busy = extract_jobs[0]

    # Running the background worker function extracts features and populates the cache
    res = fn()
    assert res is ds2
    assert ds2._feat is not None
    assert os.path.exists(fcache)
    if on_done:
        on_done(res)
    monkeypatch.setattr(w, "_run", orig_run)


def test_remove_selected_features_slices_in_memory_without_disk_scan(app, monkeypatch):
    """Removing a feature slices the existing ds._feat matrix in-memory without calling
    ensure_features or build_features."""
    w = M.MainWindow()
    ds = M.load_demo()
    w._on_dataset(ds)
    peaks = M.pick_and_build(ds, 3.0, 0.01, w.ppm, w.reduce)
    assert len(peaks) >= 3
    w._on_peaks(peaks)
    orig_mzs = ds._feat.peaks.copy()
    orig_mat = ds._feat.matrix.copy()

    def _forbid(*a, **kw):
        raise AssertionError("Feature removal must not trigger ensure_features/build_features")

    monkeypatch.setattr(ds, "ensure_features", _forbid)
    monkeypatch.setattr(ds, "build_features", _forbid)

    drop_mz = float(w.peaks[1]["mz"])
    monkeypatch.setattr(w, "_selected_feature_mzs", lambda: [drop_mz])
    w._remove_selected_features()

    assert len(w.peaks) == len(orig_mzs) - 1
    assert ds._feat is not None
    assert ds._feat.matrix.shape == (ds.n_pixels, len(orig_mzs) - 1)
    keep_idx = sorted(
        [i for i, m in enumerate(orig_mzs) if float(m) != drop_mz],
        key=lambda i: float(orig_mzs[i]),
    )
    assert np.allclose(ds._feat.matrix, orig_mat[:, keep_idx])


def test_debounced_background_autosave_and_sync_flush(app, monkeypatch, tmp_path):
    """_mark_dirty uses a single restartable QTimer and writes on a background thread;
    _flush_autosave writes synchronously and waits for any in-flight save."""
    monkeypatch.setenv("SMILE_MSI_HOME", str(tmp_path))
    w = M.MainWindow()
    ds = M.load_demo()
    ds.source = "autosave_bg.imzML"
    w._on_dataset(ds)
    w._on_peaks(M.pick_and_build(ds, 3.0, 0.01, w.ppm, w.reduce))

    w._mark_dirty()
    t1 = w._autosave_timer
    assert t1 is not None and t1.isActive()
    w._mark_dirty()
    assert w._autosave_timer is t1  # single restartable timer, not a new one each time

    main_tid = threading.get_ident()
    write_tids = []
    orig_save = session.save_session

    def _spy_save(path, state):
        write_tids.append(threading.get_ident())
        return orig_save(path, state)

    monkeypatch.setattr(session, "save_session", _spy_save)

    # Trigger background autosave directly (simulating timer timeout)
    w._autosave_background()
    th = w._autosave_thread
    assert th is not None
    th.join(timeout=5.0)
    assert not w._dirty
    assert len(write_tids) == 1
    assert write_tids[0] != main_tid  # ran off the GUI thread

    sp = session.managed_path(ds.source, library.dataset_fingerprint(ds))
    assert os.path.exists(sp)

    # Synchronous flush on closeEvent writes on main thread when dirty
    w._mark_dirty()
    assert w._dirty
    w._flush_autosave()
    assert not w._dirty
    assert len(write_tids) == 2
    assert write_tids[1] == main_tid


def test_pixel_space_overlay_and_nan_safe_uint8_cast(app):
    """10-ion color overlay renders in pixel space without NaN-to-uint8 RuntimeWarnings,
    and _draw_overlay_frame cleanly masks any non-finite pixels to 0."""
    w = M.MainWindow()
    ds = _sparse_demo()
    w._on_dataset(ds)
    peaks = M.pick_and_build(ds, 3.0, 0.01, w.ppm, w.reduce)
    w._on_peaks(peaks)

    # Single-ion render on sparse grid (default clip and explicit window)
    w.set_active_mz(w.peaks[0]["mz"])
    w.refresh_ion_image()
    assert w.iv.image is not None
    assert w.iv.image.shape == (ds.height, ds.width)
    # Off-tissue cells remain NaN in single-ion mode
    assert np.isnan(w.iv.image).any()

    w.peaks[0]["lo"], w.peaks[0]["hi"] = 10.0, 90.0
    w.refresh_ion_image()
    assert w.iv.image.shape == (ds.height, ds.width)

    # Multi-ion color overlay on sparse grid: zero RuntimeWarnings, clean uint8 output
    w.color_overlay_chk.setChecked(True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        w._render_color_overlay()
    cast_warns = [x for x in caught if issubclass(x.category, RuntimeWarning)
                  and "cast" in str(x.message).lower()]
    assert not cast_warns, f"Unexpected cast warnings: {[str(x.message) for x in cast_warns]}"
    assert w._overlay_base is not None
    assert w._overlay_base.shape == (ds.height, ds.width, 3)
    assert np.isfinite(w._overlay_base).all()

    # Explicitly inject NaN and Inf into _overlay_base and verify _draw_overlay_frame
    # masks them cleanly to 0 with zero RuntimeWarnings
    w._overlay_base[0, 0, :] = np.nan
    w._overlay_base[0, 1, :] = np.inf
    w._overlay_base[0, 2, :] = -np.inf
    with warnings.catch_warnings(record=True) as caught2:
        warnings.simplefilter("always")
        w._draw_overlay_frame()
    cast_warns2 = [x for x in caught2 if issubclass(x.category, RuntimeWarning)
                   and "cast" in str(x.message).lower()]
    assert not cast_warns2, f"Unexpected cast warnings: {[str(x.message) for x in cast_warns2]}"
    img_u8 = w.iv.image
    assert img_u8.dtype == np.ubyte
    assert tuple(img_u8[0, 0]) == (0, 0, 0)
    assert tuple(img_u8[0, 1]) == (0, 0, 0)
    assert tuple(img_u8[0, 2]) == (0, 0, 0)


def test_plot_mean_spectrum_uses_o1_colmax_skyline(app, monkeypatch, tmp_path):
    """When ds._cube is a CubeStore with persisted colmax, _plot_mean_spectrum serves
    skyline in O(1) without calling ds.max_spectrum()."""
    w = M.MainWindow()
    ds = M.load_demo()
    ds.build_mz_cube()
    axis, csc, edges = ds._cube
    zpath = str(tmp_path / "test.cube.zarr")
    store = CubeStore.create(zpath, axis, csc, edges, fingerprint="fp", n_pixels=ds.n_pixels)
    assert store._colmax is not None
    ds._cube = store

    w._on_dataset(ds)

    def _forbid_max(*a, **kw):
        raise AssertionError("ds.max_spectrum should not be called when CubeStore has colmax")

    monkeypatch.setattr(ds, "max_spectrum", _forbid_max)
    w.proj_combo.setCurrentText("skyline (max)")
    w._plot_mean_spectrum()

    assert w._disp_y is not None
    assert np.allclose(w._disp_y, store._colmax)
    store.close()


def test_feature_window_slider_debounce(app, monkeypatch):
    """Rapid editingFinished signals coalesce via the 70ms restartable timer, while
    direct _feat_window_changed() calls apply immediately and cancel any pending timer."""
    w = M.MainWindow()
    ds = M.load_demo()
    w._on_dataset(ds)
    w._on_peaks(M.pick_and_build(ds, 3.0, 0.01, w.ppm, w.reduce))
    w.set_active_mz(w.peaks[0]["mz"])

    calls = []
    orig_refresh = w.refresh_ion_image

    def _spy_refresh():
        calls.append(time.perf_counter())
        return orig_refresh()

    monkeypatch.setattr(w, "refresh_ion_image", _spy_refresh)

    # Rapid slider commits coalesce into one redraw
    w.feat_window_slider.blockSignals(True)
    w.feat_window_slider.setValues(15.0, 85.0)
    w.feat_window_slider.blockSignals(False)
    w._schedule_feat_window_changed()
    w._schedule_feat_window_changed()
    w._schedule_feat_window_changed()
    assert w._feat_window_timer.isActive()
    assert len(calls) == 0

    # Wait for debounce timer to fire once
    deadline = time.time() + 1.0
    while len(calls) == 0 and time.time() < deadline:
        QtWidgets.QApplication.processEvents()
        time.sleep(0.01)
    assert len(calls) == 1
    p = w._peak_for_mz(w.peaks[0]["mz"])
    assert (p["lo"], p["hi"]) == (15.0, 85.0)

    # Direct call applies immediately and cancels any pending debounce timer
    w.feat_window_slider.blockSignals(True)
    w.feat_window_slider.setValues(20.0, 75.0)
    w.feat_window_slider.blockSignals(False)
    w._schedule_feat_window_changed()
    assert w._feat_window_timer.isActive()
    w._feat_window_changed()
    assert not w._feat_window_timer.isActive()
    assert (p["lo"], p["hi"]) == (20.0, 75.0)
    assert len(calls) == 2
