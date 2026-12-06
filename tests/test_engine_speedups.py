"""Regression tests for Phase 0 correctness fixes and Phase 1/2/3 engine & storage speedups."""
from __future__ import annotations

import numpy as np
import pytest

from smile_msi import annotate, cubestore, demo, imaging, isotopes, msi, preprocess


# --------------------------------------------------------------------------- #
# Phase 0: 4 correctness bugs
# --------------------------------------------------------------------------- #
def test_log_axis_does_not_truncate_high_mass():
    """_log_axis must widen bins to span the full [mz_min, mz_max] when max_bins is hit,
    instead of truncating processed-slide spectra around ~1477.8 m/z."""
    coords = [(1, 1), (2, 1)]
    mzs = [np.array([200.0, 2000.0]), np.array([200.0, 1500.0, 2000.0])]
    ints = [np.array([10.0, 50.0]), np.array([10.0, 20.0, 60.0])]
    ds = msi.MSIDataset.from_arrays(coords, mzs, ints)
    ax = ds._log_axis(10.0, max_bins=200_000)
    assert len(ax) == 200_000
    assert ax[0] == pytest.approx(200.0)
    assert ax[-1] == pytest.approx(2000.0, rel=1e-6)
    # High-mass peak at 1950 m/z must survive mean_spectrum()
    mzs2 = [np.array([200.0, 1950.0, 2000.0]), np.array([200.0, 1950.0, 2000.0])]
    ds2 = msi.MSIDataset.from_arrays(coords, mzs2, [np.array([1.0, 100.0, 1.0])] * 2)
    ds2.store._shared = None  # force processed-mode log-axis path
    axis, spec = ds2.mean_spectrum()
    assert axis[-1] >= 1999.0
    hi_mask = (axis > 1949.0) & (axis < 1951.0)
    assert spec[hi_mask].max() == pytest.approx(100.0)


def test_recalibrate_centroid_shifts_mz_without_corrupting_intensities():
    """Centroid recalibration shifts m/z coordinates directly and preserves all peak
    intensities (including the last peak) instead of interpolating across unrelated peaks."""
    shift_ppm = 50.0
    factor = 1.0 + shift_ppm * 1e-6
    true_mzs = np.array([255.2330, 500.1234, 885.5499])
    obs_mzs = true_mzs * factor
    inten = np.array([100.0, 42.0, 250.0])

    fn = preprocess.recalibrate([255.2330, 885.5499], tol_ppm=200.0)
    cal_mz, cal_int = fn(obs_mzs, inten)
    np.testing.assert_allclose(cal_mz, true_mzs, rtol=1e-10)
    np.testing.assert_array_equal(cal_int, inten)  # last peak NOT zeroed, no cross-peak smearing


def test_recalibrate_continuous_preserves_axis():
    """Continuous/profile recalibration keeps the shared m/z axis and resamples intensities."""
    axis = np.arange(250.0, 260.0, 0.005)
    shift_ppm = 40.0
    obs_center = 255.2330 * (1.0 + shift_ppm * 1e-6)
    inten = np.exp(-0.5 * ((axis - obs_center) / 0.01) ** 2) * 100.0

    fn = preprocess.recalibrate([255.2330], tol_ppm=200.0)
    cal_mz, cal_int = fn(axis, inten)
    assert np.array_equal(cal_mz, axis)
    apex_mz = cal_mz[int(np.argmax(cal_int))]
    assert abs(apex_mz - 255.2330) < 0.01


def test_ensure_features_no_sub_10ppm_collision_and_incremental_cache(monkeypatch):
    """Peak lists <10 ppm apart must NOT collide in ensure_features; adding new peaks
    reuses cached columns and extracts only missing ones."""
    ds = demo.make_synthetic(width=10, height=8, seed=11)
    p1 = [885.5499, 766.5392]
    # 5 ppm shifted from p1[0] — distinct m/z, must NOT return stale matrix!
    p2 = [885.5499 * (1.0 + 5e-6), 766.5392]
    m1 = ds.ensure_features(p1, tol_ppm=2.0, reduce="sum").copy()

    extracted_calls = []
    real_build = type(ds).build_features

    def spy(self, peaks, *args, **kwargs):
        extracted_calls.append(list(np.asarray(peaks, float)))
        return real_build(self, peaks, *args, **kwargs)

    monkeypatch.setattr(type(ds), "build_features", spy)
    m2 = ds.ensure_features(p2, tol_ppm=2.0, reduce="sum").copy()
    # Only the 1 missing peak (p2[0]) should have been extracted; p2[1] reused from cache!
    assert len(extracted_calls) == 1
    assert len(extracted_calls[0]) == 1
    assert extracted_calls[0][0] == pytest.approx(p2[0], rel=1e-12)
    assert np.array_equal(m2[:, 1], m1[:, 1])
    assert np.array_equal(ds.feature_peaks, np.asarray(p2, float))


def test_detect_shared_checks_interior_points():
    """MemoryStore._detect_shared must reject spectra with matching length and endpoints
    but differing interior m/z points."""
    coords = [(1, 1), (2, 1)]
    a = np.array([100.0, 200.0, 300.0])
    b = np.array([100.0, 250.0, 300.0])
    store = msi.MemoryStore(coords, [a, b], [np.ones(3), np.ones(3)])
    assert store.shared_axis() is None

    store_same = msi.MemoryStore(coords, [a, a.copy()], [np.ones(3), np.ones(3)])
    assert store_same.shared_axis() is not None


# --------------------------------------------------------------------------- #
# Phase 1/2/3: CubeStore, Numba kernels, _dense cache, ImzML bounds, isotopes
# --------------------------------------------------------------------------- #
def test_imzml_fast_mz_bounds_matches_full_scan(tmp_path):
    """ImzMLStore.mz_bounds endpoint reader matches full-spectrum min/max."""
    p = demo.write_synthetic_imzml(str(tmp_path / "t.imzML"), width=5, height=4, seed=5)
    store = msi.ImzMLStore(p)
    # Force processed path by clearing _shared
    store._shared = None
    store._mz_bounds_cache = None
    fast_lo, fast_hi = store.mz_bounds()
    full_lo = min(float(store.get(i)[0].min()) for i in range(len(store)))
    full_hi = max(float(store.get(i)[0].max()) for i in range(len(store)))
    assert (fast_lo, fast_hi) == pytest.approx((full_lo, full_hi))


def test_cubestore_persisted_colmax_lru_cache_and_narrow_tol(tmp_path):
    """CubeStore persists colmax (O(1) skyline), caches decompressed chunks in LRU,
    and accurately serves narrow-tolerance (5 ppm) queries on a 15 ppm cube."""
    ds = demo.make_synthetic(width=12, height=10, seed=3)
    zp = str(tmp_path / "slide.cube.zarr")
    store = ds.build_mz_cube(bin_ppm=15.0, out_path=zp, fingerprint="fp1", prime=True)
    assert isinstance(store, cubestore.CubeStore)
    assert store._colmax is not None

    # O(1) max_spectrum matches in-RAM CSC skyline
    ref = demo.make_synthetic(width=12, height=10, seed=3)
    ref.build_mz_cube(bin_ppm=15.0)
    ax1, sk1 = store.max_spectrum()
    ax2, sk2 = ref.cube_max_spectrum()
    assert np.array_equal(ax1, ax2)
    assert np.array_equal(sk1, sk2)

    # LRU chunk cache populates on column_slice and clears on close()
    assert len(store._chunk_cache) == 0
    _ = store.column_slice(0, min(100, store.nbins))
    assert len(store._chunk_cache) >= 1

    # Narrow-tolerance query (5 ppm) at a bin edge between two 15 ppm bin centers
    # must NOT return all zeros when signal exists in the overlapping bins!
    pk_mz = float(store.axis[int(np.argmax(store._colmax))])
    k = int(np.argmax(store._colmax))
    edge_mz = float(store.edges[k + 1])  # right on the edge between bin k and k+1
    v_store = store.ion(edge_mz, tol_ppm=5.0, reduce="sum")
    v_ram = ref._cube_ion(edge_mz, tol_ppm=5.0, reduce="sum")
    assert np.array_equal(v_store, v_ram)
    assert v_store.sum() > 0

    store.close()
    assert len(store._chunk_cache) == 0


def test_small_mask_cube_colsum_matches_csc_exact(tmp_path):
    """_small_mask_cube_colsum matches full csc.T @ w bit-for-bit."""
    ds = demo.make_synthetic(width=12, height=10, seed=8)
    ref = demo.make_synthetic(width=12, height=10, seed=8)
    zp = str(tmp_path / "smallmask.cube.zarr")
    store = ds.build_mz_cube(bin_ppm=20.0, out_path=zp, fingerprint="sm", min_intensity=0.0)
    ref.build_mz_cube(bin_ppm=20.0, min_intensity=0.0)
    mask = np.zeros(ds.n_pixels, dtype=bool)
    mask[[0, 5, 17, 42]] = True
    s_fast = ds._small_mask_cube_colsum(store, np.flatnonzero(mask))
    s_store = store.colsum(mask)
    s_ref = np.asarray(ref._cube[1].T @ mask.astype(float)).ravel()
    assert np.array_equal(s_fast, s_ref)
    assert np.array_equal(s_store, s_ref)
    store.close()


def test_numba_preprocess_and_isotope_kernels_match_python():
    """Numba kernels in preprocess.py and isotopes.py match pure-Python equivalents."""
    rng = np.random.default_rng(42)
    x = np.linspace(200.0, 900.0, 2000)
    y = np.abs(rng.normal(50.0, 10.0, size=2000)) + 20.0 * np.sin(x / 100.0) + 30.0
    np.testing.assert_allclose(preprocess._snip_nb(y, 25), preprocess._snip_py(y, 25), rtol=1e-12)
    assert np.array_equal(preprocess._lower_hull_indices_nb(x, y),
                          preprocess._lower_hull_indices_py(x, y))

    a = rng.random(500)
    b = 0.7 * a + 0.3 * rng.random(500)
    r_nb = isotopes._pearson_1d_nb(a, b)
    r_np = float(np.corrcoef(a, b)[0, 1])
    assert r_nb == pytest.approx(r_np, abs=1e-12)
    assert isotopes._pearson_1d_nb(np.ones(10), b[:10]) == 0.0


def test_dense_preprocessed_cache_reuses_and_invalidates():
    """to_ram() + set_preprocessing() caches the preprocessed dense matrix in _pp_dense
    and invalidates it when preprocessing changes or release() is called."""
    ds = demo.make_synthetic(width=10, height=8, seed=9)
    assert ds.to_ram()
    calls = {"n": 0}

    def counting_scale(mz, inten):
        calls["n"] += 1
        return mz, inten * 2.0

    ds.set_preprocessing([counting_scale])
    v1 = ds.ion_vector(885.5499, tol_ppm=50.0)
    assert calls["n"] == ds.n_pixels  # materialized once (pixel 0 probe + remaining n-1)
    assert ds._pp_dense is not None
    v2 = ds.ion_vector(885.5499, tol_ppm=50.0)
    assert calls["n"] == ds.n_pixels  # second request hit _pp_dense, zero reprocessing!
    assert np.array_equal(v1, v2)

    ds.set_preprocessing([])
    assert ds._pp_dense is None
    v_raw = ds.ion_vector(885.5499, tol_ppm=50.0)
    np.testing.assert_allclose(v1, v_raw * 2.0, rtol=1e-5)


def test_corroborating_adducts_sorted_and_unsorted():
    """corroborating_adducts searchsorted lookup works for both unsorted and pre-sorted inputs."""
    neutral = 886.5572  # PI 38:4 neutral mass
    from smile_msi.masses import ion_mz
    m_h = ion_mz(neutral, "[M-H]-")
    m_cl = ion_mz(neutral, "[M+Cl]-")
    unsorted = [950.0, m_cl, 400.0, m_h, 200.0]
    res1 = isotopes.corroborating_adducts(neutral, "negative", unsorted, tol_ppm=20.0)
    res2 = isotopes.corroborating_adducts(neutral, "negative", np.sort(unsorted),
                                          tol_ppm=20.0, sorted_peaks=True)
    assert res1 == res2
    assert "[M-H]-" in res1 and "[M+Cl]-" in res1


def test_quantile_clip_float32_and_all_finite():
    """quantile_clip handles float32 and all-finite arrays without mutating input."""
    arr = np.linspace(0.0, 100.0, 200, dtype=np.float32).reshape(10, 20)
    orig = arr.copy()
    out = imaging.quantile_clip(arr, low=0.0, high=95.0)
    assert np.array_equal(arr, orig)
    assert out.max() < 100.0
    assert out.min() == pytest.approx(0.0)
