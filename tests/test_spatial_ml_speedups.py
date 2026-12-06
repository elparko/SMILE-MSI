"""Numerical-equivalence and regression tests for Phase 1 & Phase 2 spatial, ML,
single-cell, EUCLID, and ion-encoder speedups."""
from __future__ import annotations

from unittest import mock

import numpy as np
import pytest
from scipy import ndimage, stats

from smile_msi import euclid, ionembed, multivariate, singlecell, spatial


class _DummyDS:
    """Minimal MSIDataset test double for spatial / multivariate tests."""

    def __init__(self, X: np.ndarray, rows: np.ndarray, cols: np.ndarray, H: int, W: int,
                 peaks=None):
        self._X = np.asarray(X, dtype=float)
        self._rows = np.asarray(rows, dtype=int)
        self._cols = np.asarray(cols, dtype=int)
        self.height = int(H)
        self.width = int(W)
        self.n_pixels = self._X.shape[0]
        self.peaks = np.arange(100.0, 100.0 + self._X.shape[1]) if peaks is None else np.asarray(peaks, float)
        self.ensure_called = 0
        self.coordinates = np.column_stack([self._cols + 1, self._rows + 1])

    def _pixel_rows_cols(self):
        return self._rows, self._cols

    def ensure_features(self, peaks, tol_ppm=20.0, reduce="sum"):
        self.ensure_called += 1

    def feature_matrix(self, norm="tic"):
        return self._X

    def ion_vector(self, mz, tol_ppm=20.0, norm="tic"):
        idx = int(np.argmin(np.abs(self.peaks - float(mz))))
        return self._X[:, idx]

    def to_image(self, vals, fill=np.nan):
        img = np.full((self.height, self.width), fill, dtype=float)
        img[self._rows, self._cols] = vals
        return img


# --------------------------------------------------------------------------- #
# 1. Silhouette sampling & compute_silhouette flag
# --------------------------------------------------------------------------- #
def test_silhouette_sampling_and_skip():
    rng = np.random.default_rng(7)
    n = 4500
    # Two well-separated clusters on a 45x100 grid
    X = np.vstack([
        rng.normal(loc=0.0, scale=0.3, size=(2250, 6)) + 5.0,
        rng.normal(loc=4.0, scale=0.3, size=(2250, 6)) + 5.0,
    ])
    rows, cols = np.divmod(np.arange(n), 100)
    ds = _DummyDS(X, rows, cols, 45, 100)

    seg = spatial.segment(ds, ds.peaks, n_clusters=2, random_state=0)
    assert np.isfinite(seg.silhouette) and seg.silhouette > 0.5
    seg_skip = spatial.segment(ds, ds.peaks, n_clusters=2, random_state=0, compute_silhouette=False)
    assert np.isnan(seg_skip.silhouette)
    np.testing.assert_array_equal(seg.labels, seg_skip.labels)

    mask = np.ones(n, dtype=bool)
    sub_lab, sub_sil = spatial.subcluster(ds, ds.peaks, mask, n_clusters=2, random_state=0)
    sub_lab2, sub_sil2 = spatial.subcluster(ds, ds.peaks, mask, n_clusters=2, random_state=0,
                                            compute_silhouette=False)
    assert np.isfinite(sub_sil) and sub_sil > 0.5
    assert np.isnan(sub_sil2)
    np.testing.assert_array_equal(sub_lab, sub_lab2)

    sseg = multivariate.spatial_segment(ds, ds.peaks, n_clusters=2, spatial_sigma=0.5, random_state=0)
    sseg_skip = multivariate.spatial_segment(ds, ds.peaks, n_clusters=2, spatial_sigma=0.5,
                                             random_state=0, compute_silhouette=False)
    assert np.isfinite(sseg.silhouette)
    assert np.isnan(sseg_skip.silhouette)
    np.testing.assert_array_equal(sseg.labels, sseg_skip.labels)


# --------------------------------------------------------------------------- #
# 2. Single-cell _relabel_min_area & map_pixels_to_cells
# --------------------------------------------------------------------------- #
def test_relabel_min_area_matches_reference():
    rng = np.random.default_rng(11)
    lab = rng.integers(0, 80, size=(60, 70), dtype=np.int32)
    lab[lab == 5] = 0
    for min_area in (1, 10, 45, 500):
        got = singlecell._relabel_min_area(lab, min_area)
        uniq, _, areas = singlecell._label_props(lab)
        keep = uniq[areas >= max(1.0, float(min_area))]
        ref = np.zeros_like(lab)
        for new_id, old in enumerate(keep, start=1):
            ref[lab == old] = new_id
        np.testing.assert_array_equal(got, ref)


def test_map_pixels_to_cells_numba_matches_fallback():
    rng = np.random.default_rng(13)
    Hopt, Wopt = 80, 90
    lab = np.zeros((Hopt, Wopt), dtype=np.int32)
    # Paint 12 rectangular cells
    cid = 1
    for r0 in range(5, 70, 20):
        for c0 in range(5, 80, 25):
            lab[r0:r0 + 14, c0:c0 + 18] = cid
            cid += 1
    uniq, centroids, areas = singlecell._label_props(lab)
    cells = singlecell.CellSet(
        label_image=lab, n_cells=int(uniq.size), centroids_opt=centroids, areas_opt=areas,
        labels=uniq, backend="watershed",
    )
    H, W = 20, 22
    rr, cc = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    ds = _DummyDS(np.ones((H * W, 2)), rr.ravel(), cc.ravel(), H, W)
    # Optical -> base affine with slight rotation and scale
    theta = 0.12
    M = np.array([
        [0.25 * np.cos(theta), -0.25 * np.sin(theta), 0.3],
        [0.25 * np.sin(theta),  0.25 * np.cos(theta), -0.2],
        [0.0, 0.0, 1.0],
    ], dtype=float)

    res_nb = singlecell.map_pixels_to_cells(ds, cells, M, weighting="area")
    with mock.patch.object(singlecell, "_get_map_area_nb", return_value=None):
        res_py = singlecell.map_pixels_to_cells(ds, cells, M, weighting="area")

    np.testing.assert_array_equal(res_nb.cells_per_pixel, res_py.cells_per_pixel)
    np.testing.assert_allclose(res_nb.cell_support, res_py.cell_support, rtol=1e-12, atol=1e-12)
    for ci in range(cells.n_cells):
        np.testing.assert_array_equal(res_nb.cell_pixels[ci], res_py.cell_pixels[ci])
        np.testing.assert_allclose(res_nb.cell_weights[ci], res_py.cell_weights[ci],
                                   rtol=1e-12, atol=1e-12)


# --------------------------------------------------------------------------- #
# 3. Rank tests: _auc_mwu & multigroup_features (Kruskal-Wallis)
# --------------------------------------------------------------------------- #
def test_auc_mwu_matches_scipy_large_ties_exact_and_float64():
    rng = np.random.default_rng(19)
    # Large n with ties, near-float32-identical values, constant column, NaN column
    XA = rng.normal(0.0, 1.0, size=(120, 8))
    XB = rng.normal(0.4, 1.0, size=(150, 8))
    XA[:, 1] = np.round(XA[:, 1], 1)
    XB[:, 1] = np.round(XB[:, 1], 1)
    # Values that would tie if cast to float32
    XA[:, 2] = 1.0 + np.arange(120) * 1e-10
    XB[:, 2] = 1.0 + (np.arange(150) + 60) * 1e-10
    XA[:, 3] = 5.0
    XB[:, 3] = 5.0
    XA[0, 4] = np.nan

    auc, pval = spatial._auc_mwu(XA, XB)
    for j in range(XA.shape[1]):
        res = stats.mannwhitneyu(XB[:, j], XA[:, j], alternative="two-sided",
                                 method="auto", use_continuity=True)
        ref_auc = float(res.statistic) / (XA.shape[0] * XB.shape[0])
        ref_p = float(res.pvalue) if np.isfinite(res.pvalue) else 1.0
        if np.isnan(ref_auc):
            assert np.isnan(auc[j])
        else:
            assert auc[j] == pytest.approx(ref_auc, rel=1e-12, abs=1e-12)
        assert pval[j] == pytest.approx(ref_p, rel=1e-12, abs=1e-12)

    # Small n (<= 8) tie-free exact permutation test (e.g. 3 vs 3 -> exact p = 0.10)
    Xa_sm = np.array([[1.0, 1.0], [2.0, 1.0], [3.0, 2.0]])
    Xb_sm = np.array([[4.0, 2.0], [5.0, 3.0], [6.0, 3.0]])
    auc_s, p_s = spatial._auc_mwu(Xa_sm, Xb_sm)
    for j in range(2):
        res = stats.mannwhitneyu(Xb_sm[:, j], Xa_sm[:, j], alternative="two-sided",
                                 method="auto", use_continuity=True)
        assert auc_s[j] == pytest.approx(float(res.statistic) / 9.0, rel=1e-12, abs=1e-12)
        assert p_s[j] == pytest.approx(float(res.pvalue), rel=1e-12, abs=1e-12)


def test_multigroup_kruskal_matches_scipy():
    rng = np.random.default_rng(23)
    n, P = 180, 12
    X = rng.normal(0.0, 1.0, size=(n, P))
    X[:, 2] = np.round(X[:, 2], 1)   # ties
    X[:, 3] = 7.0                    # constant
    X[5, 4] = np.nan                 # NaN
    labels = np.repeat(np.arange(3), n // 3)
    X[labels == 2, 0] += 1.5
    rows, cols = np.divmod(np.arange(n), 18)
    ds = _DummyDS(X, rows, cols, 10, 18)

    df = spatial.multigroup_features(ds, labels, ds.peaks, method="kruskal")
    by_mz = df.set_index("mz")
    for j, mz in enumerate(ds.peaks):
        groups = [X[labels == g, j] for g in range(3)]
        try:
            ref_h, ref_p = stats.kruskal(*groups)
        except ValueError:
            ref_h, ref_p = 0.0, 1.0
        ref_h = ref_h if np.isfinite(ref_h) else 0.0
        ref_p = ref_p if np.isfinite(ref_p) else 1.0
        assert by_mz.loc[mz, "H"] == pytest.approx(ref_h, rel=1e-11, abs=1e-12)
        assert by_mz.loc[mz, "p_value"] == pytest.approx(ref_p, rel=1e-11, abs=1e-12)


# --------------------------------------------------------------------------- #
# 4. Spatial chaos union-find sweep vs ndimage.label
# --------------------------------------------------------------------------- #
def test_spatial_chaos_union_find_matches_ndimage():
    rng = np.random.default_rng(29)
    H, W = 28, 32
    # Non-rectangular tissue mask (disk + hole)
    yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    mask = ((yy - 14) ** 2 + (xx - 16) ** 2 <= 12 ** 2) & ~((yy - 14) ** 2 + (xx - 16) ** 2 <= 3 ** 2)
    rows, cols = np.where(mask)
    n = rows.size
    X = np.zeros((n, 6), dtype=float)
    X[:, 0] = rng.uniform(0.0, 1.0, size=n)                                # random speckle
    X[:, 1] = np.exp(-((rows - 14) ** 2 + (cols - 16) ** 2) / 40.0)        # smooth blob
    X[:, 2] = 1.0                                                          # uniform
    # Exact threshold boundary values
    levels = np.linspace(0.0, 1.0, 32)[1:-1]
    X[:, 3] = rng.choice(np.r_[0.0, levels, 1.0], size=n)
    X[:2, 4] = 1.0                                                         # < CHAOS_MIN_PIXELS
    X[:, 5] = rng.exponential(scale=2.0, size=n) * (rng.random(n) > 0.4)
    ds = _DummyDS(X, rows, cols, H, W)

    got = spatial.spatial_chaos(ds, ds.peaks, nlevels=30)
    with mock.patch.object(spatial, "_get_chaos_uf_sweep", return_value=None):
        ref = spatial.spatial_chaos(ds, ds.peaks, nlevels=30)

    np.testing.assert_allclose(got, ref, rtol=1e-14, atol=1e-14, equal_nan=True)


# --------------------------------------------------------------------------- #
# 5. Moran's I shifted slices & vectorized _grid_edges
# --------------------------------------------------------------------------- #
def test_morans_i_and_grid_edges_match_reference():
    rng = np.random.default_rng(31)
    H, W = 20, 24
    yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    mask = ((yy - 10) ** 2 + (xx - 12) ** 2) <= 9 ** 2
    rows, cols = np.where(mask)
    n, P = rows.size, 15
    X = rng.normal(5.0, 1.0, size=(n, P))
    X[:, 0] = rows.astype(float) + 0.5 * cols
    X[:, 1] = 3.0  # constant column
    ds = _DummyDS(X, rows, cols, H, W)

    # Compare _grid_edges against dict reference
    ei, ej = spatial._grid_edges(ds)
    lookup = {(int(r), int(c)): i for i, (r, c) in enumerate(zip(rows, cols))}
    ref_edges = set()
    for (r, c), i in lookup.items():
        for nbr in ((r, c + 1), (r + 1, c)):
            j = lookup.get(nbr)
            if j is not None:
                ref_edges.add((i, j))
    got_edges = set(zip(ei.tolist(), ej.tolist()))
    assert got_edges == ref_edges

    # Compare spatial_autocorrelation against explicit (Z[ei] * Z[ej]).sum(0)
    df = spatial.spatial_autocorrelation(ds, ds.peaks)
    Z = X - X.mean(axis=0, keepdims=True)
    denom = (Z * Z).sum(axis=0)
    num_ref = (Z[ei] * Z[ej]).sum(axis=0)
    ref_i = np.divide(n * num_ref, len(ei) * denom, out=np.zeros(P), where=denom > 0)
    by_mz = df.set_index("mz")
    for j, mz in enumerate(ds.peaks):
        assert by_mz.loc[mz, "morans_i"] == pytest.approx(ref_i[j], rel=1e-12, abs=1e-12)


# --------------------------------------------------------------------------- #
# 6. spatial_dgmm hoisting, segmentation_test threading, pooled_embedding deterministic
# --------------------------------------------------------------------------- #
def test_spatial_dgmm_and_segmentation_test_equivalence():
    rng = np.random.default_rng(37)
    H, W = 16, 24
    rows, cols = np.divmod(np.arange(H * W), W)
    n = H * W
    # 4 samples (2 in group A, 2 in group B)
    samples = (cols // 6).astype(int)
    groups = np.where(samples < 2, "ctrl", "treat")
    X = rng.uniform(0.1, 0.5, size=(n, 5))
    X[groups == "treat", 0] += 3.0
    X[rows > 8, 1] += 2.0
    X[:, 2] = 1.0  # flat ion
    ds = _DummyDS(X, rows, cols, H, W)

    # Compare hoisted spatial_dgmm against naive per-iteration _spatial_smooth_scores
    x = X[:, 0]
    got_lab, got_mu = multivariate.spatial_dgmm(ds, ds.peaks[0], k=3, sigma=1.2, n_iter=15)

    # Naive reference
    k = 3
    mu = np.quantile(x, np.linspace(0.1, 0.9, k))
    var = np.full(k, max(float(np.var(x)), 1e-6))
    R = np.zeros((n, k))
    R[np.arange(n), np.argmin(np.abs(x[:, None] - mu[None, :]), axis=1)] = 1.0
    for it in range(15):
        like = np.exp(-0.5 * (x[:, None] - mu[None, :]) ** 2 / var[None, :]) / np.sqrt(2 * np.pi * var[None, :])
        prior = np.clip(multivariate._spatial_smooth_scores(ds, R, 1.2, "gaussian"), 1e-9, None)
        post = like * prior ** 1.0
        T = 1.0 + 1.0 * (1.0 - it / 14.0)
        post = post ** (1.0 / T)
        Z = post.sum(1, keepdims=True)
        Z[Z <= 0] = 1.0
        R = post / Z
        Nk = R.sum(0) + 1e-9
        mu = (R * x[:, None]).sum(0) / Nk
        var = (R * (x[:, None] - mu[None, :]) ** 2).sum(0) / Nk + 1e-6
    order = np.argsort(mu)
    ref_lab = np.argmax(R[:, order], axis=1).astype(int)
    ref_mu = mu[order]

    np.testing.assert_array_equal(got_lab, ref_lab)
    np.testing.assert_allclose(got_mu, ref_mu, rtol=1e-12, atol=1e-12)

    df = multivariate.segmentation_test(ds, ds.peaks, groups, samples, k=3, sigma=1.2, n_iter=10)
    assert ds.ensure_called >= 1
    assert len(df) == 5
    assert set(df["mz"]) == set(ds.peaks)


def test_pooled_embedding_forwards_deterministic():
    rng = np.random.default_rng(41)
    X1 = rng.uniform(0.5, 2.0, size=(20, 4))
    X2 = rng.uniform(0.5, 2.0, size=(20, 4))
    rows, cols = np.divmod(np.arange(20), 5)
    ds1 = _DummyDS(X1, rows, cols, 4, 5)
    ds2 = _DummyDS(X2, rows, cols, 4, 5)

    class _S:
        def __init__(self, name, ds):
            self.name = name
            self.group = "G"
            self.batch = "B"
            self.ds = ds

    captured = {}
    orig = multivariate._reduce_2d

    def _spy(*args, **kwargs):
        captured["deterministic"] = kwargs.get("deterministic")
        return orig(*args, **kwargs)

    with mock.patch.object(multivariate, "_reduce_2d", side_effect=_spy):
        multivariate.pooled_embedding(
            [_S("s1", ds1), _S("s2", ds2)],
            ds1.peaks,
            loader=lambda s: (s.ds, None),
            method="tsne",
            deterministic=False,
        )
    assert captured["deterministic"] is False


# --------------------------------------------------------------------------- #
# 7. EUCLID: Louvain, Harmony, and node-level differential_lipids
# --------------------------------------------------------------------------- #
def test_louvain_numba_identical_to_python():
    rng = np.random.default_rng(43)
    # Block-structured symmetric non-negative graph
    n = 40
    A = rng.uniform(0.0, 0.1, size=(n, n))
    for blk in range(4):
        s = slice(blk * 10, (blk + 1) * 10)
        A[s, s] += rng.uniform(0.5, 1.0, size=(10, 10))
    A = 0.5 * (A + A.T)
    np.fill_diagonal(A, 0.0)

    for res in (0.8, 1.0, 1.4):
        got = euclid.louvain(A, resolution=res, seed=5)
        with mock.patch.object(euclid, "_get_louvain_sweep", return_value=None):
            ref = euclid.louvain(A, resolution=res, seed=5)
        np.testing.assert_array_equal(got, ref)


def test_harmonize_matches_dense_phi_reference():
    from sklearn.cluster import KMeans

    rng = np.random.default_rng(47)
    n, d, B = 240, 8, 3
    batches = np.repeat(np.arange(B), n // B)
    Z = rng.normal(0.0, 1.0, size=(n, d))
    Z[batches == 1] += 1.2
    Z[batches == 2] -= 0.8

    got = euclid.harmonize(Z, batches, theta=2.0, sigma=0.1, lamb=1.0,
                           n_clusters=6, max_iter=10, max_iter_kmeans=10, random_state=0)

    # Dense Phi reference matching original implementation
    _, bidx = np.unique(batches, return_inverse=True)
    K = 6
    Phi = np.zeros((B, n))
    Phi[bidx, np.arange(n)] = 1.0
    Pr_b = Phi.sum(1) / n
    theta_v = np.full(B, 2.0)
    Phi_moe = np.vstack([np.ones((1, n)), Phi])
    lamb_mat = np.diag(np.r_[0.0, np.full(B, 1.0)])
    Z_orig = Z.T.copy()
    Z_corr = Z_orig.copy()
    _cos = lambda M: M / np.where(np.linalg.norm(M, axis=0) > 0, np.linalg.norm(M, axis=0), 1.0)
    Z_cos = _cos(Z_corr)
    rng_ref = np.random.default_rng(0)
    km = KMeans(n_clusters=K, n_init=10, max_iter=25, random_state=0)
    Y = _cos(km.fit(Z_cos.T).cluster_centers_.T)
    sig = np.full(K, 0.1)
    _dist = lambda Yc, Zc: 2.0 * (1.0 - Yc.T @ Zc)
    dist = _dist(Y, Z_cos)
    R = np.exp(-dist / sig[:, None])
    R /= R.sum(0, keepdims=True)
    E = np.outer(R.sum(1), Pr_b)
    O = R @ Phi.T
    _obj = lambda R, dist, E, O: (
        float(np.sum(R * dist))
        + float(np.sum(sig[:, None] * R * np.log(np.clip(R, 1e-300, None))))
        + float(np.sum((R * sig[:, None]) * ((theta_v[None, :] * np.log((O + 1) / (E + 1))) @ Phi)))
    )
    obj_h = [_obj(R, dist, E, O)]
    for _ in range(10):
        obj_k = [obj_h[-1]]
        for _ in range(10):
            Y = _cos(Z_cos @ R.T)
            dist = _dist(Y, Z_cos)
            scale = -dist / sig[:, None]
            scale -= scale.max(0, keepdims=True)
            scale = np.exp(scale)
            order = rng_ref.permutation(n)
            nb = max(1, int(np.ceil(1.0 / 0.05)))
            for blk in np.array_split(order, nb):
                if blk.size == 0:
                    continue
                E -= np.outer(R[:, blk].sum(1), Pr_b)
                O -= R[:, blk] @ Phi[:, blk].T
                pen = np.power((E + 1) / (O + 1), theta_v[None, :]) @ Phi[:, blk]
                Rb = scale[:, blk] * pen
                Rb /= np.clip(Rb.sum(0, keepdims=True), 1e-300, None)
                R[:, blk] = Rb
                E += np.outer(Rb.sum(1), Pr_b)
                O += Rb @ Phi[:, blk].T
            obj_k.append(_obj(R, dist, E, O))
            if len(obj_k) > 3 and abs(obj_k[-4] - obj_k[-1]) / max(abs(obj_k[-4]), 1e-12) < 1e-5:
                break
        Z_corr = Z_orig.copy()
        for k in range(K):
            Phi_Rk = Phi_moe * R[k][None, :]
            x = Phi_Rk @ Phi_moe.T + lamb_mat
            W = np.linalg.solve(x, Phi_Rk @ Z_orig.T)
            W[0, :] = 0.0
            Z_corr -= W.T @ Phi_Rk
        Z_cos = _cos(Z_corr)
        dist = _dist(Y, Z_cos)
        obj_h.append(_obj(R, dist, E, O))
        if abs(obj_h[-2] - obj_h[-1]) / max(abs(obj_h[-2]), 1e-12) < 1e-4:
            break

    np.testing.assert_allclose(got, Z_corr.T, rtol=1e-11, atol=1e-11)


def test_euclid_differential_lipids_precomputed_ranks_matches_scipy():
    rng = np.random.default_rng(53)
    L01 = rng.uniform(0.05, 1.0, size=(100, 18))
    L01[:, 2] = np.round(L01[:, 2], 1)
    lab = np.r_[np.zeros(45, dtype=int), np.ones(55, dtype=int)]
    L01[lab == 1, :4] *= 2.0

    pre = euclid._precompute_node_ranks(L01)
    c_pre, p_pre, e_pre = euclid.differential_lipids(L01, lab, precomputed_ranks=pre)
    c_raw, p_raw, e_raw = euclid.differential_lipids(L01, lab)

    assert c_pre == c_raw
    np.testing.assert_array_equal(p_pre, p_raw)
    np.testing.assert_allclose(e_pre, e_raw, rtol=1e-12, atol=1e-12)


# --------------------------------------------------------------------------- #
# 8. Ion encoder batched inference
# --------------------------------------------------------------------------- #
def test_ionembed_batched_inference_matches_shapes_and_norms():
    pytest.importorskip("torch")
    rng = np.random.default_rng(59)
    H, W = 12, 12
    rows, cols = np.divmod(np.arange(H * W), W)
    # 11 ions with batch_size=4 -> 3 inference batches (4, 4, 3)
    X = rng.uniform(0.0, 1.0, size=(H * W, 11))
    ds = _DummyDS(X, rows, cols, H, W)

    emb = ionembed.train_ion_encoder(ds, ds.peaks, dim=8, epochs=2, batch_size=4, random_state=0)
    assert emb.vectors.shape == (11, 8)
    assert emb.vectors.dtype == np.float32
    norms = np.linalg.norm(emb.vectors, axis=1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-5)
