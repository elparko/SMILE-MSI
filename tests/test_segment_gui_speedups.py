"""Regression tests for GUI segmentation, region overlay, and lipizone rendering speedups."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from types import SimpleNamespace
import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")

from PySide6 import QtGui, QtWidgets  # noqa: E402

from smile_msi import lipizones as LZ, prefs, spatial  # noqa: E402
from smile_msi.gui import main as M  # noqa: E402
from smile_msi.gui.lipizoneview import LipizoneView, _DIM, _canvas_rgb  # noqa: E402
from smile_msi.msi import MSIDataset  # noqa: E402

PEAKS = [600.5 + 23.1 * i for i in range(12)]


def _make_dataset(H=24, W=30, seed=42):
    rng = np.random.default_rng(seed)
    base = rng.uniform(0.5, 1.5, len(PEAKS))
    sigs = [
        base * np.where(np.arange(len(PEAKS)) < 3, 4.0, 1.0),
        base * np.where((np.arange(len(PEAKS)) >= 3) & (np.arange(len(PEAKS)) < 6), 4.0, 1.0),
        base * np.where(np.arange(len(PEAKS)) >= 9, 4.0, 1.0),
    ]
    coords, mzs, ints = [], [], []
    for r in range(H):
        for c in range(W):
            # leave corners off-tissue to test NaN transparency
            if (r < 2 and c < 2) or (r >= H - 2 and c >= W - 2):
                continue
            t = 0 if r < H // 3 else (1 if r < 2 * H // 3 else 2)
            v = sigs[t] * rng.lognormal(0, 0.25, len(PEAKS))
            coords.append((c + 1, r + 1))
            mzs.append(np.array(PEAKS))
            ints.append(v.astype(np.float32))
    ds = MSIDataset.from_arrays(coords, mzs, ints, spec_mode="centroid")
    ds.source = "speedup_test.imzML"
    ds.build_features(PEAKS, tol_ppm=20.0)
    return ds


def _sync_run(fn, *a, on_done=None, want_progress=False, run_id=None,
              on_cancelled=None, on_error=None, **k):
    res = fn(*a)
    if on_done:
        on_done(res)


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture()
def win(app, tmp_path, monkeypatch):
    monkeypatch.setattr(prefs, "_CACHE", {})
    monkeypatch.setattr(prefs, "_save", lambda: None)
    monkeypatch.setenv("SMILE_MSI_HOME", str(tmp_path / "home"))
    w = M.MainWindow()
    ds = _make_dataset()
    w._on_dataset(ds)
    w._on_peaks([{"mz": float(m), "intensity": 1.0} for m in PEAKS])
    w._run = _sync_run
    return w


def _naive_set_seg_image(label_img, n_clusters, color_for_cluster, hidden, dim=False):
    h, wd = label_img.shape
    rgba = np.zeros((h, wd, 4), dtype=np.ubyte)
    for cl in range(n_clusters):
        if cl in hidden:
            continue
        mask = label_img == cl
        hexc = color_for_cluster(cl)
        if hexc is None:
            if dim:
                rgba[mask] = [70, 70, 70, 255]
        else:
            c = QtGui.QColor(hexc)
            rgba[mask] = [c.red(), c.green(), c.blue(), 255]
    return rgba


def test_seg_lut_render_equivalence_and_cache(win):
    ds = win.ds
    n_pix = ds.n_pixels
    labels = np.arange(n_pix) % 6
    # mark some pixels as -1 (out of region) to verify transparency
    labels[:15] = -1
    lab_img = ds.to_image(np.where(labels < 0, np.nan, labels.astype(float)))
    seg = SimpleNamespace(
        labels=labels,
        n_clusters=6,
        label_image=lab_img,
        colors=None,
        explained_variance=0.8,
        silhouette=0.5,
        mask=lambda cl: labels == cl,
    )
    win.seg = seg
    win._seg_hidden = {2}

    # 1. Base render with hidden cluster
    color_fn = lambda cl: win._seg_color(cl)
    win._set_seg_image(color_fn, dim=False, ignore_hidden=False)
    got = win.seg_img_item.image
    expected = _naive_set_seg_image(lab_img, 6, color_fn, hidden={2}, dim=False)
    np.testing.assert_array_equal(got, expected)

    # Cached grid should be uint8 for <= 254 clusters
    cached_grid = win._seg_lut_cache[2]
    assert cached_grid.dtype == np.uint8

    # 2. Hover / dim render with ignore_hidden=True reuses cached grid
    hover_fn = lambda cl: "#ffffff" if cl == 1 else (win._seg_color(cl) if cl == 2 else None)
    win._set_seg_image(hover_fn, dim=True, ignore_hidden=True)
    assert win._seg_lut_cache[2] is cached_grid
    expected_hover = _naive_set_seg_image(lab_img, 6, hover_fn, hidden=set(), dim=True)
    np.testing.assert_array_equal(win.seg_img_item.image, expected_hover)

    # 3. Finite -1 pixels in label_image also stay transparent (alpha 0)
    lab_with_neg1 = ds.to_image(labels.astype(float))
    seg.label_image = lab_with_neg1
    win._set_seg_image(color_fn, dim=True, ignore_hidden=True)
    assert win._seg_lut_cache[2] is not cached_grid  # invalidated on new label_image
    expected_neg1 = _naive_set_seg_image(lab_with_neg1, 6, color_fn, hidden=set(), dim=True)
    np.testing.assert_array_equal(win.seg_img_item.image, expected_neg1)
    neg1_mask = lab_with_neg1 == -1
    assert neg1_mask.any()
    assert np.all(win.seg_img_item.image[neg1_mask, 3] == 0)

    # 4. >254 clusters uses uint16 grid and matches naive reference
    n_many = 300
    labels_many = np.arange(n_pix) % n_many
    lab_many = ds.to_image(labels_many.astype(float))
    seg.labels = labels_many
    seg.n_clusters = n_many
    seg.label_image = lab_many
    win._seg_hidden = {0, 299}
    win._set_seg_image(color_fn, dim=False, ignore_hidden=False)
    assert win._seg_lut_cache[2].dtype == np.uint16
    expected_many = _naive_set_seg_image(lab_many, n_many, color_fn, hidden={0, 299}, dim=False)
    np.testing.assert_array_equal(win.seg_img_item.image, expected_many)


def test_preview_pixel_mask_lut_equivalence(win):
    ds = win.ds
    n_pix = ds.n_pixels
    labels = np.arange(n_pix) % 5
    lab_img = ds.to_image(labels.astype(float))
    win.seg = SimpleNamespace(
        labels=labels,
        n_clusters=5,
        label_image=lab_img,
        colors=None,
        mask=lambda cl: labels == cl,
    )
    mask = np.zeros(n_pix, dtype=bool)
    mask[10:120:3] = True

    # by_cluster=True
    win._preview_pixel_mask(mask, note="test", by_cluster=True)
    got = win.seg_img_item.image
    h, wd = lab_img.shape
    exp = np.zeros((h, wd, 4), dtype=np.ubyte)
    exp[np.isfinite(lab_img)] = [70, 70, 70, 255]
    sel2d = ds.to_image(mask.astype(float), fill=0.0) > 0.5
    for cl in np.unique(lab_img[sel2d & np.isfinite(lab_img)]).astype(int):
        c = QtGui.QColor(win._seg_color(int(cl)))
        exp[sel2d & (lab_img == cl)] = [c.red(), c.green(), c.blue(), 255]
    np.testing.assert_array_equal(got, exp)

    # by_cluster=False
    win._preview_pixel_mask(mask, note="flat", color="#ff3366", by_cluster=False)
    got_flat = win.seg_img_item.image
    exp_flat = np.zeros((h, wd, 4), dtype=np.ubyte)
    exp_flat[np.isfinite(lab_img)] = [70, 70, 70, 255]
    c = QtGui.QColor("#ff3366")
    exp_flat[sel2d] = [c.red(), c.green(), c.blue(), 255]
    np.testing.assert_array_equal(got_flat, exp_flat)


def test_show_region_overlay_pixel_space_equivalence(win):
    ds = win.ds
    n_pix = ds.n_pixels
    m1 = np.zeros(n_pix, dtype=bool)
    m1[:200] = True
    m2 = np.zeros(n_pix, dtype=bool)
    m2[100:350] = True   # overlaps m1 -> must overwrite m1
    m3 = np.zeros(n_pix, dtype=bool)
    m3[300:450] = True   # overlaps m2 -> must overwrite m2
    m_other = np.ones(n_pix, dtype=bool)

    win.regions = [
        {"name": "R1", "color": "#e6194b", "segments": set(), "mask": m1, "visible": True, "sample": ds.source},
        {"name": "R2", "color": "#3cb44b", "segments": set(), "mask": m2, "visible": True, "sample": ds.source},
        {"name": "R3", "color": "#4363d8", "segments": set(), "mask": m3, "visible": True, "sample": ds.source},
        {"name": "OtherSlide", "color": "#ffffff", "segments": set(), "mask": m_other, "visible": True, "sample": "other.imzML"},
    ]
    win._show_region_overlay([0, 1, 2, 3])
    got = win._region_overlay.image

    # Reference per-region 2D scatter
    exp = np.zeros((ds.height, ds.width, 4), dtype=np.ubyte)
    for rg in win.regions[:3]:
        on = ds.to_image(rg["mask"].astype(float), fill=0.0) > 0.5
        col = QtGui.QColor(rg["color"])
        exp[on] = [col.red(), col.green(), col.blue(), 120]
    np.testing.assert_array_equal(got, exp)
    assert win._region_overlay.isVisible()

    # Empty / off-slide selection hides the overlay
    win._show_region_overlay([3])
    assert not win._region_overlay.isVisible()


@pytest.mark.parametrize("norm", ["none", "tic"])
def test_rebuild_seg_table_sparse_exactness(win, norm):
    ds = win.ds
    win.norm_combo.setCurrentText(norm)
    n_pix = ds.n_pixels
    labels = np.full(n_pix, -1, dtype=int)
    # 5 clusters with cluster 2 intentionally empty (fully reassigned) and -1 off-region pixels
    active = np.arange(n_pix) >= 10
    idx = np.flatnonzero(active)
    assign = np.array([0, 1, 3, 4])
    labels[idx] = assign[np.arange(idx.size) % len(assign)]
    win.seg = SimpleNamespace(
        labels=labels,
        n_clusters=5,
        label_image=ds.to_image(np.where(labels < 0, np.nan, labels.astype(float))),
        colors=None,
        mask=lambda cl: labels == cl,
    )
    win._seg_lineage = {cl: str(cl) for cl in range(5)}

    win._rebuild_seg_table()

    # Reference computation via naive feature_matrix + masked means
    X = ds.feature_matrix(norm)
    mzs = list(ds.feature_peaks)
    expected_sig = {}
    for cl in range(5):
        m = labels == cl
        if not m.any():
            continue
        means = X[m].mean(0)
        order = np.argsort(-means)[:3]
        top = ", ".join(win.annotate(mzs[j]) or f"m/z {mzs[j]:.3f}" for j in order)
        expected_sig[cl] = (int(m.sum()), top)

    assert win._seg_sig == expected_sig
    assert win.seg_table.rowCount() == len(expected_sig)


def test_rebuild_seg_table_deferred_no_feat(win):
    """Deferred session restore (ds._feat is None) must not crash and should preserve saved signatures."""
    ds = win.ds
    n_pix = ds.n_pixels
    labels = np.arange(n_pix) % 3
    win.seg = SimpleNamespace(
        labels=labels,
        n_clusters=3,
        label_image=ds.to_image(labels.astype(float)),
        colors=None,
        mask=lambda cl: labels == cl,
    )
    win._seg_lineage = {0: "0", 1: "1", 2: "2"}
    win._seg_sig = {0: (10, "saved_sig_0")}
    ds._feat = None

    win._rebuild_seg_table()
    assert win.seg_table.rowCount() == 3
    assert win._seg_sig[0][1] == "saved_sig_0"
    assert win._seg_sig[1][1] == "—"
    assert win._seg_sig[2][1] == "—"
    assert sum(v[0] for v in win._seg_sig.values()) == n_pix


def test_split_selected_skips_silhouette(win, monkeypatch):
    ds = win.ds
    labels = np.zeros(ds.n_pixels, dtype=int)
    win.seg = SimpleNamespace(
        labels=labels,
        n_clusters=1,
        label_image=ds.to_image(labels.astype(float)),
        colors=None,
        mask=lambda cl: labels == cl,
    )
    seen = []

    def fake_subcluster(ds_arg, mzs_arg, mask_c, k, **kwargs):
        seen.append(kwargs)
        n = int(mask_c.sum())
        sub = np.arange(n) % k
        return sub, float("nan")

    monkeypatch.setattr(spatial, "subcluster", fake_subcluster)
    win._split_selected(k=2, segs=[0])
    assert len(seen) == 1
    assert seen[0].get("compute_silhouette") is False


def test_lipizone_view_lut_render_and_tree_restyle(win, monkeypatch):
    ds = win.ds
    lz = LZ.lipizones(ds, PEAKS, tol_ppm=20.0, method="bisect", embed_sample=200)
    view = LipizoneView(win, lz)
    assert view.has_content()
    cached_grid = view._leaf_grid
    assert cached_grid is not None
    assert cached_grid.dtype == np.uint8

    bg = _canvas_rgb()
    # Verify exact pixel-for-pixel equivalence across highlight, scheme, shape, and scale=1
    for scheme in ("tree", "distinct", "similarity"):
        view.scheme = scheme
        for shape in ("dot", "square"):
            view.shape = shape
            for sel in (None, 0, lz.level_nodes(lz.max_level)[0]):
                view.selected = sel
                view._render_map()
                assert view._leaf_grid is cached_grid  # never rebuilt
                ref_grid, ref_cols = lz.display_grid(
                    view.level, scheme, highlight=sel, dim=_DIM, background=bg
                )
                ref_rgb = LZ.dot_image(
                    ref_grid, ref_cols, scale=view._scale, dot=view.dot, shape=shape, background=bg
                )
                np.testing.assert_array_equal(view.map_img.image, ref_rgb)

    # Also test scale == 1 direct LUT gather path
    view._scale = 1
    view.selected = lz.level_nodes(lz.max_level)[-1]
    view._render_map()
    ref_grid, ref_cols = lz.display_grid(
        view.level, view.scheme, highlight=view.selected, dim=_DIM, background=bg
    )
    ref_rgb = LZ.dot_image(ref_grid, ref_cols, scale=1, dot=view.dot, shape=view.shape, background=bg)
    np.testing.assert_array_equal(view.map_img.image, ref_rgb)

    # Verify _restyle_tree is O(1) in level_nodes calls (not O(N)) and sets bold/expanded accurately
    calls = {"level_nodes": 0}
    orig_level_nodes = lz.level_nodes

    def counting_level_nodes(level=None):
        calls["level_nodes"] += 1
        return orig_level_nodes(level)

    monkeypatch.setattr(lz, "level_nodes", counting_level_nodes)
    view.level = max(0, lz.max_level - 1)
    view.scheme = "distinct"
    view._restyle_tree()
    # _restyle_tree calls level_nodes once directly (+ once inside colors_at) = 2, NOT O(N)
    assert calls["level_nodes"] <= 2

    cut = set(orig_level_nodes(view.level))
    for nid, item in view._items.items():
        nd = lz.nodes[nid]
        assert item.font(0).bold() == (nid in cut)
        assert item.isExpanded() == (nd.depth < view.level and not nd.is_leaf)
