"""Offscreen GUI wiring for lipizones: the Analyze card opens the dialog, a run renders the dot
map + t-SNE + tree, the controls (level, colours, dots, highlight) drive the map, Apply turns a
level into regions or the segmentation, Export writes the atlas figure and the tables, and a
run re-opened from History rebuilds the full view without recomputing."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")

from PySide6 import QtWidgets  # noqa: E402

from smile_msi import lipizones as L, prefs, registry  # noqa: E402
from smile_msi.gui import filedialogs, gallery, main as M  # noqa: E402
from smile_msi.gui.analysisdialog import AnalysisDialog  # noqa: E402
from smile_msi.gui.lipizoneview import LipizoneView  # noqa: E402
from smile_msi.msi import MSIDataset  # noqa: E402

PEAKS = [600.5 + 23.1 * i for i in range(12)]


def _section(H=34, W=42, seed=0):
    """Three planted territories: two bands of 'grey matter' over a 'white matter' base."""
    rng = np.random.default_rng(seed)
    base = rng.uniform(0.5, 1.5, 12)
    sig = [base * np.where(np.arange(12) < 3, 3.0, 1.0),
           base * np.where((np.arange(12) >= 3) & (np.arange(12) < 6), 3.0, 1.0),
           base * np.where(np.arange(12) >= 9, 3.0, 1.0)]
    coords, mzs, ints = [], [], []
    for r in range(H):
        for c in range(W):
            inside = ((c - W / 2) / (W * 0.46)) ** 2 + ((r - H / 2) / (H * 0.46)) ** 2 <= 1
            t = 0 if r < H / 3 else (1 if r < 2 * H / 3 else 2)
            v = sig[t] * rng.lognormal(0, 0.3, 12) if inside else rng.random(12) * 0.01
            coords.append((c + 1, r + 1))
            mzs.append(np.array(PEAKS))
            ints.append(v.astype(np.float32))
    ds = MSIDataset.from_arrays(coords, mzs, ints, spec_mode="centroid")
    ds.source = "lipizone_section.imzML"               # non-synthetic → the run store persists
    return ds


def _sync_run(fn, *a, on_done=None, want_progress=False, run_id=None, on_cancelled=None,
              on_error=None, **k):
    res = fn(*a)
    if on_done:
        on_done(res)


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture(scope="module")
def win(app, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("lipizones")
    mp = pytest.MonkeyPatch()
    mp.setattr(prefs, "_CACHE", {})
    mp.setattr(prefs, "_save", lambda: None)
    mp.setenv("SMILE_MSI_HOME", str(tmp / "home"))
    w = M.MainWindow()
    w._on_dataset(_section())
    w._on_peaks([{"mz": float(m), "intensity": 1.0} for m in PEAKS])
    w._session_path = str(tmp / "lipizones.smile.json")
    w._run = _sync_run
    yield w
    mp.undo()


@pytest.fixture(scope="module")
def dlg(win):
    d = win.open_analysis(AnalysisDialog(win, registry.REGISTRY["lipizones"]))
    # the view mechanics below are pinned to the bisect method's tree on this section; the
    # EUCLID default has its own test (test_euclid_default_opens_in_atlas_colours)
    d.form.set_values({**d.form.values(), "tol_ppm": 20.0, "embed_sample": 500,
                       "method": "bisect"})
    d._run()
    return d


def test_card_is_a_converted_analysis(win):
    assert "lipizones" in gallery.CONVERTED
    sd = registry.REGISTRY["lipizones"]
    assert sd.category == "Segmentation" and sd.result_kind == "lipizones"


def test_run_renders_the_dot_map_embedding_and_tree(dlg):
    v = dlg._result_widget
    assert isinstance(v, LipizoneView) and v.has_content()
    assert v.lz.n_leaves == 3
    assert not dlg.b_settings.isChecked() and not dlg.form.isVisibleTo(dlg)   # form folded away
    img = v.map_img.image
    assert img.ndim == 3 and img.shape[0] == v.lz.height * v._scale
    assert v.emb_scatter is not None and len(v.emb_scatter.data) == 500
    assert v.tree.topLevelItemCount() == 1
    assert len(v._items) == v.lz.n_nodes
    assert "3 lipizones" in v.level_label.text()


def test_level_scheme_and_shape_controls(dlg):
    v = dlg._result_widget
    before = v.map_img.image.copy()
    v.level_slider.setValue(1)
    assert v.level == 1 and "2 lipizones" in v.level_label.text()
    assert not np.array_equal(before, v.map_img.image)
    v.scheme_combo.setCurrentIndex(v.scheme_combo.findData("distinct"))
    assert v.scheme == "distinct"
    v.shape_combo.setCurrentIndex(1)                       # squares
    assert v.shape == "square" and not v.dot_slider.isEnabled()
    v.shape_combo.setCurrentIndex(0)
    v.dot_slider.setValue(60)
    assert abs(v.dot - 0.6) < 1e-9
    v.scheme_combo.setCurrentIndex(v.scheme_combo.findData("tree"))
    v.level_slider.setValue(v.lz.max_level)


def test_highlight_from_tree_map_and_cloud(dlg):
    v = dlg._result_widget
    nid = v.lz.level_nodes()[1]
    v.tree.setCurrentItem(v._items[nid])
    assert v.selected == nid
    assert v.lz.nodes[nid].name in v.info.text() and "mz:" in v.info.text()
    grid, _ = v.lz.display_grid(v.level, v.scheme, highlight=nid)
    assert (grid >= len(v.lz.level_nodes())).any()         # the rest is dimmed
    k = int(np.flatnonzero(v.lz.labels_at()[v.lz.emb_pos] == 0)[0])

    class _Pt:
        def index(self):
            return k
    v._on_emb_click(None, [_Pt()])
    assert v.selected == v.lz.level_nodes()[0]
    v._clear_selection()
    assert v.selected is None and "Level" in v.info.text()


def test_marker_link_sets_the_active_ion(win, dlg):
    v = dlg._result_widget
    v._on_link(f"mz:{PEAKS[4]:.6f}")
    assert abs(win.active_mz - PEAKS[4]) < 1e-6


def test_apply_regions_composition_and_segmentation(win, dlg):
    v = dlg._result_widget
    n0 = len(win.regions)
    v._regions_for_level()
    made = win.regions[n0:]
    assert [r["name"] for r in made] == [v.lz.nodes[n].name for n in v.lz.level_nodes()]
    assert sum(int(np.asarray(r["mask"]).sum()) for r in made) == v.lz.nodes[0].size
    assert v.comp_table.rowCount() == len(v.lz.level_nodes())
    assert v.comp_table.columnCount() >= 1 + len(made)
    v._select(v.lz.level_nodes()[0])
    v._region_for_selected()
    assert win.regions[-1]["name"].startswith(v.lz.nodes[v.lz.level_nodes()[0]].name)
    v._use_as_segmentation()
    assert win.seg.n_clusters == len(v.lz.level_nodes())


def test_split_highlighted_lipizone_by_region(win, dlg):
    v = dlg._result_widget
    rows, cols = win.ds._pixel_rows_cols()
    win._new_region(name="control", mask=cols < win.ds.width / 2, select=False)
    win._new_region(name="treated", mask=cols >= win.ds.width / 2, select=False)
    nid = v.lz.level_nodes()[0]
    v._select(nid)
    n0 = len(win.regions)
    v._split_by_regions()
    made = {r["name"]: np.asarray(r["mask"], bool) for r in win.regions[n0:]}
    name = v.lz.nodes[nid].name
    assert set(made) == {f"{name} ∩ control", f"{name} ∩ treated"}   # LZ regions are skipped
    both = made[f"{name} ∩ control"] | made[f"{name} ∩ treated"]
    assert np.array_equal(both, v.lz.node_mask(nid))


def test_exports(dlg, tmp_path, monkeypatch):
    v = dlg._result_widget
    out = {}

    def fake_save(parent, caption, default="", filter=""):   # noqa: A002
        out["path"] = str(tmp_path / default)
        return out["path"], filter
    monkeypatch.setattr(filedialogs, "get_save_file_name", fake_save)
    v._export_figure()
    from PIL import Image
    im = Image.open(out["path"])
    assert im.size[0] > v.lz.width and im.mode == "RGB"
    v._export_pixels()
    import pandas as pd
    px = pd.read_csv(out["path"])
    assert len(px) == v.lz.nodes[0].size
    assert [c for c in px.columns if c.startswith("level_")] == \
        [f"level_{i}" for i in range(1, v.lz.max_level + 1)]
    v._export_table()
    assert len(pd.read_csv(out["path"])) == len(v.lz.level_nodes())
    v._export_tree()
    assert len(pd.read_csv(out["path"])) == v.lz.n_nodes


def test_reopen_from_history_rebuilds_the_view(win, dlg):
    runs = [r for r in win.run_store.list_runs() if r.step_id == "lipizones"]
    assert runs and runs[0].result_ref == "result.json"
    d2 = AnalysisDialog.from_run(win, runs[0], win.run_store)
    win.open_analysis(d2)
    v2 = d2._result_widget
    assert isinstance(v2, LipizoneView) and v2.has_content()
    assert np.array_equal(v2.lz.full_labels(), dlg._result_widget.lz.full_labels())
    assert d2.b_report.isEnabled()                          # the level table feeds the report
    win._close_analysis(d2)


def test_view_from_a_payload_without_a_matching_slide(win, dlg):
    payload = dlg._result_widget.lz.to_payload()
    payload["n_pixels"] = int(payload["n_pixels"]) + 1       # a run from another slide
    v = LipizoneView(win, payload)
    assert v.has_content() and not v.b_apply.isEnabled()
    assert isinstance(L.as_lipizones(payload), L.Lipizones)


def test_cohort_joint_lipizones_open_a_shared_tree_tab(app, monkeypatch, tmp_path):
    """Cohort ▸ Cohort segmentation ▸ Joint lipizones builds one tree over the ticked imzML
    samples and opens a tab: one view per sample in shared colours, plus the composition by
    sample with group means and their difference."""
    from smile_msi import cohort, demo, library, session
    from smile_msi.gui.jointlipizones import JointLipizoneView

    monkeypatch.setenv("SMILE_MSI_HOME", str(tmp_path))
    monkeypatch.setattr(prefs, "_CACHE", {})
    monkeypatch.setattr(prefs, "_save", lambda: None)
    w = M.MainWindow()

    def _run(fn, *a, on_done=None, want_progress=False, busy="", **k):
        res = fn(progress=(lambda *_: None)) if want_progress else fn()
        if on_done:
            on_done(res)
    w._run = _run
    w.cohort = cohort.Cohort(name="LipizoneCohort")
    srcs = []
    for i in range(3):
        src = str(tmp_path / f"lz{i}.imzML")
        demo.write_synthetic_imzml(src, width=22, height=18, seed=i + 1)
        ds = MSIDataset.from_imzml(src)
        ds.prime()
        peaks = ds.pick_peaks(snr=3, min_rel_intensity=0.01)
        fp = library.dataset_fingerprint(ds)
        sess = session.build_session(source=src, settings={"mode": "negative"}, peaks=peaks,
                                     n_pixels=ds.n_pixels, dataset_fingerprint=fp)
        path = session.save_session(session.managed_path(src, fp), sess)
        w.cohort.add(cohort.ref_from_session(path, group=("control", "pregnant")[i % 2]))
        srcs.append(src)
    w.ds = MSIDataset.from_imzml(srcs[0])
    w.ds.prime()
    w._jseg_refresh_sample_list()
    w.jseg_feat_combo.setCurrentIndex(0)                  # consensus shared axis
    w.jseg_prev_spin.setValue(0.0)
    w.jseg_tol_spin.setValue(50.0)
    w._jlz_run()

    view = w._jlz_view
    assert isinstance(view, JointLipizoneView) and view.has_content()
    assert w.tabs.tabText(w.tabs.indexOf(view)) == "Joint lipizones"
    assert len(view.results) == 3 and view.results[0].nodes is view.results[2].nodes
    assert view.results[0].validation == "sections"
    headers = [view.comp_table.horizontalHeaderItem(c).text()
               for c in range(view.comp_table.columnCount())]
    assert headers[-3:] == ["mean control", "mean pregnant", "delta (pregnant - control)"]
    assert view.comp_table.rowCount() == len(view.results[0].level_nodes())
    first = view.current_view
    assert first._matches_dataset()                         # sample 1 is the loaded slide
    first.level_slider.setValue(0)
    view.sample_combo.setCurrentIndex(1)
    second = view.current_view
    assert second is not first and second.level == 0       # the level follows the switch
    assert not second._matches_dataset()                   # another slide: Apply is off
    assert view.comp_table.rowCount() == 1                 # level 0 = the whole tissue
    w._close_analysis(view)


def test_euclid_default_opens_in_atlas_colours(win):
    """The registry default is EUCLID: the view opens in the atlas' colours, readouts name the
    classifier accuracy and the EUCLID id, and the result survives the run history."""
    d = win.open_analysis(AnalysisDialog(win, registry.REGISTRY["lipizones"]))
    assert d.form.values()["method"] == "euclid"
    d.form.set_values({**d.form.values(), "tol_ppm": 20.0, "embed_sample": 500})
    d._run()
    v = d._result_widget
    assert v.lz.method == "euclid" and v.lz.max_level >= 1
    assert v.scheme == "atlas" and v.scheme_combo.currentData() == "atlas"
    assert v.lz.node_colors("atlas").shape == (v.lz.n_nodes, 3)
    nid = v.lz.level_nodes(1)[0]
    v.tree.setCurrentItem(v._items[nid])
    assert "held-out accuracy" in v.info.text() and "EUCLID id" in v.info.text()
    back = L.as_lipizones(v.lz.to_payload())
    assert np.allclose(back.node_colors("atlas"), v.lz.node_colors("atlas"), atol=1e-4)
    win._close_analysis(d)
