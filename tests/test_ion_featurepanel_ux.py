"""UX tests for Ion workspace context menu, readouts, and right-dock Feature search bar."""
from __future__ import annotations

import re

import pytest
from PySide6 import QtCore, QtWidgets

from smile_msi.gui import featurepanel
from smile_msi.gui import main as M


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture(scope="module")
def demo_window_and_peaks(app):
    w = M.MainWindow()
    ds = M.load_demo()
    w._on_dataset(ds)
    peaks = M.pick_and_build(ds, 3.0, 0.01, w.ppm, w.reduce)
    assert len(peaks) >= 3
    return w, peaks


@pytest.fixture
def win_with_demo(demo_window_and_peaks):
    w, base_peaks = demo_window_and_peaks
    peaks = [dict(p) for p in base_peaks]
    # Enrich peaks with realistic lipid/class/adduct metadata to test all filter axes
    peaks[0]["lipid"] = "ST 42:2;O2"
    peaks[0]["class"] = "ST"
    peaks[0]["adduct"] = "[M-H]-"
    peaks[1]["lipid"] = "PC 34:1"
    peaks[1]["class"] = "PC"
    peaks[1]["adduct"] = "[M+H]+"
    peaks[2]["lipid"] = "PE 38:4"
    peaks[2]["class"] = "PE"
    peaks[2]["adduct"] = "[M-H]-"
    w.feat_search.setText("")
    w.feat_idonly.setChecked(False)
    w._on_peaks(peaks)
    # Also ensure column 1 has the lipid annotations visible in the table
    for r in range(w.feat_table.rowCount()):
        mz = w._feat_mz_at(r)
        p = w._peak_for_mz(mz)
        if p and p.get("lipid"):
            it = w.feat_table.item(r, 1)
            if it is not None:
                it.setText(p["lipid"])
    return w


def test_feature_search_bar_exists_and_aliases_feat_filter(win_with_demo):
    w = win_with_demo
    assert isinstance(w.feat_search, QtWidgets.QLineEdit)
    assert w.feat_search.placeholderText() == "Filter features (name, class, m/z)…"
    assert w.feat_search.isClearButtonEnabled()
    assert w.feat_filter is w.feat_search
    assert w.feat_table is not None
    assert w.region_list is not None
    assert w.b_feat_palette is not None


def test_feature_search_live_filters_non_destructively_and_shows_count(win_with_demo):
    w = win_with_demo
    total = w.feat_table.rowCount()
    orig_peaks = list(w.peaks)
    assert total >= 3

    # Select row 0 before filtering to verify selection is preserved
    w.feat_table.selectRow(0)
    selected_before = [ix.row() for ix in w.feat_table.selectionModel().selectedRows()]
    assert selected_before == [0]

    # Initially no filter active → match count hidden
    assert w.feat_search_count.text() == ""
    assert not w.feat_search_count.isVisible()

    # Filter by lipid name
    w.feat_search.setText("PC 34:1")
    visible = [r for r in range(total) if not w.feat_table.isRowHidden(r)]
    assert len(visible) == 1
    assert w.feat_table.item(visible[0], 1).text() == "PC 34:1"
    assert w.feat_search_count.text() == f"1/{total}"
    assert not w.feat_search_count.isHidden()

    # Filter by class
    w.feat_search.setText("ST")
    visible_st = [r for r in range(total) if not w.feat_table.isRowHidden(r)]
    assert len(visible_st) >= 1
    assert any(w.feat_table.item(r, 1).text() == "ST 42:2;O2" for r in visible_st)

    # Filter by adduct
    w.feat_search.setText("[M+H]+")
    visible_add = [r for r in range(total) if not w.feat_table.isRowHidden(r)]
    assert len(visible_add) == 1
    assert w.feat_table.item(visible_add[0], 1).text() == "PC 34:1"

    # Filter by m/z substring (prefix of the 4-dp displayed m/z)
    mz0_str = f"{orig_peaks[0]['mz']:.4f}"[:6]
    w.feat_search.setText(mz0_str)
    visible_mz = [r for r in range(total) if not w.feat_table.isRowHidden(r)]
    assert len(visible_mz) >= 1
    assert any(mz0_str in w.feat_table.item(r, 0).text() for r in visible_mz)

    # Non-destructive: peaks unchanged and selection preserved
    assert w.peaks == orig_peaks
    selected_after = [ix.row() for ix in w.feat_table.selectionModel().selectedRows()]
    assert selected_after == selected_before

    # Clearing resets cleanly
    w.feat_search.setText("")
    assert all(not w.feat_table.isRowHidden(r) for r in range(total))
    assert w.feat_search_count.text() == ""
    assert w.feat_search_count.isHidden()


def test_feature_search_resets_count_on_list_change(win_with_demo):
    w = win_with_demo
    w.feat_search.setText("PC 34:1")
    assert w.feat_search_count.text().startswith("1/")

    # Replace feature list with a subset that does not match "PC 34:1"
    subset = [w.peaks[0]]
    w.peaks = subset
    w._populate_peak_table()
    assert w.feat_search_count.text() == "0/1"
    assert w.feat_table.isRowHidden(0)

    w.feat_search.setText("")
    assert not w.feat_table.isRowHidden(0)
    assert w.feat_search_count.text() == ""


def test_right_dock_qss_uses_palette_no_hardcoded_hex():
    hex_pat = re.compile(r"#[0-9a-fA-F]{3,8}\b")
    assert not hex_pat.search(featurepanel._RIGHT_QSS), "Avoid hard-coded hex in _RIGHT_QSS"
    assert not hex_pat.search(featurepanel._SPLIT_QSS), "Avoid hard-coded hex in _SPLIT_QSS"
    assert "palette(" in featurepanel._RIGHT_QSS
    assert "palette(" in featurepanel._SPLIT_QSS


def test_ion_context_menu_actions_and_quick_actions(win_with_demo, monkeypatch):
    w = win_with_demo
    assert w.iv.view.menuEnabled()

    # With active_mz cleared → "Add active m/z to feature list" is omitted
    w._deselect_feature()
    menu_none = w._build_ion_context_menu()
    labels_none = [a.text() for a in menu_none.actions() if not a.isSeparator()]
    assert "Add active m/z to feature list" not in labels_none
    assert "Copy ion image to clipboard" in labels_none
    assert "Fit image to view" in labels_none
    assert "Reset spectrum zoom" in labels_none
    assert "Export ion image…" in labels_none

    # With active_mz set to a novel m/z (not in list) → action is present & enabled
    novel_mz = float(w.ds.mz_range[0]) + 12.3456
    w.set_active_mz(novel_mz)
    menu = w._build_ion_context_menu()
    by_text = {a.text(): a for a in menu.actions() if not a.isSeparator()}
    assert "Add active m/z to feature list" in by_text
    assert by_text["Add active m/z to feature list"].isEnabled()

    # Triggering "Add active m/z to feature list" appends it to w.peaks
    before_n = len(w.peaks)
    by_text["Add active m/z to feature list"].trigger()
    assert len(w.peaks) == before_n + 1
    assert w._mz_in_list(novel_mz)

    # Once in list, action is disabled
    menu_after = w._build_ion_context_menu()
    by_text_after = {a.text(): a for a in menu_after.actions() if not a.isSeparator()}
    assert not by_text_after["Add active m/z to feature list"].isEnabled()

    # Copy ion image to clipboard sets a valid pixmap on QApplication.clipboard()
    pm = w._copy_ion_image_to_clipboard()
    assert pm is not None and not pm.isNull()
    cb_pm = QtWidgets.QApplication.clipboard().pixmap()
    assert not cb_pm.isNull()
    assert cb_pm.width() > 0 and cb_pm.height() > 0

    # Fit image to view & Reset spectrum zoom run cleanly
    called = []
    monkeypatch.setattr(w, "save_ion_image", lambda: called.append("export"))
    menu_exec = w._build_ion_context_menu()
    acts = {a.text(): a for a in menu_exec.actions() if not a.isSeparator()}
    acts["Fit image to view"].trigger()
    acts["Reset spectrum zoom"].trigger()
    acts["Export ion image…"].trigger()
    assert called == ["export"]


def test_ion_right_click_does_not_plot_pixel_or_deselect(win_with_demo):
    w = win_with_demo
    w.set_active_mz(w.peaks[0]["mz"])
    active_before = w.active_mz

    class _FakeRightClick:
        def button(self):
            return QtCore.Qt.RightButton
        def double(self):
            return False
        def scenePos(self):
            return QtCore.QPointF(10.0, 10.0)
        def accept(self):
            pass

    px_before = [it for it in w.spectrum.listDataItems()
                 if str(getattr(it, "_overlay_name", "")).startswith("pixel")]
    w._image_clicked(_FakeRightClick())
    px_after = [it for it in w.spectrum.listDataItems()
                if str(getattr(it, "_overlay_name", "")).startswith("pixel")]
    assert len(px_after) == len(px_before)
    assert w.active_mz == active_before


def test_ion_active_and_hover_readout(win_with_demo):
    w = win_with_demo
    mz0 = float(w.peaks[0]["mz"])
    w.set_active_mz(mz0)
    assert f"m/z {mz0:.4f}" in w.ion_readout.toolTip()
    assert w.ion_readout.text() != ""

    # Hover over a known acquired tissue pixel → shows (col, row) · intensity
    rows, cols = w.ds._pixel_rows_cols()
    r0, c0 = int(rows[0]), int(cols[0])
    vb = w.iv.getView()
    scene_pt = vb.mapViewToScene(QtCore.QPointF(c0 + 0.5, r0 + 0.5))
    w._on_ion_hover(scene_pt)
    assert w.ion_hover_readout.text().startswith(f"({c0}, {r0})")

    # Hover far outside the viewbox → clears cleanly
    w._on_ion_hover(QtCore.QPointF(-9999.0, -9999.0))
    assert w.ion_hover_readout.text() == ""
