"""Tests for Command Palette (Ctrl+K), Keyboard Shortcuts Cheat Sheet, and MainWindow ergonomics."""
from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6 import QtCore, QtGui, QtTest, QtWidgets

from smile_msi.gui import palette, shortcuts_dialog
from smile_msi.gui.main import MainWindow


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture(scope="module")
def win(app, tmp_path_factory):
    home = tmp_path_factory.mktemp("smile_home")
    old_home = os.environ.get("SMILE_MSI_HOME")
    os.environ["SMILE_MSI_HOME"] = str(home)
    from smile_msi import prefs
    prefs._CACHE = None
    w = MainWindow()
    yield w
    w.close()
    w.deleteLater()
    QtWidgets.QApplication.processEvents()
    prefs._CACHE = None
    if old_home is None:
        os.environ.pop("SMILE_MSI_HOME", None)
    else:
        os.environ["SMILE_MSI_HOME"] = old_home


# --------------------------------------------------------------------------- #
# 1. Pure-Python fuzzy matcher & m/z matcher
# --------------------------------------------------------------------------- #

def test_fuzzy_score_ordering():
    exact = palette.fuzzy_score("export", "Export")
    prefix = palette.fuzzy_score("exp", "Export…")
    word_bound = palette.fuzzy_score("pe", "Open PE 38:4")
    mid_sub = palette.fuzzy_score("pe", "Shape")
    subseq = palette.fuzzy_score("fs", "Feature space")
    non_match = palette.fuzzy_score("zzz", "Feature space")

    assert exact == 1.0
    assert prefix is not None and word_bound is not None and mid_sub is not None and subseq is not None
    assert exact > prefix > word_bound > mid_sub > subseq > 0.0
    assert non_match is None


def test_fuzzy_score_case_insensitive():
    s1 = palette.fuzzy_score("FEATURE", "Feature space")
    s2 = palette.fuzzy_score("feature", "Feature space")
    assert s1 == s2


def test_mz_match_score():
    near = palette.mz_match_score("743.5", 743.5468)
    exact = palette.mz_match_score("743.5468", 743.5468)
    far = palette.mz_match_score("743.5", 885.55)
    non_num = palette.mz_match_score("PE 38:4", 743.5468)

    assert exact is not None and near is not None
    assert exact > near > 0.7
    assert far is None
    assert non_num is None


# --------------------------------------------------------------------------- #
# 2. Index building & ranking
# --------------------------------------------------------------------------- #

def test_build_index_harvests_all_categories(win):
    win.peaks = [
        {"mz": 743.5468, "label_override": "PE 38:4", "snr": 42.0},
        {"mz": 885.5499, "label_override": "PI 38:4", "snr": 18.0},
    ]
    win.regions = [{"name": "Cortex", "group": "Gray"}]

    entries = palette.build_index(win)
    cats = {e.category for e in entries}
    assert "View" in cats
    assert "Command" in cats
    assert "Feature" in cats
    assert "Region" in cats

    # Views include Ion image & History (nested), but NOT container alias "Analyses"
    view_labels = {e.label for e in entries if e.category == "View"}
    assert "Ion image" in view_labels
    assert "History" in view_labels
    assert "Analyses" not in view_labels

    # Numeric query surfaces nearest m/z feature first
    hits_mz = palette.filter_and_rank("743.5", entries)
    assert hits_mz and hits_mz[0].category == "Feature"
    assert hits_mz[0].label == "PE 38:4"

    # Lipid name query matches feature
    hits_lipid = palette.filter_and_rank("PI 38:4", entries)
    assert hits_lipid and hits_lipid[0].label == "PI 38:4"

    # Region query matches region
    hits_reg = palette.filter_and_rank("Cortex", entries)
    assert hits_reg and hits_reg[0].category == "Region"
    assert hits_reg[0].label == "Cortex"

    # Command query matches enabled menu command and excludes disabled optical action
    cmd_labels = {e.label for e in entries if e.category == "Command"}
    assert "Export…" in cmd_labels
    assert "Show optical image" not in cmd_labels  # disabled by default

    # Rebuild-on-open picks up newly enabled action
    win.optical_show_action.setEnabled(True)
    try:
        entries2 = palette.build_index(win)
        cmd_labels2 = {e.label for e in entries2 if e.category == "Command"}
        assert "Show optical image" in cmd_labels2
    finally:
        win.optical_show_action.setEnabled(False)


def test_build_index_includes_ready_analyses(win, monkeypatch):
    # Provide a minimal ready state (pixels + mzs) so slide analyses become ready
    monkeypatch.setattr(win, "_gallery_state", lambda: {
        "n_pixels": 100,
        "mask": None,
        "mzs": [743.5468, 885.5499],
        "groups": {},
        "seg_labels": None,
        "seg_names": None,
        "regions": {},
        "target_mz": 743.5468,
        "stats_df": None,
    })
    entries = palette.build_index(win)
    analyses = [e for e in entries if e.category == "Analysis"]
    assert len(analyses) > 0
    assert any("peak" in e.label.lower() or "pca" in e.label.lower() for e in analyses)


# --------------------------------------------------------------------------- #
# 3. CommandPalette widget keyboard navigation
# --------------------------------------------------------------------------- #

def test_command_palette_keyboard_navigation(app):
    called = []
    entries = [
        palette.Entry("Alpha View", "View", "Top", "", lambda: called.append("alpha"), "navigate"),
        palette.Entry("Beta Command", "Command", "File", "⌘B", lambda: called.append("beta"), "open"),
        palette.Entry("Gamma Region", "Region", "Tissue", "", lambda: called.append("gamma"), "pick"),
    ]
    dlg = palette.CommandPalette()
    dlg.open_with(entries)
    QtWidgets.QApplication.processEvents()

    assert dlg.isVisible()
    assert dlg.results_list.currentIndex().row() == 0

    # Down moves to 1, 2, then wraps to 0
    QtTest.QTest.keyClick(dlg.search_edit, QtCore.Qt.Key_Down)
    assert dlg.results_list.currentIndex().row() == 1
    QtTest.QTest.keyClick(dlg.search_edit, QtCore.Qt.Key_Down)
    assert dlg.results_list.currentIndex().row() == 2
    QtTest.QTest.keyClick(dlg.search_edit, QtCore.Qt.Key_Down)
    assert dlg.results_list.currentIndex().row() == 0

    # Up from 0 wraps to last (2)
    QtTest.QTest.keyClick(dlg.search_edit, QtCore.Qt.Key_Up)
    assert dlg.results_list.currentIndex().row() == 2

    # Typing filters live
    dlg.search_edit.setText("beta")
    QtWidgets.QApplication.processEvents()
    assert dlg._model.rowCount() == 1
    assert dlg.results_list.currentIndex().row() == 0

    # Enter triggers action and closes palette
    QtTest.QTest.keyClick(dlg.search_edit, QtCore.Qt.Key_Return)
    QtWidgets.QApplication.processEvents()
    assert not dlg.isVisible()
    assert called == ["beta"]

    # Esc closes without firing action
    dlg.open_with(entries)
    QtWidgets.QApplication.processEvents()
    assert dlg.isVisible()
    QtTest.QTest.keyClick(dlg.search_edit, QtCore.Qt.Key_Escape)
    QtWidgets.QApplication.processEvents()
    assert not dlg.isVisible()
    assert called == ["beta"]
    dlg.deleteLater()


# --------------------------------------------------------------------------- #
# 4. Keyboard Shortcuts Cheat Sheet
# --------------------------------------------------------------------------- #

def test_shortcuts_dialog_collects_both_sources(win):
    groups = shortcuts_dialog.collect_shortcuts(win)
    flat_labels = [lbl for _cat, rows in groups for _k, lbl in rows]

    # Global _setup_shortcuts bindings
    assert "Command palette" in flat_labels
    assert "Find peaks" in flat_labels
    assert "Undo" in flat_labels
    # '+' and '=' zoom-in alias should be deduplicated to a single row
    assert flat_labels.count("Zoom in") == 1

    # Menu QAction accelerators
    assert "Open imzML…" in flat_labels
    assert "Export…" in flat_labels
    assert "Keyboard shortcuts…" in flat_labels

    # HTML renders <kbd> tags in both dark and light mode
    html_dark = shortcuts_dialog.build_shortcuts_html(win, dark=True)
    html_light = shortcuts_dialog.build_shortcuts_html(win, dark=False)
    assert "<kbd" in html_dark and "<kbd" in html_light
    assert html_dark != html_light

    # Dialog opens cleanly from _show_shortcuts
    dlg = win._show_shortcuts()
    assert dlg.isVisible()
    assert "Keyboard shortcuts" in dlg.windowTitle()
    dlg.close()


# --------------------------------------------------------------------------- #
# 5. MainWindow Ergonomics: Quick Search pill, Theme toggle, Drag-and-drop
# --------------------------------------------------------------------------- #

def test_top_bar_quick_search_and_theme_toggle(win):
    assert hasattr(win, "b_quick_search")
    assert hasattr(win, "b_theme_toggle")

    # Clicking quick search opens the command palette
    win.b_quick_search.click()
    QtWidgets.QApplication.processEvents()
    assert getattr(win, "_command_palette", None) is not None
    assert win._command_palette.isVisible()
    win._command_palette.reject()

    # One-click theme toggle flips between dark and light and updates tooltip + menu
    start_mode = win._current_theme_mode()
    expected_next = "light" if start_mode == "dark" else "dark"
    win.b_theme_toggle.click()
    QtWidgets.QApplication.processEvents()
    assert win._current_theme_mode() == expected_next
    assert win._appearance_actions[expected_next].isChecked()
    if expected_next == "light":
        assert "dark" in win.b_theme_toggle.toolTip().lower()
    else:
        assert "light" in win.b_theme_toggle.toolTip().lower()

    # Toggle back
    win.b_theme_toggle.click()
    QtWidgets.QApplication.processEvents()
    assert win._current_theme_mode() == start_mode


def test_drag_and_drop_file_opening(win, monkeypatch, tmp_path):
    assert win.acceptDrops()

    loaded = []
    monkeypatch.setattr(win, "_load_path", lambda p: loaded.append(("imzml", p)))
    monkeypatch.setattr(win, "_load_table_path", lambda p: loaded.append(("table", p)))
    monkeypatch.setattr(win, "_open_session_path", lambda p: loaded.append(("session", p)))

    def _make_drop(path_str):
        mime = QtCore.QMimeData()
        mime.setUrls([QtCore.QUrl.fromLocalFile(path_str)])
        enter_ev = QtGui.QDragEnterEvent(
            QtCore.QPoint(10, 10), QtCore.Qt.CopyAction, mime,
            QtCore.Qt.LeftButton, QtCore.Qt.NoModifier,
        )
        drop_ev = QtGui.QDropEvent(
            QtCore.QPointF(10, 10), QtCore.Qt.CopyAction, mime,
            QtCore.Qt.LeftButton, QtCore.Qt.NoModifier,
        )
        return mime, enter_ev, drop_ev

    # Unsupported file is ignored
    _mime, enter_ev, _ = _make_drop(str(tmp_path / "photo.png"))
    win.dragEnterEvent(enter_ev)
    assert not enter_ev.isAccepted()

    # Supported files are accepted and routed correctly
    for fname, kind in [("slide.imzML", "imzml"), ("peaks.csv", "table"), ("saved.json", "session")]:
        fpath = str(tmp_path / fname)
        _mime, enter_ev, drop_ev = _make_drop(fpath)
        win.dragEnterEvent(enter_ev)
        assert enter_ev.isAccepted()
        win.dropEvent(drop_ev)
        assert drop_ev.isAccepted()
        assert loaded[-1] == (kind, fpath)
