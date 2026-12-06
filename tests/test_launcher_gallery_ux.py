"""UX & contrast tests for the modernized Startup Launcher and Analyze Gallery."""
from __future__ import annotations

import time
import pytest
from PySide6 import QtCore, QtGui, QtWidgets

from smile_msi import session
from smile_msi.gui import common, gallery, launcher


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


class _GalleryHost(QtWidgets.QWidget, gallery.GalleryMixin):
    """Minimal host for GalleryMixin so gallery tests run fast and standalone."""

    def __init__(self):
        super().__init__()
        self.tabs = QtWidgets.QTabWidget(self)
        self.ds = None
        self.peaks = []
        self.regions = []
        self.seg = None
        self.active_mz = None
        self.last_stats = None
        self._tab_gallery()

    def _region_pixel_mask(self, rg):
        return rg.get("mask")

    def _seg_region_of(self, cl):
        return None

    def _drop_nested_children(self, regions):
        return regions

    def reveal_view(self, label):
        self._last_revealed = label

    def open_analysis(self, dlg):
        self._last_dialog = dlg


def _rel_lum(hex_color: str) -> float:
    c = QtGui.QColor(hex_color)
    ch = []
    for v in (c.redF(), c.greenF(), c.blueF()):
        ch.append(v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4)
    return 0.2126 * ch[0] + 0.7152 * ch[1] + 0.0722 * ch[2]


def _contrast_ratio(fg: str, bg: str) -> float:
    l1, l2 = _rel_lum(fg), _rel_lum(bg)
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


def _sample_sessions():
    now = time.time()
    return [
        {"name": "Brain_Section_A", "path": "/tmp/brain_a.json", "n_pixels": 4200, "n_features": 120, "mtime": now - 60},
        {"name": "Liver_Control_B", "path": "/tmp/liver_b.json", "n_pixels": 3100, "n_features": 85, "mtime": now - 3600},
        {"name": "Kidney_Treated_C", "path": "/tmp/kidney_c.json", "n_pixels": 5000, "n_features": 140, "mtime": now - 86400},
    ]


# --------------------------------------------------------------------------- #
# Startup Launcher tests
# --------------------------------------------------------------------------- #

def test_launcher_layout_and_no_hardcoded_gray(app, monkeypatch):
    monkeypatch.setattr(session, "list_managed", _sample_sessions)
    dlg = launcher.StartupDialog()
    assert dlg.minimumWidth() >= 560
    assert dlg.acceptDrops()
    m = dlg.layout().contentsMargins()
    assert m.left() == 20 and m.top() == 20 and m.right() == 20

    # No hardcoded HTML gray styling in any label
    for lbl in dlg.findChildren(QtWidgets.QLabel):
        assert "color:gray" not in lbl.text().lower()
        assert "color: gray" not in lbl.text().lower()

    # Search box configured properly
    assert dlg.search.placeholderText() == "Filter recent samples…"
    assert dlg.search.isClearButtonEnabled()
    assert not dlg.search.isHidden()
    assert dlg.list.count() == 3
    assert dlg._b_open is not None and dlg._b_open.objectName() == "primaryAction"
    dlg.close()


def test_launcher_empty_sessions_hides_search_and_promotes_open_dataset(app, monkeypatch):
    monkeypatch.setattr(session, "list_managed", lambda: [])
    dlg = launcher.StartupDialog()
    assert dlg.search.isHidden()
    assert dlg._b_open is None
    primaries = [b for b in dlg.findChildren(QtWidgets.QPushButton) if b.objectName() == "primaryAction"]
    assert len(primaries) == 1
    assert "Open dataset" in primaries[0].text()
    dlg.close()


def test_launcher_search_filter_and_keyboard_flow(app, monkeypatch):
    monkeypatch.setattr(session, "list_managed", _sample_sessions)
    dlg = launcher.StartupDialog()
    dlg.show()

    # Typing filters list and auto-selects first visible match
    dlg.search.setText("liver")
    visible = [i for i in range(dlg.list.count()) if not dlg.list.item(i).isHidden()]
    assert visible == [1]
    assert dlg.list.currentRow() == 1
    assert dlg._b_open.isEnabled()

    # Unmatched query disables primary open button
    dlg.search.setText("nonexistent_xyz")
    assert all(dlg.list.item(i).isHidden() for i in range(dlg.list.count()))
    assert not dlg._b_open.isEnabled()

    # Clearing restores all rows and enables open button
    dlg.search.clear()
    assert all(not dlg.list.item(i).isHidden() for i in range(dlg.list.count()))
    assert dlg.list.currentRow() == 0
    assert dlg._b_open.isEnabled()

    # Down/Up in search box navigates list selection
    down_ev = QtGui.QKeyEvent(QtCore.QEvent.KeyPress, QtCore.Qt.Key_Down, QtCore.Qt.NoModifier)
    QtWidgets.QApplication.sendEvent(dlg.search, down_ev)
    assert dlg.list.currentRow() == 1
    QtWidgets.QApplication.sendEvent(dlg.search, down_ev)
    assert dlg.list.currentRow() == 2
    up_ev = QtGui.QKeyEvent(QtCore.QEvent.KeyPress, QtCore.Qt.Key_Up, QtCore.Qt.NoModifier)
    QtWidgets.QApplication.sendEvent(dlg.search, up_ev)
    assert dlg.list.currentRow() == 1

    # Enter in search box opens selected sample immediately
    ret_ev = QtGui.QKeyEvent(QtCore.QEvent.KeyPress, QtCore.Qt.Key_Return, QtCore.Qt.NoModifier)
    QtWidgets.QApplication.sendEvent(dlg.search, ret_ev)
    assert dlg.result() == QtWidgets.QDialog.Accepted
    assert dlg.result_action == ("session", "/tmp/liver_b.json")
    dlg.close()


def test_launcher_enter_in_list_opens_selected(app, monkeypatch):
    monkeypatch.setattr(session, "list_managed", _sample_sessions)
    dlg = launcher.StartupDialog()
    dlg.list.setCurrentRow(2)
    ret_ev = QtGui.QKeyEvent(QtCore.QEvent.KeyPress, QtCore.Qt.Key_Return, QtCore.Qt.NoModifier)
    QtWidgets.QApplication.sendEvent(dlg.list, ret_ev)
    assert dlg.result() == QtWidgets.QDialog.Accepted
    assert dlg.result_action == ("session", "/tmp/kidney_c.json")
    dlg.close()


@pytest.mark.parametrize("filename,expected_kind", [
    ("/tmp/slide1.imzML", "dataset"),
    ("/tmp/peaks.csv", "dataset"),
    ("/tmp/peaks.tsv", "dataset"),
    ("/tmp/peaks.txt", "dataset"),
    ("/tmp/saved.json", "session"),
])
def test_launcher_drag_and_drop_supported_files(app, monkeypatch, filename, expected_kind):
    monkeypatch.setattr(session, "list_managed", lambda: [])
    dlg = launcher.StartupDialog()
    mime = QtCore.QMimeData()
    mime.setUrls([QtCore.QUrl.fromLocalFile(filename)])

    enter = QtGui.QDragEnterEvent(
        QtCore.QPoint(10, 10), QtCore.Qt.CopyAction, mime, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier)
    dlg.dragEnterEvent(enter)
    assert enter.isAccepted()

    drop = QtGui.QDropEvent(
        QtCore.QPointF(10, 10), QtCore.Qt.CopyAction, mime, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier)
    dlg.dropEvent(drop)
    assert drop.isAccepted()
    assert dlg.result() == QtWidgets.QDialog.Accepted
    assert dlg.result_action == (expected_kind, filename)
    dlg.close()


def test_launcher_drag_and_drop_rejects_unsupported(app, monkeypatch):
    monkeypatch.setattr(session, "list_managed", lambda: [])
    dlg = launcher.StartupDialog()
    mime = QtCore.QMimeData()
    mime.setUrls([QtCore.QUrl.fromLocalFile("/tmp/photo.png")])

    enter = QtGui.QDragEnterEvent(
        QtCore.QPoint(10, 10), QtCore.Qt.CopyAction, mime, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier)
    dlg.dragEnterEvent(enter)
    assert not enter.isAccepted()

    drop = QtGui.QDropEvent(
        QtCore.QPointF(10, 10), QtCore.Qt.CopyAction, mime, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier)
    dlg.dropEvent(drop)
    assert not drop.isAccepted()
    assert dlg.result_action == ("fresh", None)
    dlg.close()


# --------------------------------------------------------------------------- #
# Analyze Gallery tests
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("theme_mode", ["light", "dark"])
def test_gallery_card_wcag_contrast(app, theme_mode):
    pal = common._dark_palette() if theme_mode == "dark" else common._light_palette()
    c = gallery._card_colors(pal)

    # Enabled card text on fill & hover fill: WCAG AA >= 4.5:1
    assert _contrast_ratio(c["title"], c["fill"]) >= 4.5
    assert _contrast_ratio(c["desc"], c["fill"]) >= 4.5
    assert _contrast_ratio(c["title"], c["fill_hover"]) >= 4.5

    # Disabled card text & reason on off_fill: legible >= 4.5:1
    assert _contrast_ratio(c["off_title"], c["off_fill"]) >= 4.5
    assert _contrast_ratio(c["off_desc"], c["off_fill"]) >= 4.0
    assert _contrast_ratio(c["off_reason"], c["off_fill"]) >= 4.5

    # Status pill contrast: WCAG AA >= 4.5:1
    assert _contrast_ratio(c["badge_ready_fg"], c["badge_ready_bg"]) >= 4.5
    assert _contrast_ratio(c["badge_off_fg"], c["badge_off_bg"]) >= 4.5

    # QSS includes left accent stripe on enabled cards
    qss = gallery._card_qss(c)
    assert "border-left: 3px solid" in qss


def test_gallery_card_badge_and_cursor_follow_enabled(app):
    card = gallery._GalleryCard("PCA", "Principal component analysis over features")
    assert card.isEnabled()
    assert card.status_badge.text() == "Ready"
    assert card.cursor().shape() == QtCore.Qt.PointingHandCursor

    card.setEnabled(False)
    assert card.status_badge.text() == "Needs …"
    assert card.cursor().shape() == QtCore.Qt.ArrowCursor

    card.setEnabled(True)
    assert card.status_badge.text() == "Ready"
    assert card.cursor().shape() == QtCore.Qt.PointingHandCursor
    card.close()


def test_gallery_search_and_ready_only_filter(app):
    host = _GalleryHost()

    assert isinstance(host.gallery_search, QtWidgets.QLineEdit)
    assert host.gallery_search.placeholderText() == "Search analyses…"
    assert host.gallery_search.isClearButtonEnabled()
    assert isinstance(host.gallery_ready_only, QtWidgets.QToolButton)
    assert host.gallery_ready_only.isCheckable()
    assert host.gallery_ready_only.text() == "Ready only"

    # Give host a dataset (no peaks yet): find_peaks is ready, pca needs peaks
    class _DummyDS:
        n_pixels = 100

    host.ds = _DummyDS()
    host._refresh_gallery()

    # Search narrows visible cards and auto-hides empty category headers
    host.gallery_search.setText("PCA")
    visible_cards = [(sd, c) for sd, c, _ in host._gallery_cards if not c.isHidden()]
    assert any(sd.id == "pca" for sd, _ in visible_cards)
    assert len(visible_cards) < len(host._gallery_cards)

    for header, section_cards in host._gallery_sections:
        expected_vis = any(not c.isHidden() for c in section_cards)
        assert (not header.isHidden()) == expected_vis

    # Unmatched search hides all headers and shows empty-state note
    host.gallery_search.setText("zzzz_no_such_analysis_999")
    assert all(c.isHidden() for _, c, _ in host._gallery_cards)
    assert all(h.isHidden() for h, _ in host._gallery_sections)
    assert not host._gallery_empty.isHidden()

    # Clear search restores cards and hides empty-state note
    host.gallery_search.clear()
    assert host._gallery_empty.isHidden()
    assert any(not c.isHidden() for _, c, _ in host._gallery_cards)

    # Ready-only hides every disabled card and keeps only enabled ones
    host.gallery_ready_only.setChecked(True)
    visible_ready = [(sd, c) for sd, c, _ in host._gallery_cards if not c.isHidden()]
    assert len(visible_ready) > 0
    assert all(c.isEnabled() for _, c in visible_ready)
    assert any(sd.id == "find_peaks" for sd, _ in visible_ready)
    assert all(sd.id != "pca" for sd, _ in visible_ready)
    for header, section_cards in host._gallery_sections:
        expected_vis = any(not c.isHidden() for c in section_cards)
        assert (not header.isHidden()) == expected_vis

    host.gallery_ready_only.setChecked(False)
    host.close()
