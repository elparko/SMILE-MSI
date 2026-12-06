"""Tests for the modernized visual design system, shared widgets, icons, and toasts."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")

from PySide6 import QtCore, QtGui, QtWidgets  # noqa: E402

from smile_msi.gui import common, icons  # noqa: E402
from smile_msi.gui.loading import LoadingWindow  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _rel_luminance(color: QtGui.QColor) -> float:
    def _chan(v: float) -> float:
        return v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4

    r, g, b = color.redF(), color.greenF(), color.blueF()
    return 0.2126 * _chan(r) + 0.7152 * _chan(g) + 0.0722 * _chan(b)


def _contrast_ratio(fg: QtGui.QColor, bg: QtGui.QColor) -> float:
    l1, l2 = _rel_luminance(fg), _rel_luminance(bg)
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


def test_public_design_system_symbols_preserved():
    for name in (
        "ACCENT",
        "ACCENT_HOVER",
        "ACCENT_PRESSED",
        "DANGER",
        "MUTED_FG",
        "MUTED_QSS",
        "ION_CANVAS_BG",
        "PALETTE",
        "THEME_MODES",
        "DEFAULT_THEME",
        "set_theme",
        "apply_theme",
        "retheme_open_plots",
        "ControlBar",
        "button",
        "primary_button",
        "show_toast",
    ):
        assert hasattr(common, name), f"Missing public symbol common.{name}"


@pytest.mark.parametrize("mode", ["dark", "light"])
def test_theme_palette_wcag_contrast(app, mode):
    pal = common._dark_palette() if mode == "dark" else common._light_palette()
    pairs = [
        (QtGui.QPalette.WindowText, QtGui.QPalette.Window, 7.0),
        (QtGui.QPalette.Text, QtGui.QPalette.Base, 7.0),
        (QtGui.QPalette.ButtonText, QtGui.QPalette.Button, 7.0),
        (QtGui.QPalette.ToolTipText, QtGui.QPalette.ToolTipBase, 7.0),
        (QtGui.QPalette.PlaceholderText, QtGui.QPalette.Window, 4.5),
        (QtGui.QPalette.PlaceholderText, QtGui.QPalette.Base, 4.5),
    ]
    for fg_role, bg_role, min_ratio in pairs:
        ratio = _contrast_ratio(pal.color(fg_role), pal.color(bg_role))
        assert ratio >= min_ratio, (
            f"{mode} theme contrast for {fg_role} on {bg_role} is {ratio:.2f} (< {min_ratio})"
        )


@pytest.mark.parametrize("mode", ["dark", "light"])
def test_apply_theme_sets_modern_qss_and_widgets_polish(app, mode):
    common.set_theme(app, mode)
    qss = app.styleSheet()
    required_selectors = [
        "QTabBar::tab",
        "QTabWidget::pane",
        "QPushButton",
        "QToolButton",
        'QToolButton[autoRaise="true"]',
        "QPushButton#primaryAction",
        "QPushButton#dangerAction",
        "QToolButton#menuButton",
        "QToolButton#glossaryHelp",
        "QLineEdit",
        "QSpinBox",
        "QDoubleSpinBox",
        "QPlainTextEdit",
        "QTextEdit",
        "QScrollBar:vertical",
        "QScrollBar:horizontal",
        "QSlider::groove:horizontal",
        "QSlider::handle:horizontal",
        "QMenuBar",
        "QMenu",
        "QToolTip",
        "QSplitter::handle",
        "QStatusBar::item",
        "QProgressBar",
        "QGroupBox",
        "QTreeView",
        "QListView",
        "QTableView",
        "QCheckBox::indicator",
        "QRadioButton::indicator",
        "QComboBox",
    ]
    for sel in required_selectors:
        assert sel in qss, f"Expected selector {sel!r} in stylesheet for {mode}"
    assert common.ACCENT in qss

    # Construct a representative widget set to verify QSS applies cleanly
    host = QtWidgets.QWidget()
    lay = QtWidgets.QVBoxLayout(host)
    lay.addWidget(common.primary_button("Run"))
    lay.addWidget(common.button("Delete", danger=True))
    lay.addWidget(common.menu_button("More", [("One", lambda: None)]))
    lay.addWidget(common.tool_button(name="export", tooltip="Export"))
    lay.addWidget(QtWidgets.QLineEdit("hello"))
    lay.addWidget(QtWidgets.QComboBox())
    lay.addWidget(QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal))
    cb = QtWidgets.QCheckBox("Checked")
    cb.setChecked(True)
    lay.addWidget(cb)
    rb = QtWidgets.QRadioButton("Radio")
    rb.setChecked(True)
    lay.addWidget(rb)
    tabs = QtWidgets.QTabWidget()
    tabs.addTab(QtWidgets.QWidget(), "First")
    tabs.addTab(QtWidgets.QWidget(), "Second")
    lay.addWidget(tabs)
    host.ensurePolished()
    host.deleteLater()

    # Reset back to default theme at the end
    common.set_theme(app, common.DEFAULT_THEME)


def test_show_toast_lifecycle_and_levels(app):
    win = QtWidgets.QMainWindow()
    win.resize(640, 400)
    win.statusBar().showMessage("Ready")

    toast = common.show_toast(win, "Saved workspace", level="success", duration_ms=5000)
    assert toast is not None
    assert toast.text() == "Saved workspace"
    assert toast.level == "success"
    assert toast.testAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents)
    assert toast.testAttribute(QtCore.Qt.WidgetAttribute.WA_ShowWithoutActivating)
    # Anchored toward bottom-right of parent
    assert toast.x() > win.width() // 2
    assert toast.y() > win.height() // 2

    # Replacing an active toast should dismiss the first cleanly
    toast2 = common.show_toast(win, "Check warning", level="warning", duration_ms=5000)
    assert toast2 is not None
    assert toast2.level == "warning"
    assert win._smile_active_toast is toast2

    # Unknown level gracefully falls back to "info"
    toast3 = common.show_toast(win, "Fallback", level="unknown", duration_ms=0)
    assert toast3 is not None
    assert toast3.level == "info"
    toast3.dismiss()

    # Parentless toast is also safe in offscreen mode
    standalone = common.show_toast(None, "Detached", level="error", duration_ms=0)
    assert standalone is not None
    assert standalone.level == "error"
    standalone.dismiss()
    win.deleteLater()


def test_new_icons_exist_and_render(app):
    for name in ("sun", "moon", "keyboard", "sparkles", "command", "bolt", "search"):
        assert name in icons.SPEC, f"Missing icon spec {name!r}"
        assert icons.glyph(name), f"Missing unicode fallback for {name!r}"
        ico = icons.icon(name)
        assert not ico.isNull(), f"Icon {name!r} rendered null"


def test_loading_card_polish(app):
    dlg = LoadingWindow(
        None,
        message="Loading dataset.imzML…",
        cancelable=True,
        stages=["Reading spectra", "Priming"],
    )
    card = dlg.findChild(QtWidgets.QFrame, "loadCard")
    assert card is not None
    assert "border-radius:12px" in card.styleSheet()
    assert dlg._bar.maximumHeight() == 6
    assert common.ACCENT in dlg._bar.styleSheet()
    dlg.set_stage("Reading spectra")
    dlg.set_progress(50, 100)
    assert dlg._bar.value() == 50
    dlg.deleteLater()
