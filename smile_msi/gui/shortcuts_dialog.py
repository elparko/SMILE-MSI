"""Keyboard shortcuts cheat sheet dialog (Help ▸ Keyboard shortcuts… / Ctrl+/).

Dynamically collects bindings from BOTH:
  1. ``window._shortcut_registry`` (global ``QShortcut``s from ``_setup_shortcuts``)
  2. Live ``QAction`` accelerators in ``window.menuBar()``

Because both sources are read directly from the live window, the cheat sheet
never drifts from the real bindings.
"""
from __future__ import annotations

import html

from PySide6 import QtCore, QtGui, QtWidgets

from . import common

CATEGORY_ORDER = (
    "Navigation",
    "Peaks & features",
    "Spectrum view",
    "Regions & ROI",
    "Editing",
    "Menu commands",
)


def _format_key(keys) -> str:
    """Format a key string or Qt.Key enum into native platform text (⌘ on macOS, Ctrl on Win/Linux)."""
    seq = keys if isinstance(keys, QtGui.QKeySequence) else QtGui.QKeySequence(keys)
    text = seq.toString(QtGui.QKeySequence.NativeText)
    if not text:
        text = seq.toString(QtGui.QKeySequence.PortableText)
    return text


def _is_dark_palette() -> bool:
    app = QtWidgets.QApplication.instance()
    pal = app.palette() if app is not None else QtGui.QPalette()
    return pal.color(QtGui.QPalette.Window).lightness() < 128


def collect_shortcuts(window) -> list[tuple[str, list[tuple[str, str]]]]:
    """Collect all keyboard shortcuts from ``window``, grouped by category.

    Returns ``[(category, [(native_key_text, label), ...]), ...]``.
    """
    grouped: dict[str, list[tuple[str, str]]] = {}
    seen_pairs: set[tuple[str, str]] = set()
    seen_keys: set[str] = set()

    # 1. Global QShortcut registry from _setup_shortcuts
    registry = getattr(window, "_shortcut_registry", None)
    if registry is None and hasattr(window, "_shortcut_specs"):
        try:
            registry = window._shortcut_specs()
        except Exception:  # noqa: BLE001
            registry = []
    for item in (registry or []):
        if len(item) < 4:
            continue
        keys, _fn, label, category = item[0], item[1], item[2], item[3]
        if not label:
            continue
        key_text = _format_key(keys)
        if not key_text:
            continue
        pair = (category, label)
        if pair in seen_pairs:
            # Alias binding for the same action (e.g. '=' for '+' zoom-in)
            continue
        seen_pairs.add(pair)
        seen_keys.add(key_text)
        grouped.setdefault(category, []).append((key_text, label))

    # 2. Live QAction accelerators from menuBar()
    mbar = window.menuBar() if hasattr(window, "menuBar") else None
    if mbar is not None:
        def _walk(menu: QtWidgets.QMenu) -> None:
            # Use findChildren(QMenu) rather than QAction.menu() to avoid a PySide6/Shiboken
            # ownership bug where QAction.menu() can destroy the underlying C++ QMenu on GC.
            child_menus = menu.findChildren(
                QtWidgets.QMenu, options=QtCore.Qt.FindDirectChildrenOnly
            )
            submenu_by_action = {id(m.menuAction()): m for m in child_menus}
            for act in menu.actions():
                if act.isSeparator() or isinstance(act, QtWidgets.QWidgetAction):
                    continue
                sub = submenu_by_action.get(id(act))
                if sub is not None:
                    _walk(sub)
                    continue
                sc = act.shortcut()
                if sc.isEmpty():
                    continue
                key_text = _format_key(sc)
                label = act.text().replace("&", "").strip()
                if not key_text or not label:
                    continue
                if key_text in seen_keys:
                    continue
                seen_keys.add(key_text)
                grouped.setdefault("Menu commands", []).append((key_text, label))

        for sub in mbar.findChildren(QtWidgets.QMenu, options=QtCore.Qt.FindDirectChildrenOnly):
            _walk(sub)

    # Order categories predictably, keeping any extra custom categories at the end
    ordered: list[tuple[str, list[tuple[str, str]]]] = []
    for cat in CATEGORY_ORDER:
        rows = grouped.pop(cat, None)
        if rows:
            ordered.append((cat, rows))
    for cat, rows in grouped.items():
        if rows:
            ordered.append((cat, rows))
    return ordered


def build_shortcuts_html(window, *, dark: bool | None = None) -> str:
    """Render ``collect_shortcuts(window)`` as theme-aware HTML with ``<kbd>`` keycaps."""
    if dark is None:
        dark = _is_dark_palette()

    if dark:
        fg = "#e6edf3"
        muted = "#8b949e"
        border = "#30363d"
        kbd_bg = "#272d36"
        kbd_bd = "#48525f"
        kbd_fg = "#f0f6fc"
        cat_fg = "#7ee0a0"
        row_alt = "#22272e"
    else:
        fg = "#1f2328"
        muted = "#59636e"
        border = "#d8dee4"
        kbd_bg = "#f3f5f8"
        kbd_bd = "#c8d1da"
        kbd_fg = "#1f2328"
        cat_fg = "#246b3e"
        row_alt = "#f8fafc"

    groups = collect_shortcuts(window)
    sections_html: list[str] = []
    for category, rows in groups:
        cat_esc = html.escape(category)
        trs = []
        for idx, (key_text, label) in enumerate(rows):
            bg_attr = f" background:{row_alt};" if idx % 2 == 1 else ""
            key_esc = html.escape(key_text)
            lbl_esc = html.escape(label)
            trs.append(
                f"<tr style='{bg_attr}'>"
                f"<td style='padding:6px 10px; width:130px; white-space:nowrap;'>"
                f"<kbd style='background:{kbd_bg}; color:{kbd_fg}; border:1px solid {kbd_bd}; "
                f"border-radius:4px; padding:2px 7px; font-family:monospace; font-size:12px; "
                f"font-weight:600;'>{key_esc}</kbd></td>"
                f"<td style='padding:6px 10px; color:{fg};'>{lbl_esc}</td>"
                f"</tr>"
            )
        sections_html.append(
            f"<h3 style='color:{cat_fg}; margin:14px 0 6px 0; font-size:12px; "
            f"text-transform:uppercase; letter-spacing:0.8px;'>{cat_esc}</h3>"
            f"<table width='100%' cellspacing='0' cellpadding='0' "
            f"style='border-collapse:collapse; border:1px solid {border};'>"
            + "".join(trs)
            + "</table>"
        )

    body = "".join(sections_html) if sections_html else (
        f"<p style='color:{muted};'>No keyboard shortcuts registered.</p>"
    )
    return (
        f"<html><body style='color:{fg}; font-family:-apple-system,Segoe UI,sans-serif; "
        f"font-size:13px; margin:4px 8px;'>"
        f"<p style='color:{muted}; margin:0 0 10px 0;'>"
        f"Shortcuts work whenever the main window has focus. Press "
        f"<kbd style='background:{kbd_bg}; color:{kbd_fg}; border:1px solid {kbd_bd}; "
        f"border-radius:4px; padding:1px 5px; font-family:monospace;'>"
        f"{html.escape(_format_key('Ctrl+K'))}</kbd> any time to search views, analyses, ions, regions, and commands."
        f"</p>"
        f"{body}"
        f"</body></html>"
    )


class ShortcutsDialog(QtWidgets.QDialog):
    """Dynamic, theme-aware Keyboard Shortcuts Cheat Sheet dialog."""

    def __init__(self, parent: QtWidgets.QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("shortcutsDialog")
        self.setWindowTitle("SMILE MSI — Keyboard shortcuts")
        self.resize(580, 520)

        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(8)

        lay.addWidget(common.section_title("Keyboard shortcuts"))

        self.browser = QtWidgets.QTextBrowser(self)
        self.browser.setOpenExternalLinks(True)
        self.browser.setFrameShape(QtWidgets.QFrame.NoFrame)
        lay.addWidget(self.browser, 1)

        btn_row = QtWidgets.QHBoxLayout()
        btn_row.addStretch(1)
        b_close = QtWidgets.QPushButton("Close", self)
        b_close.clicked.connect(self.close)
        btn_row.addWidget(b_close)
        lay.addLayout(btn_row)

        self.refresh()

    def refresh(self) -> None:
        """Rebuild the shortcut table from the parent window's live bindings."""
        win = self.parentWidget()
        if win is not None:
            self.browser.setHtml(build_shortcuts_html(win))

    def changeEvent(self, event: QtCore.QEvent) -> None:  # noqa: N802
        if event.type() == QtCore.QEvent.PaletteChange:
            self.refresh()
        super().changeEvent(event)
