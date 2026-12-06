"""Canonical action → icon vocabulary for the whole app.

This is the single source of truth that makes the SAME action look the SAME on every
tab (the recurring "download is ⤓ here but a plain 'Export…' there" inconsistency).
It mirrors the centralize-don't-one-off rule already used for ``ACCENT`` / ``colormap()``
/ ``eye_icon()`` in :mod:`smile_msi.gui.common`.

How it works
------------
* :func:`icon` resolves a canonical *action name* (``"export"``, ``"run"`` …) to a
  themed :class:`QIcon`, backed by `qtawesome <https://github.com/spyder-ide/qtawesome>`_
  (Font Awesome 6) and recoloured to the live palette so glyphs read in light *and* dark.
* If qtawesome is not installed the app still runs: :func:`icon` degrades to a pixmap
  painted from the action's **unicode fallback glyph** (the very glyphs the app used
  before — ⤓ ▶ ＋ …), so nothing goes blank.
* qtawesome is imported **lazily** (first :func:`icon` call, when a tab is built) so it
  never weighs on app startup — consistent with the lazy-GUI-import perf work.

Placement convention (so an action lives in the *same place* on every screen)
-----------------------------------------------------------------------------
* The icon sits on the **leading (left) edge** of its button — automatic via
  ``setIcon`` / ``ToolButtonTextBesideIcon``. Never trail an action icon.
* In a control row, order reads left→right: **primary run/apply → constructive
  (add / save / export) → navigation → destructive (delete / remove)**, with the
  **"More ▾" overflow and the "?" glossary help pinned to the far right**.
* Compact, universally-understood verbs (export ⤓, refresh ↺, remove ✕) are
  **icon-only** tool buttons (always with a tooltip + accessibleName); labelled
  actions keep **text + a leading icon**.
"""

from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets

# --------------------------------------------------------------------------- #
# The vocabulary — ONE table. Each canonical action maps to (qtawesome id,
# unicode fallback). Change an icon for the whole app by editing one row here.
# Synonyms are deliberately collapsed (download/export/save-image → "export";
# open/load/import-data → "open") so the same intent always renders the same.
# --------------------------------------------------------------------------- #
SPEC: dict[str, tuple[str, str]] = {
    # data out / in
    "export":   ("fa6s.download",           "⤓"),   # ⤓  the #1 icon (download/export/save-image)
    "save":     ("fa6s.floppy-disk",        "⤓"),   # persist into the app's own store
    "open":     ("fa6s.folder-open",        "\U0001F4C2"),  # 📂 open/load a dataset/session
    "import":   ("fa6s.file-import",        "\U0001F4C2"),  # pull in a reference library
    # compute / discovery
    "run":      ("fa6s.play",               "▶"),   # ▶  (== old RUN_GLYPH) execute now
    "find":     ("fa6s.magnifying-glass",   "\U0001F50D"),  # 🔍 discover/search/highlight
    "analysis": ("fa6s.flask",              "⚗"),  # ⚗ open an analysis/stats config page (NOT a folder)
    "pick":     ("fa6s.list-check",         "☑"),  # ☑ choose a subset from a list (regions/groups to scope an analysis)
    # object lifecycle
    "add":      ("fa6s.plus",               "＋"),   # ＋ create/append a new item
    "delete":   ("fa6s.trash-can",          "\U0001F5D1"),  # 🗑 irreversibly destroy (pair with confirm()/danger)
    "remove":   ("fa6s.xmark",              "✕"),   # ✕  reversibly detach/clear from a view
    "close":    ("fa6s.xmark",              "✕"),   # dismiss a dialog/panel
    "merge":    ("fa6s.code-merge",         "⨝"),   # combine existing items into one
    # configure
    "settings": ("fa6s.gear",               "⚙"),   # ⚙ open a config / colour / rename dialog
    "rename":   ("fa6s.pen",                "✎"),   # rename in place (opt. alt to settings)
    "copy":     ("fa6s.copy",               "⧉"),   # copy to clipboard
    # affordances / markers
    "help":     ("fa6s.circle-question",    "?"),        # glossary / about / guide
    "menu":     ("fa6s.chevron-down",       "▾"),   # ▾ (== old MENU_GLYPH) this button drops a menu
    "submenu":  ("fa6s.chevron-right",      "▸"),   # ▸ opens a submenu
    "overflow": ("fa6s.ellipsis",           "»"),   # » / ... compact overflow of extra actions
    "refresh":  ("fa6s.arrow-rotate-right", "↺"),   # ↺ recompute / reset-to-default / fit / reload
    "expand":   ("fa6s.angles-right",       "▸"),   # expand a composite into its parts
    "zoom-in":  ("fa6s.magnifying-glass-plus",  "＋"),  # increase magnification (NOT "add")
    "zoom-out": ("fa6s.magnifying-glass-minus", "－"),  # decrease magnification (NOT "remove"/✕)
    # navigation / reorder
    "navigate": ("fa6s.arrow-right",        "→"),   # → go-to / send-to another view
    "up":       ("fa6s.arrow-up",           "↑"),   # ↑ reorder up
    "down":     ("fa6s.arrow-down",         "↓"),   # ↓ reorder down
    # appearance / productivity
    "sun":      ("fa6s.sun",                "☀"),   # ☀ light theme toggle
    "moon":     ("fa6s.moon",               "☾"),   # ☾ dark theme toggle
    "keyboard": ("fa6s.keyboard",           "⌨"),   # ⌨ keyboard shortcuts dialog
    "sparkles": ("fa6s.wand-magic-sparkles", "✦"),  # ✦ smart / AI / auto-suggest action
    "command":  ("fa6s.terminal",           "⌘"),   # ⌘ command palette
    "bolt":     ("fa6s.bolt",               "⚡"),   # ⚡ quick action
    "queue":    ("fa6s.layer-group",        "☰"),   # ☰ analysis job queue
    "eye":      ("fa6s.eye",                "◉"),   # ◉ show / visibility
    "trace":    ("fa6s.chart-line",         "∿"),   # ∿ spectrum traces manager
    "palette":  ("fa6s.palette",            "◐"),   # ◐ colour palette presets
    "fit":      ("fa6s.expand",             "⤢"),   # ⤢ fit image to viewport
    "search":   ("fa6s.magnifying-glass",   "\U0001F50D"),  # 🔍 search / command palette input
}

# Cache resolved icons per (name, colour) — qtawesome rendering and the fallback
# painter both cost a little, and the same handful of icons are reused on every tab.
# Cleared by on_theme_changed() so a live Light/Dark switch recolours every icon.
_CACHE: dict[tuple[str, str], QtGui.QIcon] = {}

_qta = None              # the qtawesome module once imported (lazily)
_qta_tried = False       # so a failed/absent import is attempted only once


def _qta_mod():
    """Import qtawesome lazily and at most once (protects app startup time)."""
    global _qta, _qta_tried
    if not _qta_tried:
        _qta_tried = True
        try:
            import qtawesome as _m
            _qta = _m
        except Exception:                       # noqa: BLE001 — absence is a supported mode
            _qta = None
    return _qta


def glyph(name: str) -> str:
    """The unicode fallback glyph for an action — for text contexts / no-qtawesome builds.

    e.g. ``glyph("run") == "▶"``. Used to keep ``RUN_GLYPH`` / ``MENU_GLYPH`` defined as a
    single vocabulary and to seed a tool button's fallback text."""
    spec = SPEC.get(name)
    return spec[1] if spec else ""


def _fg_color() -> str:
    """The current palette's icon ink — matches ButtonText 1:1 so toolbar icons and
    labels share identical visual weight in both Dark and Light modes."""
    app = QtWidgets.QApplication.instance()
    if app is None:
        return "#888888"
    return app.palette().color(QtGui.QPalette.ButtonText).name()


def _accent() -> str:
    """The app accent (selection green). Imported lazily to avoid a common↔icons cycle."""
    try:
        from .common import ACCENT
        return ACCENT
    except Exception:                           # noqa: BLE001
        return "#4FA56B"


def _glyph_icon(ch: str, color: str, size: int = 18) -> QtGui.QIcon:
    """Paint a unicode glyph into a transparent pixmap — the no-qtawesome fallback, so an
    icon-only button still shows its symbol instead of going blank."""
    pm = QtGui.QPixmap(size, size)
    pm.fill(QtCore.Qt.transparent)
    p = QtGui.QPainter(pm)
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    p.setRenderHint(QtGui.QPainter.TextAntialiasing)
    p.setPen(QtGui.QColor(color))
    f = p.font()
    f.setPixelSize(int(size * 0.82))
    p.setFont(f)
    p.drawText(pm.rect(), QtCore.Qt.AlignCenter, ch)
    p.end()
    return QtGui.QIcon(pm)


def _disabled_color() -> str:
    app = QtWidgets.QApplication.instance()
    if app is None:
        return "#777777"
    return app.palette().color(QtGui.QPalette.Disabled, QtGui.QPalette.ButtonText).name()


def _glyph_pixmap(ch: str, color: str, width: int, height: int, dpr: float = 1.0) -> QtGui.QPixmap:
    """Paint a unicode glyph into a transparent HiDPI pixmap (no-qtawesome fallback)."""
    pw, ph = max(1, round(width * dpr)), max(1, round(height * dpr))
    pm = QtGui.QPixmap(pw, ph)
    pm.setDevicePixelRatio(dpr)
    pm.fill(QtCore.Qt.transparent)
    p = QtGui.QPainter(pm)
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    p.setRenderHint(QtGui.QPainter.TextAntialiasing)
    p.setPen(QtGui.QColor(color))
    f = p.font()
    f.setPixelSize(max(6, int(min(width, height) * 0.82)))
    p.setFont(f)
    p.drawText(QtCore.QRect(0, 0, width, height), QtCore.Qt.AlignCenter, ch)
    p.end()
    return pm


def _raw_icon(name: str, col: str) -> QtGui.QIcon:
    """Resolve and cache the concrete qtawesome/glyph QIcon for ``(name, col)``."""
    key = (name, col)
    hit = _CACHE.get(key)
    if hit is not None:
        return hit
    qid, fallback = SPEC[name]
    qta = _qta_mod()
    if qta is not None:
        try:
            ico = qta.icon(qid, color=col)
        except Exception:                       # noqa: BLE001 — bad id / no app yet → fall back
            ico = QtGui.QIcon(_glyph_pixmap(fallback, col, 18, 18))
    else:
        ico = QtGui.QIcon(_glyph_pixmap(fallback, col, 18, 18))
    _CACHE[key] = ico
    return ico


class _ThemedIconEngine(QtGui.QIconEngine):
    """Dynamic, HiDPI-aware QIconEngine that resolves ink colour from the *live*
    QApplication palette at paint time.

    Every button, menu action, tab, combo, or list item carrying this icon automatically
    re-tints on a live Light ↔ Dark switch with zero widget walking and zero dangling
    references."""

    def __init__(self, name: str, *, color: str | None = None, active: bool = False):
        super().__init__()
        self._name = name
        self._fixed_color = color
        self._active = active

    def clone(self) -> "_ThemedIconEngine":
        return _ThemedIconEngine(self._name, color=self._fixed_color, active=self._active)

    def _color_for(self, mode: QtGui.QIcon.Mode, state: QtGui.QIcon.State) -> str:
        if self._fixed_color is not None:
            return self._fixed_color
        if mode == QtGui.QIcon.Mode.Disabled:
            return _disabled_color()
        if self._active or state == QtGui.QIcon.State.On:
            return _accent()
        return _fg_color()

    def _render_pixmap(self, size: QtCore.QSize, mode: QtGui.QIcon.Mode,
                       state: QtGui.QIcon.State, dpr: float = 1.0) -> QtGui.QPixmap:
        w, h = size.width(), size.height()
        if w <= 0 or h <= 0:
            return QtGui.QPixmap()
        col = self._color_for(mode, state)
        dpr = max(1.0, float(dpr or 1.0))
        raw = _raw_icon(self._name, col)
        phys = QtCore.QSize(max(1, round(w * dpr)), max(1, round(h * dpr)))
        pm = raw.pixmap(phys, QtGui.QIcon.Mode.Normal, state)
        if pm.isNull():
            pm = _glyph_pixmap(SPEC[self._name][1], col, w, h, dpr=dpr)
        else:
            pm.setDevicePixelRatio(dpr)
        return pm

    def pixmap(self, size: QtCore.QSize, mode: QtGui.QIcon.Mode,
               state: QtGui.QIcon.State) -> QtGui.QPixmap:
        return self._render_pixmap(size, mode, state, dpr=1.0)

    def paint(self, painter: QtGui.QPainter, rect: QtCore.QRect,
              mode: QtGui.QIcon.Mode, state: QtGui.QIcon.State) -> None:
        if rect.isEmpty() or rect.width() <= 0 or rect.height() <= 0:
            return
        dev = painter.device()
        dpr = dev.devicePixelRatioF() if dev is not None else 1.0
        pm = self._render_pixmap(rect.size(), mode, state, dpr=dpr)
        if not pm.isNull():
            painter.drawPixmap(rect, pm)


# Dynamic wrapper icons — bounded by SPEC size (fixed set of action names)
_ICON_CACHE: dict[tuple[str, str | None, bool], QtGui.QIcon] = {}


def icon(name: str, *, color: str | None = None, active: bool = False) -> QtGui.QIcon:
    """Resolve a canonical action *name* to a live-themed :class:`QIcon`.

    ``color`` forces a fixed hex colour; ``active=True`` tints with the accent (for a
    toggled-on / current state); otherwise the icon resolves the active palette's ink
    colour dynamically at paint time (and dims automatically when disabled). Unknown names
    return a null icon (callers no-op on a null icon)."""
    if name not in SPEC:
        return QtGui.QIcon()
    key = (name, color, bool(active))
    hit = _ICON_CACHE.get(key)
    if hit is not None:
        return hit
    ico = QtGui.QIcon(_ThemedIconEngine(name, color=color, active=active))
    _ICON_CACHE[key] = ico
    return ico


def on_theme_changed() -> None:
    """Drop cached rendered glyphs so the next paint resolves the new palette cleanly.

    Call from :func:`smile_msi.gui.common.set_theme` (the live Light/Dark switch) — every
    live widget backed by :class:`_ThemedIconEngine` automatically re-tints on repaint."""
    _CACHE.clear()
