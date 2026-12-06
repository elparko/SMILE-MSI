"""Startup launcher — choose how to begin a SMILE MSI session.

Shown once from :func:`smile_msi.gui.main.run` (never from ``MainWindow.__init__``,
so headless tests that build the window directly are unaffected). Lists the managed
per-sample sessions newest-first and offers Open dataset / Open session / Load demo /
Start fresh. The choice is reported back via :attr:`StartupDialog.result_action` as a
``(kind, payload)`` pair — ``"session"``/``"dataset"`` carry a path, ``"demo"``/``"fresh"``
carry ``None`` — which ``run()`` dispatches. Closing the dialog ⇒ start fresh.
"""
from __future__ import annotations

import time
from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets

from .. import session
from . import common, filedialogs

LOGO_PATH = Path(__file__).resolve().parent / "assets" / "smile_msi_logo.png"

_DATASET_SUFFIXES = frozenset({".imzml", ".csv", ".tsv", ".txt"})
_SESSION_SUFFIXES = frozenset({".json"})


def _classify_drop_path(path: str) -> tuple[str, str] | None:
    """Map a dropped local file path to a launcher ``(kind, path)`` action, or ``None``."""
    suf = Path(path).suffix.lower()
    if suf in _DATASET_SUFFIXES:
        return ("dataset", path)
    if suf in _SESSION_SUFFIXES:
        return ("session", path)
    return None


def _extract_drop_action(mime_data) -> tuple[str, str] | None:
    """Return the first supported ``(kind, path)`` action from a drag/drop MIME payload."""
    if mime_data is None or not mime_data.hasUrls():
        return None
    for url in mime_data.urls():
        if url.isLocalFile():
            action = _classify_drop_path(url.toLocalFile())
            if action is not None:
                return action
    return None


def _divider() -> QtWidgets.QFrame:
    """Subtle horizontal rule separating launcher sections."""
    line = QtWidgets.QFrame()
    line.setFrameShape(QtWidgets.QFrame.HLine)
    line.setFrameShadow(QtWidgets.QFrame.Plain)
    line.setFixedHeight(1)
    line.setStyleSheet("background-color: palette(mid); border: none;")
    return line


def _relative_time(mtime) -> str:
    try:
        dt = max(0.0, time.time() - float(mtime))
    except (TypeError, ValueError):
        return ""
    for unit, secs in (("d", 86400), ("h", 3600), ("m", 60)):
        if dt >= secs:
            return f"{int(dt // secs)}{unit} ago"
    return "just now"


class StartupDialog(QtWidgets.QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("SMILE MSI")
        self.setModal(True)
        self.setMinimumWidth(560)
        self.setAcceptDrops(True)
        self.result_action = ("fresh", None)   # (kind, payload): fresh | dataset | session | demo

        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(20, 20, 20, 18)
        v.setSpacing(12)

        # --- Hero header --- #
        pix = QtGui.QPixmap(str(LOGO_PATH)) if LOGO_PATH.exists() else QtGui.QPixmap()
        if not pix.isNull():
            logo = QtWidgets.QLabel()
            logo.setAlignment(QtCore.Qt.AlignCenter)
            logo.setPixmap(pix.scaledToWidth(440, QtCore.Qt.SmoothTransformation))
            v.addWidget(logo)

        hero = QtWidgets.QVBoxLayout()
        hero.setContentsMargins(0, 0, 0, 2)
        hero.setSpacing(4)
        title = QtWidgets.QLabel("Spatial Mass Imaging of Lipid Environments")
        tf = title.font()
        tf.setBold(True)
        tf.setPointSizeF(tf.pointSizeF() + 1.5)
        title.setFont(tf)
        title.setAlignment(QtCore.Qt.AlignCenter)
        hero.addWidget(title)

        subtitle = QtWidgets.QLabel(
            "Open a sample to continue, drop an .imzML / table / .json session here, or start fresh.")
        subtitle.setStyleSheet(common.MUTED_QSS)
        subtitle.setAlignment(QtCore.Qt.AlignCenter)
        subtitle.setWordWrap(True)
        hero.addWidget(subtitle)
        v.addLayout(hero)

        v.addWidget(_divider())

        # --- Recent samples + instant filter --- #
        sessions = session.list_managed()
        self.search = QtWidgets.QLineEdit()
        self.search.setPlaceholderText("Filter recent samples…")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._filter_sessions)
        self.search.installEventFilter(self)

        self.list = QtWidgets.QListWidget()
        self.list.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.list.setAlternatingRowColors(True)
        self.list.setUniformItemSizes(True)
        self.list.setSpacing(2)
        self.list.itemDoubleClicked.connect(self._open_selected)
        self.list.currentItemChanged.connect(self._sync_open_button)
        self.list.installEventFilter(self)

        for s in sessions:
            px = f"{s['n_pixels']:,} px" if s.get("n_pixels") else "—"
            it = QtWidgets.QListWidgetItem(
                f"{s['name']}    ·    {px}  ·  {s['n_features']} features  ·  "
                f"{_relative_time(s['mtime'])}")
            it.setData(QtCore.Qt.UserRole, s["path"])
            self.list.addItem(it)

        self._b_open = None
        if sessions:
            self.list.setCurrentRow(0)
            v.addWidget(self.search)
            sec_lbl = QtWidgets.QLabel("Recent samples")
            sf = sec_lbl.font()
            sf.setBold(True)
            sec_lbl.setFont(sf)
            v.addWidget(sec_lbl)
            self.list.setToolTip(
                "Your auto-saved per-sample sessions, newest first. Double-click a row "
                "(or press Enter / 'Open selected sample') to resume that analysis.")
            self.list.setMinimumHeight(140)
            v.addWidget(self.list, 1)
        else:
            self.search.setVisible(False)
            hint = QtWidgets.QLabel(
                "No saved samples yet — open or drop a dataset (.imzML, CSV/TSV/TXT) to begin.")
            hint.setStyleSheet(common.MUTED_QSS)
            hint.setAlignment(QtCore.Qt.AlignCenter)
            hint.setWordWrap(True)
            hint.setContentsMargins(0, 10, 0, 10)
            v.addWidget(hint)

        v.addWidget(_divider())

        # --- Action hierarchy --- #
        # When saved samples exist, "Open selected sample" is the primary CTA.
        # Otherwise "Open dataset…" is the primary CTA, with calm secondary actions alongside.
        if sessions:
            self._b_open = common.primary_button(
                "Open selected sample", self._open_selected, action="open")
            self._b_open.setToolTip(
                "Resume the sample highlighted in 'Recent samples' above (or double-click "
                "it in the list).")
            self._b_open.setDefault(True)
            v.addWidget(self._b_open)

        row = QtWidgets.QHBoxLayout()
        row.setSpacing(8)
        b_data = common.button(
            "Open dataset…", self._open_dataset, primary=not sessions, icon="open")
        b_data.setToolTip(
            "Import a new imaging dataset (.imzML, or a CSV/TSV/TXT peak table) and start "
            "a fresh session for it.")
        if not sessions:
            b_data.setDefault(True)
        b_sess = common.button("Open session file…", self._open_session_file, icon="open")
        b_sess.setToolTip(
            "Reopen a saved analysis from a session .json file — regions, features, "
            "segmentation and report come back exactly as you left them.")
        b_demo = common.button("Load demo", self._load_demo, icon="open")
        b_demo.setToolTip(
            "Load the bundled demo dataset to explore SMILE MSI without importing your "
            "own data.")
        b_fresh = common.button("Start fresh", self._start_fresh, icon="open")
        b_fresh.setToolTip(
            "Open the app with no dataset loaded; import data later from the File menu.")
        for b in (b_data, b_sess, b_demo):
            row.addWidget(b)
        row.addStretch(1)
        row.addWidget(b_fresh)
        v.addLayout(row)

        v.addWidget(_divider())

        # --- Footer: version + unobtrusive update check --- #
        from .. import __version__
        foot = QtWidgets.QHBoxLayout()
        foot.setSpacing(8)
        ver = QtWidgets.QLabel(f"SMILE MSI v{__version__}")
        ver.setStyleSheet(common.MUTED_QSS)
        foot.addWidget(ver)
        foot.addStretch(1)
        b_upd = QtWidgets.QPushButton("Check for updates…")
        b_upd.setIcon(common.icon("refresh"))
        b_upd.setToolTip("See if a newer SMILE MSI release is available on GitHub")
        b_upd.clicked.connect(self._check_for_updates)
        foot.addWidget(b_upd)
        v.addLayout(foot)

    def _filter_sessions(self, text: str):
        tokens = text.strip().lower().split()
        first_visible = -1
        for i in range(self.list.count()):
            it = self.list.item(i)
            haystack = f"{it.text()} {it.data(QtCore.Qt.UserRole) or ''}".lower()
            match = all(tok in haystack for tok in tokens)
            it.setHidden(not match)
            if match and first_visible < 0:
                first_visible = i
        cur = self.list.currentItem()
        if cur is None or cur.isHidden():
            self.list.setCurrentRow(first_visible)
        self._sync_open_button()

    def _sync_open_button(self, *_):
        if self._b_open is None:
            return
        cur = self.list.currentItem()
        self._b_open.setEnabled(cur is not None and not cur.isHidden())

    def _move_selection(self, delta: int):
        visible = [i for i in range(self.list.count()) if not self.list.item(i).isHidden()]
        if not visible:
            return
        cur = self.list.currentRow()
        if cur in visible:
            idx = visible.index(cur)
            new_idx = max(0, min(len(visible) - 1, idx + delta))
            target = visible[new_idx]
        else:
            target = visible[0] if delta >= 0 else visible[-1]
        self.list.setCurrentRow(target)

    def eventFilter(self, obj, ev):          # noqa: N802 (Qt API)
        if ev.type() == QtCore.QEvent.KeyPress:
            key = ev.key()
            if obj is self.search:
                if key == QtCore.Qt.Key_Down:
                    self._move_selection(1)
                    return True
                if key == QtCore.Qt.Key_Up:
                    self._move_selection(-1)
                    return True
                if key in (QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter):
                    self._open_selected()
                    return True
            elif obj is self.list:
                if key in (QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter):
                    self._open_selected()
                    return True
        return super().eventFilter(obj, ev)

    def dragEnterEvent(self, event):         # noqa: N802 (Qt API)
        if _extract_drop_action(event.mimeData()) is not None:
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event):          # noqa: N802 (Qt API)
        if _extract_drop_action(event.mimeData()) is not None:
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event):              # noqa: N802 (Qt API)
        action = _extract_drop_action(event.mimeData())
        if action is not None:
            event.acceptProposedAction()
            self.result_action = action
            self.accept()
        else:
            event.ignore()

    def _check_for_updates(self):
        from .. import __version__
        from . import update_check
        update_check.check_for_updates(self, __version__)

    # --- each action records the choice, then closes the dialog --- #
    def _open_selected(self, *_):
        it = self.list.currentItem()
        if it is None or it.isHidden():
            return
        self.result_action = ("session", it.data(QtCore.Qt.UserRole))
        self.accept()

    def _open_dataset(self):
        path, _ = filedialogs.get_open_file_name(
            self, "Open dataset", "", "Imaging data (*.imzML *.csv *.tsv *.txt)")
        if path:
            self.result_action = ("dataset", path)
            self.accept()

    def _open_session_file(self):
        path, _ = filedialogs.get_open_file_name(self, "Open session", "", "Session (*.json)")
        if path:
            self.result_action = ("session", path)
            self.accept()

    def _load_demo(self):
        self.result_action = ("demo", None)
        self.accept()

    def _start_fresh(self):
        self.result_action = ("fresh", None)
        self.accept()
