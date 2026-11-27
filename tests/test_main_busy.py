import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6 import QtCore, QtWidgets

from smile_msi.gui.main import MainWindow


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


class _Host(QtWidgets.QMainWindow):
    _start_run = MainWindow._start_run
    _clear_busy = MainWindow._clear_busy
    _close_load_dialog = MainWindow._close_load_dialog
    _on_cancelled = MainWindow._on_cancelled
    _on_error = MainWindow._on_error
    _safe_hook = staticmethod(MainWindow._safe_hook)

    def __init__(self):
        super().__init__()
        self.progress = QtWidgets.QProgressBar()
        self.progress.setRange(0, 100)
        self.b_cancel = QtWidgets.QPushButton()
        self._active_workers = set()
        self._cancel = False
        self.pool = QtCore.QThreadPool()
        self.errors = []

    def _perf(self, msg):
        pass

    def _cancel_work(self):
        self._cancel = True


def _wait(host, cond):
    loop = QtCore.QEventLoop()
    timer = QtCore.QTimer()
    timer.setInterval(10)
    timer.timeout.connect(lambda: loop.quit() if cond() else None)
    timer.start()
    QtCore.QTimer.singleShot(5000, loop.quit)
    loop.exec()
    timer.stop()
    host.pool.waitForDone(2000)
    QtWidgets.QApplication.processEvents()


def test_success_clears_status_and_progress(app):
    host = _Host()
    seen = []
    host._start_run(lambda: 7, on_done=seen.append, busy="Working…")
    assert host.statusBar().currentMessage() == "Working…"
    _wait(host, lambda: bool(seen))
    assert seen == [7]
    assert host.statusBar().currentMessage() == ""
    assert host.progress.value() == 0


def test_on_done_message_is_kept(app):
    host = _Host()
    seen = []
    host._start_run(lambda: 1, on_done=lambda r: (host.statusBar().showMessage("Picked 3 peaks"),
                                                  seen.append(r)), busy="Working…")
    _wait(host, lambda: bool(seen))
    assert host.statusBar().currentMessage() == "Picked 3 peaks"
    assert host.progress.value() == 0


def test_error_resets_progress(app, monkeypatch):
    host = _Host()
    monkeypatch.setattr(QtWidgets.QMessageBox, "exec", lambda self: 0)

    def boom():
        raise ValueError("bad")

    host.progress.setValue(40)
    errs = []
    host._start_run(boom, on_error=errs.append, busy="Working…")
    _wait(host, lambda: bool(errs))
    assert host.statusBar().currentMessage() == "Error."
    assert host.progress.value() == 0
    assert not host.b_cancel.isEnabled()
