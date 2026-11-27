"""Offscreen GUI wiring for the N-glycan database: Data ▸ N-glycan database… applies the
composition space (alone or merged), the feature list annotates against it, the choice is
remembered in prefs, and reverting restores the lipid database."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")

from PySide6 import QtWidgets  # noqa: E402

from smile_msi import glycan as g, prefs  # noqa: E402
from smile_msi.demo import make_synthetic  # noqa: E402
from smile_msi.gui import main as M  # noqa: E402
from smile_msi.gui.common import pick_and_build  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture(scope="module")
def _isolated_prefs():
    """Keep the app's prefs.json untouched: the store is an in-memory dict for this module."""
    mp = pytest.MonkeyPatch()
    mp.setattr(prefs, "_CACHE", {})
    mp.setattr(prefs, "_save", lambda: None)
    yield prefs._CACHE
    mp.undo()


@pytest.fixture(scope="module")
def win(app, _isolated_prefs):
    w = M.MainWindow()

    def _sync_run(fn, *a, on_done=None, want_progress=False, want_stage=False, stages=None,
                  busy="", modal=False, title=None, **k):
        if want_progress:
            k["progress"] = lambda *_: None
        res = fn(*a, **k)
        if on_done:
            on_done(res)
        return None
    w._run = _sync_run
    ds = make_synthetic(kind="glycan", width=32, height=26)
    ds.prime()
    w._on_dataset(ds)
    w.mode_combo.setCurrentText("positive")
    w.id_ppm_spin.setValue(10.0)
    w._on_peaks(pick_and_build(ds, 3.0, 0.0, w.ppm, w.reduce))
    return w


@pytest.fixture
def _scratch_prefs(_isolated_prefs):
    _isolated_prefs.clear()
    return _isolated_prefs


def test_apply_and_revert_glycan_database(win, _scratch_prefs):
    assert getattr(win, "_lipid_db", None) is None
    win._apply_glycan_db({"enabled": True, "species": "mouse", "derivatization": "native",
                          "reducing_end": "free", "with_lipids": False})
    db = win._lipid_db
    assert db and all(g.is_glycan_class(l.lipid_class) for l in db)
    assert _scratch_prefs["glycan_db"]["species"] == "mouse"
    assert win.ann.matches("positive", db)
    # the annotator now labels the peak table with glycan classes
    man5 = g.composition(Hex=5, HexNAc=2)
    from smile_msi.masses import ion_mz
    assert win.ann.class_of(ion_mz(man5.mass(), "[M+Na]+")) == g.CLASS_OLIGO
    # merged: lipids stay available
    win._apply_glycan_db({"enabled": True, "species": "human", "with_lipids": True})
    db2 = win._lipid_db
    assert any(l.lipid_class == "PE" for l in db2) and any(g.is_glycan_class(l.lipid_class) for l in db2)
    assert win._lipid_base_db is None                # built-in lipids, not an import
    # revert
    win._clear_glycan_db()
    assert win._lipid_db is None and win._glycan_cfg is None
    assert _scratch_prefs["glycan_db"] is None


def test_feature_list_annotates_against_glycans(win):
    win._apply_glycan_db({"enabled": True, "species": "mouse"})
    win.do_feature_list()
    names = set(win.feat_df["lipid"])
    assert any(n.startswith("Man5 (") for n in names), sorted(names)[:20]
    assert any(n.startswith("FA2G2 (") for n in names)
    assert set(win.feat_df.loc[win.feat_df["lipid"] != "", "class"]) <= set(g.GLYCAN_CLASSES)
    win._clear_glycan_db()


def test_dialog_applies_choice(win, monkeypatch, _scratch_prefs):
    """The dialog's Use N-glycans button applies the form; exec() is short-circuited by
    pressing that button from inside the (patched) exec."""
    def _buttons(dlg):
        return dlg.findChild(QtWidgets.QDialogButtonBox).buttons()

    def fake_exec(dlg):
        for b in _buttons(dlg):
            if b.objectName() == "glycan_apply":
                b.click()
                return 1
        return 0
    monkeypatch.setattr(QtWidgets.QDialog, "exec", fake_exec)
    win._open_glycan_db_dialog()
    assert win._glycan_cfg["enabled"] and win._glycan_cfg["species"] == "human"
    assert _scratch_prefs["glycan_db"]["enabled"]

    def fake_exec_off(dlg):
        for b in _buttons(dlg):
            if b.objectName() == "glycan_off":
                assert b.isEnabled()
                b.click()
                return 0
        return 0
    monkeypatch.setattr(QtWidgets.QDialog, "exec", fake_exec_off)
    win._open_glycan_db_dialog()
    assert win._glycan_cfg is None and win._lipid_db is None


def test_remembered_glycan_db_is_restored(win, _scratch_prefs):
    _scratch_prefs["glycan_db"] = {"enabled": True, "species": "rat", "with_lipids": False}
    _scratch_prefs["lipid_db"] = None
    win._apply_remembered_lipid_db()
    assert win._glycan_cfg["species"] == "rat"
    assert win._lipid_db and g.is_glycan_class(win._lipid_db[0].lipid_class)
    win._clear_glycan_db()


def test_glycan_setup_is_restored_when_the_saved_lipid_file_is_missing(win, _scratch_prefs, tmp_path):
    _scratch_prefs["glycan_db"] = {"enabled": True, "species": "rat", "with_lipids": False}
    _scratch_prefs["lipid_db"] = {"path": str(tmp_path / "gone.sdf")}
    win._apply_remembered_lipid_db()
    assert win._lipid_db and g.is_glycan_class(win._lipid_db[0].lipid_class)
    win._clear_glycan_db()


def test_lipid_import_relayers_glycans(win):
    """Importing a lipid DB while glycans are on keeps the glycan space layered on it."""
    from smile_msi.lipiddb import build_database
    win._apply_glycan_db({"enabled": True, "species": "human", "with_lipids": True})
    base = build_database()[:50]
    win._set_lipid_db(base)                      # what an import / the wizard does
    assert win._lipid_base_db is base
    assert any(g.is_glycan_class(l.lipid_class) for l in win._lipid_db)
    assert sum(1 for l in win._lipid_db if not g.is_glycan_class(l.lipid_class)) == 50
    win._clear_glycan_db()
    assert win._lipid_db is base                 # back to the imported lipids only
    win._set_lipid_db(None)
