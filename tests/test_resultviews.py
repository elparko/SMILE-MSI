import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pandas as pd
import pytest
from PySide6 import QtCore, QtWidgets

from smile_msi.gui import common, resultviews


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


class _Win:
    def __init__(self):
        self.mz = None

    def set_active_mz(self, mz):
        self.mz = mz


def _df():
    return pd.DataFrame({
        "mz": [480.31041677500514, 90.5],
        "p_value": [0.0003108003108003108, 0.04567891],
        "auc": [0.8123456789, 0.5],
        "n": [3, 12],
        "sig": [True, False],
    })


def test_format_cell_rules():
    f = resultviews.format_cell
    assert f("mz", 480.31041677500514) == "480.3104"
    assert f("p_value", 0.0003108003108003108) == "3.11e-04"
    assert f("q_value", 0.04567891) == "0.0457"
    assert f("auc", 0.8123456789) == "0.8123"
    assert f("n", 3) == "3"
    assert f("sig", True) == "True"


def test_table_shows_rounded_sorts_raw_and_copies_full(app):
    win = _Win()
    view = resultviews.TableResultView(win, _df())
    t = view.table
    t.sortItems(0, QtCore.Qt.AscendingOrder)
    assert t.item(0, 0).text() == "90.5000"
    assert t.item(1, 0).text() == "480.3104"
    assert t.item(1, 1).text() == "3.11e-04"
    t.sortItems(1, QtCore.Qt.AscendingOrder)
    assert t.item(0, 1).text() == "3.11e-04"
    _, rows = common.table_grid(t)
    assert rows[0][0] == "480.31041677500514"
    assert rows[0][1] == "0.0003108003108003108"
    view._on_cell(0, 0)
    assert win.mz == 480.31041677500514


def test_rows_keep_their_values_after_sort(app):
    df = pd.DataFrame({
        "mz": [100.123456, 200.234567, 300.345678, 400.456789],
        "p_value": [0.04, 0.0003108003108003108, 0.5, 0.00012345678],
        "auc": [0.51, 0.62, 0.73, 0.84],
    })
    truth = {f"{m:.4f}": (m, p, a) for m, p, a in df.itertuples(index=False)}
    view = resultviews.TableResultView(_Win(), df)
    t = view.table
    for order in (QtCore.Qt.AscendingOrder, QtCore.Qt.DescendingOrder):
        for col in (0, 1, 2):
            t.sortItems(col, order)
            _, copied = common.table_grid(t)
            for r in range(t.rowCount()):
                m, p, a = truth[t.item(r, 0).text()]
                for c, val in enumerate((m, p, a)):
                    assert t.item(r, c).data(common.SORT_ROLE) == float(val)
                    assert t.item(r, c).data(common.FULL_TEXT_ROLE) == str(val)
                    assert copied[r][c] == str(val)


def test_raw_values_attach_before_sort_reorders_rows(app, monkeypatch):
    real_fill = common.fill_table

    def fill_then_reorder(table, headers, rows):
        real_fill(table, headers, rows)
        if table.isSortingEnabled():
            table.sortByColumn(0, QtCore.Qt.DescendingOrder)

    monkeypatch.setattr(common, "fill_table", fill_then_reorder)
    df = pd.DataFrame({"mz": [100.123456, 200.234567, 300.345678], "auc": [0.51, 0.62, 0.73]})
    view = resultviews.TableResultView(_Win(), df)
    t = view.table
    for r in range(t.rowCount()):
        m = float(t.item(r, 0).text())
        raw = t.item(r, 0).data(common.SORT_ROLE)
        assert round(raw, 4) == m
        assert t.item(r, 1).data(common.SORT_ROLE) == float(df.loc[df.mz.round(4) == m, "auc"].iloc[0])
