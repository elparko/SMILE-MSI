import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pyqtgraph as pg
import pytest
from PySide6 import QtCore, QtWidgets

from smile_msi.gui.ion import IonTabMixin
from smile_msi.gui.ionannotations import LEGEND_GAP_PX, IonAnnotations


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


class _Host:
    _fit_image_view = IonTabMixin._fit_image_view


def _setup(rows):
    iv = pg.ImageView()
    iv.view.invertY(True)
    iv.view.setAspectLocked(True)
    iv.resize(500, 400)
    iv.show()
    iv.setImage(np.random.rand(40, 60))
    host = _Host()
    host.iv = iv
    host.ion_annot = IonAnnotations(iv)
    host.ion_annot.set_data(rows)
    QtWidgets.QApplication.processEvents()
    return host


def _bottom_px(host):
    iv = host.iv
    pt = iv.view.mapViewToScene(QtCore.QPointF(0, iv.imageItem.height()))
    return iv.ui.graphicsView.mapFromScene(pt).y()


def test_fit_keeps_image_above_legend(app):
    rows = [{"mz": 281.2476, "color": "#ff0000", "cmap": None, "peak": 100, "ppm": 10}
            for _ in range(3)]
    host = _setup(rows)
    host._fit_image_view()
    QtWidgets.QApplication.processEvents()
    ann = host.ion_annot
    legend_top = ann.w.height() - ann.legend_height()
    assert ann.legend_height() > 0
    assert _bottom_px(host) <= legend_top - LEGEND_GAP_PX + 1
    host.iv.close()


def test_fit_without_legend_fills_view(app):
    host = _setup([])
    host._fit_image_view()
    QtWidgets.QApplication.processEvents()
    assert host.ion_annot.legend_height() == 0
    fitted = _bottom_px(host)
    host.iv.view.autoRange()
    QtWidgets.QApplication.processEvents()
    assert abs(fitted - _bottom_px(host)) <= 1
    host.iv.close()
