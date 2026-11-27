"""Joint lipizones across cohort slides — one shared tree, one view per sample.

:func:`smile_msi.lipizones.lipizones_joint` builds a single lipizone tree over several slides,
using the slides themselves as the held-out units, so "LZ 1.2" is the same territory in every
sample. This widget shows that result: pick a sample to see its dot map, t-SNE, tree and
highlight (a full :class:`~smile_msi.gui.lipizoneview.LipizoneView`, in the shared colours),
and read the **Composition by sample** table beside it. That table gives the share of each
sample's tissue in every lipizone at the current level, the mean per cohort group, and the
difference between two groups. It is the across-animal readout of a lipizone-specific
remodelling such as the atlas' pregnancy result.

It docks as a closable tab (``win.open_analysis``), like any analysis.
"""
from __future__ import annotations

import traceback

from PySide6 import QtCore, QtWidgets

from . import common
from .. import lipizones as LZ
from .lipizoneview import LipizoneView


class JointLipizoneView(QtWidgets.QWidget):
    """``results`` is the list :func:`~smile_msi.lipizones.lipizones_joint` returns; ``groups``
    maps a sample name to its cohort group (optional)."""

    def __init__(self, win, results, *, groups=None, parent=None):
        super().__init__(parent)
        self.win = win
        self.results = [LZ.as_lipizones(r) for r in (results or [])]
        self.results = [r for r in self.results if r is not None]
        self.groups = dict(groups or {})
        self.sd = None
        self._views = {}                            # sample index → LipizoneView (built lazily)
        self._current = None
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(12, 10, 12, 10)
        outer.setSpacing(6)
        if not self.results:
            outer.addWidget(common.note("No joint lipizones to show."))
            return
        ref = self.results[0]
        outer.addWidget(common.section_title("Joint lipizones"))
        units = {"sections": "held-out samples", "blocks": "held-out spatial blocks",
                 "none": "no held-out check"}.get(ref.validation, ref.validation)
        outer.addWidget(common.note(
            f"One lipizone tree over {len(self.results)} samples: {ref.n_leaves} lipizones over "
            f"{ref.max_level} levels, validated on {units}. A lipizone name means the same "
            "territory in every sample, drawn in the same colour."))

        bar = common.ControlBar()
        self.sample_combo = common.NoScrollComboBox()
        self.sample_combo.setObjectName("jointLipizoneSample")
        for i, lz in enumerate(self.results):
            g = self.groups.get(lz.sample, "")
            self.sample_combo.addItem(f"{lz.sample}" + (f"  ({g})" if g else ""), i)
        self.sample_combo.currentIndexChanged.connect(self._show_sample)
        bar.add_group("Sample", self.sample_combo)
        self.b_comp_export = common.icon_button("export", "Composition (CSV)…",
                                                self._export_composition,
                                                tooltip="Save the composition-by-sample table")
        bar.add(self.b_comp_export)
        outer.addWidget(bar)

        split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.stack = QtWidgets.QStackedWidget()
        split.addWidget(self.stack)
        right = QtWidgets.QWidget()
        rv = QtWidgets.QVBoxLayout(right)
        rv.setContentsMargins(0, 0, 0, 0)
        rv.addWidget(common.section_title("Composition by sample"))
        rv.addWidget(common.note("Share of each sample's tissue in every lipizone at the level "
                                 "shown. Group means and their difference are descriptive: "
                                 "with few animals per group, read them as effect sizes."))
        self.comp_table = QtWidgets.QTableWidget()
        self.comp_table.setObjectName("jointLipizoneComposition")
        self.comp_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        rv.addWidget(self.comp_table, 1)
        split.addWidget(right)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 1)
        split.setChildrenCollapsible(False)
        outer.addWidget(split, 1)
        self._split = split
        self._show_sample(0)
        split.setSizes([1100, 460])

    # ------------------------------------------------------------------ #
    def has_content(self) -> bool:
        return bool(self.results)

    @property
    def current_view(self):
        return self._views.get(self._current)

    def _show_sample(self, idx):
        i = self.sample_combo.itemData(idx) if hasattr(self, "sample_combo") else idx
        i = int(i if i is not None else idx)
        prev = self.current_view
        view = self._views.get(i)
        if view is None:
            try:
                view = LipizoneView(self.win, self.results[i])
            except Exception:                               # noqa: BLE001 — never break the tab
                traceback.print_exc()
                return
            view.level_slider.valueChanged.connect(self._refresh_composition)
            self._views[i] = view
            self.stack.addWidget(view)
        if prev is not None and prev is not view:           # keep the level + colours in step
            view.level_slider.setValue(prev.level)
            view.scheme_combo.setCurrentIndex(prev.scheme_combo.currentIndex())
        self._current = i
        self.stack.setCurrentWidget(view)
        self._refresh_composition()

    def composition(self):
        view = self.current_view
        level = view.level if view is not None else None
        return LZ.sample_composition(self.results, level, groups=self.groups)

    def _refresh_composition(self, *_):
        try:
            df = self.composition()
        except Exception:                                   # noqa: BLE001
            traceback.print_exc()
            return
        headers = [str(c) for c in df.columns]
        rows = []
        for _, r in df.iterrows():
            row = [r["lipizone"]]
            for c in df.columns[1:]:
                v = float(r[c])
                row.append(f"{100.0 * v:+.1f} pp" if str(c).startswith("delta")
                           else f"{100.0 * v:.1f} %")
            rows.append(row)
        common.fill_table(self.comp_table, headers, rows)
        self.comp_table.resizeColumnsToContents()

    def _export_composition(self):
        from . import filedialogs

        path, _ = filedialogs.get_save_file_name(self, "Save composition by sample",
                                                 "lipizones_by_sample.csv", "CSV (*.csv)")
        if not path:
            return
        try:
            self.composition().to_csv(path, index=False)
            self.win.statusBar().showMessage(f"Saved {path}")
        except Exception as exc:                            # noqa: BLE001
            traceback.print_exc()
            self.win.statusBar().showMessage(f"Could not save: {exc}")

    def _teardown(self):
        """Hook for ``win._close_analysis`` (nothing to unsubscribe)."""
