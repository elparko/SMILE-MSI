"""Lipizone viewer — the interactive result view for the ``lipizones`` analysis.

Shows a :class:`~smile_msi.lipizones.Lipizones` tree the way the mouse-brain lipid atlas
figures do: every MALDI-MSI pixel drawn as a dot on a dark canvas, coloured by its lipizone,
with the t-SNE / UMAP cloud in the same colours beside it. Around that:

* **Level** walks the tree from the whole tissue (0) to the finest lipizones.
* **Colours** switches between the hierarchy (siblings share a hue family), lipid similarity
  and maximal contrast. **Dots / Squares** and the dot size set the look.
* Click a dot, a point in the cloud or a row of the tree to **highlight** that lipizone. The
  rest dims, and the info panel lists its marker lipids and the ions that drive its split.
  Every ion there is a link: clicking one makes it the active ion.
* **Composition** tabulates the share of each named region in every lipizone at this level.
  Use it to compare a control section with a treated one.
* **Apply ▾** turns the level into named regions or hands it to the Segmentation tab.
  **Export ▾** writes the atlas-style figure (dot map plus inset), the per-pixel lipizones
  and the tables.

The heavy lifting (labels, colours, the dot sprite renderer, the figure) is in the Qt-free
engine module; this file only wires it to widgets.
"""
from __future__ import annotations

import os
import traceback

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from . import common
from .. import lipizones as LZ

_SCHEMES = (("Atlas (EUCLID)", "atlas"), ("Tree (hierarchy)", "tree"),
            ("Lipid similarity", "similarity"), ("Distinct", "distinct"))
_DIM = 0.22                    # brightness kept by pixels outside the highlighted lipizone
_ROLE = QtCore.Qt.UserRole


def _canvas_rgb():
    """The dark canvas colour as 0..255 RGB, so the dot map's ground blends into the view."""
    c = QtGui.QColor(getattr(common, "ION_CANVAS_BG", "#000000"))
    return (c.red(), c.green(), c.blue()) if c.isValid() else (0, 0, 0)


def _swatch(rgb, size=12):
    pm = QtGui.QPixmap(size, size)
    r, g, b = (int(round(float(x) * 255)) for x in np.clip(rgb, 0, 1))
    pm.fill(QtGui.QColor(r, g, b))
    return QtGui.QIcon(pm)


def _fmt(v, nd=2):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "—"
    return "—" if not np.isfinite(v) else f"{v:.{nd}f}"


class LipizoneView(QtWidgets.QWidget):
    """The lipizone result view (see the module docstring). ``result`` is a
    :class:`~smile_msi.lipizones.Lipizones` or its stored payload (a re-opened run)."""

    def __init__(self, win, result, *, parent=None):
        super().__init__(parent)
        self.win = win
        self._built = False
        self.lz = LZ.as_lipizones(result)
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(4)
        if self.lz is None or self.lz.n_nodes == 0:
            outer.addWidget(common.note("No lipizones to show."))
            return
        lz = self.lz
        self.level = lz.max_level
        # EUCLID results open in the atlas' own colours; bisect results in the hierarchy's
        self.scheme = "atlas" if "atlas" in getattr(lz, "scheme_colors", {}) else "tree"
        self.selected = None                    # highlighted node id (any depth) or None
        self.dot = 0.82
        self.shape = "dot"
        self._scale = LZ.auto_dot_scale(lz.height, lz.width)
        self._items = {}                        # node id → QTreeWidgetItem
        self._syncing = False
        self._leaf_grid = None                  # cached (H, W) uint8/uint16 leaf-index grid
        self._leaf_ids = None                   # unique leaf node ids matching grid slots 1..N
        self._dot_cover_cache = None            # ((scale, dot, shape), cover_2d)
        self._swatch_cache = {}                 # (r, g, b) -> QIcon
        self._tree_style_state = {}             # nid -> (rgb_key, is_bold)

        # --- controls ------------------------------------------------------- #
        bar = common.ControlBar()
        self.level_slider = common.NoScrollSlider(QtCore.Qt.Horizontal)
        self.level_slider.setObjectName("lipizoneLevel")
        self.level_slider.setRange(0, lz.max_level)
        self.level_slider.setValue(self.level)
        self.level_slider.setFixedWidth(160)
        self.level_slider.setToolTip("Tree level: 0 = the whole tissue, higher = finer lipizones")
        self.level_slider.valueChanged.connect(self._set_level)
        self.level_label = QtWidgets.QLabel("")
        bar.add_group("Level", self.level_slider, self.level_label)

        self.scheme_combo = common.NoScrollComboBox()
        self.scheme_combo.setObjectName("lipizoneScheme")
        for label, key in _SCHEMES:
            self.scheme_combo.addItem(label, key)
        self.scheme_combo.setToolTip(
            "Atlas: EUCLID's colours — one colormap per class (first three levels), similar "
            "lipizones in close colours (EUCLID results only; others fall back to Tree). "
            "Tree: siblings share a hue family, so the hierarchy reads in colour. Lipid "
            "similarity: similar lipid composition, similar colour. Distinct: maximal contrast.")
        _i = self.scheme_combo.findData(self.scheme)
        if _i >= 0:
            self.scheme_combo.setCurrentIndex(_i)
        self.scheme_combo.currentIndexChanged.connect(self._set_scheme)
        bar.add_group("Colours", self.scheme_combo)

        self.shape_combo = common.NoScrollComboBox()
        self.shape_combo.addItems(["Dots", "Squares"])
        self.shape_combo.setToolTip("Draw each pixel as a dot (the atlas look) or a filled square")
        self.shape_combo.currentIndexChanged.connect(self._set_shape)
        self.dot_slider = common.NoScrollSlider(QtCore.Qt.Horizontal)
        self.dot_slider.setRange(30, 100)
        self.dot_slider.setValue(int(self.dot * 100))
        self.dot_slider.setFixedWidth(90)
        self.dot_slider.setToolTip("Dot diameter as a share of the pixel pitch")
        self.dot_slider.setTracking(False)           # re-render on release, not on every tick
        self.dot_slider.valueChanged.connect(self._set_dot)
        bar.add_group("Pixels", self.shape_combo, self.dot_slider)

        self.b_reset = common.button("Fit", self._fit_view, tooltip="Zoom to the whole section")
        self.b_clear = common.button("Clear highlight", self._clear_selection,
                                     tooltip="Show every lipizone at full brightness")
        bar.add(self.b_reset, self.b_clear)

        can_apply = self._matches_dataset()
        apply_tip = ("" if can_apply else
                     " (unavailable: the loaded slide is not the one these lipizones came from)")
        self.b_apply = common.menu_button("Apply", [
            ("Create regions for this level", self._regions_for_level),
            ("Create a region from the highlighted lipizone", self._region_for_selected),
            ("Split the highlighted lipizone by region (one region each)", self._split_by_regions),
            ("Use this level as the segmentation", self._use_as_segmentation),
        ], tooltip="Turn lipizones into named regions or a segmentation" + apply_tip)
        self.b_apply.setEnabled(can_apply)
        self.b_export = common.menu_button("Export", [
            ("Atlas figure: dot map + inset (PNG)…", self._export_figure),
            ("Per-pixel lipizones, every level (CSV)…", self._export_pixels),
            ("Lipizone table for this level (CSV)…", self._export_table),
            ("Full tree with split readouts (CSV)…", self._export_tree),
        ], tooltip="Save the figure, the per-pixel labels or the tables", name="export")
        bar.add(self.b_apply, self.b_export)
        outer.addWidget(bar)

        # --- dot map | (embedding / tree + composition) -------------------- #
        split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        left = QtWidgets.QWidget()
        lv = QtWidgets.QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        lv.setSpacing(2)
        self.map_view = pg.GraphicsLayoutWidget()
        common.dark_image_view(self.map_view)
        self.map_vb = self.map_view.addViewBox()
        self.map_vb.setAspectLocked(True)
        self.map_vb.invertY(True)
        self.map_img = pg.ImageItem()
        self.map_vb.addItem(self.map_img)
        self.map_view.scene().sigMouseMoved.connect(self._on_map_hover)
        self.map_view.scene().sigMouseClicked.connect(self._on_map_click)
        lv.addWidget(self.map_view, 1)
        self.hover_label = QtWidgets.QLabel(" ")
        self.hover_label.setObjectName("lipizoneHover")
        lv.addWidget(self.hover_label)
        split.addWidget(left)

        right = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        self.emb_plot = None
        self.emb_scatter = None
        if lz.emb_coords is not None and lz.emb_coords.shape[0]:
            self.emb_plot = pg.PlotWidget()
            common.dark_image_view(self.emb_plot)
            name = (lz.emb_method or "dim").replace("TSNE", "t-SNE")
            pi = self.emb_plot.getPlotItem()
            pi.setTitle(f"{name} · colouring by lipizone", size="9pt")
            for ax, lab in (("bottom", f"{name}1"), ("left", f"{name}2")):
                pi.setLabel(ax, lab)
                pi.getAxis(ax).setStyle(showValues=False)       # the atlas inset shows no ticks
            pi.setAspectLocked(True)
            pi.setMenuEnabled(False)
            self.emb_plot.setMinimumHeight(180)
            self.emb_scatter = pg.ScatterPlotItem(size=4, pen=None)
            self.emb_scatter.setData(x=lz.emb_coords[:, 0], y=lz.emb_coords[:, 1])
            self.emb_scatter.sigClicked.connect(self._on_emb_click)
            self.emb_plot.addItem(self.emb_scatter)
            right.addWidget(self.emb_plot)

        tabs = QtWidgets.QTabWidget()
        tree_page = QtWidgets.QWidget()
        tv = QtWidgets.QVBoxLayout(tree_page)
        tv.setContentsMargins(0, 0, 0, 0)
        self.tree = QtWidgets.QTreeWidget()
        self.tree.setObjectName("lipizoneTree")
        self.tree.setHeaderLabels(["Lipizone", "Pixels", "Share", "Transfer", "Coherence",
                                   "Stops because"])
        self.tree.setRootIsDecorated(True)
        self.tree.setUniformRowHeights(True)
        self.tree.setIndentation(14)
        hdr = self.tree.headerItem()
        for col, tip in ((3, "Held-out transfer of the split this lipizone makes: classifier "
                              "accuracy (EUCLID) or adjusted Rand index (bisect)"),
                         (4, "Spatial coherence (kappa) of the split this lipizone makes"),
                         (5, "Why the lipizone is not split further")):
            hdr.setToolTip(col, tip)
        self.tree.currentItemChanged.connect(self._on_tree_current)
        self.tree.itemClicked.connect(lambda it, _col: self._on_tree_current(it, None))
        tv.addWidget(self.tree)
        tabs.addTab(tree_page, "Tree")

        comp_page = QtWidgets.QWidget()
        cv = QtWidgets.QVBoxLayout(comp_page)
        cv.setContentsMargins(0, 0, 0, 0)
        cv.addWidget(common.note("Share of each region's tissue in every lipizone at this level. "
                                 "Compare a control and a treated section, or cortical layers."))
        self.comp_table = QtWidgets.QTableWidget()
        self.comp_table.setObjectName("lipizoneComposition")
        self.comp_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        cv.addWidget(self.comp_table, 1)
        self.b_comp = common.button("Refresh from regions", self._refresh_composition,
                                    tooltip="Recompute from the current regions")
        cv.addWidget(self.b_comp)
        tabs.addTab(comp_page, "Composition")
        right.addWidget(tabs)

        self.info = QtWidgets.QLabel("")
        self.info.setObjectName("lipizoneInfo")
        self.info.setWordWrap(True)
        self.info.setTextFormat(QtCore.Qt.RichText)
        self.info.setTextInteractionFlags(QtCore.Qt.TextBrowserInteraction)
        self.info.setOpenExternalLinks(False)
        self.info.linkActivated.connect(self._on_link)
        info_scroll = QtWidgets.QScrollArea()
        info_scroll.setWidgetResizable(True)
        info_scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        info_scroll.setWidget(self.info)
        right.addWidget(info_scroll)
        right.setSizes([300, 300, 150] if self.emb_plot is not None else [380, 180])
        split.addWidget(right)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        outer.addWidget(split, 1)

        units = {"sections": "held-out tissue sections", "blocks": "held-out spatial blocks",
                 "none": "no held-out check"}.get(lz.validation, lz.validation)
        cap = common.plot_caption(
            f"Each dot is one MALDI-MSI pixel, coloured by its lipizone. {lz.summary()}. "
            f"Splits validated on {units}"
            + (f" ({lz.n_units})" if lz.n_units else "") + ". Scroll to zoom, drag to pan.")
        cap.setWordWrap(True)
        outer.addWidget(cap)

        self._build_tree()
        self._refresh_all(fit=True)
        self._refresh_composition()
        self._built = True

    # ------------------------------------------------------------------ #
    # state
    # ------------------------------------------------------------------ #
    def has_content(self) -> bool:
        return self._built

    def _matches_dataset(self) -> bool:
        """True when the loaded slide is the one these lipizones came from (same pixel count,
        and the same source when both record one), so masks index the right pixels."""
        ds = getattr(self.win, "ds", None)
        if ds is None or int(ds.n_pixels) != int(self.lz.n_pixels):
            return False
        mine, theirs = self.lz.source, str(getattr(ds, "source", "") or "")
        return not mine or not theirs or os.path.abspath(mine) == os.path.abspath(theirs)

    def _set_level(self, value):
        self.level = self.lz.clamp_level(value)
        self._refresh_all()
        self._refresh_composition()

    def _set_scheme(self, _idx):
        self.scheme = self.scheme_combo.currentData() or "tree"
        self._refresh_all()

    def _set_shape(self, idx):
        self.shape = "square" if idx == 1 else "dot"
        self.dot_slider.setEnabled(self.shape == "dot")
        self._render_map()

    def _set_dot(self, value):
        self.dot = max(0.3, min(1.0, value / 100.0))
        self._render_map()

    def _select(self, nid):
        self.selected = None if nid is None else int(nid)
        self._render_map()
        self._render_embedding()
        self._render_info()
        self._sync_tree_selection()

    def _clear_selection(self):
        self._select(None)

    # ------------------------------------------------------------------ #
    # rendering
    # ------------------------------------------------------------------ #
    def _refresh_all(self, fit=False):
        n = len(self.lz.level_nodes(self.level))
        self.level_label.setText(f"{self.level} · {n} lipizone{'s' if n != 1 else ''}")
        self._render_map(fit=fit)
        self._render_embedding()
        self._restyle_tree()
        self._render_info()

    def _ensure_leaf_grid(self):
        """Build and cache a compact 2D integer grid of per-pixel leaf indices
        (``0`` = background, ``1..n_leaves`` = index into ``self._leaf_ids``).
        Because every level's label and any node's highlight mask depend only on the
        pixel's leaf, selection/scheme/level changes only rebuild the small
        ``(n_leaves + 1, 3)`` LUT and gather."""
        if self._leaf_grid is not None:
            return self._leaf_grid, self._leaf_ids
        lz = self.lz
        leaf_of = np.asarray(lz.leaf_of, dtype=np.intp)
        if leaf_of.size:
            uniq, inv = np.unique(leaf_of, return_inverse=True)
            n = uniq.size
            dtype = np.uint8 if n <= 254 else (np.uint16 if n <= 65534 else np.int32)
            grid = np.zeros((int(lz.height), int(lz.width)), dtype=dtype)
            grid[lz.rows, lz.cols] = (inv + 1).astype(dtype)
        else:
            uniq = np.empty(0, dtype=np.intp)
            grid = np.zeros((int(lz.height), int(lz.width)), dtype=np.uint8)
        self._leaf_grid = grid
        self._leaf_ids = uniq
        return grid, uniq

    def _dot_cover(self, s: int) -> np.ndarray:
        """Cached ``(s, s)`` antialiasing coverage mask for ``(scale, dot, shape)``."""
        key = (s, float(self.dot), self.shape)
        cached = self._dot_cover_cache
        if cached is not None and cached[0] == key:
            return cached[1]
        if self.shape == "square":
            cover = np.ones((s, s), dtype=float)
        else:
            yy, xx = np.mgrid[0:s, 0:s] + 0.5
            r = np.hypot(yy - s / 2.0, xx - s / 2.0)
            cover = np.clip(float(self.dot) * s / 2.0 - r + 0.5, 0.0, 1.0)
        self._dot_cover_cache = (key, cover)
        return cover

    def _render_map(self, fit=False):
        try:
            bg = _canvas_rgb()
            grid, leaf_ids = self._ensure_leaf_grid()
            lz = self.lz
            lv = lz.clamp_level(self.level)
            cols = LZ._rgb255(lz.colors_at(lv, self.scheme)).reshape(-1, 3)
            bg_arr = LZ._rgb255(np.asarray(bg).reshape(1, 3))[0]
            n_leaves = leaf_ids.size
            lut = np.empty((n_leaves + 1, 3), dtype=float)
            lut[0] = bg_arr
            if n_leaves:
                leaf_lab = lz._cut_lut(lv)[leaf_ids]
                valid = (leaf_lab >= 0) & (leaf_lab < cols.shape[0])
                lut[1:] = bg_arr
                if valid.any():
                    lut[1:][valid] = cols[leaf_lab[valid]]
                if self.selected is not None and 0 <= int(self.selected) < lz.n_nodes:
                    sub = np.asarray(lz.subtree(int(self.selected)), dtype=np.intp)
                    inside_leaf = np.isin(leaf_ids, sub)
                    dim_mask = valid & ~inside_leaf
                    if dim_mask.any():
                        lut[1:][dim_mask] = (
                            lut[1:][dim_mask] * float(_DIM) + bg_arr * (1.0 - float(_DIM))
                        )
            s = int(max(1, self._scale))
            H, W = grid.shape
            if s == 1:
                rgb = np.round(lut).astype(np.uint8)[grid]
            else:
                cover = self._dot_cover(s)
                sprites = bg_arr[None, None, None, :] + (
                    lut[:, None, None, :] - bg_arr[None, None, None, :]
                ) * cover[None, :, :, None]
                sprites = np.round(sprites).astype(np.uint8)
                out = sprites[grid]
                rgb = np.ascontiguousarray(
                    out.transpose(0, 2, 1, 3, 4).reshape(H * s, W * s, 3)
                )
        except Exception:                                   # noqa: BLE001 — never break the view
            traceback.print_exc()
            return
        self.map_img.setImage(rgb, autoLevels=False, levels=(0, 255))
        self.map_img.setRect(QtCore.QRectF(0, 0, float(self.lz.width), float(self.lz.height)))
        if fit:
            self._fit_view()

    def _fit_view(self):
        """Frame the whole section and keep re-framing on resize until the user zooms or pans
        (an explicit ``autoRange`` would pin the range to the widget's size at that moment)."""
        self.map_vb.enableAutoRange(pg.ViewBox.XYAxes, True)
        self.map_vb.autoRange(padding=0.02)
        self.map_vb.enableAutoRange(pg.ViewBox.XYAxes, True)

    def _render_embedding(self):
        if self.emb_scatter is None:
            return
        cols = self.lz.point_colors(self.level, self.scheme, highlight=self.selected, dim=_DIM)
        rgb = np.round(np.clip(cols, 0, 1) * 255).astype(int)
        cache = {}
        brushes = []
        for c in map(tuple, rgb):
            b = cache.get(c)
            if b is None:
                b = cache[c] = pg.mkBrush(*c, 255)
            brushes.append(b)
        self.emb_scatter.setBrush(brushes)

    def _node_color(self, nid):
        """The colour a node shows in the tree: its colour in the current cut when it is one
        of the cut's lipizones, else its own colour under the scheme."""
        nodes = self.lz.level_nodes(self.level)
        if nid in nodes:
            return self.lz.colors_at(self.level, self.scheme)[nodes.index(nid)]
        return self.lz.node_colors(self.scheme)[nid]

    # ------------------------------------------------------------------ #
    # the tree
    # ------------------------------------------------------------------ #
    def _build_tree(self):
        lz = self.lz
        sizes = lz.node_sizes()                     # this section's pixels (pooled in a joint run)
        total = max(1, int(sizes[0]))
        self.tree.clear()
        self._items = {}
        for nid in lz.dfs_order():
            nd = lz.nodes[nid]
            item = QtWidgets.QTreeWidgetItem([
                nd.name, f"{int(sizes[nid]):,}", f"{100.0 * sizes[nid] / total:.1f} %",
                _fmt(nd.reproducibility), _fmt(nd.coherence),
                "" if not nd.is_leaf else nd.status])
            item.setData(0, _ROLE, int(nid))
            if nd.is_leaf:
                item.setToolTip(5, LZ.status_text(nd.status)
                                + (f" — {nd.detail}" if getattr(nd, "detail", "") else ""))
            for col in (1, 2, 3, 4):
                item.setTextAlignment(col, QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
            if nd.parent < 0:
                self.tree.addTopLevelItem(item)
            else:
                self._items[nd.parent].addChild(item)
            self._items[nid] = item
        self._fit_tree_columns()

    def _fit_tree_columns(self):
        self.tree.expandAll()                        # measure every row, then restyle folds
        for col in range(self.tree.columnCount()):
            self.tree.resizeColumnToContents(col)
        self.tree.setColumnWidth(0, self.tree.columnWidth(0) + 24)   # room for the swatch

    def _restyle_tree(self):
        """Swatches follow the scheme; the current level's lipizones are bold and the tree is
        expanded down to them. Single O(N) pass with precomputed level/color lookups and
        cached swatch icons."""
        if not self._items:
            return
        cut_nodes = self.lz.level_nodes(self.level)
        cut_colors = self.lz.colors_at(self.level, self.scheme)
        cut_map = {nid: cut_colors[i] for i, nid in enumerate(cut_nodes)}
        all_colors = self.lz.node_colors(self.scheme)
        swatch_cache = self._swatch_cache
        prev_state = self._tree_style_state
        level = self.level
        self._syncing = True
        self.tree.setUpdatesEnabled(False)
        try:
            for nid, item in self._items.items():
                nd = self.lz.nodes[nid]
                in_cut = nid in cut_map
                rgb = cut_map[nid] if in_cut else all_colors[nid]
                rgb_key = (
                    int(round(float(np.clip(rgb[0], 0.0, 1.0)) * 255)),
                    int(round(float(np.clip(rgb[1], 0.0, 1.0)) * 255)),
                    int(round(float(np.clip(rgb[2], 0.0, 1.0)) * 255)),
                )
                old = prev_state.get(nid)
                if old is None or old[0] != rgb_key:
                    ico = swatch_cache.get(rgb_key)
                    if ico is None:
                        pm = QtGui.QPixmap(12, 12)
                        pm.fill(QtGui.QColor(*rgb_key))
                        ico = swatch_cache[rgb_key] = QtGui.QIcon(pm)
                    item.setIcon(0, ico)
                if old is None or old[1] != in_cut:
                    f = item.font(0)
                    f.setBold(in_cut)
                    item.setFont(0, f)
                want_exp = nd.depth < level and not nd.is_leaf
                if item.isExpanded() != want_exp:
                    item.setExpanded(want_exp)
                prev_state[nid] = (rgb_key, in_cut)
        finally:
            self.tree.setUpdatesEnabled(True)
            self._syncing = False

    def _sync_tree_selection(self):
        self._syncing = True
        try:
            item = self._items.get(self.selected) if self.selected is not None else None
            if item is None:
                self.tree.setCurrentIndex(QtCore.QModelIndex())    # a re-click selects again
                self.tree.clearSelection()
            else:
                self.tree.setCurrentItem(item)
                self.tree.scrollToItem(item)
        finally:
            self._syncing = False

    def _on_tree_current(self, cur, _prev):
        if self._syncing or cur is None:
            return
        nid = cur.data(0, _ROLE)
        if nid is not None:
            self._select(int(nid))

    # ------------------------------------------------------------------ #
    # pointer interaction
    # ------------------------------------------------------------------ #
    def _cell_at(self, scene_pos):
        if not self.map_vb.sceneBoundingRect().contains(scene_pos):
            return None
        p = self.map_vb.mapSceneToView(scene_pos)
        r, c = int(np.floor(p.y())), int(np.floor(p.x()))
        if 0 <= r < self.lz.height and 0 <= c < self.lz.width:
            return r, c
        return None

    def _on_map_hover(self, scene_pos):
        cell = self._cell_at(scene_pos)
        nid = None if cell is None else self.lz.node_at(cell[0], cell[1], self.level)
        if nid is None:
            self.hover_label.setText(" ")
            return
        nd = self.lz.nodes[nid]
        n = int(self.lz.node_sizes()[nid])
        tops = ", ".join(self._name(m) for m, _ in self.lz.markers(nid, 3))
        self.hover_label.setText(f"{nd.name} · {n:,} px" + (f" · ↑ {tops}" if tops else ""))

    def _on_map_click(self, ev):
        if ev.button() != QtCore.Qt.LeftButton:
            return
        cell = self._cell_at(ev.scenePos())
        if cell is None:
            return
        nid = self.lz.node_at(cell[0], cell[1], self.level)
        self._select(None if nid is None or nid == self.selected else nid)

    def _on_emb_click(self, _item, points, *_):
        if not len(points):
            return
        try:
            k = int(points[0].index())
        except Exception:                                   # noqa: BLE001
            return
        pos = int(self.lz.emb_pos[k])
        nodes = self.lz.level_nodes(self.level)
        lab = int(self.lz.labels_at(self.level)[pos])
        if 0 <= lab < len(nodes):
            self._select(nodes[lab])

    def _on_link(self, href):
        if not href.startswith("mz:"):
            return
        try:
            mz = float(href[3:])
        except ValueError:
            return
        setter = getattr(self.win, "set_active_mz", None)
        if callable(setter):
            try:
                setter(mz)
                self.win.statusBar().showMessage(f"Active ion: {self._name(mz)}")
            except Exception:                               # noqa: BLE001
                traceback.print_exc()

    # ------------------------------------------------------------------ #
    # the info panel
    # ------------------------------------------------------------------ #
    def _name(self, mz):
        """The session's label for ``mz`` (annotation), else the run's, else the m/z."""
        fn = getattr(self.win, "_clean_label", None)
        if callable(fn):
            try:
                lab = fn(float(mz))
                if lab:
                    return str(lab)
            except Exception:                               # noqa: BLE001
                pass
        return self.lz.peak_name(mz)

    def _ion_links(self, pairs, fmt):
        return ", ".join(f'<a href="mz:{m:.6f}">{self._name(m)}</a> {fmt(v)}' for m, v in pairs)

    def _render_info(self):
        lz = self.lz
        nid = self.selected
        if nid is None:
            n = len(lz.level_nodes(self.level))
            self.info.setText(
                f"<b>Level {self.level}</b>: {n} lipizone{'s' if n != 1 else ''}. Click a dot, a "
                "point in the cloud or a row of the tree to highlight a lipizone and read its "
                "lipids.")
            return
        nd = lz.nodes[nid]
        sizes = lz.node_sizes()
        total = max(1, int(sizes[0]))
        parts = [f"<b>{nd.name}</b>: {int(sizes[nid]):,} pixels ({100.0 * sizes[nid] / total:.1f} % "
                 f"of the tissue), level {nd.depth}."]
        if nd.parent >= 0:
            par = lz.nodes[nd.parent]
            extra = (f", {int(par.n_diff)} differential lipids"
                     if getattr(par, "n_diff", -1) >= 0 else "")
            parts.append(f"Made by splitting {par.name}: {lz.transfer_label} "
                         f"{_fmt(par.reproducibility)}, spatial coherence {_fmt(par.coherence)}"
                         f"{extra}.")
            if lz.method == "euclid":
                parts.append(f"EUCLID id {lz.euclid_id(nid)}.")
        up = lz.markers(nid, 5)
        down = lz.markers(nid, 3, depleted=True)
        if nd.parent >= 0 and up:
            parts.append("Enriched vs the whole tissue: "
                         + self._ion_links(up, lambda z: f"(z {z:+.2f})") + ".")
        if nd.parent >= 0 and down:
            parts.append("Depleted: " + self._ion_links(down, lambda z: f"(z {z:+.2f})") + ".")
        if nd.is_leaf:
            why = LZ.status_text(nd.status)
            if getattr(nd, "detail", ""):
                why += f" ({nd.detail})"
            parts.append(f"Not split further: {why}.")
        else:
            c0, c1 = (lz.nodes[c] for c in nd.children)
            first, second = lz.split_drivers(nid)
            if first:
                parts.append(f"Higher in {c0.name}: "
                             + self._ion_links(first, lambda e: f"({e:+.2f} SD)") + ".")
            if second:
                parts.append(f"Higher in {c1.name}: "
                             + self._ion_links(second, lambda e: f"({e:+.2f} SD)") + ".")
        self.info.setText("<br>".join(parts))

    # ------------------------------------------------------------------ #
    # composition by region
    # ------------------------------------------------------------------ #
    def _region_masks(self):
        win = self.win
        if not self._matches_dataset():
            return {}
        out = {}
        for rg in (getattr(win, "regions", None) or []):
            name = rg.get("name")
            try:
                if hasattr(win, "_region_on_active_slide") and not win._region_on_active_slide(rg):
                    continue
                mk = win._region_pixel_mask(rg)
            except Exception:                               # noqa: BLE001
                continue
            if name and mk is not None and np.asarray(mk).any():
                out[str(name)] = np.asarray(mk, dtype=bool)
        return out

    def _refresh_composition(self):
        masks = self._region_masks()
        t = self.comp_table
        if not masks:
            t.clear()
            t.setRowCount(0)
            t.setColumnCount(1)
            t.setHorizontalHeaderLabels(["No regions on this slide yet"])
            return
        try:
            df = self.lz.composition(masks, self.level)
        except Exception:                                   # noqa: BLE001
            traceback.print_exc()
            return
        headers = [str(c) for c in df.columns]
        rows = []
        for _, r in df.iterrows():
            rows.append([r["lipizone"]] + [f"{100.0 * float(r[c]):.1f} %" for c in df.columns[1:]])
        common.fill_table(t, headers, rows)
        t.resizeColumnsToContents()

    # ------------------------------------------------------------------ #
    # apply
    # ------------------------------------------------------------------ #
    def _regions_for_level(self):
        if not self._matches_dataset():
            return
        win, lz = self.win, self.lz
        nodes = lz.level_nodes(self.level)
        cols = lz.colors_at(self.level, self.scheme)
        if hasattr(win, "record_undo"):
            win.record_undo(f"Create {len(nodes)} lipizone regions")
        made = 0
        for nid, rgb in zip(nodes, cols):
            mask = lz.node_mask(nid)
            if not mask.any():
                continue
            win._new_region(name=lz.nodes[nid].name, color=LZ._hex(rgb), mask=mask,
                            select=False, refresh=False)
            made += 1
        if hasattr(win, "_refresh_regions_all"):
            win._refresh_regions_all()
        win.statusBar().showMessage(f"Created {made} lipizone regions (level {self.level}).")
        self._refresh_composition()

    def _region_for_selected(self):
        if not self._matches_dataset():
            return
        if self.selected is None:
            self.win.statusBar().showMessage("Highlight a lipizone first (click a dot or a row).")
            return
        nid = self.selected
        rgb = self._node_color(nid)
        if hasattr(self.win, "record_undo"):
            self.win.record_undo("Create lipizone region")
        self.win._new_region(name=self.lz.nodes[nid].name, color=LZ._hex(rgb),
                             mask=self.lz.node_mask(nid), select=True)
        self.win.statusBar().showMessage(f"Created region {self.lz.nodes[nid].name}.")
        self._refresh_composition()

    def _split_by_regions(self):
        """One region per (highlighted lipizone ∩ existing region), e.g. ``LZ 1.2 ∩ control``
        and ``LZ 1.2 ∩ pregnant``: the A and B of a within-lipizone Region comparison.
        Regions made from lipizones themselves are skipped."""
        if not self._matches_dataset():
            return
        if self.selected is None:
            self.win.statusBar().showMessage("Highlight a lipizone first (click a dot or a row).")
            return
        nid = self.selected
        name = self.lz.nodes[nid].name
        inside = self.lz.node_mask(nid)
        pieces = [(rname, inside & mk) for rname, mk in self._region_masks().items()
                  if not rname.startswith(("LZ ", "All tissue"))]
        pieces = [(rname, m) for rname, m in pieces if m.any()]
        if not pieces:
            self.win.statusBar().showMessage(
                f"No region overlaps {name}. Draw a region around each section or condition first.")
            return
        if hasattr(self.win, "record_undo"):
            self.win.record_undo(f"Split {name} by region")
        rgb = self._node_color(nid)
        for rname, m in pieces:
            self.win._new_region(name=f"{name} ∩ {rname}", color=LZ._hex(rgb), mask=m,
                                 select=False, refresh=False)
        if hasattr(self.win, "_refresh_regions_all"):
            self.win._refresh_regions_all()
        self.win.statusBar().showMessage(
            f"Created {len(pieces)} regions: {name} within "
            + ", ".join(r for r, _ in pieces) + ". Compare them with Region comparison (A vs B).")
        self._refresh_composition()

    def _use_as_segmentation(self):
        if not self._matches_dataset():
            return
        seg = self.lz.to_segmentation(self.level)
        self.win._on_seg(seg)
        self.win.statusBar().showMessage(
            f"Level {self.level} ({seg.n_clusters} lipizones) is now the segmentation.")

    # ------------------------------------------------------------------ #
    # export
    # ------------------------------------------------------------------ #
    def _save_path(self, caption, default, filt):
        from . import filedialogs

        path, _ = filedialogs.get_save_file_name(self, caption, default, filt)
        return path or None

    def _export_figure(self):
        path = self._save_path("Save lipizone figure", f"lipizones_level{self.level}.png",
                               "PNG image (*.png)")
        if not path:
            return
        try:
            from PIL import Image

            img = LZ.figure(self.lz, self.level, scheme=self.scheme, highlight=self.selected,
                            dot=self.dot, shape=self.shape)
            Image.fromarray(img).save(path)
            self.win.statusBar().showMessage(f"Saved {path}")
        except Exception as exc:                            # noqa: BLE001
            traceback.print_exc()
            self.win.statusBar().showMessage(f"Could not save the figure: {exc}")

    def pixel_table(self):
        """Per scoped pixel: dataset index, grid position and its lipizone at every level."""
        import pandas as pd

        lz = self.lz
        data = {"pixel": lz.pixel_index, "x": lz.cols, "y": lz.rows}
        for lv in range(1, lz.max_level + 1):
            names = np.array([lz.nodes[n].name for n in lz.level_nodes(lv)], dtype=object)
            data[f"level_{lv}"] = names[lz.labels_at(lv)]
        return pd.DataFrame(data)

    def _export_df(self, df, caption, default):
        path = self._save_path(caption, default, "CSV (*.csv)")
        if not path:
            return
        try:
            df.to_csv(path, index=False)
            self.win.statusBar().showMessage(f"Saved {path}")
        except Exception as exc:                            # noqa: BLE001
            traceback.print_exc()
            self.win.statusBar().showMessage(f"Could not save: {exc}")

    def _export_pixels(self):
        self._export_df(self.pixel_table(), "Save per-pixel lipizones", "lipizones_pixels.csv")

    def _export_table(self):
        self._export_df(self.lz.table(self.level), "Save lipizone table",
                        f"lipizones_level{self.level}.csv")

    def _export_tree(self):
        self._export_df(self.lz.tree_table(), "Save lipizone tree", "lipizones_tree.csv")
