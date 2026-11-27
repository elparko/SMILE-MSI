"""Lipizones — hierarchical lipid territories of a tissue section.

A *lipizone* is a territory of pixels that share a membrane-lipid composition. The idea comes
from the spatial lipid atlas of the mouse brain (La Manno lab, EPFL): the lipid heterogeneity
across MALDI-MSI pixels is organised as a **tree**. Coarse splits separate grey from white
matter; deeper splits resolve cortical layers, nuclei, fibre tracts, the choroid plexus and
the ventricular walls. Lipizones partly mirror cell-type territories, and they also pick up
axon terminals far from the cell bodies.

Two methods build the tree. ``method="euclid"`` (the default) is a port of the atlas
authors' own pipeline, EUCLID (:mod:`smile_msi.euclid`): seeded NMF of the lipids, Harmony across
sections, k-means + backSPIN cuts gated by differential lipids and section continuity, and a
boosted classifier that must transfer each cut to held-out tissue. ``method="bisect"`` is an
independent, lighter implementation of the same idea (it came first here). Its recipe:

1. **Pixels × lipids.** The feature matrix on the chosen m/z set, per-pixel normalized, then
   ``log(1 + x/τ)`` with τ the intensity noise floor, so the transform is logarithmic at any
   normalization scale. Off-tissue background is dropped: only detected tissue that carries
   lipid signal is kept (:func:`tissue_scope`), within the caller's mask when one is given.
2. **Recursive bipartition.** Each node's pixels are standardized *within the node*, reduced
   by PCA and split in two by 2-means. The node's own variation drives the split, the way a
   drill-down re-clusters a region. Each lipid is weighted by its spatial autocorrelation
   inside the node (Moran's I over 4-neighbour pairs), so lipids that vary coherently across
   the node carry the split. Normalization spreads correlated noise over every feature, and
   the weighting keeps that noise from outvoting a territory marked by a single lipid.
3. **Two gates per split.** *Spatial coherence*: 4-neighbours must share a side more often
   than chance (a kappa, default at least 0.2). A salt-and-pepper split of a homogeneous node
   fails. *Held-out transfer*: the pixels are divided into two halves, whole tissue sections
   when the slide has two or more, otherwise a spatial checkerboard of blocks. A model trained
   on one half to reproduce the split must reproduce it on the other half, scored by the
   adjusted Rand index (ARI). A split that separates sections, or holds in one place only,
   fails. The ``"boosted"`` validator uses a gradient-boosted classifier on the lipids, closest
   to the atlas' classifier check.
4. **Stopping.** A node stops at the level limit, below the minimum size, or when its split
   fails a gate. Its status records which rule stopped it (:data:`STATUS_TEXT`).
5. **Readouts.** Every split records the ions that drive it: the standardized mean
   difference between its two children. Every node carries its mean lipid profile against the
   whole tissue, so its marker lipids can be read. Colours follow the hierarchy (``"tree"``),
   lipid similarity (``"similarity"``) or maximal contrast (``"distinct"``). A 2-D t-SNE /
   UMAP of a pixel subsample gives the embedding inset of the atlas figures.

:func:`dot_image` renders a label grid as the atlas' zoom-in: one antialiased dot per pixel on
a dark ground, coloured by lipizone.

Everything here is pure NumPy / SciPy / scikit-learn (no Qt), so the GUI, the scripting API
and the tests share it.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .constants import DEFAULT_TOL_PPM

SCHEMES = ("tree", "similarity", "distinct", "atlas")
METHODS = ("euclid", "bisect")
VALIDATIONS = ("auto", "sections", "blocks", "none")
VALIDATORS = ("centroid", "boosted")
EMBEDS = ("umap", "tsne", "none")

PAYLOAD_KIND = "lipizones"
PAYLOAD_VERSION = 1

_N_DRIVERS = 4            # ions kept per side of a split
_MIN_HALF = 20            # pixels a validation half needs before a split can be tested
_CHUNK = 65536            # rows per chunk for the whole-node passes (bounded transient RAM)
_SIL_SAMPLE = 2000        # pixels scored for a split's silhouette

# Node status vocabulary (what stopped a node, or that it split).
ST_SPLIT = "split"
ST_DEPTH = "max depth"
ST_SMALL = "too small"
ST_UNREPRODUCIBLE = "not reproducible"
ST_UNTESTABLE = "untestable"
ST_INCOHERENT = "not coherent"
ST_FLAT = "no structure"
ST_NO_CUT = "no acceptable split"          # EUCLID: no factor combination passed its criteria

#: Plain-language reason a lipizone is a leaf (what stopped its own split), for tables/UI.
STATUS_TEXT = {
    ST_SPLIT: "split",
    ST_DEPTH: "reached the level limit",
    ST_SMALL: "too small to split",
    ST_UNREPRODUCIBLE: "its split did not reproduce on held-out tissue",
    ST_INCOHERENT: "its split was salt-and-pepper, not territories",
    ST_UNTESTABLE: "its split could not be tested (a held-out half was too small)",
    ST_FLAT: "no lipid variation left to split",
    ST_NO_CUT: "no factor combination gave a two-way cut with enough differential lipids "
               "(and, across sections, continuity)",
    "leaf": "leaf",
}


def status_text(status: str) -> str:
    """The plain-language reading of a node ``status``."""
    return STATUS_TEXT.get(status, status)


# --------------------------------------------------------------------------- #
# tree nodes
# --------------------------------------------------------------------------- #
@dataclass
class LipizoneNode:
    """One node of the lipizone tree. The root (``id`` 0) is the whole scoped tissue.

    ``code`` is the child-index path from the root ("" for the root, "01" for the root's
    first child's second child). Children are ordered larger-first, so "0" is always the
    bigger half. ``drivers`` lists ``(mz, effect)`` for the ions that most separate this
    node's two children, in standardized-mean-difference units. A positive effect means the
    ion is higher in the first child, a negative one that it is higher in the second.

    The split readouts describe the split made *at* this node: ``reproducibility`` (held-out
    ARI), ``separation`` (silhouette in the split's own embedding) and ``coherence`` (how much
    more often 4-neighbours share a side than chance, a kappa: 0 = salt-and-pepper, 1 = two
    clean territories)."""
    id: int
    parent: int
    depth: int
    code: str
    size: int
    children: tuple = ()
    status: str = "leaf"
    reproducibility: float = float("nan")
    separation: float = float("nan")
    coherence: float = float("nan")
    drivers: list = field(default_factory=list)
    n_diff: int = -1                  # EUCLID: lipids differing between the children (-1 = n/a)
    detail: str = ""                  # why a node stopped, when the status alone does not say

    @property
    def is_leaf(self) -> bool:
        return len(self.children) == 0

    @property
    def name(self) -> str:
        """Hierarchical display name: "All tissue" for the root, else "LZ 1.2.1" (one digit
        per level, 1 = the larger child)."""
        if not self.code:
            return "All tissue"
        return "LZ " + ".".join(str(int(c) + 1) for c in self.code)

    def to_dict(self) -> dict:
        return {"id": int(self.id), "parent": int(self.parent), "depth": int(self.depth),
                "code": str(self.code), "size": int(self.size),
                "children": [int(c) for c in self.children], "status": str(self.status),
                "reproducibility": float(self.reproducibility),
                "separation": float(self.separation),
                "coherence": float(self.coherence),
                "drivers": [[float(m), float(e)] for m, e in self.drivers],
                "n_diff": int(self.n_diff), "detail": str(self.detail)}

    @classmethod
    def from_dict(cls, d: dict) -> "LipizoneNode":
        return cls(id=int(d["id"]), parent=int(d["parent"]), depth=int(d["depth"]),
                   code=str(d.get("code", "")), size=int(d.get("size", 0)),
                   children=tuple(int(c) for c in d.get("children", ())),
                   status=str(d.get("status", "leaf")),
                   reproducibility=_as_float(d.get("reproducibility")),
                   separation=_as_float(d.get("separation")),
                   coherence=_as_float(d.get("coherence")),
                   drivers=[(float(m), float(e)) for m, e in d.get("drivers", [])],
                   n_diff=int(d.get("n_diff", -1)), detail=str(d.get("detail", "")))


def _as_float(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


# --------------------------------------------------------------------------- #
# the result
# --------------------------------------------------------------------------- #
@dataclass
class Lipizones:
    """A lipizone tree plus one section's pixel assignment.

    The per-pixel arrays (``leaf_of``, ``pixel_index``, ``rows``, ``cols``) cover the
    *scoped* pixels only: the tissue that was clustered. ``pixel_index`` maps each back to
    its dataset pixel, and ``rows`` / ``cols`` place it on the displayed ``height × width``
    grid. A joint run over several sections returns one :class:`Lipizones` per section, all
    sharing the same ``nodes`` and ``profiles``, so a lipizone id means the same territory in
    every section.

    Read it at any **level** of the tree: :meth:`level_nodes` lists the lipizones of that cut
    (nodes at that depth, plus shallower leaves). :meth:`labels_at`, :meth:`label_image` and
    :meth:`colors_at` return index-aligned labels, grids and colours for it."""
    nodes: list
    leaf_of: np.ndarray
    pixel_index: np.ndarray
    rows: np.ndarray
    cols: np.ndarray
    height: int
    width: int
    n_pixels: int
    peaks: list
    profiles: np.ndarray
    peak_labels: list = None
    emb_coords: np.ndarray = None
    emb_pos: np.ndarray = None
    emb_method: str = ""
    validation: str = "none"
    n_units: int = 0
    params: dict = field(default_factory=dict)
    sample: str = ""
    source: str = ""                  # the dataset's source path, to match a result to its slide
    scheme_colors: dict = field(default_factory=dict)   # precomputed (n_nodes, 3) RGB per scheme

    def __post_init__(self):
        self.leaf_of = np.asarray(self.leaf_of, dtype=int)
        self.pixel_index = np.asarray(self.pixel_index, dtype=int)
        self.rows = np.asarray(self.rows, dtype=int)
        self.cols = np.asarray(self.cols, dtype=int)
        self.profiles = np.asarray(self.profiles, dtype=float)
        self.peaks = [float(p) for p in self.peaks]
        if self.peak_labels is None or len(self.peak_labels) != len(self.peaks):
            self.peak_labels = [""] * len(self.peaks)
        if self.emb_coords is not None:
            self.emb_coords = np.asarray(self.emb_coords, dtype=float)
            self.emb_pos = np.asarray(self.emb_pos, dtype=int)
        self.scheme_colors = {str(k): np.asarray(v, dtype=float).reshape(-1, 3)
                              for k, v in (self.scheme_colors or {}).items()}
        self._dfs = None
        self._color_cache = {}
        self._lut_cache = {}

    # ---- tree shape ------------------------------------------------------ #
    @property
    def n_nodes(self) -> int:
        return len(self.nodes)

    @property
    def max_level(self) -> int:
        """Depth of the deepest node (0 when the root never split)."""
        return max((n.depth for n in self.nodes), default=0)

    @property
    def method(self) -> str:
        """``"euclid"`` or ``"bisect"`` — which method built the tree."""
        return str(self.params.get("method", "bisect"))

    @property
    def transfer_label(self) -> str:
        """What a node's ``reproducibility`` measures: EUCLID's held-out classifier accuracy,
        or the bisect method's held-out adjusted Rand index."""
        return "held-out accuracy" if self.method == "euclid" else "held-out ARI"

    def euclid_id(self, nid: int) -> str:
        """EUCLID's lipizone id of a node: one digit per level (1 / 2 = which side of the cut,
        0 = not split that deep), padded to the tree's depth — e.g. ``"121000"``."""
        code = self.nodes[int(nid)].code
        return "".join(str(int(c) + 1) for c in code).ljust(max(1, self.max_level), "0")

    def dfs_order(self) -> list:
        """Every node id in depth-first order, first child before second."""
        if self._dfs is None:
            order, stack = [], [0]
            while stack:
                nid = stack.pop()
                order.append(nid)
                stack.extend(reversed(self.nodes[nid].children))
            self._dfs = order
        return list(self._dfs)

    @property
    def leaves(self) -> list:
        """Leaf ids in depth-first order: the finest lipizones."""
        return [nid for nid in self.dfs_order() if self.nodes[nid].is_leaf]

    @property
    def n_leaves(self) -> int:
        return len(self.leaves)

    def subtree(self, nid: int) -> list:
        """``nid`` and all its descendants."""
        out, stack = [], [int(nid)]
        while stack:
            k = stack.pop()
            out.append(k)
            stack.extend(self.nodes[k].children)
        return out

    def node_sizes(self) -> np.ndarray:
        """``(n_nodes,)`` pixels of *this section* in every node (its whole subtree). For a
        single slide this equals each node's ``size``; in a joint run ``size`` is pooled over
        all sections while this counts only this one."""
        cached = getattr(self, "_sizes", None)
        if cached is None:
            cached = np.bincount(self.leaf_of, minlength=self.n_nodes).astype(int)
            for nd in sorted(self.nodes, key=lambda t: -t.depth):
                if nd.parent >= 0:
                    cached[nd.parent] += cached[nd.id]
            self._sizes = cached
        return cached.copy()

    def ancestors(self, nid: int) -> list:
        """Ids from the root down to ``nid`` (inclusive)."""
        path, k = [], int(nid)
        while k >= 0:
            path.append(k)
            k = self.nodes[k].parent
        return path[::-1]

    def clamp_level(self, level) -> int:
        """``level`` clamped to ``[0, max_level]``; ``None`` means the finest level."""
        if level is None:
            return self.max_level
        return int(max(0, min(int(level), self.max_level)))

    def level_nodes(self, level=None) -> list:
        """The lipizones of the cut at ``level``, in depth-first order. These are the nodes at
        exactly that depth, plus any leaf that stopped shallower."""
        lv = self.clamp_level(level)
        return [nid for nid in self.dfs_order()
                if self.nodes[nid].depth == lv or (self.nodes[nid].is_leaf and self.nodes[nid].depth < lv)]

    def _cut_lut(self, level) -> np.ndarray:
        """``(n_nodes,)`` map from every node at or below the cut to its position in
        :meth:`level_nodes`; ``-1`` for nodes above the cut."""
        lv = self.clamp_level(level)
        lut = self._lut_cache.get(lv)
        if lut is None:
            lut = np.full(self.n_nodes, -1, dtype=int)
            for pos, nid in enumerate(self.level_nodes(lv)):
                lut[self.subtree(nid)] = pos
            self._lut_cache[lv] = lut
        return lut

    # ---- labels ------------------------------------------------------------ #
    def labels_at(self, level=None) -> np.ndarray:
        """Per scoped pixel: its lipizone's position in :meth:`level_nodes` at ``level``."""
        return self._cut_lut(level)[self.leaf_of]

    def full_labels(self, level=None) -> np.ndarray:
        """Per *dataset* pixel lipizone id at ``level``, ``-1`` for pixels outside the scope."""
        out = np.full(int(self.n_pixels), -1, dtype=int)
        out[self.pixel_index] = self.labels_at(level)
        return out

    def label_image(self, level=None) -> np.ndarray:
        """``(height, width)`` int grid of lipizone ids at ``level``; ``-1`` where no scoped
        pixel sits."""
        img = np.full((int(self.height), int(self.width)), -1, dtype=int)
        img[self.rows, self.cols] = self.labels_at(level)
        return img

    def node_mask(self, nid: int) -> np.ndarray:
        """Per-dataset-pixel boolean mask of lipizone ``nid`` (its whole subtree)."""
        inside = np.zeros(self.n_nodes, dtype=bool)
        inside[self.subtree(nid)] = True
        out = np.zeros(int(self.n_pixels), dtype=bool)
        out[self.pixel_index[inside[self.leaf_of]]] = True
        return out

    def position_grid(self) -> np.ndarray:
        """``(height, width)`` grid of each cell's position in the scoped arrays (``-1`` =
        no scoped pixel). Cached: it makes a hover lookup O(1)."""
        grid = getattr(self, "_pos_grid", None)
        if grid is None:
            grid = np.full((int(self.height), int(self.width)), -1, dtype=np.int64)
            grid[self.rows, self.cols] = np.arange(self.rows.size)
            self._pos_grid = grid
        return grid

    def node_at(self, row: int, col: int, level=None):
        """The lipizone node id under grid cell ``(row, col)`` at ``level``, or ``None``."""
        r, c = int(row), int(col)
        if not (0 <= r < int(self.height) and 0 <= c < int(self.width)):
            return None
        pos = int(self.position_grid()[r, c])
        if pos < 0:
            return None
        k = int(self._cut_lut(level)[self.leaf_of[pos]])
        nodes = self.level_nodes(level)
        return nodes[k] if 0 <= k < len(nodes) else None

    # ---- colours ----------------------------------------------------------- #
    def node_colors(self, scheme: str = "tree") -> np.ndarray:
        """``(n_nodes, 3)`` float RGB in 0..1 for every node under ``scheme``. For
        ``"distinct"`` the colours follow depth-first rank; use :meth:`colors_at` for a cut,
        which re-spreads them over that level's lipizones."""
        scheme = scheme if scheme in SCHEMES else "tree"
        if scheme in self.scheme_colors and self.scheme_colors[scheme].shape[0] == self.n_nodes:
            return self.scheme_colors[scheme].copy()
        if scheme == "atlas":
            scheme = "tree"                                  # no atlas colours stored: hierarchy
        cached = self._color_cache.get(scheme)
        if cached is None:
            if scheme == "similarity":
                cached = _similarity_colors(self.profiles, self.nodes)
            elif scheme == "distinct":
                cached = np.zeros((self.n_nodes, 3))
                order = self.dfs_order()
                cached[order] = distinct_colors(len(order))
            else:
                cached = _tree_colors(self.nodes)
            self._color_cache[scheme] = cached
        return cached.copy()

    def colors_at(self, level=None, scheme: str = "tree") -> np.ndarray:
        """``(K, 3)`` float RGB aligned to :meth:`level_nodes` at ``level``."""
        nodes = self.level_nodes(level)
        if scheme == "distinct":
            return distinct_colors(len(nodes))
        return self.node_colors(scheme)[nodes]

    def in_node(self, nid) -> np.ndarray:
        """Per scoped pixel: True when it lies in lipizone ``nid`` (its whole subtree)."""
        inside = np.zeros(self.n_nodes, dtype=bool)
        inside[self.subtree(nid)] = True
        return inside[self.leaf_of]

    def display_grid(self, level=None, scheme: str = "tree", highlight=None, dim: float = 0.22,
                     background=(0, 0, 0)):
        """``(grid, colors)`` ready for :func:`dot_image`. With ``highlight`` (a node id at any
        depth), pixels outside that lipizone keep their colour at ``dim`` brightness over
        ``background``, so the chosen territory stands out and the rest stays readable."""
        lv = self.clamp_level(level)
        grid = self.label_image(lv)
        cols = self.colors_at(lv, scheme)
        if highlight is None or not (0 <= int(highlight) < self.n_nodes):
            return grid, cols
        inside = np.zeros(grid.shape, dtype=bool)
        inside[self.rows, self.cols] = self.in_node(int(highlight))
        K = cols.shape[0]
        grid = np.where((grid >= 0) & ~inside, grid + K, grid)
        bg = _rgb255(np.asarray(background).reshape(1, 3))[0] / 255.0
        dimmed = cols * float(dim) + bg * (1.0 - float(dim))
        return grid, np.vstack([cols, dimmed])

    def point_colors(self, level=None, scheme: str = "tree", highlight=None, dim: float = 0.22):
        """``(m, 3)`` RGB for the embedded pixels at ``level`` (dimmed outside ``highlight``),
        matching :meth:`display_grid`. Empty when there is no embedding."""
        if self.emb_coords is None:
            return np.zeros((0, 3))
        cols = self.colors_at(level, scheme)[self.labels_at(level)[self.emb_pos]]
        if highlight is not None and 0 <= int(highlight) < self.n_nodes:
            keep = self.in_node(int(highlight))[self.emb_pos]
            cols = np.where(keep[:, None], cols, cols * float(dim))
        return cols

    # ---- lipid readouts -------------------------------------------------- #
    def peak_name(self, mz: float) -> str:
        """The label recorded for ``mz`` (an annotation), else ``m/z 760.5851``."""
        for p, lab in zip(self.peaks, self.peak_labels):
            if abs(p - float(mz)) <= 1e-9 and lab:
                return str(lab)
        return f"m/z {float(mz):.4f}"

    def markers(self, nid: int, top: int = 5, depleted: bool = False) -> list:
        """The ions most enriched (or, with ``depleted``, most depleted) in lipizone ``nid``
        against the whole scoped tissue: ``[(mz, z)]``, where ``z`` is the node's mean in
        tissue-wide standard-deviation units."""
        prof = self.profiles[int(nid)]
        if prof.size == 0:
            return []
        order = np.argsort(prof if depleted else -prof, kind="stable")[:int(top)]
        return [(self.peaks[j], float(prof[j])) for j in order
                if (prof[j] < 0 if depleted else prof[j] > 0)]

    def split_drivers(self, nid: int) -> tuple:
        """``(up_in_first, up_in_second)``: each a list of ``(mz, effect)`` for the ions
        that separate ``nid``'s two children. Both are empty for a leaf."""
        node = self.nodes[int(nid)]
        first = [(m, e) for m, e in node.drivers if e > 0]
        second = [(m, -e) for m, e in node.drivers if e < 0]
        return (sorted(first, key=lambda t: -t[1]), sorted(second, key=lambda t: -t[1]))

    def split_score(self, nid: int) -> float:
        """Held-out reproducibility of the split that *created* ``nid`` (its parent's), NaN
        for the root."""
        par = self.nodes[int(nid)].parent
        return float("nan") if par < 0 else float(self.nodes[par].reproducibility)

    # ---- tables ------------------------------------------------------------ #
    def table(self, level=None, top: int = 3):
        """One row per lipizone at ``level`` (default: the finest): name, level, pixels,
        share of the tissue, reproducibility of the split that made it, why it stopped, its
        top marker ions and its colour (the ``tree`` scheme)."""
        import pandas as pd

        lv = self.clamp_level(level)
        nodes = self.level_nodes(lv)
        cols = self.colors_at(lv, "tree")
        total = max(1, int(self.leaf_of.size))
        counts = np.bincount(self.labels_at(lv), minlength=len(nodes))
        rows = []
        for pos, nid in enumerate(nodes):
            nd = self.nodes[nid]
            rows.append({
                "lipizone": nd.name,
                "level": int(nd.depth),
                "pixels": int(counts[pos]),
                "fraction": round(float(counts[pos]) / total, 5),
                "split reproducibility": round(self.split_score(nid), 3),
                **({"EUCLID id": self.euclid_id(nid)} if self.method == "euclid" else {}),
                "why it stops": status_text(nd.status) if nd.is_leaf else "splits further below",
                "top markers": "; ".join(f"{self.peak_name(m)} (z {z:+.2f})"
                                         for m, z in self.markers(nid, top)),
                "color": _hex(cols[pos]),
            })
        df = pd.DataFrame(rows)
        df.attrs["level"] = lv
        return df

    def tree_table(self):
        """Every node of the tree: parent, level, size, what stopped it or how well its split
        reproduced, and the ions driving each split."""
        import pandas as pd

        rows = []
        sizes = self.node_sizes()
        for nid in self.dfs_order():
            nd = self.nodes[nid]
            up1, up2 = self.split_drivers(nid)
            rows.append({
                "lipizone": nd.name,
                "parent": self.nodes[nd.parent].name if nd.parent >= 0 else "",
                "level": int(nd.depth),
                "pixels": int(sizes[nid]),
                "status": status_text(nd.status),
                "reproducibility": round(float(nd.reproducibility), 3),
                "separation": round(float(nd.separation), 3),
                "coherence": round(float(nd.coherence), 3),
                **({"differential lipids": int(nd.n_diff)} if self.method == "euclid" else {}),
                "higher in first child": "; ".join(self.peak_name(m) for m, _ in up1),
                "higher in second child": "; ".join(self.peak_name(m) for m, _ in up2),
            })
        return pd.DataFrame(rows)

    def composition(self, masks: dict, level=None):
        """Share of each region's tissue in every lipizone at ``level``.

        ``masks`` maps a region name to a per-dataset-pixel boolean mask. Returns a DataFrame
        with one row per lipizone and one column per region, each column summing to 1 over the
        region's scoped pixels. This readout shows a lipizone-specific remodelling between
        conditions."""
        import pandas as pd

        lv = self.clamp_level(level)
        nodes = self.level_nodes(lv)
        lab = self.full_labels(lv)
        out = {"lipizone": [self.nodes[n].name for n in nodes]}
        for name, mk in (masks or {}).items():
            m = np.asarray(mk, dtype=bool)
            if m.shape[0] != lab.shape[0]:
                continue
            sel = lab[m & (lab >= 0)]
            cnt = np.bincount(sel, minlength=len(nodes)).astype(float)
            out[str(name)] = np.round(cnt / cnt.sum(), 5) if cnt.sum() > 0 else cnt
        return pd.DataFrame(out)

    def to_segmentation(self, level=None):
        """The cut at ``level`` as a :class:`~smile_msi.spatial.Segmentation`, so it drops
        into the Segmentation tab's region builder and every per-group analysis."""
        from .spatial import Segmentation

        lv = self.clamp_level(level)
        img = self.label_image(lv).astype(float)
        img[img < 0] = np.nan
        return Segmentation(labels=self.full_labels(lv), label_image=img, peaks=list(self.peaks),
                            n_clusters=len(self.level_nodes(lv)),
                            explained_variance=float("nan"), silhouette=float("nan"))

    def summary(self) -> str:
        units = {"sections": "held-out sections", "blocks": "held-out spatial blocks",
                 "pixels": "held-out random pixels",
                 "none": "no held-out check"}.get(self.validation, self.validation)
        who = f"{self.sample}: " if self.sample else ""
        if self.method == "euclid":
            who += "EUCLID — "
        return (f"{who}{self.n_leaves} lipizones over {self.max_level} levels "
                f"({int(self.leaf_of.size):,} pixels; {units})")

    # ---- persistence ------------------------------------------------------- #
    def to_payload(self) -> dict:
        """A JSON-native dict (lists, not arrays) that :meth:`from_payload` rebuilds exactly.
        The run history stores it, so a re-opened run shows the full interactive view."""
        return {
            "kind": PAYLOAD_KIND, "version": PAYLOAD_VERSION,
            "nodes": [n.to_dict() for n in self.nodes],
            "leaf_of": self.leaf_of.tolist(),
            "pixel_index": self.pixel_index.tolist(),
            "rows": self.rows.tolist(), "cols": self.cols.tolist(),
            "height": int(self.height), "width": int(self.width), "n_pixels": int(self.n_pixels),
            "peaks": list(self.peaks), "peak_labels": [str(x) for x in self.peak_labels],
            "profiles": np.round(self.profiles, 6).tolist(),
            "emb_coords": None if self.emb_coords is None else np.round(self.emb_coords, 5).tolist(),
            "emb_pos": None if self.emb_pos is None else self.emb_pos.tolist(),
            "emb_method": str(self.emb_method),
            "validation": str(self.validation), "n_units": int(self.n_units),
            "params": dict(self.params), "sample": str(self.sample),
            "source": str(self.source),
            "scheme_colors": {k: np.round(v, 5).tolist() for k, v in self.scheme_colors.items()},
        }

    @classmethod
    def from_payload(cls, d: dict) -> "Lipizones":
        prof = np.asarray(d.get("profiles") or [], dtype=float)
        if prof.ndim != 2:
            prof = prof.reshape(len(d["nodes"]), len(d.get("peaks") or []))
        emb = d.get("emb_coords")
        return cls(
            nodes=[LipizoneNode.from_dict(n) for n in d["nodes"]],
            leaf_of=d["leaf_of"], pixel_index=d["pixel_index"], rows=d["rows"], cols=d["cols"],
            height=int(d["height"]), width=int(d["width"]), n_pixels=int(d["n_pixels"]),
            peaks=d.get("peaks") or [], profiles=prof, peak_labels=d.get("peak_labels"),
            emb_coords=(None if emb is None else np.asarray(emb, dtype=float).reshape(-1, 2)),
            emb_pos=d.get("emb_pos"), emb_method=str(d.get("emb_method", "")),
            validation=str(d.get("validation", "none")), n_units=int(d.get("n_units", 0)),
            params=dict(d.get("params") or {}), sample=str(d.get("sample", "")),
            source=str(d.get("source", "")), scheme_colors=d.get("scheme_colors") or {})


def is_payload(obj) -> bool:
    """True for a dict produced by :meth:`Lipizones.to_payload`."""
    return isinstance(obj, dict) and obj.get("kind") == PAYLOAD_KIND


def as_lipizones(obj):
    """A :class:`Lipizones` from itself or from its stored payload, else ``None``."""
    if isinstance(obj, Lipizones):
        return obj
    if is_payload(obj):
        return Lipizones.from_payload(obj)
    return None


def sample_composition(results, level=None, groups=None):
    """Share of each sample's tissue in every lipizone at ``level``, for a joint run.

    ``results`` is the list :func:`lipizones_joint` returns (one tree). The DataFrame has one
    row per lipizone and one column per sample, and each column sums to 1. With ``groups``
    (sample name → group label), a mean column per group follows, plus ``delta`` (second group
    minus first) when there are exactly two groups. This is the across-animal readout of a
    lipizone-specific remodelling. It is descriptive: with a handful of animals per group,
    read it as effect sizes, not tests."""
    import pandas as pd

    results = list(results)
    if not results:
        return pd.DataFrame()
    ref = results[0]
    lv = ref.clamp_level(level)
    nodes = ref.level_nodes(lv)
    out = {"lipizone": [ref.nodes[n].name for n in nodes]}
    shares = {}
    for lz in results:
        cnt = np.bincount(lz.labels_at(lv), minlength=len(nodes)).astype(float)
        col = cnt / cnt.sum() if cnt.sum() > 0 else cnt
        name = lz.sample or f"sample {len(shares) + 1}"
        shares[name] = col
        out[name] = np.round(col, 5)
    if groups:
        order = []
        for name in shares:
            g = str(groups.get(name, "") or "")
            if g and g not in order:
                order.append(g)
        means = {}
        for g in order:
            cols = [shares[nm] for nm in shares if str(groups.get(nm, "") or "") == g]
            means[g] = np.mean(cols, axis=0)
            out[f"mean {g}"] = np.round(means[g], 5)
        if len(order) == 2:
            out[f"delta ({order[1]} - {order[0]})"] = np.round(means[order[1]] - means[order[0]], 5)
    df = pd.DataFrame(out)
    df.attrs["level"] = lv
    return df


# --------------------------------------------------------------------------- #
# public entry points
# --------------------------------------------------------------------------- #
def lipizones(ds, peaks, *, method: str = "euclid", max_depth: int = 6, min_size: int = 0,
              min_reproducibility: float = 0.5, min_coherence: float = 0.2,
              validation: str = "auto",
              validator: str = "centroid", n_components: int = 10,
              spatial_weighting: bool = True, embed: str = "tsne",
              embed_sample: int = 3000, tol_ppm: float = DEFAULT_TOL_PPM, norm: str = "tic",
              log1p: bool = True, mask=None, sections=None, block_px: int = 0,
              max_fit: int = 15000, peak_labels=None, random_state: int = 0,
              K: int = 60, min_diff_lipids: int = 2, min_fc: float = 0.2,
              min_accuracy: float = 0.6, combinations: int = 20,
              min_nonzero_sections: int = 2, feature_selection: bool = False,
              harmony: bool = True, progress=None) -> Lipizones:
    """Find the lipizones of one slide.

    ``method="euclid"`` (default) runs the atlas authors' pipeline (:mod:`smile_msi.euclid`):
    ``max_depth`` is the number of levels (EUCLID's six-digit ids), ``min_size`` its
    ``min_voxels`` (0 = EUCLID's 150), ``K`` the k-means over-clustering per cut,
    ``min_diff_lipids`` / ``min_fc`` the differential-lipid criterion, ``min_accuracy`` the
    held-out classifier accuracy a cut needs, ``combinations`` how many factor subsets are tried
    per node, ``min_nonzero_sections`` the continuity rule (applied when there are more
    sections than this; with fewer, ``min_coherence`` is the spatial test in its place),
    ``feature_selection`` EUCLID's Moran/variance feature pick and ``harmony`` the batch
    correction across sections. The remaining knobs (``min_reproducibility``, ``validator``,
    ``n_components``,
    ``spatial_weighting``, ``log1p``, ``block_px``, ``max_fit``) belong to ``method="bisect"``.

    ``peaks`` is the lipid feature set (m/z). ``max_depth`` caps the number of levels, so a
    slide has at most ``2**max_depth`` lipizones. ``min_size`` is the smallest lipizone in
    pixels; 0 picks 0.4 % of the tissue, at least 20 pixels. ``min_reproducibility`` is the
    held-out transfer a split needs (ARI, 0..1), and ``min_coherence`` its spatial coherence
    (kappa; 0 turns the gate off). ``spatial_weighting`` weights each lipid by its
    within-node spatial autocorrelation. Set ``validation`` to ``"sections"`` to
    hold out whole tissue sections, ``"blocks"`` for a spatial checkerboard, ``"auto"`` for
    sections when the slide has two or more, and ``"none"`` to split on size alone.
    ``validator`` is ``"centroid"`` (a nearest-centroid rule in the half's own embedding
    predicts the held-out half) or ``"boosted"`` (a gradient-boosted classifier on the lipids
    does).

    ``mask`` restricts the analysis to those dataset pixels (intersected with the lipid-bearing
    tissue); by default the detected tissue is used, falling back to every pixel. ``sections`` gives explicit per-pixel section ids
    (``-1`` = none) for held-out validation. ``embed`` adds a UMAP / t-SNE of ``embed_sample``
    pixels for the inset (``"none"`` skips it). ``peak_labels`` names the features for the
    readouts. ``progress(done, total)`` is called on a 0..100 scale.
    """
    from . import spatial

    peaks = [float(p) for p in peaks]
    if not peaks:
        raise ValueError("lipizones need at least one feature (m/z)")
    _check_choice("method", method, METHODS)
    _check_choice("validation", validation, VALIDATIONS)
    _check_choice("validator", validator, VALIDATORS)
    _check_choice("embed", embed, EMBEDS)
    if method == "euclid":
        return _lipizones_euclid(
            ds, peaks, max_depth=max_depth, min_size=min_size, validation=validation,
            embed=embed, embed_sample=embed_sample, tol_ppm=tol_ppm, norm=norm, mask=mask,
            sections=sections, peak_labels=peak_labels, random_state=random_state, K=K,
            min_diff_lipids=min_diff_lipids, min_fc=min_fc, min_accuracy=min_accuracy,
            combinations=combinations, min_nonzero_sections=min_nonzero_sections,
            min_coherence=min_coherence, feature_selection=feature_selection, harmony=harmony,
            progress=progress)
    _tick(progress, 0)
    X = spatial.feature_matrix(ds, peaks, tol_ppm=tol_ppm, norm=norm)
    _tick(progress, 8)
    n_total = int(ds.n_pixels)
    if mask is not None:
        scope = np.asarray(mask, dtype=bool).copy()
        if scope.shape[0] != n_total:
            raise ValueError("mask length does not match the dataset's pixel count")
        scope = _within_tissue(scope, tissue_scope(ds, peaks, tol_ppm=tol_ppm))
    else:
        scope = tissue_scope(ds, peaks, tol_ppm=tol_ppm)
    scope &= np.isfinite(X).all(axis=1)
    idx = np.flatnonzero(scope)
    if idx.size < 4:
        raise ValueError("too few pixels in scope to find lipizones")
    Xs = _prep(X[idx], log1p)
    del X
    rows, cols = ds._pixel_rows_cols()
    rows, cols = np.asarray(rows)[idx], np.asarray(cols)[idx]

    sec = None
    if sections is not None:
        sec = np.asarray(sections, dtype=int)[idx]
    elif validation in ("auto", "sections"):
        try:
            sec = np.asarray(spatial.sample_labels(ds), dtype=int)[idx]
        except Exception:                                   # noqa: BLE001 — fall back to blocks
            sec = None
    folds, kind, n_units = spatial_folds(rows, cols, sections=sec, validation=validation,
                                         block_px=block_px)
    params = _params_record(locals())
    params["method"] = "bisect"
    edges = grid_edges(rows, cols)
    core = _core(Xs, folds, max_depth=max_depth, min_size=min_size,
                 min_reproducibility=min_reproducibility, min_coherence=min_coherence,
                 spatial_weighting=spatial_weighting, validator=validator,
                 n_components=n_components, embed=embed, embed_sample=embed_sample,
                 max_fit=max_fit, random_state=random_state, validation=kind, peaks=peaks,
                 edges=edges, progress=progress)
    nodes, leaf_of, profiles, emb, emb_pos, emb_used = core
    _tick(progress, 100)
    return Lipizones(nodes=nodes, leaf_of=leaf_of, pixel_index=idx, rows=rows, cols=cols,
                     height=int(ds.height), width=int(ds.width), n_pixels=n_total,
                     peaks=peaks, profiles=profiles, peak_labels=_labels(peak_labels, peaks),
                     emb_coords=emb, emb_pos=emb_pos, emb_method=emb_used,
                     validation=kind, n_units=n_units, params=params,
                     source=str(getattr(ds, "source", "") or ""))


def lipizones_joint(datasets, peaks, *, names=None, masks=None, standardize_per_sample: bool = True,
                    method: str = "euclid",
                    max_depth: int = 6, min_size: int = 0, min_reproducibility: float = 0.5,
                    min_coherence: float = 0.2, validation: str = "auto", validator: str = "centroid",
                    n_components: int = 10, spatial_weighting: bool = True,
                    embed: str = "tsne", embed_sample: int = 3000,
                    tol_ppm: float = DEFAULT_TOL_PPM, norm: str = "tic", log1p: bool = True,
                    block_px: int = 0, max_fit: int = 15000, peak_labels=None,
                    random_state: int = 0, release_cubes: bool = False,
                    K: int = 60, min_diff_lipids: int = 2, min_fc: float = 0.2,
                    min_accuracy: float = 0.6, combinations: int = 20,
                    min_nonzero_sections: int = 2, feature_selection: bool = False,
                    harmony: bool = True, learn_on=None, progress=None) -> list:
    """Find lipizones jointly over several sections (one dataset each) on a shared feature
    axis, so a lipizone id names the same territory in every section.

    Each section's pixels are z-scored per lipid first (``standardize_per_sample``), a light
    batch alignment. With ``validation="auto"`` the sections themselves are the held-out
    units: a split is kept only when a model fit on one group of sections reproduces it on
    the others. Returns one :class:`Lipizones` per dataset, all sharing the tree.
    ``release_cubes`` frees each slide's in-RAM cube once its feature block is extracted, so a
    large cohort holds one cube at a time (the geometry the result needs survives).

    With ``method="euclid"`` (default) the samples are EUCLID's sections: the seeded NMF is
    harmonized across them (no per-sample z-scoring), they are the train / validation / test
    units, and ``learn_on`` (sample names or indices) learns the tree on those samples only and
    transfers it to every sample with the learned classifiers — EUCLID's case/control flow,
    learning on controls. The EUCLID settings are those of :func:`lipizones`."""
    from . import spatial

    datasets = list(datasets)
    if not datasets:
        raise ValueError("lipizones_joint needs at least one dataset")
    peaks = [float(p) for p in peaks]
    if not peaks:
        raise ValueError("lipizones need at least one feature (m/z)")
    _check_choice("method", method, METHODS)
    _check_choice("validation", validation, VALIDATIONS)
    _check_choice("validator", validator, VALIDATORS)
    _check_choice("embed", embed, EMBEDS)
    names = list(names) if names is not None else [f"sample {i + 1}" for i in range(len(datasets))]
    masks = list(masks) if masks is not None else [None] * len(datasets)
    # several region samples can share one loaded slide: free it only after its last use
    last_use = {id(ds): i for i, ds in enumerate(datasets)}
    blocks, meta = [], []
    for si, ds in enumerate(datasets):
        X = spatial.feature_matrix(ds, peaks, tol_ppm=tol_ppm, norm=norm)
        mk = masks[si]
        tissue = tissue_scope(ds, peaks, tol_ppm=tol_ppm)
        scope = tissue if mk is None else _within_tissue(np.asarray(mk, dtype=bool).copy(), tissue)
        scope &= np.isfinite(X).all(axis=1)
        idx = np.flatnonzero(scope)
        if method == "euclid":
            Xs = np.clip(np.nan_to_num(np.asarray(X[idx], dtype=float)), 0, None)
        else:
            Xs = _prep(X[idx], log1p)
            if standardize_per_sample and Xs.shape[0] > 1:
                Xs = spatial._zscore_cols(Xs)
        r, c = ds._pixel_rows_cols()
        blocks.append(Xs)
        meta.append((ds, idx, np.asarray(r)[idx], np.asarray(c)[idx]))
        del X
        if release_cubes and hasattr(ds, "release") and last_use[id(ds)] == si:
            ds.release()
        _tick(progress, int(10 * (si + 1) / len(datasets)))
    Xall = np.vstack(blocks)
    if Xall.shape[0] < 4:
        raise ValueError("too few pixels in scope to find lipizones")
    sec = np.concatenate([np.full(b.shape[0], si, dtype=int) for si, b in enumerate(blocks)])
    rows = np.concatenate([m[2] for m in meta])
    cols = np.concatenate([m[3] for m in meta])
    if method == "euclid":
        names_l = [str(x) for x in names]
        learn_mask = None
        if learn_on is not None:
            want = [names_l.index(str(x)) if str(x) in names_l else int(x) for x in learn_on]
            learn_mask = np.isin(sec, want)
        params = _params_record(locals())
        return _joint_euclid(
            Xall, sec, rows, cols, meta, names, peaks, params=params, learn_mask=learn_mask,
            max_depth=max_depth, min_size=min_size, embed=embed, embed_sample=embed_sample,
            peak_labels=peak_labels, random_state=random_state, K=K,
            min_diff_lipids=min_diff_lipids, min_fc=min_fc, min_accuracy=min_accuracy,
            combinations=combinations, min_nonzero_sections=min_nonzero_sections,
            min_coherence=min_coherence, feature_selection=feature_selection, harmony=harmony,
            progress=progress)
    folds, kind, n_units = spatial_folds(rows, cols, sections=sec, validation=validation,
                                         block_px=block_px)
    params = _params_record(locals())
    params["method"] = "bisect"
    edges = grid_edges(rows, cols, sections=sec)
    nodes, leaf_of, profiles, emb, emb_pos, emb_used = _core(
        Xall, folds, max_depth=max_depth, min_size=min_size,
        min_reproducibility=min_reproducibility, min_coherence=min_coherence,
        spatial_weighting=spatial_weighting, validator=validator, n_components=n_components,
        embed=embed, embed_sample=embed_sample, max_fit=max_fit, random_state=random_state,
        validation=kind, peaks=peaks, edges=edges, progress=progress, progress_lo=10)
    labels = _labels(peak_labels, peaks)
    out, start = [], 0
    for si, (ds, idx, r, c) in enumerate(meta):
        stop = start + idx.size
        e_coords = e_pos = None
        if emb is not None:
            sel = (emb_pos >= start) & (emb_pos < stop)
            e_coords, e_pos = emb[sel], emb_pos[sel] - start
        # the per-sample node sizes are the pooled ones: the tree is shared
        out.append(Lipizones(nodes=nodes, leaf_of=leaf_of[start:stop], pixel_index=idx, rows=r,
                             cols=c, height=int(ds.height), width=int(ds.width),
                             n_pixels=int(ds.n_pixels), peaks=peaks, profiles=profiles,
                             peak_labels=labels, emb_coords=e_coords, emb_pos=e_pos,
                             emb_method=emb_used, validation=kind, n_units=n_units,
                             params=params, sample=str(names[si]),
                             source=str(getattr(ds, "source", "") or "")))
        start = stop
    _tick(progress, 100)
    return out


def _euclid_settings(max_depth, min_size, K, min_diff_lipids, min_fc, min_accuracy,
                     combinations, min_nonzero_sections, min_coherence=0.2) -> dict:
    return dict(max_levels=int(max(0, max_depth)), min_coherence=float(min_coherence),
                min_voxels=int(min_size) if min_size and int(min_size) > 0 else 150,
                K=int(K), min_diff_lipids=int(min_diff_lipids), min_fc=float(min_fc),
                acc_thr=float(min_accuracy), combinations=int(combinations),
                min_nonzero_sections=int(min_nonzero_sections))


def _euclid_params(base: dict, settings: dict, run, feature_selection, harmony) -> dict:
    out = dict(base)
    out.update(method="euclid", feature_selection=bool(feature_selection), harmony=bool(harmony))
    for k, v in settings.items():
        out[f"euclid_{k}"] = v
    for k, v in run.detail.items():
        out[f"euclid_{k}"] = v if isinstance(v, (str, bool, int, float)) else str(v)
    return out


def _euclid_embedding(run, nodes, embed, embed_sample, random_state):
    """The inset: EUCLID's t-SNE of the standardized harmonized NMF embedding (``"tsne"``), or a
    UMAP of the same embedding, on a leaf-stratified pixel sample."""
    if embed == "none":
        return None, None, ""
    pos = _embed_positions(run.leaf_of, nodes, run.leaf_of.size, embed_sample, random_state)
    from . import euclid as E
    if embed == "tsne":
        coords = E.tsne(run.G_std, pos, random_state=42)
        return coords, pos, "TSNE"
    from .multivariate import _reduce_2d
    coords, used = _reduce_2d(np.asarray(run.G_std[pos], dtype=float), embed, random_state)
    return np.asarray(coords, dtype=float), pos, str(used).upper()


def _lipizones_euclid(ds, peaks, *, max_depth, min_size, validation, embed, embed_sample,
                      tol_ppm, norm, mask, sections, peak_labels, random_state, K,
                      min_diff_lipids, min_fc, min_accuracy, combinations,
                      min_nonzero_sections, feature_selection, harmony, progress,
                      min_coherence=0.2):
    """One slide through :func:`smile_msi.euclid.run`, packed as a :class:`Lipizones`."""
    from . import euclid as E
    from . import spatial

    _tick(progress, 0)
    X = spatial.feature_matrix(ds, peaks, tol_ppm=tol_ppm, norm=norm)
    n_total = int(ds.n_pixels)
    if mask is not None:
        scope = np.asarray(mask, dtype=bool).copy()
        if scope.shape[0] != n_total:
            raise ValueError("mask length does not match the dataset's pixel count")
        scope = _within_tissue(scope, tissue_scope(ds, peaks, tol_ppm=tol_ppm))
    else:
        scope = tissue_scope(ds, peaks, tol_ppm=tol_ppm)
    scope &= np.isfinite(X).all(axis=1)
    idx = np.flatnonzero(scope)
    if idx.size < 4:
        raise ValueError("too few pixels in scope to find lipizones")
    Xr = np.clip(np.nan_to_num(np.asarray(X[idx], dtype=float)), 0, None)
    del X
    rows, cols = ds._pixel_rows_cols()
    rows, cols = np.asarray(rows)[idx], np.asarray(cols)[idx]
    sec = np.zeros(idx.size, dtype=int)
    if sections is not None:
        sec = np.asarray(sections, dtype=int)[idx]
    elif validation in ("auto", "sections"):
        try:
            lab = np.asarray(spatial.sample_labels(ds), dtype=int)[idx]
            if np.unique(lab[lab >= 0]).size >= 2:
                sec = lab
        except Exception:                                   # noqa: BLE001 — one section
            pass
    settings = _euclid_settings(max_depth, min_size, K, min_diff_lipids, min_fc, min_accuracy,
                                combinations, min_nonzero_sections, min_coherence)
    run = E.run(Xr, sec, rows=rows, cols=cols, edges=grid_edges(rows, cols), peaks=peaks,
                feature_selection=feature_selection, harmony=harmony,
                random_state=random_state, progress=progress, **settings)
    nodes = run.tree.nodes
    _tick(progress, 82)
    profiles = _profiles(E.percentile_scale(Xr), nodes, run.leaf_of)
    emb, emb_pos, emb_used = _euclid_embedding(run, nodes, embed, embed_sample, random_state)
    base = {"embed": embed, "embed_sample": int(embed_sample), "tol_ppm": float(tol_ppm),
            "norm": str(norm), "max_depth": int(max_depth), "min_size": int(min_size),
            "validation": str(validation), "random_state": int(random_state)}
    lz = Lipizones(nodes=nodes, leaf_of=run.leaf_of, pixel_index=idx, rows=rows, cols=cols,
                   height=int(ds.height), width=int(ds.width), n_pixels=n_total, peaks=peaks,
                   profiles=profiles, peak_labels=_labels(peak_labels, peaks),
                   emb_coords=emb, emb_pos=emb_pos, emb_method=emb_used,
                   validation=run.detail["split_kind"], n_units=int(run.detail["n_sections"]),
                   params=_euclid_params(base, settings, run, feature_selection, harmony),
                   source=str(getattr(ds, "source", "") or ""),
                   scheme_colors={"atlas": run.colors})
    lz.euclid_run = run                                     # models for transfer (not persisted)
    _tick(progress, 100)
    return lz


def _joint_euclid(Xall, sec, rows, cols, meta, names, peaks, *, params, learn_mask, max_depth,
                  min_size, embed, embed_sample, peak_labels, random_state, K, min_diff_lipids,
                  min_fc, min_accuracy, combinations, min_nonzero_sections, feature_selection,
                  harmony, progress, min_coherence=0.2):
    """Several samples through one :func:`smile_msi.euclid.run` (samples = sections), split back
    into one :class:`Lipizones` per sample sharing the tree."""
    from . import euclid as E

    if Xall.shape[0] < 4:
        raise ValueError("too few pixels in scope to find lipizones")
    settings = _euclid_settings(max_depth, min_size, K, min_diff_lipids, min_fc, min_accuracy,
                                combinations, min_nonzero_sections, min_coherence)
    run = E.run(Xall, sec, rows=rows, cols=cols, edges=grid_edges(rows, cols, sections=sec),
                peaks=peaks, learn_mask=learn_mask, feature_selection=feature_selection,
                harmony=harmony, random_state=random_state,
                progress=(lambda d, t: _tick(progress, 10 + 0.8 * d)) if progress else None,
                **settings)
    nodes = run.tree.nodes
    profiles = _profiles(E.percentile_scale(Xall), nodes, run.leaf_of)
    emb, emb_pos, emb_used = _euclid_embedding(run, nodes, embed, embed_sample, random_state)
    base = {k: v for k, v in params.items() if k not in ("method",)}
    prm = _euclid_params(base, settings, run, feature_selection, harmony)
    if learn_mask is not None:
        prm["euclid_learn_on"] = ", ".join(str(names[i]) for i in np.unique(sec[learn_mask]))
    labels = _labels(peak_labels, peaks)
    out, start = [], 0
    for si, (ds, idx, r, c) in enumerate(meta):
        stop = start + idx.size
        e_coords = e_pos = None
        if emb is not None:
            sel = (emb_pos >= start) & (emb_pos < stop)
            e_coords, e_pos = emb[sel], emb_pos[sel] - start
        lz = Lipizones(nodes=nodes, leaf_of=run.leaf_of[start:stop], pixel_index=idx, rows=r,
                       cols=c, height=int(ds.height), width=int(ds.width),
                       n_pixels=int(ds.n_pixels), peaks=peaks, profiles=profiles,
                       peak_labels=labels, emb_coords=e_coords, emb_pos=e_pos,
                       emb_method=emb_used, validation=run.detail["split_kind"],
                       n_units=int(run.detail["n_sections"]), params=prm,
                       sample=str(names[si]), source=str(getattr(ds, "source", "") or ""),
                       scheme_colors={"atlas": run.colors})
        lz.euclid_run = run
        out.append(lz)
        start = stop
    _tick(progress, 100)
    return out


def tissue_scope(ds, peaks, tol_ppm: float = DEFAULT_TOL_PPM, rel_threshold: float = 0.10):
    """The pixels that carry lipid signal: inside the detected tissue, when there is any,
    *and* with a raw summed feature intensity of at least ``rel_threshold`` × the tissue's
    median. The second test drops the off-tissue rim that the smoothed tissue detection
    keeps. Once per-pixel normalization has rescaled it, that rim looks like its own
    'lipizone' and would steal the first split."""
    from . import spatial

    fg = spatial._foreground_mask(ds)
    base = fg.copy() if fg is not None else np.ones(int(ds.n_pixels), dtype=bool)
    try:
        raw = ds.ensure_features([float(p) for p in peaks], tol_ppm=tol_ppm)
        signal = np.asarray(raw, dtype=float).sum(axis=1)
    except Exception:                                       # noqa: BLE001 — a store without raw features
        return base
    ref = signal[base & np.isfinite(signal)]
    ref = ref[ref > 0]
    if ref.size == 0:
        return base
    keep = base & (signal >= float(rel_threshold) * float(np.median(ref)))
    return keep if keep.sum() >= 4 else base


def _within_tissue(mask, tissue):
    """``mask`` restricted to lipid-bearing tissue; the mask alone if that leaves < 4 pixels
    (a region drawn deliberately on faint tissue is still honoured)."""
    both = mask & tissue
    return both if both.sum() >= 4 else mask


def spatial_folds(rows, cols, *, sections=None, validation: str = "auto", block_px: int = 0):
    """Assign every pixel to held-out half 0 or 1 (``-1`` = not used for validation).

    Returns ``(folds, kind, n_units)``. With ``sections`` (per-pixel ids, ``-1`` = none) and
    at least two of them, whole sections alternate between the halves (``kind="sections"``).
    Otherwise the grid is tiled into ``block_px``-square blocks coloured like a checkerboard
    (``kind="blocks"``). ``block_px`` 0 picks about a tenth of the tissue's linear extent,
    at least 3 pixels. ``validation="none"`` returns all ``-1``."""
    rows = np.asarray(rows, dtype=int)
    cols = np.asarray(cols, dtype=int)
    n = rows.shape[0]
    if validation == "none":
        return np.full(n, -1, dtype=int), "none", 0
    if validation in ("auto", "sections") and sections is not None:
        s = np.asarray(sections, dtype=int)
        ids = np.unique(s[s >= 0])
        if ids.size >= 2:
            rank = np.full(int(ids.max()) + 1, -1, dtype=int)
            rank[ids] = np.arange(ids.size) % 2
            folds = np.where(s >= 0, rank[np.clip(s, 0, None)], -1)
            return folds.astype(int), "sections", int(ids.size)
    if validation == "sections":
        raise ValueError("held-out sections need at least two tissue sections; "
                         "use validation='blocks' for a single section")
    b = int(block_px) if block_px and int(block_px) > 0 else max(3, int(round(np.sqrt(max(n, 1)) / 10)))
    br, bc = rows // b, cols // b
    folds = ((br + bc) % 2).astype(int)
    n_units = int(np.unique(br * (int(bc.max()) + 1 if bc.size else 1) + bc).size) if n else 0
    return folds, "blocks", n_units


# --------------------------------------------------------------------------- #
# the dot renderer
# --------------------------------------------------------------------------- #
def dot_image(label_image, colors, *, scale: int = 8, dot: float = 0.82, shape: str = "dot",
              background=(0, 0, 0)) -> np.ndarray:
    """Render a label grid as one dot per pixel: ``(height*scale, width*scale, 3)`` uint8.

    ``label_image`` holds lipizone ids (``-1`` = no pixel, drawn as background). ``colors`` is
    ``(K, 3)`` RGB, floats in 0..1 or integers in 0..255. Each pixel becomes a
    ``scale × scale`` cell holding an antialiased disc of diameter ``dot × scale``
    (``shape="square"`` fills the cell instead). Built by gathering one pre-rendered sprite
    per colour, so it costs one indexed copy of the output."""
    lab = np.asarray(label_image)
    if lab.ndim != 2:
        raise ValueError("label_image must be 2-D")
    H, W = lab.shape
    s = int(max(1, scale))
    col = _rgb255(colors).reshape(-1, 3)
    bg = _rgb255(np.asarray(background).reshape(1, 3))[0]
    lut = np.vstack([bg[None, :], col])                      # index 0 = background
    K = col.shape[0]
    idx = lab.astype(np.int64) + 1
    idx[(idx < 0) | (idx > K)] = 0
    if s == 1:
        return np.round(lut[idx]).astype(np.uint8)
    if shape == "square":
        cover = np.ones((s, s))
    else:
        yy, xx = np.mgrid[0:s, 0:s] + 0.5
        r = np.hypot(yy - s / 2.0, xx - s / 2.0)
        cover = np.clip(float(dot) * s / 2.0 - r + 0.5, 0.0, 1.0)
    sprites = bg[None, None, None, :] + (lut[:, None, None, :] - bg[None, None, None, :]) * cover[None, :, :, None]
    sprites = np.round(sprites).astype(np.uint8)             # (K+1, s, s, 3)
    out = sprites[idx]                                       # (H, W, s, s, 3)
    return np.ascontiguousarray(out.transpose(0, 2, 1, 3, 4).reshape(H * s, W * s, 3))


def figure(lz, level=None, *, scheme: str = "tree", highlight=None, scale=None,
           dot: float = 0.82, shape: str = "dot", inset: bool = True, crop: bool = True,
           background=(0, 0, 0), budget: int = 40_000_000) -> np.ndarray:
    """The atlas-style panel as an ``(H, W, 3)`` uint8 image: every pixel a dot coloured by
    lipizone at ``level``, and, when the run has an embedding, the t-SNE / UMAP cloud in the
    same colours as an inset in the top-right corner, captioned "Colouring by lipizone".

    ``crop`` trims the canvas to the tissue (plus a 2-pixel margin). ``scale`` is the cell
    size per MSI pixel (default: the largest under ``budget`` output pixels, at most 16).
    ``highlight`` dims every other lipizone. Drawn with Pillow, so it needs no Qt."""
    from PIL import Image, ImageDraw

    grid, cols = lz.display_grid(level, scheme, highlight=highlight, background=background)
    if crop and lz.rows.size:
        r0 = max(0, int(lz.rows.min()) - 2)
        r1 = min(grid.shape[0], int(lz.rows.max()) + 3)
        c0 = max(0, int(lz.cols.min()) - 2)
        c1 = min(grid.shape[1], int(lz.cols.max()) + 3)
        grid = grid[r0:r1, c0:c1]
    s = int(scale) if scale else auto_dot_scale(grid.shape[0], grid.shape[1], budget=budget, hi=16)
    base = dot_image(grid, cols, scale=s, dot=dot, shape=shape, background=background)
    if not inset or lz.emb_coords is None or lz.emb_coords.shape[0] == 0:
        return base
    img = Image.fromarray(base)
    H, W = base.shape[:2]
    side = int(max(90, 0.34 * min(H, W)))
    pad = int(max(4, 0.02 * min(H, W)))
    x0, y0 = W - side - pad, pad
    fs = int(max(9, side // 17))
    font = _font(fs)
    m = int(max(4, 0.05 * side))
    top = y0 + m + int(1.6 * fs)                          # caption band above the cloud
    bottom = y0 + side - m - int(2.8 * fs)                # axis-glyph band below it
    left, right = x0 + m, x0 + side - m
    draw = ImageDraw.Draw(img)
    draw.rectangle([x0, y0, x0 + side, y0 + side], fill=(10, 10, 10), outline=(90, 90, 90))
    xy = np.asarray(lz.emb_coords, dtype=float)
    lo = np.percentile(xy, 1, axis=0)
    hi = np.percentile(xy, 99, axis=0)
    span = np.where(hi - lo > 1e-12, hi - lo, 1.0)
    uv = np.clip((xy - lo) / span, 0.0, 1.0)
    px = left + uv[:, 0] * (right - left)
    py = bottom - uv[:, 1] * (bottom - top)
    rgb = np.round(np.clip(lz.point_colors(level, scheme, highlight=highlight), 0, 1) * 255).astype(int)
    r = max(1.0, side / 170.0)
    for i in np.random.default_rng(0).permutation(xy.shape[0]):     # no colour always on top
        c = tuple(int(v) for v in rgb[i])
        draw.ellipse([px[i] - r, py[i] - r, px[i] + r, py[i] + r], fill=c)
    ink = (205, 205, 205)
    draw.text((right, y0 + m), "Colouring by lipizone", fill=ink, font=font, anchor="ra")
    method = (lz.emb_method or "dim").replace("TSNE", "t-SNE")
    ox, oy = left, y0 + side - m                          # the L-shaped axis glyph
    arm = int(1.3 * fs)
    draw.line([(ox, oy - arm), (ox, oy), (ox + arm, oy)], fill=ink, width=max(1, fs // 9))
    draw.text((ox, oy - arm - int(0.25 * fs)), f"{method}2", fill=ink, font=font, anchor="ls")
    draw.text((ox + arm + int(0.3 * fs), oy), f"{method}1", fill=ink, font=font, anchor="ls")
    return np.asarray(img)


def _font(size: int):
    from PIL import ImageFont

    try:
        return ImageFont.load_default(size=int(size))
    except TypeError:                                       # Pillow < 10.1: fixed-size bitmap font
        return ImageFont.load_default()


def auto_dot_scale(height: int, width: int, budget: int = 12_000_000, lo: int = 1, hi: int = 12) -> int:
    """The largest dot cell size (pixels per MSI pixel) keeping the rendered image under
    ``budget`` output pixels, clamped to ``[lo, hi]``."""
    n = max(1, int(height) * int(width))
    return int(max(lo, min(hi, int(np.sqrt(budget / n)))))


# --------------------------------------------------------------------------- #
# colour schemes
# --------------------------------------------------------------------------- #
def distinct_colors(n: int) -> np.ndarray:
    """``n`` well-separated colours: golden-ratio hue steps with cycling saturation and
    value, so neighbours in the list never share a hue."""
    n = int(max(0, n))
    if n == 0:
        return np.zeros((0, 3))
    i = np.arange(n)
    h = (0.03 + i * 0.6180339887498949) % 1.0
    s = np.array([0.85, 0.6, 0.95])[i % 3]
    v = np.array([0.95, 0.78, 0.62])[(i // 3) % 3]
    return _hsv_to_rgb(h, s, v)


def _tree_colors(nodes) -> np.ndarray:
    """Hue follows the hierarchy: each split halves its parent's hue interval, so sibling
    lipizones share a colour family and the first split sets the two big families. The last
    two bits of a node's path alternate value and saturation, so siblings stay apart at
    depths where their hue steps are small. The root is neutral grey."""
    n = len(nodes)
    lo = np.zeros(n)
    hi = np.ones(n)
    for nd in sorted(nodes, key=lambda t: t.depth):
        if nd.parent < 0:
            continue
        p = nodes[nd.parent]
        k = list(p.children).index(nd.id)
        w = (hi[p.id] - lo[p.id]) / 2.0
        lo[nd.id] = lo[p.id] + k * w
        hi[nd.id] = lo[nd.id] + w
    hue = ((lo + hi) / 2.0) % 1.0
    sat = np.empty(n)
    val = np.empty(n)
    for nd in nodes:
        code = nd.code
        val[nd.id] = 0.95 if (not code or code[-1] == "0") else 0.70
        sat[nd.id] = 0.82 if (len(code) < 2 or code[-2] == "0") else 0.58
    rgb = _hsv_to_rgb(hue, sat, val)
    if n:
        rgb[0] = (0.62, 0.62, 0.62)
    return rgb


def _similarity_colors(profiles, nodes) -> np.ndarray:
    """Colour by lipid composition: the leaves' mean profiles are reduced to three principal
    axes, each rank-scaled to 0..1 and mapped to CIELAB lightness and the two opponent axes.
    Lightness stays at 58 or above so every lipizone reads on the dark canvas. Lipizones
    with similar lipids get similar colours; every node is projected on the same axes."""
    P = np.asarray(profiles, dtype=float)
    n = len(nodes)
    out = np.full((n, 3), 0.62)
    leaves = [nd.id for nd in nodes if nd.is_leaf]
    if P.ndim != 2 or P.shape[1] == 0 or len(leaves) < 2:
        return out
    L = P[leaves]
    mu = L.mean(axis=0)
    Lc = L - mu
    try:
        _, _, vt = np.linalg.svd(Lc, full_matrices=False)
    except np.linalg.LinAlgError:
        return out
    k = min(3, vt.shape[0])
    proj = (P - mu) @ vt[:k].T
    if k < 3:
        proj = np.column_stack([proj, np.zeros((n, 3 - k))])
    leaf_proj = proj[leaves]
    u = np.zeros_like(proj)
    for j in range(3):
        a, b = np.percentile(leaf_proj[:, j], [2, 98])
        u[:, j] = 0.5 if b - a <= 1e-12 else np.clip((proj[:, j] - a) / (b - a), 0.0, 1.0)
    lab = np.column_stack([58.0 + 32.0 * u[:, 0], -65.0 + 130.0 * u[:, 1], -65.0 + 130.0 * u[:, 2]])
    return _lab_to_rgb(lab)


def _hsv_to_rgb(h, s, v) -> np.ndarray:
    h = np.asarray(h, dtype=float)
    s = np.asarray(s, dtype=float)
    v = np.asarray(v, dtype=float)
    i = np.floor(h * 6.0).astype(int) % 6
    f = h * 6.0 - np.floor(h * 6.0)
    p = v * (1.0 - s)
    q = v * (1.0 - s * f)
    t = v * (1.0 - s * (1.0 - f))
    r = np.choose(i, [v, q, p, p, t, v])
    g = np.choose(i, [t, v, v, q, p, p])
    b = np.choose(i, [p, p, t, v, v, q])
    return np.stack([r, g, b], axis=1)


def _lab_to_rgb(lab) -> np.ndarray:
    """CIELAB (D65) → sRGB in 0..1, clipped into gamut."""
    lab = np.asarray(lab, dtype=float)
    fy = (lab[:, 0] + 16.0) / 116.0
    fx = fy + lab[:, 1] / 500.0
    fz = fy - lab[:, 2] / 200.0

    def finv(t):
        return np.where(t > 6.0 / 29.0, t ** 3, 3 * (6.0 / 29.0) ** 2 * (t - 4.0 / 29.0))

    xyz = np.column_stack([0.95047 * finv(fx), 1.0 * finv(fy), 1.08883 * finv(fz)])
    m = np.array([[3.2406, -1.5372, -0.4986],
                  [-0.9689, 1.8758, 0.0415],
                  [0.0557, -0.2040, 1.0570]])
    lin = xyz @ m.T
    lin = np.clip(lin, 0.0, 1.0)
    srgb = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.power(lin, 1 / 2.4) - 0.055)
    return np.clip(srgb, 0.0, 1.0)


def _rgb255(c) -> np.ndarray:
    a = np.asarray(c, dtype=float)
    if a.size and np.issubdtype(np.asarray(c).dtype, np.floating) and a.max() <= 1.0:
        a = a * 255.0
    return np.clip(a, 0, 255)


def _hex(rgb) -> str:
    r, g, b = (int(round(float(x) * 255)) for x in np.clip(np.asarray(rgb, dtype=float), 0, 1))
    return f"#{r:02x}{g:02x}{b:02x}"


# --------------------------------------------------------------------------- #
# the tree builder
# --------------------------------------------------------------------------- #
class _SplitModel:
    """Standardize → weight → PCA → 2-means, fitted on (a subsample of) one pixel set.
    ``predict`` applies the same transform to any pixels, including a held-out half.

    With ``edges`` (the scoped pixels' 4-neighbour pairs, as positions), each standardized
    lipid is weighted by its spatial autocorrelation *inside this pixel set* (see
    :func:`_node_weights`). Lipids that vary coherently across the node carry the split, so
    a territory marked by a single lipid is not drowned by the correlated noise that
    per-pixel normalization spreads over every feature. Without edges all lipids weigh 1."""

    def __init__(self, X, rows, n_components, max_fit, random_state, edges=None, n_total=None,
                 labels=None):
        from sklearn.cluster import KMeans
        from sklearn.decomposition import PCA

        rows = np.asarray(rows, dtype=int)
        rng = np.random.default_rng(random_state)
        pos = (np.sort(rng.choice(rows.size, size=int(max_fit), replace=False))
               if rows.size > max_fit else np.arange(rows.size))
        fit = rows[pos]
        Xf = np.asarray(X[fit], dtype=float)
        self.fit_rows = fit
        self.mu = Xf.mean(axis=0)
        sd = Xf.std(axis=0)
        self.keep = sd > 1e-9
        self.sd = np.where(self.keep, sd, 1.0)
        self.weights = None
        self.ok = bool(self.keep.any()) and Xf.shape[0] >= 4
        self.pca = None
        self.km = None
        if not self.ok:
            return
        if edges is not None:
            self.weights = _node_weights(X, rows, edges, self.mu, self.sd,
                                         int(n_total if n_total is not None else X.shape[0]),
                                         random_state)
        Z = self._z(Xf)
        nc = int(min(n_components, Z.shape[1], Z.shape[0] - 1))
        if nc >= 1 and Z.shape[1] > 1:
            self.pca = PCA(n_components=nc, random_state=random_state).fit(Z)
            S = self.pca.transform(Z)
        else:
            S = Z
        if labels is None:
            self.km = KMeans(n_clusters=2, n_init=4, random_state=random_state).fit(S)
        else:                                   # a given split: learn it, don't find one
            self.km = _NearestCentroid(S, np.asarray(labels, dtype=int)[pos])
        self.fit_scores = S
        self.fit_labels = self.km.labels_
        if np.unique(self.fit_labels).size < 2:
            self.ok = False

    def _z(self, X):
        Z = (np.asarray(X, dtype=float) - self.mu) / self.sd
        if self.weights is not None:
            Z = Z * self.weights
        return Z[:, self.keep]

    def scores(self, X):
        Z = self._z(X)
        return self.pca.transform(Z) if self.pca is not None else Z

    def predict(self, X, rows):
        """2-means labels for ``X[rows]``, computed in chunks."""
        rows = np.asarray(rows, dtype=int)
        out = np.empty(rows.size, dtype=int)
        for a in range(0, rows.size, _CHUNK):
            b = min(rows.size, a + _CHUNK)
            out[a:b] = self.km.predict(self.scores(X[rows[a:b]]))
        return out


_MAX_EDGES = 150_000      # neighbour pairs sampled per node for the spatial weights
_MIN_EDGES = 10           # fewer pairs than this → no spatial weighting for the node


class _NearestCentroid:
    """Two-class nearest-centroid rule in a fitted embedding (the ``KMeans`` stand-in when a
    split is *given*): ``predict`` labels each row by the closer class mean."""

    def __init__(self, S, y):
        self.labels_ = np.asarray(y, dtype=int)
        self.centers = np.stack([S[self.labels_ == k].mean(axis=0) if (self.labels_ == k).any()
                                 else np.full(S.shape[1], np.inf) for k in (0, 1)])

    def predict(self, S):
        d0 = ((S - self.centers[0]) ** 2).sum(axis=1)
        d1 = ((S - self.centers[1]) ** 2).sum(axis=1)
        return (d1 < d0).astype(int)


def grid_edges(rows, cols, sections=None) -> tuple:
    """4-neighbour pairs ``(ei, ej)`` between scoped pixels, as positions into ``rows`` /
    ``cols``. Pixels of different ``sections`` are never neighbours, so pooled sections
    whose grids overlap stay apart."""
    rows = np.asarray(rows, dtype=np.int64)
    cols = np.asarray(cols, dtype=np.int64)
    n = rows.size
    if n == 0:
        return np.zeros(0, dtype=int), np.zeros(0, dtype=int)
    sec = np.zeros(n, dtype=np.int64) if sections is None else np.asarray(sections, dtype=np.int64)
    sec = sec - sec.min()
    span_c = int(cols.max()) + 2
    span_r = int(rows.max()) + 2
    key = (sec * span_r + rows) * span_c + cols
    order = np.argsort(key, kind="stable")
    skey = key[order]
    out_i, out_j = [], []
    for step in (1, span_c):                     # right neighbour, then the one below
        want = key + step
        at = np.searchsorted(skey, want)
        at = np.clip(at, 0, n - 1)
        hit = skey[at] == want
        out_i.append(np.flatnonzero(hit))
        out_j.append(order[at[hit]])
    return np.concatenate(out_i).astype(int), np.concatenate(out_j).astype(int)


def _node_weights(X, rows, edges, mu, sd, n_total, random_state):
    """Per-lipid weight = its spatial autocorrelation inside ``rows``: the mean product of
    standardized values over neighbour pairs with both pixels in the set (Moran's I on a
    4-neighbour graph). Negative values count as 0. Lipids that vary coherently across the
    node (a territory) weigh most; spatially random noise weighs about nothing. Returns
    ``None`` when the set has too few neighbour pairs or no lipid is spatially structured,
    and the split then weighs every lipid equally."""
    ei, ej = edges
    if ei.size == 0:
        return None
    inside = np.zeros(int(n_total), dtype=bool)
    inside[rows] = True
    sel = np.flatnonzero(inside[ei] & inside[ej])
    if sel.size < _MIN_EDGES:
        return None
    if sel.size > _MAX_EDGES:
        sel = np.random.default_rng(random_state).choice(sel, size=_MAX_EDGES, replace=False)
    a = (np.asarray(X[ei[sel]], dtype=float) - mu) / sd
    b = (np.asarray(X[ej[sel]], dtype=float) - mu) / sd
    moran = (a * b).mean(axis=0)
    w = np.clip(moran, 0.0, 1.0)
    if not np.isfinite(w).all() or w.max() < 0.02:
        return None
    return w


def _core(X, folds, *, max_depth, min_size, min_reproducibility, validator, n_components,
          embed, embed_sample, max_fit, random_state, validation, peaks, edges=None,
          min_coherence=0.0, spatial_weighting=True, progress=None, progress_lo=10):
    """Grow the tree over the ``(n, F)`` matrix ``X`` and compute the readouts. ``edges``
    (from :func:`grid_edges`) feeds the spatial-coherence gate and, with
    ``spatial_weighting``, the per-lipid spatial weights. Returns
    ``(nodes, leaf_of, profiles, emb_coords, emb_pos, emb_method)``."""
    n = X.shape[0]
    w_edges = edges if spatial_weighting else None
    max_depth = int(max(0, max_depth))
    min_size = int(min_size) if min_size and int(min_size) > 0 else max(20, int(round(0.004 * n)))
    use_validation = validation != "none"
    emb_share = 0 if embed == "none" else 25
    grow_hi = 95 - emb_share

    nodes = [LipizoneNode(id=0, parent=-1, depth=0, code="", size=n)]
    members = {0: np.arange(n)}
    frontier = [0]
    for depth in range(max_depth):
        nxt = []
        for nid in frontier:
            node = nodes[nid]
            rows = members[nid]
            if node.size < 2 * min_size:
                node.status = ST_SMALL
                continue
            model = _SplitModel(X, rows, n_components, max_fit, random_state,
                                edges=w_edges, n_total=n)
            if not model.ok:
                node.status = ST_FLAT
                continue
            lab = model.predict(X, rows)
            counts = np.bincount(lab, minlength=2)
            if counts.min() < min_size:
                node.status = ST_SMALL
                node.separation = _separation(model)
                continue
            node.separation = _separation(model)
            if edges is not None:
                node.coherence = _coherence(rows, lab, edges, n)
                if float(min_coherence) > 0 and not (node.coherence >= float(min_coherence)):
                    node.status = ST_INCOHERENT
                    continue
            if use_validation:
                rep = _reproducibility(X, rows, lab, folds[rows], n_components, max_fit, validator,
                                       random_state, min_half=max(_MIN_HALF, min_size // 2),
                                       edges=w_edges)
                node.reproducibility = rep
                if not np.isfinite(rep):
                    node.status = ST_UNTESTABLE
                    continue
                if rep < float(min_reproducibility):
                    node.status = ST_UNREPRODUCIBLE
                    continue
            first = 0 if counts[0] >= counts[1] else 1              # larger child first
            node.drivers = _drivers(X, rows, lab, first, model, peaks)
            kids = []
            for k, which in enumerate((first, 1 - first)):
                cid = len(nodes)
                sub = rows[lab == which]
                nodes.append(LipizoneNode(id=cid, parent=nid, depth=depth + 1,
                                          code=node.code + str(k), size=int(sub.size)))
                members[cid] = sub
                kids.append(cid)
            node.children = tuple(kids)
            node.status = ST_SPLIT
            del members[nid]
            nxt.extend(kids)
        frontier = nxt
        _tick(progress, int(progress_lo + (grow_hi - progress_lo) * (depth + 1) / max(1, max_depth)))
        if not frontier:
            break
    for nid in frontier:
        nodes[nid].status = ST_DEPTH

    leaf_of = np.empty(n, dtype=int)
    for nid, rows in members.items():
        leaf_of[rows] = nid
    profiles = _profiles(X, nodes, leaf_of)
    _tick(progress, grow_hi)
    emb = emb_pos = None
    used = ""
    if embed != "none":
        emb, emb_pos, used = _embedding(X, leaf_of, nodes, embed, embed_sample, random_state)
    return nodes, leaf_of, profiles, emb, emb_pos, used


def _coherence(rows, lab, edges, n_total) -> float:
    """Neighbour agreement of a two-way split, chance-corrected (Cohen's kappa over the
    4-neighbour pairs with both pixels in the node): 1 = two clean territories, 0 = no more
    spatial clumping than a random labelling of the same sizes. NaN without pairs."""
    ei, ej = edges
    side = np.full(int(n_total), -1, dtype=np.int8)
    side[rows] = np.asarray(lab, dtype=np.int8)
    a, b = side[ei], side[ej]
    ok = (a >= 0) & (b >= 0)
    if ok.sum() < _MIN_EDGES:
        return float("nan")
    same = float((a[ok] == b[ok]).mean())
    p1 = float((np.asarray(lab) == 1).mean())
    expect = p1 * p1 + (1.0 - p1) * (1.0 - p1)
    if expect >= 1.0:
        return float("nan")
    return (same - expect) / (1.0 - expect)


def _separation(model) -> float:
    """Silhouette of the node split on (a sample of) its fitted PCA scores."""
    try:
        from sklearn.metrics import silhouette_score

        S, y = model.fit_scores, model.fit_labels
        if S.shape[0] > _SIL_SAMPLE:
            sel = np.random.default_rng(0).choice(S.shape[0], _SIL_SAMPLE, replace=False)
            S, y = S[sel], y[sel]
        if np.unique(y).size < 2:
            return float("nan")
        return float(silhouette_score(S, y))
    except Exception:                                       # noqa: BLE001 — a readout only
        return float("nan")


def _reproducibility(X, rows, lab, folds, n_components, max_fit, validator, random_state,
                     min_half=_MIN_HALF, edges=None) -> float:
    """Held-out transfer of a node's split, as the mean ARI of two cross-predictions.

    ``lab`` is the split found on the whole node (aligned to ``rows``). A model is trained on
    one half (fold 0) to reproduce ``lab`` there: its own standardization, spatial weights
    and PCA, then a nearest-centroid rule, or a gradient-boosted classifier on the lipids
    (``validator="boosted"``). It labels the other half, and its labels are compared with
    ``lab``; the halves then swap and the two ARIs are averaged. A split that is not one
    consistent lipid rule across the tissue scores low. Examples are a split that separates
    sections (batch), or one that holds in one part of the tissue only. The score is 0 when
    one side of the split barely occurs in a half, and NaN when a half has fewer than
    ``min_half`` pixels.

    This checks that the split *transfers*, not that it is the only good split. A node with
    several equally distinct territories can be grouped in two many ways, and any consistent
    grouping passes. Salt-and-pepper splits of a homogeneous node are rejected by the
    spatial-coherence gate instead.
    """
    from sklearn.metrics import adjusted_rand_score

    folds = np.asarray(folds)
    lab = np.asarray(lab, dtype=int)
    halves = []
    for f in (0, 1):
        sel = folds == f
        halves.append((rows[sel], lab[sel]))
    (ra, ya), (rb, yb) = halves
    if ra.size < min_half or rb.size < min_half:
        return float("nan")
    for y in (ya, yb):
        if np.bincount(y, minlength=2).min() < 3:
            return 0.0
    n = X.shape[0]
    rng = np.random.default_rng(random_state + 1)
    scores = []
    for (r_tr, y_tr), (r_te, y_te) in (((ra, ya), (rb, yb)), ((rb, yb), (ra, ya))):
        if r_te.size > max_fit:
            pick = np.sort(rng.choice(r_te.size, size=int(max_fit), replace=False))
            r_te, y_te = r_te[pick], y_te[pick]
        if validator == "boosted":
            pred = _boosted(X, r_tr, y_tr, max_fit, random_state).predict(
                np.asarray(X[r_te], dtype=float))
        else:
            model = _SplitModel(X, r_tr, n_components, max_fit, random_state, edges=edges,
                                n_total=n, labels=y_tr)
            if not model.ok:
                return 0.0
            pred = model.predict(X, r_te)
        scores.append(adjusted_rand_score(y_te, pred))
    return float(np.mean(scores))


def _boosted(X, rows, y, max_fit, random_state):
    """A gradient-boosted classifier trained on the lipids of ``rows`` (a subsample of at most
    ``max_fit``) to reproduce the split labels ``y``: the atlas' classifier check."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    rows = np.asarray(rows, dtype=int)
    y = np.asarray(y, dtype=int)
    if rows.size > max_fit:
        pick = np.sort(np.random.default_rng(random_state).choice(rows.size, size=int(max_fit),
                                                                  replace=False))
        rows, y = rows[pick], y[pick]
    clf = HistGradientBoostingClassifier(max_iter=60, max_leaf_nodes=15, learning_rate=0.1,
                                         random_state=random_state)
    clf.fit(np.asarray(X[rows], dtype=float), y)
    return clf


def _drivers(X, rows, lab, first, model, peaks) -> list:
    """Top ions separating the two children: the difference of their means in the node's
    standardized units. Positive = higher in the first (larger) child."""
    m0 = _chunked_mean(X, rows[lab == first])
    m1 = _chunked_mean(X, rows[lab != first])
    eff = (m0 - m1) / model.sd
    eff[~model.keep] = 0.0
    up = [j for j in np.argsort(-eff, kind="stable")[:_N_DRIVERS] if eff[j] > 0]
    down = [j for j in np.argsort(eff, kind="stable")[:_N_DRIVERS] if eff[j] < 0]
    return [(float(peaks[j]), float(eff[j])) for j in up + down]


def _chunked_mean(X, rows) -> np.ndarray:
    rows = np.asarray(rows, dtype=int)
    tot = np.zeros(X.shape[1])
    for a in range(0, rows.size, _CHUNK):
        tot += np.asarray(X[rows[a:a + _CHUNK]], dtype=float).sum(axis=0)
    return tot / max(1, rows.size)


def _profiles(X, nodes, leaf_of) -> np.ndarray:
    """``(n_nodes, F)`` mean profile of every node in tissue-wide standard-deviation units:
    ``(node mean − tissue mean) / tissue SD`` per ion. One sparse pass over ``X``."""
    from scipy import sparse

    n, F = X.shape
    tot = np.zeros(F)
    sq = np.zeros(F)
    for a in range(0, n, _CHUNK):
        blk = np.asarray(X[a:a + _CHUNK], dtype=float)
        tot += blk.sum(axis=0)
        sq += (blk * blk).sum(axis=0)
    mu = tot / max(1, n)
    sd = np.sqrt(np.maximum(sq / max(1, n) - mu * mu, 0.0))
    sd = np.where(sd > 1e-12, sd, 1.0)
    N = len(nodes)
    onehot = sparse.csr_matrix((np.ones(n), (leaf_of, np.arange(n))), shape=(N, n))
    sums = np.asarray(onehot @ X, dtype=float)             # rows of non-leaves are zero
    sizes = np.bincount(leaf_of, minlength=N).astype(float)
    for nd in sorted(nodes, key=lambda t: -t.depth):       # roll leaves up to their ancestors
        if nd.parent >= 0:
            sums[nd.parent] += sums[nd.id]
            sizes[nd.parent] += sizes[nd.id]
    means = sums / np.maximum(sizes, 1.0)[:, None]
    return (means - mu) / sd


def _embedding(X, leaf_of, nodes, method, sample, random_state):
    """A 2-D UMAP / t-SNE of up to ``sample`` pixels, drawn so every leaf is represented
    (at least ``min(size, 15)`` pixels each) and the rest uniformly. Returns
    ``(coords, positions, method_used)``."""
    from sklearn.decomposition import PCA

    from .multivariate import _reduce_2d

    pos = _embed_positions(leaf_of, nodes, X.shape[0], sample, random_state)
    Xe = np.asarray(X[pos], dtype=float)
    mu = Xe.mean(axis=0)
    sd = Xe.std(axis=0)
    Xe = (Xe - mu) / np.where(sd > 1e-12, sd, 1.0)
    nc = int(min(30, Xe.shape[1], max(1, Xe.shape[0] - 1)))
    if Xe.shape[1] > nc:
        Xe = PCA(n_components=nc, random_state=random_state).fit_transform(Xe)
    coords, used = _reduce_2d(Xe, method, random_state)
    return np.asarray(coords, dtype=float), pos.astype(int), str(used).upper()


def _embed_positions(leaf_of, nodes, n, sample, random_state) -> np.ndarray:
    """Up to ``sample`` row positions, every leaf represented by ``min(size, 15)`` pixels and the
    rest drawn uniformly (sorted)."""
    rng = np.random.default_rng(random_state)
    sample = int(max(10, sample))
    if n <= sample:
        return np.arange(n)
    must = []
    for nd in nodes:
        if nd.is_leaf:
            ids = np.flatnonzero(leaf_of == nd.id)
            k = min(ids.size, 15)
            if k:
                must.append(rng.choice(ids, size=k, replace=False))
    must = np.unique(np.concatenate(must)) if must else np.zeros(0, dtype=int)
    rest = np.setdiff1d(np.arange(n), must, assume_unique=True)
    extra = max(0, sample - must.size)
    return np.sort(np.concatenate([must, rng.choice(rest, size=min(extra, rest.size), replace=False)]))


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #
def _prep(X, log1p):
    """``log(1 + x / tau)`` with ``tau`` the 5th percentile of the nonzero intensities (the
    fold pseudocount of :func:`smile_msi.spatial._fold_tau`). Dividing by ``tau`` first puts
    the signal in the logarithmic regime whatever the normalization's scale, so multiplicative
    noise has about the same spread in every territory. A bare ``log1p`` of TIC-scaled values
    near 1 is almost linear, and 2-means then misplaces the boundary between a noisy bright
    territory and a quiet dim one."""
    X = np.nan_to_num(np.asarray(X, dtype=float), copy=False)
    if log1p:
        np.clip(X, 0, None, out=X)
        nz = X[X > 0]
        tau = float(np.percentile(nz, 5)) if nz.size else 1.0
        X /= tau if tau > 0 else 1.0
        np.log1p(X, out=X)
    return X


def _labels(peak_labels, peaks):
    if peak_labels is None:
        return [""] * len(peaks)
    if isinstance(peak_labels, dict):
        return [str(peak_labels.get(p, peak_labels.get(round(p, 4), "")) or "") for p in peaks]
    labs = [str(x or "") for x in peak_labels]
    return labs if len(labs) == len(peaks) else [""] * len(peaks)


def _check_choice(name, value, allowed):
    if value not in allowed:
        raise ValueError(f"{name} must be one of {', '.join(allowed)}; got {value!r}")


def _tick(progress, pct):
    if progress is not None:
        try:
            progress(int(max(0, min(100, pct))), 100)
        except Exception:                                   # noqa: BLE001 — never break a run
            pass


def _params_record(ns) -> dict:
    keys = ("max_depth", "min_size", "min_reproducibility", "min_coherence", "validation",
            "validator",
            "n_components", "spatial_weighting", "embed", "embed_sample", "tol_ppm", "norm",
            "log1p", "block_px",
            "max_fit", "random_state", "standardize_per_sample")
    out = {}
    for k in keys:
        if k in ns:
            v = ns[k]
            out[k] = v if isinstance(v, (str, bool, int, float)) else str(v)
    return out
