"""Lipizones (``smile_msi/lipizones.py``): hierarchical lipid territories — the ``bisect``
method (the EUCLID method has its own benchmark in ``tests/test_euclid.py``).

Synthetic sections with *planted* territories check that the tree finds them and nothing else:
nested structure is recovered, homogeneous tissue is never split, a batch effect confined to one
section does not become a lipizone when sections are held out, and the readouts (levels,
colours, markers, dot renderer, figure, payload round trip, registry/scripting wiring) hold.
"""
import json

import numpy as np
import pytest

from smile_msi import lipizones as L
from smile_msi import registry, scripting
from smile_msi.msi import MSIDataset

PEAKS = [600.5 + 23.1 * i for i in range(16)]


def _nested(H=48, W=64, seed=0, noise=0.35):
    """An elliptical section with five planted leaf territories in a known hierarchy:
    grey matter {cortex {superficial, deep}, nucleus} vs white matter {tract A, tract B}.
    Each sub-territory is marked by only one or two lipids."""
    rng = np.random.default_rng(seed)
    base = rng.uniform(0.5, 1.5, 16)
    wm = base.copy()
    wm[:5] *= 3.0
    wm[5:9] *= 0.35
    ctx = base.copy()
    ctx[9:11] *= 2.0
    nuc = base.copy()
    nuc[11:13] *= 2.2
    sig = {0: ctx * np.where(np.arange(16) == 13, 1.8, 1.0),
           1: ctx * np.where(np.arange(16) == 14, 1.8, 1.0),
           2: nuc,
           3: wm * np.where(np.arange(16) == 15, 2.0, 1.0),
           4: wm * np.where(np.arange(16) == 15, 0.5, 1.0)}
    yy, xx = np.mgrid[0:H, 0:W]
    tissue = ((xx - W / 2) / (W * 0.46)) ** 2 + ((yy - H / 2) / (H * 0.46)) ** 2 <= 1
    truth = np.full((H, W), -1)
    band = np.abs(yy - (H * 0.55 + 5 * np.sin(xx / 8))) < 4.0
    truth[tissue] = 2
    truth[tissue & (yy < H * 0.55)] = 1
    truth[tissue & (yy < H * 0.32)] = 0
    truth[tissue & band] = 3
    truth[tissue & band & (xx > W * 0.55)] = 4
    coords, mzs, ints = [], [], []
    for r in range(H):
        for c in range(W):
            t = truth[r, c]
            v = rng.random(16) * 0.01 if t < 0 else sig[t] * rng.lognormal(0, noise, 16)
            coords.append((c + 1, r + 1))
            mzs.append(np.array(PEAKS))
            ints.append(v.astype(np.float32))
    ds = MSIDataset.from_arrays(coords, mzs, ints, spec_mode="centroid")
    return ds, truth.ravel()


def _homogeneous(H=40, W=50, seed=5):
    rng = np.random.default_rng(seed)
    base = rng.uniform(0.5, 1.5, 16)
    coords, mzs, ints = [], [], []
    for r in range(H):
        for c in range(W):
            coords.append((c + 1, r + 1))
            mzs.append(np.array(PEAKS))
            ints.append((base * rng.lognormal(0, 0.35, 16)).astype(np.float32))
    return MSIDataset.from_arrays(coords, mzs, ints, spec_mode="centroid")


def _two_sections(batch, seed=0, H=32, W=40, gap=4):
    """Two sections with the same two territories; section 2 carries a batch effect on one
    lipid (a technical offset, not biology). Returns (ds, per-pixel section id)."""
    rng = np.random.default_rng(seed)
    peaks = PEAKS[:12]
    base = rng.uniform(0.5, 1.5, 12)
    a = base.copy()
    a[:3] *= 3.0
    b = base.copy()
    b[3:6] *= 3.0
    coords, mzs, ints, sec = [], [], [], []
    for s in range(2):
        for r in range(H):
            for c in range(W):
                inside = ((c - W / 2) / (W * 0.46)) ** 2 + ((r - H / 2) / (H * 0.46)) ** 2 <= 1
                if inside:
                    v = (a if r < H / 2 else b) * rng.lognormal(0, 0.3, 12)
                    if s == 1:
                        v[9] *= batch
                else:
                    v = rng.random(12) * 0.01
                coords.append((c + 1 + s * (W + gap), r + 1))
                mzs.append(np.array(peaks))
                ints.append(v.astype(np.float32))
                sec.append(s if inside else -1)
    return MSIDataset.from_arrays(coords, mzs, ints, spec_mode="centroid"), np.array(sec), peaks


@pytest.fixture(scope="module")
def nested():
    ds, truth = _nested()
    lz = L.lipizones(ds, PEAKS, method="bisect", tol_ppm=20, embed="none")
    return ds, truth, lz


# --------------------------------------------------------------------------- #
# the method: recover planted structure, refuse noise and batch effects
# --------------------------------------------------------------------------- #
def test_recovers_the_planted_hierarchy(nested):
    from sklearn.metrics import adjusted_rand_score

    ds, truth, lz = nested
    assert lz.n_leaves == 5
    assert lz.max_level == 3
    lab = lz.full_labels()
    keep = (truth >= 0) & (lab >= 0)
    assert adjusted_rand_score(truth[keep], lab[keep]) > 0.75
    # level 1 is exactly grey vs white matter
    lab1 = lz.full_labels(1)
    grey, white = truth[keep] <= 2, truth[keep] >= 3
    one = lab1[keep]
    assert len(set(one[grey])) == 1 or np.bincount(one[grey]).max() / grey.sum() > 0.97
    assert np.bincount(one[white]).max() / white.sum() > 0.97
    assert np.bincount(one[grey]).argmax() != np.bincount(one[white]).argmax()


def test_scope_drops_the_off_tissue_rim(nested):
    ds, truth, lz = nested
    lab = lz.full_labels()
    assert ((lab >= 0) == (truth >= 0)).mean() > 0.995


def test_homogeneous_tissue_is_one_lipizone():
    ds = _homogeneous()
    lz = L.lipizones(ds, PEAKS, method="bisect", tol_ppm=20, embed="none")
    assert lz.n_leaves == 1
    assert lz.nodes[0].status in (L.ST_INCOHERENT, L.ST_UNREPRODUCIBLE)


def test_the_gates_are_what_stop_noise_splits():
    ds = _homogeneous()
    lz = L.lipizones(ds, PEAKS, method="bisect", tol_ppm=20, embed="none", validation="none", min_coherence=0.0,
                     max_depth=3)
    assert lz.n_leaves > 1                     # with both gates off, 2-means happily splits noise


def test_held_out_sections_refuse_a_batch_effect():
    ds, sec, peaks = _two_sections(batch=3.0)
    free = L.lipizones(ds, peaks, method="bisect", tol_ppm=20, embed="none", validation="none")
    held = L.lipizones(ds, peaks, method="bisect", tol_ppm=20, embed="none", validation="auto")
    assert held.validation == "sections" and held.n_units == 2

    def share_of_section_two(lz):
        return [float((sec[lz.node_mask(n)] == 1).mean()) for n in lz.level_nodes()]

    # without held-out sections, a lipizone is (almost) one section only: a batch artefact
    assert min(abs(s - 0.5) for s in share_of_section_two(free)) < 0.5
    assert max(abs(s - 0.5) for s in share_of_section_two(free)) > 0.4
    # with them, every lipizone spans both sections
    assert all(abs(s - 0.5) < 0.1 for s in share_of_section_two(held))
    assert held.n_leaves == 2


def test_joint_run_shares_one_tree():
    da, _ = _nested(seed=1)
    db, _ = _nested(seed=2)
    out = L.lipizones_joint([da, db], PEAKS, method="bisect", names=["ctrl", "treated"], tol_ppm=20, embed="none")
    assert [x.sample for x in out] == ["ctrl", "treated"]
    assert out[0].nodes is out[1].nodes and out[0].validation == "sections"
    assert out[0].n_leaves == 5
    for lz in out:
        assert lz.leaf_of.shape == lz.pixel_index.shape
        assert lz.full_labels().max() < lz.n_leaves
        sizes = lz.node_sizes()                          # this section's pixels, not the pool
        assert sizes[0] == lz.leaf_of.size < lz.nodes[0].size
        assert abs(lz.table()["fraction"].sum() - 1.0) < 1e-3
        assert lz.tree_table()["pixels"].iloc[0] == lz.leaf_of.size
    assert sum(lz.node_sizes()[0] for lz in out) == out[0].nodes[0].size
    comp = L.sample_composition(out, 2, groups={"ctrl": "control", "treated": "pregnant"})
    assert list(comp.columns) == ["lipizone", "ctrl", "treated", "mean control", "mean pregnant",
                                  "delta (pregnant - control)"]
    assert abs(comp["ctrl"].sum() - 1.0) < 1e-3 and abs(comp["treated"].sum() - 1.0) < 1e-3
    assert np.allclose(comp["delta (pregnant - control)"], comp["treated"] - comp["ctrl"], atol=1e-4)
    assert len(L.sample_composition(out)) == len(out[0].level_nodes())


def test_joint_releases_a_shared_slide_only_after_its_last_sample():
    ds, truth = _nested(H=36, W=44)
    calls = []
    ds.release = lambda: calls.append(1)                 # two region samples, one loaded slide
    rows, cols = ds._pixel_rows_cols()
    left, right = cols < ds.width / 2, cols >= ds.width / 2
    out = L.lipizones_joint([ds, ds], PEAKS, method="bisect", names=["left", "right"], masks=[left, right],
                            tol_ppm=20, embed="none", release_cubes=True)
    assert calls == [1]
    assert out[0].nodes[0].size == int(((truth >= 0) & (left | right)).sum())
    assert not (np.isin(out[0].pixel_index, out[1].pixel_index)).any()


@pytest.mark.parametrize("validator", ["centroid", "boosted"])
def test_both_validators_recover_the_tree(validator):
    ds, _ = _nested(H=40, W=54)
    lz = L.lipizones(ds, PEAKS, method="bisect", tol_ppm=20, embed="none", validator=validator)
    assert 4 <= lz.n_leaves <= 6


# --------------------------------------------------------------------------- #
# the tree API
# --------------------------------------------------------------------------- #
def test_levels_are_consistent_cuts(nested):
    _, _, lz = nested
    assert lz.level_nodes(0) == [0]
    for lv in range(lz.max_level + 1):
        nodes = lz.level_nodes(lv)
        labs = lz.labels_at(lv)
        assert labs.min() >= 0 and labs.max() == len(nodes) - 1
        counts = np.bincount(labs, minlength=len(nodes))
        assert counts.tolist() == [lz.nodes[n].size for n in nodes]
        # every pixel's lipizone at this level is an ancestor of (or is) its leaf
        for pos in range(0, labs.size, 97):
            assert nodes[labs[pos]] in lz.ancestors(int(lz.leaf_of[pos]))
    assert lz.clamp_level(99) == lz.max_level and lz.clamp_level(-3) == 0


def test_split_readouts_and_statuses(nested):
    _, _, lz = nested
    root = lz.nodes[0]
    assert root.status == L.ST_SPLIT and root.reproducibility > 0.9 and root.coherence > 0.5
    up, down = lz.split_drivers(0)
    assert up and down
    for nid in lz.leaves:
        assert lz.nodes[nid].status != L.ST_SPLIT
        assert L.status_text(lz.nodes[nid].status)
    # the white-matter tract split is driven by the one lipid that marks it (index 15)
    wm = [n for n in lz.level_nodes(1) if lz.nodes[n].size < lz.nodes[0].size / 2][0]
    first, second = lz.split_drivers(wm)
    assert PEAKS[15] in {first[0][0] if first else None, second[0][0] if second else None}


def test_markers_point_at_the_planted_lipids(nested):
    _, _, lz = nested
    white = [n for n in lz.level_nodes(1) if lz.nodes[n].size < lz.nodes[0].size / 2][0]
    top = {m for m, _ in lz.markers(white, 5)}
    assert top <= {PEAKS[i] for i in range(16)} and len(top & {PEAKS[i] for i in range(5)}) >= 3
    low = {m for m, _ in lz.markers(white, 4, depleted=True)}
    assert len(low & {PEAKS[i] for i in range(5, 9)}) >= 3


def test_tables_composition_and_segmentation(nested):
    ds, _, lz = nested
    t = lz.table()
    assert list(t["lipizone"]) == [lz.nodes[n].name for n in lz.level_nodes()]
    assert abs(t["fraction"].sum() - 1.0) < 1e-3
    assert {"why it stops", "top markers", "color"} <= set(t.columns)
    tt = lz.tree_table()
    assert len(tt) == lz.n_nodes and {"reproducibility", "coherence"} <= set(tt.columns)
    rows, cols = ds._pixel_rows_cols()
    left = cols < ds.width / 2
    comp = lz.composition({"left": left, "right": ~left}, 2)
    assert abs(comp["left"].sum() - 1.0) < 1e-3 and abs(comp["right"].sum() - 1.0) < 1e-3
    seg = lz.to_segmentation(2)
    assert seg.n_clusters == len(lz.level_nodes(2))
    assert seg.labels.shape == (ds.n_pixels,) and seg.label_image.shape == (ds.height, ds.width)
    assert np.isnan(seg.label_image).any()           # the off-tissue rim stays unassigned


def test_node_masks_and_lookup(nested):
    ds, _, lz = nested
    for nid in lz.dfs_order():
        assert int(lz.node_mask(nid).sum()) == lz.nodes[nid].size
    r, c = int(lz.rows[0]), int(lz.cols[0])
    assert lz.node_at(r, c) in lz.level_nodes()
    assert lz.node_at(0, 0) is None and lz.node_at(-1, 5) is None


def test_colour_schemes(nested):
    _, _, lz = nested
    for scheme in L.SCHEMES:
        for lv in range(lz.max_level + 1):
            cols = lz.colors_at(lv, scheme)
            assert cols.shape == (len(lz.level_nodes(lv)), 3)
            assert cols.min() >= 0.0 and cols.max() <= 1.0
    fine = lz.colors_at(None, "distinct")
    assert len({tuple(np.round(c, 3)) for c in fine}) == len(fine)
    # tree scheme: the first split sets two well-separated hue families
    a, b = lz.colors_at(1, "tree")
    assert np.abs(a - b).max() > 0.3


def test_highlight_dims_everything_else(nested):
    _, _, lz = nested
    target = lz.level_nodes()[0]
    grid, cols = lz.display_grid(None, "tree", highlight=target, dim=0.2)
    K = len(lz.level_nodes())
    assert cols.shape == (2 * K, 3)
    inside = lz.in_node(target)
    g = grid[lz.rows, lz.cols]
    assert (g[inside] < K).all() and (g[~inside] >= K).all()
    assert np.allclose(cols[K:], cols[:K] * 0.2)


# --------------------------------------------------------------------------- #
# rendering
# --------------------------------------------------------------------------- #
def test_dot_image_draws_one_dot_per_pixel():
    grid = np.array([[0, -1], [1, 0]])
    cols = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    img = L.dot_image(grid, cols, scale=10, dot=0.8, background=(0, 0, 0))
    assert img.shape == (20, 20, 3) and img.dtype == np.uint8
    assert img[5, 5].tolist() == [255, 0, 0]          # dot centre
    assert img[0, 0].tolist() == [0, 0, 0]            # cell corner stays ground
    assert img[5, 15].tolist() == [0, 0, 0]           # no pixel → ground
    assert img[15, 5].tolist() == [0, 0, 255]
    sq = L.dot_image(grid, cols, scale=4, shape="square")
    assert sq[0, 0].tolist() == [255, 0, 0]
    one = L.dot_image(grid, cols, scale=1)
    assert one.shape == (2, 2, 3)
    assert L.auto_dot_scale(100, 100) == 12 and L.auto_dot_scale(4000, 4000) == 1


def test_figure_has_the_embedding_inset():
    ds, _ = _nested(H=36, W=44)
    lz = L.lipizones(ds, PEAKS, method="bisect", tol_ppm=20, embed="tsne", embed_sample=600)
    assert lz.emb_coords.shape == (600, 2) and lz.emb_method == "TSNE"
    assert set(lz.labels_at()[lz.emb_pos]) == set(range(lz.n_leaves))   # every leaf is in the cloud
    plain = L.figure(lz, inset=False, scale=6)
    fig = L.figure(lz, scale=6)
    assert fig.shape == plain.shape
    corner = (slice(4, plain.shape[0] // 4), slice(-plain.shape[1] // 4, -4))
    assert not np.array_equal(fig[corner], plain[corner])      # the inset is drawn top-right
    pts = lz.point_colors()
    assert pts.shape == (600, 3)


# --------------------------------------------------------------------------- #
# persistence + helpers
# --------------------------------------------------------------------------- #
def test_payload_round_trips_through_json(nested):
    _, _, lz = nested
    payload = json.loads(json.dumps(lz.to_payload()))
    assert L.is_payload(payload)
    back = L.as_lipizones(payload)
    for lv in range(lz.max_level + 1):
        assert np.array_equal(back.full_labels(lv), lz.full_labels(lv))
        assert np.allclose(back.colors_at(lv, "similarity"), lz.colors_at(lv, "similarity"),
                           atol=1e-4)
    assert [n.name for n in back.nodes] == [n.name for n in lz.nodes]
    assert back.nodes[0].drivers == lz.nodes[0].drivers
    assert back.summary() == lz.summary()
    assert L.as_lipizones({"kind": "other"}) is None


def test_spatial_folds_and_edges():
    rows, cols = np.mgrid[0:6, 0:8]
    rows, cols = rows.ravel(), cols.ravel()
    f, kind, n = L.spatial_folds(rows, cols, block_px=2)
    assert kind == "blocks" and set(f) == {0, 1} and n == 12
    sec = np.where(cols < 4, 0, 1)
    f, kind, n = L.spatial_folds(rows, cols, sections=sec)
    assert kind == "sections" and n == 2 and np.array_equal(f, sec)
    with pytest.raises(ValueError):
        L.spatial_folds(rows, cols, sections=np.zeros_like(rows), validation="sections")
    f, kind, _ = L.spatial_folds(rows, cols, validation="none")
    assert kind == "none" and (f == -1).all()
    ei, ej = L.grid_edges(rows, cols)
    assert ei.size == 6 * 7 + 5 * 8
    ei2, _ = L.grid_edges(rows, cols, sections=sec)
    assert ei2.size == ei.size - 6                  # the 6 pairs across the section seam are cut


def test_bad_arguments():
    ds, _ = _nested(H=20, W=24)
    with pytest.raises(ValueError):
        L.lipizones(ds, [], embed="none")
    with pytest.raises(ValueError):
        L.lipizones(ds, PEAKS, embed="none", validation="bogus")
    with pytest.raises(ValueError):
        L.lipizones(ds, PEAKS, embed="none", mask=np.ones(3, bool))


# --------------------------------------------------------------------------- #
# registry + scripting wiring
# --------------------------------------------------------------------------- #
def test_registry_step_and_scripting():
    ds, _ = _nested(H=36, W=44)
    sd = registry.REGISTRY["lipizones"]
    assert sd.result_kind == "lipizones" and "feature_set" in sd.needs
    p = {**registry.default_params("lipizones"), "tol_ppm": 20.0, "embed": "none"}
    res = sd.run(ds, {"mzs": PEAKS, "mask": None}, p)
    assert isinstance(res, L.Lipizones)
    assert sd.summary(res) == res.summary()
    assert len(sd.to_table(res)) == res.n_leaves
    assert len(sd.to_table(res.to_payload())) == res.n_leaves     # a re-opened run's payload
    assert sd.rep_ions(res, 3)
    api = scripting.ScriptAPI(ds, ppm=20.0, features=PEAKS)
    lz = api.lipizones(embed="none", peak_labels={PEAKS[0]: "PE 38:4"})
    assert isinstance(lz, L.Lipizones) and lz.peak_name(PEAKS[0]) == "PE 38:4"
    assert "lipizones" in scripting.ScriptAPI.NAMESPACE_FUNCS
    out = api.run_analysis("lipizones", embed="none")
    assert out.n_leaves == lz.n_leaves
