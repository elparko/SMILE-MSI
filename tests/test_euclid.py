"""EUCLID lipizones (``smile_msi/euclid.py``, ``smile_msi/backspin.py``): the port of the La
Manno lab's lipizone clustering, piece by piece and end to end.

The end-to-end benchmark uses sections whose territories are marked by *modules* of co-varying
lipids, the structure EUCLID's seeded NMF is built for (the single-lipid markers of
``tests/test_lipizones.py`` collapse into two factors). On one section the hierarchy is
recovered and homogeneous tissue stays whole; across sections Harmony keeps a batch effect from
becoming a lipizone; a tree learned on some samples transfers to the others.
"""
import json

import numpy as np
import pytest
from sklearn.metrics import adjusted_rand_score as ari

from smile_msi import backspin as B
from smile_msi import euclid as E
from smile_msi import lipizones as L
from smile_msi.msi import MSIDataset

N_MOD, PER = 8, 6
PEAKS = [500.3 + 11.7 * i for i in range(N_MOD * PER)]


def _modules(H=40, W=52, seed=0, noise=0.3, n_sections=1, batch=None, gap=4, homogeneous=False):
    """Five planted leaves (grey {cortex {superficial, deep}, nucleus} / white {tract A, B}),
    each split marked by a module of six co-varying lipids. ``batch`` multiplies module 7 in
    section 1 (a technical offset). Returns ``(ds, truth per pixel, section per pixel)``."""
    rng = np.random.default_rng(seed)
    F = N_MOD * PER
    base = rng.uniform(0.5, 1.5, F)
    mod = np.repeat(np.arange(N_MOD), PER)
    up = {0: [2, 3, 5], 1: [2, 3], 2: [2, 4], 3: [0, 1, 6], 4: [0, 1]}
    yy, xx = np.mgrid[0:H, 0:W]
    tissue = ((xx - W / 2) / (W * 0.46)) ** 2 + ((yy - H / 2) / (H * 0.46)) ** 2 <= 1
    truth = np.full((H, W), -1)
    band = np.abs(yy - (H * 0.55 + 5 * np.sin(xx / 8))) < 4.0
    truth[tissue] = 2
    truth[tissue & (yy < H * 0.55)] = 1
    truth[tissue & (yy < H * 0.32)] = 0
    truth[tissue & band] = 3
    truth[tissue & band & (xx > W * 0.55)] = 4
    if homogeneous:
        truth[tissue] = 2
    coords, mzs, ints, sec, tr = [], [], [], [], []
    for s in range(n_sections):
        for r in range(H):
            for c in range(W):
                t = truth[r, c]
                if t < 0:
                    v = rng.random(F) * 0.01
                else:
                    boost = np.ones(F)
                    for m in up[t]:
                        boost[mod == m] = 2.5
                    shared = rng.lognormal(0, 0.25, N_MOD)[mod]
                    v = base * boost * shared * rng.lognormal(0, noise, F)
                    if batch is not None and s == 1:
                        v[mod == 7] *= batch
                coords.append((c + 1 + s * (W + gap), r + 1))
                mzs.append(np.array(PEAKS))
                ints.append(v.astype(np.float32))
                sec.append(s if t >= 0 else -1)
                tr.append(t)
    return MSIDataset.from_arrays(coords, mzs, ints, spec_mode="centroid"), np.array(tr), np.array(sec)


@pytest.fixture(scope="module")
def single():
    ds, truth, _ = _modules()
    return ds, truth, L.lipizones(ds, PEAKS, tol_ppm=20, embed="none")


# --------------------------------------------------------------------------- #
# backSPIN
# --------------------------------------------------------------------------- #
def test_backspin_cuts_two_blocks_of_centroids():
    rng = np.random.default_rng(0)
    sign = np.r_[np.ones(10), -np.ones(10)][:, None]
    C = np.hstack([rng.normal(0, .2, (20, 25)) + sign, rng.normal(0, .2, (20, 35)) - sign])
    perm = rng.permutation(60)
    C = C[:, perm]
    r, c = B.spin(C, widlist=4)
    div = B.divide_to_2_and_resort(C[r][:, c], wid=5)
    assert div is not None
    side1 = perm[c[div[3]]] < 25
    side2 = perm[c[div[4]]] < 25
    assert side1.all() != side2.all() and len(set(side1)) == 1 and len(set(side2)) == 1
    assert sorted((len(div[3]), len(div[4]))) == [25, 35]


def test_backspin_declines_tiny_or_flat_matrices():
    assert B.divide_to_2_and_resort(np.random.default_rng(1).normal(size=(10, 4)), wid=5) is None
    assert B.divide_to_2_and_resort(np.ones((10, 30)), wid=5) is None


def test_spin_widths_explicit_list_and_cached_weights():
    rng = np.random.default_rng(2)
    D = rng.normal(size=(12, 18))
    r, c = B.spin(D, widlist=[4, 1], iters=5)
    assert sorted(r) == list(range(12)) and sorted(c) == list(range(18))
    w = B._calc_weights_matrix(18, 4)
    assert w is B._calc_weights_matrix(18, 4) and not w.flags.writeable
    assert np.allclose(w, w.T)


# --------------------------------------------------------------------------- #
# communities, seeded NMF, Harmony
# --------------------------------------------------------------------------- #
def test_louvain_and_modularity():
    rng = np.random.default_rng(0)
    A = np.full((30, 30), 0.05)
    for a, b in ((0, 10), (10, 20), (20, 30)):
        A[a:b, a:b] = 0.8
    A = A + rng.uniform(0, 0.05, A.shape)
    A = (A + A.T) / 2
    np.fill_diagonal(A, 0)
    lab = E.louvain(A, 1.0)
    assert [len(set(lab[a:b])) for a, b in ((0, 10), (10, 20), (20, 30))] == [1, 1, 1]
    assert len(set(lab)) == 3
    # two disconnected equal cliques: Q = 0.5
    K = np.zeros((8, 8))
    K[:4, :4] = K[4:, 4:] = 1
    np.fill_diagonal(K, 0)
    assert E.modularity(K, np.r_[np.zeros(4), np.ones(4)]) == pytest.approx(0.5)
    assert E.modularity(K, np.zeros(8)) == pytest.approx(0.0)
    assert (E.louvain(np.zeros((5, 5)), 1.0) == np.arange(5)).all()


def test_seeded_nmf_seeds_one_factor_per_lipid_community():
    rng = np.random.default_rng(3)
    n = 3000
    g = rng.integers(0, 3, n)
    X = np.abs(rng.normal(1, .1, (n, 18)))
    for k in range(3):
        X[g == k, 6 * k:6 * k + 6] *= 3 * rng.lognormal(0, .1, (int((g == k).sum()), 1))
    s = E.seeded_nmf(X, global_offset=True)
    assert s.n_factors == 3 and s.W.shape == (n, 3) and s.H.shape == (3, 18)
    assert (s.H >= 0).all() and (s.W >= 0).all()
    assert sorted(len(set(s.labels[6 * k:6 * k + 6])) for k in range(3)) == [1, 1, 1]
    assert all(s.labels[r] == s.labels[6 * (r // 6)] for r in s.representatives)
    assert s.transform(X).shape == (n, 3)
    assert 0.8 <= s.gamma <= 1.5


def test_harmony_removes_a_batch_offset_and_keeps_biology():
    rng = np.random.default_rng(0)
    n = 1500
    bio = rng.integers(0, 2, n)
    batch = rng.integers(0, 2, n)
    Z = np.c_[bio * 3.0 + rng.normal(0, .3, n), rng.normal(0, .3, n) + batch * 2.0,
              rng.normal(0, .3, n)] + 5

    def sep(z, grp):
        return np.abs(z[grp == 1].mean(0) - z[grp == 0].mean(0)) / z.std(0)

    Zh = E.harmonize(Z, batch)
    assert sep(Z, batch)[1] > 1.5 and sep(Zh, batch)[1] < 0.6
    assert sep(Zh, bio)[0] > 1.5
    assert np.array_equal(E.harmonize(Z, np.zeros(n)), Z)


# --------------------------------------------------------------------------- #
# split machinery
# --------------------------------------------------------------------------- #
def test_combinations_ranking_and_splits():
    combos = E.generate_combinations(4, limit=6)
    assert combos[0] == (0, 1, 2, 3) and combos[1] == (0, 1, 2) and len(combos) == 6
    rng = np.random.default_rng(0)
    sec = np.repeat(np.arange(3), 200)
    Fm = np.c_[rng.normal(0, 3, 600), rng.normal(0, 1, 600), rng.normal(sec * 5.0, .1, 600)]
    order = E.rank_factors(Fm, sec)
    assert order[0] == 0 and order[-1] == 2          # section-driven factor ranks last
    tr, va, te, kind = E.unit_split(np.repeat(np.arange(10), 5), 50)
    assert kind == "sections"
    assert set(np.repeat(np.arange(10), 5)[va]) == {2} and set(np.repeat(np.arange(10), 5)[te]) == {1}
    tr, va, te, kind = E.unit_split(np.repeat(np.arange(3), 5), 15)
    assert (va.sum(), te.sum(), tr.sum()) == (5, 5, 5)
    tr, va, te, kind = E.unit_split(np.zeros(100, dtype=int), 100)
    assert kind == "pixels" and (tr.sum(), va.sum(), te.sum()) == (60, 20, 20)
    assert not (tr & va).any() and not (va & te).any()


def test_continuity_and_differential_lipids():
    sec = np.repeat(np.arange(6), 100)
    lab = np.tile(np.r_[np.zeros(50), np.ones(50)], 6).astype(int)
    (e0, _p0, _r0), (e1, _p1, _r1) = E.continuity(sec, lab)
    assert e0 and e1
    lab2 = (sec == 0).astype(int)                     # child 1 lives in one section only
    (_e0, _, _), (e1, _, _) = E.continuity(sec, lab2)
    assert not e1
    rng = np.random.default_rng(0)
    L01 = rng.uniform(0.2, 0.4, (400, 10))
    lab = np.r_[np.zeros(200), np.ones(200)].astype(int)
    L01[lab == 1, :3] *= 2.0
    n_diff, promoted, eff = E.differential_lipids(L01, lab)
    assert n_diff == 3 and set(promoted.tolist()) == {0, 1, 2}
    assert (eff[:3] < 0).all()                        # higher in child 1 → negative effect


def test_feature_selection_drops_unstructured_lipids():
    rng = np.random.default_rng(0)
    H, W = 30, 30
    rr, cc = np.mgrid[0:H, 0:W]
    rows, cols = rr.ravel(), cc.ravel()
    smooth = np.c_[[np.sin(rows / 5 + k) + np.cos(cols / 7 + k) + 3 for k in range(6)]].T
    noise = rng.uniform(1, 2, (rows.size, 6))
    X = np.hstack([smooth + rng.normal(0, .05, smooth.shape), noise])
    keep = E.select_features(X, rows, cols, np.zeros(rows.size, dtype=int), cluster_k=4)
    assert keep[6:].sum() == 0 and keep[:6].sum() >= 2
    assert E.morans_by_section(X, rows, cols, None)[:6].min() > 0.5


# --------------------------------------------------------------------------- #
# end to end
# --------------------------------------------------------------------------- #
def test_single_section_recovers_the_hierarchy(single):
    ds, truth, lz = single
    assert lz.method == "euclid" and lz.validation == "pixels"
    tr = truth[lz.pixel_index]
    ok = tr >= 0
    assert ari(tr[ok], lz.labels_at(2)[ok]) > 0.55
    white = np.isin(tr, [3, 4])
    first = lz.labels_at(1)
    purity = max(np.mean(first[white] == k) for k in (0, 1))
    assert purity > 0.95                               # white matter falls on one side
    assert lz.params["euclid_spatial_gate"].startswith("coherence")
    assert lz.params["euclid_continuity"].startswith("skipped")
    root = lz.nodes[0]
    assert root.status == L.ST_SPLIT and root.reproducibility >= 0.6 and root.n_diff > 2
    for nid in lz.leaves:
        nd = lz.nodes[nid]
        assert nd.status in (L.ST_SMALL, L.ST_DEPTH, L.ST_NO_CUT, L.ST_UNREPRODUCIBLE)


def test_homogeneous_tissue_stays_whole_and_the_gate_is_why():
    ds, _, _ = _modules(H=34, W=44, homogeneous=True, seed=4)
    lz = L.lipizones(ds, PEAKS, tol_ppm=20, embed="none")
    assert lz.n_leaves == 1 and lz.nodes[0].status == L.ST_NO_CUT
    assert "coherent" in lz.nodes[0].detail
    free = L.lipizones(ds, PEAKS, tol_ppm=20, embed="none", min_coherence=0.0, max_depth=2)
    assert free.n_leaves > 1                           # EUCLID's own checks alone split noise


def test_transfer_reproduces_the_learned_leaves(single):
    _, _, lz = single
    run = lz.euclid_run
    assert np.array_equal(run.tree.apply(run.X_approx, run.G_std), run.leaf_of)


def test_ids_colours_tables_and_payload(single):
    _, _, lz = single
    leaf = lz.leaves[0]
    eid = lz.euclid_id(leaf)
    assert len(eid) == lz.max_level and set(eid) <= {"0", "1", "2"} and eid[0] in "12"
    cols = lz.node_colors("atlas")
    assert cols.shape == (lz.n_nodes, 3) and (cols >= 0).all() and (cols <= 1).all()
    assert not np.allclose(cols, lz.node_colors("tree"))
    assert "EUCLID id" in lz.table().columns
    assert "differential lipids" in lz.tree_table().columns
    payload = json.loads(json.dumps(lz.to_payload()))
    back = L.as_lipizones(payload)
    assert back.method == "euclid" and back.n_leaves == lz.n_leaves
    assert np.allclose(back.node_colors("atlas"), cols, atol=1e-4)
    assert [n.n_diff for n in back.nodes] == [n.n_diff for n in lz.nodes]
    assert "EUCLID" in lz.summary()
    bis = L.lipizones(single[0], PEAKS, method="bisect", tol_ppm=20, embed="none", max_depth=1)
    assert np.allclose(bis.node_colors("atlas"), bis.node_colors("tree"))   # no atlas stored


def test_sections_harmony_keeps_a_batch_effect_out_of_the_lipizones():
    ds, truth, sec = _modules(H=30, W=40, n_sections=4, batch=3.0, seed=2)
    lz = L.lipizones(ds, PEAKS, tol_ppm=20, embed="none", sections=sec, max_depth=3)
    assert lz.validation == "sections" and lz.n_units == 4
    assert lz.params["euclid_harmony"] == "applied" and lz.params["euclid_continuity"] == "applied"
    s = sec[lz.pixel_index]

    def worst(res):
        return max(np.bincount(s[res.in_node(n)], minlength=4).max() / max(1, res.in_node(n).sum())
                   for n in res.leaves)

    assert worst(lz) < 0.45                            # every lipizone spans the sections
    raw = L.lipizones(ds, PEAKS, tol_ppm=20, embed="none", sections=sec, max_depth=3,
                      harmony=False)
    assert worst(raw) > worst(lz)


def test_joint_learns_on_some_samples_and_transfers_to_all():
    da, ta, _ = _modules(H=30, W=40, seed=11)
    db, tb, _ = _modules(H=30, W=40, seed=12)
    dc, tc, _ = _modules(H=30, W=40, seed=13)
    out = L.lipizones_joint([da, db, dc], PEAKS, names=["c1", "c2", "case"], tol_ppm=20,
                            embed="none", learn_on=["c1", "c2"], max_depth=2)
    assert len(out) == 3 and all(r.nodes is out[0].nodes for r in out)
    assert out[0].params["euclid_learn_on"] == "c1, c2"
    case = out[2]
    tr = tc[case.pixel_index]
    ok = tr >= 0
    assert ari(tr[ok], case.labels_at(1)[ok]) > 0.3    # the transferred tree still reads the case
    assert case.leaf_of.size == case.pixel_index.size


def test_bad_method():
    ds, _, _ = _modules(H=20, W=24)
    with pytest.raises(ValueError):
        L.lipizones(ds, PEAKS, method="kmeans", embed="none")
