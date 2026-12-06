"""EUCLID lipizones — a port of the La Manno lab's lipizone clustering.

EUCLID (Enhanced uMAIA for CLustering Lipizones, Imputation and Differential analysis) is the
pipeline behind the spatial lipid atlas of the mouse brain (Fusar Bassini et al., La Manno and
D'Angelo labs, EPFL; bioRxiv 2025.10.13.682018; code https://github.com/lamanno-epfl/EUCLID,
BSD-3-Clause, Copyright (c) 2025, EUCLID). This module ports the parts that make lipizones:
``embedding.Embedding.learn_seeded_nmf_embeddings`` / ``harmonize_nmf_batches`` /
``approximate_dataset_harmonmf`` / ``tsne`` and ``clustering.Clustering.learn_euclid_clustering``
/ ``apply_euclid_clustering`` / ``assign_cluster_colors``, plus the automatic branch of
``preprocessing.Preprocessing.feature_selection``. The recipe, as EUCLID runs it:

1. **Seeded NMF embedding.** Lipids are nodes of a graph weighted by their absolute
   correlation. Community detection is run over a grid of resolutions (0.8–1.5, 100 values);
   the resolution maximising ``Q^0.7 · log(N_communities + 1)`` (Q = modularity) fixes the
   number of factors. The most central lipid of each community seeds one NMF factor (``W``
   from its intensities, ``H`` from its correlation row), and NMF refines them.
2. **Harmony** removes section (batch) effects from the NMF embedding. The harmonized
   embedding times the NMF loadings is a denoised, batch-corrected lipid matrix
   (``X_approximated``), which the tree clusters on.
3. **Recursive bipartition.** At every node: a *local* seeded NMF of the node's pixels; the
   factors ranked by a combined score favouring within-section variance that is consistent
   across sections; combinations of factors tried in turn (all of them first). For each
   combination the embedding space is ``[local factors (standardized), parent's local factors
   / 1.5, global embedding / 2]``; k-means with K = 60 over-clusters the pixels; the 60
   centroids' lipid profiles are sorted with SPIN and cut in two with backSPIN. The cut is
   accepted when both children are **continuous across sections** (present in enough
   sections, not multimodal along the section axis), when **more than 2 lipids** differ
   between the children (Mann–Whitney U, BH q < 0.05, |log2 FC| > 0.2 on percentile-scaled
   intensities) and when a child is larger than ``min_voxels``.
4. **Transfer check.** A gradient-boosted classifier (XGBoost in EUCLID) learns the cut from
   the embedding on training sections, is early-stopped on validation sections, and must reach
   60 % accuracy on held-out test sections. Its predictions become the node's labels, and the
   node's local factors are passed down to its children.
5. **Colours.** Pixels are grouped in *classes* (the first three levels); each class gets its
   own colormap, and within a class the lipizones are ordered by a nearest-neighbour chain over
   their mean (per-pixel standardized) lipid profiles, so similar lipizones get close colours.

What differs from EUCLID, and why (all recorded in the result's ``params``):

* **Input.** EUCLID starts from uMAIA-normalized intensities. SMILE MSI has no uMAIA; the
  per-pixel normalized feature matrix (TIC by default) is the native-scale input.
* **Community detection.** EUCLID calls scanpy's Leiden. When ``leidenalg`` / ``igraph`` are
  installed they are used the same way; otherwise a Louvain optimiser of the same
  resolution-scaled modularity runs on the (small, dense) lipid graph.
* **Harmony** is implemented here from Korsunsky et al. 2019 (Nat. Methods 16:1289); EUCLID
  calls ``harmonypy``. It runs only when the data span two or more sections.
* **Classifier.** XGBoost with EUCLID's settings when ``xgboost`` is installed; otherwise
  scikit-learn's ``HistGradientBoostingClassifier`` with matched depth, learning rate and
  early-stopping patience (early-stopped on an internal split of the training sections).
* **Single sections.** EUCLID's continuity test needs a split's children in more than
  ``min_nonzero_sections`` sections, which one section can never satisfy (EUCLID would refuse
  every split). The test is applied when the data have more sections than that. Otherwise it
  is replaced by a spatial-coherence test with the same role, "is this cut a territory?": the
  cut's 4-neighbour agreement, chance-corrected (Cohen's kappa), must reach ``min_coherence``
  (default 0.2; 0 turns it off). Without any spatial test a single section is split into noise,
  because EUCLID's fallback hold-out below three sections is a random 60/20/20 pixel split,
  which any k-means cut passes. That fallback split is kept as EUCLID has it.
* **Differential lipids** are tested between the two children. EUCLID's code passes the
  60-cluster k-means labels at this point (comparing k-means clusters 0 and 1), which reads as
  an oversight; the children are what the criterion describes.
* **A cut backSPIN declines** (its split score is below the stop constant) moves on to the
  next factor combination; EUCLID's code would raise there. A classifier that predicts one
  class for every pixel is treated as a failed transfer instead of an empty child.
* A class holding a single lipizone gets its colormap's midpoint instead of black.

The engine is pure NumPy / SciPy / scikit-learn (matplotlib for the colormaps); it returns the
same :class:`smile_msi.lipizones.Lipizones` result as the default method, so the dot-map view,
tables, regions, run history and scripting all work unchanged.
"""
from __future__ import annotations

import itertools
import math
import warnings
from dataclasses import dataclass, field

import numpy as np

from . import backspin

_NUMBA_CACHE: dict = {}


def _get_njit():
    if "njit" not in _NUMBA_CACHE:
        try:
            from numba import njit
            _NUMBA_CACHE["njit"] = njit
        except Exception:  # noqa: BLE001
            _NUMBA_CACHE["njit"] = None
    return _NUMBA_CACHE["njit"]

# The learn_euclid_clustering arguments of EUCLID's tutorial run. ``max_levels`` counts levels
# (EUCLID's max_depth=5 lets a split happen at levels 0..5, i.e. up to six levels, which is why
# its lipizone ids have six digits).
DEFAULTS = dict(
    K=60, min_voxels=150, min_diff_lipids=2, min_fc=0.2, pthr=0.05, acc_thr=0.6,
    max_levels=6, min_nonzero_sections=2, gaussian_sigma=1.8, default_peak_ratio=10.0,
    peak_count_threshold=3, peak_ratio_threshold=1.4, combinations=20, penalty1=1.5,
    penalty2=2.0, thr_signal=1e-10, min_val_threshold=10,
    # Not EUCLID: the single-section stand-in for its continuity test (see learn_tree).
    min_coherence=0.2,
)
GAMMA_RANGE = (0.8, 1.5)
N_GAMMA = 100
ALPHA = 0.7
KMEANS_SEED = 230598
ATLAS_CMAPS = ("RdYlBu", "terrain", "PiYG", "cividis", "plasma", "PuRd", "inferno", "PuOr")
CLASS_LEVELS = 3

# node status specific to this method (defined, with its text, in lipizones)
ST_NO_CUT = "no acceptable split"          # == lipizones.ST_NO_CUT


# --------------------------------------------------------------------------- #
# community detection on the lipid correlation graph
# --------------------------------------------------------------------------- #
def modularity(A: np.ndarray, labels: np.ndarray, resolution: float = 1.0) -> float:
    """Newman modularity of a partition of the weighted graph ``A`` (symmetric, zero
    diagonal), as ``networkx.community.modularity`` computes it."""
    A = np.asarray(A, dtype=float)
    m2 = float(A.sum())
    if m2 <= 0:
        return 0.0
    labels = np.asarray(labels)
    k = A.sum(1)
    q = 0.0
    for c in np.unique(labels):
        idx = labels == c
        q += A[np.ix_(idx, idx)].sum() / m2 - resolution * (k[idx].sum() / m2) ** 2
    return float(q)


def _louvain_sweep_impl(G, k, diag, comm, tot, perm, resolution, m2):
    N = G.shape[0]
    w = np.zeros(N, dtype=np.float64)
    moved = False
    inv_m2 = resolution / m2
    for idx in range(N):
        i = perm[idx]
        ci = comm[i]
        ki = k[i]
        tot[ci] -= ki
        for c in range(N):
            w[c] = 0.0
        for j in range(N):
            w[comm[j]] += G[i, j]
        w[ci] -= diag[i]
        coef = inv_m2 * ki
        best = 0
        best_gain = w[0] - coef * tot[0]
        for c in range(1, N):
            g = w[c] - coef * tot[c]
            if g > best_gain:
                best_gain = g
                best = c
        ci_gain = w[ci] - coef * tot[ci]
        if best_gain <= ci_gain + 1e-12:
            best = ci
        comm[i] = best
        tot[best] += ki
        if best != ci:
            moved = True
    return moved


def _get_louvain_sweep():
    if "louvain_sweep" not in _NUMBA_CACHE:
        njit = _get_njit()
        _NUMBA_CACHE["louvain_sweep"] = (
            njit(cache=True)(_louvain_sweep_impl) if njit is not None else None
        )
    return _NUMBA_CACHE["louvain_sweep"]


def louvain(A: np.ndarray, resolution: float = 1.0, seed: int = 0, max_passes: int = 50) -> np.ndarray:
    """Louvain optimisation of the resolution-scaled modularity ``Σ_ij [A_ij − γ k_i k_j / 2m]
    δ(c_i, c_j)`` on a dense weighted graph (the objective scanpy's Leiden optimises with
    ``resolution=γ``). Deterministic for a given ``seed``; returns labels 0..C-1."""
    A = np.asarray(A, dtype=float)
    n = A.shape[0]
    if n == 0:
        return np.zeros(0, dtype=int)
    m2 = float(A.sum())
    if m2 <= 0:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    node_comm = np.arange(n)
    G = np.ascontiguousarray(A, dtype=np.float64)
    sweep_nb = _get_louvain_sweep()
    res_f = float(resolution)
    for _ in range(max_passes):
        N = G.shape[0]
        k = np.ascontiguousarray(G.sum(1), dtype=np.float64)
        comm = np.arange(N, dtype=np.int64)
        tot = k.copy()
        diag = np.ascontiguousarray(np.diag(G), dtype=np.float64)
        for _sweep in range(100):
            perm = np.ascontiguousarray(rng.permutation(N), dtype=np.int64)
            if sweep_nb is not None:
                moved = bool(sweep_nb(G, k, diag, comm, tot, perm, res_f, m2))
            else:
                moved = False
                for i in perm:
                    ci = comm[i]
                    tot[ci] -= k[i]
                    w = np.bincount(comm, weights=G[i], minlength=N)
                    w[ci] -= diag[i]
                    gain = w - res_f * k[i] * tot / m2
                    best = int(np.argmax(gain))
                    if gain[best] <= gain[ci] + 1e-12:
                        best = ci
                    comm[i] = best
                    tot[best] += k[i]
                    if best != ci:
                        moved = True
            if not moved:
                break
        uniq, relab = np.unique(comm, return_inverse=True)
        node_comm = relab[node_comm]
        if uniq.size == N:
            break
        P = np.zeros((N, uniq.size))
        P[np.arange(N), relab] = 1.0
        G = np.ascontiguousarray(P.T @ G @ P, dtype=np.float64)
    _, out = np.unique(node_comm, return_inverse=True)
    return out.astype(int)


def communities(A: np.ndarray, resolution: float, seed: int = 0) -> np.ndarray:
    """Communities of the weighted graph ``A`` at ``resolution``: Leiden via ``leidenalg`` when
    it is installed (scanpy's call: RB-configuration partition, graph weights), else
    :func:`louvain`."""
    try:
        import igraph as ig
        import leidenalg
    except ImportError:
        return louvain(A, resolution, seed)
    n = A.shape[0]
    iu = np.triu_indices(n, 1)
    w = A[iu]
    keep = w > 0
    g = ig.Graph(n=n, edges=list(zip(iu[0][keep].tolist(), iu[1][keep].tolist())))
    g.es["weight"] = w[keep].tolist()
    part = leidenalg.find_partition(g, leidenalg.RBConfigurationVertexPartition,
                                    weights="weight", resolution_parameter=float(resolution),
                                    n_iterations=-1, seed=int(seed))
    _, lab = np.unique(np.asarray(part.membership), return_inverse=True)
    return lab.astype(int)


# --------------------------------------------------------------------------- #
# seeded NMF
# --------------------------------------------------------------------------- #
@dataclass
class SeededNMF:
    """A fitted seeded NMF: ``W`` (pixels × factors), ``H`` (factors × lipids), the fitted
    scikit-learn model, the lipid community of every feature, the representative lipid of
    every factor and the chosen resolution. ``offset`` (per-lipid) is subtracted before
    :meth:`transform` when the fit used EUCLID's global min-shift."""
    W: np.ndarray
    H: np.ndarray
    model: object
    labels: np.ndarray
    representatives: list
    gamma: float
    offset: np.ndarray = None

    @property
    def n_factors(self) -> int:
        return int(self.H.shape[0])

    def transform(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if self.offset is not None:
            X = np.clip(X - self.offset, 1e-7, None)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")                  # ConvergenceWarning
            return self.model.transform(np.ascontiguousarray(X))


def _abs_corr(X: np.ndarray):
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.corrcoef(np.asarray(X, dtype=float).T)
    corr = np.nan_to_num(np.atleast_2d(corr), nan=0.0)
    A = np.abs(corr)
    np.fill_diagonal(A, 0.0)
    return corr, A


def seeded_nmf(X, *, gamma_range=GAMMA_RANGE, n_gamma: int = N_GAMMA, alpha: float = ALPHA,
               random_state: int = 42, global_offset: bool = False, max_iter: int = 200) -> SeededNMF:
    """EUCLID's seeded NMF of the ``(pixels, lipids)`` matrix ``X``.

    Communities of the absolute lipid–lipid correlation graph are found over ``n_gamma``
    resolutions in ``gamma_range``; the resolution maximising ``Q**alpha · log(C + 1)`` wins
    (Q the modularity at resolution 1, C the number of communities). Each community's most
    central lipid (smallest mean ``1 − |r|`` to its members) seeds a factor: ``W`` starts as
    its intensities and ``H`` as its correlation row (negatives set to 0). ``global_offset``
    shifts every lipid by its minimum first, as EUCLID's whole-dataset embedding does."""
    from sklearn.decomposition import NMF

    X = np.nan_to_num(np.asarray(X, dtype=float))
    n, F = X.shape
    corr, A = _abs_corr(X)
    gammas = np.linspace(gamma_range[0], gamma_range[1], num=max(1, int(n_gamma)))
    best, best_obj, best_lab = gammas[0], -np.inf, np.zeros(F, dtype=int)
    for g in gammas:
        lab = communities(A, float(g), seed=0)
        q = modularity(A, lab)
        n_c = int(lab.max()) + 1 if lab.size else 1
        obj = (q ** alpha) * np.log(n_c + 1 + 1e-10) if q > 0 else -np.inf
        if obj > best_obj:
            best, best_obj, best_lab = float(g), float(obj), lab
    labels = best_lab if np.isfinite(best_obj) else np.zeros(F, dtype=int)
    dist = 1.0 - A
    np.fill_diagonal(dist, 0.0)
    dist = np.maximum(dist, dist.T)
    reps = []
    for c in range(int(labels.max()) + 1 if labels.size else 0):
        members = np.flatnonzero(labels == c)
        if members.size:
            reps.append(int(members[np.argmin(dist[np.ix_(members, members)].mean(axis=1))]))
    if not reps:
        reps = [int(np.argmax(X.var(axis=0)))]
    offset = None
    data = X
    if global_offset:
        offset = X.min(axis=0) - 1e-7
        data = X - offset
    data = np.ascontiguousarray(np.clip(data, 0, None))
    W0 = np.ascontiguousarray(np.clip(data[:, reps], 0, None)) + 1e-9
    H0 = np.array(corr[reps, :], dtype=float)
    H0[H0 < 0] = 0.0
    H0 = np.ascontiguousarray(H0) + 1e-9
    model = NMF(n_components=len(reps), init="custom", random_state=random_state,
                max_iter=int(max_iter))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                      # ConvergenceWarning on tiny nodes
        model.fit_transform(data, W=W0, H=H0)
        # EUCLID carries the re-solved transform() output forward (not fit_transform's W), in
        # the local splits and in apply_nmf_embeddings; it is also what a transfer recomputes.
        W = model.transform(data)
    return SeededNMF(W=np.asarray(W, dtype=float), H=np.asarray(model.components_, dtype=float),
                     model=model, labels=labels, representatives=reps, gamma=best, offset=offset)


# --------------------------------------------------------------------------- #
# Harmony (Korsunsky et al. 2019)
# --------------------------------------------------------------------------- #
def _harmony_blocks_impl(R, scale, bidx, order, blk_starts, blk_ends, E, O, Pr_b, theta_v):
    """Numba block update for Harmony soft k-means without dense one-hot batch matrices."""
    K = R.shape[0]
    B = Pr_b.shape[0]
    n_blk = blk_starts.shape[0]
    old_sum = np.empty(K, dtype=np.float64)
    new_sum = np.empty(K, dtype=np.float64)
    old_b = np.empty((K, B), dtype=np.float64)
    new_b = np.empty((K, B), dtype=np.float64)
    pen = np.empty((K, B), dtype=np.float64)
    tmp = np.empty(K, dtype=np.float64)

    for bi in range(n_blk):
        s = blk_starts[bi]
        e = blk_ends[bi]
        if s >= e:
            continue
        for k in range(K):
            old_sum[k] = 0.0
            new_sum[k] = 0.0
            for b in range(B):
                old_b[k, b] = 0.0
                new_b[k, b] = 0.0
        for idx in range(s, e):
            i = order[idx]
            b = bidx[i]
            for k in range(K):
                val = R[k, i]
                old_sum[k] += val
                old_b[k, b] += val
        for k in range(K):
            sk = old_sum[k]
            for b in range(B):
                E[k, b] -= sk * Pr_b[b]
                O[k, b] -= old_b[k, b]
                pen[k, b] = ((E[k, b] + 1.0) / (O[k, b] + 1.0)) ** theta_v[b]
        for idx in range(s, e):
            i = order[idx]
            b = bidx[i]
            col_sum = 0.0
            for k in range(K):
                v = scale[k, i] * pen[k, b]
                tmp[k] = v
                col_sum += v
            if col_sum < 1e-300:
                col_sum = 1e-300
            inv_s = 1.0 / col_sum
            for k in range(K):
                v = tmp[k] * inv_s
                R[k, i] = v
                new_sum[k] += v
                new_b[k, b] += v
        for k in range(K):
            sk = new_sum[k]
            for b in range(B):
                E[k, b] += sk * Pr_b[b]
                O[k, b] += new_b[k, b]


def _get_harmony_blocks():
    if "harmony_blocks" not in _NUMBA_CACHE:
        njit = _get_njit()
        _NUMBA_CACHE["harmony_blocks"] = (
            njit(cache=True)(_harmony_blocks_impl) if njit is not None else None
        )
    return _NUMBA_CACHE["harmony_blocks"]


def harmonize(Z, batches, *, theta: float = 2.0, sigma: float = 0.1, lamb: float = 1.0,
              n_clusters: int = 0, max_iter: int = 20, max_iter_kmeans: int = 20,
              epsilon_cluster: float = 1e-5, epsilon_harmony: float = 1e-4,
              block_size: float = 0.05, random_state: int = 0) -> np.ndarray:
    """Harmony batch integration of the ``(n, d)`` embedding ``Z`` over the per-row ``batches``
    (Korsunsky et al. 2019, *Nat. Methods* 16:1289, doi:10.1038/s41592-019-0619-0).

    Soft k-means on the cosine-normalized embedding with a diversity penalty ``theta`` that
    discourages batch-pure clusters alternates with a per-cluster ridge (``lamb``) linear
    mixture-of-experts correction that removes each batch's offset inside each cluster.
    Returns the corrected ``(n, d)`` embedding; one batch returns ``Z`` unchanged."""
    from sklearn.cluster import KMeans

    Z = np.asarray(Z, dtype=float)
    b = np.asarray(batches)
    _, bidx = np.unique(b, return_inverse=True)
    bidx = np.ascontiguousarray(bidx, dtype=np.int64)
    B = int(bidx.max()) + 1 if bidx.size else 1
    n, d = Z.shape
    if B < 2 or n < 4:
        return Z.copy()
    K = int(n_clusters) if n_clusters and n_clusters > 0 else int(min(round(n / 30.0), 100))
    K = max(2, min(K, n - 1))
    Pr_b = np.bincount(bidx, minlength=B).astype(np.float64) / n
    theta_v = np.full(B, float(theta), dtype=np.float64)
    lamb_f = float(lamb)
    batch_idx = [np.flatnonzero(bidx == bi) for bi in range(B)]
    Z_orig = np.ascontiguousarray(Z.T, dtype=np.float64)     # d × n
    Z_by_batch = [np.ascontiguousarray(Z_orig[:, idx]) for idx in batch_idx]
    Z_corr = Z_orig.copy()

    def _cos(M):
        nrm = np.linalg.norm(M, axis=0)
        return M / np.where(nrm > 0, nrm, 1.0)

    Z_cos = _cos(Z_corr)
    rng = np.random.default_rng(random_state)
    km = KMeans(n_clusters=K, n_init=10, max_iter=25, random_state=random_state)
    Y = _cos(km.fit(Z_cos.T).cluster_centers_.T)             # d × K
    sig = np.full(K, float(sigma), dtype=np.float64)

    def _dist(Yc, Zc):
        return 2.0 * (1.0 - Yc.T @ Zc)                       # K × n

    dist = _dist(Y, Z_cos)
    R = np.exp(-dist / sig[:, None])
    R /= R.sum(0, keepdims=True)
    R = np.ascontiguousarray(R, dtype=np.float64)
    E = np.ascontiguousarray(np.outer(R.sum(1), Pr_b), dtype=np.float64)
    O = np.zeros((K, B), dtype=np.float64)
    for bi, idx in enumerate(batch_idx):
        O[:, bi] = R[:, idx].sum(axis=1)

    def _objective(R, dist, E, O):
        kme = float(np.sum(R * dist))
        ent = float(np.sum(sig[:, None] * R * np.log(np.clip(R, 1e-300, None))))
        cross = float(np.sum(sig[:, None] * O * theta_v[None, :] * np.log((O + 1.0) / (E + 1.0))))
        return kme + ent + cross

    nb = max(1, int(np.ceil(1.0 / max(block_size, 1e-3))))
    q, rem = divmod(n, nb)
    blk_sizes = np.array([q + 1 if i < rem else q for i in range(nb)], dtype=np.int64)
    blk_ends = np.cumsum(blk_sizes)
    blk_starts = blk_ends - blk_sizes
    blocks_nb = _get_harmony_blocks()

    obj_h = [_objective(R, dist, E, O)]
    for _it in range(int(max_iter)):
        # --- clustering with the diversity penalty
        obj_k = [obj_h[-1]]
        for _k in range(int(max_iter_kmeans)):
            Y = _cos(Z_cos @ R.T)
            dist = _dist(Y, Z_cos)
            scale = -dist / sig[:, None]
            scale -= scale.max(0, keepdims=True)
            scale = np.ascontiguousarray(np.exp(scale), dtype=np.float64)
            order = np.ascontiguousarray(rng.permutation(n), dtype=np.int64)
            if blocks_nb is not None:
                blocks_nb(R, scale, bidx, order, blk_starts, blk_ends, E, O, Pr_b, theta_v)
            else:
                for s, e in zip(blk_starts, blk_ends):
                    if s >= e:
                        continue
                    blk = order[s:e]
                    b_blk = bidx[blk]
                    R_blk = R[:, blk]
                    E -= np.outer(R_blk.sum(1), Pr_b)
                    for bi in range(B):
                        m = b_blk == bi
                        if m.any():
                            O[:, bi] -= R_blk[:, m].sum(axis=1)
                    pen_t = np.power((E + 1.0) / (O + 1.0), theta_v[None, :])
                    Rb = scale[:, blk] * pen_t[:, b_blk]
                    Rb /= np.clip(Rb.sum(0, keepdims=True), 1e-300, None)
                    R[:, blk] = Rb
                    E += np.outer(Rb.sum(1), Pr_b)
                    for bi in range(B):
                        m = b_blk == bi
                        if m.any():
                            O[:, bi] += Rb[:, m].sum(axis=1)
            obj_k.append(_objective(R, dist, E, O))
            if len(obj_k) > 3:
                a, bb = obj_k[-4], obj_k[-1]
                if abs(a - bb) / max(abs(a), 1e-12) < epsilon_cluster:
                    break
        # --- mixture-of-experts ridge correction via grouped per-batch BLAS GEMMs
        RZ = np.empty((B, K, d), dtype=np.float64)
        R_by_batch = [R[:, idx] for idx in batch_idx]
        for bi in range(B):
            RZ[bi] = R_by_batch[bi] @ Z_by_batch[bi].T       # K × d
        W_batch = np.empty((B, K, d), dtype=np.float64)
        x_mat = np.zeros((B + 1, B + 1), dtype=np.float64)
        rhs = np.empty((B + 1, d), dtype=np.float64)
        for k in range(K):
            ok = O[k]
            x_mat.fill(0.0)
            x_mat[0, 0] = float(ok.sum())
            x_mat[0, 1:] = ok
            x_mat[1:, 0] = ok
            x_mat[np.arange(1, B + 1), np.arange(1, B + 1)] = ok + lamb_f
            rhs[1:, :] = RZ[:, k, :]
            rhs[0, :] = rhs[1:, :].sum(axis=0)
            W = np.linalg.solve(x_mat, rhs)                  # (B+1) × d
            W_batch[:, k, :] = W[1:, :]                      # W[0, :] dropped (keep intercept)
        for bi, idx in enumerate(batch_idx):
            Z_corr[:, idx] = Z_by_batch[bi] - W_batch[bi].T @ R_by_batch[bi]
        Z_cos = _cos(Z_corr)
        dist = _dist(Y, Z_cos)
        obj_h.append(_objective(R, dist, E, O))
        if abs(obj_h[-2] - obj_h[-1]) / max(abs(obj_h[-2]), 1e-12) < epsilon_harmony:
            break
    return Z_corr.T


# --------------------------------------------------------------------------- #
# feature selection (EUCLID "combined" modality, automatic cluster pick)
# --------------------------------------------------------------------------- #
def _section_ids(sections, n):
    if sections is None:
        return np.zeros(n, dtype=int)
    return np.asarray(sections, dtype=int)


def combined_scores(X, sections):
    """Per-feature ``(var_of_vars, mean_of_vars, combined)``: the variance and mean of the
    per-section variances of the standardized feature, and ``−var_of_vars/2 + mean_of_vars``.
    High = varies a lot within sections, consistently across sections."""
    X = np.asarray(X, dtype=float)
    sec = _section_ids(sections, X.shape[0])
    mu, sd = X.mean(0), X.std(0)
    Zs = (X - mu) / np.where(sd > 0, sd, 1.0)
    per = np.array([Zs[sec == s].var(axis=0) for s in np.unique(sec)])
    vov = per.var(axis=0)
    mov = per.mean(axis=0)
    return vov, mov, -vov / 2.0 + mov


def morans_by_section(X, rows, cols, sections) -> np.ndarray:
    """``(features,)`` mean over sections of each feature's Moran's I on the 4-neighbour grid
    (EUCLID computes it per acquisition with squidpy's grid neighbours)."""
    X = np.asarray(X, dtype=float)
    sec = _section_ids(sections, X.shape[0])
    out = []
    for s in np.unique(sec):
        idx = np.flatnonzero(sec == s)
        if idx.size < 3:
            continue
        pos = {(int(r), int(c)): k for k, (r, c) in enumerate(zip(rows[idx], cols[idx]))}
        a, b = [], []
        for k, (r, c) in enumerate(zip(rows[idx], cols[idx])):
            for dr, dc in ((0, 1), (1, 0)):
                j = pos.get((int(r) + dr, int(c) + dc))
                if j is not None:
                    a.append(k)
                    b.append(j)
        if not a:
            continue
        a, b = np.asarray(a), np.asarray(b)
        Y = X[idx] - X[idx].mean(0)
        den = (Y * Y).sum(0)
        num = (Y[a] * Y[b]).sum(0)
        I = (idx.size / a.size) * np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0)
        out.append(I)
    return np.mean(out, axis=0) if out else np.zeros(X.shape[1])


def select_features(X, rows, cols, sections=None, *, moran_threshold: float = 0.25,
                    cluster_k: int = 10, dropout_rel: float = 0.01, max_dropout_sections: int = 4,
                    random_state: int = 42) -> np.ndarray:
    """EUCLID's automatic feature selection ("combined" modality): keep features with mean
    Moran's I above ``moran_threshold``, present in all but fewer than
    ``max_dropout_sections`` sections, with a positive combined score; cluster them (k-means,
    ``cluster_k``) on standardized ``[var_of_vars, combined, Moran, dropout]`` and keep the
    clusters whose ``sqrt(mean_combined² + 2·mean_Moran²)`` is at least the median.

    Two scale-bound details of EUCLID's code are replaced by relative ones: a section counts as
    a dropout when the feature's mean there is below ``dropout_rel`` × its overall mean (EUCLID:
    below 0.00015 on the uMAIA scale), and values above 1.0 are not clamped. Returns a boolean
    keep-mask over the features (all True when fewer than two would survive)."""
    from sklearn.cluster import KMeans

    X = np.asarray(X, dtype=float)
    n, F = X.shape
    sec = _section_ids(sections, n)
    moran = morans_by_section(X, rows, cols, sec)
    vov, _mov, comb = combined_scores(X, sec)
    overall = np.maximum(X.mean(0), 1e-300)
    sec_means = np.array([X[sec == s].mean(0) for s in np.unique(sec)])
    missing = (sec_means < dropout_rel * overall).sum(0)
    cand = (moran > moran_threshold) & (missing < max_dropout_sections) & (comb > 0)
    idx = np.flatnonzero(cand)
    keep = np.zeros(F, dtype=bool)
    if idx.size < 2:
        return np.ones(F, dtype=bool)
    M = np.c_[vov[idx], comb[idx], moran[idx], missing[idx]].astype(float)
    M = (M - M.mean(0)) / np.where(M.std(0) > 0, M.std(0), 1.0)
    k = int(min(cluster_k, idx.size))
    lab = KMeans(n_clusters=k, random_state=random_state, n_init=10).fit_predict(M)
    score = np.array([np.sqrt(comb[idx][lab == c].mean() ** 2 + 2 * moran[idx][lab == c].mean() ** 2)
                      for c in range(k)])
    good = np.flatnonzero(score >= np.percentile(score, 50))
    keep[idx[np.isin(lab, good)]] = True
    return keep if keep.sum() >= 2 else np.ones(F, dtype=bool)


# --------------------------------------------------------------------------- #
# split machinery
# --------------------------------------------------------------------------- #
def rank_factors(Fm, sections) -> np.ndarray:
    """Factor order by EUCLID's combined score over sections (``_rank_features_by_combined_score``:
    each term divided by its mean over factors). With one section the variance-of-variances
    term is zero for every factor and drops out."""
    Fm = np.asarray(Fm, dtype=float)
    sec = _section_ids(sections, Fm.shape[0])
    per = np.array([Fm[sec == s].var(axis=0) for s in np.unique(sec)])
    vov = per.var(axis=0)
    mov = per.mean(axis=0)
    vov = vov / vov.mean() if vov.mean() > 0 else np.zeros_like(vov)
    mov = mov / mov.mean() if mov.mean() > 0 else np.zeros_like(mov)
    return np.argsort(-vov / 2 + mov)[::-1]                   # descending combined score


def generate_combinations(n: int, limit: int = 200) -> list:
    """Index combinations of the ranked factors, all of them first, then every subset one
    smaller, and so on, up to ``limit`` combinations."""
    out = []
    for r in range(n, 0, -1):
        for comb in itertools.combinations(range(n), r):
            out.append(comb)
            if len(out) >= limit:
                return out
    return out


def continuity(sections, lab, *, min_val_threshold: int = 10, min_nonzero_sections: int = 2,
               gaussian_sigma: float = 1.8, default_peak_ratio: float = 10.0):
    """EUCLID's continuity check for a two-way split (``_continuity_check``). For each child:
    ``enough`` = present (≥ ``min_val_threshold`` pixels) in more than ``min_nonzero_sections``
    sections with at least one consecutive pair; its per-section share of the node, padded and
    Gaussian-smoothed along the section order, gives the number of peaks and the ratio of the
    two highest. Returns ``[(enough, n_peaks, peak_ratio), (…)]`` for children 0 and 1."""
    from scipy.ndimage import gaussian_filter1d
    from scipy.signal import find_peaks

    sec = np.asarray(sections, dtype=int)
    lab = np.asarray(lab, dtype=int)
    all_ids, all_counts = np.unique(sec, return_counts=True)
    norm = dict(zip(all_ids.tolist(), all_counts.tolist()))
    out = []
    for code in (0, 1):
        ids, counts = np.unique(sec[lab == code], return_counts=True)
        ap = counts.astype(float).copy()
        ap[ap < min_val_threshold] = 0
        nonzero_ok = int(np.sum(ap > 0)) > min_nonzero_sections
        consec_ok = any(ap[i] != 0 and ap[i + 1] != 0 for i in range(len(ap) - 1))
        normed = counts / np.array([norm[i] for i in ids.tolist()], dtype=float) if ids.size else np.zeros(0)
        smoothed = gaussian_filter1d(np.pad(normed, 1), sigma=gaussian_sigma) if normed.size else np.zeros(3)
        peaks, props = find_peaks(smoothed, height=0)
        if len(peaks) > 1:
            top2 = np.sort(props["peak_heights"])[-2:]
            ratio = float(top2[1] / top2[0]) if top2[0] > 0 else float(default_peak_ratio)
        else:
            ratio = float(default_peak_ratio)
        out.append((bool(nonzero_ok and consec_ok), int(len(peaks)), ratio))
    return out


def _rank_columns_impl(Y):
    """Rank every column of ``Y`` (float64) with average ties; returns ``(ranks, tie_terms, has_nan)``."""
    N, F = Y.shape
    ranks = np.empty((N, F), dtype=np.float64)
    tie_terms = np.zeros(F, dtype=np.float64)
    has_nan = np.zeros(F, dtype=np.bool_)
    col = np.empty(N, dtype=np.float64)
    for j in range(F):
        nan_found = False
        for i in range(N):
            v = Y[i, j]
            if math.isnan(v):
                nan_found = True
                break
            col[i] = v
        if nan_found:
            has_nan[j] = True
            for i in range(N):
                ranks[i, j] = np.nan
            continue
        order = np.argsort(col)
        tie_term = 0.0
        i = 0
        while i < N:
            v0 = col[order[i]]
            k = i + 1
            while k < N and col[order[k]] == v0:
                k += 1
            t = k - i
            avg_rank = 0.5 * (i + k + 1)
            if t > 1:
                tf = float(t)
                tie_term += tf * (tf * tf - 1.0)
            for m in range(i, k):
                ranks[order[m], j] = avg_rank
            i = k
        tie_terms[j] = tie_term
    return ranks, tie_terms, has_nan


def _precompute_node_ranks(L_node: np.ndarray):
    """Rank every lipid column of a node ONCE in float64 for reuse across split candidates."""
    Y = np.ascontiguousarray(L_node, dtype=np.float64)
    if "rank_columns" not in _NUMBA_CACHE:
        njit = _get_njit()
        _NUMBA_CACHE["rank_columns"] = (
            njit(cache=True)(_rank_columns_impl) if njit is not None else None
        )
    fn = _NUMBA_CACHE["rank_columns"]
    if fn is not None:
        return fn(Y)
    from scipy.stats import rankdata

    N, F = Y.shape
    ranks = np.empty((N, F), dtype=np.float64)
    tie_terms = np.zeros(F, dtype=np.float64)
    has_nan = np.isnan(Y).any(axis=0)
    for j in range(F):
        if has_nan[j]:
            ranks[:, j] = np.nan
            continue
        col = Y[:, j]
        ranks[:, j] = rankdata(col, method="average")
        _, cnts = np.unique(col, return_counts=True)
        ties = cnts[cnts > 1].astype(np.float64)
        if ties.size:
            tie_terms[j] = float(np.sum(ties * (ties * ties - 1.0)))
    return ranks, tie_terms, has_nan


def differential_lipids(L01, lab, *, min_fc: float = 0.2, pthr: float = 0.05,
                        precomputed_ranks=None):
    """Lipids that differ between the two children of a split: two-sided Mann–Whitney U per
    lipid, Benjamini–Hochberg across lipids, ``|log2(mean_1 / mean_0)| > min_fc`` and
    ``q < pthr``. Returns ``(count, promoted lipid indices, signed standardized effect with
    positive = higher in child 0)``."""
    L01 = np.asarray(L01, dtype=float)
    lab = np.asarray(lab, dtype=int)
    mask0 = lab == 0
    mask1 = lab == 1
    a, b = L01[mask0], L01[mask1]
    F = L01.shape[1]
    if a.shape[0] < 2 or b.shape[0] < 2:
        return 0, np.zeros(0, dtype=int), np.zeros(F)
    ma, mb = a.mean(0), b.mean(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        lfc = np.where((ma > 0) & (mb > 0), np.abs(np.log2(mb / ma)), np.nan)
    from .spatial import _bh_fdr, _mwu_from_rank_sums, _auc_mwu
    if precomputed_ranks is not None:
        ranks, tie_terms, has_nan = precomputed_ranks
        na, nb = a.shape[0], b.shape[0]
        rank_sum_b = ranks[mask1].sum(axis=0)
        _, p = _mwu_from_rank_sums(
            rank_sum_b, tie_terms, has_nan, na, nb,
            XA=a if min(na, nb) <= 8 else None,
            XB=b if min(na, nb) <= 8 else None,
        )
        # Preserve NaN p-value semantics for all-NaN / NaN-containing columns
        p = np.where(has_nan, np.nan, p)
    else:
        _, p = _auc_mwu(a, b)
        p = np.where(np.isnan(a).any(axis=0) | np.isnan(b).any(axis=0), np.nan, p)
    p = np.asarray(p, dtype=float)
    q = np.full(F, np.nan)
    fin = np.isfinite(p)
    if fin.any():
        q[fin] = _bh_fdr(p[fin])
    promoted = np.flatnonzero((lfc > min_fc) & (q < pthr))
    sd = np.sqrt((a.var(0) + b.var(0)) / 2.0)
    eff = (ma - mb) / np.where(sd > 1e-12, sd, 1.0)
    return int(promoted.size), promoted, eff


def unit_split(sections, n: int, random_state: int = 0):
    """EUCLID's train / validation / test split. With three or more sections, whole sections:
    with five or more, validation = every fifth section offset by two and test = every fifth
    offset by one (each dropping the last), else the first section validates and the second
    tests; the rest train. Below three sections, a random 60/20/20 split of the pixels.
    Returns three boolean masks over the ``n`` rows and the kind (``"sections"`` / ``"pixels"``)."""
    sec = _section_ids(sections, n)
    uniq = np.unique(sec[sec >= 0])
    tr, va, te = (np.zeros(n, dtype=bool) for _ in range(3))
    if uniq.size >= 3:
        pos = np.arange(uniq.size)
        if uniq.size >= 5:
            valp = (pos[::5] + 2)[:-1]
            testp = (pos[::5] + 1)[:-1]
        else:
            valp, testp = np.array([0]), np.array([1])
        valp = valp[valp < uniq.size]
        testp = testp[testp < uniq.size]
        if valp.size == 0:
            valp = np.array([0])
        if testp.size == 0:
            testp = np.array([p for p in pos if p not in set(valp.tolist())][:1])
        trainp = np.setdiff1d(np.setdiff1d(pos, testp), valp)
        if trainp.size == 0:
            if valp.size > testp.size:
                trainp, valp = valp[-1:], valp[:-1]
            else:
                trainp, testp = testp[-1:], testp[:-1]
        va = np.isin(sec, uniq[valp])
        te = np.isin(sec, uniq[testp])
        tr = ~(va | te)
        return tr, va, te, "sections"
    order = np.random.default_rng(random_state).permutation(n)
    n_tr, n_va = int(0.6 * n), int(0.2 * n)
    tr[order[:n_tr]] = True
    va[order[n_tr:n_tr + n_va]] = True
    te[order[n_tr + n_va:]] = True
    return tr, va, te, "pixels"


def _undersample(X, y, random_state: int = 42):
    """Randomly drop majority-class rows to the minority count (imblearn's RandomUnderSampler)."""
    rng = np.random.default_rng(random_state)
    cls, counts = np.unique(y, return_counts=True)
    if cls.size < 2:
        return X, y
    m = counts.min()
    keep = np.concatenate([rng.choice(np.flatnonzero(y == c), size=m, replace=False) for c in cls])
    keep.sort()
    return X[keep], y[keep]


def _classifier(Xtr, ytr, Xva, yva, random_state: int = 42):
    """EUCLID's split classifier: XGBoost (1000 trees, depth 8, learning rate 0.02, row and
    column subsampling 0.8, gamma 0.5, early stopping after 7 rounds on the validation
    sections) when ``xgboost`` is installed; otherwise scikit-learn's histogram gradient
    boosting with the same depth, learning rate and patience. Returns ``(model, backend)``."""
    try:
        import xgboost as xgb
    except ImportError:
        xgb = None
    if xgb is not None:
        kw = dict(n_estimators=1000, max_depth=8, learning_rate=0.02, subsample=0.8,
                  colsample_bytree=0.8, gamma=0.5, random_state=random_state, n_jobs=6)
        has_val = Xva is not None and len(Xva) > 0 and np.unique(yva).size > 0
        try:
            clf = xgb.XGBClassifier(early_stopping_rounds=7 if has_val else None, **kw)
            clf.fit(Xtr, ytr, eval_set=[(Xva, yva)] if has_val else None, verbose=False)
        except TypeError:                                    # xgboost < 1.6: fit() takes it
            clf = xgb.XGBClassifier(**kw)
            if has_val:
                clf.fit(Xtr, ytr, eval_set=[(Xva, yva)], early_stopping_rounds=7, verbose=False)
            else:
                clf.fit(Xtr, ytr, verbose=False)
        return clf, "xgboost"
    from sklearn.ensemble import HistGradientBoostingClassifier

    kw = dict(max_iter=1000, learning_rate=0.02, max_depth=8, early_stopping=True,
              n_iter_no_change=7, validation_fraction=0.2, random_state=random_state)
    try:
        clf = HistGradientBoostingClassifier(max_features=0.8, **kw)
    except TypeError:                                        # scikit-learn < 1.4
        clf = HistGradientBoostingClassifier(**kw)
    if len(ytr) < 20:
        clf.set_params(early_stopping=False, max_iter=100)
    clf.fit(Xtr, ytr)
    return clf, "hist-gradient-boosting"


def _standardize(M):
    mu = M.mean(0)
    sd = M.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    return (M - mu) / sd, mu, sd


# --------------------------------------------------------------------------- #
# the tree
# --------------------------------------------------------------------------- #
@dataclass
class EuclidNodeModel:
    """What a split needs to be applied to new pixels (EUCLID's ``Node``): the local NMF, the
    factors used, their standardization and the classifier."""
    nmf: SeededNMF
    factors: np.ndarray
    mu: np.ndarray
    sd: np.ndarray
    classifier: object


@dataclass
class EuclidTree:
    """A learned EUCLID lipizone tree: the node list (``smile_msi.lipizones.LipizoneNode``),
    the per-split models keyed by node id, the global embedding transform, and the settings."""
    nodes: list
    models: dict
    penalty1: float
    penalty2: float
    backend: str = ""
    params: dict = field(default_factory=dict)

    def apply(self, X_approx, G_std) -> np.ndarray:
        """Leaf node id for every row of a new ``X_approx`` (the harmonized, reconstructed
        lipid matrix) with its standardized global embedding ``G_std`` —
        ``apply_euclid_clustering``."""
        X_approx = np.asarray(X_approx, dtype=float)
        G_std = np.asarray(G_std, dtype=float)
        n = X_approx.shape[0]
        leaf = np.zeros(n, dtype=int)
        stack = [(0, np.arange(n), G_std)]
        while stack:
            nid, rows, parent = stack.pop()
            leaf[rows] = nid
            nd = self.nodes[nid]
            model = self.models.get(nid)
            if nd.is_leaf or model is None or rows.size == 0:
                continue
            Fm = model.nmf.transform(np.clip(X_approx[rows], 0, None))
            S = (Fm[:, model.factors] - model.mu) / model.sd
            emb = np.hstack([S, parent / self.penalty1, G_std[rows] / self.penalty2])
            pred = np.asarray(model.classifier.predict(emb)).astype(int)
            for k, cid in enumerate(nd.children):
                sel = pred == k
                stack.append((cid, rows[sel], S[sel]))
        return leaf


def learn_tree(X_approx, L01, G_std, sections, *, rows=None, cols=None, edges=None,
               n_total=None, peaks=None, progress=None, progress_span=(10, 80),
               random_state: int = 0, **settings):
    """Grow EUCLID's lipizone tree (``learn_euclid_clustering``) over ``X_approx`` (pixels ×
    lipids, non-negative), with ``L01`` the percentile-scaled lipids for the differential test,
    ``G_std`` the standardized global embedding and ``sections`` the per-pixel section id.
    ``settings`` override :data:`DEFAULTS`. Returns ``(EuclidTree, leaf_of, detail)``."""
    from sklearn.cluster import KMeans

    from .lipizones import LipizoneNode, ST_DEPTH, ST_FLAT, ST_SMALL, ST_SPLIT, \
        ST_UNREPRODUCIBLE, ST_UNTESTABLE, _coherence

    cfg = {**DEFAULTS, **{k: v for k, v in settings.items() if k in DEFAULTS}}
    X_approx = np.asarray(X_approx, dtype=float)
    n = X_approx.shape[0]
    sec = _section_ids(sections, n)
    n_sections = int(np.unique(sec[sec >= 0]).size)
    use_continuity = n_sections > int(cfg["min_nonzero_sections"])
    use_coherence = (not use_continuity and float(cfg["min_coherence"]) > 0
                     and edges is not None and n_total is not None)
    tr, va, te, split_kind = unit_split(sec, n, random_state)
    peaks = list(peaks) if peaks is not None else list(range(X_approx.shape[1]))
    nodes = [LipizoneNode(id=0, parent=-1, depth=0, code="", size=n)]
    models = {}
    leaf_of = np.zeros(n, dtype=int)
    backend = {"name": ""}
    lo, hi = progress_span
    budget = max(1, 2 ** int(cfg["max_levels"]) - 1)
    done = {"k": 0}

    def tick():
        done["k"] += 1
        if progress is not None:
            try:
                progress(int(lo + (hi - lo) * min(1.0, done["k"] / budget)), 100)
            except Exception:                                # noqa: BLE001 — never break a run
                pass

    def dosplit(nid, rws, parent_emb):
        nd = nodes[nid]
        leaf_of[rws] = nid
        if rws.size < int(cfg["min_voxels"]):
            nd.status = ST_SMALL
            return
        if nd.depth >= int(cfg["max_levels"]):
            nd.status = ST_DEPTH
            return
        tick()
        Xn = X_approx[rws]
        try:
            loc = seeded_nmf(Xn, random_state=42)
        except Exception:                                    # noqa: BLE001 — degenerate node
            nd.status = ST_FLAT
            return
        Fm = loc.W
        keep = np.abs(Fm).mean(axis=0) > float(cfg["thr_signal"])
        if not keep.any():
            nd.status = ST_FLAT
            return
        orig = np.flatnonzero(keep)
        Fm = Fm[:, keep]
        order = rank_factors(Fm, sec[rws])
        top = Fm[:, order]
        ranked_idx = orig[order]
        combos = generate_combinations(top.shape[1], limit=int(cfg["combinations"]))
        Gn = G_std[rws] / float(cfg["penalty2"])
        L_node = L01[rws]
        node_ranks = None                                    # lazily ranked once per node
        accepted = None
        reason = ""
        K = int(min(int(cfg["K"]), max(5, rws.size // 2)))
        for comb in combos:
            S, mu, sd = _standardize(top[:, list(comb)])
            emb = np.hstack([S, parent_emb / float(cfg["penalty1"]), Gn])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")              # fewer distinct points than K
                klab = KMeans(n_clusters=K, random_state=KMEANS_SEED, n_init=1).fit_predict(emb)
            present = np.unique(klab)
            cent = np.vstack([Xn[klab == c].mean(0) for c in present])     # clusters × lipids
            cz, _, _ = _standardize(cent)
            C = cz.T                                                    # lipids × clusters
            row_ix, col_ix = backspin.spin(C, widlist=4)
            C = C[row_ix][:, col_ix]
            div = backspin.divide_to_2_and_resort(C, wid=5)
            if div is None:
                reason = "the centroids did not break into two blocks"
                continue
            Rc = np.triu(backspin._corr(C.T))
            avg = float(np.mean(Rc[Rc != 0])) if np.any(Rc != 0) else 0.0
            bs_ratio = max(float(div[7]), float(div[8])) / avg if avg else float("nan")
            gr2 = present[col_ix[div[4]]]
            lab = np.isin(klab, gr2).astype(int)                        # 0 = backSPIN block 1
            ok_cont = True
            kappa = float("nan")
            if use_coherence:
                kappa = _coherence(rws, lab, edges, n_total)
                ok_cont = bool(kappa >= float(cfg["min_coherence"]))
            if use_continuity:
                c0, c1 = continuity(sec[rws], lab, min_val_threshold=int(cfg["min_val_threshold"]),
                                    min_nonzero_sections=int(cfg["min_nonzero_sections"]),
                                    gaussian_sigma=float(cfg["gaussian_sigma"]),
                                    default_peak_ratio=float(cfg["default_peak_ratio"]))
                ok_cont = all(e and (npk < int(cfg["peak_count_threshold"])
                                     or ratio > float(cfg["peak_ratio_threshold"]))
                              for e, npk, ratio in (c0, c1))
            if not ok_cont:
                reason = ("not spatially coherent (kappa %.2f)" % kappa if use_coherence
                          else "not continuous across sections")
                continue
            if node_ranks is None:
                node_ranks = _precompute_node_ranks(L_node)
            n_diff, promoted, eff = differential_lipids(L_node, lab, min_fc=float(cfg["min_fc"]),
                                                        pthr=float(cfg["pthr"]),
                                                        precomputed_ranks=node_ranks)
            counts = np.bincount(lab, minlength=2)
            ok_size = (counts[1] > int(cfg["min_voxels"])) or (counts[0] > int(cfg["min_voxels"]))
            ok_diff = n_diff > int(cfg["min_diff_lipids"])
            if ok_size and ok_diff:
                accepted = (comb, S, mu, sd, emb, lab, bs_ratio, n_diff, promoted, eff)
                break
            reason = f"only {n_diff} differential lipids" if not ok_diff else "both halves too small"
        if accepted is None:
            nd.status = ST_NO_CUT
            nd.detail = reason
            return
        comb, S, mu, sd, emb, lab, bs_ratio, n_diff, promoted, eff = accepted
        nd.n_diff = int(n_diff)
        nd.separation = bs_ratio          # backSPIN: best block correlation / overall correlation
        trn, val, tst = tr[rws], va[rws], te[rws]
        if not tst.any() or not trn.any():
            nd.status = ST_UNTESTABLE
            return
        Xtr, ytr = _undersample(emb[trn], lab[trn], 42)
        if np.unique(ytr).size < 2:
            nd.status = ST_UNTESTABLE
            return
        clf, backend["name"] = _classifier(Xtr, ytr, emb[val], lab[val], 42)
        acc = float(np.mean(np.asarray(clf.predict(emb[tst])).astype(int) == lab[tst]))
        nd.reproducibility = acc
        if acc < float(cfg["acc_thr"]):
            nd.status = ST_UNREPRODUCIBLE
            return
        pred = np.asarray(clf.predict(emb)).astype(int)
        if np.unique(pred).size < 2:
            nd.status = ST_UNREPRODUCIBLE
            return
        if edges is not None and n_total is not None:
            nd.coherence = _coherence(rws, pred, edges, n_total)
        up = [j for j in promoted[np.argsort(-eff[promoted])] if eff[j] > 0][:4]
        down = [j for j in promoted[np.argsort(eff[promoted])] if eff[j] < 0][:4]
        nd.drivers = [(float(peaks[j]), float(eff[j])) for j in up + down]
        models[nid] = EuclidNodeModel(nmf=loc, factors=ranked_idx[list(comb)], mu=mu, sd=sd,
                                      classifier=clf)
        kids = []
        for k in (0, 1):
            cid = len(nodes)
            sub = rws[pred == k]
            nodes.append(LipizoneNode(id=cid, parent=nid, depth=nd.depth + 1,
                                      code=nd.code + str(k), size=int(sub.size)))
            kids.append((cid, sub, S[pred == k]))
        nd.children = tuple(c for c, _, _ in kids)
        nd.status = ST_SPLIT
        for cid, sub, s in kids:
            dosplit(cid, sub, s)

    import sys
    old = sys.getrecursionlimit()
    sys.setrecursionlimit(max(old, 200 + 4 * int(cfg["max_levels"])))
    try:
        dosplit(0, np.arange(n), np.asarray(G_std, dtype=float))
    finally:
        sys.setrecursionlimit(old)
    tree = EuclidTree(nodes=nodes, models=models, penalty1=float(cfg["penalty1"]),
                      penalty2=float(cfg["penalty2"]), backend=backend["name"], params=dict(cfg))
    detail = {"split_kind": split_kind, "n_sections": n_sections,
              "continuity": "applied" if use_continuity else
              f"skipped ({n_sections} section{'s' if n_sections != 1 else ''}; needs more than "
              f"{int(cfg['min_nonzero_sections'])})",
              "spatial_gate": (f"coherence (kappa) >= {float(cfg['min_coherence']):g} in place of "
                               "continuity" if use_coherence else
                               "continuity across sections" if use_continuity else "none"),
              "classifier": backend["name"] or "none (no split reached the classifier)"}
    return tree, leaf_of, detail


# --------------------------------------------------------------------------- #
# colours (assign_cluster_colors)
# --------------------------------------------------------------------------- #
def atlas_colors(nodes, leaf_of, X_raw) -> np.ndarray:
    """EUCLID's lipizone colours as ``(n_nodes, 3)`` RGB in 0..1.

    Leaves are grouped into *classes* by their ancestor at level 3 (EUCLID's ``class`` = the
    first three level digits); classes are taken in id order, each with its own colormap
    (RdYlBu, terrain, PiYG, cividis, plasma, PuRd, inferno, PuOr). Within a class the leaves
    are chained by nearest neighbour starting from the closest pair of mean profiles (pixels
    standardized across lipids first); the normalized cumulative chain distance picks the
    colour, and every other leaf gets 70 % more saturation. Inner nodes get the size-weighted
    mean colour of their leaves."""
    import matplotlib
    from scipy.spatial.distance import pdist, squareform

    X = np.asarray(X_raw, dtype=float)
    Xs = (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-8)
    N = len(nodes)
    rgb = np.zeros((N, 3))
    leaves = [nd for nd in nodes if nd.is_leaf]

    def class_of(nd):
        k = nd.id
        while nodes[k].depth > CLASS_LEVELS:
            k = nodes[k].parent
        return nodes[k].code

    groups = {}
    for nd in leaves:
        groups.setdefault(class_of(nd), []).append(nd.id)
    try:
        get_cmap = matplotlib.colormaps.__getitem__
    except AttributeError:                                   # matplotlib < 3.5
        import matplotlib.cm as cm
        get_cmap = cm.get_cmap
    for ci, (cls, ids) in enumerate(sorted(groups.items())):
        cmap = get_cmap(ATLAS_CMAPS[ci % len(ATLAS_CMAPS)])
        if len(ids) == 1:
            rgb[ids[0]] = np.asarray(cmap(0.5))[:3]
            continue
        cents = np.vstack([Xs[leaf_of == i].mean(0) if np.any(leaf_of == i) else np.zeros(X.shape[1])
                           for i in ids])
        D = squareform(pdist(cents, metric="euclidean"))
        np.fill_diagonal(D, np.inf)
        a, b = np.unravel_index(int(np.argmin(D)), D.shape)
        order, dists = [a, b], [0.0, float(D[a, b])]
        while len(order) < len(ids):
            last = order[-1]
            rem = [j for j in range(len(ids)) if j not in order]
            nxt = rem[int(np.argmin(D[last, rem]))]
            order.append(nxt)
            dists.append(float(D[last, nxt]))
        cum = np.cumsum(dists)
        vals = cum / cum[-1] if cum[-1] > 0 else np.linspace(0, 1, len(cum))
        for pos, (j, v) in enumerate(zip(order, vals)):
            col = np.asarray(cmap(float(v)))[:3]
            if (pos + 1) % 2 != 0:
                h, s, vv = matplotlib.colors.rgb_to_hsv(col)
                col = matplotlib.colors.hsv_to_rgb((h, min(1.0, s + 0.7 * s), vv))
            rgb[ids[j]] = col
    sizes = np.bincount(leaf_of, minlength=N).astype(float)
    acc = rgb * sizes[:, None]
    tot = sizes.copy()
    for nd in sorted(nodes, key=lambda t: -t.depth):
        if nd.parent >= 0:
            acc[nd.parent] += acc[nd.id]
            tot[nd.parent] += tot[nd.id]
    inner = [nd.id for nd in nodes if not nd.is_leaf]
    rgb[inner] = acc[inner] / np.maximum(tot[inner], 1.0)[:, None]
    return np.clip(rgb, 0.0, 1.0)


# --------------------------------------------------------------------------- #
# embedding for the inset (EUCLID's tsne)
# --------------------------------------------------------------------------- #
def tsne(G_std, pos, *, perplexity: float = 30.0, random_state: int = 42) -> np.ndarray:
    """2-D t-SNE of the standardized (harmonized) NMF embedding at rows ``pos``, initialised
    from the first two factors as EUCLID does. openTSNE with EUCLID's two-stage schedule
    (500 iterations at exaggeration 1.2, then 100 at 2.5) when it is installed; otherwise
    scikit-learn's t-SNE from the same initialisation."""
    Xe = np.asarray(G_std, dtype=float)[pos]
    n = Xe.shape[0]
    init = Xe[:, :2] if Xe.shape[1] >= 2 else np.c_[Xe[:, :1], np.zeros(n)]
    init = np.ascontiguousarray(init, dtype=float)
    perp = float(min(perplexity, max(2.0, (n - 1) / 3.0)))
    try:
        from openTSNE import TSNEEmbedding, affinity
        aff = affinity.PerplexityBasedNN(Xe, perplexity=perp, metric="euclidean",
                                         random_state=random_state, verbose=False)
        emb = TSNEEmbedding(init, aff, negative_gradient_method="fft", verbose=False)
        emb = emb.optimize(n_iter=500, exaggeration=1.2)
        return np.asarray(emb.optimize(n_iter=100, exaggeration=2.5), dtype=float)
    except ImportError:
        pass
    from sklearn.manifold import TSNE
    init = init / (init.std(0, keepdims=True) + 1e-12) * 1e-2
    kw = dict(n_components=2, perplexity=perp, init=init, random_state=random_state,
              early_exaggeration=1.2)
    try:
        return np.asarray(TSNE(max_iter=600, **kw).fit_transform(Xe), dtype=float)
    except TypeError:                                        # scikit-learn < 1.5
        return np.asarray(TSNE(n_iter=600, **kw).fit_transform(Xe), dtype=float)


# --------------------------------------------------------------------------- #
# the whole pipeline over a prepared matrix
# --------------------------------------------------------------------------- #
@dataclass
class EuclidRun:
    """Everything one EUCLID run produces before it is split into per-section results."""
    tree: EuclidTree
    leaf_of: np.ndarray
    X_approx: np.ndarray
    G_std: np.ndarray
    L01: np.ndarray
    colors: np.ndarray
    features: np.ndarray
    detail: dict
    global_nmf: SeededNMF
    harmonized: bool


def percentile_scale(X, lo: float = 0.02, hi: float = 0.98) -> np.ndarray:
    """Per-lipid min–max scaling between the ``lo`` and ``hi`` quantiles, clipped to [0, 1]
    (EUCLID's scaling of the lipids for the differential test)."""
    X = np.asarray(X, dtype=float)
    p_lo = np.quantile(X, lo, axis=0)
    p_hi = np.quantile(X, hi, axis=0)
    rng = np.where(p_hi - p_lo > 0, p_hi - p_lo, 1.0)
    return np.clip((X - p_lo) / rng, 0.0, 1.0)


def run(X_raw, sections, *, rows, cols, edges=None, peaks=None, learn_mask=None,
        feature_selection: bool = False, harmony: bool = True, random_state: int = 0,
        progress=None, **settings) -> EuclidRun:
    """EUCLID's lipizone pipeline over the ``(pixels, lipids)`` native-scale matrix ``X_raw``.

    ``sections`` gives each pixel's section (batch) id. ``learn_mask`` (optional) restricts the
    seeded NMF and the tree to those pixels — EUCLID's case/control flow, which learns on the
    control condition and transfers the tree to every pixel; the others are assigned with
    :meth:`EuclidTree.apply`. ``feature_selection`` runs :func:`select_features` first."""
    X_raw = np.clip(np.nan_to_num(np.asarray(X_raw, dtype=float)), 0, None)
    n, F = X_raw.shape
    sec = _section_ids(sections, n)
    learn = np.ones(n, dtype=bool) if learn_mask is None else np.asarray(learn_mask, dtype=bool)
    if learn.sum() < 4:
        raise ValueError("too few pixels to learn lipizones from")
    feats = np.ones(F, dtype=bool)
    if feature_selection and F >= 4:
        li = np.flatnonzero(learn)
        feats = select_features(X_raw[li], np.asarray(rows)[li], np.asarray(cols)[li], sec[li])
    Xf = X_raw[:, feats]
    peaks_f = [p for p, k in zip(peaks if peaks is not None else range(F), feats) if k]
    _prog(progress, 3)
    gl = seeded_nmf(Xf[learn], random_state=42, global_offset=True)
    Z = gl.transform(Xf)
    _prog(progress, 7)
    n_batches = int(np.unique(sec[sec >= 0]).size)
    harmonized = bool(harmony and n_batches >= 2)
    Zh = harmonize(Z, sec, max_iter=20, random_state=random_state) if harmonized else Z
    recon = Zh @ gl.H
    X_approx = recon - float(recon.min()) + 1e-7
    G_std, _, _ = _standardize(Zh)
    L01 = percentile_scale(Xf)
    _prog(progress, 10)
    li = np.flatnonzero(learn)
    edges_l = None
    if edges is not None:
        where = np.full(n, -1, dtype=np.int64)
        where[li] = np.arange(li.size)
        ei, ej = (np.asarray(e, dtype=np.int64) for e in edges)
        keep = (where[ei] >= 0) & (where[ej] >= 0)
        edges_l = (where[ei[keep]].astype(int), where[ej[keep]].astype(int))
    tree, leaf_l, detail = learn_tree(X_approx[li], L01[li], G_std[li], sec[li], edges=edges_l,
                                      n_total=li.size, peaks=peaks_f, progress=progress,
                                      progress_span=(10, 80), random_state=random_state, **settings)
    if learn_mask is None:
        leaf_of = leaf_l
    else:
        leaf_of = tree.apply(X_approx, G_std)
        leaf_of[li] = leaf_l                                  # the learned pixels keep their labels
    sizes = np.bincount(leaf_of, minlength=len(tree.nodes))
    for nd in sorted(tree.nodes, key=lambda t: -t.depth):
        nd.size = int(sizes[nd.id]) if nd.is_leaf else nd.size
    for nd in sorted(tree.nodes, key=lambda t: -t.depth):
        if not nd.is_leaf:
            nd.size = int(sum(tree.nodes[c].size for c in nd.children))
    colors = atlas_colors(tree.nodes, leaf_of, Xf)
    detail.update(harmony="applied" if harmonized else
                  ("off" if not harmony else f"skipped ({n_batches} section)"),
                  n_features=int(Xf.shape[1]), n_factors=int(gl.n_factors),
                  gamma=round(float(gl.gamma), 4),
                  community_detection="leiden" if _has_leiden() else "louvain",
                  learned_on=int(learn.sum()))
    return EuclidRun(tree=tree, leaf_of=leaf_of, X_approx=X_approx, G_std=G_std, L01=L01,
                     colors=colors, features=feats, detail=detail, global_nmf=gl,
                     harmonized=harmonized)


def _has_leiden() -> bool:
    try:
        import igraph  # noqa: F401
        import leidenalg  # noqa: F401
        return True
    except ImportError:
        return False


def _prog(progress, pct):
    if progress is not None:
        try:
            progress(int(max(0, min(100, pct))), 100)
        except Exception:                                    # noqa: BLE001 — never break a run
            pass
