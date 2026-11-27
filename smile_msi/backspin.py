"""SPIN sorting and the backSPIN two-way split, as used by EUCLID's lipizone clustering.

Ported (NumPy namespace, no behavioural change except where noted) from ``backSPIN.py`` as
shipped in EUCLID (https://github.com/lamanno-epfl/EUCLID, ``src/euclid_msi/backSPIN.py``).
Only the pieces EUCLID's lipizone step calls are kept: :func:`spin` and
:func:`divide_to_2_and_resort` with their helpers. The original notice follows.

    Copyright (c) 2015, Amit Zeisel, Gioele La Manno and Sten Linnarsson
    All rights reserved.

    Redistribution and use in source and binary forms, with or without
    modification, are permitted provided that the following conditions are met:

    * Redistributions of source code must retain the above copyright notice, this
      list of conditions and the following disclaimer.

    * Redistributions in binary form must reproduce the above copyright notice,
      this list of conditions and the following disclaimer in the documentation
      and/or other materials provided with the distribution.

    THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
    AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
    IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
    DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
    FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
    DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
    SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
    CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
    OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
    OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

The BackSPIN biclustering algorithm was developed by Amit Zeisel and is described in
Zeisel et al., "Cell types in the mouse cortex and hippocampus revealed by single-cell
RNA-seq", Science 347:1138 (2015), doi:10.1126/science.aaa1934.

Changes from the original: ``spin(axis="both")`` with an explicit list of widths uses that
list for both axes (the original left the per-axis lists undefined and raised), and
:func:`divide_to_2_and_resort` returns ``None`` rather than ``False`` when the matrix is not
worth splitting. Constant rows/columns give NaN correlations; they are treated as
uncorrelated (0) so a degenerate centroid cannot poison the sort.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np


def _corr(a: np.ndarray) -> np.ndarray:
    """Row-wise Pearson correlation with NaN (constant rows) replaced by 0."""
    with np.errstate(invalid="ignore", divide="ignore"):
        c = np.corrcoef(a)
    c = np.atleast_2d(c)
    return np.nan_to_num(c, nan=0.0)


def calc_loccenter(x: np.ndarray, lin_log_flag: int) -> np.ndarray:
    """Centre of mass of each row along the columns (``lin_log_flag`` 1 = linear weights,
    otherwise ``2**x`` weights), after subtracting the row minimum."""
    x = np.asarray(x, dtype=float)
    M, N = x.shape
    if N == 1 and M > 1:
        x = x.T
    M, N = x.shape
    loc_center = np.zeros(M)
    x = x - x.min(1)[:, None]
    for i in range(M):
        ind = np.where(x[i, :] > 0)[0]
        if len(ind) != 0:
            if lin_log_flag == 1:
                w = x[i, ind] / np.sum(x[i, ind], 0)
            else:
                w = (2 ** x[i, ind]) / np.sum(2 ** x[i, ind], 0)
            loc_center[i] = np.sum(w * ind, 0)
    return loc_center


@lru_cache(maxsize=256)
def _calc_weights_matrix(mat_size: int, wid) -> np.ndarray:
    """The SPIN neighbourhood weights; a pure function of (size, width), so it is cached (the
    same few sizes recur tens of thousands of times in one lipizone run). Read-only."""
    w = _weights_uncached(mat_size, wid)
    w.flags.writeable = False
    return w


def _weights_uncached(mat_size: int, wid) -> np.ndarray:
    sqd = (np.arange(1, mat_size + 1)[None, :] - np.arange(1, mat_size + 1)[:, None]) ** 2
    norm_sqd = sqd / wid
    weights_mat = np.exp(-norm_sqd / mat_size)
    weights_mat -= 1e-6
    weights_mat[weights_mat < 0] = 0
    weights_mat /= np.sum(weights_mat, 0)[None, :]
    weights_mat /= np.sum(weights_mat, 1)[:, None]
    return (weights_mat + weights_mat.T) / 2.0


def _sort_neighbourhood(dist_matrix: np.ndarray, wid) -> np.ndarray:
    assert wid > 0, "Parameter wid < 0 is not allowed"
    mat_size = dist_matrix.shape[0]
    weights_mat = _calc_weights_matrix(mat_size, wid)
    mismatch_score = dist_matrix @ weights_mat
    energy, target_permutation = mismatch_score.min(1), mismatch_score.argmin(1)
    max_energy = max(float(np.max(energy)), 1e-300)
    sort_score = (target_permutation
                  - 0.1 * np.sign(mat_size / 2 - target_permutation) * energy / max_energy)
    return sort_score.argsort(0)[::-1]


def sort_mat_by_neighborhood(dist_matrix: np.ndarray, wid, times: int) -> np.ndarray:
    indexes = np.arange(dist_matrix.shape[0])
    for _ in range(times):
        tmpmat = dist_matrix[indexes, :][:, indexes]
        indexes = indexes[_sort_neighbourhood(tmpmat, wid)]
    return indexes


def _generate_widlist(data: np.ndarray, axis: int = 1, step: float = 0.6) -> list:
    max_wid = data.shape[axis] * 0.6
    new_wid = 1
    wid_list = []
    while new_wid < (1 + step) * max_wid:
        wid_list.append(new_wid)
        new_wid = int(np.ceil(new_wid + new_wid * step + 1))
    return wid_list[::-1]


def spin(dt: np.ndarray, widlist=(10, 1), iters: int = 30, axis="both"):
    """The original SPIN sort. ``widlist`` is a list of neighbourhood widths, or a float step
    from which the list is generated per axis. Returns the row order, the column order, or
    both (``axis`` 0 / 1 / ``"both"``)."""
    dt = np.asarray(dt, dtype=float)
    IXc = np.arange(dt.shape[1])
    IXr = np.arange(dt.shape[0])
    assert axis in ("both", 0, 1), "axis must be 0, 1 or 'both'"
    explicit = isinstance(widlist, (list, tuple))
    if axis == "both":
        CCc = 1 - _corr(dt.T)
        CCr = 1 - _corr(dt)
        widlist_r = list(widlist) if explicit else _generate_widlist(dt, axis=0, step=widlist)
        widlist_c = list(widlist) if explicit else _generate_widlist(dt, axis=1, step=widlist)
        for wid in widlist_r:
            INDr = sort_mat_by_neighborhood(CCr, wid, iters)
            CCr = CCr[INDr, :][:, INDr]
            IXr = IXr[INDr]
        for wid in widlist_c:
            INDc = sort_mat_by_neighborhood(CCc, wid, iters)
            CCc = CCc[:, INDc][INDc, :]
            IXc = IXc[INDc]
        return IXr, IXc
    if axis == 0:
        CCr = 1 - _corr(dt)
        wl = list(widlist) if explicit else _generate_widlist(dt, axis=0, step=widlist)
        for wid in wl:
            INDr = sort_mat_by_neighborhood(CCr, wid, iters)
            CCr = CCr[INDr, :][:, INDr]
            IXr = IXr[INDr]
        return IXr
    CCc = 1 - _corr(dt.T)
    wl = list(widlist) if explicit else _generate_widlist(dt, axis=1, step=widlist)
    for wid in wl:
        INDc = sort_mat_by_neighborhood(CCc, wid, iters)
        CCc = CCc[:, INDc][INDc, :]
        IXc = IXc[INDc]
    return IXc


def divide_to_2_and_resort(sorted_data: np.ndarray, wid, iters_spin: int = 8,
                           stop_const: float = 1.15, low_thrs: float = 0.2,
                           sort_genes: bool = True):
    """The core of backSPIN: cut the (SPIN-sorted) columns in two at the break point that
    maximises the mean within-block column correlation, then assign rows (genes; here lipids)
    to the two blocks and re-sort each half.

    Returns ``(sorted_data_resort, genes_resort, cells_resort, gr1, gr2, genesgr1, genesgr2,
    score1, score2)``, where ``gr1`` / ``gr2`` are **positions** of the input columns, or
    ``None`` when the better block's mean correlation is below ``stop_const`` times the
    overall mean (the matrix is not worth splitting)."""
    sorted_data = np.asarray(sorted_data, dtype=float)
    Rcells = _corr(sorted_data.T)
    N = Rcells.shape[0]
    if N < 5:
        return None
    score = np.zeros(N)
    tmp1 = tmp2 = 0.0
    for i in range(2, N - 2):
        if i == 2:
            tmp1 = np.sum(Rcells[:i, :i])
            tmp2 = np.sum(Rcells[i:, i:])
        else:
            tmp1 += np.sum(Rcells[i - 1, :i]) + np.sum(Rcells[:i - 1, i - 1])
            tmp2 -= np.sum(Rcells[i - 1:, i - 1]) + np.sum(Rcells[i - 1, i:])
        score[i] = (tmp1 + tmp2) / float(i ** 2 + (N - i) ** 2)
    breakp1 = int(np.argmax(score))

    def _mean_upper(m):
        t = np.triu(m)
        t = t[t != 0]
        return float(np.mean(t)) if t.size else 0.0

    score1 = _mean_upper(Rcells[:breakp1, :breakp1])
    score2 = _mean_upper(Rcells[breakp1:, breakp1:])
    avg_tot = _mean_upper(Rcells)
    if not (avg_tot != 0 and (max(score1, score2) / avg_tot) > stop_const):
        return None

    gr1 = np.arange(N)[:breakp1]
    gr2 = np.arange(N)[breakp1:]
    mean_gr1 = sorted_data[:, gr1].mean(1)
    mean_gr2 = sorted_data[:, gr2].mean(1)
    concat1 = np.c_[calc_loccenter(sorted_data[:, gr1], 2),
                    calc_loccenter(sorted_data[:, gr1][..., ::-1], 2)]
    concat2 = np.c_[calc_loccenter(sorted_data[:, gr2], 2),
                    calc_loccenter(sorted_data[:, gr2][..., ::-1], 2)]
    flip_flag1 = concat1.argmin(1)
    flip_flag2 = concat2.argmax(1)
    tmp = np.array(sorted_data)
    tmp[np.ix_(flip_flag1 == 1, gr1)] = sorted_data[np.ix_(flip_flag1 == 1, gr1)][..., ::-1]
    tmp[np.ix_(flip_flag2 == 1, gr2)] = sorted_data[np.ix_(flip_flag2 == 1, gr2)][..., ::-1]
    loc_center = calc_loccenter(tmp, 2)
    imax = np.zeros(loc_center.shape)
    imax[loc_center <= breakp1] = 1
    imax[loc_center > breakp1] = 2
    genesgr1 = np.where(imax == 1)[0]
    genesgr2 = np.where(imax == 2)[0]
    if genesgr1.size == 0:
        IN = int(np.argmax(mean_gr1))
        genesgr1 = np.array([IN])
        genesgr2 = np.setdiff1d(genesgr2, IN)
    elif genesgr2.size == 0:
        IN = int(np.argmax(mean_gr2))
        genesgr2 = np.array([IN])
        genesgr1 = np.setdiff1d(genesgr1, IN)

    def _resort(genes, cells):
        d = sorted_data[np.ix_(genes, cells)]
        d = d - d.mean(1)[:, None]
        if min(d.shape) > 1:
            if sort_genes:
                go, co = spin(d, widlist=wid, iters=iters_spin, axis="both")
            else:
                co = spin(d, widlist=wid, iters=iters_spin, axis=1)
                go = np.arange(d.shape[0])
        elif len(genes) == 1:
            go, co = np.array([0]), np.argsort(d[0, :])
        else:
            co, go = np.array([0]), np.argsort(d[:, 0])
        return np.asarray(go), np.asarray(co)

    go1, co1 = _resort(genesgr1, gr1)
    go2, co2 = _resort(genesgr2, gr2)
    genes_resort = np.r_[genesgr1[go1], genesgr2[go2]]
    cells_resort = np.r_[gr1[co1], gr2[co2]]
    n_g1 = len(genesgr1)
    sorted_resort = sorted_data[np.ix_(genes_resort, cells_resort)]
    return (sorted_resort, genes_resort, cells_resort, gr1, gr2,
            np.arange(n_g1), np.arange(n_g1, sorted_data.shape[0]), score1, score2)
