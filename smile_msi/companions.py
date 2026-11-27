"""Companion-ion co-localization: the spatial evidence that the other ions of one
molecule share its image.

A real lipid ion is rarely alone in an MS1 peak list. The same molecule also flies as its
sibling adducts ([M-H]- next to [M+Cl]-, [M+H]+ next to [M+Na]+) and as in-source
neutral-loss fragments (water loss). Those companion ions come from the same pixels, so
their ion images correlate with the candidate's image. A coincidental mass match has no
companions, or companions whose images do not correlate.

Spatial similarity networking (Sharma et al. 2026, Angew. Chem.,
doi:10.1002/anie.202522119) applies this rule to MS/MS product-ion images. This module
applies it to MS1 companions. The m/z offsets are fixed by the adduct and loss chemistry
and never by the lipid, so :func:`annotate.estimate_fdr` applies the same offsets to
target and decoy candidates and the null stays honest.

In-source fragment flagging follows rMSIfragment (Baquer et al. 2023, J. Cheminform.,
doi:10.1186/s13321-023-00756-2): a peak one known neutral loss below a more intense peak
with the same image is a fragment, not an endogenous lipid. The class-specific losses are
the negative-mode MALDI in-source pathways that Garate et al. 2020 (J. Am. Soc. Mass
Spectrom. 31:517, doi:10.1021/jasms.9b00090) mapped per lipid class and rMSIfragment encodes.

Every class-specific loss equals the mass difference between two real lipid classes that
share their acyl chains (PS minus the serine residue is PA, HexCer minus hexose is Cer,
GD1 minus sialic acid is GM1). Such pairs co-localize for biological reasons, so a loss is
only looked up from a parent of the class that is documented to produce it. A loss with no
class restriction (water) is looked up from every candidate.
"""
from __future__ import annotations

import bisect
from typing import NamedTuple

import numpy as np

from .constants import DEFAULT_TOL_PPM
from .masses import ADDUCT_CHARGE, ADDUCTS, ELEMENTS, NEG_ADDUCTS, POS_ADDUCTS


def _mass(**atoms) -> float:
    return sum(ELEMENTS[el] * n for el, n in atoms.items())


class Loss(NamedTuple):
    """One in-source neutral loss: the neutral mass lost from the parent ion, the parent
    lipid classes that produce it (None = any class) and the parent ion adducts it is seen
    from (None = any singly-charged adduct)."""
    mass: float
    classes: frozenset | None = None
    adducts: frozenset | None = None


_H2O = _mass(H=2, O=1)
_HEXOSE = _mass(C=6, H=10, O=5)
_NEUAC = _mass(C=11, H=17, N=1, O=8)
_GANGLIOSIDES = frozenset({"GM3", "GM2", "GM1", "GD3", "GD1", "GT1"})

# Negative-mode MALDI in-source neutral losses, as the neutral mass lost from the parent
# ion. Each entry is a pathway from the Garate 2020 / rMSIfragment table; a loss that is
# not real only adds coincidental companions. Not included: PE headgroup losses (positive
# mode only in that table), sulfatide -OH / -2H2O and the generic -NH3 (the weakest rows of
# the table, one code line of evidence each) and the chain-dependent acyl losses.
NEUTRAL_LOSSES = {
    "-H2O": Loss(_H2O),
    # PS -> PA-like [M-H]- (serine residue C3H5NO2)
    "-serine": Loss(_mass(C=3, H=5, N=1, O=2), frozenset({"PS"})),
    # HexCer -> Cer (anhydrohexose)
    "-hexose": Loss(_HEXOSE, frozenset({"HexCer"})),
    # gangliosides lose one sialic acid residue: GD1 -> GM1, GM1 -> GA1, GM3 -> LacCer
    "-NeuAc": Loss(_NEUAC, _GANGLIOSIDES),
    # GM3 headgroup pieces: NeuAc + Hex -> HexCer, NeuAc + lactose -> Cer
    "-NeuAc-Hex": Loss(_NEUAC + _HEXOSE, frozenset({"GM3"})),
    "-NeuAc-Lac": Loss(_NEUAC + 2 * _HEXOSE, frozenset({"GM3"})),
    # PI in-source fragment at -C4H10O5 (part of the inositol headgroup)
    "-C4H10O5": Loss(_mass(C=4, H=10, O=5), frozenset({"PI"})),
    # demethylated PC [M-CH3]- -> PA-like [M-H]-, SM [M-CH3]- -> CerP-like [M-H]-: the
    # observed ions differ by the choline residue minus the methyl, C4H9N
    "-C4H9N": Loss(_mass(C=4, H=9, N=1), frozenset({"PC", "SM"}), frozenset({"[M-CH3]-"})),
}


def _base_class(lipid_class: str | None) -> str | None:
    """``"PC-O"`` and ``"PE-P"`` count as their diacyl class for the loss table."""
    if not lipid_class:
        return None
    return lipid_class.split("-")[0].split(" ")[-1]


def loss_applies(loss: Loss, lipid_class: str | None, adduct: str | None) -> bool:
    """Whether ``loss`` is looked up from a parent of ``lipid_class`` read as ``adduct``.
    A class-restricted loss needs a known parent class; an adduct-restricted loss needs
    the parent read as one of those adducts."""
    return ((loss.classes is None or _base_class(lipid_class) in loss.classes)
            and (loss.adducts is None or adduct in loss.adducts))

# A sibling-adduct offset that equals a homologous-series step is not evidence for the
# adduct: [M-H]- to [M-CH3]- is exactly one CH2, so that "companion" is the chain-length
# homolog, which shares the image for any lipid in a series. Such pairs are skipped.
_HOMOLOG_STEPS = (ELEMENTS["C"] + 2 * ELEMENTS["H"],)
_HOMOLOG_TOL = 0.002

# A companion whose image correlates at least this well with the candidate's image counts
# as co-localized (the same cut the isotope spatial score uses for MSI level 2).
COMPANION_MIN_R = 0.5
# A fragment must share its parent's image this closely before the peak is flagged.
FRAGMENT_MIN_R = 0.7


def companion_deltas(adduct: str, mode: str,
                     lipid_class: str | None = None) -> list[tuple[str, float]]:
    """m/z offsets from a singly-charged ion at ``adduct`` to its companions: the mode's
    other singly-charged adducts, then the neutral losses that apply to a parent of
    ``lipid_class`` (unknown class: only the unrestricted losses). Empty for
    multiply-charged ions (their companions sit at charge-divided offsets this module does
    not model)."""
    if ADDUCT_CHARGE.get(adduct, 1) != 1 or adduct not in ADDUCTS:
        return []
    siblings = NEG_ADDUCTS if mode == "negative" else POS_ADDUCTS
    out = [(b, ADDUCTS[b] - ADDUCTS[adduct])
           for b in siblings if b != adduct and ADDUCT_CHARGE[b] == 1]
    out += [(label, -loss.mass) for label, loss in NEUTRAL_LOSSES.items()
            if loss_applies(loss, lipid_class, adduct)]
    return [(label, d) for label, d in out
            if all(abs(abs(d) - step) > _HOMOLOG_TOL for step in _HOMOLOG_STEPS)]


def image_correlation(ds, mz_a: float, mz_b: float, tol_ppm: float = DEFAULT_TOL_PPM,
                      norm: str = "tic", cache: dict | None = None) -> float:
    """Pearson correlation of the ion images at ``mz_a`` and ``mz_b``. NaN when either
    image is flat or too short. ``cache`` memoizes per unordered pair."""
    lo, hi = sorted((round(float(mz_a), 4), round(float(mz_b), 4)))
    key = (lo, hi, round(float(tol_ppm), 3), norm)
    if cache is not None and key in cache:
        return cache[key]
    a = np.asarray(ds.ion_vector(float(mz_a), tol_ppm=tol_ppm, norm=norm), float)
    b = np.asarray(ds.ion_vector(float(mz_b), tol_ppm=tol_ppm, norm=norm), float)
    if a.size != b.size or a.size < 3 or a.std() == 0 or b.std() == 0:
        r = float("nan")
    else:
        r = float(np.corrcoef(a, b)[0, 1])
        if r != r:
            r = float("nan")
    if cache is not None:
        cache[key] = r
    return r


def _nearest_peak(sorted_mzs: np.ndarray, mz: float, ppm: float) -> float | None:
    """The observed peak closest to ``mz`` within ``ppm``, or None."""
    if sorted_mzs.size == 0:
        return None
    win = mz * ppm / 1e6
    lo = bisect.bisect_left(sorted_mzs, mz - win)
    hi = bisect.bisect_right(sorted_mzs, mz + win)
    if hi <= lo:
        return None
    seg = sorted_mzs[lo:hi]
    return float(seg[int(np.argmin(np.abs(seg - mz)))])


def companion_evidence(ds, mz: float, adduct: str, mode: str, peak_mzs_sorted,
                       match_ppm: float = 5.0, image_ppm: float = DEFAULT_TOL_PPM,
                       norm: str = "tic", cache: dict | None = None,
                       min_r: float = COMPANION_MIN_R, lipid_class: str | None = None) -> dict:
    """Which companions of the ion at observed ``mz`` (read as ``adduct`` of a lipid of
    ``lipid_class``) are present in the peak list, and how well each one's image
    correlates with the candidate's image.

    Returns ``{"found": [(label, companion_mz, r), ...], "r_max": float, "n_colocalized":
    int}``. ``r_max`` is NaN when no companion is present or no correlation is defined.
    With ``ds=None`` every r is NaN (presence only)."""
    sorted_mzs = np.asarray(peak_mzs_sorted, float)
    found = []
    for label, delta in companion_deltas(adduct, mode, lipid_class):
        target = float(mz) + delta
        if target <= 0:
            continue
        pm = _nearest_peak(sorted_mzs, target, match_ppm)
        if pm is None or abs(pm - mz) < 1e-6:
            continue
        r = (image_correlation(ds, mz, pm, image_ppm, norm, cache)
             if ds is not None else float("nan"))
        found.append((label, pm, r))
    rs = [r for _, _, r in found if r == r]
    return {"found": found,
            "r_max": max(rs) if rs else float("nan"),
            "n_colocalized": int(sum(1 for r in rs if r >= min_r))}


def flag_in_source_fragments(ds, peaks, tol_ppm: float = 20.0,
                             image_ppm: float = DEFAULT_TOL_PPM, norm: str = "tic",
                             min_r: float = FRAGMENT_MIN_R, cache: dict | None = None,
                             parents: dict | None = None) -> dict[float, str]:
    """``{fragment_mz: "<loss> fragment of <parent m/z>"}`` for peaks that sit one neutral
    loss below a strictly more intense peak whose image correlates (r >= ``min_r``).

    ``parents`` maps ``round(mz, 4)`` of each annotated peak to ``(lipid_class, adduct)``.
    A class-restricted loss is applied only from a parent annotated as a class (and
    adduct) that produces it: a PE peak one CO2 above a PS-like mass is not a serine-loss
    parent, and an unannotated peak is not one either (measured: the unannotated rule
    flagged the two main nerve sulfatides as choline-loss fragments of unknown peaks).
    Without ``parents`` only unrestricted losses apply.

    Needs intensities (dicts with ``mz``/``intensity``); bare m/z floats are never
    flagged, the same contract as :func:`isotopes.deisotope`."""
    items = [(float(p["mz"]), float(p.get("intensity", float("nan"))))
             for p in peaks if isinstance(p, dict)]
    if not items or ds is None:
        return {}
    parents = parents or {}
    mzs = np.array([m for m, _ in items])
    ints = np.array([v for _, v in items])
    order = np.argsort(mzs)
    sorted_mzs, sorted_ints = mzs[order], ints[order]

    def parent_ok(loss, parent_mz):
        if loss.classes is None and loss.adducts is None:
            return True
        who = parents.get(round(float(parent_mz), 4))
        return who is not None and loss_applies(loss, who[0], who[1])

    out = {}
    for m, v in items:
        if v != v:
            continue
        win = m * tol_ppm / 1e6
        for label, loss in NEUTRAL_LOSSES.items():
            parent = m + loss.mass
            lo = bisect.bisect_left(sorted_mzs, parent - win)
            hi = bisect.bisect_right(sorted_mzs, parent + win)
            cands = [k for k in range(lo, hi)
                     if sorted_ints[k] > v and parent_ok(loss, sorted_mzs[k])]
            if not cands:
                continue
            k = max(cands, key=lambda k: sorted_ints[k])
            r = image_correlation(ds, m, sorted_mzs[k], image_ppm, norm, cache)
            if r == r and r >= min_r:
                out[m] = f"{label} fragment of {sorted_mzs[k]:.4f}"
                break
    return out
