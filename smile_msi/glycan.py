"""N-glycan analysis structure: composition-level annotation, biosynthetic pathway
nesting, and enzyme-flux readouts for MALDI glycan imaging.

Two facts shape this module, and the rest of the design follows from them.

**1. Composition is the unit of analysis; structure is not recoverable from it.**
An imaging experiment measures an m/z, and an m/z resolves to a *monosaccharide count*
(Hex₅HexNAc₄NeuAc₂), never to a linkage or a branch position. Hex₅HexNAc₄NeuAc₂ is a dozen
different molecules — different antennae, different sialic-acid linkages, bisected or not.
Getting to structure needs MS/MS, exoglycosidase arrays or CCS, none of which the imaging
stage has. So this module does "subunit analysis" only in the sense that *is* available:
how many of each residue, and which biosynthetic class those counts are consistent with.
Every class label carries the alternatives the same composition could also be
(:attr:`Composition.alternatives`), and traits are stated as bounds where the composition
only bounds them (``antennae_max``, not ``antennae``).

**2. Glycan compositions sit on an ordered pathway; lipid species largely do not.**
N-glycan processing is sequential: Glc₃Man₉ → Man₉ → … → Man₅ (mannosidase I trimming), then
MGAT1 adds the first GlcNAc, mannosidase II trims two more mannoses, MGAT2 opens the second
antenna, then galactosylation, sialylation, fucosylation and terminal epitopes (HNK-1,
α-Gal) in fixed order. A ratio *along* a pathway edge therefore reads out the throughput of the
enzyme on that edge (Man₅/Man₉ is mannosidase-I flux), which is more informative than the
absolute pool of either species. :data:`PATHWAY` encodes those edges, :func:`flux_ratios`
computes product/substrate log-ratios along them, and :func:`trait_indices` gives the class
and trait fractions that summarise where a spectrum sits on the pathway (oligomannose
fraction = incomplete Golgi processing; sialylation / HNK-1 = altered terminal decoration).
Those two readouts separate the two mechanisms a tissue phenotype could come from.

Everything here is pure NumPy/pandas and mirrors :mod:`smile_msi.lipiddb` /
:mod:`smile_msi.match`: :func:`build_glycan_database` returns :class:`~smile_msi.lipiddb.Lipid`
records so the existing annotator, isotope scoring, FDR and class-level statistics work on
glycans unchanged (the composition's class is the record's ``lipid_class``).

Residue masses are the *residue* (anhydro) formulas; a free reducing end adds one water.
Verified: Man₅ (Hex₅HexNAc₂) = 1234.4333 Da, [M+Na]⁺ 1257.4225; Man₉ = 1882.6446 Da;
Hex₅HexNAc₄dHex₁NeuAc₂ = 2368.8409 Da (see tests/test_glycan.py).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from .lipiddb import Lipid
from .masses import formula_mass

# --------------------------------------------------------------------------- #
# Residues
# --------------------------------------------------------------------------- #

#: Residue (anhydro, i.e. minus one water) elemental formulas. Order fixes the canonical
#: composition string ("Hex5HexNAc4dHex1NeuAc2") and the column order everywhere.
RESIDUES: dict[str, dict[str, int]] = {
    "Hex":    {"C": 6, "H": 10, "N": 0, "O": 5},              # Man / Gal / Glc  162.0528
    "HexNAc": {"C": 8, "H": 13, "N": 1, "O": 5},              # GlcNAc / GalNAc  203.0794
    "dHex":   {"C": 6, "H": 10, "N": 0, "O": 4},              # Fuc              146.0579
    "NeuAc":  {"C": 11, "H": 17, "N": 1, "O": 8},             # Neu5Ac           291.0954
    "NeuGc":  {"C": 11, "H": 17, "N": 1, "O": 9},             # Neu5Gc           307.0903
    "HexA":   {"C": 6, "H": 8, "N": 0, "O": 6},               # GlcA (HNK-1)     176.0321
    "Pent":   {"C": 5, "H": 8, "N": 0, "O": 4},               # Xyl (plant/invertebrate) 132.0423
    "Sulf":   {"S": 1, "O": 3},                               # -SO3 on a free OH  79.9568
    "Phos":   {"H": 1, "P": 1, "O": 3},                       # -PO3H (Man-6-P)    79.9663
}
RESIDUE_ORDER: tuple[str, ...] = tuple(RESIDUES)

#: One-letter codes for the compact "H5N4F1S2" form (and its parser).
SHORT_CODES: dict[str, str] = {
    "Hex": "H", "HexNAc": "N", "dHex": "F", "NeuAc": "S", "NeuGc": "G",
    "HexA": "A", "Pent": "X", "Sulf": "Su", "Phos": "P",
}
_SHORT_TO_RESIDUE = {v: k for k, v in SHORT_CODES.items()}

#: Sialic-acid derivatisation presets — the on-tissue chemistries that stabilise sialic acids
#: for MALDI (and, for the linkage-specific ones, split α2,3 from α2,6 by mass). Each maps a
#: residue to the formula *change* applied per residue.
#:   * ``ethyl-ester``: –COOH → –COOEt (+C2H4) on every NeuAc/NeuGc (α2,6 product of EEDQ chemistry).
#:   * ``amidation``: –COOH → –CONH2 (–O +N +H) on every sialic acid.
#:   * ``dimethylamidation``: –COOH → –CON(CH3)2 (+C2H5N –O) on every sialic acid.
#:   * ``native``: no change.
#: Linkage-specific chemistry (α2,6 ethyl ester + α2,3 amide/lactone) is handled by
#: :func:`build_glycan_database` with ``sialic_linkage=True``, which enumerates NeuAc as two
#: residue types.
DERIVATIZATIONS: dict[str, dict[str, dict[str, int]]] = {
    "native": {},
    "ethyl-ester": {"NeuAc": {"C": 2, "H": 4}, "NeuGc": {"C": 2, "H": 4}},
    "amidation": {"NeuAc": {"O": -1, "N": 1, "H": 1}, "NeuGc": {"O": -1, "N": 1, "H": 1}},
    "dimethylamidation": {"NeuAc": {"C": 2, "H": 5, "N": 1, "O": -1},
                          "NeuGc": {"C": 2, "H": 5, "N": 1, "O": -1}},
}

#: Reducing-end states. ``free``: released glycan (+H2O). ``reduced``: alditol (+H2O +2H).
#: ``2-AB``: 2-aminobenzamide label (+C7H8N2O, i.e. +H2O then reductive amination, net C7H8N2O).
REDUCING_ENDS: dict[str, dict[str, int]] = {
    "free": {"H": 2, "O": 1},
    "reduced": {"H": 4, "O": 1},
    "2-AB": {"C": 7, "H": 8, "N": 2, "O": 1},
    "procainamide": {"C": 13, "H": 21, "N": 3, "O": 1},
}

WATER = formula_mass({"H": 2, "O": 1})

# Glycan classes as they appear in the ``lipid_class`` column so the existing per-class
# statistics (Lipid class test, class composition, class maps) roll glycans up unchanged.
CLASS_PAUCI = "Paucimannose"
CLASS_OLIGO = "Oligomannose"
CLASS_HYBRID = "Hybrid"
CLASS_COMPLEX = "Complex"
GLYCAN_CLASSES: tuple[str, ...] = (CLASS_PAUCI, CLASS_OLIGO, CLASS_HYBRID, CLASS_COMPLEX)

#: Pathway stages, ordered from ER to terminal decoration. The stage of a composition is
#: the *latest* step its counts require (a sialylated biantennary glycan is "terminal
#: decoration" even though it also went through trimming).
STAGES: tuple[str, ...] = (
    "ER glucosylated",          # Glc1-3 Man9 GlcNAc2
    "Mannose trimming",         # Man9 -> Man5 (MAN1A/B/C, ER ManI)
    "Paucimannose",             # Man1-4 GlcNAc2 (+/- Fuc): lysosomal / HEXB route
    "Branching",                # MGAT1 -> MAN2 -> MGAT2/4/5(/3): GlcNAc antennae, no Gal
    "Galactosylation",          # B4GALT / B3GALT
    "Terminal decoration",      # sialylation / antennary fucose / alpha-Gal
    "Terminal epitope",         # HNK-1 (SO3-GlcA), sulfation, Man-6-P
)


# --------------------------------------------------------------------------- #
# Composition
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class Composition:
    """Monosaccharide counts of one glycan composition plus what those counts imply.

    Only the ``counts`` are measured. ``cls`` is the most likely biosynthetic class given
    mammalian N-glycan rules; ``alternatives`` lists the other classes the same composition
    can be, because composition never proves structure. Trait fields whose value is only
    bounded by a composition say so in their name (``antennae_max``).
    """
    counts: tuple[int, ...]                     # aligned with RESIDUE_ORDER
    cls: str
    alternatives: tuple[str, ...] = ()
    stage: str = ""
    notes: tuple[str, ...] = ()

    # ---- accessors -----------------------------------------------------------
    def __getitem__(self, residue: str) -> int:
        return self.counts[RESIDUE_ORDER.index(residue)]

    @property
    def hex(self) -> int: return self["Hex"]
    @property
    def hexnac(self) -> int: return self["HexNAc"]
    @property
    def dhex(self) -> int: return self["dHex"]
    @property
    def neuac(self) -> int: return self["NeuAc"]
    @property
    def neugc(self) -> int: return self["NeuGc"]
    @property
    def hexa(self) -> int: return self["HexA"]
    @property
    def sulf(self) -> int: return self["Sulf"]
    @property
    def phos(self) -> int: return self["Phos"]

    @property
    def sialic(self) -> int:
        """Total sialic acids (NeuAc + NeuGc)."""
        return self.neuac + self.neugc

    @property
    def antennae_max(self) -> int:
        """Upper bound on antennae: HexNAc beyond the chitobiose core, each of which may be
        an antenna, a bisecting GlcNAc or a poly-LacNAc repeat. 0 for oligo-/paucimannose."""
        return max(0, self.hexnac - 2) if self.cls in (CLASS_HYBRID, CLASS_COMPLEX) else 0

    @property
    def galactoses_min(self) -> int:
        """Lower bound on Gal: hexoses beyond the Man3 core on a hybrid/complex glycan
        (a hybrid's mannose arm is subtracted as 2 extra Hex)."""
        if self.cls == CLASS_COMPLEX:
            return max(0, self.hex - 3)
        if self.cls == CLASS_HYBRID:
            return max(0, self.hex - 5)
        return 0

    # ---- traits (booleans the statistics roll up) ------------------------------
    @property
    def fucosylated(self) -> bool: return self.dhex >= 1
    @property
    def sialylated(self) -> bool: return self.sialic >= 1
    @property
    def sulfated(self) -> bool: return self.sulf >= 1
    @property
    def phosphorylated(self) -> bool: return self.phos >= 1
    @property
    def hnk1_candidate(self) -> bool:
        """HNK-1 epitope (HSO₃-3GlcAβ1-3Galβ1-4GlcNAc-) is *consistent with* the composition:
        ≥ 1 HexA and ≥ 1 sulfate on a glycan with a LacNAc arm. Composition cannot confirm the
        3-sulfate is on the GlcA, so this is a candidate, not an identification."""
        return self.hexa >= 1 and self.sulf >= 1 and self.cls in (CLASS_HYBRID, CLASS_COMPLEX)
    @property
    def glucuronylated(self) -> bool: return self.hexa >= 1
    @property
    def alpha_gal_possible(self) -> bool:
        """Complex-type counts with more Hex than one Gal per antenna — consistent with a
        Galα1-3Gal cap (non-primate mammals) *or* a hybrid. Reported as an alternative."""
        return self.cls == CLASS_COMPLEX and self.hex > self.hexnac + 1

    # ---- rendering -------------------------------------------------------------
    @property
    def name(self) -> str:
        """Canonical long form, e.g. ``Hex5HexNAc4dHex1NeuAc2``."""
        return "".join(f"{r}{n}" for r, n in zip(RESIDUE_ORDER, self.counts) if n)

    @property
    def short(self) -> str:
        """Compact form, e.g. ``H5N4F1S2``."""
        return "".join(f"{SHORT_CODES[r]}{n}" for r, n in zip(RESIDUE_ORDER, self.counts) if n)

    @property
    def alias(self) -> str:
        """Common name where one exists (``Man5`` … ``Man9``, ``Glc1Man9``), else ``''``."""
        if self.hexnac == 2 and not any(self.counts[2:]):
            if 5 <= self.hex <= 9:
                return f"Man{self.hex}"
            if 10 <= self.hex <= 12:
                return f"Glc{self.hex - 9}Man9"
            if 1 <= self.hex <= 4:
                return f"Man{self.hex}"
        if self.cls == CLASS_COMPLEX and self.hex <= self.hexnac + 1 and self.dhex <= 1 \
                and self.hexa == 0 and self.sulf == 0 and self.phos == 0 and self.neugc == 0:
            # Oxford notation for the unambiguous complex case: [F]A{n}G{g}S{s}
            a = self.antennae_max
            g = self.galactoses_min
            if g <= a and self.neuac <= g:
                s = f"S{self.neuac}" if self.neuac else ""
                return f"{'F' if self.dhex else ''}A{a}G{g}{s}"
        return ""

    @property
    def label(self) -> str:
        """Display name: alias when one exists, with the composition in brackets."""
        return f"{self.alias} ({self.name})" if self.alias else self.name

    def formula(self, derivatization: str = "native", reducing_end: str = "free",
                extra: dict[str, int] | None = None) -> dict[str, int]:
        """Neutral elemental formula for these counts under a sample-prep preset."""
        f: dict[str, int] = {}
        for r, n in zip(RESIDUE_ORDER, self.counts):
            if not n:
                continue
            for el, k in RESIDUES[r].items():
                f[el] = f.get(el, 0) + k * n
            for el, k in DERIVATIZATIONS[derivatization].get(r, {}).items():
                f[el] = f.get(el, 0) + k * n
        for el, k in REDUCING_ENDS[reducing_end].items():
            f[el] = f.get(el, 0) + k
        for el, k in (extra or {}).items():
            f[el] = f.get(el, 0) + k
        return {el: k for el, k in f.items() if k}

    def mass(self, derivatization: str = "native", reducing_end: str = "free") -> float:
        return formula_mass(self.formula(derivatization, reducing_end))

    def with_counts(self, **delta: int) -> "Composition":
        """A new classified composition with residue counts changed by ``delta``."""
        c = list(self.counts)
        for r, d in delta.items():
            c[RESIDUE_ORDER.index(r)] += d
        return classify(tuple(c))

    def to_dict(self) -> dict:
        d = {r: n for r, n in zip(RESIDUE_ORDER, self.counts)}
        d.update(name=self.name, short=self.short, alias=self.alias, glycan_class=self.cls,
                 alternatives="; ".join(self.alternatives), stage=self.stage,
                 antennae_max=self.antennae_max, galactoses_min=self.galactoses_min,
                 sialic=self.sialic, fucosylated=self.fucosylated, sialylated=self.sialylated,
                 sulfated=self.sulfated, hnk1_candidate=self.hnk1_candidate,
                 glucuronylated=self.glucuronylated, phosphorylated=self.phosphorylated,
                 alpha_gal_possible=self.alpha_gal_possible, notes="; ".join(self.notes))
        return d


def composition(**counts: int) -> Composition:
    """Build and classify a composition from keyword counts: ``composition(Hex=5, HexNAc=2)``."""
    bad = [k for k in counts if k not in RESIDUES]
    if bad:
        raise ValueError(f"unknown residue(s) {bad}; known = {list(RESIDUES)}")
    return classify(tuple(int(counts.get(r, 0)) for r in RESIDUE_ORDER))


# --------------------------------------------------------------------------- #
# Classification (mammalian N-glycan rules) and pathway stage
# --------------------------------------------------------------------------- #

@lru_cache(maxsize=4096)
def classify(counts: tuple[int, ...]) -> Composition:
    """Assign the most likely N-glycan class to a residue-count tuple.

    Rules (the standard composition heuristics used by GlycoMod / pGlyco / the Drake-lab
    imaging papers), applied to (Hex=h, HexNAc=n):

    * ``n == 2``: **paucimannose** for h ≤ 3 (Man₁₋₃GlcNAc₂, ± core Fuc), **oligomannose**
      for 4 ≤ h ≤ 9, glucosylated oligomannose (ER, Glc₁₋₃Man₉) for 10 ≤ h ≤ 12.
    * ``n ≥ 3`` and ``h ≤ n + 1``: **complex** (Man₃ core + at most one Gal per antenna,
      poly-LacNAc keeps h − n constant, a bisecting GlcNAc adds n without Gal).
    * ``n ≥ 3`` and ``h > n + 1``: **hybrid** (an intact mannose arm), but the same counts
      are also an α-Gal-capped complex glycan in non-primate mammals — recorded as an
      alternative.
    * ``n ≤ 1``: outside the N-glycan space (chitobiose core missing) — class ``''``.

    Ambiguities the counts cannot resolve are written to :attr:`Composition.alternatives`
    (Hex₃HexNAc₃ = mono-antennary complex *or* bisected paucimannose; Hex₅HexNAc₄ =
    galactosylated biantennary *or* bisected hybrid) and :attr:`Composition.notes`
    (a fucose on an oligomannose is biosynthetically atypical; it is still enumerated
    because paucimannose Man₃GlcNAc₂Fuc is real and common in brain).
    """
    if len(counts) != len(RESIDUE_ORDER):
        raise ValueError(f"expected {len(RESIDUE_ORDER)} counts, got {len(counts)}")
    h, n, f, s, g, a, x, u, p = counts
    if any(c < 0 for c in counts):
        raise ValueError("negative residue count")
    sia = s + g
    alts: list[str] = []
    notes: list[str] = []
    cls = ""
    if n < 2:
        cls = ""
    elif n == 2:
        if h <= 3:
            cls = CLASS_PAUCI
        elif h <= 9:
            cls = CLASS_OLIGO
            if h == 4:
                alts.append(CLASS_PAUCI)
        elif h <= 12:
            cls = CLASS_OLIGO
            notes.append("glucosylated (ER, Glc1-3Man9)")
        else:
            cls = ""
        if f and cls == CLASS_OLIGO:
            notes.append("fucose on an oligomannose is atypical in mammals")
        if sia or a or u:
            # sialic/glucuronic/sulfate need a LacNAc arm; not an N-glycan composition
            cls = ""
    else:
        if h > n + 1:
            cls = CLASS_HYBRID
            alts.append(f"{CLASS_COMPLEX} (α-Gal-capped)")
        else:
            cls = CLASS_COMPLEX
            if n == 3 and h == 3:
                alts.append(f"{CLASS_PAUCI} (bisected)")
            if h >= 5 and n >= 4:
                alts.append(f"{CLASS_HYBRID} (bisected)")
        if n == 3 and h >= 5:
            # Man5 + one GlcNAc (+Gal): the textbook hybrid; the complex alternative is unlikely
            cls = CLASS_HYBRID
            alts = [x for x in alts if not x.startswith(CLASS_COMPLEX)]
    if p and cls != CLASS_OLIGO:
        notes.append("Man-6-P is expected on oligomannose only")
    stage = _stage(cls, h, n, f, sia, a, u, p)
    return Composition(tuple(int(c) for c in counts), cls, tuple(dict.fromkeys(alts)),
                       stage, tuple(notes))


def _stage(cls, h, n, f, sia, a, u, p) -> str:
    if not cls:
        return ""
    if a or u or p:
        return STAGES[6]
    if cls == CLASS_OLIGO:
        return STAGES[0] if h >= 10 else STAGES[1]
    if cls == CLASS_PAUCI:
        return STAGES[2]
    # hybrid / complex
    gal = (h - 3) if cls == CLASS_COMPLEX else (h - 5)
    if sia or (f >= 2) or (cls == CLASS_COMPLEX and h > n + 1):
        return STAGES[5]
    if gal >= 1:
        return STAGES[4]
    return STAGES[3]


# --------------------------------------------------------------------------- #
# Parsing composition strings
# --------------------------------------------------------------------------- #

_LONG_RE = re.compile(r"(HexNAc|HexA|Hex|dHex|Fuc|NeuAc|NeuGc|Neu5Ac|Neu5Gc|Pent|Xyl|Sulf|Sulfo|"
                      r"SO3|Phos|HPO3|HexN)\s*\(?\s*(\d+)\s*\)?", re.I)
_SHORT_RE = re.compile(r"(Su|H|N|F|S|G|A|X|P)(\d+)")
_MAN_RE = re.compile(r"^(?:Glc(\d))?Man\s*(\d+)(?:\s*F)?$", re.I)
_LONG_ALIASES = {"fuc": "dHex", "neu5ac": "NeuAc", "neu5gc": "NeuGc", "xyl": "Pent",
                 "sulfo": "Sulf", "so3": "Sulf", "hpo3": "Phos", "hexn": None}


def parse_composition(text: str) -> Composition | None:
    """Parse a composition from any of the usual spellings, or ``None``.

    Accepts the long form (``Hex5HexNAc4dHex1NeuAc2``, ``Hex(5)HexNAc(4)``, ``Fuc``/``Neu5Ac``
    spellings), the short form (``H5N4F1S2``), ``Man5``…``Man9`` / ``Glc1Man9`` aliases, and a
    display label with the composition in brackets (``Man5 (Hex5HexNAc2)``).
    """
    if text is None:
        return None
    t = str(text).strip()
    if not t:
        return None
    m = re.search(r"\(([^()]*)\)\s*$", t)
    if m and _LONG_RE.search(m.group(1)):
        t = m.group(1).strip()
    m = _MAN_RE.match(t)
    if m:
        h = int(m.group(2)) + (int(m.group(1)) if m.group(1) else 0)
        return composition(Hex=h, HexNAc=2, dHex=1 if t.upper().endswith("F") else 0)
    counts = {r: 0 for r in RESIDUE_ORDER}
    hits = _LONG_RE.findall(t)
    if hits and "".join(k + v for k, v in hits).replace(" ", "") and \
            len("".join(k + v for k, v in hits)) >= len(t.replace(" ", "").replace("(", "")
                                                            .replace(")", "")) * 0.9:
        for res, n in hits:
            key = _LONG_ALIASES.get(res.lower(), None)
            if res.lower() in _LONG_ALIASES:
                if key is None:
                    return None
                res = key
            else:
                res = {r.lower(): r for r in RESIDUES}[res.lower()]
            counts[res] += int(n)
        if counts["HexNAc"] or counts["Hex"]:
            return composition(**counts)
        return None
    hits = _SHORT_RE.findall(t)
    if hits and "".join(k + v for k, v in hits) == t.replace(" ", ""):
        for code, n in hits:
            counts[_SHORT_TO_RESIDUE[code]] += int(n)
        return composition(**counts)
    return None


# --------------------------------------------------------------------------- #
# Enumeration -> in-silico database (Lipid records for the annotator)
# --------------------------------------------------------------------------- #

def enumerate_compositions(
    hexnac=(2, 7), hex=(1, 12), dhex=(0, 3), neuac=(0, 4), neugc=(0, 0), hexa=(0, 2),
    sulf=(0, 2), phos=(0, 1), pent=(0, 0), *, alpha_gal: bool = True,
    oligomannose_fucose: bool = False, max_mass: float = 5000.0,
) -> list[Composition]:
    """Enumerate the mammalian N-glycan composition space under biosynthetic constraints.

    Ranges are inclusive ``(min, max)``. Constraints (mirroring the class rules): the
    chitobiose core (HexNAc ≥ 2); on oligomannose no sialic/HexA/sulfate, Man-6-P only on
    Man₅₋₉, fucose only if ``oligomannose_fucose``; on paucimannose at most one (core) fucose
    and nothing else; on hybrid/complex fucose ≤ antennae + 1, sialic acids ≤ antennae,
    galactoses ≤ antennae (+1 per antenna for an α-Gal cap when ``alpha_gal``), HexA ≤
    antennae, sulfate ≤ HexA + antennae (6-sulfo-GlcNAc), sialic acids ≤ galactoses; hybrid
    glycans have one antenna and no more than 6 Hex; at most two α-Gal caps; sulfate ≤
    HexA + 1. ``neugc`` defaults off (human); set ``neugc=(0, 2)`` for mouse/rat tissue.
    ``max_mass`` drops compositions above that neutral mass (native, free reducing end).
    The human default enumerates ~1,000 compositions, the rodent one ~2,000 — a small
    enough decoy space that the annotator's FDR stays meaningful.
    """
    out: list[Composition] = []
    seen: set[tuple[int, ...]] = set()

    def push(**c):
        comp = composition(**c)
        if comp.cls and comp.counts not in seen and comp.mass() <= max_mass:
            seen.add(comp.counts)
            out.append(comp)

    n_lo, n_hi = hexnac
    for n in range(max(2, n_lo), n_hi + 1):
        for h in range(hex[0], hex[1] + 1):
            for x in range(pent[0], pent[1] + 1):
                if n == 2:
                    if h > 12:
                        continue
                    if h <= 3:                                     # paucimannose
                        for f in range(dhex[0], min(dhex[1], 1) + 1):
                            push(Hex=h, HexNAc=n, dHex=f, Pent=x)
                    else:                                          # oligomannose
                        fs = range(dhex[0], min(dhex[1], 1) + 1) if oligomannose_fucose else (0,)
                        for f in fs:
                            for p in range(phos[0], phos[1] + 1):
                                if p and (h < 5 or h > 9):
                                    continue
                                push(Hex=h, HexNAc=n, dHex=f, Phos=p, Pent=x)
                    continue
                ant = n - 2
                hybrid = (n == 3 and h >= 5) or (h > n + 1)
                if hybrid:
                    if n != 3 or h > 6:
                        # bisected hybrids (n=4, h 5-6) are reachable as complex alternatives;
                        # keep the enumeration to the textbook hybrid + one Gal
                        if not (n == 4 and 5 <= h <= 6):
                            continue
                    ant = 1
                    gal = h - 5
                else:
                    gal = h - 3
                    if gal < 0:
                        continue
                    gal_cap = ant + (min(2, ant) if alpha_gal else 0)
                    if gal > gal_cap:
                        continue
                if gal < 0:
                    continue
                gal_sites = min(gal, ant)                          # one sialic acid per Gal-capped antenna
                for f in range(dhex[0], min(dhex[1], ant + 1) + 1):
                    for s in range(neuac[0], min(neuac[1], gal_sites) + 1):
                        for g in range(neugc[0], min(neugc[1], gal_sites - s) + 1):
                            for a in range(hexa[0], min(hexa[1], gal_sites - s - g) + 1):
                                for u in range(sulf[0], min(sulf[1], a + 1) + 1):
                                    push(Hex=h, HexNAc=n, dHex=f, NeuAc=s, NeuGc=g,
                                         HexA=a, Sulf=u, Pent=x)
    out.sort(key=lambda c: (c.mass(), c.counts))
    return out


#: Class prior fed to the annotator's tie-break (0..1, like ``Lipid.tissue_prior``). Nerve /
#: brain N-glycomes are dominated by oligomannose, paucimannose and (core-)fucosylated
#: complex species; heavily sialylated tetra-antennary glycans are rarer in tissue MALDI.
def _prior(c: Composition) -> float:
    p = {CLASS_OLIGO: 0.95, CLASS_PAUCI: 0.85, CLASS_COMPLEX: 0.8, CLASS_HYBRID: 0.6}.get(c.cls, 0.5)
    p -= 0.05 * max(0, c.sialic - 2) + 0.05 * max(0, c.dhex - 2) + 0.1 * c.hexa \
        + 0.05 * c.sulf + 0.1 * c.phos + 0.1 * c.neugc
    if c.cls == CLASS_COMPLEX and c.alpha_gal_possible:
        p -= 0.1
    return float(min(1.0, max(0.1, p)))


def build_glycan_database(
    *, derivatization: str = "native", reducing_end: str = "free",
    species: str = "human", sialic_linkage: bool = False, class_prefix: str = "",
    **ranges,
) -> list[Lipid]:
    """The N-glycan composition space as :class:`~smile_msi.lipiddb.Lipid` records, so the
    existing :class:`~smile_msi.match.Annotator` / isotope / FDR / class-statistics machinery
    annotates glycan imaging data unchanged.

    * ``species``: ``"human"`` (no NeuGc, no α-Gal) or ``"mouse"`` / ``"rat"`` / ``"rodent"`` /
      ``"non-primate"`` (NeuGc up to 2, α-Gal caps enumerated).
    * ``derivatization`` / ``reducing_end``: see :data:`DERIVATIZATIONS` / :data:`REDUCING_ENDS`.
    * ``sialic_linkage``: with the linkage-specific stabilisation chemistry (α2,6 → ethyl
      ester, α2,3 → amide/lactone) each sialic-acid count is split into every (α2,6, α2,3)
      partition, named ``NeuAc2(2,6)1(2,3)1``-style via the record name suffix. Only for
      data acquired after that chemistry — native spectra do not resolve linkage.
    * ``class_prefix``: prepended to the class label (``"N-glycan "``) when glycans and lipids
      are matched in one database and their classes must stay distinguishable.
    * ``**ranges``: forwarded to :func:`enumerate_compositions`.

    Records carry ``lipid_class`` = the composition's class (``Oligomannose`` …), ``name`` =
    the display label (``Man5 (Hex5HexNAc2)``), the neutral formula and a class prior.
    """
    sp = species.lower()
    rodent = sp in ("mouse", "rat", "rodent", "murine", "non-primate", "pig", "rabbit", "bovine")
    ranges.setdefault("neugc", (0, 2) if rodent else (0, 0))
    ranges.setdefault("alpha_gal", rodent)
    comps = enumerate_compositions(**ranges)
    if derivatization not in DERIVATIZATIONS:
        raise ValueError(f"unknown derivatization {derivatization!r}; "
                         f"known = {list(DERIVATIZATIONS)}")
    if reducing_end not in REDUCING_ENDS:
        raise ValueError(f"unknown reducing end {reducing_end!r}; known = {list(REDUCING_ENDS)}")
    out: list[Lipid] = []
    for c in comps:
        cls = class_prefix + c.cls
        prior = _prior(c)
        if sialic_linkage and c.sialic:
            # split k sialic acids into (k26 ethyl-esterified, k23 amidated) partitions
            for k26 in range(c.sialic + 1):
                k23 = c.sialic - k26
                extra = {}
                for el, k in DERIVATIZATIONS["ethyl-ester"]["NeuAc"].items():
                    extra[el] = extra.get(el, 0) + k * k26
                for el, k in DERIVATIZATIONS["amidation"]["NeuAc"].items():
                    extra[el] = extra.get(el, 0) + k * k23
                f = c.formula("native", reducing_end, extra)
                name = f"{c.label} α2,6×{k26} α2,3×{k23}"
                # esterified/amidated sialic acids no longer carry a charge
                out.append(Lipid(name, cls, formula_mass(f), prior, formula=f,
                                 charge_sites=max(1, c.hexa + c.sulf + c.phos)))
        else:
            f = c.formula(derivatization, reducing_end)
            sites = c.hexa + c.sulf + c.phos + (c.sialic if derivatization == "native" else 0)
            out.append(Lipid(c.label, cls, formula_mass(f), prior, formula=f,
                             charge_sites=max(1, sites)))
    return out


#: Adducts that N-glycans form, by ion mode. Native released glycans fly as [M+Na]⁺
#: (dominant) / [M+K]⁺ in positive mode; sialylated / sulfated / glucuronylated ones as
#: [M–H]⁻ and, with ≥ 2 acidic residues, [M–2H]²⁻ in negative mode. Consumed by
#: :mod:`smile_msi.match` so the class priors extend to glycan classes.
GLYCAN_POS_ADDUCTS = ("[M+Na]+", "[M+K]+", "[M+H]+")
GLYCAN_NEG_ADDUCTS = ("[M-H]-", "[M-2H]2-")


def is_glycan_class(lipid_class: str) -> bool:
    """True for a class label produced by :func:`build_glycan_database` (with any prefix)."""
    return any(str(lipid_class).endswith(c) for c in GLYCAN_CLASSES)


def acid_sites(lipid: Lipid) -> int:
    """Number of acidic residues (sialic + HexA + sulfate + phosphate) on a glycan record
    (its ``charge_sites``); the maximum negative charge the annotator enumerates for it."""
    return int(getattr(lipid, "charge_sites", 1))


# --------------------------------------------------------------------------- #
# Biosynthetic pathway
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class Edge:
    """One biosynthetic step: ``substrate`` → ``product`` by ``enzyme``. ``ratio`` is the
    intensity ratio that reads out the enzyme's throughput (product / substrate)."""
    enzyme: str
    substrate: Composition
    product: Composition
    family: str                     # trimming / branching / decoration / epitope
    note: str = ""

    @property
    def label(self) -> str:
        return f"{self.enzyme}: {self.product.label} / {self.substrate.label}"


def _c(**k) -> Composition:
    return composition(**k)


def _build_pathway() -> list[Edge]:
    E: list[Edge] = []
    # ER: glucosidase I/II
    for h in (12, 11, 10):
        E.append(Edge("Glucosidase I/II", _c(Hex=h, HexNAc=2), _c(Hex=h - 1, HexNAc=2), "trimming",
                      "Glc trimming of Glc3Man9 in the ER"))
    # Mannosidase I (ER ManI + Golgi MAN1A/B/C): Man9 -> Man5 stepwise
    for h in (9, 8, 7, 6):
        E.append(Edge("MAN1", _c(Hex=h, HexNAc=2), _c(Hex=h - 1, HexNAc=2), "trimming",
                      "class I α-mannosidase trimming"))
    # MGAT1: Man5 -> GlcNAcMan5 (the hybrid gate)
    E.append(Edge("MGAT1", _c(Hex=5, HexNAc=2), _c(Hex=5, HexNAc=3), "branching",
                  "commits the glycan to the hybrid/complex route"))
    # MAN2 (Golgi α-mannosidase II): GlcNAcMan5 -> GlcNAcMan4 -> GlcNAcMan3
    E.append(Edge("MAN2", _c(Hex=5, HexNAc=3), _c(Hex=4, HexNAc=3), "trimming"))
    E.append(Edge("MAN2", _c(Hex=4, HexNAc=3), _c(Hex=3, HexNAc=3), "trimming"))
    # MGAT2: opens the second antenna
    E.append(Edge("MGAT2", _c(Hex=3, HexNAc=3), _c(Hex=3, HexNAc=4), "branching"))
    # MGAT4/5 (or MGAT3 bisect — indistinguishable by composition)
    E.append(Edge("MGAT4/5 (or MGAT3)", _c(Hex=3, HexNAc=4), _c(Hex=3, HexNAc=5), "branching",
                  "third antenna or bisecting GlcNAc"))
    E.append(Edge("MGAT4/5", _c(Hex=3, HexNAc=5), _c(Hex=3, HexNAc=6), "branching"))
    # FUT8 core fucosylation on the agalacto biantennary
    E.append(Edge("FUT8", _c(Hex=3, HexNAc=4), _c(Hex=3, HexNAc=4, dHex=1), "decoration",
                  "core α1,6-fucose (antennary FUT4/9 is the alternative)"))
    E.append(Edge("FUT8", _c(Hex=5, HexNAc=4), _c(Hex=5, HexNAc=4, dHex=1), "decoration"))
    E.append(Edge("FUT8", _c(Hex=3, HexNAc=3), _c(Hex=3, HexNAc=3, dHex=1), "decoration"))
    # B4GALT: galactosylation of the biantennary, stepwise
    E.append(Edge("B4GALT", _c(Hex=3, HexNAc=4), _c(Hex=4, HexNAc=4), "decoration"))
    E.append(Edge("B4GALT", _c(Hex=4, HexNAc=4), _c(Hex=5, HexNAc=4), "decoration"))
    E.append(Edge("B4GALT", _c(Hex=3, HexNAc=4, dHex=1), _c(Hex=4, HexNAc=4, dHex=1), "decoration"))
    E.append(Edge("B4GALT", _c(Hex=4, HexNAc=4, dHex=1), _c(Hex=5, HexNAc=4, dHex=1), "decoration"))
    # ST3GAL/ST6GAL sialylation of the digalactosylated biantennary
    E.append(Edge("ST3/ST6GAL", _c(Hex=5, HexNAc=4), _c(Hex=5, HexNAc=4, NeuAc=1), "decoration"))
    E.append(Edge("ST3/ST6GAL", _c(Hex=5, HexNAc=4, NeuAc=1), _c(Hex=5, HexNAc=4, NeuAc=2), "decoration"))
    E.append(Edge("ST3/ST6GAL", _c(Hex=5, HexNAc=4, dHex=1), _c(Hex=5, HexNAc=4, dHex=1, NeuAc=1), "decoration"))
    E.append(Edge("ST3/ST6GAL", _c(Hex=5, HexNAc=4, dHex=1, NeuAc=1), _c(Hex=5, HexNAc=4, dHex=1, NeuAc=2), "decoration"))
    # Hybrid decoration
    E.append(Edge("B4GALT", _c(Hex=5, HexNAc=3), _c(Hex=6, HexNAc=3), "decoration", "hybrid Gal"))
    E.append(Edge("ST3/ST6GAL", _c(Hex=6, HexNAc=3), _c(Hex=6, HexNAc=3, NeuAc=1), "decoration", "hybrid Sia"))
    # HNK-1: B3GAT1/2 (GlcAT-P/S) adds GlcA to a LacNAc, CHST10 (HNK-1 ST) sulfates it
    for base in (_c(Hex=5, HexNAc=4), _c(Hex=5, HexNAc=4, dHex=1), _c(Hex=4, HexNAc=3)):
        glca = base.with_counts(HexA=1)
        E.append(Edge("B3GAT1/2 (GlcAT-P)", base, glca, "epitope", "GlcA on a LacNAc arm"))
        E.append(Edge("CHST10 (HNK-1 ST)", glca, glca.with_counts(Sulf=1), "epitope",
                      "3-O-sulfation of GlcA -> HNK-1 epitope"))
    # α-Gal (GGTA1), non-primate mammals
    E.append(Edge("GGTA1 (α-Gal)", _c(Hex=5, HexNAc=4), _c(Hex=6, HexNAc=4), "epitope",
                  "Galα1-3Gal cap (rodent); same counts as a bisected hybrid"))
    # Paucimannose route (HEXB / lysosomal): GlcNAcMan3 -> Man3 -> Man2 -> Man1
    E.append(Edge("HEXB", _c(Hex=3, HexNAc=3), _c(Hex=3, HexNAc=2), "trimming",
                  "β-hexosaminidase removes the MGAT1 GlcNAc"))
    E.append(Edge("MAN2B/MAN2C", _c(Hex=3, HexNAc=2), _c(Hex=2, HexNAc=2), "trimming"))
    E.append(Edge("MAN2B/MAN2C", _c(Hex=2, HexNAc=2), _c(Hex=1, HexNAc=2), "trimming"))
    E.append(Edge("FUT8", _c(Hex=3, HexNAc=2), _c(Hex=3, HexNAc=2, dHex=1), "decoration",
                  "core-fucosylated paucimannose"))
    # Man-6-P
    for h in (7, 8, 9):
        E.append(Edge("GNPTAB/NAGPA (M6P)", _c(Hex=h, HexNAc=2), _c(Hex=h, HexNAc=2, Phos=1), "epitope",
                      "lysosomal targeting mark"))
    return E


#: The mammalian N-glycan processing pathway as composition -> composition edges.
PATHWAY: tuple[Edge, ...] = tuple(_build_pathway())

#: Multi-step "branch" ratios that read out the throughput of a whole trimming or decoration
#: branch (not one edge). ``Man5/Man9`` is mannosidase-I flux end to end. Each entry:
#: label -> (enzyme/branch, numerator composition, denominator composition).
BRANCH_RATIOS: dict[str, tuple[str, Composition, Composition]] = {
    "Man5/Man9":        ("MAN1 branch",       _c(Hex=5, HexNAc=2), _c(Hex=9, HexNAc=2)),
    "Man5/Man8":        ("MAN1 branch",       _c(Hex=5, HexNAc=2), _c(Hex=8, HexNAc=2)),
    "H3N4/Man5":        ("MGAT1→MGAT2 branch", _c(Hex=3, HexNAc=4), _c(Hex=5, HexNAc=2)),
    "H5N4/H3N4":        ("B4GALT branch",     _c(Hex=5, HexNAc=4), _c(Hex=3, HexNAc=4)),
    "H5N4S2/H5N4":      ("sialylation branch", _c(Hex=5, HexNAc=4, NeuAc=2), _c(Hex=5, HexNAc=4)),
    "H5N4F1/H5N4":      ("FUT8",              _c(Hex=5, HexNAc=4, dHex=1), _c(Hex=5, HexNAc=4)),
    "Man3/H3N3":        ("HEXB (paucimannose route)", _c(Hex=3, HexNAc=2), _c(Hex=3, HexNAc=3)),
}


def pathway_table() -> pd.DataFrame:
    """All pathway edges as a table (enzyme, family, substrate, product, masses, note)."""
    rows = []
    for e in PATHWAY:
        rows.append(dict(enzyme=e.enzyme, family=e.family, substrate=e.substrate.label,
                         product=e.product.label, substrate_mass=e.substrate.mass(),
                         product_mass=e.product.mass(),
                         delta_mass=e.product.mass() - e.substrate.mass(), note=e.note))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Assigning compositions to a feature table
# --------------------------------------------------------------------------- #

def annotate_features(features: pd.DataFrame, name_col: str = "lipid",
                      class_col: str = "class") -> pd.DataFrame:
    """Add composition, class, stage and trait columns to a feature table.

    Rows whose name parses as a glycan composition get their counts and traits; other rows
    (lipids, unannotated peaks) get ``glycan_class == ''`` and NaN counts, so a mixed
    lipid + glycan feature list stays one table. ``class_col`` is filled from the glycan
    class only where it is empty (an annotator-assigned class is never overwritten).
    """
    df = features.copy()
    if name_col not in df.columns and "name" in df.columns:
        name_col = "name"
    names = df[name_col] if name_col in df.columns else pd.Series([""] * len(df), index=df.index)
    comps = [parse_composition(n) for n in names]
    rows = [c.to_dict() if c is not None else {} for c in comps]
    meta = pd.DataFrame(rows, index=df.index)
    for r in RESIDUE_ORDER:
        df[f"gly_{r}"] = meta[r] if r in meta else np.nan
    for col in ("glycan_class", "alias", "stage", "alternatives", "notes"):
        df[col] = meta[col].fillna("") if col in meta else ""
    for col in ("antennae_max", "galactoses_min", "sialic"):
        df[col] = meta[col] if col in meta else np.nan
    for col in ("fucosylated", "sialylated", "sulfated", "hnk1_candidate", "glucuronylated",
                "phosphorylated", "alpha_gal_possible"):
        df[col] = meta[col].fillna(False).astype(bool) if col in meta else False
    if class_col in df.columns:
        empty = df[class_col].isna() | (df[class_col].astype(str).str.strip() == "")
        df.loc[empty, class_col] = df.loc[empty, "glycan_class"]
    else:
        df[class_col] = df["glycan_class"]
    return df


def compositions_of(names: Iterable[str]) -> list[Composition | None]:
    """Parse every name; ``None`` where it is not a glycan composition."""
    return [parse_composition(n) for n in names]


# --------------------------------------------------------------------------- #
# Readouts: trait indices and flux ratios
# --------------------------------------------------------------------------- #

#: The trait indices :func:`trait_indices` reports, with what each one reads out.
TRAIT_INDEX_HELP: dict[str, str] = {
    "oligomannose_fraction": "share of total glycan signal in Man4-9(Glc): incomplete Golgi processing",
    "paucimannose_fraction": "share in Man1-3GlcNAc2(Fuc): lysosomal / HEXB truncation route",
    "hybrid_fraction": "share in hybrid-type compositions",
    "complex_fraction": "share in complex-type compositions",
    "processing_index": "complex / (oligomannose + complex): overall MGAT1-and-beyond throughput",
    "mean_mannose": "intensity-weighted mean Hex count over Man5-9: continuous MAN1 trimming readout (9 = untrimmed)",
    "fucosylation_index": "share of hybrid+complex signal carrying >= 1 fucose",
    "sialylation_index": "share of hybrid+complex signal carrying >= 1 sialic acid",
    "sialic_per_antenna": "intensity-weighted sialic acids per antenna (upper-bound antennae): degree of sialylation",
    "galactosylation_index": "intensity-weighted Gal per antenna over complex glycans (lower-bound Gal, capped at 1)",
    "antennarity": "intensity-weighted antennae_max over complex glycans (2 = biantennary)",
    "neugc_fraction": "NeuGc share of sialic-acid signal (rodent)",
    "hnk1_fraction": "share of total glycan signal in HNK-1-consistent compositions (HexA + sulfate)",
    "sulfation_fraction": "share of total glycan signal carrying a sulfate",
    "glucuronyl_fraction": "share of total glycan signal carrying HexA",
    "alpha_gal_fraction": "share of complex signal with an extra Hex (alpha-Gal cap or hybrid)",
    "m6p_fraction": "share of oligomannose signal carrying Man-6-P",
    "n_glycans": "number of glycan features contributing",
    "total_glycan": "summed glycan intensity (the denominator of the fractions)",
}


def _as_matrix(X) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[None, :]
    return X


def trait_indices(X, comps: Sequence[Composition | None], *, min_features: int = 1,
                  index=None) -> pd.DataFrame:
    """Class and trait fractions of the glycan signal, one row per row of ``X``.

    ``X`` is ``(n_rows, n_features)`` (pixels, regions or samples × features) or a single
    ``(n_features,)`` vector; ``comps`` is the composition per feature column (``None`` for
    non-glycan columns, which are ignored). Fractions are intensity-weighted so a class's
    fraction is Σ intensity of its members / Σ all glycan intensity — a *relative*
    abundance, which is what MALDI can compare between pixels. Negative intensities are
    clipped to 0; rows with no glycan signal are NaN. See :data:`TRAIT_INDEX_HELP`.
    """
    X = _as_matrix(X)
    comps = list(comps)
    if len(comps) != X.shape[1]:
        raise ValueError(f"comps has {len(comps)} entries for {X.shape[1]} feature columns")
    keep = np.array([c is not None and bool(c.cls) for c in comps], dtype=bool)
    cs = [c for c in comps if c is not None and c.cls]
    n = len(cs)
    n_rows = X.shape[0]
    out_index = index if index is not None else range(n_rows)
    if n < max(1, min_features):
        out = pd.DataFrame(index=out_index, columns=list(TRAIT_INDEX_HELP), dtype=float)
        out["n_glycans"] = n
        return out

    G = np.clip(X if keep.all() else X[:, keep], 0, None)  # (rows, glycans)

    # Extract per-glycan metadata vectors in a single pass over ``cs``.
    is_oligo = np.empty(n, dtype=bool)
    is_pauci = np.empty(n, dtype=bool)
    is_hyb = np.empty(n, dtype=bool)
    is_cpx = np.empty(n, dtype=bool)
    hex_v = np.empty(n, dtype=np.float64)
    phos_v = np.empty(n, dtype=np.float64)
    fuc = np.empty(n, dtype=bool)
    sia = np.empty(n, dtype=bool)
    ant = np.empty(n, dtype=np.float64)
    sia_v = np.empty(n, dtype=np.float64)
    gal_min = np.empty(n, dtype=np.float64)
    neugc_v = np.empty(n, dtype=np.float64)
    hnk1 = np.empty(n, dtype=bool)
    sulf = np.empty(n, dtype=bool)
    glca = np.empty(n, dtype=bool)
    ag = np.empty(n, dtype=bool)
    phos_b = np.empty(n, dtype=bool)
    for j, c in enumerate(cs):
        cls_j = c.cls
        is_oligo[j] = cls_j == CLASS_OLIGO
        is_pauci[j] = cls_j == CLASS_PAUCI
        is_hyb[j] = cls_j == CLASS_HYBRID
        is_cpx[j] = cls_j == CLASS_COMPLEX
        hex_v[j] = c.hex
        phos_v[j] = c.phos
        fuc[j] = c.fucosylated
        sia[j] = c.sialylated
        ant[j] = c.antennae_max
        sia_v[j] = c.sialic
        gal_min[j] = c.galactoses_min
        neugc_v[j] = c.neugc
        hnk1[j] = c.hnk1_candidate
        sulf[j] = c.sulfated
        glca[j] = c.glucuronylated
        ag[j] = c.alpha_gal_possible or cls_j == CLASS_HYBRID
        phos_b[j] = c.phosphorylated

    is_proc = is_hyb | is_cpx
    man = is_oligo & (hex_v >= 5) & (hex_v <= 9) & (phos_v == 0)
    gal = np.minimum(gal_min, ant)

    # Stack all 18 linear projections into one (n, 18) weight matrix so every
    # numerator/denominator is computed in a single BLAS dgemm (G @ W) instead of
    # ~20 repeated boolean column copies of G.
    W = np.empty((n, 18), dtype=np.float64)
    W[:, 0] = 1.0                           # total
    W[:, 1] = is_oligo                      # s_oligo
    W[:, 2] = is_pauci                      # s_pauci
    W[:, 3] = is_hyb                        # s_hyb
    W[:, 4] = is_cpx                        # s_cpx
    W[:, 5] = man                           # mm
    W[:, 6] = np.where(man, hex_v, 0.0)     # mm_hex
    W[:, 7] = is_proc & fuc                 # s_proc_fuc
    W[:, 8] = is_proc & sia                 # s_proc_sia
    W[:, 9] = np.where(is_proc, ant, 0.0)   # ant_w
    W[:, 10] = np.where(is_proc, sia_v, 0.0)  # sia_proc_w
    W[:, 11] = np.where(is_cpx, ant, 0.0)   # ant_c
    W[:, 12] = np.where(is_cpx, gal, 0.0)   # gal_c
    W[:, 13] = sia_v                        # sia_w
    W[:, 14] = neugc_v                      # neugc_w
    W[:, 15] = hnk1                         # s_hnk1
    W[:, 16] = sulf                         # s_sulf
    W[:, 17] = glca                         # s_glca
    W_ag = (is_proc & ag).astype(np.float64)
    W_m6p = (is_oligo & phos_b).astype(np.float64)
    W_all = np.column_stack([W, W_ag, W_m6p])

    if not np.isnan(G).any():
        S = G @ W_all
        total = S[:, 0]
        s_oligo = S[:, 1]
        s_pauci = S[:, 2]
        s_hyb = S[:, 3]
        s_cpx = S[:, 4]
        mm = S[:, 5]
        mm_hex = S[:, 6]
        s_proc_fuc = S[:, 7]
        s_proc_sia = S[:, 8]
        ant_w = S[:, 9]
        sia_proc_w = S[:, 10]
        ant_c = S[:, 11]
        gal_c = S[:, 12]
        sia_w = S[:, 13]
        neugc_w = S[:, 14]
        s_hnk1 = S[:, 15]
        s_sulf = S[:, 16]
        s_glca = S[:, 17]
        s_proc_ag = S[:, 18]
        s_oligo_m6p = S[:, 19]
    else:
        # Preserve exact NaN isolation when a NaN sits in a non-selected column.
        total = G.sum(1)
        s_oligo = G[:, is_oligo].sum(1)
        s_pauci = G[:, is_pauci].sum(1)
        s_hyb = G[:, is_hyb].sum(1)
        s_cpx = G[:, is_cpx].sum(1)
        mm = G[:, man].sum(1)
        mm_hex = (G[:, man] * hex_v[man]).sum(1)
        s_proc_fuc = G[:, is_proc & fuc].sum(1)
        s_proc_sia = G[:, is_proc & sia].sum(1)
        ant_w = (G[:, is_proc] * ant[is_proc]).sum(1)
        sia_proc_w = (G[:, is_proc] * sia_v[is_proc]).sum(1)
        ant_c = (G[:, is_cpx] * ant[is_cpx]).sum(1)
        gal_c = (G[:, is_cpx] * gal[is_cpx]).sum(1)
        sia_w = (G * sia_v).sum(1)
        neugc_w = (G * neugc_v).sum(1)
        s_hnk1 = G[:, hnk1].sum(1)
        s_sulf = G[:, sulf].sum(1)
        s_glca = G[:, glca].sum(1)
        s_proc_ag = G[:, is_proc & ag].sum(1)
        s_oligo_m6p = G[:, is_oligo & phos_b].sum(1)

    oc = s_oligo + s_cpx
    proc = s_hyb + s_cpx
    with np.errstate(invalid="ignore", divide="ignore"):
        pos_total = total > 0
        pos_proc = proc > 0
        data = {
            "oligomannose_fraction": np.where(pos_total, s_oligo / total, np.nan),
            "paucimannose_fraction": np.where(pos_total, s_pauci / total, np.nan),
            "hybrid_fraction": np.where(pos_total, s_hyb / total, np.nan),
            "complex_fraction": np.where(pos_total, s_cpx / total, np.nan),
            "processing_index": np.where(oc > 0, s_cpx / oc, np.nan),
            "mean_mannose": np.where(mm > 0, mm_hex / mm, np.nan),
            "fucosylation_index": np.where(pos_proc, s_proc_fuc / proc, np.nan),
            "sialylation_index": np.where(pos_proc, s_proc_sia / proc, np.nan),
            "sialic_per_antenna": np.where(ant_w > 0, sia_proc_w / ant_w, np.nan),
            "galactosylation_index": np.where(ant_c > 0, gal_c / ant_c, np.nan),
            "antennarity": np.where(s_cpx > 0, ant_c / s_cpx, np.nan),
            "neugc_fraction": np.where(sia_w > 0, neugc_w / sia_w, np.nan),
            "hnk1_fraction": np.where(pos_total, s_hnk1 / total, np.nan),
            "sulfation_fraction": np.where(pos_total, s_sulf / total, np.nan),
            "glucuronyl_fraction": np.where(pos_total, s_glca / total, np.nan),
            "alpha_gal_fraction": np.where(pos_proc, s_proc_ag / proc, np.nan),
            "m6p_fraction": np.where(s_oligo > 0, s_oligo_m6p / s_oligo, np.nan),
            "n_glycans": np.full(n_rows, n, dtype=int),
            "total_glycan": total,
        }
    return pd.DataFrame(data, index=out_index)


def flux_ratios(X, comps: Sequence[Composition | None], *, edges: Sequence[Edge] | None = None,
                branches: dict | None = None, pseudocount: float | None = None,
                index=None, min_intensity: float = 0.0) -> pd.DataFrame:
    """log₂(product / substrate) along every pathway edge whose ends are both in ``comps``.

    One column per edge (labelled ``"MAN1: Man8 / Man9"``) plus one per branch ratio in
    :data:`BRANCH_RATIOS` (``"Man5/Man9"``). A ratio reads out the throughput of the enzyme
    on that edge, independent of the size of the pool feeding it. ``pseudocount`` (default:
    1 % of the row's summed glycan intensity, so it scales with the spectrum) keeps a zero
    substrate finite; an end below ``min_intensity`` on *both* sides gives NaN. Features that
    map to the same composition (isobaric adducts) are summed first.
    The result's ``attrs["edges"]`` lists each column's enzyme, family, substrate, product.
    """
    X = _as_matrix(X)
    comps = list(comps)
    if len(comps) != X.shape[1]:
        raise ValueError(f"comps has {len(comps)} entries for {X.shape[1]} feature columns")
    G = np.clip(X, 0, None)
    by_counts: dict[tuple[int, ...], np.ndarray] = {}
    for j, c in enumerate(comps):
        if c is None or not c.cls:
            continue
        by_counts[c.counts] = by_counts.get(c.counts, 0) + G[:, j]
    total = sum(by_counts.values()) if by_counts else np.zeros(X.shape[0])
    if pseudocount is None:
        pc = 0.01 * np.asarray(total, dtype=float)
    else:
        pc = np.full(X.shape[0], float(pseudocount))
    cols: dict[str, np.ndarray] = {}
    meta: list[dict] = []

    def add(label, enzyme, family, sub: Composition, prod: Composition, note=""):
        if sub.counts not in by_counts or prod.counts not in by_counts:
            return
        a = by_counts[prod.counts]
        b = by_counts[sub.counts]
        with np.errstate(invalid="ignore", divide="ignore"):
            r = np.log2((a + pc) / (b + pc))
        r = np.where((a <= min_intensity) & (b <= min_intensity), np.nan, r)
        r = np.where(total > 0, r, np.nan)
        cols[label] = r
        meta.append(dict(column=label, enzyme=enzyme, family=family, substrate=sub.label,
                         product=prod.label, note=note))

    for e in (edges if edges is not None else PATHWAY):
        add(e.label, e.enzyme, e.family, e.substrate, e.product, e.note)
    for label, (enzyme, num, den) in (branches if branches is not None else BRANCH_RATIOS).items():
        add(label, enzyme, "branch", den, num)
    out = pd.DataFrame(cols, index=index if index is not None else range(X.shape[0]))
    out.attrs["edges"] = meta
    return out


def stage_fractions(X, comps: Sequence[Composition | None], index=None) -> pd.DataFrame:
    """Share of glycan signal at each pathway stage (:data:`STAGES`), one row per row of ``X``."""
    X = _as_matrix(X)
    comps = list(comps)
    keep = np.array([c is not None and bool(c.cls) for c in comps], dtype=bool)
    G = np.clip(X[:, keep], 0, None)
    st = np.array([c.stage for c in comps if c is not None and c.cls])
    total = G.sum(1)
    out = pd.DataFrame(index=index if index is not None else range(X.shape[0]))
    with np.errstate(invalid="ignore", divide="ignore"):
        for s in STAGES:
            out[s] = np.where(total > 0, G[:, st == s].sum(1) / total, np.nan) if len(st) else np.nan
    return out


def glycan_summary(X, comps: Sequence[Composition | None], *, index=None, **kw) -> pd.DataFrame:
    """Trait indices, stage fractions and flux ratios side by side (one call for a table)."""
    t = trait_indices(X, comps, index=index)
    s = stage_fractions(X, comps, index=index)
    s.columns = [f"stage: {c}" for c in s.columns]
    f = flux_ratios(X, comps, index=index, **kw)
    out = pd.concat([t, s, f], axis=1)
    out.attrs["edges"] = f.attrs.get("edges", [])
    return out


# --------------------------------------------------------------------------- #
# Per-pixel images
# --------------------------------------------------------------------------- #

def flux_image(ds, edge_or_label, features_mz: Sequence[float], comps: Sequence[Composition | None],
               *, ppm: float = 10.0, pseudocount: float | None = None, log2: bool = True,
               **ion_kw) -> np.ndarray:
    """Per-pixel enzyme-flux map: product / substrate ion images along a pathway edge.

    ``edge_or_label`` is an :class:`Edge` or a :data:`BRANCH_RATIOS` key. ``features_mz`` and
    ``comps`` are the feature list's m/z values and compositions; every feature matching the
    edge's ends is summed (isobaric adducts). Uses ``ds.ion_image`` for each m/z.
    Returns the (H, W) log₂ ratio (NaN off tissue / where both ends are absent).
    """
    if isinstance(edge_or_label, Edge):
        sub, prod = edge_or_label.substrate, edge_or_label.product
    else:
        _, prod, sub = BRANCH_RATIOS[edge_or_label]
    num = [mz for mz, c in zip(features_mz, comps) if c is not None and c.counts == prod.counts]
    den = [mz for mz, c in zip(features_mz, comps) if c is not None and c.counts == sub.counts]
    if not num or not den:
        raise ValueError("edge ends are not both in the feature list")
    A = sum(np.asarray(ds.ion_image(m, ppm=ppm, **ion_kw), dtype=float) for m in num)
    B = sum(np.asarray(ds.ion_image(m, ppm=ppm, **ion_kw), dtype=float) for m in den)
    A = np.clip(A, 0, None)
    B = np.clip(B, 0, None)
    if pseudocount is None:
        pseudocount = 0.01 * float(np.nanmean(A + B)) if np.isfinite(np.nanmean(A + B)) else 0.0
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (A + pseudocount) / (B + pseudocount)
        r = np.log2(r) if log2 else r
    r = np.where((A + B) > 0, r, np.nan)
    return r


def class_image(ds, glycan_class: str, features_mz: Sequence[float],
                comps: Sequence[Composition | None], *, ppm: float = 10.0,
                fraction: bool = True, **ion_kw) -> np.ndarray:
    """Per-pixel summed image of one glycan class (``Oligomannose`` …), as a fraction of the
    total glycan image when ``fraction`` (so it compares between pixels) or as raw summed
    intensity."""
    tot = None
    sel = None
    for mz, c in zip(features_mz, comps):
        if c is None or not c.cls:
            continue
        img = np.clip(np.asarray(ds.ion_image(mz, ppm=ppm, **ion_kw), dtype=float), 0, None)
        tot = img if tot is None else tot + img
        if c.cls == glycan_class:
            sel = img if sel is None else sel + img
    if tot is None:
        raise ValueError("no glycan features in the feature list")
    if sel is None:
        sel = np.zeros_like(tot)
    if not fraction:
        return sel
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(tot > 0, sel / tot, np.nan)


# --------------------------------------------------------------------------- #
# Feature-set → compositions (the annotator step every analysis entry runs)
# --------------------------------------------------------------------------- #

def feature_compositions(mzs: Sequence[float], mode: str = "positive", ppm: float = 5.0,
                         db: Sequence[Lipid] | None = None, **db_kw) -> list[Composition | None]:
    """Composition per m/z, from the top-ranked glycan match at ``ppm`` in ``mode``
    (``None`` where nothing matches or the best hit is not a glycan). ``db`` defaults to
    :func:`build_glycan_database` with ``**db_kw`` (``species``, ``derivatization`` …). A
    mixed lipid + glycan database is fine: non-glycan top hits simply give ``None``."""
    from .match import Annotator
    if db is None:
        db = build_glycan_database(**db_kw)
    ann = Annotator(mode=mode, ppm_tol=float(ppm), db=list(db))
    out: list[Composition | None] = []
    for mz in mzs:
        cs = ann.annotate_mz(float(mz))
        out.append(parse_composition(cs[0].lipid.name) if cs else None)
    return out


# --------------------------------------------------------------------------- #
# Group summaries and A-vs-B comparison of the readouts
# --------------------------------------------------------------------------- #

def readout_matrix(X, comps: Sequence[Composition | None], *, index=None, **kw) -> pd.DataFrame:
    """Trait indices + flux ratios per row of ``X`` as one numeric matrix (the columns the
    group summary and the A-vs-B comparison work on). ``attrs['edges']`` documents the flux
    columns and ``attrs['help']`` every column."""
    t = trait_indices(X, comps, index=index)
    f = flux_ratios(X, comps, index=index, **kw)
    out = pd.concat([t, f], axis=1)
    out.attrs["edges"] = f.attrs.get("edges", [])
    hlp = dict(TRAIT_INDEX_HELP)
    for e in f.attrs.get("edges", []):
        hlp[e["column"]] = (f"log2({e['product']} / {e['substrate']}) — {e['enzyme']} "
                            f"throughput ({e['family']})" + (f"; {e['note']}" if e["note"] else ""))
    out.attrs["help"] = hlp
    return out


def group_summary(R: pd.DataFrame, labels, names: Sequence[str], *, stat: str = "median") -> pd.DataFrame:
    """Per-group summary of a per-pixel readout matrix ``R`` (rows = pixels): one row per
    readout, one column per group (``stat`` = ``median`` / ``mean`` over the group's pixels
    with a finite value), plus ``n_pixels`` and a ``what`` column with the readout's help
    text. ``labels`` are per-pixel group ids (>= 0; -1 = unassigned) aligned to ``names``."""
    labels = np.asarray(labels)
    rows = {}
    npx = {}
    for gid, nm in enumerate(names):
        m = labels == gid
        if not m.any():
            continue
        sub = R[m]
        rows[nm] = sub.median(axis=0) if stat == "median" else sub.mean(axis=0)
        npx[nm] = int(m.sum())
    out = pd.DataFrame(rows)
    out.index.name = "readout"
    out.insert(0, "what", [R.attrs.get("help", {}).get(c, "") for c in out.index])
    out.attrs["n_pixels"] = npx
    out.attrs["stat"] = stat
    out.attrs["edges"] = R.attrs.get("edges", [])
    return out


def compare_readouts(R: pd.DataFrame, mask_a, mask_b, *, a_label: str = "Group A",
                     b_label: str = "Group B", samples=None, method: str = "mwu") -> pd.DataFrame:
    """A-vs-B statistics for every readout column of ``R`` (rows = pixels or samples).

    Runs :func:`smile_msi.spatial._two_group_table` — the exact rank-based AUC (> 0.5 ⇒ higher
    in B), the chosen test, BH q-values and the ``samples`` pseudoreplication summary — per
    column over the rows where that column is finite (a readout is NaN where its denominator
    had no signal, and those pixels must not enter the ranks as zeros). ``n_A``/``n_B`` report
    the units that entered each test. For the log2 flux columns ``log2_fc`` is a difference of
    already-logged ratios and is reported as ``delta`` instead; fractions keep the fold change.
    Result carries ``attrs['help']`` / ``['edges']`` from ``R``."""
    from .spatial import _two_group_table
    a = np.asarray(mask_a, dtype=bool)
    b = np.asarray(mask_b, dtype=bool)
    if samples is not None:
        samples = np.asarray(samples)
    parts = []
    flux_cols = {e["column"] for e in R.attrs.get("edges", [])}
    for col in R.columns:
        if col in ("n_glycans",):
            continue
        v = np.asarray(R[col], dtype=float)
        ok = np.isfinite(v)
        aa, bb = a & ok, b & ok
        na, nb = int(aa.sum()), int(bb.sum())
        if na == 0 or nb == 0:
            parts.append(pd.DataFrame({"readout": [col], "n_A": [na], "n_B": [nb]}))
            continue
        try:
            with np.errstate(invalid="ignore", divide="ignore"):   # log2 FC of a signed flux
                df = _two_group_table(v[ok][:, None], aa[ok], bb[ok], "readout",
                                      np.array([col], dtype=object), a_label, b_label,
                                      None if samples is None else samples[ok], method)
        except ValueError:
            parts.append(pd.DataFrame({"readout": [col], "n_A": [na], "n_B": [nb]}))
            continue
        df.insert(1, "n_A", df.attrs.get("n_a", na))
        df.insert(2, "n_B", df.attrs.get("n_b", nb))
        if col in flux_cols:
            df["delta"] = df["mean_B"] - df["mean_A"]
            df["log2_fc"] = np.nan
        parts.append(df)
    out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["readout"])
    if "p_value" in out.columns:
        from .spatial import _bh_fdr
        p = np.asarray(out["p_value"], dtype=float)
        q = np.full_like(p, np.nan)
        fin = np.isfinite(p)
        if fin.any():
            q[fin] = _bh_fdr(p[fin])
        out["q_value"] = q                       # one BH pass over all readouts, not per column
        out = out.sort_values("p_value", na_position="last").reset_index(drop=True)
    out.insert(1, "what", [R.attrs.get("help", {}).get(c, "") for c in out["readout"]])
    out.attrs["a_label"], out.attrs["b_label"] = a_label, b_label
    out.attrs["unit"] = "sample" if samples is not None else "pixel"
    out.attrs["test"] = method
    out.attrs["kind"] = "glycan"
    out.attrs["edges"] = R.attrs.get("edges", [])
    out.attrs["help"] = R.attrs.get("help", {})
    return out


# --------------------------------------------------------------------------- #
# Cohort: sample × feature table → sample × readout table
# --------------------------------------------------------------------------- #

def cohort_readouts(table: pd.DataFrame, comps: Sequence[Composition | None] | None = None, *,
                    mode: str = "positive", ppm: float = 5.0, db=None, **kw) -> pd.DataFrame:
    """Trait indices and flux ratios per cohort sample from a sample × feature table
    (:func:`smile_msi.cohort.batch_feature_table` / :func:`~smile_msi.cohort.pseudobulk_table`:
    a ``group`` column then one ``mz_…`` column per target). ``comps`` is the composition per
    feature column; when omitted the columns' m/z are matched with
    :func:`feature_compositions` (``mode``/``ppm``/``db``). Returns a table indexed like
    ``table`` with the ``group`` column first, then one column per readout, suitable for
    :func:`compare_readouts` with ``mask_a = out.group == A``. Missing intensities count as 0
    (below detection)."""
    from .cohort import targets_from_columns
    feat_cols = [c for c in table.columns if c != "group"]
    if comps is None:
        mzs = table.attrs.get("targets") or targets_from_columns(feat_cols)
        comps = feature_compositions(mzs, mode=mode, ppm=ppm, db=db, **kw)
    X = np.nan_to_num(np.asarray(table[feat_cols], dtype=float), nan=0.0)
    R = readout_matrix(X, comps, index=table.index)
    if "group" in table.columns:
        R.insert(0, "group", table["group"].values)
    R.attrs["compositions"] = [c.label if c else "" for c in comps]
    return R
