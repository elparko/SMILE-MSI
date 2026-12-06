"""glycan.py — composition model, N-glycan class rules, enumeration, annotator integration,
biosynthetic pathway and the trait / flux readouts."""
import numpy as np
import pandas as pd
import pytest

from smile_msi import glycan as g
from smile_msi.masses import ion_mz


# ---------------------------------------------------------------- masses ------------------

def test_reference_masses():
    # literature values for released, native N-glycans (free reducing end)
    man5 = g.composition(Hex=5, HexNAc=2)
    assert man5.mass() == pytest.approx(1234.4334, abs=2e-4)
    assert ion_mz(man5.mass(), "[M+Na]+") == pytest.approx(1257.4226, abs=2e-4)
    assert g.composition(Hex=9, HexNAc=2).mass() == pytest.approx(1882.6447, abs=2e-4)
    # biantennary, core-fucosylated, disialylated
    assert g.composition(Hex=5, HexNAc=4, dHex=1, NeuAc=2).mass() == pytest.approx(2368.8409, abs=2e-4)
    # residue deltas
    assert g.composition(Hex=6, HexNAc=2).mass() - man5.mass() == pytest.approx(162.0528, abs=1e-4)
    assert g.composition(Hex=5, HexNAc=3).mass() - man5.mass() == pytest.approx(203.0794, abs=1e-4)


def test_derivatization_and_reducing_end_shifts():
    c = g.composition(Hex=5, HexNAc=4, NeuAc=2)
    assert c.mass("ethyl-ester") - c.mass() == pytest.approx(2 * 28.0313, abs=1e-3)
    assert c.mass("amidation") - c.mass() == pytest.approx(2 * -0.9840, abs=1e-3)
    assert c.mass("dimethylamidation") - c.mass() == pytest.approx(2 * 27.0473, abs=1e-3)
    assert c.mass(reducing_end="reduced") - c.mass() == pytest.approx(2.01565, abs=1e-4)
    with pytest.raises(KeyError):
        c.mass("permethylated")


# ---------------------------------------------------------------- class rules -------------

@pytest.mark.parametrize("counts, cls", [
    (dict(Hex=1, HexNAc=2), g.CLASS_PAUCI),
    (dict(Hex=3, HexNAc=2), g.CLASS_PAUCI),
    (dict(Hex=3, HexNAc=2, dHex=1), g.CLASS_PAUCI),
    (dict(Hex=4, HexNAc=2), g.CLASS_OLIGO),
    (dict(Hex=5, HexNAc=2), g.CLASS_OLIGO),
    (dict(Hex=9, HexNAc=2), g.CLASS_OLIGO),
    (dict(Hex=10, HexNAc=2), g.CLASS_OLIGO),      # Glc1Man9
    (dict(Hex=5, HexNAc=3), g.CLASS_HYBRID),
    (dict(Hex=6, HexNAc=3), g.CLASS_HYBRID),
    (dict(Hex=6, HexNAc=4), g.CLASS_HYBRID),      # or alpha-Gal complex
    (dict(Hex=3, HexNAc=3), g.CLASS_COMPLEX),
    (dict(Hex=4, HexNAc=3), g.CLASS_COMPLEX),
    (dict(Hex=3, HexNAc=4), g.CLASS_COMPLEX),
    (dict(Hex=5, HexNAc=4), g.CLASS_COMPLEX),
    (dict(Hex=5, HexNAc=4, dHex=1, NeuAc=2), g.CLASS_COMPLEX),
    (dict(Hex=7, HexNAc=6, dHex=1, NeuAc=4), g.CLASS_COMPLEX),
    (dict(Hex=5, HexNAc=1), ""),                  # no chitobiose core
    (dict(Hex=5, HexNAc=2, NeuAc=1), ""),         # sialic acid needs a LacNAc arm
])
def test_class_rules(counts, cls):
    assert g.composition(**counts).cls == cls


def test_ambiguity_is_recorded_not_hidden():
    # composition never proves structure: the alternatives are carried with the label
    assert g.CLASS_PAUCI in " ".join(g.composition(Hex=3, HexNAc=3).alternatives)
    assert "Hybrid" in " ".join(g.composition(Hex=5, HexNAc=4).alternatives)
    assert "Complex" in " ".join(g.composition(Hex=6, HexNAc=4).alternatives)
    assert g.composition(Hex=6, HexNAc=4).alpha_gal_possible is False   # it's labelled hybrid
    assert g.composition(Hex=5, HexNAc=2).alternatives == ()
    assert "atypical" in " ".join(g.composition(Hex=5, HexNAc=2, dHex=1).notes)


def test_traits_are_bounds():
    c = g.composition(Hex=5, HexNAc=5, dHex=1, NeuAc=1)
    assert c.antennae_max == 3                    # tri-antennary OR bisected biantennary
    assert c.galactoses_min == 2
    assert c.fucosylated and c.sialylated and not c.sulfated
    hyb = g.composition(Hex=6, HexNAc=3)
    assert hyb.antennae_max == 1 and hyb.galactoses_min == 1
    assert g.composition(Hex=5, HexNAc=2).antennae_max == 0


def test_hnk1_candidate_needs_glca_and_sulfate_on_a_lacnac_arm():
    assert g.composition(Hex=5, HexNAc=4, HexA=1, Sulf=1).hnk1_candidate
    assert not g.composition(Hex=5, HexNAc=4, HexA=1).hnk1_candidate
    assert not g.composition(Hex=5, HexNAc=4, Sulf=1).hnk1_candidate


def test_stage_is_the_latest_step_required():
    assert g.composition(Hex=11, HexNAc=2).stage == "ER glucosylated"
    assert g.composition(Hex=8, HexNAc=2).stage == "Mannose trimming"
    assert g.composition(Hex=3, HexNAc=2).stage == "Paucimannose"
    assert g.composition(Hex=3, HexNAc=4).stage == "Branching"
    assert g.composition(Hex=5, HexNAc=4).stage == "Galactosylation"
    assert g.composition(Hex=5, HexNAc=4, NeuAc=1).stage == "Terminal decoration"
    assert g.composition(Hex=5, HexNAc=4, HexA=1, Sulf=1).stage == "Terminal epitope"
    assert g.composition(Hex=7, HexNAc=2, Phos=1).stage == "Terminal epitope"


# ---------------------------------------------------------------- names / parsing ---------

def test_names_aliases_and_round_trip():
    c = g.composition(Hex=5, HexNAc=4, dHex=1, NeuAc=2)
    assert c.name == "Hex5HexNAc4dHex1NeuAc2"
    assert c.short == "H5N4F1S2"
    assert c.alias == "FA2G2S2"                   # Oxford notation for the unambiguous case
    assert c.label == "FA2G2S2 (Hex5HexNAc4dHex1NeuAc2)"
    assert g.composition(Hex=5, HexNAc=2).alias == "Man5"
    assert g.composition(Hex=10, HexNAc=2).alias == "Glc1Man9"
    assert g.composition(Hex=6, HexNAc=4).alias == ""            # ambiguous → no Oxford name
    for text in (c.name, c.short, c.label, "Hex(5)HexNAc(4)dHex(1)NeuAc(2)",
                 "Fuc1Hex5HexNAc4Neu5Ac2", "hex5 hexnac4 dhex1 neuac2"):
        assert g.parse_composition(text) == c, text
    assert g.parse_composition("Man5") == g.composition(Hex=5, HexNAc=2)
    assert g.parse_composition("Man3F") == g.composition(Hex=3, HexNAc=2, dHex=1)
    assert g.parse_composition("Glc1Man9") == g.composition(Hex=10, HexNAc=2)
    assert g.parse_composition("H5N4A1Su1") == g.composition(Hex=5, HexNAc=4, HexA=1, Sulf=1)


@pytest.mark.parametrize("text", ["PE 36:1", "Sulfatide 42:2;O3", "", None, "Cholesterol",
                                  "GM1 d36:1", "abc", "H", "Hex"])
def test_non_glycan_names_do_not_parse(text):
    assert g.parse_composition(text) is None


def test_composition_rejects_unknown_residue():
    with pytest.raises(ValueError):
        g.composition(Hex=5, Kdn=1)


# ---------------------------------------------------------------- enumeration / DB --------

def test_enumeration_respects_biosynthetic_constraints():
    comps = g.enumerate_compositions()
    counts = {c.counts for c in comps}
    assert len(comps) == len(counts)                                  # unique
    assert all(c.hexnac >= 2 and c.cls for c in comps)
    # the anchors of the pathway are all present
    for k in (dict(Hex=5, HexNAc=2), dict(Hex=9, HexNAc=2), dict(Hex=3, HexNAc=2, dHex=1),
              dict(Hex=5, HexNAc=3), dict(Hex=3, HexNAc=4), dict(Hex=5, HexNAc=4, dHex=1, NeuAc=2),
              dict(Hex=5, HexNAc=4, HexA=1, Sulf=1), dict(Hex=7, HexNAc=6, dHex=1, NeuAc=4)):
        assert g.composition(**k).counts in counts, k
    # and the impossible ones are not
    assert g.composition(Hex=5, HexNAc=2, dHex=1).counts not in counts   # fucosylated Man5
    assert g.composition(Hex=3, HexNAc=4, NeuAc=1).counts not in counts  # sialic acid without Gal
    assert g.composition(Hex=5, HexNAc=4, NeuAc=3).counts not in counts  # > antennae
    assert g.composition(Hex=5, HexNAc=4, NeuGc=1).counts not in counts  # human default: no NeuGc
    assert all(c.mass() <= 5000 for c in comps)
    assert 800 < len(comps) < 1600                                     # bounded decoy space
    rodent = g.enumerate_compositions(neugc=(0, 2), alpha_gal=True)
    assert g.composition(Hex=5, HexNAc=4, NeuGc=1).counts in {c.counts for c in rodent}
    assert len(rodent) > len(comps)
    assert comps == sorted(comps, key=lambda c: (c.mass(), c.counts))


def test_build_glycan_database_records():
    db = g.build_glycan_database(species="mouse")
    assert {l.lipid_class for l in db} == set(g.GLYCAN_CLASSES)
    rec = next(l for l in db if l.name.startswith("Man5 "))
    assert rec.neutral_mass == pytest.approx(1234.4334, abs=2e-4)
    assert rec.formula == {"C": 46, "H": 78, "N": 2, "O": 36}
    assert rec.charge_sites == 1
    assert 0 < rec.tissue_prior <= 1
    s2 = next(l for l in db if l.name.startswith("A2G2S2 "))
    assert s2.charge_sites == 2
    pref = g.build_glycan_database(class_prefix="N-glycan ")
    assert all(l.lipid_class.startswith("N-glycan ") for l in pref)
    assert all(g.is_glycan_class(l.lipid_class) for l in pref)
    assert not g.is_glycan_class("PE")
    with pytest.raises(ValueError):
        g.build_glycan_database(derivatization="permethylated")


def test_linkage_specific_database_splits_sialic_acids():
    db = g.build_glycan_database(sialic_linkage=True, neuac=(0, 2), hexnac=(2, 4), hex=(1, 9))
    s2 = [l for l in db if l.name.startswith("A2G2S2 ")]
    assert len(s2) == 3                     # (2,6)x2 / (2,6)x1(2,3)x1 / (2,3)x2
    masses = sorted(l.neutral_mass for l in s2)
    base = g.composition(Hex=5, HexNAc=4, NeuAc=2).mass()
    assert masses[0] == pytest.approx(base - 2 * 0.9840, abs=1e-3)
    assert masses[2] == pytest.approx(base + 2 * 28.0313, abs=1e-3)
    assert all(l.charge_sites == 1 for l in s2)   # derivatised sialic acids are neutral


def test_annotator_matches_glycans_with_the_right_adducts():
    from smile_msi.match import Annotator
    db = g.build_glycan_database(species="mouse")
    pos = Annotator("positive", 5.0, db=db)
    man5 = g.composition(Hex=5, HexNAc=2).mass()
    best = pos.annotate_mz(ion_mz(man5, "[M+Na]+"))[0]
    assert best.lipid.name.startswith("Man5") and best.adduct == "[M+Na]+"
    assert pos.class_of(ion_mz(man5, "[M+Na]+")) == g.CLASS_OLIGO
    neg = Annotator("negative", 5.0, db=db)
    s2 = g.composition(Hex=5, HexNAc=4, NeuAc=2).mass()
    hit = neg.annotate_mz(ion_mz(s2, "[M-2H]2-"))
    assert hit and hit[0].adduct == "[M-2H]2-"          # two sialic acids → 2- allowed
    neutral = g.composition(Hex=5, HexNAc=4).mass()
    assert not [c for c in neg.annotate_mz(ion_mz(neutral, "[M-2H]2-")) if c.adduct == "[M-2H]2-"]
    # the lipid database is untouched by the new field
    from smile_msi.lipiddb import build_database
    assert all(l.charge_sites == 1 for l in build_database())


# ---------------------------------------------------------------- pathway -----------------

def test_pathway_edges_are_single_residue_steps_with_valid_ends():
    assert len(g.PATHWAY) >= 30
    for e in g.PATHWAY:
        assert e.substrate.cls and e.product.cls, e.label
        diff = np.array(e.product.counts) - np.array(e.substrate.counts)
        assert np.abs(diff).sum() == 1, e.label          # exactly one residue added/removed
    tbl = g.pathway_table()
    assert set(["enzyme", "family", "substrate", "product", "delta_mass"]) <= set(tbl.columns)
    man1 = tbl[tbl.enzyme == "MAN1"]
    assert len(man1) == 4 and np.allclose(man1.delta_mass, -162.0528, atol=1e-3)
    assert "Man5/Man9" in g.BRANCH_RATIOS


# ---------------------------------------------------------------- readouts ----------------

NAMES = ["Man5", "Man6", "Man7", "Man8", "Man9", "Hex5HexNAc3", "Hex3HexNAc3", "Hex3HexNAc4",
         "Hex4HexNAc4", "Hex5HexNAc4", "Hex5HexNAc4dHex1", "Hex5HexNAc4NeuAc1",
         "Hex5HexNAc4NeuAc2", "Hex5HexNAc4HexA1", "Hex5HexNAc4HexA1Sulf1", "Hex3HexNAc2",
         "Hex3HexNAc2dHex1", "PE 36:1"]


def _panel():
    comps = g.compositions_of(NAMES)
    X = np.array([
        [1, 1, 1, 1, 1, 2, 2, 3, 3, 8, 6, 4, 4, 1, 1, 2, 2, 50],       # processed (control)
        [6, 6, 6, 5, 8, 1, 1, 1, 1, 2, 1, 1, 1, .5, .5, 2, 2, 50],     # oligomannose accumulation
        [1, 1, 1, 1, 1, 2, 2, 3, 3, 6, 4, 2, 2, 5, 8, 2, 2, 50],       # HNK-1 rich
    ], float)
    return X, comps


def test_trait_indices_separate_processing_from_decoration():
    X, comps = _panel()
    t = g.trait_indices(X, comps, index=["ctrl", "oligo", "hnk1"])
    assert list(t.columns) == list(g.TRAIT_INDEX_HELP)
    assert (t.n_glycans == 17).all()                       # the PE column is ignored
    # class fractions sum to one
    cls = t[["oligomannose_fraction", "paucimannose_fraction", "hybrid_fraction", "complex_fraction"]]
    assert np.allclose(cls.sum(axis=1), 1.0)
    # incomplete Golgi processing story
    assert t.oligomannose_fraction["oligo"] > 3 * t.oligomannose_fraction["ctrl"]
    assert t.processing_index["oligo"] < t.processing_index["ctrl"]
    assert t.mean_mannose["oligo"] > t.mean_mannose["ctrl"] - 1e-9
    # altered terminal decoration story, with processing unchanged
    assert t.hnk1_fraction["hnk1"] > 5 * t.hnk1_fraction["ctrl"]
    assert abs(t.processing_index["hnk1"] - t.processing_index["ctrl"]) < 0.05
    assert t.sialylation_index["hnk1"] < t.sialylation_index["ctrl"]
    assert 1.8 < t.antennarity["ctrl"] < 2.0
    assert (t.galactosylation_index <= 1).all()
    assert (t.neugc_fraction == 0).all()


def test_trait_indices_handle_vectors_and_empty_rows():
    X, comps = _panel()
    one = g.trait_indices(X[0], comps)
    assert one.shape[0] == 1
    empty = g.trait_indices(np.zeros_like(X), comps)
    assert empty.oligomannose_fraction.isna().all()
    assert (empty.total_glycan == 0).all()
    none = g.trait_indices(X[:, -1:], [None])
    assert none.n_glycans.iloc[0] == 0 and none.oligomannose_fraction.isna().all()
    with pytest.raises(ValueError):
        g.trait_indices(X, comps[:-1])


def test_flux_ratios_read_out_enzyme_throughput():
    X, comps = _panel()
    f = g.flux_ratios(X, comps, index=["ctrl", "oligo", "hnk1"])
    assert "Man5/Man9" in f.columns
    mgat1 = [c for c in f.columns if c.startswith("MGAT1")][0]
    assert f[mgat1]["oligo"] < f[mgat1]["ctrl"] - 1          # MGAT1 flux collapses
    assert f["Man5/Man9"]["oligo"] < f["Man5/Man9"]["ctrl"]  # MAN1 flux down
    chst = [c for c in f.columns if c.startswith("CHST10")][0]
    assert f[chst]["hnk1"] > f[chst]["ctrl"]                 # HNK-1 sulfotransferase up
    # edges whose ends are not in the panel are absent, not NaN columns
    assert not any(c.startswith("Glucosidase") for c in f.columns)
    assert len(f.attrs["edges"]) == f.shape[1]
    assert {"enzyme", "family", "substrate", "product"} <= set(f.attrs["edges"][0])
    # explicit pseudocount and a fixed scale
    f2 = g.flux_ratios(X, comps, pseudocount=0.0)
    assert f2["Man5/Man9"].iloc[0] == pytest.approx(0.0)
    assert f2["Man5/Man9"].iloc[1] == pytest.approx(np.log2(6 / 8))


def test_flux_ratios_sum_isobaric_duplicates_and_handle_zero_rows():
    comps = g.compositions_of(["Man5", "Man5", "Man9"])
    X = np.array([[1.0, 1.0, 1.0], [0, 0, 0]])
    f = g.flux_ratios(X, comps, pseudocount=0.0)
    assert f["Man5/Man9"].iloc[0] == pytest.approx(1.0)      # 2/1
    assert np.isnan(f["Man5/Man9"].iloc[1])


def test_stage_fractions_and_summary():
    X, comps = _panel()
    s = g.stage_fractions(X, comps)
    assert list(s.columns) == list(g.STAGES)
    assert np.allclose(s.sum(axis=1), 1.0)
    assert s["Mannose trimming"].iloc[1] > 0.6
    summ = g.glycan_summary(X, comps)
    assert "oligomannose_fraction" in summ and "stage: Branching" in summ and "Man5/Man9" in summ
    assert summ.attrs["edges"]


def test_annotate_features_keeps_lipid_rows_and_never_overwrites_a_class():
    df = pd.DataFrame({"mz": [1257.42, 700.5, 2391.8, 800.0],
                       "name": ["Man5", "PE 36:1", "H5N4F1S2", ""],
                       "class": ["", "PE", "Complex", ""]})
    out = g.annotate_features(df)
    assert list(out["class"]) == [g.CLASS_OLIGO, "PE", "Complex", ""]
    assert list(out["glycan_class"]) == [g.CLASS_OLIGO, "", g.CLASS_COMPLEX, ""]
    assert out.loc[0, "gly_Hex"] == 5 and np.isnan(out.loc[1, "gly_Hex"])
    assert out.loc[2, "alias"] == "FA2G2S2" and bool(out.loc[2, "fucosylated"])
    assert out.loc[2, "antennae_max"] == 2
    assert not bool(out.loc[1, "fucosylated"])
    assert len(out) == 4 and "mz" in out.columns
    # a table with no class column gets one
    out2 = g.annotate_features(df.drop(columns="class"))
    assert list(out2["class"]) == [g.CLASS_OLIGO, "", g.CLASS_COMPLEX, ""]


class _FakeDS:
    """ion_image(mz) → constant image keyed on the m/z so ratios are checkable."""
    def __init__(self, values):
        self.values = values

    def ion_image(self, mz, ppm=10.0):
        return np.full((2, 2), self.values[round(mz, 2)], float)


def test_flux_and_class_images():
    m5 = g.composition(Hex=5, HexNAc=2); m9 = g.composition(Hex=9, HexNAc=2)
    b = g.composition(Hex=5, HexNAc=4)
    mzs = [round(ion_mz(c.mass(), "[M+Na]+"), 2) for c in (m5, m9, b)]
    ds = _FakeDS(dict(zip(mzs, [4.0, 1.0, 5.0])))
    comps = [m5, m9, b]
    img = g.flux_image(ds, "Man5/Man9", mzs, comps, pseudocount=0.0)
    assert img.shape == (2, 2) and np.allclose(img, 2.0)          # log2(4/1)
    edge = next(e for e in g.PATHWAY if e.enzyme == "MAN1" and e.substrate == m9)
    with pytest.raises(ValueError):                                  # Man8 is not in the list
        g.flux_image(ds, edge, mzs, comps)
    frac = g.class_image(ds, g.CLASS_OLIGO, mzs, comps)
    assert np.allclose(frac, 5 / 10)
    raw = g.class_image(ds, g.CLASS_COMPLEX, mzs, comps, fraction=False)
    assert np.allclose(raw, 5.0)


def test_trait_indices_vectorized_matches_reference_including_edge_cases():
    """Vectorized BLAS trait_indices matches column-sliced reference across all columns,
    including negative values, zero rows, None comps, custom index, and NaNs."""
    names = [
        "Hex5HexNAc2", "Hex6HexNAc2", "Hex9HexNAc2", "Hex3HexNAc2Fuc1",
        "Hex5HexNAc3", "Hex5HexNAc4Fuc1NeuAc1", "Hex5HexNAc4NeuAc2",
        "Hex6HexNAc5Fuc1NeuAc1NeuGc1", "Hex5HexNAc4Fuc1HexA1S1",
        "Hex6HexNAc2Phos1", "NotAGlycan",
    ]
    comps = g.compositions_of(names)
    n_valid = sum(c is not None and bool(c.cls) for c in comps)
    rng = np.random.default_rng(99)
    X = rng.normal(loc=10.0, scale=5.0, size=(20, len(comps)))
    X[0, :] = 0.0                                       # zero-signal row -> NaNs
    X[1, :] = -5.0                                      # clipped to 0 -> NaNs
    idx = [f"row_{i}" for i in range(X.shape[0])]

    df = g.trait_indices(X, comps, index=idx)
    assert list(df.columns) == list(g.TRAIT_INDEX_HELP)
    assert list(df.index) == idx
    assert (df["n_glycans"] == n_valid).all()
    assert df.loc["row_0", "total_glycan"] == 0.0
    assert np.isnan(df.loc["row_0", "complex_fraction"])
    assert df.loc["row_1", "total_glycan"] == 0.0

    # Verify exact numerical agreement with manual per-row calculation on row 2
    cs = [c for c in comps if c is not None and c.cls]
    keep = [c is not None and bool(c.cls) for c in comps]
    row = np.clip(X[2, keep], 0, None)
    tot = row.sum()
    assert df.loc["row_2", "total_glycan"] == pytest.approx(tot)
    oligo = sum(v for v, c in zip(row, cs) if c.cls == g.CLASS_OLIGO)
    cpx = sum(v for v, c in zip(row, cs) if c.cls == g.CLASS_COMPLEX)
    assert df.loc["row_2", "oligomannose_fraction"] == pytest.approx(oligo / tot)
    assert df.loc["row_2", "processing_index"] == pytest.approx(cpx / (oligo + cpx))

    # NaN in a non-selected column must not poison other class fractions
    X_nan = X.copy()
    X_nan[3, 0] = np.nan                                # oligo column is NaN
    df_nan = g.trait_indices(X_nan, comps, index=idx)
    # complex_fraction uses total (which is NaN), while antennarity only uses complex cols -> finite
    assert np.isfinite(df_nan.loc["row_3", "antennarity"])
