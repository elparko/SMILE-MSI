"""Tests for companion-ion co-localization (smile_msi.companions) and its wiring into the
annotator: the fixed companion offsets, image correlation of present companions, the
in-source fragment flag, the adduct-choosing re-rank, the feature-list columns, and the
target-decoy FDR bonus. Headless: a FakeDS serves hand-built ion images."""
import numpy as np
import pytest

from smile_msi import annotate, companions
from smile_msi.lipiddb import Lipid
from smile_msi.masses import ADDUCTS
from smile_msi.match import Annotator

MZ = 742.5392
D_CL = ADDUCTS["[M+Cl]-"] - ADDUCTS["[M-H]-"]          # [M-H]- -> [M+Cl]- offset (+35.9767)
D_H2O = companions.NEUTRAL_LOSSES["-H2O"].mass
D_SER = companions.NEUTRAL_LOSSES["-serine"].mass
PS_F = {"C": 44, "H": 78, "N": 1, "O": 10, "P": 1}              # PS 38:4
PA_F = {"C": 41, "H": 73, "O": 8, "P": 1}                        # PA 38:4 = PS - C3H5NO2


def _neutral_for(adduct, mz):
    return mz - ADDUCTS[adduct]


class FakeDS:
    """Ion images keyed by m/z (within 0.01). Unknown m/z give a flat zero image."""

    def __init__(self, images):
        self.images = images
        self.n = len(next(iter(images.values())))

    def ion_vector(self, mz, tol_ppm=50.0, norm="tic"):
        for k, v in self.images.items():
            if abs(k - mz) < 0.01:
                return np.asarray(v, float)
        return np.zeros(self.n)


rng = np.random.default_rng(0)
SHAPE = np.concatenate([np.linspace(0, 1, 40), np.linspace(1, 0, 40)]) + 0.05
OTHER = rng.random(80)


@pytest.fixture
def no_morans(monkeypatch):
    """Moran's I needs a real dataset's feature matrix; the FakeDS has none."""
    from smile_msi import spatial
    monkeypatch.setattr(spatial, "spatial_autocorrelation",
                        lambda ds, peaks, **kw: {"mz": list(peaks),
                                                 "morans_i": [0.0] * len(peaks)})


def test_companion_deltas_negative_base_ion():
    d = dict(companions.companion_deltas("[M-H]-", "negative"))
    assert "[M-H]-" not in d
    assert d["[M+Cl]-"] == pytest.approx(D_CL)
    assert d["-H2O"] == pytest.approx(-D_H2O)
    assert "[M-2H]2-" not in d                        # multiply-charged siblings skipped
    assert "[M-CH3]-" not in d                        # one CH2 away: the homolog, not a sibling
    assert "[M-H]-" not in dict(companions.companion_deltas("[M-CH3]-", "negative"))


def test_companion_deltas_empty_for_multiply_charged_and_unknown():
    assert companions.companion_deltas("[M-2H]2-", "negative") == []
    assert companions.companion_deltas("[M+X]-", "negative") == []


def test_class_specific_losses_follow_the_parent_class_and_ion():
    """A class loss is looked up only from a parent of that class: PS minus the serine
    residue is PA, but a PE candidate one CO2 above a PS mass must not collect it. The
    PC/SM choline loss is seen from the demethylated ion only; PC-O counts as PC."""
    base = dict(companions.companion_deltas("[M-H]-", "negative"))
    assert "-H2O" in base and "-serine" not in base and "-C4H9N" not in base
    ps = dict(companions.companion_deltas("[M-H]-", "negative", "PS"))
    assert ps["-serine"] == pytest.approx(-D_SER)
    assert "-serine" not in dict(companions.companion_deltas("[M-H]-", "negative", "PE"))
    assert "-hexose" in dict(companions.companion_deltas("[M-H]-", "negative", "HexCer"))
    assert "-hexose" not in dict(companions.companion_deltas("[M-H]-", "negative", "PI"))
    assert "-NeuAc" in dict(companions.companion_deltas("[M-H]-", "negative", "GD1"))
    pc = dict(companions.companion_deltas("[M-CH3]-", "negative", "PC-O"))
    assert pc["-C4H9N"] == pytest.approx(-companions.NEUTRAL_LOSSES["-C4H9N"].mass)
    assert "-C4H9N" not in dict(companions.companion_deltas("[M+CH3COO]-", "negative", "PC"))
    for loss in companions.NEUTRAL_LOSSES.values():
        assert abs(loss.mass - 14.01565) > companions._HOMOLOG_TOL


def test_fragment_flag_applies_class_losses_from_documented_parents_only():
    parent, frag = MZ, MZ - D_SER
    ds = FakeDS({parent: SHAPE, frag: SHAPE * 0.4})
    peaks = [{"mz": parent, "intensity": 100.0}, {"mz": frag, "intensity": 40.0}]
    flag = lambda parents: companions.flag_in_source_fragments(ds, peaks, image_ppm=50.0,
                                                               parents=parents)
    assert flag(None) == {}                                        # no parent classes known
    assert flag({round(parent, 4): ("PE", "[M-H]-")}) == {}        # PE does not lose serine
    out = flag({round(parent, 4): ("PS", "[M-H]-")})
    assert out[frag].startswith("-serine fragment of")
    assert flag({round(frag, 4): ("PA", "[M-H]-")}) == {}          # parent itself unannotated


def test_companion_evidence_counts_only_colocalized_companions():
    ds = FakeDS({MZ: SHAPE, MZ + D_CL: SHAPE * 3, MZ - D_H2O: OTHER})
    peaks = np.sort([MZ, MZ + D_CL, MZ - D_H2O, 500.0])
    ev = companions.companion_evidence(ds, MZ, "[M-H]-", "negative", peaks,
                                       match_ppm=5.0, image_ppm=50.0, norm="tic", cache={})
    labels = {lab: r for lab, _m, r in ev["found"]}
    assert labels["[M+Cl]-"] == pytest.approx(1.0)
    assert labels["-H2O"] < companions.COMPANION_MIN_R
    assert ev["n_colocalized"] == 1
    assert ev["r_max"] == pytest.approx(1.0)


def test_companion_evidence_without_dataset_is_presence_only():
    peaks = np.sort([MZ, MZ + D_CL])
    ev = companions.companion_evidence(None, MZ, "[M-H]-", "negative", peaks)
    assert [lab for lab, _m, _r in ev["found"]] == ["[M+Cl]-"]
    assert ev["r_max"] != ev["r_max"]                  # NaN
    assert ev["n_colocalized"] == 0


def test_image_correlation_cache_is_pairwise_and_symmetric():
    ds = FakeDS({MZ: SHAPE, MZ + D_CL: SHAPE * 2})
    cache = {}
    r1 = companions.image_correlation(ds, MZ, MZ + D_CL, 50.0, "tic", cache)
    r2 = companions.image_correlation(ds, MZ + D_CL, MZ, 50.0, "tic", cache)
    assert r1 == pytest.approx(1.0) and r2 == pytest.approx(1.0)
    assert len(cache) == 1


def test_flag_in_source_fragments_needs_intensity_and_shared_image():
    parent, frag = MZ, MZ - D_H2O
    ds_same = FakeDS({parent: SHAPE, frag: SHAPE * 0.4})
    peaks = [{"mz": parent, "intensity": 100.0}, {"mz": frag, "intensity": 40.0}]
    out = companions.flag_in_source_fragments(ds_same, peaks, image_ppm=50.0)
    assert list(out) == [pytest.approx(frag)]
    assert out[frag].startswith("-H2O fragment of")
    # a more intense "fragment" than its would-be parent is not a fragment
    rev = [{"mz": parent, "intensity": 10.0}, {"mz": frag, "intensity": 40.0}]
    assert companions.flag_in_source_fragments(ds_same, rev, image_ppm=50.0) == {}
    # a different image is a different molecule
    ds_diff = FakeDS({parent: SHAPE, frag: OTHER})
    assert companions.flag_in_source_fragments(ds_diff, peaks, image_ppm=50.0) == {}
    # bare floats carry no intensity
    assert companions.flag_in_source_fragments(ds_same, [parent, frag], image_ppm=50.0) == {}


def test_rerank_prefers_the_adduct_whose_sibling_shares_the_image():
    """Two readings of one peak: X as [M-H]- (low prior) or Y as [M+Cl]- (high prior).
    Both share the formula, so isotope evidence ties. The peak list holds X's [M+Cl]- sibling
    at MZ + 35.977 with the same image, and nothing at Y's [M-H]- position: X must win."""
    f = {"C": 41, "H": 78, "N": 1, "O": 8, "P": 1}
    X = Lipid("X base", "PE", _neutral_for("[M-H]-", MZ), 0.2, formula=f)
    Y = Lipid("Y chloride", "PC", _neutral_for("[M+Cl]-", MZ), 0.9, formula=f)
    ds = FakeDS({MZ: SHAPE, MZ + D_CL: SHAPE * 2})
    ann = Annotator(mode="negative", ppm_tol=5.0, db=[X, Y])
    cands = ann.annotate_mz(MZ)
    assert cands[0].lipid.name == "Y chloride"         # mass + prior alone
    peak_sorted = np.sort([MZ, MZ + D_CL])
    plain, _ = annotate._rerank_by_msm(ds, cands, 5.0, 50.0, "tic", None)
    assert plain[0].lipid.name == "Y chloride"         # isotope evidence ties, prior order kept
    with_comp, _ = annotate._rerank_by_msm(ds, cands, 5.0, 50.0, "tic", None, mode="negative",
                                           peak_sorted=peak_sorted, companion_cache={})
    assert with_comp[0].lipid.name == "X base"
    assert with_comp[0].adduct == "[M-H]-"


def test_feature_list_reports_companions_and_fragment(no_morans):
    f = {"C": 41, "H": 78, "N": 1, "O": 8, "P": 1}
    pe = Lipid("PE 36:2", "PE", _neutral_for("[M-H]-", MZ), 0.8, formula=f)
    frag = MZ - D_H2O
    ds = FakeDS({MZ: SHAPE, MZ + D_CL: SHAPE * 2, frag: SHAPE * 0.3})
    peaks = [{"mz": MZ, "intensity": 100.0}, {"mz": MZ + D_CL, "intensity": 50.0},
             {"mz": frag, "intensity": 30.0}]
    df = annotate.build_feature_list(ds, peaks, db=[pe], image_ppm=50.0, recalibrate=False)
    row = df.set_index("mz").loc[round(MZ, 4)]
    assert row["n_companions"] >= 1
    assert "[M+Cl]-" in row["companions"]
    assert float(row["companion_r"]) == pytest.approx(1.0)
    assert "co-localized [M+Cl]-" in row["confidence_why"]
    assert row["in_source_fragment_of"] == ""
    frow = df.set_index("mz").loc[round(frag, 4)]
    assert frow["in_source_fragment_of"].startswith("-H2O fragment of")
    assert "-H2O fragment of" in frow["confidence_why"]


def test_fragment_row_caps_msi_level_at_3(no_morans):
    f = {"C": 41, "H": 78, "N": 1, "O": 8, "P": 1}
    frag = MZ - D_H2O
    parent = Lipid("PE 36:2", "PE", _neutral_for("[M-H]-", MZ), 0.8, formula=f)
    wrong = Lipid("PE wrong", "PE", _neutral_for("[M-H]-", frag), 0.8, formula=f)
    ds = FakeDS({MZ: SHAPE, frag: SHAPE * 0.3})
    peaks = [{"mz": MZ, "intensity": 100.0}, {"mz": frag, "intensity": 30.0}]
    df = annotate.build_feature_list(ds, peaks, db=[parent, wrong], image_ppm=50.0,
                                     recalibrate=False)
    frow = df.set_index("mz").loc[round(frag, 4)]
    assert frow["lipid"] == "PE wrong"
    assert int(frow["msi_level"]) >= 3


def test_feature_list_flags_pa_under_a_colocalized_ps_as_serine_loss(no_morans):
    """PS 38:4 [M-H]- with a weaker, co-localized peak one serine residue below: that
    peak's PA 38:4 reading is flagged as the in-source fragment and capped at MSI level 3.
    The same two peaks with the parent read as PE are left alone."""
    ps_mz, pa_mz = MZ + 100.0, MZ + 100.0 - D_SER
    ps = Lipid("PS 38:4", "PS", _neutral_for("[M-H]-", ps_mz), 0.85, formula=PS_F)
    pa = Lipid("PA 38:4", "PA", _neutral_for("[M-H]-", pa_mz), 0.4, formula=PA_F)
    ds = FakeDS({ps_mz: SHAPE, pa_mz: SHAPE * 0.3})
    peaks = [{"mz": ps_mz, "intensity": 100.0}, {"mz": pa_mz, "intensity": 30.0}]
    df = annotate.build_feature_list(ds, peaks, db=[ps, pa], image_ppm=50.0, recalibrate=False)
    rows = df.set_index("mz")
    pa_row = rows.loc[round(pa_mz, 4)]
    assert pa_row["lipid"] == "PA 38:4"
    assert pa_row["in_source_fragment_of"].startswith("-serine fragment of")
    assert "-serine fragment of" in pa_row["confidence_why"]
    assert int(pa_row["msi_level"]) >= 3
    ps_row = rows.loc[round(ps_mz, 4)]
    assert "co-localized -serine" in ps_row["confidence_why"]
    pe = Lipid("PE-like", "PE", _neutral_for("[M-H]-", ps_mz), 0.9, formula=PS_F)
    df2 = annotate.build_feature_list(ds, peaks, db=[pe, pa], image_ppm=50.0, recalibrate=False)
    assert df2.set_index("mz").loc[round(pa_mz, 4)]["in_source_fragment_of"] == ""


def test_feature_list_without_dataset_leaves_companion_columns_blank():
    f = {"C": 41, "H": 78, "N": 1, "O": 8, "P": 1}
    pe = Lipid("PE 36:2", "PE", _neutral_for("[M-H]-", MZ), 0.8, formula=f)
    df = annotate.build_feature_list(None, [MZ, MZ + D_CL], db=[pe])
    row = df.iloc[0]
    assert row["companion_r"] == "" and row["n_companions"] == 0
    assert row["n_adducts"] == 2                       # presence-only count still reported
    assert row["in_source_fragment_of"] == ""


def test_estimate_fdr_companion_bonus_lowers_target_q():
    """A target whose sibling adduct shares its image scores higher with the bonus than
    without; decoys read the peak as [M-H]- and find no correlated companion. The q-value
    of that peak must not rise, and with weight 0 the old score is reproduced exactly."""
    f = {"C": 41, "H": 78, "N": 1, "O": 8, "P": 1}
    db = [Lipid(f"L{i}", "PE", _neutral_for("[M-H]-", MZ + 7.0 * i), 0.5, formula=f)
          for i in range(6)]
    peaks = [MZ + 7.0 * i for i in range(6)] + [MZ + D_CL]
    images = {m: rng.random(80) for m in peaks}
    images[MZ] = SHAPE
    images[MZ + D_CL] = SHAPE * 2
    ds = FakeDS(images)
    off = annotate.estimate_fdr(peaks, mode="negative", ppm=5.0, db=db, ds=ds,
                                image_ppm=50.0, companion_weight=0.0)
    on = annotate.estimate_fdr(peaks, mode="negative", ppm=5.0, db=db, ds=ds,
                               image_ppm=50.0)
    assert on["q_values"][0] <= off["q_values"][0]
    again = annotate.estimate_fdr(peaks, mode="negative", ppm=5.0, db=db, ds=ds,
                                  image_ppm=50.0, companion_weight=0.0)
    np.testing.assert_array_equal(again["q_values"], off["q_values"])   # NaN-aware
