"""End-to-end glycan path on the synthetic glycan section: peak picking → composition
annotation → the registry's Glycans steps → scripting wrappers → cohort readouts."""
import numpy as np
import pandas as pd
import pytest

from smile_msi import glycan as g
from smile_msi import registry
from smile_msi.demo import make_synthetic
from smile_msi.masses import ion_mz


@pytest.fixture(scope="module")
def gds():
    ds = make_synthetic(kind="glycan", width=32, height=26)
    ds.prime()
    return ds


@pytest.fixture(scope="module")
def peaks(gds):
    return gds.pick_peaks(snr=3.0, max_peaks=500)


def _regions(width=32, height=26):
    """The demo's rim / core / lesion masks, re-derived from its geometry."""
    yy, xx = np.mgrid[0:height, 0:width]
    cy, cx = height / 2, width / 2
    ell = ((xx - cx) / (width * 0.45)) ** 2 + ((yy - cy) / (height * 0.45)) ** 2
    tissue = ell <= 1.0
    inner = ell <= 0.45
    lx, ly = cx + width * 0.12, cy - height * 0.10
    lesion = (((xx - lx) ** 2 + (yy - ly) ** 2) <= (min(width, height) * 0.10) ** 2) & tissue
    labels = np.full(width * height, -1)
    labels[(tissue & ~inner).ravel()] = 0
    labels[(inner & ~lesion).ravel()] = 1
    labels[lesion.ravel()] = 2
    return labels


def test_demo_glycan_section_annotates_at_sodium(gds, peaks):
    from smile_msi.annotate import build_feature_list
    db = g.build_glycan_database(species="mouse")
    df = build_feature_list(gds, peaks, mode="positive", match_ppm=10.0, db=db)
    hit = df[(df["lipid"] != "") & ~df["isotopologue"]]
    names = set(hit["lipid"])
    for want in ("Man5 (Hex5HexNAc2)", "Man9 (Hex9HexNAc2)", "FA2G2 (Hex5HexNAc4dHex1)",
                 "FA2G2S2 (Hex5HexNAc4dHex1NeuAc2)", "Hex5HexNAc4dHex1HexA1Sulf1"):
        assert want in names, want
    planted = hit[hit["lipid"].isin(["Man5 (Hex5HexNAc2)", "Man9 (Hex9HexNAc2)",
                                     "FA2G2 (Hex5HexNAc4dHex1)"])]
    assert (planted["adduct"] == "[M+Na]+").all()
    assert (planted["confidence"] == "High").all()
    assert set(hit["class"]) <= set(g.GLYCAN_CLASSES)
    assert "[M+NH4]+" not in set(df["adduct"])
    # the glycan trait columns layer onto the feature list without touching lipid rows
    ann = g.annotate_features(df)
    assert (ann.loc[ann["lipid"] == "Man5 (Hex5HexNAc2)", "alias"] == "Man5").all()
    assert (ann.loc[ann["lipid"] == "", "glycan_class"] == "").all()


def test_feature_compositions_from_mz(gds, peaks):
    mzs = [p["mz"] for p in peaks]
    comps = g.feature_compositions(mzs, mode="positive", ppm=10.0, species="mouse")
    assert len(comps) == len(mzs)
    hit = [c for c in comps if c is not None]
    assert any(c.alias == "Man5" for c in hit) and any(c.hnk1_candidate for c in hit)
    # a lipid-only database yields no compositions at all
    from smile_msi.lipiddb import build_database
    assert all(c is None for c in g.feature_compositions(mzs[:20], mode="positive", ppm=10.0,
                                                          db=build_database()))


def test_registry_glycan_profile_reads_out_the_two_stories(gds, peaks):
    mzs = [p["mz"] for p in peaks]
    labels = _regions()
    sd = registry.REGISTRY["glycan_profile"]
    assert sd.category == "Glycans" and "Glycans" in registry.registry_by_category()
    p = registry.default_params("glycan_profile")
    p.update(mode="positive", species="mouse", id_ppm=10.0)
    res = sd.run(gds, {"mzs": mzs, "labels": labels, "names": ["rim", "core", "lesion"]}, p)
    tbl = sd.to_table(res)
    assert list(tbl.columns[:2]) == ["readout", "what"]
    r = res
    # core: incomplete Golgi processing
    assert r.loc["oligomannose_fraction", "core"] > 3 * r.loc["oligomannose_fraction", "rim"]
    assert r.loc["processing_index", "core"] < r.loc["processing_index", "rim"]
    assert r.loc["mean_mannose", "core"] > r.loc["mean_mannose", "rim"]
    mgat1 = [i for i in r.index if str(i).startswith("MGAT1")][0]
    assert r.loc[mgat1, "core"] < r.loc[mgat1, "rim"] - 1
    # lesion: altered terminal decoration with processing close to the rim
    assert r.loc["hnk1_fraction", "lesion"] > 3 * r.loc["hnk1_fraction", "rim"]
    assert abs(r.loc["processing_index", "lesion"] - r.loc["processing_index", "rim"]) < 0.1
    chst = [i for i in r.index if str(i).startswith("CHST10")][0]
    assert r.loc[chst, "lesion"] > r.loc[chst, "rim"]
    assert res.attrs["n_pixels"]["rim"] > 0 and res.attrs["stat"] == "median"
    assert "compositions" in res.attrs and sd.summary(res).endswith("readouts")


def test_registry_glycan_comparison_pixels_and_replicates(gds, peaks):
    mzs = [p["mz"] for p in peaks]
    labels = _regions()
    sd = registry.REGISTRY["glycan_comparison"]
    p = registry.default_params("glycan_comparison")
    p.update(mode="positive", species="mouse", id_ppm=10.0)
    inp = {"mzs": mzs, "mask_a": labels == 0, "mask_b": labels == 1,
           "a_label": "rim", "b_label": "core"}
    res = sd.run(gds, inp, p)
    assert {"readout", "what", "n_A", "n_B", "AUC", "p_value", "q_value"} <= set(res.columns)
    row = res.set_index("readout").loc["oligomannose_fraction"]
    assert row["AUC"] > 0.95 and row["q_value"] < 0.01
    assert res.attrs["unit"] == "pixel" and res.attrs["kind"] == "glycan"
    flux = res[res["readout"].str.startswith("MGAT1")]
    assert np.isnan(flux["log2_fc"].iloc[0]) and flux["delta"].iloc[0] < -1
    assert "q<0.05" in sd.summary(res)
    # with per-ROI replicate ids the inference unit becomes the replicate
    samples = np.full(gds.n_pixels, -1)
    rng = np.random.default_rng(0)
    on = labels >= 0
    samples[on] = rng.integers(0, 4, on.sum())
    res2 = sd.run(gds, {**inp, "samples": samples}, p)
    assert res2.attrs["unit"] == "sample"
    r2 = res2.set_index("readout").loc["oligomannose_fraction"]
    assert r2["n_A"] == 4 and r2["n_B"] == 4 and r2["AUC"] > 0.9


def test_registry_glycan_step_needs_a_glycan_match(gds, peaks):
    sd = registry.REGISTRY["glycan_profile"]
    p = registry.default_params("glycan_profile")
    p.update(mode="positive", id_ppm=1.0)
    with pytest.raises(ValueError, match="no feature"):        # below the glycan mass range
        sd.run(gds, {"mzs": [400.0, 450.0, 500.0], "labels": _regions(),
                     "names": ["a", "b", "c"]}, p)


def test_annotate_step_database_choice(gds, peaks):
    sd = registry.REGISTRY["annotate"]
    mzs = [p["mz"] for p in peaks[:40]]
    p = registry.default_params("annotate")
    p.update(mode="positive", match_ppm=10.0, database="N-glycans", species="mouse")
    df = sd.run(gds, {"mzs": mzs}, p)
    assert set(df.loc[df["class"] != "", "class"]) <= set(g.GLYCAN_CLASSES)
    p["database"] = "lipids + N-glycans"
    df2 = sd.run(gds, {"mzs": mzs}, p)
    assert len(df2) == len(mzs)
    p["database"] = "lipids"
    df3 = sd.run(gds, {"mzs": mzs}, p)
    assert not (set(df3["class"]) & set(g.GLYCAN_CLASSES))


def test_scripting_wrappers(gds, peaks):
    from smile_msi.scripting import ScriptAPI as Session
    s = Session(gds, ppm=10.0)
    s.find_peaks(snr=3.0)
    labels = _regions()
    groups = {"rim": labels == 0, "core": labels == 1, "lesion": labels == 2}
    prof = s.glycan_profile(groups=groups, species="mouse", id_ppm=10.0)
    assert list(prof.columns[1:]) == ["rim", "core", "lesion"]
    assert prof.loc["oligomannose_fraction", "core"] > prof.loc["oligomannose_fraction", "rim"]
    cmp = s.glycan_comparison(labels == 0, labels == 2, species="mouse", id_ppm=10.0)
    assert cmp.set_index("readout").loc["hnk1_fraction", "AUC"] > 0.9
    ann = s.annotate(mode="positive", match_ppm=10.0, database="N-glycans", species="mouse")
    assert "Man5 (Hex5HexNAc2)" in set(ann["lipid"])


def test_cohort_readouts_from_sample_table():
    from smile_msi.cohort import feature_columns
    names = ["Man5", "Man9", "Hex5HexNAc3", "Hex3HexNAc4", "Hex5HexNAc4", "Hex5HexNAc4dHex1",
             "Hex5HexNAc4dHex1NeuAc2", "Hex5HexNAc4dHex1HexA1Sulf1", "PE 36:1"]
    comps = g.compositions_of(names)
    mzs = [ion_mz(c.mass(), "[M+Na]+") if c else 700.5 for c in comps]
    rng = np.random.default_rng(3)
    ctrl = np.array([1, 1, 2, 3, 8, 6, 4, 1, 50.0])
    case = np.array([8, 8, 1, 1, 2, 1, 1, .5, 50.0])
    rows = [ctrl * (1 + .1 * rng.standard_normal(9)) for _ in range(5)] + \
           [case * (1 + .1 * rng.standard_normal(9)) for _ in range(5)]
    tbl = pd.DataFrame(np.clip(rows, 0, None), columns=feature_columns(mzs),
                       index=[f"s{i}" for i in range(10)])
    tbl.insert(0, "group", ["ctrl"] * 5 + ["case"] * 5)
    tbl.iloc[0, 3] = np.nan                                   # a missing intensity counts as 0
    R = g.cohort_readouts(tbl, mode="positive", ppm=5.0)
    assert list(R.index) == list(tbl.index) and R.columns[0] == "group"
    assert R.attrs["compositions"][0] == "Man5 (Hex5HexNAc2)" and R.attrs["compositions"][-1] == ""
    assert R.loc["s7", "oligomannose_fraction"] > R.loc["s1", "oligomannose_fraction"]
    cmp = g.compare_readouts(R.drop(columns="group"), (R.group == "ctrl").values,
                             (R.group == "case").values, a_label="ctrl", b_label="case")
    top = cmp.set_index("readout")
    assert top.loc["oligomannose_fraction", "AUC"] == 1.0
    assert top.loc["oligomannose_fraction", "p_value"] < 0.01
    assert top.loc["Man5/Man9", "n_A"] == 5
    # explicit compositions skip the annotator
    R2 = g.cohort_readouts(tbl, comps=comps)
    pd.testing.assert_frame_equal(R.drop(columns="group"), R2.drop(columns="group"))
