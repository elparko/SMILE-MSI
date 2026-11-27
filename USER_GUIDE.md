# SMILE MSI — User Guide

A practical walkthrough of the desktop app, from loading data to a publishable
result. No prior MSI-software experience assumed.

> **Try it with no data:** launch the app and click **Load demo dataset** — a
> synthetic brain-like section with white-matter, gray-matter, and lesion regions.
> Every panel below works on it immediately.

---

## 1. Install & launch

```bash
uv venv && source .venv/bin/activate
uv pip install -e '.[gui]'
smile_msi                 # launches the app  (or: smile_msi yourdata.imzML)
```
Or **double-click** `run_app.command` (macOS) / `run_app.bat` (Windows). First launch
builds the environment; after that it opens instantly. Everything runs locally — your
data never leaves the machine.

## 2. Load data (left "Dataset" panel)

| Source | How |
|---|---|
| **imzML + ibd** | *Open imzML…* (the `.ibd` must sit beside the `.imzML`). |
| **Imaging table** | *Open table (CSV/TSV)…* — *long* (`x,y,mz,intensity`) or *wide* (`x,y` then one column per m/z). |
| **Demo** | *Load demo dataset*. |
| **Vendor binary** (Bruker `.d`, Thermo/Waters `.raw`) | Convert to imzML first (vendor exporter, ProteoWizard `msconvert`, or imzMLConverter), then open the imzML. |

- **Quick-load every Nth pixel** subsamples a huge file for a fast preview; reload at 1 for full resolution.
- **Export to imzML…** converts any loaded dataset (e.g. a CSV) to the open imzML standard.
- The progress bar + **Cancel** apply to long operations (loading, peak picking).

## 3. Set global options (left "Options" panel)

- **Mode** — negative or positive (matches how the data was acquired; not inferred).
- **Extraction tolerance (ppm)** — window for ion-image extraction, the feature matrix, and spatial stats.
- **Identification tolerance (ppm)** — the (tighter) mass-accuracy window for lipid IDs, the
  feature list, and annotation FDR. Default **5 ppm** — correct for a well-calibrated dataset;
  see *Calibration & annotation settings* below before loosening it.
- **Normalization** — TIC / RMS / median (per-pixel), or none. Removes total-signal artifacts.
- **Reduce** — how multiple in-window peaks per pixel combine (sum / max / mean).
- **Colormap** and **Hotspot clip %** — display only; hotspot clip drops the top saturating pixels.
- **Preprocessing** — optional SNIP baseline + Savitzky-Golay smoothing + lock-mass recalibration;
  click **Apply**, then re-pick peaks.

### Calibration & annotation settings

Wrong lipid labels are usually a **calibration** problem, not a matching one. If your masses run
systematically off (e.g. a confident sulfatide reads as a formate adduct of an odd-chain ether
lipid), the true `[M−H]⁻` has been pushed outside the window and a contrived isobar wins.

1. **Measure the offset.** *Data → Calibration check…* compares the mean spectrum to known
   reference ions (oleic/DHA/nervonic acids, PI 38:4, brain PS, myelin sulfatides) and reports the
   median ppm offset and whether it's a constant shift (flat slope) or a mass-dependent stretch.
2. **Correct it.** If it's a constant offset, click **Apply lock-mass recalibration** — it fills
   the Preprocessing lock-mass field with the matched anchors, applies it, and re-verifies (target
   **< 2 ppm**). A mass-dependent stretch needs multi-point recalibration instead. **Re-pick peaks**
   after applying.
3. **Then tighten / trust the tolerance.** With the data recalibrated, the 5 ppm identification
   tolerance and the built-in chemistry filters (base `[M−H]⁻`/`[M+H]⁺` preferred over adducts;
   Cl/formate/acetate only for choline & ceramide classes; even-chain, ≤6-double-bond database)
   keep annotations honest. Order matters: **recalibrate → then tighten → then verify** — tightening
   first would drop your still-uncalibrated real peaks.

## 4. Find peaks

On the **Ion image** tab, set **Min S/N** and **Min relative intensity**, then **Find peaks**.
This builds the feature set everything else uses. Picked peaks appear in the table (with lipid
IDs) and as markers on the mean spectrum. Select a row — or drag the green line — to view that
ion's image.

## 5. The tabs

> Views are organized into **9 top-level tabs**: **Ion image · Segmentation · Compare regions ·
> Co-localization · Cohort · Explore · Advanced · More · Report**. Several views described below
> nest one click deeper — *Region comparison* and *Discriminating & ROI stats* under **Compare
> regions**; *Components* and *Feature space* under **Explore**; *Classify / Markers (SSC) /
> Per-ion (DGMM)* under **Advanced**; *Montage*, *Feature lists* and *Quality (QC)* under **More**.

- **Ion image** — the active m/z mapped across the tissue. Turn on **Draw ROI** and outline an area
  (rectangle, circle, polygon, or freehand brush) — or start the mask from a **Threshold (signal)**
  or an **Existing region** (see *Regions by construction* below) — refine it with the **Refine**
  pill (inner rim / outer collar / band of N px, shown in µm too, or *Everything else*), then
  **Save as region** or click **→ Feature list** right on the toolbar
  to turn that ROI into an annotated feature list in one step (it's saved as a region and its peaks are
  picked + identified; switch sets via *Features ▸ Feature set*). With the ROI tool off, click any
  pixel to overlay its spectrum; the ROI's mean spectrum overlays automatically. Manage which
  overlaid traces are shown via the spectrum toolbar's **Traces…** button, and build a total-class or
  A/B ratio map with the **Composite…** button on the ion-image toolbar. To show a co-registered
  optical/histology image behind the tissue, load and align it via *File → Image setup…*, then toggle
  it with *View → Show optical image*. **Save image…** writes a publication PNG (colorbar, optional
  scale bar from the imzML pixel size).
- **Feature list** — *Build feature list* identifies every peak: best lipid + alternatives, adduct,
  ppm, **confidence**, **isotopologue?** flag, **spatial (Moran's I)** structure, and an **annotation
  FDR** (computed on monoisotopic peaks). **Confirm with MS/MS…** loads an MGF of fragment spectra and
  adds a confirmed/unsupported verdict per feature. Single-click a row to see its ion image;
  double-click to open PubMed. **Export CSV** / **Export methods report** (provenance).
- **Montage** — a labeled grid (4–20) of annotated ion images, ranked by intensity or spatial
  structure (Moran's I); one-click PNG export.
- **Segmentation** — partition the tissue into regions. **Auto** picks the cluster count;
  **Spatially-aware** yields coherent regions. The cluster table lists each region's top lipids and
  fills the Region A/B selectors. The **Cluster tree (HCA)** beside the map shows the hierarchy the
  Detail slider cuts — drag its dashed line (or the slider) to set how many segments to keep; a big
  vertical gap in the tree is a natural place to cut. Branch colours match the map.
- **Components** — PCA / NMF component images, or a UMAP / t-SNE pixel embedding coloured by molecular
  similarity. The table shows each component's driving ions.
- **Colour overlay** — composite several ions in different colours. This is the **Color overlay**
  checkbox in the right-hand *Features* panel (tick it, then choose which features show and their
  colours) — not a separate tab.
- **Discriminating & ROI stats** — pick Region A/B (drawn ROIs or clusters), then *Run ROI statistics*
  (exact rank-based AUC + Mann-Whitney + FDR), *Discriminating features* (per region), or *Multi-group*
  (Kruskal-Wallis). Export CSV or a formatted Excel report (with a provenance sheet).
- **Discriminating & ROI stats** — also includes a **volcano plot** (effect size vs FDR); click a
  point to jump to that ion's image.
- **Region comparison** — two regions' mean spectra and top lipids **side by side** (optional overlay).
- **Co-localization** — rank all ions by spatial similarity to the active m/z, and **Detect modules**
  to cluster ions into co-localized groups (reordered correlation heatmap + module table).

### Regions by construction (threshold → collar → everything else)

Compartments that follow the tissue's own signal instead of a hand-drawn outline. On the
Draw-ROI bar the shape picker doubles as a **Source** list:

- **Threshold (signal)** — the mask is every pixel where a signal reaches a cut. Open
  **Threshold ▾** to pick the signal (the active feature, a lipid class composite, or *Sum of
  features…* such as the two sulfatide species) and the cut (a percentile of the signal pixels,
  default 60; tick *absolute intensity* to cut on raw intensity). *Fill holes* makes a fascicle
  interior solid; *drop islands* removes specks. The footprint paints live on the image with a
  pixel count.
- **Existing region** — the mask starts from a saved region, so a cluster-built or drawn
  endoneurium can grow a collar.
- **Refine** — *Filled* keeps the mask; *Inner rim* / *Outer collar* / *Band* keep a ring of N px
  around its boundary (the µm readout uses the slide's pixel size); *Everything else* inverts it
  to every other acquired pixel.
- **Save as region** — names it from the build (*ST 42:2;O3 ≥ p60*, *endo · outer collar 6 px*,
  *not endo*); a refined existing region nests under its source.
- **Compartments…** — the whole nerve recipe in one dialog: signal + cut → **endoneurium**,
  collar width → **perineurium**, everything else → **epineurium**, previewed as one overlay.
  *Create regions* adds the three (names editable) tagged as their own groups, so Multi-group
  features, Discriminating features and Region comparison list them straight away.

The same operations sit on the Regions panel: right-click a region ▸ **Derive** ▸ *Inner rim… /
Outer collar… / Band… / Everything else / Fill holes*. Every step is undoable (⌘Z) and recorded
in the provenance as a `region_derive` step. From a script (section 11) the same masks come from
`threshold_mask`, `ring`, `invert` and `composite`, and `add_region` pushes them back into the app.

## 6. Export & reproducibility

- **Copy a table (⌘C / Ctrl+C)** — click any table, tree or list in the app and press ⌘C: the
  **whole visible grid** lands on the clipboard as CSV, header row included, in the order and with
  the sort and filters you are looking at. Select two or more rows first and only those rows are
  copied. Right-click any table for the same **Copy table (CSV)** and **Copy selected rows**,
  plus **Copy for Excel (tab-separated)** — Excel pastes comma-separated text into a single
  column, tabs land it in real cells — and **Export table…** for a file.
- **File → Export… (⌘E)** — the **Export hub**: one dialog for every artifact, with format and
  design optionality.
  - *What to export:* the active **ion image**, a **colour overlay**, an **ion-image gallery**
    (one file per visible feature → a folder), a **spectrum figure**, **spectra data**, the
    **feature table**, **ROI statistics**, the **segmentation map**, or a **full data book (PDF)**.
  - *Ion images* are rendered **full-bleed** with a tasteful, semi-transparent "glass" card
    composited **into a corner of the image** (not the side margin): a mini intensity **spectrum**
    with the active m/z marked, a compact **colour scale**, the lipid ID, and a scale bar — so a
    single image is self-describing.
  - *Design options:* card theme (dark glass / light), colormap, corner placement, which overlay
    elements to show, scale-bar length, resolution (DPI), and figure width.
  - *Formats:* PNG · TIFF · JPEG · PDF · SVG (images) and CSV · TSV · XLSX · JSON · Markdown (tables/spectra).
- **Full data book (PDF)** — a single multi-page report: cover, dataset summary,
  **methods + provenance + references**, an ion-image gallery (each with its corner overlay),
  spectra, segmentation, and discriminating-feature statistics. Tick exactly the sections you want.
- **File → Save session… / Open session…** — persist and restore your work (dataset source,
  settings, picked peaks, segmentation, ROIs, active m/z).
- **Excel report** (ROI statistics) — formatted, with an Overview charts sheet, a Key sheet, and a
  **Provenance & methods** sheet (input checksum, every step + parameters, software versions, and an
  auto-drafted methods paragraph).
- **Export CSV (with analyses)…** (Feature list ▾ menu, or right-click the feature table) — **one
  CSV that carries every analysis you have run.** Your feature list is the rows; each completed
  analysis adds its per-ion results as extra columns, named after the analysis so nothing
  collides: `roi_comparison.AUC`, `roi_comparison.q_value`,
  `discriminating_features.endo.log2_fc`, `pca.component0.loading`, `colocalize.score`, … Tick
  the analyses you want — all of them by default, or none for a list carrying just its lipid
  annotation — and it lands ready to analyse in R, Excel or pandas with nothing left to join.
  - An analysis with one row per *region* (or component, or region-pair) becomes one column per
    region, so a feature stays exactly one row.
  - Run the same analysis twice and the columns say which is which —
    `roi_comparison_endo_vs_peri.AUC` next to `roi_comparison_peri_vs_epi.AUC`.
  - Analyses that aren't per-ion — lipid-class comparison, cross-validation, per-ion segmentation
    — are listed greyed with the reason, so an absent column block never looks like a failed run.
  - An ion an analysis never scored gets a blank cell; no feature is ever dropped.
  - m/z are matched within a tolerance (5 ppm by default), so an analysis you ran *before*
    recalibrating still lines up with the list.
- **Export methods report…** (Feature list ▾ menu) — `methods.md` + `provenance.json` for a manuscript supplement.
- Montage / Components views keep a direct **Export…** (PNG/TIFF/JPEG/SVG, rendered at 2× for crispness).

### Analysis profiles (standardized, versioned settings)

**Data → Analysis profiles…** lets you lock the processing settings that should stay constant
across samples and slides into one named, citable object — polarity & mass tolerances,
normalization & the TIC amplification cap, peak-picking thresholds, the pre-processing chain,
segmentation algorithm/metric/defaults, the spatial-finder gates, and the **random seed**.

- The **active profile pre-fills the defaults for every new sample**. It is *soft*: you can still
  change any value for one sample — but the change is recorded in that sample's session/provenance
  ("deviated from *Nerve-Lipid v2*: ppm 8 vs 5"), so nothing is silently different.
- **Named, versioned, shareable.** "Save as new version" keeps the old version on disk (a result
  that recorded *v2* can still be reproduced after the lab moves to *v3*). **Export…/Import…** share a
  profile as a `.json` file. The read-only **SMILE default** is the consensus baseline to start from.
- The active profile is remembered between sessions, and its name + version + content-hash are
  stamped into every saved session — so a result always traces back to the exact method that made it.
- Setting a **random seed** here makes clustering/segmentation and embeddings reproduce identically
  on the same machine.

Profiles live in `~/.smile-msi/profiles/` (see *Where presets live* below).

## 7. Scientific caveats

- Lipid IDs are **sum-composition level** (e.g. `PE 38:4`); they don't resolve true isobars or sn-position.
  The annotation FDR is high because the in-silico database enumerates every composition — **confirm key
  hits with MS/MS.**
- **ROI AUC is exact** here (rank-based, per-pixel), unlike mean/SD peak-table approximations.
- **Replication unit (pseudoreplication).** In Region comparison, the p/q values depend on what counts
  as one independent observation. Pixels in a region are spatially correlated — they are **not**
  independent replicates, so per-pixel p-values are wildly overconfident. Use the **Replicate unit**
  control (⚙ More): *Auto* runs an across-ROI test when both sides have ≥2 ticked regions (each ROI =
  one replicate), otherwise it gives a clearly-labelled **descriptive** read; *Pixel* forces the
  descriptive read. For inference *across subjects*, make each tissue section a sample in the **Cohort
  tab** (Group A vs B, sample-as-replicate). A single region per side cannot support a population claim —
  treat its AUC / signed log2 fold-change as descriptive effect sizes, not significance.
- Coverage = common membrane lipids; gangliosides, sterols, and small metabolites return unidentified.

## 8. Typical workflow

1. Load data → set mode/normalization.
2. Find peaks → (optional) preprocess and re-pick.
3. Segment (Auto + Spatially-aware) → review cluster signatures.
4. Choose two regions (clusters or drawn ROIs) → ROI statistics / Region comparison.
5. Build the Feature list → review IDs, confidence, spatial structure.
6. Export the Excel report + methods/provenance.

## 9. Working with multiple files (cohorts)

A **cohort** is the level *above* a sample's regions: where a region groups pixels within
one slide, a cohort groups whole slides across files. Use it to compare samples and run
multi-sample batch statistics — without holding every dataset in memory.

- **Samples** section (top of the right-hand panel, collapsible): the roster of files in
  the current cohort, bucketed by their **group** label.
  - *Open files…* opens one or more imzML files (the first becomes active; the rest are
    added to the cohort). *Add saved…* adds samples you've already worked on.
  - **Double-click** a sample to switch to it — the app auto-saves the sample you're
    leaving and reloads the picked one, so only one dataset is ever active.
  - **Right-click** → *Assign to group* (e.g. `control` vs `treated`) or *Remove*.
  - The roster auto-saves as the "Workspace" cohort and is restored on the next launch.
- **Cohort** tab — cross-sample comparison. Pick the feature axis (a *Consensus* of peaks
  shared across samples, or the active feature set), choose **Group A vs B**, and *Run
  batch comparison*. You get a volcano + table (per-feature log2 fold-change, Mann-Whitney
  p, BH q with the sample as the replicate) and a sample × feature heatmap. Each sample's
  *saved peaks* are used, so this never reloads the raw cubes. Click a volcano point to
  view that ion on the active sample; *Export CSV…* saves the comparison.

## 10. Analyze gallery & run History

Every downstream analysis is reached from one place: the **Analyze** tab, a gallery of cards —
one per analysis (markers, per-ion segmentation, discriminating features, region A/B comparison,
co-localization, identify lipids, …), grouped by category and each with a short description. A
**This slide / Cohort** scope toggle filters the cards; a card whose prerequisites aren't met is
disabled and says why ("Needs: two regions").

- **Run one** — click a card to open its **Configure & Run** popup: pick the data scope (feature
  set, regions, groups) and edit the parameters, then **Run**. The result renders in the same
  popup, with **Apply to session** (commit peaks / regions / segmentation) and **Add to report**.
- **History** (*Analyses → History*) — every run you do is recorded automatically: analysis,
  dataset, status and a one-line summary. Select a row to **Open** it (re-shows the stored result
  exactly as computed, no recompute — a banner flags it if the data has since changed), **Re-run**
  it against the current data, **Duplicate** it into a fresh popup pre-filled with its settings,
  **Add to report**, or **Delete**. Run payloads live beside the session in a `<session>.runs/`
  folder; only a lightweight index is stored in the session itself.
- **Take them all with you** — because every run is recorded, *Feature list ▾ → Export CSV (with
  analyses)…* (§6) can fold each one's per-ion results into a single CSV alongside the lipid
  annotation. Run the analyses you want, then export once.

For a saveable, replayable *pipeline* across many slides, use the **Analysis Script** console
(§11) — it drives the same engine from Python and saves reusable workflow presets. *(The older
Flow designer was retired; any flows you had saved under `~/.smile-msi/flows/` convert to
scripting presets with `python scripts/migrate_flows_to_presets.py`.)*

### Where presets live (the `~/.smile-msi` folder)

Script-Console presets are plain JSON files under the app's home directory (`~/.smile-msi/`,
overridable with the `SMILE_MSI_HOME` env var). They hold *no data*, so they're portable: back
them up, version them, or copy them to another machine.

- **`workflows/`** — Script-Console presets. Top-level keys: `version`, `name`, `code`, `description`.

## 11. Analysis Script (drive the engine with Python)

For batch/replay across slides, or analyses a single popup can't express, the **Script Console**
(*Data → Analysis script…*, ⇧⌘J) lets you write a short Python script against the same engine and
run it on the loaded slide, then save it as a reusable workflow preset.

- **Write it** — bare-name functions are pre-bound: `find_peaks()`, `segment()`, `compare('Group A',
  'Group B')`, `colocalize()`, `annotate()`, `pca()`, … plus `ds` (the dataset) and `np`. Surface
  output with `log(...)`, `table(df, "title")`, `image(mz, "title")` and `record(name, value)`.
- **Run it** — ⌘/Ctrl+Return (or the **▶ Run** button). Tables and ion images appear as tabs; the
  **Log** tab shows prints, recorded values and any error (with your line numbers).
- **Apply to app** — push the script's features or segmentation back into the app's views, or
  add the regions it staged with `add_region(name, mask)` to the slide (masks built with
  `threshold_mask(composite([...]), 60)`, `ring(mask, width_px=6, mode="outer")`, `invert(mask)`
  — see the *Compartments by construction* example).
- **AI guide** — the **AI guide** button shows (and copies) a self-describing reference of every
  function plus this slide's context. Hand it to an AI assistant (e.g. a chat assistant) and ask it to write
  a workflow for you; paste the result back in. The same text lives in
  [`SCRIPTING.md`](SCRIPTING.md).
- **Save as workflow** — store a script under `~/.smile-msi/workflows/` (*Workflows → Save as…*) and
  reload it on any slide. **Examples ▾** drops in starter scripts.

## 12. N-glycan imaging (compositions, pathway, enzyme flux)

For sections imaged after on-tissue PNGase F release, switch the annotation database with
**Data ▸ N-glycan database…**: pick the species (mouse/rat add NeuGc and α-Gal compositions), the
sialic-acid stabilisation chemistry used on the tissue (none / ethyl ester / amide / dimethylamide)
and the reducing end, and whether to keep the lipid classes alongside. The choice is remembered.
Set the mode to **positive** for native glycans ([M+Na]⁺ / [M+K]⁺) or **negative** for
sialylated / sulfated ones ([M−H]⁻ / [M−2H]²⁻), then rebuild the feature list: peaks now read
`Man5 (Hex5HexNAc2)`, `FA2G2S2 (Hex5HexNAc4dHex1NeuAc2)` … with the class
*Oligomannose / Paucimannose / Hybrid / Complex*.

Two things to keep in mind, because the module is built around them:

* **A match is a monosaccharide count, never a structure.** Hex₅HexNAc₄NeuAc₂ is a dozen
  molecules (branch positions, α2,3 vs α2,6, bisected or not). Structure needs MS/MS, exoglycosidase
  arrays or CCS. The class label is the most likely one and its *alternatives* are listed; antennae
  and galactoses are reported as bounds; the HNK-1 epitope is a *candidate* (HexA + sulfate on a
  LacNAc arm), not an identification.
* **Compositions sit on one ordered pathway.** Man₉ → … → Man₅ (mannosidase I), MGAT1, MAN2,
  MGAT2, galactosylation, sialylation / fucosylation, terminal epitopes. A ratio *along* an edge is
  the throughput of that enzyme (Man₅/Man₉ = mannosidase-I flux, FA2G2/A2G2 = FUT8) — a flux, not
  a pool — and is more informative than either species' level.

In the Analyze gallery, category **Glycans**:

* **Glycan profile (traits & enzyme flux per group)** — one column per labelled group, one row
  per readout: class fractions, `processing_index`, `mean_mannose`, fucosylation / sialylation /
  HNK-1 indices, antennarity, then the per-enzyme flux log-ratios. Hover the *what* column for
  the definition.
* **Glycan readouts (A vs B)** — the same readouts tested between two groups (exact AUC, chosen
  test, BH q across readouts; across ROI replicates when the groups are replicated ROIs).

Reading the result: a rise in the oligomannose rows with a fall in `processing_index` /
MGAT1 flux is **incomplete Golgi processing**; a change in the sialylation / HNK-1 / FUT8 rows
with the processing rows unchanged is **altered terminal decoration**. Different enzymes,
different mechanisms.

Script: `glycan_profile(groups=…)`, `glycan_comparison(a, b)`, `annotate(database="N-glycans",
species="mouse")`. Cohort tables: `smile_msi.glycan.cohort_readouts(table)`. Try it on
`demo.make_synthetic(kind="glycan")`, whose core has the first story and whose lesion has the
second. Details and references: `plans/26-glycan-analysis.md`, `METHODS.md`.


## 13. Lipizones (hierarchical lipid territories)

*Lipizones* are territories of pixels that share a membrane-lipid composition, as defined by the
spatial lipid atlas of the mouse brain. The tissue is split in two, then each half in two again,
and so on. The result is a tree: coarse levels separate grey from white matter, deeper levels
resolve layers, nuclei and tracts. The view draws every MALDI-MSI pixel as a dot coloured by its
lipizone, next to a t-SNE of the pixels in the same colours, like the atlas figures.

**Run it.** Build a feature list of lipids first. Annotated lipids or *Coherent feature
extraction* work best, because noisy or off-sample peaks only add noise. Then open **Analyze ▸
Segmentation ▸ Lipizones (hierarchical lipid territories)** and press **Run**.

**Method.** *euclid* (the default) is the atlas authors' own pipeline, EUCLID, ported from their
code: the lipids are embedded by seeded NMF (one factor per group of co-varying lipids), Harmony
removes differences between tissue sections, and each territory is cut in two by k-means (60
clusters) plus a backSPIN cut of the cluster profiles. A cut is kept when more than two lipids
differ between its halves, when the halves hold across sections (on a single section: when they
form territories, neighbouring pixels agreeing) and when a boosted classifier reproduces it on
held-out tissue at least 60 % accurately. Its settings are marked *(EUCLID)*: *k-means clusters
per cut*, *Differential lipids per cut*, *Min |log2 FC|*, *Min held-out accuracy*, *Factor
combinations tried*, *Harmony across sections* and *EUCLID feature selection*. EUCLID works best
with many lipids (it finds a factor per lipid module; with a dozen lipids it has little to work
with) and, like the atlas, with several sections: it keeps cutting until territories get small,
so its finest level is fine-grained and the upper levels carry the big structure. *bisect* is a
lighter method (PCA + 2-means per split); its settings are marked *(bisect)*.

Shared settings:

* **Levels** caps the depth, so at most 2^levels lipizones (6 → 64; EUCLID's ids have six levels).
* **Min lipizone size** (0 = EUCLID's 150 pixels; bisect: 0.4 % of the tissue) stops tiny splits.
  Lower it on a large section for finer lipizones.
* **Min spatial coherence** rejects salt-and-pepper cuts. EUCLID uses it only on a single section,
  where its test across sections cannot apply.
* **Min held-out transfer** (bisect) and **Min spatial coherence** are the two gates every bisect split must pass.
  A model trained on half the tissue must reproduce the split on the other half. Neighbouring
  pixels must also fall on the same side more often than chance. Raise them for a stricter tree,
  lower them to explore.
* **Held-out tissue**: *auto* uses whole sections when the slide carries two or more, else a
  checkerboard of blocks. With replicate sections on one slide, a split must hold in both, so a
  batch effect in one section never becomes a lipizone.

**Read it.** The settings fold away when the result appears; click *Settings* to reopen them.

* **Level** walks the tree from the whole tissue (0) to the finest lipizones.
* **Colours**: *Atlas* is EUCLID's colouring (the default for EUCLID results): one colormap per
  class of the first three levels, similar lipizones in close colours.
  *Tree* gives siblings the same colour family, so the hierarchy reads at a glance.
  *Lipid similarity* gives lipizones with similar lipids similar colours. *Distinct* maximizes
  contrast.
* **Pixels**: dots (the atlas look) or squares, and the dot size. Scroll to zoom into single
  pixels, drag to pan, and press *Fit* to frame the section again.
* Click a dot, a point in the t-SNE or a row of the tree to **highlight** a lipizone. The rest
  dims, and the panel lists its marker lipids (enriched and depleted, in tissue-wide standard
  deviations) and the ions that drive its split. Click an ion there to make it the active ion
  (the Ion image tab follows).
* The **Tree** tab shows every lipizone with its size, how well the split below it transferred
  (EUCLID: classifier accuracy; bisect: adjusted Rand index) and how coherent it was, and why each
  leaf stopped. Hover the last column for the reason. EUCLID results also give each lipizone's
  six-digit EUCLID id (in the side panel and the level table) and each split's number of
  differential lipids.

**Use it.**

* **Apply ▸ Create regions for this level** makes one named region per lipizone, coloured as on
  screen. **Create a region from the highlighted lipizone** makes just one. **Split the
  highlighted lipizone by region** makes one region per overlap with your existing regions (for
  example *LZ 1.2 ∩ control* and *LZ 1.2 ∩ treated*). **Use this level as the segmentation** hands
  the cut to the Segmentation tab.
* The **Composition** tab gives the share of each region's tissue in every lipizone at the current
  level. To compare conditions, put a control and a treated section on one slide, draw a region
  around each, run lipizones with held-out sections and read which lipizones grow or shrink. The
  atlas used this to show layer-4-specific remodelling of the cortex in pregnancy. To see which
  lipids change inside one lipizone, highlight it, choose *Split the highlighted lipizone by
  region*, and run *Region comparison (A vs B)* on the two pieces.
* **Export ▸ Atlas figure** saves the dot map with the t-SNE inset as a PNG. The other entries save
  the per-pixel lipizone at every level, the level table and the full tree as CSV.

The run is kept in **Analyses ▸ History** and re-opens with the full interactive view.

**Across animals.** To compare lipizones between animals (control and pregnant brains on separate
slides, say), add the slides to the cohort and label their groups in the Samples panel. Then open
**Cohort segmentation**, tick the samples and press **Joint lipizones**. One tree is built over
all of them, with the slides as the held-out sections, so a lipizone name means the same
territory in every animal and is drawn in the same colour. The *Joint lipizones* tab shows one
full lipizone view per sample; the level and colours follow when you switch samples. Beside it,
**Composition by sample** gives each sample's share per lipizone, the mean per group and the
difference between two groups, in percentage points. With the EUCLID method, **Learn on** can
restrict learning to one group (the controls, say): the tree is built on those slides and
transferred to every slide with the learned classifiers, as the atlas does for pregnancy. With few animals per group, read those as
effect sizes. From a script, `smile_msi.lipizones.lipizones_joint([ds1, ds2], mzs)` does the
same. Method details: `METHODS.md` (Lipizones) and `plans/27-lipizones.md`.

## 14. Analysis chat (`smile-msi chat`)

The chat is a page in your browser. You describe an analysis in plain language. A model runs it
with the same tools as the MCP server (section 16). Each tool call shows as it runs. Figures
appear in the page. The whole session goes to a log.

**Install.**

* A local model needs only the base install: `uv pip install -e .`.
* Claude needs the `anthropic` package: `uv pip install -e '.[agent]'`.
* The chat does not need the `[gui]` extra. It runs in its own process, separate from the app.
* The `[mcp]` extra is for external MCP clients. The chat does not use it.

**Start it.**

```bash
smile-msi chat                                     # Claude
smile-msi chat --provider local --model qwen3:14b  # local server
```

The page opens in your browser. Use `--no-browser` to print the URL only.

| Option | Meaning |
|---|---|
| `--provider claude\|local` | Model source. Default `claude`. |
| `--model NAME` | Model name. The Claude default is `claude-opus-5-5`. |
| `--base-url URL` | URL of the local server. Default `http://localhost:11434/v1` (Ollama). |
| `--effort low\|medium\|high\|xhigh\|max` | Claude reasoning effort. Default `high`. |
| `--vision` | Tell the chat that the local model can read images. |
| `--approve-scripts` | Ask before every script the model runs. |
| `--port N` | Port of the page. Default `8765`. |
| `--no-browser` | Do not open the browser. |

**Providers.**

* **Claude.** The chat finds credentials in this order: the API key you paste in **Settings**,
  the `ANTHROPIC_API_KEY` variable, or an `ant auth login` profile.
* **Local.** Any server with an OpenAI-style `/chat/completions` endpoint works: Ollama,
  LM Studio, llama.cpp `server`, vLLM. Set the URL in **Settings** or with `--base-url`. Turn on
  *Model can read images* for a vision model. Tool use is only as good as the model's function
  calling. A local setup sends no data off the machine.

**Settings.** The **Settings** button changes provider, model, key, effort, server URL and the
script-approval checkbox. *Save & start new conversation* applies them and starts a new log.
The API key stays in the memory of the chat process. The chat does not write it to the log or
to disk.

**Setup.** Before the first message the chat asks for the analysis setup: the question, the unit
of replication, the FDR and effect-size limits, and the method settings. The values come from an
Analysis Profile that the desktop app shares (section 6). The chat applies the setup to the slide
and fills it into tool calls. A call that uses another value is flagged in the chat and logged as
a deviation. The **Setup** button changes the setup during the analysis. The change is recorded.

**Approval.**

* Creating, editing or deleting a user tool always asks you first, and shows the code.
* Running an approved tool does not ask.
* `run_script` runs ordinary Python with your permissions. By default it does not ask.
* To review every script, tick *Ask before every script the model runs* in **Settings**, or
  start with `--approve-scripts`.
* Approval is a review step. It is not a sandbox.

**Library.** The **Library** button lists your tools and flows. A tool is a short script with
declared parameters. Each version is kept in `~/.smile-msi/agent/tools/<name>/`, and each run
is logged with the version and a hash of the code. A flow is an ordered list of tool calls with
`{{placeholders}}`. Replay a flow on another slide.

**Log.** The chat writes an append-only log to `~/.smile-msi/agent/logs/`. The **Log** button
downloads it as Markdown, with a replayable list of the tool calls. If you set
`$SMILE_MSI_HOME`, the folder moves with it.

**Stop and New.** *Stop* ends the turn. A tool that still runs after a short grace period is
interrupted. A runaway script stops at its next Python instruction. A long numerical call stops
when it returns. *New* does the same and starts a new conversation at once.

**Network.** The server binds to `127.0.0.1` only. It checks the `Host` and `Origin` headers. Every
request needs a token that the server creates at launch and puts in the URL it opens. See
`SECURITY.md`.

## 15. Reviewer

The **Review** button in the chat checks the analysis so far. It runs two passes.

1. **Rule checks.** No model is used. The checks read the session log and flag these problems:
   * p-values computed over pixels when the unit of replication is not the pixel
   * tool failures that the reply did not mention
   * lipid IDs stated as fact, without a hedge
   * a p-value or q-value without an effect size
   * values that differ from the locked setup
   * a setup that was accepted without review
   * no recorded question
2. **Referee report.** A separate model call reads the Markdown log, with no tools, and writes a
   short report. It lists major issues, minor issues, and what is well supported.

Each finding has a severity (major, minor or note) and cites log entries, so you can check the
claim. The findings go into the log and into the Markdown download.

The rule checks use text patterns. They accept some false alarms to avoid silence. Treat a
finding as a prompt to look, not as a verdict. Review cannot start while a turn runs. Press
*Stop* first.

## 16. MCP bridge (external assistants)

`python -m smile_msi.mcpserver` starts a Model Context Protocol server on standard input and
output. An MCP client, such as a desktop assistant or a coding assistant, can then use the engine.

```bash
uv pip install -e '.[mcp]'
<path-to>/python -u -m smile_msi.mcpserver
```

* The server reads the sessions that the app saves. It never writes to them.
* Result tables and figures go to `~/.smile-msi/mcp-results`. Set `$SMILE_MSI_MCP_OUT` to move
  the folder. The tool returns the path.
* A table comes back as a short preview plus the path of the full CSV.
* Start with `list_slides` and `slide_state`. Both answer from disk without loading a dataset.
  `open_slide('demo')` opens the synthetic slide.

**Built-in tools.** `list_slides`, `slide_state`, `analysis_catalog`, `scripting_guide`,
`run_result`, `open_slide`, `state`, `find_peaks`, `run_analysis`, `run_script`, `send_regions`,
`ion_image`, `mean_spectrum`, `annotate`, `export_feature_table`, `close_slide`.

**Your chat tools and flows.** The bridge adds a fixed set of nine tools, so the tool list of the
client never changes when you make a new tool: `list_user_tools`, `run_user_tool`,
`get_tool_code`, `save_flow`, `list_flows`, `run_flow`, `create_tool`, `edit_tool`,
`delete_tool`. The tools and flows are the ones in `~/.smile-msi/agent/`, so a tool made in the
chat is available to the client at once. `create_tool`, `edit_tool` and `delete_tool` are marked
destructive, so the client asks you before it runs them.

`run_script` runs Python with your permissions. Read `SECURITY.md` before you connect a client you
do not control.

## 17. Atlas figures (`smile_msi.atlasviz`)

Two functions draw figures in the style of the lipizone atlas. They need only NumPy, SciPy and
Matplotlib. Use them from a script or a Python session.

**`dot_mosaic(image, path=None, *, ...)`** draws a 2-D array as round dots on a black background.

* A float image is an ion image. It is coloured with `cmap` between `vmin` and `vmax`.
* An integer label image, or any image with `colors=`, is painted with `colors[label]`. Use a
  list of hex colours, for example from `spatial.segment_colors`.
* NaN pixels and negative labels get no dot.
* `dot` sets the dot diameter as a fraction of the pixel pitch. Default `0.85`.
* `pixel_size_um` adds a scale bar. `scale_bar_um` sets its length.
* `inset_outline=True` adds a small outline of the tissue in the top-right corner.
* Other options: `background`, `title`, `dpi` (default 300).
* `path` can end in `.png`, `.pdf` or `.svg`. The function returns the Matplotlib figure.

**`splitter_movie(hier, ds, path, k_levels=None, *, fps=12, steps_per_level=8, dot=None)`**
writes an animation in which segments split into their children, level by level.

* `hier` comes from `spatial.hierarchy(ds, peaks)`.
* `k_levels` is a list of segment counts, for example `[2, 3, 4, 6, 8, 12]`. The default runs from
  2 to the smaller of the tree size and 24.
* The colours fade in OKLab, so the middle frames keep sensible colours.
* `dot` draws every frame as a dot mosaic. Without it, frames are plain pixels.
* `.gif` output uses Pillow. `.mp4` output needs the optional `imageio-ffmpeg` package.
* `splitter_frames(hier, ds, k_levels, ...)` returns the frames as arrays.

```python
from smile_msi import atlasviz, spatial

hier = spatial.hierarchy(ds, peaks)
k = 8
labels = ds.to_image(spatial.cut(hier, k).astype(float))
atlasviz.dot_mosaic(labels, "segments.png", colors=spatial.segment_colors(hier, k),
                    pixel_size_um=50, inset_outline=True)
atlasviz.splitter_movie(hier, ds, "splitting.gif", dot=0.85)
```
