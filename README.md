# SMILE MSI

*Spatial Mass Imaging of Lipid Environments — desktop MSI analysis. (Python package: `smile_msi`.)*

[![CI](https://github.com/elparko/SMILE-MSI/actions/workflows/ci.yml/badge.svg)](https://github.com/elparko/SMILE-MSI/actions/workflows/ci.yml)

**Open-source MALDI-MSI analysis — a desktop imaging workspace.** Load a raw
imaging dataset (imzML/ibd), explore it spatially, segment it, find the ions that
discriminate regions, and identify every feature as a lipid — all locally, with no
database file and no network.

It's a **desktop app** for interactive work, backed by a **Python library** you can script.

📖 **New here? See the [User Guide](USER_GUIDE.md)** (also in-app under **Help → Quick start**).

---

## What it does

**Imaging & spectra**
- Loads **imzML/ibd** (the open MSI standard) with a *lazy, out-of-core* backend — large
  `.ibd` files are read on demand, not pulled into RAM.
- **Ion images** of any *m/z* (± ppm) with TIC / RMS / median normalization, hotspot
  (quantile) contrast, and colormaps.
- **Mean spectrum**, **single-pixel** spectra, and **region** spectra with overlay comparison.
- **RGB overlay** — assign three ions to red/green/blue channels.

**Preprocessing**
- Baseline correction (SNIP), Savitzky-Golay / Gaussian smoothing, m/z recalibration to
  lock masses, vector / reference normalization — composable, axis-preserving.

**Find structure**
- **Peak picking** on the mean spectrum.
- **Spatial feature finding** — rank/keep ions by **Moran's I** spatial autocorrelation, so you
  focus on features that are actually spatially structured, not just intense.
- **Segmentation** (k-means; automatic *k* by silhouette; spatially-aware variant; the two combine).
- **Component analysis** — PCA & NMF component images, t-SNE / UMAP pixel embedding.
- **Co-localization** — rank ions by spatial similarity to a target; full co-localization matrix.

**Lipizones**
- **Hierarchical lipid territories.** The tissue is split in two, then each half again, into a
  tree of regions defined by lipid content. A split stays only if neighbouring pixels agree and a
  model trained on one part of the tissue reproduces it on another part.
- Default method **EUCLID** (a port of the atlas authors' pipeline), with a lighter *bisect*
  method. Open it under **Analyze ▸ Segmentation ▸ Lipizones**, or call `lipizones(...)` in a script.
- Dot maps with a level slider, a t-SNE of the pixels in the same colours, marker lipids per
  lipizone, and region composition for comparing conditions. **Joint lipizones** builds one
  tree over several slides. See [User Guide §13](USER_GUIDE.md).

**N-glycans**
- Released N-glycans are annotated as **monosaccharide compositions** (for example
  Hex₅HexNAc₄dHex₁NeuAc₂), not structures. The annotator, isotope scoring and FDR are the same as
  for lipids.
- Glycan classes (oligomannose, paucimannose, hybrid, complex), trait indices (fucosylation,
  sialylation) and enzyme-flux ratios along the processing pathway, with an exact A-vs-B test
  per readout. Open it under **Analyze ▸ Glycans**, or call `glycan_profile` / `glycan_comparison`
  in a script. See [User Guide §12](USER_GUIDE.md).

**Statistics**
- **Exact** rank-based ROC **AUC** + Mann–Whitney *p* + Benjamini-Hochberg **FDR** between two
  regions (drawn ROIs or segmentation clusters) — no Gaussian approximation; per-pixel values.
- **Discriminating features** per region (one-vs-rest) and **multi-group** (Kruskal–Wallis).

**Lipid identification**
- In-silico **m/z → lipid** annotation (negative/positive), sum-composition level.
- A **Feature List** with best ID, alternative candidates, adduct, ppm, **isotope-pattern**
  consistency, **adduct corroboration**, a folded **confidence** label, an **annotation-FDR**
  estimate (target-decoy), and per-lipid **research links** (PubMed / Europe PMC / Scholar).
- Formatted **Excel report** and CSV exports.

---

## Install

### Download the app (no Python needed)

Grab the latest bundle from the
[**Releases**](https://github.com/elparko/SMILE-MSI/releases/latest) page:

- **Windows** — if a `SMILE-MSI-windows.zip` is attached to the latest release, download it,
  unzip anywhere, open the `SMILE MSI` folder and run **`SMILE MSI.exe`**. (Unsigned app: if
  SmartScreen warns, *More info → Run anyway*.) If no Windows bundle is posted yet, install
  [from source](#from-source-developers) instead — it's a two-line install.
- **macOS** — download `SMILE-MSI-macos.zip`, unzip, move **`SMILE MSI.app`** to
  Applications. First launch: right-click → *Open* (unsigned).

**Staying up to date:** in the app, **Help → Check for updates…** tells you when a newer
release is out and opens the download page — replace the old folder and you're current.
Releases are built and published automatically by GitHub Actions on every version tag.

### From source (developers)

With [uv](https://docs.astral.sh/uv/) (recommended):
```bash
uv venv && source .venv/bin/activate
uv pip install -e '.[gui]'        # core engine + desktop app
```
The base install (`uv pip install -e .`) gives the analysis engine as a Python API
(`import smile_msi` — see [Scripting](#scripting) / the `examples/` folder); the `[gui]`
extra adds the desktop app (PySide6 + pyqtgraph). `[embed]` adds UMAP. There is no separate
command-line analysis pipeline — the `smile-msi` command opens the desktop app (so it needs
the `[gui]` extra); headless use is via the Python API or the in-app Analysis Script console.

## Use it

### Desktop app
```bash
smile-msi              # launches the app  (or: smile-msi data.imzML to open a file)
smile-msi-gui          # same thing
```
Or **double-click** `run_app.command` (macOS) / `run_app.bat` (Windows) — first launch builds
the environment, then it opens instantly. Click **Load demo dataset** to try every panel with a
synthetic brain-like section (no data needed). For very large files, set **Quick-load every Nth
pixel** to preview fast, then reload at full resolution.

Workflow: *Load → Find peaks → (preprocess) → ion images / segmentation / components →
draw ROIs or pick clusters → ROI statistics → Feature list → export report + provenance.*

Power users (and AI assistants) can drive the engine directly: **Data → Analysis script…**
(⇧⌘J) opens a Python console with pre-bound functions (`find_peaks`, `segment`, `compare`,
`annotate`, …), runs against the loaded slide, and saves scripts as reusable workflows. Its
**AI guide** button (also [`SCRIPTING.md`](SCRIPTING.md)) emits a hand-to-an-AI-assistant reference so
an assistant can write a correct workflow for you. [`SCRIPTING.md`](SCRIPTING.md) is the full
scripting reference; it is generated from that in-app AI guide (`scripting.capabilities_doc()`).

### Build a standalone app
No-Python-required bundles (a `SMILE MSI.app` on macOS, a `SMILE MSI` folder on Windows):
```bash
pip install -e '.[gui,build]'
pyinstaller --noconfirm smile_msi.spec      # -> dist/SMILE MSI(.app)
```
On Windows you can instead double-click `scripts\build_windows.bat`. The **build-app**
GitHub Actions workflow builds the macOS + Windows bundles, smoke-tests each frozen bundle,
and **publishes them to a GitHub Release** whenever you push a version tag:
```bash
git tag v0.3.1 && git push --tags        # → Release with downloadable zips
```

### Python library
```python
from smile_msi.msi import MSIDataset
from smile_msi import spatial, multivariate, annotate

ds = MSIDataset.from_imzml("data.imzML")      # lazy
ds.prime()                                     # mean spectrum + norm stats (1 streaming pass)
peaks = [p["mz"] for p in ds.pick_peaks(snr=3)]

seg  = spatial.auto_segment(ds, peaks)                       # regions
disc = spatial.discriminating_features(ds, seg.labels, peaks)
feat = annotate.build_feature_list(ds, peaks, mode="negative")   # identified feature list
img  = ds.ion_image(peaks[0])                               # numpy (height, width)

# atlas-style figures: tree-coloured segments as dots on black, and a coarse→fine movie
from smile_msi import atlasviz
hier = spatial.hierarchy(ds, peaks)
k = 8
labels = ds.to_image(spatial.cut(hier, k).astype(float))
atlasviz.dot_mosaic(labels, "segments.png", colors=spatial.segment_colors(hier, k))
atlasviz.splitter_movie(hier, ds, "splitting.gif")
```

### Reopen what the app saved (no GUI)

The app auto-saves each sample's whole analysis — regions, group tags, features, settings,
preprocessing — to a session file. `smile_msi.headless` turns one back into live state, so a
script picks up exactly where you left off in the app:

```python
from smile_msi import headless

for row in headless.managed_sessions():            # every slide you've worked on
    print(row["name"], row["n_pixels"], row["source_exists"])

slide = headless.open_slide("nerve-01.imzML")      # dataset + regions + groups + features
print(slide.summary()["resolved_groups"])          # {'Group A': 10378, 'Group B': 22282}
df = slide.api.run_analysis("roi_comparison", method="mwu")
```

`open_slide` re-applies the session's preprocessing and restores the fast cube sidecar, so
reopening a slide the app has already processed costs a fraction of a second rather than a
full pass over the `.ibd`. `headless.open_demo()` gives you the synthetic slide with no data
at all.

### AI assistant (MCP server)

`python -m smile_msi.mcpserver` speaks the [Model Context
Protocol](https://modelcontextprotocol.io), so an MCP client can drive the
engine directly: list the slides you have analysed, read the regions and results already on
one, pick peaks, run any analysis in the registry, render an ion image, identify lipids.

```bash
uv pip install -e '.[mcp]'     # the SDK is an optional extra, not part of the app
```

A project-scoped `.mcp.json` is committed, so an MCP client launched from this folder offers
the server on first run (approve it once). On Windows, or from another folder, register it
explicitly:

```bash
<path-to>\.venv\Scripts\python.exe -u -m smile_msi.mcpserver
```

It reads the app's saved sessions and **never writes to them** — result tables and figures go
to `~/.smile-msi/mcp-results` and the tool returns the path. Start an assistant off with
*list the slides* and *what has been run on this one*; both answer from disk without loading
a dataset. The tools are the same registry steps the app runs, so a result cannot drift from
what the app would show.

### Plain-language analysis chat (bring your own model)

`smile-msi chat` opens a chat in your browser where you describe an analysis in plain language
and a model runs it with the same tools the MCP server exposes. Every tool call is shown as it
runs, figures appear inline as they are made, and the whole session is written to an
append-only log (`~/.smile-msi/agent/logs/`, downloadable as Markdown with a replayable list of
the tool calls).

```bash
uv pip install -e '.[agent]'                       # Claude via the official SDK
smile-msi chat                                     # API key in Settings, ANTHROPIC_API_KEY, or `ant auth login`
smile-msi chat --provider local --model qwen3:14b  # any OpenAI-compatible server (Ollama default URL)
```

The chat does not need the `[gui]` extra. The base install runs it with a local model. The
`[agent]` extra adds the `anthropic` package, which only the Claude provider needs. The `[mcp]`
extra is separate: it adds the MCP SDK for external clients such as desktop assistants
(see above). The chat does not use it, and `[mcp]` does not install the chat's Claude support.

- **Your model.** Claude (default `claude-opus-5-5`, effort selectable) or a local model behind an
  OpenAI-compatible endpoint (Ollama, LM Studio, llama.cpp, vLLM — `--base-url`). A local setup
  needs no extra package and sends nothing off the machine. Tool use is only as good as the
  model's function calling.
- **New tools on the fly.** The model can write a new analysis tool (a short script plus declared
  parameters). Creating, editing or deleting a tool **asks for your approval** and shows the code;
  running an approved tool does not. Tools are versioned in `~/.smile-msi/agent/tools/` — every
  version is kept, and each run is logged with its version and code hash.
- **Analysis setup first.** Before the first message the chat asks for the decisions that shape
  every result — the question, the unit of replication, the FDR and effect-size thresholds, and
  the method settings (polarity, mass tolerances, normalization, peak picking, segmentation) from
  an **Analysis Profile** shared with the desktop app. The setup is logged, applied to the slide
  and filled into tool calls automatically; a call that uses a different value is flagged in the
  chat and logged as a deviation. It stays visible in a sidebar (*Setup* on narrow screens),
  can be changed mid-analysis (recorded), and can be saved as a new profile.
- **Flows.** An analysis you like can be saved as a flow (an ordered list of tool calls with
  `{{placeholders}}`) and replayed on another slide.
- **Safety.** The server binds to `127.0.0.1`, checks the `Host`/`Origin` headers and requires a
  per-launch token, so other web pages can't drive it; it only shows or serves PNG/JPG/CSV files
  from the SMILE MSI data folder, as inert content. An API key typed into Settings stays in
  memory — never written to the log or to disk. It runs in its own process, separate from the
  desktop app, with the results folder as its working directory.
- **What approval does and doesn't do.** Approval is a review step for the model's tools, not a
  sandbox: `run_script` runs ordinary Python with your permissions. To review every script too,
  tick *Ask before every script* in Settings (or start with `--approve-scripts`).
- **Review.** *Review* referees the analysis so far — automatic checks for pseudoreplication,
  ignored tool failures, over-claimed lipid IDs, p-values without effect sizes and deviations
  from the setup, plus a model-written referee report — all cited to the log.
- **Use them from other assistants too.** The MCP server exposes your user-made tools and flows
  (`list_user_tools`, `run_user_tool`, `run_flow`, …), so Claude Desktop can use what you built.
- **When something hangs.** *Stop* ends the turn: a tool still running after a moment is
  interrupted (a runaway script stops at its next Python instruction; a long numerical call
  stops when it returns). *New* does the same and starts fresh at once.

## Scientific notes & caveats
- **Lipid IDs are sum-composition level** (e.g. `PE 38:4`) and do not resolve true isobars or
  sn-position. The annotation FDR is high precisely because the in-silico database enumerates
  every composition — **confirm key hits with MS/MS.**
- **ROI AUC is exact** (rank-based, from per-pixel values), unlike the peak-table tool which can
  only approximate AUC from a mean and SD.
- **Normalization** matters — use TIC/RMS/median to remove pixel-to-pixel total-signal artifacts.
- Coverage = glycerophospholipids, ether/plasmalogens, lyso forms, sphingolipids (incl.
  sulfatides), **gangliosides** (GM/GD/GT series), **sterols & cholesteryl esters**, and fatty
  acids. Small metabolites and oxylipins still return unidentified.

## Tests
```bash
pytest -q
```

## License
Apache-2.0 — see [LICENSE](LICENSE). Third-party dependency licenses are listed in
[THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) (note: the optional desktop GUI links
PySide6 / Qt for Python under the LGPL-3.0).
