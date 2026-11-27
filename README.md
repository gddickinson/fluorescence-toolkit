# Fluorescence Image Analysis Toolkit

Twenty analysis tools for widefield and confocal fluorescence microscopy: 2-D images, time series and multi-channel
data. They cover the routine steps every imaging lab needs (background, shading and bleach correction, drift
correction, nuclei segmentation, per-cell measurements, puncta counting, colocalisation, FRAP, kymographs, calcium
imaging from movie to events) and newer methods (Richardson-Lucy deconvolution with TV regularisation,
self-supervised Noise2Self denoising, spectral unmixing, FRET by sensitised emission, FLIM phasors, OASIS spike
inference, Soumpasis diffusion FRAP, object-based colocalisation). Every tool runs on synthetic data with a known
answer, reports how close it gets, and explains what it does, when to use it and how it can mislead you. Use it from
a local web app, the command line or Python.

![Home page](docs/img/home.png)

## Who it is for

- **Lab tasks:** counting nuclei and measuring DNA content, puncta-per-cell screens, colocalisation studies that
  survive review, FRAP mobility measurements, calcium imaging from movie to events and spikes, vesicle transport
  kymographs, unmixing overlapping dyes, FRET and FLIM-FRET interaction assays, sharpening and denoising low-light
  images.
- **Job roles:** imaging scientist, image analysis scientist, microscopy core facility staff, cell biologist,
  high-content screening scientist, cell physiologist or neuroscientist doing calcium imaging.

## Tools

| id | area | level | what it does |
|---|---|---|---|
| `background` | Preprocessing | routine | Rolling-ball, top-hat or Gaussian background subtraction |
| `flatfield` | Preprocessing | routine | Flat-field and dark-frame correction of uneven illumination (or a retrospective estimate) |
| `bleach` | Preprocessing | routine | Photobleaching correction: exponential / biexponential fit, ratio, histogram matching |
| `drift` | Preprocessing | routine | Sub-pixel drift correction of a time series by phase correlation |
| `nuclei` | Segmentation & measurement | routine | Otsu / Li / triangle / Yen threshold + watershed nuclei segmentation, Dice and F1 vs truth |
| `measure` | Segmentation & measurement | routine | Per-object area, intensity and shape table; 2N/4N DNA-content split |
| `puncta` | Segmentation & measurement | routine | LoG puncta counted per cell (nuclei grown into cell territories) |
| `coloc` | Colocalisation | routine | Pearson, Manders M1/M2 with Costes thresholds, Costes randomisation, ICQ |
| `object_coloc` | Colocalisation | advanced | Nearest-neighbour object colocalisation vs random placement, chromatic-shift correction |
| `frap` | Dynamics: FRAP and kymographs | routine | Double normalisation, single/double exponential fit, mobile fraction, t1/2 |
| `frap_diffusion` | Dynamics: FRAP and kymographs | advanced | Soumpasis diffusion model fitted to a FRAP image series: D |
| `kymograph` | Dynamics: FRAP and kymographs | routine | Kymograph along a line; speeds and directions from the structure tensor |
| `ca_traces` | Calcium imaging | routine | Movie to ROIs (correlation image), neuropil subtraction, running F0, dF/F |
| `ca_events` | Calcium imaging | routine | Event detection (derivative or hysteresis) with onset, amplitude, rise, decay, FWHM, rates |
| `ca_spikes` | Calcium imaging | advanced | Spike inference by thresholded OASIS AR(1) deconvolution |
| `deconv` | Restoration and spectroscopy | advanced | Richardson-Lucy deconvolution with an Airy/Gaussian PSF, optional TV regularisation |
| `denoise` | Restoration and spectroscopy | advanced | Noise2Self (J-invariant) self-supervised calibration of TV / NL-means / Gaussian denoisers |
| `unmix` | Restoration and spectroscopy | advanced | Spectral unmixing by NNLS with model or NMF-estimated spectra |
| `fret` | Restoration and spectroscopy | advanced | Three-cube FRET: bleed-through from controls, sensitised emission, E per cell |
| `flim` | Restoration and spectroscopy | advanced | FLIM phasors: calibration, two lifetimes from the phasor line, component fractions |

(The last area is shown in the app as "Restoration and spectroscopy (advanced)".)

![Tool catalogue](docs/img/tools.png)

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-web.txt
python -m pytest -q                 # about 125 tests, under 30 s
python -m fluorkit list             # the tools, grouped by area
python run_web.py                   # http://127.0.0.1:8270
```

## Run the web app

```bash
./start.sh                    # starts http://127.0.0.1:8270 in the background and opens it
./stop.sh                     # stops it
./app.sh status               # also: ./app.sh start | stop | restart  [--port N] [--open]
```

On a Mac you can also double-click **Start.command** / **Stop.command** in Finder (they run the same
commands in a Terminal window). The first start uses `$PYTHON`, `./.venv` or `python3` if it has the packages in `requirements-web.txt`;
otherwise it creates `./.venv` and installs them (about a minute). The server runs in the background (log:
`.run/web.log`); `./stop.sh` also stops one the Project Hub started from this folder. In a terminal or on Windows:
`pip install -r requirements-web.txt` then `python run_web.py` (Ctrl-C stops it).

Open the address, pick a tool, read its help, hover any **?** for what a parameter does, then upload your own file
(or keep the demo data) and press **Run**. Images, plots and tables appear below; every table downloads as CSV.
The server listens only on 127.0.0.1.

![Calcium imaging tool page](docs/img/tool_ca_traces.png)

## Command line

```bash
python -m fluorkit list
python -m fluorkit help ca_events
python -m fluorkit run ca_traces movie.tif -p fs=20 -p offset=100 -o results/movie1
python -m fluorkit run ca_events results/movie1/05_df_f_traces_csv_for_the_event_tool.csv -p input_is=dff
python -m fluorkit run coloc            # no file: runs on the synthetic demo data
```

Each run writes `result.json`, one PNG per image and one CSV per table to the output folder.

## Python API

```python
from fluorkit import io, registry
from fluorkit.core_seg import segment_nuclei
from fluorkit.core_oasis import deconvolve

movie = io.load_path("stack", "movie.tif")
res = registry.get("ca_traces").execute(movie, {"fs": 20, "offset": 100})
res.save("results/movie1")

labels = segment_nuclei(io.load_path("image", "dapi.tif"), method="li", min_distance=6)
spikes = deconvolve(trace, fs=30.0, tau=0.5)["s"]      # trace: 1-D dF/F array
```

The work functions (`core_*.py` and the functions at the top of each `tools/*.py`) are plain numpy/scipy code that
can be used without the registry.

## Static demo site

`python scripts/build_static.py --out site` exports every tool's description and its demo result (computed by the
real API) to a static site (about 3.5 MB) that can be hosted anywhere. It shows exactly what the server returns for
the synthetic data; analysing your own files needs the local app.

## Input formats

| kind | used by | accepted |
|---|---|---|
| `image` | background, nuclei, deconv, denoise | single-channel TIFF/PNG/JPEG (first plane of a multi-page TIFF) |
| `stack` | bleach, drift, frap_diffusion, kymograph, ca_traces, flim | multi-page TIFF, (t, y, x); for FLIM (time bins, y, x) |
| `channels` | flatfield, measure, puncta, coloc, object_coloc, unmix, fret | multi-page TIFF, one page per channel (or y, x, c with up to 4 channels) |
| `table` | frap | CSV with `time`, `frap` and optional `ref`, `bg` columns |
| `traces` | ca_events, ca_spikes | CSV with a `time` (or `t`, `time_s`, `frame`) column and one numeric column per ROI |

Each tool page states the exact layout (e.g. FRET pages 1-3 = DD, DA, AA; 4-9 = single-label controls). Use raw,
linear data: no autoscaling, no JPEG for quantification. See [docs/usage_guide.md](docs/usage_guide.md).

## Validation summary

Measured by running each tool on its synthetic demo data with default parameters (and in `tests/`); details and
caveats in [docs/methods.md](docs/methods.md).

| tool | measure | result |
|---|---|---|
| background | RMS error of the background (range ~100 counts) | 3.3 counts (rolling ball); 98.5 % of object signal kept |
| flatfield | CV of 40 identical nuclei | 12.3 % raw, 1.2 % corrected |
| bleach | correction error vs the true unbleached mean | 2.8 % RMS; real oscillation kept (r = 0.98) |
| drift | RMS drift error (drift up to 19 px) | 0.35 px |
| nuclei | Dice / object F1 at IoU 0.5 (Otsu) | 0.90 / 0.91 (Li threshold: 0.92 / 1.00) |
| measure | 2N/4N calls correct | 100 % (36 nuclei) |
| puncta | spot recall / precision; per-cell count MAE | 0.99 / 1.00; 0.07 puncta |
| coloc | Manders M1 / M2 (Costes) vs truth | 0.58 / 0.56 vs 0.54 / 0.52 |
| object_coloc | fraction of ch1 puncta with a partner | 0.57 vs true 0.59 (chance 0.07) |
| frap | mobile fraction; t1/2 | 0.702 vs 0.70; 4.51 s vs 4.62 s |
| frap_diffusion | diffusion coefficient | 0.946 vs 1.0 um^2/s |
| kymograph | per-particle speed error | 0.010 um/s (speeds 0.05-0.12 um/s) |
| ca_traces | active cells found; dF/F correlation with truth | 10/10; r = 0.991 (0.941 without neuropil correction) |
| ca_events | precision / recall / F1; onset error | 1.00 / 0.85 / 0.92; 52 ms median at 10 Hz |
| ca_spikes | spike-train correlation (50 ms smoothing); spike count | 0.988; 336 inferred vs 349 true |
| deconv | bead FWHM; dip between two beads 300 nm apart | 332 to 156 nm; 0.01 to 0.35 (0.16-0.51 over noise draws) |
| denoise | PSNR; self-supervised vs oracle parameter | 18.2 to 28.5 dB; same parameter as the oracle |
| unmix | correlation with true abundance (3 dyes) | 0.989 (0.829 using each dye's peak channel) |
| fret | per-cell E mean absolute error | 0.002 (d and a estimated from controls) |
| flim | lifetimes; fraction RMS error | 0.61 / 3.02 ns vs 0.6 / 3.0 ns; 0.045 |

These are checks on idealised synthetic data; real data add complications that each tool's help text describes.

## Testing

```bash
python -m pytest -q                       # contract tests + quantitative tests per area (~16 s)
python -m ruff check .
python scripts/screenshots.py --static "" tools workflows glossary tool/coloc   # browser smoke test
```

`tests/test_registry.py` and `tests/test_web.py` check that every tool is documented, runs its demo and is served
by the API; `test_preprocess.py`, `test_segmentation.py`, `test_coloc.py`, `test_dynamics.py`, `test_calcium.py`,
`test_restore_spectral.py` and `test_io.py` check results against ground truth and edge cases.

## Project layout

```
fluorkit/            package: registry, results, render, io, synth*.py, core_*.py, cli
fluorkit/tools/      one module per group of tools (importing it registers them)
fluorkit/web/        FastAPI app + static front end (plain ES modules)
scripts/             build_static.py, screenshots.py
tests/               contract and quantitative tests
docs/                usage_guide.md, methods.md, img/
```

See [INTERFACE.md](INTERFACE.md) for a module-by-module map.

## Credits

Built by George Dickinson with Claude Code (Anthropic).

Methods are implemented from the original publications cited in each tool's help and in
[docs/methods.md](docs/methods.md), including Sternberg (rolling ball), Otsu, Li & Tam, Manders et al., Costes et
al., Phair et al., Soumpasis, Smith & Hausser, Friedrich, Zhou & Paninski (OASIS), Richardson, Lucy, Dey et al.,
Batson & Royer (Noise2Self), Makitalo & Foi, Zal & Gascoigne and Digman et al. Built on numpy, scipy, scikit-image,
scikit-learn, pandas, tifffile and FastAPI. All demo data are synthetic.

## Licence

MIT (see [LICENSE](LICENSE)).
