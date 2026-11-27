# Usage guide

## Three ways to run a tool

1. **Web app**: `python run_web.py`, open http://127.0.0.1:8270, pick a tool, read its help, hover the **?** next to
   any parameter, upload a file (or keep the demo data) and press **Run**. Tables download as CSV.
2. **Command line**: `python -m fluorkit list`, `python -m fluorkit help TOOL`,
   `python -m fluorkit run TOOL my_file.tif -p name=value -o results/`. Without a file the tool runs on its
   synthetic demo data.
3. **Python**:
   ```python
   from fluorkit import registry, io
   data = io.load_path("stack", "my_movie.tif")
   res = registry.get("ca_traces").execute(data, {"fs": 20, "offset": 100})
   res.save("results/")      # result.json + PNGs + CSVs
   ```

## Input files

Always analyse raw, linear data: the original camera/detector values, not screenshots, not JPEGs, not images
whose contrast was auto-scaled. Know your camera offset (the value of a pixel with no light; often 100 counts) and
your pixel size and frame interval.

| kind | layout | tools |
|---|---|---|
| `image` | one 2-D image (TIFF, PNG, JPEG); a multi-page TIFF uses its first page | background, nuclei, deconv, denoise |
| `stack` | multi-page TIFF (t, y, x); for FLIM (time bins, y, x) covering one laser period | bleach, drift, frap_diffusion, kymograph, ca_traces, flim |
| `channels` | multi-page TIFF with one page per channel (an RGB or y, x, c image with up to 4 channels also works) | flatfield, measure, puncta, coloc, object_coloc, unmix, fret |
| `table` | CSV: `time` (s), `frap` (bleached ROI mean), optional `ref` (whole cell / unbleached region), `bg` | frap |
| `traces` | CSV: a time column (`time`, `t`, `time_s` or `frame`) and one numeric column per ROI | ca_events, ca_spikes |

Page orders that matter:
- `flatfield`: page 1 raw image, page 2 flat (uniform slide), page 3 dark frame (optional).
- `measure`: page 1 is segmented, page 2 (optional) is measured.
- `puncta`: page 1 nuclear stain, page 2 puncta channel.
- `fret`: pages 1-3 sample DD, DA, AA; pages 4-6 donor-only DD, DA, AA; pages 7-9 acceptor-only DD, DA, AA (needed
  to estimate the bleed-through coefficients; otherwise give `d` and `a`).
- `unmix`: one page per emission channel, evenly spaced; give the first wavelength and the spacing.

Large files: the web app accepts up to 200 MB. Movies of thousands of frames work but keep ROI-based tools fast by
cropping to the region of interest first.

## The parameters that matter most

- **Pixel size and frame interval** (`px_um`, `dt_s`, `fs`, `px_nm`): every physical number (D, speeds, distances,
  resolution) scales with them. Wrong metadata is the commonest source of wrong results.
- **Camera offset / background** (`offset`, `background`): ratios (dF/F, bleach correction, FRAP normalisation,
  FRET) are wrong if the offset is not subtracted. Measure it from a dark frame or a cell-free area.
- **Object size** (`radius` for background, `sigma` for spots, `min_distance` for nuclei): match them to the
  objects. Background radius larger than the biggest object to keep; spot sigma about spot radius / 1.4.
- **Thresholds in noise SDs** (`threshold` for spots, `k_on` for calcium events, `s_min_sd` for spikes): higher
  values give fewer, surer detections. Check them on a control.
- **Model choices** (`model` in FRAP, `method` in event detection, `psf_model` in deconvolution): the help explains
  when each applies; look at the residuals and the AIC.

## Worked examples

### Nuclei count and DNA content (command line)
```bash
python -m fluorkit run flatfield raw_flat_dark.tif -o out/ff          # 3-page TIFF: raw, flat, dark
python -m fluorkit run nuclei dapi.tif -p method=li -p min_distance=7 -o out/nuc
python -m fluorkit run measure dapi.tif -o out/measure                 # out/measure/*_measurements.csv
```

### Calcium imaging from movie to spikes (Python)
```python
from fluorkit import io, registry
from fluorkit.core_calcium import baseline, detect_rois, dff, extract_traces
from fluorkit.tools.ca_events import analyse_traces
from fluorkit.core_oasis import deconvolve
import numpy as np

movie = io.load_path("stack", "gcamp_movie.tif")            # (t, y, x), drift-corrected
labels, corr_img = detect_rois(movie, "correlation", min_size=20)
F, neuropil = extract_traces(movie, labels, offset=100.0, neuropil_coef=0.7)
D = dff(F, baseline(F, fs=20.0, method="percentile", window_s=15))
t = np.arange(movie.shape[0]) / 20.0
D_, onsets, events, smooth, fs = analyse_traces(t, D, input_is="dff", method="derivative", k_on=3.5)
spikes = [deconvolve(trace, fs=20.0, tau=1.0)["s"] for trace in D]   # tau for GCaMP6s ~1 s
```
`events[i]` is a list of dicts (onset_s, peak_s, amplitude, rise_s, decay_tau_s, fwhm_s, auc) for ROI i.

### Colocalisation (web app)
Open **Colocalisation: Pearson, Manders, Costes**, upload a 2-page TIFF (channel 1, channel 2), keep `auto cell mask`
and set the scramble block to your PSF width in pixels. Report Pearson's r, M1/M2 with the Costes thresholds and the
Costes P value, and show the cytofluorogram. For punctate labels also run **Object-based colocalisation** and compare
the paired fraction with the chance level it reports.

### FRAP (command line)
```bash
# frap.csv columns: time,frap,ref,bg   (several pre-bleach rows first)
python -m fluorkit run frap frap.csv -p model=auto -o out/frap
python -m fluorkit run frap_diffusion frap_movie.tif -p px_um=0.065 -p dt_s=0.05 -p offset=100 -o out/frapD
```

### FLIM phasors (Python)
```python
from fluorkit.core_spectral import phasor, reference_calibration, calibrate_phasor, two_component_line
g, s, n = phasor(tcspc_stack, period_ns=12.5)                         # stack: (bins, y, x)
phase, mod = reference_calibration(fluorescein_decay, tau_ref=4.0, period_ns=12.5)
g, s = calibrate_phasor(g, s, phase, mod)
p_long, p_short = two_component_line(g[n > 100], s[n > 100], n[n > 100])
```

## Reading the results

Each result has headline numbers (hover for what they mean), images, plots and tables. On the demo data, extra
numbers compare the result with the ground truth (they disappear for your own files). Notes underneath explain how
to interpret the result or warn about a choice. Every table can be downloaded as CSV; `result.json` from the command
line holds everything, including the parameters used.
