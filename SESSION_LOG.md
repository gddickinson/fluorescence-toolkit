# Session log

## 2026-11-27: deconvolution test made noise-robust
- CI failed on a different CPU: same seed, but last-bit differences changed the Poisson noise draw and the bead-pair
  dip fell to 0.14 (local 0.35). Over 30 draws at 50 photons the dip is 0.16-0.51 (10-90 %), lowest 0.06; the test now
  uses the median of 5 draws, and the help, methods and README state the spread.

## 2026-11-27: start/stop scripts
- `Start.command` / `Stop.command`: double-click in Finder (macOS); tested through `open` (Terminal), first run built `.venv`.
- `./start.sh`, `./stop.sh` and `./app.sh start|stop|status|restart` (background server, `.run/` pid/port/log,
  first start creates `.venv` if no Python has the requirements). Checked: start, already-running, custom port,
  port held by another program (refuses, never stops it), stopping a server started outside the script, fresh `.venv`.

## 2026-11-27: project created and first full build
- Scaffolded from the shared analysis-toolkit template (registry -> CLI / web / static demo / tests).
- **Built** 20 tools in 6 areas (12 routine, 8 advanced): background, flatfield, bleach, drift, nuclei, measure,
  puncta, coloc, object_coloc, frap, frap_diffusion, kymograph, ca_traces, ca_events, ca_spikes, deconv, denoise,
  unmix, fret, flim. Removed the template `spots` example (its LoG detector lives on in `core_spots.py`).
- Added input kinds `channels` (c, y, x) and `traces` (time + ROI columns) to `io.py`; synthetic generators split
  into `synth_cells`, `synth_coloc`, `synth_dynamics`, `synth_calcium`, `synth_optics`, `synth_fret_flim`; method
  maths in `core_*.py`. 7 workflows, 58 glossary terms; README, usage guide, methods, INTERFACE.
- **Decisions.**
  - Calcium ROI detection removes slow trends and the field-wide common signal before the correlation image: without
    it a fluctuating haze made background pixels correlate at 0.62 and only 7/10 active cells were found (now 10/10).
  - Event onsets are the interpolated half-amplitude crossing (smoothing does not shift it); the derivative detector
    stops at derivative valleys so bursts separate; events must last 0.3 s (0 false events in 2000 s of noise).
  - OASIS g and noise from a log-linear fit of the autocovariance over lags 1-5 (the lag-1 estimate with a spectral
    noise estimate gave g = 0.98 instead of 0.94).
  - Costes thresholds are reported as undefined (Otsu fallback) when channels are not positively correlated.
  - FRET background from a shared dark region of the three channels (per-channel darkest pixels biased a by 22 %).
  - PyWavelets is not in the environment, so the wavelet denoiser was replaced by non-local means and the noise SD
    is estimated from pixel differences.
- **Measured validation (demo data):** drift 0.35 px RMS; nuclei F1 0.91 (Otsu) / 1.00 (Li); FRAP mobile fraction
  0.702 (true 0.70); Soumpasis D 0.946 (true 1.0); ca_traces dF/F r = 0.991; ca_events F1 0.92, onset error 52 ms;
  OASIS spike correlation 0.988; deconvolution bead FWHM 332 -> 156 nm; Noise2Self picks the oracle parameter
  (18.2 -> 28.5 dB); unmixing r = 0.989; FRET E error 0.002; FLIM 0.61 / 3.02 ns (true 0.6 / 3.0), fraction RMS 0.045.
- **Known limits.** Bleach half-time 13 % long with the automatic offset (4 % with the true one). Deconvolution demo
  does not show semi-convergence within 150 iterations at the default background. Coloc random scenario is
  "significant" because both channels share diffuse cytoplasm (documented). OASIS tau estimate ~15 % short.
- Checks: pytest (124 passed, ~16 s), ruff clean, static-site smoke test of every route (no FAIL), files < 500 lines.
- **Next:** measured-PSF deconvolution, AR(2) spikes, polyline kymographs, interactive simulator page (see ROADMAP).
