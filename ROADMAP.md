# Fluorescence Image Analysis Toolkit: Roadmap

## Done
- [x] Tool registry, CLI, web app (tool pages with tooltips and help), static demo site, tests
- [x] 20 tools in 6 areas (12 routine, 8 advanced), each with synthetic ground-truth demo and measured validation
- [x] Preprocessing: background (rolling ball / top-hat / Gaussian), flat-field + dark frame, bleach correction, drift
- [x] Segmentation and measurement: threshold + watershed nuclei, per-object table with 2N/4N split, puncta per cell
- [x] Colocalisation: Pearson / Manders / Costes thresholds and randomisation / ICQ; object-based NN colocalisation
- [x] Dynamics: FRAP (exponential, Soumpasis diffusion), kymograph with structure-tensor velocities
- [x] Calcium imaging: correlation-image ROIs, neuropil, running F0, dF/F; event detection and kinetics; OASIS spikes
- [x] Advanced: Richardson-Lucy (+TV) deconvolution, Noise2Self denoiser calibration, NNLS/NMF unmixing, three-cube
      FRET, FLIM phasors
- [x] 7 workflows, 58 glossary terms, README / usage guide / methods with measured validation, ~125 tests
- [x] Field-themed background animation and icon

## Next
- [ ] Measured-PSF input for `deconv` (upload a bead image) and 3-D (z-stack) deconvolution
- [ ] AR(2) OASIS for fast frame rates; per-ROI tau estimation report in `ca_events`
- [ ] Segmented (polyline) kymograph lines and per-track (run-length, pause) statistics
- [ ] FRAP: Kang et al. effective-radius correction for confocal bleaches; reaction-diffusion model
- [ ] Cell (not only nucleus) segmentation from a membrane or cytoplasm channel for `puncta` and `measure`
- [ ] Interactive page: live FRAP / phasor simulator in JS

## Ideas
- [ ] Optional Cellpose / StarDist backends for `nuclei` (optional import, classical fallback)
- [ ] Ripley's cross-K / pair-correlation colocalisation with edge correction
- [ ] Batch mode: run one tool over a folder of files and merge the tables
- [ ] Multi-harmonic phasors and three-component FLIM unmixing
