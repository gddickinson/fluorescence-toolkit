# INTERFACE: navigation map

## Top level
| Path | Purpose |
|---|---|
| `README.md` | Overview, who it is for, tool table, quick start, run the web app, CLI, Python API, input formats, validation summary |
| `CLAUDE.md` | Instructions for Claude (conventions, checks) |
| `ROADMAP.md` / `SESSION_LOG.md` | Done / next / ideas; dated session entries |
| `docs/usage_guide.md` | Input layouts, parameters that matter, worked CLI/Python examples |
| `docs/methods.md` | Per tool: algorithm, assumptions, validation as measured, references |
| `docs/img/` | Screenshots used in the README (`scripts/screenshots.py --shots`) |
| `run_web.py` | Start the web app on http://127.0.0.1:8270 |
| `app.sh`, `start.sh`, `stop.sh`, `Start.command`, `Stop.command` | Start/stop the web app in the background (`./app.sh start\|stop\|status\|restart [--port N] [--open]`; pid, port and log in `.run/`, git-ignored); first start creates `.venv` if needed; the `.command` files are the macOS double-click versions |
| `requirements*.txt`, `pyproject.toml` | Pinned dependencies; ruff (line length 120) and pytest settings |

## Package `fluorkit/` (framework)
| Module | Contents |
|---|---|
| `registry.py` | `Param`, `Tool` (`resolve`, `execute`, `describe`), `register`, `get`, `all_tools`, `areas`, `LEVELS` |
| `results.py` | `Result`: `metric`, `image` (with point overlays), `table`, `plot`, `note`, `to_dict`, `save` |
| `render.py` | Colour maps (`lut`, `to_rgb`, `labels`), `composite`, `to_png_data_url`, `slug` |
| `io.py` | Loaders by kind: `image`, `stack`, `volume`, `channels` (c, y, x), `table`, `traces` ({t, names, F}), `text`; `load`, `load_path` |
| `glossary.py` | `GLOSSARY` (58 terms) |
| `workflows.py` | `WORKFLOWS` (7 end-to-end tasks with job roles) |
| `cli.py`, `__main__.py` | `python -m fluorkit list / help TOOL / run TOOL [FILE] -p k=v -o DIR` |

## Synthetic data (seeded, with ground truth)
| Module | Generators |
|---|---|
| `synth.py` | Shared: `rng`, `camera` (Poisson + offset + read noise), `gaussian_spots`, `smooth_field`, `vignette`, `ellipse_labels` |
| `synth_cells.py` | `nuclei` (2N/4N content), `puncta_cells`, `uneven_background`, `flatfield` |
| `synth_coloc.py` | `coloc_pair(scenario=partial/anti/random, shift)` with true M1/M2 and paired fraction |
| `synth_dynamics.py` | `cell_field`, `bleaching`, `drift`, `frap_table`, `frap_diffusion` (exact Fourier diffusion), `kymo_movie` |
| `synth_calcium.py` | `transient`, `event_train`, `movie` (cells, haze, bleaching), `traces` (bursts, small events), `spike_traces` (AR(1)) |
| `synth_optics.py` | `psf` (Airy / Gaussian), `fft_convolve`, `deconv_target`, `lowlight`, `emission_spectrum`, `spectral` |
| `synth_fret_flim.py` | `fret` (sample + donor-only + acceptor-only), `decay_model`, `flim` (two lifetimes, IRF, reference) |

## Method cores (pure functions, importable without the registry)
| Module | Key functions |
|---|---|
| `core_seg.py` | `threshold`, `segment_nuclei` (threshold + distance-transform watershed), `dice`, `iou_matrix`, `match_objects`, `outlines`, `overlay_outlines` |
| `core_spots.py` | `log_response`, `detect_spots`, `refine_centroids`, `match` |
| `core_fit.py` | `exp_decay`, `biexp_decay`, `fit_exp_decay`, `r_squared`, `aic` |
| `core_coloc.py` | `pearson`, `manders`, `orthogonal_fit`, `costes_threshold`, `block_scramble`, `costes_randomisation`, `icq`, `auto_mask` |
| `core_frap.py` | `find_bleach`, `normalise` (double normalisation), `rec_single`, `rec_double`, `fit_recovery`, `soumpasis`, `fit_soumpasis` |
| `core_calcium.py` | `remove_common`, `correlation_image`, `activity_image`, `detect_rois`, `neuropil_masks`, `extract_traces`, `baseline`, `dff` |
| `core_events.py` | `baseline_noise`, `detect_events` (derivative / threshold), `kinetics`, `match_times` |
| `core_oasis.py` | `oasis_ar1`, `autocov`, `estimate_ar1`, `deconvolve` |
| `core_restore.py` | `otf`, `richardson_lucy` (+TV), `anscombe`, `inverse_anscombe`, `j_invariant`, `calibrate` |
| `core_spectral.py` | `unmix_nnls`, `nmf_spectra`, `channel_slope`, `fret_efficiency`, `phasor`, `lifetime_phasor`, `calibrate_phasor`, `reference_calibration`, `two_component_line`, `phasor_tau`, `fraction_on_line` |

## Tools `fluorkit/tools/` (importing the package registers them)
| Module | Tool ids (level) | Work functions |
|---|---|---|
| `background.py` | `background`, `flatfield` (routine) | `estimate_background`, `flatfield_correct`, `object_cv` |
| `timeseries.py` | `bleach`, `drift` (routine) | `bleach_correct`, `estimate_drift`, `apply_drift` |
| `segment.py` | `nuclei` (routine) | uses `core_seg`; `SEG_PARAMS` shared with measure |
| `measure.py` | `measure`, `puncta` (routine) | `local_background`, `measure_objects`, `two_class_split`, `puncta_per_cell` |
| `coloc.py` | `coloc` (routine), `object_coloc` (advanced) | `prepare`, `nn_coloc` |
| `frap.py` | `frap` (routine), `frap_diffusion` (advanced) | `bleach_roi` |
| `kymograph.py` | `kymograph` (routine) | `kymograph`, `tensor_velocity`, `track_mask` |
| `calcium.py` | `ca_traces` (routine) | `stacked` (plot helper) |
| `ca_events.py` | `ca_events` (routine) | `analyse_traces` |
| `spikes.py` | `ca_spikes` (advanced) | uses `core_oasis.deconvolve` |
| `restore.py` | `deconv`, `denoise` (advanced) | `bead_fwhm`, `pair_dip`, `DENOISERS` |
| `spectral.py` | `unmix`, `fret` (advanced) | `subtract_background` |
| `flim.py` | `flim` (advanced) | `phasor_histogram` |

## Web `fluorkit/web/`
| File | Contents |
|---|---|
| `app.py` | FastAPI app: `/api/info`, `/api/tools`, `/api/demo/{id}` (cached), `POST /api/run/{id}`, `/api/glossary`, `/api/workflows`, `/api/docs/{name}`; `STATIC_ENDPOINTS` |
| `static/index.html`, `main.js` | Shell and lazy router; `background.js` = flashing fluorescent puncta (off under reduced motion); `icon.svg` = cell with nucleus and puncta |
| `static/home.js`, `tools.js`, `result.js`, `plot.js`, `workflows.js`, `docs.js`, `md.js`, `static_api.js` | Pages built from the registry; result renderer; SVG plots; markdown |
| `static/core.js`, `style.css` | Shared kit (do not edit); project styles in `style_app.css` |

## Scripts and tests
| Path | Purpose |
|---|---|
| `scripts/build_static.py` | Export the static demo site (real API responses as JSON) |
| `scripts/screenshots.py` | Playwright smoke test of routes; `--shots` saves `docs/img/*.png` |
| `tests/test_registry.py`, `tests/test_web.py` | Contract tests: documentation, demos, API, static build, JS tests |
| `tests/test_preprocess.py` | background, flat-field, bleaching, drift vs truth |
| `tests/test_segmentation.py` | Dice/F1, watershed splitting, DNA-content split, puncta per cell |
| `tests/test_coloc.py` | Manders vs truth, anti-colocalisation, TLS fit, block scramble, object colocalisation |
| `tests/test_dynamics.py` | FRAP fits, Soumpasis D, kymograph velocities |
| `tests/test_calcium.py` | correlation image, ROIs/dF/F, event scores, false-event rate, kinetics, OASIS exactness, spike correlation |
| `tests/test_restore_spectral.py` | PSF, RL, Anscombe, Noise2Self, unmixing, FRET, phasors |
| `tests/test_io.py` | `channels` and `traces` loaders; ca_traces CSV feeds ca_events |

## Data flow
Upload / file -> `io.load(kind)` -> `Tool.execute` (`resolve` params -> `run`) -> work functions in `tools/*.py` and
`core_*.py` -> `Result` -> JSON (web), folder of JSON/PNG/CSV (CLI), or static JSON (`build_static.py`). Demos call
the `synth*.py` generators; results then also carry ground-truth metrics. Tables exported by one tool feed another
(e.g. `ca_traces` dF/F CSV -> `ca_events` / `ca_spikes` via the `traces` loader).
