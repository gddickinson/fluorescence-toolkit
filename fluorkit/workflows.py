"""Worked workflows: which tools to chain for a common task, and why (shown on the Workflows page).

Each workflow: id, title, goal (one sentence), roles (job titles that do this work), steps [{tool, why}].
Every `tool` must be a registered tool id (checked by tests/test_registry.py).
"""
WORKFLOWS = [
    {"id": "nuclei-dna", "title": "Nuclei count, intensity and DNA content per cell",
     "goal": "Count nuclei in a DAPI/Hoechst image and get a per-cell table with size, intensity and a 2N/4N call.",
     "roles": ["High-content screening scientist", "Image analysis scientist", "Cell biologist"],
     "steps": [
         {"tool": "flatfield", "why": "Even out the illumination first: vignetting alone spreads identical nuclei "
                                      "by 10-20 % in intensity and biases integrated intensities."},
         {"tool": "background", "why": "Remove residual haze so the threshold and the integrated intensity start "
                                       "from zero."},
         {"tool": "nuclei", "why": "Segment and split touching nuclei; compare threshold rules on a few fields and "
                                   "check the outlines by eye."},
         {"tool": "measure", "why": "Tabulate per-nucleus area, mean and integrated intensity; the integrated "
                                    "intensity histogram gives the G1 / G2 split."}]},
    {"id": "puncta-screen", "title": "Puncta per cell in a screen",
     "goal": "Score foci, granules or vesicles per cell, the classic high-content phenotype.",
     "roles": ["High-content screening scientist", "Image analysis scientist", "Research associate"],
     "steps": [
         {"tool": "flatfield", "why": "Shading changes spot brightness across the field and with it the detection "
                                      "rate; correct it so wells and field positions are comparable."},
         {"tool": "nuclei", "why": "Nuclei are the anchor of every cell; check that they are split correctly."},
         {"tool": "puncta", "why": "Grow cell territories from the nuclei, detect puncta by LoG and count per cell; "
                                   "tune the threshold on control wells."}]},
    {"id": "coloc-right", "title": "A colocalisation study done right",
     "goal": "Decide whether protein A and marker B share compartments, with statistics that survive review.",
     "roles": ["Microscopy core staff", "Cell biologist", "Imaging scientist"],
     "steps": [
         {"tool": "background", "why": "Shared background and haze make any two channels correlate; remove it "
                                       "(and image single-labelled controls to rule out bleed-through)."},
         {"tool": "deconv", "why": "Optional: widefield blur merges nearby structures; deconvolution sharpens them "
                                   "before a pixel-based analysis (use the same settings for every condition)."},
         {"tool": "coloc", "why": "Pearson's r inside cells, Manders M1/M2 above Costes thresholds and the Costes "
                                  "randomisation test; report thresholds and the ROI."},
         {"tool": "object_coloc", "why": "For punctate labels, count how many A puncta have a B partner and compare "
                                         "with random placement at the same density."}]},
    {"id": "frap", "title": "A FRAP experiment from movie to mobility",
     "goal": "Measure the mobile fraction and exchange rate (or diffusion coefficient) of a GFP fusion.",
     "roles": ["Cell biologist", "Biophysicist", "Microscopy core staff"],
     "steps": [
         {"tool": "drift", "why": "A moving cell or stage puts the bleach ROI on the wrong pixels; register first."},
         {"tool": "frap", "why": "Double-normalise the ROI, reference and background intensities and fit "
                                 "exponential recovery: mobile fraction and t1/2."},
         {"tool": "frap_diffusion", "why": "If recovery looks diffusion-limited (fast start, long tail; check the "
                                           "AIC), fit the Soumpasis model on the image series for D."}]},
    {"id": "calcium", "title": "Calcium imaging: from movie to events",
     "goal": "Turn a calcium-imaging movie into per-cell dF/F traces, events with kinetics, and spike estimates.",
     "roles": ["Imaging scientist", "Neuroscientist", "Image analysis scientist", "Cell physiologist"],
     "steps": [
         {"tool": "drift", "why": "Motion moves cells out of their ROIs and creates fake transients; correct it."},
         {"tool": "ca_traces", "why": "Find active cells in the correlation image, subtract neuropil, estimate a "
                                      "running F0 and compute dF/F (exported as a CSV)."},
         {"tool": "ca_events", "why": "Detect transients (derivative detector separates bursts) and measure "
                                      "amplitude, rise, decay, FWHM and rates per cell."},
         {"tool": "ca_spikes", "why": "For fast indicators and neurons, deconvolve to spike estimates (OASIS) "
                                      "before computing correlations between cells."}]},
    {"id": "spectral-fret", "title": "Spectral imaging, unmixing and FRET",
     "goal": "Separate overlapping fluorophores, then quantify an interaction by FRET (intensity and lifetime).",
     "roles": ["Imaging scientist", "Biophysicist", "Microscopy core staff"],
     "steps": [
         {"tool": "unmix", "why": "Lambda stacks: unmix overlapping dyes (and autofluorescence) with reference "
                                  "spectra or NMF before any per-channel analysis."},
         {"tool": "fret", "why": "Three-cube sensitised emission: estimate bleed-through from single-label "
                                 "controls and compute E per cell."},
         {"tool": "flim", "why": "Cross-check with donor lifetime: FRET shortens it, and phasors give the "
                                 "fraction of interacting donors without fitting."}]},
    {"id": "low-light-transport", "title": "Transport in low-light movies",
     "goal": "Measure vesicle speeds along neurites from gentle, noisy live imaging.",
     "roles": ["Imaging scientist", "Neuroscientist", "Image analysis scientist"],
     "steps": [
         {"tool": "bleach", "why": "Long movies fade; correct bleaching so late frames are not lost in noise."},
         {"tool": "denoise", "why": "Calibrate a denoiser on the data itself (Noise2Self) to recover structure "
                                    "from few photons, frame by frame."},
         {"tool": "kymograph", "why": "Sample along the neurite and measure speeds and directions from track "
                                      "slopes."}]},
]
