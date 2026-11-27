"""Calcium imaging, movie to dF/F traces: activity image, automatic ROIs, neuropil subtraction, baseline and dF/F."""
from __future__ import annotations

import numpy as np

from .. import synth_calcium
from ..core_calcium import baseline, detect_rois, dff, extract_traces
from ..core_seg import iou_matrix, overlay_outlines
from ..registry import Param, Tool, register
from ..results import Result

AREA = "Calcium imaging"
PALETTE = ["#3dff8f", "#ff3fa4", "#4f9dff", "#ffd23f", "#b48cff", "#3fe0ff", "#ff8f3d", "#c8ff3d"]


def stacked(t, rows, names, gap=None, truth=None, n_max=10):
    """Plot series for traces stacked with a vertical offset (optional dashed truth under each)."""
    rows = np.asarray(rows)[:n_max]
    gap = gap or (float(np.nanpercentile(rows, 99.5)) * 1.1 if rows.size else 1.0)
    out = []
    for i, r in enumerate(rows):
        if truth is not None and i < len(truth) and truth[i] is not None:
            out.append({"name": f"{names[i]} truth" if i == 0 else "", "x": t, "y": np.asarray(truth[i]) + i * gap,
                        "kind": "line", "color": "#666a80"})
        out.append({"name": names[i], "x": t, "y": r + i * gap, "kind": "line", "color": PALETTE[i % len(PALETTE)]})
    return out, gap


def _demo():
    return synth_calcium.movie()


def _run(data, fs, offset, roi_method, neuropil, baseline_method, window_s, min_size):
    stack = data["stack"] if isinstance(data, dict) else np.asarray(data, float)
    if stack.ndim != 3 or len(stack) < 10:
        raise ValueError("need a movie (t, y, x) with at least 10 frames")
    lab, act = detect_rois(stack, roi_method, min_size)
    res = Result(title="Calcium imaging: ROIs and dF/F")
    res.metric("ROIs", int(lab.max()), help="Cells found in the activity image.")
    if lab.max() == 0:
        res.note("No ROIs found: try the `mean` ROI method or a smaller minimum size.")
        return res
    F, Np = extract_traces(stack, lab, offset, neuropil)
    F0 = baseline(F, fs, baseline_method, window_s)
    D = dff(F, F0)
    t = np.arange(stack.shape[0]) / fs
    snr = D.max(1) / np.maximum(1.4826 * np.median(np.abs(np.diff(D, axis=1)), 1) / np.sqrt(2), 1e-9)
    res.metric("Median peak dF/F", float(np.median(D.max(1))), "", help="Median over ROIs of the largest dF/F.")
    truth_rows = None
    if isinstance(data, dict) and "labels" in data:
        tl = data["labels"]
        m = iou_matrix(lab, tl)
        best = m.argmax(1)
        ok = m.max(1) > 0.3
        n_act = int(data["active"].sum())
        found_act = len({b for b, o in zip(best, ok) if o and data["active"][b]})
        res.metric("Active cells found", f"{found_act} / {n_act}", help="True active cells overlapped (IoU > 0.3) "
                                                                        "by a detected ROI.")
        res.metric("False ROIs", int((~ok).sum()), help="Detected ROIs that match no true cell.")
        cors, cors0 = [], []
        F_raw, _ = extract_traces(stack, lab, offset, 0.0)
        D0 = dff(F_raw, baseline(F_raw, fs, baseline_method, window_s))
        truth_rows = []
        for i in range(len(D)):
            if ok[i] and data["active"][best[i]]:
                tr = data["dff_true"][best[i]]
                cors.append(np.corrcoef(D[i], tr)[0, 1])
                cors0.append(np.corrcoef(D0[i], tr)[0, 1])
                truth_rows.append(tr)
            else:
                truth_rows.append(None)
        if cors:
            res.metric("dF/F vs truth (r)", float(np.median(cors)), help="Median correlation of each ROI's dF/F "
                                                                         "with the true dF/F of its cell.")
            res.metric("Same without neuropil correction", float(np.median(cors0)),
                       help="With coefficient 0 the fluctuating haze leaks into every trace.")
    res.image("Activity image and ROIs", overlay_outlines(act, lab), f"{roi_method} image; green: ROI outlines.",
              cmap="magma")
    res.image("Mean image", stack.mean(0), "Silent cells are visible here but not in the correlation image.",
              cmap="gray")
    hm = np.repeat(D, max(1, 200 // max(len(D), 1)), axis=0)
    res.image("dF/F heat map (ROI x time)", hm, "Each band is one ROI, time runs right; bright = high dF/F.",
              cmap="fire", vmin=0)
    series, gap = stacked(t, D, [f"roi_{i + 1}" for i in range(len(D))], truth=truth_rows)
    res.plot("dF/F traces (first 10 ROIs)", series, "time (s)", f"dF/F (traces offset by {gap:.2f})",
             caption="Coloured: measured; grey underneath (demo only): the true dF/F of the matched cell.")
    rows = [[i + 1, round(float(np.mean(np.nonzero(lab == i + 1)[1])), 1),
             round(float(np.mean(np.nonzero(lab == i + 1)[0])), 1), int((lab == i + 1).sum()),
             round(float(F0[i].mean()), 2), round(float(D[i].max()), 3), round(float(snr[i]), 1)]
            for i in range(len(D))]
    res.table("ROIs", ["roi", "x", "y", "area_px", "mean_F0", "max_dff", "peak_snr"], rows)
    res.table("dF/F traces (CSV for the event tool)", ["time"] + [f"roi_{i + 1}" for i in range(len(D))],
              np.column_stack([np.round(t, 4), np.round(D.T, 5)]), max_rows=100000,
              caption="Download this table and upload it to 'Calcium events' (input: dF/F).")
    res.note("dF/F = (F - F0) / F0 with F the ROI mean minus the camera offset and minus the neuropil coefficient "
             "x the surrounding annulus. Too low an offset makes F0 too large and shrinks every dF/F.")
    return res


register(Tool(
    id="ca_traces", title="Calcium imaging: ROIs and dF/F", area=AREA, level="routine",
    summary="From a calcium movie to cell ROIs and dF/F traces, with neuropil subtraction and a running baseline.",
    help="""**What it does.** Finds active cells in a calcium-imaging movie (GCaMP, Fluo-4, Cal-520, ...), extracts
each cell's fluorescence over time, removes contamination from the surrounding out-of-focus signal, estimates the
resting baseline F0 and converts to dF/F.

**When to use it.** Neuronal or astrocyte population imaging, cardiomyocyte or beta-cell calcium, plate-reader-like
experiments imaged under a microscope: any time you need one trace per cell from a movie.

**How it works.** ROIs: slow trends (31-frame running mean) and the field-wide common signal (each pixel's regression on
the global mean trace: haze, bleaching, lamp flicker) are removed first; the local correlation image (mean temporal
correlation of each pixel with its 8 neighbours; Smith & Hausser 2010) then highlights pixels that fluctuate
together, i.e. active cells; Otsu threshold + watershed split it into ROIs. `std` uses the temporal SD after
removing slow trends; `mean` finds every labelled cell (including
silent ones). Traces: ROI mean minus camera offset minus `neuropil` x the mean of an annulus 2-8 px outside the ROI
(other ROIs excluded). Baseline: running 10th percentile over `window_s` (tracks bleaching and drift), then smoothed.
`dF/F = (F - F0) / F0`.

**Pitfalls.** The camera offset must be removed before dividing, or dF/F shrinks. A percentile window shorter than
the longest burst of activity pulls F0 up into the events. Neuropil coefficients near 0.7 are conventional but
data-dependent; over-subtraction makes traces negative. Correlation images miss cells that never fire (by design)
and can merge touching co-active cells. Run drift correction first if the sample moves.

**On the demo data.** 14 cells (about 80 % active) imaged at 10 Hz for 30 s, transients of 0.6-2 dF/F with a 0.7 s
decay, a fluctuating out-of-focus haze, slow bleaching and shot noise. The truth is drawn under each trace.""",
    input_kind="stack", run=_run, demo=_demo,
    input_help="Multi-page TIFF movie (t, y, x), drift-corrected. Set the frame rate and camera offset.",
    params=[
        Param("fs", "Frame rate", "float", 10.0, "Frames per second of the movie.", 0.01, 2000, 0.5, unit="Hz"),
        Param("offset", "Camera offset", "float", 100.0, "Counts of a pixel with no light (dark frame mean).",
              0, 65535, 1, unit="counts"),
        Param("roi_method", "ROI image", "choice", "correlation",
              "correlation: active cells (best for sparse firing); std: active cells by temporal SD; mean: all "
              "labelled cells, including silent ones.", choices=["correlation", "std", "mean"]),
        Param("neuropil", "Neuropil coefficient", "float", 0.7,
              "Fraction of the surrounding annulus signal subtracted from each ROI (0 = no correction).", 0, 1.5, 0.05),
        Param("baseline_method", "Baseline (F0)", "choice", "percentile",
              "percentile: running low percentile (follows drift); first: mean of the first 20 frames; median: one "
              "value per trace.", choices=["percentile", "first", "median"]),
        Param("window_s", "Baseline window", "float", 15.0,
              "Length of the running-percentile window; longer than the longest burst of activity.", 1, 600, 1,
              unit="s"),
        Param("min_size", "Min. ROI size", "int", 20, "Smaller candidate ROIs are discarded.", 1, 2000, 1, unit="px"),
    ],
    references=["Smith S.L. & Hausser M. (2010) Parallel processing of visual space by neighboring neurons in mouse "
                "visual cortex. Nature Neuroscience 13:1144-1149.",
                "Pachitariu M. et al. (2017) Suite2p: beyond 10,000 neurons with standard two-photon microscopy. "
                "bioRxiv 061507.",
                "Jia H., Rochefort N.L., Chen X. & Konnerth A. (2011) In vivo two-photon imaging of sensory-evoked "
                "dendritic calcium signals in cortical neurons. Nature Protocols 6:28-35."],
    tags=["calcium", "GCaMP", "dF/F", "ROI", "neuropil"],
))
