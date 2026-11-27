"""Preprocessing of time series: photobleaching correction and drift (registration) correction."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage.exposure import match_histograms
from skimage.registration import phase_cross_correlation

from .. import synth_dynamics
from ..core_fit import biexp_decay, fit_exp_decay
from ..registry import Param, Tool, register
from ..results import Result

AREA = "Preprocessing"


def bleach_correct(stack: np.ndarray, method: str = "exponential", offset: float | None = None):
    """Correct photobleaching in a (t, y, x) stack. The camera offset / background (`offset`, default the 0.5th
    percentile of the stack) is removed first, because only the fluorescence bleaches.
    exponential: fit a*exp(-t/tau)+c to the mean intensity and divide each frame by the fit (normalised to frame 0);
    biexponential: same with two decay phases; ratio: divide each frame by its own mean (also removes real global
    changes!); histogram: match every frame's histogram to frame 0 (for display/segmentation, not quantification).
    Returns (corrected stack, info dict with the mean trace, fit and tau)."""
    s = np.asarray(stack, float)
    off = float(np.percentile(s, 0.5)) if offset is None else float(offset)
    sig = s - off
    mean = sig.reshape(len(s), -1).mean(1)
    t = np.arange(len(s), dtype=float)
    info = {"mean": mean, "offset": off, "fit": None, "tau": float("nan"), "t_half": float("nan")}
    if method == "exponential":
        p, fit = fit_exp_decay(t, mean)
        info.update(fit=fit, tau=p["tau"])
    elif method == "biexponential":
        from scipy.optimize import curve_fit
        p1, _ = fit_exp_decay(t, mean)
        p0 = [p1["a"] * 0.6, p1["tau"] * 0.5, p1["a"] * 0.4, p1["tau"] * 2, p1["c"]]
        try:
            p, _ = curve_fit(biexp_decay, t, mean, p0=p0, maxfev=20000)
            fit = biexp_decay(t, *p)
            info.update(fit=fit, tau=float(min(abs(p[1]), abs(p[3]))))
        except RuntimeError:
            info.update(fit=p1["a"] * np.exp(-t / p1["tau"]) + p1["c"], tau=p1["tau"])
    elif method == "ratio":
        info["fit"] = mean
    elif method == "histogram":
        out = np.stack([match_histograms(f, sig[0]) for f in sig])
        info["corrected_mean"] = out.reshape(len(s), -1).mean(1)
        return out, info
    else:
        raise ValueError("method must be exponential, biexponential, ratio or histogram")
    fit = np.asarray(info["fit"], float)
    below = np.nonzero(fit <= fit[0] / 2)[0]
    if method != "ratio" and len(below):
        j = below[0]
        info["t_half"] = float(j - 1 + (fit[j - 1] - fit[0] / 2) / (fit[j - 1] - fit[j])) if j > 0 else 0.0
    scale = info["fit"][0] / np.clip(info["fit"], 1e-9 * abs(info["fit"][0]) + 1e-12, None)
    out = sig * scale[:, None, None]
    info["corrected_mean"] = out.reshape(len(s), -1).mean(1)
    return out, info


def _bleach_demo():
    return synth_dynamics.bleaching()


def _bleach_run(data, method, offset):
    stack = data["stack"] if isinstance(data, dict) else np.asarray(data, float)
    if stack.ndim != 3 or len(stack) < 4:
        raise ValueError("need a time series (t, y, x) with at least 4 frames")
    corr, info = bleach_correct(stack, method, None if offset < 0 else offset)
    t = np.arange(len(stack))
    cm = info["corrected_mean"]
    res = Result(title="Photobleaching correction")
    if np.isfinite(info["t_half"]):
        res.metric("Bleaching half-time", info["t_half"], "frames",
                   help="Frames until the fitted fluorescence falls to half its starting value (for a single "
                        "exponential, tau x ln 2).")
    res.metric("Signal lost by last frame", 100 * (1 - info["mean"][-1] / info["mean"][0]), "%",
               help="Uncorrected drop of mean fluorescence over the series.")
    k = max(len(t) // 10, 2)
    res.metric("Residual trend after correction", 100 * (cm[-k:].mean() / cm[:k].mean() - 1), "%",
               help="Change in corrected mean, last vs first 10 % of frames (ideally ~0).")
    if isinstance(data, dict) and "tau" in data:
        res.metric("True half-time", data["tau"] * np.log(2), "frames",
                   help="tau x ln 2 of the bleaching used to make the demo.")
        true_mean = data["clean"].reshape(len(t), -1).mean(1)
        rel = cm / true_mean * (true_mean[0] / cm[0]) - 1
        res.metric("Correction error (RMS)", 100 * float(np.sqrt((rel ** 2).mean())), "%",
                   help="RMS difference between the corrected mean and the true unbleached mean (ground truth), "
                        "both scaled to frame 0.")
        w = data["wobble"]
        res.metric("Kept biological signal (r)", float(np.corrcoef(cm, w)[0, 1]), "",
                   help="Correlation of the corrected mean with the true slow oscillation built into the demo. "
                        "Methods that normalise each frame (ratio, histogram) erase it (r near 0 or undefined).")
    series = [{"name": "raw mean (offset removed)", "x": t, "y": info["mean"], "kind": "scatter", "color": "#888888"},
              {"name": "corrected mean", "x": t, "y": cm, "kind": "line", "color": "#3dff8f"}]
    if info.get("fit") is not None and method in ("exponential", "biexponential"):
        series.insert(1, {"name": "fitted decay", "x": t, "y": info["fit"], "kind": "line", "color": "#ff3fa4"})
    res.plot("Mean intensity over time", series, "frame", "mean intensity (counts)",
             caption="A good correction leaves a flat trend but keeps real fluctuations (the demo has an "
                     "8 % oscillation).")
    vmax = float(np.percentile(stack[0] - info["offset"], 99.5))
    res.image("Last frame, raw", stack[-1] - info["offset"], "Same display range as the corrected frame.",
              cmap="fire", vmin=0, vmax=vmax)
    res.image("Last frame, corrected", corr[-1], "Brightness restored to frame-0 level.", cmap="fire", vmin=0,
              vmax=vmax)
    if method in ("ratio", "histogram"):
        res.note(f"`{method}` forces every frame to the same overall brightness, so genuine global changes "
                 "(a drug response, a calcium wave) are removed too. Use it for display or segmentation only.")
    res.note("The residual trend compares the first and last 10 % of frames, so real slow changes (like the "
             "demo's oscillation) also show up in it; on the demo, the correction error against the truth is the "
             "fairer score.")
    return res


register(Tool(
    id="bleach", title="Photobleaching correction", area=AREA, level="routine",
    summary="Undo the gradual fading of a time series by exponential fitting, ratio or histogram matching.",
    help="""**What it does.** Compensates for photobleaching (irreversible fading of the fluorophore under illumination)
so intensities late in a time-lapse can be compared with early ones.

**When to use it.** Long time-lapses, calcium or FRET ratio imaging with one bright channel, FRAP reference
correction, any intensity-vs-time measurement.

**How it works.** The camera offset is removed first (only fluorescence bleaches). `exponential` fits
`F(t) = a exp(-t/tau) + c` to the whole-field mean and multiplies each frame by `fit(0)/fit(t)`; `biexponential`
uses two phases (common when two fluorophore populations or environments are present). `ratio` divides each frame by
its own mean; `histogram` matches each frame's histogram to frame 0 (as in the Fiji Bleach Correction plugin).

**Pitfalls.** Correction cannot recover information lost to noise: late frames stay noisier. `ratio` and
`histogram` remove genuine global changes; use `exponential` when the biology changes the mean. Forgetting the
offset makes the decay look shallower and under-corrects.

**On the demo data.** Cells bleaching with tau = 30 frames and an 8 % oscillation (period 10 frames) that a good
correction keeps. With the automatic offset (0.5th percentile, here ~97 instead of the true 100) the half-time comes
out about 13 % long; giving the true offset (100) brings it within 4 %.""",
    input_kind="stack", run=_bleach_run, demo=_bleach_demo,
    input_help="A time series as a multi-page TIFF (t, y, x).",
    params=[
        Param("method", "Method", "choice", "exponential",
              "exponential (fit), biexponential (two-phase fit), ratio (per-frame mean) or histogram (matching).",
              choices=["exponential", "biexponential", "ratio", "histogram"]),
        Param("offset", "Camera offset / background", "float", -1.0,
              "Value subtracted before correction (camera offset plus non-bleaching background). -1 = automatic "
              "(0.5th percentile of the stack).", -1, 65535, 1, unit="counts"),
    ],
    references=["Miura K. (2020) Bleach correction ImageJ plugin for compensating the photobleaching of time-lapse "
                "sequences. F1000Research 9:1494.",
                "Vicente N.B., Diaz Zamboni J.E., Adur J.F., Paravani E.V., Casco V.H. (2007) Photobleaching "
                "correction in fluorescence microscopy images. J. Phys.: Conf. Ser. 90:012068."],
    tags=["bleaching", "time-lapse"],
))


def estimate_drift(stack: np.ndarray, reference: str = "first", upsample: int = 10) -> np.ndarray:
    """(dy, dx) displacement of each frame relative to the reference, by phase correlation with sub-pixel
    upsampling (Guizar-Sicairos 2008). reference: first (frame 0), mean (mean of the first 5 frames) or previous
    (frame-to-frame, accumulated: follows large drifts but accumulates error)."""
    s = np.asarray(stack, float)
    out = np.zeros((len(s), 2))
    ref = s[0] if reference == "first" else s[: min(5, len(s))].mean(0)
    for i in range(1, len(s)):
        if reference == "previous":
            sh = phase_cross_correlation(s[i - 1], s[i], upsample_factor=upsample)[0]
            out[i] = out[i - 1] - sh
        else:
            out[i] = -phase_cross_correlation(ref, s[i], upsample_factor=upsample)[0]
    if reference == "mean":
        out -= out[0]
    return out


def apply_drift(stack: np.ndarray, shifts: np.ndarray, order: int = 1) -> np.ndarray:
    """Shift each frame back by its displacement (linear interpolation; edges filled with the nearest value)."""
    return np.stack([ndi.shift(np.asarray(f, float), -d, order=order, mode="nearest") for f, d in zip(stack, shifts)])


def _drift_demo():
    return synth_dynamics.drift()


def _sharpness(img):
    return float(np.mean(ndi.gaussian_laplace(img, 1.0) ** 2))


def _drift_run(data, reference, upsample):
    stack = data["stack"] if isinstance(data, dict) else np.asarray(data, float)
    if stack.ndim != 3 or len(stack) < 2:
        raise ValueError("need a time series (t, y, x) with at least 2 frames")
    d = estimate_drift(stack, reference, upsample)
    fixed = apply_drift(stack, d)
    res = Result(title="Drift correction")
    res.metric("Total drift", float(np.hypot(*(d[-1] - d[0]))), "px", help="Displacement of the last frame.")
    res.metric("Max displacement", float(np.hypot(d[:, 0], d[:, 1]).max()), "px",
               help="Largest displacement of any frame from the reference.")
    pm, pf = stack.mean(0), fixed.mean(0)
    res.metric("Mean-projection sharpness gain", _sharpness(pf) / _sharpness(pm), "x",
               help="Edge energy (Laplacian) of the time-averaged image after / before correction. Drift blurs "
                    "the average; values well above 1 mean the correction worked.")
    t = np.arange(len(stack))
    series = [{"name": "dx estimated", "x": t, "y": d[:, 1], "kind": "line", "color": "#ff3fa4"},
              {"name": "dy estimated", "x": t, "y": d[:, 0], "kind": "line", "color": "#4f9dff"}]
    if isinstance(data, dict) and "shifts" in data:
        tr = data["shifts"]
        err = np.hypot(*(d - tr).T)
        res.metric("Drift error (RMS)", float(np.sqrt((err ** 2).mean())), "px",
                   help="RMS distance between estimated and true displacement (synthetic ground truth).")
        series += [{"name": "dx true", "x": t, "y": tr[:, 1], "kind": "scatter", "color": "#ffd0e8"},
                   {"name": "dy true", "x": t, "y": tr[:, 0], "kind": "scatter", "color": "#bcd8ff"}]
    res.plot("Displacement of each frame", series, "frame", "displacement (px)",
             caption="Lines: estimate; dots: truth (demo only).")
    res.image("Mean projection, raw", pm, "Drift smears structures in the time average.", cmap="magma")
    res.image("Mean projection, corrected", pf, "Structures are sharp again.", cmap="magma")
    res.table("Displacements", ["frame", "dy_px", "dx_px"], np.column_stack([t, np.round(d, 3)]))
    return res


register(Tool(
    id="drift", title="Drift correction (phase correlation)", area=AREA, level="routine",
    summary="Measure and remove stage drift in a time series by sub-pixel phase correlation.",
    help="""**What it does.** Estimates how far each frame has moved relative to a reference and shifts it back, so
that a pixel (or ROI) follows the same structure through the movie.

**When to use it.** Before any ROI-based time measurement (calcium traces, FRAP, kymographs) and before averaging
frames; long time-lapses with thermal or focus drift.

**How it works.** Phase correlation: the normalised cross-power spectrum `F1 conj(F2) / |F1 conj(F2)|` of two images
has an inverse Fourier transform that peaks at their relative shift. The peak is refined to 1/`upsample` px by a
matrix-multiply DFT around it (Guizar-Sicairos et al. 2008). Frames are then shifted back with linear interpolation.

**Pitfalls.** Rigid translation only: no rotation, no cell movement within the field. Large intensity changes
(bleaching, calcium waves) are tolerated because phase correlation ignores amplitude, but moving cells can drag the
estimate. `previous` accumulates small errors over long series.

**On the demo data.** A random-walk drift plus a steady trend (40 frames); the true displacements are plotted as
dots.""",
    input_kind="stack", run=_drift_run, demo=_drift_demo,
    input_help="A time series as a multi-page TIFF (t, y, x).",
    params=[
        Param("reference", "Reference", "choice", "first",
              "first frame, mean of the first 5 frames (less noisy), or previous frame (accumulated).",
              choices=["first", "mean", "previous"]),
        Param("upsample", "Sub-pixel factor", "int", 10,
              "Precision of the shift estimate: 10 = 0.1 px. Higher is slower.", 1, 100, 1),
    ],
    references=["Kuglin C.D. & Hines D.C. (1975) The phase correlation image alignment method. Proc. IEEE Int. "
                "Conf. Cybernetics and Society, 163-165.",
                "Guizar-Sicairos M., Thurman S.T. & Fienup J.R. (2008) Efficient subpixel image registration "
                "algorithms. Optics Letters 33:156-158."],
    tags=["registration", "drift", "alignment"],
))
