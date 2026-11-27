"""FRAP: reaction-limited recovery fitting from an intensity table, and diffusion-limited (Soumpasis) fitting from an
image series."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from .. import synth_dynamics
from ..core_fit import aic, fit_exp_decay, r_squared
from ..core_frap import fit_recovery, fit_soumpasis, normalise
from ..registry import Param, Tool, register
from ..results import Result

AREA = "Dynamics: FRAP and kymographs"


def _col(df, *names):
    low = {str(c).strip().lower(): c for c in df.columns}
    for n in names:
        if n in low:
            return df[low[n]].to_numpy(float)
    return None


def _frap_demo():
    d = synth_dynamics.frap_table()
    df = pd.DataFrame({"time": d["time"], "frap": d["frap"], "ref": d["ref"], "bg": d["bg"]})
    return {"table": df, "truth": d}


def _frap_run(data, model, normalisation):
    df = data["table"] if isinstance(data, dict) else data
    t = _col(df, "time", "t", "time_s")
    f = _col(df, "frap", "roi", "bleach")
    if t is None or f is None:
        raise ValueError("table needs columns 'time' and 'frap' (optional 'ref' and 'bg')")
    ref = _col(df, "ref", "reference", "whole_cell") if normalisation == "double" else None
    bg = _col(df, "bg", "background")
    if normalisation == "double" and ref is None:
        raise ValueError("double normalisation needs a 'ref' column (whole-cell or unbleached-region intensity)")
    y, k = normalise(f, ref, bg)
    tp, yp = t[k:] - t[k], y[k:]
    fit = fit_recovery(tp, yp, model)
    res = Result(title="FRAP recovery")
    res.metric("Mobile fraction", fit["mobile"], "", help="(F_plateau - F0) / (F_pre - F0): the share of molecules "
                                                          "free to exchange within the experiment's time.")
    res.metric("t1/2", fit["t_half"], "s", help="Time to reach half of the recovery amplitude.")
    res.metric("k (fastest)", fit["k"][0], "1/s", help="Rate constant of the (fastest) exponential phase; for "
                                                       "binding-dominated recovery it approximates k_off.")
    res.metric("Model used", fit["model"], help="single or double exponential (auto picks double only if it "
                                                "lowers AIC by more than 10).")
    res.metric("R^2", r_squared(yp, fit["curve"]), help="Fraction of variance explained by the fit.")
    if isinstance(data, dict) and "truth" in data:
        tr = data["truth"]
        res.metric("True mobile fraction", tr["mobile"], help="Value used to simulate the demo.")
        res.metric("True t1/2", tr["t_half"], "s", help="ln 2 / k of the simulated single-exponential recovery.")
    series = [{"name": "normalised data", "x": t - t[k], "y": y, "kind": "scatter", "color": "#9aa4c7"},
              {"name": f"{fit['model']} exponential fit", "x": tp, "y": fit["curve"], "kind": "line",
               "color": "#3dff8f"},
              {"name": "plateau", "x": [tp[0], tp[-1]], "y": [fit["plateau"]] * 2, "kind": "line", "color": "#888888"}]
    res.plot("Recovery curve", series, "time after bleach (s)", "normalised intensity",
             caption="Pre-bleach = 1. The gap between the plateau and 1 is the immobile fraction.")
    res.plot("Residuals", [{"name": "data - fit", "x": tp, "y": yp - fit["curve"], "kind": "scatter",
                            "color": "#ff3fa4"}], "time after bleach (s)", "residual",
             caption="Residuals should scatter evenly around 0; a wave means the model is wrong (try double).")
    raw = [{"name": "bleached ROI", "x": t, "y": f, "kind": "line", "color": "#3dff8f"}]
    if ref is not None:
        raw.append({"name": "reference", "x": t, "y": ref, "kind": "line", "color": "#4f9dff"})
    if bg is not None:
        raw.append({"name": "background", "x": t, "y": bg, "kind": "line", "color": "#888888"})
    res.plot("Raw intensities", raw, "time (s)", "intensity", caption="The reference fades too (acquisition "
                                                                     "bleaching); double normalisation divides it out.")
    rows = [["single", round(fit["aic_single"], 1)], ["double", round(fit["aic_double"], 1)
                                                      if np.isfinite(fit["aic_double"]) else "not fitted"]]
    res.table("Model comparison (AIC, lower is better)", ["model", "AIC"], rows)
    return res


register(Tool(
    id="frap", title="FRAP recovery fitting", area=AREA, level="routine",
    summary="Normalise a FRAP curve and fit single or double exponentials: mobile fraction, t1/2 and rate.",
    help="""**What it does.** Turns raw FRAP intensities (bleached region, reference region, background) into a
normalised recovery curve and fits exponential recovery, giving the mobile fraction and the half-time of recovery.

**When to use it.** Fluorescence recovery after photobleaching of a GFP-tagged protein: is it mobile, how fast does
it exchange, does a mutation or drug change its binding? The exponential model suits binding-dominated recovery
(the usual case for nuclear and chromatin proteins at typical bleach sizes).

**How it works.** Bleach frame = the largest drop. Double normalisation (Phair et al. 2004):
`F(t) = (I_frap - I_bg) / (I_ref - I_bg) x mean_pre(I_ref - I_bg) / mean_pre(I_frap - I_bg)` corrects acquisition
bleaching and the loss of total fluorescence. Fit `F(t) = F0 + A (1 - exp(-k t))` (or two phases).
Mobile fraction `= A / (1 - F0)`; `t1/2 = ln 2 / k`.

**Pitfalls.** Diffusion-limited recovery is not exponential (use the Soumpasis tool) and its t1/2 depends on the
bleach size; reaction rates are only meaningful when diffusion is much faster than binding (Sprague et al. 2004).
Too short an acquisition underestimates the mobile fraction. A double exponential always fits better; trust it only
if residuals and AIC clearly improve.

**On the demo data.** Simulated single-exponential recovery (k = 0.15 /s, t1/2 = 4.6 s, 70 % mobile, 75 % bleach
depth) with 0.3 %/frame acquisition bleaching and noise.""",
    input_kind="table", run=_frap_run, demo=_frap_demo,
    input_help="CSV with columns: time (s), frap (bleached ROI mean), ref (whole cell or unbleached region; optional), "
               "bg (background; optional). Include several pre-bleach frames.",
    params=[
        Param("model", "Model", "choice", "auto", "single or double exponential, or auto (AIC decides).",
              choices=["auto", "single", "double"]),
        Param("normalisation", "Normalisation", "choice", "double",
              "double: divide by the reference to correct acquisition bleaching (recommended); single: pre-bleach "
              "only.",
              choices=["double", "single"]),
    ],
    references=["Axelrod D. et al. (1976) Mobility measurement by analysis of fluorescence photobleaching recovery "
                "kinetics. Biophysical Journal 16:1055-1069.",
                "Phair R.D., Gorski S.A. & Misteli T. (2004) Measurement of dynamic protein binding to chromatin in "
                "vivo, using photobleaching microscopy. Methods in Enzymology 375:393-414.",
                "Sprague B.L., Pego R.L., Stavreva D.A. & McNally J.G. (2004) Analysis of binding reactions by "
                "fluorescence recovery after photobleaching. Biophysical Journal 86:3473-3495."],
    tags=["FRAP", "mobile fraction", "kinetics"],
))


def bleach_roi(stack, n_pre):
    """Bleached disc from (mean pre-bleach - first post-bleach): centre (x, y) and equivalent radius in px."""
    diff = ndi.gaussian_filter(stack[:n_pre].mean(0) - stack[n_pre], 2)
    m = diff > diff.max() / 2
    lab, n = ndi.label(m)
    if n == 0:
        raise ValueError("no bleached region found")
    big = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    cy, cx = ndi.center_of_mass(big)
    return float(cx), float(cy), float(np.sqrt(big.sum() / np.pi))


def _sd_demo():
    return synth_dynamics.frap_diffusion()


def _sd_run(data, px_um, dt_s, cx, cy, radius, offset):
    stack = data["stack"] if isinstance(data, dict) else np.asarray(data, float)
    if stack.ndim != 3 or len(stack) < 8:
        raise ValueError("need an image series (t, y, x) with pre- and post-bleach frames")
    s = stack.astype(float)
    whole = s.reshape(len(s), -1).mean(1)
    n_pre = int(np.argmin(np.diff(whole)) + 1)
    acx, acy, ar = bleach_roi(s, n_pre)
    cx, cy = (acx if cx < 0 else cx), (acy if cy < 0 else cy)
    r = ar if radius <= 0 else radius
    yy, xx = np.mgrid[: s.shape[1], : s.shape[2]]
    roi = np.hypot(xx - cx, yy - cy) <= r
    far = np.hypot(xx - cx, yy - cy) > 3 * r
    frap = s[:, roi].mean(1)
    ref = s[:, far].mean(1)
    y, k = normalise(frap, ref, np.full(len(s), offset), n_pre)
    t = (np.arange(len(s)) - k) * dt_s
    tp, yp = t[k:], y[k:]
    sf = fit_soumpasis(tp, yp)
    w_um = r * px_um
    D = w_um ** 2 / (4 * sf["tau_d"])
    ex, ec = fit_exp_decay(tp, -yp)
    exp_curve = -ec
    res = Result(title="Diffusion-limited FRAP (Soumpasis)")
    res.metric("Diffusion coefficient D", D, "um^2/s", help="D = w^2 / (4 tau_D), w = bleach radius.")
    res.metric("tau_D", sf["tau_d"], "s", help="Characteristic diffusion time of the bleached disc.")
    res.metric("Bleach radius", w_um, "um", help="Radius of the uniform disc fitted (auto: from the bleach image).")
    res.metric("Mobile fraction", (sf["finf"] - sf["f0"]) / (1 - sf["f0"]), "", help="(F_inf - F0)/(1 - F0).")
    res.metric("AIC Soumpasis - exponential", sf["aic"] - aic(yp, exp_curve, 3), "",
               help="Negative = the diffusion model fits better than a single exponential.")
    if isinstance(data, dict) and "D" in data:
        res.metric("True D", data["D"], "um^2/s", help="Diffusion coefficient used in the simulation.")
    res.plot("Recovery in the bleached disc", [
        {"name": "data", "x": t, "y": y, "kind": "scatter", "color": "#9aa4c7"},
        {"name": "Soumpasis fit", "x": tp, "y": sf["curve"], "kind": "line", "color": "#3dff8f"},
        {"name": "single exponential", "x": tp, "y": exp_curve, "kind": "line", "color": "#ff3fa4"}],
        "time after bleach (s)", "normalised intensity",
        caption="Diffusion gives a fast start and a long tail that an exponential cannot follow.")
    res.plot("Residuals", [
        {"name": "Soumpasis", "x": tp, "y": yp - sf["curve"], "kind": "scatter", "color": "#3dff8f"},
        {"name": "exponential", "x": tp, "y": yp - exp_curve, "kind": "scatter", "color": "#ff3fa4"}],
        "time after bleach (s)", "residual")
    th = np.linspace(0, 2 * np.pi, 60)
    res.image("First post-bleach frame", s[k], "Circle: bleached disc used for the measurement.", cmap="green",
              overlay=[{"x": cx + r * np.cos(th), "y": cy + r * np.sin(th), "color": "#ff3fa4", "r": 1}])
    res.image(f"Frame {min(k + 10, len(s) - 1)}", s[min(k + 10, len(s) - 1)], "The dark spot fills in and blurs "
              "outward as bleached and unbleached molecules mix.", cmap="green")
    return res


register(Tool(
    id="frap_diffusion", title="Diffusion-limited FRAP (Soumpasis)", area=AREA, level="advanced",
    summary="Fit the Soumpasis model to a FRAP image series to get the diffusion coefficient D.",
    help="""**What it does.** Finds the bleached disc in a FRAP movie, measures its recovery, and fits the exact
solution for free 2-D diffusion into a uniformly bleached circle to obtain the diffusion coefficient D.

**When to use it.** Membrane proteins, lipids, cytoplasmic GFP: recoveries limited by diffusion rather than
binding. Compare the AIC with an exponential to see which regime applies; bleach two spot sizes to confirm
(diffusion: tau_D scales with w^2; binding: independent of size).

**How it works.** Bleach frame = largest drop of the whole-field mean; ROI = the half-maximum region of
(pre-bleach - first post-bleach), its equivalent radius w. Double normalisation against the far field, then fit
`F(t) = F0 + (F_inf - F0) exp(-2 tau_D/t) [I0(2 tau_D/t) + I1(2 tau_D/t)]` (Soumpasis 1983; I0, I1 modified Bessel
functions) and `D = w^2 / (4 tau_D)`.

**Pitfalls.** Assumes an instantaneous, uniform, circular bleach with no diffusion during bleaching; real confocal
bleaches have blurred edges and take time, which makes D come out too low unless an effective radius is used
(Kang et al. 2012). Assumes an infinite reservoir in 2-D (a thin, large cell). Pixel size and frame interval must be
right: D scales with their ratio.

**On the demo data.** Exact simulation of D = 1 um^2/s diffusion after a 1.5 um radius uniform bleach (0.1 um
pixels, 0.1 s frames) with shot noise.""",
    input_kind="stack", run=_sd_run, demo=_sd_demo,
    input_help="Multi-page TIFF (t, y, x): a few pre-bleach frames, then the recovery. One bleached spot.",
    params=[
        Param("px_um", "Pixel size", "float", 0.1, "Physical pixel size.", 0.01, 10, 0.01, unit="um"),
        Param("dt_s", "Frame interval", "float", 0.1, "Time between frames.", 0.001, 1000, 0.01, unit="s"),
        Param("cx", "Bleach centre x", "float", -1.0, "Centre of the bleached disc; -1 = find automatically.",
              -1, 10000, 1, unit="px"),
        Param("cy", "Bleach centre y", "float", -1.0, "Centre of the bleached disc; -1 = find automatically.",
              -1, 10000, 1, unit="px"),
        Param("radius", "Bleach radius", "float", 0.0, "Radius of the bleached disc; 0 = from the bleach image.",
              0, 1000, 0.5, unit="px"),
        Param("offset", "Camera offset", "float", 100.0,
              "Intensity of a pixel with no fluorescence (camera offset + background), subtracted before normalising. "
              "Measure it from a dark frame or a cell-free area.", 0, 65535, 1, unit="counts"),
    ],
    references=["Soumpasis D.M. (1983) Theoretical analysis of fluorescence photobleaching recovery experiments. "
                "Biophysical Journal 41:95-97.",
                "Axelrod D. et al. (1976) Mobility measurement by analysis of fluorescence photobleaching recovery "
                "kinetics. Biophysical Journal 16:1055-1069.",
                "Kang M., Day C.A., Kenworthy A.K. & DiBenedetto E. (2012) Simplified equation to extract diffusion "
                "coefficients from confocal FRAP data. Traffic 13:1589-1600."],
    tags=["FRAP", "diffusion", "Soumpasis"],
))
