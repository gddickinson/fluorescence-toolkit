"""FLIM phasor analysis: per-pixel phasors from TCSPC decays, calibration, two-component lifetimes and fractions."""
from __future__ import annotations

import numpy as np

from .. import synth_fret_flim
from ..core_spectral import (calibrate_phasor, fraction_on_line, lifetime_phasor, phasor, phasor_tau,
                             reference_calibration, two_component_line)
from ..registry import Param, Tool, register
from ..results import Result
from .restore import AREA


def phasor_histogram(g, s, w=None, nx=200, ny=110):
    """2-D histogram image of phasor points (g in [0, 1] -> columns, s in [0, 0.55] -> rows, top = high s)."""
    h, _, _ = np.histogram2d(np.ravel(s), np.ravel(g), bins=[ny, nx], range=[[0, 0.55], [0, 1]],
                             weights=None if w is None else np.ravel(w))
    return np.log1p(h[::-1])


def _to_px(g, s, nx=200, ny=110):
    return np.asarray(g) * nx, (0.55 - np.asarray(s)) / 0.55 * ny


def _demo():
    return synth_fret_flim.flim()


def _run(data, period_ns, tau_short, tau_long, min_photons, cal_phase, cal_mod):
    stack = data["stack"] if isinstance(data, dict) else np.asarray(data, float)
    if stack.ndim != 3 or stack.shape[0] < 8:
        raise ValueError("need a TCSPC stack (time bins, y, x) with at least 8 bins")
    g, s, tot = phasor(stack, period_ns)
    calib = "given phase/modulation"
    if isinstance(data, dict) and "reference" in data:
        cal_phase, cal_mod = reference_calibration(data["reference"], data["tau_ref"], period_ns)
        calib = f"reference dye, tau = {data['tau_ref']:g} ns"
    g, s = calibrate_phasor(g, s, cal_phase, cal_mod)
    ok = tot >= min_photons
    if ok.sum() < 10:
        raise ValueError("too few pixels above the photon threshold")
    if tau_short > 0 and tau_long > 0:
        p_long, p_short = lifetime_phasor(tau_long, period_ns), lifetime_phasor(tau_short, period_ns)
        how = "given"
    else:
        p_long, p_short = two_component_line(g[ok], s[ok], tot[ok])
        how = "fitted (line through the phasor cloud meets the semicircle)"
    t_long, t_short = phasor_tau(*p_long, period_ns), phasor_tau(*p_short, period_ns)
    f = np.where(ok, fraction_on_line(g, s, p_short, p_long), np.nan)
    res = Result(title="FLIM phasor analysis")
    res.metric("Short lifetime", float(t_short), "ns", help=f"Component lifetime ({how}).")
    res.metric("Long lifetime", float(t_long), "ns", help=f"Component lifetime ({how}).")
    res.metric("Mean short-lifetime fraction", float(np.nanmean(f)), "", help="Photon fraction of the short component "
                                                                             "averaged over pixels.")
    tau_phi = phasor_tau(g, s, period_ns)
    res.metric("Median phase lifetime", float(np.nanmedian(np.where(ok, tau_phi, np.nan))), "ns",
               help="tau_phi = s / (omega g): a single 'average' lifetime per pixel (between the components).")
    if isinstance(data, dict) and "f1" in data:
        err = f[ok] - data["f1"][ok]
        res.metric("Fraction error (RMS)", float(np.sqrt(np.mean(err ** 2))), "",
                   help="RMS difference between recovered and true photon fraction per pixel.")
        res.metric("True lifetimes", f"{data['tau'][0]:g} / {data['tau'][1]:g}", "ns", help="Used to simulate.")
    H = phasor_histogram(g[ok], s[ok])
    th = np.linspace(0, np.pi, 120)
    cx, cy = _to_px(0.5 + 0.5 * np.cos(th), 0.5 * np.sin(th))
    lx, ly = _to_px(np.linspace(p_long[0], p_short[0], 30), np.linspace(p_long[1], p_short[1], 30))
    kx, ky = _to_px(*lifetime_phasor(np.array([0.5, 1, 2, 4, 8]), period_ns))
    res.image("Phasor plot", H, "Each pixel's decay is one point (log density). Single-exponential decays lie on the "
              "semicircle (white; dots at 0.5, 1, 2, 4, 8 ns from right to left); mixtures of two lie on the green "
              "line between them.", cmap="magma",
              overlay=[{"x": cx, "y": cy, "color": "#ffffff", "r": 1}, {"x": lx, "y": ly, "color": "#3dff8f", "r": 1},
                       {"x": kx, "y": ky, "color": "#ffd23f", "r": 4}])
    res.image("Short-lifetime fraction", np.nan_to_num(f), "Photon fraction of the short component (0-1).",
              cmap="viridis", vmin=0, vmax=1)
    if isinstance(data, dict) and "f1" in data:
        res.image("True fraction", data["f1"], "Ground truth (demo only).", cmap="viridis", vmin=0, vmax=1)
    res.image("Intensity", tot, "Photons per pixel (sum over time bins).", cmap="gray")
    y, x = np.unravel_index(np.argmax(np.where(ok, f, -1)), f.shape)
    y2, x2 = np.unravel_index(np.argmin(np.where(ok, f, 2)), f.shape)
    tb = (np.arange(stack.shape[0]) + 0.5) * period_ns / stack.shape[0]
    res.plot("Decays of two pixels", [
        {"name": f"highest short fraction ({f[y, x]:.2f})", "x": tb, "y": np.maximum(stack[:, y, x], 0.5),
         "kind": "line", "color": "#3dff8f"},
        {"name": f"lowest short fraction ({f[y2, x2]:.2f})", "x": tb, "y": np.maximum(stack[:, y2, x2], 0.5),
         "kind": "line", "color": "#ff3fa4"}], "time (ns)", "photons", logy=True,
        caption="On a log scale a single lifetime is a straight line; the short component makes the early drop "
                "steeper.")
    res.note(f"Calibration (instrument response correction applied to every phasor): {calib}; phase "
             f"{cal_phase:.3f} rad, modulation x{cal_mod:.3f}.")
    res.note("Phasor fractions are photon (intensity) fractions, not molecule fractions: a short-lifetime species "
             "is dimmer per molecule, so its molar fraction is higher than its photon fraction.")
    return res


register(Tool(
    id="flim", title="FLIM phasor analysis", area=AREA, level="advanced",
    summary="Fit-free lifetime analysis: per-pixel phasors, two lifetimes from the phasor line, component fractions.",
    help="""**What it does.** Turns a fluorescence-lifetime image (a decay histogram in every pixel, from
time-correlated single-photon counting) into phasor coordinates, finds the two lifetimes present and maps the fraction
of each in every pixel, without fitting exponentials pixel by pixel.

**When to use it.** FLIM-FRET (donor lifetime drops when FRET occurs), metabolic imaging of NADH (free ~0.4 ns vs
bound ~2-3 ns), environment-sensitive dyes, separating fluorophores with the same colour but different lifetimes.

**How it works.** Each decay I(t) maps to `g = sum I cos(w t) / sum I`, `s = sum I sin(w t) / sum I` with
`w = 2 pi / period` (laser repetition). Single exponentials fall on the universal semicircle `(g - 1/2)^2 + s^2 = 1/4`
at `g = 1/(1 + (w tau)^2), s = w tau / (1 + (w tau)^2)`; a mixture of two lies on the straight line between them,
at a position given by the photon fraction (Digman et al. 2008). The instrument response is removed by rotating and
scaling all phasors so that a reference dye of known lifetime lands on its expected point. Lifetimes can be given,
or found where the principal axis of the phasor cloud crosses the semicircle.

**Pitfalls.** Without calibration the phasors are rotated and shrunk (wrong lifetimes). Low photon counts spread the
cloud (use the photon threshold, or median-filter g and s). More than two components do not lie on one line.
Fractions are photon-weighted.

**On the demo data.** 0.6 ns and 3.0 ns components mixed with a left-to-right gradient plus per-cell offsets,
300-1500 photons per pixel, 64 bins over a 12.5 ns period (80 MHz), Gaussian IRF; calibrated with a simulated 4.0 ns
reference dye.""",
    input_kind="stack", run=_run, demo=_demo,
    input_help="Multi-page TIFF with time bins first (bins, y, x), covering one laser period. Give the calibration "
               "phase and modulation from a reference dye measured with the same settings.",
    params=[
        Param("period_ns", "Laser period", "float", 12.5, "Time between laser pulses (12.5 ns = 80 MHz); the bins "
                                                          "must cover exactly one period.", 1, 1000, 0.1, unit="ns"),
        Param("tau_short", "Short lifetime", "float", 0.0, "Known lifetime of the short component; 0 = find it "
                                                           "from the phasor cloud.", 0, 50, 0.05, unit="ns"),
        Param("tau_long", "Long lifetime", "float", 0.0, "Known lifetime of the long component; 0 = find it.",
              0, 50, 0.05, unit="ns"),
        Param("min_photons", "Photon threshold", "float", 100.0, "Pixels with fewer photons are left out.",
              0, 1e7, 10, unit="photons"),
        Param("cal_phase", "Calibration phase", "float", 0.0, "Phase rotation (rad) from a reference measurement "
                                                              "(ignored when the data include a reference).",
              -6.3, 6.3, 0.01, unit="rad"),
        Param("cal_mod", "Calibration modulation", "float", 1.0, "Modulation scale factor from a reference "
                                                                 "measurement.", 0.01, 100, 0.01),
    ],
    references=["Digman M.A., Caiolfa V.R., Zamai M. & Gratton E. (2008) The phasor approach to fluorescence lifetime "
                "imaging analysis. Biophysical Journal 94:L14-L16.",
                "Redford G.I. & Clegg R.M. (2005) Polar plot representation for frequency-domain analysis of "
                "fluorescence lifetimes. J. Fluorescence 15:805-815.",
                "Stringari C. et al. (2011) Phasor approach to fluorescence lifetime microscopy distinguishes "
                "different metabolic states of germ cells in a live tissue. PNAS 108:13582-13587."],
    tags=["FLIM", "phasor", "lifetime", "TCSPC"],
))
