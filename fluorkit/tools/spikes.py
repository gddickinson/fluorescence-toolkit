"""Spike inference from calcium traces by non-negative AR(1) deconvolution (OASIS)."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from .. import synth_calcium
from ..core_oasis import deconvolve
from ..registry import Param, Tool, register
from ..results import Result
from .calcium import AREA


def _demo():
    return synth_calcium.spike_traces()


def _run(data, tau_s, s_min_sd, show):
    t, F, names = np.asarray(data["t"], float), np.atleast_2d(data["F"]), data["names"]
    fs = 1.0 / float(np.median(np.diff(t))) if len(t) > 1 else 1.0
    out = [deconvolve(y, fs, tau_s if tau_s > 0 else None, s_min_sd) for y in F]
    res = Result(title="Spike inference (OASIS)")
    dur = (t[-1] - t[0] + 1 / fs)
    taus = [o["tau"] for o in out]
    res.metric("Traces", len(F), help="Traces deconvolved.")
    res.metric("Decay tau used (median)", float(np.median(taus)), "s",
               help="Indicator decay time: estimated from the autocovariance unless given.")
    truth = isinstance(data, dict) and "spikes" in data
    amp = data.get("amp", 1.0) if isinstance(data, dict) else 1.0
    rows, cors = [], []
    for i, o in enumerate(out):
        sig = ndi.gaussian_filter1d
        row = [names[i], round(o["tau"], 3), round(o["noise"], 4), round(float(o["s"].sum()), 3),
               int((o["s"] > 0).sum())]
        if truth:
            st = data["spikes"][i]
            r = float(np.corrcoef(sig(o["s"], 0.05 * fs), sig(st, 0.05 * fs))[0, 1]) if st.sum() else float("nan")
            cors.append(r)
            row += [int(st.sum()), round(float(o["s"].sum() / amp), 1), round(r, 3)]
        rows.append(row)
    if truth:
        res.metric("Spike-train correlation (median)", float(np.nanmedian(cors)), "",
                   help="Correlation between inferred and true spike trains after 50 ms Gaussian smoothing (the "
                        "usual benchmark measure, as in spikefinder).")
        tot_t = int(data["spikes"].sum())
        tot_e = float(sum(o["s"].sum() for o in out) / amp)
        res.metric("Spike count, inferred / true", f"{tot_e:.0f} / {tot_t}",
                   help="Sum of inferred spike amplitudes divided by the single-spike amplitude, vs the truth.")
    i = min(max(show - 1, 0), len(F) - 1)
    o = out[i]
    seg = t <= t[0] + min(20.0, dur)
    sc = float(np.max(o["s"][seg])) or 1.0
    ser = [{"name": "trace", "x": t[seg], "y": F[i][seg], "kind": "line", "color": "#9aa4c7"},
           {"name": "denoised calcium c", "x": t[seg], "y": o["c"][seg] + o["baseline"], "kind": "line",
            "color": "#3dff8f"},
           {"name": "inferred spikes", "x": t[seg], "y": o["s"][seg] / sc * 0.5 * np.ptp(F[i][seg]) +
            float(np.min(F[i][seg])) - 0.6 * np.ptp(F[i][seg]), "kind": "step", "color": "#ff3fa4"}]
    if truth:
        st = data["spikes"][i][seg]
        k = st > 0
        ser.append({"name": "true spikes", "x": t[seg][k], "y": np.full(k.sum(), float(np.min(F[i][seg])) -
                                                                        0.65 * np.ptp(F[i][seg])),
                    "kind": "scatter", "color": "#ffd23f"})
    res.plot(f"{names[i]}: first 20 s", ser, "time (s)", "dF/F (spikes drawn below)",
             caption="Grey: noisy trace; green: the AR(1) calcium OASIS fitted; pink: inferred spikes; yellow dots "
                     "(demo): true spike times.")
    if len(F) > 1:
        rates = [float(o["s"].sum() / amp / dur) for o in out]
        ser2 = [{"name": "inferred", "x": np.arange(1, len(F) + 1), "y": rates, "kind": "bar", "color": "#3dff8f"}]
        if truth:
            ser2.append({"name": "true", "x": np.arange(1, len(F) + 1),
                         "y": data["spikes"].sum(1) / dur, "kind": "scatter", "color": "#ff3fa4"})
        res.plot("Firing rate per trace", ser2, "trace", "spikes / s", caption="Inferred rate assumes every spike "
                                                                              "adds the same calcium amplitude.")
    cols = ["trace", "tau_s", "noise_sd", "sum_s", "nonzero_frames"] + (["true_spikes", "inferred_spikes",
                                                                         "correlation"] if truth else [])
    res.table("Per trace", cols, rows)
    res.table("Inferred spike trains (CSV)", ["time"] + list(names),
              np.column_stack([np.round(t, 4)] + [np.round(o["s"], 5) for o in out]), max_rows=100000)
    res.note("Inferred spikes are in units of dF/F jump. To convert to spike counts you need the single-action-"
             "potential amplitude of your indicator (from simultaneous electrophysiology or the literature); "
             "bursts within one frame cannot be resolved.")
    return res


register(Tool(
    id="ca_spikes", title="Spike inference (OASIS deconvolution)", area=AREA, level="advanced",
    summary="Infer spike trains from calcium traces by non-negative AR(1) deconvolution (OASIS).",
    help="""**What it does.** Undoes the slow calcium-indicator response: each trace is modelled as spikes filtered by
an exponential decay, and the most likely non-negative spike train is recovered. The result sharpens timing and
separates overlapping transients far better than threshold detection.

**When to use it.** Two-photon or fast widefield imaging of neurons when you want firing rates or spike times rather
than transients; before computing correlations between cells (slow decays inflate them).

**How it works.** Model `c_t = g c_(t-1) + s_t`, `y_t = b + c_t + noise`, `s_t >= 0`, with `g = exp(-dt/tau)`.
g and the noise SD come from the autocovariance (`acov(k) ~ g^k` for k >= 1; noise only adds to lag 0) unless tau is
given. OASIS (Friedrich, Zhou & Paninski 2017) solves the non-negative least-squares deconvolution exactly in O(T) by
pooling adjacent time points that violate the constraints; here with a minimum spike size `s_min = k x noise SD`
(thresholded OASIS), which suppresses tiny noise-driven spikes. The baseline b is re-estimated from the residual.

**Pitfalls.** AR(1) ignores the indicator's rise time; at high frame rates an AR(2) model fits better. The tau
estimate is biased by slow drifts and bursts (on the demo it comes out about 10-30 % short); give tau if you know it
for your indicator. Amplitudes are in dF/F, not spike counts. Validated benchmarks (spikefinder; Berens et al. 2018)
show all methods struggle at low SNR.

**On the demo data.** Five neurons firing Poisson spikes at 0.3-2.5 Hz, imaged at 30 Hz for 60 s; each spike adds
0.4 dF/F decaying with tau = 0.5 s, plus noise SD 0.1. Correlation with the true spike train is reported.""",
    input_kind="traces", run=_run, demo=_demo,
    input_help="CSV: a time column (time / t / time_s, seconds) and one column per cell with dF/F (e.g. from "
               "'Calcium imaging: ROIs and dF/F').",
    params=[
        Param("tau_s", "Decay time", "float", 0.0, "Indicator decay time constant (GCaMP6f ~0.4 s, GCaMP6s ~1-1.5 s)."
              " 0 = estimate from the data.", 0, 20, 0.05, unit="s"),
        Param("s_min_sd", "Minimum spike size", "float", 2.0, "Smallest allowed spike, in noise SDs. Higher = fewer "
                                                              "false spikes, misses small ones.", 0, 10, 0.25,
              unit="SD"),
        Param("show", "Trace to plot", "int", 1, "Which trace (1 = first) to show in detail.", 1, 10000, 1),
    ],
    references=["Vogelstein J.T. et al. (2010) Fast nonnegative deconvolution for spike train inference from "
                "population calcium imaging. J. Neurophysiology 104:3691-3704.",
                "Friedrich J., Zhou P. & Paninski L. (2017) Fast online deconvolution of calcium imaging data. PLoS "
                "Computational Biology 13:e1005423.",
                "Berens P. et al. (2018) Community-based benchmarking improves spike rate inference from two-photon "
                "calcium imaging data. PLoS Computational Biology 14:e1006157."],
    tags=["calcium", "spikes", "deconvolution", "OASIS"],
))
