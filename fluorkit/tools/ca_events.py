"""Calcium event detection on traces: onsets, amplitudes and kinetics per event, rates per cell, scored against the
known event times of the synthetic data."""
from __future__ import annotations

import numpy as np

from .. import synth_calcium
from ..core_calcium import baseline, dff
from ..core_events import detect_events, kinetics, match_times
from ..registry import Param, Tool, register
from ..results import Result
from .calcium import AREA, stacked

EV_COLS = ["roi", "onset_s", "peak_s", "amplitude", "rise_s", "decay_tau_s", "fwhm_s", "auc"]


def analyse_traces(t, F, input_is="raw", method="derivative", k_on=3.5, k_off=1.0, smooth_s=0.1, window_s=30.0):
    """dF/F (if raw) then events and kinetics per trace. Returns (dff array, list of onset arrays, list of event
    dict lists, smoothed traces, fs)."""
    t = np.asarray(t, float)
    fs = 1.0 / float(np.median(np.diff(t))) if len(t) > 1 else 1.0
    F = np.atleast_2d(np.asarray(F, float))
    D = dff(F, baseline(F, fs, "percentile", window_s)) if input_is == "raw" else F
    onsets, events, smooth = [], [], []
    for x in D:
        on, xs, level, _ = detect_events(x, fs, method, k_on, k_off, smooth_s)
        onsets.append(on)
        events.append(kinetics(x, xs, on, fs, level))
        smooth.append(xs)
    return D, onsets, events, np.array(smooth), fs


def _demo():
    return synth_calcium.traces()


def _run(data, input_is, method, k_on, k_off, smooth_s, window_s, tolerance_s):
    t, F, names = data["t"], data["F"], data["names"]
    D, onsets, events, smooth, fs = analyse_traces(t, F, input_is, method, k_on, k_off, smooth_s, window_s)
    t = np.asarray(t, float) - t[0]
    dur_min = (t[-1] - t[0] + 1 / fs) / 60
    n_ev = sum(len(e) for e in events)
    res = Result(title="Calcium events")
    res.metric("Events", n_ev, help="Detected events over all traces.")
    res.metric("Mean rate", n_ev / max(len(D), 1) / dur_min, "events/min", help="Events per trace per minute.")
    amps = np.array([e["amplitude"] for ev in events for e in ev])
    taus = np.array([e["decay_tau_s"] for ev in events for e in ev])
    if len(amps):
        res.metric("Median amplitude", float(np.median(amps)), "dF/F", help="Peak minus pre-onset level.")
        res.metric("Median decay tau", float(np.nanmedian(taus)) if np.isfinite(taus).any() else None, "s",
                   help="Exponential decay constant from each peak to the next onset (bursts give short fits).")
    truth = isinstance(data, dict) and "events" in data
    if truth:
        tp = fp = fn = 0
        errs = []
        for i, on in enumerate(onsets):
            a, b, c, e = match_times([ev["onset_s"] for ev in events[i]], data["events"][i], tolerance_s)
            tp, fp, fn = tp + a, fp + b, fn + c
            errs.extend(e)
        prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        res.metric("Precision", prec, help="Detected events that match a true event (within the tolerance).")
        res.metric("Recall", rec, help="True events that were detected. Small events near the noise and events "
                                       "inside bursts are the hard ones.")
        res.metric("F1", 2 * prec * rec / max(prec + rec, 1e-9), help="Harmonic mean of precision and recall.")
        if errs:
            res.metric("Onset error (median |dt|)", 1000 * float(np.median(np.abs(errs))), "ms",
                       help="Median absolute difference between detected and true onset times.")
    series, gap = stacked(t, D, list(names), n_max=8)
    for i, on in enumerate(onsets[:8]):
        if len(on):
            series.append({"name": "detected onsets" if i == 0 else "", "x": t[on], "y": D[i][on] + i * gap,
                           "kind": "scatter", "color": "#ffffff"})
    res.plot("Traces with detected onsets (first 8)", series, "time (s)", f"dF/F (offset by {gap:.2f})",
             caption="White dots mark detected onsets.")
    rs = [{"name": "detected", "x": np.concatenate([t[on] for on in onsets] or [[]]),
           "y": np.concatenate([np.full(len(on), i + 1) for i, on in enumerate(onsets)] or [[]]),
           "kind": "scatter", "color": "#3dff8f"}]
    if truth:
        rs.insert(0, {"name": "true", "x": np.concatenate([np.asarray(e) for e in data["events"]]),
                      "y": np.concatenate([np.full(len(e), i + 1 + 0.25) for i, e in enumerate(data["events"])]),
                      "kind": "scatter", "color": "#ff3fa4"})
    res.plot("Raster", rs, "time (s)", "trace", caption="One row per trace" + ("; pink (slightly above) = true "
                                                                              "events." if truth else "."))
    pre, post = int(0.5 * fs), int(3.0 * fs)
    snips = [D[i][o - pre: o + post] for i, on in enumerate(onsets) for o in on
             if o - pre >= 0 and o + post <= D.shape[1]]
    if snips:
        avg = np.mean(snips, 0)
        res.plot("Event-triggered average", [{"name": f"mean of {len(snips)} events", "x": (np.arange(-pre, post)) / fs,
                                              "y": avg, "kind": "line", "color": "#3dff8f"}],
                 "time from onset (s)", "dF/F", caption="Average transient shape; its decay reflects the indicator "
                                                         "(GCaMP6s ~1 s, GCaMP6f ~0.3 s) plus calcium clearance.")
    rows = [[names[i], *[round(e[k], 4) if isinstance(e[k], float) and np.isfinite(e[k]) else None
                         for k in EV_COLS[1:]]] for i, ev in enumerate(events) for e in ev]
    res.table("Events", EV_COLS, rows)
    per = [[names[i], len(ev), round(len(ev) / dur_min, 2),
            round(float(np.mean([e["amplitude"] for e in ev])), 4) if ev else None] for i, ev in enumerate(events)]
    res.table("Per trace", ["roi", "events", "rate_per_min", "mean_amplitude"], per)
    return res


register(Tool(
    id="ca_events", title="Calcium event detection and kinetics", area=AREA, level="routine",
    summary="Detect calcium transients in traces and measure onset, amplitude, rise, decay, FWHM and rate.",
    help="""**What it does.** Finds each calcium transient in every trace and measures it: onset time, peak,
amplitude (dF/F), 10-90 % rise time, decay time constant, full width at half maximum and area; then summarises
event rates per cell.

**When to use it.** Spontaneous or evoked activity in neurons, astrocytes, cardiomyocytes, islets; comparing event
frequency or amplitude between conditions; as the read-out after 'Calcium imaging: ROIs and dF/F'.

**How it works.** Raw F is first converted to dF/F with a running 10th-percentile baseline. The trace is smoothed
(Gaussian, `smooth_s`), and the baseline noise SD is estimated from the half of the values below the median.
`threshold`: an event is an excursion above `k_off` SD that reaches `k_on` SD (hysteresis); its onset is found by
walking back to where the rise starts. `derivative`: peaks of the smoothed first derivative above `k_on` SD of the
derivative noise, kept only if the peak stands more than `k_on` baseline SDs above baseline; every rise is an event,
so events on the tail of a previous one (bursts) are separated. Either way an event must stay above baseline +
`k_off` SD for 0.3 s (noise blips are brief). Onset = the time the rise crosses half its amplitude (interpolated
between frames; smoothing spreads a rise symmetrically, so this point is not shifted by it). Amplitude = peak minus
the pre-event level on a 3-frame running mean; decay tau from an exponential fit from peak to the next onset.

**Pitfalls.** Thresholds in SD units depend on a correct noise estimate: long, dense activity raises it. Smoothing
lowers noise but delays and blurs onsets. The threshold method merges bursts into one long event. Decay fits inside
bursts are cut short by the next event. Event timing is limited by the frame interval and the indicator's rise time;
for spike timing use deconvolution (Spike inference tool).

**On the demo data.** 8 raw traces (10 Hz, 90 s) with isolated transients, one burst of three per trace, two small
events (0.2-0.3 dF/F, ~4 x noise) per trace and a drifting baseline; precision/recall and onset error are scored
against the true onsets (tolerance 0.5 s).""",
    input_kind="traces", run=_run, demo=_demo,
    input_help="CSV: a time column (time / t / time_s in seconds) and one column per ROI (raw F or dF/F), e.g. the "
               "table exported by 'Calcium imaging: ROIs and dF/F'.",
    params=[
        Param("input_is", "Input values", "choice", "raw", "raw fluorescence (converted to dF/F here) or dF/F.",
              choices=["raw", "dff"]),
        Param("method", "Detector", "choice", "derivative",
              "derivative: each rise is an event (separates bursts); threshold: hysteresis on the trace (simpler).",
              choices=["derivative", "threshold"]),
        Param("k_on", "Detection threshold", "float", 3.5, "Event must exceed this many noise SDs.", 1, 20, 0.5,
              unit="SD"),
        Param("k_off", "End / onset level", "float", 1.0, "Level (in SD) used to find where an event starts/ends.",
              0, 10, 0.25, unit="SD"),
        Param("smooth_s", "Smoothing", "float", 0.1, "Gaussian smoothing width before detection (0 = none).",
              0, 5, 0.05, unit="s"),
        Param("window_s", "Baseline window", "float", 30.0, "Running-percentile window for F0 (raw input only).",
              1, 600, 1, unit="s"),
        Param("tolerance_s", "Scoring tolerance", "float", 0.5, "Demo only: max onset difference counted as a hit.",
              0.05, 5, 0.05, unit="s"),
    ],
    references=["Grienberger C. & Konnerth A. (2012) Imaging calcium in neurons. Neuron 73:862-885.",
                "Chen T.-W. et al. (2013) Ultrasensitive fluorescent proteins for imaging neuronal activity. Nature "
                "499:295-300.",
                "Canny J. (1986) A computational approach to edge detection. IEEE TPAMI 8:679-698 (hysteresis "
                "thresholding)."],
    tags=["calcium", "events", "transients", "kinetics"],
))
