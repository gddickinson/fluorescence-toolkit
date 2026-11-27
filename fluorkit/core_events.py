"""Calcium event detection on dF/F traces and per-event kinetics.

Two detectors:
- threshold: hysteresis on the smoothed trace in units of its baseline noise (start above k_on SD, end below k_off SD).
  Simple and robust; one event per supra-threshold excursion, so bursts merge.
- derivative: peaks of the smoothed first derivative above k_on SD of the derivative noise. Each rise is an event,
  so events riding on the decay of a previous one (bursts) are separated.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import curve_fit
from scipy.signal import find_peaks


def baseline_noise(x: np.ndarray) -> tuple[float, float]:
    """(level, SD) of the baseline from the lower half of the values (events are upward, so the half below the
    median is mostly noise): SD = RMS deviation of those values from the median (half-normal estimate)."""
    x = np.asarray(x, float)
    med = float(np.median(x))
    low = x[x <= med] - med
    sd = float(np.sqrt(np.mean(low ** 2))) if len(low) else 0.0
    return med, sd or 1e-9


def _onset_back(xs, i, level):
    """Walk back from index i while the trace keeps falling (backwards) and stays above `level`."""
    while i > 0 and xs[i - 1] < xs[i] and xs[i - 1] > level:
        i -= 1
    return i


def _lasts(xs, i, level, n):
    """True if the trace stays above `level` for n frames from index i (noise blips are brief, transients are not)."""
    seg = xs[i: i + n]
    return len(seg) == n and bool((seg > level).all())


def detect_events(x, fs, method="derivative", k_on=3.5, k_off=1.0, smooth_s=0.1, min_sep_s=0.3, min_dur_s=0.3):
    """Event onset indices of one dF/F trace. Returns (onsets array, smoothed trace, baseline level, noise SD).
    An event must stay above baseline + k_off SD for `min_dur_s` after its peak region starts."""
    x = np.asarray(x, float)
    sig = smooth_s * fs
    xs = ndi.gaussian_filter1d(x, sig) if sig > 0.3 else x.copy()
    level, sd = baseline_noise(xs)
    n_dur = max(int(round(min_dur_s * fs)), 1)
    if method == "threshold":
        z = (xs - level) / sd
        lab, n = ndi.label(z > k_off)
        on = []
        for r in ndi.find_objects(lab):
            seg = z[r[0]]
            if seg.max() > k_on and len(seg) >= n_dur:
                i0 = r[0].start
                on.append(_onset_back(xs, i0, level))
        on = np.array(sorted(set(on)), int)
    elif method == "derivative":
        d = np.gradient(xs) * fs
        dl, dsd = 0.0, 1.4826 * np.median(np.abs(d - np.median(d))) or 1e-9
        pk, _ = find_peaks(d, height=k_on * dsd, distance=max(int(min_sep_s * fs), 1))
        on = []
        for p in pk:
            i = p
            while i > 0 and d[i - 1] > k_off * dsd + dl and d[i - 1] <= d[i]:
                i -= 1  # back down the rising flank of the derivative, stopping at a valley (burst separation)
            # require the event to be real in amplitude too: its peak must stand > k_on noise SDs above baseline
            # and the rise itself must exceed k_off SDs
            top = xs[p: min(p + int(0.5 * fs) + 1, len(xs))].max()
            if top - level > k_on * sd and top - xs[i] > k_off * sd and _lasts(xs, p, level + k_off * sd, n_dur):
                on.append(i)
        on = np.array(sorted(set(on)), int)
    else:
        raise ValueError("method must be threshold or derivative")
    if len(on) > 1:  # enforce the minimum separation
        keep = [on[0]]
        for o in on[1:]:
            if (o - keep[-1]) >= min_sep_s * fs:
                keep.append(o)
        on = np.array(keep, int)
    return on, xs, level, sd


def _exp(t, a, tau, c):
    return a * np.exp(-t / tau) + c


def kinetics(x, xs, onsets, fs, level, onset_frac=0.5):
    """Per-event kinetics on the smoothed trace: onset time (where the rise crosses `onset_frac` of the amplitude,
    interpolated between frames: smoothing spreads a rise symmetrically, so the half-rise point is not shifted by it),
    peak time, amplitude (peak minus the pre-event level), 10-90 % rise time, decay tau (exponential fit from the
    peak to the next event), FWHM and area under the curve. Returns a list of dicts (times in s)."""
    out = []
    n = len(xs)
    for j, o in enumerate(onsets):
        end = onsets[j + 1] if j + 1 < len(onsets) else n
        win = xs[o:end]
        if len(win) < 2:
            continue
        p = o + int(np.argmax(win[: max(int(1.5 * fs), 2)]))
        base = xs[o]
        # amplitude from the lightly (3-frame) smoothed raw trace: heavier smoothing clips fast peaks
        x3 = ndi.uniform_filter1d(x, 3, mode="nearest")
        amp = float(x3[max(p - 2, o): min(p + 3, end)].max() - x3[max(o - 1, 0)])
        if amp <= 0:
            amp = xs[p] - base
        rise, t_on = float("nan"), o / fs
        if amp > 0 and p > o:
            seg = xs[o: p + 1] - base
            i10, i90 = np.argmax(seg >= 0.1 * amp), np.argmax(seg >= 0.9 * amp)
            rise = (i90 - i10) / fs
            k = int(np.argmax(seg >= onset_frac * amp))
            if k > 0:
                frac = (onset_frac * amp - seg[k - 1]) / max(seg[k] - seg[k - 1], 1e-12)
                t_on = (o + k - 1 + frac) / fs
        tau = float("nan")
        dec = x[p:end]
        if len(dec) >= 6 and amp > 0:
            tt = np.arange(len(dec)) / fs
            try:
                q, _ = curve_fit(_exp, tt, dec, p0=[amp, max(len(dec) / fs / 3, 0.05), level],
                                 bounds=([0, 1e-3, -np.inf], [np.inf, 100, np.inf]), maxfev=4000)
                tau = float(q[1])
            except (RuntimeError, ValueError):
                pass
        above = np.nonzero(xs[o:end] - base >= amp / 2)[0]
        fwhm = (above[-1] - above[0] + 1) / fs if len(above) else float("nan")
        auc = float(np.clip(x[o:end] - level, 0, None).sum() / fs)
        out.append({"onset_s": float(t_on), "start_s": o / fs, "peak_s": p / fs, "amplitude": float(amp),
                    "rise_s": float(rise),
                    "decay_tau_s": tau, "fwhm_s": float(fwhm), "auc": auc})
    return out


def match_times(found, true, tol):
    """One-to-one matching of event times within `tol` (s), greedy by distance. Returns (tp, fp, fn, signed
    errors found - true of the matches)."""
    found, true = np.asarray(found, float), np.asarray(true, float)
    if len(found) == 0 or len(true) == 0:
        return 0, len(found), len(true), np.zeros(0)
    d = np.abs(found[:, None] - true[None, :])
    pairs = sorted(zip(*np.nonzero(d <= tol)), key=lambda ij: d[ij])
    uf, ut, err = set(), set(), []
    for i, j in pairs:
        if i not in uf and j not in ut:
            uf.add(i)
            ut.add(j)
            err.append(found[i] - true[j])
    tp = len(err)
    return tp, len(found) - tp, len(true) - tp, np.array(err)
