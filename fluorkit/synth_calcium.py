"""Synthetic calcium imaging with ground truth.

- `transient(...)`: the double-exponential transient shape (rise tau_r, decay tau_d), peak normalised to 1.
- `movie(...)`: a field of cells (some silent) with calcium transients at known times, a fluctuating out-of-focus
  haze (neuropil-like background), slow photobleaching and shot noise.
- `traces(...)`: raw fluorescence traces with isolated events, bursts (overlapping events), small events near the
  noise floor and a drifting baseline, for event detection.
- `spike_traces(...)`: Poisson spike trains convolved with an exponential kernel (AR(1) calcium) at a fast frame
  rate, for spike inference.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from .synth import camera, ellipse_labels, rng


def transient(t, tau_r=0.08, tau_d=0.7):
    """Peak-normalised double exponential (1 - exp(-t/tau_r)) exp(-t/tau_d) for t >= 0 (0 before)."""
    t = np.asarray(t, float)
    tp = tau_r * np.log((tau_r + tau_d) / tau_r)
    peak = (1 - np.exp(-tp / tau_r)) * np.exp(-tp / tau_d)
    return np.where(t >= 0, (1 - np.exp(-np.clip(t, 0, None) / tau_r)) * np.exp(-np.clip(t, 0, None) / tau_d) / peak,
                    0.0)


def event_train(T, fs, rate, gen, refractory=1.0, t0=1.0):
    """Event onset times (s): Poisson with a refractory gap, none in the first t0 s (baseline period)."""
    out, t = [], t0
    dur = T / fs
    while True:
        t += refractory + gen.exponential(1 / rate)
        if t >= dur - 1.0:
            return np.array(out)
        out.append(t)


def movie(shape=(128, 128), n_cells=14, T=300, fs=10.0, seed=31, frac_active=0.8, tau_d=0.7):
    """Returns {stack (T, H, W) camera counts, labels, active (bool per cell), events (list of onset arrays),
    amps (list of dF/F amplitude arrays), dff_true (n_cells, T), fs, offset}."""
    g = rng(seed)
    lab = ellipse_labels(shape, n_cells, g, r_range=(6, 9), min_sep=1.5)
    n = int(lab.max())
    t = np.arange(T) / fs
    active = g.random(n) < frac_active
    base = g.uniform(30, 80, n)
    dff, events, amps = np.zeros((n, T)), [], []
    for i in range(n):
        ev = event_train(T, fs, 0.12, g) if active[i] else np.array([])
        a = g.uniform(0.6, 2.0, len(ev))
        for e, am in zip(ev, a):
            dff[i] += am * transient(t - e, tau_d=tau_d)
        events.append(ev)
        amps.append(a)
    haze_t = 15 * np.clip(1 + 0.4 * ndi.gaussian_filter1d(g.normal(size=T), 15) / 0.14, 0.3, None)
    haze_xy = ndi.gaussian_filter(g.random(shape), 20)
    haze_xy /= haze_xy.mean()
    bleach = np.exp(-t / 150.0)
    cellimg = np.zeros((n,) + shape)
    for i in range(n):
        cellimg[i] = ndi.gaussian_filter((lab == i + 1) * 1.0, 0.8)
    frames = []
    for k in range(T):
        f = np.tensordot(base * (1 + dff[:, k]), cellimg, axes=1) * bleach[k] + haze_t[k] * haze_xy
        frames.append(camera(f, g, offset=100.0, read_noise=2.0))
    return {"stack": np.stack(frames), "labels": lab, "active": active, "events": events, "amps": amps,
            "dff_true": dff, "fs": fs, "offset": 100.0, "haze": haze_t}


def traces(n=8, T=900, fs=10.0, seed=32, noise=0.06, tau_d=0.8):
    """Raw-F traces (arbitrary units, baseline ~1000 with slow drift) with known event onsets. Each trace mixes
    isolated events, a burst of 3 closely spaced events and some small events (amplitude ~3-4 x noise).
    Returns {t, F (n, T), names, events (list), amps (list), dff_true (n, T), noise}."""
    g = rng(seed)
    t = np.arange(T) / fs
    F, dff_all, events, amps = [], [], [], []
    for i in range(n):
        ev = list(event_train(T, fs, 0.06, g, refractory=2.5, t0=3.0))
        a = list(g.uniform(0.4, 1.2, len(ev)))
        if ev:
            j = g.integers(len(ev))  # a burst: two extra events 0.4-0.6 s after one of them
            b0 = ev[j]
            for d in (g.uniform(0.4, 0.6), g.uniform(0.9, 1.2)):
                if b0 + d < t[-1] - 1:
                    ev.append(b0 + d)
                    a.append(g.uniform(0.4, 0.9))
        for _ in range(2):  # small events
            e = g.uniform(3, t[-1] - 2)
            if all(abs(e - x) > 2.0 for x in ev):
                ev.append(e)
                a.append(g.uniform(0.2, 0.3))
        order = np.argsort(ev)
        ev, a = np.array(ev)[order], np.array(a)[order]
        dff = np.zeros(T)
        for e, am in zip(ev, a):
            dff += am * transient(t - e, tau_d=tau_d)
        baseline = 1000 * (1 + 0.05 * np.sin(2 * np.pi * t / (t[-1] * g.uniform(1.2, 2.5))) - 0.08 * t / t[-1])
        F.append(baseline * (1 + dff + g.normal(0, noise, T)))
        dff_all.append(dff)
        events.append(ev)
        amps.append(a)
    return {"t": t, "F": np.array(F), "names": [f"cell_{i + 1}" for i in range(n)], "events": events, "amps": amps,
            "dff_true": np.array(dff_all), "noise": noise}


def spike_traces(n=5, T=1800, fs=30.0, seed=33, tau=0.5, amp=0.4, noise=0.1, rates=(0.3, 0.6, 1.0, 1.5, 2.5)):
    """dF/F traces of AR(1) calcium driven by Poisson spikes: c_t = g c_{t-1} + amp * s_t, g = exp(-1/(fs tau)).
    Returns {t, F (dF/F + noise), spikes (n, T) counts, calcium (n, T), fs, tau, amp, noise}."""
    gen = rng(seed)
    gam = np.exp(-1 / (fs * tau))
    t = np.arange(T) / fs
    S, C, F = [], [], []
    for i in range(n):
        s = gen.poisson(rates[i % len(rates)] / fs, T).astype(float)
        c = np.zeros(T)
        for k in range(T):
            c[k] = (gam * c[k - 1] if k else 0.0) + amp * s[k]
        S.append(s)
        C.append(c)
        F.append(c + gen.normal(0, noise, T))
    return {"t": t, "F": np.array(F), "spikes": np.array(S), "calcium": np.array(C), "fs": fs, "tau": tau,
            "amp": amp, "noise": noise, "names": [f"neuron_{i + 1}" for i in range(n)]}
