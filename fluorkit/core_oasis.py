"""Spike inference by non-negative deconvolution of an AR(1) calcium model, solved exactly by OASIS (Friedrich,
Zhou & Paninski 2017), with an optional minimum spike size (thresholded OASIS).

Model: c_t = g c_{t-1} + s_t, y_t = b + c_t + noise, s_t >= 0. OASIS solves
min 1/2 sum (c_t - y_t)^2 + lam sum s_t subject to s_t >= s_min or s_t = 0, by pooling neighbouring time points
whose constraint is violated (a pool-adjacent-violators algorithm), in O(T).
"""
from __future__ import annotations

import numpy as np


def oasis_ar1(y: np.ndarray, g: float, lam: float = 0.0, s_min: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Denoised calcium c and spikes s for baseline-subtracted trace y. `g` = exp(-dt / tau)."""
    y = np.asarray(y, float).copy()
    T = len(y)
    if T == 0:
        return np.zeros(0), np.zeros(0)
    if lam:
        y[:-1] -= lam * (1 - g)
        y[-1] -= lam
    # pools: value v (calcium at the pool's first frame), weight w, start t, length l
    v, w, t0, ln = [y[0]], [1.0], [0], [1]
    for t in range(1, T):
        v.append(y[t])
        w.append(1.0)
        t0.append(t)
        ln.append(1)
        while len(v) > 1 and v[-2] * g ** ln[-2] + s_min > v[-1]:
            gl = g ** ln[-2]
            nv = (w[-2] * v[-2] + gl * w[-1] * v[-1]) / (w[-2] + gl * gl * w[-1])
            nw = w[-2] + gl * gl * w[-1]
            v[-2], w[-2], ln[-2] = nv, nw, ln[-2] + ln[-1]
            v.pop()
            w.pop()
            t0.pop()
            ln.pop()
    c = np.empty(T)
    for vi, ti, li in zip(v, t0, ln):
        c[ti: ti + li] = max(vi, 0.0) * g ** np.arange(li)
    s = np.empty(T)
    s[0] = c[0]
    s[1:] = c[1:] - g * c[:-1]
    s[s < 1e-12] = 0.0
    return c, s


def autocov(y: np.ndarray, k: int) -> float:
    y = np.asarray(y, float) - np.mean(y)
    return float(np.mean(y[k:] * y[: len(y) - k])) if k < len(y) else 0.0


def estimate_ar1(y: np.ndarray, lags: int = 5) -> tuple[float, float]:
    """(g, noise SD) from the autocovariance. For AR(1) calcium plus white noise, acov(k) = A g^k for k >= 1 and the
    noise adds only to lag 0, so g comes from a straight-line fit of log acov(k) over lags 1..`lags` and
    noise^2 = acov(0) - acov(1) / g."""
    a = np.array([autocov(y, k) for k in range(lags + 1)])
    pos = a[1:] > 0
    if pos.sum() < 2:
        return 0.9, float(np.std(y))
    ks = np.arange(1, lags + 1)[pos]
    g = float(np.clip(np.exp(np.polyfit(ks, np.log(a[1:][pos]), 1)[0]), 0.01, 0.999))
    return g, float(np.sqrt(max(a[0] - a[1] / g, 1e-12)))


def deconvolve(y, fs, tau=None, s_min_sd=2.0, baseline_pct=10.0, iters=3):
    """Spike inference for one trace: AR(1) coefficient and noise from the autocovariance (or g from `tau` in s),
    thresholded OASIS with s_min = s_min_sd x noise SD, and the baseline b re-estimated as mean(y - c) a few times
    (starting from the `baseline_pct` percentile). Returns dict c, s, g, noise, baseline, tau."""
    y = np.asarray(y, float)
    g_est, sn = estimate_ar1(y)
    g = float(np.exp(-1 / (fs * tau))) if tau else g_est
    b = float(np.percentile(y, baseline_pct))
    for _ in range(max(iters, 1)):
        c, s = oasis_ar1(y - b, g, 0.0, s_min_sd * sn)
        b = float(np.mean(y - c))
    c, s = oasis_ar1(y - b, g, 0.0, s_min_sd * sn)
    return {"c": c, "s": s, "g": g, "noise": sn, "baseline": b, "tau": -1 / (fs * np.log(g))}
