"""Curve-fitting helpers: exponential decays and recoveries with sensible starting values, and goodness of fit."""
from __future__ import annotations

import numpy as np
from scipy.optimize import curve_fit


def exp_decay(t, a, tau, c):
    """a * exp(-t / tau) + c."""
    return a * np.exp(-t / tau) + c


def biexp_decay(t, a1, tau1, a2, tau2, c):
    return a1 * np.exp(-t / tau1) + a2 * np.exp(-t / tau2) + c


def fit_exp_decay(t, y, offset=True):
    """Fit a single-exponential decay; returns (params dict, fitted curve). Starting tau = time to fall by 1/e."""
    t, y = np.asarray(t, float), np.asarray(y, float)
    c0 = y[-max(len(y) // 10, 1):].mean() if offset else 0.0
    a0 = y[0] - c0
    below = np.nonzero(np.abs(y - c0) < abs(a0) / np.e)[0]
    tau0 = t[below[0]] - t[0] if len(below) and t[below[0]] > t[0] else (t[-1] - t[0]) / 2 or 1.0
    if offset:
        p, _ = curve_fit(exp_decay, t - t[0], y, p0=[a0, tau0, c0], maxfev=20000)
        a, tau, c = p
    else:
        p, _ = curve_fit(lambda tt, a, tau: exp_decay(tt, a, tau, 0.0), t - t[0], y, p0=[a0, tau0], maxfev=20000)
        (a, tau), c = p, 0.0
    return {"a": a, "tau": abs(tau), "c": c}, exp_decay(t - t[0], a, abs(tau), c)


def r_squared(y, fit) -> float:
    y, fit = np.asarray(y, float), np.asarray(fit, float)
    ss = ((y - y.mean()) ** 2).sum()
    return float(1 - ((y - fit) ** 2).sum() / ss) if ss > 0 else float("nan")


def aic(y, fit, k) -> float:
    """Akaike information criterion for least squares with k parameters (lower is better)."""
    n = len(y)
    rss = max(float(((np.asarray(y) - np.asarray(fit)) ** 2).sum()), 1e-300)
    return n * np.log(rss / n) + 2 * k
