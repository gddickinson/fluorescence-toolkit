"""FRAP maths: bleach-frame detection, Phair double normalisation, exponential recovery models and the Soumpasis
(1983) diffusion-limited recovery for a uniform circular bleach."""
from __future__ import annotations

import numpy as np
from scipy.optimize import curve_fit
from scipy.special import i0e, i1e

from .core_fit import aic


def find_bleach(frap: np.ndarray) -> int:
    """Index of the first post-bleach frame: the frame after the largest single drop in intensity."""
    f = np.asarray(frap, float)
    return int(np.argmin(np.diff(f)) + 1) if len(f) > 1 else 0


def normalise(frap, ref=None, bg=None, n_pre=None):
    """Double normalisation (Phair et al. 2004): background-subtract, divide by the reference (whole-cell)
    intensity to undo acquisition bleaching and loss of total fluorescence, and scale so the pre-bleach mean is 1.
    Without a reference, single normalisation to the pre-bleach mean. Returns (normalised curve, bleach index)."""
    f = np.asarray(frap, float)
    b = np.zeros_like(f) if bg is None else np.asarray(bg, float)
    k = find_bleach(f) if n_pre is None else int(n_pre)
    if k < 1:
        raise ValueError("need at least one pre-bleach frame")
    fs = f - b
    if ref is not None:
        rs = np.asarray(ref, float) - b
        out = (fs / rs) * (rs[:k].mean() / fs[:k].mean())
    else:
        out = fs / fs[:k].mean()
    return out, k


def rec_single(t, f0, a, k):
    return f0 + a * (1 - np.exp(-k * t))


def rec_double(t, f0, a1, k1, a2, k2):
    return f0 + a1 * (1 - np.exp(-k1 * t)) + a2 * (1 - np.exp(-k2 * t))


def fit_recovery(t, y, model="auto") -> dict:
    """Fit post-bleach data (t from 0 at the first post-bleach frame). model: single, double or auto (double only
    if it lowers AIC by > 10). Returns model, params, curve, mobile fraction, t_half, k's and AIC values."""
    t, y = np.asarray(t, float), np.asarray(y, float)
    if len(t) < 5:
        raise ValueError("need at least 5 post-bleach points")
    f0 = y[0]
    plateau = y[-max(len(y) // 8, 2):].mean()
    span = max(t[-1] - t[0], 1e-9)
    half = np.nonzero(y - f0 >= (plateau - f0) / 2)[0]
    k0 = np.log(2) / max(t[half[0]] if len(half) and t[half[0]] > 0 else span / 4, span / 1000)
    p1, _ = curve_fit(rec_single, t, y, p0=[f0, plateau - f0, k0], maxfev=20000)
    c1 = rec_single(t, *p1)
    out = {"model": "single", "params": p1, "curve": c1, "aic_single": aic(y, c1, 3), "aic_double": float("nan")}
    if model in ("double", "auto"):
        try:
            p2, _ = curve_fit(rec_double, t, y, p0=[p1[0], p1[1] * 0.6, p1[2] * 2, p1[1] * 0.4, p1[2] / 4],
                              bounds=([-np.inf, 0, 0, 0, 0], np.inf), maxfev=40000)
            c2 = rec_double(t, *p2)
            out["aic_double"] = aic(y, c2, 5)
            if model == "double" or out["aic_double"] < out["aic_single"] - 10:
                out.update(model="double", params=p2, curve=c2)
        except (RuntimeError, ValueError):
            if model == "double":
                raise
    p = out["params"]
    f0_fit = p[0]
    amp = p[1] if out["model"] == "single" else p[1] + p[3]
    out["f0"] = float(f0_fit)
    out["plateau"] = float(f0_fit + amp)
    out["mobile"] = float(amp / (1 - f0_fit)) if f0_fit < 1 else float("nan")
    if out["model"] == "single":
        out["k"] = [float(abs(p[2]))]
        out["t_half"] = float(np.log(2) / abs(p[2]))
    else:
        ks = sorted([(abs(p[2]), p[1]), (abs(p[4]), p[3])], reverse=True)
        out["k"] = [float(k) for k, _ in ks]
        out["fast_fraction"] = float(ks[0][1] / amp) if amp else float("nan")
        tt = np.linspace(0, 50 * span, 200000)
        cc = rec_double(tt, *p) - f0_fit
        out["t_half"] = float(tt[np.searchsorted(cc, amp / 2)]) if cc[-1] >= amp / 2 else float("nan")
    return out


def soumpasis(t, tau_d):
    """Fractional recovery for 2-D diffusion into a uniformly bleached disc (Soumpasis 1983):
    f(t) = exp(-2 tau_D / t) [I0(2 tau_D / t) + I1(2 tau_D / t)], tau_D = w^2 / 4D."""
    t = np.asarray(t, float)
    x = 2 * tau_d / np.clip(t, 1e-12, None)
    return np.where(t > 0, i0e(x) + i1e(x), 0.0)


def fit_soumpasis(t, y) -> dict:
    """Fit F(t) = F0 + (Finf - F0) f_soumpasis(t; tau_D) to post-bleach data (t > 0). Returns F0, Finf, tau_D,
    curve, and AIC."""
    t, y = np.asarray(t, float), np.asarray(y, float)
    f0, finf = y[0], y[-max(len(y) // 8, 2):].mean()
    half = np.nonzero(y - f0 >= (finf - f0) / 2)[0]
    tau0 = max(t[half[0]] if len(half) else t[-1] / 4, 1e-6)

    def model(tt, a, b, tau):
        return a + (b - a) * soumpasis(tt, tau)
    p, _ = curve_fit(model, t, y, p0=[f0 - 0.05, finf, tau0], bounds=([-1, -1, 1e-9], [2, 2, 1e9]), maxfev=20000)
    c = model(t, *p)
    return {"f0": float(p[0]), "finf": float(p[1]), "tau_d": float(p[2]), "curve": c, "aic": aic(y, c, 3)}
