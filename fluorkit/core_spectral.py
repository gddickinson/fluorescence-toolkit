"""Spectral unmixing (per-pixel non-negative least squares, NMF endmember estimation), three-cube FRET
sensitised-emission maths and FLIM phasor analysis."""
from __future__ import annotations

import numpy as np
from scipy.optimize import nnls


def unmix_nnls(stack: np.ndarray, spectra: np.ndarray) -> np.ndarray:
    """Per-pixel abundances A >= 0 minimising ||S^T A - x||^2 (stack: (n_ch, H, W); spectra: (k, n_ch)).
    Ordinary least squares first; pixels with a negative component are re-solved by NNLS (Lawson & Hanson)."""
    n, h, w = stack.shape
    X = stack.reshape(n, -1)
    M = spectra.T  # (n_ch, k)
    A = np.linalg.lstsq(M, X, rcond=None)[0]
    bad = np.nonzero((A < 0).any(0))[0]
    for j in bad:
        A[:, j] = nnls(M, X[:, j])[0]
    return A.reshape(len(spectra), h, w)


def nmf_spectra(stack: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    """Estimate k endmember spectra (unit-sum rows, ordered by peak channel) by non-negative matrix factorisation of
    the pixels x channels matrix (the brightest 30 % of pixels)."""
    from sklearn.decomposition import NMF
    n = stack.shape[0]
    X = np.clip(stack.reshape(n, -1).T, 0, None)
    tot = X.sum(1)
    X = X[tot >= np.percentile(tot, 70)]
    model = NMF(n_components=k, init="nndsvda", max_iter=800, random_state=seed)
    model.fit(X)
    S = model.components_
    S = S / np.maximum(S.sum(1, keepdims=True), 1e-12)
    return S[np.argsort(S.argmax(1))]


def channel_slope(x, y, mask=None) -> float:
    """Least-squares slope through the origin of y on x (bleed-through coefficient from a single-label control),
    using the brightest half of the masked pixels."""
    x, y = np.ravel(x), np.ravel(y)
    if mask is not None:
        x, y = x[np.ravel(mask)], y[np.ravel(mask)]
    sel = x > np.percentile(x, 50)
    return float((x[sel] * y[sel]).sum() / max((x[sel] ** 2).sum(), 1e-12))


def fret_efficiency(dd, da, aa, d, a, G):
    """Sensitised emission (Zal & Gascoigne 2004): Fc = I_DA - a I_AA - d I_DD; E = Fc / (Fc + G I_DD).
    Inputs background-subtracted; returns (Fc, E) arrays."""
    fc = da - a * aa - d * dd
    with np.errstate(divide="ignore", invalid="ignore"):
        e = fc / (fc + G * dd)
    return fc, e


def phasor(stack: np.ndarray, period_ns: float, harmonic: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Phasor coordinates of every pixel's decay (bins first): g = sum I cos(w t) / sum I, s = sum I sin(w t) / sum I,
    w = 2 pi harmonic / period, t = bin centres. Returns (g, s, photon counts)."""
    n = stack.shape[0]
    t = (np.arange(n) + 0.5) * period_ns / n
    w = 2 * np.pi * harmonic / period_ns
    tot = stack.sum(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        g = np.tensordot(np.cos(w * t), stack, axes=1) / tot
        s = np.tensordot(np.sin(w * t), stack, axes=1) / tot
    return g, s, tot


def lifetime_phasor(tau_ns, period_ns, harmonic=1):
    """Phasor of a single-exponential decay: g = 1/(1 + (w tau)^2), s = w tau/(1 + (w tau)^2) (on the semicircle)."""
    wt = 2 * np.pi * harmonic / period_ns * np.asarray(tau_ns, float)
    return 1 / (1 + wt ** 2), wt / (1 + wt ** 2)


def calibrate_phasor(g, s, phase, mod):
    """Rotate by `phase` (rad) and scale by `mod`: corrects the IRF / instrument delay. From a reference of known
    lifetime: phase = phase_expected - phase_measured, mod = modulation_expected / modulation_measured."""
    z = (np.asarray(g) + 1j * np.asarray(s)) * mod * np.exp(1j * phase)
    return z.real, z.imag


def reference_calibration(ref_decay, tau_ref, period_ns, harmonic=1):
    """(phase, mod) correction from a 1-D reference decay of a dye with known single lifetime `tau_ref`."""
    g, s, _ = phasor(np.asarray(ref_decay, float)[:, None], period_ns, harmonic)
    ge, se = lifetime_phasor(tau_ref, period_ns, harmonic)
    zm, ze = complex(g[0], s[0]), complex(ge, se)
    return float(np.angle(ze) - np.angle(zm)), float(abs(ze) / abs(zm))


def two_component_line(g, s, weights=None):
    """Total-least-squares line through the phasor cloud and its two intersections with the universal semicircle
    (g - 1/2)^2 + s^2 = 1/4. Returns the two intersection points ((g1, s1), (g2, s2)), longer lifetime first."""
    g, s = np.ravel(g), np.ravel(s)
    w = np.ones_like(g) if weights is None else np.ravel(weights)
    ok = np.isfinite(g) & np.isfinite(s)
    g, s, w = g[ok], s[ok], w[ok]
    mg, ms = np.average(g, weights=w), np.average(s, weights=w)
    C = np.cov(np.vstack([g - mg, s - ms]), aweights=w)
    vals, vecs = np.linalg.eigh(C)
    dx, dy = vecs[:, -1]
    # solve (mg + t dx - 0.5)^2 + (ms + t dy)^2 = 0.25
    A = dx ** 2 + dy ** 2
    B = 2 * ((mg - 0.5) * dx + ms * dy)
    Cc = (mg - 0.5) ** 2 + ms ** 2 - 0.25
    disc = B ** 2 - 4 * A * Cc
    if disc < 0:
        raise ValueError("phasor cloud line does not cross the semicircle")
    ts = [(-B - np.sqrt(disc)) / (2 * A), (-B + np.sqrt(disc)) / (2 * A)]
    pts = sorted([(mg + t * dx, ms + t * dy) for t in ts], key=lambda p: p[0])
    return pts[0], pts[1]


def phasor_tau(g, s, period_ns, harmonic=1):
    """Phase lifetime tau_phi = s / (w g) of a point on (or near) the semicircle."""
    w = 2 * np.pi * harmonic / period_ns
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.asarray(s) / (w * np.asarray(g))


def fraction_on_line(g, s, p_short, p_long):
    """Photon fraction of the short-lifetime component: projection of each phasor onto the line from the long-
    to the short-lifetime point (0 = all long, 1 = all short), clipped to [0, 1]."""
    v = np.array(p_short) - np.array(p_long)
    f = ((np.asarray(g) - p_long[0]) * v[0] + (np.asarray(s) - p_long[1]) * v[1]) / (v @ v)
    return np.clip(f, 0, 1)
