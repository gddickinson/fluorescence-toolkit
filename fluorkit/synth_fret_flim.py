"""Synthetic FRET (three-cube sensitised emission with single-label controls) and TCSPC FLIM data."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from .synth import camera, ellipse_labels, rng

FRET_TRUE = {"d": 0.45, "a": 0.12, "G": 2.0}  # donor bleed-through, acceptor direct excitation, G factor


def _cubes(D, A, E, g, d=0.45, a=0.12, G=2.0, k_d=1.0, k_a=1.0):
    """Expected DD, DA, AA images (Zal & Gascoigne 2004 model): I_DD = k_d D (1 - E); I_AA = k_a A;
    I_DA = d I_DD + a I_AA + G k_d D E (sensitised emission)."""
    idd = k_d * D * (1 - E)
    iaa = k_a * A
    ida = d * idd + a * iaa + G * k_d * D * E
    return [camera(x + 3, g, offset=100.0, read_noise=2.0) for x in (idd, ida, iaa)]


def fret(shape=(160, 160), seed=51, n=12):
    """Sample cells with per-cell FRET efficiency 0.05-0.45 and varying donor/acceptor expression, plus a donor-only
    and an acceptor-only control image. Returns {channels (9, H, W): sample DD, DA, AA, donor-only DD, DA, AA,
    acceptor-only DD, DA, AA; labels; E_cell (true E per cell); d, a, G (true)}."""
    g = rng(seed)
    lab = ellipse_labels(shape, n, g, r_range=(10, 15), min_sep=1.3)
    k = int(lab.max())
    e_cell = g.uniform(0.05, 0.45, k)
    dc = g.uniform(80, 200, k)
    ac = dc * g.uniform(0.3, 3.0, k)  # stoichiometry varies cell to cell, as with co-transfection
    soft = ndi.gaussian_filter((lab > 0) * 1.0, 1.0)
    idx = np.clip(lab - 1, 0, None)
    D = np.where(lab > 0, dc[idx], 0) * soft
    A = np.where(lab > 0, ac[idx], 0) * soft
    E = np.where(lab > 0, e_cell[idx], 0)
    sample = _cubes(D, A, E, g, **FRET_TRUE)
    lab2 = ellipse_labels(shape, n, g, r_range=(10, 15), min_sep=1.3)
    s2 = ndi.gaussian_filter((lab2 > 0) * 1.0, 1.0) * g.uniform(80, 200)
    donor_only = _cubes(s2, np.zeros(shape), np.zeros(shape), g, **FRET_TRUE)
    acc_only = _cubes(np.zeros(shape), s2, np.zeros(shape), g, **FRET_TRUE)
    return {"channels": np.stack(sample + donor_only + acc_only), "labels": lab, "E_cell": e_cell, **FRET_TRUE}


def decay_model(tau_ns, t_fine, period_ns, irf_fwhm_ns=0.3, irf_t0_ns=1.0):
    """Periodic mono-exponential decay (pile-up of earlier pulses included) circularly convolved with a Gaussian
    IRF, normalised to unit sum on the fine grid."""
    dec = np.exp(-t_fine / tau_ns) / (1 - np.exp(-period_ns / tau_ns))
    s = irf_fwhm_ns / 2.3548
    tt = (t_fine - irf_t0_ns + period_ns / 2) % period_ns - period_ns / 2
    irf = np.exp(-tt ** 2 / (2 * s ** 2))
    out = np.real(np.fft.ifft(np.fft.fft(dec) * np.fft.fft(irf / irf.sum())))
    out = np.clip(out, 0, None)
    return out / max(out.sum(), 1e-300)


def flim(shape=(96, 96), seed=52, tau=(0.6, 3.0), n_bins=64, period_ns=12.5, photons=(300, 1500), tau_ref=4.0):
    """TCSPC FLIM stack (bins, H, W) of a two-lifetime mixture. f1 (photon fraction of the short lifetime) varies
    smoothly across the field plus per-cell offsets. Includes a high-count reference decay of a dye with lifetime
    `tau_ref` measured with the same IRF (for calibration). Returns {stack, f1, tau, period_ns, bin_ns, reference,
    tau_ref, intensity}."""
    g = rng(seed)
    over = 16
    t_fine = (np.arange(n_bins * over) + 0.5) * period_ns / (n_bins * over)
    m1 = decay_model(tau[0], t_fine, period_ns).reshape(n_bins, over).sum(1)
    m2 = decay_model(tau[1], t_fine, period_ns).reshape(n_bins, over).sum(1)
    mr = decay_model(tau_ref, t_fine, period_ns).reshape(n_bins, over).sum(1)
    h, w = shape
    yy, xx = np.mgrid[:h, :w]
    lab = ellipse_labels(shape, 7, g, r_range=(10, 16), min_sep=1.2)
    f1 = 0.15 + 0.6 * xx / w
    offs = g.uniform(-0.12, 0.12, int(lab.max()) + 1)
    offs[0] = 0
    f1 = np.clip(f1 + offs[lab], 0.02, 0.98)
    inten = photons[0] + (photons[1] - photons[0]) * ndi.gaussian_filter((lab > 0) * 1.0, 2)
    expected = inten[None] * (f1[None] * m1[:, None, None] + (1 - f1[None]) * m2[:, None, None])
    stack = g.poisson(expected).astype(np.float32)
    ref = g.poisson(1e6 * mr).astype(float)
    return {"stack": stack, "f1": f1, "tau": tau, "period_ns": period_ns, "bin_ns": period_ns / n_bins,
            "reference": ref, "tau_ref": tau_ref, "intensity": inten}
