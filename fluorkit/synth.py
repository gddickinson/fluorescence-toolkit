"""Shared synthetic-data helpers (seeded, so demos and tests are reproducible).

The field-specific generators live in synth_cells.py (nuclei, puncta, uneven illumination), synth_coloc.py
(two-channel pairs), synth_dynamics.py (FRAP, bleaching, drift, kymographs), synth_calcium.py (calcium movies) and
synth_optics.py (PSF blur, spectral, FRET, FLIM). This module holds the pieces they share.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi


def rng(seed=0) -> np.random.Generator:
    return np.random.default_rng(seed)


def camera(img: np.ndarray, gen: np.random.Generator, offset=100.0, read_noise=2.0) -> np.ndarray:
    """Expected photon image -> camera counts: Poisson shot noise + offset + Gaussian read noise."""
    lam = np.clip(img, 0, None)
    out = gen.poisson(lam).astype(float) + offset + gen.normal(0, read_noise, lam.shape)
    return out.astype(np.float32)


def gaussian_spots(shape, xy, sigma=1.5, amp=1.0) -> np.ndarray:
    """Sum of isotropic Gaussian spots (amplitude `amp`, scalar or one per spot) at (x, y) positions."""
    img = np.zeros(shape, float)
    amps = np.broadcast_to(np.asarray(amp, float), (len(xy),))
    r = int(np.ceil(4 * sigma))
    for (x, y), a in zip(xy, amps):
        x0, x1 = max(int(x) - r, 0), min(int(x) + r + 2, shape[1])
        y0, y1 = max(int(y) - r, 0), min(int(y) + r + 2, shape[0])
        if x0 >= x1 or y0 >= y1:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        img[y0:y1, x0:x1] += a * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma ** 2))
    return img


def smooth_field(shape, gen: np.random.Generator, scale=60.0, amp=1.0) -> np.ndarray:
    """A smooth random field (low-pass filtered noise) scaled to [0, amp]: uneven background or illumination."""
    f = ndi.gaussian_filter(gen.normal(size=shape), scale, mode="wrap")
    f -= f.min()
    return amp * f / (f.max() or 1.0)


def vignette(shape, strength=0.5, cx=None, cy=None) -> np.ndarray:
    """Radial illumination fall-off typical of widefield optics: 1 at the centre, 1 - strength at the far corner."""
    h, w = shape
    cx = w / 2 if cx is None else cx
    cy = h / 2 if cy is None else cy
    yy, xx = np.mgrid[:h, :w]
    r2 = ((xx - cx) ** 2 + (yy - cy) ** 2) / (max(cx, w - cx) ** 2 + max(cy, h - cy) ** 2)
    return 1.0 - strength * r2


def ellipse_labels(shape, n, gen: np.random.Generator, r_range=(8, 13), min_sep=0.85, max_tries=4000) -> np.ndarray:
    """Non-overlapping-ish random ellipses as a label image (1..n). Centres keep `min_sep` x (r1 + r2) apart, so
    some neighbours touch, as nuclei do in a dense field."""
    h, w = shape
    lab = np.zeros(shape, np.int32)
    yy, xx = np.mgrid[:h, :w]
    placed = []
    tries = 0
    while len(placed) < n and tries < max_tries:
        tries += 1
        a = gen.uniform(*r_range)
        b = a * gen.uniform(0.7, 1.0)
        x, y = gen.uniform(a + 2, w - a - 2), gen.uniform(a + 2, h - a - 2)
        if any(np.hypot(x - px, y - py) < min_sep * (a + pa) for px, py, pa in placed):
            continue
        th = gen.uniform(0, np.pi)
        dx, dy = xx - x, yy - y
        u = (dx * np.cos(th) + dy * np.sin(th)) / a
        v = (-dx * np.sin(th) + dy * np.cos(th)) / b
        m = (u ** 2 + v ** 2 <= 1) & (lab == 0)
        lab[m] = len(placed) + 1
        placed.append((x, y, a))
    return lab
