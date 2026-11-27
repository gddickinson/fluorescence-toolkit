"""Synthetic time series with ground truth: photobleaching, stage drift, FRAP (reaction-limited curve table and a
diffusion-limited image series) and particles moving along a neurite for kymographs."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from .synth import camera, ellipse_labels, gaussian_spots, rng


def cell_field(shape, gen, n=12, spots=40):
    """A static fluorescence scene (cells + puncta) used as the base of time series."""
    lab = ellipse_labels(shape, n, gen, r_range=(8, 14), min_sep=1.3)
    xy = gen.uniform(4, np.array(shape[::-1]) - 4, size=(spots, 2))
    return ndi.gaussian_filter((lab > 0) * 60.0, 1.5) + gaussian_spots(shape, xy, 1.5, 80.0) + 10.0


def bleaching(T=60, shape=(128, 128), tau=30.0, seed=11, offset=100.0):
    """Stack whose signal decays as exp(-t / tau) (frames), with per-cell fluctuations that should SURVIVE
    correction. Returns {stack, clean (unbleached, offset-free), tau, offset}."""
    g = rng(seed)
    base = cell_field(shape, g)
    t = np.arange(T)
    wobble = 1 + 0.08 * np.sin(2 * np.pi * t / 10.0)  # a real, slow biological oscillation (kept after correction)
    clean = base[None] * wobble[:, None, None]
    decay = np.exp(-t / tau)
    stack = np.stack([camera(clean[i] * decay[i], g, offset=offset, read_noise=2.0) for i in range(T)])
    return {"stack": stack, "clean": clean, "tau": tau, "offset": offset, "wobble": wobble}


def drift(T=40, shape=(160, 160), seed=12, step=0.8, trend=(0.25, -0.15)):
    """Stack of one scene shifted by a random walk plus a linear trend (px/frame). Returns {stack, shifts (T, 2) as
    (dy, dx) of each frame relative to frame 0}."""
    g = rng(seed)
    pad = 24
    big = cell_field((shape[0] + 2 * pad, shape[1] + 2 * pad), g, n=20, spots=70)
    steps = g.normal(0, step, size=(T, 2)) + np.array(trend[::-1])
    steps[0] = 0
    shifts = np.cumsum(steps, 0)
    shifts = np.clip(shifts, -pad + 2, pad - 2)
    frames = []
    for dy, dx in shifts:
        moved = ndi.shift(big, (dy, dx), order=3, mode="nearest")[pad:-pad, pad:-pad]
        frames.append(camera(moved, g, offset=100, read_noise=2.0))
    return {"stack": np.stack(frames), "shifts": shifts}


def frap_table(seed=13, k=0.15, mobile=0.7, depth=0.75, pre=10, post=120, dt=0.5, acq_bleach=0.003, double=False):
    """FRAP intensity table (time, frap, ref, bg) for a reaction-limited recovery F = F0 + A (1 - exp(-k t)),
    with acquisition photobleaching and noise. `double=True` adds a second, slower phase (k/8) carrying 40 % of the
    mobile pool. Truth: k, t_half = ln 2 / k, mobile fraction."""
    g = rng(seed)
    n = pre + post
    t = (np.arange(n) - pre) * dt
    acq = np.exp(-acq_bleach * np.arange(n))
    tt = np.clip(t, 0, None)
    if double:
        rec = 0.6 * (1 - np.exp(-k * tt)) + 0.4 * (1 - np.exp(-k / 8 * tt))
    else:
        rec = 1 - np.exp(-k * tt)
    post_level = (1 - depth) + depth * mobile * rec  # fraction of pre-bleach, before acquisition bleaching
    frap = np.where(t < 0, 1.0, post_level)
    bg, f_pre, ref_pre = 102.0, 900.0, 1500.0
    frap_i = bg + f_pre * frap * acq + g.normal(0, 12, n)
    ref_i = bg + ref_pre * (1 - 0.01 * depth * (t >= 0)) * acq + g.normal(0, 10, n)
    bg_i = bg + g.normal(0, 2, n)
    t_half = np.log(2) / k
    return {"time": t, "frap": frap_i, "ref": ref_i, "bg": bg_i, "k": k, "t_half": t_half, "mobile": mobile,
            "double": double}


def frap_diffusion(D=1.0, w_um=1.5, px_um=0.1, dt=0.1, pre=5, post=60, shape=(256, 256), depth=0.7, level=200.0,
                   seed=14):
    """FRAP image series for pure 2-D diffusion after an instantaneous, uniform circular bleach of radius w (the
    Soumpasis 1983 conditions). Diffusion is exact (Gaussian propagator in Fourier space, periodic field much larger
    than the spot). Returns {stack, D, w_um, px_um, dt, pre, center (x, y), radius_px}."""
    g = rng(seed)
    h, w = shape
    yy, xx = np.mgrid[:h, :w]
    cx, cy, r = w / 2, h / 2, w_um / px_um
    p0 = 1 - depth * (np.hypot(xx - cx, yy - cy) <= r)
    ky = np.fft.fftfreq(h, d=px_um)[:, None]
    kx = np.fft.fftfreq(w, d=px_um)[None, :]
    k2 = (2 * np.pi) ** 2 * (kx ** 2 + ky ** 2)
    f0 = np.fft.fft2(p0)
    frames = [camera(np.full(shape, level), g, offset=100, read_noise=2.0) for _ in range(pre)]
    for i in range(post):
        prof = np.real(np.fft.ifft2(f0 * np.exp(-D * k2 * (i * dt))))
        frames.append(camera(level * prof, g, offset=100, read_noise=2.0))
    return {"stack": np.stack(frames), "D": D, "w_um": w_um, "px_um": px_um, "dt": dt, "pre": pre,
            "center": (cx, cy), "radius_px": r}


def kymo_movie(T=80, shape=(96, 192), seed=15):
    """Particles moving along a horizontal neurite (y = H/2): anterograde (+), retrograde (-) and stationary.
    Returns {stack, line (x0, y0, x1, y1), velocities (px/frame per particle), x0 (start positions)}."""
    g = rng(seed)
    h, w = shape
    y = h / 2
    vel = np.array([0.9, 0.9, 1.2, 0.7, -0.6, -0.5, -0.8, 0.0, 0.0, 0.0])
    x0 = np.where(vel > 0, g.uniform(10, 70, len(vel)), np.where(vel < 0, g.uniform(110, 180, len(vel)),
                                                                g.uniform(20, 170, len(vel))))
    neurite = ndi.gaussian_filter(((np.abs(np.arange(h) - y) < 2)[:, None] * np.ones((1, w))) * 15.0, 1.0)
    frames = []
    for t in range(T):
        xs = x0 + vel * t
        ok = (xs > 2) & (xs < w - 2)
        pts = np.column_stack([xs[ok], np.full(ok.sum(), y)])
        frames.append(camera(neurite + gaussian_spots(shape, pts, 1.5, 70.0) + 5, g, offset=100, read_noise=2.0))
    return {"stack": np.stack(frames), "line": (4.0, y, w - 5.0, y), "velocities": vel, "x0": x0}
