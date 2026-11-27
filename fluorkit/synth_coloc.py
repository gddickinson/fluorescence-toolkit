"""Synthetic two-channel images for colocalisation with a known answer.

Channel 1 has punctate structures; a chosen fraction of them also carry channel-2 signal (colocalised), and channel 2
has its own extra puncta. Scenario `anti` places channel-2 puncta only away from channel-1 puncta (exclusion),
`random` places them independently. Truth: Manders M1/M2 computed on the noise-free images, the fraction of channel-1
puncta that have a channel-2 partner, and the positions.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from .synth import camera, ellipse_labels, gaussian_spots, rng


def _place(n, mask, gen, avoid=None, min_d=0.0, sep=4.0):
    cand = np.argwhere(mask)
    out = []
    for _ in range(n * 60):
        if len(out) >= n:
            break
        y, x = cand[gen.integers(len(cand))] + gen.uniform(-0.5, 0.5, 2)
        if any(np.hypot(x - a, y - b) < sep for a, b in out):
            continue
        if avoid is not None and len(avoid) and np.min(np.hypot(avoid[:, 0] - x, avoid[:, 1] - y)) < min_d:
            continue
        out.append((x, y))
    return np.array(out, float).reshape(-1, 2)


def coloc_pair(shape=(256, 256), scenario="partial", frac=0.6, n1=110, n2_extra=50, seed=21, sigma=1.5,
               shift=(0.0, 0.0)):
    """Returns {channels (2, H, W), mask (cell areas), xy1, xy2, partner (bool per ch1 spot), frac_true,
    M1_true, M2_true}. `shift` (dx, dy) adds a chromatic offset to channel 2."""
    g = rng(seed)
    cells = ellipse_labels(shape, 6, g, r_range=(34, 44), min_sep=1.0)
    mask = cells > 0
    inner = ndi.binary_erosion(mask, iterations=4)
    xy1 = _place(n1, inner, g)
    if scenario == "partial":
        partner = g.random(len(xy1)) < frac
        paired = xy1[partner] + g.normal(0, 0.3, (partner.sum(), 2))
        extra = _place(n2_extra, inner, g, avoid=xy1, min_d=6)
        xy2 = np.vstack([paired, extra])
    elif scenario == "anti":
        partner = np.zeros(len(xy1), bool)
        xy2 = _place(n2_extra + int(frac * n1), inner, g, avoid=xy1, min_d=7)
    elif scenario == "random":
        xy2 = _place(n2_extra + int(frac * n1), inner, g)
        d = np.min(np.hypot(*(xy1[:, None, :] - xy2[None, :, :]).transpose(2, 0, 1)), axis=1) if len(xy2) else \
            np.full(len(xy1), np.inf)
        partner = d < 2.0
    else:
        raise ValueError("scenario must be partial, anti or random")
    a1 = g.uniform(60, 120, len(xy1))
    a2 = g.uniform(60, 120, len(xy2))
    c1 = gaussian_spots(shape, xy1, sigma, a1)
    c2 = gaussian_spots(shape, xy2 + np.array(shift), sigma, a2)
    diffuse = ndi.gaussian_filter(mask * 1.0, 3)
    clean1, clean2 = c1 + 6 * diffuse, c2 + 6 * diffuse
    t1, t2 = 0.1 * a1.mean(), 0.1 * a2.mean()
    m1 = c1[c2 > t2].sum() / c1.sum()
    m2 = c2[c1 > t1].sum() / c2.sum()
    ch = np.stack([camera(clean1 + 4, g, offset=100, read_noise=2.0), camera(clean2 + 4, g, offset=100,
                                                                              read_noise=2.0)])
    return {"channels": ch, "mask": mask, "xy1": xy1, "xy2": xy2, "partner": partner,
            "frac_true": float(partner.mean()) if len(partner) else 0.0, "M1_true": float(m1), "M2_true": float(m2),
            "scenario": scenario}
