"""Synthetic cell images with ground truth: nuclei (with DNA content), cells with puncta, uneven background and
uneven illumination (flat-field) data. All generators are seeded and return dicts with the image(s) and the truth.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage.segmentation import expand_labels

from .synth import camera, ellipse_labels, gaussian_spots, rng, smooth_field, vignette


def nuclei(shape=(256, 256), n=34, seed=0, signal=60.0, bg=8.0, psf=1.2, frac_g2=0.35):
    """DAPI-like nuclei, some touching. Each nucleus has DNA content 2 (G1) or 4 (G2/M): its INTEGRATED intensity
    is proportional to content, so a histogram of integrated intensity shows the 2N / 4N peaks.
    Returns {image, labels, content (per label 1..n), photons_per_content}."""
    g = rng(seed)
    lab = ellipse_labels(shape, n, g)
    n_lab = int(lab.max())
    content = np.where(g.random(n_lab) < frac_g2, 4.0, 2.0)
    areas = np.bincount(lab.ravel(), minlength=n_lab + 1)[1:]
    mean_area = areas.mean()
    clean = np.zeros(shape)
    for i in range(n_lab):
        # brightness per pixel such that integrated intensity = signal * content * mean_area / 2
        clean[lab == i + 1] = signal * content[i] / 2 * mean_area / max(areas[i], 1)
    texture = 1 + 0.15 * ndi.gaussian_filter(g.normal(size=shape), 1.5) / 0.19
    clean = ndi.gaussian_filter(clean * texture, psf)
    img = camera(clean + bg, g, offset=100.0, read_noise=3.0)
    return {"image": img, "labels": lab, "content": content, "clean": clean, "offset": 100.0 + bg,
            "photons_per_content": signal * mean_area / 2}


def puncta_cells(shape=(256, 256), n=14, seed=3, spot_amp=55.0, spot_sigma=1.4):
    """Two channels: nuclei (ch 0) and puncta (ch 1) in cytoplasm around each nucleus. Cell territories are the nuclei
    expanded by 14 px (as a cell-boundary estimate would do). Each cell gets its own number of puncta (0-25).
    Returns {channels (2, H, W), labels (nuclei), cells (territories), counts (per cell), spots_xy, spot_cell}."""
    g = rng(seed)
    lab = ellipse_labels(shape, n, g, r_range=(9, 12), min_sep=2.2)
    cells = expand_labels(lab, 14)
    n_lab = int(lab.max())
    want = g.integers(0, 26, size=n_lab)
    xy, owner = [], []
    for i in range(1, n_lab + 1):
        cyto = np.argwhere((cells == i) & (ndi.binary_dilation(lab == i, iterations=2) == 0))
        k = 0
        for _ in range(400):
            if k >= want[i - 1] or len(cyto) == 0:
                break
            y, x = cyto[g.integers(len(cyto))] + g.uniform(-0.5, 0.5, 2)
            if all(np.hypot(x - a, y - b) > 4.5 for a, b in xy):
                xy.append((x, y))
                owner.append(i)
                k += 1
    xy = np.array(xy, float).reshape(-1, 2)
    owner = np.array(owner, int)
    counts = np.bincount(owner, minlength=n_lab + 1)[1:]
    nuc = ndi.gaussian_filter((lab > 0) * 80.0, 1.2)
    cyto_bg = ndi.gaussian_filter((cells > 0) * 6.0, 2)
    pun = gaussian_spots(shape, xy, spot_sigma, spot_amp * g.uniform(0.7, 1.3, len(xy))) + cyto_bg
    ch0 = camera(nuc + 5, g, offset=100, read_noise=2.5)
    ch1 = camera(pun + 5, g, offset=100, read_noise=2.5)
    return {"channels": np.stack([ch0, ch1]), "labels": lab, "cells": cells, "counts": counts,
            "spots_xy": xy, "spot_cell": owner}


def uneven_background(shape=(256, 256), seed=5, n_spots=60, n_cells=10):
    """Small bright objects (puncta and small cells) on a large, smooth, uneven background (e.g. out-of-focus haze or
    uneven illumination). Returns {image, background (true, incl. camera offset), foreground (true objects)}."""
    g = rng(seed)
    xy = g.uniform(6, np.array(shape[::-1]) - 6, size=(n_spots, 2))
    fg = gaussian_spots(shape, xy, 1.6, g.uniform(40, 90, n_spots))
    lab = ellipse_labels(shape, n_cells, g, r_range=(5, 8), min_sep=2.0)
    fg += ndi.gaussian_filter((lab > 0) * 50.0, 1.0)
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    bg = 30 + 60 * smooth_field(shape, g, scale=40) + 25 * xx / shape[1]
    img = camera(fg + bg, g, offset=100, read_noise=2.0)
    return {"image": img, "background": bg + 100.0, "foreground": fg, "spots_xy": xy}


def flatfield(shape=(256, 256), seed=7, strength=0.55):
    """Flat-field data: a field of identical nuclei under vignetted, tilted illumination, plus a dark frame with a
    fixed-pattern offset, and a flat image of a uniform dye slide. Returns {raw, flat, dark, truth (object image,
    as seen with perfectly even illumination), illumination, labels}."""
    g = rng(seed)
    lab = ellipse_labels(shape, 40, g, r_range=(7, 9), min_sep=1.6)
    obj = ndi.gaussian_filter((lab > 0) * 100.0, 1.0) + 10.0
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    illum = vignette(shape, strength, cx=shape[1] * 0.42, cy=shape[0] * 0.55) * (1 - 0.15 * xx / shape[1])
    dark_pattern = 100 + 4 * smooth_field(shape, g, scale=3)  # camera offset with fixed-pattern variation
    raw = camera(obj * illum, g, offset=0, read_noise=2.0) + dark_pattern
    flat = np.mean([camera(400 * illum, g, offset=0, read_noise=2.0) + dark_pattern for _ in range(4)], 0)
    dark = np.mean([camera(np.zeros(shape), g, offset=0, read_noise=2.0) + dark_pattern for _ in range(4)], 0)
    return {"raw": raw.astype(np.float32), "flat": flat.astype(np.float32), "dark": dark.astype(np.float32),
            "truth": obj, "illumination": illum, "labels": lab}
