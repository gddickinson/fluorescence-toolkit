"""Calcium imaging, movie to traces: activity images, ROI detection, trace extraction with neuropil subtraction,
baseline (F0) estimation and dF/F."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage import filters, morphology
from skimage.segmentation import expand_labels, relabel_sequential

from .core_seg import segment_nuclei


def remove_common(stack: np.ndarray, hp_frames: int = 31) -> np.ndarray:
    """Remove slow trends (running mean over `hp_frames`, e.g. bleaching) and the field-wide common signal (each
    pixel's regression on the global mean trace, e.g. fluctuating out-of-focus haze or lamp flicker), so that only
    local, cell-specific fluctuations remain."""
    s = np.asarray(stack, float)
    if hp_frames > 1 and len(s) > hp_frames:
        s = s - ndi.uniform_filter1d(s, size=hp_frames, axis=0, mode="nearest")
    else:
        s = s - s.mean(0)
    g = s.reshape(len(s), -1).mean(1)
    gg = float(g @ g)
    if gg > 0:
        beta = np.tensordot(g, s, axes=1) / gg
        s = s - g[:, None, None] * beta[None]
    return s


def correlation_image(stack: np.ndarray, hp_frames: int = 31) -> np.ndarray:
    """Mean temporal correlation of each pixel with its 8 neighbours (Smith & Hausser 2010), after removing slow
    trends and the common field-wide signal. Pixels inside an active cell share its fluctuations and score high;
    static or noise-only pixels score near 0."""
    z = remove_common(stack, hp_frames)
    sd = z.std(0)
    z = z / np.where(sd > 0, sd, 1)
    acc = np.zeros(z.shape[1:])
    cnt = np.zeros(z.shape[1:])
    h, w = acc.shape
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            ys, yd = slice(max(dy, 0), h + min(dy, 0)), slice(max(-dy, 0), h + min(-dy, 0))
            xs, xd = slice(max(dx, 0), w + min(dx, 0)), slice(max(-dx, 0), w + min(-dx, 0))
            acc[yd, xd] += (z[:, yd, xd] * z[:, ys, xs]).mean(0)
            cnt[yd, xd] += 1
    return acc / cnt


def activity_image(stack: np.ndarray, method: str = "correlation") -> np.ndarray:
    """Image used to find cells: correlation (active cells, robust to brightness), std (temporal standard deviation
    after removing slow trends and the common signal: active cells) or mean (all labelled cells, active or not)."""
    s = np.asarray(stack, float)
    if method == "correlation":
        return correlation_image(s)
    if method == "std":
        return remove_common(s).std(0)
    if method == "mean":
        return s.mean(0)
    raise ValueError("method must be correlation, std or mean")


def detect_rois(stack: np.ndarray, method: str = "correlation", min_size: int = 20, min_distance: int = 5
                ) -> tuple[np.ndarray, np.ndarray]:
    """Cell ROIs from the activity image: light smoothing, Otsu threshold, watershed split of touching cells.
    Returns (labels, activity image)."""
    img = activity_image(stack, method)
    lab = segment_nuclei(img, "otsu", 1.0, min_distance, min_size)
    return lab, img


def neuropil_masks(labels: np.ndarray, inner: int = 2, outer: int = 8) -> np.ndarray:
    """An annulus around each ROI (from `inner` to `outer` px outside it) that excludes every ROI and its
    immediate surround: the local out-of-focus (neuropil) signal to subtract."""
    grown_in = expand_labels(labels, inner) > 0
    ring = expand_labels(labels, outer)
    ring[grown_in] = 0
    return ring


def extract_traces(stack, labels, offset=0.0, neuropil_coef=0.0):
    """Mean fluorescence per ROI and frame, minus the camera offset, minus `neuropil_coef` x the surrounding annulus
    (Suite2p and many labs use 0.7). Returns (F (n_roi, T), neuropil (n_roi, T))."""
    s = np.asarray(stack, float) - offset
    n = int(labels.max())
    idx = np.arange(1, n + 1)
    flat = s.reshape(len(s), -1)
    lab = labels.ravel()
    F = np.zeros((n, len(s)))
    Np = np.zeros((n, len(s)))
    ring = neuropil_masks(labels).ravel()
    for i in idx:
        F[i - 1] = flat[:, lab == i].mean(1)
        m = ring == i
        Np[i - 1] = flat[:, m].mean(1) if m.any() else 0.0
    return F - neuropil_coef * Np, Np


def baseline(F: np.ndarray, fs: float, method: str = "percentile", window_s: float = 15.0, pct: float = 10.0,
             n_first: int = 20) -> np.ndarray:
    """F0 for each trace (rows). percentile: running `pct`-th percentile over `window_s` (follows bleaching and
    drift; ignores transients if they occupy < (100 - pct) % of the window), then smoothed; first: mean of the first
    `n_first` frames (only for flat baselines); median: the whole-trace median."""
    F = np.atleast_2d(np.asarray(F, float))
    if method == "percentile":
        w = max(int(round(window_s * fs)) | 1, 3)
        f0 = ndi.percentile_filter(F, pct, size=(1, w), mode="nearest")
        return ndi.uniform_filter1d(f0, size=w, axis=1, mode="nearest")
    if method == "first":
        return np.repeat(F[:, : max(n_first, 1)].mean(1, keepdims=True), F.shape[1], 1)
    if method == "median":
        return np.repeat(np.median(F, 1, keepdims=True), F.shape[1], 1)
    raise ValueError("baseline method must be percentile, first or median")


def dff(F: np.ndarray, F0: np.ndarray) -> np.ndarray:
    """(F - F0) / F0, with F0 floored at a small positive value so dim ROIs do not explode."""
    F0 = np.asarray(F0, float)
    floor = max(1e-6, 0.01 * float(np.nanmedian(np.abs(F0))) if F0.size else 1e-6)
    return (np.asarray(F, float) - F0) / np.maximum(F0, floor)


def roi_threshold_mask(img: np.ndarray) -> np.ndarray:
    """Foreground of an activity image by Otsu (used for display)."""
    return morphology.remove_small_objects(img > filters.threshold_otsu(img), max_size=5)


def relabel(labels):
    return relabel_sequential(labels)[0]
