"""Spot (punctum) detection with a Laplacian-of-Gaussian filter and one-to-one matching against true positions."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree


def log_response(img: np.ndarray, sigma: float) -> np.ndarray:
    """Scale-normalised negative LoG: bright round spots of radius ~ sigma * 1.4 give a strong positive response."""
    return -ndi.gaussian_laplace(np.asarray(img, float), sigma) * sigma ** 2


def detect_spots(img: np.ndarray, sigma: float = 1.5, threshold: float = 5.0, mask: np.ndarray | None = None
                 ) -> np.ndarray:
    """(x, y) of local maxima of the LoG response above `threshold` robust SDs (MAD) of the response.
    `mask` (optional bool image) restricts detection to e.g. cell areas."""
    resp = log_response(img, sigma)
    mad = 1.4826 * np.median(np.abs(resp - np.median(resp))) or 1.0
    peaks = (resp == ndi.maximum_filter(resp, size=int(2 * sigma) * 2 + 1)) & (resp > threshold * mad)
    if mask is not None:
        peaks &= np.asarray(mask, bool)
    y, x = np.nonzero(peaks)
    return np.column_stack([x, y]).astype(float)


def refine_centroids(img: np.ndarray, xy: np.ndarray, r: int = 2) -> np.ndarray:
    """Sub-pixel positions: background-subtracted intensity-weighted centroid in a (2r+1)^2 box around each spot."""
    a = np.asarray(img, float)
    out = []
    for x, y in xy.astype(int):
        y0, y1, x0, x1 = max(y - r, 0), min(y + r + 1, a.shape[0]), max(x - r, 0), min(x + r + 1, a.shape[1])
        box = a[y0:y1, x0:x1]
        w = np.clip(box - box.min(), 0, None)
        if w.sum() == 0:
            out.append((x, y))
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        out.append(((w * xx).sum() / w.sum(), (w * yy).sum() / w.sum()))
    return np.array(out, float).reshape(-1, 2)


def match(found: np.ndarray, truth: np.ndarray, radius: float = 3.0) -> tuple[int, int, int]:
    """True positives, false positives, false negatives with one-to-one nearest matching within `radius`."""
    if len(found) == 0 or len(truth) == 0:
        return 0, len(found), len(truth)
    d, j = cKDTree(truth).query(found, distance_upper_bound=radius)
    used, tp = set(), 0
    for dist, k in sorted(zip(d, j)):
        if np.isfinite(dist) and k not in used:
            used.add(k)
            tp += 1
    return tp, len(found) - tp, len(truth) - tp
