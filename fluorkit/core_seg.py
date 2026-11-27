"""Segmentation helpers shared by several tools: global thresholds, watershed splitting of touching nuclei, and the
scores used to compare a segmentation with ground truth (Dice, object matching at an IoU cut-off)."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage import filters, morphology
from skimage.feature import peak_local_max
from skimage.segmentation import watershed

THRESHOLDS = {"otsu": filters.threshold_otsu, "li": filters.threshold_li, "triangle": filters.threshold_triangle,
              "yen": filters.threshold_yen}


def threshold(img: np.ndarray, method: str = "otsu") -> float:
    """Global threshold of `img` by the named method (otsu, li, triangle, yen)."""
    if method not in THRESHOLDS:
        raise ValueError(f"threshold method must be one of {list(THRESHOLDS)}")
    a = np.asarray(img, float)
    if np.ptp(a) == 0:
        return float(a.flat[0]) + 1.0  # a flat image has no foreground
    return float(THRESHOLDS[method](a))


def segment_nuclei(img: np.ndarray, method: str = "otsu", smooth: float = 1.0, min_distance: int = 6,
                   min_size: int = 30, split: bool = True) -> np.ndarray:
    """Label nuclei: Gaussian smoothing -> global threshold -> fill holes -> remove small objects -> (optionally)
    marker-controlled watershed on the distance transform to split touching nuclei. Returns an int32 label image."""
    a = ndi.gaussian_filter(np.asarray(img, float), smooth) if smooth > 0 else np.asarray(img, float)
    mask = a > threshold(a, method)
    mask = ndi.binary_fill_holes(mask)
    mask = morphology.remove_small_objects(mask, max_size=max(min_size - 1, 0))
    if not mask.any():
        return np.zeros(mask.shape, np.int32)
    if not split:
        return ndi.label(mask)[0].astype(np.int32)
    dist = ndi.gaussian_filter(ndi.distance_transform_edt(mask), 1.0)
    peaks = peak_local_max(dist, min_distance=min_distance, labels=ndi.label(mask)[0], exclude_border=False)
    markers = np.zeros(mask.shape, np.int32)
    markers[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)
    lab = watershed(-dist, markers, mask=mask)
    # objects that got no marker (tiny ones) are dropped by watershed; relabel consecutively
    lab = morphology.remove_small_objects(lab, max_size=max(min_size // 2 - 1, 0))
    from skimage.segmentation import relabel_sequential
    return relabel_sequential(lab)[0].astype(np.int32)


def dice(pred_mask: np.ndarray, true_mask: np.ndarray) -> float:
    """Dice = 2|A and B| / (|A| + |B|) on foreground masks (1 = identical, 0 = no overlap)."""
    a, b = np.asarray(pred_mask) > 0, np.asarray(true_mask) > 0
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else 2.0 * (a & b).sum() / s


def iou_matrix(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    """IoU between every predicted (rows, labels 1..P) and true (cols, 1..T) object."""
    p, t = pred.astype(np.int64).ravel(), true.astype(np.int64).ravel()
    n_p, n_t = int(p.max(initial=0)), int(t.max(initial=0))
    inter = np.bincount(p * (n_t + 1) + t, minlength=(n_p + 1) * (n_t + 1)).reshape(n_p + 1, n_t + 1)
    area_p, area_t = inter.sum(1), inter.sum(0)
    union = area_p[:, None] + area_t[None, :] - inter
    return (inter / np.maximum(union, 1))[1:, 1:]


def match_objects(pred: np.ndarray, true: np.ndarray, iou_cut: float = 0.5) -> dict:
    """One-to-one object matching at IoU > `iou_cut` (unique for cut >= 0.5). Returns tp, fp, fn, precision,
    recall, f1 and the mean IoU of matched pairs."""
    m = iou_matrix(pred, true)
    n_p, n_t = m.shape
    if n_p == 0 or n_t == 0:
        return {"tp": 0, "fp": n_p, "fn": n_t, "precision": float(n_p == 0), "recall": float(n_t == 0),
                "f1": float(n_p == n_t), "mean_iou": float("nan")}
    hits = m > iou_cut
    tp = int(hits.any(1).sum())
    ious = m.max(1)[hits.any(1)]
    prec, rec = tp / n_p, tp / n_t
    return {"tp": tp, "fp": n_p - tp, "fn": n_t - tp, "precision": prec, "recall": rec,
            "f1": 2 * prec * rec / (prec + rec) if tp else 0.0, "mean_iou": float(ious.mean()) if tp else float("nan")}


def outlines(labels: np.ndarray) -> np.ndarray:
    """Boolean image of object boundaries (for drawing outlines over an image)."""
    from skimage.segmentation import find_boundaries
    return find_boundaries(labels, mode="inner")


def overlay_outlines(img: np.ndarray, labels: np.ndarray, color=(61, 255, 143), cmap="gray") -> np.ndarray:
    """RGB picture of `img` with label outlines drawn in `color`."""
    from .render import to_rgb
    rgb = to_rgb(img, cmap).copy()
    rgb[outlines(labels)] = color
    return rgb
