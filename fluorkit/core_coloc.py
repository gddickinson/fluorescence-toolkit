"""Pixel-based colocalisation statistics: Pearson's r, Manders' M1/M2, Costes automatic thresholds, Costes block
randomisation test and Li's intensity correlation quotient. Inputs are background-subtracted 2-D arrays and an
optional boolean mask (analyse only pixels inside cells)."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi


def _sel(a, mask):
    a = np.asarray(a, float)
    return a[mask] if mask is not None else a.ravel()


def pearson(a, b, mask=None) -> float:
    x, y = _sel(a, mask), _sel(b, mask)
    if len(x) < 3 or x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def manders(a, b, t1=0.0, t2=0.0, mask=None) -> tuple[float, float]:
    """Thresholded Manders coefficients: M1 = sum(a where a > t1 and b > t2) / sum(a where a > t1); M2 likewise.
    M1 = fraction of channel-1 signal found where channel 2 is present."""
    x, y = _sel(a, mask), _sel(b, mask)
    s1, s2 = x[x > t1].sum(), y[y > t2].sum()
    both = (x > t1) & (y > t2)
    return (float(x[both].sum() / s1) if s1 > 0 else float("nan"),
            float(y[both].sum() / s2) if s2 > 0 else float("nan"))


def orthogonal_fit(x, y) -> tuple[float, float]:
    """Total-least-squares line y = slope * x + intercept (both channels have noise, so ordinary regression of y on
    x would be biased)."""
    mx, my = x.mean(), y.mean()
    sxx, syy, sxy = ((x - mx) ** 2).mean(), ((y - my) ** 2).mean(), ((x - mx) * (y - my)).mean()
    if sxy == 0:
        return 0.0, float(my)
    slope = (syy - sxx + np.sqrt((syy - sxx) ** 2 + 4 * sxy ** 2)) / (2 * sxy)
    return float(slope), float(my - slope * mx)


def costes_threshold(a, b, mask=None, steps=256) -> dict:
    """Costes et al. (2004) automatic thresholds: step the channel-1 threshold T down along the orthogonal
    regression line (T2 = slope * T + intercept) until Pearson's r of the pixels BELOW either threshold drops to <= 0.
    Those below-threshold pixels are then uncorrelated background; everything above is signal."""
    x, y = _sel(a, mask), _sel(b, mask)
    slope, icpt = orthogonal_fit(x, y)
    out = {"t1": float(x.min()), "t2": float(y.min()), "slope": slope, "intercept": icpt, "r_below": float("nan"),
           "valid": False}
    if slope <= 0 or not (pearson(x, y) > 0):
        return out  # no positive correlation: the Costes procedure is undefined
    for t in np.linspace(x.max(), x.min(), steps):
        t2 = slope * t + icpt
        below = (x < t) | (y < t2)
        if below.sum() < 10:
            continue
        xb, yb = x[below], y[below]
        r = np.corrcoef(xb, yb)[0, 1] if xb.std() > 0 and yb.std() > 0 else 0.0
        if r <= 0:
            out.update(t1=float(t), t2=float(t2), r_below=float(r), valid=True)
            return out
    return out


def block_scramble(a, block, gen) -> np.ndarray:
    """Shuffle an image in square blocks of `block` px (about the PSF size), destroying spatial relationships to the
    other channel while keeping local intensity structure (Costes et al. 2004)."""
    h, w = a.shape
    nh, nw = h // block, w // block
    core = a[: nh * block, : nw * block].reshape(nh, block, nw, block).transpose(0, 2, 1, 3).reshape(-1, block, block)
    core = core[gen.permutation(len(core))]
    out = a.copy()
    out[: nh * block, : nw * block] = core.reshape(nh, nw, block, block).transpose(0, 2, 1, 3).reshape(nh * block,
                                                                                                    nw * block)
    return out


def costes_randomisation(a, b, mask=None, block=3, n=100, seed=0) -> dict:
    """Pearson's r of the real pair vs `n` block-scrambled versions of channel 1. P(signif) = fraction of random r
    below the observed r (Costes: > 0.95 means the colocalisation is not chance)."""
    gen = np.random.default_rng(seed)
    r_obs = pearson(a, b, mask)
    rs = np.array([pearson(block_scramble(np.asarray(a, float), block, gen), b, mask) for _ in range(n)])
    return {"r_obs": r_obs, "r_random": rs, "p_signif": float((rs < r_obs).mean()) if n else float("nan")}


def icq(a, b, mask=None) -> float:
    """Li's intensity correlation quotient: fraction of pixels where both channels are on the same side of their
    means, minus 0.5. Range -0.5 (segregated) .. 0 (random) .. +0.5 (dependent)."""
    x, y = _sel(a, mask), _sel(b, mask)
    if len(x) == 0:
        return float("nan")
    return float(((x - x.mean()) * (y - y.mean()) > 0).mean() - 0.5)


def auto_mask(a, b, sigma=4.0) -> np.ndarray:
    """Cell-area mask from the smoothed sum of both channels (triangle threshold), so empty background does not
    inflate the statistics."""
    from skimage.filters import threshold_triangle
    s = ndi.gaussian_filter(np.asarray(a, float) + np.asarray(b, float), sigma)
    return s > threshold_triangle(s)
