"""Preprocessing of single images: background subtraction (rolling ball, top-hat, Gaussian) and flat-field / dark-frame
correction of uneven illumination."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage import morphology
from skimage.restoration import rolling_ball

from .. import synth_cells
from ..registry import Param, Tool, register
from ..results import Result

AREA = "Preprocessing"


def estimate_background(img: np.ndarray, method: str = "rolling_ball", radius: float = 20, presmooth: float = 2.0
                        ) -> np.ndarray:
    """Smooth background under objects smaller than `radius` px.
    rolling_ball: the surface reached by a ball rolled under the intensity landscape (Sternberg 1983);
    tophat: grey-scale opening with a disk (the background of a white top-hat);
    gaussian: a heavy Gaussian blur (sigma = radius), simplest but pulled up by bright objects."""
    a = np.asarray(img, float)
    s = ndi.gaussian_filter(a, presmooth) if presmooth > 0 else a
    if method == "rolling_ball":
        return rolling_ball(s, radius=radius)
    if method == "tophat":
        return morphology.opening(s, morphology.disk(int(round(radius))))
    if method == "gaussian":
        return ndi.gaussian_filter(s, radius)
    raise ValueError("method must be rolling_ball, tophat or gaussian")


def _bg_demo():
    return synth_cells.uneven_background()


def _bg_run(data, method, radius, presmooth):
    img = data["image"] if isinstance(data, dict) else np.asarray(data, float)
    bg = estimate_background(img, method, radius, presmooth)
    corr = img - bg
    res = Result(title="Background subtraction")
    res.metric("Mean background", float(bg.mean()), "counts", help="Mean of the estimated background surface.")
    if isinstance(data, dict) and "background" in data:
        tb, fg = data["background"], data["foreground"]
        res.metric("Background RMSE", float(np.sqrt(((bg - tb) ** 2).mean())), "counts",
                   help="Root-mean-square error of the estimated background against the true background "
                        "(synthetic ground truth). Includes noise-driven bias (about 1-2 noise SDs).")
        empty = fg < 1
        res.metric("Residual offset (empty areas)", float(corr[empty].mean()), "counts",
                   help="Mean corrected value where there are no objects; ideally ~0.")
        sel = fg > 0.1 * fg.max()
        off = float(corr[empty].mean())
        res.metric("Object signal kept", float((corr[sel] - off).sum() / fg[sel].sum()), "",
                   help="Corrected (minus the residual offset) / true object intensity summed over object pixels. "
                        "1 = all object signal kept; below 1 means the background estimate rose into the objects, "
                        "as a too-small radius or a Gaussian estimate does.")
    res.image("Raw image", img, "Uneven background: haze, out-of-focus light or illumination gradients.", cmap="magma")
    res.image("Estimated background", bg, f"{method}, radius {radius:g} px.", cmap="magma")
    res.image("Background subtracted", np.clip(corr, 0, None), "Objects on a flat, near-zero background.",
              cmap="magma")
    row = img.shape[0] // 2
    x = np.arange(img.shape[1])
    series = [{"name": "raw", "x": x, "y": img[row], "kind": "line", "color": "#888888"},
              {"name": "estimated background", "x": x, "y": bg[row], "kind": "line", "color": "#ff3fa4"}]
    if isinstance(data, dict) and "background" in data:
        series.append({"name": "true background", "x": x, "y": data["background"][row], "kind": "line",
                       "color": "#3dff8f"})
    res.plot("Line profile through the middle row", series, "x (px)", "intensity (counts)",
             caption="The background estimate should follow the slow trend and pass under the peaks.")
    res.note("Choose a radius larger than the biggest object you want to keep (here puncta ~4 px and small cells "
             "~16 px across): a smaller radius cuts into objects and lowers 'object signal kept'.")
    return res


register(Tool(
    id="background", title="Background subtraction", area=AREA, level="routine",
    summary="Remove smooth uneven background with a rolling ball, a morphological top-hat or a Gaussian estimate.",
    help="""**What it does.** Estimates the slowly varying background (out-of-focus haze, autofluorescence, uneven
illumination, camera offset) and subtracts it, so object intensities can be compared across the field.

**When to use it.** Before thresholding, spot detection or intensity measurement in widefield images; before
colocalisation (a shared background inflates Pearson's r).

**How it works.** `rolling_ball`: a ball of the given radius is rolled under the intensity surface; the surface it
traces is the background (Sternberg 1983, as in ImageJ "Subtract Background"). `tophat`: grey-scale morphological
opening with a disk (erosion then dilation) removes every bright structure narrower than the disk; image - opening is
the white top-hat. `gaussian`: a heavy blur, quick but pulled upward around bright objects.

**Pitfalls.** The radius must exceed the largest object you want to keep, otherwise object centres are removed.
Noise makes the ball rest on noise troughs, so the background sits slightly low; light pre-smoothing helps.
Background subtraction does not fix multiplicative illumination falloff: use flat-field correction for that.

**On the demo data.** Puncta and small cells on a smooth random background plus a left-right gradient; the true
background is known, so the RMSE and how much object signal survived are reported.""",
    input_kind="image", run=_bg_run, demo=_bg_demo,
    input_help="A single-channel image (TIFF, PNG). Multi-page TIFFs: the first page is used.",
    params=[
        Param("method", "Method", "choice", "rolling_ball",
              "rolling_ball (ImageJ-style), tophat (morphological opening) or gaussian (heavy blur).",
              choices=["rolling_ball", "tophat", "gaussian"]),
        Param("radius", "Radius", "float", 20.0,
              "Ball / disk radius (or Gaussian sigma). Must be larger than the objects you want to keep.",
              2, 200, 1, unit="px"),
        Param("presmooth", "Pre-smoothing", "float", 2.0,
              "Gaussian sigma applied before estimating the background, so noise does not pull it down. 0 = off.",
              0, 5, 0.5, unit="px"),
    ],
    references=["Sternberg S.R. (1983) Biomedical image processing. Computer 16(1):22-34.",
                "Serra J. (1982) Image Analysis and Mathematical Morphology. Academic Press."],
    tags=["rolling ball", "top-hat", "preprocessing"],
))


def flatfield_correct(raw, flat=None, dark=None, smooth_flat=2.0, retro_sigma=40.0):
    """Corrected = (raw - dark) / (flat - dark) * mean(flat - dark). Without a flat, the illumination is estimated
    retrospectively as a heavy Gaussian blur of the image itself (works only when objects cover the field evenly).
    Returns (corrected, normalised illumination estimate)."""
    raw = np.asarray(raw, float)
    d = np.asarray(dark, float) if dark is not None else np.full(raw.shape, np.percentile(raw, 0.1))
    if flat is not None:
        f = np.asarray(flat, float) - d
        if smooth_flat > 0:
            f = ndi.gaussian_filter(f, smooth_flat)
    else:
        f = ndi.gaussian_filter(raw - d, retro_sigma)
    f = np.clip(f, 1e-6 * max(f.max(), 1e-12), None)
    illum = f / f.mean()
    return (raw - d) / illum, illum


def _ff_demo():
    d = synth_cells.flatfield()
    d["channels"] = np.stack([d["raw"], d["flat"], d["dark"]])
    return d


def object_cv(img, labels):
    """Coefficient of variation of per-object mean intensity (identical objects should give ~0)."""
    idx = np.arange(1, int(labels.max()) + 1)
    m = np.asarray(ndi.mean(img, labels, idx))
    return float(m.std() / m.mean()) if len(m) and m.mean() else float("nan")


def _ff_run(data, mode, smooth_flat, retro_sigma):
    ch = data["channels"] if isinstance(data, dict) else np.asarray(data, float)
    raw = ch[0]
    flat = ch[1] if mode == "reference" and len(ch) > 1 else None
    dark = ch[2] if len(ch) > 2 else None
    if mode == "reference" and flat is None:
        raise ValueError("reference mode needs a flat image as page 2 (and optionally a dark frame as page 3)")
    corr, illum = flatfield_correct(raw, flat, dark, smooth_flat, retro_sigma)
    res = Result(title="Flat-field correction")
    res.metric("Illumination range", float(illum.max() / illum.min()), "x",
               help="Brightest / dimmest point of the estimated illumination.")
    if isinstance(data, dict) and "labels" in data:
        lab = data["labels"]
        raw_off = raw - (dark if dark is not None else 0)
        res.metric("CV of identical nuclei, raw", 100 * object_cv(raw_off, lab), "%",
                   help="All demo nuclei are identical, so the spread of their mean intensity is pure artefact.")
        res.metric("CV of identical nuclei, corrected", 100 * object_cv(corr, lab), "%",
                   help="After correction the spread should drop to the noise level (a few %).")
        ti = data["illumination"] / data["illumination"].mean()
        res.metric("Illumination error", float(np.sqrt(((illum - ti) ** 2).mean())), "",
                   help="RMS difference between estimated and true normalised illumination.")
    res.image("Raw", raw, "Vignetted, tilted illumination: edge nuclei look dimmer.", cmap="fire")
    res.image("Estimated illumination", illum, "Flat minus dark, smoothed and normalised to mean 1.", cmap="viridis")
    res.image("Corrected", corr, "(raw - dark) / illumination.", cmap="fire")
    row = raw.shape[0] // 2
    x = np.arange(raw.shape[1])
    res.plot("Middle-row profile", [
        {"name": "raw", "x": x, "y": raw[row], "kind": "line", "color": "#888888"},
        {"name": "corrected", "x": x, "y": corr[row], "kind": "line", "color": "#ff3fa4"}],
        "x (px)", "intensity", caption="Corrected nuclei reach the same height across the field.")
    return res


register(Tool(
    id="flatfield", title="Flat-field and dark-frame correction", area=AREA, level="routine",
    summary="Correct uneven illumination (vignetting) and camera offset using flat and dark reference images.",
    help="""**What it does.** Removes the multiplicative shading of the illumination and the additive camera offset so
that the same object gives the same intensity anywhere in the field.

**When to use it.** Any quantitative widefield or tiled/stitched imaging: high-content screening, intensity
comparisons between cells, mosaics (shading causes visible seams).

**How it works.** `corrected = (raw - dark) / (flat - dark) * mean(flat - dark)`. The dark frame (shutter closed,
same exposure) holds the camera offset and fixed-pattern noise; the flat is an image of a uniform fluorescent slide
(or dye solution) that records the illumination profile. `retrospective` mode estimates the illumination from the image
itself by heavy blurring (a crude version of methods such as BaSiC, which use many images).

**Pitfalls.** Take the flat with the same objective, filter set and alignment, averaged over several frames.
Background subtraction is not a substitute: shading multiplies signal, it does not add to it. Retrospective
estimation is biased when objects cluster in part of the field.

**On the demo data.** 40 identical nuclei under 55 % vignetting and a tilt: compare the coefficient of variation of
their intensities before and after.""",
    input_kind="channels", run=_ff_run, demo=_ff_demo,
    input_help="Multi-page TIFF: page 1 = raw image, page 2 = flat (uniform slide), page 3 = dark frame (optional). "
               "A single image works in retrospective mode.",
    params=[
        Param("mode", "Mode", "choice", "reference",
              "reference: use the flat (and dark) pages; retrospective: estimate illumination from the image.",
              choices=["reference", "retrospective"]),
        Param("smooth_flat", "Flat smoothing", "float", 2.0,
              "Gaussian sigma applied to the flat so its noise is not copied into the result.", 0, 20, 0.5, unit="px"),
        Param("retro_sigma", "Retrospective blur", "float", 40.0,
              "Gaussian sigma used to estimate illumination in retrospective mode (much larger than a cell).",
              5, 200, 5, unit="px"),
    ],
    references=["Model M.A. & Burkhardt J.K. (2001) A standard for calibration and shading correction of a "
                "fluorescence microscope. Cytometry 44:309-316.",
                "Peng T. et al. (2017) A BaSiC tool for background and shading correction of optical microscopy "
                "images. Nature Communications 8:14836."],
    tags=["shading", "vignetting", "illumination"],
))
