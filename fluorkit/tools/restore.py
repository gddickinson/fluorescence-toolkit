"""Image restoration: Richardson-Lucy deconvolution with a model PSF (optionally TV-regularised) and self-supervised
(Noise2Self, J-invariant) denoiser calibration."""
from __future__ import annotations

import numpy as np
from skimage.restoration import denoise_nl_means, denoise_tv_chambolle
from scipy import ndimage as ndi

from .. import synth_optics
from ..core_restore import anscombe, calibrate, inverse_anscombe, richardson_lucy
from ..registry import Param, Tool, register
from ..results import Result

AREA = "Restoration and spectroscopy (advanced)"


def bead_fwhm(img, xy, bg=0.0, r=6):
    """Median FWHM (px) of isolated beads from intensity second moments in a (2r+1)^2 box."""
    out = []
    a = np.asarray(img, float) - bg
    for x, y in xy:
        xi, yi = int(round(x)), int(round(y))
        if yi - r < 0 or xi - r < 0 or yi + r >= a.shape[0] or xi + r >= a.shape[1]:
            continue
        box = np.clip(a[yi - r: yi + r + 1, xi - r: xi + r + 1], 0, None)
        box = np.clip(box - 0.1 * box.max(), 0, None)  # suppress neighbours' tails
        if box.sum() <= 0:
            continue
        yy, xx = np.mgrid[-r: r + 1, -r: r + 1]
        cx, cy = (box * xx).sum() / box.sum(), (box * yy).sum() / box.sum()
        var = (box * ((xx - cx) ** 2 + (yy - cy) ** 2)).sum() / box.sum() / 2
        out.append(2.3548 * np.sqrt(var))
    return float(np.median(out)) if out else float("nan")


def pair_dip(profile, i1, i2):
    """Contrast of the dip between two objects at profile indices i1 < i2: 1 - min(between) / mean(peak values),
    peaks taken as the maximum within 1 px of each position. 0 = seen as one blob; about 0.26 = Rayleigh criterion."""
    p = np.asarray(profile, float)
    a, b = p[max(i1 - 1, 0): i1 + 2].max(), p[max(i2 - 1, 0): i2 + 2].max()
    mid = p[i1 + 1: i2].min() if i2 - i1 > 1 else min(a, b)
    return float(max(1 - mid / max((a + b) / 2, 1e-12), 0.0))


def _dc_demo():
    return synth_optics.deconv_target(peak=50.0, na=1.0, wavelength_nm=600.0, px_nm=50.0)


def _dc_run(data, psf_model, na, wavelength_nm, px_nm, n_iter, tv, background):
    img = data["image"] if isinstance(data, dict) else np.asarray(data, float)
    p = synth_optics.psf(psf_model, na, wavelength_nm, px_nm)
    bg = float(np.percentile(ndi.gaussian_filter(img, 2), 5)) if background < 0 else background
    truth = data.get("truth") if isinstance(data, dict) else None
    u, _ = richardson_lucy(img, p, n_iter, bg, tv)
    errs = richardson_lucy(img, p, max(n_iter, 150), bg, tv, truth)[1] if truth is not None else []
    res = Result(title="Richardson-Lucy deconvolution")
    res.metric("Resolution limit (Abbe)", wavelength_nm / (2 * na), "nm", help="lambda / (2 NA): smallest resolvable "
                                                                              "period in a widefield image.")
    res.metric("Background used", bg, "counts", help="Constant added to the model (camera offset + background).")
    if isinstance(data, dict) and "beads" in data:
        f0, f1 = bead_fwhm(img, data["beads"], bg), bead_fwhm(u, data["beads"])
        res.metric("Bead FWHM raw", f0 * px_nm, "nm", help="Apparent size of sub-resolution beads in the raw image.")
        res.metric("Bead FWHM deconvolved", f1 * px_nm, "nm", help="Same beads after deconvolution: smaller = sharper.")
        x1, y1, x2, y2 = data["pair"]
        row = int(round(y1))
        xs = np.arange(int(x1) - 8, int(x2) + 9)
        rows = slice(row - 1, row + 2)  # 3-row average along the pair axis
        prof_raw, prof_dec = img[rows].mean(0)[xs] - bg, u[rows].mean(0)[xs]
        prof_true = truth[rows].mean(0)[xs]
        i1, i2 = int(round(x1)) - xs[0], int(round(x2)) - xs[0]
        prof_blur = data["blurred"][rows].mean(0)[xs]
        res.metric("Bead-pair dip, blurred", pair_dip(prof_blur, i1, i2), "",
                   help="Dip between two beads 300 nm apart in the noise-free blurred image (0 = seen as one blob; "
                        "~0.26 = Rayleigh criterion). On the noisy raw image the dip is dominated by noise.")
        res.metric("Bead-pair dip deconvolved", pair_dip(prof_dec, i1, i2), "", help="Same after deconvolution.")
        res.plot("Profile through a bead pair 300 nm apart", [
            {"name": "raw - background", "x": (xs - xs[0]) * px_nm, "y": prof_raw, "kind": "line", "color": "#888888"},
            {"name": "blurred, no noise", "x": (xs - xs[0]) * px_nm, "y": prof_blur, "kind": "line",
             "color": "#4f9dff"},
            {"name": "deconvolved", "x": (xs - xs[0]) * px_nm, "y": prof_dec, "kind": "line", "color": "#3dff8f"},
            {"name": "truth", "x": (xs - xs[0]) * px_nm, "y": prof_true, "kind": "line", "color": "#ff3fa4"}],
            "position (nm)", "intensity",
            caption="Deconvolution reassigns blurred light to its source and a dip opens between the two beads. The "
                    "truth (pink) is the infinitely sharp object, which no finite-photon method fully recovers.")
    if len(errs):
        res.metric("Error vs truth", float(errs[n_iter - 1]), "", help="Relative RMS error of the estimate after "
                                                                      "the chosen number of iterations.")
        res.metric("Best iteration (demo)", int(np.argmin(errs)) + 1, "",
                   help="Iteration with the lowest error against the truth (up to 150 tried).")
        res.plot("Error vs iteration", [
            {"name": "relative RMS error", "x": np.arange(1, len(errs) + 1), "y": errs, "kind": "line",
             "color": "#4f9dff"},
            {"name": "chosen", "x": [n_iter], "y": [errs[n_iter - 1]], "kind": "scatter", "color": "#ff3fa4"}],
            "iteration", "relative error vs truth",
            caption="The error falls quickly, then flattens; with noisier data it bottoms out and rises again as "
                    "noise is amplified (semi-convergence), so dimmer images need fewer iterations.")
    res.image("Raw (blurred, noisy)", img, f"{psf_model} PSF, NA {na:g}, {wavelength_nm:g} nm, {px_nm:g} nm pixels.",
              cmap="fire")
    res.image("Deconvolved", u, f"{n_iter} iterations, TV weight {tv:g}.", cmap="fire")
    res.image("Model PSF", p, "The point-spread function used (must match the microscope).", cmap="magma")
    return res


register(Tool(
    id="deconv", title="Deconvolution (Richardson-Lucy, TV option)", area=AREA, level="advanced",
    summary="Sharpen widefield/confocal images with Richardson-Lucy deconvolution and a model PSF (optional TV).",
    help="""**What it does.** Reverses the blur of the microscope (the point-spread function, PSF) to restore contrast
and resolve finer detail, assuming Poisson (photon) noise.

**When to use it.** Widefield images of small structures (puncta, filaments, organelles), before colocalisation or
spot analysis, to improve contrast of confocal data. Always on raw, unprocessed, linear data.

**How it works.** The image is modelled as `y ~ Poisson(H u + b)` with H the convolution by the PSF and b the
background. Richardson-Lucy (Richardson 1972; Lucy 1974) is the maximum-likelihood iteration
`u <- u * H^T( y / (H u + b) )`, which keeps u non-negative and conserves flux. TV regularisation (Dey et al. 2006)
divides the update by `1 - lambda div(grad u / |grad u|)`, favouring piecewise-smooth solutions. The PSF is the 2-D
Airy pattern `[2 J1(v)/v]^2, v = 2 pi NA r / lambda`, or its Gaussian approximation (sigma = 0.21 lambda / NA).

**Pitfalls.** A wrong PSF (NA, wavelength, pixel size, aberrations) gives ringing or under-correction; a measured
bead PSF is best. Too many iterations amplify noise into speckles (see the error curve). This is 2-D: thick-sample
out-of-focus light needs a 3-D PSF and stack. Intensities after deconvolution are still quantitative in total but
not per pixel.

**On the demo data.** Beads, filaments, a ring and a bead pair 300 nm apart blurred by an Airy PSF (NA 1.0, 600 nm,
50 nm pixels) with Poisson noise (about 50 photons at the brightest point); the truth is known. The dip between the
two beads depends strongly on the noise: over 30 noise draws it ranged 0.16-0.51 (10-90 %, median 0.39, lowest 0.06),
so one image at this light level may show little dip (at 150 photons: 0.41-0.57). On this sparse,
bead-dominated scene TV regularisation lowers the noise but does not lower the error against the truth: it helps
most on extended, piecewise-smooth structures.""",
    input_kind="image", run=_dc_run, demo=_dc_demo,
    input_help="A single-channel raw image (TIFF), not background-subtracted or rescaled. Set the optics below.",
    params=[
        Param("psf_model", "PSF model", "choice", "airy", "airy (diffraction-limited in-focus PSF) or gaussian.",
              choices=["airy", "gaussian"]),
        Param("na", "Numerical aperture", "float", 1.0, "Objective NA (e.g. 1.4 oil, 1.2 water, 0.75 air).",
              0.1, 1.7, 0.05),
        Param("wavelength_nm", "Emission wavelength", "float", 600.0, "Peak emission wavelength.", 300, 1000, 5,
              unit="nm"),
        Param("px_nm", "Pixel size", "float", 50.0, "Pixel size in the sample plane.", 5, 1000, 1, unit="nm"),
        Param("n_iter", "Iterations", "int", 50, "More = sharper but noisier; 10-50 is typical.", 1, 300, 1),
        Param("tv", "TV regularisation", "float", 0.0, "Total-variation weight (0 = plain RL; 0.002-0.02 typical).",
              0, 0.1, 0.001),
        Param("background", "Background", "float", -1.0,
              "Constant background + offset; -1 = 5th percentile of the lightly smoothed image.",
              -1, 65535, 1, unit="counts"),
    ],
    references=["Richardson W.H. (1972) Bayesian-based iterative method of image restoration. J. Opt. Soc. Am. "
                "62:55-59.",
                "Lucy L.B. (1974) An iterative technique for the rectification of observed distributions. "
                "Astronomical Journal 79:745-754.",
                "Dey N. et al. (2006) Richardson-Lucy algorithm with total variation regularization for 3D confocal "
                "microscope deconvolution. Microscopy Research and Technique 69:260-266.",
                "Zhang B., Zerubia J. & Olivo-Marin J.-C. (2007) Gaussian approximations of fluorescence microscope "
                "point-spread function models. Applied Optics 46:1819-1829."],
    tags=["deconvolution", "PSF", "Richardson-Lucy", "total variation"],
))

DENOISERS = {
    "tv": (lambda w: (lambda x: denoise_tv_chambolle(x, weight=w)), np.geomspace(0.1, 3.0, 9), "TV weight"),
    "nl_means": (lambda h: (lambda x: denoise_nl_means(x, h=h, patch_size=5, patch_distance=5, fast_mode=True)),
                 np.geomspace(0.2, 2.0, 9), "non-local means h"),
    "gaussian": (lambda s: (lambda x: ndi.gaussian_filter(x, s)), np.geomspace(0.3, 4.0, 9), "Gaussian sigma (px)"),
}


def _dn_demo():
    return synth_optics.lowlight()


def _psnr(a, ref):
    return float(10 * np.log10(ref.max() ** 2 / max(np.mean((a - ref) ** 2), 1e-12)))


def _dn_run(data, method, use_anscombe, stride):
    img = data["image"] if isinstance(data, dict) else np.asarray(data, float)
    clean = data.get("clean") if isinstance(data, dict) else None
    fwd, inv = (anscombe, inverse_anscombe) if use_anscombe else ((lambda x: np.asarray(x, float)), (lambda x: x))
    work = fwd(img)
    make, grid, pname = DENOISERS[method]
    # grids are in units of the noise SD (1 after Anscombe); Gaussian sigma is in pixels and never rescaled
    noise = float(1.4826 * np.median(np.abs(np.diff(work, axis=1))) / np.sqrt(2))
    scale = 1.0 if use_anscombe or method == "gaussian" else max(noise, 1e-6)
    values = list(grid * scale)
    losses, _, best = calibrate(work, make, values, stride)
    out = inv(make(best)(work))
    res = Result(title="Self-supervised denoising (Noise2Self calibration)")
    res.metric(f"Chosen {pname}", best, help="Parameter that minimises the self-supervised J-invariant loss.")
    if clean is not None:
        true = [float(np.mean((inv(make(v)(work)) - clean) ** 2)) for v in values]
        oracle = values[int(np.argmin(true))]
        res.metric(f"Oracle {pname}", oracle, help="Parameter with the lowest true error (needs the clean image; "
                                                   "demo only).")
        res.metric("PSNR noisy", _psnr(img, clean), "dB", help="Peak signal-to-noise ratio of the raw image vs truth.")
        res.metric("PSNR denoised", _psnr(out, clean), "dB", help="Same after denoising with the chosen parameter.")
        res.metric("PSNR at oracle", _psnr(inv(make(oracle)(work)), clean), "dB",
                   help="Best achievable with this denoiser family; close to 'PSNR denoised' = good calibration.")
        tn = np.array(true)
        res.plot("Self-supervised loss vs true error", [
            {"name": "J-invariant loss (no clean data)", "x": values, "y": (losses - losses.min()) /
             max(np.ptp(losses), 1e-12), "kind": "line", "color": "#3dff8f"},
            {"name": "true MSE (demo only)", "x": values, "y": (tn - tn.min()) / max(np.ptp(tn), 1e-12),
             "kind": "line", "color": "#ff3fa4"}], pname, "normalised (0 = minimum)", logx=True,
            caption="Both curves bottom out at about the same parameter: the noisy image alone suffices to tune "
                    "the denoiser.")
    else:
        res.plot("Self-supervised loss", [{"name": "J-invariant loss", "x": values, "y": losses, "kind": "line",
                                           "color": "#3dff8f"}], pname, "loss", logx=True)
    vmax = float(np.percentile(clean if clean is not None else out, 99.5))
    res.image("Noisy (raw counts)", img, "Low-light image: a few photons per pixel.", cmap="fire", vmin=0, vmax=vmax)
    res.image("Denoised", out, f"{method}, calibrated without clean data.", cmap="fire", vmin=0, vmax=vmax)
    if clean is not None:
        res.image("Clean (truth)", clean, "Noise-free image (demo only).", cmap="fire", vmin=0, vmax=vmax)
    return res


register(Tool(
    id="denoise", title="Self-supervised denoising (Noise2Self)", area=AREA, level="advanced",
    summary="Tune a denoiser on the noisy image itself with the J-invariant (Noise2Self) loss; no clean data needed.",
    help="""**What it does.** Chooses the strength of a classical denoiser (total variation, non-local means or
Gaussian) using
only the noisy image, then applies it. Low-light live imaging, fast acquisitions and gentle illumination all give
noisy images; the right denoising strength is usually guessed by eye. Here it is set objectively.

**When to use it.** Before segmentation or display of photon-limited images; to reduce light dose (image dimmer,
denoise afterwards). The same self-supervised idea underlies Noise2Void / Noise2Self deep-learning denoisers.

**How it works.** A denoiser is J-invariant when each output pixel does not depend on its own input value: pixels on
an interleaved grid are replaced by their neighbours' mean before denoising, and only those pixels are kept. For
pixel-independent noise, `E||J(x) - x||^2 = E||J(x) - clean||^2 + noise variance`, so the parameter minimising
the self-supervised loss also minimises the true error (Batson & Royer 2019). Poisson counts are first
variance-stabilised with the Anscombe transform `2 sqrt(x + 3/8)` and back-transformed with the unbiased inverse
(Makitalo & Foi 2011).

**Pitfalls.** Requires noise independent between pixels: camera row noise, correlated noise after interpolation,
binning or compression break it. Denoising never adds information: do not quantify fine structures that only appear
after denoising. Deep-learning denoisers (Noise2Void, CARE) do better but need training and a GPU.

**On the demo data.** A cell-like scene at about 12 photons per pixel peak; the true MSE curve (from the clean image)
is drawn next to the self-supervised loss for comparison.""",
    input_kind="image", run=_dn_run, demo=_dn_demo,
    input_help="A single-channel noisy image (TIFF/PNG), ideally raw photon counts (offset removed) for Anscombe.",
    params=[
        Param("method", "Denoiser", "choice", "tv", "tv (total variation; edge-preserving), nl_means (non-local "
                                                    "means: averages similar patches) or gaussian (blur).",
              choices=list(DENOISERS)),
        Param("use_anscombe", "Anscombe transform", "bool", True,
              "Stabilise Poisson noise first (use for photon-count images with the camera offset removed)."),
        Param("stride", "Mask grid", "int", 3, "Spacing of the J-invariant masking grid (3 = 9 masked passes).",
              2, 6, 1),
    ],
    references=["Batson J. & Royer L. (2019) Noise2Self: blind denoising by self-supervision. Proc. 36th Int. Conf. "
                "Machine Learning (PMLR 97):524-533.",
                "Krull A., Buchholz T.-O. & Jug F. (2019) Noise2Void - learning denoising from single noisy images. "
                "Proc. IEEE/CVF CVPR, 2129-2137.",
                "Makitalo M. & Foi A. (2011) Optimal inversion of the Anscombe transformation in low-count Poisson "
                "image denoising. IEEE Trans. Image Processing 20:99-109.",
                "Rudin L.I., Osher S. & Fatemi E. (1992) Nonlinear total variation based noise removal algorithms. "
                "Physica D 60:259-268.",
                "Buades A., Coll B. & Morel J.-M. (2005) A non-local algorithm for image denoising. Proc. IEEE CVPR, "
                "2:60-65."],
    tags=["denoising", "Noise2Self", "self-supervised", "Anscombe"],
))
