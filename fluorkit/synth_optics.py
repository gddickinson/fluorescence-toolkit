"""Synthetic optics and spectroscopy data with ground truth: PSF-blurred test objects (deconvolution), low-light
images (denoising), spectral (lambda) stacks of overlapping fluorophores (unmixing), three-cube FRET images with
single-label controls, and TCSPC FLIM decays of two-lifetime mixtures."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from scipy.special import j1

from .synth import camera, ellipse_labels, gaussian_spots, rng


def psf(model="airy", na=1.0, wavelength_nm=600.0, px_nm=50.0, size=None) -> np.ndarray:
    """2-D in-focus PSF normalised to sum 1. airy: [2 J1(v) / v]^2 with v = 2 pi NA r / lambda (3x oversampled);
    gaussian: sigma = 0.21 lambda / NA (the best Gaussian fit to the Airy core; Zhang et al. 2007)."""
    sigma_px = 0.21 * wavelength_nm / na / px_nm
    size = size or int(2 * np.ceil(5 * sigma_px) + 1)
    c = (size - 1) / 2
    if model == "gaussian":
        yy, xx = np.mgrid[:size, :size]
        p = np.exp(-((xx - c) ** 2 + (yy - c) ** 2) / (2 * sigma_px ** 2))
    elif model == "airy":
        o = 3
        g = (np.arange(size * o) - (size * o - 1) / 2) / o
        r = np.hypot(*np.meshgrid(g, g)) * px_nm
        v = 2 * np.pi * na * r / wavelength_nm
        with np.errstate(invalid="ignore", divide="ignore"):
            a = np.where(v == 0, 1.0, (2 * j1(v) / np.where(v == 0, 1, v)) ** 2)
        p = a.reshape(size, o, size, o).mean((1, 3))
    else:
        raise ValueError("psf model must be airy or gaussian")
    return p / p.sum()


def fft_convolve(img, kernel):
    """Circular convolution of `img` with a small centred kernel via FFT (same size as img)."""
    k = np.zeros(img.shape)
    kh, kw = kernel.shape
    k[:kh, :kw] = kernel
    k = np.roll(k, (-(kh // 2), -(kw // 2)), (0, 1))
    return np.real(np.fft.ifft2(np.fft.fft2(img) * np.fft.fft2(k)))


def deconv_target(shape=(192, 192), seed=41, peak=300.0, bg=10.0, **psf_kw):
    """Beads, a close bead pair, filaments and a ring, blurred by the PSF, with Poisson noise.
    Returns {image, truth, psf, pair (x1, y1, x2, y2), bg}."""
    g = rng(seed)
    h, w = shape
    truth = np.zeros(shape)
    xy = g.uniform(15, np.array([w, h]) - 15, size=(25, 2))
    truth += gaussian_spots(shape, xy, 0.6, 1.0)
    pair = (60.0, 40.0, 66.0, 40.0)  # 6 px = 300 nm apart: below the ~360 nm widefield resolution here
    yy, xx = np.mgrid[:h, :w]
    for k in range(4):
        a, b = g.uniform(0, np.pi), g.uniform(-60, 60)
        d = np.abs((xx - w / 2) * np.sin(a) - (yy - h / 2) * np.cos(a) - b)
        truth += 0.35 * np.exp(-d ** 2 / (2 * 0.6 ** 2))
    rr = np.hypot(xx - 140, yy - 140)
    truth += 0.5 * np.exp(-(rr - 14) ** 2 / (2 * 0.8 ** 2))
    truth[np.hypot(xx - 63, yy - 40) < 14] = 0  # keep the test pair isolated
    xy = xy[np.hypot(xy[:, 0] - 63, xy[:, 1] - 40) >= 14]
    truth += gaussian_spots(shape, [pair[:2], pair[2:]], 0.6, 1.0)
    truth = truth / truth.max()
    p = psf(**psf_kw)
    blurred = fft_convolve(truth, p)
    blurred = blurred / blurred.max() * peak
    img = camera(blurred + bg, g, offset=0.0, read_noise=1.0)
    return {"image": img, "truth": truth * peak / (fft_convolve(truth, p).max()), "psf": p, "pair": pair, "bg": bg,
            "blurred": blurred, "beads": xy}


def lowlight(shape=(160, 160), seed=42, peak=12.0, bg=2.0):
    """A cell-like scene (cytoplasm, filaments, puncta) at very low photon counts (Poisson noise dominates).
    Returns {image, clean}."""
    g = rng(seed)
    lab = ellipse_labels(shape, 4, g, r_range=(28, 40), min_sep=1.0)
    clean = ndi.gaussian_filter((lab > 0) * 0.25, 2)
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    for _ in range(6):
        a, b = g.uniform(0, np.pi), g.uniform(-50, 50)
        d = np.abs((xx - shape[1] / 2) * np.sin(a) - (yy - shape[0] / 2) * np.cos(a) - b)
        clean += 0.45 * np.exp(-d ** 2 / (2 * 1.2 ** 2)) * (lab > 0)
    clean += gaussian_spots(shape, g.uniform(5, shape[0] - 5, size=(60, 2)), 1.3, 0.8)
    clean = clean / clean.max() * peak + bg
    return {"image": g.poisson(clean).astype(np.float32), "clean": clean}


def emission_spectrum(wl, peak, width=18.0, tail=40.0):
    """Skewed emission band: Gaussian blue edge, longer red tail (as real fluorophores have)."""
    wl = np.asarray(wl, float)
    return np.where(wl < peak, np.exp(-(wl - peak) ** 2 / (2 * width ** 2)), np.exp(-(wl - peak) ** 2 /
                                                                                   (2 * tail ** 2)))


FLUOROPHORES = {"GFP-like": 510.0, "YFP-like": 530.0, "RFP-like": 600.0}


def spectral(shape=(128, 128), seed=43, wl=None, photons=400.0):
    """Lambda stack of three overlapping fluorophores (GFP-, YFP- and RFP-like) in nuclei, filaments and puncta.
    Returns {stack (n_wl, H, W), wl, spectra (3, n_wl) unit-sum, abundance (3, H, W), names}."""
    g = rng(seed)
    wl = np.arange(490, 671, 15.0) if wl is None else np.asarray(wl, float)
    names = list(FLUOROPHORES)
    S = np.array([emission_spectrum(wl, FLUOROPHORES[n]) for n in names])
    S /= S.sum(1, keepdims=True)
    lab = ellipse_labels(shape, 8, g, r_range=(10, 15), min_sep=1.2)
    A0 = ndi.gaussian_filter((lab > 0) * 1.0, 1.0)
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    A1 = np.zeros(shape)
    for _ in range(5):
        a, b = g.uniform(0, np.pi), g.uniform(-50, 50)
        d = np.abs((xx - shape[1] / 2) * np.sin(a) - (yy - shape[0] / 2) * np.cos(a) - b)
        A1 += np.exp(-d ** 2 / (2 * 1.5 ** 2))
    A1 = np.clip(A1, 0, 1)
    A2 = np.clip(gaussian_spots(shape, g.uniform(4, shape[0] - 4, size=(70, 2)), 1.5, 1.0), 0, 1)
    A = np.stack([A0, A1, A2]) * photons
    mix = np.tensordot(S.T, A, axes=1)
    stack = np.stack([camera(m + 2, g, offset=0.0, read_noise=1.5) for m in mix])
    return {"stack": stack, "wl": wl, "spectra": S, "abundance": A, "names": names}
