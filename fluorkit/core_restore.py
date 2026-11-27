"""Image restoration maths: Richardson-Lucy deconvolution (with optional total-variation regularisation), the
Anscombe variance-stabilising transform, and Noise2Self-style J-invariant calibration of a denoiser."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi


def otf(psf: np.ndarray, shape) -> np.ndarray:
    """Optical transfer function: FFT of the PSF zero-padded to `shape` and centred at the origin."""
    k = np.zeros(shape)
    kh, kw = psf.shape
    k[:kh, :kw] = psf / psf.sum()
    k = np.roll(k, (-(kh // 2), -(kw // 2)), (0, 1))
    return np.fft.fft2(k)


def _conv(a, H):
    return np.real(np.fft.ifft2(np.fft.fft2(a) * H))


def _tv_div(u, eps=1e-3):
    """div(grad u / |grad u|): the (negative) gradient of the total variation."""
    ux = np.roll(u, -1, 1) - u
    uy = np.roll(u, -1, 0) - u
    n = np.sqrt(ux ** 2 + uy ** 2 + eps ** 2)
    px, py = ux / n, uy / n
    return (px - np.roll(px, 1, 1)) + (py - np.roll(py, 1, 0))


def richardson_lucy(y, psf, n_iter=30, bg=0.0, tv=0.0, truth=None):
    """Richardson-Lucy deconvolution for Poisson noise: u <- u * H^T( y / (H u + bg) ). With `tv` > 0, the update is
    divided by (1 - tv * div(grad u / |grad u|)) (Dey et al. 2006), which suppresses noise amplification.
    Returns (estimate, errors per iteration vs `truth` (relative RMS) or empty)."""
    y = np.clip(np.asarray(y, float), 0, None)
    H = otf(psf, y.shape)
    Hc = np.conj(H)
    u = np.full(y.shape, max(float(np.mean(y - bg)), 1e-6))
    errs = []
    for _ in range(int(n_iter)):
        est = _conv(u, H) + bg
        corr = _conv(y / np.maximum(est, 1e-9), Hc)
        if tv > 0:
            den = 1 - tv * _tv_div(u / max(u.max(), 1e-12))
            u = u * corr / np.maximum(den, 0.1)
        else:
            u = u * corr
        u = np.clip(u, 0, None)
        if truth is not None:
            errs.append(float(np.sqrt(((u - truth) ** 2).mean()) / np.sqrt((truth ** 2).mean())))
    return u, np.array(errs)


def anscombe(x):
    """Variance-stabilising transform for Poisson counts: 2 sqrt(x + 3/8) has noise SD ~1 whatever the mean."""
    return 2.0 * np.sqrt(np.clip(np.asarray(x, float), 0, None) + 3.0 / 8.0)


def inverse_anscombe(y):
    """Closed-form approximation of the exact unbiased inverse (Makitalo & Foi 2011); the plain algebraic inverse
    (y/2)^2 - 3/8 is biased at low counts."""
    y = np.maximum(np.asarray(y, float), 0.8)
    s = np.sqrt(1.5)
    return 0.25 * y ** 2 + 0.25 * s / y - 1.375 / y ** 2 + 0.625 * s / y ** 3 - 0.125


def j_invariant(img, denoise, stride=3):
    """J-invariant version of a denoiser (Batson & Royer 2019): the image is split into stride x stride interleaved
    pixel grids; for each grid, its pixels are replaced by the mean of their 4 neighbours, the result is denoised,
    and only those pixels are kept. Each output pixel therefore never sees its own noisy value."""
    img = np.asarray(img, float)
    interp = ndi.convolve(img, np.array([[0, 0.25, 0], [0.25, 0, 0.25], [0, 0.25, 0]]), mode="reflect")
    out = np.zeros_like(img)
    for i in range(stride):
        for j in range(stride):
            m = np.zeros(img.shape, bool)
            m[i::stride, j::stride] = True
            out[m] = denoise(np.where(m, interp, img))[m]
    return out


def calibrate(img, make_denoiser, values, stride=3, clean=None):
    """Self-supervised loss mean((J(f_p)(x) - x)^2) for each parameter value p. Because noise is independent per
    pixel, this loss equals the true MSE plus a constant (the noise variance), so its minimum picks the parameter
    that best removes noise, without clean data. Returns (losses, true MSEs vs `clean` or None, best value)."""
    losses, true = [], []
    for v in values:
        f = make_denoiser(v)
        losses.append(float(np.mean((j_invariant(img, f, stride) - img) ** 2)))
        if clean is not None:
            true.append(float(np.mean((f(img) - clean) ** 2)))
    best = values[int(np.argmin(losses))]
    return np.array(losses), (np.array(true) if clean is not None else None), best
