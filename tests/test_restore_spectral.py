"""Deconvolution, denoising, spectral unmixing, FRET and FLIM against ground truth."""
import numpy as np
import pytest

from fluorkit import registry, synth_fret_flim, synth_optics
from fluorkit.core_restore import anscombe, calibrate, inverse_anscombe, j_invariant, richardson_lucy
from fluorkit.core_spectral import (fraction_on_line, lifetime_phasor, phasor, phasor_tau, two_component_line,
                                    unmix_nnls)


def _metric(res, label):
    return next(m["value"] for m in res.metrics if m["label"] == label)


def test_psf_normalised_and_symmetric():
    for model in ("airy", "gaussian"):
        p = synth_optics.psf(model)
        assert abs(p.sum() - 1) < 1e-9 and np.allclose(p, p.T)
    with pytest.raises(ValueError):
        synth_optics.psf("donut")


def test_richardson_lucy_sharpens_and_lowers_error():
    d = synth_optics.deconv_target(peak=150.0)
    u, errs = richardson_lucy(d["image"], d["psf"], 50, d["bg"], 0.0, d["truth"])
    raw_err = np.sqrt(((d["image"] - d["bg"] - d["truth"]) ** 2).mean()) / np.sqrt((d["truth"] ** 2).mean())
    assert errs[-1] < 0.8 * raw_err
    assert abs(u.sum() - (d["image"] - d["bg"]).sum()) / u.sum() < 0.05  # flux conserved
    # At ~50 photons one noise draw can show almost no dip (0.06 at worst over 30 draws), and which draw a machine gets
    # can depend on its CPU (last-bit differences change the Poisson sampler's path). So judge the median of 5 draws.
    tool = registry.get("deconv")
    dips, blurred, ratio = [], [], []
    for seed in range(41, 46):
        d = synth_optics.deconv_target(seed=seed, peak=50.0, na=1.0, wavelength_nm=600.0, px_nm=50.0)
        res = tool.run(d, **tool.resolve())
        dips.append(_metric(res, "Bead-pair dip deconvolved"))
        blurred.append(_metric(res, "Bead-pair dip, blurred"))
        ratio.append(_metric(res, "Bead FWHM deconvolved") / _metric(res, "Bead FWHM raw"))
    assert np.median(ratio) < 0.75  # measured 0.63
    assert np.median(dips) > np.median(blurred) + 0.15  # measured 0.35 vs 0.01


def test_anscombe_roundtrip_and_variance():
    rng = np.random.default_rng(0)
    x = rng.poisson(20, 100000)
    assert abs(anscombe(x).std() - 1) < 0.05
    assert abs(inverse_anscombe(anscombe(np.full(10, 20.0))).mean() - 20) < 0.5


def test_j_invariant_ignores_own_pixel():
    img = np.random.default_rng(1).normal(size=(30, 30))
    out = j_invariant(img, lambda x: x, stride=3)  # identity denoiser -> neighbour interpolation
    assert not np.allclose(out, img)


def test_noise2self_calibration_matches_oracle():
    res = registry.get("denoise").execute()
    assert _metric(res, "PSNR denoised") > _metric(res, "PSNR noisy") + 6
    assert _metric(res, "PSNR at oracle") - _metric(res, "PSNR denoised") < 0.5


def test_calibrate_returns_grid_member():
    img = np.random.default_rng(2).normal(size=(40, 40))
    from scipy.ndimage import gaussian_filter
    losses, _, best = calibrate(img, lambda s: (lambda x: gaussian_filter(x, s)), [0.5, 1.0, 2.0])
    assert best in (0.5, 1.0, 2.0) and len(losses) == 3


def test_unmixing_recovers_abundances():
    d = synth_optics.spectral()
    A = unmix_nnls(d["stack"] - 2.0, d["spectra"])
    for k in range(3):
        assert np.corrcoef(A[k].ravel(), d["abundance"][k].ravel())[0, 1] > 0.95
    assert A.min() >= 0
    res = registry.get("unmix").execute(None, {"spectra_source": "nmf"})
    assert _metric(res, "Unmixed vs truth (mean r)") > 0.9
    with pytest.raises(ValueError):
        registry.get("unmix").execute(None, {"peaks": "abc"})


def test_fret_efficiency_per_cell():
    res = registry.get("fret").execute()
    assert _metric(res, "E error (MAE)") < 0.03
    assert abs(_metric(res, "Donor bleed-through d") - 0.45) < 0.03
    with pytest.raises(ValueError):
        registry.get("fret").execute({"channels": synth_fret_flim.fret()["channels"][:3]}, {})


def test_phasor_single_lifetime_on_semicircle():
    period = 12.5
    t = (np.arange(256) + 0.5) * period / 256
    tau = 2.0
    dec = np.exp(-t / tau) / (1 - np.exp(-period / tau))
    g, s, _ = phasor(dec[:, None, None], period)
    g0, s0 = lifetime_phasor(tau, period)
    assert abs(g[0, 0] - g0) < 0.01 and abs(s[0, 0] - s0) < 0.01
    assert abs(phasor_tau(g0, s0, period) - tau) < 1e-9


def test_flim_fractions_and_lifetimes():
    d = synth_fret_flim.flim()
    res = registry.get("flim").execute(d, {})
    assert abs(_metric(res, "Short lifetime") - 0.6) < 0.1
    assert abs(_metric(res, "Long lifetime") - 3.0) < 0.3
    assert _metric(res, "Fraction error (RMS)") < 0.08


def test_two_component_line_exact():
    p1, p2 = lifetime_phasor(0.5, 12.5), lifetime_phasor(4.0, 12.5)
    f = np.linspace(0, 1, 50)
    g, s = f * p1[0] + (1 - f) * p2[0], f * p1[1] + (1 - f) * p2[1]
    pl, ps = two_component_line(g, s)
    assert np.allclose(pl, p2, atol=1e-6) and np.allclose(ps, p1, atol=1e-6)
    assert np.allclose(fraction_on_line(g, s, ps, pl), f, atol=1e-6)
