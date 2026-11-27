"""Preprocessing tools against synthetic ground truth: background, flat-field, bleaching, drift."""
import numpy as np
import pytest

from fluorkit import synth_cells, synth_dynamics
from fluorkit.tools.background import estimate_background, flatfield_correct, object_cv
from fluorkit.tools.timeseries import apply_drift, bleach_correct, estimate_drift


def test_background_methods_track_true_background():
    d = synth_cells.uneven_background()
    for method in ("rolling_ball", "tophat", "gaussian"):
        bg = estimate_background(d["image"], method, 20, 2.0)
        rmse = np.sqrt(((bg - d["background"]) ** 2).mean())
        assert rmse < 5, (method, rmse)  # background spans ~100 counts


def test_background_bad_method():
    with pytest.raises(ValueError):
        estimate_background(np.zeros((10, 10)), "nope")


def test_flatfield_removes_shading():
    d = synth_cells.flatfield()
    corr, illum = flatfield_correct(d["raw"], d["flat"], d["dark"])
    raw_cv = object_cv(d["raw"] - d["dark"], d["labels"])
    cv = object_cv(corr, d["labels"])
    assert raw_cv > 0.08 and cv < 0.03
    ti = d["illumination"] / d["illumination"].mean()
    assert np.sqrt(((illum - ti) ** 2).mean()) < 0.02


def test_bleach_exponential_recovers_constant_signal():
    d = synth_dynamics.bleaching()
    corr, info = bleach_correct(d["stack"], "exponential", offset=100.0)
    assert abs(info["t_half"] - d["tau"] * np.log(2)) / (d["tau"] * np.log(2)) < 0.1
    true_mean = d["clean"].reshape(len(corr), -1).mean(1)
    cm = info["corrected_mean"]
    rel = cm / true_mean * true_mean[0] / cm[0] - 1
    assert np.sqrt((rel ** 2).mean()) < 0.04
    assert np.corrcoef(cm, d["wobble"])[0, 1] > 0.9


def test_bleach_ratio_erases_real_change():
    d = synth_dynamics.bleaching()
    _, info = bleach_correct(d["stack"], "ratio", offset=100.0)
    assert abs(np.corrcoef(info["corrected_mean"], d["wobble"])[0, 1]) < 0.3


def test_drift_subpixel_accuracy():
    d = synth_dynamics.drift()
    est = estimate_drift(d["stack"], "first", 10)
    err = np.hypot(*(est - d["shifts"]).T)
    assert np.sqrt((err ** 2).mean()) < 0.5
    fixed = apply_drift(d["stack"], est)
    assert fixed.shape == d["stack"].shape


def test_drift_zero_for_static_stack():
    img = synth_cells.nuclei()["image"]
    est = estimate_drift(np.stack([img, img, img]))
    assert np.abs(est).max() < 1e-6
