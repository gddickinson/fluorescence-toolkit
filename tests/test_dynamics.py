"""FRAP and kymograph tools against simulated kinetics."""
import numpy as np
import pandas as pd
import pytest

from fluorkit import registry, synth_dynamics
from fluorkit.core_frap import fit_recovery, fit_soumpasis, normalise, soumpasis
from fluorkit.tools.kymograph import kymograph, tensor_velocity


def _metric(res, label):
    return next(m["value"] for m in res.metrics if m["label"] == label)


def test_frap_single_exponential_recovered():
    d = synth_dynamics.frap_table()
    y, k = normalise(d["frap"], d["ref"], d["bg"])
    fit = fit_recovery(d["time"][k:] - d["time"][k], y[k:], "single")
    assert abs(fit["mobile"] - d["mobile"]) < 0.05
    assert abs(fit["t_half"] - d["t_half"]) / d["t_half"] < 0.15


def test_frap_double_selected_for_two_phases():
    d = synth_dynamics.frap_table(double=True, post=240)
    y, k = normalise(d["frap"], d["ref"], d["bg"])
    fit = fit_recovery(d["time"][k:] - d["time"][k], y[k:], "auto")
    assert fit["model"] == "double"


def test_frap_tool_runs_on_table():
    d = synth_dynamics.frap_table()
    df = pd.DataFrame({"time": d["time"], "frap": d["frap"], "ref": d["ref"], "bg": d["bg"]})
    res = registry.get("frap").execute(df, {})
    assert abs(_metric(res, "Mobile fraction") - 0.7) < 0.05
    with pytest.raises(ValueError):
        registry.get("frap").execute(pd.DataFrame({"x": [1, 2]}), {})


def test_soumpasis_limits():
    assert soumpasis(np.array([1e-6]), 1.0)[0] < 0.01
    assert soumpasis(np.array([1e6]), 1.0)[0] > 0.99


def test_soumpasis_recovers_diffusion_coefficient():
    d = synth_dynamics.frap_diffusion(D=0.5)
    res = registry.get("frap_diffusion").execute(d, {})
    assert abs(_metric(res, "Diffusion coefficient D") - 0.5) / 0.5 < 0.12
    s = d["stack"].astype(float)
    pre = d["pre"]
    yy, xx = np.mgrid[: s.shape[1], : s.shape[2]]
    roi = np.hypot(xx - d["center"][0], yy - d["center"][1]) <= d["radius_px"]
    y, k = normalise(s[:, roi].mean(1), None, np.full(len(s), 100.0), pre)
    t = (np.arange(len(s)) - k) * d["dt"]
    sf = fit_soumpasis(t[k:], y[k:])
    D = (d["w_um"]) ** 2 / (4 * sf["tau_d"])
    assert abs(D - 0.5) / 0.5 < 0.1


def test_kymograph_velocities():
    d = synth_dynamics.kymo_movie()
    ky = kymograph(d["stack"], *d["line"], width=3)
    assert ky.shape[0] == len(d["stack"])
    res = registry.get("kymograph").execute(d, {})
    assert _metric(res, "Per-particle speed error") < 0.02  # um/s, speeds are 0.05-0.12 um/s
    assert _metric(res, "Stationary share") > 0.1


def test_tensor_velocity_of_synthetic_line():
    t, x = np.mgrid[:40, :80]
    ky = np.exp(-((x - 10 - 0.8 * t) ** 2) / 4.0)
    v, coh = tensor_velocity(ky)
    sel = ky > 0.5
    assert abs(np.median(v[sel]) - 0.8) < 0.05
