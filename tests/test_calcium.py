"""Calcium imaging: ROIs and dF/F from a movie, event detection, spike inference."""
import numpy as np
import pytest

from fluorkit import registry, synth_calcium
from fluorkit.core_calcium import baseline, correlation_image, dff, extract_traces
from fluorkit.core_events import detect_events, kinetics, match_times
from fluorkit.core_oasis import deconvolve, oasis_ar1
from fluorkit.tools.ca_events import analyse_traces


def _metric(res, label):
    return next(m["value"] for m in res.metrics if m["label"] == label)


def test_correlation_image_separates_active_cells():
    d = synth_calcium.movie()
    c = correlation_image(d["stack"])
    lab = d["labels"]
    act = [c[lab == i + 1].mean() for i in range(lab.max()) if d["active"][i]]
    silent = [c[lab == i + 1].mean() for i in range(lab.max()) if not d["active"][i]]
    assert min(act) > 0.2 and max(silent) < 0.05


def test_ca_traces_finds_cells_and_matches_truth():
    res = registry.get("ca_traces").execute()
    found, total = _metric(res, "Active cells found").split(" / ")
    assert int(found) >= int(total) - 1
    assert _metric(res, "dF/F vs truth (r)") > 0.95
    assert _metric(res, "dF/F vs truth (r)") > _metric(res, "Same without neuropil correction")


def test_dff_of_known_trace():
    F = np.array([[100.0] * 50 + [150.0] * 5 + [100.0] * 50])
    D = dff(F, baseline(F, 10.0, "median"))
    assert abs(D.max() - 0.5) < 1e-9 and abs(np.median(D)) < 1e-9
    with pytest.raises(ValueError):
        baseline(F, 10.0, "nope")


def test_extract_traces_shape():
    d = synth_calcium.movie(T=40)
    F, Np = extract_traces(d["stack"], d["labels"], 100.0, 0.7)
    assert F.shape == (d["labels"].max(), 40) and Np.shape == F.shape


def test_event_detection_scores():
    d = synth_calcium.traces()
    D, onsets, events, smooth, fs = analyse_traces(d["t"], d["F"])
    tp = fp = fn = 0
    errs = []
    for i in range(len(D)):
        a, b, c, e = match_times([ev["onset_s"] for ev in events[i]], d["events"][i], 0.5)
        tp, fp, fn, errs = tp + a, fp + b, fn + c, errs + list(e)
    assert tp / (tp + fp) > 0.9 and tp / (tp + fn) > 0.75
    assert np.median(np.abs(errs)) < 0.1


def test_derivative_beats_threshold_on_bursts():
    d = synth_calcium.traces()

    def recall(method):
        _, _, events, _, _ = analyse_traces(d["t"], d["F"], method=method)
        hits = sum(match_times([e["onset_s"] for e in events[i]], d["events"][i], 0.5)[0] for i in range(len(events)))
        return hits / sum(len(e) for e in d["events"])
    assert recall("derivative") > recall("threshold")


def test_single_event_kinetics():
    fs = 20.0
    t = np.arange(400) / fs
    x = 1.0 * synth_calcium.transient(t - 5.0, tau_r=0.05, tau_d=0.8)
    x = x + np.random.default_rng(0).normal(0, 0.01, t.size)
    on, xs, level, _ = detect_events(x, fs)
    assert len(on) == 1
    ev = kinetics(x, xs, on, fs, level)[0]
    assert abs(ev["onset_s"] - 5.0) < 0.1
    assert abs(ev["amplitude"] - 1.0) < 0.15
    assert abs(ev["decay_tau_s"] - 0.8) / 0.8 < 0.15


def test_false_event_rate_on_pure_noise():
    counts = {"derivative": 0, "threshold": 0}
    for seed in range(10):  # 10 x 100 s of noise at 10 Hz
        x = np.random.default_rng(seed).normal(0, 0.01, 1000)
        for m in counts:
            counts[m] += len(detect_events(x, 10.0, m)[0])
    assert counts["derivative"] <= 1 and counts["threshold"] <= 10


def test_oasis_exact_on_noise_free_trace():
    g = 0.9
    s = np.zeros(200)
    s[[20, 80, 81, 150]] = [1.0, 0.5, 0.7, 2.0]
    c = np.zeros(200)
    for k in range(200):
        c[k] = (g * c[k - 1] if k else 0) + s[k]
    c_hat, s_hat = oasis_ar1(c, g)
    assert np.allclose(c_hat, c, atol=1e-9) and np.allclose(s_hat, s, atol=1e-9)


def test_spike_inference_correlation():
    d = synth_calcium.spike_traces()
    from scipy.ndimage import gaussian_filter1d as g1
    for i in range(len(d["F"])):
        out = deconvolve(d["F"][i], d["fs"], 0.5, 2.0)
        r = np.corrcoef(g1(out["s"], 1.5), g1(d["spikes"][i], 1.5))[0, 1]
        assert r > 0.9
