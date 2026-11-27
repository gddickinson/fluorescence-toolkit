"""Colocalisation statistics on positive, negative and random synthetic pairs."""
import numpy as np

from fluorkit import synth_coloc
from fluorkit.core_coloc import block_scramble, costes_threshold, manders, orthogonal_fit, pearson
from fluorkit.tools.coloc import nn_coloc, prepare
from fluorkit.core_spots import detect_spots, refine_centroids


def _stats(scenario):
    d = synth_coloc.coloc_pair(scenario=scenario)
    a, b, mask = prepare(d["channels"])
    ct = costes_threshold(a, b, mask)
    return d, a, b, mask, ct


def test_partial_coloc_manders_close_to_truth():
    d, a, b, mask, ct = _stats("partial")
    assert ct["valid"]
    m1, m2 = manders(a, b, ct["t1"], ct["t2"], mask)
    assert abs(m1 - d["M1_true"]) < 0.1 and abs(m2 - d["M2_true"]) < 0.1
    assert pearson(a, b, mask) > 0.3


def test_anti_coloc_has_no_positive_correlation():
    d, a, b, mask, ct = _stats("anti")
    assert pearson(a, b, mask) < 0.05
    assert not ct["valid"]


def test_orthogonal_fit_recovers_slope():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 10, 2000)
    y = 2 * x + 1
    s, i = orthogonal_fit(x + rng.normal(0, 0.1, x.size), y + rng.normal(0, 0.1, x.size))
    assert abs(s - 2) < 0.05 and abs(i - 1) < 0.2


def test_block_scramble_keeps_values():
    a = np.arange(36.0).reshape(6, 6)
    s = block_scramble(a, 3, np.random.default_rng(1))
    assert sorted(s.ravel()) == sorted(a.ravel())


def test_object_coloc_fraction_and_null():
    d = synth_coloc.coloc_pair()
    a, b, mask = prepare(d["channels"])
    xy1 = refine_centroids(a, detect_spots(a, 1.5, 6, mask))
    xy2 = refine_centroids(b, detect_spots(b, 1.5, 6, mask))
    nn = nn_coloc(xy1, xy2, a.shape, mask, 2.5, 20)
    assert abs(nn["frac"] - d["frac_true"]) < 0.1
    assert nn["frac_random"].mean() < 0.15


def test_object_coloc_empty_input():
    nn = nn_coloc(np.zeros((0, 2)), np.zeros((0, 2)), (10, 10))
    assert nn["frac"] == 0.0
