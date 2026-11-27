"""Segmentation and measurement against ground truth."""
import numpy as np
import pytest

from fluorkit import synth_cells
from fluorkit.core_seg import dice, match_objects, segment_nuclei, threshold
from fluorkit.tools.measure import local_background, measure_objects, puncta_per_cell, two_class_split


def test_nuclei_segmentation_scores():
    d = synth_cells.nuclei()
    lab = segment_nuclei(d["image"], "otsu")
    assert dice(lab, d["labels"]) > 0.85
    assert match_objects(lab, d["labels"])["f1"] > 0.85


def test_watershed_splits_touching_nuclei():
    d = synth_cells.nuclei()
    split = match_objects(segment_nuclei(d["image"], "li"), d["labels"])["f1"]
    merged = match_objects(segment_nuclei(d["image"], "li", split=False), d["labels"])["f1"]
    assert split > merged


def test_empty_image_gives_no_objects():
    assert segment_nuclei(np.zeros((50, 50))).max() == 0
    with pytest.raises(ValueError):
        threshold(np.ones((5, 5)), "magic")


def test_dna_content_split():
    d = synth_cells.nuclei()
    lab = segment_nuclei(d["image"], "otsu")
    rows = measure_objects(lab, d["image"], local_background(d["image"], lab))
    integ = rows[:, 5]
    cut = two_class_split(integ)
    hi = integ > cut
    # match each object to the truth by its centroid
    tl = d["labels"][rows[:, 2].astype(int), rows[:, 1].astype(int)]
    ok = tl > 0
    truth = d["content"][tl[ok] - 1] > 3
    assert (hi[ok] == truth).mean() > 0.9


def test_puncta_per_cell_counts():
    d = synth_cells.puncta_cells()
    lab, cells, xy, owner, counts = puncta_per_cell(d["channels"][0], d["channels"][1])
    assert lab.max() == d["labels"].max()
    assert abs(len(xy) - len(d["spots_xy"])) <= 0.1 * len(d["spots_xy"])
    tl = d["labels"]
    best = [np.bincount(tl[lab == i], minlength=tl.max() + 1)[1:].argmax() for i in range(1, lab.max() + 1)]
    mae = np.abs(counts - d["counts"][best]).mean()
    assert mae < 1.0
