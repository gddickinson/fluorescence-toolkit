"""Per-object measurements (area, intensity, shape; DNA content from integrated intensity) and puncta per cell."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage.measure import regionprops
from skimage.segmentation import expand_labels

from .. import synth_cells
from ..core_seg import iou_matrix, overlay_outlines, segment_nuclei
from ..core_spots import detect_spots, match
from ..registry import Param, Tool, register
from ..render import composite
from ..results import Result
from .segment import AREA, SEG_PARAMS

COLUMNS = ["label", "x", "y", "area_px", "mean", "integrated_bgsub", "max", "eccentricity", "solidity",
           "circularity"]


def local_background(img: np.ndarray, labels: np.ndarray, gap: int = 3) -> float:
    """Median of pixels away from every object (objects dilated by `gap` px): the background to subtract."""
    far = ~ndi.binary_dilation(labels > 0, iterations=gap)
    return float(np.median(img[far])) if far.any() else float(np.percentile(img, 1))


def measure_objects(labels: np.ndarray, img: np.ndarray, bg: float = 0.0) -> np.ndarray:
    """One row per object: label, centroid x/y, area, mean, background-subtracted integrated intensity, max,
    eccentricity, solidity, circularity 4 pi A / P^2 (1 = disc)."""
    rows = []
    for r in regionprops(labels, intensity_image=np.asarray(img, float)):
        per = r.perimeter or 1.0
        rows.append([r.label, r.centroid[1], r.centroid[0], r.area, r.intensity_mean,
                     (r.intensity_mean - bg) * r.area, r.intensity_max, r.eccentricity, r.solidity,
                     min(4 * np.pi * r.area / per ** 2, 1.0)])
    return np.array(rows, float).reshape(-1, len(COLUMNS))


def two_class_split(values: np.ndarray, iters: int = 50) -> float:
    """Threshold between two groups by 1-D k-means on log(values) (e.g. G1 vs G2 DNA content)."""
    v = np.log(np.clip(np.asarray(values, float), 1e-9, None))
    if len(v) < 2 or np.ptp(v) == 0:
        return float("inf")
    c = np.percentile(v, [25, 75]).astype(float)
    for _ in range(iters):
        g = np.abs(v - c[0]) > np.abs(v - c[1])
        if g.all() or (~g).all():
            break
        c = np.array([v[~g].mean(), v[g].mean()])
    return float(np.exp(c.mean()))


def _match_to_truth(pred, true):
    """For each predicted label (1..P) the true label it overlaps with IoU > 0.5, or 0."""
    m = iou_matrix(pred, true)
    if m.size == 0:
        return np.zeros(int(pred.max()), int)
    best = m.argmax(1) + 1
    return np.where(m.max(1) > 0.5, best, 0)


def _meas_demo():
    d = synth_cells.nuclei()
    return {**d, "channels": d["image"][None]}


def _meas_run(data, method, smooth, min_distance, min_size, exclude_border):
    ch = data["channels"] if isinstance(data, dict) else np.asarray(data, float)
    seg, meas = ch[0], ch[1] if len(ch) > 1 else ch[0]
    lab = segment_nuclei(seg, method, smooth, min_distance, min_size)
    if exclude_border:
        from skimage.segmentation import clear_border, relabel_sequential
        lab = relabel_sequential(clear_border(lab))[0]
    bg = local_background(meas, lab)
    rows = measure_objects(lab, meas, bg)
    res = Result(title="Per-object measurements")
    res.metric("Objects", len(rows), help="Segmented objects measured (border objects removed if chosen).")
    res.metric("Background", bg, "counts", help="Median of pixels away from all objects; subtracted from "
                                                "integrated intensities.")
    if len(rows) == 0:
        res.note("No objects were found: check the threshold method or the minimum size.")
        return res
    integ = rows[:, 5]
    cut = two_class_split(integ)
    hi = integ > cut
    res.metric("Median area", float(np.median(rows[:, 3])), "px", help="Median object area.")
    res.metric("High-content fraction", float(hi.mean()), "",
               help="Fraction of objects above the automatic two-group split of integrated intensity (for a DNA "
                    "stain: G2/M nuclei with 4N DNA vs G1 with 2N).")
    if isinstance(data, dict) and "content" in data:
        tl = _match_to_truth(lab, data["labels"])
        ok = tl > 0
        truth_hi = data["content"][tl[ok] - 1] > 3
        res.metric("2N/4N calls correct", float((hi[ok] == truth_hi).mean()), "",
                   help="Accuracy of the automatic G1 / G2 split against the true DNA content of matched nuclei.")
        res.metric("Integrated vs true content (r)", float(np.corrcoef(integ[ok], data["content"][tl[ok] - 1])[0, 1]),
                   "", help="Correlation of measured integrated intensity with the true DNA content.")
    edges = np.linspace(0, np.percentile(integ, 99) * 1.15, 26)
    hist, _ = np.histogram(integ, edges)
    res.plot("Integrated intensity histogram", [
        {"name": "objects", "x": (edges[:-1] + edges[1:]) / 2, "y": hist, "kind": "bar", "color": "#4f9dff"},
        {"name": "automatic split", "x": [cut, cut], "y": [0, max(hist.max(), 1)], "kind": "line",
         "color": "#ff3fa4"}], "integrated intensity (background-subtracted)", "count",
        caption="For a DNA stain, the G1 (2N) peak sits at half the G2/M (4N) peak; S phase lies between.")
    res.plot("Area vs integrated intensity", [
        {"name": "low", "x": rows[~hi, 3], "y": integ[~hi], "kind": "scatter", "color": "#4f9dff"},
        {"name": "high", "x": rows[hi, 3], "y": integ[hi], "kind": "scatter", "color": "#ff3fa4"}],
        "area (px)", "integrated intensity",
        caption="Nuclear area alone does not separate the groups here; total dye content (integrated intensity) "
                "does. Mean intensity would be confounded by nuclear size.")
    res.image("Measured objects", overlay_outlines(meas, lab), "Outlines of the measured objects.")
    res.table("Measurements", COLUMNS, np.round(rows, 3))
    return res


register(Tool(
    id="measure", title="Per-object measurements", area=AREA, level="routine",
    summary="Segment objects and tabulate area, intensity (incl. background-subtracted integrated) and shape.",
    help="""**What it does.** Segments objects (nuclei by default) and measures each one: position, area, mean, maximum
and background-subtracted integrated intensity, eccentricity, solidity and circularity. It then splits objects into
two intensity groups automatically, which for a DNA stain separates G1 (2N) from G2/M (4N) nuclei.

**When to use it.** Per-cell read-outs in screens (nuclear size, DNA content, reporter intensity), quality control
of segmentations, cell-cycle profiles from DAPI/Hoechst images.

**How it works.** Segmentation as in the nuclei tool. Background = median of pixels at least 3 px from any object.
Integrated intensity = (mean - background) x area. Circularity = 4 pi area / perimeter^2. Two groups: 1-D k-means on
log integrated intensity. With a two-page file, page 1 is segmented and page 2 is measured (e.g. nuclei mask,
reporter intensity).

**Pitfalls.** Integrated intensity is only proportional to DNA content in focus with a linear stain and no
saturation; widefield out-of-focus light and uneven illumination bias it (flat-field correct first). Objects touching
the border are cut and should be excluded. Mean intensity is not a content measure.

**On the demo data.** 34 nuclei of random size, 35 % with double DNA content (twice the total dye): the
histogram of integrated intensity shows two peaks and the 2N/4N calls are scored against the truth.""",
    input_kind="channels", run=_meas_run, demo=_meas_demo,
    input_help="Single image, or a 2-page TIFF: page 1 is segmented (e.g. DAPI), page 2 is measured.",
    params=SEG_PARAMS + [Param("exclude_border", "Exclude border objects", "bool", True,
                               "Drop objects touching the image edge (they are only partly visible).")],
    references=["Otsu N. (1979) A threshold selection method from gray-level histograms. IEEE Trans. Syst. Man "
                "Cybern. 9:62-66.",
                "Roukos V., Pegoraro G., Voss T.C. & Misteli T. (2015) Cell cycle staging of individual cells by "
                "fluorescence microscopy. Nature Protocols 10:334-348."],
    tags=["regionprops", "DNA content", "cell cycle", "high-content"],
))


def puncta_per_cell(nuc_img, spot_img, method="otsu", cell_radius=14, sigma=1.4, thresh=6.0, min_distance=6):
    """Nuclei -> cell territories (nuclei expanded by `cell_radius` px without overlap) -> LoG spots counted per
    territory. Returns (nuclei labels, cell labels, spots xy, owner label of each spot, counts per cell)."""
    lab = segment_nuclei(nuc_img, method, 1.0, min_distance, 30)
    cells = expand_labels(lab, cell_radius)
    xy = detect_spots(spot_img, sigma, thresh, mask=cells > 0)
    owner = cells[xy[:, 1].astype(int), xy[:, 0].astype(int)] if len(xy) else np.zeros(0, int)
    counts = np.bincount(owner, minlength=int(lab.max()) + 1)[1:]
    return lab, cells, xy, owner, counts


def _pun_demo():
    return synth_cells.puncta_cells()


def _pun_run(data, method, cell_radius, sigma, threshold):
    ch = data["channels"] if isinstance(data, dict) else np.asarray(data, float)
    if len(ch) < 2:
        raise ValueError("need two channels: page 1 nuclei, page 2 puncta")
    lab, cells, xy, owner, counts = puncta_per_cell(ch[0], ch[1], method, cell_radius, sigma, threshold)
    res = Result(title="Puncta per cell")
    res.metric("Cells", int(lab.max()), help="Nuclei found; each defines one cell territory.")
    res.metric("Puncta", len(xy), help="Spots detected inside cell territories.")
    res.metric("Mean puncta per cell", float(counts.mean()) if len(counts) else 0.0, "",
               help="Average count over cells.")
    true_counts = None
    if isinstance(data, dict) and "counts" in data:
        tp, fp, fn = match(xy, data["spots_xy"], 3.0)
        res.metric("Spot recall", tp / max(tp + fn, 1), help="Fraction of true puncta detected.")
        res.metric("Spot precision", tp / max(tp + fp, 1), help="Fraction of detections that are true puncta.")
        tl = _match_to_truth(lab, data["labels"])
        ok = tl > 0
        true_counts = data["counts"][tl[ok] - 1]
        res.metric("Per-cell count error (MAE)", float(np.abs(counts[ok] - true_counts).mean()), "puncta",
                   help="Mean absolute difference between measured and true puncta per matched cell.")
        x, y = true_counts, counts[ok]
        top = max(x.max(initial=1), y.max(initial=1))
        res.plot("Measured vs true puncta per cell", [
            {"name": "cells", "x": x, "y": y, "kind": "scatter", "color": "#3dff8f"},
            {"name": "identity", "x": [0, top], "y": [0, top], "kind": "line", "color": "#888888"}],
            "true count", "measured count", caption="Points on the grey line are cells counted exactly.")
    rgb = composite([ch[0], ch[1]], ["cyan", "magenta"])
    from ..core_seg import outlines
    rgb[outlines(cells)] = (255, 255, 255)
    res.image("Cells and puncta", rgb, "Cyan: nuclei; magenta: puncta; white: cell territories; green circles: "
              "detected puncta.", overlay=[{"x": xy[:, 0], "y": xy[:, 1], "color": "#3dff8f", "r": 4}])
    areas = np.bincount(cells.ravel(), minlength=int(lab.max()) + 1)[1:]
    rows = [[i + 1, int(c), int(a), round(1000 * c / max(a, 1), 2)] for i, (c, a) in enumerate(zip(counts, areas))]
    res.table("Puncta per cell", ["cell", "puncta", "area_px", "puncta_per_1000px"], rows)
    res.note("Cell outlines here are nuclei grown by a fixed distance (a common approximation when there is no "
             "membrane or cytoplasm stain). Puncta in the gap between two expanded cells are assigned to the "
             "nearer nucleus.")
    return res


register(Tool(
    id="puncta", title="Puncta counting per cell", area=AREA, level="routine",
    summary="Count spots (vesicles, foci, granules) in each cell, using nuclei to define cell territories.",
    help="""**What it does.** Segments nuclei, grows each into a cell territory, detects puncta (small bright spots)
in the second channel, and reports the number of puncta per cell.

**When to use it.** DNA-damage foci (gamma-H2AX, 53BP1), stress granules, endosomes, autophagosomes (LC3 puncta),
synaptic puncta, smFISH transcripts per cell; screens that score "puncta per cell" as the phenotype.

**How it works.** Nuclei: threshold + watershed. Territories: each nucleus label is expanded by `cell_radius` px
without overlapping its neighbours (a Voronoi-like split). Puncta: Laplacian-of-Gaussian filter matched to the spot
size; local maxima above `threshold` robust SDs (MAD) of the filter response are spots.

**Pitfalls.** Clustered puncta closer than about 2 x sigma merge into one. The threshold trades recall for
precision; check it on a few cells by eye. Territories are approximate without a membrane marker; use a real cell
segmentation if cells are irregular.

**On the demo data.** 14 cells with 0-25 puncta each (known positions): spot recall, precision and the per-cell
count error are scored.""",
    input_kind="channels", run=_pun_run, demo=_pun_demo,
    input_help="2-page TIFF (or 2-channel image): page 1 = nuclear stain, page 2 = puncta channel.",
    params=[
        Param("method", "Nuclear threshold", "choice", "otsu", "Threshold rule for the nuclear channel.",
              choices=list(SEG_PARAMS[0].choices)),
        Param("cell_radius", "Cell radius beyond nucleus", "int", 14,
              "How far each nucleus is grown to approximate the cell.", 0, 100, 1, unit="px"),
        Param("sigma", "Spot size (sigma)", "float", 1.4, "LoG width matched to the spot: about spot radius / 1.4.",
              0.5, 6, 0.1, unit="px"),
        Param("threshold", "Spot threshold", "float", 6.0,
              "Minimum LoG response in robust SDs of the background. Higher = fewer, surer spots.", 1, 40, 0.5),
    ],
    references=["Lindeberg T. (1998) Feature detection with automatic scale selection. IJCV 30:79-116.",
                "Carpenter A.E. et al. (2006) CellProfiler: image analysis software for identifying and quantifying "
                "cell phenotypes. Genome Biology 7:R100."],
    tags=["puncta", "foci", "spots", "high-content"],
))
