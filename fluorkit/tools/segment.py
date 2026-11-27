"""Segmentation: threshold + watershed nuclei segmentation scored against ground truth."""
from __future__ import annotations

import numpy as np

from .. import synth_cells
from ..core_seg import THRESHOLDS, dice, match_objects, overlay_outlines, segment_nuclei, threshold
from ..registry import Param, Tool, register
from ..results import Result

AREA = "Segmentation & measurement"
SEG_PARAMS = [
    Param("method", "Threshold method", "choice", "otsu",
          "How the global foreground threshold is chosen: otsu (best split of two classes), li (minimum cross-"
          "entropy; often lower, keeps dim edges), triangle (for a small bright foreground on a big background), "
          "yen.", choices=list(THRESHOLDS)),
    Param("smooth", "Smoothing", "float", 1.0, "Gaussian sigma applied before thresholding to suppress noise.",
          0, 5, 0.5, unit="px"),
    Param("min_distance", "Min. nucleus separation", "int", 6,
          "Minimum distance between two nucleus centres (watershed seeds). Larger = fewer splits; roughly the "
          "smallest nucleus radius.", 1, 50, 1, unit="px"),
    Param("min_size", "Min. object size", "int", 30, "Objects smaller than this are removed as debris or noise.",
          0, 5000, 5, unit="px"),
]


def _demo():
    return synth_cells.nuclei()


def _run(data, method, smooth, min_distance, min_size, split):
    img = data["image"] if isinstance(data, dict) else np.asarray(data, float)
    lab = segment_nuclei(img, method, smooth, min_distance, min_size, split)
    res = Result(title="Nuclei segmentation")
    res.metric("Nuclei found", int(lab.max()), help="Number of labelled objects after watershed splitting.")
    has_truth = isinstance(data, dict) and "labels" in data
    if has_truth:
        tl = data["labels"]
        m = match_objects(lab, tl, 0.5)
        res.metric("True nuclei", int(tl.max()), help="Number of nuclei in the synthetic ground truth.")
        res.metric("Dice (pixels)", dice(lab, tl), help="Foreground overlap 2|A and B|/(|A|+|B|): 1 = perfect.")
        res.metric("Object F1 at IoU 0.5", m["f1"],
                   help="Harmonic mean of precision and recall, counting a nucleus as found when a predicted object "
                        "overlaps it with intersection-over-union > 0.5. Merges and false splits both lower it.")
        res.metric("Mean IoU of matches", m["mean_iou"], help="How well matched objects' outlines agree.")
    res.image("Outlines", overlay_outlines(img, lab), "Green: segmented nucleus boundaries.")
    res.image("Labels", lab, "Each nucleus in its own colour; touching nuclei should differ.", cmap="labels")
    rows = []
    for name in THRESHOLDS:
        lb = segment_nuclei(img, name, smooth, min_distance, min_size, split)
        row = [name, round(threshold(img if smooth <= 0 else _smoothed(img, smooth), name), 1), int(lb.max())]
        if has_truth:
            mm = match_objects(lb, data["labels"], 0.5)
            row += [round(dice(lb, data["labels"]), 3), round(mm["f1"], 3)]
        rows.append(row)
    cols = ["threshold method", "threshold value", "nuclei"] + (["Dice", "F1 @ IoU 0.5"] if has_truth else [])
    res.table("All threshold methods on this image", cols, rows,
              caption="Same smoothing and watershed settings; only the threshold rule changes.")
    if has_truth and not split:
        res.note("Watershed splitting is off: touching nuclei are counted as one object, which lowers F1.")
    return res


def _smoothed(img, s):
    from scipy import ndimage as ndi
    return ndi.gaussian_filter(np.asarray(img, float), s)


register(Tool(
    id="nuclei", title="Nuclei segmentation (threshold + watershed)", area=AREA, level="routine",
    summary="Segment nuclei with an automatic threshold and split touching ones by watershed; scored by Dice and F1.",
    help="""**What it does.** Finds every nucleus in a DNA-stain image (DAPI, Hoechst, H2B-FP) and gives each its own
label, splitting nuclei that touch.

**When to use it.** Cell counting, per-cell measurements, as seeds for whole-cell segmentation, high-content
screening read-outs (cell number, nuclear size and DNA content).

**How it works.** Gaussian smoothing, a global threshold (Otsu: maximise the between-class variance of the
histogram; Li: minimise cross-entropy; triangle: furthest point from a line drawn across the histogram), hole filling
and removal of small debris. Touching nuclei form one blob, so the Euclidean distance transform of the mask is
computed; its local maxima (at least `min_distance` apart) become seeds of a watershed on the inverted distance map,
which cuts blobs along their necks.

**Pitfalls.** A global threshold fails under uneven illumination (flat-field or background-correct first). Too
small `min_distance` over-splits elongated or textured nuclei; too large merges small neighbours. Mitotic and
apoptotic nuclei break the "convex blob" assumption. Deep-learning models (Cellpose, StarDist) do better on crowded
or irregular nuclei; this classical pipeline is a transparent baseline.

**On the demo data.** 34 synthetic nuclei, some touching, with texture and two DNA contents. The table shows
how each threshold rule does on the same image.""",
    input_kind="image", run=_run, demo=_demo,
    input_help="A single-channel nuclear stain image (TIFF, PNG).",
    params=SEG_PARAMS + [Param("split", "Split touching nuclei", "bool", True,
                               "Run the distance-transform watershed. Off = connected components only.")],
    references=["Otsu N. (1979) A threshold selection method from gray-level histograms. IEEE Trans. Syst. Man "
                "Cybern. 9:62-66.",
                "Li C.H. & Tam P.K.S. (1998) An iterative algorithm for minimum cross entropy thresholding. Pattern "
                "Recognition Letters 19:771-776.",
                "Zack G.W., Rogers W.E. & Latt S.A. (1977) Automatic measurement of sister chromatid exchange "
                "frequency. J. Histochem. Cytochem. 25:741-753.",
                "Beucher S. & Lantuejoul C. (1979) Use of watersheds in contour detection. Int. Workshop on Image "
                "Processing, Rennes."],
    tags=["segmentation", "watershed", "Otsu", "DAPI"],
))
