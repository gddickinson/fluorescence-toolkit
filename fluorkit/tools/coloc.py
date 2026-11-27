"""Colocalisation: pixel-based (Pearson, Manders with Costes thresholds and randomisation test, ICQ) and object-based
(nearest-neighbour distances between detected puncta with a randomisation null)."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from .. import synth_coloc
from ..core_coloc import auto_mask, costes_randomisation, costes_threshold, icq, manders, pearson
from ..core_spots import detect_spots, refine_centroids
from ..registry import Param, Tool, register
from ..render import composite
from ..results import Result

AREA = "Colocalisation"


def prepare(ch, use_mask=True):
    """Background-subtract both channels (median outside the cell mask) and return (a, b, mask)."""
    a, b = np.asarray(ch[0], float), np.asarray(ch[1], float)
    mask = auto_mask(a, b) if use_mask else None
    out = []
    for c in (a, b):
        far = ~ndi.binary_dilation(mask, iterations=5) if mask is not None else None
        bg = np.median(c[far]) if far is not None and far.sum() > 100 else np.percentile(c, 1)
        out.append(np.clip(c - bg, 0, None))
    return out[0], out[1], mask


def _demo():
    return synth_coloc.coloc_pair()


def _run(data, roi, block, n_random):
    ch = data["channels"] if isinstance(data, dict) else np.asarray(data, float)
    if len(ch) < 2:
        raise ValueError("need two channels")
    a, b, mask = prepare(ch, roi == "auto cell mask")
    r = pearson(a, b, mask)
    ct = costes_threshold(a, b, mask)
    if not ct["valid"]:  # no positive correlation: fall back to each channel's own Otsu threshold
        from skimage.filters import threshold_otsu
        sel = (lambda c: c[mask]) if mask is not None else (lambda c: c.ravel())
        ct.update(t1=float(threshold_otsu(sel(a))), t2=float(threshold_otsu(sel(b))))
    m1, m2 = manders(a, b, ct["t1"], ct["t2"], mask)
    m1_0, m2_0 = manders(a, b, 0, 0, mask)
    rnd = costes_randomisation(a, b, mask, block, n_random, seed=1)
    res = Result(title="Colocalisation (pixel-based)")
    res.metric("Pearson's r", r, help="Linear correlation of the two channels' pixel intensities (-1..1). Measures "
                                      "co-variation, not overlap; independent of brightness differences.")
    res.metric("Manders M1 (Costes)", m1, help="Fraction of channel-1 signal (above its Costes threshold) located "
                                               "where channel 2 is above its threshold.")
    res.metric("Manders M2 (Costes)", m2, help="Fraction of channel-2 signal located where channel 1 is present.")
    res.metric("ICQ", icq(a, b, mask), help="Li's intensity correlation quotient: -0.5 segregated, 0 random, "
                                            "+0.5 dependent staining.")
    res.metric("Costes P (not chance)", rnd["p_signif"],
               help="Fraction of block-scrambled images with a lower Pearson r than the real one. Above 0.95 = "
                    "colocalisation unlikely to be chance.")
    if isinstance(data, dict) and "M1_true" in data:
        res.metric("True M1", data["M1_true"], help="Manders M1 on the noise-free synthetic images (10 % thresholds).")
        res.metric("True M2", data["M2_true"], help="Manders M2 on the noise-free synthetic images.")
    res.image("Merge", composite([a, b], ["green", "magenta"]), "Green: channel 1; magenta: channel 2; "
              "white: both.")
    x, y = (a[mask], b[mask]) if mask is not None else (a.ravel(), b.ravel())
    gen = np.random.default_rng(0)
    idx = gen.choice(len(x), size=min(2500, len(x)), replace=False)
    xs = np.array([0, x.max()])
    res.plot("Cytofluorogram (pixel scatter)", [
        {"name": "pixels", "x": x[idx], "y": y[idx], "kind": "scatter", "color": "#9aa4c7"},
        {"name": "orthogonal fit", "x": xs, "y": ct["slope"] * xs + ct["intercept"], "kind": "line",
         "color": "#3dff8f"},
        {"name": "Costes threshold ch1", "x": [ct["t1"], ct["t1"]], "y": [0, y.max()], "kind": "line",
         "color": "#ff3fa4"},
        {"name": "Costes threshold ch2", "x": [0, x.max()], "y": [ct["t2"], ct["t2"]], "kind": "line",
         "color": "#4f9dff"}], "channel 1 intensity", "channel 2 intensity",
        caption="Colocalised pixels fall along a rising diagonal; each channel's own signal hugs its axis. Pixels "
                "below either threshold are background (their r is about 0).")
    if len(rnd["r_random"]):
        edges = np.linspace(min(rnd["r_random"].min(), r) - 0.02, max(rnd["r_random"].max(), r) + 0.02, 31)
        h, _ = np.histogram(rnd["r_random"], edges)
        res.plot("Costes randomisation", [
            {"name": "scrambled r", "x": (edges[:-1] + edges[1:]) / 2, "y": h, "kind": "bar", "color": "#4f9dff"},
            {"name": "observed r", "x": [r, r], "y": [0, max(h.max(), 1)], "kind": "line", "color": "#ff3fa4"}],
            "Pearson's r", "count", caption=f"{len(rnd['r_random'])} block-scrambled copies of channel 1 "
                                            f"({block} px blocks) give the r expected by chance.")
    res.table("Summary", ["statistic", "value"], [
        ["Pearson r", round(r, 4)], ["Manders M1 (Costes thresholds)", round(m1, 4)],
        ["Manders M2 (Costes thresholds)", round(m2, 4)], ["Manders M1 (threshold 0)", round(m1_0, 4)],
        ["Manders M2 (threshold 0)", round(m2_0, 4)], ["Costes threshold ch1", round(ct["t1"], 2)],
        ["Costes threshold ch2", round(ct["t2"], 2)], ["Pixels analysed", int(mask.sum() if mask is not None
                                                                               else a.size)]])
    if not ct["valid"]:
        res.note("**No positive correlation, so Costes thresholds are undefined**; Manders coefficients use each "
                 "channel's Otsu threshold instead.")
    res.note("Manders without a threshold (0) counts every noisy pixel as 'present' and is close to 1 for any "
             "image; always report the threshold used. Pearson's r and Manders answer different questions: "
             "r = do intensities co-vary, M1/M2 = what fraction of each signal overlaps the other.")
    return res


register(Tool(
    id="coloc", title="Colocalisation: Pearson, Manders, Costes", area=AREA, level="routine",
    summary="Pearson's r, Manders M1/M2 with Costes automatic thresholds, and the Costes randomisation test.",
    help="""**What it does.** Quantifies how much two fluorescent labels occupy the same pixels: Pearson's correlation
(co-variation), Manders' M1/M2 (fraction of each signal overlapping the other), Li's ICQ, and the Costes test of
whether the correlation could arise by chance.

**When to use it.** Does protein A go to the same compartment as marker B (e.g. a cargo with an endosome or Golgi
marker)? Does a treatment change that overlap? Always alongside images and controls.

**How it works.** Both channels are background-subtracted (median outside an automatic cell mask) and analysed only
inside cells. Costes thresholds: fit a total-least-squares line through the pixel scatter, then lower the threshold
pair along that line until the pixels below either threshold have r <= 0. Manders: `M1 = sum(R_i where G_i > T_G and
R_i > T_R) / sum(R_i where R_i > T_R)`. Costes randomisation: scramble channel 1 in PSF-sized blocks n times; the
fraction of scrambled r below the real r is the confidence that the colocalisation is real.

**Pitfalls.** Resolution limits everything: two proteins within ~250 nm look colocalised in a confocal image.
Bleed-through between channels creates false colocalisation (image single-labelled controls). Background and
empty space inflate r; saturation and different expression levels distort Manders. Report thresholds, the ROI and
the randomisation result (Dunn, Kamocka & McDonald 2011).

**On the demo data.** 60 % of channel-1 puncta also carry channel-2 signal, and channel 2 has extra puncta of its
own; the true M1/M2 (from the noise-free images) are shown for comparison. Both channels also share a faint
diffuse cytoplasmic signal, as real cells do: that alone makes r slightly positive and the Costes test significant
even for randomly placed puncta (Costes tests for any correlation, including shared cell shape).""",
    input_kind="channels", run=_run, demo=_demo,
    input_help="2-page TIFF or a 2-channel image: page 1 = channel 1, page 2 = channel 2, same size and registered.",
    params=[
        Param("roi", "Region analysed", "choice", "auto cell mask",
              "auto cell mask: only pixels inside cells (recommended); whole image: every pixel (inflates r when "
              "there is empty background).", choices=["auto cell mask", "whole image"]),
        Param("block", "Scramble block size", "int", 3,
              "Block size for the Costes randomisation; about the PSF width (FWHM) in pixels.", 1, 20, 1, unit="px"),
        Param("n_random", "Randomisations", "int", 100, "Number of scrambled images for the significance test.",
              0, 1000, 10),
    ],
    references=["Manders E.M.M., Verbeek F.J. & Aten J.A. (1993) Measurement of co-localization of objects in "
                "dual-colour confocal images. J. Microscopy 169:375-382.",
                "Costes S.V. et al. (2004) Automatic and quantitative measurement of protein-protein colocalization "
                "in live cells. Biophysical Journal 86:3993-4003.",
                "Li Q. et al. (2004) A syntaxin 1, Galpha(o), and N-type calcium channel complex at a presynaptic "
                "nerve terminal: analysis by quantitative immunocolocalization. J. Neuroscience 24:4070-4081.",
                "Dunn K.W., Kamocka M.M. & McDonald J.H. (2011) A practical guide to evaluating colocalization in "
                "biological microscopy. Am. J. Physiol. Cell Physiol. 300:C723-C742."],
    tags=["colocalization", "Pearson", "Manders", "Costes"],
))


def nn_coloc(xy1, xy2, mask_shape, mask=None, r_max=2.5, n_random=50, seed=0) -> dict:
    """Object-based colocalisation: for each channel-1 object the distance to the nearest channel-2 object, the
    fraction within `r_max`, and the same fraction when the channel-2 objects are placed at random inside `mask`
    (the null expectation for independent placement at the same density)."""
    out = {"d": np.full(len(xy1), np.inf), "frac": 0.0, "frac_random": np.zeros(0), "d_random": np.zeros(0)}
    if len(xy1) == 0 or len(xy2) == 0:
        return out
    d = cKDTree(xy2).query(xy1)[0]
    out["d"] = d
    out["frac"] = float((d <= r_max).mean())
    gen = np.random.default_rng(seed)
    cand = np.argwhere(mask) if mask is not None else np.argwhere(np.ones(mask_shape, bool))
    fr, dr = [], []
    for _ in range(n_random):
        pts = cand[gen.integers(len(cand), size=len(xy2))][:, ::-1] + gen.uniform(-0.5, 0.5, (len(xy2), 2))
        dd = cKDTree(pts).query(xy1)[0]
        fr.append((dd <= r_max).mean())
        dr.append(dd)
    out["frac_random"] = np.array(fr)
    out["d_random"] = np.concatenate(dr) if dr else np.zeros(0)
    return out


def _obj_demo():
    return synth_coloc.coloc_pair(shift=(1.8, -1.2))


def _obj_run(data, sigma, threshold, r_max, px_nm, correct_shift):
    ch = data["channels"] if isinstance(data, dict) else np.asarray(data, float)
    if len(ch) < 2:
        raise ValueError("need two channels")
    a, b, mask = prepare(ch, True)
    xy1 = refine_centroids(a, detect_spots(a, sigma, threshold, mask))
    xy2 = refine_centroids(b, detect_spots(b, sigma, threshold, mask))
    shift = np.zeros(2)
    nn = nn_coloc(xy1, xy2, a.shape, mask, r_max, 50, seed=2)
    if correct_shift and len(xy1) and len(xy2):
        d, j = cKDTree(xy2).query(xy1, distance_upper_bound=2 * r_max)
        ok = np.isfinite(d)
        if ok.sum() >= 5:
            s = np.median(xy2[j[ok]] - xy1[ok], axis=0)
            nn_s = nn_coloc(xy1, xy2 - s, a.shape, mask, r_max, 50, seed=2)
            if nn_s["frac"] > nn["frac"] + 0.05:  # keep the shift only if it clearly improves pairing
                shift, xy2, nn = s, xy2 - s, nn_s
    res = Result(title="Object-based colocalisation")
    res.metric("Channel-1 objects", len(xy1), help="Puncta detected in channel 1.")
    res.metric("Channel-2 objects", len(xy2), help="Puncta detected in channel 2.")
    res.metric("Fraction of ch1 with a ch2 partner", nn["frac"], "",
               help=f"Channel-1 puncta whose nearest channel-2 punctum is within {r_max:g} px "
                    f"({r_max * px_nm:.0f} nm).")
    fr = nn["frac_random"]
    if len(fr):
        res.metric("Expected by chance", float(fr.mean()), "", help="Same fraction with channel-2 puncta placed at "
                                                                     "random inside the cells (50 repeats).")
        res.metric("Excess over chance", float(nn["frac"] - fr.mean()), "",
                   help="Observed minus random fraction: the colocalisation that density alone cannot explain.")
    if correct_shift:
        res.metric("Channel shift corrected", float(np.hypot(*shift) * px_nm), "nm",
                   help="Median offset of near pairs (chromatic aberration or misalignment), removed before scoring.")
    if isinstance(data, dict) and "frac_true" in data:
        res.metric("True fraction", data["frac_true"], "", help="Fraction of channel-1 puncta given a partner in "
                                                                "the synthetic data.")
    d = nn["d"][np.isfinite(nn["d"])] * px_nm
    edges = np.linspace(0, max(8 * r_max * px_nm, 1), 33)
    h_obs = np.histogram(d, edges)[0] / max(len(d), 1)
    dr = nn["d_random"] * px_nm
    h_rnd = np.histogram(dr, edges)[0] / max(len(dr), 1)
    mid = (edges[:-1] + edges[1:]) / 2
    res.plot("Nearest-neighbour distance, ch1 to ch2", [
        {"name": "observed", "x": mid, "y": h_obs, "kind": "bar", "color": "#3dff8f"},
        {"name": "random placement", "x": mid, "y": h_rnd, "kind": "line", "color": "#ff3fa4"},
        {"name": "partner cut-off", "x": [r_max * px_nm] * 2, "y": [0, max(h_obs.max(), h_rnd.max(), 0.01)],
         "kind": "line", "color": "#888888"}], "distance (nm)", "fraction of ch1 puncta",
        caption="A peak at short distances above the random curve = genuine pairing.")
    res.image("Detected puncta", composite([a, b], ["green", "magenta"]), "Circles: channel-1 (green) and "
              "channel-2 (magenta) detections.",
              overlay=[{"x": xy1[:, 0], "y": xy1[:, 1], "color": "#3dff8f", "r": 4},
                       {"x": xy2[:, 0] + shift[0], "y": xy2[:, 1] + shift[1], "color": "#ff3fa4", "r": 6}])
    return res


register(Tool(
    id="object_coloc", title="Object-based colocalisation (nearest neighbours)", area=AREA, level="advanced",
    summary="Detect puncta in both channels, measure nearest-neighbour distances and compare with random placement.",
    help="""**What it does.** Treats each channel as a set of objects (puncta, vesicles, molecules), finds sub-pixel
positions, and asks what fraction of channel-1 objects have a channel-2 object within a cut-off distance, compared
with what independent random placement at the same density would give.

**When to use it.** Punctate labels (vesicles, synapses, receptor clusters, single molecules) where pixel overlap
is dominated by object size and brightness; when you want "x % of A puncta carry B" rather than a correlation.

**How it works.** LoG detection and intensity-weighted centroids in each channel; optional removal of a global
channel offset (median vector between near pairs, the chromatic shift); nearest-neighbour distances by k-d tree;
null model: channel-2 objects re-placed uniformly inside the cell mask 50 times (complete spatial randomness).

**Pitfalls.** The cut-off should be about the localisation precision plus the true biological distance (~1 PSF
FWHM or less). Dense labels give high chance overlap: always compare with the random expectation. Detection misses
dim objects in either channel, which lowers the fraction. Correcting the shift assumes it is the same across the field.

**On the demo data.** 60 % of channel-1 puncta have a partner; channel 2 carries a 2.2 px (216 nm) chromatic offset
that the
shift correction removes (without it the pairing fraction drops).""",
    input_kind="channels", run=_obj_run, demo=_obj_demo,
    input_help="2-page TIFF or a 2-channel image of punctate labels (page 1 = channel 1, page 2 = channel 2).",
    params=[
        Param("sigma", "Spot size (sigma)", "float", 1.5, "LoG width for detection, about spot radius / 1.4.",
              0.5, 6, 0.1, unit="px"),
        Param("threshold", "Spot threshold", "float", 6.0, "LoG response threshold in robust SDs.", 1, 40, 0.5),
        Param("r_max", "Partner distance", "float", 2.5, "Maximum centre-to-centre distance counted as a pair.",
              0.5, 20, 0.5, unit="px"),
        Param("px_nm", "Pixel size", "float", 100.0, "Physical pixel size, used to report distances in nm.",
              1, 2000, 1, unit="nm"),
        Param("correct_shift", "Correct channel shift", "bool", True,
              "Estimate and remove a global offset between channels from near pairs."),
    ],
    references=["Lachmanovich E. et al. (2003) Co-localization analysis of complex formation among membrane "
                "proteins by computerized fluorescence microscopy. J. Microscopy 212:122-131.",
                "Bolte S. & Cordelieres F.P. (2006) A guided tour into subcellular colocalization analysis in light "
                "microscopy. J. Microscopy 224:213-232.",
                "Lagache T., Lang G., Sauvonnet N. & Olivo-Marin J.-C. (2013) Analysis of the spatial organization "
                "of molecules with robust statistics. PLoS ONE 8:e80914."],
    tags=["colocalization", "nearest neighbour", "puncta"],
))
