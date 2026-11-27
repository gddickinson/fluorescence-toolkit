"""Spectral unmixing of overlapping fluorophores and three-cube FRET by sensitised emission."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from .. import synth_fret_flim, synth_optics
from ..core_seg import overlay_outlines, segment_nuclei
from ..core_spectral import channel_slope, fret_efficiency, nmf_spectra, unmix_nnls
from ..registry import Param, Tool, register
from ..render import composite
from ..results import Result
from .restore import AREA

CMAPS = ["green", "cyan", "magenta"]
COLS = ["#3dff8f", "#3fe0ff", "#ff3fa4", "#ffd23f", "#b48cff"]


def _peaks(text):
    try:
        out = [float(x) for x in str(text).replace(";", ",").split(",") if x.strip()]
    except ValueError:
        raise ValueError("peaks must be numbers separated by commas, e.g. 510,530,600")
    if not 1 <= len(out) <= 5:
        raise ValueError("give 1-5 emission peaks")
    return out


def _um_demo():
    return synth_optics.spectral()


def _um_run(data, wl_start, wl_step, peaks, spectra_source, offset):
    stack = data["stack"] if isinstance(data, dict) else np.asarray(data, float)
    n = stack.shape[0]
    if n < 3:
        raise ValueError("need a lambda stack with at least 3 channels")
    wl = wl_start + wl_step * np.arange(n)
    pk = _peaks(peaks)
    x = np.clip(stack - offset, 0, None)
    if spectra_source == "nmf":
        S = nmf_spectra(x, len(pk))
    else:
        S = np.array([synth_optics.emission_spectrum(wl, p) for p in pk])
        S /= S.sum(1, keepdims=True)
    if len(pk) > n:
        raise ValueError("more fluorophores than channels: the unmixing is underdetermined")
    A = unmix_nnls(x, S)
    resid = x - np.tensordot(S.T, A, axes=1)
    res = Result(title="Spectral unmixing")
    res.metric("Fluorophores", len(pk), help="Number of reference spectra unmixed.")
    res.metric("Residual (RMS / signal)", float(np.sqrt((resid ** 2).mean()) / max(x.mean(), 1e-12)), "",
               help="How much of the measured spectra the model leaves unexplained (high = missing or wrong spectra).")
    cond = float(np.linalg.cond(S.T))
    res.metric("Condition number", cond, "", help="How strongly the spectra overlap (1 = orthogonal). Noise in the "
                                                  "abundances grows roughly in proportion.")
    names = data.get("names", [f"dye {p:g}" for p in pk]) if isinstance(data, dict) else [f"dye {p:g}" for p in pk]
    if isinstance(data, dict) and "abundance" in data and len(pk) == len(data["abundance"]):
        T = data["abundance"]
        rs = [float(np.corrcoef(A[k].ravel(), T[k].ravel())[0, 1]) for k in range(len(pk))]
        naive = [x[int(np.argmin(np.abs(wl - p)))] for p in pk]
        rn = [float(np.corrcoef(naive[k].ravel(), T[k].ravel())[0, 1]) for k in range(len(pk))]
        res.metric("Unmixed vs truth (mean r)", float(np.mean(rs)), "", help="Correlation of each unmixed abundance "
                                                                             "map with its true map.")
        res.metric("Peak-channel vs truth (mean r)", float(np.mean(rn)), "",
                   help="Same for the naive approach: the single channel at each dye's emission peak (bleed-through "
                        "from overlapping dyes lowers it).")
        res.table("Per fluorophore", ["fluorophore", "r unmixed", "r peak channel"],
                  [[names[k], round(rs[k], 3), round(rn[k], 3)] for k in range(len(pk))])
        if len(pk) == 3:
            res.image("Peak channels (no unmixing)", composite(naive, CMAPS), "Each dye's peak channel: "
                      "overlapping spectra make structures appear in the wrong colour.")
    if len(pk) <= 3:
        res.image("Unmixed", composite([A[k] for k in range(len(pk))], CMAPS[: len(pk)]),
                  "Green, cyan, magenta = fluorophores in order of peak wavelength.")
    for k in range(len(pk)):
        res.image(f"Abundance: {names[k] if k < len(names) else k + 1}", A[k], "Photons from this fluorophore.",
                  cmap="viridis")
    ser = [{"name": f"{names[k] if k < len(names) else k + 1}", "x": wl, "y": S[k], "kind": "line",
            "color": COLS[k % 5]} for k in range(len(pk))]
    if isinstance(data, dict) and "spectra" in data and spectra_source == "nmf":
        ser += [{"name": "true" if k == 0 else "", "x": wl, "y": data["spectra"][k], "kind": "scatter",
                 "color": "#888888"} for k in range(len(data["spectra"]))]
    res.plot("Reference spectra used", ser, "wavelength (nm)", "fraction of emission per channel",
             caption="Unmixing solves, pixel by pixel, how much of each spectrum adds up to the measured one.")
    return res


register(Tool(
    id="unmix", title="Spectral unmixing (NNLS)", area=AREA, level="advanced",
    summary="Separate overlapping fluorophores in a lambda stack by non-negative least squares (known or NMF spectra).",
    help="""**What it does.** Takes a spectral (lambda) image stack, in which every pixel has a measured emission
spectrum, and splits it into the contribution of each fluorophore, removing the bleed-through between dyes whose
spectra overlap (GFP and YFP, or autofluorescence and a dye).

**When to use it.** Spectral detectors (Zeiss Quasar/Lambda mode, Leica, Nikon spectral), more labels than filter
sets, autofluorescent tissue, FRET pairs with overlapping emission.

**How it works.** Linear mixing model: measured spectrum `x = S^T a + noise`, where the rows of S are the reference
spectra and a >= 0 the abundances. Per pixel, `min ||S^T a - x||^2` subject to a >= 0 (non-negative least squares;
Lawson & Hanson). Reference spectra come from the peak wavelengths you give (a skewed emission-band model) or are
estimated blindly by non-negative matrix factorisation (NMF) of the image's own pixels.

**Pitfalls.** Real reference spectra should be measured on single-labelled samples with the same settings;
model spectra are an approximation. Missing a component (e.g. autofluorescence) leaves a structured residual.
Very similar spectra (high condition number) amplify noise. NMF can split or merge components and its spectra are
only defined up to scale.

**On the demo data.** Three dyes peaking at 510, 530 and 600 nm (GFP-, YFP- and RFP-like) in nuclei, filaments and
puncta, sampled in 13 channels 490-670 nm.""",
    input_kind="channels", run=_um_run, demo=_um_demo,
    input_help="Multi-page TIFF: one page per emission channel (a lambda stack), evenly spaced in wavelength.",
    params=[
        Param("wl_start", "First channel", "float", 490.0, "Centre wavelength of the first channel.", 300, 900, 1,
              unit="nm"),
        Param("wl_step", "Channel spacing", "float", 15.0, "Wavelength step between channels.", 1, 100, 0.5,
              unit="nm"),
        Param("peaks", "Emission peaks", "str", "510,530,600",
              "Comma-separated emission peaks of the fluorophores (also sets how many components NMF looks for)."),
        Param("spectra_source", "Spectra", "choice", "peaks",
              "peaks: model spectra at the given peaks; nmf: estimate spectra blindly from the image.",
              choices=["peaks", "nmf"]),
        Param("offset", "Camera offset", "float", 0.0, "Dark level subtracted from every channel.", 0, 65535, 1,
              unit="counts"),
    ],
    references=["Zimmermann T., Rietdorf J. & Pepperkok R. (2003) Spectral imaging and its applications in live cell "
                "microscopy. FEBS Letters 546:87-92.",
                "Lawson C.L. & Hanson R.J. (1974) Solving Least Squares Problems. Prentice-Hall.",
                "Lee D.D. & Seung H.S. (1999) Learning the parts of objects by non-negative matrix factorization. "
                "Nature 401:788-791."],
    tags=["spectral", "unmixing", "NNLS", "NMF"],
))


def subtract_background(ch):
    """Background-subtract each 3-image set (DD, DA, AA): pixels whose smoothed summed signal is in the darkest 20 %
    define the background region, and each channel's median there is subtracted. (Taking the darkest pixels of each
    channel separately would pick noise troughs and underestimate the background.)"""
    out = []
    for k in range(0, len(ch) - len(ch) % 3, 3):
        tot = ndi.gaussian_filter(ch[k: k + 3].sum(0), 2)
        bgm = tot <= np.percentile(tot, 20)
        out += [c - float(np.median(c[bgm])) for c in ch[k: k + 3]]
    return np.array(out)


def _fret_demo():
    return synth_fret_flim.fret()


def _fret_run(data, d, a, G, min_signal):
    ch = data["channels"] if isinstance(data, dict) else np.asarray(data, float)
    if len(ch) < 3:
        raise ValueError("need 3 pages: DD (donor ex/donor em), DA (donor ex/acceptor em), AA (acceptor ex/em)")
    ch = subtract_background(np.asarray(ch, float))
    dd, da, aa = ch[:3]
    est = ""
    if (d < 0 or a < 0) and len(ch) < 9:
        raise ValueError("bleed-through set to 'estimate' (-1) needs donor-only and acceptor-only control pages 4-9")
    if d < 0:
        d = channel_slope(ch[3], ch[4], ch[3] > 0)
        est += "d "
    if a < 0:
        a = channel_slope(ch[8], ch[7], ch[8] > 0)
        est += "a "
    fc, E = fret_efficiency(dd, da, aa, d, a, G)
    sig = ndi.gaussian_filter(dd + aa, 1)
    lab = segment_nuclei(sig, "otsu", 1.0, 8, 40)
    res = Result(title="FRET (sensitised emission)")
    res.metric("Donor bleed-through d", d, "", help="DA/DD in donor-only cells" + (" (estimated)" if "d" in est
                                                                                    else " (given)"))
    res.metric("Acceptor direct excitation a", a, "", help="DA/AA in acceptor-only cells" +
               (" (estimated)" if "a" in est else " (given)"))
    idx = np.arange(1, int(lab.max()) + 1)
    if len(idx) == 0:
        res.note("No cells found above background.")
        return res
    s_fc, s_dd, s_da, s_aa = (np.asarray(ndi.sum(x, lab, idx)) for x in (fc, dd, da, aa))
    e_cell = s_fc / (s_fc + G * s_dd)
    raw_ratio = s_da / s_dd
    res.metric("Cells", len(idx), help="Cells segmented from DD + AA.")
    res.metric("Median E", float(np.median(e_cell)), "", help="Apparent FRET efficiency per cell, median.")
    rows = [[int(i), round(float(e), 4), round(float(r), 3), round(float(q), 3)]
            for i, e, r, q in zip(idx, e_cell, raw_ratio, s_aa / np.maximum(s_dd, 1e-9))]
    if isinstance(data, dict) and "E_cell" in data:
        tl = data["labels"]
        true_e = []
        for i in idx:
            v = np.bincount(tl[lab == i], minlength=tl.max() + 1)[1:]
            true_e.append(data["E_cell"][v.argmax()] if v.sum() else np.nan)
        true_e = np.array(true_e)
        ok = np.isfinite(true_e)
        res.metric("E error (MAE)", float(np.mean(np.abs(e_cell[ok] - true_e[ok]))), "",
                   help="Mean absolute difference from the true per-cell efficiency.")
        res.metric("True d / a", f"{data['d']:.2f} / {data['a']:.2f}", help="Coefficients used to simulate.")
        res.metric("E vs truth (r)", float(np.corrcoef(e_cell[ok], true_e[ok])[0, 1]), "",
                   help="Correlation of measured and true per-cell E.")
        res.metric("Raw DA/DD vs truth (r)", float(np.corrcoef(raw_ratio[ok], true_e[ok])[0, 1]), "",
                   help="Uncorrected FRET-channel ratio: confounded by expression levels and bleed-through.")
        top = max(float(np.nanmax(true_e)), float(np.nanmax(e_cell)), 0.5)
        res.plot("Measured vs true E per cell", [
            {"name": "corrected E", "x": true_e[ok], "y": e_cell[ok], "kind": "scatter", "color": "#3dff8f"},
            {"name": "identity", "x": [0, top], "y": [0, top], "kind": "line", "color": "#888888"}],
            "true E", "measured E")
        for r, t in zip(rows, true_e):
            r.append(round(float(t), 4) if np.isfinite(t) else None)
    emap = np.where(sig > min_signal, np.clip(E, 0, 1), 0)
    res.image("FRET efficiency map", emap, "Pixel-wise E where the signal is above the minimum.", cmap="viridis",
              vmin=0, vmax=0.6)
    res.image("Cells", overlay_outlines(dd + aa, lab), "Segmentation used for per-cell E (sum of DD + AA).",
              cmap="gray")
    res.image("Donor (DD) / acceptor (AA)", composite([dd, aa], ["cyan", "magenta"]), "Cyan: donor; magenta: "
              "acceptor.")
    cols = ["cell", "E", "raw_DA_over_DD", "AA_over_DD"] + (["true_E"] if isinstance(data, dict) and
                                                           "E_cell" in data else [])
    res.table("Per cell", cols, rows)
    res.note("E here is the apparent efficiency E_app = Fc / (Fc + G I_DD); it equals the true efficiency only when "
             "every donor has an acceptor partner and G is right. G must come from a calibration (e.g. constructs of "
             "known E or acceptor photobleaching).")
    return res


register(Tool(
    id="fret", title="FRET by sensitised emission (three-cube)", area=AREA, level="advanced",
    summary="FRET efficiency from donor, FRET and acceptor images with bleed-through and cross-excitation corrected.",
    help="""**What it does.** Measures Forster resonance energy transfer (FRET), the non-radiative transfer from an
excited donor to a nearby acceptor (< ~10 nm), from three images, after removing the two artefacts that otherwise
dominate the FRET channel: donor emission bleeding into the acceptor channel and direct excitation of the acceptor.

**When to use it.** Protein-protein interactions (CFP/YFP, mTurquoise/mVenus, GFP/mCherry pairs), FRET biosensors
(kinase activity, calcium, cAMP, tension) imaged with filter sets rather than lifetime.

**How it works.** Images: DD (donor excitation, donor emission), DA (donor excitation, acceptor emission = "FRET
channel") and AA (acceptor excitation and emission). Bleed-through coefficients come from single-labelled controls:
`d = DA/DD` in donor-only cells and `a = DA/AA` in acceptor-only cells. Sensitised emission
`Fc = DA - a AA - d DD`; apparent efficiency `E = Fc / (Fc + G DD)` (Zal & Gascoigne 2004), G = ratio of sensitised
acceptor emission to the donor emission lost, from a calibration. Per-cell E uses summed intensities.

**Pitfalls.** Controls must be imaged with identical settings. G is instrument- and pair-specific. Unbound donors
and acceptors dilute the apparent E; stoichiometry (AA/DD) matters when comparing cells. The raw DA/DD ratio is not
FRET: it rises with acceptor expression even without any interaction.

**On the demo data.** 12 cells with known E (0.05-0.45) and different donor/acceptor expression, plus donor-only and
acceptor-only control images (true d = 0.45, a = 0.12, G = 2).""",
    input_kind="channels", run=_fret_run, demo=_fret_demo,
    input_help="Multi-page TIFF: pages 1-3 = sample DD, DA, AA; optional pages 4-6 = donor-only DD, DA, AA and 7-9 = "
               "acceptor-only DD, DA, AA (needed to estimate d and a).",
    params=[
        Param("d", "Donor bleed-through d", "float", -1.0, "DA/DD of a donor-only sample; -1 = estimate from pages "
                                                           "4-6.", -1, 5, 0.01),
        Param("a", "Acceptor cross-excitation a", "float", -1.0, "DA/AA of an acceptor-only sample; -1 = estimate "
                                                                 "from pages 7-9.", -1, 5, 0.01),
        Param("G", "G factor", "float", 2.0, "Sensitised acceptor emission per quenched donor emission (calibrated "
                                             "for your pair and microscope).", 0.01, 20, 0.05),
        Param("min_signal", "Map threshold", "float", 20.0, "Minimum DD + AA signal for a pixel to appear in the "
                                                            "E map.", 0, 100000, 1, unit="counts"),
    ],
    references=["Gordon G.W., Berry G., Liang X.H., Levine B. & Herman B. (1998) Quantitative fluorescence resonance "
                "energy transfer measurements using fluorescence microscopy. Biophysical Journal 74:2702-2713.",
                "Zal T. & Gascoigne N.R.J. (2004) Photobleaching-corrected FRET efficiency imaging of live cells. "
                "Biophysical Journal 86:3923-3939.",
                "Forster T. (1948) Zwischenmolekulare Energiewanderung und Fluoreszenz. Annalen der Physik "
                "437:55-75."],
    tags=["FRET", "sensitised emission", "bleed-through", "biosensor"],
))
