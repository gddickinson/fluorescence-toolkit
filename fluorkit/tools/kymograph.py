"""Kymograph along a line through a time series, with velocities measured by the structure tensor."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage.measure import profile_line

from .. import synth_dynamics
from ..registry import Param, Tool, register
from ..render import lut
from ..results import Result
from .frap import AREA


def kymograph(stack: np.ndarray, x0, y0, x1, y1, width: int = 3) -> np.ndarray:
    """(t, distance) image: the intensity profile along the line (averaged over `width` px across it) in every frame."""
    return np.stack([profile_line(np.asarray(f, float), (y0, x0), (y1, x1), linewidth=width, mode="reflect",
                                  reduce_func=np.mean) for f in stack])


def tensor_velocity(kymo: np.ndarray, grad_sigma: float = 1.0, win_sigma: float = 2.5):
    """Local velocity (px/frame, + = towards the line end) and coherence (0..1) of every kymograph pixel.
    For a pattern moving as I(x - v t) the gradient is along (1, -v), so v = -tan(theta) of the dominant gradient
    direction theta of the smoothed structure tensor [[<Ix Ix>, <Ix It>], [<Ix It>, <It It>]] (Bigun & Granlund)."""
    k = np.asarray(kymo, float)
    ix = ndi.gaussian_filter(k, grad_sigma, order=(0, 1))
    it = ndi.gaussian_filter(k, grad_sigma, order=(1, 0))
    jxx, jtt, jxt = (ndi.gaussian_filter(a, win_sigma) for a in (ix * ix, it * it, ix * it))
    theta = 0.5 * np.arctan2(2 * jxt, jxx - jtt)
    v = -np.tan(theta)
    tr = jxx + jtt
    coh = np.where(tr > 0, ((jxx - jtt) ** 2 + 4 * jxt ** 2) / np.maximum(tr, 1e-12) ** 2, 0.0)
    return v, coh


def track_mask(kymo, k_mad=4.0):
    """Pixels on particle tracks: the diffuse background (a wide running median along the line in each frame) is
    removed, then pixels above `k_mad` robust SDs are kept. Stationary particles survive (a temporal median would
    erase them)."""
    d = kymo - ndi.median_filter(kymo, size=(1, 15), mode="nearest")
    d = d - np.median(d)
    mad = 1.4826 * np.median(np.abs(d)) or 1.0
    return d > k_mad * mad


def _demo():
    return synth_dynamics.kymo_movie()


def _run(data, x0, y0, x1, y1, width, px_um, dt_s, still):
    stack = data["stack"] if isinstance(data, dict) else np.asarray(data, float)
    if stack.ndim != 3 or len(stack) < 3:
        raise ValueError("need a time series (t, y, x)")
    if min(x0, y0, x1, y1) < 0:  # default line: the demo's neurite, or the middle row for uploads
        x0, y0, x1, y1 = data["line"] if isinstance(data, dict) else (0, stack.shape[1] / 2, stack.shape[2] - 1,
                                                                      stack.shape[1] / 2)
    ky = kymograph(stack, x0, y0, x1, y1, width)
    v, coh = tensor_velocity(ky)
    mt = track_mask(ky)
    # stationary particles have near-vertical tracks; a moving track is used only where the tensor is coherent
    sel = mt & (coh > 0.3)
    conv = px_um / dt_s
    vs = v[sel]
    vs = vs[np.abs(vs) < 10]
    moving = np.abs(vs) >= still
    res = Result(title="Kymograph")
    res.metric("Track pixels", int(sel.sum()), help="Kymograph pixels on particle tracks with a clear direction.")
    if len(vs):
        ant, ret = vs[vs >= still], vs[vs <= -still]
        res.metric("Anterograde (+) share", float((vs >= still).mean()), "",
                   help="Fraction of track pixels moving towards the line end (by pixel count).")
        res.metric("Retrograde (-) share", float((vs <= -still).mean()), "", help="Fraction moving towards the start.")
        res.metric("Stationary share", float((~moving).mean()), "", help=f"|v| below {still:g} px/frame.")
        if len(ant):
            res.metric("Median + speed", float(np.median(ant) * conv), "um/s", help="Median velocity of anterograde "
                                                                                   "track pixels.")
        if len(ret):
            res.metric("Median - speed", float(np.median(ret) * conv), "um/s", help="Median velocity of retrograde "
                                                                                   "track pixels.")
    rows = []
    if isinstance(data, dict) and "velocities" in data:
        L = np.hypot(x1 - x0, y1 - y0)
        n = ky.shape[1]
        errs = []
        for i, (vt, xs) in enumerate(zip(data["velocities"], data["x0"])):
            t = np.arange(len(stack))
            pos = (xs + vt * t - x0) * (n - 1) / L
            m = np.zeros_like(sel)
            ok = (pos > 2) & (pos < n - 3)
            for tt, pp in zip(t[ok], pos[ok]):
                m[tt, max(int(pp) - 1, 0): int(pp) + 2] = True
            est = np.median(v[m & sel]) if (m & sel).any() else np.nan
            errs.append(abs(est - vt))
            rows.append([i + 1, round(vt * conv, 3), round(est * conv, 3) if np.isfinite(est) else None])
        res.metric("Per-particle speed error", float(np.nanmedian(errs) * conv), "um/s",
                   help="Median |estimated - true| velocity over the simulated particles (median of the tensor "
                        "velocity along each true track).")
    vmax = float(np.percentile(ky, 99.5))
    res.image("Kymograph", ky, "Time runs down, distance along the line runs right. Slanted lines are moving "
              "particles (slope = speed), vertical lines are stationary.", cmap="magma")
    idx = np.clip((v + 1.5) / 3 * 255, 0, 255).astype(np.uint8)
    rgb = lut("diverging")[idx].astype(float)
    shade = np.clip(ky / vmax, 0, 1)[..., None]
    rgb = np.where(sel[..., None], rgb * (0.4 + 0.6 * shade), 0.15 * 255 * shade).astype(np.uint8)
    res.image("Velocity-coloured tracks", rgb, "Red = moving towards the line end, blue = towards the start, "
              "white = stationary (colour scale +/-1.5 px/frame).")
    if len(vs):
        edges = np.linspace(-2, 2, 41)
        h, _ = np.histogram(vs, edges)
        res.plot("Velocity distribution", [{"name": "track pixels", "x": (edges[:-1] + edges[1:]) / 2 * conv, "y": h,
                                            "kind": "bar", "color": "#4f9dff"}], "velocity (um/s)", "pixels")
    res.image("First frame with line", stack[0], "The kymograph samples this line.", cmap="gray",
              overlay=[{"x": np.linspace(x0, x1, 40), "y": np.linspace(y0, y1, 40), "color": "#ff3fa4", "r": 1}])
    if rows:
        res.table("Simulated particles", ["particle", "true v (um/s)", "estimated v (um/s)"], rows)
    return res


register(Tool(
    id="kymograph", title="Kymograph and velocities", area=AREA, level="routine",
    summary="Build a kymograph along a line and measure particle speeds and directions from track slopes.",
    help="""**What it does.** Samples the intensity along a line (e.g. an axon or a microtubule) in every frame and
stacks the profiles into a distance-vs-time image, the kymograph. Moving particles draw slanted lines whose slope is
their speed; stationary ones draw vertical lines. Velocities are measured automatically from the local orientation.

**When to use it.** Axonal transport of vesicles or mitochondria, microtubule plus-end growth (EB comets), actin
retrograde flow, intraflagellar transport, any directed motion along a 1-D path.

**How it works.** `skimage.measure.profile_line` averages `width` px across the line. On the kymograph K(t, x) the
structure tensor (products of Gaussian derivatives, smoothed) gives the dominant gradient direction; for a pattern
moving as I(x - v t) the gradient points along (1, -v), so v = -tan(theta). Only coherent pixels on tracks (above a
noise threshold after removing the static background) are used. Velocities convert as px/frame x pixel size / frame
interval.

**Pitfalls.** The line must follow the structure (curved paths need a segmented line). Particles that pause, cross
or reverse create mixed orientations; for per-run statistics trace the lines individually. Motion faster than about
2 px/frame looks almost horizontal and is poorly sampled: image faster.

**On the demo data.** Ten particles on a straight neurite: four anterograde (0.7-1.2 px/frame), three retrograde
(0.5-0.8 px/frame) and three stationary; 0.1 um pixels, 0.1 s frames.""",
    input_kind="stack", run=_run, demo=_demo,
    input_help="Multi-page TIFF (t, y, x). Give the line end points in pixels (default: the middle row).",
    params=[
        Param("x0", "Line start x", "float", -1.0, "Start of the line (-1 = default line).", -1, 10000, 1, unit="px"),
        Param("y0", "Line start y", "float", -1.0, "Start of the line (-1 = default line).", -1, 10000, 1, unit="px"),
        Param("x1", "Line end x", "float", -1.0, "End of the line (-1 = default line).", -1, 10000, 1, unit="px"),
        Param("y1", "Line end y", "float", -1.0, "End of the line (-1 = default line).", -1, 10000, 1, unit="px"),
        Param("width", "Line width", "int", 3, "Pixels averaged across the line (wider = less noise, but may "
                                               "include neighbours).", 1, 25, 1, unit="px"),
        Param("px_um", "Pixel size", "float", 0.1, "Physical pixel size.", 0.001, 10, 0.01, unit="um"),
        Param("dt_s", "Frame interval", "float", 0.1, "Time between frames.", 0.001, 1000, 0.01, unit="s"),
        Param("still", "Stationary cut-off", "float", 0.15, "Speeds below this count as stationary.", 0, 2, 0.05,
              unit="px/frame"),
    ],
    references=["Bigun J. & Granlund G.H. (1987) Optimal orientation detection of linear symmetry. Proc. IEEE First "
                "Int. Conf. Computer Vision, 433-438.",
                "Chenouard N., Buisson J., Bloch I., Bastin P. & Olivo-Marin J.-C. (2010) Curvelet analysis of "
                "kymograph for tracking bi-directional particles in fluorescence microscopy images. Proc. IEEE ICIP, "
                "3657-3660.",
                "Mangeol P., Prevo B. & Peterman E.J.G. (2016) KymographClear and KymographDirect: two tools for the "
                "automated quantitative analysis of molecular and cellular dynamics using kymographs. Molecular "
                "Biology of the Cell 27:1948-1957."],
    tags=["kymograph", "axonal transport", "velocity"],
))
