"""Input loaders: bytes (an upload or a file) -> the data a tool's `run` expects, chosen by the tool's `input_kind`.

Kinds:  image  -> 2-D float array (first plane / channel of a TIFF, PNG or JPEG)
        stack  -> 3-D float array (t or z, y, x) from a multi-page TIFF
        volume -> same as stack (z, y, x); tools document the voxel size parameter they need
        channels -> 3-D float array (c, y, x): a multi-channel image (multi-page TIFF, one page per channel, or an
                  RGB / (y, x, c) image with up to 4 channels moved to the front)
        table  -> pandas DataFrame from CSV / TSV
        traces -> dict {t, names, F}: CSV/TSV with a time column (time, t, time_s or frame) and one column per ROI
        text   -> str (FASTA, VCF, PDB, ... parsed by the tool itself)
        none   -> no upload (the tool simulates or uses only parameters)
Projects add kinds here (one function each) and list them in KINDS.
"""
from __future__ import annotations

import io as _io
from pathlib import Path

import numpy as np

MAX_UPLOAD = 200 * 1024 * 1024


def _tiff(data: bytes) -> np.ndarray:
    import tifffile
    return tifffile.imread(_io.BytesIO(data)).astype(np.float32)


def _raster(data: bytes, name: str) -> np.ndarray:
    if name.lower().endswith((".tif", ".tiff")):
        return _tiff(data)
    from PIL import Image
    im = Image.open(_io.BytesIO(data))
    return np.asarray(im.convert("F") if im.mode not in ("I;16", "I") else im, dtype=np.float32)


def load_image(data: bytes, name: str = "") -> np.ndarray:
    a = _raster(data, name)
    while a.ndim > 2:  # first plane; an RGB(A) last axis becomes its first channel
        a = a[..., 0] if a.shape[-1] in (3, 4) and a.ndim == 3 and a.shape[0] > 4 else a[0]
    return a


def load_stack(data: bytes, name: str = "") -> np.ndarray:
    a = _raster(data, name)
    if a.ndim == 2:
        a = a[None]
    while a.ndim > 3:
        a = a[:, 0]
    return a


def load_channels(data: bytes, name: str = "") -> np.ndarray:
    a = _raster(data, name)
    if a.ndim == 2:
        return a[None]
    while a.ndim > 3:
        a = a[0]
    if a.shape[-1] <= 4 < a.shape[0]:
        a = np.moveaxis(a, -1, 0)
    return a


def load_traces(data: bytes, name: str = "") -> dict:
    df = load_table(data, name)
    cols = [c for c in df.columns if str(c).strip().lower() in ("time", "t", "time_s", "frame")]
    if not cols:
        raise ValueError("traces file needs a time column named time, t, time_s or frame")
    roi = [c for c in df.columns if c != cols[0] and np.issubdtype(df[c].dtype, np.number)]
    if not roi:
        raise ValueError("traces file has no numeric ROI columns")
    return {"t": df[cols[0]].to_numpy(float), "names": [str(c) for c in roi], "F": df[roi].to_numpy(float).T}


def load_table(data: bytes, name: str = ""):
    import pandas as pd
    sep = "\t" if name.lower().endswith((".tsv", ".txt")) else ","
    return pd.read_csv(_io.BytesIO(data), sep=sep)


def load_text(data: bytes, name: str = "") -> str:
    return data.decode("utf-8", errors="replace")


KINDS = {"image": load_image, "stack": load_stack, "volume": load_stack, "channels": load_channels,
         "table": load_table, "traces": load_traces, "text": load_text}


def load(kind: str, data: bytes, name: str = ""):
    if kind == "none":
        raise ValueError("this tool takes no input file")
    if kind not in KINDS:
        raise ValueError(f"no loader for input kind {kind!r}")
    if len(data) > MAX_UPLOAD:
        raise ValueError("file too large (limit 200 MB)")
    return KINDS[kind](data, name)


def load_path(kind: str, path: str | Path):
    p = Path(path)
    return load(kind, p.read_bytes(), p.name)
