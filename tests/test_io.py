"""Input loaders for the kinds this toolkit adds (channels, traces), tested on small generated files."""
import io

import numpy as np
import pytest
import tifffile

from fluorkit import io as fio


def _tiff(arr):
    buf = io.BytesIO()
    tifffile.imwrite(buf, arr)
    return buf.getvalue()


def test_channels_pages_and_last_axis():
    a = np.random.default_rng(0).random((3, 20, 30)).astype(np.float32)
    assert fio.load("channels", _tiff(a), "x.tif").shape == (3, 20, 30)
    b = np.moveaxis(a, 0, -1)
    assert fio.load("channels", _tiff(b), "x.tif").shape == (3, 20, 30)
    assert fio.load("channels", _tiff(a[0]), "x.tif").shape == (1, 20, 30)


def test_traces_csv():
    csv = b"time,roi_1,roi_2\n0,1,2\n0.1,1.5,2.5\n0.2,1.0,2.0\n"
    d = fio.load("traces", csv, "t.csv")
    assert d["names"] == ["roi_1", "roi_2"] and d["F"].shape == (2, 3)
    assert np.allclose(d["t"], [0, 0.1, 0.2])
    with pytest.raises(ValueError):
        fio.load("traces", b"a,b\n1,2\n", "t.csv")


def test_traces_roundtrip_from_ca_traces_table():
    from fluorkit import registry
    res = registry.get("ca_traces").execute()
    tbl = next(b for b in res.to_dict()["blocks"] if b["type"] == "table" and b["title"].startswith("dF/F"))
    lines = [",".join(tbl["columns"])] + [",".join(str(v) for v in r) for r in tbl["rows"]]
    d = fio.load("traces", "\n".join(lines).encode(), "x.csv")
    out = registry.get("ca_events").execute(d, {"input_is": "dff"})
    assert any(m["label"] == "Events" for m in out.metrics)
