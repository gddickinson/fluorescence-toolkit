"""Tool modules. Importing this package registers every tool (see registry.py).

- background.py  background (rolling ball / top-hat), flatfield
- timeseries.py  bleach (photobleaching correction), drift (phase correlation)
- segment.py     nuclei (threshold + watershed)
- measure.py     measure (per-object table, DNA content), puncta (puncta per cell)
- coloc.py       coloc (Pearson / Manders / Costes), object_coloc (nearest neighbours)
- frap.py        frap (exponential recovery), frap_diffusion (Soumpasis)
- kymograph.py   kymograph (structure-tensor velocities)
- calcium.py     ca_traces (movie -> ROIs -> dF/F)
- ca_events.py   ca_events (event detection and kinetics)
- spikes.py      ca_spikes (OASIS deconvolution)
- restore.py     deconv (Richardson-Lucy, TV), denoise (Noise2Self calibration)
- spectral.py    unmix (NNLS / NMF), fret (sensitised emission)
- flim.py        flim (phasor analysis)
"""
from . import background, timeseries, segment, measure, coloc, frap, kymograph  # noqa: F401
from . import calcium, ca_events, spikes, restore, spectral, flim  # noqa: F401
