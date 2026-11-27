"""Fluorescence Image Analysis Toolkit.

Widefield and confocal fluorescence analysis: background, shading and bleach correction, segmentation,
colocalisation, FRAP, calcium imaging, deconvolution, self-supervised denoising, spectral unmixing, FRET and FLIM.

Modules:
- registry.py      Param, Tool, register(), get(), all_tools(): the tool registry everything else reads
- results.py       Result (metrics, images, tables, plots, notes; save to a folder)
- render.py        arrays -> PNG data URLs (colour maps, label colours, composites)
- io.py            input loaders by kind (image, stack, channels, table, traces, text)
- synth*.py        synthetic data with ground truth (cells, coloc, dynamics, calcium, optics, FRET/FLIM)
- core_*.py        method maths shared by tools (seg, spots, fit, coloc, frap, calcium, events, oasis, restore,
                   spectral)
- tools/           one module per group of tools; importing it registers them
- glossary.py, workflows.py   Glossary terms and worked workflows
- cli.py           `python -m fluorkit list | help TOOL | run TOOL [FILE]`
- web/             FastAPI app + static front end (`python run_web.py`)
"""
__version__ = "0.1.0"
