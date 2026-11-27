# Methods and validation

For each tool: the algorithm, its assumptions, and how it was checked on synthetic data with known ground truth.
All numbers below were measured by running the code (demo data, default parameters, seeded generators) on
2026-11-27; the tests in `tests/` assert looser bounds so that they stay robust. Synthetic data are idealised: real
images add aberrations, out-of-focus light, non-uniform labelling and motion, so treat these as best-case figures.

## Preprocessing

### `background`: background subtraction
- **Algorithm.** Light Gaussian pre-smoothing (sigma 2 px), then one of: rolling ball (`skimage.restoration.
  rolling_ball`, Sternberg 1983), grey-scale opening with a disk (the complement of the white top-hat; Serra 1982), or
  a heavy Gaussian blur. Corrected = image - background.
- **Assumptions.** Background varies more slowly than the objects are wide; objects are brighter than background.
- **Validation.** Puncta and small cells on a smooth random background with a gradient (true background known).
  Rolling ball, radius 20: background RMSE 3.3 counts over a ~100-count range, residual offset in empty areas +2.9
  counts, 98.5 % of object signal kept. Top-hat: RMSE 1.8, offset +1.3, 94.8 % kept. Gaussian: RMSE 3.4, offset
  -1.6, 95.3 % kept (it rises into the objects). Without pre-smoothing the ball rests on noise troughs: residual
  offset +24 counts (+6.4 with 1 px smoothing), which is why the default smooths by 2 px.
- **References.** Sternberg (1983) Computer 16:22-34; Serra (1982) Image Analysis and Mathematical Morphology.

### `flatfield`: flat-field and dark-frame correction
- **Algorithm.** `(raw - dark) / (flat - dark) x mean(flat - dark)`, flat smoothed (sigma 2 px). Retrospective mode:
  illumination = heavy Gaussian blur (sigma 40 px) of the image itself.
- **Assumptions.** The flat records the same illumination and detection path as the sample; the response is linear.
- **Validation.** 40 identical nuclei under 55 % vignetting plus a tilt, dark frame with fixed-pattern offset, four
  averaged flats. CV of per-nucleus mean intensity 12.3 % raw, 1.2 % corrected; normalised illumination error 0.004
  RMS (test: corrected CV < 3 %).
- **References.** Model & Burkhardt (2001) Cytometry 44:309-316; Peng et al. (2017) Nat. Commun. 8:14836 (BaSiC).

### `bleach`: photobleaching correction
- **Algorithm.** Subtract the offset (default: 0.5th percentile of the stack), compute the whole-field mean per frame,
  fit `a exp(-t/tau) + c` (or two exponentials) and multiply each frame by `fit(0)/fit(t)`. Alternatives: divide by
  the frame mean (ratio) or histogram-match every frame to frame 0 (`skimage.exposure.match_histograms`).
- **Assumptions.** One global bleaching curve; the biology does not change the mean in the same way.
- **Validation.** Cells bleaching with tau = 30 frames (true half-time 20.8 frames) and a real 8 % oscillation.
  Exponential fit: half-time 23.6 frames with the automatic offset (97 instead of 100), 20.0 frames with the true
  offset; correction error vs the true unbleached mean 2.8 % RMS; oscillation kept (r = 0.98). Ratio and histogram
  methods erase the oscillation (r = -0.03 and -0.12): they are for display, not quantification.
- **References.** Miura (2020) F1000Research 9:1494; Vicente et al. (2007) J. Phys. Conf. Ser. 90:012068.

### `drift`: drift correction
- **Algorithm.** Phase correlation with matrix-multiply DFT upsampling (`skimage.registration.
  phase_cross_correlation`, 0.1 px), against the first frame, the mean of the first five, or the previous frame
  (accumulated). Frames shifted back with linear interpolation.
- **Assumptions.** Rigid translation of the whole field.
- **Validation.** 40 frames, random walk plus trend, up to 19 px: RMS error 0.35 px; time-averaged image sharpness
  (Laplacian energy) up 4.8-fold after correction.
- **References.** Kuglin & Hines (1975); Guizar-Sicairos, Thurman & Fienup (2008) Opt. Lett. 33:156-158.

## Segmentation and measurement

### `nuclei`: threshold + watershed
- **Algorithm.** Gaussian smoothing (1 px), global threshold (Otsu, Li, triangle or Yen), hole filling, small-object
  removal, Euclidean distance transform (smoothed), peaks at least `min_distance` apart as markers, watershed on the
  inverted distance map within the mask.
- **Assumptions.** Nuclei are roughly convex blobs brighter than background; illumination even.
- **Validation.** 34 textured elliptical nuclei, some touching, two DNA contents. Otsu: 36 objects, Dice 0.90,
  object F1 at IoU 0.5 = 0.91, mean IoU 0.83. Li: 34 objects, Dice 0.92, F1 1.00. Triangle: Dice 0.80, F1 0.91. Yen
  fails here (threshold above the dimmer 2N nuclei: 6 objects). Without watershed splitting F1 drops to 0.84 (Otsu).
- **References.** Otsu (1979); Li & Tam (1998); Zack et al. (1977); Beucher & Lantuejoul (1979).

### `measure`: per-object measurements
- **Algorithm.** Segmentation as above; background = median of pixels at least 3 px from any object; per object
  (`skimage.measure.regionprops`): centroid, area, mean, `(mean - background) x area`, max, eccentricity, solidity,
  circularity `4 pi A / P^2`; two groups by 1-D k-means on log integrated intensity.
- **Validation.** On the nuclei demo all 2N/4N calls of matched nuclei are correct (36 objects); integrated intensity
  correlates with true DNA content r = 0.98.
- **References.** Roukos et al. (2015) Nat. Protoc. 10:334-348.

### `puncta`: puncta per cell
- **Algorithm.** Nuclei (Otsu + watershed) expanded by `cell_radius` px without overlap (`expand_labels`); LoG spot
  detection (scale-normalised negative LoG, local maxima above `threshold` x MAD-based SD) inside cells; count per cell.
- **Validation.** 14 cells with 0-25 puncta: recall 0.99, precision 1.00, per-cell count MAE 0.07 puncta.
- **References.** Lindeberg (1998) IJCV 30:79-116; Carpenter et al. (2006) Genome Biol. 7:R100.

## Colocalisation

### `coloc`: Pearson, Manders, Costes
- **Algorithm.** Background (median outside an automatic cell mask) subtracted; statistics only inside cells.
  Pearson's r; total-least-squares fit; Costes thresholds found by lowering the channel-1 threshold along the fit line
  until r of the below-threshold pixels is <= 0; thresholded Manders M1, M2; Costes randomisation with 3 px blocks
  (100 scrambles); Li's ICQ. If the data are not positively correlated, Costes thresholds are undefined and each
  channel's Otsu threshold is used instead (the result says so).
- **Validation.** 60 % of channel-1 puncta paired: r = 0.50, M1 0.58 / M2 0.56 vs true 0.54 / 0.52 (noise-free
  images, 10 % thresholds), Costes P = 1.0. Anti-colocalised scenario: r = -0.04, Costes undefined, M1 = M2 = 0 with the
  fallback thresholds. Random placement: r = 0.07 and Costes P = 1.0, because both channels share a faint diffuse
  cytoplasmic signal: the test detects any correlation, including shared cell shape. ICQ is positive (0.13-0.24) in all
  three scenarios for the same reason; it is not a reliable separator here.
- **References.** Manders et al. (1993) J. Microsc. 169:375-382; Costes et al. (2004) Biophys. J. 86:3993-4003;
  Li et al. (2004) J. Neurosci. 24:4070-4081; Dunn et al. (2011) Am. J. Physiol. Cell Physiol. 300:C723-C742.

### `object_coloc`: nearest-neighbour object colocalisation
- **Algorithm.** LoG detection and intensity-weighted centroids per channel; optional global shift = median vector of
  near pairs, kept only if it raises the paired fraction by > 0.05; nearest-neighbour distances (k-d tree); fraction
  within `r_max`; null model = channel-2 objects placed uniformly in the cell mask (50 repeats).
- **Validation.** Demo with a 216 nm chromatic offset: paired fraction 0.57 vs true 0.59, chance 0.07; without shift
  correction 0.46. Random scenario: observed 0.067 vs chance 0.067; anti scenario: 0.0.
- **References.** Lachmanovich et al. (2003) J. Microsc. 212:122-131; Bolte & Cordelieres (2006) J. Microsc.
  224:213-232; Lagache et al. (2013) PLoS ONE 8:e80914.

## Dynamics: FRAP and kymographs

### `frap`: exponential recovery
- **Algorithm.** Bleach frame = largest drop; Phair double normalisation; fit `F0 + A(1 - exp(-k t))` and a two-phase
  version (bounded non-negative amplitudes); `auto` takes the double only if AIC drops by > 10. Mobile fraction
  `A / (1 - F0)`; t1/2 = ln2/k (single) or numerically from the fitted curve (double).
- **Validation.** k = 0.15 /s, mobile 0.70, 0.3 %/frame acquisition bleaching: mobile fraction 0.702, t1/2 4.51 s
  (true 4.62 s), single model chosen. Single normalisation (no reference) gives 0.50 and 2.2 s, showing why the
  reference matters. A two-phase simulation is recognised as double (test).
- **References.** Axelrod et al. (1976) Biophys. J. 16:1055-1069; Phair et al. (2004) Methods Enzymol. 375:393-414;
  Sprague et al. (2004) Biophys. J. 86:3473-3495.

### `frap_diffusion`: Soumpasis
- **Algorithm.** Bleach ROI = half-maximum region of (pre - first post-bleach), equivalent radius w; far field as
  reference; fit `F0 + (Finf - F0) [I0(2 tau_D/t) + I1(2 tau_D/t)] exp(-2 tau_D/t)` using scaled Bessel functions
  (`scipy.special.i0e`, `i1e`); `D = w^2 / (4 tau_D)`.
- **Assumptions.** Instantaneous uniform circular bleach, free 2-D diffusion, infinite reservoir.
- **Validation.** Exact Fourier-space simulation, D = 1 um^2/s, w = 1.5 um: D = 0.946 (w estimated 1.486 um); AIC
  favours Soumpasis over a single exponential by 251. D = 0.5 is recovered within 12 % (test).
- **References.** Soumpasis (1983) Biophys. J. 41:95-97; Kang et al. (2012) Traffic 13:1589-1600.

### `kymograph`: kymograph and velocities
- **Algorithm.** `skimage.measure.profile_line` (width-averaged) per frame; static background removed with a 15 px
  running median along the line; structure tensor of the kymograph (Gaussian derivatives sigma 1, window 2.5) gives
  the orientation theta and v = -tan(theta) px/frame; pixels on tracks with coherence > 0.3 are summarised.
- **Validation.** 4 anterograde, 3 retrograde and 3 stationary particles: median per-particle speed error 0.010 um/s
  (speeds 0.05-0.12 um/s, i.e. 0.5-1.2 px/frame); the fastest particle (1.2 px/frame) is underestimated by ~9 %.
- **References.** Bigun & Granlund (1987); Chenouard et al. (2010) ICIP; Mangeol et al. (2016) Mol. Biol. Cell
  27:1948-1957.

## Calcium imaging

### `ca_traces`: ROIs and dF/F
- **Algorithm.** Remove slow trends (31-frame running mean) and the common field signal (regression of every pixel on
  the global mean trace); local correlation image (Smith & Hausser 2010); Otsu + watershed ROIs. Traces = ROI mean
  minus offset minus `neuropil` x annulus (2-8 px out, other ROIs excluded). F0 = running 10th percentile over
  `window_s`, smoothed; dF/F = (F - F0)/F0.
- **Validation.** 14 cells (10 active) with transients, a fluctuating haze, bleaching and shot noise: 10/10 active
  cells found, no false ROIs; median correlation of dF/F with the truth 0.991 (0.941 with neuropil coefficient 0).
  Without removing the common signal, the haze made every pixel correlate (background correlation 0.62) and only 7
  of 10 active cells were found; this is why the step is there.
- **References.** Smith & Hausser (2010) Nat. Neurosci. 13:1144-1149; Pachitariu et al. (2017) bioRxiv 061507; Jia et
  al. (2011) Nat. Protoc. 6:28-35.

### `ca_events`: event detection and kinetics
- **Algorithm.** dF/F with running-percentile F0 (raw input). Gaussian smoothing (0.1 s). Baseline noise from the
  values below the median. Derivative detector: peaks of the smoothed derivative above `k_on` MAD-SDs; onset found by
  walking back down the derivative's rising flank (stopping at a valley, which separates bursts); accepted if the
  peak is `k_on` baseline SDs above baseline and the trace stays above baseline + `k_off` SD for 0.3 s. Threshold
  detector: hysteresis `k_off`/`k_on`. Onset time = half-amplitude crossing, interpolated. Kinetics: amplitude on a
  3-frame running mean, 10-90 % rise, exponential decay to the next event, FWHM, area.
- **Validation.** 8 traces x 90 s at 10 Hz, 54 events including bursts (0.4-1.2 s apart) and small events (~4 x
  noise): derivative detector precision 1.00, recall 0.85, F1 0.92, median onset error 52 ms; hysteresis detector
  recall 0.70 (bursts merge). Misses are mainly the third event of bursts and the smallest events. On pure noise the
  derivative detector gave 0 events in 2000 s, the hysteresis detector 7 (0.2/min). A single clean transient's
  onset, amplitude and decay tau are recovered within 0.1 s, 15 % and 15 % (test).
- **References.** Grienberger & Konnerth (2012) Neuron 73:862-885; Chen et al. (2013) Nature 499:295-300; Canny (1986)
  IEEE TPAMI 8:679-698.

### `ca_spikes`: OASIS deconvolution
- **Algorithm.** AR(1) model; g and noise SD from the autocovariance (log-linear fit over lags 1-5; noise^2 =
  acov(0) - acov(1)/g) unless tau is given; thresholded OASIS (pool-adjacent-violators, exact, O(T)) with
  s_min = 2 noise SDs; baseline re-estimated as mean(y - c) three times.
- **Validation.** 5 neurons, 0.3-2.5 Hz Poisson spikes, 30 Hz, tau 0.5 s, noise SD 0.1 (amplitude 0.4): median
  correlation with the true spike train (50 ms Gaussian smoothing) 0.988; 336 inferred vs 349 true spikes. Estimated
  tau 0.36-0.57 s (median 0.42 s): short by ~15 %; giving tau = 0.5 gives a similar correlation (0.982). On a noise-free
  trace OASIS returns the exact spikes (test).
- **References.** Vogelstein et al. (2010) J. Neurophysiol. 104:3691-3704; Friedrich, Zhou & Paninski (2017) PLoS
  Comput. Biol. 13:e1005423; Berens et al. (2018) PLoS Comput. Biol. 14:e1006157.

## Restoration and spectroscopy

### `deconv`: Richardson-Lucy (+ TV)
- **Algorithm.** FFT convolution (circular); RL multiplicative update with a constant background; optional TV term
  (Dey et al. 2006) dividing the update by `1 - lambda div(grad u/|grad u|)`. PSF: 2-D Airy `[2 J1(v)/v]^2` (3x
  oversampled) or Gaussian sigma = 0.21 lambda/NA.
- **Validation.** Beads, filaments and a ring, Airy PSF (NA 1.0, 600 nm, 50 nm px), ~50 photons peak, background 10;
  automatic background 9.4. 50 iterations: bead FWHM 332 to 156 nm; two beads 300 nm apart (dip 0.01 in the noise-free
  blurred image) show a 0.35 dip (this noise draw; over 30 draws 0.16-0.51 for 10-90 %, median 0.39, lowest 0.06,
  and 0.41-0.57 at 150 photons, so the dip is noise-limited at 50 photons); relative error vs the (infinitely sharp) truth 0.58. The error is still
  decreasing at 150 iterations for this sparse scene (FWHM 138 nm, dip 0.63, error 0.53), so the demo does not show
  semi-convergence at the default background. TV (0.005) smooths noise but raises the error here (0.62; FWHM 171 nm);
  it helps extended, piecewise-smooth objects more than beads. With a 2x too-low background estimate (5th percentile of the raw image) the
  results were clearly worse (FWHM 243 nm), so the background matters.
- **References.** Richardson (1972) JOSA 62:55-59; Lucy (1974) AJ 79:745-754; Dey et al. (2006) Microsc. Res. Tech.
  69:260-266; Zhang, Zerubia & Olivo-Marin (2007) Appl. Opt. 46:1819-1829.

### `denoise`: Noise2Self calibration
- **Algorithm.** Optional Anscombe transform; for each parameter in a 9-value grid, the J-invariant version of the
  denoiser (3x3 interleaved masks, masked pixels replaced by the mean of their 4 neighbours) gives the self-supervised
  loss; the minimiser is applied to the full image; unbiased inverse Anscombe (closed-form approximation).
- **Validation.** Cell scene at ~12 photons peak: PSNR 18.2 dB noisy, 28.5 dB after TV denoising; the self-supervised
  choice equals the oracle choice (lowest true MSE) for TV, non-local means and Gaussian. Without the Anscombe step TV
  reached 29.0 dB on this image (the transform is not always a gain at these counts).
- **References.** Batson & Royer (2019) ICML (PMLR 97):524-533; Krull et al. (2019) CVPR; Makitalo & Foi (2011) IEEE
  TIP 20:99-109; Rudin, Osher & Fatemi (1992) Physica D 60:259-268; Buades et al. (2005) CVPR.

### `unmix`: spectral unmixing
- **Algorithm.** Reference spectra from a skewed-Gaussian emission model at the given peaks, or NMF (scikit-learn,
  brightest 30 % of pixels); abundances by least squares, with NNLS (`scipy.optimize.nnls`) for pixels where any
  component would be negative.
- **Validation.** GFP-, YFP- and RFP-like dyes (510/530/600 nm), 13 channels: correlation with true abundance 0.989
  (model spectra), 0.972 (NMF spectra), vs 0.829 when each dye's peak channel is used directly; spectra condition
  number 4.2.
- **References.** Zimmermann, Rietdorf & Pepperkok (2003) FEBS Lett. 546:87-92; Lawson & Hanson (1974); Lee & Seung
  (1999) Nature 401:788-791.

### `fret`: sensitised emission
- **Algorithm.** Background per 3-image set from the darkest 20 % of the summed signal; d = slope DA/DD in donor-only
  cells, a = slope DA/AA in acceptor-only cells (brightest half of pixels, through the origin); `Fc = DA - a AA - d DD`;
  `E = Fc / (Fc + G DD)` per pixel and per cell (sums).
- **Validation.** 12 cells, E 0.05-0.45, stoichiometry varying 0.3-3: d = 0.444 and a = 0.124 estimated (true 0.45,
  0.12); per-cell E mean absolute error 0.002 (r = 0.9999). An earlier per-channel background (darkest pixels of each
  channel) overestimated a by 22 % and gave an E error of 0.02, so the shared background region matters.
- **References.** Gordon et al. (1998) Biophys. J. 74:2702-2713; Zal & Gascoigne (2004) Biophys. J. 86:3923-3939;
  Forster (1948) Ann. Phys. 437:55-75.

### `flim`: phasor analysis
- **Algorithm.** g, s at the laser frequency over bin centres; calibration by rotation and scaling from a reference
  of known lifetime (or given phase/modulation); two lifetimes from where the photon-weighted principal axis of the
  phasor cloud meets the semicircle (or given); photon fraction by projection onto the line between them.
- **Validation.** 0.6 + 3.0 ns mixture, 64 bins over 12.5 ns, Gaussian IRF (0.3 ns FWHM), 300-1500 photons, 4.0 ns
  reference: lifetimes 0.61 and 3.02 ns; per-pixel fraction RMS error 0.045. Pure single-exponential phasors land on
  the semicircle and mixtures on the line exactly (tests).
- **References.** Digman et al. (2008) Biophys. J. 94:L14-L16; Redford & Clegg (2005) J. Fluoresc. 15:805-815;
  Stringari et al. (2011) PNAS 108:13582-13587.
