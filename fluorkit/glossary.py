"""Glossary shown on the Glossary page and used for tooltips on terms (keep entries one or two sentences)."""
GLOSSARY = {
    "Abbe limit": "Smallest resolvable period in a light microscope, about lambda / (2 NA): ~200-300 nm for visible "
                  "light.",
    "AIC": "Akaike information criterion: goodness of fit penalised by the number of parameters; lower is better, "
           "differences > 10 are decisive.",
    "Anscombe transform": "2 sqrt(x + 3/8): makes Poisson (photon) noise roughly constant with SD 1, so methods "
                          "designed for Gaussian noise can be used.",
    "AR(1) model": "Autoregressive model of order 1: c_t = g c_(t-1) + s_t; describes a calcium signal that jumps at "
                   "each spike and decays exponentially.",
    "Background": "Signal not from the structure of interest: camera offset, autofluorescence, out-of-focus haze.",
    "Bleed-through": "Emission of one fluorophore detected in another fluorophore's channel (also crosstalk).",
    "Camera offset": "The value a camera pixel reports with no light (often 100 counts); subtract it before ratios.",
    "Coefficient of variation": "SD divided by the mean; a unit-free measure of spread.",
    "Correlation image": "Each pixel's mean temporal correlation with its neighbours; active cells stand out because "
                         "their pixels fluctuate together.",
    "Costes threshold": "Automatic colocalisation thresholds below which the two channels no longer correlate.",
    "Costes randomisation": "Significance test: scramble one channel in PSF-sized blocks many times and see how often "
                            "chance gives as high a correlation.",
    "Deconvolution": "Computationally reversing the blur of the PSF to restore contrast and detail.",
    "dF/F": "(F - F0) / F0: fluorescence change relative to the resting baseline, the standard calcium read-out.",
    "Dice coefficient": "Overlap of two masks, 2|A and B| / (|A| + |B|); 1 = identical.",
    "Diffusion coefficient": "D, the mean squared displacement per unit time / 4 in 2-D (um^2/s); sets how fast "
                             "molecules spread.",
    "Double normalisation": "FRAP normalisation by both the pre-bleach intensity and a reference region, correcting "
                            "acquisition bleaching (Phair et al.).",
    "Drift": "Slow movement of the sample or stage during a time-lapse.",
    "F0": "Baseline (resting) fluorescence used to compute dF/F.",
    "Flat-field": "Image of a uniform sample that records the illumination pattern, used to correct shading.",
    "FLIM": "Fluorescence lifetime imaging microscopy: images of how long fluorophores stay excited (ns).",
    "FRAP": "Fluorescence recovery after photobleaching: bleach a region, watch fluorescence return as unbleached "
            "molecules move in.",
    "FRET": "Forster resonance energy transfer: non-radiative transfer from a donor to an acceptor within ~10 nm; "
            "reports molecular proximity.",
    "FWHM": "Full width at half maximum: width of a peak (or of a transient in time) at half its height.",
    "G factor": "In FRET, the ratio of sensitised acceptor emission to the donor emission lost to transfer.",
    "Ground truth": "The known correct answer for synthetic data, used to measure how well a method works.",
    "Integrated intensity": "Background-subtracted intensity summed over an object; proportional to the amount of "
                            "dye (e.g. DNA content).",
    "IoU": "Intersection over union of two objects; > 0.5 is the usual threshold for a match.",
    "IRF": "Instrument response function: the measured shape of an infinitely short light pulse; it blurs decays.",
    "J-invariance": "A denoiser is J-invariant if each output pixel ignores its own noisy input; enables "
                    "self-supervised tuning (Noise2Self).",
    "Kymograph": "Distance-versus-time image along a line; moving particles draw slanted lines.",
    "LoG": "Laplacian of Gaussian: a filter that responds strongly to round bright spots of a chosen size.",
    "MAD": "Median absolute deviation: a noise estimate that ignores outliers (x 1.4826 ~ standard deviation).",
    "Manders coefficients": "M1 = fraction of channel-1 signal where channel 2 is present; M2 the reverse.",
    "Mobile fraction": "Share of molecules that exchange within a FRAP experiment's time window.",
    "NA": "Numerical aperture of the objective, n sin(theta); higher NA = finer resolution and more light.",
    "Neuropil": "Out-of-focus fluorescence from surrounding processes that contaminates cell ROIs in calcium "
                "imaging.",
    "NMF": "Non-negative matrix factorisation: splits data into non-negative parts, used to find spectra blindly.",
    "NNLS": "Non-negative least squares: a least-squares fit in which every coefficient must be >= 0.",
    "OASIS": "Fast exact algorithm for non-negative deconvolution of calcium traces into spikes.",
    "Otsu threshold": "Global threshold that best separates an image histogram into two classes.",
    "Pearson's r": "Linear correlation of two channels' pixel intensities, from -1 to 1.",
    "Phase correlation": "Registration method: the inverse FFT of the normalised cross-power spectrum peaks at the "
                         "shift between two images.",
    "Phasor": "A lifetime decay mapped to two numbers (g, s); single lifetimes lie on a semicircle, mixtures on lines "
              "between them.",
    "Photobleaching": "Irreversible loss of fluorescence under illumination.",
    "PSF": "Point-spread function: the image of a single point source; its width sets the resolution.",
    "PSNR": "Peak signal-to-noise ratio in dB, a standard image-quality measure against a reference.",
    "Richardson-Lucy": "Iterative maximum-likelihood deconvolution for Poisson noise.",
    "ROI": "Region of interest: the pixels measured for one object (e.g. a cell).",
    "Rolling ball": "Background estimate traced by a ball rolled under the intensity surface.",
    "Sensitised emission": "Acceptor fluorescence caused by FRET from the donor (measured in the FRET channel after "
                           "corrections).",
    "Soumpasis model": "Exact FRAP recovery curve for 2-D diffusion into a uniformly bleached disc.",
    "Spectral unmixing": "Separating the contributions of fluorophores with overlapping emission spectra.",
    "Structure tensor": "Matrix of smoothed gradient products that gives the dominant local orientation.",
    "t1/2": "Half-time of recovery (FRAP) or decay: time to reach half the total change.",
    "TCSPC": "Time-correlated single-photon counting: records each photon's arrival time after the laser pulse.",
    "Top-hat": "Image minus its morphological opening: keeps bright features smaller than the structuring element.",
    "Total variation": "Sum of gradient magnitudes; penalising it favours piecewise-smooth images (TV regularisation).",
    "Watershed": "Segmentation that floods an image from markers; used to split touching nuclei.",
}
