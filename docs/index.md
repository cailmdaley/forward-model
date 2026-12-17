<p align="center"><img src="assets/header.svg" alt="narcissus: a flower leaning over water, its reflection made of noisy pixels" width="100%"></p>

# narcissus

`narcissus` is a differentiable JAX toolbox for forward-modelling galaxy surveys, from cosmological parameters and matter shells on the lightcone to lensed galaxies, observing systematics, synthetic-source injection, and measured catalogues.
Built for UNIONS 3×2pt and Euclid × CMB lensing analyses, every module is a composable function validated against an established code, an analytic limit, or survey data.

- **GLASS parity:** float64 map-for-map agreement ($10^{-14}$ to $10^{-11}$ relative RMS) with exact reverse-mode gradients through 1.3 million latent modes ([against GLASS](validation/glass.md)).
- **Speed and memory:** 6.6× to 8.0× faster than GLASS from seed to full-sky HEALPix shear maps at `nside` 1024 to 4096 on 32 cores, and 11.6× to 14.3× faster in `float32` harmonic mode using 26% to 46% of GLASS's peak memory when streamed ([speed](validation/speed.md)).
- **Non-Limber spectra:** $\Delta\chi^2 = 0.54$ on the LSST DESC N5K benchmark in 43 ms on one core and 4.3 ms on an NVIDIA A100 slice ([angular spectra](validation/landscape/spectra.md)).
- **Field benchmarks:** ten head-to-head stage comparisons covering accuracy, speed, and memory against GLASS, FLASK, CCL, NaMaster, Dorian, `pmwd`, `jax-fli`, `decasu`, GalSBI (`edelweiss`), SkyPy, and `diffsky` ([against the field](validation/landscape.md)).

Start with the design, then open the page of the tool you need.
Every tool page follows the same four parts: what it does, how to call it, what it was checked against, and its limits.

## Design

- [Design](design.md): the toolbox architecture, the data contracts between tools, and the role of differentiability.

## Tools

Each stage of the forward model is a subpackage; a tool is a module in it.

**Contracts** (`narcissus.contracts`): the data formats the stages exchange.

- [`contracts`](tools/contracts.md): sky fields, truth and measured catalogues, survey conditions and the matched table.

**Cosmology** (`narcissus.cosmology`): from cosmological parameters to power spectra.

- [`theory`](tools/theory.md): shell power spectra.
- [`spectra`](tools/spectra.md): the tomographic 3×2pt and 6×2pt theory data vector, without the Limber approximation.

**Fields** (`narcissus.fields`): matter shells on the lightcone, and the lensing, alignment and CMB-lensing fields they source.

- [`sht`](tools/sht.md): spherical harmonic transforms on HEALPix maps, Gauss-Legendre grids and arbitrary points.
- [`lognormal`](tools/lognormal.md): matter shells.
- [`nbody`](tools/nbody.md): matter shells from 2LPT and particle-mesh lightcones.
- [`condition`](tools/condition.md): realisations constrained by data.
- [`lensing`](tools/lensing.md): convergence and shear.
- [`raytrace`](tools/raytrace.md): full-sky multi-plane ray tracing and lensed galaxy positions.
- [`alignments`](tools/alignments.md): NLA and TATT intrinsic alignments on matter shells and catalogues.
- [`baryons`](tools/baryons.md): differentiable baryonic feedback (`BCemu`, $A_{\rm mod}$, HMcode-2020) on spectra and shells.
- [`cmb`](tools/cmb.md): the observed CMB-lensing map.

**Galaxies** (`narcissus.galaxies`): positions, properties and shapes of the objects on the lightcone.

- [`clustering`](tools/clustering.md): clustered galaxy positions and redshifts from matter shells (exact sub-pixel positions, quadratic/tidal bias, HOD, RSD, per-galaxy lensing, CPU/GPU draw).
- [`population`](tools/population.md): differentiable multi-band galaxy, star, and quasar population model with photometric noise and spectroscopic selection.
- [`sources`](tools/sources.md): higher-order source-sample shear effects (reduced shear, magnification bias, source clustering, density-dependent shear bias).
- [`catalog`](tools/catalog.md): shear at galaxy positions.

**Survey** (`narcissus.survey`): observing conditions, the selection they cause, and the catalogue-level observation model.

- [`skymaps`](tools/skymaps.md): depth, seeing, extinction and footprint maps, and randoms.
- [`selection`](tools/selection.md): observing-condition imprints on a galaxy sample, including template contamination, physically derived selection, expected spectra, and randoms.
- [`transfer`](tools/transfer.md): pure-JAX emulator of survey detection, measured photometry, shapes, and shear response trained on synthetic-source injections.
- [`surveys`](tools/surveys.md): loaders for UNIONS tiles, exposures and PSF models, site metadata, Legacy Surveys CCD tables and Gaia stars.

**Images** (`narcissus.images`): from a truth catalogue to survey pixels.

- [`sampling`](tools/sampling.md): paired truth catalogues for a UNIONS tile.
- [`psf`](tools/psf.md): focal-plane `fp6`, atmospheric `gp8`, Piff/PSFEx wrappers, and physical `psf_true` simulations.
- [`images`](tools/images.md): images, injected into real exposures and coadded.

**Measure** (`narcissus.measure`): from pixels to a measured catalogue matched to the truth, and the calibration it gives.

- [`measure`](tools/measure.md): SExtractor, ShapePipe, metadetect, Tractor, and genshear, matched back to the truth.
- [`neighbours`](tools/neighbours.md): neighbour masks, and the companions a detection catalogue failed to deblend.
- [`response`](tools/response.md): shear response split into its shear and selection parts.
- [`blending`](tools/blending.md): joint shear-bias and effective-$n(z)$ calibration from redshift-sliced runs.

**Redshift** (`narcissus.redshift`): redshift distributions from photometry and from clustering.

- [`calibration`](tools/calibration.md): SOMs, direct and two-SOM calibration, 3sDir, and weak-lensing modes.
- [`redshift_clustering`](tools/redshift_clustering.md): clustering-redshift estimator and marginalised $n(z)$ likelihood.
- [`frostz`](tools/frostz.md): differentiable template-fitting SED/photo-$z$ forward model with geometric volume prior and smooth tomographic $n(z)$, plus tomographic weights from any code's $p(z)$ and their correlated shot noise.

**Full shape** (`narcissus.fullshape`): three-dimensional clustering in redshift space.

- [`fullshape`](fullshape.md): 3D redshift-space galaxy clustering, covering 1-loop EFTofLSS ([`eft`](tools/fullshape_eft.md)), survey window / wide-angle / photo-$z$ smearing ([`window`](tools/fullshape_window.md)), 3D estimators and covariance ([`estimators`](tools/fullshape-estimators.md)), differentiable 3D RSD mocks ([`mocks`](tools/fullshape-mocks.md)), and joint 3D×2D lensing (`joint`).

The [API reference](api/contracts.md) holds the docstrings of the public functions and classes, one page per subpackage.

## Validation

- [Against the field](validation/landscape.md): each stage measured against the established codes for accuracy, wall time, memory, and capability.
- [Against GLASS](validation/glass.md): map-for-map and ensemble agreement of the lightcone.
- [Speed](validation/speed.md) and [scaling](validation/scaling.md): from a random seed to a full-sky shear map 6.6 to 8.0 times faster than GLASS at `nside` 1024 to 4096; wall time and memory up to `nside = 8192`.
- [Gradients](validation/gradients.md): every differentiable function against finite differences.
- [3×2pt closure to cosmology](validation/closure.md): 64 UNIONS-scale mock catalogues measured with NaMaster and fitted with `spectra` return all seven parameters within $0.13\sigma$; $S_8$ intervals undercover (56%/84%) because the Gaussian covariance misses the lognormal correlations between shear multipoles, and omitting magnification or the depth-weighted mask makes the fit fail.
- [Born against ray tracing](validation/raytrace.md): where the Born approximation holds (two-point statistics) and where it does not (skewness and PDF at $z = 2$, and painting positions).
- [Massive neutrinos](validation/neutrinos.md): total-matter lensing shells and the cost of approximating them with cold dark matter and baryons alone.
- [DES Y6 source redshifts](validation/des-y6.md): real-sky SOMPZ, transfer-weight ablations, 3sDir, and WL-modes on public DES Y6 data.
- [Selection on the DESI Legacy Imaging footprint](validation/selection.md): expected spectra against contaminated mocks, the physical selection against DESI ELG density trends, randoms, and closure with the field's mitigation codes.
- [UNIONS photometry and HATS spec-z](validation/unions-photometry.md): real-sky SOM direct calibration, zero-point gradients, WL-modes, and SDSS/DESI clustering redshifts on 199 deg² of UNIONS DR6.

## Development

- [Development](development.md): environment setup, running tests and validation on a cluster, and adding a tool.
