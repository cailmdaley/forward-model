<p align="center"><img src="assets/header.svg" alt="narcissus: a flower leaning over water, its reflection made of noisy pixels" width="100%"></p>

# narcissus

`narcissus` is a toolbox for forward-modeling any piece of a cosmology analysis, from matter fields and galaxy catalogs to raw images and summary statistics.
We wrote it in JAX, so you can take gradients through every differentiable stage.
Each tool is a plain function with explicit inputs and outputs.
We check each tool against an established code, an analytic limit, or survey data.

`narcissus` draws a lognormal lightcone and lenses it 6.6 to 8.0 times faster than GLASS, from a random seed to a full-sky shear map at `nside` 1024 to 4096 on 32 CPU cores, and its maps match GLASS's to floating-point precision.
If you stream the shells in single precision, `narcissus` runs 11 to 14 times faster than GLASS in 26% to 46% of its peak memory.
For the conditions behind these numbers, see [benchmarks and references](benchmarks.md).

Start with the [design](design.md), then open the page of the tool you need.
Every tool page has the same four parts: what the tool does, how to call it, how we validated it, and its limitations.

## Tools

`narcissus` has eight forward-modeling components, one subpackage each.
Each tool is a module in its component's subpackage.
The components exchange data through shared typed interfaces, which the [`contracts`](tools/contracts.md) module defines: sky fields, truth and measured catalogs, survey conditions, and the matched table.

**Cosmology** (`narcissus.cosmology`): from cosmological parameters to power spectra.

- [`theory`](tools/theory.md): shell power spectra.
- [`spectra`](tools/spectra.md): the tomographic 3×2pt and 6×2pt theory data vector, without the Limber approximation.

**Fields** (`narcissus.fields`): matter shells on the lightcone, and the lensing, alignment, and CMB-lensing fields derived from them.

- [`sht`](tools/sht.md): spherical harmonic transforms on HEALPix maps, Gauss-Legendre grids, and arbitrary points.
- [`lognormal`](tools/lognormal.md): correlated lognormal matter shells.
- [`gptg`](tools/gptg.md): generalized point-transformed Gaussian shells with two independent tails.
- [`extend`](tools/extend.md): conditional high-redshift extension of matter shells to last scattering.
- [`nbody`](tools/nbody.md): matter shells from 2LPT and particle-mesh lightcones.
- [`condition`](tools/condition.md): realizations constrained by data.
- [`lensing`](tools/lensing.md): Born convergence and shear.
- [`raytrace`](tools/raytrace.md): full-sky multi-plane ray tracing and lensed galaxy positions.
- [`alignments`](tools/alignments.md): NLA, TATT, and density-weighted intrinsic alignments on matter shells and catalogs.
- [`baryons`](tools/baryons.md): differentiable baryonic feedback (`BCemu`, $A_{\rm mod}$, HMcode-2020) on spectra and shells.
- [`baryonify`](tools/baryonify.md): halo-based baryonification (Schneider et al. 2019 and 2025), Compton-$y$, optical-depth, kSZ maps, and linear-theory velocity shells.
- [`cmb`](tools/cmb.md): the observed CMB-lensing map, lensed CMB maps, and the quadratic estimator.
- [`cmb_hardening`](tools/cmb_hardening.md): point-source/profile bias-hardened and two-map gradient-cleaned TT lensing estimators.

**Galaxies** (`narcissus.galaxies`): positions, properties, and shapes of the objects on the lightcone.

- [`clustering`](tools/clustering.md): clustered galaxy positions and redshifts from matter shells (exact sub-pixel positions, quadratic and tidal bias, HOD, RSD, and per-galaxy lensing).
- [`population`](tools/population.md): differentiable multi-band galaxy, star, and quasar population model with photometric noise and spectroscopic selection.
- [`sources`](tools/sources.md): higher-order source-sample shear effects (reduced shear, magnification bias, source clustering, density-dependent shear bias).
- [`halo_alignments`](tools/halo_alignments.md): intrinsic alignments of central and satellite galaxies from their halos.
- [`catalog`](tools/catalog.md): shear at galaxy positions.

**Survey** (`narcissus.survey`): observing conditions and loaders that build `cond`.

- [`skymaps`](tools/skymaps.md): depth, seeing, extinction, and footprint maps, and randoms.
- [`surveys`](tools/surveys.md): loaders for UNIONS tiles, exposures, and PSF models, site metadata, Legacy Surveys CCD tables, and Gaia stars.

**Images** (`narcissus.images`): from a truth catalog to survey pixels.

- [`sampling`](tools/sampling.md): paired truth catalogs for a UNIONS tile.
- [`psf`](tools/psf.md): focal-plane `fp6`, atmospheric `gp8`, Piff/PSFEx wrappers, and physical `psf_true` simulations.
- [`images`](tools/images.md): image rendering, injection into real exposures, and coaddition.

**Measure** (`narcissus.measure`): from pixels to a measured catalog matched to the truth, and the calibration you derive from it.

- [`measure`](tools/measure.md): SExtractor, ShapePipe, metadetect, Tractor, and genshear, matched back to the truth.
- [`neighbours`](tools/neighbours.md): neighbour masks, and the companions that a detection catalog didn't deblend.
- [`response`](tools/response.md): shear response split into its shear and selection parts.
- [`blending`](tools/blending.md): joint shear-bias and effective-$n(z)$ calibration from redshift-sliced runs.

**Observe** (`narcissus.observe`): true catalog to measured catalog, through pixels or a learned emulator under one signature.

- [`observe`](tools/observe.md): pixel oracle (`pixels`), differentiable emulator (`emulated`), and closure checks (`closure`).
- [`transfer`](tools/transfer.md): pure-JAX emulator of survey detection, measured photometry, shapes, and shear response trained on synthetic-source injections.
- [`selection`](tools/selection.md): observing-condition imprints on a galaxy sample, including template contamination, physically derived selection, expected spectra, and randoms.

**Redshift** (`narcissus.redshift`): redshift distributions from photometry and from clustering.

- [`calibration`](tools/calibration.md): SOMs, direct and two-SOM calibration, 3sDir, and weak-lensing modes.
- [`redshift_clustering`](tools/redshift_clustering.md): clustering-redshift estimator and marginalized $n(z)$ likelihood.
- [`frostz`](tools/frostz.md): differentiable template-fitting SED/photo-$z$ forward model with geometric volume prior and smooth tomographic $n(z)$, plus tomographic weights from any code's $p(z)$ and their correlated shot noise.

**Full shape** (`narcissus.fullshape`): three-dimensional clustering in redshift space.

- [`fullshape`](fullshape.md): 3D redshift-space galaxy clustering, covering 1-loop EFTofLSS ([`eft`](tools/fullshape_eft.md)), survey window, wide-angle, and photo-$z$ smearing ([`window`](tools/fullshape_window.md)), 3D estimators and covariance ([`estimators`](tools/fullshape-estimators.md)), differentiable 3D RSD mocks ([`mocks`](tools/fullshape-mocks.md)), and joint 3D×2D lensing (`joint`).

The [API reference](api/contracts.md) lists the docstrings of the public functions and classes, one page per subpackage.

## Studies

Each study is a worked analysis that uses several tools together.

- [3×2pt closure to cosmology](studies/closure.md): 64 UNIONS-scale mock catalogs, measured and fitted end to end.
- [DES Y6 source redshifts](studies/des-y6.md): redshift calibration on public DES Y6 data.
- [UNIONS photometry and spectroscopic redshifts](studies/unions-photometry.md): redshift calibration on 199 deg² of UNIONS DR6.
- [Selection on the DESI Legacy Imaging footprint](studies/desi-selection.md): observing-condition systematics on a real footprint.
- [Born approximation against ray tracing](studies/born-vs-raytrace.md): the statistics for which the Born approximation is accurate, and those for which it isn't.
- [Intrinsic alignments beyond two points](studies/ia-higher-order.md): NLA, density weighting, TATT, and halo alignments on peaks and the convergence PDF.
- [Lagrangian operators](studies/lagrangian-operators.md): hybrid bias, intrinsic alignments and diffuse electrons painted from particle lightcones.
- [Massive neutrinos](studies/neutrinos.md): total-matter lensing shells with massive neutrinos.
- [PSF oracle and closure benchmark](studies/psf-closure.md): MegaCam PSF realism components, 20 s–200 s exposure-time scaling, and the 7-level benchmark ladder.
- [Gradients](studies/gradients.md): every differentiable function against finite differences.

## Development

- [Development](development.md): set up the environment, run tests and benchmarks on a cluster, and add a tool.
