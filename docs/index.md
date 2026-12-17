<p align="center"><img src="assets/header.svg" alt="narcissus: a flower leaning over water, its reflection made of noisy pixels" width="100%"></p>

# narcissus

`narcissus` is a differentiable forward model of the sky, conditioned on the image.
It is a JAX toolbox that takes cosmological parameters to matter shells on the lightcone, lensed galaxies, observing systematics, injected survey images and measured catalogues, with gradients through every stage that admits them.
Each tool is a plain function with explicit inputs and outputs, checked against an established code, an analytic limit or survey data.

On the core task of drawing a lognormal lightcone and lensing it, `narcissus` reproduces GLASS maps to floating-point precision and runs 6.6 to 8.0 times faster, from a random seed to a full-sky shear map at `nside` 1024 to 4096 on 32 CPU cores.
Streaming the shells in single precision, it runs 11 to 14 times faster in 26% to 46% of GLASS's peak memory.
[Benchmarks and references](benchmarks.md) gives the conditions under which these numbers hold.

Start with the [design](design.md), then open the page of the tool you need.
Every tool page has the same four parts: what it does, how to call it, what it was checked against, and its limits.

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
- [`gptg`](tools/gptg.md): generalized point-transformed Gaussian shells with two independent tails.
- [`extend`](tools/extend.md): conditional high-redshift extension of matter shells to last scattering.
- [`nbody`](tools/nbody.md): matter shells from 2LPT and particle-mesh lightcones.
- [`condition`](tools/condition.md): realisations constrained by data.
- [`lensing`](tools/lensing.md): convergence and shear.
- [`raytrace`](tools/raytrace.md): full-sky multi-plane ray tracing and lensed galaxy positions.
- [`alignments`](tools/alignments.md): NLA, TATT and density-weighted (infusion) intrinsic alignments on matter shells and catalogues.
- [`baryons`](tools/baryons.md): differentiable baryonic feedback (`BCemu`, $A_{\rm mod}$, HMcode-2020) on spectra and shells.
- [`baryonify`](tools/baryonify.md): halo-based baryonification of shells and Compton-y and optical-depth painting, matching BaryonForge.
- [`cmb`](tools/cmb.md): the observed CMB-lensing map.

**Galaxies** (`narcissus.galaxies`): positions, properties and shapes of the objects on the lightcone.

- [`clustering`](tools/clustering.md): clustered galaxy positions and redshifts from matter shells (exact sub-pixel positions, quadratic/tidal bias, HOD, RSD, per-galaxy lensing, CPU/GPU draw).
- [`population`](tools/population.md): differentiable multi-band galaxy, star, and quasar population model with photometric noise and spectroscopic selection.
- [`sources`](tools/sources.md): higher-order source-sample shear effects (reduced shear, magnification bias, source clustering, density-dependent shear bias).
- [`halo_alignments`](tools/halo_alignments.md): intrinsic alignments of central and satellite galaxies from their haloes (Gatti 2026).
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

## Studies

Worked analyses that use several tools together.

- [3×2pt closure to cosmology](studies/closure.md): 64 UNIONS-scale mock catalogues, measured and fitted end to end.
- [DES Y6 source redshifts](studies/des-y6.md): redshift calibration on public DES Y6 data.
- [UNIONS photometry and spectroscopic redshifts](studies/unions-photometry.md): redshift calibration on 199 deg² of UNIONS DR6.
- [Selection on the DESI Legacy Imaging footprint](studies/desi-selection.md): observing-condition systematics on a real footprint.
- [Born approximation against ray tracing](studies/born-vs-raytrace.md): where the Born approximation holds and where it does not.
- [Intrinsic alignments beyond two points](studies/ia-higher-order.md): NLA, density weighting, TATT and halo alignments on peaks and the convergence PDF.
- [Massive neutrinos](studies/neutrinos.md): total-matter lensing shells with massive neutrinos.
- [Gradients](studies/gradients.md): every differentiable function against finite differences.

## Development

- [Development](development.md): environment setup, running tests and benchmarks on a cluster, and adding a tool.
