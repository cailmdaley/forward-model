<p align="center"><img src="assets/header.svg" alt="narcissus: a flower leaning over water, its reflection made of noisy pixels" width="100%"></p>

# narcissus documentation

Start with the design, then read the page of the tool you need. Every tool page has the same four parts: what it does, how to call it, what it was checked against, and its limits.

## Design

- [Design](design.md): the toolbox, the data that flows between tools, and what differentiability is for.

## Tools

From cosmology to catalogue, in the order the data flows:

1. [`theory`](tools/theory.md): shell power spectra.
2. [`spectra`](tools/spectra.md): the tomographic 3×2pt and 6×2pt theory data vector, without the Limber approximation.
3. [`lognormal`](tools/lognormal.md): matter shells.
4. [`nbody`](tools/nbody.md): matter shells from 2LPT and particle-mesh lightcones.
5. [`lensing`](tools/lensing.md): convergence and shear.
6. [`raytrace`](tools/raytrace.md): full-sky multi-plane ray tracing and lensed galaxy positions.
7. [`alignments`](tools/alignments.md): NLA and TATT intrinsic alignments on matter shells and catalogues.
8. [`baryons`](tools/baryons.md): differentiable baryonic feedback (`BCemu`, $A_{\rm mod}$, HMcode-2020) on spectra and shells.
9. [`sources`](tools/sources.md): higher-order source-sample shear effects (reduced shear, magnification bias, source clustering).
10. [`cmb`](tools/cmb.md): the observed CMB-lensing map.
11. [`condition`](tools/condition.md): realisations constrained by data.
12. [`galaxies`](tools/galaxies.md): clustered galaxy positions and redshifts from matter shells (exact sub-pixel positions, quadratic/tidal bias, HOD, RSD, per-galaxy lensing, CPU/GPU draw).
13. [`population`](tools/population.md): differentiable multi-band galaxy, star and quasar population model with photometric noise and spectroscopic selection.
14. [`selection`](tools/selection.md): how observing conditions imprint on a galaxy sample: template contamination, physically derived selection, expected spectra and randoms.
15. [`transfer`](tools/transfer.md): pure-JAX emulator of survey detection, measured photometry, shapes and shear response trained on synthetic-source injections.
16. [`catalog`](tools/catalog.md): shear at galaxy positions.
17. [`redshift`](tools/redshift.md): SOMs, direct and two-SOM calibration, 3sDir, and weak-lensing modes.
18. [`redshift_clustering`](tools/redshift_clustering.md): clustering-redshift estimator and marginalised $n(z)$ likelihood.
19. [`fullshape`](fullshape.md): 3D redshift-space galaxy clustering — 1-loop EFTofLSS ([`eft`](tools/fullshape_eft.md)), survey window / wide-angle / photo-$z$ smearing ([`window`](tools/fullshape_window.md)), 3D estimators & covariance ([`estimators`](tools/fullshape-estimators.md)), differentiable 3D RSD mocks ([`mocks`](tools/fullshape-mocks.md)), and joint 3D×2D lensing (`joint`).

Injection into real images, in the order the data flows:

1. [`sampling`](tools/sampling.md): paired truth catalogues for a UNIONS tile.
2. [`psf`](tools/psf.md): focal-plane `fp6`, atmospheric `gp8`, Piff/PSFEx wrappers, and physical `psf_true` simulations.
3. [`pixel`](tools/pixel.md): images, injected into real exposures and coadded.
4. [`measure`](tools/measure.md): SExtractor, ShapePipe, metadetect, Tractor, and genshear, matched back to the truth.
5. [`blending`](tools/blending.md): joint shear-bias and effective-$n(z)$ calibration from redshift-sliced runs.

Underneath them: [`sht`](tools/sht.md) (harmonic transforms), [`contracts`](tools/contracts.md) (table formats), [`surveys`](tools/surveys.md) (UNIONS observing conditions) and [`skymaps`](tools/skymaps.md) (depth, seeing, extinction and footprint maps).

## Validation

- [Against the field](validation/landscape.md): each stage measured against the established codes for accuracy, wall time, memory and capability.
- [Against GLASS](validation/glass.md): map-for-map and ensemble agreement of the lightcone.
- [Speed](validation/speed.md) and [scaling](validation/scaling.md): from a random seed to a full-sky shear map 6.6 to 8.0 times faster than GLASS at `nside` 1024 to 4096; wall time and memory up to `nside = 8192`.
- [Gradients](validation/gradients.md): every differentiable function against finite differences.
- [Born against ray tracing](validation/raytrace.md): where the Born approximation holds (two-point statistics) and where it does not (skewness and PDF at $z = 2$, and painting positions).
- [Massive neutrinos](validation/neutrinos.md): why lensing shells need total matter, and what it costs to get it wrong.
- [DES Y6 source redshifts](validation/des-y6.md): real-sky SOMPZ, transfer-weight ablations, 3sDir, and WL-modes on public DES Y6 data.
- [Selection on the DESI Legacy Imaging footprint](validation/selection.md): expected spectra against contaminated mocks, the physical selection against DESI ELG density trends, randoms, and closure with the field's mitigation codes.
- [UNIONS photometry and HATS spec-z](validation/unions-photometry.md): real-sky SOM direct calibration, zero-point gradients, WL-modes, and SDSS/DESI clustering redshifts on 199 deg² of UNIONS DR6.

## Working here

- [Development](development.md): environment, running tests and validation on a cluster, adding a tool.
