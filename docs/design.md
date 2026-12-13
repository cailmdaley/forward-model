# Design

## A toolbox, not a pipeline

`narcissus` forward-models a galaxy survey: from a cosmology, through matter on the lightcone and its lensing, to the galaxies a survey would have detected and measured.
It serves two analyses, UNIONS 3×2pt (cosmic shear, galaxy clustering and their cross-correlation) and Euclid × CMB lensing, and replaces the separate GLASS mock set-ups those analyses each carried.

It is a set of tools, not a pipeline.
Each tool is a plain function with explicit inputs, including its random numbers, and explicit outputs; nothing schedules them, and a user composes only the ones a question needs.
A covariance mock uses `theory`, `lognormal`, `lensing` and `catalog`; a Balrog-style injection run uses `sampling`, `pixel` and `measure`; a constrained realisation uses `lognormal`, `lensing` and `condition`.

The lightcone engine is written from scratch in JAX rather than wrapped around GLASS, so that gradients flow through it.
GLASS is kept as the test oracle that every lightcone tool is compared with ([validation](validation/glass.md)).
All spherical harmonic transforms go through `ducc0`, wrapped as JAX primitives with exact adjoints ([`sht`](tools/sht.md)); there is no second backend.
Matter power spectra come from `cloelib` (`cailmdaley/cloelib@cmbx`); the projection onto thin shells, without the Limber approximation, is ours ([`theory`](tools/theory.md)), and so is the tomographic theory data vector of a 3×2pt or 6×2pt analysis ([`spectra`](tools/spectra.md)). The estimators that measure two-point statistics from data, and the likelihoods that compare them with theory, stay outside the package.

## What flows between tools

```mermaid
flowchart TD
    cosmo["cosmology, P(k,z)"] --> theory
    theory -- "shell spectra" --> lognormal
    lognormal -- "matter shells" --> lensing
    lognormal --> condition
    cosmo --> nbody
    nbody -- "matter shells" --> lensing
    lensing -- "convergence, shear" --> sky[("SkyFields")]
    condition --> sky
    lensing --> cmb
    cmb -- "observed CMB-lensing map" --> sky
    sky --> catalog
    catalog -- "shear at galaxy positions" --> truth[("TruthCatalog")]
    sampling -- "paired arms" --> truth
    surveys --> cond[("SurveyConditions")]
    surveys -- "exposures, CCDs" --> skymaps["skymaps: depth, seeing, dust, footprint"]
    psf -- "true and modelled PSF" --> cond
    truth --> pixel["pixel: render, inject, coadd"]
    cond --> pixel
    pixel -- "images" --> measure["measure: SExtractor, ShapePipe, metadetect, Tractor, genshear"]
    measure --> meas[("MeasuredCatalog")]
    meas --> match["measure.match"]
    truth --> match
    match --> matched[("MatchedTable")]
    matched -. "fit (not built)" .-> transfer["transfer-function emulator (not built)"]
    transfer -. "fast catalogue path" .-> meas
```

Boxes are tools; cylinders are the [contracts](tools/contracts.md), the formats tools exchange; dashed edges are designed but not built.

## The contracts

**`SkyFields`** holds the continuous fields: shell redshifts, lensing weights, and the harmonic coefficients of matter, convergence, shear and CMB lensing.
It is a JAX pytree, so it passes through `jit` and `grad` unchanged.
Fields never live inside catalogue rows; a catalogue samples them at its positions.

**`TruthCatalog`** holds the objects that enter the observing layer: galaxies, stars and quasars with positions, redshifts, intrinsic shapes, fluxes, morphology and the lensing applied to each.
It is an Arrow table, written as Parquet with its conventions (spin-2 sign, ellipticity definition, bands, seeds) embedded, and readers refuse files without them.
Differentiable tools take the numeric columns they need as JAX arrays through `.to_jax(columns)`.

**`SurveyConditions`** holds how the survey observed: one row per exposure, CCD and band (WCS, zeropoint, gain, noise, saturation), the true and the modelled PSF kept as separate objects, the noise model, and the CMB-lensing response and noise.
Injection reads it; it never reads survey files itself.
[`surveys`](tools/surveys.md) builds it for UNIONS.

Downstream, **`MeasuredCatalog`** is what a measurement code returned and **`MatchedTable`** joins it to the truth, one row per truth object whether detected or not.

## What exists

Built and checked: [`theory`](tools/theory.md), [`spectra`](tools/spectra.md), [`lognormal`](tools/lognormal.md), [`nbody`](tools/nbody.md) (2LPT and particle-mesh shells), [`lensing`](tools/lensing.md), [`raytrace`](tools/raytrace.md) (multi-plane ray tracing), [`cmb`](tools/cmb.md), [`condition`](tools/condition.md), [`catalog`](tools/catalog.md) (painting sources and systematics), [`selection`](tools/selection.md) (clustering systematics from observing conditions), [`sht`](tools/sht.md), [`contracts`](tools/contracts.md), [`pixel`](tools/pixel.md) (rendering, single-exposure injection, SWarp coaddition), [`sampling`](tools/sampling.md), [`psf`](tools/psf.md) (focal-plane and atmospheric models, Piff/PSFEx wrappers, physical phase-screen simulation), [`surveys`](tools/surveys.md) (UNIONS tiles, exposures and CADC/Maunakea site metadata), [`skymaps`](tools/skymaps.md) (sky-level conditions: depth, seeing, exposure and extinction maps, footprints and randoms) and [`measure`](tools/measure.md) (SExtractor, ShapePipe, metadetect, Tractor and genshear adapters, matching).

Designed but not built:

- **The transfer-function emulator**, which maps a truth catalogue to a measured one without pixels. Its design is a non-Gaussian joint emulator: a calibrated detection probability that depends on local blending (neighbour brightness and distance), a conditional normalising flow for the measured fluxes and sizes, and an explicit spin-2 shear-response layer ($m$, $c$, PSF leakage) fitted from the paired injection arms. Only its interface (`TransferFunction`) and a parametric placeholder (`ParametricTransferBaseline`) exist, in `contracts.transfer`. Fitting it, and applying it to a catalogue, are not built.
- **Sampling galaxies from a lightcone** into a `TruthCatalog` (rather than painting shear onto existing positions).
- **An AnaCal measurement adapter.**
- A Euclid conditions loader.

## Scope of the pixel work

Injection into UNIONS images is for 3×2pt and for understanding the catalogue: detection, blending, selection, and how they couple to the real sky.
It is never used for the production calibration of the cosmic-shear redshift distribution $n(z)$.

The first target of the pixel path is to reproduce the multiplicative shear bias $m$ measured with the UNIONS multi-band image simulations.
Once `sampling`, `pixel` and `measure` reproduce it end to end on real tiles, the simulations can be made more interesting.

Injection is into single exposures only, never into coadds: coadd-level injection misses the per-exposure WCS, PSF variation and resampling that the real pipeline sees.

## What differentiability buys, and what it does not

Most of the lightcone chain is differentiable: spectra with respect to cosmology, shells with respect to their spectra and latent random numbers, Born lensing, masks, painting at galaxy positions, and catalogue-level systematics.
That buys:

- **Field-level inference and constrained realisations.** Gradients through shells, lensing and the mask let a sampler or optimiser find matter fields that agree with an observed map, including under inhomogeneous noise, disconnected masks and masked spin-2 shear ([`condition`](tools/condition.md)).
- **Exact response derivatives.** $\partial(\text{data})/\partial\theta$ for Fisher forecasts, and per-object shear responses by autodiff through rendering and shape measurement, with no finite-difference step bias ([`pixel`](tools/pixel.md), JAX backend).
- **Joint fits of systematics** together with the fields they contaminate.

It does not buy:

- **Faster amortised simulation-based inference.** Neural posterior estimation trains on simulations and needs no gradients.
- **Gradients through detection and selection.** They are discrete; the transfer-function emulator's detection probability is the smooth surrogate.
- **Gradients through the external codes.** C++ GalSim injection, SWarp, SExtractor and ShapePipe are not differentiable.
- **Always better conditioning.** On a contiguous mask with homogeneous noise, a one-step harmonic heuristic comes within about 1% of gradient-based conditioning at about 30 times lower cost ([`condition`](tools/condition.md)).
