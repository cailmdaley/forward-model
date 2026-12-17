# Design

## A toolbox, not a pipeline

`narcissus` forward-models a galaxy survey, from a cosmology through matter on the lightcone and its lensing to the galaxies a survey would detect and measure.
It serves UNIONS 3×2pt (cosmic shear, galaxy clustering, and their cross-correlation) and Euclid × CMB lensing, providing one validated codebase for mock generation, systematics modelling, and image-level injection.

It is a set of tools, not a pipeline.
Each tool is a plain function with explicit inputs, including its random numbers, and explicit outputs; nothing schedules them, and a user composes only the ones a question needs.
A covariance mock uses `theory`, `lognormal`, `lensing`, and `catalog`; a Balrog-style injection run uses `images` (`sampling`, `injection`, `coaddition`) and `measure`; a constrained realisation uses `lognormal`, `lensing`, and `condition`.

The lightcone engine is written from scratch in JAX rather than wrapped around GLASS, so that gradients flow through it.
GLASS serves as the test oracle for every lightcone tool ([benchmarks](benchmarks.md)).
All spherical harmonic transforms go through `ducc0` (with optional GPU SHTns), wrapped as JAX primitives with exact adjoints ([`sht`](tools/sht.md)).
Matter power spectra come from `cloelib` (`cailmdaley/cloelib@cmbx`); the non-Limber projection onto thin shells is implemented in [`theory`](tools/theory.md), and the tomographic 3×2pt and 6×2pt theory data vector lives in [`spectra`](tools/spectra.md).
Angular 2D two-point estimators and cosmological parameter-inference likelihoods stay outside the package, while [`fullshape`](fullshape.md) provides 3D redshift-space estimators, analytic covariance, and joint 3D×2D forecasts, and [`redshift_clustering`](tools/redshift_clustering.md) provides clustering-redshift $n(z)$ estimation and likelihoods.

## Package layout

The package has one subpackage per stage of the forward model, listed here in the order the data flows; a tool is a module in the stage it belongs to.

| Subpackage | Stage | Modules |
|---|---|---|
| `contracts` | data formats the stages exchange | `fields`, `truth`, `conditions` |
| `cosmology` | cosmological parameters to power spectra | `theory`, `spectra` |
| `fields` | matter shells, and the lensing, alignment and CMB-lensing fields they source | `sht`, `lognormal`, `gptg`, `extend`, `nbody`, `condition`, `lensing`, `raytrace`, `alignments`, `baryons`, `baryonify`, `cmb` |
| `galaxies` | objects on the lightcone | `clustering`, `population`, `sources`, `halo_alignments`, `catalog` |
| `survey` | observing conditions, selection, catalogue-level observation model | `skymaps`, `selection`, `transfer`, `surveys` |
| `images` | truth catalogue to survey pixels | `psf`, `sampling`, `rendering`, `injection`, `coaddition` |
| `measure` | pixels to a matched catalogue and its shear and redshift response | `sextractor`, `shapepipe`, `metadetect`, `tractor`, `genshear`, `match`, `neighbours`, `response`, `blending` |
| `redshift` | redshift distributions | `calibration`, `redshift_clustering`, `frostz` |
| `fullshape` | 3D redshift-space clustering | `eft`, `window`, `estimators`, `covariance`, `mocks`, `joint` |

Import a module from its stage and call functions through it: `from narcissus.fields import lensing, sht`.
`images`, `measure` and `fullshape` also expose their main functions directly, as `contracts` does its data types.
Subpackages and their modules load on first use, so a tool needs only its own optional dependencies: `narcissus.cosmology.theory` works without `ducc0`, and `narcissus.images.sampling` without GalSim.
Code specific to one survey lives in `survey.surveys`; everything else takes the survey's conditions as arguments.

## Data flow

```mermaid
flowchart TD
    cosmo["cosmology, P(k,z)"] --> theory["theory & baryons"]
    theory -- "shell spectra" --> lognormal
    cosmo --> nbody
    lognormal -- "matter shells" --> lensing["lensing / raytrace"]
    nbody -- "matter shells" --> lensing
    lognormal --> condition
    lensing -- "convergence, shear, IA" --> sky[("SkyFields")]
    condition --> sky
    lensing --> cmb
    cmb -- "observed CMB lensing" --> sky
    sky --> catalog["galaxies: clustering, population, catalog"]
    catalog -- "lensed truth objects" --> truth[("TruthCatalog")]
    sampling -- "paired arms" --> truth
    surveys --> cond[("SurveyConditions")]
    surveys -- "exposures, CCDs" --> skymaps["skymaps: depth, seeing, dust, footprint"]
    psf -- "true and modelled PSF" --> cond
    truth --> pixel["images: rendering, injection, coaddition"]
    cond --> pixel
    pixel -- "images" --> measure["measure: SExtractor, ShapePipe, metadetect, Tractor, genshear"]
    measure --> meas[("MeasuredCatalog")]
    meas --> match["measure.match"]
    truth --> match
    match --> matched[("MatchedTable")]
    matched -- "fit" --> transfer["transfer: emulator"]
    truth --> transfer
    skymaps -- "conditions at each object" --> transfer
    transfer -- "fast catalogue path" --> meas
    transfer -- "observation model" --> selection["selection: S(n), n(z|n), expected C_l"]
```

Boxes are tools; cylinders are the [contracts](tools/contracts.md), the data formats tools exchange.

## The contracts

**`SkyFields`** holds the continuous fields: shell redshifts, lensing weights, and the harmonic coefficients of matter, convergence, shear, and CMB lensing.
It is a JAX pytree, so it passes through `jit` and `grad` unchanged.
Fields never live inside catalogue rows; a catalogue samples them at its positions.

**`TruthCatalog`** holds the objects that enter the observing layer: galaxies, stars, and quasars with positions, redshifts, intrinsic shapes, fluxes, morphology, and the lensing applied to each.
It is an Arrow table, written as Parquet with its conventions (spin-2 sign, ellipticity definition, bands, seeds) embedded, and readers refuse files without them.
Differentiable tools take the numeric columns they need as JAX arrays through `.to_jax(columns)`.

**`SurveyConditions`** holds how the survey observed: one row per exposure, CCD, and band (WCS, zeropoint, gain, noise, saturation), the true and the modelled PSF kept as separate objects, the noise model, and the CMB-lensing response and noise.
Injection reads it; it never reads survey files itself.
[`surveys`](tools/surveys.md) builds it for UNIONS.

Downstream, **`MeasuredCatalog`** is what a measurement code returned and **`MatchedTable`** joins it to the truth, one row per truth object whether detected or not.

## Images

Synthetic sources are injected into single exposures, never into coadds: coadd-level injection misses the per-exposure astrometry, PSF variation and resampling that the real pipeline sees.
The injected exposures then pass through the survey's own coaddition and measurement codes ([`images`](tools/images.md), [`measure`](tools/measure.md)).

## Role of differentiability

Most of the lightcone chain is differentiable: spectra with respect to cosmology, shells with respect to their spectra and latent random numbers, Born lensing, multi-plane ray tracing, intrinsic alignments, baryonic suppression, masks, off-grid painting at galaxy positions, and catalogue-level systematics.
Differentiability provides:

- **Field-level inference and constrained realisations.** Gradients through shells, lensing, and the mask let a sampler or optimiser find matter fields that agree with an observed map, including under inhomogeneous noise, disconnected masks, and masked spin-2 shear ([`condition`](tools/condition.md)).
- **Exact response derivatives.** $\partial(\text{data})/\partial\theta$ for Fisher forecasts, gradient-based population tuning ([`population`](tools/population.md)), autodiff magnification responses ([`transfer`](tools/transfer.md)), and per-object shear responses through rendering and shape measurement without finite-difference step bias ([`images`](tools/images.md), JAX backend).
- **Joint fits of systematics** together with the fields they contaminate.

Differentiability does not provide:

- **Faster amortised simulation-based inference.** Neural posterior estimation trains on simulations and needs no gradients.
- **Gradients through discrete detection and selection.** Those steps are discrete; the transfer-function emulator's detection probability is the smooth surrogate.
- **Gradients through external C/C++ codes.** C++ GalSim injection, SWarp, SExtractor, and ShapePipe are not differentiable.
- **Always cheaper conditioning.** On a contiguous mask with homogeneous noise, a one-step harmonic heuristic comes within about 1% of gradient-based conditioning at about 30 times lower cost ([`condition`](tools/condition.md)).
