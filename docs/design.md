# Design

## A toolbox, not a pipeline

With `narcissus`, you forward-model a galaxy survey: from a cosmology, through matter on the lightcone and its lensing, to the galaxies that a survey detects and measures.
We built it for UNIONS 3×2pt (cosmic shear, galaxy clustering, and their cross-correlation) and Euclid × CMB lensing, so that mock generation, systematics modeling, and image-level injection share one validated codebase.

`narcissus` is a set of tools, not a pipeline.
Each tool is a plain function with explicit inputs, including its random numbers, and explicit outputs.
No scheduler runs the tools: you call only the ones your question needs.

- For a covariance mock, call `theory`, `lognormal`, `lensing`, and `catalog`.
- For a Balrog-style injection run, call `images` (`sampling`, `injection`, `coaddition`) and `measure`.
- For a constrained realization, call `lognormal`, `lensing`, and `condition`.

We wrote the lightcone engine from scratch in JAX, instead of wrapping GLASS, so that you can differentiate through it.
We test every lightcone tool against GLASS ([benchmarks](benchmarks.md)).
Every spherical harmonic transform calls `ducc0` (or, optionally, SHTns on a GPU) through a JAX primitive with an exact adjoint ([`sht`](tools/sht.md)).
`cloelib` (`cailmdaley/cloelib@cmbx`) computes the matter power spectra.
[`theory`](tools/theory.md) projects them onto thin shells without the Limber approximation, and [`spectra`](tools/spectra.md) computes the tomographic 3×2pt and 6×2pt theory data vector.
`narcissus` doesn't include angular two-point estimators or cosmological likelihoods for them.
It does include 3D redshift-space estimators, analytic covariance, and joint 3D×2D forecasts in [`fullshape`](fullshape.md), and clustering-redshift $n(z)$ estimation and likelihoods in [`redshift_clustering`](tools/redshift_clustering.md).

## Objects and operators

![The core design: true objects above a waterline, observed objects below it, and the operators that join them](assets/design.svg)

We describe every analysis with the same few objects.
The objects above the waterline are true: parameters θ, a field f (matter, shear, convergence, or the CMB), a catalog c of galaxies, and a true image or sky map i.
The objects below the waterline are the ones that a survey records: an observed image or time stream î, a measured catalog ĉ, a reconstructed field f̂, and a data vector d.

An operator maps one object to the next.
The solid arrows are operators, and each dashed line joins an operator to an object that you condition it on.
`observe`, for example, takes a PSF, a beam, a time-stream filter, and a mask.
A conditioning object can itself come from another chain of operators: the lensing potential φ that `lens` takes is a field.

The operators that cross the waterline turn a true object into an observed one.
`observe` is the full path through the image.
`emulate` skips the image and maps a true catalog straight to a measured catalog, and `predict` maps parameters straight to the expected data vector.
You never have to run the whole chain: CMB lensing skips the catalog, and a theory calculation uses only `predict`.

These names are the vocabulary of this documentation, not classes in the package.
In code, an operator is a plain function, and an object is an array or one of the [contracts](#the-contracts): `SkyFields` for f, `TruthCatalog` for c, `MeasuredCatalog` for ĉ, and `SurveyConditions` for the conditioning objects.

We generate the diagram from the list of objects and operators in `docs/assets/design.toml` ([development](development.md#figures)).

## Package layout

`narcissus` has one subpackage per stage of the forward model.
The table lists the subpackages in the order that data flows through them.
Each tool is a module in its stage's subpackage.

| Subpackage | Stage | Modules |
|---|---|---|
| `contracts` | data formats the stages exchange | `fields`, `truth`, `conditions` |
| `cosmology` | cosmological parameters to power spectra | `theory`, `spectra` |
| `fields` | matter shells, and the lensing, alignment, and CMB-lensing fields derived from them | `sht`, `lognormal`, `gptg`, `extend`, `nbody`, `condition`, `lensing`, `raytrace`, `alignments`, `baryons`, `baryonify`, `cmb` |
| `galaxies` | objects on the lightcone | `clustering`, `population`, `sources`, `halo_alignments`, `catalog` |
| `survey` | observing conditions, selection, catalog-level observation model | `skymaps`, `selection`, `transfer`, `surveys` |
| `images` | truth catalog to survey pixels | `psf`, `sampling`, `rendering`, `injection`, `coaddition` |
| `measure` | pixels to a matched catalog and its shear and redshift response | `sextractor`, `shapepipe`, `metadetect`, `tractor`, `genshear`, `match`, `neighbours`, `response`, `blending` |
| `redshift` | redshift distributions | `calibration`, `redshift_clustering`, `frostz` |
| `fullshape` | 3D redshift-space clustering | `eft`, `window`, `estimators`, `covariance`, `mocks`, `joint` |

Import a module from its stage, and call functions through the module: `from narcissus.fields import lensing, sht`.
You can also import the main functions of `images`, `measure`, and `fullshape`, and the data types of `contracts`, directly from the subpackage.
Python loads each subpackage and module on first use, so a tool needs only its own optional dependencies: you can use `narcissus.cosmology.theory` without `ducc0`, and `narcissus.images.sampling` without GalSim.
Code that's specific to one survey is in `survey.surveys`.
Every other tool takes the survey's conditions as arguments.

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
    psf -- "true and modeled PSF" --> cond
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
    transfer -- "fast catalog path" --> meas
    transfer -- "observation model" --> selection["selection: S(n), n(z|n), expected C_l"]
```

Boxes are tools.
Cylinders are the [contracts](tools/contracts.md), the data formats that tools exchange.

## The contracts

Inside `narcissus`, tools exchange fields and catalogs as plain dicts of arrays.
`narcissus.contracts` supplies the convention tags (`Spin2Convention`, `EllipticityType`, `Reddening`), Parquet convention checks, and Arrow-backed tables needed at the file boundary and in the pixel path.

**`TruthCatalog`** defines the objects that enter the observing layer: galaxies, stars, and quasars with positions, redshifts, intrinsic shapes, fluxes, morphology, and the lensing applied to each.
`narcissus` writes it as Parquet with its conventions (spin-2 sign, ellipticity definition, bands, and seeds) embedded, and `read_parquet` refuses files that lack them.
Call `.to_dict(band=...)` and `TruthCatalog.from_dict(...)` to convert between `TruthCatalog` and the dict-of-arrays catalog schema.

**`SurveyConditions`** and **`PsfField`** are runtime-checkable protocols for pixel-path injection and coaddition, backed by **`ExposureTable`** (one row per exposure, CCD, and band, with WCS, zeropoint, gain, noise, and saturation) and **`PsfStamp`**.
The injection code reads `SurveyConditions` and never reads survey files itself.
[`surveys`](tools/surveys.md) builds it for UNIONS.

Downstream, **`MeasuredCatalog`** defines what a measurement code returns, and **`MatchedTable`** joins it to the truth, with one row per truth object whether or not the object was detected.

## Images

We inject synthetic sources into single exposures, never into coadds.
Coadd-level injection misses the per-exposure astrometry, PSF variation, and resampling that the real pipeline sees.
You then pass the injected exposures through the survey's own coaddition and measurement codes ([`images`](tools/images.md), [`measure`](tools/measure.md)).

## Role of differentiability

You can differentiate through most of the lightcone chain: spectra with respect to cosmology, shells with respect to their spectra and latent random numbers, Born lensing, multi-plane ray tracing, intrinsic alignments, baryonic suppression, masks, off-grid painting at galaxy positions, and catalog-level systematics.

With these gradients, you can do the following:

- **Infer at the field level and draw constrained realizations.** With gradients through shells, lensing, and the mask, a sampler or optimizer can find matter fields that agree with an observed map, including under inhomogeneous noise, disconnected masks, and masked spin-2 shear ([`condition`](tools/condition.md)).
- **Compute exact response derivatives.** You get $\partial(\text{data})/\partial\theta$ for Fisher forecasts, gradient-based population tuning ([`population`](tools/population.md)), magnification responses ([`transfer`](tools/transfer.md)), and per-object shear responses through rendering and shape measurement, without finite-difference step bias ([`images`](tools/images.md), JAX backend).
- **Fit systematics jointly** with the fields that they contaminate.

Gradients don't help with the following:

- **Amortized simulation-based inference.** Neural posterior estimation trains on simulations and needs no gradients.
- **Discrete detection and selection.** You can't differentiate through a discrete step. Use the detection probability of the transfer-function emulator as the smooth surrogate.
- **External C and C++ codes.** You can't differentiate through C++ GalSim injection, SWarp, SExtractor, or ShapePipe.
- **Conditioning on a simple mask.** On a contiguous mask with homogeneous noise, a one-step harmonic heuristic comes within about 1% of gradient-based conditioning at about 30 times lower cost ([`condition`](tools/condition.md)).
