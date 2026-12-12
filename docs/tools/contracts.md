# `contracts`: the formats tools exchange

## What it does

`narcissus.contracts` defines the tables and fields that pass between tools, so a catalogue written by one tool can be read by another without guessing at its conventions.
There are five of them:

- `SkyFields`: the continuous fields upstream of any catalogue (shell redshifts, lensing weights, harmonic coefficients of matter, convergence, shear and CMB lensing). It is a JAX pytree, so it passes through `jit` and `grad`.
- `TruthCatalog`: the objects that enter the observing layer (galaxies, stars, quasars), with their positions, redshifts, intrinsic shapes, fluxes, morphology and the lensing applied to them.
- `ExposureTable` and the `SurveyConditions` protocol: the observing conditions, one row per exposure, CCD and band (WCS, zeropoint, gain, sky noise, saturation, image paths), plus the true and modelled PSF and the noise model.
- `MeasuredCatalog`: what a measurement code returned.
- `MatchedTable`: truth outer-joined with measurements, one row per truth object whether detected or not, with match and blend flags.

The catalogues are Apache Arrow tables in memory and Parquet files on disk.
Each file embeds its conventions (spin-2 sign, ellipticity definition, reddening, band names, seeds) as JSON under the key `narcissus.conventions`, and every reader refuses a file whose conventions are missing, malformed or of the wrong catalogue type.
Differentiable tools take only the numeric columns they need, as JAX arrays, through `.to_jax(columns)`.

The conventions that matter most:

- **Spin-2 sign.** `Spin2Convention.IAU` (GalSim, ShapePipe, metadetect, TreeCorr) has $\epsilon_2 = -\gamma_{2,\rm HEALPix}$; `Spin2Convention.HEALPIX` is native to `ducc0`, healpy and GLASS.
- **Ellipticity.** `EllipticityType.SHEAR` is the reduced-shear ellipticity $|\epsilon| = (1-q)/(1+q)$ with $\langle\epsilon\rangle = g$; `DISTORTION` is $|\chi| = (1-q^2)/(1+q^2)$.
- **Units.** Coordinates are ICRS degrees stored as `float64`; fluxes are linear AB nanomaggies in one `flux_<band>` column per band ($m_{\rm AB} = 22.5 - 2.5\log_{10}F$); radii are circularised $\sqrt{ab}$ in arcsec.
- **Lensing is applied once.** `e1_int`, `e2_int`, fluxes and radii in a `TruthCatalog` are pre-lensing; [`pixel`](pixel.md) applies shear and magnification from the `gamma1`, `gamma2`, `kappa` columns.
- **Tangent frame.** Positions are sheared in the gnomonic `(West, North)` tangent plane, the frame of GalSim's `CelestialCoord.project` and FITS WCS.

The column lists, dtypes and flag bits live in the `*_FIELDS` constants and enums of `src/narcissus/contracts/truth.py` and `conditions.py`.

`contracts.transfer` also holds the interface of the transfer function (truth to measured catalogue): the `TransferFunction` protocol and a pure-JAX `ParametricTransferBaseline` (logistic detection probability, Gaussian photometry, PSF-broadened size, and a linear shear response with $m$, $c_1$, $c_2$, $\alpha_{\rm PSF}$).
The emulator that will implement the protocol is not built; see [the design](../design.md).

## Use it

```python
from narcissus.contracts import (TruthCatalog, ExposureTable, CatalogMetadata,
                                 Spin2Convention, EllipticityType, Reddening)

meta = CatalogMetadata(spin2=Spin2Convention.IAU, ellipticity_type=EllipticityType.SHEAR,
                       reddening=Reddening.INTRINSIC, bands=("cfis_megacam_r",),
                       seed_manifest={"positions": 1, "shapes": 2})
truth = TruthCatalog.from_arrays(columns, meta)        # columns: dict of 1-D numpy arrays
truth.write_parquet("truth.parquet")
truth = TruthCatalog.read_parquet("truth.parquet", columns=["ra", "dec", "gamma1", "gamma2"])
arrays = truth.to_jax(["gamma1", "gamma2"])            # dict of jax arrays

# a sheared arm for shear-response measurements; stars are left untouched
plus = truth.with_added_shear(0.02, 0.0, shear_positions=True, tangent_center=(253.25, 24.85))
mu = truth.magnification()                             # [(1 - kappa)^2 - |gamma|^2]^-1

exposures = ExposureTable.read_parquet("exposures.parquet")
hits = exposures.query(ra, dec, band="cfis_megacam_r") # exposures whose footprint covers (ra, dec)
```

`with_magnification(dkappa, magnify_positions=..., tangent_center=...)` is the magnification counterpart of `with_added_shear`.
`MeasuredCatalog` and `MatchedTable` have the same `from_arrays`, `write_parquet`, `read_parquet` and `to_jax`; both also accept extra flat columns, listed by `.extra_columns`.

## Checked against

| What | Reference | Agreement |
|---|---|---|
| Gnomonic position shearing in `with_added_shear` | GalSim `CelestialCoord.project` and `deproject` with `Shear.getMatrix()` | within $10^{-11}$ deg in RA and Dec, 25 objects |
| Parquet round trip of truth, measured, matched and exposure tables | the tables before writing | exact; missing, malformed or wrong-type metadata is refused |
| `ExposureTable.query` across RA = 0/360 | a hand-built wrapping footprint | the right exposures are returned |
| `ParametricTransferBaseline.apply`: gradients with respect to shear and neighbour surface brightness; JSON round trip | finiteness; the saved object | finite; exact |

All four are unit tests in `tests/test_contracts.py`, run on the synthetic one-tile fixture (`tests/fixtures/one_tile/generate.py`): 500 objects around UNIONS tile 253.246 (450 galaxies including 20 ring-clone pairs, 45 stars, 5 quasars) and 3 MegaCam-like `cfis_megacam_r` CCDs.
No figure: there is nothing continuous to plot.

## Limits

- Not differentiable: these are tables. Only `SkyFields`, `LocalBlendFeatures`, `ShearResponseParams` and `TransferOutput` are JAX pytrees.
- The schemas cover what the current tools need. Extensions such as colour gradients, postage-stamp morphologies or weather telemetry are not required columns; `ExposureTable`, `MeasuredCatalog` and `MatchedTable` accept extra columns for them.
- `PsfField`, `SkyConditions` and `SurveyConditions` are protocols. The UNIONS implementations are in [`surveys`](surveys.md); there is no Euclid implementation.
- `ParametricTransferBaseline` is a placeholder for the emulator: its parameters are not fitted to any survey.
