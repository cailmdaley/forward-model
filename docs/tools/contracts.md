# `contracts`: the formats tools exchange

`narcissus.contracts` defines the tables and fields that pass between tools, so a catalogue written by one tool can be read by another without guessing at its conventions.
`SkyFields` holds the continuous fields upstream of any catalogue (shell redshifts, lensing weights, and harmonic coefficients of matter, convergence, shear and CMB lensing); it is a JAX pytree, so it passes through `jit` and `grad`.
`TruthCatalog` holds the objects that enter the observing layer, `ExposureTable` and `HealpixSkyConditions` the observing conditions, `MeasuredCatalog` what a measurement code returned, and `MatchedTable` truth outer-joined with measurements, one row per truth object whether detected or not.
The catalogues are Apache Arrow tables in memory and Parquet files on disk; each file embeds its conventions as JSON, and every reader refuses a file whose conventions are missing, malformed or of the wrong catalogue type.

## Usage

```python
from narcissus.contracts import (TruthCatalog, CatalogMetadata, HealpixSkyConditions,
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

sky = HealpixSkyConditions.from_sparse(nside=1024, pixels=fp_pix, maps={"depth_r": depth_r})
vals = sky.query(ra, dec, ("footprint_mask", "depth_r"))  # dict of arrays
```

Differentiable tools take only the numeric columns they need, as JAX arrays, through `.to_jax(columns)`.
`with_magnification` is the magnification counterpart of `with_added_shear`, and `ExposureTable.query(ra, dec, band=...)` returns the exposures whose footprint covers a position.
The conventions that matter most:

- **Spin-2 sign.** `Spin2Convention.IAU` (GalSim, ShapePipe, metadetect, TreeCorr) has $\epsilon_2 = -\gamma_{2,\rm HEALPix}$; `Spin2Convention.HEALPIX` is native to `ducc0`, healpy and GLASS.
- **Ellipticity.** `EllipticityType.SHEAR` is $|\epsilon| = (1-q)/(1+q)$, with $\langle\epsilon\rangle = g$; `DISTORTION` is $|\chi| = (1-q^2)/(1+q^2)$.
- **Units.** Coordinates are ICRS degrees in `float64`; fluxes are linear AB nanomaggies, one `flux_<band>` column per band ($m_{\rm AB} = 22.5 - 2.5\log_{10}F$); radii are circularised $\sqrt{ab}$ in arcsec.
- **Lensing is applied once.** Shapes, fluxes and radii in a `TruthCatalog` are pre-lensing; [`images`](images.md) applies shear and magnification from the `gamma1`, `gamma2`, `kappa` columns.
- **Tangent frame.** Positions are sheared in the gnomonic `(West, North)` tangent plane, the frame of GalSim's `CelestialCoord.project` and FITS WCS.

Column lists, dtypes and flag bits are in the [API reference](../api/contracts.md).

## Validation

| What | Reference | Agreement |
|---|---|---|
| Gnomonic position shearing in `with_added_shear` | GalSim `CelestialCoord.project` and `deproject` with `Shear.getMatrix()` | within $10^{-11}$ deg in RA and Dec, 25 objects |
| Image of a pair with sheared shapes and offset, 50 pairs | the whole pair sheared as one GalSim object | within $10^{-7}$ of the peak |
| Parquet round trip of truth, measured, matched and exposure tables | the tables before writing | exact; missing, malformed or wrong-type metadata is refused |
| `HealpixSkyConditions.query` (`nside` 64–1024, RING and NEST) | `healpy.ang2pix` over 100,007 positions, including poles and RA seams | 0 mismatches |
| `HealpixSkyConditions.area_deg2` on a 3,730 deg² footprint | Monte Carlo solid-angle draws ($10^4$ to $10^6$) | within $1.3\sigma$ at every number of draws (0.18% at $10^6$) |

The remaining checks are unit tests in `tests/test_contracts.py`, on a synthetic 500-object UNIONS tile with three MegaCam-like CCDs.

![HEALPix sky-conditions footprint query and area convergence against healpy](../figures/sky_conditions_validation.png)

*A synthetic footprint queried through `HealpixSkyConditions` (left) and its area converging on the exact `area_deg2` (right).*

## Limits

- The Arrow tables are not differentiable; `SkyFields` is, and so is `HealpixSkyConditions.query` with respect to maps stored as `jax.Array`.
- The schemas cover what the current tools need; `ExposureTable`, `MeasuredCatalog` and `MatchedTable` accept extra columns for anything else.
- `HealpixSkyConditions` stores dense full-sky maps, suited to `nside` up to 4096; use HealSparse above that.
- `PsfField` and `SurveyConditions` are protocols; the UNIONS loaders live in [`surveys`](surveys.md).
