# `contracts`: the formats tools exchange

`narcissus.contracts` defines the tables and fields that pass between tools, so one tool can read a catalog that another wrote without guessing at its conventions.
`SkyFields` defines the continuous fields upstream of any catalog: shell redshifts, lensing weights, and the harmonic coefficients of matter, convergence, shear, and CMB lensing.
`SkyFields` is a JAX pytree, so it passes through `jit` and `grad`.
The other types define the catalogs and observing conditions:

- `TruthCatalog` has one row per object that enters the observing layer.
- `ExposureTable` and `HealpixSkyConditions` define the observing conditions.
- `MeasuredCatalog` defines the columns that a measurement code returns.
- `MatchedTable` outer-joins truth with measurements, one row per truth object whether detected or not.

In memory the catalogs are Apache Arrow tables, and on disk they're Parquet files.
Each file stores its conventions as JSON, and every reader refuses a file whose conventions are missing, malformed, or of the wrong catalog type.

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

To feed a differentiable tool, call `.to_jax(columns)` with only the numeric columns it needs.
`with_magnification` is the magnification counterpart of `with_added_shear`.
`ExposureTable.query(ra, dec, band=...)` returns the exposures whose footprint covers a position.
These are the conventions that matter most:

- **Spin-2 sign.** `Spin2Convention.IAU` (GalSim, ShapePipe, metadetect, TreeCorr) has $\epsilon_2 = -\gamma_{2,\rm HEALPix}$; `Spin2Convention.HEALPIX` is native to `ducc0`, healpy, and GLASS.
- **Ellipticity.** `EllipticityType.SHEAR` is $|\epsilon| = (1-q)/(1+q)$, with $\langle\epsilon\rangle = g$; `DISTORTION` is $|\chi| = (1-q^2)/(1+q^2)$.
- **Units.** Coordinates are ICRS degrees in `float64`; fluxes are linear AB nanomaggies, one `flux_<band>` column per band ($m_{\rm AB} = 22.5 - 2.5\log_{10}F$); radii are circularized $\sqrt{ab}$ in arcsec.
- **Lensing is applied once.** Shapes, fluxes, and radii in a `TruthCatalog` are pre-lensing; [`images`](images.md) applies shear and magnification from the `gamma1`, `gamma2`, and `kappa` columns.
- **Tangent frame.** `with_added_shear` shears positions in the gnomonic `(West, North)` tangent plane, the frame of GalSim's `CelestialCoord.project` and FITS WCS.

For column lists, dtypes, and flag bits, see the [`contracts` API reference](../api/contracts.md).

## Validation

| What | Reference | Agreement |
|---|---|---|
| Gnomonic position shearing in `with_added_shear` | GalSim `CelestialCoord.project` and `deproject` with `Shear.getMatrix()` | within $10^{-11}$ deg in RA and Dec, 25 objects |
| Image of a pair with sheared shapes and offset, 50 pairs | the whole pair sheared as one GalSim object | within $10^{-7}$ of the peak |
| Parquet round trip of truth, measured, matched, and exposure tables | the tables before writing | exact; readers refuse missing, malformed, or wrong-type metadata |
| `HealpixSkyConditions.query` (`nside` 64–1024, RING and NEST) | `healpy.ang2pix` over 100,007 positions, including poles and RA seams | 0 mismatches |
| `HealpixSkyConditions.area_deg2` on a 3,730 deg² footprint | Monte Carlo solid-angle draws ($10^4$ to $10^6$) | within $1.3\sigma$ at every number of draws (0.18% at $10^6$) |

We run the remaining checks as unit tests in `tests/test_contracts.py`, on a synthetic 500-object UNIONS tile with three MegaCam-like CCDs.

![HEALPix sky-conditions footprint query and area convergence against healpy](../figures/sky_conditions_validation.png)

*A synthetic footprint queried through `HealpixSkyConditions` (left) and its area converging on the exact `area_deg2` (right).*

## Limitations

- The Arrow tables aren't differentiable, but `SkyFields` is, and so is `HealpixSkyConditions.query` with respect to maps stored as `jax.Array`.
- The schemas cover what the current tools need; for anything else, `ExposureTable`, `MeasuredCatalog`, and `MatchedTable` accept extra columns.
- `HealpixSkyConditions` stores dense full-sky maps, which suits `nside` up to 4096; above that, use HealSparse.
- `PsfField` and `SurveyConditions` are protocols; the UNIONS loaders are in [`surveys`](surveys.md).
