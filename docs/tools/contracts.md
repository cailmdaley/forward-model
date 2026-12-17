# `contracts`: the formats tools exchange

## What it does

`narcissus.contracts` defines the tables and fields that pass between tools, so a catalogue written by one tool can be read by another without guessing at its conventions.
There are five of them:

- `SkyFields`: the continuous fields upstream of any catalogue (shell redshifts, lensing weights, harmonic coefficients of matter, convergence, shear and CMB lensing). It is a JAX pytree, so it passes through `jit` and `grad`.
- `TruthCatalog`: the objects that enter the observing layer (galaxies, stars, quasars), with their positions, redshifts, intrinsic shapes, fluxes, morphology and the lensing applied to them.
- `ExposureTable`, `HealpixSkyConditions`, and the `SurveyConditions` protocol: the observing conditions, one row per exposure, CCD and band (WCS, zeropoint, gain, sky noise, saturation, image paths), full-sky HEALPix sky-property maps (`HealpixSkyConditions`, implementing `SkyConditions`), plus the true and modelled PSF and the noise model.
- `MeasuredCatalog`: what a measurement code returned.
- `MatchedTable`: truth outer-joined with measurements, one row per truth object whether detected or not, with match and blend flags.

The catalogues are Apache Arrow tables in memory and Parquet files on disk.
Each file embeds its conventions (spin-2 sign, ellipticity definition, reddening, band names, seeds) as JSON under the key `narcissus.conventions`, and every reader refuses a file whose conventions are missing, malformed or of the wrong catalogue type.
Differentiable tools take only the numeric columns they need, as JAX arrays, through `.to_jax(columns)`.

The conventions that matter most:

- **Spin-2 sign.** `Spin2Convention.IAU` (GalSim, ShapePipe, metadetect, TreeCorr) has $\epsilon_2 = -\gamma_{2,\rm HEALPix}$; `Spin2Convention.HEALPIX` is native to `ducc0`, healpy and GLASS.
- **Ellipticity.** `EllipticityType.SHEAR` is the reduced-shear ellipticity $|\epsilon| = (1-q)/(1+q)$ with $\langle\epsilon\rangle = g$; `DISTORTION` is $|\chi| = (1-q^2)/(1+q^2)$.
- **Units.** Coordinates are ICRS degrees stored as `float64`; fluxes are linear AB nanomaggies in one `flux_<band>` column per band ($m_{\rm AB} = 22.5 - 2.5\log_{10}F$); radii are circularised $\sqrt{ab}$ in arcsec.
- **Lensing is applied once.** `e1_int`, `e2_int`, fluxes and radii in a `TruthCatalog` are pre-lensing; [`images`](images.md) applies shear and magnification from the `gamma1`, `gamma2`, `kappa` columns.
- **Tangent frame.** Positions are sheared in the gnomonic `(West, North)` tangent plane, the frame of GalSim's `CelestialCoord.project` and FITS WCS.

The column lists, dtypes and flag bits live in the `*_FIELDS` constants and enums of `src/narcissus/contracts/truth.py` and `conditions.py`.

A `MatchedTable` is what [`transfer`](transfer.md) is fitted on; the fitted emulator is a tool, not a contract, and its model file is its own (arrays plus JSON).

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

# a blend at a fixed place on real sky: companions are sheared about their own primary, which stays put
plus = pairs.with_added_shear(0.02, 0.0, shear_positions=True, tangent_center=(ra_primary, dec_primary),
                              mask=same_redshift)      # one centre per row; unmasked rows are not sheared
mu = truth.magnification()                             # [(1 - kappa)^2 - |gamma|^2]^-1

exposures = ExposureTable.read_parquet("exposures.parquet")
hits = exposures.query(ra, dec, band="cfis_megacam_r") # exposures whose footprint covers (ra, dec)

from narcissus.contracts import HealpixSkyConditions
sky = HealpixSkyConditions.from_sparse(nside=1024, pixels=fp_pix, maps={"depth_r": depth_r, "ebv_dust": ebv})
vals = sky.query(ra, dec, ("footprint_mask", "depth_r", "ebv_dust"))  # dict of arrays, RING or NEST
```

`with_magnification(dkappa, magnify_positions=..., tangent_center=...)` is the magnification counterpart of `with_added_shear`.
`MeasuredCatalog` and `MatchedTable` have the same `from_arrays`, `write_parquet`, `read_parquet` and `to_jax`; both also accept extra flat columns, listed by `.extra_columns`.

## Checked against

| What | Reference | Agreement |
|---|---|---|
| Gnomonic position shearing in `with_added_shear` | GalSim `CelestialCoord.project` and `deproject` with `Shear.getMatrix()` | within $10^{-11}$ deg in RA and Dec, 25 objects |
| Companions sheared about their own primary, 40 pairs | GalSim `Shear.getMatrix()` on the (West, North) offset | within $10^{-6}$ arcsec; primaries move by less than $10^{-12}$ deg |
| Image of a pair with sheared shapes and offset, 50 pairs (`scripts/validate_response.py`) | the whole pair sheared as one GalSim object | within $10^{-7}$ of the peak |
| Parquet round trip of truth, measured, matched and exposure tables | the tables before writing | exact; missing, malformed or wrong-type metadata is refused |
| `ExposureTable.query` across RA = 0/360 | a hand-built wrapping footprint | the right exposures are returned |
| `HealpixSkyConditions.query` and `pixel_area_deg2` (`nside` 64–1024, RING & NEST) | `healpy.ang2pix` and `healpy.nside2pixarea` over 100,007 positions (including poles and RA seams) | 0 mismatches; pixel area to $1.3\times10^{-16}$ relative; $10^6$ queries at `nside = 1024` in 51.6 ms (0.92× `healpy`) |
| `HealpixSkyConditions.area_deg2` on a 3,730 deg² synthetic footprint | Monte Carlo solid-angle draws ($10^4$ to $10^6$) | within $1.3\sigma$ at every number of draws (0.18% at $10^6$) |

The other catalogue and exposure checks are unit tests in `tests/test_contracts.py`, run on the synthetic one-tile fixture (`tests/fixtures/one_tile/generate.py`): 500 objects around UNIONS tile 253.246 (450 galaxies including 20 ring-clone pairs, 45 stars, 5 quasars) and 3 MegaCam-like `cfis_megacam_r` CCDs.
The HEALPix sky-conditions check is `scripts/validate_sky_conditions.py` (`results/sky_conditions_validation.json`), run via `slurm/run.sh` on 4 CPUs.

![HEALPix sky-conditions footprint query and area convergence against healpy](../figures/sky_conditions_validation.png)

*Left: synthetic 3,730 deg² northern-cap footprint (`nside = 256`) queried through `HealpixSkyConditions.query` at random positions. Right: Monte Carlo solid-angle area convergence against exact `area_deg2` and `ducc0`-backed query parity with `healpy`.*

## Limits

- Not differentiable: the Arrow tables are not JAX pytrees; `SkyFields` is, and `HealpixSkyConditions.query` preserves JAX differentiability with respect to stored map arrays when those arrays are `jax.Array`.
- The schemas cover what the current tools need. Extensions such as colour gradients, postage-stamp morphologies or weather telemetry are not required columns; `ExposureTable`, `MeasuredCatalog` and `MatchedTable` accept extra columns for them.
- `PsfField` and `SurveyConditions` are protocols; `HealpixSkyConditions` implements `SkyConditions` on full-sky HEALPix maps (dense arrays of length $12\,N_{\rm side}^2$, suited to coarse resolutions up to `nside = 4096`; use HealSparse for higher resolutions). The UNIONS loaders live in [`surveys`](surveys.md).
