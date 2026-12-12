# Data Contracts

This document specifies the frozen Day-0 data contracts in `fwdmodel.contracts`.
They bind the spherical lightcone engine, catalogue-level mocks, single-exposure image injection, and external shape-measurement adapters (ShapePipe, `metadetect`, `Tractor`) without coupling any tool to another tool's internals.

Three architectural choices govern these contracts:

1. `TruthCatalog` and `MeasuredCatalog` are Arrow/NumPy columnar tables on disk (Parquet) and in memory, not JAX pytrees by default.
   Differentiable catalogue tools project only the numeric columns they need with `.to_jax(columns)`.
2. Pixel-level source injection is single-exposure only; there is no coadd-level injection mode.
3. The first transfer-function contract (`TransferFunction` v1) is a minimal parametric model (logistic detection probability, heteroscedastic Gaussian flux and shape response, linear shear response), with no neural density emulator or `[emulators]` extra.

---

## Conventions

Every `TruthCatalog` and `MeasuredCatalog` Parquet file stores a JSON metadata block under the Arrow schema key `fwdmodel.conventions`.
`TruthCatalog.read_parquet` and `MeasuredCatalog.read_parquet` refuse any file whose convention metadata is missing, malformed, or uses an unrecognized enum value.

| Metadata field | Enum / Type | Allowed values & meaning |
|---|---|---|
| `spin2` | `Spin2Convention` | `"IAU"` ($\epsilon_2 = -\gamma_{2,\mathrm{HEALPix}}$; ShapePipe, `metadetect`, TreeCorr, GalSim sky tangent) or `"HEALPix"` (native `ducc0.sht` / Euclid `dr1_cmbx`). |
| `ellipticity_type` | `EllipticityType` | `"shear"` (reduced-shear "third flattening", $|\epsilon| = (1-q)/(1+q)$, $\langle \epsilon \rangle = g$) or `"distortion"` (Hirata–Seljak–Mandelbaum $\chi$, $|\chi| = (1-q^2)/(1+q^2)$). |
| `reddening` | `Reddening` | `"intrinsic"` (Milky Way dust extinction not yet applied) or `"extincted"` (observed extincted fluxes). |
| `bands` | `tuple[str, ...]` | Ordered, unique photometric band names (for example `("cfis_r",)` or `("cfis_r", "hsc_g", "hsc_z")`). |

Two structural invariants apply across all contracts:

- Sky coordinates `(ra, dec)` and exposure bounding boxes `(ra_min, ra_max, dec_min, dec_max)` are ICRS degrees stored as `float64`, because `float32` quantizes right ascension near $360^\circ$ to $\sim 0.04''$ and corrupts sub-pixel astrometry and PSF phasing.
- Broadband photometry is stored as linear AB fluxes in nanomaggies ($m_{\mathrm{AB}} = 22.5 - 2.5 \log_{10} F_{\mathrm{nmgy}}$) in flat per-band `float32` columns named `flux_<band>`, allowing exact linear addition for blends and zero-copy per-band Parquet column projection.

---

## `TruthCatalog` (`fwdmodel.contracts.truth`)

`TruthCatalog` holds discrete astronomical sources (galaxies, stars, and quasars) entering the observing layer.
Stars and quasars share the same schema because single-exposure pixel simulations require stars for PSF fitting and blending, and quasars for chromatic PSF calibration.

| Column | Arrow / NumPy dtype | Units / Domain | Role |
|---|---|---|---|
| `object_id` | `int64` | unique ID | Stable key for truth-to-measured matching and paired shear arms. |
| `object_type` | `uint8` (`ObjectType`) | `0=galaxy, 1=star, 2=quasar` | Drives point-source vs extended rendering and PSF-star selection. |
| `ra`, `dec` | `float64` | deg (ICRS) | True sky position. |
| `z_true` | `float32` | redshift (`0` for stars) | Cosmological plus peculiar redshift. |
| `flux_<band>` | `float32` | AB nanomaggies | One column per band declared in `metadata.bands`. |
| `e1_int`, `e2_int` | `float32` | declared `EllipticityType` & `Spin2Convention` | Intrinsic ellipticity (`0` for stars). |
| `gamma1`, `gamma2` | `float32` | dimensionless, declared `Spin2Convention` | Applied lensing shear at `(ra, dec, z_true)`. |
| `kappa` | `float32` | dimensionless | Applied lensing convergence. |
| `weight` | `float32` | dimensionless | Catalogue weight (`1.0` for sampled mocks; real weight for painted twins). |
| `sed_id` | `int32` | index (`-1` = none) | External spectral-energy-distribution template index for chromatic PSFs. |
| `morph_type` | `uint8` (`MorphType`) | `0=point, 1=sersic, 2=bdf` | Parametric surface-brightness model (`bdf` = bulge plus disc). |
| `hlr` | `float32` | arcsec (`NaN` for point) | Primary or disc half-light radius. |
| `sersic_n` | `float32` | dimensionless (`NaN` for point) | Sérsic index (`1.0` for exponential disc, `4.0` for de Vaucouleurs). |
| `bulge_frac` | `float32` | `[0, 1]` (`0` or `NaN` if single-component) | Bulge-to-total flux fraction. |
| `bulge_hlr` | `float32` | arcsec (`NaN` if single-component) | Bulge half-light radius. |
| `tomo_bin` | `int16` | bin index (`-1` = unassigned) | Tomographic bin index for catalogue-level mocks. |

`TruthCatalog.with_added_shear(dg1, dg2)` returns a copy with `(dg1, dg2)` added to `(gamma1, gamma2)` while keeping `object_id` and all other columns unchanged, supporting paired finite-difference shear arms (`1p`, `1m`).
`TruthCatalog.flux_matrix()` stacks `flux_<band>` into an `(N, B)` `float32` NumPy array when a matrix view is convenient.

---

## `MeasuredCatalog` (`fwdmodel.contracts.truth`)

`MeasuredCatalog` holds outputs from external measurement adapters (ShapePipe, `metadetect`, `Tractor`) or from the parametric `TransferFunction` v1.
It enforces the same `CatalogMetadata` conventions as `TruthCatalog` and permits additional pipeline-specific columns (accessible via `.extra_columns`) alongside the core schema.

| Column | Arrow / NumPy dtype | Units / Domain | Role |
|---|---|---|---|
| `meas_id` | `int64` | unique detection ID | Stable key for truth matching and joins. |
| `ra`, `dec` | `float64` | deg (ICRS) | Measured centroid. |
| `flux_<band>` | `float32` | AB nanomaggies | Measured flux per band in `metadata.bands`. |
| `flux_err_<band>` | `float32` | AB nanomaggies | Flux uncertainty per band (drives S/N and `P_det`). |
| `e1`, `e2` | `float32` | declared `EllipticityType` & `Spin2Convention` | Measured ellipticity. |
| `e_err` | `float32` | dimensionless | Per-component shape uncertainty. |
| `T` | `float32` | $\mathrm{arcsec}^2$ | Measured second-moment size $T = I_{xx} + I_{yy}$. |
| `flags` | `int32` | bitmask (`0` = clean) | Pipeline measurement and selection flags. |
| `weight` | `float32` | dimensionless | Inverse-variance or lensing weight. |
| `r11`, `r22` | `float32` | dimensionless (`NaN` if N/A) | Diagonal metacalibration shear response. |
| `psf_e1`, `psf_e2` | `float32` | declared `Spin2Convention` (`NaN` if N/A) | Model PSF ellipticity at the object position. |
| `psf_T` | `float32` | $\mathrm{arcsec}^2$ (`NaN` if N/A) | Model PSF size at the object position. |

---

## `ExposureTable`, `PsfField`, and `SurveyConditions` (`fwdmodel.contracts.conditions`)

Pixel-level rendering operates strictly on single exposures, keyed by `(exp_id, ccd_id, band)` in `ExposureTable`.
Each row carries a `float64` sky bounding box so `ExposureTable.query(ra, dec, band=...)` filters overlapping exposures (including footprints crossing $\mathrm{RA} = 0^\circ / 360^\circ$) without parsing every FITS WCS header on disk.

| Column | Arrow / NumPy dtype | Units / Domain | Role |
|---|---|---|---|
| `exp_id` | `int64` | exposure ID | Unique exposure identifier. |
| `ccd_id` | `int32` | CCD index | Detector identifier within the focal plane. |
| `band` | `string` | band name | Photometric band matching `CatalogMetadata.bands`. |
| `ra_min`, `ra_max` | `float64` | deg (ICRS) | Right-ascension bounds (`ra_min > ra_max` wraps across $0^\circ$). |
| `dec_min`, `dec_max` | `float64` | deg (ICRS) | Declination bounds. |
| `wcs_header` | `string` | FITS header text | Serialized TPV/SIP/TAN WCS encoding astrometry and optical distortion. |
| `naxis1`, `naxis2` | `int32` | pixels | Detector image dimensions. |
| `pixel_scale` | `float32` | arcsec / pixel | Nominal pixel scale. |
| `zeropoint` | `float32` | AB mag | AB magnitude corresponding to 1 ADU. |
| `exptime` | `float32` | seconds | Exposure time. |
| `sky_bg` | `float32` | ADU / pixel | Background level. |
| `noise_var` | `float32` | $\mathrm{ADU}^2$ / pixel | Per-pixel background noise variance. |
| `saturation_adu` | `float32` | ADU | Detector clipping ceiling (for example `32600.0` on MegaCam `int16`). |
| `airmass` | `float32` | dimensionless | Airmass for differential chromatic refraction (DCR). |
| `zenith_pa` | `float32` | deg (East of North) | Parallactic / zenith angle for DCR direction. |
| `mjd` | `float64` | days | Modified Julian Date of the exposure. |
| `mask_flags` | `int32` | bitmask (`0` = clean) | Exposure/CCD-level veto flags (trails, ghosts, bright stars). |
| `image_path`, `weight_path`, `mask_path` | `string` | path (`""` if synthetic) | Paths to real calibrated single-epoch science, weight, and mask images. |

`SurveyConditions` is a minimal protocol exposing:

- `spin2: Spin2Convention` for any spin-2 sky maps returned by `query_sky`,
- `exposures: ExposureTable | None` for single-exposure pixel work,
- `psf_true: PsfField | None` (the physical PSF used during pixel rendering) and `psf_model: PsfField | None` (the fitted or assumed PSF passed to measurement pipelines), kept strictly separate so PSF-modeling errors propagate through simulations,
- `query_sky(ra, dec, fields)` for by-position lookups on coarse sky maps (masks, depth, seeing, extinction, PSF moments),
- `query_exposures(ra, dec, band=...)` for by-position lookups returning overlapping `ExposureTable` rows.

`PsfField.eval(ra, dec, *, exp_id, ccd_id, band, sed_id=None, flux=None, render_mode=RenderMode.POSITION)` returns a `PsfStamp(image, pixel_scale, offset)`.
The typed `RenderMode` enum (`"position"` vs `"centred"`) makes sub-pixel PSF centering explicit.

---

## `SkyFields` (`fwdmodel.contracts.fields`)

Continuous spherical fields stay upstream of `TruthCatalog` in `SkyFields`, which is a registered JAX pytree so lightcone, Born-lensing, and systematics-fitting code can differentiate through it.

| Field | Kind | Shape / Type | Role |
|---|---|---|---|
| `z_eff` | JAX leaf | `(S,)` float | Effective redshift of each radial shell. |
| `delta_alm` | JAX leaf (optional) | `(S, nalm)` complex | Matter or tracer overdensity spherical harmonic coefficients. |
| `kappa_alm` | JAX leaf (optional) | `(S, nalm)` complex | Projected convergence per shell or tomographic bin. |
| `gamma_alm` | JAX leaf (optional) | `(S, 2, nalm)` complex | Spin-2 `[E, B]` shear in `spin2` convention. |
| `kappa_cmb_alm` | JAX leaf (optional) | `(nalm,)` complex | CMB lensing convergence at $z_* \approx 1090$. |
| `truth_cls` | JAX leaf (optional) | array | Forward-transformed truth angular power spectra. |
| `lmax` | static aux | `int` | Maximum multipole of all `alm` arrays. |
| `spin2` | static aux | `Spin2Convention` | Spin-2 convention of `gamma_alm` (default `"HEALPix"`). |
| `pixel_window` | static aux | `PixelWindow | None` | `None` for unwindowed harmonic fields; `PixelWindow(nside, spin)` if gridded onto HEALPix pixels. |

---

## Synthetic One-Tile Fixture

`tests/fixtures/one_tile/` contains a deterministic synthetic UNIONS `cfis_r` fixture built by `tests/fixtures/one_tile/generate.py`:

- `truth_catalog.parquet`: 500 objects (450 galaxies split across Sérsic and BDF morphologies, 45 point-source stars, and 5 quasars) over a $0.5^\circ \times 0.5^\circ$ patch near tile `253.246`.
- `exposure_table.parquet`: 3 overlapping MegaCam-like `cfis_r` CCDs with `0.187''/px` TAN WCS headers and `saturation_adu = 32600.0`.

---

## Omitted Fields and Deferred Scope

Every field present in the architecture draft that neither the one-tile slice nor the five worked compositions require was left out of the Day-0 contracts:

- **`TruthCatalog` morphology extensions (`core_frac`, `color_grad_beta`, `stamp_id`, `MorphologyBank`, `SedLibrary`, `MorphType.{CORE_ENV, RADIAL_TWIST, STAMP}`):**
  Only needed for Tractor red-spheroid studies and real HST postage-stamp injection (Slice 2+); the one-tile slice and all five compositions use point, single-Sérsic, and BDF profiles.
- **`TruthCatalog` provenance columns (`shear_slice`, `parent_id`, `mu`):**
  `shear_slice` is specific to redshift-sliced blending runs, `parent_id` is specific to deep-field Balrog provenance, and magnification $\mu = [(1-\kappa)^2 - |\gamma|^2]^{-1}$ is derived from `kappa`, `gamma1`, and `gamma2`.
- **Nested 2D `flux[N, B]` Arrow list column:**
  Replaced by flat `flux_<band>` `float32` columns so per-band Parquet projection works natively, zero-copy Arrow-to-NumPy conversion works without unpacking, and `bands = ()` (flux-free painted skeletons) requires no zero-width list type.
- **`ExposureTable` weather and coadd fields (`dimm_seeing`, `mass_seeing`, `wind_speed`, `wind_dir`, `optical_field_distortion`, `coadd_header`):**
  Weather columns are specific to atmospheric regression analyses; optical field distortion is already carried by TPV/SIP `wcs_header`; `coadd_header` is unnecessary because injection is single-exposure only.
- **`SurveyConditions` nested sub-contracts (`InstrumentConfig`, `SkyConditions`, `CmbLensingConditions`) and `PsfField.eval(..., color=...)`:**
  Per-CCD pixel scale, band, and saturation live directly on `ExposureTable`; `query_sky(ra, dec, fields)` handles coarse sky lookups without locking in a map backend; `CmbLensingConditions` belongs in the CMB-lensing observation module when Composition 3.2 is built; `color` is omitted from `PsfField.eval` while `sed_id` drives chromatic PSFs.
- **Neural `TransferFunction` and `[emulators]` extra:**
  Deferred until the minimal parametric `TransferFunction` v1 is tested against multi-tile pixel injections.
